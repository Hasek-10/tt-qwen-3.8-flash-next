# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The rows program P_R on the served build (b1/ROWS_PROGRAM.md 5.10 and 5.11): the R-row groups of ``rows_full.py``.

A group of R tokens at positions p .. p + R - 1 runs the model's first N layers (``--layers N``, all 48 by default) in order:

  1. Embed tokens and run lead 0 and layer 0.
  2. Apply PLE per token or use --outer ple/both to process all rows with shared weights and retain the prefix history.
  3. Run lead 1 and the remaining GDN and QSA layers. Each tail prepares the next attention input when needed.
  4. Run the mixer and full LM head per token or as a group with --outer final/both.

Every launch at R rows writes row r's output residual to a DRAM tensor of its own, and the observer reads it, as P_1's observer
reads OneShot.residual after each layer.  The launches are the chip-proven pair probe's (b1/probes/rows_program_pair_probe.py:
GdnSide, the lead launch at R rows, and rows_program_qsa_probe's Rig for the QSA launch), here on the served model, OneShot and
state.  Each launch's buffers are checked against the room below the lowest L1 tensor before it runs, and before each launch
the words that cross a launch are checked (exit 5, nothing launched, if one is not zero).

**The program sets.**  P_1 and P_R differ in OneShot's plans and strips (the served build runs 40 helpers; P_R runs none, and a
strip holds the units of the plan it was laid out for), its projection tensor (a row for P_1, a tile of R rows for P_R), its hub
range tensor (CTRL's for P_1, every core's for P_R, at the same lockstep address), its route semaphores and its block tensor.
P_R lays out its own strips once, at the first group, beside P_1's, and keeps both; the rest is swapped at each switch, P_1's
own objects put back unchanged.  P_R's activation rows lie in its hub range, and P_1's activation tensor stays below it (the
PLE and the LM head take it while P_R is in).

**The switch from P_1 to P_R** (``enter``, before a group after P_1):

  * the QSA layers' rings are read from hub 2 (both layouts keep layer q's ring at the same offset);
  * P_R's strips and plans go in; CTRL's hub range tensor is freed and the all-core one takes its address; the projection tile
    is allocated;
  * the route hubs' constants and the words P_R reads before it writes them are written (the fabric core's handoff words, the
    hubs' done and mailbox words, the streamers' GO words), hub 2's range and S are reset in P_R's layout, and the rings go
    back.

**The switch from P_R to P_1.** The P_R kernels restore the shared words and retain the committed rings.
The CTRL allocation uploads zeros. After synchronization the default path restores only ONES and MASK.
With --snap the diagnostic path retains its original full CTRL copy and activation start writes.

**The state.**  P_R writes the committed state into the served state's fixed-address tensors (data movement: the bits move as
they are): each GDN layer's recurrent state and conv slots, each QSA layer's K|V cache and block keys.  The PLE's state
advances in its R one-row passes.  With all 48 layers each commit then advances the served state's counters as n one-row steps
would (the model and layer positions, the GDN conv phases, the QSA states as qstep's hook makes them), so P_1 can take over.

**The commit** of n rows, any n from 1 to R (n = accepted drafts + 1): for each GDN layer, prefix slot n - 1 becomes the state and
row r's q|k|v, r < n, the conv slot of position p + r (slot (p + r) mod 4, as the served conv window takes it); each QSA layer's
QsaRowsCommit with P and n from the device scalars; the counters move on n tokens; and the PLE's state after row n - 1
(``ple_rollback.py``: the passes' nine conv rows shifted back from R - n places and refilled from R - 1 rows saved before the
group, the host context recorded after row n - 1).  Each GDN layer's q|k|v rows are copied out of OneShot.proj right before that
layer's GDN launch, because a launch's tail writes the next layer's projection there.  The rows after n - 1 write nothing the
state keeps (their K|V rows, block keys and prefix slots are rewritten or masked), and they are not committed.

**Topologies.**  A launch (ttnn.generic_op) gives its output tensor a topology imputed from all its inputs, and the served code
validates the topologies of what P_R hands it (the PLE's input, the state).  So every launch at R rows puts each of its tensors'
topologies back afterwards, as gdn_route does for OneShot.residual, and each commit checks that no tensor P_R keeps has changed.

On the mock cluster ``main`` builds a stand-in of the served objects (OneShot over the N layers with the served kinds and 40
helpers, the leads, a QsaStep over the QSA layers, the GDN weights from the checkpoint, zero states) and runs four groups and
their commits, with a switch to P_1 and back after the second, which compiles, allocates and enqueues every launch and reports
each one's buffers against the room and its kernel-config ring.  Its PLE checks its input's topology as the served fused PLE
does:

    bin/offchip rowsprog-s54 py -m models.demos.blackhole.qwen38_flash_next.persistent.rows_served --rows 2
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import time
import types

import numpy as np

LAYERS = 48
QSA_LAYERS = tuple(range(3, LAYERS, 4))  # every fourth layer from 3 (the checkpoint's full-attention layers)


def decode_layers(step_layers) -> tuple[list[int], list[int]]:
    """The served QSA step's layers split into (the decode's twelve, the extra ones after them).  The step may carry layers past the model's
    48 in ring slots of their own: the MTP draft layer (``mtp_launch.install``: layer 48, slot 12, with PERSIST_MTP_LAUNCH=1).  The rows program
    verifies and commits the decode's layers alone: its rings, its RAW pages and its launch index q cover twelve.  An extra layer is launched
    by P_1's program only; its ring slot is carried across a switch as bytes (``ServedSource.extra_rings``)."""

    layers = [int(l) for l in step_layers]
    decode, extra = layers[: len(QSA_LAYERS)], layers[len(QSA_LAYERS) :]
    if tuple(decode) != QSA_LAYERS or any(l < LAYERS for l in extra) or len(set(extra)) != len(extra):
        raise RuntimeError(f"the served QSA step's layers are {layers}: expected {list(QSA_LAYERS)}, then only layers past the model's {LAYERS} (the MTP draft layer)")
    return decode, extra
LEADS = (0, 1)  # the layers whose read and projection no launch before them runs (layer 0: none; layer 1: the PLE between)
CONV = 4  # the conv ring's slots
WIDTH = 4 * 2560  # an observed residual: the four branches' rows


def is_qsa(layer: int) -> bool:
    return layer % 4 == 3


def kind_of(layer: int) -> tuple[bool, bool, bool]:
    """Layer ``layer``'s served kind (tail, proj, out), as serving.install makes them: a tail on layers 1 to 46 (not 0: the PLE
    follows; not 47: the final mixer follows), the projection when the next layer is a GDN layer, the output projection on
    every GDN layer."""

    tail = 1 <= layer <= LAYERS - 2
    return (tail, tail and not is_qsa(layer + 1), not is_qsa(layer))


KINDS = {l: kind_of(l) for l in range(LAYERS)}


class DoesNotFit(RuntimeError):
    """A launch at R rows whose buffers do not fit below the served build's lowest L1 tensor (nothing of it launched)."""


def conv_slot(position: int) -> int:
    """The conv slot of the token at ``position``: the served GDN window for position p is conv[(p + 1 + i) % 4], i = 0 .. 3,
    oldest first, so slot p % 4 receives token p."""

    return position % CONV


def older_slots(position: int) -> list[int]:
    """The three older slots a group at ``position`` reads, oldest first: tokens p - 3, p - 2 and p - 1."""

    return [conv_slot(position + 1 + i) for i in range(CONV - 1)]


def committed_slots(position: int, n: int) -> list[tuple[int, int]]:
    """(row, slot) of the commit of n rows at ``position``, in order: at five rows rows 0 and 4 share a slot and row 4 wins."""

    return [(r, conv_slot(position + r)) for r in range(n)]


def probe_args(rows: int, timeout: float, proj_copy: bool = False, snap: bool = False, ple_rollback: str = "window",
               ple_check: bool = False, merged: bool = False, launch_qkv: bool = False, skip_rout: bool = False,
               restore_last: bool = False, qsa_three_rects: bool = False, head_split: int = 4,
               head_stamps: bool = False) -> types.SimpleNamespace:
    """The pair probe's options for the chip-proven S5.4a form (lead.fish's ``--lead``): the kept QSA build, the kept route, one
    route hub binary for both kinds, nothing written between launches.  Two switches, both off by default, take the program
    changes out of a verify pass (wt/rows78-tmp/PR-FIXED-COST.md, causes 1 and 4):

      * ``launch_qkv``: a GDN launch's head cores write the rows' q|k|v to a DRAM tensor of the layer's (GDN_HR_QKV_OUT,
        b1/fused_ops/gdn_rows/head_rows.py), which the commit reads, so no ``ttnn.slice`` runs between two launches;
      * ``merged``: every launch of a pass (GDN, lead, QSA) is a launch of one program (b1/fused_ops/rows_program/one.py), so
        its binaries stay in the kernel-config ring.  The route hubs then keep a step's first and last stamp alone.

    Four more, each off by default, against a launch's own excess over the one-row launch:

      * ``skip_rout``: in a pass nobody observes (the moving traces; a timer's replays), layers 1 to 46 leave the rows'
        residuals in the hubs' L1 and write no DRAM copy (P_1's --skip-rout: the hub's residual address is 0);
      * ``restore_last``: P_1's restore runs in a pass's last launch alone (ROUTE_RESTORE_LAST and the streamers' restore
        word), not at the end of every launch: P_1 may then follow a pass's end only;
      * ``qsa_three_rects``: hub 2 multicasts to three rectangles in place of four, the same cores (P_1's --qsa-three-rects);
      * ``head_split``: 2 puts a value head on two cores (24 head cores) in place of four; the hubs and the fabric core stay
        where they are, and the aggregators take other idle cores at five rows.

    ``head_stamps`` is a study build, not a speedup: the head cores stamp their phases (GDN_HR_STAMPS), which rows_time.parts
    prints for its single GDN layers."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import qsa_launch as ql
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import rows_program_qsa_probe as rpq

    if not 2 <= rows <= 5:
        raise ValueError(f"{rows} rows: 2 to 5")
    if head_split not in (2, 4):
        raise ValueError(f"a value head on {head_split} cores: 2 or 4")
    a = types.SimpleNamespace(skip_rout=skip_rout, restore_last=restore_last, qsa_three_rects=qsa_three_rects, head_split=head_split,
                              head_stamps=head_stamps)
    a.__dict__.update(vars(types.SimpleNamespace(rows=rows, layer=QSA_LAYERS[0], fixed="bf8", expert_fidelity="HiFi3", timeout=timeout, between="none", lead=True,
                              one_hub=True, one_program=False, build="kept", route=rpq.KEPT_ROUTE, proj_copy=proj_copy, captures="", tokens=[],
                              snap=snap, ple_rollback=ple_rollback, ple_check=ple_check, merged=merged, launch_qkv=launch_qkv)))
    names = [t for t in a.route.split(",") if t]
    a.tile8, a.one_rect = "tile" in names, "rect" in names
    a.reduce = route_reduce.parse(",".join(t for t in names if t not in ("tile", "rect")))
    (a.qsa_build,) = rpq.parse_builds(a.build, p1=bool(a.reduce & route_reduce.ONE))
    a.qhub_links, a.fabric_links, a.drop, a.switch = tuple(ql.QHUB_LINKS), tuple(rop.SPLIT_LINKS), (), "p1"
    return a


def placements(t) -> tuple:
    """A tensor's topology as names: ("PlacementReplicate", "PlacementShard(3)")."""

    return tuple(type(p).__name__ + (f"({p.dim})" if hasattr(p, "dim") else "") for p in t.tensor_topology().placements())


def copy_into(source, target, label: str) -> None:
    """``source`` into the fixed-address ``target`` (gdn.py's in-place copy: the target keeps its address), then ``source``
    freed."""

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module

    gdn_module._copy_inplace(source, target, label=label)
    ttnn.deallocate(source)


# ---- --snap: P_1's L1 ranges across the first switch and back (the module's doc)
P1_ROLES = ("CTRL", "streamers", "hub 2", "GDN heads", "helpers", "idle")  # a core's role in P_1: the first that applies
PLAN_ROLE = {"CTRL": "hub0", "streamers": "streamer", "hub 2": "qhub", "GDN heads": "head", "helpers": "helper", "idle": "idle"}
SERVED_SPLIT = 2  # rows_full.SERVED's --fuse-gdn-split: the GDN heads' groups (serving/install.py places the helpers beside them)
SNAP_GAP = 64  # differing bytes closer than this are one run
SNAP_RUNS = 8  # runs listed a kind and range where no layout names the bytes


def snap_kinds(cores, ctrl, streamers, hub2, p1_heads, helpers, pr: dict) -> dict:
    """Each logical core -> (P_1 role, kind): the role is the first of P1_ROLES that applies, and the kind is the role and, where
    the core has one, its role in P_R (``pr``: logical core -> "route hub k", "fabric", "aggregator" or "P_R head")."""

    sets = {"CTRL": {tuple(ctrl)}, "streamers": set(map(tuple, streamers)), "hub 2": {tuple(hub2)}, "GDN heads": set(map(tuple, p1_heads)),
            "helpers": set(map(tuple, helpers))}
    pr = {tuple(k): v for k, v in pr.items()}
    out = {}
    for c in map(tuple, cores):
        role = next((r for r in P1_ROLES[:-1] if c in sets[r]), "idle")
        out[c] = (role, role + (f" / {pr[c]}" if c in pr else ""))
    return out


def layout_fields(prefix: str, layout: dict, skip=()) -> list[tuple[int, str]]:
    """A layout's fields, sorted (offset, name); its REGION, where it has one, names the bytes past it."""

    return sorted((int(v), f"past {prefix}" if k == "REGION" else f"{prefix}.{k}") for k, v in layout.items()
                  if isinstance(v, int) and not isinstance(v, bool) and k not in skip)


def _runs(words: np.ndarray, gap: int = SNAP_GAP) -> list[tuple[int, int]]:
    """Byte runs [lo, hi) of the differing 4-byte words ``words`` (sorted word indices), runs closer than ``gap`` merged."""

    out = []
    for w in words.tolist():
        lo, hi = 4 * w, 4 * w + 4
        if out and lo - out[-1][1] < gap:
            out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return out


class Snap:
    """P_1's L1 ranges on every core of every chip, read at the first switch to P_R (``take``) and again after the first switch
    back (``compare``); what differs is reported by core kind and by layout field.  ``kinds``: logical core -> (P_1 role,
    kind) (``snap_kinds``); ``ranges``: name -> (address, bytes); ``fields``: (P_1 role, range name) -> ``layout_fields``
    relative to the range's address; ``p1_reads``: (plan roles, address, end, name) of the words a one-row launch reads before it
    writes them; ``read(chip, noc, address, n) -> bytes``."""

    def __init__(self, chips, noc: dict, kinds: dict, ranges: dict, fields: dict, p1_reads: list, read, log=print):
        self.chips, self.noc, self.kinds, self.ranges, self.fields = list(chips), noc, kinds, ranges, fields
        self.p1_reads, self.read, self.log = p1_reads, read, log
        self.before, self.done = None, False

    def image(self) -> dict:
        return {(d, c, r): np.frombuffer(self.read(d, tuple(self.noc[c]), a, n), np.uint8) for d in self.chips for c in self.kinds
                for r, (a, n) in self.ranges.items()}

    def take(self) -> None:
        t0 = time.time()
        self.before = self.image()
        self.log(f"rows_served: snap: {len(self.kinds)} cores on {len(self.chips)} chips, ranges "
                 + ", ".join(f"{r} [{a:,}, {a + n:,})" for r, (a, n) in self.ranges.items()) + f", read in {time.time() - t0:.1f} s")

    def nonzero(self, core, rng: str) -> list[str]:
        """The fields of ``core``'s range ``rng`` at ``take`` that are not zero, chip by chip the first chip's (the words a tensor
        allocated again from zeros would not have)."""

        role = self.kinds[core][0]
        img = self.before[(self.chips[0], core, rng)]
        words = np.flatnonzero(img.view(np.uint32))
        return [f"{name} {n * 4:,} bytes" for name, n in self._by_field(role, rng, words).items()]

    def _by_field(self, role: str, rng: str, words: np.ndarray) -> dict:
        fields = self.fields.get((role, rng), [])
        if not fields:
            return {f"+{lo:#x}..+{hi:#x}": (hi - lo) // 4 for lo, hi in _runs(words)}
        starts = np.array([f[0] for f in fields])
        at = np.searchsorted(starts, words * 4, side="right") - 1
        out = {}
        for i in np.unique(at).tolist():
            out[fields[i][1] if i >= 0 else "before the first field"] = int((at == i).sum())
        return out

    def start_check(self, writes) -> str:
        """Before the start write: the cores whose ids and GO slots (``writes``: oneshot.act_start's) are not what it writes."""

        where = {tuple(v): k for k, v in self.noc.items()}
        dirty = [(d, where.get(tuple(noc), noc)) for d, noc, address, data in writes if self.read(d, tuple(noc), address, len(data)) != bytes(data)]
        kinds = sorted({self.kinds[c][1] if c in self.kinds else "?" for _, c in dirty})
        line = (f"rows_served: snap: before the start write, P_1's ids and GO slots are not zero on {len(dirty)} of {len(writes)} cores"
                + (f" ({', '.join(kinds)}; first {dirty[:6]})" if dirty else ""))
        self.log(line)
        return line

    def compare(self) -> list[str]:
        t0 = time.time()
        lines = self.report(self.before, self.image())
        lines.append(f"rows_served: snap: compared in {time.time() - t0:.1f} s")
        for line in lines:
            self.log(line)
        self.done = True
        return lines

    def report(self, before: dict, after: dict) -> list[str]:
        groups = {}
        for (d, c, r), b in before.items():
            role, kind = self.kinds[c]
            g = groups.setdefault((kind, r), {"role": role, "cores": 0, "differ": 0, "mask": None, "fields": {}})
            g["cores"] += 1
            w0, w1 = b.view(np.uint32), after[(d, c, r)].view(np.uint32)
            idx = np.flatnonzero(w0 != w1)
            if not idx.size:
                continue
            g["differ"] += 1
            if g["mask"] is None:
                g["mask"] = np.zeros(w0.size, bool)
            g["mask"][idx] = True
            fields = self.fields.get((role, r), [])
            if fields:
                at = np.searchsorted(np.array([f[0] for f in fields]), idx * 4, side="right") - 1
                for i in np.unique(at).tolist():
                    first = int(idx[at == i][0])
                    e = g["fields"].setdefault(i, [0, (d, c, 4 * first, int(w0[first]), int(w1[first]))])
                    e[0] += 1
            elif "example" not in g:
                g["example"] = (d, c, 4 * int(idx[0]), int(w0[idx[0]]), int(w1[idx[0]]))
        lines = ["rows_served: snap: after the switch back, against the switch to P_R, by core kind:"]
        for kind in sorted({k for k, _ in groups}):
            mine = [(r, groups[(kind, r)]) for r in self.ranges if (kind, r) in groups]
            same = [r for r, g in mine if not g["differ"]]
            lines.append(f"rows_served: snap: {kind} ({mine[0][1]['cores'] // len(self.chips)} a chip): "
                         + (f"the same: {', '.join(same)}" if same else "every range differs"))
            lines += [x for r, g in mine if g["differ"] for x in self._lines(r, g)]
        return lines

    def _lines(self, r: str, g: dict) -> list[str]:
        addr = self.ranges[r][0]
        words = np.flatnonzero(g["mask"])
        lines = [f"rows_served: snap:   {r} range: {words.size * 4:,} bytes differ on {g['differ']} of {g['cores']} cores"]
        ex = lambda e: f"e.g. chip {e[0]} core {e[1]} +{e[2]:#x}: {e[3]:#010x} -> {e[4]:#010x}"  # noqa: E731
        fields = self.fields.get((g["role"], r), [])
        if fields:
            by = self._by_field(g["role"], r, words)
            for i, (n, e) in sorted(g["fields"].items()):
                name = fields[i][1] if i >= 0 else "before the first field"
                lines.append(f"rows_served: snap:     {name}: {by[name] * 4:,} bytes on {n} cores, {ex(e)}")
        else:
            runs = _runs(words)
            lines.append(f"rows_served: snap:     {len(runs)} runs: " + ", ".join(f"[+{lo:#x}, +{hi:#x})" for lo, hi in runs[:SNAP_RUNS])
                         + (" ..." if len(runs) > SNAP_RUNS else "") + f"; {ex(g['example'])}")
        plan_role = PLAN_ROLE[g["role"]]
        for roles, lo, hi, name in self.p1_reads:
            if plan_role not in roles or not (addr <= lo < addr + 4 * g["mask"].size):
                continue
            n = int(g["mask"][(lo - addr) // 4 : (hi - addr + 3) // 4].sum())
            if n:
                lines.append(f"rows_served: snap:     A ONE-ROW LAUNCH READS IT FIRST: {name}: {4 * n:,} bytes differ")
        return lines


# ---- the served objects P_R takes
class ServedSource:
    """What P_R takes from the served build (rows_full.ChipBackend.served): the mesh, OneShot, the QSA step, the layers'
    weights, the state (read at each switch: the backend's state object changes with every step), the embedding, the PLE, the
    final mixer and the LM head, and the observer's download."""

    def __init__(self, backend):
        from models.demos.blackhole.qwen38_flash_next.ttnn import model as model_mod

        model, inst = backend.model, backend.installed
        if model is None or inst is None or inst.one is None or inst.step is None:
            raise RuntimeError("P_R takes the served build's OneShot and QSA step (ChipBackend.served)")
        self.mesh, self.one, self.p1_step, self.capacity = backend.mesh, inst.one, inst.step, int(model.allocated_context)
        self._backend, self._model, self._h, self._norm = backend, model, backend.harness, model_mod._normalize_token_id
        self._ple_rollback = None
        self.extra_layers = decode_layers(self.p1_step.layers)[1]  # the MTP draft layer when its launch is installed: not the rows program's
        for l in range(LAYERS):
            if is_qsa(l) != (model.layers[l].layer_type.name == "QSA"):
                raise RuntimeError(f"layer {l}: the served layer type {model.layers[l].layer_type} is not the rows program's")

    @property
    def position(self) -> int:
        return int(self._backend.state.position)

    def gdn_weights(self, l: int):
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs

        att = self._model.layers[l].attention
        return list(att.weights.conv_taps), gs._constants(att), att.weights.norm

    def gdn_state(self, l: int):
        """Layer l's recurrent state and conv slots: the served state's fixed-address tensors."""

        g = self._backend.state.layers[l].attention
        if g.conv_phase != conv_slot(self.position):
            raise RuntimeError(f"layer {l}: the conv phase {g.conv_phase} is not position {self.position} mod 4")
        return g.recurrent, list(g.conv)

    def qsa_cache(self, l: int):
        q = self._backend.state.layers[l].attention
        if q.next_position != self.position or q.raw_index_tail is not None:
            raise RuntimeError(f"layer {l}: next position {q.next_position} (want {self.position}), a raw tail {q.raw_index_tail is not None}")
        return q.packed_kv_cache, q.compressed_index_cache

    def p1_rings(self) -> list[list[bytes]]:
        """Each QSA layer's ring a chip, where P_1's step keeps it (hub 2, QsaStep's QH RING, slot q)."""

        from models.demos.blackhole.qwen38_flash_next.persistent import qstep

        st = self.p1_step
        return [[qstep.read(d, st.geo.ctrl_noc, st.base + qstep.QH["RING"] + q * 4096, 4096) for d in st.geo.device_ids] for q in range(len(QSA_LAYERS))]

    def extra_rings(self) -> list[tuple[int, list[bytes]]]:
        """(slot, its 4,096 bytes a chip) of every ring slot past the decode's twelve, as hub 2 holds it now: the MTP draft layer's open
        block.  The switch into P_R zeroes the one-row region (``QsaStep.reset``), these slots with it, and puts twelve rings back."""

        from models.demos.blackhole.qwen38_flash_next.persistent import qstep

        st = self.p1_step
        return [(q, [bytes(qstep.read(d, st.geo.ctrl_noc, st.base + qstep.QH["RING"] + q * 4096, 4096)) for d in st.geo.device_ids])
                for q in range(len(QSA_LAYERS), len(st.layers))]

    def write_extra_rings(self, extra) -> None:
        """``extra_rings``' bytes back where they were (hub 2's L1 at the same address in P_1's and the rows program's layout: both keep
        the rings at QH RING, and the rows layout uses twelve slots of the range)."""

        from models.demos.blackhole.qwen38_flash_next.persistent import qstep

        st = self.p1_step
        for q, per_chip in extra:
            for d, data in zip(st.geo.device_ids, per_chip):
                qstep.write(d, st.geo.ctrl_noc, st.base + qstep.QH["RING"] + q * 4096, data)

    def qsa_weights(self):
        """Every QSA layer's strip and norm weights, the epsilon and the weight tiles (the served step's)."""

        st = self.p1_step
        return dict(st.strips), dict(st.w1), st.eps, st.wstore

    def host_token(self, token: int):
        return self._norm(int(token))[1]

    def embed(self, token: int):
        """The token's initial residual, as prepare_decode_inputs makes it (forward_decode clones it: the same bits)."""

        return self._model._embed_residual(self.host_token(token))

    def ple(self, residual, token: int):
        """Layer 1's PLE on one row, as forward_decode runs it: the host's n-gram row from the PLE state's context, then the
        fused PLE, which consumes ``residual``, shifts the PLE's conv state in place and moves its context on."""

        layer1, st = self._model.layers[1], self._backend.state.layers[1]
        host = self.host_token(token)
        prepared = layer1.ple.prepare_decode_input(host, st.ple)
        try:
            injected, _ = layer1._apply_ple(residual, st, token_id=host, prepared_ple=prepared)
        finally:
            if prepared.active:
                prepared.release()
        if self._ple_rollback is not None and self._ple_rollback.open:
            self._ple_rollback.after_row()
        return injected

    def ple_begin(self, rows: int, mode: str = "window", check: bool = False) -> None:
        """Before row 0's PLE pass of a verify pass of ``rows`` rows: the state a commit of fewer rows takes back (``ple_rollback``)."""

        from models.demos.blackhole.qwen38_flash_next.persistent import ple_rollback

        rb = self._ple_rollback
        if rb is None or (rb.rows, rb.mode, rb.check) != (rows, mode, check):
            download = lambda t: self._h.download_sharded(t).reshape(-1).numpy()  # noqa: E731
            rb = self._ple_rollback = ple_rollback.PleRollback(ple_rollback.TtnnPle(lambda: self._backend.state.layers[1].ple, download),
                                                               rows, mode, check)
        rb.begin()

    def ple_commit(self, n: int) -> None:
        """The PLE's state after the first ``n`` rows of the verify pass (nothing to do for all of them)."""

        self._ple_rollback.commit(n)

    def final(self, residual) -> dict:
        """The final mixer and the LM head on one row, as forward_decode and rows_full's step run them: the mixer on layer 47's
        residual (which forward_decode keeps as the final row), its checks, the LM head on the hidden row, the logits gathered;
        then the logits, hidden and final rows read in the step's order."""

        import ttnn

        model, h = self._model, self._h
        model._validate_residual(residual, label="target layer 47 output")
        hidden = model.final_mixer(residual)
        model._validate_hidden(hidden, label="terminal hyper-connection output")
        logits = model.model_io.lm_head(hidden)
        full = model.model_io.lm_head.gather_full_logits(logits)
        out = {"logits": ttnn.to_torch(ttnn.get_device_tensors(full)[0]).float().reshape(-1).numpy()}
        ttnn.deallocate(full)
        out["hidden"] = h.download_sharded(hidden).reshape(-1).numpy()
        out["final"] = h.download_sharded(residual).reshape(-1).numpy()
        ttnn.deallocate(logits.tensor)
        ttnn.deallocate(hidden)
        return out

    def advance(self, n: int) -> None:
        """The served state's counters moved on n tokens, as n one-row steps move them (the tensors are already written): the
        model's and every layer's position, each GDN layer's conv phase (in place, as the GDN layer moves it), each QSA layer's
        state as qstep's hook makes it; the model state built and checked as forward_decode builds it."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNTextModelState

        st = self._backend.state
        p = int(st.position) + n
        layers = []
        for l, ls in enumerate(st.layers):
            att = ls.attention
            if is_qsa(l):
                module = self._model.layers[l].attention
                view = module._allocate_view_id(att.epoch)
                nxt = dataclasses.replace(att, view_id=view, next_position=p, compressed_blocks=p // 4, raw_tail_count=p % 4, raw_index_tail=None,
                                          kv_staging_owned=False, last_selection=None)
                module._live_views.pop(att.view_id, None)
                module._protected_views.discard(att.view_id)
                att = nxt
            else:
                att.conv_phase = conv_slot(p)
            layers.append(dataclasses.replace(ls, position=p, attention=att))
        nxt = Qwen38TTNNTextModelState(p, tuple(layers), self._model._state_owner)
        self._model._validate_state(nxt)
        self._backend.state = nxt

    def download(self, t) -> np.ndarray:
        """The observer's read: P_1's (rows_full.ChipBackend.step's observer)."""

        return self._h.download_sharded(t).reshape(-1).numpy().astype(np.float32)


class MockSource:
    """The mock's stand-in for the served objects: OneShot over layers 0 .. n - 1 with the served kinds, the helpers as the
    served build places them and the two leads, a QsaStep over the QSA layers among them, the GDN weights from the checkpoint,
    zero states and zero rings; the embedding a zero residual, the PLE a copy (after the served PLE's input check), the final
    mixer and the LM head zeros.  ``reserve``: OneShot's ``hub_reserve`` and ``hub_spare`` (the server's L1 order, ``draft_room.py``)."""

    def __init__(self, mesh, capacity: int, position: int, n_layers: int = LAYERS, helpers: int = 40, reserve: dict | None = None):
        import torch

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent import bench
        from models.demos.blackhole.qwen38_flash_next.persistent import gdn_route as gr
        from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
        from models.demos.blackhole.qwen38_flash_next.persistent import qstep
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs

        self.mesh, self.capacity, self.position, self.n = mesh, capacity, position, n_layers
        layers = list(range(n_layers))
        one = self.one = osh.OneShot(mesh, layers, {"fixed": "bf8", "w_fidelity": "HiFi3"}, tail=[l for l in layers if KINDS[l][0]],
                                     proj=[l for l in layers if KINDS[l][1]], out=[l for l in layers if KINDS[l][2]], defer=True, **(reserve or {}))
        one.proj = ttnn.from_torch(torch.zeros((1, 1, 1, osh.PROJ_WIDTH), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                   memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        if helpers:  # serving.install's: idle cores that are neither hub 2 nor a GDN head core (split 2)
            avoid = [qstep.second_hub(one.geo)]
            heads = [c for grp in gr.head_groups(one.geo, 2, avoid) for c in grp]
            taken = {(c.x, c.y) if hasattr(c, "x") else tuple(c) for c in [*avoid, *heads]}
            one.set_helpers([tuple(c) for c in one.geo.idle if tuple(c) not in taken][:helpers])
        one.load()
        one.load_lead([l for l in LEADS if l < n_layers])
        for l in layers:
            if one.t[l]["kind"] != KINDS[l]:
                raise RuntimeError(f"layer {l}: kind {one.t[l]['kind']}, not the served {KINDS[l]}")
        self.qsa_layers = [l for l in QSA_LAYERS if l < n_layers]
        cos, sin = qstep.rope_tables(mesh, capacity)
        self.p1_step = qstep.QsaStep(mesh, one.geo, one.hub, osh.HUB_BYTES, self.qsa_layers, "bf8", cos, sin)
        bf, f32, dram = ttnn.bfloat16, ttnn.float32, ttnn.DRAM_MEMORY_CONFIG
        shard = lambda hosts, dtype, dim=3: ttnn.from_torch(torch.cat(list(hosts), dim=dim), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                                                            memory_config=dram, mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(None, dim)))
        rep = lambda host, dtype: ttnn.from_torch(host, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=dram,
                                                  mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        self._weights, self._state, self._cache = {}, {}, {}
        self._ple_state, self._ple_rollback = None, None
        for l in layers:
            if is_qsa(l):
                self._cache[l] = (ttnn.from_torch(torch.zeros((4, 1, capacity, 512), dtype=torch.bfloat16), dtype=bf, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                                  memory_config=dram, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)),
                                  rep(torch.zeros((1, 1, capacity // 4, 128)), bf))
                continue
            sh = gdn_shards(l)
            taps = [shard([s.conv[:, 0, k].bfloat16().view(1, 1, 1, -1) for s in sh], bf) for k in range(CONV)]
            dt = shard([s.dt_bias.float().view(1, 1, 1, -1) for s in sh], f32)
            na = shard([(-torch.exp(s.A_log.float())).view(1, 1, 1, -1) for s in sh], f32)
            self._weights[l] = (taps, gs.constant_tiles(mesh, dt, na), rep(sh[0].norm.bfloat16().view(1, 1, 1, -1), bf))
            # as Qwen38TTNNGDNState.allocate: the recurrent state head-sharded on dim 1, the conv slots on dim 3
            self._state[l] = (shard([torch.zeros(1, gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM)] * 4, f32, dim=1),
                              [shard([torch.zeros(1, 1, 1, 2560)] * 4, bf) for _ in range(CONV)])
        self._bench, self._osh = bench, osh

    def gdn_weights(self, l: int):
        return self._weights[l]

    def gdn_state(self, l: int):
        return self._state[l][0], list(self._state[l][1])

    def qsa_cache(self, l: int):
        return self._cache[l]

    def p1_rings(self) -> list[list[bytes]]:
        return [[bytes(4096) for _ in self.one.geo.device_ids] for _ in QSA_LAYERS]

    def extra_rings(self) -> list:
        return []

    def write_extra_rings(self, extra) -> None:
        pass

    def qsa_weights(self):
        st = self.p1_step
        return dict(st.strips), dict(st.w1), st.eps, st.wstore

    def embed(self, token: int):
        import torch

        return self._osh.upload_sharded(self.mesh, torch.zeros((1, 4, 1, 2560)))

    def ple(self, residual, token: int):
        import ttnn

        require_hidden_sharded(self.mesh, residual, "the PLE's input (layer 0's output row)")
        out = ttnn.clone(residual, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(residual)
        if self._ple_rollback is not None and self._ple_rollback.open:
            self._ple_rollback.after_row()
        return out

    def ple_begin(self, rows: int, mode: str = "window", check: bool = False) -> None:
        """ServedSource.ple_begin on a PLE state of the served shape (the mock's reads are zeros, so a check compares zeros)."""

        from models.demos.blackhole.qwen38_flash_next.persistent import ple_rollback
        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import Qwen38MeshContract
        from models.demos.blackhole.qwen38_flash_next.ttnn.ple import Qwen38TTNNPLEState

        if self._ple_state is None:
            self._ple_state = Qwen38TTNNPLEState.allocate(self.mesh, Qwen38MeshContract(tuple(int(d) for d in self.mesh.get_device_ids())))
        rb = self._ple_rollback
        if rb is None or (rb.rows, rb.mode, rb.check) != (rows, mode, check):
            rb = self._ple_rollback = ple_rollback.PleRollback(ple_rollback.TtnnPle(lambda: self._ple_state, lambda t: np.zeros(1, np.float32)),
                                                               rows, mode, check)
        rb.begin()

    def ple_commit(self, n: int) -> None:
        self._ple_rollback.commit(n)

    def final(self, residual) -> dict:
        require_hidden_sharded(self.mesh, residual, "the final mixer's input (layer 47's output row)")
        return {"logits": np.zeros(8, np.float32), "hidden": np.zeros(2560, np.float32), "final": np.zeros(WIDTH, np.float32)}

    def advance(self, n: int) -> None:
        self.position += n

    def download(self, t) -> np.ndarray:
        return np.zeros(WIDTH, np.float32)


def require_hidden_sharded(mesh, residual, label: str) -> None:
    """The served fused PLE's check of its input (ttnn/fused/ple's permute, then ple.py's _validate_residual): the residual's
    topology HIDDEN_SHARDED on dim 3.  The mock's PLE runs it, so a topology a launch leaves on its outputs fails there too."""

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import Qwen38MeshContract, TensorPlacement

    rows = ttnn.permute(residual, (0, 2, 1, 3), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    try:
        Qwen38MeshContract(tuple(int(d) for d in mesh.get_device_ids())).validate_tensor(
            rows, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3, require_device=False)
    except RuntimeError as e:
        raise RuntimeError(f"{label}: {e}") from e
    finally:
        ttnn.deallocate(rows)


def gdn_shards(layer: int) -> list:
    """Layer ``layer``'s GDN weights a chip, from the checkpoint (the mock's stand-in for the served upload)."""

    from pathlib import Path

    from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
    from models.demos.blackhole.qwen38_flash_next.persistent import bench
    from models.demos.blackhole.qwen38_flash_next.tt.gdn import Qwen38GDNWeights

    w = Qwen38GDNWeights.from_checkpoint(Qwen38Checkpoint(Path(bench.CHECKPOINT)), layer)
    return [w.device_shard(c) for c in range(4)]


# ---- the program sets
PLANNED = ("one_rect", "helpers", "plans", "_uniform_caps", "lead_plan", "infos", "lead_info")  # OneShot's attributes a strip layout goes with


@dataclasses.dataclass
class ProgramSet:
    """OneShot's plans and the layers' and leads' fixed-weight strips laid out for them: P_1's (the served build's, with its
    helpers) or P_R's (without helpers)."""

    attrs: dict
    strips: dict
    lead_strips: dict
    # A single-row tail may project the next QSA layer (kind 2). The rows
    # program consumes the original layout and computes its own projection.
    kinds: dict = dataclasses.field(default_factory=dict)

    @classmethod
    def of(cls, one) -> "ProgramSet":
        return cls({k: getattr(one, k) for k in PLANNED}, {l: t["f"] for l, t in one.t.items()}, {l: t["f"] for l, t in one.lead_t.items()},
                   {l: t["kind"] for l, t in one.t.items() if "kind" in t})

    def put(self, one) -> None:
        for k, v in self.attrs.items():
            setattr(one, k, v)
        for l, kind in self.kinds.items():
            one.t[l]["kind"] = kind
        for l, f in self.strips.items():
            one.t[l]["f"] = f
        for l, f in self.lead_strips.items():
            one.lead_t[l]["f"] = f

    def nbytes(self) -> int:
        """The strips' bytes a chip."""

        return sum(strip_bytes(f) for f in [*self.strips.values(), *self.lead_strips.values()])


def strip_bytes(t) -> int:
    """A per-chip strip's DRAM bytes: its tiles at the tile size of its dtype."""

    import ttnn

    tile = {ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat4_b: 576}[t.dtype]
    return math.prod(tuple(t.padded_shape)) // 1024 * tile


def dram_free(mesh) -> str:
    """The chips' free DRAM (the allocator's view of chip 0's banks; the chips allocate in lockstep)."""

    import ttnn

    try:
        v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    except Exception as e:  # noqa: BLE001 - a report only
        return f"unavailable ({e!r})"
    return (f"{v.total_bytes_free_per_bank * v.num_banks / 2**20:.0f} MiB free a chip, the largest free block "
            f"{v.largest_contiguous_bytes_free_per_bank / 2**20:.0f} MiB a bank of {v.num_banks}")


def rows_strips(one, layers, log=print) -> ProgramSet:
    """P_R's program set: every kind's plan, and ``layers``' and the leads among them's strips laid out without helpers (a strip
    holds the units of the plan it was laid out for; the gamma pages and experts are the plan's alone, so P_R shares P_1's).
    Without helpers P_1's set is P_R's."""

    import torch

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    if not one.helpers:
        pr = ProgramSet.of(one)
        pr.attrs["one_rect"] = False  # P_R reduces the rectangles itself
        return pr
    t0 = time.time()
    log(f"rows_served: DRAM before P_R's strips: {dram_free(one.mesh)}")
    layers = sorted(set(layers))
    kinds = {l: KINDS[l] for l in layers}
    plans = {kind: osh.launch_plan(*kind, helpers=0) for kind in dict.fromkeys(kinds.values())}
    infos, banks, strips, lead_strips, lead_info = {}, osh.core_banks(0), {}, {}, None
    for layer, kind in kinds.items():
        fixed, infos[kind], T = fl.fixed_banks(osh.LaunchWeights(layer, *kind), plans[kind], banks)
        strips[layer] = fl.per_chip(one.mesh, torch.from_numpy(fixed), one.f_dtype, fl.bank_config(T))
    lead_plan = osh.lead_plan(0)
    for layer in [l for l in one.lead_t if l in layers]:
        fixed, lead_info, T = fl.fixed_banks(osh.LeadWeights(layer), lead_plan, banks)
        lead_strips[layer] = fl.per_chip(one.mesh, torch.from_numpy(fixed), one.f_dtype, fl.bank_config(T))
    pr = ProgramSet(dict(one_rect=False, helpers=[], plans=plans, _uniform_caps=None, lead_plan=lead_plan, infos=infos, lead_info=lead_info), strips, lead_strips, kinds)
    log(f"rows_served: P_R's strips for layers {layers[0]} to {layers[-1]} and leads {sorted(lead_strips)} laid out without the {len(one.helpers)} helpers "
        f"in {time.time() - t0:.0f} s: {pr.nbytes() / 2**20:.0f} MiB a chip beside P_1's; DRAM after: {dram_free(one.mesh)}")
    return pr


# ---- P_R on those objects
def _release_group(rig):
    """Release the same temporaries on a draft loan as on a return to single-row mode."""
    for tensor in [rig.proj_t, *rig.extra.values(), rig.hub_t]:
        rig._ttnn.deallocate(tensor)
    rig.proj_t = rig.hub_t = None
    rig.extra = {}


def _rig_class():
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import rows_program_qsa_probe as rpq

    class ServedRig(rpq.Rig):
        """rows_program_qsa_probe's Rig on the served objects: its OneShot, its QSA layers' state and P_1's rings; the hub
        range, the route hubs' semaphores and the QsaStep are P_R's (the module's doc, the program sets and the switches)."""

        def __init__(self, src, a, n_layers: int, log=print):  # noqa: D107 - not Rig.__init__: the served build owns the mesh's tensors
            import torch

            import ttnn
            from models.demos.blackhole.qwen38_flash_next.persistent import bench, qstep
            from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
            from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop
            from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr
            from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import plan

            R, mesh, one = a.rows, src.mesh, src.one
            self.mesh, self.R, self.layer, self.capacity, self.one, self.src, self.log = mesh, R, QSA_LAYERS[0], src.capacity, one, src, log
            for l in range(n_layers):
                expected = KINDS[l]
                if l in getattr(one, "front_layers", ()):
                    if expected != (True, False, True) or not one.helpers:
                        raise RuntimeError(f"no projecting tail before QSA at layer {l}")
                    expected = (True, 2, True)
                if one.t[l]["kind"] != expected:
                    raise RuntimeError(f"layer {l}: kind {one.t[l]['kind']}, not {expected}")
            # P_1's objects, put back unchanged at each switch to P_1; P_R's strips, laid out once beside them
            self.p1 = ProgramSet.of(one)
            self.p1_l1 = dict(proj=one.proj, hub=one.hub, act_t=one.act_t, act=one.act, sems=one.sems, block=one.block)
            self.pr = rows_strips(one, range(n_layers), log)
            geo = self.geo = one.geo
            self.hub2 = qstep.second_hub(geo)
            self.pl = rop.placement(geo, R, [self.hub2], split=getattr(a, "head_split", rop.ROWS_SPLIT))
            self.aggs = list(self.pl.idle[:R])
            if len(self.aggs) < R:
                raise RuntimeError(f"{R} aggregators need {R} idle cores beside the head cores, the hubs and the fabric core")
            self.base = one.hub  # the all-core hub range takes CTRL's tensor's lockstep address
            self.hub_t = None
            self.p1_act_t, self.p1_act = one.act_t, one.act  # P_1's activation tensor stays below the hub range (the PLE's and LM head's launches take it)
            self.act = self.base + plan.act_rows(R)[0]
            self.sems = [ttnn.create_global_semaphore(mesh, bench.crs(self.pl.hubs), 0) for _ in range(2)]
            self.payload = int(ttnn.get_tt_fabric_max_payload_size_bytes()) // 64 * 64
            # the QSA layers' QsaStep at the hub range's base, with the served strips, weight tiles and RoPE tables
            st = src.p1_step
            self.cos, self.sin = st.cos, st.sin
            # the decode's twelve QSA layers: an extra layer of the served step (the MTP draft layer) has no launch at R rows
            self.step = qstep.QsaStep(mesh, geo, self.base, qr.U["RANGE"], decode_layers(st.layers)[0], a.fixed, self.cos, self.sin, load=False)
            strips, w1, eps, wstore = src.qsa_weights()
            self.step.strips, self.step.w1, self.step.eps, self.step.wstore = strips, w1, eps, wstore
            self.step.three_rects = bool(getattr(a, "qsa_three_rects", False))  # hub 2's multicasts: its runtime arguments alone
            self.rows = qr.RowsAttention(self.step)
            self.qgeo = self.step.geo
            if list(map(tuple, self.qgeo.streamers)) != list(map(tuple, geo.streamers)):
                raise RuntimeError("the QSA block's streamers are not the route's, in the same order")
            self.cache = self.keys = None  # the QSA layer's, set before each of its launches (qsa_launch)
            self.block1 = None
            self.block_rows = osh.upload_sharded(mesh, torch.zeros((1, 1, R, 2560)))  # a QSA layer's input rows (the GDN layer before's tail)
            self.out_rows = osh.upload_sharded(mesh, torch.zeros((1, 1, R, 2560)))
            self.caps_src, self.toks = None, []
            self.route_kw = dict(tile8=a.tile8, reduce=a.reduce, links=a.fabric_links, qlinks=a.qhub_links, drop=a.drop, v_hub=None, one_rect=a.one_rect)
            self.switch, self.p1_ok, self.shown, self.caps = a.switch, False, set(), {}
            self.proj_t, self.inside = None, False
            self.p1_hub = None  # enter: CTRL's hub range tensor, a host copy (leave writes it back)
            self._ttnn, self._bench, self._osh, self._rop, self._qstep = ttnn, bench, osh, rop, qstep
            self.snap = self.snapshot() if getattr(a, "snap", False) else None

        def snapshot(self) -> Snap:
            """--snap's reader of P_1's L1 ranges (the module's doc): every core of the grid on every chip; on the mock every read
            is zeros."""

            from models.demos.blackhole.qwen38_flash_next.persistent import gdn_route as gr
            from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
            from models.demos.blackhole.qwen38_flash_next.persistent import qattn
            from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import plan

            geo, osh, qstep, ttnn = self.geo, self._osh, self._qstep, self._ttnn
            pr = {tuple(c): "P_R head" for c in self.pl.heads}
            pr.update({tuple(c): "aggregator" for c in self.aggs})
            pr.update({tuple(h): f"route hub {k}" for k, h in enumerate(self.pl.hubs)})
            if self.pl.fab is not None:
                pr[tuple(self.pl.fab)] = "fabric"
            heads = [c for grp in gr.head_groups(geo, SERVED_SPLIT, [self.hub2]) for c in grp]
            kinds = snap_kinds(sorted(geo.noc), geo.ctrl, geo.streamers, self.hub2, heads, self.one.helpers, pr)
            sems = [int(ttnn.get_global_semaphore_address(s)) for s in self.p1_l1["sems"]]
            ranges = {"hub": (self.base, osh.HUB_BYTES), "act": (self.p1_act, fl.ACT_BYTES), **{f"sem{i}": (a, 4) for i, a in enumerate(sems)}}
            act = layout_fields("ACT", fl.ACT)
            fields = {("CTRL", "hub"): layout_fields("HUB", osh.HUB), ("hub 2", "hub"): layout_fields("QH", qstep.QH, skip=("XI_STRIDE",)),
                      ("streamers", "hub"): layout_fields("QC", qstep.QC), **{(role, "act"): act for role in P1_ROLES}}
            p1_reads = [(w.roles, self.base + w.start, self.base + w.end, w.name) for w in plan.p1_words()]
            read = (lambda d, noc, a, n: bytes(n)) if self._bench.MOCK else qattn.read
            return Snap(geo.device_ids, geo.noc, kinds, ranges, fields, p1_reads, read, self.log)

        def start_writes(self) -> list:
            """OneShot's start write (oneshot.act_start): the ids and GO slots of P_1's activation row, zeros, on every core of the
            route's rectangles of every chip; (chip, NoC x y, address, bytes)."""

            return self._osh.act_start(self.geo, self.p1_act)

        def enter(self, extra_l1=()):
            """The switch from P_1 to P_R (the module's doc).  ``extra_l1``: (name, allocate) of P_R's own L1 tensors, allocated
            here and freed in ``leave``."""

            ttnn, osh, one, mesh, t0 = self._ttnn, self._osh, self.one, self.mesh, time.time()
            if self.inside:
                raise RuntimeError("P_R is already in")
            ttnn.synchronize_device(mesh)  # P_1's launches are done with its L1
            if self.snap is not None and self.snap.before is None:
                self.snap.take()
            rings = None if self._bench.MOCK else self.src.p1_rings()  # before anything resets hub 2
            self.extra_kept = [] if self._bench.MOCK else self.src.extra_rings()  # the MTP draft layer's slot: carried as bytes
            self.p1_hub = ttnn.from_device(one.hub_t) if self.snap is not None else None  # CTRL's hub range as P_1 leaves it: OneShot's constants and P_1's words
            ttnn.deallocate(one.hub_t)  # CTRL's: the all-core tensor takes its address
            self.extra_l1 = tuple(extra_l1)
            self._install_group(rings)
            self.inside = True
            self.log(f"rows_served: switched to P_R in {time.time() - t0:.1f} s: the hub range over every core at {self.base}, P_R's activation rows "
                     f"from {self.act}, P_1's activation tensor at {self.p1_act}")

        def _install_group(self, rings):
            """Acquire the grouped working set after either a single-row step or draft work."""
            import torch
            from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
            from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import plan
            from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import qsa_launch as ql

            ttnn, osh, one, mesh = self._ttnn, self._osh, self.one, self.mesh
            extra_l1 = self.extra_l1
            packed = getattr(self.src, "packed_switch", False) and not self._bench.MOCK
            if packed:
                if not hasattr(self, "image"):
                    from models.demos.blackhole.qwen38_flash_next.persistent.switch_image import SwitchImage

                    image = SwitchImage(self.geo, self.base, osh.HUB_BYTES, self.step.sem_addrs)
                    hub_constants(self, fl, osh, plan, self._qstep, ql, writer=image.write)
                    self.step.reset(writer=image.write)
                    self.reset_rows(False, full=True, writer=image.write)
                    self.image = image
                if getattr(self.src, "device_reset", False):
                    if not hasattr(self, "device_init"):
                        from models.demos.blackhole.qwen38_flash_next.persistent.switch_image import DeviceReset

                        self.device_init = DeviceReset(self.image, self.geo)
                    self.hub_t = self.device_init.allocate(mesh, self.src._backend.timeout, self.step.cos)
                else:
                    self.hub_t = self.image.upload(mesh, self.geo)
            else:
                self.hub_t = self._rop.hub_range(mesh, self.geo, osh.HUB_BYTES)
            if self.hub_t.buffer_address() != self.base:
                raise RuntimeError(f"the all-core hub range at {self.hub_t.buffer_address()}, not CTRL's {self.base}")
            self.proj_t = ttnn.from_torch(torch.zeros((1, 1, 32, osh.PROJ_WIDTH), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                          device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            self.extra = {name: alloc() for name, alloc in extra_l1}
            self.pr.put(one)
            one.proj, one.hub_t, one.hub, one.sems = self.proj_t, self.hub_t, self.base, self.sems
            self.route_kw["v_hub"] = (self.hub_t, self._rop.V_HUB_OFFSET)
            self.route_layout(p1=False)
            if packed:
                ttnn.synchronize_device(mesh)
                for d in self.geo.device_ids:
                    for (noc, address), data in self.image.external.items():
                        self._qstep.write(d, noc, address, data)
            else:
                if not self._bench.MOCK:
                    hub_constants(self, fl, osh, plan, self._qstep, ql)
                self.step.reset()  # the one-row region, S and CTRL's words from a clean start, then the rows layout's
                self.reset_rows(False, full=True)
            if rings is not None:
                for q, ring in enumerate(rings):
                    self.rows.write_ring(q, ring, rows_layout=True, union=True)
            if getattr(self, "extra_kept", None):  # after the resets above: the slots past the twelve, as the switch found them
                self.src.write_extra_rings(self.extra_kept)

        def pause_group(self):
            self._ttnn.synchronize_device(self.mesh)
            rings = [self.rows.ring(q, rows_layout=True, union=True) for q in range(len(self.step.layers))]
            _release_group(self)
            return rings

        def resume_group(self, rings):
            self._ttnn.synchronize_device(self.mesh)
            self.extra_kept = [] if self._bench.MOCK else self.src.extra_rings()  # draft rows ran in the pause: the slot as they left it
            self._install_group(rings)

        def leave(self):
            """The switch from P_R to P_1, the restore program (the module's doc)."""

            from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

            ttnn, osh, one = self._ttnn, self._osh, self.one
            if not self.inside:
                raise RuntimeError("P_R is not in")
            ttnn.synchronize_device(self.mesh)  # P_R's launches are done with the hub range
            kept = getattr(self, "extra_kept", None) or []
            if kept:  # the rows program must have left the slots past its twelve alone; put them back either way, and say if it did not
                now = self.src.extra_rings()
                self.extra_changed = getattr(self, "extra_changed", 0) + int(now != kept)
                if now != kept:
                    self.log(f"rows_served: ring slot(s) {[q for q, _ in kept]} past the decode's twelve changed during P_R; written back as the switch found them")
                    self.src.write_extra_rings(kept)
            _release_group(self)
            hub_t = fl.sharded_l1(self.mesh, [self.geo.ctrl], osh.HUB_BYTES)  # as OneShot allocates it: from zeros
            if hub_t.buffer_address() != self.base:
                raise RuntimeError(f"CTRL's hub range at {hub_t.buffer_address()}, not {self.base}: P_1's launches would not find it")
            snap = self.snap if self.snap is not None and not self.snap.done else None
            if self.snap is not None:
                ttnn.copy_host_to_device_tensor(self.p1_hub, hub_t)
                start = self.start_writes()
                if not self._bench.MOCK:
                    if snap is not None:
                        snap.start_check(start)
                    for d, noc, address, data in start:
                        ttnn.cluster.write_to_core(d, *noc, address, data)
                ttnn.synchronize_device(self.mesh)
            self.proj_t = self.hub_t = self.p1_hub = None
            self.extra = {}
            self.p1.put(one)
            for k, v in self.p1_l1.items():
                setattr(one, k, v)
            one.hub_t = hub_t
            # sharded_l1 uploads zeros to CTRL even at the original address. Wait for
            # that upload before the direct L1 writes, or it can erase ONES and MASK.
            if self.snap is None and not self._bench.MOCK:
                ttnn.synchronize_device(self.mesh)
                one.init_hub_constants()
            self.inside = False
            if snap is not None:
                snap.compare()

        def qsa_launch(self, layer: int, build, P: int, routes: list, report: dict | None = None):
            """QSA layer ``layer``'s launch at R rows (Rig.rows_launch for any QSA layer: its route parts, its index among the
            step's layers, its cache and block keys) and its tensors."""

            from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop
            from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import qsa_launch as ql
            from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import union as runion

            one, R, q = self.one, self.R, list(self.step.layers).index(layer)
            self.route_layout(p1=False)
            parts = []
            for inj, rin, rout, block in routes:
                one.block = block
                parts.append(one.pieces(layer, self.out_rows, inj, rin, rout, ids=runion.ROUTE_IDS, force_ring=True, input_sem=rop.ids().handoff,
                                        input_count=1, uniform="all"))
            qs = ql.build_qsa(self.rows, q, R, P, self.cache, self.keys, self.block_rows, self.out_rows, geo=self.geo, hubs=self.pl.hubs,
                              hub_base=self.base, act=self.act, aggs=self.aggs if build.agg else (), deep=build.deep, xg=build.xg, cuts=build.cuts)
            caps = self.caps.setdefault(build.name, ql.qsa_caps([s["rt"] for s in qs.stream]))
            report = {} if report is None else report
            p1 = (self.base, tuple(self.geo.noc[tuple(self.hub2)])) if build.p1 else None
            prog = ql.program(qs, parts, geo=self.geo, hubs=self.pl.hubs, fab=self.pl.fab, payload=self.payload, caps=caps, deep=build.deep,
                              p1=p1, report=report, **self.route_kw)
            t = one.t[layer]
            ts = [t["f"], t["gamma"], t["w"], self.hub_t, one.proj] + self.rows.tensors(q, self.cache, self.keys, self.block_rows, self.out_rows, union=True)
            return prog, ts + [x for rt in routes for x in rt]

    return ServedRig


def hub_constants(rig, fl, osh, plan, qstep, ql, *, writer=None) -> None:
    """The words P_R reads before it writes them, from zero, and the route hubs' constants, on the chips: the fabric core's
    handoff counts, done word and descriptors; every route hub's five done words and two mailbox words; every streamer's GO and
    ready words of the R activation rows; every route hub's ONES and MASK (rows_program_qsa_probe's Rig does the first two and
    the last; P_1 never wrote the activation rows' words, so they hold what an earlier process left)."""

    import torch

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import rows_program_qsa_probe as rpq

    emit = writer or qstep.write
    geo, base, R = rig.geo, rig.base, rig.R
    ones = np.zeros((4, 16, 16), np.float32)
    ones[:, 0] = 1.0
    mask = np.zeros(1024, np.float32)
    mask[:640] = 1.0
    bf = lambda v: torch.from_numpy(np.ascontiguousarray(v)).bfloat16().view(torch.int16).numpy().tobytes()
    for d in geo.device_ids:
        emit(d, geo.noc[tuple(rig.pl.fab)], base + plan.RF["RF_BASE"], bytes(plan.RF["RF_SLOTS"] - plan.RF["RF_BASE"]))
        for h in rig.pl.hubs:
            for _, address in rpq.hub_words(base):
                emit(d, geo.noc[h], address, bytes(4))
            for off, data in ((osh.HUB["ONES_OFF"], bf(ones)), (osh.HUB["MASK_OFF"], mask.tobytes())):
                for k in range(0, len(data), 4096):
                    emit(d, geo.noc[h], base + off + k, data[k : k + 4096])
        for core in geo.streamers:
            for w in ql.zero_words(rig.act, R):
                emit(d, geo.noc[core], w, bytes(4))


def _gdn_class():
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import rows_program_pair_probe as pp

    class ServedGdn(pp.GdnSide):
        """The pair probe's GDN side for a served GDN layer of any kind (layer 0 without a tail, layer 1 with the projection
        too), its weights the served module's (the conv taps, the constant tiles, the norm)."""

        def __init__(self, rig, layer: int, a, weights):  # noqa: D107 - GdnSide's, without its one kind
            from models.demos.blackhole.qwen38_flash_next.persistent import bench
            from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
            from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
            from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop
            from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import gdn_rows_launch_probe as glp
            from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import rows_program_gdn_probe as rpg
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs

            split = getattr(a, "head_split", pp.GDN_SPLIT)
            self.mesh, self.layer, self.rows, self.head, self.split = rig.mesh, layer, rig.R, "rows", split
            self.variant = dict(pp.GDN_VARIANT)
            self.tile8, self.reduce = a.tile8, a.reduce
            self.opts = rpg.Opts(ids=True, links=True, vhub=True, rebase=True, rect=a.one_rect, union=True)
            self.older = None
            self.form = glp.form_of("rows", split, self.variant)
            self.one = rig.one
            # Setup runs while the single-row strips are still active. Check
            # the grouped strip that will actually run after pr.put().
            kind = rig.pr.kinds[layer]
            if kind != KINDS[layer] or not KINDS[layer][2]:
                raise RuntimeError(f"layer {layer}: grouped kind {kind}, not a GDN layer's {KINDS[layer]}")
            geo = self.geo = rig.geo
            if bench.MOCK:  # the mock's gr_read.noc_map is all zeros (BUILDER-NOTES lesson 12)
                gs.gr_read.noc_map = lambda _mesh: geo.noc
            self.avoid = [rig.hub2]
            self.p1 = rop.placement(geo, 1, self.avoid)
            self.pr = rop.placement(geo, rig.R, self.avoid, split=split)
            if (self.pr.hubs, self.pr.fab) != (rig.pl.hubs, rig.pl.fab):
                raise RuntimeError(f"the GDN launch's hubs {self.pr.hubs} and fabric core {self.pr.fab} are not the QSA launch's")
            if set(map(tuple, rig.aggs)) & set(self.pr.heads):
                raise RuntimeError(f"the QSA launch's aggregators {rig.aggs} are head cores of the GDN launch")
            self.placements = {self.form[:2]: self.pr}
            self.i = rop.ids()
            self.stamps = None
            self.hub_check = (rig.base, rig.base, geo.grid[0] * geo.grid[1])
            self.hub_bytes, self.act_bytes = osh.HUB_BYTES, fl.ACT_BYTES
            self.payload = rig.payload
            self.union_reports = []
            self.taps, self.constants, self.norm = weights

    return ServedGdn


class ServedRows:
    """P_R for the first ``n_layers`` layers on ``src`` (ServedSource or MockSource): ``group`` runs a verify pass, ``commit``
    its commit-all; ``enter`` and ``leave`` are the switches (``group`` enters itself)."""

    def __init__(self, src, a, n_layers: int = LAYERS, log=print):
        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent import bench
        from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
        from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import lead_launch as rlead
        from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import gdn_rows_launch_probe as glp
        from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import rows_program_gdn_probe as rpg
        from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import rows_program_pair_probe as pp
        from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import rows_program_qsa_probe as rpq
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs

        if not 1 <= n_layers <= LAYERS:
            raise ValueError(f"{n_layers} layers: 1 to {LAYERS}")
        self.ttnn, self.bench, self.osh, self.glp, self.pp, self.rpq, self.gs, self.rlead = ttnn, bench, osh, glp, pp, rpq, gs, rlead
        from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import head_rows
        from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import one as rone

        from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as hop

        self.head_rows, self.rone, self.hop = head_rows, rone, hop
        # launch_qkv: layer -> the tensor its launch writes the rows' q|k|v to, kept across groups (a group's rows are committed
        # before the next group's launch); merged: the first GDN launch and a QSA launch as built, the other kind in each merge
        self.qkv_out, self.one_gdn, self.one_qsa = {}, None, None
        self.merged_launches = 0
        rpg.QSA_FORM = "kept"  # the GDN launch's union kernel takes the QSA launch's switches (the pair probe's settings)
        rpg.P1_RESTORE = a.qsa_build.p1
        if getattr(a, "restore_last", False) and not a.qsa_build.p1:
            raise ValueError("restore_last is P_1's restore in the pass's last launch: the build has no restore")
        rpq.runion.RESTORE_LAST = bool(getattr(a, "restore_last", False))  # the route hubs' build, every kind's alike
        gs.HEAD_EARLY = tuple(glp.SERVED_EARLY)
        self.src, self.a, self.R, self.n, self.log = src, a, a.rows, n_layers, log
        self.gdn_layers = [l for l in range(n_layers) if not is_qsa(l)]
        self.qsa_layers = [l for l in range(n_layers) if is_qsa(l)]
        t0 = time.time()
        self.rig = _rig_class()(src, a, n_layers, log)
        ServedGdn = _gdn_class()
        self.sides = {l: ServedGdn(self.rig, l, a, src.gdn_weights(l)) for l in self.gdn_layers}
        self.replay_skip_rout = False  # a timer's replays without the residuals' DRAM copies (skip_rout)
        self.restored = [0, 0]  # restore_last: the launches that restore P_1's words, and those that do not
        self.head_stamps_t = None
        if getattr(a, "head_stamps", False):  # the study build: a page of the five RISCs' 64 words a head core, each chip its own
            words = head_rows.STAMP_RISCS * head_rows.STAMP_WORDS
            self.head_stamps_t = ttnn.from_torch(self._torch().zeros(1, 1, len(self.sides[0].pr.heads), words, dtype=self._torch().int32),
                                                 dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=src.mesh,
                                                 memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(src.mesh))
            for side in self.sides.values():
                side.stamps = self.head_stamps_t
        mesh = src.mesh
        from models.demos.blackhole.qwen38_flash_next.persistent import rows_outer

        outer = getattr(src, "outer", "none")
        self.replay_buffers = None
        # rows_time.parts' two replay switches (in every other run they stay as they are here): a replay copies a GDN layer's
        # q|k|v rows out of the projection tile as the eager pass does, and layer 1's lead launch frees its input rows
        self.replay_qkv, self.replay_keep_rins = True, False
        self.timed_parts = False
        self.trace_warm = False
        self.moving = None
        if getattr(src, "moving_verify", False):
            from models.demos.blackhole.qwen38_flash_next.persistent.moving_verify import MovingVerify

            self.moving = MovingVerify(self)
        self.timed_residues = set()
        fused = getattr(src, "outer_fused", "none")  # rows_outer.fuse: the grouped pieces on P_1's fused programs (opt-in)
        self.ple_rows = rows_outer.PleRows(src, self.R) if outer in ("ple", "both") and fused not in ("ple", "both") else None
        self.final_rows = rows_outer.final_rows if outer in ("final", "both") else None
        self.mixer_rows = None  # with the fused final piece: the packed rows -> the hidden rows (rows_time's pieces call it)
        self.rows_act = None  # with a fused piece: lm_head.RowsAct, whose own L1 region (five rows) lives while P_R is in
        if fused != "none":
            rows_outer.fuse(self, src, outer, fused)
        self.spare_rows = osh.upload_sharded(mesh, self._torch().zeros((1, 1, self.R, 2560)))  # the blocks nothing reads
        self.lead_blocks = osh.upload_sharded(mesh, self._torch().zeros((1, 1, self.R, 2560)))
        self.proj_in = None
        self.recurrent, self.conv, self.cache = {}, {}, {}
        self.convc = {"layers": 0, "host": 0, "failed": ""}  # D4 S4: conv slots committed by the device's count (conv_commit), by the host's slices
        self.pick = {"layers": 0, "sliced": 0, "failed": ""}  # D4 S4: GDN states committed by the device's count (run_pick), by the host's slice
        self.pending, self.position = None, None
        self.binaries, self.rings, self.fits = (glp.Binaries() if bench.MOCK else None), {}, True
        self.topologies = None  # at enter: what each commit checks the kept tensors still are
        log(f"rows_served: P_R for layers 0 to {n_layers - 1} at {self.R} rows on the served build: route hubs {self.rig.pl.hubs}, fabric core "
            f"{self.rig.pl.fab}, hub 2 {self.rig.hub2}, aggregators {self.rig.aggs}, {len(self.sides[0].pr.heads)} head cores; QSA build "
            f"{a.qsa_build.name}; a launch's projection {'from a copy' if a.proj_copy else 'read where its tail writes'}; built in {time.time() - t0:.0f} s")

    @staticmethod
    def _torch():
        import torch

        return torch

    @property
    def inside(self) -> bool:
        return self.rig.inside

    # ---- the switches
    def enter(self) -> None:
        """The switch from P_1 to P_R, and the state P_R works on: the served state's tensors at its position."""

        ttnn, osh, mesh, torch = self.ttnn, self.osh, self.src.mesh, self._torch()
        extra = []
        if self.a.proj_copy:  # a GDN launch reads its projection from a copy, so its tail's projection cannot overwrite it
            extra.append(("proj_in", lambda: ttnn.from_torch(torch.zeros((1, 1, 32, osh.PROJ_WIDTH), dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                                             layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG,
                                                             mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))))
        if self.moving is not None:
            extra.append(("moving_gate", lambda: self.sides[0].replicated(
                torch.zeros(1, 1, 32, self.gs.VALUE_WIDTH), ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)))
        if self.rows_act is not None and self.rows_act.own_rows:  # freed in leave with the rig's: P_1's launches need its L1
            extra.append(("rows_act", self.rows_act.allocate))
        if self.ple_rows is not None:
            self.ple_rows.enter()
        self.rig.enter(extra)
        self.proj_in = self.rig.extra.get("proj_in")
        self.position = self.src.position
        for l in self.gdn_layers:
            self.recurrent[l], self.conv[l] = self.src.gdn_state(l)
        for l in self.qsa_layers:
            self.cache[l] = self.src.qsa_cache(l)
        self.topologies = {k: placements(t) for k, t in self.held().items()}

    def leave(self) -> None:
        """The switch from P_R to P_1, the restore program (the module's doc)."""

        if self.pending is not None:
            raise RuntimeError("the restore program after a group that has not been committed")
        if self.ple_rows is not None:
            self.ple_rows.leave()
        self.rig.leave()
        if self.rows_act is not None:
            self.rows_act.release(deallocate=False)  # the rig freed it
        self.proj_in = None

    # ---- one launch
    def _run(self, prog, ts: list, what: str):
        """One launch under the watchdog (the pair probe's run), every tensor's topology left as it was: the op imputes its
        output's topology from all its inputs (gdn_route keeps OneShot.residual's the same way), and the served code validates
        the topologies of what P_R hands it (the PLE's input, the state)."""

        tensors = self.pp.ring_tensors(ts)
        kept = [(t, t.tensor_topology()) for t in tensors]
        try:
            if getattr(self, "replay_buffers", None) is None or self.trace_warm:
                self.pp.run(self.rig, prog, tensors, self.a.timeout, what, lambda: self.rpq.post_mortem(self.rig))
            else:
                self.ttnn.generic_op(tensors, prog)
        finally:
            for t, topology in kept:
                t.update_tensor_topology(topology)

    def _guard(self):
        if self.replay_buffers is None or self.trace_warm:
            self._guard_trace_boundary()

    def _guard_trace_boundary(self):
        if not self.bench.MOCK:
            self.rpq.stale_guard(self.rig)
            self.rpq.clear_stamps(self.rig, self.rig.pl.hubs, self.rpq.REBASED["STAMP_OFF"])

    def _room(self, side, rep: dict, label: str):
        if (self.replay_buffers is None or self.trace_warm) and not self.pp.room(self.rig, side, rep, label):
            raise DoesNotFit(f"{label}: the launch's buffers do not fit below the lowest L1 tensor (nothing of it launched)")

    def _ring(self, label: str, programs):
        if self.binaries is not None:
            self.fits &= self.glp.ring_report(self.binaries, label, programs, self.rings)

    def _zeros(self, shape):
        return self.osh.upload_sharded(self.src.mesh, self._torch().zeros(shape))

    # ---- the two switches (probe_args)
    @property
    def merged(self) -> bool:
        """One program for every launch: with the switch, and a QSA layer among the layers (else every launch is one already)."""

        return bool(getattr(self.a, "merged", False) and self.qsa_layers)

    @property
    def launch_qkv(self) -> bool:
        return bool(getattr(self.a, "launch_qkv", False))

    def _skips_rout(self, l: int) -> bool:
        """skip_rout: layer l's launch writes no DRAM copy of its rows' residuals: a layer with a tail (1 to 46; layer 0's rows go
        to the PLE and layer 47's to the final mixer), in a pass nobody observes: the moving traces', or a timer's replays that
        ask for it (``replay_skip_rout``).  The next launch reads the hubs' L1 either way."""

        return bool(getattr(self.a, "skip_rout", False) and KINDS[l][0] and self.replay_buffers is not None
                    and (self.moving is not None or self.replay_skip_rout))

    def _restore(self, prog, l: int, lead: bool = False):
        """restore_last: ``prog`` (layer l's launch, or its lead launch) as the pass's last launch, which restores P_1's words,
        or another, which does not (rows_program/one.py's restore_at)."""

        if not getattr(self.a, "restore_last", False):
            return prog
        runion, last = self.rpq.runion, l == self.n - 1 and not lead
        prog, _ = self.rone.restore_at(prog, last, self.rig.pl.hubs[0], runion.KERNEL.name, runion.RESTORE_FLAG, self.hop.A_FLAGS)
        self.restored[0 if last else 1] += 1
        return prog

    def _qkv_dest(self, l: int):
        """Where layer l's launch writes its rows' q|k|v: a replay's own tensor if it names one (rows_time.parts' single layers,
        the replay buffers' fourth entry), else the layer's kept one, [1, 1, 32, 2560] a chip as zeros at first."""

        own = self.replay_buffers[3] if self.replay_buffers is not None and len(self.replay_buffers) > 3 else {}
        if own.get(l) is not None:
            return own[l]
        if l not in self.qkv_out:
            if self.replay_buffers is not None and not self.trace_warm:
                raise RuntimeError(f"layer {l}: the q|k|v tensor is allocated by an eager pass, not inside a replay")
            self.qkv_out[l] = self._zeros((1, 1, 32, 4 * self.pp.QKV))
        return self.qkv_out[l]

    def _merge(self, prog, kind: str, label: str):
        """``prog`` (a launch of ``kind``: "GDN", which a lead launch is too, or "QSA") as a launch of the one program: merged
        with the other kind's launch as built once (rows_program/one.py: the same kernels, buffers and semaphores for every
        kind, a kind's own arguments, zeros on the kernels it does not run).  The order is always GDN, QSA: the program's hash
        takes the kernels' order.  -> the launch, and its chips' programs (for the buffers' room and the ring)."""

        gdn, qsa = (prog, self.one_qsa) if kind == "GDN" else (self.one_gdn, prog)
        if gdn is None or qsa is None:
            raise RuntimeError(f"{label}: the one program needs a GDN and a QSA launch built first")
        outs, chips = self.rone.merge_all([gdn, qsa], self.rone.KINDS)
        k = 0 if kind == "GDN" else 1
        self.merged_launches += 1
        return outs[k], [programs[k] for programs, _ in chips]

    def _qsa_template(self, side, routs, position: int):
        """The first QSA layer's launch, built (not run) on the GDN launch just built: the one program's QSA kind."""

        pp, rig, l = self.pp, self.rig, self.qsa_layers[0]
        routes = [(None, None, routs[r], pp.RowOf(self.spare_rows, r)) for r in range(self.R)]
        pp.share_hub(rig, side, self.a)
        rig.cache, rig.keys = self.cache[l]
        prog, _ = rig.qsa_launch(l, self.a.qsa_build, position, routes, {})
        rig.route_layout(p1=False)
        return prog

    def _gdn(self, l: int, rins, position: int, what: str):
        """Layer l's launches at R rows: its lead first when it leads (on ``rins``, freed after it), then its GDN launch.
        -> the R residual tensors it wrote, and its prefix states and q|k|v rows for the commit."""

        ttnn, pp, rig, side, R = self.ttnn, self.pp, self.rig, self.sides[l], self.R
        side.older = [self.conv[l][s] for s in older_slots(position)]
        prefix, gated = (side.fresh_rows() if self.replay_buffers is None
                         else (self.replay_buffers[1][l], self.replay_buffers[2]))
        routs = ([self._zeros((1, 4, 1, 2560)) for _ in range(R)]
                 if self.replay_buffers is None else self.replay_buffers[0][l])
        blocks = rig.block_rows if is_qsa(l + 1) else self.spare_rows  # the tail before a QSA layer writes its input rows
        skip = self._skips_rout(l)
        routes = [(None, None, None if skip else routs[r], pp.RowOf(blocks, r)) for r in range(R)]
        copy = self.proj_in is not None and KINDS[l][1]  # a launch whose tail writes OneShot.proj reads its own from the copy
        projected = self.proj_in if copy else rig.one.proj
        rig.route_layout(p1=False)
        rep = {}
        dest = self._qkv_dest(l) if self.launch_qkv else None
        with self.head_rows.qkv_out(dest):
            prog, ts, _ = side.rows_launch(projected, None, self.recurrent[l], prefix, gated, routes, report=rep)
        if dest is not None and not any(t is dest for t in ts):
            raise RuntimeError(f"layer {l}: the launch does not take the q|k|v tensor")
        programs = rep["programs"]
        if self.merged:
            if self.one_gdn is None:
                self.one_gdn, self.one_qsa = prog, self._qsa_template(side, routs, position)
            prog, programs = self._merge(prog, "GDN", f"layer {l}")
            rep = {**rep, "cbs": list(programs[0].cbs)}
        prog = self._restore(prog, l)
        self._room(side, rep, f"{what}: layer {l} at {R} rows")
        if l in LEADS:
            lrep = {}
            with self.head_rows.qkv_out(dest):  # the lead launch runs the GDN launch's head binary, idle
                lprog, lts = side.lead_launch((projected, None, self.recurrent[l], prefix, gated), rins,
                                              [pp.RowOf(self.lead_blocks, r) for r in range(R)], report=lrep)
            if self.merged:
                lprog, lprograms = self._merge(lprog, "GDN", f"layer {l}'s lead")
                lrep = {**lrep, "cbs": list(lprograms[0].cbs)}
            lprog = self._restore(lprog, l, lead=True)
            self._room(side, lrep, f"{what}: layer {l}'s lead at {R} rows")
            if self.replay_buffers is None and not self.bench.MOCK:
                rig.zero_proj()
            self._guard()
            self._run(lprog, self.rlead.tensors(rig.one, l, pp.ring_tensors(lts)), f"{what}: layer {l}'s lead at {R} rows")
            self._ring(f"layer {l}'s lead at {R} rows", [pd for _, pd in list(lprog)])
            if self.replay_buffers is None or (l == 1 and self.moving is None and not self.replay_keep_rins):
                for x in rins:
                    ttnn.deallocate(x)
        if self.replay_buffers is None and is_qsa(l + 1) and not self.bench.MOCK:
            rig.put(rig.block_rows, np.zeros((R, 2560), np.float32))  # a row the launch does not write cannot pass
        # layer l's q|k|v rows, before this launch's tail writes the next layer's there (rows_time.parts also times a replay
        # without the copy: nothing of a replay is committed)
        if dest is not None:  # launch_qkv: the launch's head cores write them, and nothing runs between the launches
            qkv = dest
        else:
            qkv = pp.qkv_rows(rig.one.proj, R) if self.replay_buffers is None or self.replay_qkv else None
        if copy:
            ttnn.copy(rig.one.proj, self.proj_in)
        self._guard()
        t = rig.one.t[l]
        self._run(prog, [t["f"], t["gamma"], t["w"], rig.hub_t, rig.one.act_t, rig.one.proj, *ts], f"{what}: layer {l} at {R} rows")
        self._ring(f"layer {l} at {R} rows", programs)
        if self.replay_buffers is None:
            ttnn.deallocate(gated)
        return routs, (prefix, qkv)

    def _qsa(self, l: int, position: int, what: str):
        """QSA layer l's launch at R rows at P = ``position``, on the route hub binary of the GDN launch before it. -> its R
        residuals."""

        pp, rig, R = self.pp, self.rig, self.R
        routs = ([self._zeros((1, 4, 1, 2560)) for _ in range(R)]
                 if self.replay_buffers is None else self.replay_buffers[0][l])
        skip = self._skips_rout(l)
        routes = [(None, None, None if skip else routs[r], pp.RowOf(self.spare_rows, r)) for r in range(R)]
        pp.share_hub(rig, self.sides[l - 1], self.a)
        rig.cache, rig.keys = self.cache[l]
        rep = {}
        prog, ts = rig.qsa_launch(l, self.a.qsa_build, position, routes, rep)
        programs = rep["programs"]
        if self.merged:
            prog, programs = self._merge(prog, "QSA", f"layer {l}")
            rep = {**rep, "cbs": list(programs[0].cbs)}
        prog = self._restore(prog, l)
        self._room(self.sides[l - 1], rep, f"{what}: layer {l} at {R} rows")
        self._guard()
        self._run(prog, ts, f"{what}: layer {l}'s {self.a.qsa_build.name} at {R} rows, P {position}")
        self._ring(f"layer {l} at {R} rows", programs)
        return routs

    def _observe(self, outs: list, routs: list, free: bool = True):
        for r, t in enumerate(routs):
            outs[r].append(self.src.download(t))
            if free:
                self.ttnn.deallocate(t)

    # ---- the harness's two calls
    def group(self, tokens: list[int], position: int, observe: bool = True) -> list[dict]:
        """The verify pass over ``tokens`` at ``position`` (the module's doc, 1 to 6) -> each row's outputs: ``layers`` (its
        observed residuals, [n, WIDTH]; absent without ``observe``) and, with all 48 layers, ``logits``, ``hidden`` and ``final``.
        The state stays as committed; the K|V rows go into the caches, and the PLE's state moves on R tokens (``commit`` puts it
        back to the state after the rows it keeps)."""

        if len(tokens) != self.R:
            raise ValueError(f"a group of {len(tokens)}, not {self.R}")
        self.last_enter_s = 0.0  # the switch into P_R this group paid, waited for (rounds.py --time-rounds takes it out of the verify pass)
        if not self.inside:
            t_enter = time.time()
            self.enter()
            self.ttnn.synchronize_device(self.src.mesh)
            self.last_enter_s = time.time() - t_enter
        if position != self.position:
            raise RuntimeError(f"a group at position {position} on P_R's state at {self.position}")
        if self.pending is not None:
            raise RuntimeError("the group before has not been committed")
        if self.moving is not None:
            if observe or self.n != LAYERS or self.ple_rows is None or self.final_rows is None:
                raise ValueError("moving verification requires --outer both and unobserved full groups")
            return self.moving.group(tokens, position)
        what, t0 = f"group at {position}", time.time()
        outs = [[] for _ in tokens]
        pending = {}
        rins = [self.src.embed(t) for t in tokens]
        last = None
        for l in range(self.n):
            if l == 1:
                if self.ple_rows is not None:
                    rins = self.ple_rows.inject(last, tokens)
                else:
                    self.src.ple_begin(self.R, self.a.ple_rollback, self.a.ple_check)
                    rins = [self.src.ple(t, tok) for t, tok in zip(last, tokens)]
            if is_qsa(l):
                routs = self._qsa(l, position, what)
            else:
                routs, pending[l] = self._gdn(l, rins if l in LEADS else None, position, what)
            keep = (l == 0 and self.n > 1) or l == LAYERS - 1  # layer 0's rows go to the PLE, layer 47's to the final mixer
            if observe:
                self._observe(outs, routs, free=not keep)
            elif not keep:
                for t in routs:
                    self.ttnn.deallocate(t)
            last = routs
        rows = [{"layers": np.stack(o)} if observe else {} for o in outs]
        if self.n == LAYERS:
            results = self.final_rows(self.src, last) if self.final_rows is not None else None
            for r, t in enumerate(last):
                rows[r].update(results[r] if results is not None else self.src.final(t))
                self.ttnn.deallocate(t)
        self.pending = (position, pending)
        repeats = getattr(self.src, "time_verify", 0)
        parts = getattr(self.src, "time_verify_parts", 0)
        if parts and observe and not self.timed_parts:  # once, at the first group: the body's pieces, then the whole body
            from models.demos.blackhole.qwen38_flash_next.persistent import rows_time

            rows_time.parts(self, tokens, position, rows, parts, getattr(self.src, "time_verify_layers", None) or rows_time.PART_LAYERS)
            self.timed_parts = True
            self.timed_residues.add(position % 4)
        if repeats and observe and position % 4 not in self.timed_residues:
            from models.demos.blackhole.qwen38_flash_next.persistent import rows_time

            rows_time.verify(self, tokens, position, rows, repeats)
            self.timed_residues.add(position % 4)
        self.log(f"rows_served: {what} (tokens {list(tokens)}): layers 0 to {self.n - 1} at {self.R} rows"
                 f"{', the final mixer and the LM head' if self.n == LAYERS else ''} in {time.time() - t0:.1f} s")
        return rows

    def commit(self, position: int, n: int, n_tensor=None, accepted=None, conv: bool = False) -> None:
        """The first ``n`` rows of the group at ``position``, 1 <= n <= R (the module's doc), into the served state's tensors; with
        all 48 layers the served state's counters move on n tokens.  ``n_tensor`` (stage D4, S4): a device UINT32 scalar that holds n (the
        device accept's, ``round_accept.DeviceAccept.n``); the QSA layers' commits then take n from it by a device copy into their own
        scalar, with no host write of n.  ``accepted``: the device accept count a = n - 1 as production's FP32 TILE [1, 1, 1, 1] scalar
        (``DeviceAccept.accepted``); each GDN layer's recurrent state is then taken from prefix slot a by production's pick program
        (``ttnn/fused/gdn_rows_scan`` ``run_pick``: data movement, the slot read from the device scalar) in place of the host's slice at
        n - 1.  A pick that throws falls back to the slice for that layer and every later one (``pick``: the counts and the reason).
        ``conv`` (with ``accepted``): each GDN layer's conv slots are written from the pass's q|k|v rows 0 .. a by one program that reads
        the same scalar (``round_accept.conv_commit``), in place of the host's slice and copy a kept row; a refusal falls back in the same
        way (``convc``).  The PLE and the counters still follow the host's ``n``, which must be the same value."""

        ttnn, gs, R = self.ttnn, self.gs, self.R
        if self.pending is None or self.pending[0] != position:
            raise RuntimeError(f"no group at position {position} to commit")
        if not 1 <= n <= R:
            raise ValueError(f"a commit of {n} of {R} rows: 1 to {R}")
        _, pending = self.pending
        dram = ttnn.DRAM_MEMORY_CONFIG
        trace_commit = self.moving is not None and getattr(self.src, "trace_gdn_commit", False)
        if trace_commit:
            if not (conv and accepted is not None and self.launch_qkv):
                raise ValueError("GDN commit trace requires direct QKV and a device accept scalar")
            self.moving.commit_gdn(position, pending, accepted)
        for l in (() if trace_commit else self.gdn_layers):
            prefix, qkv = pending[l]
            picked = False
            if accepted is not None and not self.pick["failed"]:
                try:
                    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_scan

                    kept = self.recurrent[l].tensor_topology()
                    gdn_rows_scan.run_pick(accepted, prefix, self.recurrent[l])
                    self.recurrent[l].update_tensor_topology(kept)  # as it was allocated: the commit's own check compares placements
                    picked = True
                    self.pick["layers"] += 1
                except Exception as e:  # noqa: BLE001  (nothing of a refused program ran: the slice below commits this layer)
                    self.pick["failed"] = f"layer {l} at position {position}: {type(e).__name__}: {str(e)[:300]}"
                    self.log(f"rows_served: the pick program is not used from here on ({self.pick['failed']}); the host's slice commits the GDN states")
            if not picked:
                self.pick["sliced"] += 1
                copy_into(ttnn.slice(prefix, [n - 1, 0, 0, 0], [n, gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM], memory_config=dram), self.recurrent[l],
                          f"layer {l}'s recurrent state")
            conv_done = False
            if conv and accepted is not None and not self.convc["failed"]:
                try:
                    from models.demos.blackhole.qwen38_flash_next.persistent import round_accept

                    round_accept.conv_commit(accepted, qkv, [self.conv[l][conv_slot(position + r)] for r in range(R)],
                                             launch_width=self.pp.QKV if self.launch_qkv else None)
                    conv_done = True
                    self.convc["layers"] += 1
                except Exception as e:  # noqa: BLE001  (the checks and the program's build come before anything is written)
                    self.convc["failed"] = f"layer {l} at position {position}: {type(e).__name__}: {str(e)[:300]}"
                    self.log(f"rows_served: the conv commit program is not used from here on ({self.convc['failed']}); the host's slices commit the conv slots")
            if not conv_done:
                self.convc["host"] += 1
            for r, s in ([] if conv_done else committed_slots(position, n)):
                slot = ttnn.slice(qkv, [0, 0, r, 0], [1, 1, r + 1, self.pp.QKV], memory_config=dram)
                if slot.layout != ttnn.TILE_LAYOUT:  # the conv slots are tiles
                    slot = ttnn.to_layout(slot, ttnn.TILE_LAYOUT)
                copy_into(slot, self.conv[l][s], f"layer {l}'s conv slot {s}")
            if self.moving is None:
                ttnn.deallocate(prefix)
                if qkv is not self.qkv_out.get(l):  # launch_qkv keeps the layer's tensor for the next group
                    ttnn.deallocate(qkv)
        rows = self.rig.rows  # the pair probe's qsa_commit for each QSA layer: QsaRowsCommit with P and n from the device scalars
        if n_tensor is None:
            rows.write_n(n)
        else:  # device to device: QsaRowsCommit reads word 0 of its own scalar, which now is the accept's
            ttnn.copy(n_tensor, rows.n_tensor())
        for l in self.qsa_layers:
            self._run(rows.commit_program(list(self.rig.step.layers).index(l), None, None, union=True),
                      [self.rig.step.position_tensor, rows.n_tensor(), rows.raw_tensor(), self.rig.hub_t], f"layer {l}'s commit at {position}, n {n}")
        if self.ple_rows is not None:
            self.ple_rows.commit(n)
        elif self.n > 1:
            self.src.ple_commit(n)
        self.pending = None
        self.position += n
        if self.n == LAYERS:
            self.src.advance(n)
        drift = [f"{k} {self.topologies[k]} -> {v}" for k, v in ((k, placements(t)) for k, t in self.held().items()) if v != self.topologies[k]]
        if drift:
            raise RuntimeError(f"rows_served: after the commit at {position} a kept tensor's topology changed: {'; '.join(drift)}")

    def held(self) -> dict:
        """The tensors P_R keeps across groups, by name (their topology must not drift: the served code validates it)."""

        rig, out = self.rig, {}
        for l in self.gdn_layers:
            out[f"layer {l}'s state"] = self.recurrent[l]
            out.update({f"layer {l}'s conv slot {s}": t for s, t in enumerate(self.conv[l])})
        for l in self.qsa_layers:
            out[f"layer {l}'s cache"], out[f"layer {l}'s block keys"] = self.cache[l]
        out.update({"the QSA layers' input rows": rig.block_rows, "the spare rows": self.spare_rows, "the lead's rows": self.lead_blocks,
                    "the projection": rig.one.proj, "the QSA output rows": rig.out_rows})
        return out


def replay_without_routs(rows: ServedRows, position: int) -> int:
    """The mock's build of a pass as a timer's replay with skip_rout: every layer's launch again on replay buffers, the
    layers with a tail without their residuals' DRAM copies.  -> the layers that skipped."""

    ttnn, R = rows.ttnn, rows.R
    outputs = [[rows._zeros((1, 4, 1, 2560)) for _ in range(R)] for _ in range(rows.n)]
    prefix = {l: rows.pending[1][l][0] for l in rows.gdn_layers}
    spare, gated = rows.sides[0].fresh_rows()
    ttnn.deallocate(spare)
    rins = [rows.src.embed(1) for _ in range(R)]
    rows.replay_buffers, rows.replay_skip_rout, rows.replay_keep_rins, rows.replay_qkv = (outputs, prefix, gated), True, True, False
    skipped = 0
    try:
        for l in range(rows.n):
            skipped += rows._skips_rout(l)
            if is_qsa(l):
                rows._qsa(l, position, "replay")
            else:
                rows._gdn(l, rins if l in LEADS else None, position, "replay")
    finally:
        rows.replay_buffers, rows.replay_skip_rout, rows.replay_keep_rins, rows.replay_qkv = None, False, False, True
        for t in [gated, *rins, *(t for group in outputs for t in group)]:
            ttnn.deallocate(t)
    return skipped


def p1_objects_back(rows: ServedRows) -> list[str]:
    """After ``leave``: what of OneShot is not P_1's own object again (empty when the restore is complete)."""

    one, rig, bad = rows.rig.one, rows.rig, []
    for k, v in rig.p1.attrs.items():
        if getattr(one, k) is not v:
            bad.append(k)
    bad += [f"layer {l}'s strip" for l, f in rig.p1.strips.items() if one.t[l]["f"] is not f]
    bad += [f"lead {l}'s strip" for l, f in rig.p1.lead_strips.items() if one.lead_t[l]["f"] is not f]
    bad += [k for k, v in rig.p1_l1.items() if getattr(one, k) is not v]
    if one.hub_t.buffer_address() != rig.base:
        bad.append("hub_t's address")
    return bad


def main(argv=None) -> int:
    """The mock's build of four groups and their commits, with a switch to P_1 and back after the second (the module's doc)."""

    ap = argparse.ArgumentParser(description="P_R on a stand-in of the served build, on the mock")
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--layers", type=int, default=LAYERS, help="the first this-many layers (48: and the final mixer and the LM head)")
    ap.add_argument("--position", type=int, default=17, help="the first group's position")
    ap.add_argument("--capacity", type=int, default=1088)
    ap.add_argument("--proj-copy", action="store_true")
    ap.add_argument("--groups", type=int, default=4, help="groups and commits in a row (four: a state a group leaves reaches two groups on)")
    ap.add_argument("--accepts", default="", help="the rows each group's commit keeps, one value a group, cycled (1 to R each; default: all R)")
    ap.add_argument("--ple-rollback", default="window", choices=("window", "snap"), help="how a commit of fewer rows gets the PLE's state back")
    ap.add_argument("--ple-check", action="store_true", help="snapshots beside the window mode, compared after every commit (the mock reads zeros)")
    ap.add_argument("--helpers", type=int, default=40, help="P_1's helpers, as the served build places them (0: none)")
    ap.add_argument("--snap", action="store_true", help="P_1's L1 ranges across the first switch and back (the module's doc; zeros on the mock)")
    ap.add_argument("--one-program", action="store_true", help="every launch of a pass a launch of one program (probe_args' merged)")
    ap.add_argument("--launch-qkv", action="store_true", help="the GDN launches write the rows' q|k|v themselves (probe_args' launch_qkv)")
    ap.add_argument("--skip-rout", action="store_true", help="probe_args' skip_rout; here every second group is built as an unobserved pass")
    ap.add_argument("--restore-last", action="store_true", help="probe_args' restore_last")
    ap.add_argument("--qsa-three-rects", action="store_true", help="probe_args' qsa_three_rects")
    ap.add_argument("--head-split", type=int, default=4, choices=(2, 4), help="probe_args' head_split")
    ap.add_argument("--head-stamps", action="store_true", help="probe_args' head_stamps (the study build)")
    a = ap.parse_args(argv)
    from models.demos.blackhole.qwen38_flash_next.persistent import bench
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import rows_program_pair_probe as pp

    if not bench.MOCK:
        sys.exit("rows_served's main is the mock's build; on the chips rows_full.py runs P_R")
    bench.require_clone_ttnn()
    pp.clear_kernels()
    mesh = osh.open_mesh()
    try:
        t0 = time.time()
        src = MockSource(mesh, a.capacity, a.position, a.layers, a.helpers)
        print(f"rows_served: the stand-in for layers 0 to {a.layers - 1} built in {time.time() - t0:.0f} s", flush=True)
        rows = ServedRows(src, probe_args(a.rows, 120.0, a.proj_copy, a.snap, a.ple_rollback, a.ple_check, merged=a.one_program,
                                          launch_qkv=a.launch_qkv, skip_rout=a.skip_rout, restore_last=a.restore_last,
                                          qsa_three_rects=a.qsa_three_rects, head_split=a.head_split, head_stamps=a.head_stamps), a.layers)
        accepts = [int(v) for v in a.accepts.split(",") if v] or [a.rows]
        if not all(1 <= v <= a.rows for v in accepts):
            sys.exit(f"--accepts {a.accepts}: each value 1 to {a.rows}")
        p = a.position
        for g in range(a.groups):
            n = accepts[g % len(accepts)]
            if g == 2 and a.layers == LAYERS:  # the restore program and the switch back, as a one-row tail or --switch runs them
                rows.leave()
                bad = p1_objects_back(rows)
                if bad:
                    print(f"rows_served: after the restore, not P_1's own: {bad}", flush=True)
                    return 4
                print("rows_served: switched to P_1: every one of OneShot's swapped objects is P_1's own again", flush=True)
            out = rows.group([1] * a.rows, p)
            if a.skip_rout and g % 2:  # the pass again as a timer replays it, without the residuals' DRAM copies (built, not checked)
                skipped = replay_without_routs(rows, p)
                print(f"rows_served: group {g}: built again without {skipped} layers' residual copies", flush=True)
            if [o["layers"].shape for o in out] != [(a.layers, WIDTH)] * a.rows or (a.layers == LAYERS and not all("logits" in o for o in out)):
                print(f"rows_served: group {g}: observed {[o['layers'].shape for o in out]}, keys {[sorted(o) for o in out]}", flush=True)
                return 4
            rows.commit(p, n)
            print(f"rows_served: group {g} at {p} built and committed {n} of {a.rows} rows", flush=True)
            p += n
        rows.leave()
        if a.restore_last:
            print(f"rows_served: P_1's restore in {rows.restored[0]} launches (a pass's last) and not in {rows.restored[1]}", flush=True)
        if a.one_program or a.launch_qkv:
            entries = getattr(mesh, "num_program_cache_entries", None)
            print(f"rows_served: one program {'on' if rows.merged else 'off'} ({rows.merged_launches} launches merged), the launches' own "
                  f"q|k|v {'on' if rows.launch_qkv else 'off'} ({len(rows.qkv_out)} layers' tensors); the program cache holds "
                  f"{entries() if entries else '?'} entries", flush=True)
        if not rows.fits:
            print("rows_served: a launch's kernel-config ring is over the buffer (the ring lines above)", flush=True)
            return 4
        print("rows_served: built", flush=True)
        return 0
    except DoesNotFit as e:
        print(f"rows_served: {e}", flush=True)
        return 4
    finally:
        osh.close_mesh(mesh)


if __name__ == "__main__":
    sys.exit(main())
