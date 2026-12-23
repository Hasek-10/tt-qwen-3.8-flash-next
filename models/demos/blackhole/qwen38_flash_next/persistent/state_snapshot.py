# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A decode state on disk: ``full.py --save-state DIR`` after a fill, ``--load-state DIR`` in place of one.

A test of one hypothesis on the chips is almost all setup, and most of the setup is the untraced fill that brings the state to
the position where the measurement starts (51 tokens: about 20 s; 8,192 tokens: most of an hour).  A snapshot holds what a
decode step at position P depends on, so a later process, or a later variant of the same process, starts at P.

What the state is (found by reading ``ttnn/model.py``, ``ttnn/layer.py``, ``ttnn/gdn.py``, ``ttnn/qsa.py``, ``ttnn/ple.py`` and the
launches: ``qstep.py``, ``gdn_route.py``, ``lead.py``, ``oneshot.py``, ``ple_row.py``, ``draft_room.py``, ``rows_served.py``):

  * the model state's position and every layer state's position (host integers);
  * a GDN layer (36 of 48): the recurrent state (FP32 ``[1, 12, 128, 128]`` a chip), the four slots of the convolution ring
    (BF16 a chip) and the ring's phase (a host integer, the position modulo 4).  The fused GDN launch (``gdn_route``) reads and
    writes these same tensors; it keeps no state of its own;
  * the PLE (layer 1): nine convolution rows (BF16 a chip) and the host's token context (the last two token ids);
  * a QSA layer (12 of 48): the K|V cache (BF16 ROW_MAJOR ``[1, 1, allocated, 512]`` a chip), the block keys (BF16 TILE
    ``[1, 1, allocated / 4, 128]`` on every chip), the host counters (next position, complete blocks, rows of the open block),
    and the open block's raw index keys.  Today's attention keeps those in a tensor (``raw_index_tail``) and the K|V rows of
    the current 32-row tile in a staging tensor; the QSA launch keeps the raw keys in the QSA hub's L1 (``qstep.QH["RING"]``,
    4,096 bytes a layer a chip) and writes K|V rows straight into the cache.

What is not state: the residual, block, projection and activation tensors and every other L1 region of the launches are
rewritten inside a step before they are read; the QSA launch's own position scalar is rewritten by the host before a
token's launches (``QsaStep.write_position``; a restore forgets what was written); weights and the RoPE table are constants.
The launch counters (``OneShot.launches`` and the like) are diagnostics.  One thing is neither: the lead launches fall back
to today's read until the first GDN launch of the process has run (``lead.LeadTail.ready``), and that read has other low
bits.  A process that loads a snapshot therefore runs one warm-up step before the restore (``full.py`` does), as the run
that made the snapshot ran its first token.

Only the filled part of the QSA caches is saved: rows below the position rounded up to 32 (blocks: to 32), plus a margin of
32 that must be zero.  That is enough when nothing at or beyond the position has been written since the caches were
allocated zeroed, which holds after a teacher-forced fill (today's attention writes whole 32-row tiles whose rows beyond
the position are the zero staging rows; the launch writes one row a token).  A restore starts from ``model.reset_state``
(a fresh, zeroed state) and writes the saved part.  A snapshot taken after a rolled-back branch would not be covered;
the zero check refuses the common case of it.

Two forms of the open block: a snapshot made with the QSA launches on ("launch") holds the hub's rings; one made on
today's attention ("today") is taken at a block boundary, where there is no open block.  ``check_forms`` says which
restores are possible.

The device work goes through an adapter (``TtnnOps``; a fake in ``test_state_snapshot.py``), as ``draft_room.DraftRoom``'s.
Nothing here imports ttnn when the module is imported."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

VERSION = 1
MANIFEST = "manifest.json"
RINGS = "rings.bin"
TILE_ROWS = 32  # today's K|V write (qsa.CACHE_WRITE_ROWS) and a tile of block keys
MARGIN = 32  # rows (blocks) saved beyond the filled part: they must be zero
RING_BYTES = 4096  # a QSA layer's ring in the QSA hub's L1, a chip (qstep.QH: RING + q * 4096)
BLOCK = 4  # tokens a block (qsa.COMPRESS_RATIO)


class Refused(RuntimeError):
    """A snapshot that cannot be made, or one that does not fit the state it is asked to restore."""


# ------------------------------------------------------------------------------------------------ what an option changes
# serving.install.Options' fields by what they mean for a snapshot.
#   bits    the arithmetic of a step, so the state's values: a snapshot is another build's state when one differs (refused
#           unless ``ignore`` names "bits")
#   output  the logits a step returns, not the state it leaves: a snapshot is shared; the arrays may differ
#   speed   where and when the same arithmetic runs: a snapshot is shared
# Nothing among the options changes a state tensor's shape: that is ``--allocated-context`` (the model's build), which is
# always refused.  The form of the open block (above) follows from ``launches`` and ``qsa`` and is checked on its own.
# The classes are the harness's own statements (``full.py --help``, README.md "How it is checked", NOTES 25 and 27): every
# switch of the validated build but the lead launches was admitted bit for bit; the six switches after it (tight rects,
# hoist, pair, relay, pack, tail projection) were bit-equal together on 2026-12-22 (the opt76 run).  Where the help says
# "bitwise if the block probe says so" or nothing, the class is "bits".
BITS, OUTPUT, SPEED = "bits", "output", "speed"
OPTION_CLASS: dict[str, str] = {
    "launches": BITS, "tail": BITS, "proj": BITS, "outproj": BITS, "fixed": BITS, "qsa": BITS, "lead_tail": BITS,
    "fuse_gdn_row_sfpu": BITS,  # 0 and 2 are bit-equal (NOTES 25b): canonical() folds them; 4 and 8 are not known to be
    "fuse_gdn_norms_rne": BITS, "fuse_gdn_norms_trunc": BITS, "fuse_gdn_norms_half": BITS, "fuse_gdn_early": BITS,
    "lm_head": OUTPUT, "lm_head_blocks": OUTPUT,
    "f_depth": SPEED, "expert_fidelity": SPEED, "qsa_check": SPEED, "qsa_three_rects": SPEED, "qsa_tight_rects": SPEED,
    "qsa_tail_proj": SPEED, "qsa_pack": SPEED, "qsa_relay": SPEED, "ple_pair": SPEED, "ple_hoist": SPEED, "ple_fold_stats": SPEED, "ple_fold_norms": SPEED, "fuse": SPEED,
    "fuse_hold": SPEED, "fuse_gdn": SPEED, "ple_proj": SPEED, "ple_full_row": SPEED, "fuse_gdn_split": SPEED,
    "fuse_gdn_row_ops": SPEED, "fuse_gdn_packed": SPEED, "fuse_gdn_packed_taps": SPEED, "fuse_gdn_gates_first": SPEED,
    "fuse_gdn_rec_merged": SPEED, "fuse_gdn_norms_paired": SPEED, "fuse_gdn_fast_reads": SPEED, "fuse_gdn_out_hub": SPEED,
    "skip_rout": SPEED, "one_program": SPEED, "split_links": SPEED, "ple_gate_rows": SPEED, "helpers": SPEED,
    "fuse_gdn_uniform": SPEED, "hub_blocks": SPEED, "fuse_gdn_pairs": SPEED, "fuse_gdn_hold": SPEED, "one_rect": SPEED,
    # wt/one81's hub switches move a token, a copy or a write and change no value; they are "speed" by construction and not
    # yet by a run: a variant session with a reference (try81.fish) is their check
    "state_trid": SPEED,
    "share_conv": SPEED,
    "qk_first": SPEED,
    "head_ready": SPEED,
    "release_reads": SPEED,
    "qsa_prefetch_out": SPEED,
    "qsa_local_list": SPEED,
    "pack_gdn": SPEED, "pack_tail": SPEED, "early_gu": SPEED, "hub_tail_early": SPEED, "hub_no_keep": SPEED, "qsa_out_relay": SPEED, "edge_stamps": SPEED,
    "chain_log": SPEED,  # a diagnostic: sums in words of the route hub's L1 that nothing else reads
}
# The environment a snapshot records.  The first group chooses kernels or arithmetic (refused when it differs, with "bits");
# the position's source is the same arithmetic.
ENV_BITS = ("QWEN38_FUSED", "QWEN38_FUSED_OFF", "QWEN38_HARDWARE_MODE", "QWEN38_GDN_EARLY", "QWEN38_GDN_PACKED_TAPS")
ENV_SPEED = ("QWEN38_QSA_POS",)
IGNORABLE = ("commit", "bits")


def canonical(options: dict) -> dict:
    """``options`` with the values that are known to be the same arithmetic folded together."""

    out = dict(options)
    if out.get("fuse_gdn_row_sfpu") == 2:
        out["fuse_gdn_row_sfpu"] = 0
    return out


def option_differences(saved: dict, now: dict) -> dict[str, list[str]]:
    """The options that differ between a snapshot's build and this one, by class ("unclassified": a switch newer than
    ``OPTION_CLASS``; whether it keeps the bits is what a run with it tests)."""

    a, b = canonical(saved), canonical(now)
    out: dict[str, list[str]] = {}
    for name in sorted(set(a) | set(b)):
        if a.get(name) != b.get(name):
            out.setdefault(OPTION_CLASS.get(name, "unclassified"), []).append(f"{name}: {saved.get(name)!r} -> {now.get(name)!r}")
    return out


def qsa_form(built: Any) -> str:
    """"launch" when the QSA layers' attention is the launch right now (its hook is in and enabled), "today" otherwise."""

    step = getattr(built, "step", None)
    return "launch" if step is not None and getattr(step, "enabled", False) else "today"


def check_forms(saved: str, now: str, position: int) -> str | None:
    """None if a snapshot of form ``saved`` at ``position`` can be restored into a build whose QSA attention is ``now``;
    otherwise why not."""

    if position % BLOCK == 0:
        if now == "today" and saved == "launch" and position % TILE_ROWS:
            return (f"a snapshot made on the QSA launches at position {position} holds no K|V staging rows, which today's "
                    f"attention needs inside a {TILE_ROWS}-row tile (a multiple of {TILE_ROWS} has none)")
        return None
    if saved == "launch" and now == "launch":
        return None
    return (f"position {position} is inside a block: the open block's raw keys are in the QSA hub's rings ({saved!r} snapshot), "
            f"which only a build with the QSA launches enabled ({now!r} now) can take")


def ceil_to(value: int, step: int) -> int:
    return -(-int(value) // step) * step


def code_identity(root: str | os.PathLike | None = None) -> dict:
    """The checkout's commit and whether the package's tracked files differ from it."""

    root = str(root or os.environ.get("TT_METAL_HOME") or Path(__file__).resolve().parents[5])

    def git(*args):
        try:
            return subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    package = str(Path(__file__).resolve().parent.parent)
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no", "--", package))}


def ids_digest(ids, position: int) -> str:
    """The tokens a state at ``position`` was made from."""

    return hashlib.sha256(",".join(str(int(v)) for v in list(ids)[:position]).encode()).hexdigest()


def made_with(*, options: Any, allocated_context: int, context: int, corpus_item: str = "", path: str = "hybrid",
              environ: dict | None = None, identity: dict | None = None) -> dict:
    """What a snapshot records of its build, and what a restore compares with its own (``Snapshot.check``)."""

    env = os.environ if environ is None else environ
    opts = dataclasses.asdict(options) if dataclasses.is_dataclass(options) else dict(options)
    return {**(code_identity() if identity is None else identity), "path": path, "options": opts,
            "allocated_context": int(allocated_context), "context": int(context), "corpus_item": corpus_item,
            "env": {name: env.get(name, "") for name in (*ENV_BITS, *ENV_SPEED)}}


# ------------------------------------------------------------------------------------------------ the state's parts
def is_qsa(attention: Any) -> bool:
    return hasattr(attention, "packed_kv_cache")


def is_gdn(attention: Any) -> bool:
    return hasattr(attention, "recurrent")


def parts(state: Any) -> list[tuple[str, Any]]:
    """Every whole tensor of ``state`` a snapshot holds, by name.  The QSA caches are not among them (``save`` takes
    their filled part)."""

    out = []
    for index, layer in enumerate(state.layers):
        attention = layer.attention
        if is_gdn(attention):
            out.append((f"L{index:02d}.gdn.recurrent", attention.recurrent))
            out += [(f"L{index:02d}.gdn.conv{i}", t) for i, t in enumerate(attention.conv)]
        elif not is_qsa(attention):
            raise Refused(f"layer {index}: an attention state that is neither a GDN state nor a QSA state ({type(attention).__name__})")
        if getattr(layer, "ple", None) is not None:
            out += [(f"L{index:02d}.ple.conv{i}", t) for i, t in enumerate(layer.ple.conv)]
    return out


def layer_kinds(state: Any) -> list[str]:
    return ["qsa" if is_qsa(layer.attention) else "gdn" for layer in state.layers]


def host_facts(state: Any, ops: Any) -> dict:
    """The host's part of ``state``: the positions, the conv phases, the QSA counters and the PLE's token context."""

    layers = []
    for layer in state.layers:
        attention, rec = layer.attention, {"position": int(layer.position)}
        if is_qsa(attention):
            rec.update(next_position=int(attention.next_position), compressed_blocks=int(attention.compressed_blocks),
                       raw_tail_count=int(attention.raw_tail_count), raw_tail_tensor=attention.raw_index_tail is not None)
        else:
            rec["conv_phase"] = int(attention.conv_phase)
        if getattr(layer, "ple", None) is not None:
            rec["token_context"] = ops.context_list(layer.ple.token_context)
        layers.append(rec)
    return {"position": int(state.position), "layers": layers}


def require_consistent(facts: dict, form: str) -> None:
    """A state between two steps: every layer at the model's position, the ring phases and the QSA counters with it."""

    position = facts["position"]
    for index, rec in enumerate(facts["layers"]):
        if rec["position"] != position:
            raise Refused(f"layer {index} is at position {rec['position']}, the model at {position}: the state is inside a step")
        if "conv_phase" in rec and rec["conv_phase"] != position % BLOCK:
            raise Refused(f"layer {index}: the conv ring's phase {rec['conv_phase']} is not position {position} modulo {BLOCK}")
        if "next_position" in rec:
            if (rec["next_position"], rec["compressed_blocks"], rec["raw_tail_count"]) != (position, position // BLOCK, position % BLOCK):
                raise Refused(f"layer {index}: the QSA counters {rec['next_position']}/{rec['compressed_blocks']}/{rec['raw_tail_count']} "
                              f"are not position {position}'s")
            if form == "launch" and rec["raw_tail_tensor"]:
                raise Refused(f"layer {index}: today's raw-key tensor on a state of the QSA launches")
    if form == "today" and position % BLOCK:
        raise Refused(f"today's attention at position {position}, inside a block: its open block's raw keys are a tensor this "
                      f"snapshot does not carry; save at a multiple of {BLOCK} (and of {TILE_ROWS} to restore on today's attention)")


def _digest(shards: list[bytes]) -> str:
    h = hashlib.sha256()
    for data in shards:
        h.update(len(data).to_bytes(8, "little"))
        h.update(data)
    return h.hexdigest()


def _zero_from(shards: list[bytes], rows: int, first: int) -> bool:
    """Whether rows ``first`` on of every shard (``rows`` rows each) are zero bytes."""

    for data in shards:
        width = len(data) // rows
        if any(data[first * width:]):
            return False
    return True


def qsa_caches(state: Any, position: int) -> list[tuple[int, str, Any, int]]:
    """Every QSA layer's two caches: (layer, "kv" or "keys", the tensor, its filled rows at ``position``)."""

    out = []
    for index, layer in enumerate(state.layers):
        if is_qsa(layer.attention):
            out.append((index, "kv", layer.attention.packed_kv_cache, position))
            out.append((index, "keys", layer.attention.compressed_index_cache, position // BLOCK))
    return out


# ------------------------------------------------------------------------------------------------ save
def save(directory: str | os.PathLike, *, state: Any, built: Any, ops: Any, made: dict, ids, log: Callable[[str], None] = print) -> dict:
    """``state`` (between two steps) into ``directory`` (made here; an existing one is refused).  -> the manifest."""

    t0 = time.time()
    directory = Path(directory)
    if directory.exists():
        raise Refused(f"{directory} exists: a snapshot is written into a new directory")
    form = qsa_form(built)
    facts = host_facts(state, ops)
    require_consistent(facts, form)
    position = facts["position"]
    if position > len(list(ids)):
        raise Refused(f"position {position} is beyond the {len(list(ids))} tokens the state is said to be made from")
    tmp = directory.with_name(directory.name + f".tmp-{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    entries, total = [], 0
    try:
        ops.sync()

        def put(name: str, host, kind: str, **more) -> None:
            nonlocal total
            shards = ops.shard_bytes(host)
            ops.dump(tmp / f"{name}.tensorbin", host)
            entry = {"name": name, "kind": kind, **ops.describe(host), "sha256": _digest(shards), "values_bytes": sum(map(len, shards)),
                     "file_bytes": (tmp / f"{name}.tensorbin").stat().st_size, **more}
            total += entry["file_bytes"]
            entries.append(entry)

        for name, tensor in parts(state):
            put(name, ops.download(tensor), "tensor")
        for index, label, cache, filled in qsa_caches(state, position):
            allocated = ops.rows(cache)
            rows = min(allocated, ceil_to(filled, TILE_ROWS) + MARGIN)
            part = ops.slice_rows(cache, rows)
            try:
                host = ops.download(part)
            finally:
                ops.free(part)
            if not _zero_from(ops.shard_bytes(host), rows, filled):
                raise Refused(f"layer {index}: the {label} cache holds values at or beyond row {filled} (position {position}): something "
                              "wrote past the position (a rolled-back branch?), and a snapshot of the filled part would not be the state")
            put(f"L{index:02d}.qsa.{label}", host, label, rows=rows, filled=filled, allocated=allocated)
        if form == "today":
            for index, layer in enumerate(state.layers):
                if is_qsa(layer.attention):
                    put(f"L{index:02d}.qsa.staging", ops.download(layer.attention.kv_staging), "staging")
        rings = ops.read_rings(built.step) if form == "launch" else None
        ring_facts = None
        if rings is not None:
            if any(len(data) != RING_BYTES for per_chip in rings for data in per_chip):
                raise Refused(f"a QSA ring is not {RING_BYTES} bytes")
            flat = b"".join(data for per_chip in rings for data in per_chip)
            (tmp / RINGS).write_bytes(flat)
            ring_facts = {"layers": len(rings), "chips": len(rings[0]) if rings else 0, "sha256": hashlib.sha256(flat).hexdigest()}
            total += len(flat)
        elif form == "launch" and position % BLOCK:
            raise Refused(f"position {position} is inside a block and the QSA hub's rings cannot be read here (the mock cluster)")
        manifest = {"version": VERSION, "made": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "made_with": made, "qsa_form": form,
                    "position": position, "ids_sha256": ids_digest(ids, position), "layer_kinds": layer_kinds(state), "host": facts,
                    "rings": ring_facts, "tensors": entries, "bytes": total}
        (tmp / MANIFEST).write_text(json.dumps(manifest, indent=1))
        os.replace(tmp, directory)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    log(f"== state saved: position {position}, {len(entries)} tensors, {'the rings of ' + str(ring_facts['layers']) + ' QSA layers, ' if ring_facts else ''}"
        f"{total / 2**20:.1f} MiB in {directory} ({form} form), {time.time() - t0:.1f} s")
    return manifest


# ------------------------------------------------------------------------------------------------ load and restore
class Snapshot:
    """A snapshot directory, opened: the manifest, checked for its version and its files."""

    def __init__(self, directory: str | os.PathLike):
        self.directory = Path(directory)
        path = self.directory / MANIFEST
        if not path.is_file():
            raise Refused(f"{self.directory} holds no snapshot ({MANIFEST} is missing)")
        self.manifest = m = json.loads(path.read_text())
        if m.get("version") != VERSION:
            raise Refused(f"{self.directory} is a version {m.get('version')} snapshot; this code reads version {VERSION}")
        for entry in m["tensors"]:
            f = self.directory / f"{entry['name']}.tensorbin"
            if not f.is_file() or f.stat().st_size != entry["file_bytes"]:
                raise Refused(f"{f} is missing or is not the {entry['file_bytes']} bytes the manifest records")
        if m["rings"] is not None:
            f = self.directory / RINGS
            if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != m["rings"]["sha256"]:
                raise Refused(f"{f} is missing or is not the rings the manifest records")
        self.position, self.form = int(m["position"]), m["qsa_form"]
        self.entries = {entry["name"]: entry for entry in m["tensors"]}
        self._hosts: dict[str, Any] = {}

    def rings(self) -> list[list[bytes]] | None:
        r = self.manifest["rings"]
        if r is None:
            return None
        flat = (self.directory / RINGS).read_bytes()
        return [[flat[(q * r["chips"] + c) * RING_BYTES:(q * r["chips"] + c + 1) * RING_BYTES] for c in range(r["chips"])] for q in range(r["layers"])]

    def host(self, name: str, ops: Any):
        """The entry's host tensor, read once and checked against the manifest's hash."""

        if name not in self._hosts:
            entry = self.entries[name]
            host = ops.load(self.directory / f"{name}.tensorbin")
            if _digest(ops.shard_bytes(host)) != entry["sha256"]:
                raise Refused(f"{name}: the file's values are not the ones the manifest records")
            self._hosts[name] = host
        return self._hosts[name]

    def check(self, now: dict, ids, form_now: str, ignore=()) -> list[str]:
        """Whether this snapshot is a state of the build ``now`` (``made_with``) on the tokens ``ids``.  -> notes for the
        log (what differs and is shared).  Raises ``Refused`` with every reason at once."""

        unknown = [name for name in ignore if name not in IGNORABLE]
        if unknown:
            raise Refused(f"--state-ignore takes {IGNORABLE}, not {unknown}")
        m, was = self.manifest, self.manifest["made_with"]
        why, notes = [], []
        for name in ("allocated_context", "path"):
            if was[name] != now[name]:
                why.append(f"{name} was {was[name]!r}, is {now[name]!r} (the state tensors' shapes or the model itself)")
        if (was.get("corpus_item") or "") != (now.get("corpus_item") or ""):
            why.append(f"the corpus item was {was.get('corpus_item')!r}, is {now.get('corpus_item')!r}")
        if self.position > len(list(ids)) or ids_digest(ids, self.position) != m["ids_sha256"]:
            why.append(f"the first {self.position} tokens of this run are not the tokens the snapshot was made from")
        forms = check_forms(self.form, form_now, self.position)
        if forms:
            why.append(forms)
        if was["commit"] != now["commit"]:
            text = f"the commit was {was['commit'][:10]}, is {now['commit'][:10]}"
            (notes if "commit" in ignore else why).append(text + ("" if "commit" in ignore else " (--state-ignore commit to load it anyway)"))
        if was.get("dirty") or now.get("dirty"):
            notes.append(f"uncommitted changes in the package: when saved {bool(was.get('dirty'))}, now {bool(now.get('dirty'))} (not compared)")
        diff = option_differences(was["options"], now["options"])
        env_bits = [f"{name}: {was['env'].get(name, '')!r} -> {now['env'].get(name, '')!r}" for name in ENV_BITS
                    if was["env"].get(name, "") != now["env"].get(name, "")]
        bits = diff.pop(BITS, []) + env_bits
        if bits:
            text = "options that change the state's bits differ: " + "; ".join(bits)
            (notes if "bits" in ignore else why).append(text + ("" if "bits" in ignore else " (--state-ignore bits to start from the other build's state)"))
        for cls, text in ((SPEED, "speed switches differ (the snapshot is shared)"), (OUTPUT, "switches of the logits alone differ (the state is shared)"),
                          ("unclassified", "switches this module does not classify differ (bit equality is what the run tests)")):
            if diff.get(cls):
                notes.append(f"{text}: " + "; ".join(diff[cls]))
        env_speed = [f"{name}: {was['env'].get(name, '')!r} -> {now['env'].get(name, '')!r}" for name in ENV_SPEED
                     if was["env"].get(name, "") != now["env"].get(name, "")]
        if env_speed:
            notes.append("environment that keeps the arithmetic differs: " + "; ".join(env_speed))
        if why:
            raise Refused(f"the snapshot in {self.directory} is refused: " + "; ".join(why))
        return notes

    def check_tensors(self, state: Any, ops: Any) -> None:
        """Every saved tensor against the live state's tensor of the same name: dtype, layout, shape, chips."""

        if layer_kinds(state) != self.manifest["layer_kinds"]:
            raise Refused("the model's layers are not the snapshot's (GDN and QSA layers in another order)")
        live = dict(parts(state))
        for index, layer in enumerate(state.layers):
            if is_qsa(layer.attention):
                live[f"L{index:02d}.qsa.kv"] = layer.attention.packed_kv_cache
                live[f"L{index:02d}.qsa.keys"] = layer.attention.compressed_index_cache
                live[f"L{index:02d}.qsa.staging"] = layer.attention.kv_staging
        why = []
        for name, entry in self.entries.items():
            if name not in live:
                why.append(f"{name}: the state has no such tensor")
                continue
            d = ops.describe(live[name])
            same = (d["dtype"], d["layout"], d["shards"]) == (entry["dtype"], entry["layout"], entry["shards"])
            if entry["kind"] in ("kv", "keys"):
                same = same and d["shape"][:-2] == entry["shape"][:-2] and d["shape"][-1] == entry["shape"][-1]
                if ops.rows(live[name]) != entry["allocated"]:
                    why.append(f"{name}: {ops.rows(live[name])} rows allocated, the snapshot's cache had {entry['allocated']} (--allocated-context)")
            else:
                same = same and d["shape"] == entry["shape"]
            if not same:
                why.append(f"{name}: the state's tensor is {d['dtype']} {d['layout']} {d['shape']} x{d['shards']}, the snapshot's "
                           f"{entry['dtype']} {entry['layout']} {entry['shape']} x{entry['shards']}")
        missing = [name for name in live if name not in self.entries and not name.endswith(".qsa.staging")]
        if missing:
            why.append(f"the snapshot lacks {len(missing)} of the state's tensors ({', '.join(missing[:4])})")
        if why:
            raise Refused(f"the snapshot in {self.directory} does not fit this model's state: " + "; ".join(why[:6])
                          + (f"; and {len(why) - 6} more" if len(why) > 6 else ""))


def restore(snapshot: Snapshot, *, model: Any, state: Any, built: Any, ops: Any, now: dict, ids, ignore=(), verify: bool = True,
            log: Callable[[str], None] = print) -> Any:
    """``snapshot`` into ``state`` (any state of ``model`` between two steps; it is reset first).  -> the state at the
    snapshot's position.  Everything is checked before anything is changed; with ``verify`` every tensor written is read
    back and compared with the snapshot's hash."""

    t0 = time.time()
    form_now = qsa_form(built)
    notes = snapshot.check(now, ids, form_now, ignore)
    snapshot.check_tensors(state, ops)
    saved = snapshot.manifest["host"]
    position, step = snapshot.position, getattr(built, "step", None)
    rings = snapshot.rings()
    if form_now == "launch" and position % BLOCK and rings is None:
        raise Refused("the snapshot holds no rings for the open block")
    if form_now == "launch" and rings is not None and len(rings) != len(step.layers):
        raise Refused(f"the snapshot's rings are for {len(rings)} QSA layers, the build has {len(step.layers)}")
    hosts ={name: snapshot.host(name, ops) for name in snapshot.entries}  # read and hashed before the state is touched
    ops.sync()
    if form_now == "launch":  # the launch's hook leaves the staging tensor to no view (qstep.QsaStep.install): the reset would leak it
        for layer in state.layers:
            if is_qsa(layer.attention) and not layer.attention.kv_staging_owned:
                ops.free(layer.attention.kv_staging)
    state = model.reset_state(state)
    for name, tensor in parts(state):
        ops.copy_into(hosts[name], tensor)
    layers = []
    for index, (layer, rec) in enumerate(zip(state.layers, saved["layers"])):
        attention = layer.attention
        if is_qsa(attention):
            kv, keys = snapshot.entries[f"L{index:02d}.qsa.kv"], snapshot.entries[f"L{index:02d}.qsa.keys"]
            ops.write_kv(attention.packed_kv_cache, hosts[kv["name"]], ceil_to(kv["filled"], TILE_ROWS))
            ops.write_keys(attention.compressed_index_cache, hosts[keys["name"]], keys["rows"])
            staging = f"L{index:02d}.qsa.staging"
            if form_now == "today" and staging in hosts:
                ops.copy_into(hosts[staging], attention.kv_staging)
            attention = dataclasses.replace(attention, next_position=position, compressed_blocks=position // BLOCK,
                                            raw_tail_count=position % BLOCK, raw_index_tail=None, last_selection=None)
        else:
            attention.conv_phase = rec["conv_phase"]
        if getattr(layer, "ple", None) is not None:
            layer.ple.token_context = ops.token_context(rec.get("token_context"))
        layers.append(dataclasses.replace(layer, position=position, attention=attention))
    state = dataclasses.replace(state, position=position, layers=tuple(layers))
    if form_now == "launch":
        if rings is not None:
            ops.write_rings(step, rings)
        step._position_written = None  # the launch's own position scalar is rewritten before the next token's launches
    model._validate_state(state)
    ops.sync()
    if verify:
        bad = verify_state(snapshot, state, built, ops)
        if bad:
            raise RuntimeError(f"the restored state does not read back as the snapshot: {', '.join(bad[:8])}")
    for note in notes:
        log(f"state: {note}")
    log(f"== state restored: position {position} from {snapshot.directory} ({snapshot.form} form into a build on {form_now}), "
        f"{len(hosts)} tensors{', read back and compared' if verify else ''}, {time.time() - t0:.1f} s")
    return state


def verify_state(snapshot: Snapshot, state: Any, built: Any, ops: Any) -> list[str]:
    """The names of the snapshot's parts that ``state`` does not hold, read from the device (an empty list: all equal)."""

    bad = []
    for name, tensor in parts(state):
        if _digest(ops.shard_bytes(ops.download(tensor))) != snapshot.entries[name]["sha256"]:
            bad.append(name)
    form_now = qsa_form(built)
    for index, label, cache, _ in qsa_caches(state, snapshot.position):
        entry = snapshot.entries[f"L{index:02d}.qsa.{label}"]
        part = ops.slice_rows(cache, entry["rows"])
        try:
            if _digest(ops.shard_bytes(ops.download(part))) != entry["sha256"]:
                bad.append(entry["name"])
        finally:
            ops.free(part)
    for index, layer in enumerate(state.layers):
        staging = f"L{index:02d}.qsa.staging"
        if is_qsa(layer.attention) and form_now == "today" and staging in snapshot.entries:
            if _digest(ops.shard_bytes(ops.download(layer.attention.kv_staging))) != snapshot.entries[staging]["sha256"]:
                bad.append(staging)
    rings = snapshot.rings()
    if form_now == "launch" and rings is not None:
        got = ops.read_rings(built.step)
        if got is not None and got != rings:
            bad.append("rings")
    facts, want = host_facts(state, ops), snapshot.manifest["host"]
    for index, (a, b) in enumerate(zip(facts["layers"], want["layers"])):
        for key in ("position", "conv_phase", "next_position", "compressed_blocks", "raw_tail_count", "token_context"):
            if a.get(key) != b.get(key):
                bad.append(f"L{index:02d}.{key}")
    if facts["position"] != want["position"]:
        bad.append("position")
    return bad


# ------------------------------------------------------------------------------------------------ comparing runs
ARRAYS = ("ids", "layers", "hidden", "final", "logits")


def compare_arrays(want: dict, got: dict, first: int = 0, names=ARRAYS) -> dict:
    """``got`` (arrays whose row 0 is token ``first``) against rows ``first`` on of ``want``, bit for bit.  -> name ->
    "BIT-EQUAL", or what differs (the first differing token, counted in the reference's tokens)."""

    import numpy as np

    out = {}
    for name in names:
        if name not in want or name not in got:
            if name in want or name in got:
                out[name] = f"only in the {'reference' if name in want else 'run'}"
            continue
        y = np.asarray(got[name])
        x = np.asarray(want[name])[first:first + len(y)]
        if x.shape != y.shape or x.dtype != y.dtype:
            out[name] = f"shapes {x.shape} {x.dtype} and {y.shape} {y.dtype}"
            continue
        xb = np.ascontiguousarray(x).view(np.uint8).reshape(len(x), -1)
        yb = np.ascontiguousarray(y).view(np.uint8).reshape(len(y), -1)
        rows = np.flatnonzero((xb != yb).any(axis=1))
        out[name] = "BIT-EQUAL" if not len(rows) else f"DIFFERENT from token {first + int(rows[0])} on ({len(rows)} of {len(y)} tokens differ)"
    return out


def all_equal(result: dict) -> bool:
    return bool(result) and all(v == "BIT-EQUAL" for v in result.values())


def compare_line(result: dict) -> str:
    """One line for a log: how many arrays are bit-equal, and the ones that are not."""

    equal = [name for name, v in result.items() if v == "BIT-EQUAL"]
    other = [(name, v) for name, v in result.items() if v != "BIT-EQUAL"]
    if not result:
        return "nothing to compare"
    if not other:
        return f"bit-equal ({len(equal)} arrays: {', '.join(equal)})"
    return f"{len(equal)} bit-equal, {len(other)} DIFFERENT: " + "; ".join(f"{name} {v}" for name, v in other)


# ------------------------------------------------------------------------------------------------ the device
class TtnnOps:
    """The adapter on a mesh (the chips, or the mock cluster, where reads give zeros and the rings cannot be read)."""

    def __init__(self, mesh):
        self.mesh = mesh

    def sync(self) -> None:
        import ttnn

        ttnn.synchronize_device(self.mesh)

    def download(self, tensor):
        import ttnn

        return ttnn.from_device(tensor)

    def describe(self, tensor) -> dict:
        import ttnn

        return {"dtype": str(tensor.dtype), "layout": str(tensor.layout), "shape": [int(v) for v in tensor.shape],
                "shards": len(ttnn.get_device_tensors(tensor))}

    def rows(self, tensor) -> int:
        return int(tensor.shape[-2])

    def _torch(self, host) -> list:
        import ttnn

        return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(host)]

    def shard_bytes(self, host) -> list[bytes]:
        import torch

        out = []
        for t in self._torch(host):
            t = t.contiguous()
            if t.dtype == torch.bfloat16:
                t = t.view(torch.int16)
            out.append(t.numpy().tobytes())
        return out

    def dump(self, path, host) -> None:
        import ttnn

        ttnn.dump_tensor(str(path), host)

    def load(self, path):
        import ttnn

        return ttnn.load_tensor(str(path))

    def copy_into(self, host, tensor) -> None:
        """``host``'s bytes into the device tensor in place.  The copy also gives the device tensor the host tensor's
        topology, and a host tensor made by ``from_torch`` has the flat one ((4,), where the model's contract wants (1, 4):
        the first 8K load failed on the block keys): the device tensor keeps the topology it was allocated with."""

        import ttnn

        topology = tensor.tensor_topology()
        ttnn.copy_host_to_device_tensor(host, tensor)
        tensor.update_tensor_topology(topology)

    def slice_rows(self, tensor, rows: int):
        import ttnn

        shape = [int(v) for v in tensor.shape]
        return ttnn.slice(tensor, (0, 0, 0, 0), (*shape[:2], rows, shape[3]), memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def free(self, tensor) -> None:
        import ttnn

        ttnn.deallocate(tensor)

    def write_kv(self, cache, host, rows: int) -> None:
        """The first ``rows`` rows of a K|V cache (a multiple of 32), tile by tile as today's attention writes them
        (``qsa._append_packed_kv``: a 32-row ROW_MAJOR stage, ``update_padded_kv_cache`` at the tile's first row).  A tile
        of zeros is left alone: the cache was just allocated zeroed."""

        import torch

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qm

        shards = [t.reshape(-1, int(t.shape[-1])) for t in self._torch(host)]
        width = int(shards[0].shape[-1])
        topology = cache.tensor_topology()  # the cache keeps its own: an op may give its output an input's
        for start in range(0, rows, TILE_ROWS):
            tile = torch.stack([s[start:start + TILE_ROWS] for s in shards]).reshape(len(shards), 1, TILE_ROWS, width).contiguous()
            if not bool(tile.view(torch.int16).any()):
                continue
            stage = self._stage(tile, cache, qm)
            result = ttnn.experimental.deepseek_prefill.update_padded_kv_cache(cache, stage, 0, 0, 1, start, qm.STAGING_AXIS)
            same = result.buffer_address() == cache.buffer_address()
            ttnn.deallocate(stage)
            cache.update_tensor_topology(topology)
            if not same:
                raise RuntimeError("the K|V cache update was not in place")

    def _stage(self, tile, cache, qm):
        """A 32-row stage on the mesh, a chip's own rows on each chip, with the cache's pair-grouped topology: uploaded as the
        chips' shards and retagged (today's stage is retagged the same way after its concat); or, if the runtime refuses
        that, allocated as today's staging tensor is (``ttnn.zeros``, retagged) and written in place."""

        import ttnn

        kw = dict(dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))
        if not getattr(self, "_stage_in_place", False):
            try:
                stage = ttnn.from_torch(tile, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)
                qm._retag_tensor(stage, reference=cache, shard_dim=1)
                return stage
            except Exception as error:  # noqa: BLE001 - the other way, from here on
                print(f"state: a K|V stage uploaded as shards was refused ({type(error).__name__}: {str(error)[:200]}); writing stages in place", flush=True)
                self._stage_in_place = True
        stage = ttnn.zeros((1, 1, int(tile.shape[-2]), int(tile.shape[-1])),
                           dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(tile, **kw), stage)
        qm._retag_tensor(stage, reference=cache, shard_dim=1)  # after the copy, which gives the stage the host's topology
        return stage

    def write_keys(self, cache, host, rows: int) -> None:
        """A block-key cache whole: the saved first ``rows`` rows and zeros after them, as one host tensor copied into the
        device tensor in place (``qstep.QsaStep.write_position``'s way; 16 MiB a chip at 262,144 allocated positions)."""

        import torch

        import ttnn

        shards = self._torch(host)
        shape = [int(v) for v in cache.shape]
        same = all(torch.equal(s.view(torch.int16), shards[0].view(torch.int16)) for s in shards[1:])
        full = torch.zeros((1 if same else len(shards), *shape[1:]), dtype=torch.bfloat16)
        for c, s in enumerate(shards[:1] if same else shards):
            full[c, :, :rows] = s.reshape(shape[1], rows, shape[3])
        mapper = ttnn.ReplicateTensorToMesh(self.mesh) if same else ttnn.ShardTensorToMesh(self.mesh, dim=0)
        self.copy_into(ttnn.from_torch(full, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper), cache)

    def _mock(self) -> bool:
        from models.demos.blackhole.qwen38_flash_next.persistent import bench

        return bool(bench.MOCK)

    def read_rings(self, step):
        """Each QSA layer's ring a chip, as ``draft_room.TtnnRoomOps.read_rings`` reads them (None on the mock)."""

        if step is None or self._mock():
            return None
        from models.demos.blackhole.qwen38_flash_next.persistent import qstep

        return [[qstep.read(d, step.geo.ctrl_noc, step.base + qstep.QH["RING"] + q * RING_BYTES, RING_BYTES) for d in step.geo.device_ids]
                for q in range(len(step.layers))]

    def write_rings(self, step, rings) -> None:
        if rings is None or self._mock():
            return
        from models.demos.blackhole.qwen38_flash_next.persistent import qstep

        if len(rings) != len(step.layers) or any(len(per_chip) != len(step.geo.device_ids) for per_chip in rings):
            raise Refused(f"the snapshot's rings are for {len(rings)} QSA layers, the build has {len(step.layers)}")
        for q, per_chip in enumerate(rings):
            for d, data in zip(step.geo.device_ids, per_chip):
                qstep.write(d, step.geo.ctrl_noc, step.base + qstep.QH["RING"] + q * RING_BYTES, data)

    def context_list(self, context) -> list[int] | None:
        return None if context is None else [int(v) for v in context.reshape(-1).tolist()]

    def token_context(self, values):
        import torch

        return None if values is None else torch.tensor([list(values)], dtype=torch.long)
