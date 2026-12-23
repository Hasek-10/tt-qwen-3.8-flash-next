# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The correctness harness for the rows program (b1/ROWS_PROGRAM.md 4): a teacher-forced decode whose tokens from ``--start`` on
run in groups of R on P_R, saved under full.py's keys so that ``cmp_npz.py`` compares it with full.py's one-row reference.

The claim it checks: each row r of an R-row group is bit-equal to the one-row step on the same token in sequence, every layer's
output residual and the final logits.  The run:

  1. the prompt's tokens before ``--start`` as one-row steps on P_1, exactly as full.py runs them;
  2. from ``--start``, the tokens in groups of R: the verify pass on P_R (the embedding, PLE, final mixer and LM head as R one-row
     passes in S5), with the observer reading row r's output residual on hub r after every layer; then commit-all (n = R: the
     GDN prefix slot R - 1 into the state, the rows' q/k/v into their conv ring slots, QsaRowsCommit with n = R) before the next
     group; a tail shorter than R runs as one-row steps on P_1 after the restore program;
  3. ``--switch``: after the first group, one group's worth of one-row steps on P_1 (after the restore program), then groups
     again, so the program switch both ways is checked;
  4. the arrays under full.py's keys, one entry a token in token order: ids, logits, hidden, final and, with ``--observe``,
     layers (every layer's output residual a token);
  5. ``--accept-schedule 3,1,o,5``: each group commits only n of its R rows (n = accepted drafts + 1), cycling through the list,
     and an ``o`` is a one-row step on P_1; the group's rows after the first n carry other tokens than the prompt's (the
     rejected drafts), so a state a rejected row leaves behind shows in the committed rows that follow.  Each committed row is
     compared with the reference's row at its position.  With every n from 1 to R and the one-row steps between, this checks the
     commit of a verify pass that keeps part of its rows (rows_served.py, ple_rollback.py).

The harness drives a ``Backend``.  ``ChipBackend`` is the device's: P_1 is the served build exactly as full.py builds it for
its teacher-forced run (``SERVED``, serving.install's "best" preset; ``ChipBackend.served``), and P_R is the rows program on the
same model and state (rows_served.py: every layer at R rows; the embedding, the PLE, the final mixer and the LM head as R
one-row passes; the switches both ways); a piece not built yet is named in ChipBackend.STUBS and raises until it lands (none is
left).  The harness's own logic (grouping, commit order, the restore program, the accept schedule, the keys) is tested with a
stand-in backend (test_rows_full.py) on the mock.

    rows_full.py --rows 3 --start 17 --tokens 51 --observe --out DIR --reference REF.npz [--switch] [--layers 4] [--snap]
                 [--accept-schedule 3,1,o,2] [--ple-rollback window|snap] [--ple-check]
                 [--outer both --time-verify 30] [--outer both --time-verify-parts 30 [--time-verify-layers 25,26,27]]
                 [--outer both --outer-fused ple|final|both]
                 [--one-program] [--launch-qkv] [--skip-rout] [--restore-last] [--qsa-three-rects-rows] [--head-split 2]
                 [--head-stamps]

``--time-verify N`` times the verify body as a traced replay at each position residue, and ``--time-verify-parts N`` its
pieces at the first group (rows_time.py); both run on a group before its commit and advance nothing.

The reference is full.py's npz over the same prompt with the same build (its ids are the tokens teacher-forced here).
``--layers N`` (N < 48) compares the first N layers' residuals alone (``layers``, every token) and ids: a verify pass then runs
those N layers at R rows and the tokens' other layers not at all, so every token from --start runs in a group (the tokens after
--start a multiple of R, no --switch): a one-row step after a group would need those other layers.  A group row's other
outputs (its logits, hidden and final rows, its layers past N) are NaN.  ``--rows 1`` runs every token on P_1, which must give
the reference itself.  Exit 0 bit-equal, 4 a difference, 5 a word that crosses a launch was not zero before a launch at R rows
(nothing launched), 6 a stub that is not built yet, 7 a launch at R rows that does not fit below the lowest L1 tensor (nothing
of it launched), 3 a launch that did not come back (the watchdog's: reset the board).
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np

KEYS = ("ids", "logits", "hidden", "final", "layers")
N_LAYERS = 48

# full.py's flags for the served build: serving.install's "best" preset (tmp/leadadoptq.fish's lead run), with the observer.  The
# reference (wt/rowsprog-s54-tmp/rowsref.fish) is full.py with these flags, so ChipBackend.served's P_1 is its build.
SERVED = ("--path", "hybrid", "--tail", "--proj", "--outproj", "--fixed", "bf8", "--qsa", "--fuse", "--fuse-gdn", "--fuse-gdn-hold", "reads",
          "--fuse-gdn-split", "2", "--fuse-gdn-row-sfpu", "2", "--fuse-gdn-packed", "--fuse-gdn-packed-taps", "--fuse-gdn-gates-first",
          "--hub-blocks", "--fuse-gdn-row-ops", "--fuse-gdn-out-hub", "--expert-fidelity", "HiFi3", "--fuse-gdn-fast-reads",
          "--fuse-gdn-rec-merged", "--one-program", "--skip-rout", "--fuse-gdn-norms-paired", "--ple-full-row", "--ple-proj",
          "--lm-head", "logits", "--helpers", "40", "--split-links", "--ple-gate-rows", "--fuse-gdn-norms-half", "--fuse-gdn-early",
          "gate_rows,gates_early,state_late,norm_own", "--lead-tail", "--observe", "--allocated-context", "262144")


@dataclasses.dataclass
class Row:
    """One token's outputs, as full.py saves them.  A group row at --layers N has the first N layers alone (``layers`` [N,
    width]) and None for the outputs it does not compute."""

    logits: np.ndarray | None
    hidden: np.ndarray | None
    final: np.ndarray | None
    layers: np.ndarray | None = None  # [48, width]: every layer's output residual (``observe``)


class Backend:
    """What the harness needs of the device.  Positions are the KV positions the tokens take."""

    def step(self, token: int, position: int, observe: bool) -> Row:
        """A one-row step on P_1 (full.py's teacher-forced step)."""
        raise NotImplementedError

    def group(self, tokens: list[int], position: int, observe: bool) -> list[Row]:
        """A verify pass on P_R over ``tokens`` at positions ``position`` .. ``position + R - 1``: row r's outputs, its residuals
        read on hub r after every layer.  It leaves the committed state as it was (the rows write prefix slots, not the state)."""
        raise NotImplementedError

    def commit(self, position: int, n: int) -> None:
        """Commit the first ``n`` rows of the group at ``position``: the GDN state from prefix slot n - 1, the rows' q/k/v into
        their conv ring slots, the QSA rows' keys (QsaRowsCommit), and the device's position advanced by n."""
        raise NotImplementedError

    def restore(self) -> None:
        """The restore program before P_1 runs after P_R (P_R's regions overwrite P_1's hub-range contents)."""
        raise NotImplementedError


def schedule(n_tokens: int, start: int, rows: int, switch: bool = False) -> list[tuple[str, list[int]]]:
    """The run's units in order: ("one", [t]) a one-row step, ("group", [t .. t + R - 1]) a verify pass and its commit."""

    if not 1 <= rows <= 5:
        raise ValueError(f"{rows} rows: 1 to 5")
    if not 0 <= start <= n_tokens:
        raise ValueError(f"start {start}: 0 to {n_tokens}")
    out = [("one", [t]) for t in range(start)]
    t, groups = start, 0
    while t < n_tokens:
        if switch and groups == 1:  # after the first group: a group's worth of one-row steps on P_1, then groups again
            out += [("one", [u]) for u in range(t, min(t + rows, n_tokens))]
            t, groups = min(t + rows, n_tokens), groups + 1
        elif rows > 1 and t + rows <= n_tokens:
            out.append(("group", list(range(t, t + rows))))
            t, groups = t + rows, groups + 1
        else:  # a tail shorter than R (or R = 1)
            out.append(("one", [t]))
            t += 1
    return out


ONE_ROW = "o"  # --accept-schedule's entry for a one-row step on P_1


def parse_accepts(spec: str, rows: int) -> list[int | None]:
    """``--accept-schedule``: comma-separated entries, each n (1 to ``rows``: a group that commits its first n rows) or ``o`` (a
    one-row step, None); the schedule cycles through them."""

    out: list[int | None] = []
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        if part == ONE_ROW:
            out.append(None)
        elif part.isdigit() and 1 <= int(part) <= rows:
            out.append(int(part))
        else:
            raise ValueError(f"accept schedule entry {part!r}: 1 to {rows} rows kept, or {ONE_ROW!r} for a one-row step")
    if not out:
        raise ValueError("an empty accept schedule")
    return out


def accept_units(n_tokens: int, start: int, rows: int, accepts: list[int | None]) -> list[tuple[str, list[int], int]]:
    """The run's units under an accept schedule: ("one", [t], 1) a one-row step, ("group", [t .. t + R - 1], n) a verify pass of R
    rows of which the first n are kept.  A group keeps fewer rows at the end of the tokens (what is left)."""

    if not 2 <= rows <= 5:
        raise ValueError(f"{rows} rows: 2 to 5")
    if not 0 <= start <= n_tokens:
        raise ValueError(f"start {start}: 0 to {n_tokens}")
    out: list[tuple[str, list[int], int]] = [("one", [t], 1) for t in range(start)]
    t, i = start, 0
    while t < n_tokens:
        a = accepts[i % len(accepts)]
        i += 1
        if a is None:
            out.append(("one", [t], 1))
            t += 1
        else:
            n = min(a, n_tokens - t)
            out.append(("group", list(range(t, t + rows)), n))
            t += n
    return out


def rejected_token(ids: list[int], t: int, r: int) -> int:
    """A token for row ``r`` of the group at token ``t`` that is not the prompt's own token there: another of the prompt's tokens
    (a valid id, so the embedding and the PLE's n-gram lookup take it), as a rejected draft is."""

    true = ids[t + r] if t + r < len(ids) else None
    k = t * 7 + r * 13 + 5
    token = ids[k % len(ids)]
    while token == true:
        k += 1
        token = ids[k % len(ids)]
    return int(token)


def run(backend: Backend, ids: list[int], rows: int, start: int, observe: bool = False, switch: bool = False, first_position: int = 0,
        accepts: list[int | None] | None = None) -> dict:
    """The teacher-forced run over ``ids``; -> the arrays under full.py's keys.  With ``accepts`` (``parse_accepts``) the groups
    keep n of their R rows and the rows after them carry rejected tokens (``rejected_token``); ``switch`` is then the schedule's
    ``o`` entries."""

    got: list[Row | None] = [None] * len(ids)
    on_rows = False  # the last program was P_R: P_1 needs the restore program first
    if accepts is not None and switch:
        raise ValueError("an accept schedule has its one-row steps in it (o): no --switch")
    units = ([(k, ts, n) for k, ts, n in accept_units(len(ids), start, rows, accepts)] if accepts is not None
             else [(k, ts, len(ts)) for k, ts in schedule(len(ids), start, rows, switch)])
    for kind, ts, kept in units:
        position = first_position + ts[0]
        if kind == "group":
            tokens = [int(ids[t]) if r < kept else rejected_token(ids, ts[0], r) for r, t in enumerate(ts)]
            outs = backend.group(tokens, position, observe)
            if len(outs) != len(ts):
                raise RuntimeError(f"a group of {len(ts)} gave {len(outs)} rows")
            backend.commit(position, kept)
            for t, row in list(zip(ts, outs))[:kept]:
                got[t] = row
            on_rows = True
        else:
            if on_rows:
                backend.restore()
                on_rows = False
            got[ts[0]] = backend.step(int(ids[ts[0]]), position, observe)
    arrays = {"ids": np.array(ids)}
    for k in ("logits", "hidden", "final", *(["layers"] if observe else [])):
        stacked = stack([getattr(g, k) for g in got])
        if stacked is not None:
            arrays[k] = stacked.astype(np.float32) if k == "logits" else stacked
    return arrays


def stack(values: list) -> np.ndarray | None:
    """One key's rows in token order: a row without the key (None), or with fewer layers than the others, is NaN where it
    has nothing; None if no row has the key."""

    have = [v for v in values if v is not None]
    if not have:
        return None
    shape = max((v.shape for v in have), key=lambda s: s[0] if s else 0)
    out = []
    for v in values:
        full = np.full(shape, np.nan, dtype=have[0].dtype)
        if v is not None:
            full[: v.shape[0]] = v
        out.append(full)
    return np.stack(out)


def save(path: Path, arrays: dict) -> None:
    np.savez(path, **arrays)


def compare(a: dict, b: dict) -> dict:
    """cmp_npz.py's comparison: {key: (bit-equal, the first differing token or None)}; keys in one only map to (False, None)."""

    out = {}
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b or a[k].shape != b[k].shape:
            out[k] = (False, None)
            continue
        x, y = np.asarray(a[k]), np.asarray(b[k])
        same = np.array_equal(x.view(np.uint8), y.view(np.uint8)) if x.dtype.kind == "f" else np.array_equal(x, y)
        first = None
        if not same:
            diff = [t for t in range(x.shape[0]) if not np.array_equal(np.atleast_1d(x[t]).view(np.uint8), np.atleast_1d(y[t]).view(np.uint8))]
            first = diff[0] if diff else None
        out[k] = (same, first)
    return out


def tokens_of(arrays: dict, lo: int, hi: int) -> dict:
    """The reference's tokens lo .. hi - 1 (every key's first axis), for a rows run over the same prompt slice."""

    return {k: v[lo:hi] for k, v in arrays.items()}


def first_layers(arrays: dict, n: int) -> dict:
    """``--layers n``: the arrays a run over the first n layers is compared on: the ids, and the first n layers' residuals."""

    if "layers" not in arrays:
        raise ValueError("--layers compares the observed residuals: the run and the reference need --observe")
    return {"ids": arrays["ids"], "layers": arrays["layers"][:, :n]}


class ChipBackend(Backend):
    """The device's backend: P_1 is full.py's served build (``served``: its model, serving.install's objects and its state), P_R
    the rows program on the same model and state.  Each piece below raises until its stage lands; the harness's logic does not
    depend on them."""

    STUBS: dict[str, str] = {}

    def __init__(self, model=None, state=None, installed=None, harness=None, mesh=None, layers: int = N_LAYERS, timeout: float = 300.0,
                 proj_copy: bool = False, snap: bool = False, ple_rollback: str = "window", ple_check: bool = False):
        self.model, self.state, self.installed, self.harness, self.mesh = model, state, installed, harness, mesh
        self.layers, self.timeout, self.proj_copy, self.snap = layers, timeout, proj_copy, snap
        self.ple_rollback, self.ple_check = ple_rollback, ple_check
        self.builder, self.mtp_components, self.room = None, None, None  # served(mtp=True, room=True) fills them
        self.rows = None  # rows_served.ServedRows from the first group on

    @classmethod
    def served(cls, out: Path, first_token: int, log=print, mtp: bool = False, room: bool = False, reserve_bytes: int = 0,
               spare_bytes: int = 0, rectangles: bool = False) -> "ChipBackend":
        """P_1 as full.py's main builds it for its teacher-forced run, step for step: today's model (``full.build_model``,
        hybrid: the experts streamed), serving.install with full.py's options (``SERVED``), its probe (one eager step on the
        prompt's first token with the launches left out, before the weights load), its collector (a no-op, as full.py's is with
        --qsa-compare off) and its TodayQsa, then the state.  A difference from full.py's build would be one from the reference."""

        import time

        from models.demos.blackhole.qwen38_flash_next.persistent import bench, full
        from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
        from models.demos.blackhole.qwen38_flash_next.persistent.serving import install

        import os

        extra = ("--one-rect", "--qsa-three-rects") if rectangles else ()
        a = full.parser().parse_args([*SERVED, *extra, "--out", str(out)])
        bench.require_clone_ttnn()
        root = os.path.realpath(os.environ["QWEN38_CACHE_ROOT"])
        if "flash-next-persistent" not in root:
            raise SystemExit(f"QWEN38_CACHE_ROOT={root} is not the spike's own cache")
        mesh = osh.open_mesh()
        t0 = time.time()
        h, builder, model = full.build_model(mesh, out, "streamed", a.allocated_context or None)
        log(f"rows_full: today's model built at {time.time() - t0:.0f} s, allocated context {model.allocated_context}")

        def probe():  # full.py's: one step of today's eager body with the hooks in place and the launches left out
            probe_state = model.allocate_state()
            prepared = model.prepare_decode_inputs(int(first_token), probe_state)
            output = model.forward_decode(prepared.input_token_id, probe_state, return_logits=False, retain_hidden=False, retain_hyper_residual=False,
                                          _prepared_inputs=prepared)
            probe_state = output.state
            output.release_tensors()
            prepared.release()
            model.release_state(probe_state)

        def collect(q, p, state):  # full.py's collector with --qsa-compare off: nothing to collect
            return None

        from models.demos.blackhole.qwen38_flash_next.persistent.serving import prefill

        reserve = {}
        if room:  # the server's L1 order (serving/server_mode.py): the CCL manager's semaphores first, the hub range the lowest tensor
            from models.demos.blackhole.qwen38_flash_next.persistent import draft_room as dr

            prefill.prepare(builder)
            reserve = {"hub_reserve": reserve_bytes or dr.RESERVE, "hub_spare": spare_bytes or dr.SPARE}
        try:
            installed = install.install(model, None, options=install.Options.from_args(a, launches=True), mesh=mesh, harness=h, probe=probe,
                                        observe=a.observe, checker_rows=a.tokens + 96, collect=collect, today_qsa=full.TodayQsa(),
                                        log=log, started=t0, **reserve)
        except install.OptionError as error:
            raise SystemExit(str(error)) from error
        log(f"rows_full: after the install, {prefill.l1_map_text(mesh)}")
        backend = cls(model, model.allocate_state(), installed, h, mesh)
        backend.builder = builder
        if room:
            from models.demos.blackhole.qwen38_flash_next.persistent import draft_room

            backend.room = draft_room.DraftRoom(draft_room.TtnnRoomOps(installed.one, installed.step, mesh), log=log)
            why = backend.room.layout()
            if why is not None:
                raise SystemExit(f"rows_full: --room: the hub range is not the lowest L1 buffer after the install: {why}")
            if getattr(installed.one, "spare_t", None) is not None:  # the launches' L1 is all allocated: open the spare hole (prefill.HUB_SPARE)
                import ttnn

                ttnn.deallocate(installed.one.spare_t)
                installed.one.spare_t = None
            log(f"rows_full: the hub range at {backend.room.address} is the lowest L1 buffer (room for programs to "
                f"{backend.room.lowest_above()} bytes with it freed)")
        if mtp:  # production's MTP components (input mixer, the layer with its experts, final mixer), beside the served build
            t1 = time.time()
            backend.mtp_components = builder.build_mtp_components()
            log(f"rows_full: the MTP components built in {time.time() - t1:.0f} s")
        return backend

    def close(self):
        """The mesh closed as full.py closes it (its main's ``finally``)."""

        if self.mesh is not None:
            from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

            if self.rows is not None and self.rows.moving is not None:
                self.rows.moving.close()
            osh.close_mesh(self.mesh)
            self.mesh = None

    def _stub(self, name):
        raise NotImplementedError(f"rows_full: {name} is not built yet: {self.STUBS[name]}")

    def step(self, token, position, observe):
        """full.py's teacher-forced step: the prepared inputs, forward_decode with its layer observer, the logits gathered from
        the LM head, the hidden and final rows."""

        import ttnn

        if self.model is None:
            raise RuntimeError("rows_full: ChipBackend.step needs the served build (ChipBackend.served)")
        if self.rows is not None and self.rows.inside:
            raise RuntimeError("rows_full: a one-row step on P_R: the restore program runs first (run's restore)")
        model, h, state = self.model, self.harness, self.state
        if int(state.position) != position:
            raise RuntimeError(f"rows_full: a one-row step at position {position} on a state at {state.position}")
        fused_gdn, seen = self.installed.gdn_route, []

        def observer(index, residual, layer_state, aux):  # full.py's
            if fused_gdn is not None and fused_gdn.observe_late(index):  # its launch runs with the next layer's
                seen.append(None)
                return
            if seen and seen[-1] is None:  # the pair's first layer: its residual, from the pair's launch
                seen[-1] = h.download_sharded(fused_gdn.early).reshape(-1).numpy().astype(np.float32)
            seen.append(h.download_sharded(residual).reshape(-1).numpy().astype(np.float32))

        prepared = model.prepare_decode_inputs(int(token), state)
        output = model.forward_decode(prepared.input_token_id, state, return_logits=True, retain_hidden=True, retain_hyper_residual=True,
                                      layer_observer=observer if observe else None, _prepared_inputs=prepared)
        self.state = output.state
        prepared.release()
        full = model.model_io.lm_head.gather_full_logits(output.logits)
        logits = ttnn.to_torch(ttnn.get_device_tensors(full)[0]).float().reshape(-1).numpy()
        ttnn.deallocate(full)
        hidden = h.download_sharded(output.hidden_sharded).reshape(-1).numpy()
        final = h.download_sharded(output.hyper_residual_sharded).reshape(-1).numpy()
        output.release_tensors()
        return Row(logits=logits, hidden=hidden, final=final, layers=np.stack(seen) if observe else None)

    def group(self, tokens, position, observe):
        """P_R's verify pass on the served build (rows_served.ServedRows, which switches from P_1 when P_1 ran last): row r's
        residuals after each of the first ``layers`` layers' launches at R rows, and with all 48 its logits, hidden and final
        rows."""

        if self.model is None:
            raise RuntimeError("rows_full: ChipBackend.group needs the served build (ChipBackend.served)")
        from models.demos.blackhole.qwen38_flash_next.persistent import rows_served

        if self.rows is None:
            if int(self.state.position) != position:
                raise RuntimeError(f"rows_full: the first group at position {position} on a state at {self.state.position}")
            a = rows_served.probe_args(len(tokens), self.timeout, self.proj_copy, self.snap, self.ple_rollback, self.ple_check,
                                       merged=getattr(self, "one_program", False), launch_qkv=getattr(self, "launch_qkv", False),
                                       **getattr(self, "rows_switches", {}))
            src = rows_served.ServedSource(self)
            src.device_reset = getattr(self, "device_reset", False)
            src.packed_switch = getattr(self, "packed_switch", False)
            src.trace_gdn_commit = getattr(self, "trace_gdn_commit", False)
            src.moving_verify = getattr(self, "moving_verify", False)
            src.outer = getattr(self, "outer", "none")
            src.outer_fused = getattr(self, "outer_fused", "none")
            src.time_verify = getattr(self, "time_verify", 0)
            src.time_verify_parts = getattr(self, "time_verify_parts", 0)
            src.time_verify_layers = getattr(self, "time_verify_layers", None)
            self.rows = rows_served.ServedRows(src, a, self.layers)
        return [Row(logits=o.get("logits"), hidden=o.get("hidden"), final=o.get("final"), layers=o.get("layers"))
                for o in self.rows.group(list(tokens), position, observe)]

    def commit(self, position, n, n_tensor=None, accepted=None, conv=False):
        """The first ``n`` rows of the group at ``position`` (1 <= n <= R): the GDN prefix slot n - 1 and conv rows, QsaRowsCommit
        with n, the PLE's state after row n - 1, the counters on n tokens.  ``n_tensor``: a device scalar holding n, which the QSA
        commits read in place of a host write (rows_served.ServedRows.commit)."""

        if self.rows is None:
            raise RuntimeError("rows_full: a commit before any group")
        if n_tensor is None and accepted is None:
            self.rows.commit(position, n)
        else:
            self.rows.commit(position, n, n_tensor=n_tensor, accepted=accepted, conv=conv)

    def conv_counts(self) -> dict | None:
        """D4 S4: how the conv slots were committed so far (rows_served.ServedRows.convc), or None before the first group."""

        return None if self.rows is None else dict(self.rows.convc)

    def sync(self) -> None:
        """Wait for everything queued on the chips (the round timer's fence between two phases)."""

        import ttnn

        ttnn.synchronize_device(self.mesh)

    def enter_seconds(self) -> float:
        """The switch into P_R the last group paid (0 when P_R was already in)."""

        return float(getattr(self.rows, "last_enter_s", 0.0) or 0.0)

    def pick_counts(self) -> dict | None:
        """D4 S4: how the GDN states were committed so far (rows_served.ServedRows.pick), or None before the first group."""

        return None if self.rows is None else dict(self.rows.pick)

    def restore(self):
        """The restore program before a one-row step after a group (rows_served.ServedRows.leave)."""

        if self.rows is None or not self.rows.inside:
            raise RuntimeError("rows_full: a restore with P_R not in")
        self.rows.leave()


def parser() -> argparse.ArgumentParser:
    """The command line (``main``; resident.py parses a rows request's flags with it)."""

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", type=int, required=True, help="R: the rows a verify pass (2 to 5; 1 runs every token on P_1)")
    ap.add_argument("--start", type=int, default=0, help="the first token that runs in a group (the tokens before it are one-row steps)")
    ap.add_argument("--tokens", type=int, default=51, help="the prompt's tokens to teacher-force (full.py's --tokens)")
    ap.add_argument("--observe", action="store_true", help="save every layer's output residual a token (full.py's --observe)")
    ap.add_argument("--switch", action="store_true", help="after the first group, one-row steps on P_1, then groups again")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", required=True, help="full.py's npz (its ids are the tokens teacher-forced here); compared key by key at the end")
    ap.add_argument("--layers", type=int, default=N_LAYERS, help="compare the first this-many layers' residuals alone (with --observe)")
    ap.add_argument("--timeout", type=float, default=300.0, help="a launch at R rows that has not come back after this many seconds exits 3")
    ap.add_argument("--accept-schedule", default="",
                    help="each group commits n of its R rows, cycling through this list (n = 1 to R; o: a one-row step), the rows after "
                         "the first n carrying rejected tokens; e.g. 2,5,o,1,3,4")
    ap.add_argument("--ple-rollback", default="window", choices=("window", "snap"),
                    help="how a commit of fewer rows gets the PLE's state back (ple_rollback.py): the window (R - 1 rows saved before the "
                         "group) or a snapshot after every row")
    ap.add_argument("--ple-check", action="store_true",
                    help="take the snapshots beside the window mode and compare the two PLE states after every commit")
    ap.add_argument("--proj-copy", action="store_true",
                    help="a GDN launch at R rows whose tail writes OneShot's projection reads its own from a copy (rows_served)")
    ap.add_argument("--rectangles", action="store_true", help="one route and three QSA multicast rectangles on P_1")
    ap.add_argument("--outer", choices=("none", "final", "ple", "both"), default="none")
    ap.add_argument("--outer-fused", choices=("none", "ple", "final", "both"), default="none",
                    help="with --outer: the grouped PLE (ple), the grouped final mixer and LM head (final) or both as P_1's fused "
                         "programs at R rows (ple_rows.py, rows_outer.py, the LM head op's rows form) in place of production's chains")
    ap.add_argument("--time-verify", type=int, default=0, help="device replays per batch, once per visited position residue")
    ap.add_argument("--one-program", action="store_true",
                    help="P_R: every launch of a verify pass (GDN, lead, QSA) a launch of one program, so its binaries stay in the "
                         "kernel-config ring (rows_served.probe_args' merged; the route hubs keep a step's first and last stamp)")
    ap.add_argument("--launch-qkv", action="store_true",
                    help="P_R: a GDN launch's head cores write the rows' q|k|v to DRAM for the commit, so no ttnn.slice runs "
                         "between two launches (rows_served.probe_args' launch_qkv)")
    ap.add_argument("--skip-rout", action="store_true",
                    help="P_R: in passes nobody observes (the moving traces, a timer's replays) layers 1 to 46 write no DRAM copy of "
                         "the rows' residuals (rows_served.probe_args' skip_rout); a timer then compares layers 0 and 47, the hidden "
                         "rows and the logits")
    ap.add_argument("--restore-last", action="store_true",
                    help="P_R: P_1's restore in a pass's last launch alone (rows_served.probe_args' restore_last)")
    ap.add_argument("--qsa-three-rects-rows", action="store_true",
                    help="P_R: hub 2 multicasts to three rectangles, the same cores (rows_served.probe_args' qsa_three_rects)")
    ap.add_argument("--head-split", type=int, default=4, choices=(2, 4),
                    help="P_R: the cores a value head (rows_served.probe_args' head_split; 4 is the proven build's)")
    ap.add_argument("--head-stamps", action="store_true",
                    help="P_R: the head cores' phase stamps (a study build), printed by --time-verify-parts for its single GDN layers")
    ap.add_argument("--time-verify-parts", type=int, default=0,
                    help="device replays per batch: at the first group, the verify body's pieces as traced replays of their own "
                         "(rows_time.parts: lead 0 and layer 0, the grouped PLE, lead 1 and layer 1, layers 1 to 47, single layers, "
                         "the final mixer and the LM head), then the whole body as --time-verify times it")
    ap.add_argument("--time-verify-layers", default="",
                    help="with --time-verify-parts: the three layers timed alone, G,H,Q: a GDN layer before a GDN layer, a GDN "
                         "layer before a QSA layer and a QSA layer (default 25,26,27)")
    ap.add_argument("--snap", action="store_true",
                    help="at the first switch to P_R and after the first switch back, read P_1's L1 ranges on every core of every chip and "
                         "print what differs, by core kind and field (rows_served's doc)")
    return ap


def parse(argv=None, ap: argparse.ArgumentParser | None = None):
    """``argv`` parsed and checked -> (the arguments, --time-verify-layers' layers or None, the accept schedule or None, the
    run's units).  A bad command line ends in ``ap.error`` (SystemExit 2)."""

    ap = parser() if ap is None else ap
    a = ap.parse_args(argv)
    if a.time_verify < 0 or (a.time_verify and (a.outer != "both" or not a.observe or a.start + a.rows > a.tokens)):
        ap.error("--time-verify requires --outer both --observe and a complete group")
    if a.time_verify_parts < 0 or (a.time_verify_parts and (a.outer != "both" or not a.observe or a.start + a.rows > a.tokens)):
        ap.error("--time-verify-parts requires --outer both --observe and a complete group")
    part_layers = None
    if a.time_verify_layers:
        if not a.time_verify_parts:
            ap.error("--time-verify-layers is --time-verify-parts' option")
        from models.demos.blackhole.qwen38_flash_next.persistent import rows_time

        try:
            part_layers = rows_time.parse_layers(a.time_verify_layers)
        except ValueError as e:
            ap.error(str(e))
    if a.outer != "none" and (a.layers != N_LAYERS or a.rows < 2):
        ap.error("--outer requires a full-model verification group")
    if a.outer in ("both", "ple") and a.ple_check:
        ap.error("--ple-check requires the original rollback path")
    if a.outer_fused != "none":
        from models.demos.blackhole.qwen38_flash_next.persistent import rows_outer

        try:
            rows_outer.check_fused(a.outer, a.outer_fused, a.rows)
        except ValueError as e:
            ap.error(str(e))
    if not 1 <= a.layers <= N_LAYERS:
        ap.error(f"--layers {a.layers}: 1 to {N_LAYERS}")
    if a.layers < N_LAYERS and not a.observe:
        ap.error("--layers compares the observed residuals: it needs --observe")
    if a.layers < N_LAYERS and a.rows > 1 and ((a.tokens - a.start) % a.rows or a.switch):
        ap.error(f"--layers {a.layers}: every token from --start runs in a group (tokens - start a multiple of R, no --switch): "
                 "a one-row step after a group needs the tokens' other layers")
    accepts = None
    if a.accept_schedule:
        try:
            accepts = parse_accepts(a.accept_schedule, a.rows)
        except ValueError as e:
            ap.error(str(e))
        if a.rows < 2 or a.switch or a.layers < N_LAYERS:
            ap.error("--accept-schedule: 2 to 5 rows, all 48 layers, its one-row steps are its o entries (no --switch)")
        units = [(k, ts) for k, ts, _ in accept_units(a.tokens, a.start, a.rows, accepts)]
        kept = [n for k, _, n in accept_units(a.tokens, a.start, a.rows, accepts) if k == "group"]
        print(f"rows_full: accept schedule {a.accept_schedule}: groups keep {','.join(map(str, kept))} of {a.rows} rows", flush=True)
    else:
        units = schedule(a.tokens, a.start, a.rows, a.switch)
    return a, part_layers, accepts, units


def configure(backend, a, part_layers=None) -> None:
    """The command line's switches onto a ``ChipBackend`` (what its first group builds P_R with)."""

    backend.outer, backend.time_verify = a.outer, a.time_verify
    backend.outer_fused = a.outer_fused
    backend.time_verify_parts, backend.time_verify_layers = a.time_verify_parts, part_layers
    backend.one_program, backend.launch_qkv = a.one_program, a.launch_qkv
    backend.rows_switches = dict(skip_rout=a.skip_rout, restore_last=a.restore_last, qsa_three_rects=a.qsa_three_rects_rows,
                                 head_split=a.head_split, head_stamps=a.head_stamps)
    backend.layers, backend.timeout, backend.proj_copy, backend.snap = a.layers, a.timeout, a.proj_copy, a.snap
    backend.ple_rollback, backend.ple_check = a.ple_rollback, a.ple_check


def main(argv=None) -> int:
    a, part_layers, accepts, units = parse(argv)
    print(f"rows_full: {a.tokens} tokens, {sum(k == 'group' for k, _ in units)} groups of {a.rows} from token {a.start}, "
          f"{sum(k == 'one' for k, _ in units)} one-row steps", flush=True)
    reference = dict(np.load(a.reference))
    ids = [int(v) for v in reference["ids"][: a.tokens]]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    backend = ChipBackend.served(out, ids[0], rectangles=True) if a.rectangles else ChipBackend.served(out, ids[0])
    configure(backend, a, part_layers)
    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served

    try:
        arrays = run(backend, ids, a.rows, a.start, a.observe, a.switch, accepts=accepts)
    except NotImplementedError as e:
        print(e, file=sys.stderr)
        return 6
    except rows_served.DoesNotFit as e:
        print(f"rows_full: {e}", file=sys.stderr)
        return 7
    finally:
        backend.close()
    save(out / f"rows{a.rows}.npz", arrays)
    want, got = tokens_of(reference, 0, len(ids)), arrays
    if a.layers < N_LAYERS:
        want, got = first_layers(want, a.layers), first_layers(got, a.layers)
    same_all = True
    for k, (same, first) in compare(want, got).items():
        print(f"{k}: {'BIT-EQUAL' if same else f'DIFFERENT, first differing token {first}'}")
        same_all &= same
    if "layers" in want and "layers" in got:
        for line in layer_lines(want["layers"], got["layers"]):
            print(line)
    return 0 if same_all else 4


def layer_lines(want: np.ndarray, got: np.ndarray) -> list[str]:
    """A line a layer: bit-equal over every token, or the tokens that differ and the largest difference among them."""

    out = []
    for layer in range(min(want.shape[1], got.shape[1])):
        x, y = want[:, layer], got[:, layer]
        bad = [t for t in range(x.shape[0]) if not np.array_equal(x[t].view(np.uint8), y[t].view(np.uint8))]
        if not bad:
            out.append(f"layer {layer}: BIT-EQUAL over {x.shape[0]} tokens")
        else:
            worst = max(float(np.nanmax(np.abs(x[t].astype(np.float64) - y[t].astype(np.float64)))) for t in bad)
            out.append(f"layer {layer}: DIFFERENT at tokens {bad[:12]}{' ...' if len(bad) > 12 else ''} ({len(bad)}), largest difference {worst:.3g}")
    return out


if __name__ == "__main__":
    sys.exit(main())
