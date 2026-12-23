# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Stage D1 of the MTP draft layer as a launch of the persistent program (wt/draft98-tmp/DRAFT-LAUNCH.md, b1/ROWS_PROGRAM.md 5.17).

The MTP layer is a QSA layer with its own MoE and gated residuals.  Its launch is layer 48 of the persistent program: the same
``layer_route`` binaries with the layer's own weight strips (``OneShot.load_extra``), its own QSA ring slot, a thirteenth
(``PERSIST_MTP_LAUNCH=1``; ``qstep.ring_slots``) and its own K|V cache and block keys (the eager MTP state's tensors).  Nothing is added to
the union program, so the kernel-config ring is as it was.  ``install`` hooks the MTP decoder layer the way ``serving/install.py`` hooks a
backbone layer: its attention is ``QsaStep``'s launch and its route is ``OneShot``'s, fused as every QSA layer's launch is; its attention GR
read stays the eager op (the lead launch is stage D3).

What D1 checks (``python -m ...mtp_launch d1``, ``wt/draft98-tmp/d1.fish``), against the eager MTP layer on the same inputs.  The drafts never
change the target's output (the verify pass keeps only rows equal to the one-row decode), so the gate is not bit-equality to the eager layer,
whose experts are split differently and whose norms and sums are production's:

  * the layer's output residual on every alignment row, ``rms_rel`` against the eager layer's (both fed the identical input row, the eager
    input mixer's output, which the launch path takes through a host copy that is exact in bf16);
  * the drafts d_1 .. d_4 at every position of the captured decode against the eager drafter's table (``mtp_replay.DraftTable``): d_1
    agreement of at least ``AGREE_MIN``, d_1 to d_4 agreement, the tokens a round the replay gives at R = 3 and 5 against the table's (within 0.1);
  * every position where a draft differs, with the two top logits of the launch's row and of the eager row, to tell near-ties from divergence;
  * two launch walks give the same drafts and the same residual bits;
  * the time of a launch row.

The input mixer is the one eager program that does not fit beside the served L1 (b1/ROWS_PROGRAM.md 5.16): it runs inside ``DraftRoom.freed``
and hands the layer its input through the host, so the layer itself runs outside the room, as the persistent launch."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

from models.demos.blackhole.qwen38_flash_next.persistent import mtp_drafts, mtp_replay, rounds
from models.demos.blackhole.qwen38_flash_next.persistent.layer import MTP_LAYER

RMS_REL_MAX = 0.06  # the gate on the layer's output (persistent against eager residuals differ by about 3e-2 against an oracle, NOTES 16 and 7)
AGREE_MIN = 0.95  # d_1 agreement with the eager drafts
TOKENS_TOL = 0.1  # tokens a round at R = 3 and 5 against the eager table's
BRANCHES, HIDDEN = mtp_drafts.BRANCHES, mtp_drafts.HIDDEN


# ---- the checks, on host arrays
def rms_rel(a, b) -> float:
    """sqrt(mean((a - b)^2)) / sqrt(mean(b^2)): the difference of ``a`` from the reference ``b``, relative to its RMS."""

    a, b = np.asarray(a, np.float64).reshape(-1), np.asarray(b, np.float64).reshape(-1)
    return float(np.sqrt(np.mean((a - b) ** 2)) / max(np.sqrt(np.mean(b**2)), 1e-30))


def top2(logits) -> dict:
    """The two largest logits of a row and their token ids (the first index wins a tie, as ``rounds.argmax_token``)."""

    x = np.asarray(logits, np.float32).reshape(-1)
    first = int(np.argmax(x))
    rest = x.copy()
    rest[first] = -np.inf
    second = int(np.argmax(rest))
    return {"top1": first, "top2": second, "v1": float(x[first]), "v2": float(x[second]), "margin": float(x[first] - x[second])}


def agreement(ref: mtp_replay.DraftTable, got: mtp_replay.DraftTable, k: int = 4) -> dict:
    """Per draft index j (1 to k): positions where both tables have it, and where they agree; and all k together."""

    positions = sorted(set(ref.drafts) & set(got.drafts))
    per = []
    for j in range(k):
        per.append((sum(ref.drafts[p][j] == got.drafts[p][j] for p in positions), len(positions)))
    joint = sum(ref.drafts[p][:k] == got.drafts[p][:k] for p in positions)
    return {"positions": len(positions), "per_draft": per, "joint": (joint, len(positions))}


def disagreements(ref: mtp_replay.DraftTable, got: mtp_replay.DraftTable, got_margins: dict, ref_margins: dict | None = None, k: int = 4) -> list[dict]:
    """Each (position, draft index) where the tables differ: both tokens, and the launch row's and the eager row's two top logits."""

    out = []
    for p in sorted(set(ref.drafts) & set(got.drafts)):
        for j in range(k):
            if ref.drafts[p][j] != got.drafts[p][j]:
                g = got_margins.get(p, [None] * k)[j]
                r = None if ref_margins is None else ref_margins.get(p, [None] * k)[j]
                out.append({"position": p, "draft": j + 1, "eager": ref.drafts[p][j], "launch": got.drafts[p][j], "launch_row": g, "eager_row": r})
    return out


def near_ties(items: list[dict], bound: float) -> tuple[int, int]:
    """(differences whose launch row's top-two margin is under ``bound``, all): a near-tie flips on rounding, a wide margin is divergence."""

    near = sum(1 for d in items if d["launch_row"] is not None and d["launch_row"]["margin"] < bound)
    return near, len(items)


def gates(*, rms: list[float], agree: dict, tokens_ref: dict, tokens_got: dict, deterministic: bool, rms_max: float = RMS_REL_MAX,
          agree_min: float = AGREE_MIN, tokens_tol: float = TOKENS_TOL) -> list[tuple[str, bool, str]]:
    """The gate's lines: (name, passed, the figure)."""

    out = []
    worst = max(rms) if rms else float("nan")
    out.append(("layer output rms_rel", bool(rms) and worst <= rms_max,
                f"max {worst:.4f} (limit {rms_max}), median {float(np.median(rms)) if rms else float('nan'):.4f} over {len(rms)} alignment rows"))
    d1, n = agree["per_draft"][0]
    out.append(("d_1 agreement", n > 0 and d1 / n >= agree_min, f"{d1}/{n} = {100 * d1 / max(n, 1):.1f}% (limit {100 * agree_min:.0f}%)"))
    for rows in sorted(tokens_ref):
        diff = abs(tokens_ref[rows] - tokens_got[rows])
        out.append((f"tokens a round at R={rows}", diff <= tokens_tol, f"{tokens_got[rows]:.2f} against the eager table's {tokens_ref[rows]:.2f} (limit {tokens_tol})"))
    out.append(("two launch walks identical", deterministic, "the same drafts and the same residual bits" if deterministic else "they differ"))
    return out


# ---- the chips
def install(backend, check=None, control_q=None, hybrid=None) -> int:
    """The MTP layer's launch on the served build (``ChipBackend.served(mtp=True)``; ``PERSIST_MTP_LAUNCH=1`` in the environment before
    the first import of qstep): strips, ring slot, and the hooks of ``serving/install.py`` on the MTP decoder layer.  -> its ring slot.
    ``control_q``: the layer's launches use that backbone QSA layer's strips and ring instead (the diagnostic's control: a known-good layer run through
    this path; the layer 48 strips are still loaded).  ``hybrid``: "A" launches layer 48's strip with slot 11's ring, slot index and rotation page; "B"
    launches layer 47's strip with slot 12's (they split the strip's contents and address from q = 12 itself)."""

    one, step = backend.installed.one, backend.installed.step
    layer = backend.mtp_components.decoder_layer
    if one is None or step is None:
        raise RuntimeError("the MTP launch needs the served build's OneShot and QSA step")
    one.load_extra(MTP_LAYER)
    q = step.add_layer(MTP_LAYER)
    one.install(layer, MTP_LAYER, keep=frozenset({id(step.out)}), clone_out=True)  # the final mixer takes (and frees) the residual it is given
    if hybrid not in (None, "A", "B"):
        raise ValueError(f"hybrid is A or B, got {hybrid!r}")
    if hybrid == "A":
        control_q, step.strip_for = 11, {11: MTP_LAYER}
    elif hybrid == "B":
        step.strip_for = {q: step.layers[11]}
    step.install(layer.attention, q if control_q is None else control_q, lambda: one.block, check=watched(backend, check))
    feed_block(layer, one, refresh=lambda: refresh(backend, step))
    if os.environ.get("PERSIST_MTP_MAXSUB", "1") != "0":
        if backend.installed.layer_route is None:
            raise RuntimeError("the draft layer's program needs layer_route (the served build's one program); PERSIST_MTP_MAXSUB=0 runs it on the backbone's")
        draft_program(layer, backend.installed.layer_route)
    return q


QSA_WAITS = {0: "DONE 0: the projection rows", 2: "DONE 0: the index scores", 3: "the selection rounds", 7: "DONE 0: the emit", 10: "DONE 0: the maxima (PD_QSA_MAXSUB)",
             11: "DONE 1: the cores' partial sums", 14: "DONE 0: the output projection's rows", 16: "nothing: the hub's writer finished"}


def _reached(words) -> int:
    """The last stamp of this launch: the stamps are clock values written in order from word 0, so the first word that is zero or earlier than the one
    before it (left from another launch) ends them.  -> its index."""

    k = 0
    while k + 1 < len(words) and words[k + 1] != 0 and ((int(words[k + 1]) - int(words[k]) + (1 << 31)) % (1 << 32)) - (1 << 31) >= 0:
        k += 1
    return k


def hang_lines(read, devices, ctrl_noc, streamers, base, route=None, route_names=()) -> list[str]:
    """Where a launch that did not finish stopped, from raw L1 reads (``read(device, noc, address, nbytes) -> bytes``): a chip, the QSA hub's stamps (the last
    one written and what its writer waits for next, the maximum pass's words 27..30), the route hub's stamps, and the streamer cores' GO word, attention
    flag, shift flag and progress words (qc_common.h QC_MPROG: the compute's 1 entered, 2 raw scores pushed, 3 shift seen, 4 exp pushed, 5 sums pushed;
    the writer's 1 flag seen, 2 scores read, 3 maxima sent).  ``route(device) -> the route hub's stamp words``."""

    out = []
    for c, d in enumerate(devices):
        w = np.frombuffer(read(d, ctrl_noc, base + 256, 4 * 31), np.uint32)
        k = _reached(w[:24])
        nxt = QSA_WAITS.get(k, "an exchange or the hub's compute (no DONE count)")
        out.append(f"HANG qsa hub chip {c}: last stamp w{k} of w0..w16; it waits next for {nxt}; maxsub entered {int(w[27])}, DONE 0 seen {int(w[28])} of {int(w[29])}, "
                   f"shift sent {int(w[30])}; kept {int(w[26])}, w24..25 {int(w[24])} {int(w[25])}")
        if route is not None:
            r = np.asarray(route(d), np.uint32)
            kr = _reached(r[: len(route_names)] if route_names else r[:28])
            name = route_names[kr] if kr < len(route_names) else "?"
            out.append(f"HANG route hub chip {c}: last stamp w{kr} ({name}); w28..31 set {[int(v != 0) for v in r[28:32]]} (31 the hub's start, 30 the handoff in)")
        go, flags, shift, comp, wr, fresh = {}, [], 0, {}, {}, [0, 0, 0, 0]
        for j, noc in enumerate(streamers):
            s = np.frombuffer(read(d, noc, base, 388), np.uint32)  # GO 0, stamps 256.., progress 272 and 276, the flag 384
            go[int(s[0])] = go.get(int(s[0]), 0) + 1
            sf = int(np.frombuffer(read(d, noc, base + 1536 + 55 * 64, 4), np.uint32)[0])  # QC_SHIFT_FLAG
            shift += int(sf != 0)
            for i in range(4):
                fresh[i] += int(s[64 + i] != 0 and ((int(s[64 + i]) - int(w[0]) + (1 << 31)) % (1 << 32)) - (1 << 31) >= 0)
            comp[int(s[68])] = comp.get(int(s[68]), 0) + 1
            wr[int(s[69]) & 0xFF] = wr.get(int(s[69]) & 0xFF, 0) + 1
            if s[96] & 0xFF:
                flags.append(f"core {j}: flag {int(s[96]):#x}, compute {int(s[68])}, writer {int(s[69]) & 0xFF}, shift flag {sf:#x}")
        out.append(f"HANG streamers chip {c}: GO word {dict(sorted(go.items()))}; shift flag set on {shift}; compute progress {dict(sorted(comp.items()))}; "
                   f"writer progress {dict(sorted(wr.items()))}; stamps 0..3 written since the hub's w0 (by the clock) {fresh} of {len(streamers)}")
        out.append(f"HANG streamers chip {c} with groups: " + ("; ".join(flags[:4]) + (f"; and {len(flags) - 4} more" if len(flags) > 4 else "") if flags else "none"))
    return out


def hang_dump(backend) -> list[str]:
    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent import qstep

    one, step = backend.installed.one, backend.installed.step
    geo = step.geo
    route = lambda d: one.peek(d, osh.HUB["STAMP_OFF"], 4 * fl.STAMP_WORDS, np.uint32)
    try:
        names = list(fl.stamp_names(1))
    except Exception:  # noqa: BLE001
        names = []
    return hang_lines(qstep.read, geo.device_ids, geo.ctrl_noc, [geo.noc[c] for c in geo.streamers], step.base, route, names)


def watched(backend, check=None):
    """The check hook of the MTP layer's launches with a watchdog before it: the hook runs right after the launch is queued (the kernels are compiled by
    then), and the first device read after a launch that never finishes blocks for good.  So the device is synchronized here first, in a thread, for at most
    ``backend.timeout`` seconds: past that the run prints a WATCHDOG line, the HANG lines (``hang_lines``: where the hubs and the cores stopped) and exits 3
    (the runner resets the board).  Behind it, should the wait hold the
    interpreter, ``faulthandler`` prints every thread's stack and exits 1 ten seconds later."""

    import faulthandler

    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    seen = [0]

    def hook(q, position, state):
        if getattr(backend, "mtp_unwatched", False):  # inside a trace capture (mtp_row): no device wait here, the capture's own watchdog covers it
            return
        timeout = float(getattr(backend, "timeout", 300.0))
        program = "the draft program (PD_QSA_MAXSUB)" if os.environ.get("PERSIST_MTP_MAXSUB", "1") != "0" else "the backbone's program"
        seen[0] += 1
        if seen[0] <= 2:  # the log names where a run stopped: the first launches only (a walk has hundreds)
            print(f"mtp_launch: launch {seen[0]} queued: the MTP layer at position {position}, slot {q}, {program}; waiting at most {timeout:.0f} s", flush=True)
        try:
            faulthandler.dump_traceback_later(timeout + 10.0, exit=True, file=sys.__stderr__)
            armed = True
        except (OSError, ValueError, AttributeError):  # no real stderr (a captured test run): the thread's watchdog alone
            armed = False
        try:
            import threading

            import ttnn

            th = threading.Thread(target=lambda: ttnn.synchronize_device(backend.mesh), daemon=True)
            th.start()
            th.join(timeout)
            if th.is_alive():
                print(f"WATCHDOG: mtp_launch: the MTP layer's launch at position {position} (slot {q}, {program}) did not finish in {timeout:.0f} s; "
                      "reading where it stopped, then exiting 3 for a board reset", flush=True)
                if armed:  # the read-back is raw core reads (no dispatch); a minute for it
                    faulthandler.dump_traceback_later(60.0, exit=True, file=sys.__stderr__)
                try:
                    dump = getattr(backend, "mtp_hang_dump", None)  # mtp_row: the lines of every launch kind of a draft row
                    for line in (dump() if dump is not None else hang_dump(backend)):
                        print(line, flush=True)
                except BaseException as e:  # noqa: BLE001
                    print(f"HANG the read-back failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
                os._exit(3)
        finally:
            if armed:
                faulthandler.cancel_dump_traceback_later()
        if seen[0] <= 2:
            print(f"mtp_launch: launch {seen[0]} came back", flush=True)
        if check is not None:
            check(q, position, state)

    return hook


def draft_program(layer, layer_route) -> None:
    """The MTP layer's forward runs inside ``LayerRoute.draft``: its launches are the draft layer's program of its own (its streamers and QSA hub built with
    PD_QSA_MAXSUB: the attention subtracts each head's maximum score), and the backbone's program is not touched."""

    original = layer.forward_decode

    def forward_decode(*args, **kwargs):
        with layer_route.draft():
            return original(*args, **kwargs)

    layer.forward_decode = forward_decode


def prime(backend, greedy) -> None:
    """One backbone step before the first MTP launch, as in serving, where the draft launch always follows a backbone step: ``layer_route`` builds a
    QSA layer's launch from the latest GDN launch's heads and route hub (it refuses to run a QSA launch first), and the QSA launches and the
    position scalar, hub words and rings the step leaves are what the MTP launch finds.  The step is the served build's one-row step at position 0 on
    the prompt's first token (the target state moves on one token, which the drafts' inputs do not use)."""

    backend.step(int(greedy.prompt[0]), 0, False)


def refresh(backend, step, log=print) -> None:
    """Just before the MTP layer's launch: the second hub's and the streamers' state written again (the rings kept).  The route hub's region range is
    allocated on the route hub's core only, so the eager programs that run between launches (the attention GR read, the mixers) use it on every other
    core and overwrite the constants and scratch the launch expects (the ones tiles, the zeros).  The backbone's launches follow one another with no
    eager program between them, so only this layer's needs it.  The first rows log how many cores had been overwritten.
    ``backend.mtp_refresh = False`` (stage D3, mtp_row): nothing is waited for or written, since a trace cannot hold the host's writes; the rows
    then run on the constants as the launches and the programs between them leave them (``QsaStep.clobbered`` counts the cores that lost them)."""

    if not getattr(backend, "mtp_refresh", True):
        return
    import ttnn

    ttnn.synchronize_device(backend.mesh)
    if refresh.logged < 4:
        refresh.logged += 1
        bad, total = step.clobbered()
        log(f"mtp_launch: REFRESH before the launch, {bad} of {total} cores had their constants overwritten by the eager programs before it")
    step.reset(keep_rings=True)


refresh.logged = 0


def feed_block(layer, one, copy=None, refresh=None) -> None:
    """The launch reads its input from OneShot's block tensor, which a backbone layer's launch before it writes.  The MTP layer's attention GR read is
    the eager op, whose output is a tensor of its own that the decoder layer frees before the route runs (the launch is deferred to the route, so it
    would read a freed tensor).  So the attention's input is copied into the block tensor, in place, and the launch is handed that.  ``refresh``: called
    after the copy, before the launch is made (the eager programs have all run)."""

    if copy is None:
        import ttnn

        copy = ttnn.copy
    launch_attention = layer.attention.forward_decode

    def forward_decode(hidden_sharded, state, **kwargs):
        if hidden_sharded is not None and hidden_sharded is not one.block:
            copy(hidden_sharded, one.block)
            hidden_sharded = one.block
        if refresh is not None:
            refresh()
        return launch_attention(hidden_sharded, state, **kwargs)

    layer.attention.forward_decode = forward_decode


class ProbeMtp(mtp_drafts.ChipMtp):
    """``ChipMtp`` for the D1 check: the same rows, with the layer's input and output and the head's two top logits kept on the host.

    ``launch=False``: the eager layer, the whole row inside the room.  ``launch=True``: the input mixer inside the room, the input handed to the
    layer through the host (exact: the mixer's output is bf16), the layer outside it as the persistent launch (hooks installed), then the
    final mixer and the head.  Both run the head on the full logits.  ``records``: a dict a row; ``kind`` is set by the walk."""

    def __init__(self, backend, launch: bool):
        super().__init__(backend.model, backend.mtp_components, backend.harness, room=backend.room)
        self.launch, self.backend, self.records, self.kind = launch, backend, [], "prefill"
        self.recorder = None  # d1b's StageRecorder
        self.needs_p1 = False  # the walk is on P_1 throughout

    def session(self):
        return contextlib.nullcontext()

    def _room(self):
        return self.room.freed() if self.room is not None else contextlib.nullcontext()

    def _host(self, tensor) -> np.ndarray:
        return np.asarray(self.harness.download_sharded(tensor).reshape(-1).numpy(), np.float32)

    def _layer_and_head(self, mixed, state, position, retain, predict, rec):
        import ttnn

        mesh = self.harness.mesh_device
        rope = self.rope.for_position(position)
        ttnn.synchronize_device(mesh)
        t0 = time.time()
        try:
            result = self.layer.forward_decode(mixed, state, token_id=None, cos=rope.cos, sin=rope.sin, block_start_cos=rope.block_start_cos,
                                               block_start_sin=rope.block_start_sin, reuse_qsa_selection=None, retain_input_state=retain,
                                               return_routing=False)
            ttnn.synchronize_device(mesh)
        finally:
            rope.deallocate()
        rec["layer_s"] = time.time() - t0
        if result.state.position != position + 1:
            raise RuntimeError(f"the MTP layer advanced to {result.state.position}, not {position + 1}")
        residual = result.residual_sharded
        if residual.memory_config().buffer_type == ttnn.BufferType.L1:
            moved = ttnn.to_memory_config(residual, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(residual)
            residual = moved
        if self.kind != "extension":
            rec["residual"] = self._host(residual)
        if self.recorder is not None:
            self.recorder.put("layer.out", residual)
            if self.launch:
                self.recorder.peek_hub(self.backend.installed.one)
        prediction = None
        if predict:
            hidden = self.final_mixer(residual)
            logits = self.lm_head(hidden)
            try:
                full = self.lm_head.gather_full_logits(logits)
                try:
                    host = ttnn.to_torch(ttnn.get_device_tensors(full)[0]).float().reshape(-1).numpy()
                finally:
                    ttnn.deallocate(full)
            finally:
                ttnn.deallocate(logits.tensor)
                ttnn.deallocate(hidden)
            rec.update(top2(host))
            prediction = self.argmax(host)
            rec["pred"] = prediction
        return result.state, residual, prediction

    def row(self, token: int, root, state, position: int, retain: bool, predict: bool):
        import torch
        import ttnn

        rec = {"kind": self.kind, "position": position, "token": int(token)}
        if self.recorder is not None:
            self.recorder.begin_row(position)
        embedding = self._embed(token)
        if self.launch:
            with self._room():
                try:
                    mixed = self.input_mixer(embedding, root)
                finally:
                    ttnn.deallocate(embedding)
                host = self._host(mixed)
                ttnn.deallocate(mixed)
            if self.kind != "extension":
                rec["mixed"] = host
            mixed = self.harness.upload_sharded(torch.from_numpy(host.reshape(1, BRANCHES, 1, HIDDEN)))
            out = self._layer_and_head(mixed, state, position, retain, predict, rec)
        else:
            with self._room():
                try:
                    mixed = self.input_mixer(embedding, root)
                finally:
                    ttnn.deallocate(embedding)
                if self.kind != "extension":
                    rec["mixed"] = self._host(mixed)
                out = self._layer_and_head(mixed, state, position, retain, predict, rec)
        self.records.append(rec)
        return out


def walk(drafter, ops, greedy: rounds.Greedy, k: int = 4, log=print):
    """``mtp_replay.build_table`` with the rows' tags and records: the table, and per position the records of the rows that made d_1 .. d_k."""

    n, S, finals = len(greedy.prompt), greedy.tokens, greedy.finals
    ops.kind = "prefill"
    drafter.start(greedy.prompt, [finals[t] for t in range(n)], S[0])
    q1 = ops.records[-1]
    drafts, rows = {}, {}
    t0 = time.time()
    for m in range(1, len(S)):
        p = n + m - 1
        ops.kind = "extension"
        n0 = len(ops.records)
        drafts[p] = drafter.propose(S[:m], k)
        rows[p] = [q1] + ops.records[n0:]
        ops.kind = "align"
        drafter.observe(rounds.RoundRecord("one", p, S[m - 1], [], [S[m]], 0, [S[m]]), [types.SimpleNamespace(final=finals[p])])
        q1 = ops.records[-1]
    log(f"mtp_launch: drafts d_1 .. d_{k} at {len(drafts)} positions in {time.time() - t0:.0f} s")
    return mtp_replay.DraftTable(n, drafts, {key: float(v) for key, v in drafter.stats.items()}), rows


def aligned(ops) -> list[dict]:
    return [r for r in ops.records if r["kind"] in ("prefill", "align")]


def residual_rms(eager: ProbeMtp, launch: ProbeMtp) -> list[float]:
    """rms_rel of the launch against the eager layer on every alignment row; refuses rows whose inputs differ (they must be the same bits)."""

    a, b = aligned(eager), aligned(launch)
    if len(a) != len(b):
        raise RuntimeError(f"{len(a)} eager alignment rows, {len(b)} launch rows")
    out = []
    for x, y in zip(a, b):
        if (x["position"], x["token"]) != (y["position"], y["token"]) or not np.array_equal(x["mixed"], y["mixed"]):
            raise RuntimeError(f"the alignment row at {x['position']} had other input in the two runs")
        out.append(rms_rel(y["residual"], x["residual"]))
    return out


def same_bits(first: ProbeMtp, second: ProbeMtp) -> bool:
    a, b = aligned(first), aligned(second)
    return len(a) == len(b) and all(np.array_equal(x["residual"], y["residual"]) for x, y in zip(a, b))


def millis(ops) -> dict:
    s = np.array([r["layer_s"] for r in ops.records if "layer_s" in r]) * 1000
    return {"rows": int(s.size), "mean": float(s.mean()), "median": float(np.median(s)), "min": float(s.min()), "p95": float(np.percentile(s, 95))} if s.size else {}


def report(lines, gate_lines, items, near_bound: float, listing: int = 80) -> list[str]:
    out = list(lines)
    for name, ok, fig in gate_lines:
        out.append(f"mtp_launch: GATE {'PASS' if ok else 'FAIL'} {name}: {fig}")
    near, total = near_ties(items, near_bound)
    out.append(f"mtp_launch: {total} drafts differ from the eager table's; {near} of them where the launch row's two top logits are within {near_bound} (near-ties)")
    for d in items[:listing]:
        g, e = d["launch_row"], d["eager_row"]
        fmt = lambda r: "n/a" if r is None else f"top {r['top1']} {r['v1']:.3f}, next {r['top2']} {r['v2']:.3f}, margin {r['margin']:.3f}"  # noqa: E731
        out.append(f"mtp_launch: DIFF p {d['position']} d_{d['draft']}: eager {d['eager']} ({fmt(e)}) launch {d['launch']} ({fmt(g)})")
    if len(items) > listing:
        out.append(f"mtp_launch: ... {len(items) - listing} more")
    return out


# ---- d1b: where the launch's values first leave the eager layer's
STAGES = ("gr_read.attention_input", "gr_read.residual", "gr_read.injection", "hub.attn", "attention.out", "hub.xin", "hub.xmid", "hub.z", "hub.svec", "hub.scin",
          "hub.ids", "hub.x4", "hub.xout0", "hub.xout1", "route.out", "layer.out")


def stage_stats(a) -> dict:
    """Finite or not, the RMS and the largest magnitude of the finite values, and how many are not finite."""

    x = np.asarray(a, np.float64).reshape(-1)
    ok = np.isfinite(x)
    f = x[ok]
    return {"n": int(x.size), "bad": int((~ok).sum()), "finite": bool(ok.all()), "rms": float(np.sqrt(np.mean(f**2))) if f.size else float("nan"),
            "max": float(np.abs(f).max()) if f.size else float("nan")}


def first_divergence(rows: dict, big: float = 1e3, rel: float = 0.5):
    """``rows``: {"eager": {stage: array}, "launch": {stage: array}} of one row -> (stage, why) of the first stage in pipeline order where the launch is not
    finite, or its RMS is ``big`` times the eager stage's, or (same size) ``rms_rel`` against the eager stage is over ``rel``; None if there is none.
    The hub's scratch stages have no eager counterpart: only finiteness and a magnitude bound (``big`` x the eager layer's residual's RMS) apply."""

    e, l = rows.get("eager", {}), rows.get("launch", {})
    scale = stage_stats(e["layer.out"])["rms"] if "layer.out" in e else None
    for name in STAGES:
        if name not in l:
            continue
        s = stage_stats(l[name])
        if not s["finite"]:
            return name, f"{s['bad']} of {s['n']} values are not finite"
        if name in e:
            t = stage_stats(e[name])
            if np.asarray(e[name]).size == np.asarray(l[name]).size:
                r = rms_rel(l[name], e[name])
                if r > rel:
                    return name, f"rms_rel {r:.3g} against the eager stage (RMS {s['rms']:.3g} against {t['rms']:.3g})"
            elif t["rms"] > 0 and s["rms"] > big * t["rms"]:
                return name, f"RMS {s['rms']:.3g} against the eager stage's {t['rms']:.3g}"
        elif name.startswith("hub.") and scale and s["max"] > big * max(scale, 1e-9) and name != "hub.ids":
            return name, f"magnitude {s['max']:.3g} against the eager layer's residual RMS {scale:.3g}"
    return None


class StageRecorder:
    """The layer's stages on the host, by run ("eager", "launch") and row: ``put`` takes a device tensor (None on a read that fails, with the error
    kept), ``peek_hub`` the route hub's scratch regions after a launch."""

    PEEKS = (("hub.attn", "ATTN_OFF", 2560, np.float32), ("hub.xin", "XIN_OFF", 8192, "bf16"), ("hub.xmid", "XMID_OFF", 8192, "bf16"),
             ("hub.z", "Z_OFF", 10240, np.float32), ("hub.svec", "SVEC_OFF", 8192, np.float32), ("hub.scin", "SCIN_OFF", 4096, np.float32),
             ("hub.ids", "KEPT_OFF", 40, np.uint32), ("hub.x4", "X4_OFF", 10240, np.float32), ("hub.xout0", "XOUT_OFF", 8192, "bf16"))

    def __init__(self, harness):
        self.harness, self.run, self.rows, self.errors, self.positions = harness, "eager", {"eager": [], "launch": []}, [], {"eager": [], "launch": []}

    def begin_row(self, position):
        self.rows[self.run].append({})
        self.positions[self.run].append(position)

    @property
    def cur(self) -> dict:
        return self.rows[self.run][-1]

    def put(self, name, tensor):
        if not self.rows[self.run]:
            return
        try:
            self.cur[name] = np.asarray(self.harness.download_sharded(tensor).reshape(-1).numpy(), np.float32)
        except Exception as e:  # noqa: BLE001 - a diagnostic: the stage is absent, the reason kept
            self.errors.append(f"{self.run} {name}: {type(e).__name__}: {str(e)[:120]}")

    def peek_hub(self, one):
        import ttnn

        ttnn.synchronize_device(one.mesh)
        from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

        for name, key, n, dtype in self.PEEKS:
            try:
                self.cur[name] = np.concatenate([np.asarray(one.peek(d, osh.HUB[key], n, dtype), np.float64) for d in one.geo.device_ids])
            except Exception as e:  # noqa: BLE001
                self.errors.append(f"launch {name}: {type(e).__name__}: {str(e)[:120]}")
        try:
            self.cur["hub.xout1"] = np.concatenate([np.asarray(one.peek(d, osh.HUB["XOUT_OFF"] + 8192, 8192, "bf16"), np.float64) for d in one.geo.device_ids])
        except Exception as e:  # noqa: BLE001
            self.errors.append(f"launch hub.xout1: {type(e).__name__}: {str(e)[:120]}")


def wrap_layer(layer, rec: StageRecorder):
    """Record the decoder layer's stages as they pass: the attention GR read's outputs, the attention's output (before the route for the eager layer,
    whose route frees it; after it for the launch, which fills it there) and the route's output.  -> the undo."""

    gr, att = layer.attention_gr, layer.attention
    read, route = gr.read, layer._route_through_gr_and_moe

    def read_w(residual):
        out = read(residual)
        rec.put("gr_read.attention_input", out[0])
        rec.put("gr_read.residual", out[1].residual)
        if getattr(out[1], "injection", None) is not None:
            rec.put("gr_read.injection", out[1].injection)
        return out

    def route_w(attention_hidden, state, **kw):
        if rec.run == "eager":
            rec.put("attention.out", attention_hidden)
        out = route(attention_hidden, state, **kw)
        if rec.run == "launch":
            rec.put("attention.out", attention_hidden)
        rec.put("route.out", out[0])
        return out

    gr.read, layer._route_through_gr_and_moe = read_w, route_w

    def undo():
        gr.read, layer._route_through_gr_and_moe = read, route

    return undo


def runs_of(indices) -> list[tuple[int, int]]:
    out = []
    for i in (int(v) for v in indices):
        if out and i == out[-1][1] + 1:
            out[-1] = (out[-1][0], i)
        else:
            out.append((i, i))
    return out


def bad_pattern(name: str, a, chips: int = 4, limit: int = 24) -> list[str]:
    """Where the values that are not finite lie: per chip (equal slices), as runs of consecutive indexes, and per 32-, 128- and 256-value group
    (a tile row, a key's row, a head), each group as index:count of its bad values."""

    x = np.asarray(a, np.float64).reshape(-1)
    bad = ~np.isfinite(x)
    if not bad.any():
        return [f"mtp_launch: D1B PATTERN {name}: all {x.size} values finite"]
    per = x.size // chips
    out = [f"mtp_launch: D1B PATTERN {name}: {int(bad.sum())} of {x.size} not finite; per chip {[int(bad[c * per:(c + 1) * per].sum()) for c in range(chips)]} of {per}"]
    runs = runs_of(np.flatnonzero(bad))
    out.append(f"mtp_launch: D1B PATTERN {name}: {len(runs)} runs of consecutive bad values, the first {min(limit, len(runs))}: "
               + ", ".join(f"{s}-{e}" if s != e else str(s) for s, e in runs[:limit]))
    for g in (32, 128, 256):
        n = x.size // g * g
        counts = bad[:n].reshape(-1, g).sum(1)
        nz = np.flatnonzero(counts)
        full = int((counts == g).sum())
        out.append(f"mtp_launch: D1B PATTERN {name}: {len(nz)} of {len(counts)} groups of {g} hold bad values, {full} groups entirely; "
                   + ", ".join(f"{int(i)}:{int(counts[i])}" for i in nz[:limit]) + (" ..." if len(nz) > limit else ""))
    return out


def bad_counts(raw: bytes) -> tuple[int, int]:
    """(float32 values not finite, bfloat16 values not finite) in these bytes read both ways."""

    b = np.frombuffer(raw[: len(raw) // 4 * 4], np.uint8)
    f32 = int((~np.isfinite(b.view(np.float32))).sum())
    u16 = np.frombuffer(raw[: len(raw) // 2 * 2], np.uint16).astype(np.uint32) << 16
    return f32, int((~np.isfinite(u16.view(np.float32))).sum())


def hub2_regions(qh: dict, q: int, slots: int = 9) -> list[tuple[str, int, int]]:
    """(name, offset, bytes) of the QSA hub's regions that hold values: the streamers' partials, the gate and gated slabs, the output, the pieces."""

    regs = [("XIN", qh["XIN"], 4 * 1280 * 2), ("XQ", qh["XQ"], 1024), ("SS", qh["SS"], 2048), ("GATEF", qh["GATEF"], 8192), ("W", qh["W"], 4096),
            ("CS", qh["CS"], 1024), ("GATE", qh["GATE"], 4096), ("RES(gated)", qh["RES"], 4096), ("XG", qh["XG"], 4 * 3072), ("OUTP", qh["OUTP"], 4 * 4096),
            ("OUT", qh["OUT"], 4096), ("RING q", qh["RING"] + q * 4096, 4096), ("RING 11", qh["RING"] + 11 * 4096, 4096)]
    return regs + [(f"SLOT{i}", qh["SLOT"] + i * 4096, 4096) for i in range(slots)]


def gate_lines(c: int, gatef: bytes, res: bytes, slots: list[bytes], part: bytes) -> list[str]:
    """One chip's gate against its gated values: the sigmoid's input (the hub's two fp32 slabs, 1024 and 512 values) beside which gated values are not
    finite (bf16, the same order), the largest values of the hub's slots, and of the streamers' partial slabs."""

    g32 = np.frombuffer(gatef, np.float32)
    gate = np.concatenate([g32[:1024], g32[1024:1536]]).astype(np.float64)
    gated = (np.frombuffer(res[:3072], np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    bad = ~np.isfinite(gated)
    big = lambda t: (int((np.abs(gate) > t).sum()), int((bad & (np.abs(gate) > t)).sum()))
    g = lambda a: f"min {a.min():.3g} max {a.max():.3g}" if a.size else "none"
    out = [f"mtp_launch: D1B GATE chip {c}: gate {g(gate)}, rms {np.sqrt(np.mean(gate**2)):.3g}; gated not finite {int(bad.sum())} of {bad.size}; "
           f"gate of the bad ones {g(gate[bad])}; of the finite ones {g(gate[~bad])}; |gate| over 8: {big(8)}, over 20: {big(20)}, over 80: {big(80)} (count, of them bad)"]
    mx = lambda raw: (lambda x: float(np.abs(x[np.isfinite(x)]).max()) if np.isfinite(x).any() else float("nan"))(np.frombuffer(raw, np.float32))
    out.append(f"mtp_launch: D1B GATE chip {c}: largest finite |value| per hub slot (f32) " + ", ".join(f"{i}:{mx(r):.3g}" for i, r in enumerate(slots))
               + f"; of the 40 partial slabs: max {max(mx(part[j * 8192:(j + 1) * 8192]) for j in range(40)):.3g}")
    return out


def audit_hub2(read, devices, qh: dict, q: int, streamers: int = 40) -> list[str]:
    """After a launch, per chip: which of the QSA hub's regions hold values that are not finite (read as float32 and as bfloat16), and which of the
    streamers' 8192-byte partial slabs (the gated partials before the hub's sum).  ``read(device, offset, nbytes) -> bytes``."""

    out = []
    for c, d in enumerate(devices):
        bad = []
        for name, off, n in hub2_regions(qh, q):
            f, b = bad_counts(read(d, off, n))
            if f or b:
                bad.append(f"{name} f32 {f} bf16 {b}")
        slabs = []
        part = read(d, qh["PART"], streamers * 8192)
        for j in range(streamers):
            f, b = bad_counts(part[j * 8192:(j + 1) * 8192])
            if f or b:
                slabs.append(f"{j}:f32 {f}/bf16 {b}")
        out += gate_lines(c, read(d, qh["GATEF"], 8192), read(d, qh["RES"], 3072), [read(d, qh["SLOT"] + i * 4096, 4096) for i in range(9)], part)
        out.append(f"mtp_launch: D1B AUDIT chip {c} hub 2 regions not finite: {'; '.join(bad) if bad else 'none'}; partial slabs not finite "
                   f"({len(slabs)} of {streamers}): {', '.join(slabs[:20]) if slabs else 'none'}")
    return out


def _words(o, path: str = "") -> dict:
    out = {}
    if isinstance(o, (list, tuple)):
        for n, v in enumerate(o):
            out.update(_words(v, f"{path}[{n}]"))
    elif isinstance(o, (int, np.integer)) and not isinstance(o, bool):
        out[path] = int(o)
    elif hasattr(o, "__dict__") and "ttnn" not in type(o).__module__ and not callable(o):
        for k, v in vars(o).items():
            if k in ("reader", "writer", "compute", "hub_rt", "ranks"):
                out.update(_words(v, f"{path}.{k}"))
    return out


FRONT_WORDS = ("position or its tensor", "K|V cache address", "block keys address", "cos table", "sin table", "rotation weights tile store", "strip bank (q % 8)",
               "strip offset in the bank ((q // 8) * 4096)", "block (input) address", "output tensor address")
READER_WORDS = ("streamer's lane (j // R)", "block keys address", "K|V cache address", "region base", "streamer index", "zeros tensor", "tile rows word")
WRITER_WORDS = ("region base", "hub noc x", "hub noc y", "hub address", "streamer index", "sent", "tile rows word")


def word_meaning(kind: str, i: int, n: int) -> str:
    if kind == "hub_rt":
        return FRONT_WORDS[i - (n - 10)] if i >= n - 10 else "route words before the front arguments (rank, hub, region, semaphores, K, position, rects)"
    if kind == "reader":
        if i < len(READER_WORDS):
            return READER_WORDS[i]
        return ("strip address + the streamer's offset", "strip tiles", "projection tiles")[i - (n - 3)] if i >= n - 3 else "tile rows (padded)"
    if kind == "writer":
        return WRITER_WORDS[i] if i < len(WRITER_WORDS) else "tile rows, output addresses, or a projection row's place in the hub region (a ring slot's address moves with q)"
    return "compute word"


def arg_diff_lines(a, b, qa: int, qb: int, limit: int = 3) -> list[str]:
    """Every runtime-argument word of the QSA hub (``hub_rt``) and the streamers' three kernels (reader, writer, compute) that differs between two
    ``QsaStep.pieces`` (layer slot ``qa`` and ``qb``), grouped by kernel and word index across ranks and streamers, with what the word is."""

    import re

    wa, wb = _words(a), _words(b)
    groups, lens = {}, {}
    for path in sorted(set(wa) | set(wb)):
        if wa.get(path) == wb.get(path):
            continue
        m = re.match(r"\.ranks\[(\d+)\]\.(hub_rt|reader|writer|compute)(?:\[(\d+)\]\[1\])?\[(\d+)\]$", path)
        if not m:
            groups.setdefault(("other", path), []).append((wa.get(path), wb.get(path)))
            continue
        kind, idx = m.group(2), int(m.group(4))
        groups.setdefault((kind, idx), []).append((wa.get(path), wb.get(path)))
    for kind in ("hub_rt", "reader", "writer", "compute"):
        for rank in a.ranks[:1]:
            seq = getattr(rank, kind)
            lens[kind] = len(seq) if kind == "hub_rt" else (len(seq[0][1]) if seq else 0)
    out = [f"mtp_launch: D1B ARGS slot {qa} against slot {qb}: {sum(len(v) for v in groups.values())} differing words in {len(groups)} places"]
    for (kind, idx), pairs in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1] if isinstance(kv[0][1], int) else 0)):
        distinct = sorted(set(pairs), key=lambda p: (p[0] is None, p[0] or 0))
        what = word_meaning(kind, idx, lens.get(kind, 0)) if kind != "other" else str(idx)
        out.append(f"mtp_launch: D1B ARGS {kind}[{idx}] ({what}): {len(pairs)} words, {len(distinct)} distinct; "
                   + ", ".join(f"{x}->{y}" for x, y in distinct[:limit]) + (" ..." if len(distinct) > limit else ""))
    return out


def weight_lines() -> list[str]:
    """The MTP layer's host weights beside layer 47's (a scale or layout the launch's strips would inherit): finite, RMS, largest value."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

    out = []
    for L in (47, MTP_LAYER):
        w = fl.Weights(L, 1)
        f = w.fixed(0)
        parts = [f"{k[0]}{k[1]} rms {stage_stats(v)['rms']:.3g} max {stage_stats(v)['max']:.3g}" for k, v in sorted(f.items())]
        g = stage_stats(w.gamma(0))
        out.append(f"mtp_launch: WEIGHTS layer {L}: gamma rms {g['rms']:.3g} max {g['max']:.3g}; " + "; ".join(parts))
    return out


def softmax_form_lines(rec: StageRecorder, checker) -> list[str]:
    """Which softmax each layer's attention output follows, row by row: the float64 attention on the launch's own query and cache with the
    exact softmax, and with the scores rounded to BF16 before the maximum (the eager ``sparse_sdpa`` packs them into a BF16 buffer).  The
    eager layer nearer the BF16 form and the launch nearer the exact one says the layers' difference is the eager scores' rounding."""

    out = []
    for r, f in zip(checker.records, checker.refs):
        p = r.get("position")
        out.append(f"mtp_launch: D1B SOFTMAX position {p}: {r.get('attended_rows')} attended rows; float64 on the launch's query and cache: BF16 scores move the gated "
                   f"values by rms_rel {r.get('bf16_scores_effect', float('nan')):.4g}, the exact-weight query by {r.get('exact_query_effect', float('nan')):.4g}; the launch's gated "
                   f"values against the exact softmax {r.get('gated', float('nan')):.4g}, against the BF16-score softmax {r.get('gated_against_bf16_scores', float('nan')):.4g}")
        for run in ("eager", "launch"):
            i = rec.positions[run].index(p) if p in rec.positions[run] else None
            a = rec.rows[run][i].get("attention.out") if i is not None else None
            if a is None or np.asarray(a).size != f["out_ref"].size:
                continue
            out.append(f"mtp_launch: D1B SOFTMAX position {p}: the {run} layer's attention.out against the exact softmax rms_rel {rms_rel(a, f['out_ref']):.4g}, "
                       f"against the BF16-score softmax {rms_rel(a, f['out_ref_bf16_scores']):.4g}")
    return out


def diagnose_lines(rec: StageRecorder) -> list[str]:
    out = []
    for i in range(min(len(rec.rows["eager"]), len(rec.rows["launch"]))):
        e, l = rec.rows["eager"][i], rec.rows["launch"][i]
        out.append(f"mtp_launch: D1B row {i} (position {rec.positions['launch'][i]})")
        for name in STAGES:
            if name not in e and name not in l:
                continue
            fmt = lambda a: "absent" if a is None else (lambda s: f"{'finite' if s['finite'] else 'NOT FINITE (' + str(s['bad']) + ' of ' + str(s['n']) + ')'} rms {s['rms']:.4g} max {s['max']:.4g}")(stage_stats(a))  # noqa: E731
            both = name in e and name in l and np.asarray(e[name]).size == np.asarray(l[name]).size
            rel = f"  rms_rel {rms_rel(l[name], e[name]):.4g}" if both else ""
            out.append(f"mtp_launch: D1B   {name:26s} eager {fmt(e.get(name))} | launch {fmt(l.get(name))}{rel}")
        if "hub.ids" in l:
            out.append(f"mtp_launch: D1B   router ids (chips 0..3 concatenated, 10 each): {np.asarray(l['hub.ids'], np.int64).tolist()}")
        for name in ("hub.attn", "attention.out"):
            if name in l and not stage_stats(l[name])["finite"]:
                out += bad_pattern(name, l[name])
        d = first_divergence({"eager": e, "launch": l})
        out.append(f"mtp_launch: D1B row {i}: " + (f"FIRST DIVERGENCE at {d[0]}: {d[1]}" if d else "no stage diverges"))
    out += [f"mtp_launch: D1B unread: {m}" for m in rec.errors]
    return out


def stats_line(name: str, raw: bytes, dtype: str) -> str:
    if dtype == "bf16":
        x = (np.frombuffer(raw[: len(raw) // 2 * 2], np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        x = np.frombuffer(raw[: len(raw) // 4 * 4], np.float32)
    s = stage_stats(x)
    return f"{name} {'finite' if s['finite'] else 'NOT FINITE (' + str(s['bad']) + ' of ' + str(s['n']) + ')'} rms {s['rms']:.3g} max {s['max']:.3g}"


def act_line(raw: bytes) -> str:
    """The activation rows (four ranks' slices of 1,280 bytes, bf16): the whole, then the not-finite count of each rank's slice (the slice of rank r is the
    one chip r's hub put in the layer-input exchange; after the launch the region holds the gated exchange)."""

    x = (np.frombuffer(raw[: len(raw) // 2 * 2], np.uint16).astype(np.uint32) << 16).view(np.float32)
    per = [int((~np.isfinite(x[r * 640:(r + 1) * 640])).sum()) for r in range(len(x) // 640)]
    return stats_line("ACT", raw, "bf16") + f" (not finite per rank slice {per})"


def streamer_lines(c: int, j: int, read_core, partial: bytes, qc: dict) -> list[str]:
    """One streamer core's QC region on chip ``c``, in the order the attention uses it: the query as received (bf16, 6 heads of 256), the ones tile, the
    mask, the scores it kept, the activation rows, then the partial sum it sent the hub (the hub's slab j)."""

    parts = [stats_line("Q", read_core(qc["Q"], 3072), "bf16"), stats_line("ONES", read_core(qc["ONES"], 2048), "bf16"),
             stats_line("MASK", read_core(qc["MASK"], 2048), "bf16"), stats_line("SCORES", read_core(qc["SCORES"], 512), "bf16"),
             act_line(read_core(qc["ACT"], 5120)), stats_line("partial sent to the hub", partial, "f32")]
    return [f"mtp_launch: D1B STREAMER chip {c} core {j}: " + "; ".join(parts)]


def ring_lines(step, q: int, label: str) -> list[str]:
    """Ring slot ``q`` of the QSA hub on every chip (4,096 bytes at the region's RING + q * 4096): not finite and nonzero counts, as float32 and bf16."""

    from models.demos.blackhole.qwen38_flash_next.persistent import qstep

    out = []
    for c, d in enumerate(step.geo.device_ids):
        raw = bytes(step.peek(d, qstep.QH["RING"] + q * 4096, 4096, np.uint8))
        f, b = bad_counts(raw)
        out.append(f"mtp_launch: D1B SLOT {label}: ring {q} chip {c}: not finite f32 {f} bf16 {b}, nonzero bytes {int(np.count_nonzero(np.frombuffer(raw, np.uint8)))} of 4096")
    return out


def page_lines(step, q: int, label: str) -> list[str]:
    """Rotation page ``q`` of the weight store read back from each chip against the host tile it was built from."""

    import ttnn

    out = []
    if q >= len(step._tiles):
        return [f"mtp_launch: D1B PAGE {label}: no host tile for page {q}"]
    for c, t in enumerate(ttnn.get_device_tensors(step.wstore)):
        page = ttnn.to_torch(t).float().numpy().reshape(-1, 1024)[q].astype(np.float64)
        s = stage_stats(page)
        diff = float(np.abs(page - step._tiles[q].astype(np.float64)).max()) if s["finite"] else float("nan")
        out.append(f"mtp_launch: D1B PAGE {label}: rotation page {q} chip {c}: {'finite' if s['finite'] else 'NOT FINITE'} rms {s['rms']:.3g}, largest difference from the host tile {diff:.3g}")
    return out


def strip_lines(layer: int, strip: dict, rank_chips: int = 4) -> list[str]:
    """Layer ``layer``'s strip read back from the chips tile by tile against its host build (``fixed_banks``): how many units and tiles it was built with,
    and the first unit (streamer, ordinal, kind) whose tiles are not finite or differ by more than the 8-bit format's step (rms_rel over 0.1)."""

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

    banks, info, T = fl.fixed_banks(strip["weights"], strip["plan"])
    host = banks.reshape(rank_chips, 32, fl.BANKS, T, 32)
    plan = strip["plan"]
    units = sum(len(p) for p in plan)
    tiles = sum(u.tiles for p in plan for _, u, _, _ in p)
    out = [f"mtp_launch: D1B STRIP layer {layer}: {len(plan)} streamers, {units} units, {tiles} tiles, {T} tiles a bank, format {strip['dtype']}"]
    first = None
    nonzero_host = 0
    for c, t in enumerate(ttnn.get_device_tensors(strip["tensor"])[:rank_chips]):
        dev = ttnn.to_torch(t).float().numpy().reshape(32, fl.BANKS, T, 32)
        for j, p in enumerate(plan):
            bank, at = j // fl.R, info[j][0]
            for ordinal, (kind, u, _, _) in enumerate(p):
                for i in range(u.tiles):
                    a, b = dev[:, bank, at + i, :].astype(np.float64), host[c, :, bank, at + i, :].astype(np.float64)
                    nonzero_host += int(np.count_nonzero(b))
                    bad = not np.isfinite(a).all() or rms_rel(a, b) > 0.1
                    if bad and first is None:
                        first = (c, j, ordinal, kind, i, at + i, "not finite" if not np.isfinite(a).all() else f"rms_rel {rms_rel(a, b):.3g}")
                at += u.tiles
    out.append(f"mtp_launch: D1B STRIP layer {layer}: " + ("every tile reads back finite and within the format's step of the host build" if first is None else
               f"FIRST BAD TILE chip {first[0]} streamer {first[1]} unit {first[2]} (kind {first[3]}) tile {first[4]} of the unit (bank tile {first[5]}): {first[6]}"))
    return out


def maxsub_lines(read, devices, rec: dict, qh: dict) -> list[str]:
    """After a launch with PD_QSA_MAXSUB: per chip, the phase's stamps (entered, DONE 0 as last seen, the count it waited for, the shift sent), how many
    cores reported a maximum (the others sent the sentinel: no blocks), the hub's M a head (the first value of its six -M tiles) beside the float64
    maximum of the device's scores from the QSA check, and the largest exponent after the subtraction.  ``read(device, offset, nbytes) -> bytes``."""

    maxs = qh["RING"] + 13 * 4096
    shift = maxs + 40 * 64
    out = []
    for c, d in enumerate(devices):
        stamps = np.frombuffer(read(d, qh["STAMP"] + 4 * 27, 16), np.uint32)
        slots = np.frombuffer(read(d, maxs, 40 * 64), np.float32).reshape(40, 16)[:, :6]
        reporting = int(((slots > -1.0e38) & np.isfinite(slots)).any(1).sum())
        tiles = (np.frombuffer(read(d, shift, 6 * 64), np.uint16).reshape(6, 32)[:, 0].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        m = -tiles
        top = np.where(np.isfinite(slots), slots, -3.0e38).max(0).astype(np.float64)
        out.append(f"mtp_launch: D1B MAXSUB chip {c}: phase entered {int(stamps[0])}, DONE 0 last seen {int(stamps[1])} of {int(stamps[2])}, shift sent {int(stamps[3])}; "
                   f"{reporting} of 40 cores reported a maximum; hub M {np.round(m, 2).tolist()}; largest reported {np.round(top, 2).tolist()}")
        want = rec.get("logit_head_max") if rec else None
        if want is not None and c < len(want):
            w = np.asarray(want[c], np.float64)
            gap = m - w
            exponent = float((w - m).max())
            line = (f"mtp_launch: D1B MAXSUB chip {c}: float64 maximum of the device's scores {np.round(w, 2).tolist()}; M - maximum {np.round(gap, 3).tolist()}; "
                    f"largest exponent after the subtraction {exponent:.3g}")
            if not np.isfinite(m).all() or (gap < -1.0).any() or (gap > np.maximum(2.0, 0.01 * np.abs(w))).any() or not reporting:
                line += "; FIRST DIVERGENCE at maxsub.M: the hub's maximum is not the scores' (rounded up to bfloat16, within the score error)"
            out.append(line)
    return out


class Audit:
    """After each launch of the MTP layer (called from the QSA check hook): the hub 2 regions and partial slabs that are not finite, the K|V cache and
    block keys the launch was handed read back from the chips, whether the launch's address words are those tensors', and (first call) the runtime
    words of this slot's launch against slot 11's (layer 47's)."""

    def __init__(self, backend, step, control_q=None):
        self.backend, self.step, self.control_q, self.calls = backend, step, control_q, 0

    def __call__(self, q, position, state, rec=None) -> list[str]:
        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent import qstep

        step, one = self.step, self.backend.installed.one
        ttnn.synchronize_device(self.backend.mesh)
        out = [f"mtp_launch: D1B AUDIT position {position}, slot {q}"]
        out += ring_lines(step, q, f"after the launch at position {position}") + page_lines(step, q, f"after the launch at position {position}")
        if os.environ.get("PERSIST_MTP_MAXSUB", "1") != "0" and q == 12:
            out += maxsub_lines(lambda d, off, n: bytes(step.peek(d, off, n, np.uint8)), step.geo.device_ids, rec, qstep.QH)
        out += audit_hub2(lambda d, off, n: bytes(step.peek(d, off, n, np.uint8)), step.geo.device_ids, qstep.QH, q)
        part = lambda d: bytes(step.peek(d, qstep.QH["PART"], 40 * 8192, np.uint8))
        for c, d in enumerate(step.geo.device_ids):
            blob = part(d)
            for j in (0, 1, 20):
                out += streamer_lines(c, j, lambda off, n, d=d, j=j: qstep.read(d, step.geo.noc[step.geo.streamers[j]], step.base + off, n), blob[j * 8192:(j + 1) * 8192], qstep.QC)
        cache, keys = state.packed_kv_cache, state.compressed_index_cache
        for name, t in (("K|V cache", cache), ("block keys", keys)):
            per = []
            for c, dev in enumerate(ttnn.get_device_tensors(t)):
                x = ttnn.to_torch(dev).float().numpy()
                per.append(f"chip {c}: {int((~np.isfinite(x)).sum())} not finite, {int((x != 0).sum())} nonzero of {x.size}")
            out.append(f"mtp_launch: D1B AUDIT {name} at {t.buffer_address()} read back: " + "; ".join(per))
        pa = step.pieces(q, position, cache, keys, one.block)
        r = pa.ranks[0].reader[0][1]
        out.append(f"mtp_launch: D1B AUDIT the launch's address words: keys {r[1]} (tensor {keys.buffer_address()}), cache {r[2]} (tensor {cache.buffer_address()})")
        if self.calls == 0 and q != 11:
            out += arg_diff_lines(step.pieces(11, position, cache, keys, one.block), pa, 11, q)
        self.calls += 1
        return out


def cpp_constants(*paths) -> dict:
    """The integer ``constexpr`` constants of these C++ headers, evaluated in order (a name may use the ones before it)."""

    import re

    env: dict = {}
    for path in paths:
        text = re.sub(r"//[^\n]*", "", Path(path).read_text())
        for m in re.finditer(r"constexpr\s+uint32_t\s+([^;]+);", text):
            for part in re.split(r",\s*(?=[A-Za-z_]\w*\s*=)", m.group(1)):
                name, _, expr = part.partition("=")
                try:
                    env[name.strip()] = int(eval(re.sub(r"(\d)u\b", r"\1", expr.strip().replace("static_cast<uint32_t>", "int")), {"__builtins__": {}}, dict(env)))
                except Exception:  # noqa: BLE001 - a constant that is not plain arithmetic of earlier ones
                    pass
    return env


def region_map(qh: dict, rings: int) -> list[tuple[str, int, int]]:
    """The QSA hub's regions as (name, start, end), by start, with ``rings`` rings after the scratch."""

    spans = [("STAMP..XI", qh["STAMP"], qh["XI"] + 4 * qh["XI_STRIDE"]), ("PART", qh["PART"], qh["GATE"]), ("GATE", qh["GATE"], qh["RES"]), ("RES", qh["RES"], qh["XG"]),
             ("XG", qh["XG"], qh["OUTP"]), ("OUTP", qh["OUTP"], qh["OUT"]), ("OUT", qh["OUT"], qh["OUT"] + 4096), ("XIN", qh["XIN"], qh["XQ"]), ("XQ", qh["XQ"], qh["SLOT"]),
             ("SLOT", qh["SLOT"], qh["SS"]), ("SS", qh["SS"], qh["GATEF"]), ("GATEF", qh["GATEF"], qh["ONES"]), ("ONES", qh["ONES"], qh["W"]), ("W", qh["W"], qh["CS"]),
             ("CS", qh["CS"], qh["TMP"]), ("TMP", qh["TMP"], qh["RING"])]
    return sorted(spans + [(f"RING{q}", qh["RING"] + q * 4096, qh["RING"] + (q + 1) * 4096) for q in range(rings)], key=lambda r: r[1])


def overlaps(regions) -> list[tuple[str, str]]:
    return [(a[0], b[0]) for a, b in zip(regions, regions[1:]) if b[1] < a[2]]


def layout_lines(qh: dict, constants: dict) -> list[str]:
    """The region map with 12 and 13 rings side by side, and the other layouts that use the range after the twelfth ring."""

    out = []
    for n in (12, 13):
        regs = region_map(qh, n)
        out.append(f"mtp_launch: D1B LAYOUT {n} rings: region {regs[-1][2]} bytes, overlaps {overlaps(regs) or 'none'}; rings at {qh['RING']}..{qh['RING'] + n * 4096}")
    if {"U_RING", "N_LAYERS"} <= set(constants):
        raw = constants["U_RING"] + constants["N_LAYERS"] * 4096
        out.append(f"mtp_launch: D1B LAYOUT the rows program (qsa_rows.hpp) puts its raw-key area (H_RAW) at {raw}, the place of ring {constants['N_LAYERS']} "
                   f"(the thirteenth); the one-row hub's QS_RING {constants.get('QS_RING')}, U_RING {constants['U_RING']}")
    return out


def diagnose(backend, greedy, rows: int = 2, control_q=None, hybrid=None) -> list[str]:
    """The first ``rows`` prefill rows through the eager layer and through the launch (on the identical input), every readable stage compared."""

    from models.demos.blackhole.qwen38_flash_next.persistent import qstep

    lines = weight_lines()
    lines += layout_lines(qstep.QH, cpp_constants(*(Path(qstep.__file__).parent / p for p in ("kernels/qc_common.h", "b1/unified_kernels/qsa_rows.hpp"))))
    rec = StageRecorder(backend.harness)
    layer = backend.mtp_components.decoder_layer
    n = len(greedy.prompt)
    prompt, finals = greedy.prompt[:rows], [greedy.finals[t] for t in range(rows)]
    first = greedy.prompt[rows]

    eager = ProbeMtp(backend, launch=False)
    eager.recorder = rec
    undo = wrap_layer(layer, rec)
    d = mtp_drafts.MtpDrafter(eager, 5)
    d.start(prompt, finals, first)
    d.close()
    undo()

    step = backend.installed.step
    checker = qstep.Checker(step, backend.mesh, 64)
    errors = []

    def safe(q, p, state):
        try:
            checker(q, p, state)
        except Exception as e:  # noqa: BLE001
            errors.append(f"the QSA float64 check at position {p}: {type(e).__name__}: {str(e)[:200]}")

    audit = Audit(backend, step, control_q)

    def probe(q, p, state):
        safe(q, p, state)
        try:
            lines.extend(audit(q, p, state, checker.records[-1] if checker.records else None))
        except Exception as e:  # noqa: BLE001
            errors.append(f"the hub 2 audit at position {p}: {type(e).__name__}: {str(e)[:200]}")

    q = install(backend, check=probe, control_q=control_q, hybrid=hybrid)
    if hybrid is not None:
        lines.append("mtp_launch: D1B HYBRID " + ("A: layer 48's strip with slot 11's ring, slot index and rotation page" if hybrid == "A"
                     else "B: layer 47's strip with slot 12's ring, slot index and rotation page"))
    elif control_q is not None:
        lines.append(f"mtp_launch: D1B CONTROL: the launches use backbone QSA slot {control_q} (layer {step.layers[control_q]}) strips and ring, not layer 48's")
    prime(backend, greedy)
    step.reset()
    for L in (47, MTP_LAYER):
        if L in step.strips:
            try:
                lines.extend(strip_lines(L, step.strips[L]))
            except Exception as e:  # noqa: BLE001
                errors.append(f"strip {L}: {type(e).__name__}: {str(e)[:200]}")
    used = q if control_q is None else control_q
    lines += ring_lines(step, used, "before the first launch") + page_lines(step, used, "before the first launch")
    rec.run = "launch"
    undo = wrap_layer(layer, rec)
    ops = ProbeMtp(backend, launch=True)
    ops.recorder = rec
    d = mtp_drafts.MtpDrafter(ops, 5)
    d.start(prompt, finals, first)
    d.close()
    undo()
    lines += diagnose_lines(rec)
    try:
        lines += softmax_form_lines(rec, checker)
    except Exception as e:  # noqa: BLE001 - a diagnostic must not stop the run
        errors.append(f"the softmax form lines: {type(e).__name__}: {str(e)[:200]}")
    for r in checker.records:
        lines.append("mtp_launch: D1B QSA float64 check, position " + str(r.get("position")) + ": " + ", ".join(
            f"{k} {r[k]:.3g}" for k in checker.PIECES if isinstance(r.get(k), (int, float))) + f", pass {r.get('pass')}"
            + (f"; attention logits (the exponents the device's exp takes, no maximum subtracted) {r['logit_min']:.3g} .. {r['logit_max']:.3g}" if "logit_max" in r else ""))
    lines += [f"mtp_launch: D1B {m}" for m in errors]
    return lines


# ---- stage D2: the launch's time alone, and the input fusion's reference
def guard(backend, what: str, dump=None):
    """A watchdog around a device wait the caller makes itself (a timed batch: the wait must be the caller's own call, with nothing of the watchdog's
    inside the timed span).  A thread waits ``backend.timeout`` seconds for the returned function to be called; past that it prints the WATCHDOG line and
    the HANG lines (``dump()``; by default ``hang_dump``, the MTP layer launch's) and exits 3, as ``watched`` does.  Behind it ``faulthandler`` exits ten
    seconds later should the wait hold the interpreter.  -> the function that disarms it."""

    import faulthandler
    import threading

    timeout = float(getattr(backend, "timeout", 300.0))
    done = threading.Event()
    try:
        faulthandler.dump_traceback_later(timeout + 10.0, exit=True, file=sys.__stderr__)
        armed = True
    except (OSError, ValueError, AttributeError):
        armed = False

    def dog():
        if done.wait(timeout):
            return
        print(f"WATCHDOG: mtp_launch: {what} did not finish in {timeout:.0f} s; reading where it stopped, then exiting 3 for a board reset", flush=True)
        if armed:
            faulthandler.dump_traceback_later(60.0, exit=True, file=sys.__stderr__)
        try:
            for line in (dump() if dump is not None else hang_dump(backend)):
                print(line, flush=True)
        except BaseException as e:  # noqa: BLE001
            print(f"HANG the read-back failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
        os._exit(3)

    threading.Thread(target=dog, daemon=True).start()

    def disarm():
        done.set()
        if armed:
            faulthandler.cancel_dump_traceback_later()

    return disarm


def timed_repeats(launch, snap, sync, guard_of, repeats: int = 200, batches: int = 10, warm: int = 20, checks: int = 8, clock=time.perf_counter) -> dict:
    """The time of one launch, repeated on the same inputs.  ``launch()`` queues one launch; ``sync()`` waits for the device; ``snap()`` the output's bytes
    (after a wait); ``guard_of(what)`` arms a watchdog and returns its disarm.  The first launch has run already (its output is the reference).

    ``checks`` single launches, each read back; ``warm`` launches; then ``repeats`` launches in ``batches`` batches, each batch between two device waits
    (the wait before it is the previous read's), timed on the host: a batch gives microseconds a launch, the result is the median over the batches.
    ``eq``: the first launch's output, every checked launch's and the output after every batch are the same bytes."""

    if repeats < 1 or batches < 1:
        raise ValueError(f"{repeats} repeats in {batches} batches")
    batches = min(batches, repeats)

    def waited(what):
        off = guard_of(what)
        try:
            sync()
        finally:
            off()

    waited("the first launch")
    first = snap()
    same, differing = True, 0
    for k in range(checks):
        launch()
        waited(f"checked repeat {k + 1}")
        if snap() != first:
            same, differing = False, differing + 1
    for _ in range(warm):
        launch()
    waited("the warm-up launches")
    per, sizes = [], [repeats // batches + (1 if b < repeats % batches else 0) for b in range(batches)]
    for b, n in enumerate(sizes):
        off = guard_of(f"timed batch {b + 1} of {len(sizes)} ({n} launches)")
        try:
            t0 = clock()
            for _ in range(n):
                launch()
            sync()
            t1 = clock()
        finally:
            off()
        per.append(1e6 * (t1 - t0) / n)
        if snap() != first:
            same, differing = False, differing + 1
    return {"us": float(np.median(per)), "min": float(min(per)), "max": float(max(per)), "per": per, "eq": same, "differing": differing,
            "launches": 1 + checks + warm + repeats, "compared": 1 + checks + len(sizes), "repeats": repeats, "batches": len(sizes)}


def kt_line(part: str, us: float, eq: bool) -> str:
    return f"KT part={part} us={us:.1f} eq={'yes' if eq else 'no'}"


def span_us(words, mhz: float) -> tuple[float, int]:
    """(microseconds from a hub's first stamp to its last one of this launch, that stamp's index): the stamps are wall-clock words (``_reached``)."""

    k = _reached(words)
    return ((int(words[k]) - int(words[0])) % (1 << 32)) / mhz, k


def kernel_lines(qsa: list, route: list, mhz: list[float], route_names=()) -> list[str]:
    """The launch's time on the device from the hubs' own stamps, a chip: the route hub's first stamp (its start: it waits for the attention's output) to its
    last (the residual written) is the launch; the QSA hub's w0 to its last is the attention.  The KT line takes the slowest chip.

    ``route_names`` are the stamps this launch's kind writes (``layer.stamp_names``): the hub's words past them are another kind's (a launch with a
    second pair or a tail writes more), and one of those older than half the clock word's period reads as LATER than this launch's last stamp (the
    us=1124670 of runs/d2-20261223T065157Z: words 16 and 17).  So only the named words are read."""

    if route_names:
        route = [np.asarray(r)[: len(route_names)] for r in route]
    spans = []
    for c, (q, r, f) in enumerate(zip(qsa, route, mhz)):
        (qu, qk), (ru, rk) = span_us(q, f), span_us(r, f)
        spans.append((ru, qu, c, rk, qk))
    ru, qu, c, rk, qk = max(spans)
    name = route_names[rk] if rk < len(route_names) else "?"
    steps = ", ".join(f"{route_names[i + 1] if i + 1 < len(route_names) else i + 1} {((int(route[c][i + 1]) - int(route[c][i])) % (1 << 32)) / mhz[c]:.1f}" for i in range(rk))
    qsteps = ", ".join(f"w{i + 1} {((int(qsa[c][i + 1]) - int(qsa[c][i])) % (1 << 32)) / mhz[c]:.1f}" for i in range(qk))
    return [f"mtp_launch: D1T KERNEL route hub, a chip, start to its last stamp: " + ", ".join(f"chip {s[2]} {s[0]:.1f} us (w{s[3]})" for s in sorted(spans, key=lambda s: s[2]))
            + "; QSA hub w0 to its last stamp: " + ", ".join(f"chip {s[2]} {s[1]:.1f} us (w{s[4]})" for s in sorted(spans, key=lambda s: s[2])),
            f"mtp_launch: D1T KERNEL chip {c} route hub steps (us): {steps}",
            f"mtp_launch: D1T KERNEL chip {c} QSA hub steps (us): {qsteps}",
            f"KT part=mtp_launch_kernel us={ru:.1f} qsa_us={qu:.1f} chip={c} last={name} (the hubs' stamps of one launch: the route hub's start to its last stamp; the slowest chip)"]


def launch_parts(backend, again, sync, snap, guard_of, repeats: int = 200, batches: int = 10, builds: int = 20, refreshes: int = 5, clock=time.perf_counter) -> list[str]:
    """What one untraced launch call is made of, each piece timed alone.  ``again()`` is the launch as the walk makes it (``AttentionRoute.launch``: the
    host builds the QSA and route parts and the four chips' program descriptors, then ``ttnn.generic_op`` hashes them, finds the cached program, writes
    its runtime arguments and queues it).  Nothing else is in a repeat: no priming launch, no refresh, no host write of the inputs, no read-back and no
    device wait (those are a row's, outside the repeat), and every repeat is the same program.

    build     the host's work before ``generic_op`` (``generic_op`` replaced by a recorder: nothing is queued);
    dispatch  ``generic_op`` on the recorded tensors and descriptor, back to back (the hash, the cache lookup, the arguments, the launch itself);
    bare      the same launch as a one-op trace, replayed back to back (how a step's launches are timed and served); if the trace cannot be made the
              line says so and repeats the dispatch figure with mode=untraced;
    refresh   a row's own extra before its launch (``refresh``: a device wait and the constants written again), not part of a repeat;
    kernel    the hubs' stamps of one launch (``kernel_lines``)."""

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.persistent import bench, layer as fl, oneshot as osh, qstep

    lines, real, box = [], ttnn.generic_op, []
    ttnn.generic_op = lambda tensors, program, *a, **k: box.append((list(tensors), program))
    try:
        again()  # the imports and caches of the first build are not a launch's
        t0 = clock()
        for _ in range(builds):
            again()
        build = 1e6 * (clock() - t0) / builds
    finally:
        ttnn.generic_op = real
    tensors, program = box[-1]
    lines.append(f"KT part=mtp_launch_build us={build:.1f} (host only, nothing queued: the parts and the four chips' program descriptors of one launch, {builds} builds)")
    d = timed_repeats(lambda: real(tensors, program), snap, sync, guard_of, repeats=repeats, batches=batches, warm=5, checks=0, clock=clock)
    lines.append(kt_line("mtp_launch_dispatch", d["us"], d["eq"]) + f" (generic_op on a descriptor built once, back to back, untraced: batches {d['min']:.1f} .. {d['max']:.1f})")
    one, step = backend.installed.one, backend.installed.step
    try:  # the stamps of the last launch (the device has been waited for)
        geo = step.geo
        qsa = [np.frombuffer(qstep.read(dev, geo.ctrl_noc, step.base + 256, 4 * 24), np.uint32) for dev in geo.device_ids]
        route = [np.asarray(one.peek(dev, osh.HUB["STAMP_OFF"], 4 * fl.STAMP_WORDS, np.uint32), np.uint32)[:28] for dev in geo.device_ids]
        mhz = [bench.wall_clock_mhz(dev, *geo.ctrl_noc) for dev in geo.device_ids]
        lines += kernel_lines(qsa, route, mhz, list(fl.stamp_names(1)))
    except Exception as e:  # noqa: BLE001
        lines.append(f"mtp_launch: D1T KERNEL failed: {type(e).__name__}: {str(e)[:300]}")
    try:
        us = []
        for _ in range(refreshes):
            sync()
            t0 = clock()
            step.reset(keep_rings=True)
            sync()
            us.append(1e6 * (clock() - t0))
        lines.append(f"KT part=mtp_launch_refresh us={float(np.median(us)):.1f} (a row's own, before its launch and not in a repeat: the hub's and the streamers' "
                     f"constants written again from the host, with the device wait; {refreshes} runs)")
    except Exception as e:  # noqa: BLE001
        lines.append(f"mtp_launch: D1T REFRESH failed: {type(e).__name__}: {str(e)[:300]}")
    trace = None
    try:  # last: a capture that fails may leave the queue in capture mode
        trace = ttnn.begin_trace_capture(backend.mesh, cq_id=0)
        real(tensors, program)
        ttnn.end_trace_capture(backend.mesh, trace, cq_id=0)
        b = timed_repeats(lambda: ttnn.execute_trace(backend.mesh, trace, cq_id=0, blocking=False), snap, sync, guard_of, repeats=repeats, batches=batches, warm=5,
                          checks=0, clock=clock)
        lines.append(kt_line("mtp_launch_bare", b["us"], b["eq"]) + f" mode=traced (a one-launch trace replayed back to back, one device wait a batch: batches {b['min']:.1f} .. {b['max']:.1f})")
    except Exception as e:  # noqa: BLE001
        lines.append(f"mtp_launch: D1T the one-launch trace failed ({type(e).__name__}: {str(e)[:300]}); the bare figure is the untraced dispatch")
        lines.append(kt_line("mtp_launch_bare", d["us"], d["eq"]) + " mode=untraced")
    finally:
        if trace is not None:
            try:
                ttnn.release_trace(backend.mesh, trace)
            except Exception:  # noqa: BLE001
                pass
    return lines


def time_launch(backend, greedy, rows: int = 5, repeats: int = 200, batches: int = 10, warm: int = 20, checks: int = 8, parts: bool = True) -> list[str]:
    """The MTP layer's launch alone (the draft program's one ``generic_op``: attention and route), timed by ``timed_repeats`` at the last of ``rows``
    prefill rows (5: position 4, one whole block behind it and an empty open block).  The rows before it and the row itself run as in d1 (input mixer in
    the room, eager attention GR read, refresh, the watched first launch); inside the last row's launch hook the same launch is queued again on the same
    tensors: its inputs are still allocated there (the route frees them after), nothing eager runs between the repeats, and its writes (the K|V row and
    the ring at this position, the residual) are a function of those inputs, so a repeat that differs is the launch's own nondeterminism.
    The time is host wall time between two device waits, a launch: it includes the host's dispatch of the cached program."""

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    one, lr = backend.installed.one, backend.installed.layer_route
    if lr is None:
        raise RuntimeError("the launch's timing needs layer_route (the served build's one program)")
    ar = lr.attention
    if rows < 1 or rows >= len(greedy.prompt):
        raise ValueError(f"{rows} rows of a prompt of {len(greedy.prompt)}")
    q = install(backend)
    prime(backend, greedy)
    backend.installed.step.reset()
    original, seen, result, extra = ar.launch, [0], {}, []

    def launch(layer, attention_hidden, injection, rin):
        pending = ar.pending
        if layer != MTP_LAYER or pending is None:
            return original(layer, attention_hidden, injection, rin)
        seen[0] += 1
        if seen[0] != rows:
            return original(layer, attention_hidden, injection, rin)
        out = original(layer, attention_hidden, injection, rin)  # the row's own launch; its check hook waited under the watchdog

        def again():
            ar.pending = pending
            original(layer, attention_hidden, injection, rin)

        snap, sync = lambda: osh.download_sharded(one.residual).tobytes(), lambda: ttnn.synchronize_device(backend.mesh)
        guard_of = lambda what: guard(backend, f"the MTP layer's launch at position {pending[1]}, {what}")  # noqa: E731
        result.update(timed_repeats(again, snap, sync, guard_of, repeats=repeats, batches=batches, warm=warm, checks=checks))
        result.update(position=pending[1], slot=pending[0], in_place=rin is None)
        if parts:
            try:
                extra.extend(launch_parts(backend, again, sync, snap, guard_of, repeats=repeats, batches=batches))
            except Exception as e:  # noqa: BLE001
                extra.append(f"mtp_launch: D1T the launch's pieces failed: {type(e).__name__}: {str(e)[:300]}")
        return out

    ar.launch = launch
    ops = ProbeMtp(backend, launch=True)
    d = mtp_drafts.MtpDrafter(ops, 5)
    try:
        d.start(greedy.prompt[:rows], [greedy.finals[t] for t in range(rows)], greedy.prompt[rows])
    finally:
        del ar.launch
        d.close()
    if not result:
        return [f"mtp_launch: D1T the launch at row {rows} was not seen ({seen[0]} MTP launches): nothing timed"]
    r = result
    return [f"mtp_launch: D1T the MTP layer's launch (layer {MTP_LAYER}, slot {r['slot']}, position {r['position']}): {r['repeats']} repeats in {r['batches']} batches "
            f"after {warm} warm-up launches: median {r['us']:.1f} us a launch (batches {r['min']:.1f} .. {r['max']:.1f}); host wall time between two device "
            f"waits of an UNTRACED launch call: the host's build of the launch's parts and program descriptors and generic_op's dispatch are in it (the "
            f"mtp_launch_build, _dispatch, _bare and _kernel lines take it apart); {r['compared']} outputs compared, {r['differing']} differ from the first"
            + ("; the launch reads the residual it writes (in place): repeats chain, eq is not expected" if r["in_place"] else "")
            + ("; position mod 4 = 3 closes a block (the first launch commits it, the repeats find the ring after the commit): eq is not expected, time another row"
               if r["position"] % 4 == 3 else ""),
            kt_line("mtp_launch", r["us"], r["eq"]), *extra]


def mixer_weights(mixer) -> dict:
    """The eager input mixer's four resident tensors read back from the chips, as ``mtp_fuse.reference.weights``."""

    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import reference as fr

    w = mixer.weights
    return fr.weights(*(osh.download_sharded(getattr(w, name)) for name in fr.NAMES))


def fuse_summary(rows: list[dict]) -> list[str]:
    """The D2 lines from the per-pair records (``us``: the eager mixer's times; ``same``: its runs gave the same bytes; ``rms`` and ``bits``: by host
    model ("chain": the truncated BF16 1/N of the eager norm; "exact": 1/N), rms_rel against the eager mixer and (equal, total) elements;
    ``rms_exact``: the float64 formula against it)."""

    if not rows:
        return ["mtp_launch: D2 no (token, residual) pairs: nothing compared"]
    us = [u for r in rows for u in r["us"]]
    eq = all(r["same"] for r in rows)
    models = list(rows[0]["rms"])
    best = min(models, key=lambda m: max(r["rms"][m] for r in rows))
    lines = [f"mtp_launch: D2 pair at position {r['position']} (token {r['token']}): the host model against the eager mixer: "
             + ", ".join(f"{m} scaler rms_rel {r['rms'][m]:.3g}, {r['bits'][m][0]}/{r['bits'][m][1]} elements bit-equal" for m in models)
             + f"; the float64 formula rms_rel {r['rms_exact']:.3g}" for r in rows]
    lines.append(f"mtp_launch: D2 the two lines below are the EAGER input mixer (the reference the device op is judged against) and mtp_fuse's host model "
                 f"(b1/fused_ops/mtp_fuse/reference.py) against it, on {len(rows)} captured (token, residual) pairs; the device op's own lines are "
                 "KT part=mtp_norm and KT part=mtp_fuse (the run's last step, --fuse)")
    lines.append(kt_line("mtp_fuse_eager", float(np.median(us)), eq) + f" pairs={len(rows)} (the eager mixer, host-synchronized, inside the draft room; eq: its runs of a pair the same bytes)")
    worst = max(rows, key=lambda r: r["rms"][best])
    equal, total = sum(r["bits"][best][0] for r in rows), sum(r["bits"][best][1] for r in rows)
    lines.append(f"KT part=mtp_fuse_model scaler={best} rms_rel_max={worst['rms'][best]:.3g} at_position={worst['position']} bit_equal={equal}/{total} "
                 f"eq={'yes' if equal == total else 'no'} exact_rms_rel_max={max(r['rms_exact'] for r in rows):.3g}")
    return lines


def fuse_check(backend, greedy, pairs: int = 8, repeats: int = 5, keep: list | None = None, keep_pairs: int = 0) -> list[str]:
    """Stage D2's reference on the chips, with eager programs only: ``pairs`` captured (token, residual) pairs (prefill rows: the token at m + 1, the
    target's residual at m) through the eager input mixer inside the draft room, ``repeats`` times each (timed between two device waits; the first is the
    warm-up and is not counted), and ``mtp_fuse``'s host model on the same inputs (the embedding row and the weights read back from the chips).

    ``keep``: a list that takes, for the first ``keep_pairs`` pairs, what the device op is compared with later (``fuse_op_check``): the inputs, the
    eager mixer's output, and the eager mixer's two normalized rows (its own ``_normalize`` on the same inputs, inside the room)."""

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import reference as fr

    ops = ProbeMtp(backend, launch=False)
    w = mixer_weights(ops.input_mixer)
    pairs = min(pairs, len(greedy.prompt) - 1)
    rows = []
    for m in range(pairs):
        token = int(greedy.prompt[m + 1])
        root = ops.root(greedy.finals[m])
        embedding = ops._embed(token)
        try:
            e, h = ops._host(embedding), ops._host(root)
            outs, us = [], []
            with ops._room():
                for _ in range(max(2, repeats)):
                    ttnn.synchronize_device(backend.mesh)
                    t0 = time.perf_counter()
                    mixed = ops.input_mixer(embedding, root)
                    ttnn.synchronize_device(backend.mesh)
                    us.append(1e6 * (time.perf_counter() - t0))
                    outs.append(ops._host(mixed))
                    ttnn.deallocate(mixed)
                if keep is not None and m < keep_pairs:
                    keep.append({"position": m, "token": token, "e": e, "h": h, "mixed": outs[0], "us": float(np.median(us[1:])),
                                 **eager_norms(ops.input_mixer, embedding, root, ops._host)})
        finally:
            ttnn.deallocate(embedding)
            ops.release(root)
        got, h4 = outs[0].reshape(BRANCHES, HIDDEN), h.reshape(BRANCHES, HIDDEN)
        models = {name: fr.fuse(e, h4, w, scaler=name) for name in fr.SCALERS}
        rows.append({"position": m, "token": token, "us": us[1:], "same": all(o.tobytes() == outs[0].tobytes() for o in outs[1:]),
                     "rms": {name: rms_rel(y, got) for name, y in models.items()}, "bits": {name: fr.bit_equal(y, got) for name, y in models.items()},
                     "rms_exact": rms_rel(fr.fuse(e, h4, w, exact=True), got)})
    return fuse_summary(rows)


def eager_norms(mixer, embedding, root, host) -> dict:
    """The eager mixer's two normalized rows of one pair, on the host: its own ``_normalize`` calls (``ttnn/mtp.py`` ``__call__``), run inside the room."""

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.ttnn import mtp as tm

    ne = mixer._normalize(embedding, mixer.weights.embedding_norm_scale, label="embedding", local_shape=tm.EMBEDDING_LOCAL_SHAPE)
    try:
        nh = mixer._normalize(root, mixer.weights.hidden_norm_scale, label="hidden residual", local_shape=tm.RESIDUAL_LOCAL_SHAPE,
                              flatten_residual_branches=True)
        try:
            return {"norm_e": host(ne), "norm_h": host(nh)}
        finally:
            ttnn.deallocate(nh)
    finally:
        ttnn.deallocate(ne)


FUSE_GATE = (1.10, 1.0e-3)  # the op's rms_rel against the eager mixer: at most 1.10 x the host model's + 1e-3 (the layer gate's form, NOTES 7)


def fuse_op_summary(rows: list[dict], extra: dict | None = None) -> list[str]:
    """The device op's lines from the per-pair records.  A record: ``part`` ("norm": the norms alone, "fuse": the whole op), ``position``, ``us``
    (microseconds a launch: ``generic_op`` on a descriptor built once, back to back between two device waits), ``same`` (the output after the timed
    launches is the first launch's bytes), ``bits`` (equal, total) and ``rms`` against the eager reference, ``model`` {host model name: its rms_rel
    against the device op}, ``model_ref`` (the host model's rms_rel against the eager reference, the level the gate is set by), ``eager_us``.
    ``extra``: ``build_us``, ``traced_us`` (or ``traced_error``)."""

    extra, lines = extra or {}, []
    for part, name, what in (("norm", "mtp_norm", "the two norms as one program: the normalized embedding and the normalized residual against the eager "
                              "mixer's own _normalize"),
                             ("fuse", "mtp_fuse", "the whole input fusion as one program against the eager input mixer")):
        mine = [r for r in rows if r["part"] == part]
        if not mine:
            lines.append(f"mtp_launch: D2 FUSE no {name} launches: nothing compared")
            continue
        for r in mine:
            lines.append(f"mtp_launch: D2 FUSE {name} pair at position {r['position']}: rms_rel {r['rms']:.3g} against the eager reference, "
                         f"{r['bits'][0]}/{r['bits'][1]} elements bit-equal; against the host model: "
                         + ", ".join(f"{k} {v:.3g}" for k, v in r["model"].items()) + f" (the host model against the eager reference: {r['model_ref']:.3g}); "
                         f"{r['us']:.1f} us a launch; repeats the same bytes: {'yes' if r['same'] else 'no'}")
        equal, total = sum(r["bits"][0] for r in mine), sum(r["bits"][1] for r in mine)
        worst, level = max(r["rms"] for r in mine), max(r["model_ref"] for r in mine)
        same = all(r["same"] for r in mine)
        gate = same and np.isfinite(worst) and worst <= FUSE_GATE[0] * level + FUSE_GATE[1]
        best = min(mine[0]["model"], key=lambda k: max(r["model"][k] for r in mine))
        line = (kt_line(name, float(np.median([r["us"] for r in mine])), equal == total and same) + f" pairs={len(mine)} rms_rel={worst:.3g} "
                f"bit_equal={equal}/{total} same={'yes' if same else 'no'} gate={'pass' if gate else 'FAIL'} model={best} "
                f"model_rms_rel={max(r['model'][best] for r in mine):.3g} model_vs_eager={level:.3g}")
        if part == "fuse":
            line += f" eager_us={float(np.median([r['eager_us'] for r in mine])):.1f}"
            if "traced_us" in extra:
                line += f" traced_us={extra['traced_us']:.1f} traced_same={'yes' if extra.get('traced_same') else 'no'}"
            if "build_us" in extra:
                line += f" build_us={extra['build_us']:.1f}"
        lines.append(line + f" ({what}; us: generic_op on a descriptor built once, back to back, untraced; eq: the eager bits and repeats identical; "
                     f"gate: rms_rel <= {FUSE_GATE[0]} x model_vs_eager + {FUSE_GATE[1]:g} and repeats identical)")
    if "traced_error" in extra:
        lines.append(f"mtp_launch: D2 FUSE the one-launch trace failed ({extra['traced_error']}); no traced figure")
    return lines


def fuse_op_check(backend, greedy, refs: list[dict], repeats: int = 20, log=print) -> list[str]:
    """The device op (``b1/fused_ops/mtp_fuse/op.Fuse``) on the chips, on the pairs ``fuse_check`` kept: first the norms alone on every pair (a
    program without the row exchange and without streamers), then the whole op on every pair, each compared with the eager mixer's result of the same
    pair and with the host model.  Every wait is under the watchdog with the op's own HANG lines (the hub's notes); every first launch is announced
    before it is queued, so the log names where a run stopped.  The launches run outside the draft room (the op needs no L1 loan); the eager
    references were taken before, inside it.  Last, the whole op as a one-launch trace replayed back to back (as ``launch_parts`` does)."""

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.persistent import bench, layer as fl, oneshot as osh, ple_proj
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import op as fo, reference as fr

    if not refs:
        return ["mtp_launch: D2 FUSE no kept pairs: nothing run"]
    ops = ProbeMtp(backend, launch=False)
    mixer, mesh = ops.input_mixer, backend.mesh
    w = mixer_weights(mixer)
    weights = [ple_proj.sharded_copy(getattr(mixer.weights, name), mesh, fo.IN, fo.OUT) for name in fo.NAMES]
    f = fo.Fuse(mesh, bench.geometry(mesh, fl.R), weights, fo.scale_rows(mesh, w["embedding_norm_scale"], w["hidden_norm_scale"]),
                eps=float(mixer.weights.epsilon))
    rows, extra = [], {}

    def waited(what):
        off = guard(backend, what, dump=f.hang_lines)
        try:
            ttnn.synchronize_device(mesh)
        finally:
            off()

    def outputs(part):
        if part == "norm":
            return np.concatenate([osh.download_sharded(t).copy() for t in f.normalized])
        return osh.download_sharded(f.output).copy()

    def dram(t):  # the op's reader takes its inputs a page at a time from an interleaved DRAM tensor
        mc = t.memory_config()
        if mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
            return t
        moved = ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(t)
        return moved

    try:
        log(f"mtp_launch: D2 FUSE the op's notes are at L1 {f.notes} on the hub {tuple(f.geo.ctrl)}; norm cores {fo.norm_cores(f.geo)}; "
            f"weights {weights[0].dtype}", flush=True)
        for part, norm_only in (("norm", True), ("fuse", False)):
            for ref in refs:
                m = ref["position"]
                embedding, root = dram(ops._embed(ref["token"])), dram(ops.root(greedy.finals[m]))
                try:
                    tensors, program = f.descriptor(embedding, root, norm_only)
                    log(f"mtp_launch: D2 FUSE {part} pair {m}: the first launch is queued; waiting at most {float(getattr(backend, 'timeout', 300.0)):.0f} s", flush=True)
                    ttnn.generic_op(tensors, program)
                    waited(f"mtp_fuse ({part}), the first launch of pair {m}")
                    log(f"mtp_launch: D2 FUSE {part} pair {m}: the first launch came back", flush=True)
                    mine = outputs(part)
                    off = guard(backend, f"mtp_fuse ({part}), {repeats} timed repeats of pair {m}", dump=f.hang_lines)
                    try:
                        t0 = time.perf_counter()
                        for _ in range(repeats):
                            ttnn.generic_op(tensors, program)
                        ttnn.synchronize_device(mesh)
                        us = 1e6 * (time.perf_counter() - t0) / repeats
                    finally:
                        off()
                    same = outputs(part).tobytes() == mine.tobytes()
                    if part == "fuse" and ref is refs[-1]:
                        t0 = time.perf_counter()
                        for _ in range(repeats):
                            f.descriptor(embedding, root, norm_only)
                        extra["build_us"] = 1e6 * (time.perf_counter() - t0) / repeats
                        trace = None
                        try:  # last: a capture that fails may leave the queue in capture mode
                            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
                            ttnn.generic_op(tensors, program)
                            ttnn.end_trace_capture(mesh, trace, cq_id=0)
                            off = guard(backend, f"mtp_fuse, {repeats} replays of a one-launch trace", dump=f.hang_lines)
                            try:
                                ttnn.synchronize_device(mesh)
                                t0 = time.perf_counter()
                                for _ in range(repeats):
                                    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
                                ttnn.synchronize_device(mesh)
                                extra["traced_us"] = 1e6 * (time.perf_counter() - t0) / repeats
                            finally:
                                off()
                            extra["traced_same"] = outputs(part).tobytes() == mine.tobytes()
                        except Exception as e:  # noqa: BLE001
                            extra["traced_error"] = f"{type(e).__name__}: {str(e)[:300]}"
                        finally:
                            if trace is not None:
                                try:
                                    ttnn.release_trace(mesh, trace)
                                except Exception:  # noqa: BLE001
                                    pass
                finally:
                    ttnn.deallocate(embedding)
                    ops.release(root)
                e, h = ref["e"], ref["h"].reshape(BRANCHES, HIDDEN)
                if part == "norm":
                    want = np.concatenate([ref["norm_e"].reshape(-1), ref["norm_h"].reshape(-1)])
                    models = {name: np.concatenate([fr.normalize(e, w["embedding_norm_scale"], scaler=name).reshape(-1),
                                                    fr.normalize(h, w["hidden_norm_scale"], scaler=name).reshape(-1)]) for name in fr.SCALERS}
                else:
                    want = ref["mixed"].reshape(-1)
                    models = {f"{name}/{cuts}": fr.fuse(e, h, w, scaler=name, cuts=cuts).reshape(-1) for name in fr.SCALERS for cuts in fr.CUTS}
                level = min(rms_rel(y, want) for y in models.values())
                rows.append({"part": part, "position": m, "us": us, "same": same, "bits": fr.bit_equal(mine, want), "rms": rms_rel(mine, want),
                             "model": {k: rms_rel(y, mine) for k, y in models.items()}, "model_ref": level, "eager_us": ref["us"]})
    finally:
        f.close()
    return fuse_op_summary(rows, extra)


def proj_summary(rows: list[dict]) -> list[str]:
    """The lines of the projection launch's check (``us``: microseconds a launch; ``same``: the output after the timed launches is the first's bytes;
    ``bits`` and ``rms`` by weight: against the eager ``ttnn.linear`` of the same row; ``model``: the host model's projection against the eager's)."""

    if not rows:
        return ["mtp_launch: D2 PROJ no rows: nothing compared"]
    lines = []
    for r in rows:
        lines.append(f"mtp_launch: D2 PROJ pair {r['position']} row {r['row']}: " + ", ".join(
            f"{name} {r['bits'][name][0]}/{r['bits'][name][1]} elements bit-equal to the eager linear (rms_rel {r['rms'][name]:.3g}; the host model's {r['model'][name]:.3g})"
            for name in r["bits"]) + f"; {r['us']:.1f} us a launch call"
            + (f" (the host's build of its descriptors alone {r['build']:.1f} us; generic_op on a descriptor built once {r['dispatch']:.1f} us)" if "build" in r else "")
            + f"; repeats the same bytes: {'yes' if r['same'] else 'no'}")
    equal = sum(b[0] for r in rows for b in r["bits"].values())
    total = sum(b[1] for r in rows for b in r["bits"].values())
    eq = equal == total and all(r["same"] for r in rows)
    if all("build" in r for r in rows):
        lines.append(f"KT part=mtp_fuse_proj_build us={float(np.median([r['build'] for r in rows])):.1f} (host only: the plan and the four chips' descriptors of one launch)")
        lines.append(f"KT part=mtp_fuse_proj_dispatch us={float(np.median([r['dispatch'] for r in rows])):.1f} (generic_op on a descriptor built once, back to back, untraced)")
    lines.append(kt_line("mtp_fuse_proj", float(np.median([r["us"] for r in rows])), eq) + f" rows={len(rows)} bit_equal={equal}/{total} "
                 f"rms_rel_max={max(v for r in rows for v in r['rms'].values()):.3g} (one launch: both projections of one normalized row, lm_head's kernels; "
                 "eq: the eager ttnn.linear's bits and repeats identical; not the whole fusion)")
    return lines


def proj_check(backend, greedy, pairs: int = 1, repeats: int = 20) -> list[str]:
    """mtp_fuse's projection half on the chips (``b1/fused_ops/mtp_fuse/op.FuseProj``: one launch of the lm_head op's kernels writes ``fc_embedding``'s
    and ``fc_hidden``'s products of one row) against the eager ``ttnn.linear`` the input mixer runs, on the five normalized rows of each of ``pairs``
    captured pairs (the host model's normalized embedding and four branches: BF16 values, uploaded replicated as the mixer's gathered rows are).  The
    launches run outside the draft room, each wait under the watchdog (``guard``); the eager linears run inside it."""

    import torch

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.persistent import bench, layer as fl, oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import op as lm_op
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import op as fo, reference as fr

    ops = ProbeMtp(backend, launch=False)
    mixer, mesh = ops.input_mixer, backend.mesh
    w = mixer_weights(mixer)
    weights = {"fc_embedding": mixer.weights.fc_embedding, "fc_hidden": mixer.weights.fc_hidden}
    f = fo.FuseProj(mesh, bench.geometry(mesh, fl.R), backend.installed.one.act_t, weights["fc_embedding"], weights["fc_hidden"])
    rows = []

    def waited(what):
        off = guard(backend, what)
        try:
            ttnn.synchronize_device(mesh)
        finally:
            off()

    def outputs():
        return {name: osh.download_sharded(t).copy() for name, t in zip(fo.NAMES, f.outputs)}

    try:
        for m in range(min(pairs, len(greedy.prompt) - 1)):
            root, embedding = ops.root(greedy.finals[m]), ops._embed(int(greedy.prompt[m + 1]))
            try:
                e, h = ops._host(embedding), ops._host(root).reshape(BRANCHES, HIDDEN)
            finally:
                ttnn.deallocate(embedding)
                ops.release(root)
            normalized = [("embedding", fr.normalize(e, w["embedding_norm_scale"]))]
            normalized += [(f"branch {b}", r) for b, r in enumerate(fr.normalize(h, w["hidden_norm_scale"]))]
            for name, values in normalized:
                t = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(values, np.float32).reshape(1, 1, 1, HIDDEN)).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                    layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
                try:
                    f.launch(t)
                    waited(f"mtp_fuse's projection launch (pair {m}, row {name})")
                    mine = outputs()
                    off = guard(backend, f"mtp_fuse's projection launch, {repeats} timed repeats (pair {m}, row {name})")
                    try:
                        t0 = time.perf_counter()
                        for _ in range(repeats):
                            f.launch(t)
                        ttnn.synchronize_device(mesh)
                        us = 1e6 * (time.perf_counter() - t0) / repeats
                    finally:
                        off()
                    again = outputs()
                    p = f.parts(t)
                    program = lm_op.program(p)
                    t0 = time.perf_counter()
                    for _ in range(repeats):
                        lm_op.program(f.parts(t))
                    build = 1e6 * (time.perf_counter() - t0) / repeats
                    off = guard(backend, f"mtp_fuse's projection launch, {repeats} repeats of a descriptor built once (pair {m}, row {name})")
                    try:
                        t0 = time.perf_counter()
                        for _ in range(repeats):
                            ttnn.generic_op(p.tensors + [f.act_t], program)
                        ttnn.synchronize_device(mesh)
                        dispatch = 1e6 * (time.perf_counter() - t0) / repeats
                    finally:
                        off()
                    theirs = {}
                    with ops._room():
                        for key, weight in weights.items():
                            y = ttnn.linear(t, weight, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16, compute_kernel_config=mixer.projection_compute_config)
                            theirs[key] = osh.download_sharded(y).copy()
                            ttnn.deallocate(y)
                finally:
                    ttnn.deallocate(t)
                rows.append({"position": m, "row": name, "us": us, "build": build, "dispatch": dispatch, "same": all(again[k].tobytes() == mine[k].tobytes() for k in mine),
                             "bits": {k: fr.bit_equal(mine[k], theirs[k]) for k in mine}, "rms": {k: rms_rel(mine[k], theirs[k]) for k in mine},
                             "model": {k: rms_rel(fr.project(values, w[k]), theirs[k]) for k in mine}})
    finally:
        f.close()
    return proj_summary(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    d = sub.add_parser("d1", help="the MTP layer's launch against the eager layer on the captured decode (the chips)")
    d.add_argument("--greedy", required=True, help="rounds.py greedy's npz (tokens and target residuals)")
    d.add_argument("--table", required=True, help="the eager drafter's table (mtp_replay.py table: runs/mtpaccept-20261222T013951Z/t_51/table.npz)")
    d.add_argument("--out", required=True)
    d.add_argument("--rms-rel-max", type=float, default=RMS_REL_MAX)
    d.add_argument("--agree-min", type=float, default=AGREE_MIN)
    d.add_argument("--near", type=float, default=0.5, help="a launch row's top-two margin under this is a near-tie")
    d.add_argument("--timeout", type=float, default=300.0)
    b = sub.add_parser("d1b", help="the first two rows' stages, launch against eager: where the values first diverge (the chips)")
    b.add_argument("--greedy", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--rows", type=int, default=2)
    b.add_argument("--timeout", type=float, default=300.0, help="seconds a launch may take before the run stops (the d1 runner gives 20)")
    b.add_argument("--hybrid", choices=("A", "B"), default=None, help="A: layer 48's strip in slot 11; B: layer 47's strip in slot 12 (bisects the strip from q = 12)")
    b.add_argument("--control-q", type=int, default=None, help="launch backbone QSA slot Q (11 = layer 47) through the MTP path instead of layer 48's")
    for name, text in (("d1t", "the MTP layer's launch alone, timed over repeats on the same inputs: KT part=mtp_launch (the chips)"),
                       ("d2", "stage D2: the eager input mixer against mtp_fuse's host model on captured pairs, then d1t's timing (the chips)")):
        t = sub.add_parser(name, help=text)
        t.add_argument("--greedy", required=True)
        t.add_argument("--out", required=True)
        t.add_argument("--rows", type=int, default=5, help="the launch is timed at the last of this many prefill rows (5: position 4, a block boundary)")
        t.add_argument("--repeats", type=int, default=200)
        t.add_argument("--batches", type=int, default=10, help="the repeats run in this many batches, each between two device waits; the median batch is reported")
        t.add_argument("--warm", type=int, default=20)
        t.add_argument("--pairs", type=int, default=8, help="d2: the (token, residual) pairs the input mixer is compared on")
        t.add_argument("--timeout", type=float, default=300.0, help="seconds a launch or a batch may take before the run stops (the runner gives 20)")
        t.add_argument("--proj", type=int, default=1, help="d2: the pairs whose five normalized rows go through the projection launch (0: skip it)")
        t.add_argument("--fuse", type=int, default=0, help="d2: the pairs the device op mtp_fuse runs on, the run's last step (0: skip it)")
        t.add_argument("--launch", type=int, default=1, help="d2: 0 skips the MTP layer launch's timing and the projection launch (the op alone)")
    a = ap.parse_args(argv)
    from models.demos.blackhole.qwen38_flash_next.persistent import qstep, rows_full as rf

    if qstep.N_QSA != 13:
        sys.exit("mtp_launch d1: PERSIST_MTP_LAUNCH=1 must be set before the process starts (the QSA region has a thirteenth ring only then)")
    greedy = rounds.Greedy.load(Path(a.greedy))
    if a.mode in ("d1t", "d2"):
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        backend = rf.ChipBackend.served(out, greedy.prompt[0], mtp=True, room=True)
        backend.timeout = a.timeout
        try:
            kept: list[dict] = []
            if a.mode == "d2":  # before the install: the eager programs on the build as it is served
                for line in fuse_check(backend, greedy, a.pairs, keep=kept, keep_pairs=a.fuse):
                    print(line, flush=True)
            if a.mode == "d1t" or a.launch > 0:
                for line in time_launch(backend, greedy, a.rows, a.repeats, a.batches, a.warm):
                    print(line, flush=True)
            if a.mode == "d2" and a.proj > 0 and a.launch > 0:  # a failure or a stall here leaves the lines above in the log
                try:
                    for line in proj_check(backend, greedy, a.proj):
                        print(line, flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"mtp_launch: D2 PROJ failed: {type(e).__name__}: {str(e)[:400]}", flush=True)
            if a.mode == "d2" and a.fuse > 0:  # last: new kernels; a stall here exits 3 with the lines above in the log
                try:
                    for line in fuse_op_check(backend, greedy, kept):
                        print(line, flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"mtp_launch: D2 FUSE failed: {type(e).__name__}: {str(e)[:600]}", flush=True)
        finally:
            backend.close()
        return 0
    if a.mode == "d1b":
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        backend = rf.ChipBackend.served(out, greedy.prompt[0], mtp=True, room=True)
        backend.timeout = a.timeout
        try:
            for line in diagnose(backend, greedy, a.rows, a.control_q, a.hybrid):
                print(line, flush=True)
        finally:
            backend.close()
        return 0
    ref = mtp_replay.DraftTable.load(Path(a.table))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    backend = rf.ChipBackend.served(out, greedy.prompt[0], mtp=True, room=True)
    backend.timeout = a.timeout
    lines: list[str] = []
    try:
        eager = ProbeMtp(backend, launch=False)
        d_e = mtp_drafts.MtpDrafter(eager, 5, check_prefill=True)
        table_e, rows_e = walk(d_e, eager, greedy)
        d_e.close()
        same = agreement(ref, table_e)
        lines.append(f"mtp_launch: the eager walk repeats the stored table's drafts: {same['joint'][0]}/{same['joint'][1]} positions (d_1..d_4 all equal)")
        q = install(backend)
        lines.append(f"mtp_launch: the MTP layer's launch installed as layer {MTP_LAYER}, ring slot {q}")
        prime(backend, greedy)
        lines.append("mtp_launch: one backbone step ran before the first MTP launch (layer_route builds a QSA launch from the latest GDN launch's)")
        walks = []
        for run in (1, 2):
            backend.installed.step.reset()  # the rings and the QSA launch's state, as a first launch needs them
            ops = ProbeMtp(backend, launch=True)
            drafter = mtp_drafts.MtpDrafter(ops, 5)
            table, rows = walk(drafter, ops, greedy)
            drafter.close()
            walks.append((ops, table, rows))
        (ops1, t1, rows1), (ops2, t2, _) = walks
        deterministic = t1.drafts == t2.drafts and same_bits(ops1, ops2)
        rms = residual_rms(eager, ops1)
        agree = agreement(ref, t1)
        new = len(greedy.tokens) - 5
        tok_ref = {r: mtp_replay.replay(ref, greedy, r, new).tokens_per_round() for r in (3, 5)}
        tok_got = {r: mtp_replay.replay(t1, greedy, r, new).tokens_per_round() for r in (3, 5)}
        items = disagreements(ref, t1, {p: [r for r in rr] for p, rr in rows1.items()}, rows_e)
        g = gates(rms=rms, agree=agree, tokens_ref=tok_ref, tokens_got=tok_got, deterministic=deterministic, rms_max=a.rms_rel_max, agree_min=a.agree_min)
        lines.append("mtp_launch: draft agreement with the eager table: " + ", ".join(f"d_{j + 1} {r}/{t}" for j, (r, t) in enumerate(agree["per_draft"]))
                     + f"; d_1..d_4 all equal at {agree['joint'][0]}/{agree['joint'][1]} positions")
        ms, me = millis(ops1), millis(eager)
        lines.append(f"mtp_launch: a layer row on the launch: mean {ms['mean']:.2f} ms, median {ms['median']:.2f}, min {ms['min']:.2f}, p95 {ms['p95']:.2f} "
                     f"(host-synchronized; includes the eager attention GR read and the hooks); the eager layer: mean {me['mean']:.2f}, median {me['median']:.2f} ms")
        for line in report(lines, g, items, a.near):
            print(line, flush=True)
        table_path = out / "table_launch.npz"
        t1.save(table_path)
        return 0 if all(ok for _, ok, _ in g) else 4
    finally:
        backend.close()


if __name__ == "__main__":
    sys.exit(main())
