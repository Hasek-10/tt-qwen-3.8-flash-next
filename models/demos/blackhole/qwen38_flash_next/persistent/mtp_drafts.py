# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Real drafts for the round engine: the MTP layer, host-driven, on production's components (b1/ROWS_PROGRAM.md 5.14).

The MTP layer is one QSA decoder layer with its own MoE and MLP-GR.  It shares the target's embedding, LM head and RoPE, and its
input is the fusion of the token's embedding with a root residual (``ttnn/mtp.py`` Qwen38TTNNMTPInput: ``fc_hidden(zc_rms_norm(h)) +
fc_embedding(zc_rms_norm(embed(t)))``).  A row of the layer at position m takes the token at m + 1 and the root at m (the target's
layer-47 residual at m, or the MTP layer's own residual of the row before when it extends a draft) and predicts the token at m + 2.

A round's drafts, as production's draft engine (``ttnn/mtp_draft.py``) and the verify chain (``ttnn/mtp_v2.py``) make them:

  * **alignment** (``observe``): the MTP layer runs over the rows the round kept, in order, with the emitted tokens and the verify
    rows' target residuals as roots, so its K|V cache covers every committed position; the LM head runs on the last row only and
    gives d_1, the draft for the token after the round's last (which is the next round's L);
  * **extension** (``propose``): R - 2 further one-row steps, each on the previous draft and the previous row's own residual,
    give d_2 to d_{R-1}; their K|V rows lie past the committed position, so the state is checkpointed first and restored after
    (the first extension row keeps its input view, as the QSA ownership rules demand).
  Drafts are always greedy (the first largest logit).  Rows the verify pass rejected are never aligned: production runs the layer
  over all R verify rows and keeps the first a + 1, which leaves the same cache because the next round rewrites the rest by position.

The drafts never touch the target's output (the verify pass keeps only rows that equal the one-row decode); they set how many
tokens a round keeps.  The first form reuses what the served build already holds: the model object's embedding, LM head and RoPE,
and the roots from the verify rows' host copies (``Row.final``, bf16 values in float32, which upload exactly).  What it adds to
the chips is the MTP layer's dense weights, its cache (the same size as one QSA layer's) and the shared expert streamer's one slot
for the MTP experts (about 1.4 GB a chip), against the 8.7 GiB a chip left after P_R's strips.  An eager row costs what production's
eager decode of one layer costs, not the persistent launch's: the figure this module prints is for acceptance statistics, and the
drafting inside the round's launches is the later build (the MTP layer as a launch kind of the rows program).

``MtpDrafter`` holds the control flow over an ``ops`` adapter, so its position, token and checkpoint bookkeeping is tested without a
device (``test_mtp_drafts.py``); ``ChipMtp`` is the adapter over production's objects."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Callable, Sequence

import numpy as np

from models.demos.blackhole.qwen38_flash_next.persistent import rounds

BRANCHES, HIDDEN = 4, 2560  # the target's layer-47 residual: four branches of the hidden size


class MtpDrafter(rounds.Drafter):
    """The engine's drafter over an ``ops`` adapter with:

        new_state()                         a fresh MTP layer state at position 0
        root(final)                         a device root from a verify row's host residual ([4 x 2560] float32)
        row(token, root, state, position, retain, predict)
                                            one MTP row -> (state', residual, prediction or None); the root is borrowed, the residual new
        snapshot(state) / restore(state, snapshot)
                                            the checkpoint before the extension rows and the state back after them
        release(*handles)                   free device tensors
        close(state)                        free the state
        session()                           a context manager around each of the drafter's hooks (the chips' makes room in L1 for it:
                                            ``draft_room.py``); ``needs_p1``: the hooks need the one-row program in (the engine switches
                                            back to P_1 before them)

    The states' positions are the MTP layer's (``position`` below), which equal the engine's position at every round start."""

    def __init__(self, ops, rows: int, log: Callable[[str], None] = print, check_prefill: bool = False):
        if not 2 <= rows <= 5:
            raise ValueError(f"{rows} rows: 2 to 5")
        self.ops, self.rows, self.log, self.check_prefill = ops, rows, log, check_prefill
        self.needs_p1 = bool(getattr(ops, "needs_p1", False))
        self.state, self.position = None, 0
        self.q1: int | None = None  # the prediction of the last aligned row: d_1 of the round to come
        self.residual = None  # that row's residual: the root of the first extension row
        self.stats = dict(align_rows=0, align_s=0.0, extension_rows=0, extension_s=0.0, prefill_rows=0, prefill_s=0.0, prefill_checked=0,
                          prefill_right=0)

    # ---- the rows
    def _timed(self, key: str, token: int, root, position: int, retain: bool, predict: bool):
        t0 = time.time()
        state, residual, prediction = self.ops.row(token, root, self.state, position, retain, predict)
        self.stats[key + "_s"] += time.time() - t0
        self.stats[key + "_rows"] += 1
        self.state = state
        return residual, prediction

    def _align(self, key: str, tokens: Sequence[int], finals: Sequence, predict_all: bool = False, expect: Sequence[int] | None = None) -> None:
        """MTP rows at positions ``self.position`` on: row j takes ``tokens[j]`` and the root made from ``finals[j]``; the last one
        (and every one with ``predict_all``) runs the LM head."""

        if self.residual is not None:
            self.ops.release(self.residual)
            self.residual = None
        for j, (token, final) in enumerate(zip(tokens, finals)):
            last = j == len(tokens) - 1
            root = self.ops.root(final)
            try:
                residual, prediction = self._timed(key, int(token), root, self.position, False, last or predict_all)
            finally:
                self.ops.release(root)
            self.position += 1
            if prediction is not None and expect is not None and j < len(expect):
                self.stats["prefill_checked"] += 1
                self.stats["prefill_right"] += int(prediction == int(expect[j]))
            if last:
                self.residual, self.q1 = residual, prediction
            else:
                self.ops.release(residual)

    # ---- the engine's hooks
    def start(self, prompt: Sequence[int], finals: Sequence, first: int) -> None:
        """The MTP layer over the prompt: row m takes the token at m + 1 (the prompt's, then ``first``, the target's token after it)
        and the target's residual at m; its prediction at row m is the token at m + 2 (the checked accuracy)."""

        if len(finals) != len(prompt):
            raise ValueError(f"{len(finals)} residuals for {len(prompt)} prompt tokens")
        if self.state is not None:
            self.ops.close(self.state)
        self.state, self.position = self.ops.new_state(), 0
        tokens = [int(t) for t in prompt[1:]] + [int(first)]
        expect = tokens[1:] if self.check_prefill else None  # the prediction at row m is tokens[m + 1], known up to the prompt's end
        t0 = time.time()
        with self.ops.session():
            self._align("prefill", tokens, finals, predict_all=self.check_prefill, expect=expect)
        self.log(f"mtp: the MTP layer over {len(prompt)} prompt positions in {time.time() - t0:.1f} s, first draft {self.q1}"
                 + (f"; its prediction equals the prompt's next token on {self.stats['prefill_right']} of {self.stats['prefill_checked']} rows"
                    if self.check_prefill else ""))

    def observe(self, record: "rounds.RoundRecord", outs) -> None:
        """A finished round: align over the rows it kept (the emitted tokens, the verify rows' residuals)."""

        kept = len(record.emitted)
        if self.position != record.position:
            raise RuntimeError(f"the MTP layer is at position {self.position}, the round began at {record.position}")
        if kept > len(outs):
            raise RuntimeError(f"{kept} emitted tokens from {len(outs)} verify rows")
        with self.ops.session():
            self._align("align", record.emitted, [outs[i].final for i in range(kept)])

    def propose(self, emitted: list[int], k: int) -> list[int]:
        """The round's k drafts: d_1 from the alignment, d_2 .. d_k by extension rows on the checkpointed state."""

        if self.q1 is None:
            raise RuntimeError("drafts before the prompt was aligned")
        drafts = [self.q1]
        if k > 1:
            with self.ops.session():
                snapshot = self.ops.snapshot(self.state)
                root, owned = self.residual, False
                try:
                    for e in range(k - 1):
                        residual, prediction = self._timed("extension", drafts[-1], root, self.position + e, e == 0, True)
                        if owned:
                            self.ops.release(root)
                        root, owned = residual, True
                        drafts.append(prediction)
                finally:
                    if owned:
                        self.ops.release(root)
                    self.state = self.ops.restore(self.state, snapshot)
        return drafts

    def close(self) -> None:
        with self.ops.session():
            if self.residual is not None:
                self.ops.release(self.residual)
                self.residual = None
            if self.state is not None:
                self.ops.close(self.state)
                self.state = None

    def report(self) -> list[str]:
        s = self.stats
        lines = []
        if s["prefill_rows"]:
            lines.append(f"mtp: prefill {s['prefill_rows']} rows, {1000 * s['prefill_s'] / s['prefill_rows']:.1f} ms a row")
        if s["align_rows"]:
            lines.append(f"mtp: alignment {s['align_rows']} rows, {1000 * s['align_s'] / s['align_rows']:.1f} ms a row (the last of a round with the LM head)")
        if s["extension_rows"]:
            lines.append(f"mtp: extension {s['extension_rows']} rows, {1000 * s['extension_s'] / s['extension_rows']:.1f} ms a row (each with the LM head)")
        if s["prefill_checked"]:
            lines.append(f"mtp: the layer's prediction equals the prompt's next token on {s['prefill_right']} of {s['prefill_checked']} prompt rows")
        return lines


@contextmanager
def resident_experts(layer, *, owner_type=None, sync=None):
    """Hold only the draft layer's validated BF4 pair for this invocation. Leave the backbone streamer alone."""
    if owner_type is None:
        from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import Qwen38BF4ResidentSet

        owner_type = Qwen38BF4ResidentSet
    if sync is None:
        import ttnn

        sync = ttnn.synchronize_device
    original = layer.expert_streamer
    mesh = original.mesh_device
    owner = owner_type(original.cache, mesh)
    try:
        start = time.perf_counter()
        owner.preload_mtp()
        sync(mesh)
        print(f"mtp: draft expert preload {(time.perf_counter() - start) * 1000:.2f} ms", flush=True)
        layer.expert_streamer = owner
        try:
            yield
        finally:
            layer.expert_streamer = original
            sync(mesh)
    finally:
        owner.close()


class ExtensionTimer:
    """Synchronized host wall times for the first extension of a proposal. Each interval includes a fence."""

    def __init__(self, sync, clock=time.perf_counter):
        self.sync, self.clock = sync, clock
        self.samples = {}

    def start(self):
        self.sync()
        self.last = self.clock()

    def mark(self, name):
        self.sync()
        now = self.clock()
        self.samples.setdefault(name, []).append(1000 * (now - self.last))
        self.last = now

    def report(self):
        import statistics

        for stage, samples in self.samples.items():
            warm = samples[1:]
            if warm:
                yield f"extension {stage}: median {statistics.median(warm):.3f} ms ({len(warm)} warm, fenced)"


class ChipMtp:
    """The adapter over production's objects: ``model`` (the served target: embedding, LM head, RoPE through ``model_io``), the MTP
    components ``builder.build_mtp_components()`` made (input mixer, decoder layer, final mixer) and the harness's downloads."""

    def __init__(self, model, components, harness, argmax=rounds.argmax_token, room=None, timer=None, candidates=False):
        if candidates and argmax is not rounds.argmax_token:
            raise ValueError("candidate reduction requires greedy argmax")
        self.candidates = candidates
        self.timer = timer
        self.model, self.components, self.harness, self.argmax = model, components, harness, argmax
        self.room = room  # draft_room.DraftRoom, or None: the served build's L1 is left as it is
        self.needs_p1 = room is not None
        self.embedding, self.lm_head, self.rope = model.model_io.embedding, model.model_io.lm_head, model.rope
        self.input_mixer, self.layer, self.final_mixer = components.input_mixer, components.decoder_layer, components.final_mixer

    def session(self):
        """Around each of the drafter's hooks: with a room, the persistent path's L1 freed for the MTP layer's programs and put
        back after (``draft_room.DraftRoom.freed``); the engine runs the one-row program in before every hook then."""

        import contextlib

        return self.room.freed() if self.room is not None else contextlib.nullcontext()

    def new_state(self):
        state = self.layer.allocate_state()
        if state.position != 0:
            raise RuntimeError("a fresh MTP state starts at position 0")
        return state

    def close(self, state) -> None:
        self.layer.release_state(state)

    def root(self, final):
        """A target residual row as the MTP input mixer takes it: the layer's branch-major residual, BF16 TILE [1, 4, 1, 640] a chip,
        hidden-sharded (the harness's upload; the host copy holds bf16 values, so the upload is exact)."""

        import torch

        return self.harness.upload_sharded(torch.from_numpy(np.ascontiguousarray(final, np.float32).reshape(1, BRANCHES, 1, HIDDEN)))

    def release(self, *handles) -> None:
        import ttnn

        for h in handles:
            if h is not None:
                ttnn.deallocate(h)

    def snapshot(self, state):
        return self.layer.snapshot_state(state)

    def restore(self, state, snapshot):
        return self.layer.restore_state(state, snapshot)

    def _embed(self, token: int):
        import torch

        import ttnn

        uploaded = self.embedding.upload_tokens(torch.tensor([[int(token)]], dtype=torch.int64))
        try:
            return self.embedding(uploaded)
        finally:
            ttnn.deallocate(uploaded.tensor)

    def row(self, token: int, root, state, position: int, retain: bool, predict: bool):
        """One MTP row (draft engine's ``_execute_row``): embed the token, fuse it with the root, run the layer at ``position``, and with
        ``predict`` the final mixer and the shared LM head -> (the state after, the row's residual, the greedy token or None)."""

        import ttnn

        timer = self.timer if retain and predict else None
        if timer:
            timer.start()
        embedding = self._embed(token)
        try:
            mixed = self.input_mixer(embedding, root)
        finally:
            ttnn.deallocate(embedding)
        rope = self.rope.for_position(position)
        if timer:
            timer.mark("input")
        try:
            result = self.layer.forward_decode(mixed, state, token_id=None, cos=rope.cos, sin=rope.sin, block_start_cos=rope.block_start_cos,
                                               block_start_sin=rope.block_start_sin, reuse_qsa_selection=None, retain_input_state=retain,
                                               return_routing=False)
        finally:
            rope.deallocate()
        if timer:
            timer.mark("decoder")
        if result.state.position != position + 1:
            raise RuntimeError(f"the MTP layer advanced to {result.state.position}, not {position + 1}")
        residual, prediction = result.residual_sharded, None
        if self.room is not None and residual.memory_config().buffer_type == ttnn.BufferType.L1:
            # the residual outlives the room (the next row's root): not an L1 tensor in the range the room frees
            moved = ttnn.to_memory_config(residual, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(residual)
            residual = moved
        if predict:
            hidden = self.final_mixer(residual)
            logits = self.lm_head(hidden)
            if timer:
                timer.mark("mixer_head")
            try:
                if self.candidates:
                    # Reduce each vocabulary shard locally. Resolve ties in ascending global token order.
                    prediction = int(self.lm_head.greedy_token(logits).item())
                else:
                    full = self.lm_head.gather_full_logits(logits)
                    try:
                        if timer:
                            timer.mark("gather")
                        host = ttnn.to_torch(ttnn.get_device_tensors(full)[0]).float().reshape(-1).numpy()
                        prediction = self.argmax(host)
                    finally:
                        ttnn.deallocate(full)
            finally:
                ttnn.deallocate(logits.tensor)
                ttnn.deallocate(hidden)
            if timer:
                timer.mark("candidates" if self.candidates else "readback_argmax")
        return result.state, residual, prediction
