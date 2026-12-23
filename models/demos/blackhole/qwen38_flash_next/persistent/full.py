# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M3: the whole 48-layer decode step at one row a step, on today's path or with program B (oneshot.py) in every layer.

Today's model is built by today's builder (``build_target``): ``--path today`` with its experts resident, ``--path hybrid``
without them (``expert_residency="streamed"``; the layers never ask for them) and with the quarter-expert layout loaded
instead.  The two do not fit in DRAM together, so each path is its own process.

The captured prompt is teacher-forced through ``forward_decode`` one token at a time (no prefill): every token's logits,
final hidden state and, with ``--observe``, every layer's output residual are saved.  Then one further step is captured as
a trace (``prepare_decode_inputs`` + ``forward_decode_prepared``: device work only) and launched ``--time`` times.

    python -m ...persistent.full --path hybrid --out DIR --time 120 --observe

Faster tries (all off by default; ``state_snapshot.py`` and ``variants.py``): ``--save-state DIR`` writes the decode state after
the fill (or after ``--save-at`` tokens) and ``--load-state DIR`` starts from it in place of the fill; ``--state-selfcheck K``
saves, runs the last K tokens, restores and runs them again, in one process; ``--reference NPZ`` compares the run's arrays
with a reference run's; ``--variants FILE`` builds the model once and runs a list of option sets on it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import types
from pathlib import Path

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent import bench
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh


def build_model(mesh, out: Path, residency: str, allocated_context: int | None = None):
    """Today's builder as tests/tp_harness.py makes it, and its whole text model.  ``allocated_context``: the QSA cache
    capacity (the harness default is 32,768; production's server allocates 262,144), under its own cache label."""

    from models.demos.blackhole.qwen38_flash_next.tests.tp_harness import Qwen38TPHarness
    from models.demos.blackhole.qwen38_flash_next.tools.live_decode_diagnostic import prepare_live_decode_diagnostic
    from models.demos.blackhole.qwen38_flash_next.tools.runtime_admission import sha256_of
    from models.demos.blackhole.qwen38_flash_next.ttnn.builder import Qwen38TTNNBuilder

    if allocated_context:
        os.environ["QWEN38_CACHE_LABEL"] = f"c{allocated_context}-vllm"
    h = Qwen38TPHarness(mesh, out)
    extension = Path(ttnn._ttnn.__file__).resolve()
    prepared = prepare_live_decode_diagnostic(
        checkpoint_root=h.checkpoint.root, component_cache_root=h.component_cache_root, routed_bf4_scratch_root=h.caches / "bf4-experts",
        model_io_cache_root=h.caches / h.cache_label / "model-io", tt_metal_sha=h.tt_metal_sha, runtime_extension=extension,
        runtime_sha256=sha256_of(extension), physical_ids=h.contract.physical_ids, bf4_corpus_root=None, bf4_corpus_verification=None,
        **({"allocated_context": allocated_context} if allocated_context else {}))
    builder = Qwen38TTNNBuilder(
        checkpoint=prepared.checkpoint, placement=prepared.placement, mesh_device=mesh, mesh_contract=prepared.mesh_contract,
        provenance=prepared.provenance, cache_roots=prepared.cache_roots, collective_topology=h.topology, expert_residency=residency,
        qsa_cache_capacity=prepared.qsa_cache_capacity)
    target = builder.build_target()
    return h, builder, target.model


class QsaCapture:
    """What a standalone test of one QSA layer needs, taken from today's eager body while a long context is on the chips: for
    each chosen layer and each captured position the layer input, the index query and raw index key, the main projections
    (query, gate, key, value), the block scores given to today's top-k and its block ids, the sparse index row, the attention
    output before the gate (sparse_sdpa), after it, and after the output projection and the sum over the chips; the RoPE rows
    the layer was given; and, once, the layer's K|V cache rows and block keys after the last captured position."""

    def __init__(self, model, layers):
        self.model, self.layers, self.records, self.cur, self.undo = model, list(layers), [], None, []

    @staticmethod
    def chips(tensor) -> np.ndarray:
        return np.stack([ttnn.to_torch(t).float().numpy() for t in ttnn.get_device_tensors(tensor)])

    def install(self):
        cap = self

        def patch(owner, name, wrapper):
            original = getattr(owner, name)
            setattr(owner, name, wrapper(original))
            self.undo.append((owner, name, original))

        for index in self.layers:
            module = self.model.layers[index].attention

            def decode(original, index=index):
                def run(hidden_sharded, state, **kw):
                    cap.cur = rec = {"layer": index, "position": int(state.next_position), "input": cap.chips(hidden_sharded)}
                    for name in ("cos", "sin", "block_start_cos", "block_start_sin"):
                        if kw.get(name) is not None:
                            rec[name] = cap.chips(kw[name])[0]
                    try:
                        result = original(hidden_sharded, state, **kw)
                    finally:
                        cap.cur = None
                    rec["output"] = cap.chips(result.hidden_sharded)
                    rec["complete_blocks"] = int(result.state.compressed_blocks)
                    cap.records.append(rec)
                    return result
                return run

            def index_projection(original):
                def run(*args, **kw):
                    index_query, raw_key = original(*args, **kw)
                    cap.cur.update(index_query=cap.chips(index_query), raw_key=cap.chips(raw_key))
                    return index_query, raw_key
                return run

            def main_projection(original):
                def run(*args, **kw):
                    query, gate, key, value = original(*args, **kw)
                    cap.cur.update(query=cap.chips(query), gate=cap.chips(gate), key=cap.chips(key), value=cap.chips(value))
                    return query, gate, key, value
                return run

            def attention(original):
                def run(query, gate, sparse_indices, state):
                    cap.cur["sparse_indices"] = cap.chips(sparse_indices)[0].reshape(-1).astype(np.int64)
                    gated = original(query, gate, sparse_indices, state)
                    cap.cur["gated"] = cap.chips(gated)
                    return gated
                return run

            patch(module, "forward_decode", decode)
            patch(module, "_index_projection", index_projection)
            patch(module, "_main_projection", main_projection)
            patch(module, "_sparse_value_attention", attention)

        def topk(original):
            def run(scores, *args, **kw):
                ids = original(scores, *args, **kw)
                if cap.cur is not None:
                    cap.cur.update(scores=cap.chips(scores)[0].reshape(-1), block_ids=cap.chips(ids)[0].reshape(-1).astype(np.int64),
                                   valid_length=int(kw.get("valid_length", 0)))
                return ids
            return run

        def sdpa(original):
            def run(*args, **kw):
                output = original(*args, **kw)
                if cap.cur is not None:
                    cap.cur["sdpa"] = cap.chips(output)
                return output
            return run

        patch(ttnn.experimental, "topk_large_indices", topk)
        patch(ttnn.transformer, "sparse_sdpa", sdpa)

    def remove(self):
        for owner, name, original in reversed(self.undo):
            setattr(owner, name, original)
        self.undo = []

    def save(self, state, out: Path, tokens: int):
        """The records, and each layer's caches as they stand (``tokens`` rows are written)."""

        data = {"layers": np.array(self.layers), "tokens": tokens}
        for rec in self.records:
            for name, value in rec.items():
                if name not in ("layer", "position"):
                    data[f"L{rec['layer']}_p{rec['position']}_{name}"] = np.asarray(value)
        bf16 = lambda t: ttnn.to_torch(t).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
        for index in self.layers:
            qsa = state.layers[index].attention
            rows = []
            for t in ttnn.get_device_tensors(qsa.packed_kv_cache):  # a chip's own K|V head: [context, 512], the first ``tokens`` rows written
                part = ttnn.slice(t, (0, 0, 0, 0), (1, 1, tokens, int(t.shape[-1])), memory_config=ttnn.DRAM_MEMORY_CONFIG)
                rows.append(bf16(part).reshape(tokens, -1).copy())
                ttnn.deallocate(part)
            data[f"L{index}_kv_bf16"] = np.stack(rows)
            keys = bf16(ttnn.get_device_tensors(qsa.compressed_index_cache)[0])
            keys = keys.reshape(-1, keys.shape[-1])
            data[f"L{index}_block_keys_bf16"] = keys[: tokens // 4 + 64].copy()
            data[f"L{index}_block_key_rows_allocated"] = keys.shape[0]
            data[f"L{index}_kv_shape"] = np.array(tuple(ttnn.get_device_tensors(qsa.packed_kv_cache)[0].shape))
        np.savez(out / "qsa-capture.npz", **data)
        names = sorted({n.split("_", 2)[2] for n in data if n.startswith("L") and "_p" in n})
        print(f"== QSA capture: layers {self.layers}, positions {sorted({r['position'] for r in self.records})}, {len(self.records)} records ({', '.join(names)}); "
              f"K|V rows {data[f'L{self.layers[0]}_kv_bf16'].shape}, block keys {data[f'L{self.layers[0]}_block_keys_bf16'].shape}; saved {out / 'qsa-capture.npz'}", flush=True)


class TodayQsa:
    """--qsa-compare, the branch on today's QSA attention: every QSA layer's output and selected blocks, by (position, layer)."""

    def __init__(self):
        self.records, self.ids, self.active = {}, None, False

    def topk(self, original):
        def run(scores, *args, **kw):
            ids = original(scores, *args, **kw)
            if self.active:
                self.ids = QsaCapture.chips(ids)[0].reshape(-1).astype(np.int64)
            return ids
        return run

    def __call__(self, q, p, result):
        if self.active:
            ids = self.ids if self.ids is not None else np.zeros(0, np.int64)
            self.records[(p, q)] = {"out": QsaCapture.chips(result.hidden_sharded).reshape(-1), "blocks": np.sort(ids[: min(512, (p + 1) // 4)])}
            self.ids = None


def forced(model, tokens, state, first_retains: bool):
    """Teacher-force ``tokens`` -> (logits [n, vocabulary], the state after).  ``first_retains``: the first step starts a branch of
    an active snapshot."""

    rows = []
    for t, token in enumerate(tokens):
        prepared = model.prepare_decode_inputs(int(token), state)
        output = model.forward_decode(prepared.input_token_id, state, return_logits=True, retain_hidden=False, retain_hyper_residual=False,
                                      retain_input_state=bool(first_retains and t == 0), _prepared_inputs=prepared)
        state = output.state
        full = model.model_io.lm_head.gather_full_logits(output.logits)
        rows.append(ttnn.to_torch(ttnn.get_device_tensors(full)[0]).float().reshape(-1).numpy())
        ttnn.deallocate(full)
        output.release_tensors()
        prepared.release()
    return np.stack(rows), state


def forced_row(model, h, state, token: int, observe: bool, fused_gdn=None):
    """One teacher-forced token with everything the 51-token run saves.  -> (the state after, {"logits", "hidden", "final"
    and, observing, "layers": every layer's output residual}).  The prepared form, as forward_decode_prepared calls it,
    plus the layer observer.  The eager form cannot run in this clone: with the fused PLE bound, ``ple_layer_fused`` hands a
    step without a prepared row back to ``_apply_ple``, which calls it again (RecursionError at layer 1)."""

    seen = []

    def observer(index, residual, layer_state, aux):
        if fused_gdn is not None and fused_gdn.observe_late(index):  # its launch runs with the next layer's
            seen.append(None)
            return
        if seen and seen[-1] is None:  # the pair's first layer: its residual, from the pair's launch
            seen[-1] = h.download_sharded(fused_gdn.early).reshape(-1).numpy().astype(np.float32)
        seen.append(h.download_sharded(residual).reshape(-1).numpy().astype(np.float32))

    prepared = model.prepare_decode_inputs(int(token), state)
    output = model.forward_decode(prepared.input_token_id, state, return_logits=True, retain_hidden=True, retain_hyper_residual=True,
                                  layer_observer=observer if observe else None, _prepared_inputs=prepared)
    state = output.state
    prepared.release()
    full = model.model_io.lm_head.gather_full_logits(output.logits)
    row = {"logits": ttnn.to_torch(ttnn.get_device_tensors(full)[0]).float().reshape(-1).numpy()}
    ttnn.deallocate(full)
    row["hidden"] = h.download_sharded(output.hidden_sharded).reshape(-1).numpy()
    row["final"] = h.download_sharded(output.hyper_residual_sharded).reshape(-1).numpy()
    if observe:
        row["layers"] = np.stack(seen)
    output.release_tensors()
    return state, row


def kl(p_logits: np.ndarray, q_logits: np.ndarray) -> np.ndarray:
    """KL(p || q) per row of two [n, vocabulary] logit arrays."""

    lp = torch.log_softmax(torch.from_numpy(p_logits).double(), -1)
    lq = torch.log_softmax(torch.from_numpy(q_logits).double(), -1)
    return (lp.exp() * (lp - lq)).sum(-1).numpy()


def traced_step(mesh, model, state, token: int, n: int, batches: int = 3, with_trace=None):
    """The step at the current position, untraced once (it compiles that position's programs: today's QSA is not the same
    programs at every position), rolled back through today's snapshot, then captured and launched n times back to back, three
    times (``batches``).  -> (us a launch, the state after, the trace's logits).  A failure inside the capture exits 3
    (closing the mesh then hangs).  ``with_trace(replay)``: called before the trace is released, with ``replay(k)``: the trace
    k times back to back, the device synchronised before and after -> the microseconds it took (``--chain-log``).  An
    exception it raises is not the capture's: the trace is released as after any step, and it is raised then (a variant
    session records the variant as failed, exit 4, and goes on; exit 3 is a hang's, and the runners reset the board on it)."""

    kw = dict(return_logits=True, retain_hidden=False, retain_hyper_residual=False)
    prepared = model.prepare_decode_inputs(token, state)
    snapshot = model.snapshot_state(state)
    output = model.forward_decode(prepared.input_token_id, state, retain_input_state=True, _prepared_inputs=prepared, **kw)
    untraced = ttnn.to_torch(ttnn.get_device_tensors(model.model_io.lm_head.gather_full_logits(output.logits))[0]).float().reshape(-1).numpy()
    after = output.state
    output.release_tensors()
    state = model.restore_state(after, snapshot)
    ttnn.synchronize_device(mesh)
    try:
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        output = model.forward_decode(prepared.input_token_id, state, _prepared_inputs=prepared, **kw)
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        first = ttnn.to_torch(ttnn.get_device_tensors(model.model_io.lm_head.gather_full_logits(output.logits))[0]).float().reshape(-1).numpy()
        def replay(k: int) -> float:
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            for _ in range(k):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            return (time.perf_counter() - t0) * 1e6

        runs = [replay(n) / n for _ in range(batches)]
        failure = None
        if with_trace is not None:
            try:
                with_trace(replay)
            except Exception as error:  # noqa: BLE001 - raised below, once the trace is released
                failure = error
        ttnn.release_trace(mesh, trace)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    if failure is not None:
        raise failure
    return runs, output.state, untraced, first


def traced_layer(mesh, h, model, state, index: int, residual_host: np.ndarray, n: int, one=None, extra_keep=(), token: int = 0) -> dict:
    """One layer of the model as a trace, at the state's position: its attention GR read, its attention and the route.  The
    layer runs once untraced (rolled back through the layer's own snapshot), is captured, and is launched n times, three times.
    Today's path keeps the trace's input tensor alive; the hybrid reads the residual tensor the launch before wrote.  The PLE
    layer's token row (``token``) is prepared before the runs, as the traced step prepares it, and its host context is set back
    to the row's source before the capture."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import layer as layer_module
    from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNLayerType

    layer, layer_state = model.layers[index], state.layers[index]
    qsa = layer.layer_type is Qwen38TTNNLayerType.QSA
    rope = model.rope.for_position(state.position) if qsa else None
    kw = dict(cos=rope.cos, sin=rope.sin, block_start_cos=rope.block_start_cos, block_start_sin=rope.block_start_sin) if qsa else {}
    residual = h.upload_sharded(torch.from_numpy(residual_host.copy()).to(torch.bfloat16).reshape(1, 4, 1, 2560))
    keep = {id(residual)} | ({id(one.residual)} if one is not None else set()) | set(extra_keep)
    free = layer_module._deallocate_unique
    layer_module._deallocate_unique = lambda *ts: free(*(t for t in ts if id(t) not in keep))
    original = one.install(layer, index, keep=keep) if one is not None else None
    prepared = None
    if getattr(layer, "ple", None) is not None:
        prepared = layer.ple.prepare_decode_input(torch.tensor([[int(token)]], dtype=torch.long), layer_state.ple)
        kw["prepared_ple"] = prepared
    try:
        snapshot = layer.snapshot_state(layer_state)
        result = layer.forward_decode(residual, layer_state, retain_input_state=True, **kw)
        if one is None:
            ttnn.deallocate(result.residual_sharded)
        layer_state = layer.restore_state(result.state, snapshot)
        if prepared is not None:  # the untraced run advanced the host context; the capture checks it against the row's source
            ctx = prepared.source_token_context
            layer_state.ple.token_context = None if ctx is None else ctx.clone()
        ttnn.synchronize_device(mesh)
        source = residual if one is None else one.residual
        # The variant still owns the original QSA view at teardown. Keep that
        # checkpoint through capture, then discard the trace's branch once.
        checkpoint = layer.snapshot_state(layer_state) if qsa else None
        try:
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            result = layer.forward_decode(source, layer_state, retain_input_state=qsa, **kw)
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
            runs = []
            for _ in range(3):
                ttnn.synchronize_device(mesh)
                t0 = time.perf_counter()
                for _ in range(n):
                    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh)
                runs.append((time.perf_counter() - t0) * 1e6 / n)
            ttnn.release_trace(mesh, trace)
            if qsa:
                layer.restore_state(result.state, checkpoint)
        except BaseException:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(3)
    finally:
        layer_module._deallocate_unique = free
        if original is not None:
            layer._route_through_gr_and_moe = original
        if prepared is not None:
            prepared.release()
    return {"layer": index, "type": layer.layer_type.value, "us_per_launch": runs}


def hub_line(one, r: dict) -> str:
    """A diagnostic after a layer's trace: the route hub's stamps from its last launch into ``r["hub"]``, and a summary for the
    log line (chip 0: the step's last stamp; with INPUT_SEM the handoffs' arrival after the hub's own start)."""

    if one is None:
        return ""
    try:
        from models.demos.blackhole.qwen38_flash_next.persistent.oneshot import hub_stamps

        r["hub"] = hub_stamps(one)
        w = r["hub"]["words_us"][0]
        span = lambda v: v is not None and -2000 < v < 2000  # words left from an older launch lie seconds away
        last = max(i for i, v in enumerate(w[:22]) if span(v) and v >= 0)  # a step's marks (words 22 to 27: --edge-stamps')
        line = f"; hub chip 0: step {w[last]:.1f} us to word {last}"
        if span(w[31]) and span(w[30]) and w[31] < 0:
            line += f", handoffs {w[30] - w[31]:.1f} us after its start, then {-w[30]:.1f} us to the step's start"
        return line
    except Exception as e:
        r["hub"] = {"error": repr(e)}
        return f"; hub stamps: {e!r}"


def chain_log(a, built, rec: dict, say):
    """``--chain-log N``: -> ``traced_step``'s keywords: its ``with_trace`` (nothing without the option): N more replays of the
    traced step with the route hubs' launch log (chain_log.py), its record in ``rec["chain"]`` and its lines to ``say``."""

    if not getattr(a, "chain_log", 0):
        return {}
    if built.one is None:
        raise SystemExit("--chain-log reads the route hubs' launch log: --path hybrid with --one-program")
    from models.demos.blackhole.qwen38_flash_next.persistent import chain_log as chain

    def after(replay):
        # inside traced_step's capture, where any exception exits 3 (a hang's code): the log's own refusal is a line
        try:
            rec["chain"] = chain.measure(built.one, replay, a.chain_log)
            text = chain.lines(rec["chain"])
        except (RuntimeError, SystemExit) as error:
            rec["chain"], text = {"error": str(error)}, [f"== chain: not measured: {error}"]
        for line in text:
            say(line)

    return {"with_trace": after}


def phase_layers(a, model) -> dict:
    """``--time-phases``: layer -> its launch's kind (``timeline.KINDS``); "auto" takes one layer of each kind."""

    from models.demos.blackhole.qwen38_flash_next.persistent import timeline
    from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNLayerType

    if not a.time_phases:
        return {}
    types = ["qsa" if layer.layer_type is Qwen38TTNNLayerType.QSA else "gdn" for layer in model.layers]
    if a.time_phases == "auto":
        return {layer: kind for kind, layer in timeline.pick(types).items()}
    return {int(v): timeline.kind_of(types, int(v)) for v in a.time_phases.split(",") if v}


def oracle_residual(oracle: str, tokens: int):
    """layer -> the oracle's residual entering it at the prompt's last token (a layer's time does not depend on its values)."""

    data = np.load(oracle)
    return lambda index: data[f"layer{index - 1}"][tokens - 1]


def layers_alone(mesh, h, model, state, built, a, token: int, x_of, say) -> list:
    """``--time-layers`` and ``--time-phases``, after the timed step (last: a layer's trace leaves that layer's state at a point
    of its own): each layer alone as a trace (``traced_layer``), its line, and for a ``--time-phases`` layer every stamp word
    of its last launch as a table (``timeline.py``).  ``x_of(layer)``: the residual entering the layer.  -> the records."""

    from models.demos.blackhole.qwen38_flash_next.persistent import timeline

    one, step, fused_gdn = built.one, built.step, built.gdn_route
    phases = phase_layers(a, model)
    if phases and one is None:
        raise SystemExit("--time-phases reads the launches' stamps: --path hybrid")
    if fused_gdn is not None:
        fused_gdn.pairing = False  # a layer timed alone runs alone
    out = []
    for index in dict.fromkeys([*(int(v) for v in a.time_layers.split(",") if v), *phases]):
        if one is not None:
            one.install(model.layers[index], index)  # as between two layers: no copy of the residual
        r = traced_layer(mesh, h, model, state, index, x_of(index), 200, one, extra_keep={id(step.out)} if step is not None else (), token=token)
        hub = hub_line(one, r)
        out.append(r)
        say(f"== {a.path}: layer {index} ({r['type']}) alone: {np.median(r['us_per_launch']):.1f} us a launch at position {state.position}{hub}")
        if index in phases:
            r["timeline"] = timeline.collect(one, step, index, phases[index], float(np.median(r["us_per_launch"])), edge=a.edge_stamps)
            say(timeline.table(r["timeline"]))
    return out


def gates(model, a, out: Path, path: str, t0: float) -> None:
    """The closest this harness comes to the repo's A3 replay: for each shipped CPU greedy record, the prompt is teacher-forced
    through the decode step (the server prefills it; prefill needs today's experts, which the hybrid process does not hold),
    then the model's own greedy tokens are compared with the record's.  -> the first index where the streams part."""

    import glob

    here = Path(__file__).resolve().parents[1]
    pins = json.load(open(here / "tools/ci/baselines/A3-chunked-32k-divergence_index.json"))["expected"]
    recs = {}
    state = model.allocate_state()
    for f in sorted(glob.glob(str(here / "tools/acceptance/greedy-prompts/prompt-*-greedy.json"))):
        r = json.load(open(f))
        name = r["prompt"]
        if name not in pins or (a.gate_prompts and name not in a.gate_prompts.split(",")):
            continue
        state = model.reset_state(state)
        token, got = None, []
        for i, token in enumerate(r["prompt_token_ids"]):
            last = i == len(r["prompt_token_ids"]) - 1
            prepared = model.prepare_decode_inputs(int(token), state)
            output = model.forward_decode(prepared.input_token_id, state, return_logits=False, resolve_greedy=last, retain_hidden=False,
                                          retain_hyper_residual=False, _prepared_inputs=prepared)
            state = output.state
            if last:
                got.append(int(output.greedy_token.reshape(-1)[0]))
            output.release_tensors()
            prepared.release()
        want = [int(v) for v in r["generated_token_ids"]]
        while len(got) < len(want):
            prepared = model.prepare_decode_inputs(got[-1], state)
            output = model.forward_decode(prepared.input_token_id, state, return_logits=False, resolve_greedy=True, retain_hidden=False,
                                          retain_hyper_residual=False, _prepared_inputs=prepared)
            state = output.state
            got.append(int(output.greedy_token.reshape(-1)[0]))
            output.release_tensors()
            prepared.release()
        first = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), None)
        recs[name] = {"prompt_tokens": len(r["prompt_token_ids"]), "tokens": len(want), "first_divergence": first, "pinned_with_prefill": pins[name], "generated": got}
        print(f"== {path}: greedy replay '{name}' ({len(r['prompt_token_ids'])} prompt tokens, {len(want)} generated): first divergence "
              f"{'none' if first is None else first}; the pin with today's prefill: {'none' if pins[name] is None else pins[name]}; {time.time() - t0:.0f} s", flush=True)
    (out / f"gates-{path}.json").write_text(json.dumps(recs, indent=1))
    model.release_state(state)


def parser() -> argparse.ArgumentParser:
    """The harness's command line.  The switches of the persistent wiring are ``serving.install.Options``' fields."""

    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True, choices=("today", "hybrid"))
    ap.add_argument("--tokens", type=int, default=51)
    ap.add_argument("--time", type=int, default=0)
    ap.add_argument("--observe", action="store_true", help="save every layer's output residual for every token")
    ap.add_argument("--tail", action="store_true", help="hybrid: each launch also runs the next layer's attention GR read")
    ap.add_argument("--proj", action="store_true", help="hybrid with --tail: a launch before a GDN layer also runs that layer's fused projection")
    ap.add_argument("--outproj", action="store_true", help="hybrid: a GDN layer's launch starts with its own output projection")
    ap.add_argument("--f-depth", type=int, default=1, help="hybrid: the streamers' fixed-weight reads in flight")
    ap.add_argument("--fixed", default="bf16", choices=("bf16", "bf8"), help="hybrid: the fixed weights' format on the streamers")
    ap.add_argument("--expert-fidelity", default="HiFi4", choices=("HiFi4", "HiFi3"),
                    help="hybrid: the experts' (bfp4) matmuls; HiFi3 gives HiFi4's bits for bfp4 weights, one fidelity pass fewer")
    ap.add_argument("--qsa", action="store_true", help="hybrid with --tail: every QSA layer's attention is a launch of its own (qstep.py) before the route's")
    ap.add_argument("--qsa-check", action="store_true", help="with --qsa: every launch's pieces against float64 on the device's own inputs (untraced tokens)")
    ap.add_argument("--qsa-tight-rects", action="store_true", help="trim the QSA multicasts to the attention streamers")
    ap.add_argument("--qsa-tail-proj", action="store_true", help="run QSA input projection tiles in the previous GDN tail with --qsa-relay --qsa-pack")
    ap.add_argument("--qsa-pack", action="store_true", help="combine adjacent QSA rank multicasts with --qsa-relay")
    ap.add_argument("--qsa-relay", action="store_true", help="send the preceding tail's packed input directly to the QSA hub")
    ap.add_argument("--ple-pair", action="store_true", help="pair key/query norms and gathers with --ple-full-row")
    ap.add_argument("--ple-hoist", action="store_true", help="reuse the PLE gate's BF16 copy and SFPU setup with --ple-gate-rows")
    ap.add_argument("--ple-fold-stats", action="store_true",
                    help="the fused PLE's group norms: the stats tiles' all-gather inside the stats program (the line transport of "
                         "ttnn/fused/gr_fold, the all-gather's pages); data movement only")
    ap.add_argument("--ple-fold-norms", action="store_true",
                    help="with --ple-pair: the all-gather of the normalized key and query inside their normalize program (the same "
                         "transport); data movement only")
    ap.add_argument("--qsa-three-rects", action="store_true",
                    help="with --qsa: the QSA hub multicasts to three rectangles in place of four, the same cores (column 6 and columns 7 "
                         "to 10 as one, over the NoC columns without Tensix cores): its runtime arguments alone (QsaStep.three_rects)")
    ap.add_argument("--fuse", action="store_true", help="with --qsa: a QSA layer's attention and its route as one launch (b1/fused_ops/attention_route)")
    ap.add_argument("--fuse-hold", action="store_true", help="with --fuse: the route's weights stream only from the attention's output projection on")
    ap.add_argument("--fuse-gdn", action="store_true", help="with --outproj: a GDN layer's step and its route as one launch (b1/fused_ops/gdn_route)")
    ap.add_argument("--lm-head", default="today", choices=("today", "logits", "both"),
                    help="the LM head as one launch (b1/fused_ops/lm_head, persistent/lm_head.py): 'logits' writes today's logits row; 'both' "
                         "also the greedy token and the candidate row. With --lm-head-blocks today (the default) it replays today's K "
                         "blocks for today's bits; 'none' sums K straight through (closer to float64, not today's bits; NOTES 27)")
    ap.add_argument("--lm-head-blocks", default="today", choices=("today", "none"),
                    help="with --lm-head: replay today's DRAM-sharded matmul's K blocks and partials reload ('today') or not ('none')")
    ap.add_argument("--ple-proj", action="store_true",
                    help="with --ple-full-row: the PLE's key and value projections as one launch of the lm_head op at bank bandwidth, "
                         "today's arithmetic (persistent/ple_proj.py, NOTES 27)")
    ap.add_argument("--ple-full-row", action="store_true",
                    help="the host uploads the PLE row whole as the replicated tile the step's tilize and all_gather made "
                         "(persistent/ple_row.py): those two programs go, the bits stay")
    ap.add_argument("--fuse-gdn-row-sfpu", type=int, default=0, choices=(0, 2, 4, 8),
                    help="with --fuse-gdn: the heads' SiLU on row 0's faces only, this many SFPU iterations a face (2 is bit-equal; NOTES 25b)")
    ap.add_argument("--fuse-gdn-split", type=int, default=1, choices=(1, 2, 4),
                    help="with --fuse-gdn: each GDN value head on this many head cores, each owning its share of the value columns (NOTES.md 25)")
    ap.add_argument("--fuse-gdn-row-ops", action="store_true",
                    help="with --fuse-gdn-row-sfpu: the heads' other SFPU steps on row 0 too (norm statistics, sigmoids, products), bitwise")
    ap.add_argument("--fuse-gdn-packed", action="store_true",
                    help="with --fuse-gdn: the heads' conv packed into one tile (tile t's row 0 at row 2t), bitwise (NOTES 27)")
    ap.add_argument("--fuse-gdn-packed-taps", action="store_true",
                    help="with --fuse-gdn-packed: the heads' conv taps packed once at load, four reads a head instead of 96, bitwise (NOTES 27)")
    ap.add_argument("--fuse-gdn-gates-first", action="store_true",
                    help="with --fuse-gdn: the heads' gates computed before the conv, in the wait for its inputs, bitwise (NOTES 27)")
    ap.add_argument("--fuse-gdn-rec-merged", action="store_true",
                    help="the GDN heads' recurrence with fewer DST round trips, bitwise (NOTES 27)")
    ap.add_argument("--fuse-gdn-norms-rne", action="store_true",
                    help="with --fuse-gdn-norms-paired and --fuse-gdn-row-ops: the norms' bf16 roundings done in DST (NOTES 27)")
    ap.add_argument("--fuse-gdn-norms-trunc", action="store_true",
                    help="as --fuse-gdn-norms-rne with the roundings toward zero (the fp32 value's top half), which is what the "
                         "packer's bf16 keeps; bitwise if the block probe says so (NOTES 27)")
    ap.add_argument("--fuse-gdn-early", default="", metavar="PARTS",
                    help="the GDN head's early start, a comma list of gate_rows (the decay gate on rows, then spread over its "
                         "tile), gates_early (a sender pushes its gates from inside its issue loop and its own conv inputs before "
                         "the multicast; the reduce scalers filled inside the waits), state_late (a receiver reads its state "
                         "after the conv's inputs) and norm_own (with the head split, the gated norm's products on a core's own "
                         "tiles); each bitwise if the block probe says so (NOTES 27)")
    ap.add_argument("--fuse-gdn-norms-half", action="store_true",
                    help="as --fuse-gdn-norms-rne with the roundings to nearest, a tie away from zero; bitwise if the block probe "
                         "says so (NOTES 27)")
    ap.add_argument("--fuse-gdn-norms-paired", action="store_true",
                    help="the heads' two l2 norms interleaved step by step, bitwise (NOTES 27)")
    ap.add_argument("--fuse-gdn-fast-reads", action="store_true",
                    help="with --fuse-gdn-packed: the heads' conv reads issued statefully, one accessor call a tile, bitwise (NOTES 27)")
    ap.add_argument("--fuse-gdn-out-hub", action="store_true",
                    help="with --fuse-gdn: the heads write their gated rows straight into the route hub's slot (no 96 reads), bitwise (NOTES 27)")
    ap.add_argument("--skip-rout", action="store_true",
                    help="with --hub-blocks: layers 1..46 leave the residual's DRAM copy alone (the next launch reads the hubs' L1 copy); "
                         "the decode writes it while observing (--observe), the timed step never")
    ap.add_argument("--one-program", action="store_true",
                    help="with --fuse, --fuse-gdn and --hub-blocks: every layer's launch one program (b1/fused_ops/layer_route), bitwise (NOTES 27)")
    ap.add_argument("--lead-tail", action="store_true",
                    help="with --one-program and --proj: layers 0 and 1, whose launches before run no tail, take their attention GR read "
                         "and GDN projection from a launch of their own, the route launch's tail alone (persistent/lead.py); today's read, "
                         "gather and projection go (NOTES 27)")
    ap.add_argument("--split-links", action="store_true",
                    help="with --one-program: each hub's backward exchanges go over the other hub's fabric link, so that a fabric "
                         "router carries one direction of one hub's exchanges; data movement only (NOTES 27)")
    ap.add_argument("--one-rect", action="store_true",
                    help="hybrid: the route hub multicasts to one rectangle, the bounding rectangle of the grid's two runs of columns "
                         "(the same cores), in place of one a run: half its multicast commands, its runtime arguments alone "
                         "(OneShot.one_rect, b1/REDUCE.md 23)")
    ap.add_argument("--state-trid", action="store_true", help="track GDN hub writes separately from pending state writes")
    ap.add_argument("--share-conv", action="store_true", help="divide packed history reads across two GDN partners")
    ap.add_argument("--qk-first", action="store_true", help="publish Q and K before expanding V on packed GDN heads")
    ap.add_argument("--head-ready", action="store_true", help="hand off GDN rows before writing the DRAM mirror")
    ap.add_argument("--release-reads", action="store_true", help="signal route weight readers after the final GDN read barrier")
    ap.add_argument("--qsa-prefetch-out", action="store_true", help="stream QSA output weights during hub preparation")
    ap.add_argument("--qsa-local-list", action="store_true", help="skip QSA index scoring when one key row fits and all blocks are kept")
    ap.add_argument("--pack-gdn", action="store_true", help="send two packed GDN multicasts in the single-row union")
    ap.add_argument("--pack-tail", action="store_true",
                    help="pack the four projection inputs together for one multicast in the one-row tail")
    ap.add_argument("--early-gu", action="store_true",
                    help="one-program decode: release the first gate/up slab after the seventh routed expert")
    ap.add_argument("--hub-tail-early", action="store_true",
                    help="with --one-program: the route hub starts the tail's gated-residual read as soon as the new residual is packed, "
                         "beside its copies of it and not after them (PD_TAIL_EARLY; the same arithmetic)")
    ap.add_argument("--hub-no-keep", action="store_true",
                    help="with --one-program: the route hub keeps no copy of a step's residual and expert ids for the host "
                         "(PD_NO_KEEP; oneshot.hub_view then reads stale slots; nothing a step computes reads them)")
    ap.add_argument("--qsa-out-relay", action="store_true",
                    help="with --one-program: the QSA hub writes its packed output row straight into the route hub's attention slab "
                         "and hands over; today's output tensor is written after the handoff (PD_QSA_OUT_RELAY; the same bytes)")
    ap.add_argument("--edge-stamps", action="store_true",
                    help="with --one-program, a diagnostic build: both hubs stamp their kernels' entry, last step and exit in free "
                         "stamp words (PD_EDGE_STAMPS; --time-phases prints them)")
    ap.add_argument("--ple-gate-rows", action="store_true",
                    help="the fused PLE gate's products, their sums and the gated products on the four branch rows alone (two SFPU "
                         "iterations a face on faces 0 and 1) instead of whole tiles: the same instructions on the rows that hold "
                         "values, bitwise (NOTES 27)")
    ap.add_argument("--helpers", type=int, default=0,
                    help="with --one-program and --proj: that many idle cores (no streamer, hub or head core) take a share of the GDN "
                         "output projection's and the next layer's fused projection's output tiles, each tile still one core's whole "
                         "multiply (bitwise); 40 leaves no core more than two projection tiles (NOTES 27)")
    ap.add_argument("--fuse-gdn-uniform", action="store_true",
                    help="with --fuse-gdn and --hub-blocks: every GDN layer's launch one program (its binaries stay loaded), bitwise (NOTES 27)")
    ap.add_argument("--hub-blocks", action="store_true",
                    help="with --fuse/--fuse-gdn: the hubs run their blocks (b1/fused_ops/stage3_hubs), every variant a runtime branch")
    ap.add_argument("--fuse-gdn-pairs", action="store_true", help="with --fuse-gdn: two GDN layers that are each followed by a GDN layer as one launch of two steps")
    ap.add_argument("--fuse-gdn-hold", nargs="?", const="go", default="", choices=("go", "reads"),
                    help="with --fuse-gdn: the route's weights stream only from the hub's first GO on (go, the default), or once every head's reads are done (reads)")
    ap.add_argument("--qsa-compare", type=int, default=0, help="long context: this many more teacher-forced tokens after the prefill; with --qsa first on "
                    "today's QSA attention, rolled back, then on the launch, compared token by token")
    ap.add_argument("--allocated-context", type=int, default=0, help="the QSA cache capacity to build with (default: the harness's 32,768)")
    ap.add_argument("--capture-scores", action="store_true", help="long context: save every QSA layer's block scores and today's top-k at the timed step")
    ap.add_argument("--qsa-capture", default="", help="long context: comma list of QSA layers to capture a standalone test's inputs and outputs for")
    ap.add_argument("--qsa-capture-positions", type=int, default=3, help="the last this-many context tokens are captured")
    ap.add_argument("--corpus-item", default="", help="e.g. long-moby-dick-8192: build a long context from the reference corpus, then only time")
    ap.add_argument("--context", type=int, default=8192, help="tokens of the corpus item to teacher-force")
    ap.add_argument("--gates", action="store_true", help="the A3 greedy records instead of the captured prompt")
    ap.add_argument("--gate-prompts", default="", help="comma list of record names; default all twelve")
    ap.add_argument("--time-layers", default="", help="comma list: also time these layers alone, each as its own trace (run last: the state is spent)")
    ap.add_argument("--chain-log", type=int, default=0, metavar="N",
                    help="with --one-program and --time, a diagnostic build (PD_CHAIN_LOG): the route hub's BRISC adds up its residency "
                         "and the gaps between its launches; after the timed step the traced step is replayed N more times (2 to 400) "
                         "and each chip's sums are printed, us a step: inside the launches, in the gaps, by position in the step (chain_log.py)")
    ap.add_argument("--time-phases", default="", metavar="LAYERS",
                    help="with --time on --path hybrid: these layers alone as --time-layers times them, and every stamp word of each one's "
                         "last launch (both hubs', the QSA streamers'), chip by chip, in us from the launch's start under the name of "
                         "the phase it marks (timeline.py); 'auto': a GDN launch before a GDN layer, one before a QSA layer, a QSA launch")
    ap.add_argument("--oracle", default=osh.ORACLE)
    ap.add_argument("--out", required=True)
    # faster tries (state_snapshot.py, variants.py): every one off by default
    ap.add_argument("--save-state", default="", metavar="DIR",
                    help="write the decode state into DIR (a new directory): after the context is filled (a long context), or after "
                         "--save-at tokens of the captured prompt (default: all of them), before the next token runs")
    ap.add_argument("--save-at", type=int, default=-1, metavar="N", help="with --save-state on the captured prompt: save after N tokens")
    ap.add_argument("--load-state", default="", metavar="DIR",
                    help="start from the state in DIR in place of the fill: one warm-up step, the restore, then the tokens from the "
                         "snapshot's position on; refused when DIR's build, tokens or shapes are not this run's")
    ap.add_argument("--state-selfcheck", type=int, default=0, metavar="K",
                    help="the captured prompt: save the state K tokens before the end (into --save-state, default OUT/state), run "
                         "those K tokens, restore, run them again and compare every array of the two passes bit for bit (exit 4 if not)")
    ap.add_argument("--state-ignore", default="", metavar="WHAT",
                    help="with --load-state: a comma list of commit (load a snapshot of another commit) and bits (load one whose build "
                         "differs in an option that changes the state's bits)")
    ap.add_argument("--state-no-verify", action="store_true", help="with --load-state: do not read the restored state back and compare it")
    ap.add_argument("--reference", default="", metavar="NPZ",
                    help="the captured prompt: compare this run's arrays (ids, layers, hidden, final, logits) bit for bit with a reference "
                         "run's hybrid.npz, token by token from the first token this run decodes (exit 4 if they differ)")
    ap.add_argument("--time-batches", type=int, default=0, metavar="B",
                    help="the timed step's batches of --time launches (default 3; in a --variants session 1)")
    ap.add_argument("--variants", default="", metavar="FILE",
                    help="a variant session (variants.py): FILE's lines are 'name: extra flags' over this command's options; the model "
                         "is built once, and each variant is installed, restored (--load-state), checked (--reference), timed and taken "
                         "down in turn, one result line each")
    ap.add_argument("--resident", default="", metavar="DIR",
                    help="a resident test process (resident.py): the model stays loaded and serves the requests in DIR/req, each from "
                         "its own code tree; needs --load-state and --reference")
    ap.add_argument("--resident-idle", type=float, default=1200.0, metavar="S", help="with --resident: leave after S seconds without a request")
    ap.add_argument("--variant-only", default="", metavar="NAMES", help="with --variants: a comma list of the variants to run")
    ap.add_argument("--launch-timeout", type=float, default=0.0, metavar="S",
                    help="with --variants: a device step that has not returned S seconds after the host stopped compiling for it is a "
                         "hang: its variant and step are recorded and the process exits 3 (0: no watchdog)")
    return ap


def main(argv=None):
    from models.demos.blackhole.qwen38_flash_next.persistent.serving import install
    from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNLayerType

    a = parser().parse_args(argv)
    if a.resident:
        from models.demos.blackhole.qwen38_flash_next.persistent import resident

        sys.exit(resident.main(a, list(sys.argv[1:] if argv is None else argv)))
    if a.variants:
        from models.demos.blackhole.qwen38_flash_next.persistent import variants

        sys.exit(variants.main(a, list(sys.argv[1:] if argv is None else argv)))
    if a.chain_log and (a.path != "hybrid" or not a.time or not 2 <= a.chain_log <= 400):
        raise SystemExit("--chain-log N replays the timed step with the route hubs' launch log: --path hybrid, --time, and N from 2 to 400")
    if a.time_phases and (a.path != "hybrid" or not a.time):
        raise SystemExit("--time-phases reads the launches' stamps after the timed step: --path hybrid and --time")
    if a.corpus_item and (a.state_selfcheck or a.reference):
        raise SystemExit("--state-selfcheck and --reference are the captured prompt's (a long context compares qsa-compare.npz with cmp_npz.py)")
    if a.load_state and (a.save_state or a.state_selfcheck or a.qsa_capture or a.gates):
        raise SystemExit("--load-state runs alone: not with --save-state, --state-selfcheck, --qsa-capture or --gates")
    if a.save_state or a.load_state:  # what can be refused is refused before the model is built and a context is filled
        from models.demos.blackhole.qwen38_flash_next.persistent import state_snapshot

        if a.save_state and Path(a.save_state).exists():
            raise SystemExit(f"--save-state {a.save_state} exists: a snapshot is written into a new directory")
        if a.save_state and a.corpus_item and a.context % state_snapshot.TILE_ROWS:
            raise SystemExit(f"--save-state after a long context's fill (today's attention) needs --context a multiple of {state_snapshot.TILE_ROWS}")
        try:
            if a.load_state:
                state_snapshot.Snapshot(a.load_state)
        except state_snapshot.Refused as error:
            raise SystemExit(str(error)) from error
    bench.require_clone_ttnn()
    root = os.path.realpath(os.environ["QWEN38_CACHE_ROOT"])
    if "flash-next-persistent" not in root:
        raise SystemExit(f"QWEN38_CACHE_ROOT={root} is not the spike's own cache")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = np.load(a.oracle)["ids"].tolist()[: a.tokens]
    if a.corpus_item:  # a long context: the repo's reference corpus item, teacher-forced without saving anything
        corpus = Path(__file__).resolve().parents[1] / "tools/reference/corpus-q38-ref-v1.jsonl"
        item = next(r for r in map(json.loads, open(corpus)) if r["item_id"] == a.corpus_item)
        ids = [int(v) for v in item["token_ids"][: a.context]]
    mesh = osh.open_mesh()
    ok = True
    try:
        t0 = time.time()
        h, builder, model = build_model(mesh, out, "resident" if a.path == "today" else "streamed", a.allocated_context or None)
        print(f"today's model built at {time.time() - t0:.0f} s ({a.path}), allocated context {model.allocated_context}", flush=True)
        today_qsa, hooks = TodayQsa(), types.SimpleNamespace(collect=None)

        def probe():
            # one step of today's eager body with the hooks in place and the launches left out, on a state of its own
            probe_state = model.allocate_state()
            prepared = model.prepare_decode_inputs(int(ids[0]), probe_state)
            output = model.forward_decode(prepared.input_token_id, probe_state, return_logits=False, retain_hidden=False, retain_hyper_residual=False, _prepared_inputs=prepared)
            probe_state = output.state
            output.release_tensors()
            prepared.release()
            model.release_state(probe_state)

        def collect(q, p, state):
            if hooks.collect is not None:
                ttnn.synchronize_device(mesh)
                hooks.collect[(p, q)] = {"out": osh.download_sharded(step.out).reshape(-1).astype(np.float32), "blocks": step.selected()}

        # The persistent launches and every option of the wiring: serving/install.py, which the chat server's persistent
        # mode calls too.  The harness's state is allocated after it, as it always was.
        try:
            built = install.install(
                model, None, options=install.Options.from_args(a, launches=a.path == "hybrid"), mesh=mesh, harness=h, probe=probe,
                observe=a.observe, checker_rows=(a.context + a.qsa_compare if a.corpus_item else a.tokens) + 96, collect=collect,
                today_qsa=today_qsa, log=lambda message: print(message, flush=True), started=t0)
        except install.OptionError as error:
            raise SystemExit(str(error)) from error
        one, step, checker, fused_gdn, qsa_layers = built.one, built.step, built.checker, built.gdn_route, built.qsa_layers
        one_program = built.layer_route  # --one-program's LayerRoute
        lead_tail = built.lead_tail  # --lead-tail's LeadTail
        if a.gates:
            if checker is not None:
                checker.active = False  # its mirrors are one context's
            gates(model, a, out, a.path, t0)
            return
        state = model.allocate_state()
        ss = snap_ops = snap_now = None
        if a.save_state or a.load_state or a.state_selfcheck:
            from models.demos.blackhole.qwen38_flash_next.persistent import state_snapshot as ss

            snap_ops = ss.TtnnOps(mesh)
            snap_now = ss.made_with(options=built.options, allocated_context=int(model.allocated_context),
                                    context=a.context if a.corpus_item else len(ids), corpus_item=a.corpus_item, path=a.path)
        state_ignore = tuple(v for v in a.state_ignore.split(",") if v)
        if a.corpus_item:
            # Today's eager body keeps its per-token mask rows in a cache of eight shared by the twelve QSA layers and never
            # refreshes an entry on use.  Past 512 complete blocks the keep row's key stops changing, so it ages out between
            # being handed back and being used (TT_FATAL input_tensor_b.is_allocated at about 2,055 tokens).  Production does
            # not run this body.  In this process only: never evict.
            from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module

            qsa_module.SHARED_ROW_CACHE = 1 << 30
            capture = QsaCapture(model, [int(v) for v in a.qsa_capture.split(",") if v]) if a.qsa_capture else None
            if step is not None:
                step.enabled = False  # the prefill's QSA attention is today's (into today's cache and block keys); the launch takes over after it
            t1 = time.time()
            if a.load_state:
                # in place of the fill: its first token (the first GDN launch gives layer_route its shapes, after which a lead
                # launch is a lead launch: lead.LeadTail.ready), then the snapshot over that state
                try:
                    snapshot = ss.Snapshot(a.load_state)
                    if snapshot.position != len(ids):
                        raise ss.Refused(f"the snapshot is at position {snapshot.position}; this run's context is {len(ids)} tokens")
                    prepared = model.prepare_decode_inputs(int(ids[0]), state)
                    output = model.forward_decode(prepared.input_token_id, state, return_logits=False, retain_hidden=False, retain_hyper_residual=False,
                                                  _prepared_inputs=prepared)
                    state = output.state
                    output.release_tensors()
                    prepared.release()
                    state = ss.restore(snapshot, model=model, state=state, built=built, ops=snap_ops, now=snap_now, ids=ids, ignore=state_ignore,
                                       verify=not a.state_no_verify, log=lambda message: print(message, flush=True))
                except ss.Refused as error:
                    raise SystemExit(str(error)) from error
                print(f"context {len(ids)} tokens from the snapshot at {time.time() - t0:.0f} s (no fill)", flush=True)
            for t, token in enumerate([] if a.load_state else ids):
                if capture is not None and t == len(ids) - a.qsa_capture_positions:
                    capture.install()
                prepared = model.prepare_decode_inputs(int(token), state)
                output = model.forward_decode(prepared.input_token_id, state, return_logits=False, retain_hidden=False, retain_hyper_residual=False,
                                              _prepared_inputs=prepared)
                state = output.state
                output.release_tensors()
                prepared.release()
                if t + 1 in (16, 64, 256) or (t + 1) % 1024 == 0:
                    print(f"context {t + 1} tokens at {time.time() - t0:.0f} s ({(time.time() - t1) / (t + 1) * 1000:.1f} ms a token untraced)", flush=True)
            if capture is not None:
                capture.remove()
                try:
                    capture.save(state, out, len(ids))
                except Exception:  # the timing below does not depend on it
                    traceback.print_exc()
                    np.savez(out / "qsa-capture-partial.npz", **{f"L{r['layer']}_p{r['position']}_{k}": np.asarray(v) for r in capture.records
                                                                 for k, v in r.items() if k not in ("layer", "position")})
            if a.save_state:
                try:
                    ss.save(a.save_state, state=state, built=built, ops=snap_ops, made=snap_now, ids=ids, log=lambda message: print(message, flush=True))
                except Exception as error:  # noqa: BLE001 - the fill took an hour: the run goes on without the snapshot
                    print(f"== state NOT saved ({type(error).__name__}: {error}); the run goes on", flush=True)
                    traceback.print_exc()
            rec = {"path": a.path, "tokens": len(ids), "corpus_item": a.corpus_item, "tail": bool(a.tail), "proj": bool(a.proj), "outproj": bool(a.outproj), "fixed": a.fixed,
                   "allocated_context": int(model.allocated_context), "qsa": bool(a.qsa)}
            more = [int(v) for v in item["token_ids"][a.context : a.context + a.qsa_compare]]
            if more and step is None:
                lx, state = forced(model, more, state, False)
                np.savez(out / f"{a.path}-more.npz", ids=np.array(more), logits=lx.astype(np.float32))
                rec["more"] = {"tokens": len(more), "top1": lx.argmax(1).tolist()}
                print(f"== {a.path}: {len(more)} more teacher-forced tokens to position {state.position}, {time.time() - t0:.0f} s", flush=True)
            elif step is not None:
                if len(ids) % 4:
                    raise SystemExit("the launch takes over at a block boundary: --context must be a multiple of 4")
                if checker is not None:
                    for q, l in enumerate(qsa_layers):
                        checker.mirror(q, state.layers[l].attention, len(ids))
                    print(f"mirrors of {len(qsa_layers)} layers' caches and block keys read back at {time.time() - t0:.0f} s", flush=True)
                if more:
                    # both branches from the same prefilled state: today's QSA attention first (the route and the GDN halves are
                    # the launches in both), rolled back through today's snapshot, then the QSA launch
                    snapshot = model.snapshot_state(state)
                    today_qsa.active, real = True, ttnn.experimental.topk_large_indices
                    ttnn.experimental.topk_large_indices = today_qsa.topk(real)
                    try:
                        lx, sx = forced(model, more, state, True)
                    finally:
                        ttnn.experimental.topk_large_indices = real
                        today_qsa.active = False
                    state = model.restore_state(sx, snapshot)
                    print(f"{len(more)} tokens on today's QSA attention, rolled back, at {time.time() - t0:.0f} s", flush=True)
                step.enabled = True
                if more:
                    hooks.collect = mine = {}
                    ly, state = forced(model, more, state, False)
                    hooks.collect = None
                    kxy, same = kl(lx, ly), lx.argmax(1) == ly.argmax(1)
                    drms = np.sqrt(((ly - lx) ** 2).mean(1)) / np.sqrt((lx**2).mean(1))
                    n_q = len(qsa_layers)
                    out_rel = np.array([[float(np.sqrt(((mine[(p, q)]["out"] - today_qsa.records[(p, q)]["out"]) ** 2).mean())
                                                / max(np.sqrt((today_qsa.records[(p, q)]["out"] ** 2).mean()), 1e-30)) for q in range(n_q)]
                                        for p in range(len(ids), len(ids) + len(more))])
                    extra = np.array([[len(np.setdiff1d(mine[(p, q)]["blocks"], today_qsa.records[(p, q)]["blocks"])) for q in range(n_q)]
                                      for p in range(len(ids), len(ids) + len(more))])
                    sizes = np.array([[len(mine[(p, q)]["blocks"]) - len(today_qsa.records[(p, q)]["blocks"]) for q in range(n_q)]
                                      for p in range(len(ids), len(ids) + len(more))])
                    np.savez(out / "qsa-compare.npz", ids=np.array(more), logits_today=lx.astype(np.float32), logits_launch=ly.astype(np.float32), out_rel=out_rel,
                             blocks_not_in_todays=extra, kept_minus_todays=sizes,
                             **{f"out_today_p{p}_q{q}": v["out"] for (p, q), v in today_qsa.records.items()}, **{f"out_launch_p{p}_q{q}": v["out"] for (p, q), v in mine.items()},
                             **{f"blocks_today_p{p}_q{q}": v["blocks"] for (p, q), v in today_qsa.records.items()},
                             **{f"blocks_launch_p{p}_q{q}": v["blocks"] for (p, q), v in mine.items()})
                    rec["compare"] = {"tokens": len(more), "from_position": len(ids), "blocks_completed": len(more) // 4, "top1_equal": int(same.sum()),
                                      "top1_today": lx.argmax(1).tolist(), "top1_launch": ly.argmax(1).tolist(), "logits_rel_rms_median": float(np.median(drms)),
                                      "logits_rel_rms_max": float(drms.max()), "kl_today_to_launch_mean": float(kxy.mean()), "kl_max": float(kxy.max()),
                                      "attention_out_rel_rms_median": float(np.median(out_rel)), "attention_out_rel_rms_max": float(out_rel.max()),
                                      "attention_out_rel_rms_first_token": [float(v) for v in out_rel[0]],
                                      "tokens_with_a_different_selected_set": int((extra.sum(1) > 0).sum()), "launches_with_a_different_selected_set": int((extra > 0).sum()),
                                      "launches": int(extra.size), "blocks_not_in_todays_total": int(extra.sum()), "blocks_not_in_todays_max": int(extra.max()),
                                      "kept_count_differs": int((sizes != 0).sum())}
                    c = rec["compare"]
                    print(f"== qsa compare, {len(more)} tokens from position {len(ids)} ({c['blocks_completed']} blocks complete), today's QSA attention against the "
                          f"launch from the same state: top-1 equal on {c['top1_equal']} of {len(more)}; logits rms difference median {c['logits_rel_rms_median']:.2e}, max "
                          f"{c['logits_rel_rms_max']:.2e}; KL mean {c['kl_today_to_launch_mean']:.2e}, max {c['kl_max']:.2e}; QSA attention outputs rms difference median "
                          f"{c['attention_out_rel_rms_median']:.2e}, max {c['attention_out_rel_rms_max']:.2e} (first token, layer by layer: "
                          f"{', '.join(f'{v:.2e}' for v in c['attention_out_rel_rms_first_token'])}); selected set differs on {c['tokens_with_a_different_selected_set']} "
                          f"tokens ({c['launches_with_a_different_selected_set']} of {c['launches']} launches, {c['blocks_not_in_todays_total']} blocks in all, at most "
                          f"{c['blocks_not_in_todays_max']} a launch; kept counts differ on {c['kept_count_differs']}); {time.time() - t0:.0f} s", flush=True)
                if checker is not None:
                    rec["qsa_checks"] = checker.summary()
                    (out / "qsa-checks.json").write_text(json.dumps({"summary": rec["qsa_checks"], "records": checker.records}, indent=1))
                    cs = rec["qsa_checks"]
                    print(f"== qsa launches consistent: {cs['passed']} of {cs['launches']}; worst piece against float64 on the device's inputs: "
                          + ", ".join(f"{k} {v:.2e}" for k, v in cs["worst"].items()) + f"; {cs['launches_with_a_block_not_in_float64_selection']} launches with a block "
                          f"not in float64's selection; median launch {cs['median_us']:.1f} us", flush=True)
                    checker.active = False
            captured, real_topk, real_score, ops = [], ttnn.experimental.topk_large_indices, ttnn.experimental.indexer_score_dsa, {}
            if a.capture_scores:
                from models.demos.blackhole.qwen38_flash_next.persistent import hybrid

                n_qsa = sum(1 for layer in model.layers if layer.layer_type is Qwen38TTNNLayerType.QSA)

                def alone(name, op, args, kwargs, what):
                    """Today's op by itself as a trace on the first QSA layer's own tensors: one launch after another."""

                    made = []

                    def body():
                        made.append(op(*args, **kwargs))
                        return made[-1]

                    us, _ = hybrid.traced(mesh, body, 200, lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(-1).numpy())
                    for t in made:
                        ttnn.deallocate(t)
                    ops[name] = {"us_per_launch": us, **what}
                    print(f"== today's {name} alone, {what}: {np.median(us):.1f} us a launch ({', '.join(f'{v:.1f}' for v in us)})", flush=True)

                def score(*args, **kwargs):  # the first QSA layer of the step's first pass (the untraced one)
                    if "indexer_score_dsa" not in ops and not captured:
                        rows = int(args[1].shape[-2])
                        alone("indexer_score_dsa", real_score, args, kwargs, {"as_called": True, "kv_len": int(kwargs.get("kv_len", 0)), "block_key_rows": rows})
                        # production's position-generic body scores every allocated block at every position
                        whole = {**kwargs, "chunk_start_idx": rows - 32, "kv_len": rows}
                        alone("indexer_score_dsa_whole_cache", real_score, args, whole, {"as_called": False, "kv_len": rows, "block_key_rows": rows})
                    return real_score(*args, **kwargs)

                def topk(scores, *args, **kwargs):  # the step's first pass only; a pass-through after
                    if len(captured) >= n_qsa:
                        return real_topk(scores, *args, **kwargs)
                    host = ttnn.to_torch(ttnn.get_device_tensors(scores)[0]).float().reshape(-1).numpy().copy()
                    if not captured:
                        alone("topk_large_indices", real_topk, (scores, *args), kwargs, {"as_called": True, "scores": int(scores.shape[-1]),
                                                                                         "valid_length": int(kwargs.get("valid_length", 0))})
                        # production's form: every allocated score, the incomplete blocks masked, no valid length
                        masked = host.copy()
                        masked[(len(ids) + 1) // 4 :] = qsa_module.INDEXER_MASK_VALUE
                        dev = ttnn.from_torch(torch.from_numpy(masked).reshape(1, 1, 1, -1).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                              device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
                        alone("topk_large_indices_all_allocated", real_topk, (dev,), {"k": kwargs.get("k", 512)}, {"as_called": False, "scores": int(len(masked))})
                        ttnn.deallocate(dev)
                    ids_out = real_topk(scores, *args, **kwargs)
                    captured.append((host, ttnn.to_torch(ttnn.get_device_tensors(ids_out)[0]).reshape(-1).numpy().astype(np.int64)))
                    return ids_out

                ttnn.experimental.topk_large_indices, ttnn.experimental.indexer_score_dsa = topk, score
            try:
                runs, state, untraced, first = traced_step(mesh, model, state, int((more or ids)[-1]), a.time,
                                                           **chain_log(a, built, rec, lambda message: print(message, flush=True)))
            finally:
                ttnn.experimental.topk_large_indices, ttnn.experimental.indexer_score_dsa = real_topk, real_score
            rec["ops_alone"] = ops
            if captured:
                qsa_layers = [i for i, layer in enumerate(model.layers) if layer.layer_type is Qwen38TTNNLayerType.QSA]
                complete = (len(ids) + 1) // 4  # the eager body ranks this prefix (valid_length); the entries after it are not scores
                inside = [bool(set(t[: min(512, complete)].tolist()) <= set(range(complete))) for _, t in captured]
                np.savez(out / "scores.npz", position=len(ids), complete=complete, **{f"scores_{l}": s for l, (s, _) in zip(qsa_layers, captured)},
                         **{f"today_{l}": t for l, (_, t) in zip(qsa_layers, captured)})
                rec["scores"] = {"layers": qsa_layers, "allocated_blocks": int(len(captured[0][0])), "complete_blocks": complete,
                                 "todays_ids_inside_the_complete_blocks": inside,
                                 "negative_scores_in_the_prefix": [int((s[:complete] < 0).sum()) for s, _ in captured]}
                print(f"== captured block scores of {len(captured)} QSA layers: {len(captured[0][0])} allocated, {complete} complete; today's top-k ids inside the "
                      f"complete blocks on {sum(inside)} of {len(inside)} layers", flush=True)
            d = first - untraced
            rec.update(us_per_step=runs, launches=a.time, timed_at_position=len(ids) + len(more), top1_untraced=int(untraced.argmax()), top1_traced=int(first.argmax()),
                       traced_minus_untraced_rms=float(np.sqrt((d**2).mean()) / np.sqrt((untraced**2).mean())))
            print(f"== {a.path}: {np.median(runs) / 1000:.3f} ms a step ({', '.join(f'{r / 1000:.3f}' for r in runs)}) over {a.time} traced launches at a context of "
                  f"{len(ids) + len(more)} tokens; the trace's first launch against the untraced step: top-1 {rec['top1_traced']} and {rec['top1_untraced']}, "
                  f"logits rms difference {rec['traced_minus_untraced_rms']:.2e}", flush=True)
            x = np.load(a.oracle)["layer1"][-1]  # any residual: a layer's time does not depend on its values
            rec["layers_timed"] = layers_alone(mesh, h, model, state, built, a, int(ids[-1]), lambda index: x, lambda message: print(message, flush=True))
            (out / f"{a.path}.json").write_text(json.dumps(rec, indent=1))
            return
        logits, hidden, final, layers_out, top1 = [], [], [], [], []
        say = lambda message: print(message, flush=True)  # noqa: E731

        def token_row(t):
            # main's loop body (forced_row): the state moves on, the row joins the lists
            nonlocal state
            state, row = forced_row(model, h, state, int(ids[t]), a.observe, fused_gdn)
            logits.append(row["logits"])
            hidden.append(row["hidden"])
            final.append(row["final"])
            if a.observe:
                layers_out.append(row["layers"])
            top1.append(int(logits[-1].argmax()))
            if t in (0, 1, len(ids) - 1) or t % 10 == 0:
                print(f"token {t}: top-1 {top1[-1]}, {time.time() - t0:.0f} s" + (f", {one.launches} launches" if one else ""), flush=True)

        def stacked(start):
            return {"logits": np.stack(logits[start:]).astype(np.float32), "hidden": np.stack(hidden[start:]), "final": np.stack(final[start:]),
                    **({"layers": np.stack(layers_out[start:])} if a.observe else {})}

        def mirrors(upto):  # --qsa-check after a restore: the checker's copy of the caches, read back as the long context's
            if checker is not None:
                for q, l in enumerate(qsa_layers):
                    checker.mirror(q, state.layers[l].attention, upto)

        first, save_at, first_pass, mark = 0, -1, None, 0
        try:
            if a.save_state or a.state_selfcheck:
                save_at = len(ids) - a.state_selfcheck if a.state_selfcheck else (len(ids) if a.save_at < 0 else a.save_at)
                if not 0 < save_at <= len(ids) or (a.state_selfcheck and save_at == len(ids)):
                    raise ss.Refused(f"the state is saved after 1 to {len(ids)} tokens, not {save_at}")
            if a.load_state:
                snapshot = ss.Snapshot(a.load_state)
                first = snapshot.position
                if not 0 < first <= len(ids):
                    raise ss.Refused(f"the snapshot is at position {first}; this run has {len(ids)} tokens")
                # the run that made the snapshot ran its first token: the first GDN launch gives layer_route its shapes, after
                # which a lead launch is a lead launch (lead.LeadTail.ready).  The row is not kept; the restore resets the state.
                state, _ = forced_row(model, h, state, int(ids[0]), a.observe, fused_gdn)
                state = ss.restore(snapshot, model=model, state=state, built=built, ops=snap_ops, now=snap_now, ids=ids, ignore=state_ignore,
                                   verify=not a.state_no_verify, log=say)
                mirrors(first)
            for t in range(first, len(ids)):
                if t == save_at:
                    directory = a.save_state or str(out / "state")
                    ss.save(directory, state=state, built=built, ops=snap_ops, made=snap_now, ids=ids, log=say)
                    if a.state_selfcheck:  # the first pass of the last K tokens; the loop then runs them again from the restored state
                        mark = len(logits)
                        for u in range(t, len(ids)):
                            token_row(u)
                        first_pass = stacked(mark)
                        for kept in (logits, hidden, final, layers_out, top1):
                            del kept[mark:]
                        state = ss.restore(ss.Snapshot(directory), model=model, state=state, built=built, ops=snap_ops, now=snap_now, ids=ids,
                                           log=say)
                        mirrors(t)
                token_row(t)
            if save_at == len(ids):
                ss.save(a.save_state, state=state, built=built, ops=snap_ops, made=snap_now, ids=ids, log=say)
        except (ss.Refused if ss is not None else ()) as error:
            raise SystemExit(str(error)) from error
        arrays = {"ids": np.array(ids[first:]), **(stacked(0) if logits else {})}
        if logits:
            np.savez(out / f"{a.path}.npz", **arrays, **({"first_token": np.array(first)} if first else {}))
        rec = {"path": a.path, "tokens": len(ids), "top1": top1, "context_after_prompt": len(ids), "qsa": bool(a.qsa),
               **({"first_token": first, "loaded_state": a.load_state} if first else {})}
        if first_pass is not None:
            again = stacked(mark)
            result = ss.compare_arrays(first_pass, again, 0, names=tuple(first_pass))
            rec["state_selfcheck"] = {"saved_at": save_at, "tokens": a.state_selfcheck, "arrays": result}
            ok = ok and ss.all_equal(result)
            print(f"== state selfcheck: tokens {save_at} to {len(ids) - 1} run, the state restored from disk, and run again: "
                  f"{ss.compare_line(result)}", flush=True)
        if a.reference:
            from models.demos.blackhole.qwen38_flash_next.persistent import state_snapshot as ss_compare

            result = ss_compare.compare_arrays(np.load(a.reference), arrays, first)
            rec["reference"] = {"file": a.reference, "first_token": first, "arrays": result}
            ok = ok and ss_compare.all_equal(result)
            print(f"== reference compare, tokens {first} to {len(ids) - 1} of {a.reference}: {ss_compare.compare_line(result)}", flush=True)
        if checker is not None:
            rec["qsa_checks"] = cs = checker.summary()
            (out / "qsa-checks.json").write_text(json.dumps({"summary": cs, "records": checker.records}, indent=1))
            print(f"== qsa launches consistent: {cs['passed']} of {cs['launches']}; worst piece against float64 on the device's inputs: "
                  + ", ".join(f"{k} {v:.2e}" for k, v in cs["worst"].items()) + f"; {cs['launches_with_a_block_not_in_float64_selection']} launches with a block not in "
                  f"float64's selection; median launch {cs['median_us']:.1f} us", flush=True)
            ph = cs.get("phases_us_last_position") or {}
            if ph:
                print("== qsa hub phases (chip 0, median of " + str(ph["launches"]) + " launches at position " + str(ph["position"]) + ", us): "
                      + "; ".join(f"{k} {v:.1f}" for k, v in ph.items() if k not in ("position", "launches")), flush=True)
            checker.active = False
            if cs["passed"] != cs["launches"]:
                print("== not timed: a launch failed its check", flush=True)
                a.time = 0
        if a.time:
            if one is not None and a.skip_rout:
                one.skip_rout = True  # the timed step reads no layer's residual from DRAM but 0's and 47's
            runs, state, untraced, traced = traced_step(mesh, model, state, int(ids[-1]), a.time, a.time_batches or 3, **chain_log(a, built, rec, say))
            d = traced - untraced
            rec.update(us_per_step=runs, launches=a.time, timed_at_position=len(ids), top1_untraced=int(untraced.argmax()), top1_traced=int(traced.argmax()),
                       traced_minus_untraced_rms=float(np.sqrt((d**2).mean()) / np.sqrt((untraced**2).mean())))
            np.savez(out / f"{a.path}-timed-step.npz", untraced=untraced, traced=traced)
            print(f"== {a.path}: {np.median(runs) / 1000:.3f} ms a step ({', '.join(f'{r / 1000:.3f}' for r in runs)}) over {a.time} traced launches at position "
                  f"{len(ids)} (context {len(ids)} tokens); the trace's first launch against the untraced step: top-1 {rec['top1_traced']} and {rec['top1_untraced']}, "
                  f"logits rms difference {rec['traced_minus_untraced_rms']:.2e}", flush=True)
            # each distinct program a step launches is one entry: with --fuse-gdn-uniform the GDN kinds share one (NOTES 27)
            rec["program_cache_entries"] = int(mesh.num_program_cache_entries())
            print(f"== {a.path}: {rec['program_cache_entries']} programs in the program cache", flush=True)
            if one_program is not None:  # launches a distinct program (rank 0's shape): one from layer 2 on is the point
                rec["layer_route_programs"] = list(one_program.union.shapes.values())
                print(f"== {a.path}: layer_route built {len(rec['layer_route_programs'])} distinct programs over "
                      f"{one_program.union.launches} launches ({rec['layer_route_programs']} launches each)", flush=True)
            if lead_tail is not None:
                rec["lead_launches"], rec["lead_fallbacks"] = lead_tail.launches, lead_tail.fallbacks
                print(f"== {a.path}: {lead_tail.launches} lead launches; {lead_tail.fallbacks} reads were today's (before the first GDN launch)",
                      flush=True)
        if a.time and (a.time_layers or a.time_phases):
            # Last: a layer's trace leaves that layer's state at an unknown point of its own.  The input is the oracle's
            # residual entering the layer at the prompt's last token.
            rec["layers_timed"] = layers_alone(mesh, h, model, state, built, a, int(ids[-1]), oracle_residual(a.oracle, len(ids)), say)
        (out / f"{a.path}.json").write_text(json.dumps(rec, indent=1))
        print(f"== {a.path}: {len(ids) - first} tokens teacher-forced{f' from the snapshot at position {first}' if first else ''}, "
              f"saved {out / (a.path + '.npz')}", flush=True)
    finally:
        osh.close_mesh(mesh)
    sys.exit(0 if ok else 4)


if __name__ == "__main__":
    main()
