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


def kl(p_logits: np.ndarray, q_logits: np.ndarray) -> np.ndarray:
    """KL(p || q) per row of two [n, vocabulary] logit arrays."""

    lp = torch.log_softmax(torch.from_numpy(p_logits).double(), -1)
    lq = torch.log_softmax(torch.from_numpy(q_logits).double(), -1)
    return (lp.exp() * (lp - lq)).sum(-1).numpy()


def traced_step(mesh, model, state, token: int, n: int):
    """The step at the current position, untraced once (it compiles that position's programs: today's QSA is not the same
    programs at every position), rolled back through today's snapshot, then captured and launched n times back to back, three
    times.  -> (us a launch, the state after, the trace's logits).  A failure inside the capture exits 3 (closing the mesh
    then hangs)."""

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
        runs = []
        for _ in range(3):
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            for _ in range(n):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            runs.append((time.perf_counter() - t0) * 1e6 / n)
        ttnn.release_trace(mesh, trace)
        return runs, output.state, untraced, first
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)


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
        try:
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            result = layer.forward_decode(source, layer_state, **kw)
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
        last = max(i for i, v in enumerate(w[:30]) if span(v) and v >= 0)
        line = f"; hub chip 0: step {w[last]:.1f} us to word {last}"
        if span(w[31]) and span(w[30]) and w[31] < 0:
            line += f", handoffs {w[30] - w[31]:.1f} us after its start, then {-w[30]:.1f} us to the step's start"
        return line
    except Exception as e:
        r["hub"] = {"error": repr(e)}
        return f"; hub stamps: {e!r}"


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


def hub_kw(a) -> dict:
    """--hub-blocks: the fused ops' hubs as blocks with every variant a runtime branch (has: all flags but F_SIGNAL, on: none at build
    time; NOTES 27: bit-equal, 9.889 ms against 9.907); otherwise today's hub kernels."""

    if not a.hub_blocks:
        return {}
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as hop

    return {"hub_blocks": True, "has": hop.F_ALL & ~hop.F_SIGNAL, "on": 0}


def main(argv=None):
    from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNLayerType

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
    ap.add_argument("--oracle", default=osh.ORACLE)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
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
        one = step = checker = fused_gdn = None
        one_program = None  # --one-program's LayerRoute
        lead_tail = None  # --lead-tail's LeadTail
        today_qsa, hooks, qsa_layers = TodayQsa(), types.SimpleNamespace(collect=None), []
        if a.path == "hybrid":
            n_layers = len(model.layers)
            # --tail: a launch also runs the next layer's attention GR read, except layer 0's (layer 1's PLE changes the
            # residual in between) and the last layer's (the final mixer follows)
            tail = set(range(1, n_layers - 1)) if a.tail else set()
            # --proj: a launch before a GDN layer also runs that layer's fused projection (today's gather and projection go)
            proj = {l for l in tail if model.layers[l + 1].layer_type is not Qwen38TTNNLayerType.QSA} if a.proj else set()
            outs = {i for i, layer in enumerate(model.layers) if layer.layer_type is not Qwen38TTNNLayerType.QSA} if a.outproj else set()
            one = osh.OneShot(mesh, list(range(n_layers)), {"fixed": a.fixed, "f_depth": a.f_depth, "w_fidelity": a.expert_fidelity}, tail=tail,
                              proj=proj, out=outs, defer=True)
            if proj:
                one.make_projection_tensor(h, model.layers[min(proj) + 1].attention)
            if a.qsa:
                # --qsa: a QSA layer's attention is the launch of qstep.py: its hub is a second hub core that takes no L1 (it lies in
                # the route hub's range on its own core); the RoPE rows come from a table built as production's.
                from models.demos.blackhole.qwen38_flash_next.persistent import qstep
                from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPETable

                if not a.tail:
                    raise SystemExit("--qsa needs --tail (the layer input is the block tensor the launch before wrote)")
                qsa_layers = [i for i, layer in enumerate(model.layers) if layer.layer_type is Qwen38TTNNLayerType.QSA]
                table = Qwen38TTNNRoPETable.build(model.mesh_device, model.mesh_contract, model.config, model.allocated_context,
                                                  cache_dir=getattr(model, "rope_cache_dir", None))
                step = qstep.QsaStep(mesh, one.geo, one.hub, osh.HUB_BYTES, qsa_layers, a.fixed, table.cos_table, table.sin_table, load=False,
                                     sem_addrs=[int(ttnn.get_global_semaphore_address(s)) for s in one.sems])
                step.table = table
                if a.qsa_check:
                    checker = qstep.Checker(step, mesh, (a.context + a.qsa_compare if a.corpus_item else a.tokens) + 96)

                def after(q, p, state):
                    if checker is not None:
                        checker(q, p, state)
                    if hooks.collect is not None:
                        ttnn.synchronize_device(mesh)
                        hooks.collect[(p, q)] = {"out": osh.download_sharded(step.out).reshape(-1).astype(np.float32), "blocks": step.selected()}

            for index, layer in enumerate(model.layers):
                # layer 1's PLE and the final mixer free the residual they are given: those two get a copy of the fixed tensor
                one.install(layer, index, keep=frozenset({id(step.out)}) if step is not None and index in qsa_layers else frozenset(),
                            clone_out=index in (0, n_layers - 1))
                if step is not None and index in qsa_layers:
                    step.install(layer.attention, qsa_layers.index(index), lambda: one.block, check=after, today=today_qsa)
                if index - 1 in tail:
                    one.install_read(layer)
                if index - 1 in proj:
                    one.install_project(layer.attention)
                if index in outs:
                    one.install_out(layer.attention)
            if tail or outs:
                one.keep_tensors()
            # What stays today's in this path (embedding, PLE, the reads of layers 0 and 1, GDN, QSA, the final mixer) must
            # still fit beside this harness's L1, which is allocated in lockstep on every core: one step with the hooks in
            # place and the launch itself left out, on a state of its own, before the weights take ten minutes to load.
            launch, one.launch = one.launch, lambda *args, **kwargs: one.residual
            if step is not None:
                step.enabled = False  # the probe runs today's QSA attention: the launch's weights are not loaded yet
            probe = model.allocate_state()
            prepared = model.prepare_decode_inputs(int(ids[0]), probe)
            output = model.forward_decode(prepared.input_token_id, probe, return_logits=False, retain_hidden=False, retain_hyper_residual=False, _prepared_inputs=prepared)
            probe = output.state
            output.release_tensors()
            prepared.release()
            model.release_state(probe)
            one.launch = launch
            print(f"today's remaining programs fit beside the launch's L1 tensors, at {time.time() - t0:.0f} s", flush=True)
            if a.skip_rout:
                if not a.hub_blocks:
                    raise SystemExit("--skip-rout needs --hub-blocks (today's hub kernel writes the residual at any address)")
                one.skip_rout = not a.observe  # the observer reads every layer's residual from DRAM
            if a.helpers:
                # --helpers: the cores GdnRoute and the QSA step will take are named first (the same calls), so that no helper is
                # a head core or the second hub; the strips are built with the helpers' units, so before the load
                from models.demos.blackhole.qwen38_flash_next.persistent import gdn_route as gdn_route_module

                if not (a.one_program and a.fuse_gdn and a.proj and a.outproj):
                    raise SystemExit("--helpers needs --one-program, --fuse-gdn, --proj and --outproj")
                avoid = [step.hub2] if step is not None else []
                heads = ([c for grp in gdn_route_module.head_groups(one.geo, a.fuse_gdn_split, avoid) for c in grp] if a.fuse_gdn_split > 1
                         else gdn_route_module.head_cores(one.geo, avoid))
                taken = {(c.x, c.y) if hasattr(c, "x") else tuple(c) for c in [*avoid, *heads]}
                free = [tuple(c) for c in one.geo.idle if tuple(c) not in taken]
                if len(free) < a.helpers:
                    raise SystemExit(f"--helpers {a.helpers}: only {len(free)} cores are idle in every launch")
                one.set_helpers(free[: a.helpers])
                print(f"helpers: {a.helpers} of {len(free)} idle cores take a share of the two projections' output tiles", flush=True)
            one.load()
            print(f"program B on {len(model.layers)} layers at {time.time() - t0:.0f} s", flush=True)
            if step is not None:
                step.load()
                step.enabled = True
                print(f"the QSA launch on {len(qsa_layers)} layers at {time.time() - t0:.0f} s: second hub {step.hub2} beside {one.geo.ctrl}, "
                      f"{len(step.geo.rects)} multicast rectangles", flush=True)
                if a.fuse:
                    from models.demos.blackhole.qwen38_flash_next.persistent.attention_route import AttentionRoute
                    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.attention_route import op as fused_op

                    fused = AttentionRoute(one, step, hold=a.fuse_hold, hubs=hub_kw(a))
                    fused.install()
                    print(f"attention_route: a QSA layer's attention and route as one launch; a ring of {fused.ids.ring} tiles shared, the attention hub "
                          f"on fabric link {fused_op.LINKS['attention']}, handoff semaphore {fused.ids.handoff}"
                          f"{'; the route streams from the output projection on' if a.fuse_hold else ''}", flush=True)
            if a.fuse_gdn:
                from models.demos.blackhole.qwen38_flash_next.persistent.gdn_route import GdnRoute

                if not outs:
                    raise SystemExit("--fuse-gdn needs --outproj (the route launch reads the gated tensor the GDN step writes)")
                if a.fuse_gdn_uniform and not a.hub_blocks:
                    raise SystemExit("--fuse-gdn-uniform needs --hub-blocks (one route hub binary for every kind)")
                fused_gdn = GdnRoute(one, {l: model.layers[l].attention for l in sorted(outs)}, avoid=[step.hub2] if step is not None else [],
                                     hold=a.fuse_gdn_hold, pairs=a.fuse_gdn_pairs, split=a.fuse_gdn_split,
                                     row_sfpu=a.fuse_gdn_row_sfpu, hubs=hub_kw(a), packed=a.fuse_gdn_packed, row_ops=a.fuse_gdn_row_ops,
                                     packed_taps=a.fuse_gdn_packed_taps, gates_first=a.fuse_gdn_gates_first, out_hub=a.fuse_gdn_out_hub,
                                     fast_reads=a.fuse_gdn_fast_reads, norms_paired=a.fuse_gdn_norms_paired,
                                     norms_rne="half" if a.fuse_gdn_norms_half else "trunc" if a.fuse_gdn_norms_trunc else a.fuse_gdn_norms_rne, rec_merged=a.fuse_gdn_rec_merged, uniform=a.fuse_gdn_uniform)
                fused_gdn.install()
                if one.helpers and {(c.x, c.y) if hasattr(c, "x") else tuple(c) for c in fused_gdn.cores} & set(one.helpers):
                    raise SystemExit("--helpers: a helper core is a head core (the heads were placed differently from the forecast)")
                if a.one_program:
                    from models.demos.blackhole.qwen38_flash_next.persistent.layer_route import LayerRoute

                    if not (a.fuse and a.hub_blocks and step is not None):
                        raise SystemExit("--one-program needs --qsa, --fuse and --hub-blocks")
                    one_program = LayerRoute(one, step, fused_gdn, fused, split_links=a.split_links).install()
                    if a.split_links:
                        print("layer_route: the hubs' backward exchanges on the other hub's fabric link (a router carries one direction)", flush=True)
                    if a.lead_tail:
                        from models.demos.blackhole.qwen38_flash_next.persistent import lead as lead_module

                        if not proj:
                            raise SystemExit("--lead-tail needs --proj (a lead launch writes the GDN projection)")
                        leads = lead_module.lead_layers(n_layers, tail, outs)
                        lead_tail = lead_module.LeadTail(one, one_program.union, {l: model.layers[l] for l in leads}).load().install()
                        print(f"lead: layers {leads} take their attention GR read and GDN projection from a launch of their own (the "
                              f"route's tail alone, on layer_route's program)", flush=True)
                    print(f"layer_route: every layer's launch one program; the QSA side from {len(step.layers)} QSA layers' parts", flush=True)
                print(f"gdn_route: a GDN layer's step and route as one launch on {len(outs)} layers; head cores {fused_gdn.cores[0]} to "
                      f"{fused_gdn.cores[-1]}, handoff semaphore {fused_gdn.ids.handoff} counted to {len(fused_gdn.cores)}"
                      f"{'; the route streams only from the first GO of the hub on' if a.fuse_gdn_hold == 'go' else ''}"
                      f"{'; the route streams once every head is done reading' if a.fuse_gdn_hold == 'reads' else ''}"
                      f"{f'; each value head on {a.fuse_gdn_split} cores' if a.fuse_gdn_split > 1 else ''}"
                      f"{f'; the SiLU on row 0, {a.fuse_gdn_row_sfpu} SFPU iterations a face' if a.fuse_gdn_row_sfpu else ''}"
                      f"{'; the conv packed into one tile' if a.fuse_gdn_packed else ''}"
                      f"{'; the other SFPU steps on row 0' if a.fuse_gdn_row_ops else ''}"
                      f"{'; the taps packed at load' if a.fuse_gdn_packed_taps else ''}"
                      f"{'; the gates before the conv' if a.fuse_gdn_gates_first else ''}"
                      f"{'; the gated rows straight to the hub' if a.fuse_gdn_out_hub else ''}"
                      f"{'; the conv reads issued statefully' if a.fuse_gdn_fast_reads else ''}"
                      f"{'; the l2 norms paired' if a.fuse_gdn_norms_paired else ''}"
                      f"{'; their roundings in DST' if a.fuse_gdn_norms_rne or a.fuse_gdn_norms_trunc or a.fuse_gdn_norms_half else ''}{' (ties away)' if a.fuse_gdn_norms_half else ' (toward zero)' if a.fuse_gdn_norms_trunc else ''}"
                      f"{'; the recurrence merged' if a.fuse_gdn_rec_merged else ''}"
                      f"{'; every GDN launch one program' if a.fuse_gdn_uniform else ''}"
                      f"{f'; layers {sorted(fused_gdn.first)} each run with the next in one launch of two steps' if fused_gdn.first else ''}", flush=True)
        if a.fuse_gdn_early:
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as fused_gdn_step_module

            fused_gdn_step_module.HEAD_EARLY = tuple(n for n in a.fuse_gdn_early.split(",") if n)  # read when a head program is built
            print(f"== hybrid: the GDN head's early start: {', '.join(fused_gdn_step_module.HEAD_EARLY)}", flush=True)
        if a.ple_gate_rows:
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple as fused_ple_module

            fused_ple_module.GATE_ROW_SFPU = 2  # read when the gate's program is built, at the first step
            print("ple: the gate's products and sums on the four branch rows alone (2 SFPU iterations a face)", flush=True)
        if a.ple_full_row:
            from models.demos.blackhole.qwen38_flash_next.persistent import ple_row

            ple_row.FullRow(model).install()
            print("ple_row: the PLE row uploaded whole (replicated BF16 tile); the step's tilize and gather of it go", flush=True)
        if a.ple_proj:
            if not a.ple_full_row or getattr(one, "act_t", None) is None:
                raise SystemExit("--ple-proj needs --ple-full-row and a route launch's activation region (--outproj)")
            from models.demos.blackhole.qwen38_flash_next.persistent import ple_proj

            ple_proj.PleProj(model, one.act_t).install()
            print("ple_proj: the PLE's key and value projections as one launch (40 streamers and a hub a chip, DRAM width-sharded "
                  "copies of both weights)", flush=True)
        if a.lm_head != "today":
            from models.demos.blackhole.qwen38_flash_next.persistent import lm_head as lm_head_op

            # OneShot's activation region, when there is one: the op's own does not fit beside the route's buffers
            lm_head_op.LmHead(model, mode=a.lm_head, blocks=a.lm_head_blocks, act_t=getattr(one, "act_t", None)).install()
            print(f"lm_head: the LM head as one launch, mode {a.lm_head}, K blocks {a.lm_head_blocks} (40 streamers and a hub a chip; "
                  f"decode rows only)", flush=True)
        if a.gates:
            if checker is not None:
                checker.active = False  # its mirrors are one context's
            gates(model, a, out, a.path, t0)
            return
        state = model.allocate_state()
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
            for t, token in enumerate(ids):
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
                runs, state, untraced, first = traced_step(mesh, model, state, int((more or ids)[-1]), a.time)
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
            rec["layers_timed"] = []
            if fused_gdn is not None:
                fused_gdn.pairing = False  # a layer timed alone runs alone
            for index in (int(v) for v in a.time_layers.split(",") if v):
                if one is not None:
                    one.install(model.layers[index], index)
                r = traced_layer(mesh, h, model, state, index, x, 200, one, extra_keep={id(step.out)} if step is not None else (), token=int(ids[-1]))
                hub = hub_line(one, r)
                rec["layers_timed"].append(r)
                print(f"== {a.path}: layer {index} ({r['type']}) alone: {np.median(r['us_per_launch']):.1f} us a launch at position {state.position}{hub}", flush=True)
            (out / f"{a.path}.json").write_text(json.dumps(rec, indent=1))
            return
        logits, hidden, final, layers_out, top1 = [], [], [], [], []
        seen = []

        def observer(index, residual, layer_state, aux):
            if fused_gdn is not None and fused_gdn.observe_late(index):  # its launch runs with the next layer's
                seen.append(None)
                return
            if seen and seen[-1] is None:  # the pair's first layer: its residual, from the pair's launch
                seen[-1] = h.download_sharded(fused_gdn.early).reshape(-1).numpy().astype(np.float32)
            seen.append(h.download_sharded(residual).reshape(-1).numpy().astype(np.float32))

        for t, token in enumerate(ids):
            seen.clear()
            # The prepared form, as forward_decode_prepared calls it, plus the layer observer.  The eager form cannot run in
            # this clone: with the fused PLE bound, ``ple_layer_fused`` hands a step without a prepared row back to
            # ``_apply_ple``, which calls it again (RecursionError at layer 1).
            prepared = model.prepare_decode_inputs(int(token), state)
            output = model.forward_decode(prepared.input_token_id, state, return_logits=True, retain_hidden=True, retain_hyper_residual=True,
                                          layer_observer=observer if a.observe else None, _prepared_inputs=prepared)
            state = output.state
            prepared.release()
            full = model.model_io.lm_head.gather_full_logits(output.logits)
            logits.append(ttnn.to_torch(ttnn.get_device_tensors(full)[0]).float().reshape(-1).numpy())
            ttnn.deallocate(full)
            hidden.append(h.download_sharded(output.hidden_sharded).reshape(-1).numpy())
            final.append(h.download_sharded(output.hyper_residual_sharded).reshape(-1).numpy())
            if a.observe:
                layers_out.append(np.stack(seen))
            top1.append(int(logits[-1].argmax()))
            output.release_tensors()
            if t in (0, 1, len(ids) - 1) or t % 10 == 0:
                print(f"token {t}: top-1 {top1[-1]}, {time.time() - t0:.0f} s" + (f", {one.launches} launches" if one else ""), flush=True)
        np.savez(out / f"{a.path}.npz", ids=np.array(ids), logits=np.stack(logits).astype(np.float32), hidden=np.stack(hidden), final=np.stack(final),
                 **({"layers": np.stack(layers_out)} if a.observe else {}))
        rec = {"path": a.path, "tokens": len(ids), "top1": top1, "context_after_prompt": len(ids), "qsa": bool(a.qsa)}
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
            runs, state, untraced, first = traced_step(mesh, model, state, int(ids[-1]), a.time)
            d = first - untraced
            rec.update(us_per_step=runs, launches=a.time, timed_at_position=len(ids), top1_untraced=int(untraced.argmax()), top1_traced=int(first.argmax()),
                       traced_minus_untraced_rms=float(np.sqrt((d**2).mean()) / np.sqrt((untraced**2).mean())))
            np.savez(out / f"{a.path}-timed-step.npz", untraced=untraced, traced=first)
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
        if a.time and a.time_layers:
            # Last: a layer's trace leaves that layer's state at an unknown point of its own.  The input is the oracle's
            # residual entering the layer at the prompt's last token.
            oracle = np.load(a.oracle)
            rec["layers_timed"] = []
            if fused_gdn is not None:
                fused_gdn.pairing = False  # a layer timed alone runs alone
            for index in (int(v) for v in a.time_layers.split(",")):
                x = oracle[f"layer{index - 1}"][len(ids) - 1]
                if one is not None:
                    one.install(model.layers[index], index)  # as between two layers: no copy of the residual
                r = traced_layer(mesh, h, model, state, index, x, 200, one, extra_keep={id(step.out)} if step is not None else (), token=int(ids[-1]))
                hub = hub_line(one, r)
                rec["layers_timed"].append(r)
                print(f"== {a.path}: layer {index} ({r['type']}) alone: {np.median(r['us_per_launch']):.1f} us a launch at position {state.position}{hub}", flush=True)
        (out / f"{a.path}.json").write_text(json.dumps(rec, indent=1))
        print(f"== {a.path}: {len(ids)} tokens teacher-forced, saved {out / (a.path + '.npz')}", flush=True)
    finally:
        osh.close_mesh(mesh)
    sys.exit(0 if ok else 4)


if __name__ == "__main__":
    main()
