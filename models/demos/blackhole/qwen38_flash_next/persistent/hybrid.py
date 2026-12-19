# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M2: a few real layers with real attention.  Today's layers (tests/tp_harness.py builds them from the checkpoint) run the
captured prompt token by token, so the GDN state and the QSA cache are real; then the same layers run it again with program B
(oneshot.py) in place of ``_route_through_gr_and_moe``.  Layer by layer, each layer's 51 outputs are the next layer's inputs.

Compared: today's chain and the hybrid chain against the CPU oracle's chain (oracle_full.py), the hybrid chain against today's,
and the hybrid layer against today's layer on the SAME inputs.  Every hybrid launch is checked: the residual tensor equals the
hubs' copy, each chip's checksum word matches, the chips agree on the experts.

``--time N``: the scope of the side-by-side benchmark (attention GR read, then the route with a captured attention output), as a
trace launched N times, today's and the hybrid in the same process; and whole layers with their attention where they trace."""

from __future__ import annotations

import contextlib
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
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh


def rope_kw(h, layer, position: int):
    from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNLayerType

    if layer.layer_type is not Qwen38TTNNLayerType.QSA:
        return None, {}
    rope = h.rope.for_position(position)
    return rope, dict(cos=rope.cos, sin=rope.sin, block_start_cos=rope.block_start_cos, block_start_sin=rope.block_start_sin)


@contextlib.contextmanager
def resident_experts(layer, index: int):
    """Today's experts for this layer stay on the mesh for the block (the harness streams them per call otherwise)."""

    real = layer.expert_streamer
    with real.layer(index, namespace=layer.namespace.value) as packed:

        @contextlib.contextmanager
        def resident(*_, **__):
            yield packed

        layer.expert_streamer = types.SimpleNamespace(layer=resident)
        try:
            yield packed
        finally:
            layer.expert_streamer = real


def run_layer(h, layer, index: int, inputs: np.ndarray, tokens: int, one=None) -> dict:
    """One layer over the tokens in order, with a fresh attention state.  -> outputs [tokens, 10240], expert ids where known,
    and for the hybrid the per-launch checks."""

    state = layer.allocate_state()
    outs, ids, checks = [], [], []
    try:
        for t in range(tokens):
            residual = h.upload_sharded(torch.from_numpy(inputs[t].copy()).to(torch.bfloat16).reshape(1, 4, 1, 2560))
            rope, kw = rope_kw(h, layer, t)
            result = layer.forward_decode(residual, state, return_routing=one is None, **kw)
            state = result.state
            got = h.download_sharded(result.residual_sharded).reshape(-1).numpy()
            if one is None:
                ids.append(h.download_replicated(result.aux.routing.indices).to(torch.int64).flatten().tolist())
                for tensor in (result.residual_sharded, result.aux.routing.scores, result.aux.routing.indices):
                    ttnn.deallocate(tensor)
            else:
                if os.environ.get("PD_DUMP") and t == 0:
                    osh.dump_hubs(one, os.environ["PD_DUMP"])
                view = one.hub_view()
                sums = [osh.checksum(got.reshape(4, 2560)[:, 640 * k : 640 * (k + 1)]) for k in range(fl.RING)]
                checks.append({"tensor_equals_hub": bool(np.array_equal(got, view["residual"])), "checksums_match": sums == view["sums"],
                               "chips_agree": all(v == view["ids"][0] for v in view["ids"]), "step_us": max(view["step_us"]), "segments": view["segments"]})
                ids.append(view["ids"][0])
            if rope is not None:
                rope.deallocate()
            outs.append(got)
    finally:
        layer.release_state(state)
    return {"out": np.stack(outs), "ids": ids, "checks": checks}


def run_chain(h, built: dict, layers: list[int], first: np.ndarray, tokens: int, one) -> dict:
    """The hybrid with tail reads: token by token through the layers (a launch's tail read belongs to the same token's next
    layer), every layer with its own attention state.  -> per layer: outputs [tokens, 10240], expert ids, per-launch checks."""

    states = {i: built[i].allocate_state() for i in layers}
    res = {i: {"out": [], "ids": [], "checks": []} for i in layers}
    try:
        for t in range(tokens):
            residual = h.upload_sharded(torch.from_numpy(first[t].copy()).to(torch.bfloat16).reshape(1, 4, 1, 2560))
            for i in layers:
                rope, kw = rope_kw(h, built[i], t)
                result = built[i].forward_decode(residual, states[i], return_routing=False, **kw)
                states[i] = result.state
                residual = result.residual_sharded
                got = h.download_sharded(residual).reshape(-1).numpy()
                view = one.hub_view()
                sums = [osh.checksum(got.reshape(4, 2560)[:, 640 * k : 640 * (k + 1)]) for k in range(fl.RING)]
                res[i]["checks"].append({"tensor_equals_hub": bool(np.array_equal(got, view["residual"])), "checksums_match": sums == view["sums"],
                                         "chips_agree": all(v == view["ids"][0] for v in view["ids"]), "step_us": max(view["step_us"]), "segments": view["segments"]})
                res[i]["ids"].append(view["ids"][0])
                res[i]["out"].append(got)
                if rope is not None:
                    rope.deallocate()
    finally:
        for i in layers:
            built[i].release_state(states[i])
    for i in layers:
        res[i]["out"] = np.stack(res[i]["out"])
    return res


def attention_stand_in(mesh, h, layer, index: int, cap, row: int, one):
    """The attention output a timing body hands the route: a captured one.  For a launch that runs the GDN output projection
    itself it is a gated tensor in today's layout (zeros: the time does not depend on the values)."""

    if one is not None and index in one.out_layers:
        return ttnn.from_torch(torch.zeros((1, 1, 1, 1536), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=layer.attention.out_proj_act_memory_config, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    return h.upload_sharded(torch.from_numpy(cap["attn_out"][row].copy()).to(torch.bfloat16).reshape(1, 1, 1, 2560))


def time_tail(mesh, h, layer, index: int, cap, row: int, n: int, one) -> dict:
    """One launch with its tail read, as a trace: the attention pair's write with a captured attention output, the MLP pair, the
    MoE, and the next layer's attention GR read.  The same work as the benchmark's two-pair scope, cut at the attention.  The
    residual and the injection are the ones the launch before left, so traced and untraced outputs are not comparable."""

    residual = h.upload_sharded(torch.from_numpy(cap["attn_residual"][row].copy()).to(torch.bfloat16).reshape(1, 4, 1, 2560))
    stand_in = attention_stand_in(mesh, h, layer, index, cap, row, one)
    keep = {id(stand_in)}
    original = one.install(layer, index, keep=keep)
    try:
        block, state = layer.attention_gr.read(residual)  # today's read once: the captured row and its injection go in
        ttnn.deallocate(block)
        layer._route_through_gr_and_moe(stand_in, state, observe=lambda phase: None, return_routing=False, observe_moe=False)
        stub = types.SimpleNamespace(residual=one.residual, injection=None)
        body = lambda: layer._route_through_gr_and_moe(stand_in, stub, observe=lambda phase: None, return_routing=False, observe_moe=False)[0]
        runs, _ = traced(mesh, body, n, lambda t: h.download_sharded(t).reshape(-1).numpy())
    finally:
        layer._route_through_gr_and_moe = original
    ttnn.deallocate(stand_in)
    return {"layer": index, "row": row, "path": "hybrid-tail", "us_per_launch": runs, "output_equals_untraced": None}


def stats(a: np.ndarray, b: np.ndarray) -> dict:
    """Per token: rms of the difference over rms of b; and pcc."""

    rms = np.sqrt(((a - b) ** 2).mean(axis=1)) / np.sqrt((b**2).mean(axis=1))
    pcc = [float(np.corrcoef(x, y)[0, 1]) for x, y in zip(a, b)]
    return {"rms_median": float(np.median(rms)), "rms_max": float(rms.max()), "pcc_min": float(min(pcc)), "worst_token": int(rms.argmax())}


def traced(mesh, body, n: int, download):
    """``body`` untraced once, then captured, then launched n times back to back, three times over.  -> (us a launch, whether
    the trace's last output equals the untraced one).  A failure inside a capture exits 3 (closing the mesh then hangs)."""

    out = body()
    untraced = download(out)
    try:
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        out = body()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        runs = []
        for _ in range(3):
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            for _ in range(n):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            runs.append((time.perf_counter() - t0) * 1e6 / n)
        same = bool(np.array_equal(download(out), untraced))
        ttnn.release_trace(mesh, trace)
        return runs, same
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)


def time_route(mesh, h, layer, index: int, cap, row: int, n: int, one, kept: bool = False) -> dict:
    """The benchmark's two-pair scope on one captured row: today's attention GR read, then the route with the captured attention
    output.  ``one``: the hybrid (program B); None: today's ``_route_through_gr_and_moe`` with its experts resident.
    ``kept`` (hybrid): the read takes the residual tensor the launch before wrote, so the hub uses its own copy, as between two
    layers of a model; the residual then changes from launch to launch, so traced and untraced outputs are not comparable."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import layer as layer_module
    from models.demos.blackhole.qwen38_flash_next.ttnn.moe import Qwen38TTNNMoESyncPolicy

    residual = h.upload_sharded(torch.from_numpy(cap["attn_residual"][row].copy()).to(torch.bfloat16).reshape(1, 4, 1, 2560))
    stand_in = attention_stand_in(mesh, h, layer, index, cap, row, one)
    keep = {id(residual), id(stand_in)}
    if one is not None:
        keep.add(id(one.residual))
    free = layer_module._deallocate_unique
    layer_module._deallocate_unique = lambda *ts: free(*(t for t in ts if id(t) not in keep))

    def body(source=None):
        block, state = layer.attention_gr.read(residual if source is None else source)
        ttnn.deallocate(block)
        new, _ = layer._route_through_gr_and_moe(stand_in, state, observe=lambda phase: None, return_routing=False, observe_moe=False)
        return new

    download = lambda t: h.download_sharded(t).reshape(-1).numpy()
    try:
        if one is not None:
            original = one.install(layer, index, keep=keep)
            try:
                if kept:
                    body()  # the captured row is in the residual tensor and in the hubs
                    runs, same = traced(mesh, lambda: body(one.residual), n, download)
                else:
                    runs, same = traced(mesh, body, n, download)
            finally:
                layer._route_through_gr_and_moe = original
        else:
            with resident_experts(layer, index):
                policy, layer.mlp.synchronization_policy = layer.mlp.synchronization_policy, Qwen38TTNNMoESyncPolicy.RESIDENT_ASYNC
                try:
                    runs, same = traced(mesh, body, n, download)
                finally:
                    layer.mlp.synchronization_policy = policy
    finally:
        layer_module._deallocate_unique = free
    ttnn.deallocate(residual)
    ttnn.deallocate(stand_in)
    path = "today" if one is None else "hybrid-kept" if kept else "hybrid"
    return {"layer": index, "row": row, "path": path, "us_per_launch": runs, "output_equals_untraced": same}


def m2(mesh, a, out: Path) -> bool:
    from models.demos.blackhole.qwen38_flash_next.tests.tp_harness import Qwen38TPHarness

    root = os.path.realpath(os.environ["QWEN38_CACHE_ROOT"])
    if "flash-next-persistent" not in root:
        raise SystemExit(f"QWEN38_CACHE_ROOT={root} is not the spike's own cache")
    layers = [int(v) for v in a.layers.split(",")]
    oracle = np.load(a.oracle)
    tokens = min(a.tokens, len(oracle["ids"]))
    h = Qwen38TPHarness(mesh, out)
    built = {}
    for index in layers:
        _builder, built[index] = h.build_layer(index)
        print(f"today's layer {index}: {built[index].layer_type.value}", flush=True)
    first = oracle[f"layer{layers[0] - 1}"] if layers[0] > 0 else oracle["embedded"]
    ok = True

    # ---- today's path, layer by layer (one layer's experts resident at a time)
    today, x = {}, first
    t0 = time.time()
    for index in () if a.time_only else layers:
        with resident_experts(built[index], index):
            today[index] = run_layer(h, built[index], index, x, tokens)
        x = today[index]["out"]
        print(f"today, layer {index}: {tokens} tokens at {time.time() - t0:.0f} s", flush=True)

    timing = []
    if a.time:
        caps = {i: np.load(f"{a.captures}/layer{i}.npz") for i in layers}
        for index in layers:
            for row in (int(v) for v in a.rows.split(",")):
                timing.append(time_route(mesh, h, built[index], index, caps[index], row, a.time, None))

    # ---- the hybrid: the same layers with program B
    tail = layers[:-1] if a.tail else []  # every launch but the chain's last also runs the next layer's attention GR read
    from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNLayerType

    is_gdn = lambda i: built[i].layer_type is not Qwen38TTNNLayerType.QSA
    proj = [l for l in tail if a.proj and is_gdn(layers[layers.index(l) + 1])]  # ... and the next GDN layer's fused projection
    outs = [l for l in layers if a.outproj and is_gdn(l)]  # a GDN layer's launch starts with its own output projection
    one = osh.OneShot(mesh, layers, {"merge": not a.no_merge, "fixed": a.fixed, "fidelity": a.fidelity, "f_depth": a.f_depth}, tail=tail, proj=proj, out=outs)
    if proj:
        one.make_projection_tensor(h, built[layers[layers.index(proj[0]) + 1]].attention)
    one.check = True
    chain, same, x = {}, {}, first
    if a.tail and not a.time_only:
        originals = {i: one.install(built[i], i) for i in layers}
        reads = {i: one.install_read(built[i]) for i in layers[1:]}
        projects = {layers[layers.index(l) + 1]: one.install_project(built[layers[layers.index(l) + 1]].attention) for l in proj}
        out_hooks = {l: one.install_out(built[l].attention) for l in outs}
        one.read_checks = []
        undo = one.keep_tensors()
        try:
            chain = run_chain(h, built, layers, first, tokens, one)
        finally:
            undo()
            for i in layers:
                built[i]._route_through_gr_and_moe = originals[i]
            for i in layers[1:]:
                built[i].attention_gr.read = reads[i]
            for i, (gather, project) in projects.items():
                built[i].attention._all_gather_hidden, built[i].attention._project = gather, project
            for i, original in out_hooks.items():
                built[i].attention._out_project = original
        same = chain  # no per-layer run on today's inputs in this form: a tail read ties a layer to the one before it
        blocks = [c["block"]["rms_rel"] for c in one.read_checks if "block" in c]
        injections = [c for c in one.read_checks if "block" in c]
        print(f"== tail reads against today's read of the same residual, {len(blocks)} reads: block rms median {np.median(blocks):.2e} max {max(blocks):.2e}; "
              f"injection max difference {max(c['injection_max_abs'] for c in injections):.2e} (largest injection {max(c['injection_max'] for c in injections):.2e})", flush=True)
        out_checks = [c["out"]["rms_rel"] for c in one.read_checks if "out" in c]
        if out_checks:
            print(f"== GDN output projections run by the launch (its four partial slabs summed, kept by the checked build) against today's of the same gated "
                  f"tensor, {len(out_checks)}: rms median {np.median(out_checks):.2e} max {max(out_checks):.2e}", flush=True)
        projections = [c["projection"]["rms_rel"] for c in one.read_checks if "projection" in c]
        if projections:
            print(f"== GDN projections written by the launch against today's projection of the same input, {len(projections)}: rms median "
                  f"{np.median(projections):.2e} max {max(projections):.2e}", flush=True)
        one.read_checks = None
        print(f"hybrid with tail reads: {tokens} tokens through {len(layers)} layers at {time.time() - t0:.0f} s; {one.launches} launches", flush=True)
    for index in () if (a.time_only or a.tail) else layers:
        original = one.install(built[index], index)
        try:
            chain[index] = run_layer(h, built[index], index, x, tokens, one)
            same[index] = run_layer(h, built[index], index, first if index == layers[0] else today[layers[layers.index(index) - 1]]["out"], tokens, one)
        finally:
            built[index]._route_through_gr_and_moe = original
        x = chain[index]["out"]
        print(f"hybrid, layer {index}: {tokens} tokens twice at {time.time() - t0:.0f} s; {one.launches} launches", flush=True)

    recs = {}
    for index in () if a.time_only else layers:
        ref = oracle[f"layer{index}"][:tokens]
        checks = chain[index]["checks"] + ([] if a.tail else same[index]["checks"])
        consistent = sum(c["tensor_equals_hub"] and c["checksums_match"] and c["chips_agree"] for c in checks)
        sets = sum(sorted(p) == sorted(q) for p, q in zip(same[index]["ids"], today[index]["ids"]))
        r = {"type": built[index].layer_type.value, "today_vs_oracle": stats(today[index]["out"], ref), "hybrid_vs_oracle": stats(chain[index]["out"], ref),
             "hybrid_vs_today_chain": stats(chain[index]["out"], today[index]["out"]), "hybrid_vs_today_same_inputs": stats(same[index]["out"], today[index]["out"]),
             "launches": len(checks), "consistent": consistent, "top10_set_equals_todays": sets, "tokens": tokens,
             "device_step_us_median": float(np.median([c["step_us"] for c in checks]))}
        recs[index] = r
        good = consistent == len(checks) and r["hybrid_vs_oracle"]["rms_max"] < max(3e-2, 2.0 * r["today_vs_oracle"]["rms_max"])
        ok &= good
        print(f"== {'PASS' if good else 'WRONG'} layer {index} ({r['type']}): residual against the oracle, rms median / max: today {r['today_vs_oracle']['rms_median']:.2e} / "
              f"{r['today_vs_oracle']['rms_max']:.2e}, hybrid {r['hybrid_vs_oracle']['rms_median']:.2e} / {r['hybrid_vs_oracle']['rms_max']:.2e}; hybrid against today, chain "
              f"{r['hybrid_vs_today_chain']['rms_median']:.2e} / {r['hybrid_vs_today_chain']['rms_max']:.2e}, same inputs {r['hybrid_vs_today_same_inputs']['rms_median']:.2e} / "
              f"{r['hybrid_vs_today_same_inputs']['rms_max']:.2e}; {consistent} of {len(checks)} launches consistent; top-10 set = today's on {sets} of {tokens}", flush=True)
    if not a.time_only:
        print("   segments, last launch", chain[layers[-1]]["checks"][-1]["segments"], flush=True)
        np.savez(out / "m2-residuals.npz", **{f"today{i}": today[i]["out"] for i in layers}, **{f"hybrid{i}": chain[i]["out"] for i in layers},
                 **{f"same{i}": same[i]["out"] for i in layers})

    if a.time:
        one.check = False
        for index in layers:
            for row in (int(v) for v in a.rows.split(",")):
                if index in tail:
                    timing.append(time_tail(mesh, h, built[index], index, caps[index], row, a.time, one))
                    continue
                timing.append(time_route(mesh, h, built[index], index, caps[index], row, a.time, one))
                timing.append(time_route(mesh, h, built[index], index, caps[index], row, a.time, one, kept=True))
        for index in tail:
            t = {p: [float(np.median(r["us_per_launch"])) for r in timing if r["layer"] == index and r["path"] == p] for p in ("today", "hybrid-tail")}
            print(f"== time, layer {index}: today's attention GR read + route {np.median(t['today']):.1f} us a launch; one launch with the next layer's read "
                  f"{np.median(t['hybrid-tail']):.1f} us ({np.median(t['today']) / np.median(t['hybrid-tail']):.2f}x)", flush=True)
        for index in [i for i in layers if i not in tail]:
            t = {p: [float(np.median(r["us_per_launch"])) for r in timing if r["layer"] == index and r["path"] == p] for p in ("today", "hybrid", "hybrid-kept")}
            eq = sum(r["output_equals_untraced"] for r in timing if r["layer"] == index and r["path"] != "hybrid-kept")
            print(f"== time, layer {index}, attention GR read + route with a captured attention output: today {np.median(t['today']):.1f} us a launch; hybrid "
                  f"{np.median(t['hybrid']):.1f} us reading the residual tensor, {np.median(t['hybrid-kept']):.1f} us with the residual kept in L1 "
                  f"({np.median(t['today']) / np.median(t['hybrid-kept']):.2f}x); traced = untraced on {eq} of {2 * len(t['today'])}", flush=True)
        recs["timing"] = timing
    (out / "m2.json").write_text(json.dumps(recs, indent=1))
    return ok
