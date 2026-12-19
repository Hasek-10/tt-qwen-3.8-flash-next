# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Today's ttnn path on the same captured rows and against the same float64 reference as layer.py: ``--pairs 1`` the MLP GR
read + MoE + GR write, ``--pairs 2`` the attention GR read, then ``Qwen38TTNNDecoderLayer._route_through_gr_and_moe`` (the
1-row decode: attention GR write with the captured attention output, MLP GR read, MoE, GR write).

    python -m models.demos.blackhole.qwen38_flash_next.persistent.chain --layers 2,12 --rows 0-49 --out DIR

``--time N`` times the same ops instead, the way production runs them: captured once as a trace, then executed N times back
to back with the experts resident, on the host's clock.  The per-launch time is today's figure for the same scope.

QWEN38_CACHE_ROOT must be the spike's own directory (the caches it writes are keyed by this clone)."""

from __future__ import annotations

import argparse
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
from models.demos.blackhole.qwen38_flash_next.persistent import bench, layer as fl
from models.demos.blackhole.qwen38_flash_next.tests.tp_harness import DEVICE_PARAMS, Qwen38TPHarness
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE


def timed(mesh, h, layer, index, cap, attn, pairs: int, n: int, row: int) -> dict:
    """Microseconds a launch of one traced GR (+ GR) + MoE, from n back-to-back launches; the trace's own input tensors are
    kept alive (the layer's code frees them).  After the last launch the trace's output must equal the untraced run's."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import layer as layer_module
    from models.demos.blackhole.qwen38_flash_next.ttnn.moe import Qwen38TTNNMoESyncPolicy

    residual = h.upload_sharded(torch.from_numpy(cap[row].copy()).to(torch.bfloat16).reshape(1, 4, 1, 2560))
    stand_in = h.upload_sharded(torch.from_numpy(attn[row].copy()).to(torch.bfloat16).reshape(1, 1, 1, 2560))
    keep = {id(residual), id(stand_in)}
    free = layer_module._deallocate_unique
    real_streamer = layer.expert_streamer

    @contextlib.contextmanager
    def resident(*_, **__):
        yield packed

    def body():
        if pairs == 1:
            block, state = layer.mlp_gr.read(residual)
            res = layer.mlp.forward(block, packed[0], packed[1], return_routing=False, phase_observer=None)
            ttnn.deallocate(block)
            new = layer.mlp_gr.write(res.hidden_sharded, state)
            ttnn.deallocate(res.hidden_sharded)
            ttnn.deallocate(state.injection)
        else:
            block, state = layer.attention_gr.read(residual)
            ttnn.deallocate(block)
            new, _ = layer._route_through_gr_and_moe(stand_in, state, observe=lambda phase: None, return_routing=False, observe_moe=False)
        return new

    with real_streamer.layer(index, namespace=layer.namespace.value) as packed:
        layer_module._deallocate_unique = lambda *ts: free(*(t for t in ts if id(t) not in keep))
        layer.expert_streamer = types.SimpleNamespace(layer=resident)
        # the served model's policy: this harness builds the streamed one, which syncs the device between the MoE's stages
        # (not allowed in a trace capture); the experts do stay resident until the block below is done
        policy, layer.mlp.synchronization_policy = layer.mlp.synchronization_policy, Qwen38TTNNMoESyncPolicy.RESIDENT_ASYNC
        try:
            runs, _, same = traced_runs(mesh, h, body, n)
        finally:
            layer.mlp.synchronization_policy = policy
            layer_module._deallocate_unique = free
            layer.expert_streamer = real_streamer
    ttnn.deallocate(residual)
    ttnn.deallocate(stand_in)
    return {"layer": index, "pairs": pairs, "row": row, "launches": n, "us_per_launch": runs, "output_equals_untraced": same}


def timed_rows(mesh, h, layer, index, data, start: int, pairs: int, n: int, refs: dict, w, ids) -> dict:
    """Today's 5-row form, as the MTP-4 verify pass runs it (``ttnn/mtp_v2.py`` ``_forward_layer_verify`` without its
    attention): the gated residuals on the 32-row tile, the MoE through a 5-row instance behind a slice and a pad.  Timed like
    :func:`timed`; the output rows are also compared with the float64 reference."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
    from models.demos.blackhole.qwen38_flash_next.ttnn.moe import SUPPORTED_ROWS, Qwen38TTNNMoE, Qwen38TTNNMoESyncPolicy

    rows, x = 5, data["residual" if pairs == 1 else "attn_residual"]
    local = fl.H_LOCAL
    host, attn = torch.zeros((1, 4, 32, 2560), dtype=torch.bfloat16), torch.zeros((1, 1, 32, 2560), dtype=torch.bfloat16)
    for r in range(rows):
        host[0, :, r] = torch.from_numpy(x[start + r].copy()).to(torch.bfloat16).reshape(4, 2560)
        attn[0, 0, r] = torch.from_numpy(data["attn_out"][start + r].copy()).to(torch.bfloat16)
    residual, stand_in = h.upload_sharded(host), h.upload_sharded(attn)
    moe = Qwen38TTNNMoE(layer.mlp.mesh_device, layer.mlp.mesh_contract, layer.mlp.weights, tt_ccl=layer.mlp.tt_ccl, collective_topology=layer.mlp.collective_topology,
                        rows=rows, synchronization_policy=Qwen38TTNNMoESyncPolicy.RESIDENT_ASYNC, admitted_rows=SUPPORTED_ROWS)
    moe_input = mtp_v2._allocate_hidden_sharded_zeros(layer.mlp.mesh_device, layer.mlp.mesh_contract, (1, 1, rows, local), label="5-row MoE input")

    def body():
        middle = residual
        if pairs == 2:
            block, state = layer.attention_gr.read_rows(residual, flat_views=True)
            ttnn.deallocate(block)
            middle = layer.attention_gr.write_rows(stand_in, state)
            ttnn.deallocate(state.injection)
        block, state = layer.mlp_gr.read_rows(middle, flat_views=True)
        ttnn.slice(block, (0, 0, 0, 0), (1, 1, rows, local), output_tensor=moe_input)
        moe_input.update_tensor_topology(block.tensor_topology())
        res = moe.forward(moe_input, packed[0], packed[1])
        ttnn.deallocate(block)
        new = layer.mlp_gr.write_rows(mtp_v2._pad_rows(res.hidden_sharded, rows, label="MoE output rows"), state)
        ttnn.deallocate(res.hidden_sharded)
        ttnn.deallocate(state.injection)
        if pairs == 2:
            ttnn.deallocate(middle)
        return new

    with layer.expert_streamer.layer(index, namespace=layer.namespace.value) as packed:
        runs, untraced, same = traced_runs(mesh, h, body, n)
    moe.release_owned_buffers()
    for t in (residual, stand_in, moe_input):
        ttnn.deallocate(t)
    got = untraced.reshape(4, 32, 2560).numpy()
    errors = []
    for r in range(rows):
        k = start + r
        ref = refs.get(k) or refs.setdefault(k, fl.reference(w, x[k], data["attn_out"][k]))
        errors.append(bench.compare(got[:, r].reshape(-1), ref["residual"]))
    ids = ids[start : start + rows]
    return {"layer": index, "pairs": pairs, "rows": rows, "start": start, "launches": n, "us_per_launch": runs, "output_equals_untraced": same,
            "experts": int(len(np.unique(ids))), "residual_out": errors}


def traced_runs(mesh, h, body, n: int):
    """Run ``body`` once untraced, capture it as a trace, launch the trace n times back to back, three times over.
    -> (microseconds a launch, the untraced output, whether the trace's last output equals it)."""

    try:
        new = body()  # compiles the programs
        untraced = h.download_sharded(new)
        ttnn.deallocate(new)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        new = body()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        runs = []
        for _ in range(3):
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            for _ in range(n):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            runs.append((time.perf_counter() - t0) * 1e6 / n)
        same = bool(torch.equal(h.download_sharded(new), untraced))
        ttnn.release_trace(mesh, trace)
        ttnn.deallocate(new)
        return runs, untraced, same
    except BaseException:  # closing the mesh with a capture open hangs: leave, and let the window script reset the boards
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="2")
    ap.add_argument("--rows", default="0-49")
    ap.add_argument("--captures", default=os.path.expanduser("~/flash-next-persistent/captures-attn"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", type=int, default=1, choices=(1, 2))
    ap.add_argument("--time", type=int, default=0, help="time N traced launches in both scopes instead of checking rows")
    ap.add_argument("--time-five", type=int, default=0, help="time N traced launches of the 5-row form, both scopes, on rows.py's windows")
    ap.add_argument("--time-rows", default="50,17,10,33,0,49,5,22,28,41")
    a = ap.parse_args(argv)
    bench.require_clone_ttnn()
    root = os.path.realpath(os.environ["QWEN38_CACHE_ROOT"])
    if "flash-next-persistent" not in root:
        raise SystemExit(f"QWEN38_CACHE_ROOT={root} is not the spike's own cache")
    lo, hi = (int(v) for v in a.rows.split("-"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = dict(DEVICE_PARAMS)
    ttnn.set_fabric_config(p.pop("fabric_config"), ttnn.FabricReliabilityMode.STRICT_INIT, None, ttnn.FabricTensixConfig.DISABLED,
                           ttnn.FabricUDMMode.DISABLED, ttnn.FabricManagerMode.DEFAULT, p.pop("fabric_router_config"))
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*MESH_SHAPE), **p)
    mesh.enable_program_cache()  # as tools/qwen38_chat_session.py does; a trace capture needs cached programs
    try:
        h = Qwen38TPHarness(mesh, out)
        for index in (int(v) for v in a.layers.split(",")):
            data = np.load(f"{a.captures}/layer{index}.npz")
            cap, attn = data["residual" if a.pairs == 1 else "attn_residual"], data["attn_out"]
            w = fl.Weights(index, a.pairs)
            _builder, layer = h.build_layer(index)
            if a.time_five:
                from models.demos.blackhole.qwen38_flash_next.persistent.rows import pick_windows, routed_ids

                for pairs in (1, 2):
                    refs, w2 = fl.saved_references(a.captures, index, pairs), fl.Weights(index, pairs)
                    ids = routed_ids(data, refs)
                    recs = [timed_rows(mesh, h, layer, index, data, start, pairs, a.time_five, refs, w2, ids) for pair in pick_windows(ids, 5) for start in pair]
                    (out / f"time5-p{pairs}-layer{index}.json").write_text(json.dumps(recs, indent=1))
                    for t in recs:
                        rms = [e["rms_rel"] for e in t["residual_out"]]
                        print(f"== today, 5 rows, layer {index}, {pairs} pair(s), rows {t['start']}-{t['start'] + 4} ({t['experts']} experts): {np.median(t['us_per_launch']):.1f} us a launch; "
                              f"traced output equals untraced {t['output_equals_untraced']}; new residual rms median {np.median(rms):.2e} max {max(rms):.2e}", flush=True)
                continue
            if a.time:
                picks = data["indices"].reshape(-1, 10) // 128  # the chip that owns each of a row's experts today
                for pairs in (1, 2):
                    recs = []
                    for row in (int(v) for v in a.time_rows.split(",")):
                        t = timed(mesh, h, layer, index, data["residual" if pairs == 1 else "attn_residual"], attn, pairs, a.time, row)
                        t["most_experts_on_a_chip"] = int(np.bincount(picks[row], minlength=4).max())
                        recs.append(t)
                    (out / f"time-p{pairs}-layer{index}.json").write_text(json.dumps(recs, indent=1))
                    med = [float(np.median(t["us_per_launch"])) for t in recs]
                    print(f"== today, layer {index}, {pairs} pair(s): median {np.median(med):.1f} us, range {min(med):.1f}-{max(med):.1f} over {len(med)} rows; traced output equals untraced "
                          f"{sum(t['output_equals_untraced'] for t in recs)} of {len(recs)}; (experts on the busiest chip, us): {sorted((t['most_experts_on_a_chip'], round(m, 1)) for t, m in zip(recs, med))}", flush=True)
                continue
            recs = {}
            for row in range(lo, hi + 1):
                x = torch.from_numpy(cap[row].copy()).to(torch.bfloat16)
                residual = h.upload_sharded(x.reshape(1, 4, 1, 2560))
                extra = {}
                if a.pairs == 1:
                    block, state = layer.mlp_gr.read(residual)
                    got_block = h.download_sharded(block).reshape(-1).numpy()
                    with layer.expert_streamer.layer(index, namespace=layer.namespace.value) as packed:
                        res = layer.mlp.forward(block, packed[0], packed[1], return_routing=True, phase_observer=None)
                    new = layer.mlp_gr.write(res.hidden_sharded, state)
                else:
                    attn_block, attn_state = layer.attention_gr.read(residual)
                    extra["attn_block"] = h.download_sharded(attn_block).reshape(-1).numpy()
                    ttnn.deallocate(attn_block)
                    seen = {}
                    read = type(layer.mlp_gr).read

                    def spy(x, self=layer.mlp_gr):  # the same read, with its input and output copied to the host
                        seen["mid"] = h.download_sharded(x).reshape(-1).numpy()
                        out = read(self, x)
                        seen["block"] = h.download_sharded(out[0]).reshape(-1).numpy()
                        return out

                    layer.mlp_gr.read = spy
                    stand_in = h.upload_sharded(torch.from_numpy(attn[row].copy()).to(torch.bfloat16).reshape(1, 1, 1, 2560))
                    new, res = layer._route_through_gr_and_moe(stand_in, attn_state, observe=lambda phase: None, return_routing=True, observe_moe=False)
                    got_block, extra["mid"] = seen["block"], seen["mid"]
                got = h.download_sharded(new).reshape(-1).numpy()
                ids = h.download_replicated(res.routing.indices).to(torch.int64).flatten().tolist()
                ref = fl.reference(w, cap[row], attn[row])
                recs[str(row)] = {
                    "block_in": bench.compare(got_block, ref["block"]), "residual_out": bench.compare(got, ref["residual"]),
                    "residual_update": bench.compare(got - ref["mid"], ref["update"]), "ids": ids, "ids_ref": ref["ids"].tolist(),
                    "top10_set_matches": sorted(ids) == sorted(ref["ids"].tolist()), "top10_matches_reference": ids == ref["ids"].tolist()}
                if extra:
                    recs[str(row)].update(attn_block_in=bench.compare(extra["attn_block"], ref["attn_block"]), residual_mid=bench.compare(extra["mid"], ref["mid"]))
                ttnn.deallocate(new)
            (out / f"chain-p{a.pairs}-layer{index}.json").write_text(json.dumps(recs, indent=1))
            for k in ("block_in", "residual_update", "residual_out") + (("attn_block_in", "residual_mid") if a.pairs == 2 else ()):
                v = np.array([r[k]["rms_rel"] for r in recs.values()])
                print(f"== chain layer {index} {k}: rms_rel median {np.median(v):.2e} max {v.max():.2e}", flush=True)
            print(f"== chain layer {index}: top-10 set equal on {sum(r['top10_set_matches'] for r in recs.values())} of {len(recs)}, order on {sum(r['top10_matches_reference'] for r in recs.values())}", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
