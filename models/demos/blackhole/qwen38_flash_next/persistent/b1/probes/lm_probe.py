# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The lm_head op against today's LM head on the four chips, on the same inputs: real hidden states (the LM head's input rows
of a full hybrid run, hybrid.npz ``hidden``) and today's resident bf8 chunk weights (built by today's builder; the op reads
them in place).  Written to be run by lane 0 through lm_probe.fish; not run by its author.

Today's side is today's computation from the gathered hidden state on: ``Qwen38TTNNLMHead.__call__``'s move to width-sharded
L1, its eight DRAM-sharded linears (its own program and compute configurations), the moves to DRAM and the concat.  The
all-gather before them moves bytes only, so both sides start from the same replicated BF16 [1, 1, 1, 2560] tensor.  Today's
greedy token is its rule (each chip's first maximum, then the first owner among equal maxima) applied to its logits on the host.

The float64 reference is the exact matvec of the same bf16 hidden state with the device's own bf8 weights (read back).

For each mode (logits, both, topk) and each row it prints LMPROBE lines:
  * logits (logits, both): against today's (bit-equal fraction, max |diff|, rel rms) and against float64 (rel rms, max |diff|,
    beside today's own rel rms against float64);
  * token and candidate row (both, topk): equal to the numpy reference (``reference.lm_head_reference``: the kernels' exact
    rule) applied to the op's own logits (both) or to the 'both' run's logits (topk); equal on all four chips; the token
    against today's and against float64's argmax;
  * time: host wall clock of today's chain and of one op launch (after synchronize, median of LM_PROBE_REPEATS), and the hub's
    stamps (GO raised, every DONE, shard merged, peers in, rows written) in microseconds.
PASS: every launch finishes; the op's logits are no further from float64 than today's (rel rms at most 1.25 x today's + 1e-4);
the token and candidate rows equal the reference on the op's own logits and agree across the chips.  Bit equality with
today's logits and token agreement are reported, not required (today's HiFi2 arithmetic is ~0.8 % rms from float64).

Environment: R (the checkout), PD, LM_PROBE_NPZ, LM_PROBE_ROWS (default 0,10,25,50), LM_PROBE_REPEATS (5), LM_PROBE_MODES
(logits,both,topk), LM_PROBE_CONTEXT (the cache label's context, 262144: the run's chain-cache), LM_PROBE_OUT (json)."""
import json
import os
import statistics
import struct
import sys
import time
from pathlib import Path

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v] + [os.environ["R"]]
import numpy as np  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import bench  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import lm_head as sched  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import op  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import reference as ref  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp  # noqa: E402

PD = Path(os.environ.get("PD", "/home/ttuser/flash-next-persistent"))
NPZ = Path(os.environ.get("LM_PROBE_NPZ", PD / "runs" / "full-qsa51c-20261218T184115Z" / "hybrid.npz"))
ROWS = [int(v) for v in os.environ.get("LM_PROBE_ROWS", "0,10,25,50").split(",")]
REPEATS = int(os.environ.get("LM_PROBE_REPEATS", "5"))
MODES = os.environ.get("LM_PROBE_MODES", "logits,both,topk").split(",")
CONTEXT = int(os.environ.get("LM_PROBE_CONTEXT", "262144"))
OUT = Path(os.environ.get("LM_PROBE_OUT", PD / "tmp" / "lm_probe.json"))
STAMPS = ["start", "GO raised", "every DONE", "shard merged", "sent", "peers in", "rows written", "end"]


def build_io(mesh):
    """Today's model I/O (embedding and LM head) as full.build_model's builder makes it, without the layers."""

    from models.demos.blackhole.qwen38_flash_next.tests.tp_harness import Qwen38TPHarness
    from models.demos.blackhole.qwen38_flash_next.tools.live_decode_diagnostic import prepare_live_decode_diagnostic
    from models.demos.blackhole.qwen38_flash_next.tools.runtime_admission import sha256_of
    from models.demos.blackhole.qwen38_flash_next.ttnn.builder import Qwen38TTNNBuilder

    os.environ["QWEN38_CACHE_LABEL"] = f"c{CONTEXT}-vllm"
    out = OUT.parent / "lm_probe-harness"
    out.mkdir(parents=True, exist_ok=True)
    h = Qwen38TPHarness(mesh, out)
    extension = Path(ttnn._ttnn.__file__).resolve()
    prepared = prepare_live_decode_diagnostic(
        checkpoint_root=h.checkpoint.root, component_cache_root=h.component_cache_root, routed_bf4_scratch_root=h.caches / "bf4-experts",
        model_io_cache_root=h.caches / h.cache_label / "model-io", tt_metal_sha=h.tt_metal_sha, runtime_extension=extension,
        runtime_sha256=sha256_of(extension), physical_ids=h.contract.physical_ids, bf4_corpus_root=None, bf4_corpus_verification=None,
        allocated_context=CONTEXT)
    builder = Qwen38TTNNBuilder(
        checkpoint=prepared.checkpoint, placement=prepared.placement, mesh_device=mesh, mesh_contract=prepared.mesh_contract,
        provenance=prepared.provenance, cache_roots=prepared.cache_roots, collective_topology=h.topology, expert_residency="streamed",
        qsa_cache_capacity=prepared.qsa_cache_capacity)
    return builder._build_model_io()  # private, but it is exactly the model I/O build_target makes


def chips(t) -> list[np.ndarray]:
    return [ttnn.to_torch(d).float().numpy().reshape(-1) for d in ttnn.get_device_tensors(t)]


def today_logits(lm, hidden):
    """Qwen38TTNNLMHead.__call__ after its all-gather: the same programs on the same gathered tensor."""

    hidden_ws = ttnn.to_memory_config(hidden, lm.hidden_act_memory_config)
    outputs = []
    for weight, config in zip(lm.weights.lm_head_chunks, lm.chunk_program_configs):
        chunk = ttnn.linear(hidden_ws, weight, dtype=ttnn.bfloat16, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                            program_config=config, compute_kernel_config=lm.weight_compute_config)
        outputs.append(ttnn.to_memory_config(chunk, ttnn.DRAM_MEMORY_CONFIG))
        ttnn.deallocate(chunk)
    ttnn.deallocate(hidden_ws)
    logits = ttnn.concat(outputs, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    for t in outputs:
        ttnn.deallocate(t)
    return logits


def greedy(logits_by_chip) -> int:
    """Today's rule: each chip's first maximum (bf16 values), then the first owner among equal maxima."""

    keys = [ref.key16(ref.bf16_bits(l)) for l in logits_by_chip]
    local = [int(np.argmax(k)) for k in keys]
    owner = int(np.argmax([int(keys[d][local[d]]) for d in range(ref.RING)]))
    return owner * ref.LOCAL_VOCAB + local[owner]


def compare(got, want) -> dict:
    got, want = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    err = got - want
    return {"rel_rms": float(np.sqrt(np.mean(err**2) / np.mean(want**2))), "max_abs": float(np.abs(err).max()),
            "equal": float(np.mean(got == want))}


def timed(mesh, fn, what):
    fn()  # compile and warm
    osh.guarded(mesh, lambda: None, 60, what)
    us = []
    for _ in range(REPEATS):
        t0 = time.perf_counter_ns()
        osh.guarded(mesh, fn, 60, what)
        us.append((time.perf_counter_ns() - t0) / 1e3)
    return statistics.median(us)


mesh = osh.open_mesh()
ok, records = True, []
try:
    t0 = time.time()
    io = build_io(mesh)
    lm = io.lm_head
    print(f"LMPROBE today's model I/O built in {time.time() - t0:.0f} s; chunk dtype {lm.weights.lm_head_dtype}, readers a bank "
          f"{lm.decode_dram_workers_per_bank}, shard widths {[op.shard_tiles(t) for t in lm.weights.lm_head_chunks]}", flush=True)
    geo = bench.geometry(mesh, fl.R)
    regions = sched.Regions(mesh, geo)
    devs = [int(i) for i in mesh.get_device_ids()]
    mhz = bench.wall_clock_mhz(devs[0], *geo.ctrl_noc)
    # the device's own bf8 weights, chip by chip (float64 reference)
    weights = [np.concatenate([ttnn.to_torch(ttnn.get_device_tensors(t)[d]).float().numpy().reshape(ref.HIDDEN, -1) for t in lm.weights.lm_head_chunks], axis=1)
               for d in range(ref.RING)]
    z = np.load(NPZ)
    xs = z["hidden"][ROWS].astype(np.float32)
    if not np.array_equal(ref.bf16(xs), xs):
        raise RuntimeError("the run's hidden states are not bf16")
    exact_rows = [xs.astype(np.float64) @ w.astype(np.float64) for w in weights]  # [chip][row, local vocab]
    del weights
    rep = ttnn.ReplicateTensorToMesh(mesh)
    for n, row in enumerate(ROWS):
        x = xs[n]
        hidden = ttnn.from_torch(torch.from_numpy(x).reshape(1, 1, 1, ref.HIDDEN), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        exact = [exact_rows[d][n] for d in range(ref.RING)]
        exact_token = int(np.argmax(np.concatenate(exact)))
        box = {}

        def run_today():
            old = box.get("t")
            box["t"] = today_logits(lm, hidden)
            if old is not None:
                ttnn.deallocate(old)

        today_us = timed(mesh, run_today, "today's LM head")
        today = [c[: ref.LOCAL_VOCAB] for c in chips(box["t"])]
        today_token = greedy(today)
        today_vs_exact = [compare(today[d], exact[d]) for d in range(ref.RING)]
        print(f"LMPROBE row {row}: today {today_us:.0f} us host; token {today_token}, float64's {exact_token}; today vs float64 rel rms "
              f"{max(c['rel_rms'] for c in today_vs_exact):.2e}; npz logits equal today's: "
              f"{float(np.mean(np.concatenate(today) == z['logits'][row])):.4f}", flush=True)
        both_logits = None
        for mode in MODES:
            logits = fp.allocate([1, 1, 1, ref.LOCAL_VOCAB], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh) if mode != "topk" else None
            token = fp.allocate([1, 1, 1, ref.TILE], ttnn.float32, ttnn.TILE_LAYOUT, mesh) if mode != "logits" else None
            cand = fp.allocate([1, 1, 1, 2 * ref.RING * ref.TOPK], ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh) if mode != "logits" else None
            p = op.parts(mesh, geo, lm.weights.lm_head_chunks, hidden, mode=mode, logits=logits, token=token, candidates=cand, **regions.kwargs())
            prog = op.program(p)
            op_us = timed(mesh, lambda: ttnn.generic_op(p.tensors + regions.tensors, prog), f"lm_head {mode}")
            stamps = [struct.unpack("<8I", ttnn.cluster.read_from_core(d, *geo.ctrl_noc, regions.stamps, 32)) for d in devs]
            seg = [[round(((s[k] - s[0]) % (1 << 32)) / mhz, 1) for k in range(8)] for s in stamps]
            rec = {"row": row, "mode": mode, "op_us": op_us, "today_us": today_us, "stamps_us": seg}
            good = True
            if logits is not None:
                new = [c[: ref.LOCAL_VOCAB] for c in chips(logits)]
                rec["vs_today"] = [compare(new[d], today[d]) for d in range(ref.RING)]
                rec["vs_exact"] = [compare(new[d], exact[d]) for d in range(ref.RING)]
                rec["today_vs_exact"] = today_vs_exact
                worst, worst_today = max(c["rel_rms"] for c in rec["vs_exact"]), max(c["rel_rms"] for c in today_vs_exact)
                good &= worst <= 1.25 * worst_today + 1e-4
                if mode == "both":
                    both_logits = new
                print(f"LMPROBE row {row} {mode}: logits vs today: equal {min(c['equal'] for c in rec['vs_today']):.4f}, max |diff| "
                      f"{max(c['max_abs'] for c in rec['vs_today']):.3g}, rel rms {max(c['rel_rms'] for c in rec['vs_today']):.2e}; vs float64 rel rms "
                      f"{worst:.2e} (today {worst_today:.2e}), max |diff| {max(c['max_abs'] for c in rec['vs_exact']):.3g}", flush=True)
            if token is not None:
                tok_rows, cand_rows = chips(token), chips(cand)
                agree = all(np.array_equal(t, tok_rows[0]) for t in tok_rows) and all(np.array_equal(c, cand_rows[0]) for c in cand_rows)
                basis = both_logits if logits is None else new
                if basis is None:
                    basis, note = today, "today's logits"
                else:
                    note = "the op's logits"
                want = ref.lm_head_reference(p.plan, basis)
                got_token = int(tok_rows[0][0])
                token_ok = got_token == want["token"] and np.array_equal(tok_rows[0][: ref.TILE], want["token_row"])
                cand_ok = np.array_equal(cand_rows[0].view(np.uint32), want["candidate_row"].view(np.uint32))
                rec.update(token=got_token, token_ok=bool(token_ok), candidates_ok=bool(cand_ok), chips_agree=bool(agree),
                           token_is_todays=got_token == today_token, token_is_float64s=got_token == exact_token)
                # on today's logits (topk alone, no 'both' run before it) equality needs bit-equal logits: reported, not required
                good &= bool((token_ok and cand_ok and agree) if note == "the op's logits" else agree)
                print(f"LMPROBE row {row} {mode}: token {got_token} (reference on {note}: {want['token']}, today {today_token}, float64 {exact_token}); "
                      f"token row {'=' if token_ok else '!='} reference, candidate row {'=' if cand_ok else '!='} reference, chips agree {agree}", flush=True)
            print(f"LMPROBE row {row} {mode}: op {op_us:.0f} us host (today {today_us:.0f}); hub stamps chip 0 (us from start): "
                  + ", ".join(f"{n} {v}" for n, v in zip(STAMPS[1:], seg[0][1:]) if v) + f"; {'PASS' if good else 'WRONG'}", flush=True)
            rec["good"] = bool(good)
            ok &= good
            records.append(rec)
            for t in (logits, token, cand):
                if t is not None:
                    ttnn.deallocate(t)
        ttnn.deallocate(box["t"])
        ttnn.deallocate(hidden)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(records, indent=1))
    print(f"LMPROBE {'PASS' if ok else 'FAIL'} ({len(records)} launches checked; json {OUT})", flush=True)
finally:
    osh.close_mesh(mesh)
