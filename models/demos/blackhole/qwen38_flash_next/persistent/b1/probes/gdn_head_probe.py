# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The GdnHead block with the head split (gdn_route's head kernel, GDN_SPLIT = X) against today's gdn_step on the same inputs,
four chips: the updated fp32 state, the newest conv-ring slot and the gated output must be equal bit for bit.  One step, head
cores from gdn_route.head_groups (idle cores, avoiding the QSA hub's).  The handoff is aimed at the first head core, since no hub
runs here.  On the mock cluster (TT_METAL_MOCK_CLUSTER_DESC_PATH) it only builds and enqueues.  PROBE_EARLY names the head's early-start parts for the block only; PROBE_PROJ_L1=1 puts the projection in L1 as the decode step does.  usage: gdn_head_probe.py X [X ...]"""
import os
import sys

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v] + [os.environ["R"]]
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import bench  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import gdn_route  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_route import op  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp  # noqa: E402

splits = [int(a) for a in sys.argv[1:]] or [2, 4]
row_sfpu = int(os.environ.get("QWEN38_GDN_ROW_SFPU", "0"))  # the block's row-only SiLU; today's reference stays whole-tile
packed = os.environ.get("QWEN38_GDN_PACKED", "0") == "1"  # the block's packed conv; the reference stays unpacked
row_ops = os.environ.get("QWEN38_GDN_ROW_OPS", "0") == "1"  # the block's row-only SFPU steps; the reference stays whole-tile
packed_taps = os.environ.get("QWEN38_GDN_PACKED_TAPS", "0") == "1"  # the block's pre-packed taps; the reference reads the taps
gates_first = os.environ.get("QWEN38_GDN_GATES_FIRST", "0") == "1"
out_hub = os.environ.get("QWEN38_GDN_OUT_HUB", "0") == "1"
rec_merged = os.environ.get("QWEN38_GDN_REC_MERGED", "0") == "1"  # the block's recurrence merged
norms_rne = os.environ.get("QWEN38_GDN_NORMS_RNE", "0") == "1"  # the block's norm roundings in DST
norms_paired = os.environ.get("QWEN38_GDN_NORMS_PAIRED", "0") == "1"  # the block's paired l2 norms; the reference's are today's
fast_reads = os.environ.get("QWEN38_GDN_FAST_READS", "0") == "1"  # the block's stateful conv reads; the reference's are today's  # the block's gated rows also into an L1 slot on the hub core (one per chip)
SLOT_STRIDE, SLOT_WORDS = 3456, 4 * 3456 // 2  # fl.SIZES["X3_STRIDE"]; four chips' slots of bf16  # the block's gates before the conv; the reference's after the norms
torch.manual_seed(11)
mesh = osh.open_mesh()
try:
    rep = ttnn.ReplicateTensorToMesh(mesh)

    def dev(t, dtype, mc=ttnn.DRAM_MEMORY_CONFIG):
        return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc, mesh_mapper=rep)

    projected = dev(torch.randn(1, 1, 1, gs.PROJECTION_WIDTH) * 0.6, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG if os.environ.get("PROBE_PROJ_L1") == "1" else ttnn.DRAM_MEMORY_CONFIG)  # L1: the decode step's
    older = [dev(torch.randn(1, 1, 1, 2560) * 0.6, ttnn.bfloat16) for _ in range(3)]
    taps = [dev(torch.randn(1, 1, 1, 2560) * 0.5, ttnn.bfloat16) for _ in range(4)]
    dt_bias, neg_exp_a = torch.rand(gs.HEADS) * 2 - 1, -(torch.rand(gs.HEADS) * 7.5 + 0.5)
    constants = dev(torch.cat([dt_bias.view(-1, 1, 1).expand(-1, 32, 32), neg_exp_a.view(-1, 1, 1).expand(-1, 32, 32)]).reshape(1, 24, 32, 32), ttnn.float32)
    norm = dev(1 + torch.randn(1, 1, 1, 128) * 0.1, ttnn.bfloat16)
    state0 = torch.randn(1, gs.HEADS, 128, 128) * 0.05

    def copies():
        return dev(state0.clone(), ttnn.float32), dev(torch.zeros(1, 1, 1, 2560), ttnn.bfloat16), dev(torch.zeros(1, 1, 1, gs.VALUE_WIDTH), ttnn.bfloat16)

    today = copies()
    kw = {"row_sfpu": 0} if "row_sfpu" in gs.run.__code__.co_varnames else {}
    if "packed" in gs.run.__code__.co_varnames:
        kw["packed"] = False
    if "row_ops" in gs.run.__code__.co_varnames:
        kw["row_ops"] = False
    if "packed_taps" in gs.run.__code__.co_varnames:
        kw["packed_taps"] = False
    if "gates_first" in gs.run.__code__.co_varnames:
        kw["gates_first"] = False
    if "fast_reads" in gs.run.__code__.co_varnames:
        kw["fast_reads"] = False
    if "norms_paired" in gs.run.__code__.co_varnames:
        kw["norms_paired"] = False
    if "norms_rne" in gs.run.__code__.co_varnames:
        kw["norms_rne"] = False
    if "rec_merged" in gs.run.__code__.co_varnames:
        kw["rec_merged"] = False
    gs.run(projected, older, today[1], taps, constants, norm, today[0], today[2], **kw)

    geo = bench.geometry(mesh, fl.R)
    if bench.MOCK:  # the mock's gr_read.noc_map is all zeros; the geometry already uses the harness's mock map
        gs.gr_read.noc_map = lambda _mesh: geo.noc
    i = op.ids()

    def host(t):
        return [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)]

    ok = True
    for split in splits:
        groups = gdn_route.head_groups(geo, split, avoid=[(5, 8)])
        cores = [c for grp in groups for c in grp]
        gs.HEAD_EARLY = tuple(n for n in os.environ.get("PROBE_EARLY", "").split(",") if n)  # the block only: today's reference ran above
        block = copies()
        g = gdn_route.gdn_pieces(projected, older, block[1], taps, constants, norm, block[0], block[2], cores, i, split=split,
                                 groups=groups, noc=geo.noc, **({"row_sfpu": row_sfpu} if row_sfpu else {}), **({"packed": True} if packed else {}), **({"row_ops": True} if row_ops else {}),
                                 **({"packed_taps": True} if packed_taps else {}), **({"gates_first": True} if gates_first else {}),
                                 **({"out_hub": True} if out_hub else {}), **({"fast_reads": True} if fast_reads else {}),
                                 **({"norms_paired": True} if norms_paired else {}), **({"norms_rne": True} if norms_rne else {}), **({"rec_merged": True} if rec_merged else {}))
        if out_hub:  # a slot tensor in the hub core's L1; chip of line rank r gets slot r, as fl_hub_dm.cpp's X3 slots
            hub = ttnn.CoreCoord(*geo.ctrl)
            if tuple(geo.ctrl) in [tuple(c) for c in cores]:
                raise RuntimeError("the hub core is a head core")
            cfg = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                    ttnn.ShardSpec(ttnn.CoreRangeSet({ttnn.CoreRange(hub, hub)}), [1, SLOT_WORDS], ttnn.ShardOrientation.ROW_MAJOR))
            slot_t = ttnn.from_torch(torch.full((1, 1, 1, SLOT_WORDS), -7.0), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                     memory_config=cfg, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        prog = ttnn.MeshProgramDescriptor()
        for rank, (coordinate, _) in enumerate(gr_fold.line(mesh).ranks()):
            writer = None
            if out_hub:
                writer = [(c, [*a[:2], *geo.ctrl_noc, slot_t.buffer_address() + rank * SLOT_STRIDE, *a[5:]]) for c, a in g.writer]
            kernels, cbs, sems = op.head_part(g, i, geo.noc[cores[0]], writer=writer) if out_hub else op.head_part(g, i, geo.noc[cores[0]])
            sems = sems + [fp.semaphore_descriptor(i.handoff, g.core_set)]
            prog[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        ttnn.generic_op(g.tensors, prog)
        ttnn.synchronize_device(mesh)
        print(f"GDNPROBE3 split {split} row_sfpu {row_sfpu} packed {int(packed)} row_ops {int(row_ops)} packed_taps {int(packed_taps)} gates_first {int(gates_first)} out_hub {int(out_hub)} fast_reads {int(fast_reads)} norms_paired {int(norms_paired)} norms_rne {int(norms_rne)} rec_merged {int(rec_merged)}: {len(cores)} head cores in {len(groups)} groups, first {groups[0]}, ranges {len(g.core_set.ranges())}", flush=True)
        if bench.MOCK:
            continue
        for name, k in (("state", 0), ("newest", 1), ("out", 2)):
            a, b = host(today[k]), host(block[k])
            same = [torch.equal(x.view(torch.int16 if x.dtype == torch.bfloat16 else torch.int32), y.view(torch.int16 if y.dtype == torch.bfloat16 else torch.int32))
                    for x, y in zip(a, b)]
            diff = max(float((x.float() - y.float()).abs().max()) for x, y in zip(a, b))
            # that today's step did something: the state's change from state0, else the largest value written
            moved = float((a[0].float() - state0).abs().max()) if name == "state" else float(a[0].float().abs().max())
            print(f"GDNPROBE3 split {split} {name}: bit-equal on {sum(same)} of {len(same)} chips; max |difference| {diff:.3e}; "
                  f"max |today's| {'change' if name == 'state' else 'value'} {moved:.3e}", flush=True)
            ok &= moved > 0
            ok &= all(same)
        if out_hub:  # each chip: exactly one slot holds the gated row (row 0 of the 48 tiles), bit for bit; the rest untouched
            assert gs.VALUE_WIDTH == 1536
            minus7 = torch.tensor([-7.0], dtype=torch.bfloat16).view(torch.int16)
            rows = [x.reshape(-1)[:1536].view(torch.int16) for x in host(block[2])]
            found = []
            for d, (x, row) in enumerate(zip(host(slot_t), rows)):
                x = x.reshape(-1).view(torch.int16)
                hits = [r for r in range(4) if torch.equal(x[r * 1728:r * 1728 + 1536], row)]
                rest = torch.cat([x[r * 1728:(r + 1) * 1728] for r in range(4) if r not in hits] + [x[r * 1728 + 1536:(r + 1) * 1728] for r in hits])
                clean = bool((rest == minus7).all())
                found += hits
                print(f"GDNPROBE3 split {split} out_hub chip {d}: the gated row in slot(s) {hits}; the rest untouched {clean}", flush=True)
                ok &= len(hits) == 1 and clean
            ok &= sorted(found) == [0, 1, 2, 3]
    if not bench.MOCK:
        print("GDNPROBE3 PASS" if ok else "GDNPROBE3 FAIL", flush=True)
finally:
    osh.close_mesh(mesh)
