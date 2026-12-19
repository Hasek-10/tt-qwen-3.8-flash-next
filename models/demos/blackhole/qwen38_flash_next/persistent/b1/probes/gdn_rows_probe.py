"""ON THE CHIPS (lane 0 runs it through gdn_rows_probe.fish; production must be down).  Needs b1/proposals/gdn_route_rows.patch
applied.  The GdnRowsHead block in gdn_route's head kernel (define GDN_ROWS = R) against

  (a) today's gdn_step run R times, one row at a time, the conv ring rotated by hand (production's claim for gdn_rows_scan:
      bitwise R sequential gdn_step calls), and
  (b) production's gdn_rows_scan.run on the same tensors (the same kernels: this checks the port -- buffer ids, arguments,
      the exchange semaphore, the head placement),

four chips, one GDN layer, random inputs: every prefix state slot r must equal the state after r + 1 sequential steps bit for
bit, and output row r the sequential step's gated row.  Rows R..31 of the block's output must stay exact zeros.  On the mock
cluster (TT_METAL_MOCK_CLUSTER_DESC_PATH) it only builds and enqueues, prints the head cores' L1 for buffers, and is the
proposal's mock build.  usage: gdn_rows_probe.py [SPLIT ...]   (SPLIT 4 default; 1 = a whole head a core).  GDN_ROWS_PROBE_R:
the rows (default 5)."""
import os
import sys

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v] + [os.environ.get("R", "")]
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import bench  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import gdn_route  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_route import op  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_scan as grs  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp  # noqa: E402

TAG = "GDNROWSPROBE"
splits = [int(a) for a in sys.argv[1:]] or [4]
rows = int(os.environ.get("GDN_ROWS_PROBE_R", "5"))
QKV = 2560
torch.manual_seed(23)
mesh = osh.open_mesh()
try:
    rep = ttnn.ReplicateTensorToMesh(mesh)

    def dev(t, dtype):
        return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)

    def host(t):
        return [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)]

    def bits(x):
        return x.view(torch.int16 if x.dtype == torch.bfloat16 else torch.int32)

    # the verify tile: rows 0..R-1 real, the rest finite padding (the chain's own rows); the history's rows 0..2 real
    proj_rows = (torch.randn(32, gs.PROJECTION_WIDTH) * 0.6).bfloat16()
    hist_rows = torch.zeros(32, QKV).bfloat16()
    hist_rows[:3] = (torch.randn(3, QKV) * 0.6).bfloat16()
    taps = [dev(torch.randn(1, 1, 1, QKV) * 0.5, ttnn.bfloat16) for _ in range(4)]
    dt_bias, neg_exp_a = torch.rand(gs.HEADS) * 2 - 1, -(torch.rand(gs.HEADS) * 7.5 + 0.5)
    constants = dev(torch.cat([dt_bias.view(-1, 1, 1).expand(-1, 32, 32), neg_exp_a.view(-1, 1, 1).expand(-1, 32, 32)]).reshape(1, 24, 32, 32), ttnn.float32)
    norm = dev(1 + torch.randn(1, 1, 1, 128) * 0.1, ttnn.bfloat16)
    state0 = torch.randn(1, gs.HEADS, 128, 128) * 0.05
    projected = dev(proj_rows.view(1, 1, 32, -1), ttnn.bfloat16)
    history = dev(hist_rows.view(1, 1, 32, -1), ttnn.bfloat16)

    def outputs():  # recurrent (read only), prefix [R, 12, 128, 128], gated [1, 1, 32, 1536]
        return (dev(state0.clone(), ttnn.float32), dev(torch.zeros(rows, gs.HEADS, 128, 128), ttnn.float32),
                dev(torch.zeros(1, 1, 32, gs.VALUE_WIDTH), ttnn.bfloat16))

    seq_states, seq_rows = [], []
    if not bench.MOCK:
        # (a) gdn_step R times: row r's three older slots are window rows r..r+2, window = [history rows 0..2 | projection rows]
        window = torch.cat([hist_rows[:3], proj_rows[:, :QKV]], dim=0)
        state = dev(state0.clone(), ttnn.float32)
        for r in range(rows):
            older = [dev(window[r + i].view(1, 1, 1, QKV), ttnn.bfloat16) for i in range(3)]
            newest = dev(torch.zeros(1, 1, 1, QKV), ttnn.bfloat16)
            out = dev(torch.zeros(1, 1, 1, gs.VALUE_WIDTH), ttnn.bfloat16)
            gs.run(dev(proj_rows[r].view(1, 1, 1, -1), ttnn.bfloat16), older, newest, taps, constants, norm, state, out)
            ttnn.synchronize_device(mesh)
            seq_states.append(host(state))
            seq_rows.append(host(out))
    # (b) production's program
    prod = outputs()
    grs.run(projected, history, taps, constants, norm, prod[0], prod[1], prod[2], split=4)
    ttnn.synchronize_device(mesh)

    geo = bench.geometry(mesh, fl.R)
    if bench.MOCK:  # the mock's gr_read.noc_map is all zeros (BUILDER-NOTES lesson 12)
        gs.gr_read.noc_map = lambda _mesh: geo.noc
    i = op.ids()
    ok = True
    for split in splits:
        if split == 1:
            cores = gdn_route.head_cores(geo, avoid=[(5, 8)])
            groups = None
        else:
            groups = gdn_route.head_groups(geo, split, avoid=[(5, 8)])
            cores = [c for grp in groups for c in grp]
        block = outputs()
        g = gdn_route.gdn_rows_pieces(projected, history, taps, constants, norm, block[0], block[1], block[2], cores, i, split=split,
                                      groups=groups, noc=geo.noc)
        kernels, cbs, sems = op.head_part(g, i, geo.noc[tuple(cores[0])])
        sems = sems + [fp.semaphore_descriptor(i.handoff, g.core_set)]
        l1 = sum(int(c.total_size) for c in cbs)
        print(f"{TAG} R {rows} split {split}: {len(cores)} head cores, {len(g.core_set.ranges())} ranges, buffers {l1} B "
              f"({l1 / 1024:.1f} KiB) a head core, {len(cbs)} buffer descriptors", flush=True)
        prog = ttnn.MeshProgramDescriptor()
        for coordinate, _ in gr_fold.line(mesh).ranks():
            prog[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        ttnn.generic_op(g.tensors, prog)
        ttnn.synchronize_device(mesh)
        print(f"{TAG} R {rows} split {split}: built and enqueued", flush=True)
        if bench.MOCK:
            continue
        got_prefix, got_out = host(block[1]), host(block[2])
        want_prefix, want_out = host(prod[1]), host(prod[2])
        same_prod = all(torch.equal(bits(x), bits(y)) for x, y in zip(got_prefix + got_out, want_prefix + want_out))
        print(f"{TAG} split {split} (b) vs gdn_rows_scan.run: prefix and output bit-equal on every chip: {same_prod}", flush=True)
        ok &= same_prod
        for r in range(rows):
            st = all(torch.equal(bits(x[r : r + 1]), bits(y)) for x, y in zip(got_prefix, seq_states[r]))
            rw = all(torch.equal(bits(x[..., r : r + 1, :]), bits(y[..., :1, :])) for x, y in zip(got_out, seq_rows[r]))
            diff = max(float((x[r : r + 1] - y).abs().max()) for x, y in zip(got_prefix, seq_states[r]))
            print(f"{TAG} split {split} (a) row {r}: state slot bit-equal {st}, gated row bit-equal {rw}, max |state diff| {diff:.3e}", flush=True)
            ok &= st and rw
        pad = all(not bool(bits(x[..., rows:, :]).any()) for x in got_out)
        moved = max(float((x[rows - 1 : rows] - state0).abs().max()) for x in got_prefix)
        print(f"{TAG} split {split}: rows {rows}..31 exact zeros {pad}; max |state change| {moved:.3e}", flush=True)
        ok &= pad and moved > 0
    if not bench.MOCK:
        print(f"{TAG} PASS" if ok else f"{TAG} FAIL", flush=True)
finally:
    osh.close_mesh(mesh)
