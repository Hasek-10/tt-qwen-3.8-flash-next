"""ON THE CHIPS (lane 0 runs it through gdn_rollback_probe.fish; production must be down).  Needs b1/proposals/gdn_route_rows.patch
applied.  The MTP rollback round trip of one GDN layer, four chips, random inputs, for each accept count a:

  pass 1   GdnRowsHead (gdn_route's head kernel, GDN_ROWS = R) on (projection 1, history, state S0): prefix states, gated rows;
  commit   GdnCommit (b1/unified_kernels/gdn_commit.hpp) with a on the device: state <- prefix slot a, history rows 0..2 <-
           window rows a+1..a+3 (window = [history rows 0..2 | projection 1 rows]);
  pass 2   GdnRowsHead on (projection 2, the committed history and state);

against today's gdn_step run one row at a time over rows 0..a of pass 1 and then rows 0..R-1 of pass 2, the conv ring rotated
by hand.  Bit-equal expected everywhere: the commit only copies, and GdnRowsHead is bitwise sequential gdn_step (production's
claim for gdn_rows_scan, which gdn_rows_probe.py checks).  On the mock cluster it only builds and enqueues (the mock build of
GdnCommit).  usage: gdn_rollback_probe.py [a ...]  (default 0, 2 and R-1; GDN_ROWS_PROBE_R the rows, default 5; split 4)."""
import os
import sys
from pathlib import Path

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v] + [os.environ.get("R", "")]
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import bench  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import gdn_route  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_route import op  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp  # noqa: E402

TAG = "GDNROLLBACK"
COMMIT_KERNEL = Path(__file__).resolve().parent / "kernels" / "gdn_commit_kernel.cpp"
rows = int(os.environ.get("GDN_ROWS_PROBE_R", "5"))
accepts = [int(a) for a in sys.argv[1:]] or sorted({0, 2, rows - 1})
QKV, SPLIT = 2560, 4
torch.manual_seed(29)
mesh = osh.open_mesh()
try:
    rep = ttnn.ReplicateTensorToMesh(mesh)

    def dev(t, dtype):
        return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)

    def host(t):
        return [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)]

    def bits(x):
        return x.view(torch.int16 if x.dtype == torch.bfloat16 else torch.int32)

    def same(xs, ys):
        return all(torch.equal(bits(x), bits(y)) for x, y in zip(xs, ys))

    proj = [(torch.randn(32, gs.PROJECTION_WIDTH) * 0.6).bfloat16() for _ in range(2)]
    hist0 = torch.zeros(32, QKV).bfloat16()
    hist0[:3] = (torch.randn(3, QKV) * 0.6).bfloat16()
    taps = [dev(torch.randn(1, 1, 1, QKV) * 0.5, ttnn.bfloat16) for _ in range(4)]
    dt_bias, neg_exp_a = torch.rand(gs.HEADS) * 2 - 1, -(torch.rand(gs.HEADS) * 7.5 + 0.5)
    constants = dev(torch.cat([dt_bias.view(-1, 1, 1).expand(-1, 32, 32), neg_exp_a.view(-1, 1, 1).expand(-1, 32, 32)]).reshape(1, 24, 32, 32), ttnn.float32)
    norm = dev(1 + torch.randn(1, 1, 1, 128) * 0.1, ttnn.bfloat16)
    state0 = torch.randn(1, gs.HEADS, 128, 128) * 0.05
    projected = [dev(p.view(1, 1, 32, -1), ttnn.bfloat16) for p in proj]

    geo = bench.geometry(mesh, fl.R)
    if bench.MOCK:  # the mock's gr_read.noc_map is all zeros (BUILDER-NOTES lesson 12)
        gs.gr_read.noc_map = lambda _mesh: geo.noc
    i = op.ids()
    groups = gdn_route.head_groups(geo, SPLIT, avoid=[(5, 8)])
    cores = [c for grp in groups for c in grp]

    def per_chip(prog_parts):
        prog = ttnn.MeshProgramDescriptor()
        for coordinate, _ in gr_fold.line(mesh).ranks():
            prog[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(**prog_parts)
        return prog

    def rows_pass(p, history, recurrent):
        prefix = dev(torch.zeros(rows, gs.HEADS, 128, 128), ttnn.float32)
        out = dev(torch.zeros(1, 1, 32, gs.VALUE_WIDTH), ttnn.bfloat16)
        g = gdn_route.gdn_rows_pieces(p, history, taps, constants, norm, recurrent, prefix, out, cores, i, split=SPLIT, groups=groups,
                                      noc=geo.noc)
        kernels, cbs, sems = op.head_part(g, i, geo.noc[tuple(cores[0])])
        sems = sems + [fp.semaphore_descriptor(i.handoff, g.core_set)]
        ttnn.generic_op(g.tensors, per_chip({"kernels": kernels, "semaphores": sems, "cbs": cbs}))
        ttnn.synchronize_device(mesh)
        return prefix, out

    def commit(accepted, prefix, recurrent, history, p):
        """GdnCommit on the head cores: core k takes state item k of (head, col) and every 48th conv tile from k."""

        core_set = builder.core_set(cores)
        state_items = [(h, c) for h in range(gs.HEADS) for c in range(4)]
        addrs = [t.buffer_address() for t in (accepted, prefix, recurrent, history, p)]
        rt = []
        for k, (x, y) in enumerate(cores):
            mine = state_items[k :: len(cores)]
            tiles = list(range(k, 80, len(cores)))
            rt.append((ttnn.CoreCoord(x, y), [*addrs, len(mine), len(tiles), *(v for it in mine for v in it), *tiles]))
        positional = [v for t in (accepted, prefix, recurrent, history, p) for v in fp.accessor_args(t)]
        named = {"ncrisc": {"commit_cb": 0, "rows": rows, "steps": 1, "commit_stride": 0}, "brisc": {}, "trisc": {}}
        kernels = builder.unified_kernel(COMMIT_KERNEL, core_set, {"ncrisc": rt, "brisc": [(c, []) for c, _ in rt], "trisc": [(c, []) for c, _ in rt]},
                                         named, {"ncrisc": positional}, builder.compute_config())
        cbs = [fp.cb_descriptor(0, ttnn.float32, 4096, 7, core_set)]
        print(f"{TAG} commit: {len(cores)} cores, scratch {sum(int(c.total_size) for c in cbs)} B a core", flush=True)
        ttnn.generic_op([accepted, prefix, recurrent, history, p], per_chip({"kernels": kernels, "semaphores": [], "cbs": cbs}))
        ttnn.synchronize_device(mesh)

    def sequential(state, ring, p_rows, count):
        """gdn_step ``count`` times: rows 0..count-1 of ``p_rows``; ``ring`` the three older inputs (oldest first), rotated."""

        states, outs = [], []
        for r in range(count):
            older = [dev(ring[k].view(1, 1, 1, QKV), ttnn.bfloat16) for k in range(3)]
            out = dev(torch.zeros(1, 1, 1, gs.VALUE_WIDTH), ttnn.bfloat16)
            gs.run(dev(p_rows[r].view(1, 1, 1, -1), ttnn.bfloat16), older, dev(torch.zeros(1, 1, 1, QKV), ttnn.bfloat16), taps, constants,
                   norm, state, out)
            ttnn.synchronize_device(mesh)
            states.append(host(state))
            outs.append(host(out))
            ring = [ring[1], ring[2], p_rows[r, :QKV]]
        return states, outs, ring

    ok = True
    for a in accepts:
        recurrent = dev(state0.clone(), ttnn.float32)
        history = dev(hist0.view(1, 1, 32, -1), ttnn.bfloat16)
        prefix1, _ = rows_pass(projected[0], history, recurrent)
        accepted = dev(torch.full((1, 1, 1, 1), float(a)), ttnn.float32)
        commit(accepted, prefix1, recurrent, history, projected[0])
        prefix2, out2 = rows_pass(projected[1], history, recurrent)
        print(f"{TAG} a {a}: pass, commit and pass built and enqueued", flush=True)
        if bench.MOCK:
            continue
        ref = dev(state0.clone(), ttnn.float32)
        s1, _, ring = sequential(ref, [hist0[k] for k in range(3)], proj[0], a + 1)
        got_state, got_hist = host(recurrent), host(history)
        st = same(got_state, s1[a])
        hi = all(torch.equal(bits(x[0, 0, :3]), bits(torch.stack(ring))) for x in got_hist)
        s2, o2, _ = sequential(ref, ring, proj[1], rows)
        p2, g2 = host(prefix2), host(out2)
        rows_ok = [same([x[r : r + 1] for x in p2], s2[r]) and same([x[..., r : r + 1, :] for x in g2], [y[..., :1, :] for y in o2[r]])
                   for r in range(rows)]
        print(f"{TAG} a {a}: committed state bit-equal {st}; history rows 0..2 bit-equal {hi}; pass 2 rows bit-equal {rows_ok}", flush=True)
        ok &= st and hi and all(rows_ok)
    if not bench.MOCK:
        print(f"{TAG} PASS" if ok else f"{TAG} FAIL", flush=True)
finally:
    osh.close_mesh(mesh)
