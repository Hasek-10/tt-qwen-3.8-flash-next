"""ON THE CHIPS (or the mock cluster, where it only builds and enqueues): the expert_rows op on one layer's real quarter-expert
banks against reference.share in float64, every (row, slot) on every chip.  Rows of x random, routing random with a few hot experts
(so that an expert has more than 32 rows and takes two groups).  usage: expert_rows_probe.py [ROWS ...] (default 128 37)
EXPERT_ROWS_LAYER: the checkpoint layer whose experts are used (default 3)."""
import os
import sys
import time

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v] + [os.environ.get("R", "")]
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import bench  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.expert_rows import op  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.expert_rows import reference as ref  # noqa: E402

TAG = "EXPERTROWS"
rows_list = [int(a) for a in sys.argv[1:]] or [128, 37]
layer = int(os.environ.get("EXPERT_ROWS_LAYER", "3"))
torch.manual_seed(31)
mesh = osh.open_mesh()
try:
    rep = ttnn.ReplicateTensorToMesh(mesh)
    t0 = time.time()
    if bench.MOCK:
        banks_host = torch.zeros((fl.RING, 1, 32, fl.S * fl.SHARE * 32), dtype=torch.bfloat16)
        banks = fl.per_chip(mesh, banks_host, ttnn.bfloat4_b, fl.bank_config(fl.R * fl.SHARE))
    else:
        w = fl.Weights(layer)
        banks = fl.per_chip(mesh, fl.expert_banks(w), ttnn.bfloat4_b, fl.bank_config(fl.R * fl.SHARE * fl.EXPERTS))
    print(f"{TAG} banks of layer {layer} on the mesh in {time.time() - t0:.0f} s", flush=True)
    read_back = None if bench.MOCK else [ttnn.to_torch(t)[0, 0] for t in ttnn.get_device_tensors(banks)]
    cores = op.worker_cores(mesh)
    ok = True
    for rows in rows_list:
        x = (torch.randn(rows, 2560) * 0.5).bfloat16()
        hot = torch.tensor([7, 300, 511])
        ids = torch.stack([torch.randperm(512)[:10] for _ in range(rows)])
        ids[: rows // 2, 0] = hot[0]  # half the rows route slot 0 to expert 7: more than 32 rows, two groups
        for r in range(rows):  # keep a row's experts distinct
            seen = set()
            for k in range(10):
                while int(ids[r, k]) in seen:
                    ids[r, k] = int(torch.randint(0, 512, (1,)))
                seen.add(int(ids[r, k]))
        x_dev = ttnn.from_torch(x.view(1, 1, rows, 2560), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        idx_dev = ttnn.from_torch(ids.to(torch.int32).view(1, 1, rows, 10), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                  device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        out = ttnn.from_torch(torch.full((10, rows, 2560), float("nan")).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                              device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        print(f"{TAG} rows {rows}: {len(cores)} cores, L1 {op.l1_bytes(rows)} B a core", flush=True)
        t1 = time.time()
        op.run(x_dev, idx_dev, banks, out, rows, cores)
        ttnn.synchronize_device(mesh)
        print(f"{TAG} rows {rows}: built and ran in {time.time() - t1:.1f} s", flush=True)
        if bench.MOCK:
            continue
        t1 = time.time()
        for _ in range(5):
            op.run(x_dev, idx_dev, banks, out, rows, cores)
        ttnn.synchronize_device(mesh)
        print(f"{TAG} rows {rows}: {1000 * (time.time() - t1) / 5:.2f} ms a launch (host loop, 5 launches)", flush=True)
        got = [ttnn.to_torch(t).reshape(10, rows, 2560) for t in ttnn.get_device_tensors(out)]
        worst, pcc_min, nan = 0.0, 1.0, 0
        for chip in range(fl.RING):
            want = torch.empty(10, rows, 2560, dtype=torch.float64)
            for e in torch.unique(ids).tolist():
                w01, w2 = ref.quarter_weights(read_back[chip], e)
                where = (ids == e).nonzero()
                y = ref.share(x[where[:, 0]], w01, w2)
                want[where[:, 1], where[:, 0]] = y
            g = got[chip].double()
            nan += int(torch.isnan(g).sum())
            scale = want.abs().max()
            worst = max(worst, float(((g - want).abs().max() / scale)))
            pcc = float(torch.corrcoef(torch.stack([g.flatten(), want.flatten()]))[0, 1])
            pcc_min = min(pcc_min, pcc)
            print(f"{TAG} rows {rows} chip {chip}: PCC {pcc:.6f}, max |diff| / max |want| {float((g - want).abs().max() / scale):.3e}, "
                  f"NaN {int(torch.isnan(g).sum())}", flush=True)
        good = nan == 0 and pcc_min > 0.9995 and worst < 2e-2
        ok &= good
        print(f"{TAG} rows {rows}: {'PASS' if good else 'FAIL'} (PCC min {pcc_min:.6f}, worst {worst:.3e}, NaN {nan})", flush=True)
    if not bench.MOCK:
        print(f"{TAG} {'PASS' if ok else 'FAIL'}", flush=True)
finally:
    osh.close_mesh(mesh)
