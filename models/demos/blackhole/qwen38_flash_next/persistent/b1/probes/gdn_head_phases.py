# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Where a GDN head core's time goes: today's gdn_step (one row, twelve head cores, one value head a core) run REPEATS times on
the four chips with its phase zones on (QWEN38_FUSED_ZONES=1, ``ttnn/fused/kernels/zones.h``) and the device profiler on
(TT_METAL_DEVICE_PROFILER=1). Prints each zone's median duration over the runs and the twelve cores of each chip, per RISC.
Standalone, so the heads have DRAM to themselves, as with gdn_route's "reads" hold. With SPLIT > 1 (the head split, NOTES.md
section 25; the tree on PYTHONPATH must have it) each value head runs on SPLIT cores. Saves the state, the newest ring slot and the
gated output after the runs (every chip's copy) to OUTDIR/out.npz, for the bit-equality check between builds (fixed seed, so
every build gets the same inputs). usage: gdn_head_phases.py OUTDIR [SPLIT]"""
import csv
import inspect
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v] + [os.environ["R"]]
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs  # noqa: E402

REPEATS = 8
out = Path(sys.argv[1])
split = int(sys.argv[2]) if len(sys.argv) > 2 else 1
import numpy as np  # noqa: E402
assert os.environ.get("TT_METAL_DEVICE_PROFILER") == "1" and os.environ.get("QWEN38_FUSED_ZONES") == "1", "profiler env not set"
torch.manual_seed(7)
mesh = osh.open_mesh()
try:
    rep = ttnn.ReplicateTensorToMesh(mesh)

    def dev(t, dtype):
        return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)

    projected = dev(torch.randn(1, 1, 1, gs.PROJECTION_WIDTH) * 0.6, ttnn.bfloat16)
    older = [dev(torch.randn(1, 1, 1, 2560) * 0.6, ttnn.bfloat16) for _ in range(3)]
    taps = [dev(torch.randn(1, 1, 1, 2560) * 0.5, ttnn.bfloat16) for _ in range(4)]
    dt_bias, neg_exp_a = torch.rand(gs.HEADS) * 2 - 1, -(torch.rand(gs.HEADS) * 7.5 + 0.5)
    constants = dev(torch.cat([dt_bias.view(-1, 1, 1).expand(-1, 32, 32), neg_exp_a.view(-1, 1, 1).expand(-1, 32, 32)]).reshape(1, 24, 32, 32), ttnn.float32)
    norm = dev(1 + torch.randn(1, 1, 1, 128) * 0.1, ttnn.bfloat16)
    state = dev(torch.randn(1, gs.HEADS, 128, 128) * 0.05, ttnn.float32)
    newest = dev(torch.zeros(1, 1, 1, 2560), ttnn.bfloat16)
    gated = dev(torch.zeros(1, 1, 1, gs.VALUE_WIDTH), ttnn.bfloat16)
    kw = {"split": split} if "split" in inspect.signature(gs.run).parameters else {}
    if split > 1 and not kw:
        raise SystemExit("this tree's gdn_step has no head split")
    for _ in range(REPEATS):
        gs.run(projected, older, newest, taps, constants, norm, state, gated, **kw)
    ttnn.synchronize_device(mesh)
    ttnn.ReadDeviceProfiler(mesh)
    host = lambda t: np.stack([ttnn.to_torch(d).float().numpy() for d in ttnn.get_device_tensors(t)])
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "out.npz", state=host(state), newest=host(newest), gated=host(gated))
finally:
    osh.close_mesh(mesh)

log = Path(os.environ["TT_METAL_PROFILER_DIR"]) / ".logs" / "profile_log_device.csv"
lines = log.read_text().splitlines()
head = lines[0]
mhz = float(head.split("CHIP_FREQ[MHz]:")[1].split(",")[0]) if "CHIP_FREQ[MHz]:" in head else 1350.0
rows = list(csv.reader(lines[1:]))
cols = [c.strip() for c in rows[0]]
ix = {c: cols.index(c) for c in cols}
opened, dur = {}, defaultdict(list)
for r in rows[1:]:
    r = [c.strip() for c in r]
    name = r[ix["zone name"]]
    if not name.startswith("fz_gs_"):
        continue
    key = (r[ix["PCIe slot"]], r[ix["core_x"]], r[ix["core_y"]], r[ix["RISC processor type"]], name)
    t = int(r[ix["time[cycles since reset]"]])
    if r[ix["type"]] == "ZONE_START":
        opened[key] = t
    elif key in opened:
        dur[(key[3], name)].append((t - opened.pop(key)) / mhz)
with open(out / "phases.txt", "w") as f:
    print(f"GDNPHASES split {split}, clock {mhz:.0f} MHz, {REPEATS} runs, zones from {log}", file=f)
    for (risc, name), v in sorted(dur.items(), key=lambda kv: (kv[0][0], statistics.median(kv[1]))):
        print(f"GDNPHASES {risc:8s} {name:24s} median {statistics.median(v):7.2f} us  min {min(v):7.2f}  max {max(v):7.2f}  n {len(v)}", file=f)
print((out / "phases.txt").read_text(), flush=True)
