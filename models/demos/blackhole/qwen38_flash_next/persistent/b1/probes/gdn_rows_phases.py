# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Where the multi-row GDN head's time goes: production's gdn_rows_scan (the program GdnRowsHead is generated from) at R rows,
split 4, run REPEATS times on the four chips with its zones on (QWEN38_FUSED_ZONES=1) under the device profiler.  Prints each
zone's median and, per run, a core's span from its first zone start to its last zone end: the median over cores and the
slowest core (what a route hub would wait for).  Standalone, so the heads have DRAM to themselves.
usage: gdn_rows_phases.py OUTDIR   (GDN_ROWS_PROBE_R: the rows, default 5)"""
import csv
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v] + [os.environ["R"]]
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_scan as grs  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs  # noqa: E402

REPEATS = 8
out = Path(sys.argv[1])
rows = int(os.environ.get("GDN_ROWS_PROBE_R", "5"))
QKV = 2560
assert os.environ.get("TT_METAL_DEVICE_PROFILER") == "1" and os.environ.get("QWEN38_FUSED_ZONES") == "1", "profiler env not set"
torch.manual_seed(23)
mesh = osh.open_mesh()
try:
    rep = ttnn.ReplicateTensorToMesh(mesh)

    def dev(t, dtype):
        return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)

    proj_rows = (torch.randn(32, gs.PROJECTION_WIDTH) * 0.6).bfloat16()
    hist_rows = torch.zeros(32, QKV).bfloat16()
    hist_rows[:3] = (torch.randn(3, QKV) * 0.6).bfloat16()
    taps = [dev(torch.randn(1, 1, 1, QKV) * 0.5, ttnn.bfloat16) for _ in range(4)]
    dt_bias, neg_exp_a = torch.rand(gs.HEADS) * 2 - 1, -(torch.rand(gs.HEADS) * 7.5 + 0.5)
    constants = dev(torch.cat([dt_bias.view(-1, 1, 1).expand(-1, 32, 32), neg_exp_a.view(-1, 1, 1).expand(-1, 32, 32)]).reshape(1, 24, 32, 32), ttnn.float32)
    norm = dev(1 + torch.randn(1, 1, 1, 128) * 0.1, ttnn.bfloat16)
    projected = dev(proj_rows.view(1, 1, 32, -1), ttnn.bfloat16)
    history = dev(hist_rows.view(1, 1, 32, -1), ttnn.bfloat16)
    state = dev(torch.randn(1, gs.HEADS, 128, 128) * 0.05, ttnn.float32)
    prefix = dev(torch.zeros(rows, gs.HEADS, 128, 128), ttnn.float32)
    gated = dev(torch.zeros(1, 1, 32, gs.VALUE_WIDTH), ttnn.bfloat16)
    for _ in range(REPEATS):
        grs.run(projected, history, taps, constants, norm, state, prefix, gated, split=4)
        ttnn.synchronize_device(mesh)
    ttnn.ReadDeviceProfiler(mesh)
finally:
    osh.close_mesh(mesh)

log = Path(os.environ["TT_METAL_PROFILER_DIR"]) / ".logs" / "profile_log_device.csv"
lines = log.read_text().splitlines()
head = lines[0]
mhz = float(head.split("CHIP_FREQ[MHz]:")[1].split(",")[0]) if "CHIP_FREQ[MHz]:" in head else 1350.0
recs = list(csv.reader(lines[1:]))
cols = [c.strip() for c in recs[0]]
ix = {c: cols.index(c) for c in cols}
opened, dur, per_core = {}, defaultdict(list), defaultdict(list)
for r in recs[1:]:
    r = [c.strip() for c in r]
    if len(r) <= ix["type"]:
        continue
    name = r[ix["zone name"]]
    if not name.startswith("fz_gsc_"):
        continue
    core = (r[ix["PCIe slot"]], r[ix["core_x"]], r[ix["core_y"]])
    key = (*core, r[ix["RISC processor type"]], name)
    t = int(r[ix["time[cycles since reset]"]])
    per_core[core].append(t)
    if r[ix["type"]] == "ZONE_START":
        opened[key] = t
    elif key in opened:
        dur[(key[3], name)].append((t - opened.pop(key)) / mhz)
# a core's runs: its events split where more than 300 us pass between two of them
runs = defaultdict(list)  # run index -> spans
for core, ts in per_core.items():
    ts.sort()
    start, last, k = ts[0], ts[0], 0
    for t in ts[1:]:
        if (t - last) / mhz > 300:
            runs[k].append((last - start) / mhz)
            start, k = t, k + 1
        last = t
    runs[k].append((last - start) / mhz)
out.mkdir(parents=True, exist_ok=True)
with open(out / "phases.txt", "w") as f:
    print(f"ROWSPHASES R {rows} split 4, clock {mhz:.0f} MHz, {REPEATS} runs, {len(per_core)} cores with zones", file=f)
    for (risc, name), v in sorted(dur.items(), key=lambda kv: (kv[0][0], statistics.median(kv[1]))):
        print(f"ROWSPHASES R {rows} {risc:8s} {name:22s} median {statistics.median(v):7.2f} us  min {min(v):7.2f}  max {max(v):7.2f}  n {len(v)}", file=f)
    later = [v for k, v in sorted(runs.items()) if k >= 1 and len(v) >= len(per_core) // 2]  # the first run compiles and warms
    if later:
        print(f"ROWSPHASES R {rows} a core's span, first zone start to last zone end: median over cores {statistics.median(statistics.median(v) for v in later):.1f} us; "
              f"the slowest core a run, median over {len(later)} runs {statistics.median(max(v) for v in later):.1f} us", file=f)
print((out / "phases.txt").read_text(), flush=True)
