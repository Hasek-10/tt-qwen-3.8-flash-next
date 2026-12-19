# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Median timeline of a GDN head item with the coarse zones, by role.  A head's two cores differ in when the conv starts; the
cores are split into the earlier and the later half by their median conv start (with one core a head there is one group).
Times are relative to BRISC's fz_gs_w_item start on the same core and item.  usage: head_timeline.py profile_log_device.csv"""
import csv, sys, statistics
from collections import defaultdict
f = open(sys.argv[1], newline="")
first = f.readline()
mhz = float(first.split("CHIP_FREQ[MHz]:")[1].split(",")[0]) if "CHIP_FREQ[MHz]:" in first else 1350.0
cols = [c.strip() for c in next(csv.reader([f.readline()]))]
ix = {c: i for i, c in enumerate(cols)}
ev = defaultdict(list)
for r in csv.reader(f):
    if len(r) <= ix["type"]:
        continue
    z = r[ix["zone name"]].strip()
    if not z.startswith("fz_gs"):
        continue
    key = (r[0].strip(), r[ix["core_x"]].strip(), r[ix["core_y"]].strip(), r[ix["RISC processor type"]].strip(), z)
    ev[key].append((r[ix["type"]].strip(), int(r[ix["time[cycles since reset]"]])))
spans = {}
for k, v in ev.items():
    v.sort(key=lambda e: e[1])
    s, out = None, []
    for typ, t in v:
        if typ == "ZONE_START":
            s = t
        elif typ == "ZONE_END" and s is not None:
            out.append((s, t)); s = None
    spans[k] = out
rel = defaultdict(lambda: defaultdict(list))  # core -> (risc, zone) -> [(start, end)]
for (chip, x, y, risc, z), lst in spans.items():
    items = spans.get((chip, x, y, "BRISC", "fz_gs_w_item"))
    if not items:
        continue
    for (s, e) in lst:
        base = max((a for a, b in items if a <= s + 2000), default=None)
        if base is not None:
            rel[(chip, x, y)][(risc, z)].append(((s - base) / mhz, (e - base) / mhz))
conv = {c: statistics.median(a for a, b in d[("TRISC_1", "fz_gs_c_conv_silu")]) for c, d in rel.items() if ("TRISC_1", "fz_gs_c_conv_silu") in d}
lo, hi = min(conv.values()), max(conv.values())
groups = {"all": list(conv)} if hi - lo < 0.5 else {"earlier": [c for c, v in conv.items() if v < (lo + hi) / 2], "later": [c for c, v in conv.items() if v >= (lo + hi) / 2]}
for name, cores in groups.items():
    print(f"-- {name} ({len(cores)} cores)")
    agg = defaultdict(list)
    for c in cores:
        for k, v in rel[c].items():
            agg[k].extend(v)
    rows = sorted((statistics.median(a for a, b in v), statistics.median(b for a, b in v), risc, z, len(v)) for (risc, z), v in agg.items())
    for a, b, risc, z, n in rows:
        if risc in ("TRISC_0", "TRISC_2"):
            continue
        print(f"{risc:8s} {z:22s} start {a:7.2f}  end {b:7.2f}  dur {b - a:6.2f}  n {n}")
