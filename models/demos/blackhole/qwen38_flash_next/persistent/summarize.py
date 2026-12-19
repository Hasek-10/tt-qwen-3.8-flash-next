"""Tabulate a bench run directory: per config, worst-chip stream us, GB/s, period, exchange, correctness."""
import glob
import json
import os
import sys


def med(pc, key):
    return round(max(x.get(key, {}).get("median", 0) for x in pc), 2)


rows, layers = [], []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.json"))):
    r = json.load(open(f))
    if "per_chip" not in r:
        continue
    c, pc = r["config"], r["per_chip"]
    corr, tt = r.get("vs_cpu_reference"), r.get("ttnn_matmul_gate_up_e0")
    ct = " ".join(f'{corr[k]["rms_rel"]:.1e}' for k in ("gate_up", "down")) if corr else ""
    mb = round(r["bytes_streamed_per_chip"] / 1e6, 2)
    if c["arm"] == "layer":
        ph = [f'{med(pc, f"phase{j}_stream_us")}+{med(pc, f"phase{j}_exchange_us")}' for j in range(3)]
        fx = " ".join(f'{r[k]["rms_rel"]:.1e}' for k in ("phase0_fixed_vs_cpu", "phase1_fixed_vs_cpu") if k in r)
        layers.append((c["label"], c["readers"], mb, *ph, med(pc, "step_us"), med(pc, "period_us"), ct, fx, r.get("exchange_slots_ok", "")))
        continue
    item = f'Q{c["quarters"]}' if c.get("quarters") else f'E{c["experts"]}'
    rows.append((c["label"], item, c["readers"], c["fidelity"] if c["math"] else "dram", c["ping"], med(pc, "stream_us"), med(pc, "period_us"),
                 med(pc, "exchange_us"), mb, round(r["gbps_streamed_worst_chip"] or 0, 1), ct,
                 f'{tt["persistent_vs_ttnn"]["rms_rel"]:.1e}' if tt else "", r.get("exchange_slots_ok", ""),
                 r.get("weights_on_device_equal_reference", ""), round(r.get("host_step_us", {}).get("median", 0), 2)))
if rows:
    print("label | item | R | math | ping | stream | period | exch | MB | GB/s | rms gu dn | vs_ttnn | slots | w_eq | host")
    for r in rows:
        print(" | ".join(str(v) for v in r))
if layers:
    print("label | R | MB | A+X12 | B+X3 | C+X4 | step | period | rms gu dn | rms fixed A B | slots")
    for r in layers:
        print(" | ".join(str(v) for v in r))
