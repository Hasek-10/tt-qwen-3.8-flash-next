"""Board power at 1 Hz from the Blackhole driver's hwmon sysfs nodes (read-only; no tt-smi, nothing opens the chips).

  python -I power.py --out power.jsonl [--period 1.0]

One line per sample: the epoch and, per die (hwmon name ``blackhole``, keyed by PCI address), power (W, from
``power1_input`` in microwatts), current (A), core voltage (V), temperature (C) and fan.  Runs until SIGTERM.
"""

import argparse
import glob
import json
import os
import signal
import time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--period", type=float, default=1.0)
args = ap.parse_args()

dies = []
for hwmon in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
    try:
        if open(os.path.join(hwmon, "name")).read().strip() == "blackhole":
            dies.append((os.path.basename(os.path.realpath(os.path.join(hwmon, "device"))), hwmon))
    except OSError:
        pass
dies.sort()


def read(path, scale):
    try:
        return int(open(path).read().strip()) / scale
    except (OSError, ValueError):
        return None


running = [True]
signal.signal(signal.SIGTERM, lambda *_: running.__setitem__(0, False))
with open(args.out, "a") as out:
    out.write(
        json.dumps(
            {
                "t": time.time(),
                "header": {
                    "source": "hwmon sysfs (blackhole driver)",
                    "dies": [{"pci": p, "hwmon": h} for p, h in dies],
                },
            }
        )
        + "\n"
    )
    next_at = time.time()
    while running[0]:
        sample = {"t": time.time(), "dies": {}}
        for pci, hwmon in dies:
            sample["dies"][pci] = {
                "w": read(f"{hwmon}/power1_input", 1e6),
                "a": read(f"{hwmon}/curr1_input", 1e3),
                "v": read(f"{hwmon}/in0_input", 1e3),
                "c": read(f"{hwmon}/temp1_input", 1e3),
                "fan": read(f"{hwmon}/fan1_input", 1),
            }
        sample["total_w"] = sum(d["w"] or 0 for d in sample["dies"].values())
        out.write(json.dumps(sample) + "\n")
        out.flush()
        next_at += args.period
        time.sleep(max(0.0, next_at - time.time()))
