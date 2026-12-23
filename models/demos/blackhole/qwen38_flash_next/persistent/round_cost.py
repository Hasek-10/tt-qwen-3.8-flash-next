"""CPU replay of a fixed-R loop. Count only requested output, charge even the final partial round in full."""
import argparse
import math
from pathlib import Path

from models.demos.blackhole.qwen38_flash_next.persistent import mtp_replay, rounds

# Median of residue medians, next56 and opt56b. P_1 from gate56. All times in ms.
STEP = 6.165286
VERIFY = {2: 10.864, 3: 12.146, 5: 15.367}


def budget(records, rows, count, extra):
    """count excludes the first token from prefill. extra models all costs outside the verify trace per group."""
    if count <= 0 or not math.isfinite(extra) or extra < 0:
        raise ValueError("need a positive output count and finite nonnegative overhead")
    cost = VERIFY[rows] + extra
    groups = produced = 0
    remaining = count
    fallback = None
    for record in records:
        if not remaining:
            break
        if fallback is None and rounds.stop_drafting(cost / STEP, rows, remaining, groups, produced):
            fallback = groups * cost + remaining * STEP
        groups += 1
        produced += len(record.emitted)
        remaining -= min(remaining, len(record.emitted))
    if remaining:
        raise ValueError("incomplete replay")
    fixed = groups * cost
    return groups, count * STEP / groups - VERIFY[rows], fixed, fixed if fallback is None else fallback


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--extra-ms", required=True, type=float, help="assumed non-verify cost per group")
    args = ap.parse_args()
    print("case R tokens groups spare_ms/group fixed_ms fallback_ms P1_ms")
    for path in sorted(args.run.glob("t_*/table.npz")):
        case = path.parent.name[2:]
        table = mtp_replay.DraftTable.load(path)
        greedy = rounds.Greedy.load(args.run / ("g_" + case) / "greedy.npz")
        new = len(greedy.tokens) - max(VERIFY)
        for rows in VERIFY:
            result = mtp_replay.replay(table, greedy, rows, new)
            n, spare, fixed, fallback = budget(result.rounds, rows, new - 1, args.extra_ms)
            print(f"{case} {rows} {new-1} {n} {spare:.3f} {fixed:.2f} {fallback:.2f} {(new-1)*STEP:.2f}")


if __name__ == "__main__":
    main()
