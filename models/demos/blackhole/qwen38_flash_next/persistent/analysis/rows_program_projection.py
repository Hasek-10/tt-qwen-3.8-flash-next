"""A verify round at R rows on the rows program, and the tokens a second it gives (stages S5 and S6, b1/ROWS_PROGRAM.md 5.3).

    bin/offchip rowsprog py -B $HOME/flash-next-persistent/wt/rowsprog/models/demos/blackhole/qwen38_flash_next/persistent/analysis/rows_program_projection.py

The round is the one-row step plus each launch's growth from one row to R rows (the GDN launch as S3 measured it on the chips,
the QSA launch as S4 measured its attention plus the route's growth), then the drafting, the commit and the program switches;
the tokens a round come from the measured acceptance histograms (mtp5.ACCEPTANCE, tokens_from_histogram).  Every input is a
named figure below with its source; "est" marks an estimate."""

from models.demos.blackhole.qwen38_flash_next.persistent import mtp5

GDN, QSA = 36, 12
STEP1 = {"short": 6.520, "8K": 7.242}  # ms, the served one-row step with the lead launches (NOTES 0, README): 51 and 8,232 tokens
OVER = 0.35  # ms a round, the server's own time (wt/mtpb-tmp/mtp_tps.py: 143 tokens a second against a 6.64 ms step)

# The route alone at R rows, chip 0's step in one process, the kept build: tile + x4 + w2 + turn + h1 (NOTES 29b, 22:38Z); R = 4
# est.  It sets a QSA layer's route growth (the GDN launch below has its own).
ROUTE = {1: 58.5, 2: 77.6, 3: 98.6, 4: 119.0, 5: 139.4}
ROUTE_FLOOR = {r: 58.5 + (105.0 - 58.5) * (r - 1) / 4 for r in range(1, 6)}  # one row plus the union's extra expert DRAM (REDUCE.md 1)
# A GDN layer's launch at R rows, S3 on the chips (wt/reduce 80348af823, runs/s3alt-20261220T231651Z, layer 2, one process): hub 0's
# start to the last hub's end on chip 0, the heads included; the kept route build, GdnHeadRows split 4 with the fused carry, lean
# and sender gates; no helpers at one row or at R rows (the probe's launches have none); R = 4 est, midway.
GDN_LAUNCH = {1: 109.6, 2: 149.7, 3: 184.2, 4: 220.8, 5: 257.4}
GDN_LAUNCH_SPLIT2 = {1: 109.6, 2: 148.4, 3: 188.3, 4: 227.1, 5: 265.9}
# Hub 0's wait for the heads in the same runs (split 4), and NOTES 30's target for the rows head (23.5 + 5.1 us a further row).
HEAD_WAIT = {1: 23.7, 2: 33.1, 3: 36.2, 4: 42.0, 5: 47.7}
HEAD_TARGET = {r: 23.5 + 5.1 * (r - 1) for r in range(1, 6)}
HELPERS_LOST = 3.0  # us a launch, est: split 4 leaves 15 to 18 helpers of 40 (helpers saved about 5 us a launch, NOTES 28)
HELPER_US = 5.0 / 40  # us a launch a helper, est: that saving spread over the 40
# A QSA layer's attention growth over one row (us).
QSA_BASE_8K = {1: 0.0, 2: 72.5, 3: 138.2, 4: 202.5, 5: 266.8}  # base form, bit-equal: 199.5 / 265.2 / 393.8 against 127; R = 4 est
QSA_GROWTH = {
    "8K": QSA_BASE_8K,
    # short context (51 tokens), est: the rounds are skipped when every row keeps every block and the products are short; about
    # 30 us a further row (fronts 8.8, the hub's sums and gate 4.1, the output projection, the projections and the input at rows)
    "short": {r: 30.0 * (r - 1) for r in range(1, 6)},
    # aggregators (QSA_ROWS.md; not bit-equal yet, runs/qsarowsu-20261220T230547Z): 332.5 us at five rows, 8K; 2 to 4 rows est, the
    # base growth scaled by five rows' ratio (they cut the selection rounds)
    "8K agg": {r: g * (332.5 - 127.0) / 266.8 for r, g in QSA_BASE_8K.items()},
    # aggregators and the deep fronts (the aggregators not bit-equal yet): 325.7 us at five rows; with the split too 321.4, but
    # the split's set B needs 40 cores that P_R does not have (b1/ROWS_PROGRAM.md 2.2)
    "8K agg+deep": {r: g * (325.7 - 127.0) / 266.8 for r, g in QSA_BASE_8K.items()},
}
OUTSIDE = 372.0 + 225.0 + 72.0  # us: the LM head, PLE and the final mixer in the one-row step (NOTES 28)
OUTSIDE_GROWTH = 0.05  # a further row, est: weight-bound (mtp5's lm_head_factor_5row 1.2 is 0.05 a row)
QSA_LAYER_1ROW = 150.0  # us, a QSA launch in the step (NOTES 27/28): the draft layer's cost at one row
LM_HEAD = 372.0  # us, the full LM head (NOTES 28)
LM_SUB = 60.0  # us, a draft LM head over a 32K-token vocabulary subset (est, mtp_tps.py)
FUSION = 30.0  # us, the MTP input fusion and the embedding (est, mtp5)
COMMIT = 0.20  # ms, GdnCommit for 36 layers, about 74 MB of DRAM a device (est, mtp5) and QsaRowsCommit (a few us)
SWITCH = 0.06  # ms a round, est: P_R to P_1 and back (16 to 18 us each, NOTES 28) and P_1's restore program


def round_ms(R: int, ctx: str, *, qsa: str | None = None, gdn=GDN_LAUNCH, head=None, route=ROUTE, draft_lm=LM_HEAD, agg=False) -> dict:
    """The round at R rows (ms).  ``head``: a rows head other than the measured one (its wait replaces HEAD_WAIT's); ``route``: a
    route other than the kept build (its difference from ROUTE applies to every layer); ``agg``: the aggregators' R cores come
    from the helpers."""

    if qsa is None:
        qsa = "8K" if ctx.startswith("8K") else "short"
    step = STEP1["8K" if ctx.startswith("8K") else "short"]
    route_delta = (route[R] - route[1]) - (ROUTE[R] - ROUTE[1])
    head_delta = (head[R] - HEAD_WAIT[R]) - (head[1] - HEAD_WAIT[1]) if head else 0.0
    helpers = (HELPERS_LOST + (HELPER_US * R if agg else 0.0)) if R > 1 else 0.0
    grow_gdn = GDN * (gdn[R] - gdn[1] + head_delta + route_delta + helpers)
    grow_qsa = QSA * (route[R] - route[1] + QSA_GROWTH[qsa][R] + helpers)
    grow_out = OUTSIDE * OUTSIDE_GROWTH * (R - 1)
    verify = step + (grow_gdn + grow_qsa + grow_out) / 1000
    if R == 1:
        return {"verify": verify, "drafting": 0.0, "round": verify, "gdn": 0.0, "qsa": 0.0, "out": 0.0}
    qsa_r = QSA_LAYER_1ROW + route[R] - route[1] + QSA_GROWTH[qsa][R]
    align = (qsa_r + draft_lm + FUSION) / 1000  # the MTP layer over the R verify rows, one draft
    drafting = align + (R - 2) * (QSA_LAYER_1ROW + draft_lm + FUSION) / 1000
    return {"verify": verify, "drafting": drafting, "round": verify + drafting + COMMIT + SWITCH, "gdn": grow_gdn / 1000,
            "qsa": grow_qsa / 1000, "out": grow_out / 1000}


def tps(R: int, workload: str, ctx: str, **kw) -> tuple[float, float, float]:
    p = round_ms(R, ctx, **kw)
    tokens = mtp5.tokens_from_histogram(mtp5.ACCEPTANCE[workload], R) if R > 1 else 1.0
    return 1000 * tokens / (p["round"] + OVER), p["round"], tokens


SCENARIOS = {
    "A. today's bit-equal blocks": dict(),
    "B. A + the draft LM head on a vocabulary subset": dict(draft_lm=LM_SUB),
    "C. B + the QSA aggregators (R cores; not bit-equal yet)": dict(draft_lm=LM_SUB, agg=True, q8k="8K agg"),
    "D. C + the deep fronts": dict(draft_lm=LM_SUB, agg=True, q8k="8K agg+deep"),
    "E. D + the rows head at target + the route at its DRAM floor": dict(draft_lm=LM_SUB, agg=True, q8k="8K agg+deep",
                                                                       head=HEAD_TARGET, route=ROUTE_FLOOR),
}
WORK = {"short": ["tool calls (bfcl), greedy", "JSON schema, greedy", "speed bench, greedy"],
        "8K": ["decode at context, greedy", "decode at context, sampled", "tool calls (bfcl), greedy"]}

if __name__ == "__main__":
    print("== The round's pieces (ms), scenario A")
    print("| context | R | GDN layers' growth | QSA layers' growth | outer growth | verify | drafting | round |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for ctx in ("short", "8K"):
        for R in (2, 3, 4, 5):
            p = round_ms(R, ctx)
            print(f"| {ctx} | {R} | {p['gdn']:.2f} | {p['qsa']:.2f} | {p['out']:.2f} | {p['verify']:.2f} | {p['drafting']:.2f} | {p['round']:.2f} |")
    print("\n== Split 2 against split 4 (scenario A, short context, ms a round): "
          + ", ".join(f"R = {R}: {round_ms(R, 'short', gdn=GDN_LAUNCH_SPLIT2)['round'] - round_ms(R, 'short')['round']:+.2f}" for R in (2, 3, 5)))
    for ctx in ("short", "8K"):
        base = 1000 / (STEP1[ctx] + OVER)
        print(f"\n== Tokens a second, {ctx} context (one row: {base:.0f} through the server)")
        print("| scenario | workload | R = 2 | R = 3 | R = 4 | R = 5 | best |")
        print("|---|---|---:|---:|---:|---:|---|")
        for name, kw in SCENARIOS.items():
            kw = dict(kw)
            q8k = kw.pop("q8k", "8K")
            q = q8k if ctx == "8K" else "short"
            for w in WORK[ctx]:
                cells = {R: tps(R, w, ctx, qsa=q, **kw) for R in (2, 3, 4, 5)}
                best = max(cells, key=lambda r: cells[r][0])
                print(f"| {name} | {w} | " + " | ".join(f"{cells[R][0]:.0f}" for R in (2, 3, 4, 5)) +
                      f" | R = {best}: {cells[best][0]:.0f} ({cells[best][0] / base:.2f}x; round {cells[best][1]:.2f} ms, {cells[best][2]:.2f} tokens) |")
