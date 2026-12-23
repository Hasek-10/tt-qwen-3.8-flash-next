"""The rows program's L1 (stage S5): every core kind's buffers and its share of the hub range at R = 1, 2, 3, 4, 5, and the checks
the design in b1/ROWS_PROGRAM.md rests on.  Off-chip only; nothing is allocated.

    bin/offchip rowsprog py -B $HOME/flash-next-persistent/wt/rowsprog/models/demos/blackhole/qwen38_flash_next/persistent/analysis/rows_program_l1.py

Inputs: this lane's layer.py, oneshot.py, gdn_rows (GdnHeadRows' l1()) and qsa_rows (the S and H layouts), merged from the lanes;
the L1 addresses NOTES.md 29a measured on the chips; the code sizes rows_program/build.py measured on the mock cluster.
Constants that no module exports carry their source."""

import sys

from models.demos.blackhole.qwen38_flash_next.persistent import bfp, layer as fl, oneshot as osh, qstep
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import head_rows
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as gdn_rows
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qsa_rows

# The one-row program's L1 on the chips (NOTES.md 29a): the hub range (the route hub region, osh.HUB_BYTES) at the top, the
# activation region under it, then 11 global semaphores, the projection tensor and a hole; the allocator's base for buffers.
HUB_BASE, ACT_BASE, LOWEST, CB_BASE = 982_656, 960_000, 947_456, 111_616
HUB_RANGE = osh.HUB_BYTES
ROOM = LOWEST - CB_BASE  # what every program's buffers may use on every core
TILE8 = 8_704  # the rows-in-one-tile buffers a streamer (b1/ROWTILE.md, REDUCE.md 7)
QSA_STREAM_CBS = 288_512  # the QSA streamer buffers, one row and R rows alike (QSA_ROWS.md 3; G = 4)
QSA_ROWS_HUB_CBS = 161_792  # the QSA rows hub's buffers, base form (QSA_ROWS.md 3)
HCAT = 5_120  # route_reduce h1: the four chips' h slices as one multicast (REDUCE.md 6)
CORES, STREAMERS = 110, 40
CODE_LIMIT = 70_656  # the kernel-config ring a core (BUILDER-NOTES 1: about 69 KB of code)
R_MAX = qsa_rows.R_MAX
ROWS = (2, 3, 4, 5)

fails = []


def check(ok: bool, what: str):
    print(f"  [{'ok' if ok else 'FAIL'}] {what}")
    if not ok:
        fails.append(what)


def kb(n: int) -> str:
    return f"{n:,}"


print("== The one-row program's L1 (today, R = 1)")
check(HUB_BASE + HUB_RANGE == 1_548_032, f"hub range {kb(HUB_RANGE)} B at {kb(HUB_BASE)}, top {kb(HUB_BASE + HUB_RANGE)}")
check(ACT_BASE + fl.ACT_BYTES == HUB_BASE, f"activation region {kb(fl.ACT_BYTES)} B right under it")
print(f"  buffer room on every core: {kb(LOWEST)} - {kb(CB_BASE)} = {kb(ROOM)} B")
ring = osh.F_RING["bf8"] * 1088
route_w = fl.N_SEL * fl.SHARE * bfp.BFP4_TILE_BYTES
tiny = 4 * 64 + 8 * 128
one = {
    "streamer": ring + route_w + tiny + QSA_STREAM_CBS,
    "helper": ring + route_w + tiny,
    "head (GdnHead, split 2)": gdn_rows.buffers(1)["head"],
    "CTRL (route hub)": gdn_rows.buffers(1)["hub"],
}
for kind, n in one.items():
    check(n <= ROOM, f"{kind}: {kb(n)} B, {kb(ROOM - n)} left")

print("\n== The rows program P_R: buffers a core")
print("| R | streamer, V as a buffer | streamer, V in the hub range | helper | head split 4 | head split 2 | route hub | QSA rows hub (PART as a buffer) |")
print("|---:|---:|---:|---:|---:|---:|---:|---:|")
H = qsa_rows.H
part = H["WIN0"] - H["PART"]
for R in ROWS:
    w01 = 20 * gdn_rows.W_SLOTS * bfp.BFP4_TILE_BYTES
    v = 10 * fl.N_SEL * R * bfp.BFP4_TILE_BYTES
    base = ring + w01 + tiny + TILE8 + QSA_STREAM_CBS
    helper = ring + w01 + tiny + TILE8
    s4, s2 = head_rows.l1(R, 4, fused=True), head_rows.l1(R, 2, fused=True)
    hub = gdn_rows.buffers(R)["hub"]
    q = QSA_ROWS_HUB_CBS + part
    print(f"| {R} | {kb(base + v)} | {kb(base)} | {kb(helper)} | {kb(s4)} | {kb(s2)} | {kb(hub)} | {kb(q)} |")
    print(f"  R = {R}: a streamer with V as a buffer {'fits' if base + v <= ROOM else 'does NOT fit'} ({kb(base + v)} against {kb(ROOM)})")
    for kind, n in (("streamer (V in the hub range)", base), ("helper", helper), ("head split 4", s4), ("head split 2", s2),
                    ("route hub", hub), ("QSA rows hub", q)):
        if n > ROOM:
            check(False, f"R = {R}: {kind} {kb(n)} B over {kb(ROOM)}")
check(not any("over" in f for f in fails), f"every other column fits in {kb(ROOM)} B at every R")

print("\n== The hub range in P_R (offsets from its base; one layout for every R <= 5)")
S = qsa_rows.S
S_BYTES = S["REGION"]
QH_RING = qstep.QH["RING"]
RING_BYTES = qstep.QH["REGION"] - QH_RING
B0 = QH_RING - S_BYTES  # the broadcast span ends where the QSA rings start
span = (B0, QH_RING)
print(f"  broadcast span [{kb(B0)}, {kb(QH_RING)}) = {kb(QH_RING - B0)} B: the QSA rows streamer region S in a QSA launch's attention, "
      f"the R activation rows in every route phase")
print(f"  QSA rings [{kb(QH_RING)}, {kb(QH_RING + RING_BYTES)}) on the QSA hub, the one-row program's offset, shared by P_1 and P_R")

# The route hub's layout in P_R: today's items up to IDS at today's offsets, then XOUT .. TAIL with one layer's slots, oneshot's
# injection and staging words, the rows scratch and h1's h buffer, all after the broadcast span.
low, low_bytes = fl._regions([
    ("MAILBOX", 64), ("STAMP_OFF", 128 * fl.MAX_STEPS), ("XIN_OFF", 8 * 2048), ("GAMMA_OFF", 8 * 4096), ("ONES_OFF", 2048),
    ("MASK_OFF", 4096), ("X12_OFF", 16 * 5696), ("X3_OFF", 8 * 3456), ("X4_OFF", 8 * 10240), ("Z_OFF", 10240),
    ("GU_OFF", 4 * 14080), ("SCIN_OFF", 4096), ("SVEC_OFF", 8192), ("IDS_OFF", 64)])
check(all(low[k] == fl.HUB[k] for k in low), "route hub, low part: MAILBOX .. IDS at today's offsets")
high, high_bytes = fl._regions([
    ("XOUT_OFF", 2 * 8192), ("KEPT_OFF", 2 * 64), ("TOP_OFF", 5 * 128), ("ATTN_OFF", 2 * 2048), ("BLKA_OFF", 2 * 2048),
    ("XMID_OFF", 2 * 8192), ("SUMS_OFF", 4 * fl.MAX_STEPS), ("TAIL", 4096), ("INJA_OFF", 64), ("INJB_OFF", 64), ("STAGE_OFF", 100 * 64),
    ("RH_ROWS", gdn_rows.RH_ROWS_BYTES), ("HCAT", HCAT)])
check(low_bytes <= B0, f"route hub, low part {kb(low_bytes)} B ends before the span ({kb(B0 - low_bytes)} spare)")
check(QH_RING + high_bytes <= HUB_RANGE, f"route hub, high part {kb(high_bytes)} B from {kb(QH_RING)} fits "
      f"({kb(HUB_RANGE - QH_RING - high_bytes)} spare)")
hub2_local = H["PART"] + (H["RING"] - H["WIN0"])  # header, parameters, gated exchange; windows, landing area, scratch ring
check(hub2_local <= B0, f"QSA rows hub: {kb(hub2_local)} B (header .. XG, windows, TMP, SCR) before the span with PART "
      f"({kb(part)} B) a buffer and RAW in DRAM ({kb(B0 - hub2_local)} spare)")
for R in ROWS:
    act_r = R * fl.ACT_BYTES + gdn_rows.UNION_BYTES
    v = 10 * fl.N_SEL * R * bfp.BFP4_TILE_BYTES
    at = QH_RING - act_r  # the activation rows sit at the span's top
    check(at >= B0 + 640 and v <= B0, f"R = {R}: activation rows {kb(act_r)} B at [{kb(at)}, {kb(QH_RING)}) clear S's control words "
          f"[{kb(B0)}, {kb(B0 + 640)}); V {kb(v)} B below the span")
trace = (B0 + S["TRACE"], B0 + S["REGION"])
print(f"  [move] S's stamps (TRACE) at [{kb(trace[0])}, {kb(trace[1])}) lie under the activation rows at every R: they move next to "
      f"S's control words, below {kb(QH_RING - (2 * fl.ACT_BYTES + gdn_rows.UNION_BYTES))}")
print(f"  the activation rows at R_MAX = {R_MAX} would need {kb(R_MAX * fl.ACT_BYTES + gdn_rows.UNION_BYTES)} B of the span's "
      f"{kb(QH_RING - B0)}")

print("\n== What lands on each core kind's hub range in P_R")
for kind, local in (("CTRL, route hubs 1 .. R-1, fabric core", f"[0, {kb(low_bytes)}) and [{kb(QH_RING)}, {kb(QH_RING + high_bytes)})"),
                    ("QSA hub (sender of S; inside the route's rectangles)", f"[0, {kb(hub2_local)}) and the rings"),
                    ("streamers", f"V [0, {kb(10 * fl.N_SEL * 5 * bfp.BFP4_TILE_BYTES)}) at five rows"),
                    ("head cores, helpers, idle cores", "nothing")):
    print(f"  {kind}: local {local}; broadcasts into the span only")

print("\n== Cores a launch at R rows (110: 40 streamers, CTRL, the QSA hub, then R - 1 hubs and the fabric core, heads, helpers)")
print("| R | split | head cores | route hubs + fabric | helpers (at most 40) | idle | helpers with the aggregators on helpers |")
print("|---:|---:|---:|---:|---:|---:|---:|")
for R in (1,) + ROWS:
    for split in ((2,) if R == 1 else (4, 2)):
        heads = 24 * split // 2
        other = CORES - STREAMERS - 2 - heads - (R if R > 1 else 0)
        helpers = min(40, other)
        agg = "" if R == 1 else f"{helpers - max(0, R - (other - helpers))}"
        print(f"| {R} | {split} | {heads} | {R if R > 1 else 0} | {helpers} | {other - helpers} | {agg} |")
print("  The QSA aggregators (one core a row) cost no core on the head cores, which are idle in a QSA launch: their block (1,592 B of"
      " BRISC code, build.py) joins the head kernel.  On helpers they take R of them (idle cores first).")

print("\n== Code a core in P_R at five rows (bytes; sums of the RISCs' binaries the lanes measured)")
code = {
    "streamer and helper: the union streamer kernel at five rows (rows_program/build.py on the mock)": 54_032,
    "route hub, x4, w2, turn, h1 (REDUCE.md 6)": 24_080 + 1_860 + 15_388 + 12_276 + 9_660,
    "head core, GdnHeadRows (NOTES 30) with the QSA aggregator block (build.py)": 50_500 + 1_592,
    "QSA rows hub (QSA_ROWS.md)": 51_900,
    "fabric core, x4 (REDUCE.md 6)": 4_036 + 3_944,
}
for kind, n in code.items():
    check(n <= CODE_LIMIT, f"{kind}: {kb(n)} ({kb(CODE_LIMIT - n)} under {kb(CODE_LIMIT)})")

print(f"\n{len(fails)} check(s) failed" if fails else "\nevery check holds")
sys.exit(1 if fails else 0)
