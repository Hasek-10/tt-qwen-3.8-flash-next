# Rows in one tile: the fixed phases at R rows

This note covers the MTP verify pass's fixed phases: how RouteStreamer's rows mode applies a weight tile once for every row,
how the rows get into one 8x32 tile, what the chips measured, and what is built in this lane. The code is behind a
compile-time switch. The chip runs that decide the next step are in section 7.

## 1. The problem

In the rows mode (NOTES 29b, R1), a fixed unit applies each weight tile with `matmul_block(..., rt_dim = R, kt_dim = STR)`.
That call unpacks R separate 1x32 bf16 activation tiles, one for each row, spaced STR = 354 tiles apart. The weight tile is
unpacked once, but each row costs its own multiply: four MVMULs for each fidelity phase of each row.

An in0 tile with fewer than 16 rows takes the partial-face path in `llk_math_matmul.h`. That path issues the same four
MVMULs for each fidelity phase whether the tile has one row or eight, because one MVMUL takes eight rows of source B. So one
8x32 in0 tile holding rows 0 to R-1 costs what one row costs today. Each row's sums come from that row's own source-B lanes,
so a row's result in an 8x32 tile is bit-equal to its result in a 1x32 tile (section 3 confirms both on the chips).

The obstacle is the layout. The hubs multicast each row's activation as one contiguous region of 1x32 tiles. Row r's K tile
t is at `act + (r * STR + t) * 64`. An 8x32 tile needs those R rows side by side: rows 0 to 7 of values 0 to 15 (32 bytes a
row), then the same rows for values 16 to 31, 256 bytes further on.

On the chips at five rows without the switch, hub 0's step is 266.0 us against 67.0 us at one row. The fixed phases' share
of the growth is GRD in +20.3 us, z in (the GRU) +19.5 us, router in +15.7 us and u out +2.5 us (run
`runs/rowtileq-20261220T203722Z/base5.txt`).

## 2. Which phases use which K tiles (per streamer, one step)

There are S = 40 streamers: 8 banks of 5. The plans come from `layer.fixed_plan`, `oneshot.proj_plan` and `oneshot.tail_plan`.

| Phase | Units on a streamer | K tiles (activation part) | Weight tiles | Outputs per unit |
|---|---|---|---|---|
| u out (pre, GDN launch) | 2 | 50 of the gated rows (chip slice d, tiles 48d on) | 100 | 1 |
| GRD (each gated-residual pair) | 1 (2 on 4 streamers: 44 units) | 20 of ACT_U (bank b's slice) | 20 (40) | 1 |
| GRU / z (each pair) | 1 of 2 outputs at R <= 4; 2 of 1 output at R = 5 | 10 of ACT_LR | 20 | 2 (1) |
| RTR (router) | 1 on 17 streamers | 20 of ACT_BLK | 20 | 1 |
| SHG (shared gate-up) | 1 | 20 of ACT_H (chip c's slice) | 20 | 1 |
| SHD (shared down) | 1 of 2 outputs | 5 of ACT_HP | 10 | 2 (runs in the experts' pass on 1x32 tiles) |
| Experts W01, W2 | the union's | each row's own h, h' | ~ | ~ (each row has its own experts: 1x32 tiles) |
| Tail GRD, GRU | as GRD and GRU | as GRD and GRU | as GRD and GRU | as GRD and GRU |
| Fused projection (tail 3) | 3 or 4 (130 over 40) | the same 80 of ACT_H for every unit | 240 to 320 | 1 |

In most phases a K tile feeds one weight tile. Only the GRU at R <= 4 (two outputs) and the fused projection (3 or 4 units
over the same 80 K tiles) use a K tile more than once. Any per-K-tile cost on the unpack thread is therefore paid once for each
weight tile in almost every phase.

## 3. What the chips measured

`rowtile_probe.py` on one core of each chip (run `runs/rowtileq-20261220T203722Z`, `tile.txt` and `rowtile.json`): **PASS**.
On all four chips, for bf8 and bfp4 weights, the GRD and projection cases and R = 2, 3 and 5, every row of today's rows mode
(mode 0), of host-laid 8x32 tiles (mode 1) and of 8x32 tiles staged by the unpack thread (mode 2) is bit-equal to the one-row
matmul on that row, and the 1x32 to 8x32 to 1x32 round trip is exact.

Time for each weight tile (median iteration, ns), bf8 at HiFi4:

| Case | Rows | One row | Mode 0 (rt_dim R) | Mode 1 (8x32) | Mode 2 (TRISC0 staging) | Staging alone, a K tile |
|---|---|---|---|---|---|---|
| grd (kt 20, 8 units, K tiles not shared) | 2 | 43.4 | 83.9 | 45.0 | 124.0 | 96.5 |
| | 3 | 43.4 | 120.0 | 45.0 | 165.6 | 139.7 |
| | 5 | 43.4 | 199.5 | 45.0 | 250.4 | 221.7 |
| proj (kt 80, 4 units sharing each K tile) | 2 | 42.5 | 82.6 | 44.0 | 64.0 | 90.7 |
| | 3 | 42.5 | 118.3 | 44.0 | 74.7 | 133.3 |
| | 5 | 42.5 | 197.1 | 44.0 | 95.7 | 215.0 |

bfp4 at HiFi3 has the same shape (grd at five rows: one row 32.4, mode 0 155.0, mode 1 34.0, mode 2 248.9).

Three conclusions follow:

- The 8x32 multiply costs what one row costs (45.0 against 43.4 ns). Mode 0 costs R times one row.
- Staging by TRISC0 costs about 44 ns a row for each K tile. It is on the unpack thread's critical path, so it loses wherever a
  K tile feeds one weight tile (GRD, router, gate-up, u out, the GRU at R = 5) and wins only where several outputs share a
  staged K tile (the projection).
- The rows therefore have to reach the 8x32 tile with no per-row work on TRISC0's RISC-V. The route with TRISC0 staging
  (`rt-*.txt` in the same run) was bit-equal at 2, 3 and 5 rows; at five rows its step was 255.7 us against 266.0 without
  the switch, with GRD in down (14.3 against 22.7 us) and the router and its logits up (19.2 and 22.1 against 17.5 and 9.1).

**The gather (section 4) on the chips** (run `runs/rowtileg-20261220T212316Z`): `rowtile_probe.py` **PASS**, mode 3 bit-equal
to the one-row matmul everywhere and its round trips exact. A weight tile, mode 1 against mode 3 (ns): bf8 grd 45.0 / 43.0 at
two rows, 45.0 / 44.2 at three, 45.0 / 59.4 at five; bf8 proj at five rows 44.0 / 58.9; bfp4 at five rows grd 34.0 / 50.3 and
proj 32.9 / 49.9. The gather is free at two and three rows and costs about 15 ns a weight tile at five, where its 2R + 5
source-B instructions become the unpack thread's bound. The route with the gather (`route_rows_probe.py --row-tile`) is
bit-equal at 2, 3 and 5 rows. At five rows hub 0's segments with the gather and without (us): u out 19.1 / 13.6, GRD in
8.8 / 22.7, z in 16.8 / 21.8, router in 17.4 / 17.5, X3 9.1 / 4.1, logits 34.4 / 9.1, ids out 6.4 / 30.8, X4 6.2 / 17.5.

**Reading the probe's step.** `--time` prints the slowest chip's step (hub 0's first stamp to its last on that chip, through
chip 0's clock rate) beside chip 0's segments. At one row chip 0's segments sum to 58.0 us in every run, and the printed step
is about 68 or about 84 us; the difference is on another chip. Today's one-row build shows both levels in runs of other
lanes, in separate processes and within one (`runs/reduceq-20261220T213713Z/base-5`: launches 1 to 7 at 66 to 68 us, 8 to 10
at 84 to 91), and in a process at the higher level the first timed launch, which follows a short gap instead of the 0.2 s
clock measurement, is at the lower one. So a step from one process against a step from another compares that offset too, at
one row and at R rows. `--alternate` (sections 5 and 7) times the switch on and off in one process, gives every chip's step by
its own clock, and places each chip's start on the host's clock.

## 4. The unpacker gathers the rows

**Unpacker 1 can do it, as a sequence of short unpacks, not as a tileize.** The matmul's in0 goes to source B through unpacker
1 (SrcOrder::Reverse). The analysis below uses tt-llk's Blackhole unpack code (`llk_unpack_AB_matmul.h`,
`cunpack_common.h`, `llk_unpack_common.h`, `ckernel_ops.h`), the register map (`cfg_defines.h`), and the UNPACR functional
model in tt-isa-documentation (`TensixTile/TensixCoprocessor/UNPACR_Regular.md`, `SETADCXY.md`, `SETADCZW.md`,
`SETADCXX.md`, `SrcASrcB.md`).

**Why not tileize.** Tileize mode (`Tileize_mode`, a row stride in `Shift_amount`) is available on unpacker 1 too, but on
Blackhole it reads `UnpackRowWidth` values before each stride, which is 32 for 16-bit formats. A bf16 row's 32 values then go
to two consecutive source-B rows (values 0-15, then 16-31). The partial-face matmul needs face 0's rows in source-B rows 0-7
and face 1's in rows 16-23, so tileize would interleave the faces. It also needs a 16-byte aligned start and always reads at
x4.

**How the addressing works.** An uncompressed UNPACR reads `X end + 1 - X` values starting at value
`((Z * YDim + Y) * XDim + X)` after its base address. Z comes from channel 0 of the unpack thread's address counters, X and Y
from the same channel, and XDim and YDim from the tile descriptor (YDim is 8 bits). It writes them from byte
`ch1 Y * Ystride + ch1 Z * Zstride` of source B, 16 values to a row. The gather uses this as follows:

- **Input.** XDim is 16 and YDim is 2 STR / ZINC, where ZINC is the smallest Z step (1, 2 or 3; an UNPACR steps a counter by 3
  at most) that keeps YDim within 8 bits. Each row's UNPACR steps ch0 Z by ZINC, so row r (Z = ZINC r) starts 2 STR x 16
  values on, which is STR tiles. Y = 1 selects the face-1 half, 16 values on. For the streamers' STR = 354, ZINC is 3 and
  YDim is 236. The base is row 0's K tile, `act + 64 t`.
- **Output.** ch1 Y steps one source-B row with Ystride 32 bytes (a row of bf16 source B). ch1 Z = 1 selects face 1 through
  `configure_unpack_AB`'s Zstride of 512 bytes (16 rows). Face 0's row r lands in source-B row r and face 1's in row 16 + r,
  exactly where the LLK's partial-face unpack of an 8x32 tile puts them.
- **The run.** X is 0 and the X end is 15: 16 values, 32 bytes, from a 16-byte aligned address into one whole source-B row.

**The sequence for each weight tile** (`RowTile::Gather<STR>::matmul<R>` in `row_tile.hpp`). It follows
`_llk_unpack_AB_matmul_` for ct = rt = kt = 1 step for step, with only the source-B part replaced:

1. Wait for a free context, write the weight tile's address (SEC0) and row 0's K tile (SEC1), post UNPACK_SYNC, stall on the
   TRISC configuration writes.
2. ZEROSRC on source B, as the LLK does for a partial face. Rows R to 7 and 16 + R to 23 stay zero.
3. R UNPACRs for face 0, each stepping ch1 Y by 1 and ch0 Z by ZINC.
4. SETADCXY (ch0 Y = 1, ch1 Y = 0) and SETADCZW (ch0 Z = 0, ch1 Z = 1).
5. R UNPACRs for face 1. The last one sets data-valid and hands the bank to the math thread.
6. SETADCXY and SETADCZW back to 0, as the LLK's partial-face unpack leaves its counters.
7. The matmul init's MOP unpacks the weight tile into source A. Then the SEMGET and the context switch.

That is 2R + 5 Tensix instructions for source B, against the LLK's 4 for one 8x32 tile. The math thread runs the 8x32 in0
matmul unchanged (`matmul_block_math_dynamic_throttle` on the 8x32 CB). Nothing is written to L1, and no RISC-V loads or
stores touch the rows.

**The configuration switch.**

- `Gather::on()` sets the descriptor's XDim to 16 and YDim to 2 STR / ZINC, sets the UNP1 ch1 Ystride to 32 bytes, and sets
  the X end to 15. It runs after the 8x32 in0 matmul init, which sets the X end to 128 values.
- `Gather::x_end()` sets the X end again after any later matmul init (the sigmoid units re-init the matmul).
- `Gather::off()` sets YDim back to 1, which is `configure_unpack_AB`'s value. Every LLK unpack of source B needs it, because
  it addresses face 1 with Z. XDim stays 16, a 1x32 tile's, and `RowTile::shape` and the next matmul init reprogram XDim and
  the X end anyway.
- The Ystride stays 32. No Blackhole LLK unpack of source B steps ch1 Y (each of them steps Z only, checked over `llk_lib`),
  and the gather leaves ch1 Y at 0, so no other unpack reads it.

**The hazards in the functional model, checked.**

- Blackhole's burst and clock-gating checks for source B apply only to runs over 16 values.
- A write is lost to clock gating only with a nonzero row pointer, `SrcBGateQuarter` or `Unpack_Src_Reg_Set_Upd`. The matmul
  path uses none of them.
- The start is 16-byte aligned: the base is in 16-byte units, and the row pitch, 64 t and the face offset are multiples of 32
  bytes.
- `Unpack_limit_address` and `Unpack_fifo_size` are 0, so no address wraps.
- Z stays within 8 bits (ZINC x R is at most 24).
- An UNPACR takes its configuration when it passes the wait gate, so the RMWCIB writes in `on()` and `off()` cannot change an
  UNPACR queued ahead of them. They also stall on UNPACK1 first, as `_llk_unpack_reconfig_tile_shape_srcb_` does.

**Expected cost.** An UNPACR keeps the issuing thread for at least two cycles while it computes its input address (the ISA's
"Performance" section). The rest is a pipelined 32-byte L1 read. The gather adds 2R - 2 short UNPACRs and four counter writes
for each weight tile over mode 1: about 24 cycles at R = 5 and 12 at R = 3. Modes 1 and the one-row matmul are math-bound:
bfp4 at HiFi3 takes 3/4 of bf8 at HiFi4's time. The extra unpack work is therefore hidden as long as the unpack path stays
under the multiply. The expectation is mode 3 within a few ns of mode 1 at R = 2 and 3, and within about 10 ns at R = 5,
bfp4 being the tightest because its multiply is the shortest.

**If mode 3 is bound by the unpacker at R = 5** (well above mode 1), the remaining option is staging off the critical path: each
K tile staged once per phase by a RISC-V that is idle during the multiplies (BRISC or NCRISC), in a ring ahead of TRISC0, so that
TRISC0 issues mode 1's two unpacks. Mode 1's numbers are that option's best case. It is not built.

## 5. What is built

The switch is the define `RS_ROW_TILE` on a streamer kernel. With the define, the kernel passes two more named CT args to the
compute and one to the writer (see `b1/row_tile.py`). Without it, every build is today's, binary for binary (section 6).

- **`unified_kernels/row_tile.hpp`, `RowTile`.**
  - `shape(in0_cb, out_cb)` switches source B's tile geometry with `llk_unpack_reconfig_tile_shape_srcb` and the pack MOP with
    `llk_pack_init`. This is needed because a matmul init sets neither.
  - `Gather<STR>` (the unpack thread; an empty type on the other two compute threads): `on`, `x_end`, `off` and
    `matmul<R>(act, cb, i1)`, as described in section 4.
- **`RouteStreamer::ComputeCTArgs`** takes `act8_cb` and `out8_cb` as its last arguments, both 0 by default. With them set and
  rows > 1, the following changes:
  - The PRE, FIXED and TAIL units run `unit8`. Each weight tile is multiplied once against the 8x32 tile the unpacker gathers
    from the rows' K tile (`mm8`). A unit's outputs are 8x32 fp32 tiles on `out8_cb`, eight to a dest acquire. `act8_cb` is
    one 8x32 bf16 page that gives the matmul init in0's geometry; no tile is written to it.
  - Sigmoid runs on rows 0 to 7 when R > 4 and on rows 0 to 3 otherwise.
  - Around the experts' pass, `Gather::off` and `shape` switch source B and the packer to the 1x32 tiles, and `shape`, the
    matmul init and `Gather::on` switch back.
  - `unit8` is out of line: one copy of the unrolled gather for each sigmoid variant.
- **`RouteStreamer::WriterCTArgs`** takes `out8_cb` last, 0 by default. With it set, BRISC sends each fixed unit's output from
  one 8x32 page. Row r goes to row r's hub as two 64-byte writes: face 0's row r, then face 1's row r, which together are
  exactly that row's 1x32 fp32 tile. With bit 31 set, row r goes to the projection row's bf16 tile instead, converted in
  place as today. Each row's DONE count rises after its writes, as today. The experts' outputs and the shared down's stay
  1x32, one page for each row.
- **Kernels.** `probes/kernels/route_rows_kernel.cpp` (R3) and `fused_ops/gdn_rows/kernels/gdn_rows_streamer_kernel.cpp` (R4)
  append `RS_ROW_TILE_WRITER_ARGS` and `RS_ROW_TILE_COMPUTE_ARGS`. These macros are empty without the define. The served
  streamer kernels (layer_route, attention_route, gdn_route) do not change.
- **Host.**
  - `b1/row_tile.py` defines the switch: CBs 5 (`act8_cb`, one page of 512 bytes) and 6 (`out8_cb`, 8 pages of 1024 bytes),
    8,704 bytes a streamer, and the named args.
  - `route_rows_build.py --row-tile` and `route_rows_probe.py --row-tile` build the R-row streamers with the switch. The R4 op
    takes it as `program(..., tile8=True)`, and `gdn_rows_launch_probe.py` as `--row-tile` or a build's `tile` (b1/REDUCE.md,
    section 7).
- **`route_rows_probe.py --alternate N`** runs N rounds in one process. A round is row 0 alone, row 0 alone again after 0.2 s
  idle, then the R-row build without the switch and with it, the order turning each round. Every launch's rows are checked bit
  for bit against their one-row references, so row 0 alone after a launch with the switch is checked every round too. For
  every launch and chip it records:
  - hub 0's step and segments by that chip's own clock rate;
  - hub 0's start and end on the host's clock, from a (host, wall clock) pair a chip read just before the enqueue, and the
    enqueue's own time;
  - every row's hub stamps, in us from hub 0's start on that chip (one clock a chip);
  - with `--stamps`, each streamer stamp word's median and maximum over the streamers.

  It prints each build's medians, the launches whose slowest chip ran more than 18 us over chip 0 and where that time went, the
  switch's paired difference (on minus off, the two launches of a round), and for each build the fixed phases on chip 0: when
  each hub sent the phase's GO, when the streamers saw each row's GO, unpacked and packed the phase's last unit and raised its
  DONE, and when hub 0 had the outputs.
- **Fixed-phase stamps** (`route_streamer.hpp`, words 16 to 63 behind `RS_STAMPS`, which no served build defines): the first
  sight of each row's GO for the first four fixed phases (GRD, GRU, router, shared gate-up), each phase's last unit unpacked and
  packed, and the writer's last raise of each DONE count. The probe's stamp area grows by `PHASE_BYTES` (192) with `--stamps`.
- **The probe** (`probes/rowtile_probe.py`, `probes/kernels/rowtile_probe_kernel.cpp`) has five modes: 0 today's rows mode,
  1 host-laid 8x32 tiles, 2 TRISC0 staging, **3 the gather**, 4 the staging alone. Modes 1 to 3 make the streamer's round
  trip (1x32 tiles for a unit after the 8x32 ones, then 8x32 again; mode 3 through `Gather::off` and `Gather::on`).
- **Tests** (`test_stage3.py`, "rows in one tile"):
  - The switch's guards and arguments, and the L1 fit at 2, 3 and 5 rows.
  - The probe's host layouts.
  - `test_row_tile_gather`: it runs `Gather::matmul`'s own instruction sequence, read from `row_tile.hpp`, through the UNPACR
    model. At the streamers' pitch (ZINC 3) and at pitches that take Z steps of 1 and 2, for 2, 3, 5 and 8 rows, it checks
    that source B holds the probe's mode 1 tile and that the counters end at 0.

## 6. Numbers (mock builds)

**Switch off.** `route_rows_build.py --rows 1,2,3,5` and `gdn_rows_launch_probe.py` were built into a fresh JIT cache. For all
15 streamer builds, and the 8 hub, fabric and head builds the same run makes, `objcopy -O binary` of each RISC's ELF has the
same md5 as before the switch existed. The generated named args and defines are identical too.

**Code size per core, in bytes** (`route_rows_build.py`):

| Rows | Switch | BRISC | NCRISC | TRISC0 | TRISC1 | TRISC2 |
|---|---|---|---|---|---|---|
| 2 | off | 2092 | 2480 | 7340 | 8512 | 3728 |
| 2 | on | 3052 | 2480 | 5820 | 7304 | 3404 |
| 3 | off | 2112 | 2480 | 7280 | 8776 | 3780 |
| 3 | on | 3036 | 2480 | 5868 | 7292 | 3440 |
| 5 | off | 2076 | 2480 | 7000 | 8280 | 3512 |
| 5 | on | 3048 | 2480 | 6248 | 8668 | 3536 |

**L1 for buffers per streamer** (`route_rows_build.py`):

| Rows | Switch off | Switch on |
|---|---|---|
| 2 | 512,000 | 520,704 |
| 3 | 569,600 | 578,304 |
| 5 | 684,800 | 693,504 |

The R4 launch at five rows has 58,240 bytes left a streamer, so it would have 49,536 left with the switch. The hubs and the
fabric core are unchanged.

The R3 probe with `--row-tile` builds and allocates at 2, 3 and 5 rows, with `--alternate 2 --stamps` both R-row builds. The
alternate mode's bookkeeping and printing ran end to end against fake device calls. The rowtile probe builds every launch of
every mode. The full off-chip suite passes: 741 passed, 3 skipped.

## 7. Chip runs

Run these with the board free (the 256K server down and no other job holding the device), from the lane, in the
environment of `tmp/rowtileq3.fish`. The probe does not reset the board. Exit 3, or a timeout, means a launch did not come
back: reset the board before the next run.

```fish
source ~/flash-next-persistent/env.fish
set -g W $PD/wt/rowtile
set -g top $PD/runs/rowtilea-(date -u +%Y%m%dT%H%M%SZ)
mkdir -p $top
set -gx TT_METAL_HOME $W
set -gx R $W
set -gx PYTHONPATH $W:$W/ttnn:$W/tools
set -gx TT_METAL_CACHE $PD/jit-cache-rowtile-chip
set -gx TT_MESH_GRAPH_DESC_PATH $W/models/demos/blackhole/qwen38_flash_next/tools/qb2_p300_1x4_line_mesh_graph_descriptor.textproto
set -x QWEN38_CHECKPOINT /data/Qwen3.8-Flash-Next
set -l P $W/models/demos/blackhole/qwen38_flash_next/persistent/b1/probes
cd $W
# The switch on and off in one process at 5, 3 and 2 rows: every launch bit for bit, every chip timed by its own clock
for t in 50,17,3,30,44 50,17,3 50,17
    timeout --signal=TERM --kill-after=15 900 $PY -I $P/route_rows_probe.py --rows-of $t --layer 2 --repeats 2 \
        --alternate 10 --stamps --row-tile --out $top/alt-$t > $top/alt-$t.txt 2>&1; echo "alt-$t rc $status"
end
grep -h "PROBE alt\|PROBE PASS\|PROBE FAIL" $top/alt-*.txt
```

What the output decides:

1. **Correctness.** `PROBE PASS` (exit 0) and "every launch's rows equal to their references": both R-row builds and row 0
   alone after each of them, ten rounds, are bit-equal to the one-row launches.
2. **The one-row offset.** `PROBE alt 1 row` and `PROBE alt 1 row after idle` list, launch by launch, how far the slowest chip's
   step is over chip 0's; chip 0's own step should stay at 58 us. A `long launches` line gives each chip's hub 0 start and end
   on the host's clock (us after the enqueue call) and the segment of the slowest chip that holds the extra time. A chip that
   starts that much later than the others, with the other chips' X12 holding the wait, is a launch skew. The same start with
   the time inside one chip's segments is that chip's own. The chip clock rates before and after rule out the timer, and the
   short and idle launches show whether a 0.2 s gap decides it.
3. **The switch's saving.** `PROBE alt switch on minus off` is the same-process difference, round by round: chip 0's step, and
   the step from the last chip's start to the last chip's end, which no launch skew enters.
4. **Five rows after GRD.** The `PROBE alt off|on <phase>` lines give, for GRD, the GRU, the router and the shared gate-up, when
   each row's hub sent the phase's GO, when the streamers saw each row's GO (median and last), when the last unit was unpacked
   and packed and its DONE raised, and when hub 0 had the outputs. A phase that waits on its last row's GO is the hubs' (and the
   fabric core's) time. A phase whose last unit ends late is the streamers' compute. A DONE raised long after the pack is the
   writes. For logits, hub 0's X3 stamp, the streamers' first sight of row 0's shared gate-up GO (sent after hub 0's
   multicast of h and before its wait for the logits) and hub 0's logits stamp separate the multicast from the hub's own sum.

## 8. Risks and open items

- **The gather rests on the UNPACR functional model** for unpacker 1's uncompressed addressing (XDim, YDim and Z in the input
  address, ch1 Y and Z with their strides in the output address). The model's Blackhole-specific notes are honored
  (section 4), the off-chip test runs the header's exact instruction sequence through the model, and the four chips agree
  (section 3).
- **The state left behind.** The UNP1 ch1 Ystride stays 32 after `Gather::off`, and after the launch: `configure_unpack_AB`
  does not set it, so the next launch on those cores starts with it. Every Blackhole LLK unpack of source B leaves ch1 Y at 0,
  so it does not read the stride, and `--alternate` checks row 0 alone after every launch with the switch. A future source-B
  unpack that steps ch1 Y would see 32. YDim must be 1 for every LLK unpack: `off` runs before the experts, the next launch's
  `configure_unpack_AB` writes the whole descriptor, and the test keeps every call of the switch inside its compile-time
  branches.
- **Unpack throughput at R = 5.** The gather's 2R + 5 source-B instructions a weight tile make the unpacker the bound at five
  rows: about 15 ns over the 8x32 multiply a weight tile, for bf8 and bfp4 alike (section 3).
- **Not yet done:**
  - The GRU's split into two one-output units at R = 5 is no longer needed with 8x32 outputs (both fit in dest). Dropping it
    saves a dest acquire, a sigmoid init and a matmul init a step; the gathers stay one a weight tile, because `unit8`
    gathers a K tile again for each output.
  - The shared down stays on 1x32 tiles.
