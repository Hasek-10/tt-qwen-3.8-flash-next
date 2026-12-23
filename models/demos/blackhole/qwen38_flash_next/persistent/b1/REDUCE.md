# The route at R rows, stages S2 and S3: shorter steps without changing a sum

Stage S2 of the rows-first decode (NOTES 30) shortens the route's step at several rows without changing any sum. All of it
sits behind one compile-time switch, the define `ROUTE_REDUCE` (`unified_kernels/route_reduce.hpp`, host helper
`b1/route_reduce.py`). Its value is a mask of ten bits. A launch at several rows gives the define to all three kernels of its
route: the streamers', the hubs' and the fabric core's. Without the define every existing build compiles to the same binaries
as before (section 6). The chip probe `probes/route_rows_probe.py` checks every row of every launch against that row's one-row
launch, bit for bit, and its `--alternate N --builds ...` mode times several builds against each other in one process.

Stage S3 is a GDN layer's launch at R rows (`fused_ops/gdn_rows`, stage R4) with the route's switches (the rows in one tile and
`ROUTE_REDUCE`) and the tuned rows head (GdnHeadRows, `gdn_rows/head_rows.py`). Section 7 describes it, and its probe
`probes/gdn_rows_launch_probe.py` gets the same in-process comparison over the head forms and the route's switches.

The rows program (stage S5, b1/ROWS_PROGRAM.md) needs four options of that launch: the union's CB ids, split links, V in the
hub range and GdnHeadRows' conv history from the ring's slots. Section 11 describes them, with their probe and chip commands.
Section 12 keeps the one-row streamer's compute on its served binaries (P_1's identity), section 13 puts the rows' W buffer at
the route's own W id, and section 14 gives the route hubs the rows program's region layout (ROUTE_HUB_REBASE). Section 15 is a
single issuer for the rows' multicasts (`RR_ONE`), and section 16 accounts for the 120 us that a five-row GDN launch costs over
one row, with each cut's L1. Section 17 accounts for the five-row launch with `RR_ONE` by event, and section 18 has hub 0 issue
the other rows' parts in groups (`RR_GROUP`, measured without gain and kept off). Section 19 adds finer hub stamps
(`ROUTE_HUB_FINE`), and section 20 moves the fabric core's words above the one-row QSA launch's region (`RF_BASE`). Section 21
reads hub 0's issue time from those stamps and ranks the cuts by estimate, and section 22 builds three of them: `RR_JOIN`,
`RR_LINK` and one multicast rectangle (`rect`). Section 23 gives the served one-row launches the same rectangle
(`OneShot.one_rect`) and counts every multicast of the one-row step that goes to more than one rectangle. Section 24 estimates
a second issuer on hub 0 from the chip's stamps, and section 25 accounts for the kept five-row launch against its floor.
Section 26 builds the second issuer (`RR_TWO`): hub 0's NCRISC sends half of the other rows' parts on NoC 0. It also counts
each program's kernel-config buffer, which a build with `two` and the finer stamps overflows.

## 1. Where the five-row step goes

All figures are chip runs of the R3 probe (layer 2, tokens 50,17,3,30,44), in us on chip 0's clock. Each comparison below is
within one process, judged by chip 0's step or by the last chip's start to the last chip's end. The chips start up to about
20 us apart (the host starts chip 3 first), and chip 3 absorbs that skew in its X12 wait, so its own step is longer.

**One row** takes 58.5 us on chip 0, every launch. **Five rows** take 139.4 us with the kept build (section 2): the rows in one
tile, `x4`, `w2`, `turn` and `h1`. The timeline below is chip 0's with the rows in one tile alone (222.1 us), in us from hub 0's
start, with the one-row segment for comparison. It is the measurement that the kept bits answer:

| Phase | Five rows | One row | What sets it |
|---|---|---:|---|
| u, then the streamers' GRD | GOs seen 15.3-21.0; DONE 0 at 29.1 | 13.6 | five rows of GRD after the last row's GO |
| low rank, then GRU | GOs seen 37.5-40.3; z at 49.6 | 4.9 | five rows of GRU |
| block, then the router | hub 0's block out 1.5 us after z, hubs 1-4 5 to 11 us after; router in 65.5 | 3.3 | **the hubs' concurrent multicasts** |
| X3 exchange | 78.4-80.3 | 5.2 | the slowest chip's router phase |
| h, then the shared gate and up | the rows' h GOs seen 94.9-105.8 (15 to 26 us after their X3); unpacked at 121.8 | 2.4 | **the hubs' concurrent multicasts**, then five rows |
| union | hub 0's ids out 126.5, 17 us after the last row's ten (109.2) | 4.7 | the last ten, then hub 0's merge and multicast |
| experts | union read 127.7; W01 done 170.0; W2 all in 188.8; experts end 211.1 | 20 | DRAM: 45 union experts at 1.36 us each |
| X4 and residual | 221.1, 222.1 | 4.0 | the other chips' partials |

Two of these phases are the hubs' multicasts, not compute or DRAM. Each hub multicasts its row's part of a phase and its
row's GO to the same two rectangles of streamers. These multicasts are path-reserved, and issued at the same time they hold
each other up (NOTES 8q measured 40 to 50 us a step at five rows in the multi-row harness). At one row h takes 2.4 us. At five
rows each hub's four h multicasts take 15 to 26 us, and the streamers start the shared gate and up only when the last row's h
is in. In the block phase, hub 0 multicasts first and takes 1.5 us, as at one row, while hubs 1 to 4 take 5 to 11.

**The floor.** The experts read 17,280 bytes per streamer for each union expert, at 12.73 GB/s, so 1.36 us each: 13.6 us at
one row, 61 us for the 45 experts of five rows. One row plus the union's extra expert DRAM is about 105 us at five rows, so the
kept build is about 34 us above it.

## 2. Decisions

Chip runs of the merged lane (`runs/s2alt-20261220T223824Z`), every launch of every build bit-equal, chip 0's step medians
within one process. Five rows, one process: off 247.4, rows in one tile 225.2, `tile+w2` 211.0, `tile+x4+w2` 201.2,
`tile+union+x4+w2` 223.3. Against `tile+x4+w2` in one process a row count:

| Rows | `tile+x4+w2` | `+turn` | `+h1` | `+turn+h1` (kept) | A further row (kept) |
|---:|---:|---:|---:|---:|---:|
| 1 | 58.5 (today's build) | | | | |
| 2 | 85.4 | | | 77.6 (-7.7 paired) | 19.1 |
| 3 | 121.6 | | | 98.6 (-22.6) | 20.0 |
| 5 | 197.7 | 150.1 (-48.3) | 174.4 (-25.7) | **139.4** (-58.9; min 138.2, max 142.0; last start to last end 141.6) | 20.2 |

| Bit | What it removed (five rows) | Kept |
|---|---|---|
| `w2` | the experts' W2 tail, 36.2 -> 18.7 us on every chip | **yes** |
| `x4` | about 10 us on chip 0 on top of the rows in one tile and `w2` (211.0 -> 201.2) | **yes** |
| `union` | nothing: the wait for the last row's ten moves from hub 0 to the streamers (201.2 -> 223.3) | **no** |
| `turn` | the hubs' contention in the block and h phases: -48.3 us | **yes** |
| `h1` | three of each hub's four h multicasts a rectangle: -25.7 alone, -10.6 on top of `turn` | **yes** |

The kept build is the rows in one tile with `ROUTE_REDUCE` 30 (`x4,w2,turn,h1`), in the route probe's builds
`tile+x4+w2+turn+h1`. A further row costs about 20 us at every row count.

**The fix for the hubs' contention: turns, and h in one multicast.** The hubs take turns (`turn`): a hub's event, which is one
phase's multicasts and its GO, waits until the hub of the row before has had its own event acknowledged by every core. One hub
multicasts at a time, in row order. That is the order in which the rows' inputs arrive (the fabric core hands X3 and X12 to the
rows in order, and the rows' gate and up land 7.3 us apart), so a hub rarely waits for one that is not yet ready. Hub 0 never
waits. Each hub also multicasts h once (`h1`): it copies the four chips' 1,280-byte block outputs side by side in its own L1
first, then sends 5,120 bytes in one multicast per rectangle instead of four. Both are hub-only changes. The streamers receive
the same bytes at the same addresses, so no sum changes and nothing in the streamers' kernel changes.

**Options not taken.**
- *One multicast for all rows from one core.* The multi-row harness gained another 29 us from that (NOTES 8r), but it needs
  each phase's rows side by side in the activation region. Here a row's region holds all its phases, so one multicast per
  phase for all rows means a new activation layout, which is the streamers' addressing (the rows-in-one-tile lane's domain).
  A single issuer that sends the rows' parts back to back without the layout change avoids the turns' acknowledgement
  round trips (`RR_ONE`, section 15).
- *The second fabric link.* It gained 3 to 5 us only once the contention was gone (8q) and lost time before that (8p).
- *The union on the streamers.* Measured: no gain (above).

## 3. What is built

The bits of `ROUTE_REDUCE` (`route_reduce.hpp`; `b1/route_reduce.py` parses `all`, a comma list of the names, or the number):

| Bit | Name | Streamer (route_streamer.hpp) | Hub (gen_hubs.py, route_hub.hpp) | Fabric core (route_fabric.hpp) |
|---:|---|---|---|---|
| 1 | `RR_UNION` | The reader waits for every row's ids GO (`go + r * rr_row_bytes`), merges the rows' tens into the union area, then raises the area's ready word (`RR_READY`, byte 240) to the step plus one. The compute waits for that word instead of hub 0's GO. | The ids phase takes the one-row branch on every hub: its ten to its row's ids words, then its GO. | unchanged |
| 2 | `RR_X4` | unchanged | `rows_handoff` writes descriptor word 3: a quarter of the payload for X4, else 0. | For a descriptor with a slice, each RISC sends each chip only that chip's slice, at its offset, in one unicast packet that raises the hub's counter by the whole payload's packet count. |
| 4 | `RR_W2` | Compute: each W2 place waits only for its own unit, and the columns run rows-major (c = 2 r + o). Writer: the W2 outputs go rows-major too, each row's DONE after its last. | unchanged | unchanged |
| 8 | `RR_TURN` | unchanged | `mc()` takes the hub's turn at an event's first multicast (`turn_take`); `mc_go()` passes it after the event's GO (`turn_pass`: a write barrier, then an increment of the next row's hub's `RH_TURN` word). Hub r waits for k passes at its k-th event. Three runtime args follow the row's six: the next row's hub (NOC x, y) and the rows. The hub clears `RH_TURN` at its end. | unchanged |
| 16 | `RR_H1` | unchanged | `h_cat` copies the first 1,280 bytes of each chip's X3 slot to `RH_HCAT` (this core's own NoC writes, then a barrier), and one `mc` sends the 5,120 bytes to `ACT_H`, for the step's h and the projection's. The hubs' region is 5,120 bytes longer (`route_reduce.hub_bytes`). | unchanged |
| 32 | `RR_ONE` | unchanged | Hub 0 multicasts every row's events (section 15): hub r hands an event's bytes to its slot in hub 0's staging buffer (CB 18) and raises its count there, and hub 0 multicasts them with row r's GO. Not with `RR_TURN`, and outside `RR_ALL`. | unchanged |
| 64 | `RR_GROUP` | unchanged | With `RR_ONE` only: hub 0 issues the other rows' parts of an event in groups, every row whose part has come, behind one flush (section 18). Outside `RR_ALL`. | unchanged |
| 128 | `RR_JOIN` | unchanged | With `RR_ONE` only: hub 0 records a row's pieces of an event joined where a piece's destination continues the one before, so a row's PRE goes in one multicast a rectangle, not four (section 22). Outside `RR_ALL`. | unchanged |
| 256 | `RR_LINK` | unchanged | With `RR_ONE` only, not with `RR_GROUP`: hub 0 sends a row's bytes to each rectangle linked, flushes, then sends the row's GO to it (section 22). Outside `RR_ALL`. | unchanged |

The route-only launch (`route_rows_probe.py`, `route_rows_build.py`, `route_rows_hubs.py`) and the GDN layer's launch
(`fused_ops/gdn_rows`, section 7) both pass the switch.

**Events and turns.** Every hub has the same events in the same order: the output projection's input, u, low rank, block, h,
the ids with `RR_UNION`, the two h' slabs, and the tail's u, low rank and h. The union that hub 0 alone multicasts without
`RR_UNION` passes `turn = false` and is no event. The semaphore GOs (the reads hold's prefetch, the projection) and the
launch's last GO open no event, so they pass nothing; hub 0's reads hold, which the other rows' hubs do not run, is one of
them. Because hub r's last event waited for all of hub r - 1's passes, no increment arrives after the hub clears its word, and
the next launch starts from zero. The turns only order the multicasts; the data still moves under today's GO words and DONE
counts, so a turn cannot change what a streamer reads.

## 4. Numerics

No bit changes a sum's operands or their order. A W2 column still sums its row's ten places in place order, five K tiles
each, then the shared down's five. The union words are hub 0's, word for word. X4's slices deliver the same bytes to the same
addresses, and the hubs' arrival counts are today's. `turn` changes only when a hub multicasts, and `h1` delivers the same
5,120 bytes to the same addresses in one write. The chip probes check every launch of every build against the rows' one-row
launches, bit for bit.

## 5. The route probe

`route_rows_probe.py` takes:
- `--reduce MASK` for the R-row build (the one-row reference is always today's build);
- `--all-hubs` with `--time`, for every row's hub stamps on every chip;
- `--stamps`, for the streamers' stamps (words 0 to 13 for the experts, 16 to 63 for the fixed phases);
- `--alternate N --builds LIST`, which runs N rounds in one process. Each round has a launch of row 0 alone, the same after
  0.2 s idle, and then each R-row build once, with the build order rotating by one each round. A build is its switches joined
  by `+`: `off`, `tile` (the rows in one tile), and stage S2's names (`union`, `x4`, `w2`, `turn`, `h1`, `one`, `group`, `join`, `link`, `all`) or a mask,
  for example `off,tile,tile+w2,tile+x4+w2+turn+h1`. The probe prints each build's medians on every chip, each build's paired
  difference from the first build, every row's hub stamps, and with `--stamps` the streamers' phases. Without `--builds`, the
  two builds are `--reduce`'s without and with `--row-tile`.

The mock builds `route_rows_build.py` and `route_rows_hubs.py` take `--reduce` too (the latter passes the turn arguments, the
longer region and `one`'s staging buffer).

## 6. Builds

**Switch off.** Every build the lane could touch was built on the mock cluster into a fresh JIT cache, from the merge of
offchip/gdnhead (386c210cc1) and from this lane with stage S3: `route_rows_build.py` at 1, 2, 3 and 5 rows and at 2, 3 and 5
with `--row-tile`; `route_rows_hubs.py` at 2, 3 and 5; `gdn_rows_launch_probe.py` with GdnRowsHead at 2, 3 and 5 rows,
GdnHeadRows at split 2 and 4, split 4 with the fused carry, lean gates and sender gates at 2, 3 and 5 rows, split 2 with them,
split 4 with reader writes and prefix depth 3, and split 4 with its stamps; `route_rows_probe.py` at 2, 3 and 5 rows with and
without `--row-tile`; and `mock_hubs.py`. All 227 kernel builds have the same generated arguments and defines, and the same md5
of `objcopy -O binary` on every RISC; the probes' reports (cores, L1) are line for line the same. The GDN probe runs through a
wrapper that keeps every build in the cache (its own runs clear its kernels between builds to report their sizes).

**Switch on.** On the mock cluster the route-only launch compiles and allocates with every mask at 2, 3 and 5 rows. The GDN
launch does too: at five rows with GdnRowsHead and every bit alone, `all`, and the rows in one tile with `all`, and with split 4,
split 2, and split 4 with every variant, each with the rows in one tile and `all`; at 2, 3 and 5 rows every build of section 8
(the kept build at split 4 as the command line's R-row build, and its comparisons); split 2 with the rows in one tile and
`all` at five rows; and GdnRowsHead with them at two rows.

**Code size per core, in bytes** (mock builds):

| Core | Rows | Switch | BRISC | NCRISC | TRISC0 | TRISC1 | TRISC2 |
|---|---|---|---:|---:|---:|---:|---:|
| streamer (route only) | 5 | off | 2076 | 2480 | 7000 | 8280 | 3512 |
| streamer (route only) | 5 | union,x4,w2 | 2508 | 3308 | 7040 | 8276 | 3452 |
| streamer (route only), rows in one tile | 5 | off | 3048 | 2480 | 6248 | 8668 | 3536 |
| streamer (route only), rows in one tile | 5 | union,x4,w2 | 3560 | 3308 | 6296 | 8672 | 3516 |
| streamer (GDN launch) | 5 | off | 2108 | 2488 | 7000 | 8280 | 3512 |
| streamer (GDN launch), rows in one tile | 5 | x4,w2,turn,h1 | 3612 | 2488 | 6272 | 8668 | 3536 |
| hub | 2 | off | 23140 | 1860 | 15388 | 12276 | 9660 |
| hub | 2 | turn | 23556 | 1860 | 15388 | 12276 | 9660 |
| hub | 2 | all | 23184 | 1860 | 15388 | 12276 | 9660 |
| hub | 5 | off | 23084 | 1860 | 15388 | 12276 | 9660 |
| hub | 5 | x4,w2,turn,h1 | 24080 | 1860 | 15388 | 12276 | 9660 |
| fabric core | 2 / 3 / 5 | off | 3024 / 3028 / 3096 | 2968 / 3024 / 3064 | ~ | ~ | ~ |
| fabric core | 2 / 3 / 5 | x4 | 4048 / 4088 / 4036 | 3988 / 4004 / 3944 | ~ | ~ | ~ |

The hub's and the fabric core's TRISC binaries are the base's under every mask. **L1:** the hubs' region is 566,016 bytes,
and 571,136 with `h1`. L1 tensors are allocated in lockstep, so those 5,120 bytes leave every core's buffer space (section 7
gives the GDN launch's budget). **Cores:** unchanged (the streamers, R hubs, one fabric core).

## 7. The GDN layer's launch at R rows (stage S3)

**The op.** `gdn_rows/op.py`'s `program` takes `tile8` and `reduce`, both off by default and refused at one row:
- `tile8` gives the streamer kernel the define `RS_ROW_TILE`, `row_tile.named`'s args and its two buffers (8,704 bytes a
  streamer; `buffers(R, ..., tile8=True)` counts them).
- `reduce` gives all three kernels of the route the define `ROUTE_REDUCE` (the streamers', the hubs' and the fabric core's), the
  streamers' reader `route_reduce.named`'s two args, and with `turn` each hub's runtime args the next row's hub and the rows
  after the row's six (`route_reduce.turn_args`). With `h1` the hub region must be `regions(R, reduce)` bytes, 5,120 longer.
- The streamer kernel (`gdn_rows/kernels/gdn_rows_streamer_kernel.cpp`) puts `RS_REDUCE_READER_ARGS` after `w_slots`, as the
  route-only kernel does; the macro is empty without the define. The head kernel and the head blocks do not change.

A GDN launch's hubs have more events than the route-only launch's: the output projection's input (the four chips' gated rows,
then its GO) before u, and the tail's u and low rank after the residual (h too when the next layer is a projection). Every hub
runs them under the same step flags; hub 0 alone also runs the reads hold, a semaphore GO that opens no event, so the turns
stay in step.

**The probe.** `gdn_rows_launch_probe.py` takes `--row-tile` and `--reduce MASK` for its R-row build (steps 2 to 5 check it
against the one-row references and time it), and `--alternate N --builds LIST`. A round is a launch of row 0 alone (the served
GdnHead), the same after 0.2 s idle, and then each R-row build once, the order rotating by one each round. A build is its
switches joined by `+`:
- a head form: `scan` (GdnRowsHead, R4's), or `s2` or `s4` (GdnHeadRows at two or four cores a head) with its variants
  `fused` (the fused carry), `lean` (lean gates), `sender` (sender gates), `reader` (reader writes) and `dD` (prefix depth D).
  A build that names no head form has the command line's (`--head`, `--split` and the variant options);
- the route's switches: `off` (none), `tile`, and stage S2's `union`, `x4`, `w2`, `turn`, `h1`, `all` or a mask.

Every launch is checked bit for bit: a one-row launch's residual out, block, gated row and state against reference launch 0's;
an R-row launch's residual out, block, gated row and prefix state slot of every row against its reference launch's, rows R to
31 of the gated tile zero, and the state it read untouched. Every launch is timed on every chip by that chip's clock. The
probe clears the hubs' stamp words before each launch, so a hub's last stamp written is its step's end. Per launch and chip
it takes hub 0's wait for the heads (its start, stamp word 31, to their handoffs, word 30) and for their reads (word 29), its
step (word 0, right after the handoffs, to its last step stamp), the launch from hub 0's start to the last hub's last stamp,
and that start and end on the host's clock (a clock pair a chip just before the launch). It prints for each build chip 0's
step, the last chip's start to the last end, hub 0's wait for the heads and their reads, hub 0's start to the last hub's end,
each chip's step, chip 0's segments (the route's names, then the tail's), every row's hub (start, handoffs, step start, end),
and each build's paired differences from the first build. Chip 0's step leaves the heads out; the last start to the last end
and hub 0's start to the last hub's end include them. Split 2 and split 4 place the hubs and the fabric core on the same cores,
and the probe checks that for every build. The mock builds and allocates every build of `--builds` and reports its cores and
its L1.

**Cores and L1** (mock, the hub region with `h1`; L1 for buffers beside the probe's tensors: 815,104, 792,448 and 738,944
bytes a core at 2, 3 and 5 rows). The head forms are the recommended ones (the fused carry, lean gates and sender gates):

| Rows | Head form | Head cores | Idle cores left | A head core's buffers | A streamer's (rows in one tile) |
|---:|---|---:|---:|---:|---:|
| 2 | split 4 | 48 | 18 | 351,360 | 520,704 |
| 2 | split 2 | 24 | 42 | 453,760 | 520,704 |
| 3 | split 4 | 48 | 17 | 377,984 | 578,304 |
| 3 | split 2 | 24 | 41 | 480,384 | 578,304 |
| 5 | split 4 | 48 | 15 | 406,656 | 693,504 (45,440 left) |
| 5 | split 2 | 24 | 39 | 509,056 | 693,504 (45,440 left) |

A hub's buffers are 116,736 bytes and the fabric core has none. GdnRowsHead at five rows needs 491,520 bytes a head core on 48.

**Expected timing.** The heads' part is the S3 head runs' (NOTES 29b, `58b4c07ed6`): hub 0's wait at five rows 47.1 us at
split 4 with the three switches and 55.5 at split 2; 35.3 at three rows (split 4); GdnRowsHead's was 85.2 at five rows. The
route switches do not touch the heads, so the wait should not move with them. The route's part is the route-only launch's plus
the output projection and the tail, both of which run as fixed units (the rows in one tile) and multicast from every hub (the
turns). At five rows the route-only launch went from 247.4 to 139.4 us with the kept build, so the GDN launch's step should
fall by at least that 108 us at five rows, and by a few us more for its output projection and tail. At two and three rows the
route-only runs have no in-process build without switches; from their paired steps (the rows in one tile -1.0 and -7.2, the
turns and `h1` -7.7 and -22.6, `w2` and `x4` a few us) the saving should be about 10 to 15 us at two rows and 35 to 40 at
three. Against R4's launch (GdnRowsHead, no switches), the kept build with split 4 should
also gain the head's 38 us at five rows.

## 8. Chip runs

Run these with the board free (the 256K server down and no other job holding the device), from the lane. No probe resets the
board. Exit 3, or a timeout, means a launch did not come back: reset the board before the next run. Exit 4 means a row
differs from its one-row launch: the `DIFFERS` lines name the build, the round and the outputs.

```fish
source ~/flash-next-persistent/env.fish
set -gx W ~/flash-next-persistent/wt/reduce
set -gx TT_METAL_HOME $W; set -gx R $W; set -gx PYTHONPATH $W:$W/ttnn:$W/tools
set -gx TT_METAL_CACHE ~/flash-next-persistent/jit-cache-reduce-chip
set -gx TT_MESH_GRAPH_DESC_PATH $W/models/demos/blackhole/qwen38_flash_next/tools/qb2_p300_1x4_line_mesh_graph_descriptor.textproto
set -x QWEN38_CHECKPOINT /data/Qwen3.8-Flash-Next
set -l P $W/models/demos/blackhole/qwen38_flash_next/persistent/b1/probes
set -l O ~/flash-next-persistent/wt/reduce-runs/s3alt-(date -u +%Y%m%dT%H%M%SZ)
mkdir -p $O
cd $W
# C. The GDN layer's launch at R rows, one process a row count. The command line's R-row build (checked against the
# references, then repeated) is the recommended one; --alternate compares it with the route switches off, with split 2, and
# with R4's launch (GdnRowsHead, no switches).
set -l K s4+fused+lean+sender+tile+x4+w2+turn+h1
for t in 0,1,2,3,4 0,1,2 0,1
    timeout --signal=TERM --kill-after=15 1800 /data/flash-next/python_env/bin/python -I $P/gdn_rows_launch_probe.py \
        --tokens $t --layer 2 --repeats 1 --head rows --split 4 --fused-carry --lean-gates --sender-gates \
        --row-tile --reduce x4,w2,turn,h1 --alternate 10 \
        --builds $K,s4+fused+lean+sender,s2+fused+lean+sender+tile+x4+w2+turn+h1,scan \
        --out $O/c-$t > $O/c-$t.txt 2>&1
    echo "C $t exit $status"
end
grep -h -E "PROBE (PASS|FAIL)|rounds, every|DIFFERS" $O/c-*.txt
grep -h "PROBE alt" $O/c-*.txt | grep -E "minus|: chip 0's step"
```

What the runs decide:

- **Bit-equality.** Each run prints `PROBE PASS` and `every launch's outputs equal to their references`. The first launches
  are the first chip test of the rows in one tile on the output projection's and the tail's units (the route-only launch has
  neither), and of the turns with the GDN launch's extra events.
- **The route switches in the GDN launch.** `s4+fused+lean+sender minus s4+fused+lean+sender+tile+x4+w2+turn+h1` is what the
  switches save, paired by round: positive, at least about 108 us at five rows on chip 0's step and on the last start to the
  last end, and about 35 to 40 and 10 to 15 at three and two rows. The `hub 0's wait for the heads` difference should be about
  zero.
- **Split 2 against split 4.** `s2+... minus s4+...` is the cost of keeping the heads on 24 cores (39 idle cores left at five
  rows instead of 15): about +8 us at five rows in the wait for the heads and in the last start to the last end, near zero in
  chip 0's step.
- **Stage S3 against R4.** `scan minus` the kept build is the whole stage at that row count (the head's 38 us at five rows plus
  the route's saving).
- **Per row.** Each row count's kept-build line (`PROBE alt s4+fused+lean+sender+tile+x4+w2+turn+h1: ...`) gives the launch at
  2, 3 and 5 rows; the `hubs` lines show where each row's hub starts its step and ends.

## 9. Tests

`test_stage3.py`:
- `test_route_reduce_switch`: the switch off, the guards, the hub's ids branch and descriptor word, the reader's macro, and
  the helper against the header's bits.
- `test_route_reduce_args`: masks, the define, the refused masks (`turn` with `one`; `group`, `join` or `link` without `one`;
  `link` with `group`; `two` without both `one` and `link`; bits beyond the ten), the named args, the turn and `one`
  arguments, `one`'s staging bytes and buffer (a page more with `two`), `two_from`, and the region bytes.
- `test_route_reduce_x4_slices`: every chip gets each other chip's quarter, with today's counts.
- `test_route_reduce_w2_order`: the compute's columns and the writer's outputs in the same rows-major order, and the passes.
- `test_route_reduce_turns_in_the_hub`: the take and pass sit in `mc` and `mc_go` behind the bit; every GO to the rows closes
  an event; the semaphore GOs open none; the base union is the only call without a turn; and a model of the protocol never
  lets two hubs multicast at once.
- `test_route_reduce_one_in_the_hub`: `one_mc`, `one_signal` and `one_rows` sit in `mc` and `mc_go` behind the bit; `one_rows`'
  own calls take no turn; every event matches a table and fits a slot; the words lie in the row scratch's free words; the probes
  add the buffer; and a model of the protocol shows hub r never overwrites a slot hub 0 has not sent and nothing waits on a
  later event.
- `test_route_reduce_group_in_the_hub`: `one_rows` hands the event to `one_group` behind the bit; a pass's waits, multicasts,
  single flush, GOs (no store) and free counts come in that order; and hub 0's own GO skips `mc_go`'s last flush only for an
  open event at two rows or more, after its first flush.
- `test_route_reduce_join_and_link_in_the_hub`: `one_mc` joins a piece behind the bit only when its destination continues the
  one before (a model: PRE's four parts become one 12,288-byte piece); `one_rows` hands a row to `one_link` behind the bit;
  and `one_link`'s linked bytes, flush, unlinked GO (no store) and last flush come in that order, before the free count.
- `test_route_reduce_two_in_the_hub`: the BRISC's post sits in `mc_go` behind the bit, before hub 0's own flush and GO, as one
  call (`two_signal`: `one_signal`, else on hub 0 `two_post`) in place of `one_signal`'s, and waits for the event before last's
  serve before it writes the descriptor and the posted count; `one_rows`' BRISC rows end at `two_from` only with the bit; the
  NCRISC's serve copies the GO value, waits for a row's count, sends linked bytes, a flush and the GO with NoC 0's corners, a
  flush and the free count, then its served count; its waits serve behind the bit (and keep today's wait without it), reading
  the word before the posted count; it serves until the stop, then its barriers and exit; the BRISC stops it before `one_end`;
  the words and the descriptors fit; the probe takes the `two` token; and a model of random interleavings at 2, 3 and 5 rows
  gives every row every event's GO once, in order, from one RISC, never reads an overwritten descriptor and never hangs, and
  without the BRISC's wait it finds an overwritten descriptor.
- `test_gdn_rows_one_rect`: the one rectangle over the column runs, its refusals (other rows, a shared column, a column
  between them other than 8 and 9), a row hub's args with it, `program`'s wiring at rows > 1 only, and the probe's `rect`.
- `test_one_row_one_rect`: `OneShot.one_rect` (section 23): `bench.one_rect` is the rows' function, `hub_rects` with and
  without the switch, `pieces` counting the rectangles from it, install's option from full.py's `--one-rect` (on in the
  `best` preset), a row hub's args refusing one rectangle at one row, and both probes' `--one-row-rect`.
- `test_route_rows_fabric_words`: the fabric core's words from `route_rows.hpp` (above `QC_REGION`, inside every R-row hub
  region), and both probes zero them once.
- `test_route_hub_fine`: the finer stamps sit in their own `#ifdef`s, in the step's order, around `one_rows`' wait,
  multicasts and GO and in `mc`, `mc_go` and `one_signal`; their words fit; op.py refuses them with `two`; and the probe's
  lines read a synthetic view.
- `test_config_ring_counts_as_tt_metal`: `b1/config_ring.py`'s count of a program's kernel-config ring (section 26): each
  part the largest any kernel group needs, so two groups' largest parts add up, each aligned to 16; an ELF's loadable bytes;
  and the five-row build that the chips refused, from its mock parts.
- `test_route_hub_builds_fit_at_five_rows`: every route hub build the probe can make at five rows fits the kernel-config
  buffer, from `probes/ring_builds.py`'s table (`probes/ring5.json`, for the route hub's sources as they stand), or the probe
  refuses it (`fine` with `two`); the table covers every bit the route hub reads, and each head form and rows-program option
  changes no part of the ring but its own kernels'.
- `test_route_reduce_h1_layout`: the streamers' h bytes are the four multicasts' bytes, and the region is longer only with
  the bit.
- `test_route_rows_probe_builds`: the route probe's `--builds` parsing.
- `test_gdn_rows_route_switches`: the R4 streamer kernel's reader macro, the switches reaching all three kernels and the turn
  args in `program`, the regions and buffers with them, every core kind fitting with both at every head form, and neither at
  one row.
- `test_gdn_rows_probe_builds`: the GDN probe's `--builds` parsing (head forms, variants, the command line's form, the route's
  switches, the errors) and the step stamps' names.
- `test_gdn_rows_probe_alternate`: the GDN probe's `--alternate` on fake device calls: each launch's view from synthetic hub
  stamps across the clock's wrap, the printed medians, hubs and paired differences, every hub's stamps and segments and their
  paired differences, a differing launch failing the run, and with `--one-row-rect` row 0 alone with one rectangle in turns
  with row 0 alone and paired against it, with and without R-row builds.
- `test_gdn_rows_probe_rows_program_tokens`: the rows program's build tokens (`ids`, `links`, `vhub`; `ring` with `s2` or
  `s4`) and their labels.
- `test_gdn_rows_union_ids`: the union's ids apart from the attention's and the route's, the defaults, the refused pairs, and
  the streamer kernel taking every id as a named arg.
- `test_gdn_rows_split_links`: the links' default and split pair, and which connection takes which link.
- `test_gdn_rows_v_in_hub_range`: V's bytes, the streamers' buffers without V at every head form, V inside the range's first
  374,336 bytes at R_MAX, and `cb_bytes` skipping a buffer backed by a tensor.
- `test_gdn_rows_v_in_hub_refusals`: `v_in_hub` refusing a tensor without a shard on every streamer, another dtype, and an
  unaligned or overrunning offset.
- `test_hub_range_probe_pattern`: `hub_range_probe.py`'s chip check on a fake L1, passing, and failing for a shard elsewhere and
  for a core's shard missing.
- `test_gdn_head_rows_ring_history`: `GDN_HR_RING`'s reads and copies, the staging's pages and bytes, the stamps' offset, the
  reader's prefix args and the define.
- `test_route_streamer_one_row_compute_is_served`: the compute's `impl` holds no rows code, `impl_rows` is taken only at rows
  > 1, and no name in the header is `STEP`.
- `test_route_streamer_one_row_impl_matches_served`: `impl` is serve/next's text but for the local `GO_STEP` (skipped where
  that commit is not in the checkout).
- `test_gdn_rows_route_w_id`: the rows' W01 ring at the route's W id, default and the rows program's, and the refused pair.
- `test_gdn_rows_rebased_hub_layout`: the rebased layout's low and high parts, its order and alignment, ATTN at 520,960, the
  end at 562,944 with every mask, the region, and the probe's `rebase` token.

`test_persistent.py`: `test_union_merged_on_the_streamers` (the kernel's `mr_merge` at the rows' stride gives hub 0's words).

`serving/test_install.py`: `test_one_rect_sets_the_route_hubs_switch_alone` (section 23), and the reference test takes the
harness's switches added after the reference (`AFTER_REFERENCE`): the reference parses and wires the command without them,
and the calls must be the same. The full off-chip suite passes.

## 10. Risks and next steps

- **The rows in one tile on the GDN launch's own units.** The output projection (the pre unit) and the tail's GRD and GRU run
  `unit8` only in this launch; the route-only runs never exercised them. Run C's bit checks are their first chip test.
- **A hang.** A hub whose events differ from its neighbor's would wait forever. Every hub runs the same event code and the
  same step flags; the probes launch with a timeout, and exit 3 means reset the board.
- **The turns' own cost.** Each pass waits for the event's acknowledgements, about 1 to 1.5 us a hub. `RR_ONE` (section 15)
  replaces the turns with a single issuer, hub 0, which multicasts the rows' parts back to back with no acknowledgement round
  trips between hubs. It needs no more cores and keeps the activation layout. Its handshake is new, so its first chip run is
  a hang test at two rows.
- **Hub 0's union.** Hub 0's merge and multicast took 17 us at five rows before the turns. The probes' hub stamps around ids
  out show what is left of it.
- **L1.** With `h1` and the rows in one tile a five-row streamer has 45,440 bytes left beside this launch's L1 tensors; the
  one program (S5) adds its own buffers and regions to that budget. `h1`'s 5,120 bytes are lockstep L1 on every core. V in
  the hub range (section 11) takes V's 288,000 bytes out of the streamers' buffers at five rows.

## 11. The rows program's options (S5 preparation)

The rows program (b1/ROWS_PROGRAM.md, stage S5) runs a GDN layer's rows on the cores that also hold the QSA attention, in the
L1 layout that P_1 keeps. It needs four things from this launch before its first step. Each is an option of `gdn_rows/op.py`'s
`program` or of `head_rows.pieces`, off by default and refused at one row. With every option off each existing build compiles
to the same binaries as before. None of them changes an operand or a sum's order.

**What is built.**
- **The union's CB ids** (`program(..., union_ids=True)`). V moves from CB 4 to `UNION_V_CB` (14), and the rows in one tile's
  two buffers move from 5 and 6 to `row_tile.UNION_IDS` (15 and 16). The QSA attention uses ids 0 to 10 on the same cores. The
  streamer kernel takes all three ids through the named args `v_cb`, `act8_cb` and `out8_cb`. `row_tile.named`, `add_named`
  and `cbs` take either pair (`ids`), and the defaults are `row_tile.IDS` and `V_CB`.
- **Split links** (`program(..., links=SPLIT_LINKS)`). The fabric core's forward connection takes link 0 and its backward
  connection takes link 1, as layer_route's split links give the route. The default, `(LINK, LINK)`, is R4's link 0 both
  ways. Only the fabric connections' runtime args change; the kernels do not.
- **V in the hub range** (`program(..., v_hub=(hub_t, V_HUB_OFFSET))`). V is a buffer backed by the hub-range tensor at
  offset 0 on the streamers (`v_in_hub`: `ttnn.cb_descriptor_from_sharded_tensor`, then V's BFP4 page format). This needs the
  hub range as one tensor sharded over every core of the grid, the same bytes a core as the hubs' region tensor
  (`hub_range`). L1 tensors are allocated in lockstep, so that tensor lands at the address the hubs-only tensor would have.
  `v_in_hub` refuses a tensor that holds no shard on a streamer, and an offset that is unaligned or runs V past the range.
  `cb_bytes` counts no L1 for a buffer backed by a tensor, and `buffers(R, ..., v_hub=True)` leaves V out. Nothing in this
  launch writes the hub range on a streamer: the hubs multicast into the act tensor (`ACT_*`, the GO word and the union)
  and semaphores only. V at R rows is `v_bytes(R)` = 57,600 R bytes, at most 288,000 at R_MAX = 5, inside the range's first
  374,336 bytes, where the rows program puts it.
- **The ring's history** (`head_rows.pieces(..., ring=True)`, the define `GDN_HR_RING`). GdnHeadRows reads the conv history
  from the conv ring's three older slots, oldest first, as the one-row head reads them, instead of rows 0 to 2 of a history
  tensor. The host picks the three slots' addresses by the position's residue. NCRISC takes the second and third slots'
  addresses after the first's, and every slot goes through the first's accessor args (the host checks that the three
  layouts match). The sender reads a slot's rows 0 and 1 of each face column in one 64-byte DRAM read into the staging:
  three pieces a face column, 36 pages of CB_HIST instead of 24. Then it copies each slot's row 0 to window rows 0, 1 and 2.
  These are the default's bytes at the default's window rows. The stamps follow the staging (`STAMP_OFFSET = HIST_BYTES`,
  3,072 bytes without the define), and the reader's prefix writes find their args two words later.

**The probes.** `gdn_rows_launch_probe.py` takes `--union-ids`, `--split-links`, `--v-hub` and `--ring-history` for its
R-row build, and the build tokens `ids`, `links`, `vhub` and `ring` (`ring` with `s2` or `s4`). With `vhub` in any build, the
probe allocates the hub region on the hubs and the fabric core, frees it, allocates the hub range over every core, checks the
address, and prints a `PROBE hub range` line. A ring-history form reads the first reference launch's own three older slots.
Every launch is checked against the one-row references, as section 7 describes.

`hub_range_probe.py` checks the allocation on its own. It launches no program but the NoC map's (`bench.geometry`). For each
R it allocates the hub region on R + 1 cores and then over all 110 cores, and checks the address. On the chips it then writes
each core's own pattern at the start and the end of that core's shard through the NoC. It reads the pattern back through the
NoC and through the tensor, one readback a chip, and checks that every core's pattern appears once. Last, it builds V's
buffer on the streamers and checks it. It prints `HUBRANGE PASS` and exits 0, or exits 4.

**Mock checks.**
- **Switch off.** All 227 kernel builds of section 6's list, rebuilt into a fresh cache, have the S3 commit's md5 on every
  RISC.
- **Switch on.** At 2, 3 and 5 rows the probe compiles and allocates the kept build with all four options and with each one
  alone, as D below does. The hub range lands at the hubs-only address (0xf4900 on the mock, 571,136 bytes a core with `h1`).
  `hub_range_probe.py` passes on the mock at 2, 3 and 5 rows.

**L1 and code at five rows** (mock; the kept build at split 4 with the fused carry, lean gates and sender gates):

| Option | A streamer's buffers | A head core's buffers | Code |
|---|---:|---:|---|
| none (the kept build) | 693,504 (45,440 left) | 406,656 | |
| `ids` | 693,504 | 406,656 | streamer binaries of the same size |
| `links` | 693,504 | 406,656 | unchanged binaries |
| `vhub` | 405,504 (333,440 left) | 406,656 | unchanged binaries |
| `ring` | 693,504 | 408,192 (+1,536) | head NCRISC 8,488 bytes (8,272 without) |
| all four | 405,504 | 408,192 | |

With V in the hub range a streamer's buffers are 405,504 bytes at every R (2, 3 and 5 rows on the mock). With the QSA
buffers (288,512) that makes the rows program's 694,016. The head core's figures at 2 and 3 rows are 351,360 and 377,984,
and 352,896 and 379,520 with `ring`.

**Helpers at rows: not built (none, as R4).** The rows program's fallback is no helper cores at rows. Running helpers at rows
needs more than a word:
- the OneShot's helpers set before the weights load, so the rows' plans give the helpers their projection units;
- the R4 streamer kernel's runtime words (layer_route's `rt_variant`: the ids phase, the hold word and the helper bit);
- the helpers' own F ring and W01 ring;
- the rows in one tile on the helpers' units;
- the helpers in the hubs' multicast rectangles and in the DONE counts of the two projections' phases.

That is a launch-wide change with its own chip risk, and it needs idle cores that five rows leave few of (15 at split 4).

**Chip commands, cheapest first.** Run them as section 8's, with the board free (the 256K server down and no other job
holding the device), from the lane. Exit 3, or a timeout, means a launch did not come back: reset the board before the next
run. Exit 4 means a mismatch: the `DIFFERS` lines name it.

```fish
source ~/flash-next-persistent/env.fish
set -gx W ~/flash-next-persistent/wt/reduce
set -gx TT_METAL_HOME $W; set -gx R $W; set -gx PYTHONPATH $W:$W/ttnn:$W/tools
set -gx TT_METAL_CACHE ~/flash-next-persistent/jit-cache-reduce-chip
set -gx TT_MESH_GRAPH_DESC_PATH $W/models/demos/blackhole/qwen38_flash_next/tools/qb2_p300_1x4_line_mesh_graph_descriptor.textproto
set -x QWEN38_CHECKPOINT /data/Qwen3.8-Flash-Next
set -l P $W/models/demos/blackhole/qwen38_flash_next/persistent/b1/probes
set -l O ~/flash-next-persistent/wt/reduce-runs/s5prep-(date -u +%Y%m%dT%H%M%SZ)
mkdir -p $O
cd $W
# D0. The hub range over every core on the chips: seconds, no launch but the NoC map's.
timeout --signal=TERM --kill-after=15 600 /data/flash-next/python_env/bin/python -I $P/hub_range_probe.py --rows 2,3,5 \
    > $O/d0.txt 2>&1
echo "D0 exit $status"
grep -h HUBRANGE $O/d0.txt
# D. The four options in the GDN launch at 5, 3 and 2 rows, one process a row count: the command line's R-row build has all
# four (checked against the references, then repeated); --alternate compares it with the kept build and each option alone.
set -l K s4+fused+lean+sender+tile+x4+w2+turn+h1
for t in 0,1,2,3,4 0,1,2 0,1
    timeout --signal=TERM --kill-after=15 1800 /data/flash-next/python_env/bin/python -I $P/gdn_rows_launch_probe.py \
        --tokens $t --layer 2 --repeats 1 --head rows --split 4 --fused-carry --lean-gates --sender-gates \
        --row-tile --reduce x4,w2,turn,h1 --union-ids --split-links --v-hub --ring-history --alternate 10 \
        --builds $K+ids+links+vhub+ring,$K,$K+ids,$K+links,$K+vhub,$K+ring \
        --out $O/d-$t > $O/d-$t.txt 2>&1
    echo "D $t exit $status"
end
grep -h -E "PROBE (PASS|FAIL)|PROBE hub range|rounds, every|DIFFERS" $O/d-*.txt
grep -h "PROBE alt" $O/d-*.txt | grep -E "minus|: chip 0's step"
```

What the runs decide:
- **D0.** `HUBRANGE PASS`: on every chip the hub range over all cores is at the hubs-only address, and every core holds its
  own shard there.
- **Bit-equality.** Each D run prints `PROBE PASS`, the `PROBE hub range` line with the same address, and `every launch's
  outputs equal to their references`. These are the first chip runs of V in the hub range, of the union's ids, of the split
  links at rows and of GdnHeadRows' ring reads.
- **Cost.** `ids` and `vhub` move a buffer only: their paired differences from the kept build should be zero within noise.
  `links` moves the backward exchanges to link 1, so X12, X3, X4 and the tail's X12 may gain a few us. `ring` reads three
  64-byte pieces a face column where the default reads one 128-byte piece: hub 0's wait for the heads may grow by under a us.

## 12. P_1's identity: the one-row streamer's compute is the served source

The rows program's P_1 must run today's one-row step byte for byte. Its check (wt/rowsprog's `b1/probes/p1_identity.py`)
builds the served kernels from this tree with the served build's inputs, on the mock cluster, and compares each RISC's loadable
bytes with serve/next's (`bc4440cfd9`). Before this change the head kernel and the route hub were equal, but
`layer_route_streamer_kernel` differed on all three compute RISCs. Stage R1 (`2e2f8d75f1`) had put the rows mode into the
compute's one `impl`: a `wait_phase` lambda, the union's address and `if constexpr` branches. Those changed the one-row code's
stack slots and registers even where the rows code was discarded.

The compute now has two functions. `impl` is serve/next's text, and `impl_rows` (with `static_assert(CT::rows > 1)`) is the rows
mode with the one-row branches removed. The compute's `operator()` takes `impl_rows` at rows > 1 and `impl` otherwise; the data
movement RISCs keep one `impl` each, as before. The local `STEP` is now `GO_STEP` in both functions, because the QSA kernels
define `STEP` and the rows program's union streamer compiles both blocks. The rename does not change the bytes.

**Checks.**
- `p1_identity.py build` (run from this lane's tree, with `--commits=3c17701ecb`): all three served kernels from this tree are
  equal to serve/next on every RISC. The streamer's compute is trisc0 `86169a54`, trisc1 `6b3b8e95` and trisc2 `652138ad`, the
  served md5s. The S5 preparation commit `3c17701ecb` still differs (`c92abc63`, `bd9dd691`, `30bbd9cf`).
- Section 6's 227 builds: every rows > 1 build has the S3 commit's md5 on every RISC. Only the two one-row streamer builds
  change, on their compute RISCs alone (`gdn_rows_streamer_kernel` and `route_rows_kernel` at rows = 1), since they now
  compile the served code.

## 13. The rows' W buffer at the route's W id (ROUTE_W_ID)

At R rows `gdn_rows.program` builds the streamers' W01 ring itself. It now takes the buffer's id from the route's parts (the
reader's and the compute's `w_cb`, `OneShot.pieces`' `ids["W"]`) through `stream_buffers`, not from `layer.W_CB`. The rows
program builds its parts at layer_route's ids (W 11), where `layer.W_CB` (1) is the QSA block's QI. With the default parts the
W id is `layer.W_CB`, so every existing build keeps its buffers and binaries. `stream_buffers` refuses parts whose reader and
compute name two W buffers. Once this lands, wt/rowsprog's `union.py` no longer needs to patch `layer.W_CB`.

## 14. The route hubs' layout in the rows program (ROUTE_HUB_REBASE)

In the rows program the hub range holds the broadcast span [374,336, 503,808): the activation rows and the QSA rows streamer
region land there by multicast on every core (b1/ROWS_PROGRAM.md 2.4). The route hubs' region today runs through the span: the
high part (XOUT_OFF to TAIL, the injection and staging words, the row scratch and h1's buffer) starts at 367,744. The option
`program(..., rebase=True)` moves it above the span.

**The layout** (`hub_layout(True)`, offsets from the region's base):
- The low part, MAILBOX to IDS_OFF (367,744 bytes), stays at today's offsets, so CTRL's constants (ONES, MASK) stay where P_1
  keeps them.
- The high part starts at `REBASE_HIGH` (503,808), in today's order and 64-byte alignment, with one layer's slots for the
  entries that have `MAX_LAYERS` slots today (XOUT, KEPT and ATTN). XOUT is at 503,808 (two residual slots), KEPT at 520,192,
  TOP at 520,320, ATTN at 520,960, BLKA at 525,056, XMID at 529,152, SUMS at 545,536 and TAIL at 546,560. The injection words
  follow at 550,656 and 550,720, and the staging rows at 550,784.
- route_hub.hpp puts its row scratch after the staging rows (`RH_ROWS = STAGE_OFF + 100 * 64`) and h1's buffer after that, so
  both move with STAGE_OFF: the row scratch at 557,184 and h1's buffer at 557,824. The layout ends at 557,824 without `h1`
  and at 562,944 with it, 59,136 bytes above 503,808 (the plan's `ROUTE_HIGH`), inside the one-row region's 565,376 bytes.

The offsets are the hub kernel's defines, so the option changes only the route hub's defines on every hub (`rebased_defines`)
and no code. `regions(R, reduce, rebase=True)` gives the one-row region's 565,376 bytes. The fabric core's slots are its own
offsets from the region's base (`route_rows.hpp`) and do not move. No other core writes a hub's high part in this launch: the
streamers write X12, X3, X4 and GU, all in the low part. A hub's `KEEP_SLOTS` becomes 2, which serves the launch's one step.
The probe's hub region (571,136 bytes with `h1`) holds the rebased layout too, so the probe compares both layouts in one
process at one address.

**The probe.** `gdn_rows_launch_probe.py --rebase-hub` and the build token `rebase`.

**Mock checks.** At 5, 3 and 2 rows the probe compiles and allocates the kept build with all four options, the same with
`rebase`, and the kept route with `rebase` alone. The route hubs' builds show the two sets of defines: today's (XOUT_OFF
367,744, ATTN_OFF 500,480, STAGE_OFF 558,976) and the rebased (503,808, 520,960, 550,784). With `rebase` off every build of
section 6's list keeps its binaries (section 12's check, with the option present and off). L1 for buffers does not change.
The hub's code changes only in its constants: at two rows its BRISC is 24,128 bytes rebased and 24,140 without, and its
NCRISC and compute RISCs keep their sizes.

**Chip commands, cheapest first.** Run them as section 11's, from the lane at this commit, with the same environment. E is
one process a row count: the command line's R-row build has the four options and `rebase` (checked against the references,
then repeated), and `--alternate` compares it with the four options alone and with `rebase` alone on the kept route.

```fish
source ~/flash-next-persistent/env.fish
set -gx W ~/flash-next-persistent/wt/reduce
set -gx TT_METAL_HOME $W; set -gx R $W; set -gx PYTHONPATH $W:$W/ttnn:$W/tools
set -gx TT_METAL_CACHE ~/flash-next-persistent/jit-cache-reduce-chip
set -gx TT_MESH_GRAPH_DESC_PATH $W/models/demos/blackhole/qwen38_flash_next/tools/qb2_p300_1x4_line_mesh_graph_descriptor.textproto
set -x QWEN38_CHECKPOINT /data/Qwen3.8-Flash-Next
set -l P $W/models/demos/blackhole/qwen38_flash_next/persistent/b1/probes
set -l O ~/flash-next-persistent/wt/reduce-runs/rebase-(date -u +%Y%m%dT%H%M%SZ)
mkdir -p $O
cd $W
set -l K s4+fused+lean+sender+tile+x4+w2+turn+h1
for t in 0,1,2,3,4 0,1,2 0,1
    timeout --signal=TERM --kill-after=15 1800 /data/flash-next/python_env/bin/python -I $P/gdn_rows_launch_probe.py \
        --tokens $t --layer 2 --repeats 1 --head rows --split 4 --fused-carry --lean-gates --sender-gates \
        --row-tile --reduce x4,w2,turn,h1 --union-ids --split-links --v-hub --ring-history --rebase-hub --alternate 10 \
        --builds $K+ids+links+vhub+ring+rebase,$K+ids+links+vhub+ring,$K+rebase \
        --out $O/e-$t > $O/e-$t.txt 2>&1
    echo "E $t exit $status"
end
grep -h -E "PROBE (PASS|FAIL)|PROBE hub range|rounds, every|DIFFERS" $O/e-*.txt
grep -h "PROBE alt" $O/e-*.txt | grep -E "minus|: chip 0's step"
```

What the runs decide:
- **Bit-equality.** Each E run prints `PROBE PASS` and `every launch's outputs equal to their references`: the route hubs
  read and write their high part at the rebased offsets, and every row's residual, block, gated row and state are the one-row
  launch's.
- **Cost.** The option moves offsets only. The paired differences from the four options' build should be zero within noise.

## 15. A single issuer for the rows' multicasts (RR_ONE)

`ROUTE_REDUCE` bit 32, `RR_ONE` (the name `one`), replaces the turns with a single issuer: hub 0 multicasts every row's events.
The bit sits outside `RR_ALL`, so a build with `all` keeps its binaries. The header (a `static_assert`) and the helper
(`parse`, `define`) refuse it together with `turn`. The five-row build that pairs with the kept route is the rows in one tile
with `x4,w2,h1,one` (mask 54). Only the hubs change: the streamers and the fabric core compile as before, so the streamers'
code and every sum stay the same.

**The protocol** (`gen_hubs.py`'s template, so `route_hub.hpp`):
- An event is the same as with `turn`: a phase's multicasts and their GO, from its first `mc` to its `mc_go`. Every hub has
  the same events in the same order: the output projection's input (four 3,072-byte parts a row), u, low rank, block, h (one
  5,120-byte part with `h1`, else four of 1,280), the ids with `union`, the two h' slabs, and the tail's u, low rank and h.
  Hub 0's union and the semaphore GOs open no event.
- At an event's `mc`, hub r (r >= 1) writes the bytes by unicast to its slot in hub 0's staging buffer (`one_mc`) instead
  of multicasting them. At its `mc_go` it flushes and raises its count on hub 0 (`one_signal`) instead of multicasting its GO.
- Hub 0 multicasts its own row as before and records each part's destination and bytes. After its own GO it takes rows 1 to
  R - 1 in order (`one_rows`). For each row it waits for the row's count to reach the event, multicasts the row's parts from
  the slot to the same destinations plus r x `ACT_BYTES` (row r's activation region), and multicasts the row's GO, with the
  same value, to the row's GO word. Then it raises hub r's free count.
- Hub r writes an event's slot only once its free count has reached the event before last: each row has two slots, chosen
  by the event's parity. Nothing waits on a later event, so the handshake cannot deadlock. Hub 0 waits for hub r's event k,
  which needs only row r's GO for event k - 1, and hub 0 has already sent that.
- At the launch's end hub 0 clears its counts (it has waited for every one). Hub r waits for its free count to reach its
  events, then clears it. Each hub still resets its own GO word. Every event is followed by a DONE wait of its phase, so a
  row's last GO has landed before its hub resets it.
- Every hub multicasts to the same rectangles. The loopback flag of a rectangle only makes the acknowledgement count right
  for the sender's own position, so hub 0 reaches the same cores that hub r did. The streamers receive the same bytes at the
  same addresses under the same GO values.

**Words, buffer and arguments.**
- Hub 0's count of row r is at `RH_ROWS + 36 + 4 (r - 1)`, and hub r's free count is at `RH_ROWS + 52`. Both lie in the row
  scratch's unused words, between `RH_TURN` and `RH_UIN`.
- The staging buffer is CB 18 (`RR_ONE_CB`, after `layer.HUB_CBS`' ids). It is on every hub, so its address is the same on
  all of them. It holds two slots of 12,288 bytes (`ONE_SLOT`, PRE's four parts) for each row r >= 1 (`route_reduce.one_bytes`):
  24,576 bytes at two rows, 49,152 at three and 98,304 at five. `gdn_rows/op.py`'s `program`, `route_rows_probe.py` and
  `route_rows_hubs.py` add it with `route_reduce.hub_cbs`, and `buffers(..., reduce=)` counts it.
- With the bit, `turn_args` gives every row's hub NoC (x, y), row 0's first: 2 R runtime args after the row's six.

**Cost.** The bit adds nothing to the streamers and nothing to lockstep L1. The hubs' buffers grow from 116,736 bytes to
141,312, 165,888 and 215,040 at two, three and five rows (523,904 bytes left at five rows beside the probe's tensors). The
hub's BRISC grows from 24,068 bytes with `turn` to 26,820 with `one` at five rows (24,128 and 26,728 at two); its NCRISC and
compute RISCs keep their sizes. The expected saving is the turns' acknowledgement round trips. A turn costs about 1.6 to 1.9
us a hub an event (section 16), so the saving should be about 6 to 9 us a further row: 25 to 37 us at five rows on chip 0's
step. Against that, each row's bytes take one more hop (hub r to hub 0, about 0.1 to 0.2 us for 8 KB), and hub 0 issues
every row's multicasts from its one NoC port.

**The probe's per-hub view.** At R rows `--alternate` prints every hub's step stamps on chip 0 from hub 0's start (`hub
stamps`) and every hub's segments (`hub segments`), as medians over the rounds. It also prints each build's paired per-hub
segment differences from the first build (`minus ... hub segments`). With `one`, hub r's stamps show its own work, because it
hands its bytes over and goes on. Hub 0's stamps show when the last row's part went out.

**Checks.**
- With the bit off, every build keeps its binaries: section 6's 227 builds give `elf-rf.txt`'s md5s (section 20), and
  P_1's three kernels are still serve/next's binaries (section 12's check).
- `test_route_reduce_one_in_the_hub`, `test_route_reduce_args`, `test_route_reduce_switch` and the alternate test's per-hub
  lines (section 9). The full off-chip suite passes.
- Mock: at 5, 3 and 2 rows, the probe compiles and allocates the command line's `x4,w2,h1,one` build with the four options
  and `rebase`. In the same process it compiles and allocates `K+ids+links+vhub+ring+rebase` and the same with `one` in
  place of `turn`.

**Chip commands, cheapest first.** Run them as section 14's, from the lane at this commit, with the same environment. The
handshake is new, so H is a hang test: one launch pair at two rows with a short launch timeout. Run F only after H exits 0.
F is one process a row count, two rows first: the command line's `one` build (checked against the references, then
repeated), then `--alternate` between the kept build and the `one` build, both with the four options and `rebase`. F stops
at the first row count that does not exit 0.

```fish
set -l O ~/flash-next-persistent/wt/reduce-runs/one-(date -u +%Y%m%dT%H%M%SZ)
mkdir -p $O
cd $W
# H. The hang test: two rows, the one build alone.
timeout --signal=TERM --kill-after=15 600 /data/flash-next/python_env/bin/python -I $P/gdn_rows_launch_probe.py \
    --tokens 0,1 --layer 2 --repeats 1 --head rows --split 4 --fused-carry --lean-gates --sender-gates \
    --row-tile --reduce x4,w2,h1,one --union-ids --split-links --v-hub --ring-history --rebase-hub --timeout 20 \
    --out $O/h-0,1 > $O/h-0,1.txt 2>&1
echo "H exit $status"
grep -h -E "PROBE (PASS|FAIL)|DIFFERS|Traceback" $O/h-0,1.txt
# F. Only after H exits 0.
set -l K s4+fused+lean+sender+tile+x4+w2+turn+h1
set -l K1 s4+fused+lean+sender+tile+x4+w2+h1+one
set -l X ids+links+vhub+ring+rebase
for t in 0,1 0,1,2 0,1,2,3,4
    timeout --signal=TERM --kill-after=15 1800 /data/flash-next/python_env/bin/python -I $P/gdn_rows_launch_probe.py \
        --tokens $t --layer 2 --repeats 1 --head rows --split 4 --fused-carry --lean-gates --sender-gates \
        --row-tile --reduce x4,w2,h1,one --union-ids --split-links --v-hub --ring-history --rebase-hub --alternate 10 \
        --builds $K+$X,$K1+$X --out $O/f-$t > $O/f-$t.txt 2>&1
    set -l st $status
    echo "F $t exit $st"
    test $st -eq 0; or break
end
grep -h -E "PROBE (PASS|FAIL)|rounds, every|DIFFERS" $O/f-*.txt
grep -h "PROBE alt" $O/f-*.txt | grep -E "minus|: chip 0's step|hub segments"
```

Run `runs/rrone-20261221T032959Z` passed H, and F was bit-equal at two, three and five rows. `K1+... minus K+...` on chip
0's step: -2.6 us at two rows (114.2 to 111.6), -10.1 at three (144.7 to 134.5) and -26.8 at five (205.5 to 178.7). Section 17
accounts for the five-row launch by event.

What the runs decide:
- **The handshake.** H prints `PROBE PASS` and exits 0. Exit 3, or the timeout, means a hub waits forever: reset the board
  and run nothing more.
- **Bit-equality.** Each F run prints `PROBE PASS` and `every launch's outputs equal to their references`, for both builds.
- **Cost.** `K1+... minus K+...`, paired by round, should be negative on chip 0's step and on the last start to the last
  end: about -6 to -9 us at two rows, -12 to -18 at three and -25 to -37 at five. The hub segment differences show which
  events it shortens. The `ids out` segment should shrink too, because the rows' tens no longer wait behind the h turns.

## 16. Where the 120 us go: the five-row GDN launch against one row

The figures come from run `runs/s3alt-20261220T231651Z` (layer 2, ten rounds, chip 0's medians). Chip 0's step is 85.8 us at
one row and 206.3 us at five rows with the kept build (`s4+fused+lean+sender+tile+x4+w2+turn+h1`): 120.5 us more. Each
build's segment medians add up to its step within 0.2 us. Before the step, hub 0's wait for the heads grows from 24.0 to
47.7 us. That wait is on the launch's path but not on chip 0's step.

Each segment runs from one of hub 0's stamps to the next (`route_hub.hpp`'s `mark()` calls). With `turn`, a phase that
starts at a GO runs only after the last row's event: hub 0's event comes first, and hubs 1 to 4 follow one turn each.

| Segment | What it holds | One row | Five rows | Growth |
|---|---|---:|---:|---:|
| u out | the gated values' exchange; the output projection's input (an event); the streamers' projection; hub 0's u (an event) | 18.0 | 40.6 | +22.6 |
| GRD in | the other rows' u events, then GRD on the rows' tile | 2.4 | 10.9 | +8.5 |
| X12 | GRD's partials over the fabric | 5.2 | 7.1 | +1.9 |
| low rank out | hub 0's low rank event | 2.6 | 3.4 | +0.8 |
| z in | the other rows' low rank events, then GRU | 2.3 | 11.0 | +8.7 |
| block out | hub 0's block event | 1.5 | 2.3 | +0.8 |
| router in | the other rows' block events, then the router's partials | 1.8 | 9.5 | +7.7 |
| X3 | the router's partials over the fabric | 1.4 | 3.9 | +2.5 |
| logits | hub 0's h event, then the logits' sum | 2.4 | 1.8 | -0.6 |
| ids out | hub 0's ten; the union: every row's ten, the merge, the multicast | 4.8 | 14.3 | +9.5 |
| gate\|up in | the experts' W01 | 12.0 | 12.5 | +0.5 |
| h' out | the two h' events | 3.5 | 4.6 | +1.1 |
| y in | the experts' W2 | 3.5 | 39.5 | +36.0 |
| X4 | the experts' partials over the fabric (`x4`) | 5.0 | 4.7 | -0.3 |
| residual | the residual's write | 1.0 | 1.0 | 0.0 |
| tail X12 | the tail's u events, GR and its exchange | 11.3 | 23.2 | +11.9 |
| tail block_in out | the tail's low rank and h events | 7.0 | 16.2 | +9.2 |
| **Step** | | **85.8** | **206.3** | **+120.5** |

**What still scales with rows, and why.**
- **The hubs' events: about 69 us.** The rows of u out, GRD in, z in, router in, tail X12 and tail block_in out add 68.6
  us over seven events: the output projection's input, u, low rank, block, and the tail's u, low rank and h. Their compute
  barely grows, because the rows in one tile run five rows as one tile. What grows is the wait for the last row's event:
  four more turns an event. A turn is a multicast, its acknowledgements and the pass. It costs about 1.6 to 1.9 us for the
  small events and more for the output projection's 12,288 bytes and u's 8,192, so the wait is 7 to 11 us an event.
  `RR_ONE` (section 15) targets this part.
- **The union: 9.5 us.** Hub 0 waits for the last row's ten. A row's ten comes after its hub's h event, which waits for
  its turn behind the rows before it, so this segment follows the h turns. It shrinks if the h events do.
- **The experts' DRAM: 37.6 us** (y in, gate|up in and h' out). This is the floor: each union expert reads 17,280 bytes a
  streamer at 12.73 GB/s, 1.36 us. Five rows' union has 45 experts against one row's 10, so 47.6 us more DRAM. The weights
  stream from the step's start, so about 10 us of that hides under the earlier phases. No bit-equal cut reduces these bytes.
- **The exchanges: 4.4 us** (X12 and X3). Five rows' partials go over the fabric. The second link was worth less than
  1 us (section 11's split links).
- **Flat: 0.7 us.** Low rank, block, logits, X4 and the residual.
- **Off chip 0's step: the heads, +23.7 us.** GdnHeadRows runs the rows' recurrence in order, because row r's state needs
  row r - 1's, and its order is the numerics'. In the rows program (S5) the heads' wait overlaps the previous layer.

The floor at five rows is one row's step plus the extra experts' DRAM: 85.8 + 47.6 = 133.4 us on chip 0's step. The kept
build is 72.9 us above it. That gap is the hubs' events, the union and the exchanges, less the DRAM that hides under them.

**The next cuts, ranked by expected saving at five rows.**
1. **`RR_ONE`, a single issuer (built, section 15): 26.8 us measured.** It removes the turns' round trips from the nine
   events. Section 17 accounts for what is left, event by event.
2. **The union as the tens land: at most 1.7 us with `RR_ONE`** (section 17). Hub 0 could merge each row's ten as it
   arrives, in row order, instead of after the last. The union is the same set in the same order, so it is bit-equal.
3. **The exchanges: about 1 to 2 us.** Only a smaller payload could cut more, and that is not bit-equal.

**L1 of each cut at five rows.** The streamers' 45,440 bytes left in the rows program's budget (S5) stay as they are:
`RR_ONE` takes nothing on them.

| Cut | Streamer | Head core | Hub | Lockstep, every core |
|---|---:|---:|---:|---:|
| Rows in one tile (`tile`) | +8,704 | 0 | 0 | 0 |
| `x4`, `w2`, `turn` | 0 | 0 | 0 | 0 |
| `h1` | 0 | 0 | 0 | +5,120 (the hub region) |
| `one` | 0 | 0 | +98,304 (CB 18) | 0 |
| `group` | 0 | 0 | 0 | 0 |
| Union CB ids, split links, `rebase` | 0 | 0 | 0 | 0 |
| V in the hub range (`vhub`) | -288,000 | 0 | 0 | 0 (inside the hub range's span) |
| Ring history (`ring`) | 0 | +1,536 | 0 | 0 |

## 17. The five-row launch with RR_ONE, by event

The figures come from run `runs/rrone-20261221T032959Z` (`f-0,1,2,3,4.txt`: layer 2, ten rounds, chip 0's medians, hub 0's
segments). Chip 0's step is 178.7 us with `K1+X` (`one`), 205.5 us with `K+X` (`turn`) and 85.8 us at one row. Here `K1` is
`s4+fused+lean+sender+tile+x4+w2+h1+one`, `K` is the same with `turn` in place of `one`, and `X` is
`ids+links+vhub+ring+rebase`. The floor (section 16) is 133.4 us, so 45.3 us are left above it. The last column is the other
hubs' segments with `one`.

| Segment | What it holds on hub 0 with `one` | One row | `turn` | `one` | Rows 1 to 4 |
|---|---|---:|---:|---:|---:|
| u out | the gated values' exchange; the output projection's input (every row's); the streamers' projection; every row's u | 18.0 | 39.8 | 37.0 | 30.3 to 30.6 |
| GRD in | GRD on the rows' tile | 2.4 | 11.1 | 3.0 | 9.0 to 9.2 |
| X12 | GRD's partials over the fabric | 5.3 | 7.2 | 7.7 | 8.1 to 9.2 |
| low rank out | every row's low rank event | 2.6 | 3.5 | 6.8 | 2.1 |
| z in | GRU | 2.3 | 10.8 | 3.3 | 6.8 to 7.7 |
| block out | every row's block event | 1.5 | 2.3 | 6.1 | 1.0 |
| router in | the router's partials | 1.8 | 9.6 | 2.1 | 7.1 to 7.3 |
| X3 | the router's partials over the fabric | 1.3 | 3.4 | 4.1 | 4.5 to 5.3 |
| logits | every row's h event, then the logits' sum | 2.4 | 1.7 | 5.9 | 0.7 |
| ids out | hub 0's ten; the union | 4.8 | 14.1 | 6.5 | 4.3 to 4.7 |
| gate\|up in | the experts' W01 | 11.9 | 12.3 | 12.5 | 27.2 to 43.4 |
| h' out | every row's two h' events | 3.5 | 4.6 | 33.5 | 2.8 |
| y in | the experts' W2 | 3.5 | 39.0 | 12.9 | 22.3 to 35.8 |
| X4 | the experts' partials over the fabric | 5.1 | 4.1 | 3.6 | 3.4 to 5.3 |
| residual | the residual's write | 1.0 | 1.0 | 1.0 | 1.0 |
| tail X12 | every row's tail u, GR and its exchange | 11.3 | 23.3 | 20.3 | 17.7 to 19.9 |
| tail block_in out | every row's tail low rank and h events | 7.0 | 16.5 | 12.2 | 10.9 to 11.8 |
| **Step** | | **85.8** | **205.5** | **178.7** | |

**How to read it.** With `one`, hub r (r >= 1) hands an event's bytes to hub 0 and goes on, so its stamps show its own work.
Hub 0 issues its own event, then the other rows' parts in row order, each when it has come. So the segments that end with an
event (low rank out, block out, logits, h' out, and u out) hold hub 0's issue of every row. The rows' next segments (GRD in, z
in, router in) hold the same wait seen from rows 1 to 4. They end within 0.5 us of hub 0's own stamp (GRD at 91.8 to 92.3, z
at 109.8 to 110.4, the router at 118.0 to 118.6 us from hub 0's start), because the rows in one tile run every row's phase
together. So these waits are on chip 0's step only as hub 0's issue time.

**Hub 0's issue, event by event.** The stamps give each row's hand-over and the time hub 0 is done with the event:

| Event | Rows 1 to 4 hand over (us from hub 0's start) | Hub 0's stamp after the event | After the last hand-over |
|---|---|---:|---:|
| u | 82.6 to 83.4 (u out) | 88.8 | 5.4 |
| low rank | 102.1 to 103.7 (low rank out) | 106.5 | 2.8 |
| block | 110.8 to 111.4 (block out) | 115.9 | 4.5 |
| h | just after 122.4 to 123.9 (X3) | 128.0, with the logits' sum (0.7 us on the other rows) | about 3.4 |
| h' (both) | 157.8, 165.1, 171.7, 175.1 (h' out) | 180.4 | 5.3 |

Hub 0 takes about 1 us a row an event, even for the 640-byte low rank event. That is the fixed cost of each row's part: its
multicasts, a flush, its GO's multicasts and a second flush. The output projection's input and the tail's three events have
the same cost inside u out, tail X12 and tail block_in out.

**Where the 45.3 us above the floor are.** The step is 92.9 us over one row. The experts' three segments (gate|up in, h' out
and y in) add 40.0 us; their DRAM is 47.6 us more (section 16), of which 7.6 us hide under the earlier phases. Every other
segment adds 52.8 us, and 52.8 - 7.6 = 45.2 is the gap.
- **Hub 0's issue of the other rows: about 25 to 30 us.** Low rank out +4.2, block out +4.6, logits +3.5 and tail block_in
  out +5.2, plus hub 0's part of u out and tail X12: the u events' 5.4 us tail, the output projection's input for five rows
  and the tail's u. `RR_GROUP` (section 18) targets this part.
- **Before u: about 12.5 us.** Rows 1 to 4 reach their u 30.5 us after the start, 12.5 more than one row's whole u out. That
  span holds the gated values' exchange for five rows, hub 0's issue of five rows of the output projection's input (12,288
  bytes each) and the streamers' projection on the rows' tile. The stamps do not split it.
- **The exchanges: about 5 us.** X12 +2.4 and X3 +2.8 (X4 -1.5), plus the gated values' and the tail's exchanges inside u
  out and tail X12. The fabric core sends the rows' packets in the order they come, with a flush before each packet, which
  the fabric connection needs.
- **The union: 1.7 us.** Hub 0's ids out is 6.5 us against 4.8 at one row. The rows' tens are on hub 0 by about 129.0, while
  hub 0 ranks its own logits (summed at 128.0), so only the merge after its own ten is left.
- **The experts: about 2.4 us above their DRAM.** Their growth is 40.0 us against the 37.6 us that `turn` showed. With `one`,
  h' out holds hub 0's wait for row 4's h' (the union's W01 ends row by row, 146.9 to 172.3, because the union lists row
  0's experts first), and y in is the W2 after the last h' event. Hub 0's 5.3 us after row 4's h' is issue time.

**The next cuts, ranked by expected saving at five rows.**
1. **`RR_GROUP`, hub 0's rows in groups (built, section 18): no gain.** Sharing the flushes changed chip 0's step by +0.3,
   +0.3 and -0.3 us at two, three and five rows, so the flushes are not a row's cost. `group` stays off.
2. **A second issuer on hub 0's other NoC (built, section 26): up to half of hub 0's issue of the other rows.** Hub 0's
   NCRISC multicasts half of the rows' parts and GOs on NoC 0 (its BRISC issues on NoC 1), each row's GO on its bytes' NoC.
   That is a new issuer, so it needs a hang test. Section 24 gives its estimate after section 22's cuts.
3. **The union as the tens land: at most 1.7 us.** The tens are already in when hub 0's own ten is ready.
4. **The exchanges: no cheap bit-equal cut.** The packets and their flushes are the fabric's; only a smaller payload would
   cut more.

Section 19's stamps split the first 12.5 us before u (the gated values' exchange, the output projection's input and the
projection). No cut here changes L1: `group` adds code only (section 18).

## 18. Hub 0's rows in groups (RR_GROUP)

`ROUTE_REDUCE` bit 64, `RR_GROUP` (the name `group`), changes only how hub 0 issues the other rows' parts of an event under
`RR_ONE`. The header (a `static_assert`) and the helper (`parse`) refuse it without `one`. The bit sits outside `RR_ALL`. The
probes' `--builds` check each build's whole mask, so `tile+one+group` is a build and `tile+group` is refused. The five-row
build that pairs with section 17's `K1` is `x4,w2,h1,one,group` (mask 118). Hub r's path, the words, the staging buffer and
the handshake are `one`'s (section 15); the streamers and the fabric core compile as before.

**The protocol** (`gen_hubs.py`'s template, so `route_hub.hpp`):
- After its own GO, hub 0 hands the event to `one_group` instead of taking the rows in order. Each pass reads every row's
  count and takes each row whose count has reached the event. It multicasts those rows' parts from their slots, flushes once,
  multicasts their GOs from the scratch word, and raises their free counts. Passes repeat until every row is done.
- Hub 0's own GO of an open event (at two rows or more) skips `mc_go`'s last flush: `one_group`'s flush covers it.

**Why the bytes and their order are the same.**
- Each row gets the same bytes at the same addresses under the same GO values as with `one`. A GO is programmed only after
  the flush, so its bytes have left hub 0 before it, on the same NoC and VC.
- The scratch word holds the event's value for every row's GO, as hub 0's own GO left it. Every store to that word is in
  `mc_go`, after its first flush, which waits for the GOs still in flight.
- A slot's free count is raised only after its bytes have left, as before.
- Hub 0 still returns from the event only after every row's count has reached it, so the waits are `one`'s, taken in the
  order the rows come. Nothing waits on a later event.

**Cost.** No L1. The hub's BRISC grows from 26,820 bytes with `one` to 27,432 with `group` at five rows (26,816 to 27,444 at
three, 26,728 to 27,368 at two). Its NCRISC and compute RISCs keep their sizes.

**Checks.**
- With the bit off, every build keeps its binaries: section 6's 227 builds give `elf-rf.txt`'s md5s (section 20), and
  P_1's three kernels are still serve/next's binaries (section 12's check).
- `test_route_reduce_group_in_the_hub`, `test_route_reduce_args`, `test_route_reduce_switch` and the probes' `--builds`
  tests (section 9). The full off-chip suite passes.
- Mock: at 5, 3 and 2 rows, the probe compiles and allocates `K+X`, `K1+X` and `K1+group+X` in one process. The `K+X` and
  `K1+X` hub binaries are the ones that section 17's run measured.

**Chip commands, cheapest first.** Run them as section 14's, from the lane at this commit, with the same environment. The
handshake is `one`'s, but hub 0's loop over the counts is new, so H is a hang test first: one launch pair at two rows with
a short launch timeout. Run F only after H exits 0. F is one process a row count, two rows first: the command line's `group`
build (checked against the references, then repeated), then `--alternate` between `K1+X` and `K1+group+X`. F stops at the
first row count that does not exit 0.

```fish
set -l O ~/flash-next-persistent/wt/reduce-runs/group-(date -u +%Y%m%dT%H%M%SZ)
mkdir -p $O
cd $W
# H. The hang test: two rows, the group build alone.
timeout --signal=TERM --kill-after=15 600 /data/flash-next/python_env/bin/python -I $P/gdn_rows_launch_probe.py \
    --tokens 0,1 --layer 2 --repeats 1 --head rows --split 4 --fused-carry --lean-gates --sender-gates \
    --row-tile --reduce x4,w2,h1,one,group --union-ids --split-links --v-hub --ring-history --rebase-hub --timeout 20 \
    --out $O/h-0,1 > $O/h-0,1.txt 2>&1
echo "H exit $status"
grep -h -E "PROBE (PASS|FAIL)|DIFFERS|Traceback" $O/h-0,1.txt
# F. Only after H exits 0.
set -l K1 s4+fused+lean+sender+tile+x4+w2+h1+one
set -l X ids+links+vhub+ring+rebase
for t in 0,1 0,1,2 0,1,2,3,4
    timeout --signal=TERM --kill-after=15 1800 /data/flash-next/python_env/bin/python -I $P/gdn_rows_launch_probe.py \
        --tokens $t --layer 2 --repeats 1 --head rows --split 4 --fused-carry --lean-gates --sender-gates \
        --row-tile --reduce x4,w2,h1,one,group --union-ids --split-links --v-hub --ring-history --rebase-hub --alternate 10 \
        --builds $K1+$X,$K1+group+$X --out $O/f-$t > $O/f-$t.txt 2>&1
    set -l st $status
    echo "F $t exit $st"
    test $st -eq 0; or break
end
grep -h -E "PROBE (PASS|FAIL)|rounds, every|DIFFERS" $O/f-*.txt
grep -h "PROBE alt" $O/f-*.txt | grep -E "minus|: chip 0's step|hub segments|hub stamps"
```

What the runs decide:
- **The loop.** H prints `PROBE PASS` and exits 0. Exit 3, or the timeout, means a hub waits forever: reset the board and
  run nothing more.
- **Bit-equality.** Each F run prints `PROBE PASS` and `every launch's outputs equal to their references`, for both builds.
- **Cost.** `K1+group+... minus K1+...`, paired by round, should be negative on chip 0's step: about -1 to -3 us at two
  rows, -2 to -6 at three and -5 to -15 at five. Hub 0's segment differences show it event by event: low rank out, block
  out, logits, h' out, u out and the tail's two. If the five-row saving is small, the multicasts themselves are the cost, and
  section 17's second cut is next.

Run `runs/rrgroup-20261221T040325Z` passed H, and F was bit-equal at two, three and five rows. `K1+group+... minus K1+...` on
chip 0's step was +0.3 us at two rows, +0.3 at three and -0.3 at five: no gain, so the flushes are not what a row's part
costs. `group` stays off. Its code stays behind its bit, where a build without the bit does not compile it.

## 19. The hubs' finer stamps (ROUTE_HUB_FINE)

The define `ROUTE_HUB_FINE` adds stamps to the route hubs and changes nothing else. `gdn_rows/op.py` gives it to the hubs
(`FINE_DEFINE`) only with `program(..., fine=True)`; the launch probe asks for it with `--fine-stamps` or the build token
`fine`. It is a diagnostic build: it moves no value, and every build without it keeps its code. The stamps answer two
questions about the five-row launch with `one` (section 17): what fills the 12.5 us before u, and what one row's part of an
event costs hub 0.

**The words.** At the launch's start each hub clears 68 words after the launch's last step's stamp words (`STAMP_OFF + 128
n_steps`; in the probe's one-step launch, words 32 to 99 of the stamp region).
- Words 0 to 6 are clock stamps inside two segments. Inside u out they are the gated values exchanged, PRE's GO, the partial
  rows in (the streamers' projection) and u ready. Inside tail X12 they are the tail's u ready, its GO and GR gathered. On hub
  0 a GO's stamp follows every row's part of the event; on hub r it follows the hub's count on hub 0.
- With `one`, word 8 + 5 (e - 1) + k adds up the clock ticks of event e (1 to 12, in the hub's event order). For k = 0 it is
  the event's own multicasts (on hub r, its unicasts to hub 0), and for k = 1 its own GO (on hub r, its count). On hub 0, k = 2
  is the waits for the other rows' counts, k = 3 their multicasts, and k = 4 their GOs and free counts.

**The probe's lines** (with `--alternate`, for a build with `fine`; chip 0, medians over the rounds):
- `fine stamps`: every hub's seven marks, in us from hub 0's start.
- `hub multicasts`: the rectangles and their cores. A part is one packet a rectangle: the largest part is 8,192 bytes, under
  the NoC's 16,384-byte burst.
- `hub 0's issue`: for each event, its parts and bytes, hub 0's own multicasts and GO, the waits, the other rows' multicasts
  and GOs, and the same divided by R - 1 (a row's).
- `rows' hand-over`: for each event, the mean over rows 1 to R - 1 of the unicasts to hub 0 and the count.

**Cost.** No L1. The hub's BRISC grows from 26,860 bytes to 29,076 at five rows (26,856 to 29,084 at three, 26,768 to
28,964 at two). Each event adds a few clock reads and stores a row, a few tens of cycles against the microsecond a row costs.

**Checks.**
- Without the define, every build keeps its binaries (section 20 changes the R-row builds' addresses; see there), and P_1's
  three kernels are serve/next's binaries.
- `test_route_hub_fine`: each stamp sits in its own `#ifdef`, the marks come in the step's order, the counts sit around
  `one_rows`' wait, multicasts and GO and in `mc`, `mc_go` and `one_signal`, the words fit the stamp region, `op.py` adds the
  define only to a fine build, and the probe's lines read a synthetic view. The full off-chip suite passes.
- Mock: at 5, 3 and 2 rows, `K1+X` and `K1+fine+X` compile and allocate in one process.

**Chip command.** Run it as section 14's, from the lane at this commit, with the same environment. It is one process at five
rows: the `one` build checked against the references, then `--alternate 10` between `K1+X` and `K1+fine+X`. The stamps add no
wait and no handshake, so there is no hang test. This is also the lane's first chip run with section 20's fabric core words,
which the rows lane already runs.

```fish
set -l O ~/flash-next-persistent/wt/reduce-runs/fine-(date -u +%Y%m%dT%H%M%SZ)
mkdir -p $O
cd $W
set -l K1 s4+fused+lean+sender+tile+x4+w2+h1+one
set -l X ids+links+vhub+ring+rebase
timeout --signal=TERM --kill-after=15 1800 /data/flash-next/python_env/bin/python -I $P/gdn_rows_launch_probe.py \
    --tokens 0,1,2,3,4 --layer 2 --repeats 1 --head rows --split 4 --fused-carry --lean-gates --sender-gates \
    --row-tile --reduce x4,w2,h1,one --union-ids --split-links --v-hub --ring-history --rebase-hub --alternate 10 \
    --builds $K1+$X,$K1+fine+$X --out $O/f-0,1,2,3,4 > $O/f-0,1,2,3,4.txt 2>&1
echo "F exit $status"
grep -h -E "PROBE (PASS|FAIL)|rounds, every|DIFFERS" $O/f-0,1,2,3,4.txt
grep -h "PROBE alt" $O/f-0,1,2,3,4.txt | grep -E "minus|: chip 0's step|fine stamps|hub multicasts|issue|hand-over|hub segments"
```

What the run decides:
- **Bit-equality.** It prints `PROBE PASS` and `every launch's outputs equal to their references`, for both builds. Exit 3,
  or the timeout, means a hub or the fabric core waits forever: reset the board and run nothing more.
- **The stamps' own cost.** `K1+fine+... minus K1+...` should be within about 1 us on chip 0's step.
- **The 12.5 us before u.** The `fine stamps` line splits each hub's span from its start into the gated values' exchange, PRE
  (on hub 0, every row's), the projection and u.
- **A row's part on hub 0.** `hub 0's issue` gives a row's multicasts and GO for each event. If a row's time is about the
  same for 640 bytes as for 8,192, the cost is a fixed one a multicast (rectangles times parts), not bytes.
- **The second issuer's estimate.** Hub 0's NCRISC on NoC 0 could take part of the rows. Per event, the most it saves is
  that part of the rows' multicasts and GOs, less what the waits for the rows' counts already hide. Section 24 sums it over
  the events.

## 20. The fabric core's words above the one-row QSA launch's region (RF_BASE)

The one-row QSA launch (P_1) writes its broadcast region on every core but CTRL and the QSA hub: `qc_common.h`'s `QC_REGION`,
the first 32,768 bytes of the hub range, with QC_COMPLETE at 64 and QC_PARAM at 128 nonzero. The route fabric core's counts,
done word and descriptors were at 64, 96 and 128 of the same range. A launch reads them before it writes them, so an R-row
launch after a one-row QSA launch read stale counts and descriptors. That was the rows program's S5.2 hang (the rows lane's
`a1bc58c48c`).

**The change.** `route_rows.hpp` (the rows lane's file) starts the fabric core's words at `RF_BASE = 32768`. RF_COUNT,
RF_DONE, RF_DESC and RF_SLOTS are at RF_BASE + 64, 96, 128 and 1024, and the payload slots end at 136,192 bytes, inside every
R-row hub region. The route hubs and the fabric core take the addresses from the same names. `gdn_rows/op.py`'s
`fabric_words` reads them from the header. `gdn_rows_launch_probe.py` and `route_rows_probe.py` zero RF_BASE to RF_SLOTS on
the fabric core once when they build their rig, as the rows lane's probes do: the counts and the done word cross a launch.

**What changes.** Only the R-row builds: of section 6's 227 builds, the six route hub builds at two, three and five rows
change their BRISC binaries (the addresses are constants), and the three fabric core builds change both RISCs. Every
one-row build and every other kernel keeps its binaries, and P_1's three kernels are still serve/next's. The new reference is
`elf-rf.txt` (`elf-p1b.txt` with those nine builds' new md5s). The hub's BRISC with `one` grows by 40 bytes at five rows
(26,820 to 26,860), from the larger constants.

## 21. Hub 0's commands: where its issue time goes, and the cuts by estimate

Run `runs/fine-20261221T042455Z` (section 19's command) passed, and every launch was bit-equal. `K1+fine+... minus K1+...` was
+0.3 us on chip 0's step. Its stamps, on chip 0 at five rows, show the following.

**PRE is on the step's path.** Hub 0 stamps the gated values exchanged at 59.9 us and its PRE GO, after every row's part, at
74.2. The other hubs hand PRE over by 60.4 to 61.5 us, so hub 0 waits 0.09 us for them in all: the 14.3 us are hub 0's own
issue. Every row's partial rows come in together, at 81.1 to 81.7 us, although row 0's GO went out about 11 us before row 4's.
The streamers take the rows together, so they wait for the last row's GO.

**Hub 0's issue, event by event** (us; a row's figures are the other four rows' divided by four):

| Event | Parts | Own multicasts + GO | Rows' multicasts + GOs | A row's multicasts | A row's GO and free count |
|---|---|---|---|---:|---:|
| PRE | 4 x 3,072 B | 1.97 + 0.73 | 8.55 + 2.73 | 2.14 | 0.68 |
| u | 8,192 B | 0.19 + 1.13 | 1.68 + 3.19 | 0.42 | 0.80 |
| low rank | 640 B | 0.18 + 0.50 | 1.77 + 2.11 | 0.44 | 0.53 |
| block | 1,280 B | 0.43 + 0.38 | 1.66 + 2.52 | 0.42 | 0.63 |
| h | 5,120 B | 0.19 + 0.73 | 1.66 + 2.90 | 0.41 | 0.73 |
| h' 1 | 2,048 B | 0.19 + 0.66 | 0.75 + 2.52 | 0.19 | 0.63 |
| h' 2 | 2,048 B | 0.41 + 0.67 | 1.67 + 2.60 | 0.42 | 0.65 |
| tail u | 8,192 B | 0.21 + 0.81 | 1.52 + 3.26 | 0.38 | 0.82 |
| tail low rank | 640 B | 0.19 + 0.50 | 1.76 + 2.13 | 0.44 | 0.53 |

The waits for the other rows' counts are 0.08 to 0.21 us an event, except at h' 1 (21.97 us: the rows' h' come late). The
tail's h is not an event of this launch, because it is multicast only when the next layer's projection runs (`F_PROJ`), so
the probe's line for it reads 0. The other hubs' hand-over (their unicasts to hub 0, then the count) costs 0.1 to 0.4 us an
event.

**The cost model.**
- Every multicast goes to two rectangles (70 and 40 cores), one packet each. A row's one part costs about 0.42 us whether it
  is 640 or 8,192 bytes, so a multicast command costs about 0.21 us whatever its size. It is 0.27 at PRE, while the four
  chips' exchange is busy, and 0.09 at h' 1, after a 22 us wait on a quiet NoC. A unicast command costs about 0.07 us (hub
  r's four PRE unicasts take 0.29).
- A row's GO is `mc_go` and then `one_rows`' free count:
  1. a flush, so that the row's bytes leave hub 0 first (the GO goes on the other command buffer, `write_reg_cmd_buf`, and
     on Blackhole two command buffers' commands may leave out of order);
  2. the store of the value to the scratch word;
  3. one semaphore multicast a rectangle (4 bytes from the scratch word to the row's GO word);
  4. a flush, after which the GO and the slot's bytes have left;
  5. the free count, one atomic increment on hub r.
- That makes a GO 2 x 0.21 us for its two commands, about 0.07 for the increment, and a flush wait that grows with the
  part's bytes (sent twice, once a rectangle): 0.53 us in all at 640 bytes and 0.80 at 8,192. A GO costs what a part costs,
  command for command.
- So the commands are most of hub 0's time. A step at five rows has 210 multicast commands on hub 0 (the rows' parts 96, the
  rows' GOs 72, its own parts 24 and its own GOs 18), about 42 of its 55 us of issue.

**The cuts, by estimate.** The figures are hub 0's issue time a step at five rows. The part on PRE's path reaches the step;
the rest reaches it only where the streamers wait for a GO.

1. **One rectangle (`rect`).**
   - The two rectangles are runs of columns whose NoC x is contiguous (`bench.geometry`): NoC x 1 to 7 and 10 to 13, over
     all ten rows. Their bounding rectangle holds the same 110 cores and the two columns between them, x 8 and 9, which have
     no Tensix cores.
   - tt-metal's dispatcher multicasts its GO to the whole worker grid in one such rectangle (`dispatch.cpp`'s
     `WORKER_MCAST_GRID` and `NUM_WORKER_CORES_TO_MCAST`), and UMD's whole-grid write does the same. So the NoC delivers a
     multicast only to the Tensix cores inside its rectangle and counts only their acknowledgements.
   - With one rectangle each of hub 0's multicasts is one command, not two: 210 commands become 105, and each part's bytes
     leave once, not twice.
   - Estimate: -15 to -21 us of hub 0's issue (less if a 110-core command costs more than a 70-core one), about -6.5 of it
     on PRE's path. Only the hubs' runtime arguments change; no kernel does.
2. **PRE as one part a row (`join`).**
   - A row's four PRE parts sit side by side in its slot (hub r writes them at the slot's 0, 3,072, 6,144 and 9,216) and go
     to ACT_U + 0, 3,072, 6,144 and 9,216. They are contiguous at both ends: 12,288 bytes, one packet (a burst holds 16,384).
   - Hub 0's record of an event's pieces joins a piece to the one before when its destination continues it, so hub 0 sends a
     row's PRE in one command a rectangle, not four.
   - Estimate: the rows' PRE multicasts go from 8.55 us to about 2, so -6.5 us, all on PRE's path. With `rect`, which has
     already halved them, `join` saves about -3.2 more. Hub 0's own PRE stays four parts: its sources, the X3 slots, are
     3,456 bytes apart.
3. **The GO on its bytes' path (`link`).**
   - The flushes are not the cost: section 18's `group` took seven of a row event's eight flushes away at no gain. What is
     left is the GO's own commands.
   - A linked multicast keeps its path for the next command, so a GO after its bytes does not set the path up again.
     tt-metal's Blackhole matmul sends its data linked, flushes, then sends its semaphore multicast.
   - With `link`, hub 0 sends a row's bytes to a rectangle linked, flushes, then sends the row's GO to that rectangle,
     rectangle by rectangle, then flushes and raises the free count.
   - Estimate: if a multicast command's time is its path's set-up (it costs about three unicasts), up to 0.15 us a GO, so up
     to -5 us over the 36 row events and about -0.6 on PRE's path. If the time is elsewhere, nothing.
4. **Not built.**
   - No flush between the bytes and the GO. The order holds only if the GO goes on the bytes' command buffer, and it saves
     only the flush waits, which `group` showed are not the cost.
   - One write for several rows' GOs, or the GO inside its part's packet. Each row's GO word is the last word of its
     activation region, where the streamers poll it, 22,656 bytes from the next row's, and the only part that ends at the GO
     word is ACT_IDS (the union's, not a rows' event here). Either needs the streamers to poll elsewhere, so their kernels
     would change.
   - Hub 0's own PRE as one part, after a local copy of its four X3 parts (four unicasts, about 0.3 us): about -0.5 us with
     `rect`.
   - The free count every other event, raised by 2: about -1.3 us of issue, off PRE's path.
5. **The second issuer on NoC 0 (built, section 26).** After `rect` and `join`, hub 0's rows' issue is about 20 us a step: 36
   row events of one part command, one GO command, the increment and the flush wait. Hub 0's NCRISC, on NoC 0 while its BRISC
   issues on NoC 1, can take up to half of it, about 10 us, where the rows' parts are on the path. Section 24 estimates it
   from the three cuts' chip run.

Ranked by the estimate: `rect` (-15 to -21 us of issue, -6.5 on PRE's path), `join` (-6.5, all on PRE's path; -3.2 after
`rect`), `link` (0 to -5). With `rect` and `join` together, PRE on hub 0 goes from 14.3 us to about 4.5. None of the three
moves a value: the same bytes reach the same addresses under the same GO values, so every row stays bit-equal. `rect` and
`link` change what the NoC does (a rectangle across columns without Tensix cores, a held path), so their chip run starts
with a hang test.

## 22. Fewer commands on hub 0: `join`, `link` and one rectangle (`rect`)

Section 21's three cuts are built. Each is off by default and each is its own switch, so the chip A/B can take them apart.

- **`RR_JOIN`** (`ROUTE_REDUCE` bit 128, the name `join`; with `one` only). Hub 0's `one_mc` joins a piece to the one before
  it when the piece's destination continues it. Hub r still writes its pieces side by side in its slot, so a joined piece is
  contiguous at both ends. A row's four 3,072-byte PRE parts become one 12,288-byte multicast a rectangle (one packet), and
  h's four parts without `h1` become one of 5,120 bytes. Hub 0's own parts go as before, from their own sources. The
  handshake is `one`'s.
- **`RR_LINK`** (bit 256, the name `link`; with `one` only, and not with `group`). `one_rows` hands each row to `one_link`.
  For each rectangle, the row's bytes go linked (`noc_async_write_multicast(..., linked = true)`), then a flush, then the
  row's GO from the scratch word, unlinked, which ends the chain on the same path. After the last rectangle comes a flush,
  then the row's free count. There is no store: hub 0's own GO left the event's value in the scratch word, the same for every
  row. With two rectangles a row has one flush more than with `one` (a flush before each rectangle's GO); with `rect` it has
  the same two. tt-metal's Blackhole matmul uses the same sequence: its data linked, a flush, then its semaphore multicast.
- **One rectangle** (`gdn_rows/op.py`'s `program(..., one_rect=True)`; the probe's `--one-rect` or the build token `rect`).
  Every row hub's data movement args carry one rectangle, `one_rect(geo.rects)`: the bounding rectangle of the column runs
  (NoC x 1 to 13 and y 2 to 11 in NoC-0 coordinates, 110 cores), its corners in the writer NoC's order, and the loopback flag
  set, as every hub is inside it. The kernel reads the rectangles' count from its args and the args after them from 13 + 6
  n_rects on, so no kernel changes, and every build has the same binaries with or without it. `one_rect` refuses rectangles
  that span different rows or share a column, and any column between them other than Blackhole's 8 and 9.

**Why the bytes and their order are the same.**
- `join` sends the same bytes to the same addresses: a joined piece is its pieces end to end, at its source and at its
  destination.
- `link` keeps every GO after its bytes: each rectangle's GO follows a flush, as in `mc_go`, and a row's free count still
  follows the flush after its last GO. The link only keeps the path; it moves no byte.
- `rect` multicasts to the same 110 cores. The columns between the runs hold no Tensix core, and the destination count is the
  110 cores' acknowledgements.
- So every row's residual stays bit-equal to its one-row launch. The probes check every launch, bit for bit.

**Cost.** No L1 for any of them. At five rows the hub's BRISC is 26,860 bytes with `one`, 26,916 with `one+join` and 26,704
with `one+join+link`: `one_link` replaces the copies of `mc` and `mc_go` that `one_rows` inlines (26,856, 26,912 and 26,704 at
three rows; 26,768, 26,824 and 26,664 at two). `rect` changes no binary: the mock's `K1+join+X` and `K1+join+X+rect` share
their hub binaries.

**Checks.**
- With the bits off, every build keeps its binaries: section 6's 227 builds give `elf-rf.txt`'s md5s, and P_1's three
  kernels are still serve/next's binaries (section 12's check).
- `test_route_reduce_join_and_link_in_the_hub`, `test_gdn_rows_one_rect`, `test_route_reduce_args` and
  `test_route_reduce_switch` (section 9). The full off-chip suite passes.
- Mock: at 5, 3 and 2 rows, the probe compiles and allocates `K1+X`, `K1+join+X`, `K1+join+X+rect`, `K1+join+link+X+rect`
  and `K1+join+link+fine+X+rect` in one process.

**Chip commands, cheapest first.** Run them as section 14's, from the lane at this commit, with the same environment.
- H is a hang test first, because `rect` multicasts across columns without Tensix cores and `link` holds a path. It is one
  launch pair at two rows of the command line's build, `one+join+link` with `--one-rect`, with a short launch timeout. Run F
  only after H exits 0.
- F is one process at five rows. It checks the command line's build against the references, then runs `--alternate 10`
  over five builds: `K1+X`, then the cuts added one at a time (`join`, `rect`, `link`), then the last with the finer stamps.

```fish
set -l O ~/flash-next-persistent/wt/reduce-runs/link-(date -u +%Y%m%dT%H%M%SZ)
mkdir -p $O
cd $W
# H. The hang test: two rows, one+join+link with one rectangle.
timeout --signal=TERM --kill-after=15 600 /data/flash-next/python_env/bin/python -I $P/gdn_rows_launch_probe.py \
    --tokens 0,1 --layer 2 --repeats 1 --head rows --split 4 --fused-carry --lean-gates --sender-gates \
    --row-tile --reduce x4,w2,h1,one,join,link --union-ids --split-links --v-hub --ring-history --rebase-hub --one-rect \
    --timeout 20 --out $O/h-0,1 > $O/h-0,1.txt 2>&1
echo "H exit $status"
grep -h -E "PROBE (PASS|FAIL)|DIFFERS|Traceback" $O/h-0,1.txt
# F. Only after H exits 0.
set -l K1 s4+fused+lean+sender+tile+x4+w2+h1+one
set -l X ids+links+vhub+ring+rebase
timeout --signal=TERM --kill-after=15 3000 /data/flash-next/python_env/bin/python -I $P/gdn_rows_launch_probe.py \
    --tokens 0,1,2,3,4 --layer 2 --repeats 1 --head rows --split 4 --fused-carry --lean-gates --sender-gates \
    --row-tile --reduce x4,w2,h1,one,join,link --union-ids --split-links --v-hub --ring-history --rebase-hub --one-rect \
    --alternate 10 --builds $K1+$X,$K1+join+$X,$K1+join+$X+rect,$K1+join+link+$X+rect,$K1+join+link+fine+$X+rect \
    --out $O/f-0,1,2,3,4 > $O/f-0,1,2,3,4.txt 2>&1
echo "F exit $status"
grep -h -E "PROBE (PASS|FAIL)|rounds, every|DIFFERS" $O/f-0,1,2,3,4.txt
grep -h "PROBE alt" $O/f-0,1,2,3,4.txt | grep -E "minus|: chip 0's step|fine stamps|hub multicasts|issue|hand-over"
```

What the runs decide:
- **The NoC.** H prints `PROBE PASS` and exits 0. Exit 3, or the timeout, means a hub waits forever (a lost acknowledgement or
  a held path): reset the board and run nothing more.
- **Bit-equality.** F prints `PROBE PASS` and `every launch's outputs equal to their references`, for every build.
- **Cost.** Each build's line `... minus K1+...` is paired by round against `K1+X`, so a cut's own effect is the difference
  between its build's line and the line before. On chip 0's step:
  - `join`: about -6.5 us, if the streamers wait for PRE's last GO as section 21 reads the stamps;
  - `rect` (after `join`): about -3.5 us on PRE's path, and up to about -15 more if the other events' issue is on the path;
  - `link` (after both): 0 to -5 us.
- **The new costs a command.** The fine build's `hub 0's issue` line gives a row's part and GO with one rectangle and a linked
  path, against section 21's table.
- **What is next.** If more than about 8 us of hub 0's rows' issue is still on the step after the three, the second issuer
  is next (section 21, item 5). Section 24 estimates it from these runs, and section 26 builds it.

**Measured** (chip 0's step at five rows, paired by round against `K1+X` at 178.9 us; every launch bit-equal, H passed):
`join` -6.1 us, `join+rect` -23.1 (so `rect` -17.0), `join+link+rect` -27.6 (151.4 us), and with the finer stamps -25.7. The
kept build is `K1+join+link+X+rect`.

## 23. One multicast rectangle for the served one-row launches (`OneShot.one_rect`)

Section 22's `rect` changes only the route hubs' runtime arguments, so the served one-row launches can take it with their
binaries unchanged. `OneShot.one_rect` is that switch. It is off by default, and the `best` preset and the README's command
take it.

**What it changes.** `OneShot.hub_rects()` gives the route hub's multicast rectangles: `geo.rects`, the two runs of columns
(NoC x 1 to 7 with 70 cores and NoC x 10 to 13 with 40, y 2 to 11), or with `one_rect` their bounding rectangle alone. The
bounding rectangle comes from `bench.one_rect`, the function the rows' hubs use (gdn_rows/op.py keeps the name). `pieces`
writes those rectangles into the hub's runtime arguments: their count at arg 12, six words a rectangle, then every later
argument from 13 + 6 n on. `route_hub.hpp`'s `mc` and `mc_go`, `fl_hub_dm.cpp` and the one program's route hub block
(`stage3_hubs`) all read the count at run time. So every launch built from `pieces` takes the switch: the GDN layers' and the
QSA layers' route launches, alone or in the one program. CTRL is inside the bounding rectangle, so its loopback flag is set,
as it is for the first run of columns today.

**The switches.**
- Serving: `install.Options.one_rect` sets `one.one_rect` on the route launch that install builds. `PRESETS["best"]` has it
  on, so the server's persistent mode takes it.
- The harness: full.py's `--one-rect`, in the README's command.
- The probes: `--one-row-rect` in gdn_rows_launch_probe.py and route_rows_probe.py. Every round launches row 0 alone with one
  rectangle next to row 0 alone, the two in turns, checks it against row 0's reference and pairs it against row 0 alone
  (`1 row rect minus 1 row`). With it, `--alternate` may run without R-row builds. On the mock it builds that launch too.
- The rows' hubs keep their own switch (`program(..., one_rect=True)`, the build token `rect`). `row_hub_args` refuses a
  one-row block whose hub has other rectangles than `geo.rects`.

**Why every output stays bit-equal.** The bounding rectangle holds the same 110 Tensix cores: NoC columns 8 and 9 hold none,
and the destination count is the 110 cores' acknowledgements. The hub sends the same bytes to the same addresses in the same
order from the same core, and every GO still follows a flush of its bytes. No kernel changes, so P_1's binaries stay
serve/next's.

**Every multicast in the served one-row step that goes to more than one rectangle.** A call is one part's multicast or one
GO; with n rectangles a call is n commands.

| Launch | Hub | Rectangles | Calls a launch | Launches a step | Calls a step | Cut |
|---|---|---:|---|---:|---:|---|
| GDN layer's route | route hub on CTRL | 2 | 24, the tail +4, the projection +5 | 36 | 1,119 | `one_rect`, this section |
| QSA layer's route | route hub on CTRL | 2 | 18, the tail +4, the projection +5 | 12 | 315 | `one_rect`, this section |
| QSA step | QSA hub on (5,8) | 4 | 28 (20 with every query kept) | 12 | 336 (240) | three rectangles: the QSA lane |
| LM head, PLE projection | LM head hub | 2 | 3 | 2 | 6 | one rectangle: the LM head lane |
| GDN heads, the dispatcher's GO, GR's read | | 1 | | | | none |

- **The GDN layer's route.** Parts: OUT 4, u 1, low rank 1, block 1, h 4 (the ring's four parts at one row), ids 1, h' 1 1
  and h' 2 1, so 14. GOs: the prefetch, OUT, u, low rank, block, h, ids, h' 1, h' 2 and the final one, so 10. The tail adds
  u and low rank (a part and a GO each). The projection adds the tail's h (four parts and a GO); its semaphore GO fires only
  between steps, so not in a launch of one step.
- **The QSA layer's route** has no reads and no OUT: 10 parts and 8 GOs.
- **A step.** 36 GDN layers and 12 QSA layers (layer % 4 == 3). The tail runs on layers 1 to 46 (35 GDN, 11 QSA) and the
  projection on 34 launches (23 GDN, 11 QSA). GDN: 864 + 140 + 115 = 1,119 calls; QSA: 216 + 44 + 55 = 315. That is 1,434
  calls and 2,868 commands a step, and one rectangle removes 1,434 of them.

**The estimate.** At five rows, `rect` saved hub 0's own events 3.95 us a launch over 20 calls (PRE -0.78, u -0.62, low rank
-0.27, block -0.31, h -0.37, h' 1 -0.32, h' 2 -0.58, tail u -0.42, tail low rank -0.28), about 0.2 us a call. Its cut on the
step (-17.0 us) matched the estimate of hub 0's issue (-15 to -21). At 0.15 to 0.2 us a call, one rectangle saves about 5.0
to 6.6 us a GDN layer and 4.3 to 5.4 a QSA layer: about 215 to 290 us a step, 3 to 4% of 6.85 ms, if the hub's issue is on
the path, as it is at five rows. At one row the streamers' compute may hide some of it; the chip A/B below measures it.

**For the other lanes (not built here).**
- **The QSA hub** (`qstep.geometry`) leaves both hub cores, (5,8) and (5,9), out of its rectangles, because the streamers'
  region shares its address with both hubs' regions. Its four rectangles in logical columns 0 to 10 and rows 0 to 9 are
  columns 0 to 4 (50 cores), column 5 rows 0 to 7 (8), column 6 (10) and columns 7 to 10 (40). Column 6 and columns 7 to 10
  are apart only by NoC columns 8 and 9, which hold no Tensix core. So three rectangles cover the same 108 cores: columns 0
  to 4, column 5 rows 0 to 7, and columns 6 to 10 (or by rows: rows 0 to 7, then rows 8 and 9 in columns 0 to 4 and in
  columns 6 to 10). Three is the least with the notch at the hubs. It saves 28 commands a QSA launch (20 with every query
  kept) and 336 (240) a step, about 67 (48) us at 0.2 us a command. The QSA hub reads its count at arg 9, so only its host
  arguments change.
- **The LM head hub** (`lm_head/op.py`, `bench.geometry`'s two rectangles) sends one part and two GOs a launch, in two
  launches a step (the LM head and the PLE projection): one rectangle saves 6 commands, about 1.2 us a step.

**Checks.**
- With the switch off every build keeps its binaries: section 6's 227 builds give `elf-rf.txt`'s md5s, and P_1's three
  kernels are serve/next's binaries (section 12's check).
- `test_one_row_one_rect` and `test_gdn_rows_probe_alternate` in test_stage3.py; serving/test_install.py's
  `test_one_rect_sets_the_route_hubs_switch_alone` (the same calls, logs and final state with the switch, which only sets
  `one.one_rect`; the preset and the README's command carry it), and its reference test wires each command without the
  harness's switches the reference does not have (`AFTER_REFERENCE`). The full off-chip suite passes.
- Mock: gdn_rows_launch_probe at five rows with the kept build and `--one-row-rect` builds row 0 alone with one rectangle
  after the one-row launches and builds no kernel again; it also runs with `--one-row-rect` alone. route_rows_probe at three
  rows with `--one-row-rect` has the same route hub builds as without it.

**Measured on the chips** (one row, chip 0's step, paired by round; every launch bit-equal):
- The route-only launch (route_rows_probe): 58.0 us to 54.2, -3.8.
- A GDN layer's launch (gdn_rows_launch_probe): 85.0 us to 79.9, -5.1, inside the estimate of 5.0 to 6.6.
- End to end, 51 tokens, the README's build without `--fuse-gdn-norms-half` and `--fuse-gdn-early`: 6.857 to 6.859
  ms a step without one rectangle, 6.558 with it (-0.30 ms, 4.4%). Layer 4 alone 157.1 us to 150.3, layer 3 194.3 to 189.1,
  layer 47 172.9 to 168.8. With one rectangle all 51 tokens' arrays are bit-equal to the references.

**The README's build with one rectangle.** The README's command adds `--fuse-gdn-norms-half` and `--fuse-gdn-early` to the
build above, and `--one-rect` changes only the route hub's arguments, so its arrays are the references'. Measured on the chips
(`runs/readme-20261221T122641Z`, the lane at `e003daa640`), 51 tokens: **6.329 ms a step** (6.330, 6.329, 6.328), against
6.628 for the same build without one rectangle (NOTES, 2026-12-19). The final, hidden, ids and logits arrays are bit-equal to
`full-nolead-ctx51-20261220T181023Z`'s and `full-srvchk-ctx51-20261220T002144Z`'s, top-1 51 of 51. Layers alone: 4 at 144.0 us,
3 at 188.3, 44 at 144.7, 47 at 168.8. That is the README's table's 51-token row.

The 8K run of the same command did not finish inside its 1,800 s timeout. full.py fills a `--corpus-item` context with
`forward_decode`, one untraced step a token. The hybrid process has no faster fill: it has no prefill, as it does not hold
today's experts, and full.py cannot save a filled state in one process and load it in the next. The fill starts at about
530 s and takes about 358 ms a token (3,072 tokens at 1,627 s), so 8,192 tokens take about 3,450 s before the comparison and
the timing, and the command below gives the run 5,400 s. Until that run, the README's 8K row is the 2026-12-19 build without
one rectangle.

Run these in a fresh process before any R-row probe in the same session: an R-row probe's process can leave device state
that a later one-row process reads.

```fish
set -l O ~/flash-next-persistent/wt/reduce-runs/readme-(date -u +%Y%m%dT%H%M%SZ)
mkdir -p $O
cd $W
set -x QWEN38_CACHE_ROOT $PD/chain-cache
set -x QWEN38_HARDWARE_MODE diagnostic_non_promoting
set -x QWEN38_FUSED final_mixer
set -l best --path hybrid --tail --proj --outproj --fixed bf8 --qsa --fuse --fuse-gdn --fuse-gdn-hold reads \
    --fuse-gdn-split 2 --fuse-gdn-row-sfpu 2 --fuse-gdn-packed --fuse-gdn-packed-taps --fuse-gdn-gates-first --hub-blocks \
    --fuse-gdn-row-ops --fuse-gdn-out-hub --expert-fidelity HiFi3 --fuse-gdn-fast-reads --fuse-gdn-rec-merged --one-program \
    --skip-rout --fuse-gdn-norms-paired --ple-full-row --ple-proj --lm-head logits --helpers 40 --split-links \
    --ple-gate-rows --fuse-gdn-norms-half --fuse-gdn-early gate_rows,gates_early,state_late,norm_own --one-rect --qsa-check \
    --allocated-context 262144
timeout --signal=TERM --kill-after=15 1800 $PY -m models.demos.blackhole.qwen38_flash_next.persistent.full \
    --out $O/t51 $best --time 120 --time-layers 4,3,44,47 > $O/t51.log 2>&1
echo "51 exit $status"
grep -h -E "== hybrid: [0-9.]+ ms a step|alone:" $O/t51.log | cut -c1-200
# the 8K fill is one untraced step a token: about 3,450 s before the comparison and the timing
timeout --signal=TERM --kill-after=15 5400 $PY -m models.demos.blackhole.qwen38_flash_next.persistent.full \
    --out $O/t8k $best --corpus-item long-moby-dick-32704 --context 8192 --qsa-compare 40 --time 120 > $O/t8k.log 2>&1
echo "8K exit $status"
grep -h -E "== hybrid: [0-9.]+ ms a step" $O/t8k.log | cut -c1-200
```

Compare each run's `hybrid.npz` with its reference using `cmp_npz.py`. The two `ms a step` lines are the README's table's
numbers; `grep "context [0-9]* tokens at" $O/t8k.log` shows the fill's progress.

## 24. A second issuer on hub 0 (NoC 0): the estimate

Hub 0's BRISC issues every row's parts and GOs on NoC 1. Its NCRISC, on NoC 0, is mostly idle at rows > 1: it waits on the
exchanges' flags and runs `rank_part`, its half of the logits ranking, between X3 and X4. A second issuer would have the
NCRISC multicast some rows' parts and GOs on NoC 0, each row's GO after its own bytes on the same NoC.

**A row's cost with `join`, `link` and `rect`** (section 22's fine build at five rows, chip 0, from `hub 0's issue`). A row's
part is 0.07 us. Its GO and free count are 0.28 us at 640 bytes (low rank), 0.38 to 0.40 at 2,048 (h'), 0.42 at 5,120 (h),
0.45 to 0.47 at 8,192 (u) and 0.52 at 12,288 (PRE): about 0.27 us plus 0.02 us a KB. The growth with the bytes is the flush
before the GO waiting for the part to leave hub 0's L1, at about 50 bytes a ns. A second issuer on the other NoC sends its
rows' bytes beside the first's.

| Event | Own (parts + GO) | Rows 1 to 4 | Waits | Best split | Its cut |
|---|---:|---:|---:|---|---:|
| PRE | 0.85 + 1.07 | 2.36 | 0.09 | NCRISC 3 rows | 1.56 |
| u | 0.14 + 0.56 | 2.19 | 0.09 | 2 rows | 1.10 |
| low rank | 0.13 + 0.28 | 1.42 | 0.37 | 2 rows | 0.71 |
| block | 0.16 + 0.34 | 1.86 | 0.09 | 2 rows | 0.93 |
| h | 0.13 + 0.42 | 1.98 | 0.18 | 2 rows | 0.99 |
| h' 1 | 0.14 + 0.39 | 1.80 | 22.90 | 2 rows | 0.90 |
| h' 2 | 0.14 + 0.36 | 1.88 | 0.09 | 2 rows | 0.94 |
| tail u | 0.14 + 0.46 | 2.09 | 1.61 | 2 rows | 1.05 |
| tail low rank | 0.13 + 0.28 | 1.42 | 0.34 | 2 rows | 0.71 |
| **Sum** | 6.1 | 17.0 | | | **8.9** |

The split: the NCRISC starts its rows after the BRISC's own parts and a hand-over of about 0.1 us (a flag in L1), while the
BRISC sends its own GO and the remaining rows. An event then takes the longer of the two, and its cut is the rows' time
less that. Two rows each in every event gives 8.5 us, and without the hand-over the table's split gives 9.0. If h's rows
stay on the BRISC, because the NCRISC runs `rank_part` then, it is 7.9.

**Against the bar.** Section 22's cuts reached the step about one to one (`rect` estimated -15 to -21, measured -17.0;
`join` estimated -6.5, measured -6.1), so the second issuer would cut about 7 to 9 us of the 151.4 us step. That is at the
8 us bar, and it is the largest hub cut left, at about 5% of the five-row step. Its costs are a new handshake between hub 0's
two RISCs (so a hang test first), the piece list in L1 for the NCRISC to read, NoC 0's corners, and h's rows on the RISC
that runs `rank_part` next. Section 26 builds it with two rows each at five rows (the 8.5 us split).

## 25. The kept five-row launch (151.4 us) against its floor (133.3 us)

The floor is the one-row launch (85.7 us on chip 0, section 22's F) plus the other four rows' experts' DRAM reads (47.6 us).
The kept build `K1+join+link+X+rect` is 151.4 us, 18.1 above it. Chip 0's segments from F, the kept build's and the one-row
launch's (the fine build's stamps, in section 24 and below, come from the same build with ROUTE_HUB_FINE, 1.7 us longer):

| Segment | Five rows | One row | Growth |
|---|---:|---:|---:|
| u out | 23.6 | 18.0 | +5.6 |
| GRD in | 2.8 | 2.4 | +0.4 |
| X12 | 7.6 | 5.2 | +2.4 |
| low rank out | 4.4 | 2.6 | +1.8 |
| z in | 3.4 | 2.3 | +1.1 |
| block out | 3.3 | 1.5 | +1.8 |
| router in | 1.7 | 1.8 | -0.1 |
| X3 | 4.2 | 1.3 | +2.9 |
| logits | 3.0 | 2.4 | +0.6 |
| ids out | 6.0 | 4.8 | +1.2 |
| gate\|up in | 11.8 | 12.1 | -0.3 |
| h' out | 29.8 | 3.5 | +26.3 |
| y in | 15.3 | 3.5 | +11.8 |
| X4 | 4.2 | 5.0 | -0.8 |
| residual | 1.0 | 1.0 | 0.0 |
| tail X12 | 19.0 | 11.3 | +7.7 |
| tail block_in out | 9.9 | 7.0 | +2.9 |
| **Step** | **151.4** | **85.7** | **+65.7** |

The segments' medians add to 151.0; the step's median is 151.4.

**By cause.** The experts' segments (gate|up in, h' out, y in) grew 37.8 us and the others 27.9.
- **Hub 0's issue of rows 1 to 4 outside the experts: 13.3 us.** PRE 2.4, u 2.2, low rank 1.4, block 1.9, h 2.0, tail u
  2.1 and tail low rank 1.4 (section 24's table). It sits in u out, low rank out, block out, X3 and logits, and the tail's
  segments.
- **Hub 0's issue of the rows' h': 3.7 us,** inside h' out.
- **Waits for the rows' counts outside h' 1: 2.8 us.** Most of it is tail u's 1.6: row 4's y comes in 4 us after the
  others (176.5 against 172.5 us from hub 0's start), as its gate|up comes in last (151.6).
- **The exchanges: 4.5 us.** X12 +2.4 and X3 +2.9 carry five rows' packets; X4 is 0.8 shorter.
- **The union (ids out): 1.2 us.**
- **The rows' tiles on the streamers: about 1.4 us** (GRD, z and the router's reads of five rows).
- **The rest: about 4.7 us:** the gated values' exchange, the PRE projection's five rows and the tail's GR and exchange,
  less the part of h's issue that logits hides.
- **Less the experts' DRAM that earlier phases hide: about -13.5 us.** The experts' segments grew 37.8 us, of which 3.7 is
  hub 0's h' issue, so 34.1 is DRAM: 13.5 less than the floor's 47.6, read while the hubs were busy before gate|up.

So 13.3 + 3.7 + 2.8 + 4.5 + 1.2 + 1.4 + 4.7 - 13.5 = 18.1 us. What is left, largest first:
- hub 0's rows' issue (17.0 us in all, 13.3 outside the experts), where the second issuer would cut about 7 to 9 (section 24;
  built as `two`, section 26);
- the exchanges' rows (4.5), which no cheap kernel change cuts. In F's kept build every row's GRD in ends within 0.5 us
  (79.0 to 79.5 us from hub 0's start), then the rows' X12 end in row order 0.5 to 0.6 us apart (86.4, 87.0, 87.5, 88.1 and
  88.6), and their X3 0.3 to 0.5 us apart (103.8 to 105.6). Each step is one more row's packet on the busiest link: the
  fabric core sends a row's X12 or X3 as one packet (the fabric's packets hold 8,192 bytes), the line's end links carry three
  chips' packets, and a link costs about 0.1 us a KB plus a fixed time a packet (NOTES, 2026-12-19). Row 0's own X12 and X3
  are also 2.2 and 3.1 us longer than one row's, most likely (not measured) because the far chips' row-0 packets wait behind
  the nearer chips' rows at the routers on the way. Reordering the rows moves no byte off the busiest link, and in P_R the
  other two (link, direction) channels belong to the QSA block. Fewer bytes, or a ring over the QB2's fourth link (two chips'
  packets on the busiest link instead of three), would cut it; neither is a kernel change;
- row 4's late experts (the 1.6 us wait at tail u), which is the experts' bank order and DRAM, not the hub.

## 26. A second issuer on hub 0 (`RR_TWO`)

Section 24's second issuer, built. It is off by default and is its own bit, so the chip A/B can take it apart from the kept
build `K1+join+link+X+rect`.

- **`RR_TWO`** (`ROUTE_REDUCE` bit 512, the name `two`; with `one` and `link` only, so never with `group`). Hub 0's NCRISC
  sends rows `two_from(R)` to R - 1's parts of every event on NoC 0, and its BRISC sends rows 1 to `two_from(R)` - 1's on
  NoC 1, as before. `two_from(R)` is R - R / 2: at five rows the BRISC sends rows 1 and 2 and the NCRISC rows 3 and 4, at
  three rows each sends one, and at two rows the NCRISC sends row 1 alone. A row's parts, GOs and free counts so always come
  from the same RISC, on the same NoC, in its events' order.
- **The hand-over** (`two_post`). At an event's GO in `mc_go`, after hub 0's own parts are issued and before their flush and
  its own GO, the BRISC posts the event (`two_signal`, one call in place of `one_signal`'s: `one_signal` on hubs 1 and up,
  `two_post` on hub 0). It first waits until the NCRISC has served the event before last (the served count
  `RH_TWO_DONE` at e - 2 or more), as that event used the same descriptor. It then writes the event's descriptor (the
  pieces' destinations and bytes, the GO value and the GO word) and raises the posted count `RH_TWO_POST` to e. Both counts
  are free words of the row scratch (`RH_ROWS` + 56 and + 60). The two 64-byte descriptors, by the event's parity, and the
  NCRISC's own GO scratch word are in one more page of the staging buffer, after its slots (`two_box`;
  `route_reduce.one_bytes` adds the page).
- **The NCRISC's serve** (`two_serve`). For event e it reads the descriptor and puts the GO value in its scratch word. Then,
  for each of its rows, it waits for the row's count to reach e. For each rectangle it sends the row's bytes from the row's
  slot, linked, then a flush, then the row's GO from its scratch word, unlinked, as `one_link` does. After the last rectangle
  come a flush and the row's free count on hub r. Then it raises the served count to e. Its rectangles are the args'
  rectangles with the corners swapped, as the args hold NoC 1's order (bottom-right first) and NoC 0 starts top-left.
- **When the NCRISC serves.** At rows > 1 the NCRISC's loop walks the step's exchanges and sends nothing, and it runs
  `rank_part` between X3 and X4. Each of its waits (an exchange's flag, and the logits' word `base + 32`) becomes `two_wait`.
  `two_wait` serves every posted event while it waits, and returns once the word is up and nothing is left to serve. It reads
  the word before the posted count, so when it returns it has served every event that the BRISC posted before it raised the
  word. h's rows therefore go out before the NCRISC's `rank_part`, as they went out before the BRISC's. After its last
  exchange, `two_finish` serves until the BRISC's stop.
- **The launch's end** (`two_stop`). Before `one_end`, the BRISC sets the stop bit in the posted count and waits for the
  NCRISC's exit. The NCRISC sets the served count to all ones after its write and atomic barriers. The BRISC then clears both
  words for the next launch. `one_end` then clears hub 0's counts as before, since the NCRISC has waited for its rows'
  counts.

**Why the bytes and their order are the same.**
- The NCRISC sends the same bytes, from the same slots, to the same addresses on the same rectangles' cores, with the same
  GO value to the same GO words. Only the NoC differs.
- A row's GO still follows its bytes on the same NoC and path (linked, then flushed), and a row's free count still follows
  the flush after its last GO, so hub r never overwrites a slot that hub 0 has not read.
- One RISC serves each row, in event order, so a row's events never overtake each other.
- Nothing in the compute changes and no sum changes order, so every row's residual stays bit-equal to its one-row launch.
  The probes check every launch, bit for bit.

**Why it does not hang, and what the hang test checks.**
- The BRISC waits for the NCRISC in one place only: before it posts event e, for event e - 2's serve. The NCRISC serves
  whenever it waits, and between its waits it only runs `rank_part`, which waits for nothing. Its serve of event e - 2 waits
  only for its rows' counts of event e - 2, and those need only the rows' GOs of event e - 3, which it has already sent.
- `test_route_reduce_two_in_the_hub` models the protocol over random interleavings at 2, 3 and 5 rows. Every row gets every
  event's GO once, in order, from one RISC, after its hub wrote the event's slot. No descriptor is overwritten before the
  NCRISC reads it, and nothing waits forever. Without the BRISC's wait for the served count, the model finds an overwritten
  descriptor.
- The model cannot check the NoC itself: NoC 0's multicasts over the one rectangle (across columns 8 and 9, which section
  22's H passed on NoC 1 only) and NoC 0's linked paths. The hang test H runs at two rows, where the NCRISC sends every event
  of row 1, and H3 at three rows, where both RISCs send a row at once.

**Cost.**
- L1: one page (2,048 bytes) more of the staging buffer on every hub at rows > 1.
- Code: at five rows the hub's BRISC is 27,316 bytes with `two` against the kept build's 26,704, and its NCRISC 4,044
  against 1,860. At three rows they are 27,308 and 4,048, and at two rows 27,176 and 4,040.
- The kernel-config buffer: the kept build's five-row program with `two` takes 69,920 of its 70,656 bytes (below).
- The estimate: section 24's split with two rows each, about 8.5 us of hub 0's issue a step, of which the step sees about 7
  to 9 us if the issue is on its path, as section 22's cuts were.

**The kernel-config buffer.** tt-metal gives each program's per-core configuration a ring of 70,656 bytes on every Tensix
core (`finalize_program_offsets`), and refuses a program that needs more. The ring holds, in order, the runtime arguments,
the common runtime arguments, the semaphores, the circular buffers' configuration and the binaries. Each part is the largest
that any kernel group (the cores that share one set of kernels) needs, and every part is aligned to 16 bytes. The route hub's
group has the largest part of each: its five binaries (BRISC, NCRISC and three TRISCs) and its runtime arguments. The mock
cluster builds every binary but counts none of them, so it never refuses a program.
- **What the chips refused.** In `runs/rrtwo-20261221T130816Z`, H and H3 printed `PROBE PASS` and exited 0. F checked the
  command line's build at five rows, then stopped at its first launch of `K1+join+link+two+fine+X+rect`: `Program size
  (72672) too large for kernel config buffer (70656)`. That build's route hub had 30,088 + 4,044 + 15,388 + 12,276 + 9,660
  bytes of binaries, 71,488 with their alignment, more than the ring by themselves.
- **The cut.** `two_signal` puts the BRISC's choice at the GO sites of `mc_go` in one function that is not inlined, so the
  BRISC with `two` is 500 bytes smaller at five rows (27,816 before).
- **The refusal.** The finer stamps with `two` are still over the ring after the cut: on the mock, with the refusal lifted,
  the kept build with `two` and `fine` takes 72,256 bytes at five rows and 72,096 at two. So `gdn_rows/op.py`'s `program`
  refuses them (`fine_refused`), and so does the probe, for `--builds` and for `--fine-stamps`.
- **The count** (`b1/config_ring.py`). It counts a program's ring as `finalize_program_offsets` does, from the program's
  descriptors and the binaries' loadable bytes. On the mock, the probe prints one line for each program it builds
  (`PROBE ring, <launch>: ...`: the largest chip's total, its parts and the kernels that set them, then every chip's total)
  and exits 5 if a program does not fit. For the refused build it counts 72,688 bytes, 16 more than the chips.
- **Every five-row build** (`probes/ring_builds.py`, `probes/ring5.json`). The table holds the ring of every route hub build
  that the probe can make at five rows, from the mock: the 10 issuer sets (`turn`, `one`, `group`, `join`, `link` and `two`
  as `route_reduce.parse` takes them), with and without `union`, `x4`, `h1`, `rebase` and `fine`, with the kept build's other
  switches. That is 288 builds, as the 32 with `fine` and `two` are refused. To these it adds 14 builds with the other head
  forms (`scan`, `s2`, without the fused carry and gates, `reader`, `d5`) and without the rows program's options or with
  `rect`, at two hub builds (one with `two`, one with `fine`). The largest is `one+join+link+two+x4+h1` (with `rebase` or without) at 69,968
  bytes, 688 bytes left. The head forms and the options change only their own kernels' parts, by 48 bytes at most and only
  downward. The kept build `K1+join+link+X+rect` takes 67,120 bytes (3,536 left) and the same with `two` 69,920 (736 left).
  At three rows they take 67,088 and 69,872 bytes, and at two rows 67,040 and 69,728 (928 left).
  `test_route_hub_builds_fit_at_five_rows` checks the table against the route hub's sources (their md5 sums), so a change to
  them needs `ring_builds.py` run again (about 7 minutes on the mock, three processes at a time).

**Checks.**
- With the bit off, every build keeps its binaries. Section 6's 227 builds give `elf-rf.txt`'s md5s, and P_1's three
  kernels are serve/next's binaries (section 12's check). The mock's kept build `K1+join+link+X+rect` keeps its hub binaries
  at 5, 3 and 2 rows (the BRISC's 467bb13445, 2a9a81d32a and cf960d1b5e, and the NCRISC's 2e2d206758).
- `test_route_reduce_two_in_the_hub`, `test_route_reduce_switch`, `test_route_reduce_args`, `test_route_hub_fine`,
  `test_config_ring_counts_as_tt_metal` and `test_route_hub_builds_fit_at_five_rows` (section 9). The full off-chip suite
  passes.
- Mock: at 5, 3 and 2 rows, the probe compiles and allocates the command line's build (`one+join+link+two` with one
  rectangle), `K1+join+link+X+rect` and `K1+join+link+two+X+rect` in one process, and every program fits the ring.

**Chip commands, cheapest first.** Run them as section 22's, from the lane at this commit, with the same environment. Run
no one-row end-to-end check after them in the same session (section 23).
- H is the hang test, at two rows, with the command line's build `one+join+link+two` and one rectangle, and a short launch
  timeout. Run H3 only after H exits 0, and F only after H3 exits 0.
- H3 is the same at three rows.
- F is one process at five rows. It checks the command line's build against the references, then runs `--alternate 10`
  over two builds: the kept build and the same with `two`.

```fish
set -l O ~/flash-next-persistent/wt/reduce-runs/two-(date -u +%Y%m%dT%H%M%SZ)
mkdir -p $O
cd $W
# H, then H3: the hang tests at two rows (the NCRISC sends row 1) and three rows (each RISC sends a row).
for t in 0,1 0,1,2
    timeout --signal=TERM --kill-after=15 600 /data/flash-next/python_env/bin/python -I $P/gdn_rows_launch_probe.py \
        --tokens $t --layer 2 --repeats 1 --head rows --split 4 --fused-carry --lean-gates --sender-gates \
        --row-tile --reduce x4,w2,h1,one,join,link,two --union-ids --split-links --v-hub --ring-history --rebase-hub --one-rect \
        --timeout 20 --out $O/h-$t > $O/h-$t.txt 2>&1
    set -l st $status
    echo "H $t exit $st"
    grep -h -E "PROBE (PASS|FAIL)|DIFFERS|Traceback" $O/h-$t.txt
    test $st -eq 0; or break
end
# F. Only after both hang tests exit 0.
set -l K1 s4+fused+lean+sender+tile+x4+w2+h1+one
set -l X ids+links+vhub+ring+rebase
timeout --signal=TERM --kill-after=15 3000 /data/flash-next/python_env/bin/python -I $P/gdn_rows_launch_probe.py \
    --tokens 0,1,2,3,4 --layer 2 --repeats 1 --head rows --split 4 --fused-carry --lean-gates --sender-gates \
    --row-tile --reduce x4,w2,h1,one,join,link,two --union-ids --split-links --v-hub --ring-history --rebase-hub --one-rect \
    --alternate 10 --builds $K1+join+link+$X+rect,$K1+join+link+two+$X+rect \
    --out $O/f-0,1,2,3,4 > $O/f-0,1,2,3,4.txt 2>&1
echo "F exit $status"
grep -h -E "PROBE (PASS|FAIL)|rounds, every|DIFFERS" $O/f-0,1,2,3,4.txt
grep -h "PROBE alt" $O/f-0,1,2,3,4.txt | grep -E "minus|: chip 0's step"
grep -h "PROBE launch" $O/f-0,1,2,3,4.txt | tail -1
```

What the runs decide:
- **The NoC and the handshake.** H and H3 print `PROBE PASS` and exit 0. Exit 3, or the timeout, means a hub waits forever
  (a lost acknowledgement, a held path on NoC 0, or a count one RISC never raised): reset the board and run nothing more.
- **Bit-equality.** F prints `PROBE PASS` and `every launch's outputs equal to their references`, for every build.
- **Cost.** The line `K1+join+link+two+X+rect minus K1+join+link+X+rect` is paired by round on chip 0's step: about -7 to
  -9 us if the estimate holds. If `two` cuts about 7 us or more, the kept build's mask becomes `x4,w2,h1,one,join,link,two`.
- **A refused program.** Every launch prints `PROBE launch: <what>` (the build and the round in the alternation) before its
  enqueue, so the last such line names a program that tt-metal refuses.
