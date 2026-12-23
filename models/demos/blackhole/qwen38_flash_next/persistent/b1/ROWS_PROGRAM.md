# The rows program (stage S5): one decode program at R rows, with today's step as R = 1

Stage S5 of the rows-first decode (NOTES 30) puts the blocks that stages S1 to S4 proved one at a time (the route at R rows,
the GDN rows head, the QSA launch at R rows) into one program that runs all 48 layers of a verify pass at R rows, with the
helpers kept. This document is the design: how today's one-row step is built, the R-row step's cores and L1, how R = 1 stays
today's program bit for bit, the correctness harness, the build order with what stage S6 adds, the projected tokens a second,
and the open risks; section 5.4 is the off-chip stage S5.0 as it stands (the builder, the checks, the stubs). Nothing here
changes a kernel or an op that P_1 runs. The scripts and modules behind the numbers:

- `analysis/rows_program_l1.py`: every core kind's buffers and its share of the hub range at R = 1 to 5, the core counts, the
  code sizes, and the checks this design rests on (all pass).
- `analysis/rows_program_projection.py`: the verify round at R rows, the drafting, the commit, and the tokens a second from the
  measured acceptance histograms, under five scenarios.
- `b1/fused_ops/rows_program/`: P_R as data (`plan.py`: the launch list, the core maps, the hub-range layout, every multicast
  and broadcast-span write, the checks), the union streamer kernel, and the mock builds (`build.py`).
- `b1/probes/p1_identity.py`: P_1's identity against serve/next (section 3.2); `rows_full.py`: the harness (section 4).

Run any of them off-chip from this lane: `bin/offchip rowsprog py -B $HOME/flash-next-persistent/wt/rowsprog/<P>/<path>`.
Section numbers like "29b" refer to `NOTES.md`.

## 1. Today's one-row step

### 1.1 The launches

A traced step at 51 tokens is 6.520 ms (README, 29c). Each of the 48 layers is one launch of one program, `layer_route`
(`b1/fused_ops/layer_route/op.py`). That program is the union of `attention_route` (a QSA layer: attention, then the route) and
`gdn_route` (a GDN layer: the GDN heads, then the route). Every launch runs every kernel; runtime words pick each kernel's work
(the streamer kernel's word 1 says "QSA layer", the head kernel's word 0 says "GDN layer"). Because all 48 launches are the same
program, the binaries stay in the 70,656-byte kernel-config ring and a launch boundary costs about 1.7 us; a program change
costs 16 to 18 us (section 28).

Layers 0 and 1 are lead launches (`lead.py`, adopted in 29c): the route tail alone, which produces the GDN projection that the
layer's heads need, because no earlier launch ran a tail for them. Outside the 48 launches the step runs the embedding, the PLE
(per-layer embeddings), the final mixer and the LM head as programs of their own.

### 1.2 The cores

On the QuietBox (four Blackhole p300c chips in a 1x4 line), every chip runs the same program on the same cores (110 worker cores):

| Role | Cores | What it does |
|---|---|---|
| CTRL, the route hub | (5, 9) | the layer's norms, gates, router, top-10, softmax, exchanges with the other chips, multicasts to the streamers |
| The QSA hub ("hub 2") | (5, 8), the idle core nearest CTRL (`qstep.second_hub`) | a QSA layer's attention: inputs, fronts, selection, sums, output |
| Streamers | 40, 8 banks of 5 (`bench.geometry`) | every weight stream: the fixed phases, the experts, the projections, the QSA projections and attention products |
| GDN head cores | 24, (0, 1) to (5, 3), two a value head (split 2) | a GDN layer's conv, gates, norms and recurrence; the gated rows into CTRL's X3 slot |
| Helpers | 40 of the 44 cores left (`serving/install.py`: idle minus the head groups) | one or two output tiles of each projection (the GDN output projection's u and the tail's fused projection) |
| Idle | 4 | nothing |

The fabric links are split: the route hub sends on link 0 forward and link 1 backward, the QSA hub on link 1 forward and link 0
backward (`--split-links`). Multicasts go to rectangles: the route's (`bench.geometry`) are column runs over every row, with
loopback for CTRL's run, so they cover every core including the QSA hub; the QSA hub's four rectangles (`qstep`) cover every
core except the two hubs.

### 1.3 How the layers chain

- **Semaphores.** All 16 ids are taken: the route 0 to 6, attention 7 and 8, the handoff 9, GDN 10 to 15 (`attention_route.ids`,
  `gdn_route.ids`). The handoff semaphore on CTRL counts the 24 head cores' signals in a GDN layer, or the QSA hub's in a QSA
  layer; CTRL starts its step when it is full.
- **GO words.** The hubs drive the streamers with GO words in the activation region (`ACT_GO`), which the streamers wait on with
  a signed compare. The values are the same in every launch (one layer a launch), so the route hub multicasts GO = 0 after its
  last phase (`route_hub.hpp`: "every streamer is past its last GO wait: the next launch starts from zero"). The QSA hub resets
  its own GO, PFREE and exchange counters the same way.
- **The residual.** A launch's output residual stays in CTRL's XOUT slot (two slots, by layer parity) for the next launch;
  only layers 0 and 47 copy it to DRAM (`--skip-rout`).
- **Position.** The QSA launch reads P on the device (`QWEN38_QSA_POS device`). The GDN conv ring has four slots and its slot
  addresses depend on P mod 4, so the server replays 8 traces: 4 residue classes times HEAD and TAIL (SERVING.md).
- **The trace.** The 48 launches and the programs around them are captured once per residue class and replayed every step.

### 1.4 Where the step's time goes

The profiled build (`runs/full-prof5-z1-20261219T152833Z`, 6.85 ms, section 28): 84 programs. Layer 0's eager read 124 us, the
PLE 225 us, layer 1's eager read 106 us, the 47 launches of layers 1 to 47 5,789 us (123 us on average: a GDN launch 104 to 117,
a QSA launch 154), the final mixer 72 us, the LM head 372 us; 5.90 ms in the launches and 0.95 ms outside. Since then: the
heads' early start and paired norms (6.63 ms), then the lead launches (6.520 ms). A GDN launch is about 108 to 118 us: the
heads 23.5 us (hub 0's wait), then the hub's step of about 85 us (the exchanges about 17, the hub's math about 25, the experts
about 18, the projections about 10). A QSA launch is about 150 to 155 us: attention 74 us at 51 tokens (136 at 8K) and the
route 77. The 40 helpers save about 244 us a step (about 5 us a launch). At 8,232 tokens the step is 7.242 ms.

### 1.5 What is compiled when

| When | What |
|---|---|
| Once, at install | the `layer_route` program (one variant a shape; `Union.shape` refuses a fifth), the programs around it, the traces |
| Per launch | runtime arguments only: the layer's weight addresses, the layer type, the ring slots of the residue class |
| Per step | nothing: the trace of the position's residue class is replayed |

### 1.6 L1 today

L1 tensors are allocated in lockstep (the same address on every core). From the top (29a): the hub range, 565,376 bytes at
982,656 (the route hub region `oneshot.HUB_BYTES`, a tensor on CTRL; other cores use the same address range for their own
regions: the QSA hub's 552,960-byte region, the streamers' 32,768-byte QSA region); the activation region, 22,656 bytes at
960,000; eleven global semaphores, the projection tensor and a hole. The lowest tensor is at 947,456, so every program's
buffers must fit in 947,456 - 111,616 = **835,840 bytes a core**. A streamer uses 788,992 of it (the fixed-weight ring 326,400,
the route's W buffer 172,800, the QSA buffers 288,512 and two tiny ones), so 46,848 bytes are left.

## 2. The R-row step

### 2.1 Programs

The rows program P_R is one program for one R, compiled with R as a compile-time value, for R = 2 to 5 (R_MAX = 5 for the QSA
rows block). P_1 is today's program, unchanged. Each P_R is a `layer_route`-style union: every launch of a verify pass (36 GDN
layers, 12 QSA layers, the two lead launches) is a launch of P_R, so a verify pass has no program change inside it.

P_R's kernels:

| Kernel | Cores | Blocks |
|---|---|---|
| Streamer | 40 streamers and the helpers | QSA rows streamer block (word 1 = QSA layer), then RouteStreamer at R rows with `RS_ROW_TILE` and `ROUTE_REDUCE` = tile + x4 + w2 + turn + h1 |
| Route hub | CTRL (hub 0) and R - 1 idle cores (hubs 1 to R - 1) | RouteHub at R rows: row r's norms, gates, top-10 and softmax on hub r; hub 0 alone holds the reads |
| Fabric | one idle core | RouteFabric: the chips' exchanges for every row, handed to hub r |
| Head | 48 head cores (split 4) | GdnHeadRows, fused carry, lean gates, sender gates (word 0 = GDN layer) |
| QSA rows hub | hub 2 | the QSA rows hub block, then the handoff of row r's output to hub r |

The streamers, helpers and head cores are the same cores in every launch type; only the runtime words change, as in P_1.

### 2.2 Core maps

110 cores: 40 streamers, CTRL and hub 2 are fixed; the other 68 take hubs 1 to R - 1, the fabric core, the head cores and the
helpers (`rows_program_l1.py`):

| R | Head split | Head cores | Route hubs 1..R-1 + fabric | Helpers | Idle | Helpers, the aggregators on helpers |
|---:|---:|---:|---:|---:|---:|---:|
| 1 (P_1) | 2 | 24 | 0 | 40 | 4 | |
| 2 | 4 | 48 | 2 | 18 | 0 | 16 |
| 3 | 4 | 48 | 3 | 17 | 0 | 14 |
| 5 | 4 | 48 | 5 | 15 | 0 | 10 |
| 2 | 2 | 24 | 2 | 40 | 2 | 40 |
| 3 | 2 | 24 | 3 | 40 | 1 | 38 |
| 5 | 2 | 24 | 5 | 39 | 0 | 34 |

R4's chip placement at five rows (`runs/gdnq-20261220T193125Z`) is the starting point: 48 head cores, hubs (5, 9), (6, 0),
(7, 0), (8, 0), (9, 0), the fabric core (10, 0), hub 2 (5, 8) kept free, 15 idle cores that become the helpers. The QSA rows
block's split form (set B: 40 more cores for the odd rows' products) is not in P_R: there are not 40 cores to spare beside the
head cores, and it gains about 4 us at five rows. P_R uses the base form on the 40 streamers and hub 2.

**The QSA aggregators** (one core a row that sums its row's selection counts and merges its list; 332.5 us at five rows and 8K
against the base form's 393.8, not yet bit-equal) go on head cores 0 to R - 1, which are idle in a QSA launch. Their block is
1,600 bytes of BRISC code (`rows_program/build.py`), so the head kernel grows to about 52,100 bytes and no core is lost. On
helpers they would take up to R of them (the table's last column, about 0.6 us a launch at five rows).

**Split 4 is the default at R > 1.** In the GDN launch at R rows on the chips (S3, `runs/s3alt-20261220T231651Z`, the kept
route build with its switches), chip 0's step is the same at both splits: 114.2 / 145.5 / 206.3 us at 2 / 3 / 5 rows with split
4, and split 2 differs by -0.7 us at five rows and +0.4 at three. From hub 0's start to the last hub's end, split 2 is 6.9 us
longer at five rows and 3.5 at three, because hub 0 waits 56.1 us for the split-2 heads against 47.7 for split 4. Split 4 leaves
15 to 18 helpers instead of 39 or 40; at about 0.125 us a helper a launch (the 40 helpers saved about 5 us a launch at one
row), that costs about 3 us a launch. The two splits are within about 0.3 ms a round of each other (`rows_program_projection.py`);
the probe at S5.1 times both with the helpers on (the switch is a build option; both place the hubs and the fabric core on the
same cores).

**Each launch type at R rows:**

- **GDN layer.** The head cores run GdnHeadRows over the R projection rows; each head group's sender writes row r of the gated
  tile; hub r reads row r (at the tile's address + 32 r) after its handoff semaphore fills. Hub 0 alone waits for the reads.
  Hubs 0 to R - 1 run the route with turns (hubs take turns for each phase's multicasts, in row order), the fabric core does
  the chips' exchanges for all rows and hands row r to hub r, the streamers multiply every row at once with the rows in one
  8x32 tile, and every streamer merges the rows' tens itself. The tail's fused projection writes rows 0 to R - 1 of the next
  layer's projection tiles. Hub 2 is idle.
- **QSA layer.** The streamers run the QSA rows block (the projections at R rows, the key tile rows read once, the per-row
  products paced by PFREE), hub 2 runs the rows hub (each row's front, selection rounds carrying R rows' histograms, sums and
  gate per row, the output projection at R rows) and hands row r of the output to hub r, raising hub r's handoff semaphore.
  The route then runs as in a GDN layer. The head cores are idle.
- **Lead launches (layers 0 and 1).** The R-row tail alone: each hub r takes row r's injection (embedding and PLE output for
  row r) in its own region and the streamers produce rows 0 to R - 1 of the layer's projection.
- **Outside the launches.** In S5 the embedding, PLE, final mixer and LM head run as R one-row passes (the R rows' tokens in
  turn), so S5 changes nothing outside the union. S6 runs them at R rows (section 5.3).

### 2.3 L1: the verdict

**P_R fits at every R up to 5 on every core, with three moves and one hub-range layout. Without the moves the streamers do not
fit from three rows.** Buffers a core (bytes, `rows_program_l1.py`; room 835,840):

| R | Streamer, V as a buffer | Streamer, V in the hub range | Helper | Head, split 4 | Head, split 2 | Route hub | Hub 2 (PART as a buffer) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 809,216 | 694,016 | 405,504 | 351,360 | 453,760 | 116,736 | 497,664 |
| 3 | 866,816 (over) | 694,016 | 405,504 | 377,984 | 480,384 | 116,736 | 497,664 |
| 4 | 924,416 (over) | 694,016 | 405,504 | 392,320 | 494,720 | 116,736 | 497,664 |
| 5 | 982,016 (over) | 694,016 | 405,504 | 406,656 | 509,056 | 116,736 | 497,664 |

A streamer in P_R holds the fixed-weight ring (326,400), the route's W01 ring (6 units, 69,120), the tiny ACT and OUT (1,280),
the rows-in-one-tile buffers (8,704), the QSA buffers (288,512, the one-row set, which the QSA rows block uses unchanged) and
V, the W2 units at R rows (57,600 R). V is what does not fit.

**The three moves:**

1. **V into the hub range on the streamers.** V becomes a buffer at a fixed address inside the hub range (a CB backed by an L1
   tensor, `CBDescriptor` with `buffer` and `address_offset`, `program_descriptors.hpp`). On a streamer the hub range is free
   except for P_R's own regions (section 2.4). That needs an L1 tensor over every core at the hub range's address: the hub
   region tensor is today sharded on CTRL alone (`oneshot.py`: `hub_t = sharded_l1(mesh, [ctrl], HUB_BYTES)`); P_R needs it
   sharded over all 110 cores, at the same size and therefore the same lockstep address, so P_1's arguments do not change.
   Streamer buffers then stay at 694,016 at every R (141,824 left).
2. **The QSA rows hub's PART into a buffer on hub 2.** The QSA rows hub region is 801,792 bytes; the hub range is 565,376.
   PART (335,872 bytes: the input, index-query and histogram exchanges, the cores' histograms and lists, then one row's partial
   sums, then the output slabs) becomes a buffer of hub 2 alone, as the split form's PART_B already is (QSA_ROWS.md 2: a
   327,680-byte CB on the hub core, its address multicast to the streamers as S_PB). Hub 2's buffers are then 497,664. The
   rest of the hub's region (the header, parameters and gated exchange, the R front windows, the landing area and the scratch
   ring: 370,688 bytes) goes at the start of the hub range.
3. **RAW into DRAM.** The rows' raw index keys (12 layers x R x 768 bytes) must last from the verify pass to the commit, across
   other launches and programs; a small DRAM tensor holds them at no measurable cost (768 bytes a row and layer), and
   `QsaRowsCommit` reads them from there.

The aliasing plan in QSA_ROWS.md 4 (the front windows aliased into PART, region 561,152 bytes) is the alternative to move 2; it
alone does not fit P_R's hub-range layout, because the broadcast span below needs the range's middle.

**Code a core** (sums of the RISCs' binaries; the limit is the 70,656-byte kernel-config ring), in the kept builds on the mock
(section 5.6): streamer and helper 55,360 at five rows (the union streamer kernel; 54,016 at two rows and 53,648 at three),
route hub 66,468 at five rows with the kept route and P_1's restore (4,188 left: the tightest), head 50,500 (52,092 with the
aggregator block), QSA rows hub 52,584, aggregator 1,680, fabric 8,944.

**Semaphores:** no new ids. GdnHeadRows exchanges on the GDN ids, every hub's handoff is semaphore 9 on its own core, the turns
and PFREE are memory words. (The QSA split form's DONE_B and AGG semaphores are not in P_R.)

### 2.4 The hub range in P_R

A multicast writes the same address on every core of its rectangle, and both kinds of rectangle cover nearly the whole grid. So
every multicast target must be an address range that every covered core leaves free when the multicast lands. P_1 solves this
with tensors (the activation region) and with the hub range, which each hub uses for its own region and other cores leave free.
P_R has more multicast targets (R activation rows; the QSA rows streamer region S, 129,216 bytes) and more hubs (R route hubs,
the fabric core, hub 2), so it gets one hub-range layout for every R, offsets from the range's base:

| Range | Route hubs (CTRL, 1..R-1) and the fabric core | Hub 2 | Streamers | Head cores, helpers, idle |
|---|---|---|---|---|
| [0, 374,336) | today's layout from MAILBOX to IDS, at today's offsets (367,744) | the QSA rows hub's header, gated exchange, windows, landing area, scratch ring (370,688) | V (57,600 R, at most 288,000) | free |
| [374,336, 503,808): the broadcast span, 129,472 (S's 129,216, then the union's 256) | free | free | free | free |
| [503,808, 565,376) | XOUT .. TAIL with one layer's slots, the injection and staging words, the rows scratch, h1's buffer (59,136) | the 12 layers' QSA rings (49,152), at the one-row hub's own offset | free | free |

The broadcast span carries two things at different times:

- **S**, the QSA rows streamer region, during a QSA launch's attention (hub 2 multicasts parameters, queries, lists, PFREE and
  the activations; the streamers write their own constants and stamps). S starts at the span's base.
- **The activation rows**, R x 22,656 + 256 bytes (113,536 at five rows), during every route phase. They sit at the span's top,
  [503,808 - (R x 22,656 + 256), 503,808), so they never cover S's first kilobyte: its control words (GO, POS, PFREE, PFREE_B,
  PB, PA, HIST, FLAG and ZERO, its first 384 bytes) and its stamps (TRACE, the next 256). S ends 256 bytes below the span's
  top, so the union's 256 bytes (its ready word among them) lie outside it.

Four rules make the sharing safe; S5.0's mock checks and S5.2's chip probe check them:

1. **Ordering.** In a QSA launch the attention finishes on a streamer before that streamer sends its last partial sums, hub 2
   needs every streamer's partial sums before its handoff, and the route's first multicast follows the handoff, so S is dead on
   every streamer before an activation row lands. Launch boundaries separate the route phase of one launch from the attention
   of the next.
2. **Words that cross a launch.** The route's GO words are reset at a launch's end and read at the next launch's start, and S
   overwrites some of them in a QSA launch (from three rows: S's ACT rows, and at five rows its scores and lists, lie under
   them), on the streamers and on the helpers, which receive S but do not run the QSA block. So in P_R hub 2, once every core
   is past its output projection and before it raises the first handoff, multicasts zeros to the GO words of five rows and to
   the union's ready word (6 of its 8 zeroing words), with a write barrier before the handoff. The rows' regions end at the
   union at every R, so these five words are the GO words of every row count: a launch at R rows also clears those that its S
   covered and a later pass at more rows reads. Inside the launch a streamer leaves the QSA block before that zeroing, so it
   holds there (the QSA hold, section 5.6) until the last row's GO word reaches 1: S never writes that word nonzero, and route
   hub R - 1 raises it only after its handoff. S's own control words are reset by hub 2 at the launch's end; they and S's
   stamps (TRACE, 256 bytes) sit in S's first kilobyte, which the activation rows never cover.

   The fabric core's handoff counts and done word (route_rows.hpp RF_COUNT .. RF_DONE) cross a launch too: the fabric core
   clears them at its end and acts on any count it finds from its start, sending the descriptor beside it. P_1 runs between
   P_R's launches, and its QSA launch writes S at the hub range's base on every core but CTRL and the QSA hub (qc_common.h
   QC_REGION, 32,768 bytes; QC_COMPLETE at 64 and QC_PARAM at 128 are nonzero). So the fabric core's words start at RF_BASE,
   32,768, above P_1's S and below the span; the route hubs address them from the same base. A pass's start zeroes them once,
   since L1 may hold another program's bytes there. `plan.check` tests them against P_1's S (`plan.P1_QSA_S`).

   The other way, P_1's launches read some words before they write them, and P_R may have changed them in between.
   `plan.p1_words` lists them, and `plan.check` tests each against P_R's regions and writes at every R. A word P_R uses as P_1
   does must lie only in the regions that use it so. A word P_R overwrites must be written back by one of P_R's own last writes
   (`plan.p1_restores`):

   - **CTRL's five rankers' done words.** P_1's route hub keeps today's layout. After the logits its BRISC waits for rankers 0
     to 3 to raise their done words (TOP_OFF + 128 q + 124, from 499,964), merges the five records into the ten expert ids, and
     clears the words at its end. P_1's QSA and GDN launches both run this hub. The words lie in the broadcast span, where
     the top activation row (row R - 1's h' values) lands on CTRL in every launch of P_R. S does not land there, because the
     QSA rectangles leave out CTRL and hub 2. A stale word passes the wait before the rankers write, and the merge then reads
     stale records as expert ids. Hub 0 zeroes them at P_R's end.
   - **CTRL's MAILBOX words**, NCRISC's exchange index (+ 8) and the ranking turn (+ 32). P_R's route hubs use the same words
     the same way and clear them at their end.
   - **Hub 2's NCRISC exchange index** (QH_NC, + 8). The QSA rows hub uses the same word the same way and clears it at its end.
   - **Hub 2's one-row scaler tile** (QH ONES, 491,520: a bf16 tile with ones in each face's first column, then 2,048 zero
     bytes). The top activation row lands on it in every P_R launch, and no one-row launch writes it. Hub 0 writes it back at
     P_R's end.
   - **Hub 2's nine one-row slots** (QS_SLOT, 444,416 to 481,280: IQ, K, V and Q0 to Q5, a 4,096-byte fp32 tile each). The
     one-row hub's compute reads every slot as a whole tile (the norms' sums of squares and the rotations), and a one-row
     launch writes only some rows of each before the compute reads them (IQ's rows 0 to 3, K's rows 8 to 15, V's and each
     query head's rows 0 to 7: 8,704 bytes, `plan.p1_slot_rows`); the rest, the padding, must be QsaStep.reset's zeros. The
     activation rows land on the
     slots from 458,240 at two rows and on all of them from three rows. Hub 0 zeroes the nine slots at P_R's end.
   - **The streamers' one-row QSA words** under V in P_R: the GO word (0), the 64 zero bytes (448), the unit row after the 48
     query rows (4,608) and the ones tile (6,144). Each streamer writes them back at P_R's end.

   The rest of hub 2's one-row region and of the streamers' one-row QSA region (the exchanges, partial sums, stamps, lists,
   scores and activations) a one-row launch writes before it reads, so P_R may leave them as it likes; the S5.2 probe's
   `--switch p1` runs test that on the chips. The route's two exchange semaphores (global semaphores, cleared by every route
   hub at its end) and the GO slot of P_1's activation tensor (its own tensor below the hub range, on every core of the route's
   rectangles) are outside P_R's reach. That tensor is uploaded on the streamers alone, so OneShot writes the row's ids and GO
   slots as zeros on every core at its start (`oneshot.act_start`); every one-row launch ends with GO zero.
3. **Constants.** Nothing that must persist across launches sits in the span: the route hubs' ONES and MASK stay at today's
   offsets in the low part, and hub 2's rings in the high part. S's constants (the ones tile, the writer's zeros, the unit
   rows) are already rewritten by the streamers at each QSA launch's start (QSA_ROWS.md 2).
4. **Hub 2.** Hub 2 is inside the route's rectangles (CTRL's column), so the activation rows land on it too; its low part ends
   at 370,688 and its rings start at 503,808, both outside the span. It is the sender of S, so S never lands on it. The span
   is inside the one-row QSA hub's region (from its gate slot at 397,312 to its scaler tile, the input, query, K and V slots
   among them), so P_1 keeps its activation row in its own tensor below the hub range, and P_R's end writes back the two
   ranges there that P_1 reads before writing (the slots and the scaler tile, rule 2).

The route hubs' layout is today's below IDS (so CTRL's constants stay where P_1 keeps them) and moves XOUT to TAIL above the
span with one layer's slots (`MAX_LAYERS` 8 to 1: the union runs one layer a launch). The hub's offsets are compile-time named
arguments (`layer.HUB`), so this is a different set of defines for P_R, not new code. Hubs 1 to R - 1 and the fabric core use
the same layout, as R4 does.

### 2.5 Conflicts, and what must be aliased or moved

| Conflict | Where | Resolution in P_R |
|---|---|---|
| V does not fit beside the QSA buffers from three rows | streamers | V in the hub range (move 1) |
| The QSA rows hub region (801,792) is larger than the hub range | hub 2 | PART as a buffer, RAW in DRAM (moves 2 and 3) |
| The activation rows (113,536 at five rows) have no room as a tensor (46,848 left under P_1's buffers) | all cores | the broadcast span, shared with S in time (section 2.4) |
| S overwrites the route's GO words between launches | streamers, helpers | rule 2: hub 2 zeroes the GO words of five rows before its handoff, and the streamers hold after the QSA block until the last row's GO |
| P_1's QSA S overwrites the fabric core's handoff counts between P_R's launches | fabric core | rule 2: the fabric core's words start at RF_BASE (32,768), above P_1's S; zeroed once at a pass's start |
| The QSA rows block's stamps (TRACE) would sit under the activation rows at S's end | streamers | S's stamps next to its control words, in S's first kilobyte |
| CB ids: the GDN launch's route (F 0, W 1, ACT 2, OUT 3), V (4) and row tile (5, 6) collide with the union's attention ids (0 to 10) | streamers | the route at layer_route's ids (F 9 shared, W 11, ACT 12, OUT 13), V 14, the row tile's buffers 15 and 16 (32 ids a core) |
| R4 uses link 0 both ways for the route | fabric core, hub 2 | split links as in P_1: the fabric core on link 0 forward and link 1 backward, hub 2 on link 1 forward and link 0 backward |
| R4 has no helpers | helpers | the streamer kernel's helper words at R rows (the units are the projections' rows-in-one-tile units) |
| The one-row QSA hub's rings sit at 503,808; the rows hub keeps them at 706,560 | hub 2 | the rows hub's rings at 503,808, so P_1 and P_R share them with no copy |
| The QSA rows output goes to a DRAM tensor [1, 1, R, 2560] | hub 2 | hand row r to hub r and raise hub r's handoff semaphore, as the one-row QSA hub hands to CTRL |
| GdnHeadRows reads the conv history from a separate [1, 1, 32, 2560] tensor; the one-row head reads three ring slots | head cores | GdnHeadRows reads the three older ring slots by residue (runtime addresses, as the one-row head), so P_1 and P_R share the conv ring |
| P_R's regions overwrite P_1's hub-range contents (hub 2's one-row region, the streamers' 32,768-byte QSA region, CTRL's five rankers' done words in the span) | hub 2, streamers, CTRL | a restore program when P_1 follows P_R (rule 2 the other way, section 3.3) |

### 2.6 Where one-row state is assumed

| State | P_1 | P_R | Stage |
|---|---|---|---|
| Positions | QSA reads P on the device; GDN ring slots by P mod 4 (residue traces) | rows at P .. P + R - 1; QSA rows reads P on the device; the GDN slots by P mod 4; the device's position advances by n after the commit | S5 (commit-all: n = R), S6 (n from acceptance) |
| The KV write | K|V row at P, block key when P completes a block | rows at P + r written by the rows launch; a rejected row's K|V row is overwritten by the next round before any row reads it (each row masks at its own position) | S4 (done) |
| The raw index-key ring (4 slots a layer) | the one-row launch writes slot P mod 4 | the launch never writes the ring (scratch ring + RAW); QsaRowsCommit copies the first n rows | S5 (RAW to DRAM, P and n as device scalars) |
| The conv window | three older ring slots read, the newest written by the head | the three older slots read by residue; the R rows' q/k/v stay in the projection rows; GdnCommit writes the kept rows into their ring slots | S5 (read path), S6 (GdnCommit) |
| GDN state | updated in place | R prefix slots a layer (R x 786,432 bytes); GdnCommit copies slot a to the state | S5 (commit-all copies slot R - 1), S6 |
| Projection rows | row 0 of the projection tiles | rows 0 .. R - 1 of the same tiles, written by the tail at rows | S3 (done) |
| The gated tile | row 0 into CTRL's X3 slot | rows 0 .. R - 1; hub r reads row r at + 32 r | S3 (done) |
| The residual | CTRL's XOUT slot by parity; DRAM at layers 0 and 47 | hub r's XOUT slot; rows to DRAM [R, 2560] at layers 0 and 47 | S5 |
| OneShot.block and OneShot.proj, the injection | one row in CTRL's region | one row in each hub's region | S5 (lead at rows) |
| Lead launches | the tail alone on one row | the tail alone on R rows | S5 |
| PLE, embedding, final mixer, LM head | one token | S5: R one-row passes; S6: R rows | S5, S6 |
| QSA output | handed to CTRL | handed to hub r | S5 |
| Host loop | `prepare_decode_inputs(token)`, argmax of one row | R tokens in; R logits rows out, argmax a row; acceptance; commit | S5 (harness), S6, S7 |

## 3. R = 1 is today's program; R > 1 is compile-time

### 3.1 Why R is compile-time

NOTES 30 point 7 asked for one program with a runtime R if the one-row step's read-ahead does not shrink. It would shrink: a
single program sized for R_MAX needs V and the activation rows at R_MAX on every launch, and P_1's streamers have 46,848 bytes
left, so the fixed-weight ring (326,400 bytes, the one-row step's read-ahead) would have to give up about 240 KB, and the one-row
step would get slower. The defines differ too (`ROUTE_REDUCE`, `RS_ROW_TILE`, the head form, the hub layout), and today's
kernels compiled without them are the validated binaries. So P_1 stays the validated program and each P_R is a separate compile.

### 3.2 Keeping P_1 byte-identical

- P_1 is built by today's code path with today's flags. The rows builder is a separate path (`b1/fused_ops/rows_union/`, or
  `Union` with `rows=R`), and every rows feature is behind a define or a named argument that P_1 does not get. The blocks
  already follow this rule: S1, S2, S3 and R4 each showed byte-identical binaries with their switch off (md5 of every RISC).
- The one change P_1 sees is the hub-range tensor sharded over all cores (move 1). It keeps its size and its lockstep address,
  so P_1's runtime arguments are unchanged; S5.0 checks the address and dumps P_1's arguments before and after.
- The gate: the md5 of every RISC of every P_1 kernel equal to serve/next's (`8bf2714dc5`, its kernels and arguments) on the
  mock; P_1's runtime arguments equal; then on the chips, 51 tokens bit-equal to `runs/full-lead-ctx51-20261220T175953Z` and
  the traced step no slower than 6.52 ms.

`b1/probes/p1_identity.py` checks the first part off the chips, against the served JIT cache (`jit-cache-next-chip`, the
lead-on reference's), and this branch passes it:

- **Sources (`deps`).** The served kernels (135) compiled 694 files. Four differ from serve/next in this branch, all from the
  merged lanes: `layer_route_head_kernel.cpp` (GdnHeadRows and GdnRowsHead behind their defines), `route_hub_kernel.cpp` and
  `route_hub.hpp` (the rows mode, the named argument `rh_rows`), and `route_streamer.hpp` (the rows mode, the row tile, the
  reduce switches). The other 131 kernels compile from the served files.
- **Arguments (`args`).** One Python file on P_1's argument path differs: `stage3_hubs/op.py`, whose `route_hub` adds the named
  argument `rh_rows` = 1 to P_1's route hub.
- **Binaries (`build`).** The three kernels built on the mock from serve/next's sources and from this branch's, with the
  served build's named arguments, defines, buffer formats and compute configuration: the head kernel, the route hub (with
  `rh_rows` = 1) and layer_route's streamer kernel give the same bytes on every RISC. RouteStreamer's one-row compute is
  serve/next's text (`impl`), and its rows mode is a separate function (`impl_rows`) that the compute takes only at rows > 1,
  so the one-row instantiation compiles as served. `test_p1_identity.py` runs this check as a gate.

### 3.3 Adaptive R (S7)

- **Programs and traces.** P_1 and P_2 to P_5 are compiled at install. Each has its traces: 4 residue classes for each R used,
  times the server's HEAD and TAIL. The trace region grows by about one P_1 trace set for each R kept; S7 measures it and may
  keep only R in {1, 2, 3, 5}.
- **Memory.** One L1 layout serves every P_R (section 2.4), so switching R allocates nothing. DRAM is sized once for R_MAX: the
  GDN prefix slots (5 x 786,432 bytes a layer, 36 layers, about 142 MB a device), RAW, the projection rows kept for the
  commit (MTP5.md 5).
- **Shared state across programs.** The GDN state, the conv ring, the KV cache and block keys (DRAM), the QSA rings (hub 2's L1
  at 503,808 in both), CTRL's constants (the same offsets in both), the global semaphores (tensors). Nothing else crosses a
  step boundary: the residual goes through DRAM at layers 0 and 47, and GO words reset at each launch's end.
- **The switch.** R changes only between rounds, and serving with adaptive R may change it often, so neither direction has a
  restore launch. P_1 to P_R: P_R's launches rewrite their own constants (S's unit rows and ones tile on the streamers, the
  QSA rows hub's scaler tiles in its windows) at their start. P_R to P_1: every P_R launch ends in the state P_1 expects
  (P_1's restore, below), so P_1's next launch may follow any P_R launch. The cost is one program change each way (16 to 18
  us) and the restore's last writes inside each P_R launch.
- **P_1's restore.** Two pieces, compiled into every P_R launch of both kinds (GDN and QSA), and the plan checks that they
  cover every word of `plan.p1_words` that P_R overwrites (`plan.p1_restores`):
  - **Hub 0** (route_hub.hpp `ROUTE_P1_RESTORE`; the route lane's code, needs RR_ONE). With RR_ONE hub 0 sends every row's
    multicasts, so once its writes are acknowledged after `one_end`, nothing of the launch lands on CTRL or hub 2 again. It
    then zeroes CTRL's five rankers' done words of today's layout (TOP_OFF + 128 q + 124) and writes hub 2's one-row scaler
    tile: its own ONES tile (the same 2,048 bytes as QsaStep.reset's) and 2,048 zero bytes from MEM_ZEROS, over the NoC, and zeroes hub 2's nine one-row
    slots (36,864 bytes from MEM_ZEROS, 512 a write). It
    stamps the restore's start and end in the two words after the launch's step stamps and the fine stamps' 68 words.
  - **Each streamer** (the union kernel's BRISC, after the route; runtime word 2, the hub range's base, set on the 40
    streamers alone). It writes back the one-row QSA words that V covers: the GO word, the 64 zero bytes, the unit row and
    the ones tile (545 words), and stamps its start and end in words 14 and 15 of the one-row streamer's stamp words, which
    the one-row launch never uses.
  The restore runs after every route hub's last step stamp, so a probe's launch time without these stamps does not see it;
  the S5.2 probe reads them and reports the launch's last write. P_1's binaries are unchanged: the hub's code sits in the
  rows path under its define, and the union kernel is P_R's alone.
- **The policy.** R per request from the running acceptance; one row when MTP does not pay (decode at long context with
  sampling, section 5.3).

### 3.4 Finding the words a switch misses

A switch is right when the follower launch finds every word it reads before writing it as it would after the host's reset.
`plan.p1_words` lists those words for P_1 and the probes' guards read them before each launch, but a word missing from the
list shows only as a follower that differs. The S5.2 probe's `--hunt` (b1/probes/start_hunt.py) finds such words on the
chips, in one process:

- **The two directions.** `p1`: the leader is a launch at R rows with P_1's restore, started from RowsAttention's reset; the
  follower is the R one-row pairs straight after it; B is the host's one-row reset (QsaStep's reset and CTRL's five done
  words). `device`: the leader is the R pairs, started from the host's one-row reset; the follower is the launch at R rows
  straight after them; B is RowsAttention's reset.
- **A and B.** B is the reset's writes, recorded instead of sent, so it is exactly what the host would write. A is read back
  after the leader over the same bytes. Where they differ, grouped by core kind (hub 2, CTRL, the streamers, the aggregators;
  the same offsets on every core of a kind and every chip), are the candidates. Both are saved (`hunt-<direction>.npz`).
- **The reduction.** Each trial runs the leader, writes B's bytes on the trial's sections over A, runs the follower and checks
  it against the references. It first confirms both ends (all of B: right; none of it: wrong, the hazard reproduced), then
  leaves each section out in turn: kept out if the follower stays right, otherwise split and its parts tried. The splits go by
  core kind, then by layout field (qc_common.h's one-row layout for `p1`, qsa_rows' H, U and S for `device`), then by halves
  down to `--hunt-grain` bytes. An array field (a slot a core, a rank or a round) is halved at the same place in every slot,
  so a word that every core's slot needs costs a few trials, not one a slot.
- **The answer.** Each needed section is printed with its offsets, its field and what the leader left there against B. Those
  are the words the leader's end (P_1's restore, for `p1`) or the follower's start (P_R's, for `device`) must write, and the
  guards must read. A trial whose follower would act on a stale word counts as wrong; a hang ends the run (exit 3).

The same reduction serves a cross-process case (a process that follows another): there A comes from the earlier process and
each trial is a process of its own, so only the coarse levels (by core kind, by field) are affordable.

## 4. The correctness harness for R > 1

**The claim.** Each row r of an R-row step is bit-equal to the one-row step on the same token in sequence: teacher-forced, every
layer's output residual and the final logits.

**The reference.** `full.py` already runs a teacher-forced one-row decode and saves `ids`, `logits`, `hidden`, `final` and, with
`--observe`, `layers` (every layer's output residual a token); `cmp_npz.py` compares two such files key by key, bit for bit,
and names the first differing token. The reference run is the served build with `--observe` over the 51 tokens (its logits
must match `runs/full-lead-ctx51-20261220T175953Z/hybrid.npz`, which has no layers), and one over the 8K captured state.

**The rows run** (`rows_full.py`, beside `full.py`; its own logic is tested with a stand-in backend, `test_rows_full.py`, and the
device backend raises for each piece that is not built yet, `ChipBackend.STUBS`):

1. Feed the prompt with one-row steps on P_1, exactly as the reference does, up to a start position P0.
2. From P0, take the next tokens in groups of R. For each group: the embedding, PLE as R one-row passes; the 48 launches of
   P_R; an observer that reads hub r's output residual after every layer (the same `layer_observer` hook `full.py` uses, one
   row a hub); the final mixer and the LM head as R one-row passes; then commit-all (n = R): the GDN prefix slot R - 1 copied into
   the state and the kept rows' q/k/v into their conv ring slots, in place (gdn.py's in-place `ttnn` copies in S5, which move
   bits exactly; GdnCommit replaces them in S6), `QsaRowsCommit` with n = R, and the served state's counters moved on R tokens.
3. Save the arrays under `full.py`'s keys, token by token, so `cmp_npz.py` compares them with the reference's tokens P0 to
   P0 + kR - 1, and so does every probe's "first differing layer" read-out.

**The cases.** R = 2, 3 and 5; P0 in every residue class (P0 mod 4 = 0 to 3); a group that crosses a block boundary with R = 5
(the raw-key commit path, QSA_ROWS.md 6); the 51-token prompt (QSA selection rounds skipped) and the 8K captured state (every
selection round runs); the traced form against the untraced (as `full.py`'s `traced_step`); and a switch test: R-row groups,
then one-row steps on P_1 after the restore program, then R-row groups again, all bit-equal to the reference.

**The probes it builds on.** `gdn_rows_launch_probe.py` (one GDN layer at R rows against R sequential one-row launches, every
row's residual, block, gated row and prefix slot), `qsa_rows_probe.py` (the QSA layer at R rows against one-row launches at 2K
and 8K, the captured state), `route_rows_probe.py --alternate` (builds timed in one process, judged by chip 0's step to avoid
the chips' launch skew). Each S5 step below extends one of them before the harness takes over at S5.4.

## 5. Build order

### 5.1 S5 in chip-checkable steps

| Step | What | Probe and check | Expected time | Risk |
|---|---|---|---|---|
| S5.0 | Off-chip: the rows union builder (P_R) from the lanes' blocks, the hub-range layout of 2.4, the CB renumbering, split links, helpers at rows, the all-core hub-range tensor | mock builds at R = 2, 3, 5 allocate and enqueue; `rows_program_l1.py` against the builder's own sizes; code sizes; P_1's md5 and arguments unchanged | none on the chips | low: the mock does not check multicast footprints |
| S5.1 | One GDN layer (layer 2) at R rows inside P_R, QSA blocks compiled in and idle | `rows_program_gdn_probe.py` (section 5.5): every row against sequential one-row launches; timed in one process against gdn_rows' kept build and its options build; without helpers (HELPERS_AT_ROWS is not built) | S3 measured the GDN launch at R rows outside the union: hub 0's start to the last hub's end 149.7 / 184.2 / 257.4 us at 2 / 3 / 5 rows (109.6 at one row, no helpers in either); the union should add little | medium: the union's frame at rows (the QSA block's buffers beside the route's, the layout) |
| S5.2 | One QSA layer (layer 3) at R rows inside P_R: attention, the handoff of row r to hub r, the route | `rows_program_qsa_probe.py` (section 5.6) at 8K, synthetic and captured, against R sequential one-row QSA and route pairs; `--canary` fills the activation rows with a pattern before each launch | measured at 8K: 300.9 / 390.4 / 573.0 us at 2 / 3 / 5 rows with the base form, 291.5 / 376.8 / 552.2 with out+in, 513.3 at five with the aggregators (the R pairs 109 / 224 / 454 more); the kept builds and P_1's restore next (section 5.6, K3); less at 2K, where some rows skip the selection rounds | medium: the two lanes' kept builds together, P_1's restore at P_R's end |
| S5.3 | A GDN/QSA pair (layers 2 and 3), two R-row groups with commit-all between | `rows_program_pair_probe.py` (section 5.7): every row of both layers and both groups against the same 2 R tokens one row at a time, the commit-all's state, conv slots and ring after each group; `--between none` chains the launches as P_R runs them, `--one-hub` runs both kinds on one route hub binary | the sum of S5.1 and S5.2 | medium: the chain (the residual kept in the route hubs' L1, the span written by both kinds) and the commit; bit-equal on the chips at 2, 3 and 5 rows (section 5.7); P_R as one program in section 5.8 |
| S5.4a | The lead launch at R rows inside P_R (layer 2 standing in), its GDN launch chained on it, then layer 3 | `rows_program_pair_probe.py --lead` (section 5.9): the lead's outputs fed to the one-row reference, every row of both layers and both groups against it, the lead's outputs the same in every pass; `--one-program` with the lead as a third kind | S5.3's, plus one route launch with no experts | medium: the lead's injection on each hub; one program for the three kinds on the mock (section 5.9) |
| S5.4b | Layers 0 to 3 from the embedding, the lead launches at layers 0 and 1, the PLE as one-row passes | `rows_full.py --layers 4` with the observer, against the reference's first four layers (section 5.10) | about 6 launches | medium: the harness's device backend on the served model's state (ChipBackend.STUBS) |
| S5.5 | Layers 4 to 47 at R rows, the final mixer and the LM head as R one-row passes, and the restore program (P_1 after P_R); traced per residue after | `rows_full.py --observe` at R = 2, 3, 5 (section 5.11): every key bit-equal to the reference (ids, logits, hidden, final, every layer), the per-layer compare naming the first differing layer; `--switch` and a tail for the switch both ways | verify pass about 8.7 / 10.6 / 14.5 ms at 2 / 3 / 5 rows at 51 tokens (section 5.3), plus R - 1 one-row passes of the outer programs (about 0.67 ms each); untraced, the host's program builds take most of a group | medium: everything at once; P_R's strips for all 48 layers beside P_1's in DRAM |
| S5.6 | The S5 gate at R = 1 | P_1's md5 and arguments; 51 tokens bit-equal to the lead-on reference; the traced step | 6.52 ms | low: P_1 is today's program |

Each chip step runs alone on a free board with a timeout; exit 3 (a launch that did not return) means a board reset before the
next run.

### 5.2 What S6 adds

- **The outer programs at R rows:** the embedding for R tokens, the PLE at rows (the full-row PLE and the gate's rows), the
  final mixer at rows, and the LM head at R rows (weight-bound: R rows of logits read the vocabulary once; the LM head's
  streamer block takes R activation rows).
- **GdnCommit** as one program a pass: prefix slot a to the state for the 36 GDN layers, the kept rows' q/k/v to their conv
  ring slots; data movement only, after the pass's writes and before the next verify.
- **QsaRowsCommit wired:** P and n from device scalars, so the commit sits in the trace.
- **Acceptance on the device:** each row's argmax against the next row's draft gives n, written to the scalar the commits and
  the position read, so a round needs no host round trip.
- **The draft layer:** the MTP layer (a QSA-type layer with its own KV cache, the MoE route, the input fusion) as a P_1 launch
  type for the one-row draft steps and a P_R launch type for the alignment pass over the verify rows; the draft LM head (the
  full head, or a vocabulary subset kept in L1: the verify keeps the full head, so only acceptance can move).
- **The round in the harness:** verify, accept, commit, draft, with greedy tokens equal to the one-row run's (51 tokens, and
  the A3 acceptance replay).

### 5.3 Projected round and tokens a second

`rows_program_projection.py` builds the round from measured pieces: the one-row step (6.520 ms at 51 tokens, 7.242 at 8K); the
GDN launch at R rows as S3 measured it on the chips (hub 0's start to the last hub's end on chip 0, the heads included: 109.6 /
149.7 / 184.2 / 257.4 us at 1 / 2 / 3 / 5 rows, four rows estimated midway) on the 36 GDN layers; on the 12 QSA layers the
route's growth (58.5 / 77.6 / 98.6 / 139.4 us, the kept build, one process) and the QSA attention's (8K, base form: 199.5 /
265.2 / 393.8 against 127 at one row); estimates for the helpers lost (3 us a launch at split 4, and 0.125 us a launch for each
aggregator taken from them), the QSA growth at short context (30 us a row: the rounds are skipped there and the products are
short), the outer programs (5 % a row), the drafting (the alignment pass at R rows, then R - 2 one-row draft steps of 150 us
plus the LM head plus 30 us of fusion), the commit (0.2 ms), the program switches (0.06 ms) and the server (0.35 ms a round).
The QSA aggregators' forms are scenarios: 332.5 us at five rows and 8K, and 325.7 with the deep fronts (two to four rows
scale the base form's growth by the same ratio; the split's 321.4 needs set B's 40 cores, which P_R does not have). Tokens a round: `1 + E[min(a, R - 1)]` from the measured
histograms (`mtp5.ACCEPTANCE`).

The round's pieces, scenario A (ms):

| Context | R | GDN layers' growth | QSA layers' growth | outer growth | verify | drafting | round |
|---|---:|---:|---:|---:|---:|---:|---:|
| 51 tokens | 2 | 1.55 | 0.63 | 0.03 | 8.73 | 0.60 | 9.59 |
| 51 tokens | 3 | 2.79 | 1.24 | 0.07 | 10.62 | 1.20 | 12.08 |
| 51 tokens | 5 | 5.43 | 2.45 | 0.13 | 14.53 | 2.41 | 17.20 |
| 8K | 2 | 1.55 | 1.14 | 0.03 | 9.96 | 0.64 | 10.87 |
| 8K | 3 | 2.79 | 2.18 | 0.07 | 12.28 | 1.28 | 13.82 |
| 8K | 5 | 5.43 | 4.21 | 0.13 | 17.01 | 2.56 | 19.83 |

Split 2 instead of split 4 changes a round at 51 tokens by -0.05 / +0.15 / +0.31 ms at 2 / 3 / 5 rows (the measured launches).

Tokens a second through the server (one row: 146 at 51 tokens, 132 at 8K), best R in brackets:

| Scenario | Tool calls, short | JSON, short | Speed bench, short | Decode at 8K, greedy | Decode at 8K, sampled | Tool calls, 8K |
|---|---:|---:|---:|---:|---:|---:|
| A. Today's bit-equal blocks | 253 (5), 1.74x | 242 (5) | 215 (4) | 152 (3), 1.15x | 144 (2) | 220 (5) |
| B. A + the draft LM head on a vocabulary subset | 273 (5), 1.87x | 261 (5) | 230 (5) | 159 (3), 1.21x | 149 (2) | 235 (5) |
| C. B + the QSA aggregators (on head cores) | 272 (5) | 260 (5) | 230 (5) | 164 (3), 1.24x | 153 (3) | 245 (5) |
| D. C + the deep fronts | 272 (5) | 260 (5) | 230 (5) | 164 (3), 1.25x | 153 (3) | 246 (5) |
| E. D + the rows head at NOTES 30's target + the route at its DRAM floor | 306 (5), 2.11x | 293 (5) | 259 (5) | 177 (3), 1.34x | 165 (3) | 274 (5) |

Scenario C counts the aggregators on helpers (the costlier placement); on head cores they cost nothing, and C's short-context
cells equal B's. At R = 2 and 3 (tool calls, scenario A): 193 and 226 tokens a second. The GDN launch's growth is the largest
piece of a five-row round (5.4 ms of 17.2 at 51 tokens): the launch at five rows is 257 us against 110 at one, of which the
route's own growth is about 81 and the heads' wait about 24; scenario E takes 1.8 ms of D's round away. At long context,
acceptance bounds the gain (2.2 tokens a round at three rows), and the QSA attention's growth (267 us a layer at five rows
with the base form, 206 with the aggregators) makes three rows the best. The S6 target in NOTES 30 (tool calls 350 to 480) needs
scenario E and a GDN launch closer to its DRAM floor than S3's.

### 5.4 Stage S5.0 off-chip: the builder, the checks, the stubs

`b1/fused_ops/rows_program/` holds P_R as data and the mock builds:

- **`plan.py`**: the launch list of a verify pass (the embedding, layer 0's lead launch and its own, the PLE, layer 1's lead
  launch, layers 1 to 47: 50 launches of P_R, 36 GDN, 12 QSA, 2 lead); the core map for any R and split from the geometry
  (`geometry_data`; `geometry_mock.json` is the mock cluster's, whose DRAM banks' primary cores differ from the chips', so CTRL
  is (4, 9) there and (5, 9) on the chips, with the same counts); the aggregators' placements and their cost; the hub-range
  layout of section 2.4 as regions a core role; every write that lands on other cores' hub ranges (the S multicast, each
  row's activation row and GO reset, the GO zeroing of rule 2, the QSA handoff to hub r); the words a one-row launch reads
  before writing them (`p1_words`, rule 2 the other way); and `check`, which tests the layout, the writes and P_1's words
  against section 2.4's rules. `test_rows_program.py` covers the launch list, the core maps of section 2.2, the aggregators'
  cost, the checks at R = 2 to 5, P_1's words after P_R, and that the checker flags a write onto a kept region, a hub region
  in the span and a P_1 word said to be shared that P_R overwrites.
- **`kernels/rows_union_streamer_kernel.cpp`**: the streamer kernel of P_R (QsaRowsStreamer, the QSA hold of section 5.6,
  then RouteStreamer at R rows with the row tile and ROUTE_REDUCE), on the streamers and the helpers. The QSA rows block's configuration is the defines
  FRONT and STEP; RouteStreamer's own constant is GO_STEP, so the two headers share one translation unit.
- **`build.py`** at R = 2, 3 and 5 on the mock: the union streamer compiles (54,104 bytes at five rows, 16,552 under the ring),
  the aggregator kernel compiles (1,600 bytes), and P_R's core map with every core kind's buffers allocates under P_1's L1
  tensors: the hub range over all 110 cores (`gdn_rows.hub_range`), V on CB 14 backed by it at offset 0 on the streamers and
  helpers (`gdn_rows.v_in_hub`), and a stand-in for P_1's tensors below it down to 947,456. The mock's L1 ends 24,832 bytes
  higher than the chips', so the build pins the stand-in's bottom to the chips' address and the room for buffers is the
  chips'. GdnHeadRows' buffers with the ring's history (`head_rows.l1(ring=True)`) must equal the plan's. Then the plan's
  checks run with the mock geometry and the measured code. No check fails and none waits on a stub.

The GDN launch's options for the rows program are in this branch and proven on the chips in the GDN launch at 2, 3 and 5 rows
(`plan.LANDED`; REDUCE.md 11): the all-core hub range at the hubs' address, V in it, the union's CB ids (V 14, the row tile 15
and 16), the split links, and GdnHeadRows' history from the conv ring's slots. Two more are in this branch (wt/reduce
`dde0c47b00`): the route's W buffer at the parts' own W id (`gdn_rows.stream_buffers`, 11 in P_R), and the route hubs'
rebased layout (`rebase=True`, `hub_layout(True)`): the hub's low part where it is, and its high part (one layer's XOUT to
TAIL slots, the injection and staging words, the row scratch, h1) from 503,808, with ATTN at 520,960 and the end at 562,944
at most. P_R builds the GDN launch with `program(..., union_ids=True, v_hub=(hub_t, 0), links=SPLIT_LINKS, rebase=True)` and
`head_rows.pieces(..., ring=True)`.

The QSA launch's pieces for the rows program are in this branch too (`plan.LANDED`, wt/qsarows `ce15469dea`, checked on the
mock): `RowsAttention.program(union=True, s_base=..., handoff=..., zero_words=...)` lays the rows hub out as section 2.4 does
(its region below the span, the rings at 503,808, PART a buffer of the hub, the raw keys also in DRAM), puts S at the span's
base with its control words and stamps in its first kilobyte, hands row r's output to route hub r and raises its handoff
semaphore, and zeroes up to 8 words (the rows' GO words and the ready word) before its first handoff; QsaRowsCommit reads P
and n from device scalars. In P_R the aggregators' semaphore is 15, a GDN id a QSA launch leaves free (`plan.AGG_SEM`).

Two more pieces are in this branch. The QSA rows cuts word (wt/qsarows `545023e87e` and `154c5f7cd8`) has five bits. Four
are the hub's: CUT_OUT sends the zeros back to back and the one-write handoff of a whole row, CUT_IN reads the layer input a
tile face at a time, CUT_FTRACE stamps each row's front and the preparation, and CUT_PREP copies the scaler tiles with local
NoC writes. CUT_ROWTILE is the streamers': the projections take the rows in one tile. The route's RR_ONE (wt/reduce
`85758c089e`) is a ROUTE_REDUCE bit, exclusive with TURN, with which hub 0 multicasts every row's events from a staging
buffer. S5.2's probe builds the cuts as options (section 5.6), and RR_ONE through its route switches.

The pieces still being built are named stubs in `plan.STUBS`, each with what P_R needs and what the plan assumes meanwhile:

| Stub | Lane | What P_R needs |
|---|---|---|
| HELPERS_AT_ROWS | wt/reduce | the streamer kernel's helper words at R rows; not built, so P_R runs without helpers at first |
| AGG_IN_HEAD | this lane | the aggregator block in the head kernel, once the aggregators are bit-equal; until then P_R's QSA launch puts them on idle cores |

The QSA launch's own pieces are built in this lane (section 5.6, `plan.LANDED`): QSA_RT_WORDS, ROUTE_HOLD_AT_ROWS (the QSA
hold), ROUTE_QSA_INPUT, QSA_SEM_IDS and GO_ZEROING_ALL_ROWS.

The kinds whose kernels `build.py` does not compile (the route hub at rows, RouteFabric, GdnHeadRows, the QSA rows hub) are
the lanes' own builds, whose sizes the plan carries; P_R's whole-program build follows the stubs above.

`test_p1_identity.py` is the P_1 identity gate of section 3.2 (`p1_identity.py build` on the mock, about 15 s): a change
that alters the bytes of any P_1 kernel it builds fails it.

### 5.5 Stage S5.1: one GDN layer inside P_R

**The launch.** `rows_program/union.py` turns gdn_rows' GDN launch at R rows into P_R's on the streamers, while gdn_rows builds
it: the union streamer kernel (the QSA rows block compiled in and idle, its layer-kind word 0, then the route at R rows), the
QSA block's buffers at layer_route's ids (K 0 to MASK 8, ACT 10, the ring F 9 shared) beside the route's (W 11, ACT 12, OUT 13,
V 14 backed by the hub range, the row tile 15 and 16), and the route's parts at those ids. Everything else is gdn_rows' launch
with the rows program's options: the hub range over every core with V at offset 0, the union ids, the split links, GdnHeadRows
at split 4 with the fused carry, the lean and sender gates and the ring's history, the route's tile, x4, w2, turn and h1, and no
helpers. `union.check_streamer_cbs` checks each built launch's streamer buffers against the union's ids and sizes (17 buffers,
694,016 bytes a streamer, V in the hub range).

**The probe.** `b1/probes/rows_program_gdn_probe.py` is `gdn_rows_launch_probe.py` with that launch: the same inputs, references,
checks, mock report and `--alternate` timing (chip 0's step, hub 0's start to the last hub's end, hub 0's wait for the heads,
each build's paired difference from the first). Its command line's R-row launch is P_R's; in `--builds` the token `union` makes
a build P_R's, and a build without it is gdn_rows' own, so one process times P_R's launch against gdn_rows' kept build and its
options build. Exit 0 all equal, 4 a difference, 3 a launch that did not come back.

**On the mock** (`wt/rowsprog-runs/s51-mock`), at 2, 3 and 5 rows, every build compiles and allocates. The union streamer is
51,360 / 51,432 / 53,308 bytes of code; a streamer's buffers are 694,016 bytes, with 121,088 / 98,432 / 44,928 bytes left
beside the probe's L1 tensors.

**Chip commands, cheapest first.** Run them with the board free (the 256K server down, no other job on the device), from this
lane. Exit 3, or a timeout, means a launch did not come back: reset the board before the next run. Exit 4 means a mismatch,
which the `DIFFERS` lines name.

```fish
source ~/flash-next-persistent/env.fish
set -gx W ~/flash-next-persistent/wt/rowsprog
set -gx TT_METAL_HOME $W; set -gx R $W; set -gx PYTHONPATH $W:$W/ttnn:$W/tools
set -gx TT_METAL_CACHE ~/flash-next-persistent/jit-cache-rowsprog-chip
set -gx TT_MESH_GRAPH_DESC_PATH $W/models/demos/blackhole/qwen38_flash_next/tools/qb2_p300_1x4_line_mesh_graph_descriptor.textproto
set -x QWEN38_CHECKPOINT /data/Qwen3.8-Flash-Next
set -l P $W/models/demos/blackhole/qwen38_flash_next/persistent/b1/probes
set -l O ~/flash-next-persistent/wt/rowsprog-runs/s51-(date -u +%Y%m%dT%H%M%SZ)
set -l S --layer 2 --head rows --split 4 --fused-carry --lean-gates --sender-gates --ring-history --row-tile     --reduce x4,w2,turn,h1 --union-ids --split-links --v-hub
mkdir -p $O
cd $W
# E0. Two rows, P_R's launch alone: the references, then the R-row launch twice, bit for bit.
timeout --signal=TERM --kill-after=15 900 /data/flash-next/python_env/bin/python -I $P/rows_program_gdn_probe.py     --tokens 0,1 $S --repeats 2 --out $O/e0 > $O/e0.txt 2>&1
echo "E0 exit $status"
grep -h -E "PROBE (PASS|FAIL)|PROBE union|PROBE hub range|DIFFERS" $O/e0.txt
# E. 2, 3 and 5 rows, one process a row count: the checks, then ten rounds of the kept build, the options build and P_R's.
set -l K s4+fused+lean+sender+tile+x4+w2+turn+h1
set -l G s4+fused+lean+sender+ring+tile+x4+w2+turn+h1+ids+links+vhub
for t in 0,1 0,1,2 0,1,2,3,4
    timeout --signal=TERM --kill-after=15 1800 /data/flash-next/python_env/bin/python -I $P/rows_program_gdn_probe.py         --tokens $t $S --repeats 1 --alternate 10 --builds $K,$G,$G+union --out $O/e-$t > $O/e-$t.txt 2>&1
    echo "E $t exit $status"
end
grep -h -E "PROBE (PASS|FAIL)|rounds, every|DIFFERS" $O/e-*.txt
grep -h "PROBE alt" $O/e-*.txt | grep -E "minus|: chip 0's step"
```

**On the chips** (`runs/s51-20261221T001253Z`), P_R's GDN launch is bit-equal to the one-row references at 2, 3 and 5 rows,
and the union costs nothing measurable: chip 0's step is 113.9 / 144.8 / 205.3 us for P_R's launch against 113.8 / 144.8 /
206.1 for the kept build. P_R's streamers (the union kernel, the QSA block's buffers, the route at layer_route's ids)
therefore run the GDN layer as gdn_rows' own launch does.

### 5.6 Stage S5.2: one QSA layer inside P_R

**The launch.** `rows_program/qsa_launch.py` builds one QSA layer's launch at R rows as P_R runs it, from qsa_rows'
`RowsAttention.program` (its pieces, which `capture` takes while it builds) and the route's parts (`OneShot.pieces` a row with
`uniform="all"`, the union's route ids, a forced ring, and the handoff semaphore 9 as the input semaphore with one count):

P_R's builds are the two lanes' kept ones. The QSA block takes the QSA lane's kept form, split:deep:agg:xg:union:cuts =
1:1:1:1:1:4095: the deep form, the aggregators, each row's gated values exchanged as soon as the row is gated (xg, a hub
word), the union, and every cut but the diagnostics (out, in, ftrace, tile, prep, heads, keys, atomic, stage, keyed, cands and
phased, the hub's fronts in two halves with `pushes_in`; qsa_rows' `check_cuts` checks their dependences, and with phased the
qsa_rows program gives the hub's O1 3 R pages and its Q 2 R). The route takes the route lane's kept build,
K1+join+link+two+X+rect: the rows in one tile, x4, w2, h1, one, join, link and two (ROUTE_REDUCE: hub 0's NCRISC sends the
last R / 2 rows' parts of every event; RR_GROUP stays off) and one multicast rectangle (gdn_rows' `one_rect_args`, applied
after the row hubs' arguments). On the mock the QSA probe reports the kernel-config ring each build takes on a chip
(b1/config_ring.py) and refuses a build over the 70,656-byte buffer. The probes' other builds stay available as tokens.

- **The 40 streamers** run the union kernel: the QSA rows block (S at the span's base), the QSA hold, the route at R rows
  with V in the hub range, then P_1's restore (section 3.3). With the QSA block's CUT_ROWTILE (the define QR_ROW_TILE) its
  projections take the rows in one tile on the route's row-tile buffers, 15 and 16: qsa_rows allocates them at the same ids,
  formats and pages, and the launch keeps one of each. CUT_HEADS (QR_HEADS) adds buffers 17 to 19 (25,600 bytes a core) and
  the named arguments `qr_hu_cb` (reader and compute), `qr_e8_cb` (compute) and `qr_ao8_cb` (writer and compute). The
  streamers' cuts (keys, atomic, stage, keyed and cands, qsa_rows' STREAM_CUTS) reach the writer as the word `qr_scuts`
  (QR_SCUTS); the hub's cuts are the hub's word. The union kernel's macros mirror `qsa_rows_streamer_kernel.cpp`'s, so both
  kernels take the same arguments in the same order. The GDN launch's union kernel takes the QSA launch's switches
  (`union.gdn_launch(deep=, agg=, qsa_row_tile=, heads=, scuts=, p1=)`), so both launches run one binary.
- **Hub 2** runs the QSA rows hub in the rows program's layout: its region below the span, its rings at 503,808, PART a
  buffer, the raw keys also in DRAM. Its cuts word `qr_cuts` holds the hub's cuts (out, in, ftrace, prep and atomic), and
  `qr_xg` the early exchange. Its fabric connections go forward on link 1 and backward on link 0; the builder opens
  them, since qsa_rows' own launch uses link 0 both ways. Its done semaphores are 7 and 8: `RowsAttention.program` uses 0 and
  1, which are the route's in P_R, so `capture` moves them (QSA_SEM_IDS). `capture` builds each rank's hub kernels while it
  is open, from that rank's own runtime words, and appends the fabric arguments later. It checks that each rank's hub names
  its own rank and semaphore 7. `RowsAttention.program`'s hub function reads its rank's words from its loop when called, so
  a call after the loop would give every chip the last rank's words. Every hub would then run as rank 3: no forward sends,
  and backward multicasts three hops long that run past the line's end. Once every core is past its output projection, the
  hub zeroes the GO words of five rows and the ready word (rule 2). Then it hands row r to route hub r and raises that hub's
  semaphore 9.
- **Route hubs 0 to R - 1** (CTRL, then the placement's cores) run RouteHub at R rows in the rebased layout. They take the
  GDN launch's hub defines: the reads hold is compiled in, and the QSA step's flags leave it off, as layer_route builds a QSA
  layer's hub. Their other compile-time arguments are the QSA parts' own unless `qsa_launch.program` is given a GDN launch's
  hub block (`hub=`), which makes both kinds one binary (section 5.7). Each hub waits for its handoff. Its step's attention-output address is 0, so it reads nothing
  from DRAM and copies STAGE into ATTN as it does after its own read (ROUTE_QSA_INPUT, `route_hub.hpp`). With the QSA hub's
  CUT_OUT the row arrives whole at ATTN in one write: the address is 1, and the hub neither reads nor copies. With RR_ONE
  hub 0 sends every row's multicasts, and at the launch's end it runs P_1's restore (ROUTE_P1_RESTORE, section 3.3), so
  every route hub of P_R takes the restore's defines: today's TOP_OFF, hub 2's scaler tile and slots, and hub 2's NoC
  coordinates.
  P_1's route hub binary is unchanged (the identity gate).
- **The fabric core** runs RouteFabric on the split links.
- **The aggregators**, in the builds that have them, are R QsaRowsAgg cores on P_R's idle cores, with semaphore 15. On the
  mock at five rows these are (4, 1), (4, 2), (9, 2), (9, 3) and (4, 4). The head kernel has no aggregator block yet
  (AGG_IN_HEAD). With CUT_ATOMIC the aggregator kernel takes QR_AGG_ATOMIC and raises the hub's aggregator semaphore once
  more a row; the hub counts that raise itself.
- **The head cores** are not in the launch. P_R as one program (section 5.8) brings them in, idle in a QSA launch.

**The QSA hold.** A streamer's RISCs leave the QSA block at different times. The reader leaves long before the output
projection ends, while S still holds its scores, lists and ACT rows. From three rows, some rows' GO words lie under those, and
hub 2 zeroes them only once every core is past its output projection. Without a hold, two waits could pass on S's bytes:

- the route's reader, which with the kept build's switches reads the union's ids once row 0's GO reaches the ids phase;
- the unpacker, whose first wait checks row 0 before the other rows.

So the union kernel holds every RISC after the QSA block until the last row's GO word reaches 1. That word is the end of S's
fifth ACT row, which only a five-row launch fills, and the row's last 128 bytes are the hub's zero pad. Route hub R - 1 raises
the word only after its handoff, which follows hub 2's zeroing and write barrier. The layer-kind word in the streamers'
arguments carries the word's address (`qsa_launch.last_go`, 64 bytes below the union at every R); a GDN launch's is 0.

The hold also does the one-row kernel's route_hold: the route's weight stream starts after the attention's, so the attention
has DRAM to itself (ROUTE_HOLD_AT_ROWS). `plan.check` tests the word's place at every R.

**QSA_RT_WORDS.** The QSA block takes the same number of words a streamer on every core and in every QSA layer (all twelve
share one strip plan):

| RISC | Words |
|---|---:|
| Reader | 10 |
| Compute | 9 |
| Writer | 19, or 19 + 2R with the aggregators (23 / 25 / 29 at 2 / 3 / 5 rows in the kept form) |

`qsa_caps` takes the counts from the parts, and the QSA launch pads to them. `union.union_rt` pads a GDN launch's arguments
to the same counts. Before them every RISC's arguments start with three words: the route block's first argument, the layer
kind (the QSA hold's word, or 0) and P_1's restore word (the hub range's base on the streamers, 0 elsewhere and in a build
without the restore).

**The probe.** `b1/probes/rows_program_qsa_probe.py` runs layer 3 at 8K, from P = 8188 (plus `--residue`). Its case is
qsa_rows_probe's: synthetic at the captured scales, or with `--capture` the captured 8K cache. Row r's route inputs are
captured token r's (`captures-attn/layer3.npz`). The probe runs four steps:

1. **The reference: R pairs.** Each pair is the one-row QSA launch at P + r (QsaStreamer and QsaHub, the position on the
   device), then the one-row route on CTRL, which reads that launch's output from DRAM (route_rows_probe's one-row build,
   with the tail). The route's activation row is P_1's: its own tensor on the streamers right below the hub range, where
   oneshot keeps it (rule 4). A row at the span's top would land on hub 2's one-row region too and change what the next
   pair's QSA launch reads: its query slots at two rows, its input, index-query, K and V slots at three.
2. **P_R's launch at R rows, from the same state.** For each row it compares the attention output, the kept blocks, the K|V
   row, the residual, the block and the projection row against pair r's. It also checks the whole cache and block-key tensor
   against the reference's, that the ring is untouched, and the GO and ready words after the launch. The kept blocks are
   read from S's lists on a streamer at two and three rows. From four rows the activation rows cover them, and hub 2's copy
   is in its PART buffer, which the partial sums reuse, so there the attention output stands for them.
3. **The commit from device scalars**, n = 1 to R, against the ring that reference pair n - 1 left.
4. **`--alternate N`:** N rounds of the pairs and every build, each launch checked. For each build it reports chip 0's launch
   (hub 2's start to the last route hub's end) and the slowest chip's, hub 2's end, and each route hub's handoff, step start
   and end. The pairs' hub times are summed. Each build's paired difference from the first is reported.

A build is its tokens joined with `+`: `base` (none), `agg`, `deep`, `xg`, the cuts `out` (CUT_OUT with the one-write
handoff), `in`, `ftrace`, `tile` (CUT_ROWTILE), `prep`, `heads`, `keys`, `atomic`, `stage`, `keyed` and `cands`, `phased`, and
`kept`, the QSA lane's kept form (deep, agg, xg and every cut but the diagnostics). Every build has P_1's restore when the route has RR_ONE; `p1off`
leaves it out, so `kept` against `kept+p1off` prices it. `--route` gives the route's switches for every build, by default the
route lane's kept build (`tile,x4,w2,h1,one,join,link,two,rect`). `--canary` fills every streamer's activation rows and union
with a pattern before each launch, all but the GO and ready words, as the route phase before leaves them.

`--switch` says who writes each side's start state where the pairs and P_R meet:

| `--switch` | Before a set of pairs | Before a launch at R rows |
|---|---|---|
| `host` | QsaStep's reset and zeros in CTRL's five done words, as a restore launch would | RowsAttention's reset, bounded to the hub range |
| `p1` (default) | nothing after a build with P_1's restore | RowsAttention's reset |
| `device` | nothing after a build with P_1's restore | nothing |

The rig's first pairs, as a pass's start, and pairs after a `p1off` build always start from the host's writes. The case's
starting state (cache, block keys, rings, inputs) is written before every launch in every mode.

In `--alternate`, a build with P_1's restore also reports the restore's stamps on chip 0, from hub 2's start: hub 0's start
and end, the streamers' latest end and longest restore, and the launch's last write (the latest of the last route hub's end
and the restores' ends). Each build's paired difference from the first is given both to the last route hub's end and to the
launch's last write. The restore runs after every route hub's last step stamp, so only the second sees it.

The rig zeroes the fabric core's words and the route hubs' once when it is built, as a pass's start does. Before each launch
at R rows the probe reads the words that cross a launch and launches nothing if one is not zero: the fabric core's handoff
counts and done word, hub 2's two exchange counters, every streamer's QSA hold word, and on every route hub the five rankers'
done words (the rebased layout's, above the span), the two MAILBOX words and the route's two exchange semaphores. It clears the
route hubs' stamps before every launch.

The other way, before every one-row launch the probe reads the words of `plan.p1_words` that the launch reads before writing
them, and launches nothing if one is not as P_1 leaves it:

- before every one-row launch: CTRL's five done words, its two MAILBOX words and the route's two exchange semaphores (zero),
  and the GO slot of P_1's activation tensor on every core of the route's rectangles (zero);
- before a one-row QSA launch, also: hub 2's NCRISC exchange index and exchange counters (zero) and its whole 4,096-byte
  scaler tile and its nine slots' padding (zero; the slots' rows hold the last one-row launch's vectors), and on every streamer the one-row GO word and 64 zero bytes (zero), the unit row and the ones tile, in one
  read of the region's first 8,192 bytes.

So with `--switch p1` or `device` in `--alternate`, where pairs follow P_R's launches as they do in serving, a word P_1's
restore misses stops the probe with the word named, and a word the plan wrongly counts as written before read shows as a
pair that differs from the first reference set. A one-row launch that does not come back gets its own post-mortem, for each chip: CTRL's step stamps (cleared
before the route), its done words, MAILBOX words and exchange semaphores, the five rankers' first keys, hub 2's one-row stamps
and exchange index, and streamer 0's route and QSA GO words.

If a launch at R rows does not come back, the post-mortem prints, for each chip:

- hub 2's phases in cycles from START, its exchange counters, and its NCRISC's exchange index;
- the fabric core's handoff counts, done word and first descriptors;
- each route hub's start, reads and handoff waits, and how many step stamps it set;
- streamer 0's QSA trace, and its S GO, QSA hold and row 0 GO words.

The chips print in rank order, which is the mesh's device order, and each line names its rank. Hub 2's exchange x counts its
arrivals on counter x mod 2. At its first exchange (the R rows' layer input, R pieces of 1,280 bytes, one packet each at the
fabric's 4,352-byte payload), every chip's first counter reaches 3R: R packets from each other chip. A chip takes the packets
of the ranks below it on their forward sends (hub 2's BRISC, forward link) and those of the ranks above it on their backward
sends (NCRISC, backward link), so rank 0 takes all of its packets backward and rank 3 all forward. The second counter stays 0
until exchange 1, and the exchange index (the word BRISC raises for NCRISC) is x + 1 while exchange x is under way. Rank 0's
fabric core shows a done word of 1 during any launch: its NCRISC has no chip behind it, so it raises the word at once, and
BRISC clears it at the launch's end.

Before the first launch of each build the probe prints that launch's fabric connections (`PROBE fabric` lines). Each line
gives the rank, the core (hub 2 or the fabric core), the RISC, the direction, the link, the router (the ethernet channel the
link resolves to on that chip) and the core's semaphore ids. `qsa_launch.program` refuses a rank whose connections share a
router, as a router's worker channel takes one core. Hub 2 sends forward on link 1 and backward on link 0, and the fabric core
forward on link 0 and backward on link 1, as layer_route's split links give the attention and route hubs. For a bisection on
the chips:

- `--qhub-links F,B` and `--fabric-links F,B` set those links;
- `--drop fabric` leaves out the fabric core, and `--drop route` the route hubs and the fabric core. Such a launch does not
  come back by design (no row's exchange can finish, or the streamers wait at the QSA hold); its post-mortem shows how far
  hub 2 got.

`rows_program_fabric_wrap.py` runs any probe with its connections printed the same way (`FABRIC` lines; exit 6 when two
connections of one program take one router of a chip). Its `--links SPEC=F,B` sets the links of the connections made under a
caller, such as the QSA rows probe's launch at R rows (`qsa_rows/op.py:program`), whose one-row references keep link 0.

Exit codes:

| Exit | Meaning |
|---:|---|
| 0 | every check equal |
| 4 | a difference |
| 3 | a launch that did not come back (reset the board) |
| 5 | a word that crosses a launch was not as the next launch expects, before a launch at R rows or a one-row launch (the `STALE` lines name it; nothing launched) |

**On the chips** (`runs/s52d-20261221T052853Z`, with the route's switches tile, x4, w2, turn and h1, the QSA block's base form
and its single cuts, and the host writing each side's start state), every launch at 2, 3 and 5 rows is bit-equal to its R
pairs: the attention outputs, kept blocks, K|V rows, residuals, blocks and projection rows; the
whole cache and block keys; the commit at n = 1 to R; P_1's pairs after P_R's launches and P_R after the pairs, in ten
rounds; the canary and the captured 8K cache; the cuts out, in, prep and tile; the aggregators. Chip 0's launch, hub 2's start
to the last route hub's end, in us:

| Build | 2 rows | 3 rows | 5 rows |
|---|---:|---:|---:|
| base | 300.9 | 390.4 | 573.0 |
| out+in | 291.5 | 376.8 | 552.2 |
| agg | | | 513.3 |
| agg+out | | | 508.4 |
| R pairs, minus base | +109 | +224 | +454 |

With the kept builds (`runs/merged-20261221T161239Z`: the route's tile, x4, w2, h1, one, join, link, two and one rectangle,
the QSA block's 1:1:1:1:1:4095, P_1's restore on), every step is bit-equal on the chips: K0 and K1 (`--switch p1`, two rounds)
at two and five rows, G1 at two and five rows, the canary at two and five rows, and the captured 8K cache at two rows.

**On the mock** (`wt/rowsprog-runs/s52-mock`), every build compiles and allocates at 2, 3 and 5 rows, with the kept route.
Code, in bytes:

| Kernel | 2 rows | 3 rows | 5 rows |
|---|---:|---:|---:|
| Union streamer, base | 51,772 | 51,752 | 53,636 |
| Union streamer, kept | 54,016 | 53,648 | 55,360 |
| Route hub, kept route with P_1's restore | 66,348 | 66,420 | 66,468 |
| Route hub, kept route without it (`p1off`) | 65,996 | 66,024 | 66,072 |
| QSA rows hub, base | 52,484 | 52,768 | 53,288 |
| QSA rows hub, kept | 51,988 | 51,968 | 52,584 |
| Aggregator, kept | 1,680 | 1,680 | 1,680 |

P_1's restore is 352 to 396 bytes of the route hub's BRISC and 36 bytes of the streamer's (its stamps; its stores are in
every build, behind the runtime word).

Buffers, in bytes a core:

| Core | Base | Kept |
|---|---:|---:|
| Streamer | 694,016 (the union's 17) | 725,760 (20: the deep form's 6,144 and the heads' 25,600 more) |
| Hub 2 | 489,472 | 499,712 |
| Route hub | 116,736 + 24,576 (R - 1): RR_ONE's staging, 141,312 / 165,888 / 215,040 | the same |

The largest, the kept streamer's, leaves 110,336 bytes below the probe's lowest L1 tensor. The mock opens with the chips'
24,576-byte L1_SMALL region (`oneshot.L1_SMALL`, tp_harness's `l1_small_size`), so its L1 addresses and margins are the
chips'. The launch's semaphores are the
route's 0 to 6, the QSA block's 7 and 8, the handoff 9, and the reads hold 12 and prefetch 13 (compiled in, unused). The
builds with the aggregators add 15.

S5.1's GDN launch takes the same union binary and route hub defines (`rows_program_gdn_probe.py --qsa-form kept`, the default, with
`--reduce x4,w2,h1,one,join,link,two --one-rect`; `--no-p1-restore` leaves the restore out; `--fine-stamps` is refused with
two, which it puts over the kernel-config buffer, b1/REDUCE.md 26). It builds at 2 and 5 rows: the streamers' 725,760 bytes leave 77,568 / 9,600 bytes beside that probe's L1 tensors at its launch at R
rows, and its union streamer is the QSA launch's kept one, RISC for RISC (54,016 bytes at two rows). That probe keeps its own L1
to what the launch at R rows needs: the rows' hub range and activation region at the top of L1 with the small tensors below
them, each reference launch's projection row made for it and freed after it, and each repeat's outputs freed before the next.
Before every launch at R rows it prints each core kind's buffers against the room below the lowest L1 tensor and launches
nothing if one does not fit (exit 4).

**Chip commands, cheapest first.** Run them with the board free (the 256K server down, no other job on the device), from this
lane. Exit 3, or a timeout, means a launch did not come back: reset the board before the next run. Exit 4 means a mismatch,
which the `DIFFERS` lines name. Exit 5 means a stale word, which the `STALE` lines name; no reset is needed.

```fish
source ~/flash-next-persistent/env.fish
set -gx W ~/flash-next-persistent/wt/rowsprog
set -gx TT_METAL_HOME $W; set -gx R $W; set -gx PYTHONPATH $W:$W/ttnn:$W/tools
set -gx TT_METAL_CACHE ~/flash-next-persistent/jit-cache-rowsprog-chip
set -gx TT_MESH_GRAPH_DESC_PATH $W/models/demos/blackhole/qwen38_flash_next/tools/qb2_p300_1x4_line_mesh_graph_descriptor.textproto
set -x QWEN38_CHECKPOINT /data/Qwen3.8-Flash-Next
set -l P $W/models/demos/blackhole/qwen38_flash_next/persistent/b1/probes
set -l Q /data/flash-next/python_env/bin/python -I $P/rows_program_qsa_probe.py
set -l C ~/flash-next-persistent/runs/full-ctx8k-today-20261218T161540Z/qsa-capture.npz
set -l O ~/flash-next-persistent/wt/rowsprog-runs/s52-(date -u +%Y%m%dT%H%M%SZ)
set -l G --layer 2 --head rows --split 4 --fused-carry --lean-gates --sender-gates --ring-history --row-tile \
    --reduce x4,w2,h1,one,join,link,two --one-rect --union-ids --split-links --v-hub --rebase-hub
mkdir -p $O
cd $W
# K0. The kept builds, the smallest first: R pairs, one launch at R rows, the commit, with the host writing each side's start
# state (--switch host); two, three and five rows; a 60 s watchdog.
for n in 2 3 5
    timeout --signal=TERM --kill-after=15 900 $Q --rows $n --builds kept --switch host --timeout 60 --out $O/k0-$n > $O/k0-$n.txt 2>&1
    echo "K0 $n exit $status"
end
set -l G2 -h -E "PROBE (PASS|FAIL)|PROBE P |PROBE kept|PROBE commit|kept blocks are not|STALE|DIFFERS|WATCHDOG|hang"
grep $G2 $O/k0-*.txt
# K1. The switch without the host: two rounds at two and five rows, P_1's pairs straight after P_R's launches (P_1's
# restore, the P_1 guard), then with neither side written by the host (--switch device).
for n in 2 5
    for m in p1 device
        timeout --signal=TERM --kill-after=15 900 $Q --rows $n --builds kept --alternate 2 --switch $m --timeout 60 \
            --out $O/k1-$n-$m > $O/k1-$n-$m.txt 2>&1
        echo "K1 $n $m exit $status"
    end
end
grep $G2 $O/k1-*.txt; grep -h -E "rounds, every|alt pairs, round" $O/k1-*.txt
# H1. The words the switch misses (section 3.4), two rows, both directions: the checks (K0's, from the host's resets), then
# the hunt; then five rows, where the activation rows cover most of S and hub 2's scaler tile.
for n in 2 5
    timeout --signal=TERM --kill-after=15 2400 $Q --rows $n --builds kept --hunt p1,device --timeout 60 --out $O/h1-$n > $O/h1-$n.txt 2>&1
    echo "H1 $n exit $status"
end
grep -h -E "PROBE (PASS|FAIL)|PROBE hunt .*(B is|trials|NEEDED|  chip)|STALE|WATCHDOG|hang" $O/h1-*.txt
# G1. The GDN launch with the kept route and the kept QSA form compiled in, P_1's restore on: two and five rows.
for t in 0,1 0,1,2,3,4
    timeout --signal=TERM --kill-after=15 900 /data/flash-next/python_env/bin/python -I $P/rows_program_gdn_probe.py \
        --tokens $t $G --repeats 2 --out $O/g1-$t > $O/g1-$t.txt 2>&1
    echo "G1 $t exit $status"
end
grep -h -E "PROBE (PASS|FAIL)|PROBE union|PROBE L1 at|DIFFERS|does not fit" $O/g1-*.txt
# K2. Two and five rows: the canary, then the captured 8K cache.
for n in 2 5
    timeout --signal=TERM --kill-after=15 900 $Q --rows $n --builds kept --canary --out $O/k2-$n > $O/k2-$n.txt 2>&1
    echo "K2 $n exit $status"
end
timeout --signal=TERM --kill-after=15 900 $Q --rows 2 --builds kept --capture $C --out $O/k2c > $O/k2c.txt 2>&1
echo "K2c exit $status"
grep $G2 $O/k2-*.txt $O/k2c.txt
# K3. The cost: ten rounds at 2, 3 and 5 rows, the R pairs against the kept build, the kept build without P_1's restore and
# the base form, every launch checked; the pairs follow each build in turn (--switch p1).
for n in 2 3 5
    timeout --signal=TERM --kill-after=15 2400 $Q --rows $n --builds kept,kept+p1off,base --alternate 10 --out $O/k3-$n > $O/k3-$n.txt 2>&1
    echo "K3 $n exit $status"
end
grep -h -E "PROBE (PASS|FAIL)|rounds, every|DIFFERS" $O/k3-*.txt
grep -h "PROBE alt" $O/k3-*.txt
# The bisection, only for a launch at R rows that stops at hub 2's first exchange, cheapest first (B4 and B5 end in a reset
# by design).
set -l QW /data/flash-next/python_env/bin/python -I $P/rows_program_fabric_wrap.py
set -l S --rows 2 --contexts 8192 --residues 0 --forms 1:0,1:0:0:0:1 --timeout 30
set -l G1 -h -E "PROBE (PASS|FAIL)|PROBE fabric|FABRIC|STALE|DIFFERS|WATCHDOG|hang"
# B1. The QSA rows probe alone, from this tree: its hub on link 0 both ways; the streamers' form and the rows program's
# layout. Expected PASS (exit 0).
timeout --signal=TERM --kill-after=15 300 $QW -- $P/qsa_rows_probe.py $S --out $O/b1 > $O/b1.txt 2>&1
echo "B1 exit $status"; grep $G1 $O/b1.txt
# B2. B1 with the launch at R rows on P_R's hub 2 links (forward 1, backward 0); the references keep link 0.
timeout --signal=TERM --kill-after=15 300 $QW --links qsa_rows/op.py:program=1,0 -- $P/qsa_rows_probe.py $S --out $O/b2 > $O/b2.txt 2>&1
echo "B2 exit $status"; grep $G1 $O/b2.txt
# B3. E00 with hub 2 on link 0 both ways and the fabric core on link 1 both ways.
timeout --signal=TERM --kill-after=15 300 $Q --rows 2 --builds base --timeout 30 --qhub-links 0,0 --fabric-links 1,1 --out $O/b3 > $O/b3.txt 2>&1
echo "B3 exit $status"; grep $G1 $O/b3.txt
# B4. E00 without the fabric core: exit 3 by design (reset the board); does hub 2 get past XIN, to END?
timeout --signal=TERM --kill-after=15 300 $Q --rows 2 --builds base --timeout 30 --drop fabric --out $O/b4 > $O/b4.txt 2>&1
echo "B4 exit $status"; grep $G1 $O/b4.txt
# B5. E00 without the route hubs and the fabric core: exit 3 by design (reset the board); hub 2 at END?
timeout --signal=TERM --kill-after=15 300 $Q --rows 2 --builds base --timeout 30 --drop route --out $O/b5 > $O/b5.txt 2>&1
echo "B5 exit $status"; grep $G1 $O/b5.txt
```

K0 comes first: the kept builds at R rows against the R pairs, with the host writing both sides' start state, at the three
row counts. H1 names the words each direction of the switch misses, with the checks from the host's resets first; its NEEDED
lines are what P_1's restore (`p1`) and P_R's start (`device`) must add, and the guards must read. K1 then takes the host out of the switch: with `p1` the pairs run straight after P_R's launches, so they must
equal the first reference set behind P_1's restore and the P_1 guard; with `device` P_R also runs straight after the pairs.
At five rows the activation rows cover most of S and hub 2's scaler tile, so K1 there is the restore's hardest case. G1
confirms the GDN launch with the same binaries. K2 adds the canary and the captured cache. K3 prices the kept build against
R pairs, the cost the projection of section 5.3 assumes, and P_1's restore: `kept+p1off minus kept` to the launch's last
write is the restore's cost, and the restore stamps show whether it extends the launch past the last route hub's end. B1 to B5
bisect a launch at R rows that stops at hub 2's first exchange: B1 is the control (the QSA code of this tree in its own launch), B2 adds P_R's hub links alone, B3
is P_R with hub 2 back on its standalone links, and B4 and B5 remove the fabric core's connections and the whole route; in
each, hub 2 reaching END in the post-mortem clears what was removed.

### 5.7 Stage S5.3: a GDN/QSA pair inside P_R

**The chain.** Layer 2 (GDN) and layer 3 (QSA) run as P_R's two launch kinds back to back, as a verify pass runs them, with
commit-all after each group of R rows. No kernel changes for the chain. Only runtime arguments link the launches:

- **The residual.** Route hub r keeps row r's new residual in its own region at XIN (8,192 bytes above the region's base,
  in the low part, which the rebased layout does not move). The next launch's step reads it there when its residual address
  (step word 3) is 0. So layer 3's route takes layer 2's output residual from L1, as the served chain does on CTRL. The
  host's resets between launches write hub 2, the streamers and the aggregators, never the route hubs' regions.
- **The block.** Route hub r's tail writes the next layer's input row through the gamma tensor's accessor (interleaved DRAM,
  2,048-byte pages) as two 32-byte pieces at offsets 0 and 512 of its block address: row 0 of a tile's faces 0 and 1. Given
  the address of the QSA launch's input tensor ([1, 1, R, 2560], 640 columns a chip) plus 32 r, the hub writes that
  tensor's row r, which is where the QSA rows hub reads row r. The probe's `RowOf` gives that address (rows 0 to 15, a
  tile's top faces).
- **The injection** of each layer is its own tensor, a row each.
- **The layout.** Both kinds use the rows program's layout: the hub range over every core with V at its offset 0, and the
  activation rows at the span's top (`plan.act_rows`). The one-row references take P_1's activation tensor below the hub
  range. In this pair, P_R's GDN launch also takes its activation rows in the span; S5.1's probe gives them a tensor of their
  own. So between two QSA launches, the GDN route's multicasts write the span on every core of its rectangle, including the
  streamers' and the aggregators' S.
- **The binaries.** The streamers and the fabric core run the same binaries in both kinds, and the layer-kind word picks the
  streamers' block. The heads run only in the GDN launch, and hub 2 and the aggregators only in the QSA launch. The route
  hubs take the same defines in both kinds, but by default their other compile-time arguments are each launch's own. The GDN launch has the output projection's GO stride (11 against 10) and the gated
  tensor's accessor, where the QSA launch has gamma's twice. `qsa_launch.program(hub=)` gives the QSA launch the GDN launch's
  hub block, so both kinds run one route hub binary, as layer_route's `_route_hub` gives a QSA layer the latest GDN launch's.
  A QSA step's flags lack F_READS and F_OUT, so it uses neither difference, and a launch of one step does not depend on the
  stride.

**The commit-all,** n = R, after each group:

- **Layer 2:** prefix slot R - 1 becomes the GDN state, and each row's q|k|v (its projection row's first 2,560 columns a
  chip) becomes its conv ring slot. Both copies are `ttnn.slice` into DRAM, which moves the bits as they are. A slot that does
  not come out in tile layout is made tile, because the heads read their older slots as tiles. This is GdnCommit's data
  movement for one layer.
- **Layer 3:** QsaRowsCommit, with P and n read from the device scalars, into the rows layout's ring.
- The host writes the position scalar for each QSA launch (P + g R), as QsaStep does for a probe.
- Group g's GDN launch reads the conv ring's three older slots: those of tokens g R - 3 to g R - 1, with the history's slots
  before token 0. So group 1 reads what group 0's commit wrote.

**The probe.** `b1/probes/rows_program_pair_probe.py` runs layers 2 and 3 at 8K from P = 8188 (plus `--residue`), on 2 R
consecutive captured tokens (`--tokens`, the first). It is S5.2's rig with a OneShot that loads both layers, the GDN layer
first with its output projection, and S5.1's GDN probe on that rig's mesh, hub range and placement. Layer 2's inputs are
S5.1's: each row's projection, injection and residual, with the GDN state and the conv history at zero (`--history`: the
three tokens before the first). Layer 3's starting state is S5.2's case: synthetic at the captured scales, or with
`--capture` the captured 8K cache. The probe runs two steps:

1. **The reference, token by token** (k = 0 to 2 R - 1):
   - layer 2's one-row launch on CTRL, with the served early heads, P_1's activation tensor, and the state and conv slots that
     the token before left;
   - layer 3's one-row QSA launch at P + k on layer 2's block;
   - layer 3's one-row route on CTRL, with the residual address 0.
2. **P_R's pass,** `--passes` times. Each pass starts from the case's starting state, the GDN state at zero and the history,
   with RowsAttention's reset as the pass's start. For group g (tokens g R to g R + R - 1):
   - the GDN launch at R rows on the group's projection tile;
   - the QSA launch at P + g R on the rows the GDN launch's tail wrote, its route reading the kept residuals;
   - the checks;
   - the commit-all and its checks.

   After the last group, it checks the whole cache and block-key tensor against the reference's.

The checks for each row of both groups:

- **layer 2:** the output residual, the block, the gated row and the prefix state;
- **layer 3:** the attention output, the kept blocks (while S's lists are intact), the K|V row, the residual, the block and
  the projection row.

The group checks:

- the gated tile's rows R to 31 are zero;
- the state the GDN launch read is untouched;
- layer 3's ring is untouched by either launch.

Each commit's state, conv slots and ring are compared with the reference's after the group's last token. Before every launch
at R rows, the probe reads the words that cross a launch. Before every one-row launch, it reads the words P_1 reads before it
writes them. These are S5.2's guards, with S5.2's post-mortems for a launch that does not come back.

The two switches:

- **`--between`** says what the host writes between P_R's launches in a pass: `none` (nothing, the chain as P_R runs it) or
  `host` (RowsAttention's reset before every QSA launch, with layer 3's ring put back as the commit left it).
- **`--one-hub`** gives the QSA launch the GDN launch's route hub binary.

The exit codes are S5.2's: 0 every check equal, 4 a difference (the `DIFFERS` part of a group's line names it), 3 a launch
that did not come back, 5 a stale crossing word (nothing launched).

**On the mock** (`wt/rowsprog-s53-runs/mock`), every program compiles and allocates at 2, 3 and 5 rows:

- the three one-row launches;
- P_R's two launches;
- the QSA commit;
- the GDN commit's copies: a [1, 12, 128, 128] state, and [1, 1, 1, 2560] conv slots in tile layout.

The kernel-config ring a chip, in bytes, the largest chip:

| Program | 2 rows | 3 rows | 5 rows |
|---|---:|---:|---:|
| GDN launch | 70,320 | 70,496 | 70,544 |
| QSA launch, its own route hubs | 70,432 | 70,512 | 70,512 |
| QSA launch, `--one-hub` | 70,320 | 70,480 | 70,512 |
| One program for both kinds, `--one-hub` (not built) | 70,512 | 70,672 | 70,704 |

The last row is the union of the two launches as `config_ring` counts it. Each kernel takes the larger of its two builds, and
each part is the program's largest:

- the runtime arguments, 576 / 576 / 592 bytes (hub 2's at two and three rows, the streamers' at five);
- the semaphores, 256 bytes (ids to 15);
- the buffers, 512 bytes: the GDN heads' indices run to 31, and the part covers every core, where the QSA launch alone needs
  320 bytes (indices to 19);
- the code, 69,168 / 69,328 / 69,344 bytes (the route hub's five binaries).

So one program for both kinds is 16 and 48 bytes over the buffer at three and five rows. With each launch's own route hubs
it would also need two hub binaries. Section 5.8 makes the two kinds one program, with the route hubs' stamps trimmed to
fit.

L1, in bytes a core, against 823,680 bytes below the probe's lowest L1 tensor at every R:

| Core | 2 rows | 3 rows | 5 rows |
|---|---:|---:|---:|
| Streamer | 725,760 | 725,760 | 725,760 |
| Head (GDN launch) | 352,896 | 379,520 | 408,192 |
| Route hub | 143,360 | 167,936 | 217,088 |
| Hub 2 (QSA launch) | 499,712 | 509,952 | 530,432 |

The streamers leave 97,920 bytes at every R, because the activation rows lie in the hub range.

**Chip commands, cheapest first.** Run them with the board free, from this lane. `wt/rowsprog-tmp/s53.fish` runs the same
steps and resets the board after a hang.

```fish
source ~/flash-next-persistent/env.fish
set -gx W ~/flash-next-persistent/wt/rowsprog
set -gx TT_METAL_HOME $W; set -gx R $W; set -gx PYTHONPATH $W:$W/ttnn:$W/tools
set -gx TT_METAL_CACHE ~/flash-next-persistent/jit-cache-rowsprog-chip
set -gx TT_MESH_GRAPH_DESC_PATH $W/models/demos/blackhole/qwen38_flash_next/tools/qb2_p300_1x4_line_mesh_graph_descriptor.textproto
set -x QWEN38_CHECKPOINT /data/Qwen3.8-Flash-Next
set -l P $W/models/demos/blackhole/qwen38_flash_next/persistent/b1/probes
set -l Q /data/flash-next/python_env/bin/python -I $P/rows_program_pair_probe.py
set -l C ~/flash-next-persistent/runs/full-ctx8k-today-20261218T161540Z/qsa-capture.npz
set -l O ~/flash-next-persistent/wt/rowsprog-runs/s53-(date -u +%Y%m%dT%H%M%SZ)
mkdir -p $O
cd $W
# P0 the host's reset before every QSA launch; P1 nothing between the launches, two passes; P2 P0 on one route hub binary.
for n in 2 3 5
    timeout --signal=TERM --kill-after=15 900 $Q --rows $n --between host --timeout 60 --out $O/p0-$n > $O/p0-$n.txt 2>&1
    echo "P0 $n exit $status"
end
for n in 2 5
    timeout --signal=TERM --kill-after=15 900 $Q --rows $n --between none --passes 2 --timeout 60 --out $O/p1-$n > $O/p1-$n.txt 2>&1
    echo "P1 $n exit $status"
    timeout --signal=TERM --kill-after=15 900 $Q --rows $n --between host --one-hub --timeout 60 --out $O/p2-$n > $O/p2-$n.txt 2>&1
    echo "P2 $n exit $status"
end
timeout --signal=TERM --kill-after=15 900 $Q --rows 2 --between host --capture $C --timeout 60 --out $O/pc > $O/pc.txt 2>&1
echo "PC exit $status"
grep -h -E "PROBE (PASS|FAIL)|PROBE pass [0-9]+ group|STALE|DIFFERS|WATCHDOG|hang|does not fit" $O/p*.txt
```

P0 checks the chain and the commit with the host writing the QSA side's start state, as S5.2's K0 does. P1 removes the host:
the QSA launch then starts from what the GDN launch and the commit before it left. P2 checks that one route hub binary runs
both kinds. The captured cache comes last.

**On the chips** (`runs/s53-20261221T165334Z`), every step is bit-equal:

- P0 at 2, 3 and 5 rows;
- P1, with nothing between the launches, two passes at two and five rows;
- P2, on one route hub binary, at two and five rows;
- the captured 8K cache at two rows.

So the chain and the commit-all hold at every R. A QSA launch at R rows needs no host write after a GDN launch and a commit,
and one route hub binary runs both kinds.

### 5.8 P_R as one program

**Why.** Section 2.1 makes every launch of a verify pass a launch of one program. Launches of one program keep its binaries
in the kernel-config ring, and the boundary between two of them costs about 1.7 us; a change of program costs 16 to 18 us
(section 1.1). generic_op caches a program by the structure of each chip's descriptor
(`ttnn.compute_program_descriptor_hash`): every kernel's source, cores, compile-time arguments, defines and configuration,
plus the buffers and the semaphores. The hash leaves out the values of the runtime arguments and the buffers' addresses, and
a cached program must keep each core's count of runtime arguments. So two launches are one program when they differ only in
the values of their runtime arguments.

**The merge.** `rows_program/one.py`'s `merge` takes P_R's GDN launch (gdn_rows' builder with the union streamers) and its
QSA launch (`qsa_launch.program` with `hub=`) at the same R. On every chip it gives both kinds the union of the two:

- **Shared kernels.** The kernels both kinds run (the union streamer kernel, the route hubs, the fabric core) must be built
  the same. Their runtime arguments are padded with zeros to the larger count a core.
- **The heads** run in a QSA launch with zeros: `layer_route_head_kernel.cpp` returns at once when its first word is 0.
- **Hub 2 and the aggregators** run `rows_program/kernels/rows_qsa_hub_kernel.cpp` and `rows_agg_kernel.cpp`. These are
  qsa_rows' kernels with a first word that is 1 in a QSA launch and 0, with zeros after it, in a GDN launch. The blocks read
  their arguments from that base, the hub's fabric connection's included.
- **The buffers** are both kinds'. Each kind's sit on cores of their own or are the same buffer (39 of 84 at two rows).
- **The semaphores** are one descriptor for each id and initial value, over the cores of either kind.

`merge` refuses five cases:

- a kernel that only one kind runs and that has no idle word;
- two builds of a shared kernel;
- a buffer index that the kinds give two buffers on one core;
- a semaphore with two initial values on one core;
- two programs that hash differently or differ in a core's count of arguments.

The new kernels are this program's own files, so no other build's binary changes.

**The ring.** The union takes each part from the kind that needs the most. The route hub's code is most of the ring, and
untrimmed the one program is 70,512 / 70,672 / 70,704 bytes at 2 / 3 / 5 rows. So `merge` gives the route hubs of both kinds
`ROUTE_LEAN_STAMPS` (`route_hub.hpp`). A step then keeps its start stamp (word 0) and its end stamp (word 1) and drops the
phase marks between them. Word 28 (the projection written, in a launch of more than one step) and step 0's words 29 to 31
(the waits before the steps) stay. That frees 464 to 512 bytes of the route hub's code. The ring a chip, in bytes, on the
mock:

| Part | 2 rows | 3 rows | 5 rows |
|---|---:|---:|---:|
| Runtime arguments | 576 (hub 2) | 576 (hub 2) | 592 (the streamers) |
| Semaphores (ids to 15) | 256 | 256 | 256 |
| Buffers (the heads' indices to 30) | 496 | 496 | 496 |
| Code (the route hub's five binaries) | 68,704 | 68,848 | 68,832 |
| Total, of 70,656 | 70,032 | 70,176 | 70,176 |
| Left | 624 | 480 | 480 |

The probes' timings read word 0 and the last step stamp set, which in the lean build is the step's end. Their post-mortems
read words 29 to 31 as before; their count of step stamps set drops to the start and the end. The heads' 31 buffers run 0
to 30: with the fused carry nothing is carried, so conv out takes the carried state's index 28 (gdn_head_rows.hpp's
CONV_OUT, `head_rows.conv_out`), and the buffer part is 16 bytes a buffer index up to 30. Each core kind's L1 is its own kind's buffers, as in section 5.7's table, within the 823,680 bytes below
the probe's lowest L1 tensor.

**The probe.** `rows_program_pair_probe.py --one-program` (it implies `--one-hub`) builds both launches of a group before
its first launch, merges them, and runs the passes as section 5.7 describes. On the mock it also launches the merged GDN
program, the merged QSA program and the GDN program again, and reads the program cache's entry count after each. At 2, 3
and 5 rows the count rises by one at the first launch and stays the same after the other two, so tt-metal caches both kinds
as one program. `test_one.py` checks the merge on small programs: one hash, each kind's own arguments, the idle kernels'
zeros, and the five refusals.

**On the chips,** `wt/rowsprog-tmp/one.fish` runs the pair probe with `--one-program`, cheapest first:

- two rows with the host's reset before every QSA launch;
- two and three rows with nothing between the launches, two passes;
- five rows, host then nothing;
- the captured 8K cache at two rows.

New on the chips are the wrapper kernels, the heads idle in a QSA launch, the lean route hub, and the second kind's launch on
the first kind's cached program.

The one program covers the GDN and QSA launches at R rows, and the lead launches join it as a third kind (section 5.9).
The commits stay programs of their own, and the host writes the position scalar.


### 5.9 Stage S5.4a: the lead launch at R rows

**What it is.** Layers 0 and 1 start with a lead launch (section 1.1): the route's tail alone. It reads the layer's input
residual, runs the layer's attention GR read and GDN projection, and leaves the results where a tail step leaves them.
P_R's lead launch does this on R rows (`rows_program/lead_launch.py`):

- route hub r reads row r's residual into its L1;
- the block input goes to row r of the block tensor;
- the injection stays in hub r's L1;
- the projection row goes to row r of OneShot.proj.

The layer's own launch at R rows then takes its residual and injection from hub r's L1 and its projection from OneShot.proj.
This is how layer 3's QSA launch takes layer 2's residual in section 5.7.

**The build.** The lead launch is gdn_rows' launch at R rows with the union streamers, on the route parts of
`OneShot.pieces(lead=True)`, one a row. Four parts of gdn_rows' builder assume a GDN step. While the launch is built,
`lead_launch.hub_as` replaces them for the lead's parts:

- **The check of each route part against the heads** (an output projection first, a wait for the heads) passes over the
  lead's parts.
- **The streamers' writer** takes `NO_EXPERTS` as the index of the ten experts' outputs, because a lead launch streams no
  experts. No output position reaches that index.
- **Each row's hub arguments** take the row's activation region and the rectangles' loopback, and drop the reads hold.
  gdn_rows' hub defines give every step the reads hold's flag, so without this hub 0 would wait for the reads of heads that
  are idle.
- **The route hubs** take the GDN launch's compile-time arguments, as P_R's QSA launch does.

`idle_heads` then sets the heads' arguments to zeros. Nothing in `gdn_rows/op.py` or in a kernel changes, so every other
build's binaries stay as they are.

**One program.** `one.merge_all` merges any number of kinds. With the lead launch as the third kind, P_R is still one
program at 2, 3 and 5 rows on the mock. The lead launch runs the GDN launch's binaries, so on its own it takes the GDN
launch's ring (70,304 / 70,480 / 70,528 bytes). The one program's ring stays at 70,032 / 70,176 / 70,176 bytes. The program
cache keeps one entry for a lead, GDN, QSA and GDN launch in a row.

**The probe.** `rows_program_pair_probe.py --lead` puts layer 2's lead launch at R rows before its GDN launch. Layer 2
stands in for layers 0 and 1: the captures have layers 2 and 3, and the lead's build is the same for every GDN layer. Each
row's input is the token's captured residual before layer 2's attention. The GDN launch takes its projection from
OneShot.proj, and its residual and injection from hub r's L1 (`OneShot.pieces` with neither tensor). The probe runs two
steps:

1. **The lead's outputs first.** Before the reference, each group's lead launch at R rows runs alone from a pass's start
   state. Its outputs become layer 2's inputs in the one-row reference: each row's projection row, the row's block, and
   the injection, which is the four fp32 words the lead's tail writes at hub r's INJA. The projection row goes in through
   `Inputs.proj`. The four words are written into CTRL's INJA, and the step's injection address is 0, so the one-row
   launch reads the lead's exact bits. The rest of INJA and INJB holds what other launches left there; for example, a
   launch that reads its injection from a tensor stages it in INJB. So the probe neither compares those bytes nor writes them.
2. **The lead's accuracy.** The lead's block rows and injections must be within oneshot's bound for a tail's block (RMS
   relative error under 1e-2) of float64 on the same residual, using `layer.reference`'s attention-pair read. They are not
   bit-equal to the captured ones, and should not be. The captured residual is bf16-exact, so it is the lead's input bit
   for bit. But the captured block and injection are the CPU oracle's (`capture.py`: the tt/ model in torch on the
   checkpoint's bf16 weights), and neither that arithmetic nor the lead's gives float64's bits. Measured against float64 on tokens 0 to 3, the captured block is off by 3.0e-3 RMS
   and the captured injection by 3.2e-3. Float64 rounded to bf16 is bit-equal to the captured block for none of the four
   tokens. Its largest differences from the captured values are 0.0625 in the block and 0.000398 in the injection; the
   lead's on the chips are 0.0312 and 0.000589. The probe prints the captured numbers beside the lead's.
3. **The passes.** In each pass the lead launch runs before the GDN launch, with nothing between them. Its outputs must
   match the first step's bit for bit, and then the pass checks every row of both layers, as section 5.7 does. The commit
   takes layer 2's q|k|v rows for the conv slots from a copy of OneShot.proj made right after the lead launch (`ttnn.slice`
   into DRAM). OneShot.proj holds a GDN layer's projection rows only until the next launch writes its own: layer 3's QSA
   launch writes its projection rows there.

With `--one-program`, the three kinds are one program.

**On the chips,** `wt/rowsprog-s54-tmp/lead.fish` runs the probe from the S5.4 lane, cheapest first:

- two rows with `--lead` and the host's reset between the GDN and QSA launches;
- two rows with nothing between, two passes;
- the one program at 2, 3 and 5 rows, nothing between, two passes;
- the captured 8K cache at two rows, one program, host reset.

New on the chips are the lead launch at R rows, the GDN launch taking its inputs from the lead, and the lead's kind on the
one program.

**What is left of S5.4 (S5.4b)** is the harness for layers 0 to 3 from the embedding. It runs the lead launches at layers
0 and 1, with the PLE between them as one-row passes, against full.py's reference with `--observe`. That is `rows_full.py`'s
device backend on the served model's state, and its pieces are named in `ChipBackend.STUBS`. Its commit-all takes each GDN
layer's q|k|v rows the same way: copied out of OneShot.proj after the launch that writes them and before the next one,
because the projection tensor holds one layer's rows at a time. Its build is section 5.10.

### 5.10 Stage S5.4b: layers 0 to 3 from the embedding

**What it checks.** `rows_full.py --rows R --start S --observe --layers 4` teacher-forces the captured 51-token prompt.
Tokens before S run as one-row steps on P_1; from S on, the tokens run in groups of R on P_R through layers 0 to 3, with
commit-all after each group. Each group row's first four layer residuals must be bit-equal to the reference's for the same
token. `--layers N` compares only the ids and the first N layers' residuals, because a group runs those N layers at R rows
and none of the tokens' other layers.

**The reference** is `full.py`'s one-row teacher-forced decode with the served build and `--observe`
(`wt/rowsprog-s54-tmp/rowsref.fish`). The served build is serving.install's "best" preset, with the lead launches on.
The reference runs from the lane's tree, which is the harness's tree, without the timing and without `--qsa-check`. The
observer and the checker only read the device, so its ids, logits, hidden and final rows should be bit-equal to those of
the served lead run from flash-next.

**P_1 in the harness** is `ChipBackend.served`. It builds the model exactly as `full.py`'s main does for that run:
- `full.build_model` with the experts streamed;
- serving.install with `full.py`'s options for `SERVED` (`full.py`'s flags for the served build), plus its probe step, its
  collector and its TodayQsa;
- then the state.
`ChipBackend.step` is `full.py`'s loop body with its layer observer. A test checks that `full.py`'s parser gives the "best"
preset's options on `SERVED`. `rows_full.py --rows 1` runs every token on P_1 and must give the reference in every key
(`wt/rowsprog-s54-tmp/rowsp1.fish`). That checks the harness's one-row path, its observer and its comparison before any
group runs.

**The groups** are `rows_served.py`'s `ServedRows`, which `ChipBackend.group` builds at the first group on the served
model, OneShot and state. A group of R tokens at positions p to p + R - 1 runs these steps in order:
1. the embedding, as R one-row passes of the served model's `_embed_residual`;
2. layer 0's lead launch at R rows on the R embeddings, then layer 0's GDN launch at R rows, which has no tail because the
   PLE comes next;
3. the PLE, as R one-row passes of the served layer 1's `_apply_ple`, each on its row's layer-0 residual;
4. layer 1's lead launch at R rows on the R PLE outputs, then layer 1's GDN launch at R rows, whose tail runs layer 2's
   attention read and projection;
5. layer 2's GDN launch at R rows, whose tail runs layer 3's attention read;
6. layer 3's QSA launch at R rows at P = p, whose tail runs layer 4's read and projection (nothing reads them at
   `--layers 4`).

The launches are the pair probe's (GdnSide, the lead launch at R rows and the QSA probe's Rig), so the group adds no kernel.
Every launch writes row r's output residual to a DRAM tensor of its own, and the observer reads those rows, as P_1's
observer reads OneShot's residual after each layer. Before each launch, its buffers are checked against the room below the
lowest L1 tensor (exit 7, nothing launched, if they do not fit) and the words that cross a launch are checked (exit 5,
nothing launched, if one is not zero). The group rows' ids, logits, hidden and final rows are absent, because a group runs
none of the tokens' other layers.

**The switch from P_1 to P_R** runs once, at the first group: `--layers 4` runs every token from S in groups, so P_1 does
not run again (section 5.11 has both switches). The switch does these things:
- It reads layer 3's ring from hub 2 in P_1's layout.
- It lays out new strips without the helpers. The served build runs with 40 helpers, and its strips hold the helpers' units,
  while P_R runs without helpers. The first N layers and the two leads therefore get new strips; the experts' tensors and
  the gammas stay the served ones, because they do not depend on the helpers.
- It makes OneShot's projection a tile of rows and makes the hub range the all-core tensor of the same size. P_1's
  activation tensor stays where it is.
- It makes the route hubs' exchange semaphores over P_R's route hubs. It then writes the route hubs' constants and the words
  P_R reads before it writes them: the fabric core's handoff words, the hubs' done and mailbox words and the streamers' GO
  words.
- It gives layer 3 a QsaStep at the hub range's base with the served step's strip, weight tile and RoPE tables.
  RowsAttention's reset clears hub 2's range and S, and the ring goes back in P_R's layout.

**The state.** P_R works on the served state's own tensors. Each commit writes layers 0 to 2's recurrent state and conv
slots in place, with gdn.py's in-place copy, which checks that the target keeps its address. Layer 3's QsaRowsCommit
writes its ring, and its launch its K|V cache and block keys, in place too. That is data movement, so the bits move as they
are, and the served tensors keep their addresses and topologies. The PLE's state advances in its R one-row passes, and that
advance is the commit of all R rows. At `--layers 4` the served state's counters stay where they are, because P_1 does not
run again; with all 48 layers each commit moves them on (section 5.11).

**Topologies.** A launch gives its output tensor a topology that `ttnn.generic_op` imputes from all its inputs, and the
served code validates the topologies of what P_R hands it: the PLE and the final mixer check their inputs, and P_1 reads
the state. So every launch at R rows puts each of its tensors' topologies back afterwards, as gdn_route does for OneShot's
residual, and each commit checks that no tensor P_R keeps has changed its topology.

**The commit** at `--layers 4` is commit-all (n = R); section 5.12 has the commit of fewer rows. For each GDN layer, prefix slot R - 1 becomes the
recurrent state, and row r's q|k|v is copied into the conv slot of position p + r. That is slot (p + r) mod 4, the slot the served
conv window reads for that position. Layer 3 runs QsaRowsCommit with P and n from the device scalars. Each GDN layer's
q|k|v rows are copied out of OneShot's projection right before that layer's GDN launch, because layer 1's launch writes
layer 2's projection there and layer 3's launch writes layer 4's.

**On the mock** `python -m ...persistent.rows_served --rows R --layers 4` builds a stand-in of the served objects: layers
0 to 3 of OneShot with the served kinds, the leads, the GDN weights from the checkpoint and zero states. It runs four groups
and their commits, which compiles, allocates and enqueues every launch. Its PLE checks its input's topology as the served
fused PLE does, and by the fourth group every conv slot a launch reads was written by a commit. At 2, 3 and 5 rows every
launch fits, with or without `--proj-copy`. These launches are the first four of section 5.11's, whose table gives the room.

**The chip run** is `wt/rowsprog-s54-tmp/rows54b.fish`. It runs two rows from token 17, then three rows from token 18 and
five rows from token 16. Together these starts cover every residue of the QSA position. If the two-row run differs, the
runner runs it again with `--proj-copy` and stops. The exit codes are 0 bit-equal, 4 a difference (each layer's line names
its first differing tokens), 5 a stale crossing word, 6 a stub, 7 a launch that does not fit, and 3 the watchdog. The
following are new on the chips:
- The GDN launch at R rows without a tail (layer 0, kinds F, F, T) and with the tail's projection (layer 1, kinds T, T, T).
  Layer 1's launch reads its q|k|v from OneShot's projection while its tail writes layer 2's projection there. The
  commit's copy of q|k|v is taken before the launch, but the launch itself reads the tensor its tail writes.
  `--proj-copy` gives the launch a copy instead and tells the two cases apart.
- Layer 3's QSA launch at R rows at positions 16 to 50, with its injection from layer 2's tail in hub L1 and its own
  tail's projection.
- The lead launches of layers 0 and 1 at R rows on the served residuals.
- P_R beside the served build's L1 tensors, and P_R's strips without helpers against P_1's served launches with them.

**On the chips** (`runs/rows54b-20261221T200017Z`), all three runs are bit-equal to the reference: two rows from token 17,
three rows from token 18 and five rows from token 16. The ids and layers 0 to 3 match over the 51 tokens, so the runner
never needed `--proj-copy`. The GDN launch at R rows without a tail and with the tail's projection, the leads of layers 0
and 1 on the served residuals, and layer 3's QSA launch at positions 16 to 50 all give P_1's bits. So does P_R without
helpers, against P_1's served launches with them.

### 5.11 Stage S5.5: every layer, the final mixer and the LM head, and the restore program

**What it checks.** `rows_full.py --rows R --start S --observe` teacher-forces the captured 51-token prompt with all 48
layers. Tokens before S run as one-row steps on P_1. From S on, the tokens run in groups of R on P_R, with commit-all after
each group, and every key of each group row must be bit-equal to the reference's for the same token: the ids, the logits,
the hidden and final rows, and every layer's residual. With `--switch`, the first group is followed by a group's worth of
one-row steps on P_1 and then by groups again. A token count after S that is not a multiple of R ends in one-row steps on
P_1. Both run the restore program before the first one-row step after a group, so the switch is checked both ways.

**The group** runs these steps in order:
1. the embedding, as R one-row passes;
2. layer 0's lead launch and GDN launch at R rows, the PLE as R one-row passes, then layer 1's lead launch and GDN launch at
   R rows, as in section 5.10;
3. layers 2 to 47 at R rows: a QSA launch at P = p at layers 3, 7, ..., 47, and a GDN launch at the others;
4. the final mixer and the LM head, as R one-row passes on layer 47's R residuals.

Each launch's kind is the served build's (serving.install): a tail on layers 1 to 46, the tail's projection when the next
layer is a GDN layer, and the output projection on every GDN layer.

| Layers | Kind (tail, projection, output projection) | The tail writes |
|---|---|---|
| 0 | F, F, T | nothing: the PLE comes next |
| 1, and 4k and 4k + 1 for k = 1 to 11 | T, T, T | the next layer's attention read and projection |
| 4k + 2 for k = 0 to 11 | T, F, T | the next QSA layer's attention read, into the QSA launch's input rows |
| 4k + 3 for k = 0 to 10 | T, T, F | the next GDN layer's attention read and projection |
| 47 | F, F, F | nothing: the final mixer comes next |

A GDN launch whose tail writes a projection also reads its own from OneShot's projection tile, so `--proj-copy` gives every
such launch a copy, which tells the two cases apart. The commit's copy of a GDN layer's q|k|v rows is taken before that
layer's launch.

**The final mixer and the LM head** run per row as forward_decode runs them after layer 47. The final mixer runs on the row's
layer-47 residual, which forward_decode keeps as the final row, after the residual's check, and the hidden row is checked
after it. The LM head runs on the hidden row and its logits are gathered. The logits, hidden and final rows are read in the
order P_1's step reads them. These are the served one-row programs, and they run while P_R is in, as the PLE does. The
fused LM head takes P_1's activation tensor, which P_R leaves where it is, below its hub range.

**The program sets.** OneShot's plans and strips depend on its helpers, because a strip holds the units of the plan it was
laid out for. The served build runs with 40 helpers and P_R runs without them. So P_R lays out its own strips for every
layer and both leads once, at the first group, and keeps them beside P_1's: 807 MiB a chip. The experts' tensors and the
gammas are shared, because they do not depend on the helpers. The run reports the free DRAM before and after the layout. A
`ProgramSet` holds one side's plans and strips, and each switch puts one side's set into OneShot.

**The switch from P_1 to P_R** (`enter`) runs before a group when P_1 ran last:
- It reads the twelve QSA layers' rings from hub 2, where P_1 keeps them.
- It keeps a host copy of CTRL's hub range tensor, as P_1's last launch left it.
- It puts P_R's program set into OneShot, frees CTRL's hub range tensor and allocates the all-core one at the same address,
  allocates the projection tile, and puts in P_R's route semaphores.
- It writes the route hubs' constants and the words P_R reads before it writes them: the fabric core's handoff words, the
  route hubs' done and mailbox words and the streamers' GO words.
- It resets hub 2's range and S in P_R's layout and writes the rings back.
- It takes the state's tensors from the served state and checks its counters. Each GDN layer's conv phase must be the
  position mod 4, and each QSA layer's next position must be the position, with no raw tail.

**The switch from P_R to P_1** (`leave`, the restore program) runs before a one-row step after a group. It runs no device
program. Most of P_1's words are already back when it starts:
- Every launch at R rows ends with P_1's restore (section 3.3): CTRL's rankers' done words, hub 2's scaler tile and
  one-row slots, and the streamers' one-row QSA words.
- The QSA commit runs after the group's last launch. In hub 2's range it writes its two scalar words at 1,152 and 1,216,
  its raw keys at 64,512 to 68,352 and the layer's ring at 503,808, which is P_1's own ring. None of these is a P_1 word
  (`plan.p1_words`).
- The rings sit where P_1 reads them, and the state is the served state's own tensors.

CTRL's hub range is not back. While P_R is in, the all-core tensor holds that range, and the tensor `leave` allocates there
again is uploaded from zeros. It would lack the constants OneShot writes there once, at install: the route hub's ONES tile
(2,048 bytes at 81,984), which the route hub's compute reads in every one-row launch (route_hub.hpp), and MASK (4,096 bytes
at 84,032). The ids and GO slots of P_1's
activation row are a second set of words that only install writes: OneShot's start write (`oneshot.act_start`) zeroes them
on every core of the route's rectangles, because the streamers' and the helpers' readers wait on GO with a signed
comparison. While P_R is in, the PLE's and the LM head's launches multicast into P_1's activation tensor and set GO back to
zero at their end, and P_R's own activation rows lie in its hub range, so the slots are expected to be zero.

So `leave` makes three host writes and three swaps, in this order:
1. It frees the projection tile and the all-core tensor.
2. It allocates CTRL's hub range tensor again, checking that it lands at its old address, and writes `enter`'s host copy into
   it. serving/prefill.py's HubRoom does the same around a prefill chunk.
3. It writes OneShot's start write again on every core of the route's rectangles of every chip, so the slots are zero
   whatever ran while P_R was in.
4. It puts back P_1's program set, projection, semaphores and block tensor. These are P_1's own objects, unchanged, not
   copies: P_1's QSA step was built with the semaphores' addresses, and its keep list holds the projection by identity.

A one-row step while P_R is in raises, and so does a restore when P_R is not in.

**`--snap`** (rows_full.py and the mock's main) checks the switch on the chips in one run. At the first switch to P_R it
reads P_1's ranges on every core of the grid on every chip: the hub range (565,376 bytes from the hub's address), P_1's
activation tensor's range (22,656 bytes below it) and P_1's two route semaphores. After the first switch back it reads them
again and prints what differs. Each core's kind is its role in P_1 (CTRL, a streamer, hub 2, a GDN head core, a helper or
idle) and its role in P_R where it has one (a route hub, the fabric core, an aggregator or a P_R head core). For each kind
and range the output gives the bytes that differ and the cores that differ. CTRL's, hub 2's and the streamers' hub ranges
and every activation range are named by their layouts (oneshot's HUB, qstep's QH and QC, layer's ACT); other bytes are
given as runs. A word that a one-row launch reads before it writes it (`plan.p1_words`) is marked. Before the start write
the run also prints the cores whose ids and GO slots are not zero, and the fields of CTRL's hub range that the copy writes
back. The run then goes on to the first one-row step and compares it as before. Bytes that are expected to differ are hub
2's rings (the commits' new keys) and P_R's scratch in the hub range of the cores P_1 does not use there.

**The state.** P_R writes the committed state in place into the served state's tensors, as in section 5.10. With all 48
layers each commit then moves the served state's counters on n tokens, as n one-row steps would:
- the model's position and every layer's position;
- each GDN layer's conv phase, in place, as the GDN layer moves it;
- each QSA layer's state, as qstep's hook makes it: a new view id, the next position, the compressed blocks and the raw
  tail count, with no raw index tail, no staging and no selection.

The model state is built and checked as forward_decode builds it. P_1 then finds the state exactly as a one-row step at
the same position would.

**The commit of fewer than R rows** takes the same steps with n in place of R, and the PLE's state after row n - 1 besides
(section 5.12).

**On the mock** `python -m ...persistent.rows_served --rows R` builds a stand-in of the served objects for all 48 layers.
The stand-in has OneShot with the served kinds and 40 helpers placed as the served build places them, the leads, a QsaStep
over the twelve QSA layers, the GDN weights from the checkpoint and zero states. It runs four groups and their commits,
with the restore program and the switch back after the second. After the restore it checks that every one of OneShot's
swapped objects is P_1's own again. With `--snap` the mock runs the snapshot's reads (zeros there) and its report. Every launch
compiles, allocates, enqueues and fits at 2, 3 and 5 rows, and at two rows with `--proj-copy`. P_R's strips take 807 MiB a chip and 28 s to lay out. Kernel-config ring and L1 room, in bytes:

| R | GDN and lead launches, of 70,656 | QSA launches | Streamer L1 left | Head L1 left | Hub 2 L1 left | Route hub 0 L1 left |
|---|---|---|---|---|---|---|
| 2 | 70,336 (320 left) | 70,336 (320 left) | 110,336 | 483,200 | 336,384 | 692,736 |
| 3 | 70,512 (144 left) | 70,512 (144 left) | 110,336 | 456,576 | 326,144 | 668,160 |
| 5 | 70,544 (112 left) | 70,560 (96 left) | 110,336 | 427,904 | 305,664 | 619,008 |

At five rows the GDN launch is 448 bytes of runtime arguments, 256 of semaphores, 496 of buffers (the heads' indices to
30) and 69,344 of code (the route hub's five binaries). The QSA launch has the same semaphores and code, 320 bytes of
buffers (indices to 19) and 640 bytes of the union streamer's runtime arguments, which set the five-row minimum.

**The chip runs.** `wt/rowsprog-s54-tmp/rows55.fish` runs these steps, cheapest first:
1. two rows from token 17 (17 groups); if they differ, the same run with `--proj-copy`, and then the runner stops;
2. three rows from token 18 (11 groups);
3. five rows from token 16 (7 groups);
4. three rows from token 17 with `--switch`: a group, the restore program, three one-row steps on P_1, nine groups, then
   the restore program and a one-row tail;
5. five rows from token 17 with `--switch`: a group, five one-row steps, four groups and a four-token tail.

The exit codes are section 5.10's. On the chips (`runs/rows55-20261221T202943Z`), steps 1 to 3 are bit-equal on every key:
ids, logits, hidden and final rows, and all 48 layers' residuals. That covers layers 4 to 47 at R rows with every GDN kind
and layer 47's QSA launch without a tail, the eleven QSA layers after layer 3 at P = 16 to 50, P_R's strips beside P_1's,
the final mixer and the LM head on P_R's residuals, and the commit's in-place copies and the counters' advance.

The switch both ways needs `leave`'s writes. With a `leave` that made no device writes, steps 4 and 5 differ at the first
one-row step after the group: token 20 at three rows and token 22 at five. That step is already wrong at layer 0 (the
largest difference 1.29) and reaches inf by layer 4, while the ids stay equal, because they are teacher-forced.
`wt/rowsprog-s54-tmp/rows56.fish` runs steps 4 and 5 with the restore above and `--snap` (`runs/rows56-20261221T215858Z`,
at 59d98840a5). Both are bit-equal on every key: ids, logits, hidden and final rows, and all 48 layers' residuals, through
two switches each way. A second build that writes OneShot's ONES and MASK constants after allocating CTRL's hub range again,
instead of the host copy, is bit-equal at three and five rows too. So the cause is those two constants.

S5.5 is therefore proven on the chips at 2, 3 and 5 rows, with and without the switch. On the chips the hub range lies at
982,656 and P_1's activation tensor at 960,000. The snapshot takes 6.3 s for 110 cores on 4 chips, and it shows the
following:
- CTRL's hub range at the switch to P_R holds 128 bytes of ONES and 2,560 bytes of MASK that are not zero, besides the
  last launch's scratch. The copy writes them back.
- The ids slot of P_1's activation row is not zero on all 440 rectangle cores before the start write: the one-row
  launches leave 40 bytes there (the first word 8). The start write zeroes them, as install does.
- After the switch back, CTRL's hub range and P_1's two route semaphores are the same as at the switch to P_R on every
  core. The other cores' hub ranges hold P_R's scratch (hub 2's QSA fields, the streamers' one-row QSA fields and P_R's
  regions past them), and every activation range holds the PLE's and the LM head's last activation image (ACT_U, 5,120
  bytes). A one-row launch writes these before it reads them.
- The one word marked as read first is hub 2's nine one-row slots (8,704 bytes). They differ because P_1's restore zeroes
  them, as QsaStep.reset does, while P_1's last launch left values there. Hub 2's rings differ by the commits' new keys.

### 5.12 Stage S6.1: the commit of fewer than R rows

**What it is for.** A round of R rows keeps the first n of them, n = the accepted drafts + 1, and the next round starts at
position p + n. Everything the verify pass wrote must then stand for n rows and not for R. `ServedRows.commit(position, n)` does
that for any n from 1 to R (`rows_full.ChipBackend.commit` no longer raises for n < R). Its steps, each with the same
data-movement-only rule as the commit of all R rows (no arithmetic, so no change of any summation order):

1. **The GDN layers.** Prefix slot n - 1 becomes the recurrent state, and row r's q|k|v for r < n becomes the conv slot of
   position p + r. Rows n to R - 1 write nothing the state keeps: their prefix slots are scratch and their q|k|v rows are
   freed with the group.
2. **The QSA layers.** `QsaRowsCommit` copies the first n rows' raw keys into the ring (n comes from a device scalar written
   with `write_n`, P from the launch's position scalar). The K|V rows and block keys that rows n to R - 1 wrote lie at positions
   the next round rewrites, and until then every row's mask excludes them (section 3.3 and `QSA_ROWS.md`).
3. **The counters.** The model's and every layer's position, each GDN layer's conv phase and each QSA layer's state move on n
   tokens, as n one-row steps move them (`ServedSource.advance(n)`).
4. **The PLE.** This is the one piece the first two commits did not cover, because the PLE runs as R one-row passes whose
   in-place updates the later passes overwrite (`ple_rollback.py`).

**The PLE's state, and why it is rolled back from a window.** The state is nine conv rows (fixed-address tensors; a pass shifts
them one place toward row 0 and writes its normalized row into row 8) and the host's n-gram context (the last two tokens). Call
the nine rows before the group `old[0..8]` and the R rows the passes write `new[0..R - 1]`. The state after t passes is rows
t to t + 8 of `old ++ new`. After all R passes it holds the R new rows and `old[R..8]`; the state after n passes holds
`old[n..8]` and `new[0..n - 1]`. So it is the state after R passes shifted R - n places toward row 8, with `old[n..R - 1]`
refilling the front, and those old rows are what the later passes pushed out. The choice made:

- **Before row 0's pass** (`begin`), copy `old[1..R - 1]` to saved tensors: R - 1 copies of one tensor each (`old[0]` is never
  needed, because n >= 1). Four copies at R = 5.
- **After each pass** (`after_row`), record the host context, which costs no device work.
- **A commit of n = R** does nothing more. **A commit of n < R** copies conv[j - (R - n)] to conv[j] for j from 8 down to R - n
  and then saved[n + j] to conv[j] for j below R - n (nine copies), and puts back the context recorded after row n - 1. A copy
  never reads a row an earlier copy wrote, because the shifts run from row 8 down.

The two alternatives in NOTES 30 were a snapshot of the state after every row and a rerun of rows 0 to n - 1. The snapshot costs
nine copies a row a verify pass (45 at R = 5) on the path of every round, against R - 1 before it here and nine after a
rejection; the rerun needs every row's layer-0 residual kept and the nine saved rows anyway, and costs n passes. The snapshot
stays as `--ple-rollback snap` (the fallback) and as the check: `--ple-check` takes the snapshots beside the window mode and,
after each commit, reads both states to the host and compares the nine rows byte for byte, raising with the row that differs.
Both modes are tested off-chip against n one-row passes for every R from 1 to 9 and every n (`test_ple_rollback.py`).

**The check on the chips.** `rows_full.py --accept-schedule` runs the 51-token prompt with groups that keep n of their R rows,
cycling through the list; an `o` entry is a one-row step on P_1 (after the restore program). The rows after the first n carry
other tokens of the prompt (a rejected draft is a wrong token), so anything a rejected row leaves in the GDN state, the QSA
ring, the PLE or the counters shows in the committed rows that follow. Each committed row is compared with the reference's row
at its position, every key and every layer. The runner `wt/loop-tmp/commitn.fish` runs, cheapest first, schedules that commit
every n from 1 to R, at R = 2, 3 and 5, from start positions of different residues (`--ple-check` on), with a snapshot-mode
rerun of a difference, and a last run without the check. The exit codes are section 5.10's.

**On the mock** `python -m ...persistent.rows_served --rows 3 --accepts 2,1,3,1 --ple-check` runs four groups that keep 2, 1, 3
and 1 rows, with the restore program and the switch back after the second, over a PLE state of the served shape: every launch,
copy and commit compiles and enqueues, and the check reports each commit (the mock reads zeros, so it checks the calls and not the
values).

### 5.13 Stage S6.2: the round engine on oracle drafts

**What it proves.** Stage S5 proved that every row of a verify pass is the one-row step on that row, and section 5.12 that a
commit of n rows leaves the state n one-row steps would. The round loop adds only the decision of n: draft, verify, accept,
commit, emit. With drafts that cost nothing to make, the loop's emitted tokens must equal the one-row greedy decode's, whatever
the drafts are. `rounds.py` is that loop (`RoundEngine`) over the same `rows_full.Backend` as the harness, so it runs on the
toy model in the tests and on the chips with `ChipBackend`.

**A round** at position p, with L the token the committed state has not consumed and d_1 to d_{R-1} the drafts:
1. the verify pass runs the rows [L, d_1, ..., d_{R-1}] at positions p to p + R - 1 (`Backend.group`, no observer) and returns
   each row's logits;
2. row i's argmax g_i (the first largest logit of the float32 row, as the one-row decode takes it) is the target's token
   after row i's input; `mtp5.accept_greedy` keeps d_i while it equals g_{i-1}, which gives a drafts kept and the next token
   g_a (the bonus token when all are kept);
3. the commit keeps the first a + 1 rows (`Backend.commit(p, a + 1)`, section 5.12), and the position becomes p + a + 1;
4. the round emits d_1 to d_a and then g_a, and g_a is the next round's L.

**What the engine checks** after every round, so a difference stops the run at the round that made it: the emitted tokens
against the one-row decode's, and the hash of every committed row's logits against the hash of the one-row step's logits at that
position. The rows after the first a + 1 are never checked, because they are rejected. The one-row decode (`one_row_greedy`) is
run first in its own process: the prompt as one-row steps, then `--new` tokens each fed back, every step on P_1, with the
tokens and the hash of the logits at every position saved in `greedy.npz`.

**The oracle drafts.** The `Oracle` drafter reads d_j from the one-row decode's own future tokens: after m emitted tokens the
right d_j is `greedy.tokens[m + j - 1]`. A corruption schedule makes some of them wrong (another token of the prompt, which is a
valid id for the embedding and the PLE's lookup). Its entries, cycled over the rounds, are N (N drafts kept: draft N + 1 wrong and
the drafts after it right, which is a rejected row followed by rows that would have been right), Nx (draft N + 1 and all after it
wrong) and r (a seeded random number kept, each draft after it wrong with probability 1/2). At R = 5 the schedule
`4,0,2,1x,3,r,4,1,0x,2x,r` keeps every number of drafts from 0 to 4 and puts the first wrong draft at every position, several
times, at different residues of the position. A wrong draft is never the target's token at its row, because the one-row decode's
token before it is right whenever the drafts before it are.

**The mix.** A mix such as `g,g,g,o` runs a one-row step on P_1 (after the restore program) in place of every fourth round. That
is the switch P_R to P_1 and back with a commit of n < R rows before it, which section 5.11 checked only for n = R, and the
shape of a request that chooses its row count by acceptance (S7) or that has fewer than R tokens left.

**Off-chip** (`test_rounds.py`, 56 tests): a toy model whose one-row step and verify pass compute the same numbers from the
committed state, so the emitted tokens equal the one-row decode's exactly when the engine accepts, commits and emits as it should.
At R = 1 to 5 and seven corruption schedules the emitted tokens and the state the engine leaves equal the one-row decode's, every
number of kept drafts and every position of the first rejection occurs, and a commit that keeps a rejected row's state, an accept
that keeps every draft, and a missing restore are each caught.

**The chip run** is `wt/loop-tmp/rounds3.fish`. It runs the one-row decode of the 51-token prompt and 104 new tokens (`greedy`), a
second one-row run as the engine at R = 1 (`d1`: two processes give the same logits bit for bit, which the hash checks rest on),
and the engine at R = 2, 3 and 5 for 96 tokens with the schedules and mixes of its header. A run passes when the engine ends with
the emitted tokens equal to the one-row decode's (every committed row's logits too), and the accepted-draft histogram shows every
count. The exit codes are section 5.10's.

### 5.14 Stage S6.3: real drafts from the MTP layer

**What it adds.** Stage 5.13's engine takes its drafts from a `Drafter`; `mtp_drafts.py` makes them from the MTP layer, so the
tokens a round keeps are the ones a served request would keep. The target's output does not depend on them: the verify pass keeps
only rows that equal the one-row decode, so the engine's emitted tokens are checked against the one-row greedy decode exactly as in
5.13, and what the drafts decide is the number of tokens a round yields.

**The MTP layer** is one QSA decoder layer with its own MoE and MLP-GR, and it shares the target's embedding, LM head and RoPE. A
row of it at position m takes the token at m + 1 and a root at m, fuses them in production's input mixer (`fc_hidden(zc_rms_norm(h))
+ fc_embedding(zc_rms_norm(embed(t)))`), runs the layer, and with the LM head predicts the token at m + 2. The root is the
target's layer-47 residual at m, or the MTP layer's own residual of the row before it when a row extends a draft.

**A round's drafts** (R rows, k = R - 1 drafts), in the order the engine calls the drafter:
1. **`start`**, once, after the prompt's one-row steps: the MTP layer over every prompt position, row m on the token at m + 1 (the
   prompt's, then the target's first token) and the target's residual at m. The LM head runs on the last row, which gives d_1 for the
   first round. With `--check-prefill` it runs on every prompt row, and the number of rows whose prediction equals the prompt's next
   token is the cheap functional check of the whole path: a layer fed wrong roots, tokens or positions predicts almost none.
2. **`propose`**: d_1 is the alignment's prediction; d_2 to d_k come from k - 1 extension rows, each on the previous draft and the
   previous row's residual, each with the LM head. Their K|V rows lie past the committed position, so the layer's state is
   checkpointed first (`snapshot_state`; the first extension row passes `retain_input_state`, as the QSA ownership rules require)
   and restored after the last. R = 2 has no extension and no checkpoint.
3. **`observe`**, after the round's commit: the MTP layer over the rows the round kept, in order, on the emitted tokens and the
   verify rows' target residuals (the LM head on the last only), which advances its position to the engine's.
The rows the verify pass rejected are never aligned. Production aligns all R verify rows and keeps the first a + 1, which leaves the
same cache, because the next round rewrites the rest by position.

**What is shared and what it costs.** The target's residual for a row is its host copy (`Row.final`, bf16 values in float32), which
uploads exactly, so the drafter does not hold device tensors across rounds or depend on P_R's buffers. On the chips the first form
adds the MTP layer's dense weights, a cache of the size of one QSA layer's (the served build's 262,144-token capacity) and the
shared expert streamer's one slot for the MTP layer's experts (about 1.4 GB a chip), roughly 2.5 GiB of the 8.7 GiB a chip left
after P_R's strips. The drafter's eager rows run production's eager decode of one layer, not a persistent launch, so their time is
for the acceptance statistics and says nothing of the in-launch drafting NOTES 30 plans; the engine prints the milliseconds a round
spends in the verify pass, in drafting and in alignment.

**What is checked off-chip.**
- `test_mtp_drafts.py` runs the drafter over a fake layer: which rows run at which positions, on which tokens and roots, where the
  LM head runs, when the state is checkpointed and restored, that every device handle is released, and that the engine's output
  is the one-row decode's with any drafts, in mixes with one-row steps.
- `mtp_smoke.py --stub-layer` on the mock cluster builds the model's embedding and LM head and production's MTP input and final
  mixers, and runs the drafter's whole flow over random roots with a stand-in for the decoder layer. It checks what the fake cannot:
  the embedding, the roots' layout (the input mixer takes the layer's branch-major residual, local shape [1, 4, 1, 640], and not the
  PLE's [1, 1, 4, 640]), the final mixer and the LM head's gather and readback. The mock cannot run the decoder layer itself, because
  its BF4 experts are keyed to the chips' DRAM bank order, and cannot run the fused final mixer, because the mock's NoC map is all
  zeros.

**What the chips have said.** The layer runs without the served build (`mtp_smoke.py` on the chips: an alignment row takes 88 ms
and an extension row, with the LM head, 95 ms, eager and host-driven). In the served process its first program does not fit: the input
mixer's norm has circular buffers that end at 1,102,848 bytes of a core, and the served build's lowest L1 buffer lies at 947,456
("Statically allocated dataflow buffers in program 386 clash with L1 buffers"). That is an L1 clash, not a DRAM one, and section 5.16
is the room for it. Two things stay open until the drafts run in the loop: whether the eager MTP layer's QSA decode and MoE fit in that
room, and whether its drafts are production's; section 5.15 gives the acceptance of the layer's drafts without the sharing, which
answers the second for the layer as wired. If the layer cannot share the process, the alternatives are a second process that drafts
from the verify rows' residuals (a host round trip a round, and its own copy of the embedding and LM head), or the MTP layer as a
launch kind of the rows program: a 49th layer with its own strips (one layer's experts and dense weights, about 1.6 GB a chip), a
thirteenth QSA ring slot and a route for its MoE, which is the design's end state and a lane's work.

### 5.15 Acceptance of the MTP drafts without the two models in one process

**What it gives.** The tokens a round at R = 2, 3 and 5, the histogram of drafts kept, the hit rate of each draft index and the layer's
hit rate on prompt rows, for the captured prompt and three longer prompts, with no room for the layer in the served process. The
target's greedy decode is deterministic, so the drafts and the decode can be made by two processes. `rounds.py greedy` saves, beside the
tokens and the logits hashes, the target's layer-47 residual row at every position the decode ran (`Greedy.finals`; the one-row step's
`Row.final`). A drafter-only process, the configuration `mtp_smoke.py` ran in (the model's embedding and LM head and production's MTP
components, no persistent build), then walks the true sequence once (`mtp_replay.py table`): it aligns the MTP layer over the prompt,
and at every position p from the prompt's end it proposes d_1 to d_4 (the extension rows checkpointed and rolled back as in the loop)
and aligns over the true row at p. The result is the drafts of a round that starts at each position. A host pass (`replay`) plays the
rounds at any R from that table and the decode's tokens.

**The equivalence it relies on**, against the in-loop engine (`RoundEngine` with `MtpDrafter`):
1. A round keeps only rows whose input tokens are the one-row decode's, and those rows are bit-equal to the one-row steps (sections
   5.12 and 5.13), including `Row.final`. So the tokens a round emits are the decode's tokens at p + 1 to p + a + 1 and row i's residual
   is the decode's residual at p + i.
2. The drafter's alignment after the round is the MTP layer over those rows in order, on (the token at p + i + 1, the residual at p + i,
   position p + i). The table's walk runs the same triples one at a time, so the layer's cache and state are the same whatever the
   rounds' grouping was.
3. After a rejection the loop's drafter state is the one before its extension rows: the state's length metadata is restored from the
   checkpoint, and the K|V rows the extension wrote past the position are stale. The QSA module appends only and reads rows below its
   position, and the next alignment overwrites a stale row by position, so what is read is the committed rows alone. The walk runs and
   rolls back the extension rows of every position, so its state at p is the same.
4. Drafts are greedy, and d_j depends on the state at p and the drafts before it: a round of fewer rows makes the first drafts of a round
   of more (`table.drafts[p][:R - 1]`).
5. Acceptance is `mtp5.accept_greedy`: d_j is kept while it equals the target's argmax of row j - 1, which for rows whose inputs are the
   kept ones is the decode's token. The replay compares the table's drafts with the decode's tokens.

`test_mtp_replay.py` checks this on the toy backend with a drafter whose cache keeps stale rows past a rollback (a prediction that reads
the whole cache below its position, so a stale row that were read, or a wrong root, token or position, would change the drafts): at R = 2,
3, 4 and 5 the engine's rounds (positions, drafts, kept counts, emitted tokens) equal the replay's; with one-row steps between the
rounds (`g,g,o`, `o,g,g,g`, `g,o`) the drafts at every position the engine reaches equal the table's; the cache the loop's drafter reads
equals the walk's below the position after the run; and fewer rows make the same first drafts.

**What it does not say.** The cost of drafting inside a round (the eager rows here take 88 and 95 ms), and anything about the room in
L1 (section 5.16). The hit rates depend on the layer being wired as production wires it: a hit rate near zero on real residuals means
it is not (the smoke's 0 of 11 was on random roots). The chip run is part 1 of `wt/loop-tmp/mtpaccept.fish`: for the captured prompt
and the prose, code and JSON prompts (`mkprompt.py`), the decode (`g_NAME`) and the drafter-only process (`t_NAME`, with
`--check-prefill` for the captured prompt). Its output is `mtp_replay:` lines. At R = 2, 3 and 5 a round pays off when its verify pass,
drafting and commit take less than the tokens a round times the one-row step, 6.165 ms; the verify pass alone takes 10.9, 12.2 and 15.4 ms,
and the lines print the break-even each time.

### 5.16 L1 room for the MTP layer in the loop

**The clash.** The MTP layer's programs have circular buffers that end above 1,102,848 bytes of a core (the input mixer's first norm,
measured on the chips), and a program's circular buffers must end below the lowest live L1 buffer. The served build's lowest L1 buffer
lies at 947,456. L1 tensors are allocated in lockstep on every core, top-down, so every core sees them. In the harness's order, with
the chips' addresses, they are: the projection tensor (4,096 bytes a bank) at 947,456, a hole of 8,192 bytes (the install's
temporary, freed), the global semaphores just under 960,000, the activation tensor (ids and GO slots, 22,656 bytes) from 960,000 to
982,656, and the hub range (565,376 bytes) from 982,656 to 1,548,032. The span from the lowest buffer to the hub range is 35,200
bytes, which is `prefill.HUB_RESERVE` exactly. The code that allocates them is `OneShot.__init__` (hub range, activation tensor and
the route's two semaphores, in that order), `make_projection_tensor` and `QsaStep`, which takes the route's semaphores.

**What the mock reproduces** (`draft_room_check.py`; its addresses are the chips' plus 256, because the top of its L1 is 256 bytes
higher; it opens with the chips' `l1_small_size`, allocates L1 with the chips' allocator and checks circular buffers against the lowest
buffer when a program is enqueued): the stand-in of OneShot and the QSA step in the harness's order gives the chips' map (hub range at
982,912, activation tensor at 960,256, lowest buffer at 947,712), and running the drafter's hooks over it raises the chips' error with the
chips' numbers (circular buffers end at 1,102,848; the lowest buffer is at 947,712, 947,456 on the chips). With no persistent tensor, a
search with an L1 wall finds that the programs the mock can run (the embedding, the input mixer, the final mixer, the LM head) need L1
free up to 1,156,224 (1,155,968 on the chips), so more than the first norm needs and more than the production chunk bodies' 1,115,136.

**Can `HubRoom` cover it.** Not in the harness's order. `serving/prefill.py`'s `HubRoom` frees the hub range alone around a prefill chunk and
allocates it again at the same address, which works only when the hub range is the lowest L1 buffer; the server's install makes it so
(`hub_reserve`: the activation tensor, the semaphores and the projection are allocated above it, after `prefill.prepare` has made the
CCL manager's semaphores at the top). In the stand-in's harness order 26,768 bytes of buffers lie below the hub range, which `HubRoom.layout`
(and `DraftRoom.layout`, the same check) refuse. In the server's order the stand-in has the hub range lowest, at 941,312 (941,056 on the
chips), and the lowest buffer above it at 1,506,688: with the range freed, programs may use L1 to 1.5 MB. The mock runs the drafter's
hooks inside `DraftRoom.freed` in that order, and the hub range comes back at its address. Two global semaphores the programs make on their
first run and keep land in the spare hole above the launches' tensors (`draft_room.SPARE`, the server's 4,096 bytes, 64 semaphores; the chunk
bodies made eight); had they landed in the freed range the range would not come back at its address, and `TtnnRoomOps.alloc` raises with the L1
map. The spare is allocated before the hub range, so a larger one (`--room-spare`) moves the hub range, the lowest L1 buffer, down by as much; the
server's size keeps the layout every program of the persistent path is known to fit beside.

**What the room writes back**, from the code, for the one-row program P_1 (the engine switches back to P_1 before the drafter's hooks,
`Drafter.needs_p1`, which is `ServedRows.leave`; P_R's all-core hub range is never read to the host):
- *CTRL, the route hub's core.* The hub range is a tensor on CTRL alone: the whole 565,376 bytes a chip are read to the host before the
  range is freed and written into the tensor allocated again. They hold what OneShot writes once at install (`ONES` 2,048 bytes at
  +81,984, `MASK` 4,096 at +84,032) and the route hub's words (`MAILBOX`, `TOP_OFF`'s rankers' done words, zero between launches).
- *Hub 2 and the streamers.* The range's addresses on those cores hold the one-row QSA launch's state. `QsaStep.reset` writes the second
  hub's region (zeros and the scaler tile at `QH["ONES"]`), the QSA launch's two semaphores (zero) and each streamer's region (zeros, the unit
  tile and the ones tile), which is every hub-range word P_1 reads before it writes it (`plan.p1_words`: CTRL's, in its tensor; hub 2's
  exchange index, scaler tile and nine slots; the streamers' one-row QSA words). What `reset` zeroes and a block boundary does not make
  empty between decode rounds is the twelve layers' rings (`QH["RING"] + q x 4,096`, the open block's raw keys): they are read before the
  range is freed and written after `reset`.
- *Every other core* holds nothing of P_1's in the range: the snapshot of 5.11 found only P_R's scratch there, and the one P_1 word on those
  cores, the GO slot of the activation tensor, is not in the range.
- *The activation tensor* (ids and GO slots) lies above the hub range in the server's order and stays allocated, so `act_start` is not
  needed; likewise the global semaphores (the route's, the attention route's, the QSA step's, the GDN route's) and the projection tensor.
  In the harness's order the activation tensor lies below the hub range and could not be freed with it.
- *The MTP layer's own state* is in DRAM; its residual, the one tensor that outlives a hook, is moved to DRAM if a program made it in L1.

**What the mock cannot check.** The circular buffers of the layer's own programs (the QSA decode, the GRs, the MoE): it knows only that
the room leaves L1 free to 1.5 MB, against the 1.16 MB of the programs it runs and the 1.12 MB of the production chunk bodies. Whether the
chips' install leaves the same buffers as the stand-in (the install's temporaries, the CCL manager's semaphores, the LM head's): the
chips' own checks are `DraftRoom.layout` before anything is freed, the L1 map in the log after the install, and the range's return at
its address after every hook. Anything that depends on data (the mock reads zeros), so the restore's contents are checked by the engine's
output on the chips, and by order in `test_draft_room.py`. And P_R in the server's order, where the lowest buffer is 6,400 bytes lower (its
launches' buffers are checked against the live lowest buffer, `rows_program_pair_probe.room`): the runner's `o3_51` step runs the engine on
oracle drafts in that order first.

**The chip run** is part 2 of `wt/loop-tmp/mtpaccept.fish`: `o3_51` (oracle drafts, the server's order, no MTP layer), then the MTP drafts
with `--room` at R = 2, 3 and 5 on the captured prompt and R = 5 and 3 on the prose and code prompts and R = 5 on the JSON prompt. The
engine's own checks (the emitted tokens and every committed row's logits against the one-row decode's) prove the restore: a hub range, a
ring or a semaphore that did not come back would show in the rows after the first hook. `--room-reserve` and `--room-spare` change the
reserve and the spare if the layout check names a different size.

### 5.17 Stage D1: the MTP layer as a launch of the persistent program

**What it is.** The MTP layer is a QSA layer with its own MoE and gated residuals, so its launch is layer 48 of the persistent program: the
same `layer_route` binaries with the layer's own weight strips, a thirteenth QSA ring slot and its own K|V cache and block keys. Nothing is
added to the union program, so the kernel-config ring and every other build are as they were; everything D1 adds is off unless
`PERSIST_MTP_LAUNCH=1` is set before the process starts (`qstep.ring_slots`: hub 2's region then has a thirteenth ring, 557,056 of the hub
range's 565,376 bytes, and P_R's rings at 503,808 + 13 x 4,096 also fit). The design, with the stages after D1 (the input fusion as an op of its
own, the draft head and the token on the device, the alignment pass in the verify trace), is `wt/draft98-tmp/DRAFT-LAUNCH.md`.

**What D1 builds.** `layer.layer_prefix` and `tt/qsa.py` read the MTP tensors (`mtp.layers.0.`) for layer index 48; `OneShot.load_extra` loads
the layer's strips in layer 47's plan (a QSA layer without a tail); `QsaStep.add_layer` adds its strip, norms and rotation tile to the step in place
and `mtp_launch.install` hooks the MTP decoder layer as `serving/install.py` hooks a backbone layer (its attention is the QSA launch, its route
the fused route). The attention GR read in front of the launch stays the eager op, and the input mixer, which does not fit beside the served L1,
runs inside `DraftRoom.freed` and hands the layer its input through the host (exact: it is bf16).

**The gate.** The drafts never change the target's output, so the layer is not required to be bit-equal to the eager MTP layer (its experts are
split differently and its norms and sums are production's). `mtp_launch.py d1` walks the captured decode with the eager layer, installs the launch and
walks it twice. It checks: the layer's output residual on every alignment row against the eager layer's (`rms_rel` at most 0.06, both fed the same
input bits); d_1 agreement with the eager drafter's stored table at least 95%, and the tokens a round the replay gives at R = 3 and 5 within 0.1 of the
table's; the two launch walks identical in drafts and residual bits. It prints the agreement of d_1 to d_4, every position where a draft differs with the two
top logits of the launch row and of the eager row (near-ties against divergence), and the time of a layer row on the launch.

**Off-chip.** `test_mtp_launch.py` tests the checks on host arrays, the walk's tags and records against `mtp_replay`'s table, and the opt-in
(twelve rings by default). `mtp_launch_mock.py` builds on the mock, with `PERSIST_MTP_LAUNCH=1`, the stand-in of the served build for 48 layers, the MTP
layer's strips and QSA entry (kind (False, False, False) like layer 47's, ring slot 12) and the thirteenth layer's QSA pieces at the four position
classes. The mock cannot say what the launch computes, or whether the thirteenth layer fits the union's kernel-config ring (the binaries are unchanged).
The chip run is `wt/draft98-tmp/d1.fish`.

**Where the launch's values leave the eager layer's (`mtp_launch.py d1b`, `wt/draft98-tmp/d1b.fish`).** The first complete d1 run gave a layer output that was
not finite and logits of 1e21. The diagnostic runs the first two prefill rows through the eager layer and through the launch on the same input and prints each
readable stage (the attention GR read's outputs, the route hub's attention slab sum, the attention's output tensor, the hub's scratch regions after the launch,
the route's output and the layer's residual out) with whether it is finite, its RMS and largest value, beside the eager layer's and the `rms_rel` where both
exist; the first stage that is not finite, or whose RMS is a thousand times the eager stage's or whose `rms_rel` is over 0.5, is named per row. It also prints the
QSA hub's own float64 piece checks on layer 48's launches (`qstep.Checker`) and the host weights of layers 47 and 48 side by side.

**The state the launch expects is written again just before it (`mtp_launch.refresh`).** The route hub's region tensor is allocated on the route hub's core only;
on every other core the same range of L1 is free, so the eager programs that run before the MTP layer's launch (the attention GR read, the mixers) use it, and
they overwrite the second hub's and the streamers' constants (the ones tiles, the unit tile) and the zeros the launch expects in its scratch. The backbone's
launches follow one another with no eager program between them, so only this layer's launch is exposed. The hook that copies the attention's input into the
block tensor therefore calls `QsaStep.reset(keep_rings=True)` after the copy and before the launch: it writes everything again except the second hub's rings,
which hold the tail rows. The first four rows log how many cores (`QsaStep.clobbered`) had lost their constants, so a run says whether this was the cause.
`d1.fish` runs the two-row stage dump first and stops with exit 5 when a stage diverges.

**What the stage dump adds when the values are still not finite.** For `hub.attn` and `attention.out` it prints which values are not finite per chip, as runs, and per
32-, 128- and 256-value group. After each launch it reads the second hub's value regions and the forty streamers' partial slabs back from the chips and names those
that hold values that are not finite (read as float32 and as bfloat16), and reads the K|V cache and block keys the launch was handed back per chip (not finite and
nonzero counts), beside whether the launch's address words are those tensors'. On the first launch it lists every runtime-argument word of the hub and of the
streamers' kernels that differs between slot 11 (layer 47) and this layer's slot, with what each word is. `D1_CONTROL_Q=11 fish wt/draft98-tmp/d1b.fish` launches
backbone layer 47's strips and ring through the same path (the hook order and the eager GR read feeding a QSA launch), so a finite result there puts the fault in
layer 48's tensors and a non-finite one in the path.

`D1_HYBRID=A` launches layer 48's strip with slot 11's ring, slot index and rotation page, and `D1_HYBRID=B` layer 47's strip with slot 12's (`QsaStep.strip_for` chooses
a slot's strip): the one that is not finite names the strip's contents and address, or q = 12 itself. The dump also reads three streamers' query, ones tile, mask,
scores, activation rows and the partial they sent the hub, per chip, so the first item inside the streamer that is not finite is named. The kernels hold no table,
mask or loop bound of twelve QSA layers: the slot reaches them only as the ring's address, the rotation weights' page (bank q % 8, offset (q // 8) * 4096 of a
row-major store of `N_QSA` pages) and the strip's tensor, and the runtime-argument padding (`qcaps`) raises when a layer's words exceed the twelve's.

**The draft layer's attention subtracts each head's maximum score (`PD_QSA_MAXSUB`, `qsa_maxsub.py`).** The streamers take `exp` of the raw scores, which holds for
the backbone (scores below about 35) and overflows on the MTP layer (160 to 767). The draft layer's forward runs inside `LayerRoute.draft`: a second
`layer_route` Union of its own built from the same templates, ids and relay (the GDN heads and the route hub taken from the backbone's), whose streamer and QSA
hub kernels are compiled with the define; the backbone's binaries do not change (`b1/probes/maxsub_build.py` compiles both on the mock cluster and compares
them byte for byte, and a test compares the sources with the define off against their text before it). The order: after the gather the cores' compute
packs the raw scores (the mask in) to the writer, which takes the maximum a head and writes six floats to the hub (DONE 0); the hub takes the largest a head,
rounds it up to bfloat16 and multicasts -M as six one-row tiles behind the queries (tile 49 on) and a flag word; the compute scores again, adds the tile with
one matmul against the ones tile, and takes `exp` as before. The hub's areas (40 x 32 bytes of maxima, 384 bytes of tiles) lie behind the thirteenth ring at
557,056, inside the 565,376-byte range; stamp words 27 to 30 hold the phase entered, DONE 0 as last seen, the count waited for and the shift sent. Binary sizes
a RISC (bytes, without and with the define): streamer brisc 4,688 / 5,312, ncrisc 4,700 / 4,704, trisc 12,492 / 13,380, 15,320 / 16,172, 7,916 / 8,700; QSA
hub brisc 13,384 / 14,916, the rest unchanged; each core's total stays under the 70,656-byte kernel-config ring. `PERSIST_MTP_MAXSUB=0` runs the draft layer on the
backbone's program (the control).

## 6. Open risks, ranked

1. **The kept builds inside the union.** P_R's QSA launch is bit-equal on the chips at 2, 3 and 5 rows with the base form,
   the single cuts and the aggregators, and with the route's tile, x4, w2, turn and h1; the kept forms of both lanes run
   together in P_R bit-equal at two and five rows, with the canary, the captured cache and P_1's restore (section 5.6). Three
   rows and the cost (K3) are not yet run with the kept forms, and the GDN launch's streamers leave 9,600 bytes beside S5.1's
   probe tensors at five rows. Mitigation: the base form and the single cuts as fallbacks.
2. **The broadcast span shared in time.** A missed multicast footprint or a word that must persist inside the span gives a
   silent difference or a hang. The known cases are rule 2's: the GO words (zeroed across launches, and within a QSA launch
   the QSA hold, which rests on the last row's GO word never holding S's data), the fabric core's handoff counts, which
   P_1's QSA S would overwrite at their old offsets, and the other way the words P_1 reads before writing them (CTRL's five
   rankers' done words lie in the span). Mitigation: `rows_program/plan.py` lists every multicast's offsets and size per
   launch type, P_1's QSA S and P_1's words. It checks them against the layout, the fabric core's words against P_1's S, P_1's
   words against P_R's regions and writes, and the hold's word at every R. S5.2's probe refuses to launch on a stale
   crossing word before a launch at R rows and before every one-row launch; its canary fills the activation rows with a
   pattern before each launch; the harness compares every layer. In the P_R to P_1 direction the hunt on the chips (section 3.4, H1) finds
   one range the plan lacked at two and five rows, hub 2's nine one-row slots, which P_1's restore now zeroes. The other
   direction is open: with `--switch device` the launch at R rows straight after the pairs differs (K1 at two and five
   rows), and the hunt stops at its budget with words on the streamers (81 KB at two rows, 111 KB at five), the aggregators
   (80 and 110 KB) and hub 2 (U's TMP, SCR, LOW_END, SPAN, RING and windows), so P_R's own start write is much larger than
   P_1's restore. Between P_R's own launches no start write is needed: S5.3's QSA launch straight after a GDN launch and a
   commit is bit-equal (section 5.7).
3. **The kernel-config ring.** P_R as one program takes 70,032 / 70,176 / 70,176 of its 70,656 bytes at 2 / 3 / 5 rows on
   the mock, with the route hubs' lean stamps (section 5.8): 480 bytes left at worst. As separate launches, as the harness
   runs them, every layer's launch takes up to 70,336 / 70,512 / 70,560 bytes, 96 left at five rows (section 5.11). The route
   hub's code is most of it (68,832 bytes for its five binaries at five rows in the one program, 69,344 without the lean
   stamps). The lead launch at R rows runs the GDN launch's binaries, so it adds nothing to the ring (section 5.9). The
   heads' buffers run 0 to 30 (section 5.8). Mitigation: the QSA launch's streamer runtime arguments (640 bytes at five rows,
   which set the separate launches' five-row minimum); hub 0's union merge (already off) and the reads hold moved out of
   the hub.
4. **Helpers at rows** have never run. If they differ or cost time at rows, P_R runs without them first (R4's configuration)
   and the helpers come back as their own step.
5. **The all-core hub-range tensor in P_1.** The tensor and V backed by it work in the GDN launch at rows on the chips. P_1
   must keep its arguments while its hub range becomes that tensor: the S5.6 gate checks it.
6. **The switch between P_R and P_1.** P_1's restore at P_R's end must cover every P_1 word that P_R overwrites
   (`plan.p1_words`: CTRL's five rankers' done words, hub 2's scaler tile, the streamers' one-row QSA words), and the rest of
   hub 2's and the streamers' one-row regions must be written by P_1 before it reads them. The plan checks the first;
   S5.2's probe checks the words before every one-row launch, and its `--switch p1` and `device` runs test the second on the
   chips. The restore needs RR_ONE (hub 0 sends every row's multicasts, so it knows when they are done); without RR_ONE a
   restore launch would be needed. The restore program (section 5.11) runs no device program. It rests on the first, and it
   makes two host writes for what install alone writes: CTRL's hub range from the copy `enter` keeps (OneShot's ONES and
   MASK constants among it, which CTRL's hub range tensor, allocated again from zeros, would lack), and OneShot's start
   write of the ids and GO slots. The harness's `--switch` runs and tails test it with all 48 layers. With the two writes
   they are bit-equal on every key at three and five rows, through two switches each way; without CTRL's, the first
   one-row step differs from layer 0 (section 5.11). `plan.p1_words` covers the hub range only, and P_1's install-time
   words were not in it. A P_1 word elsewhere that P_R reaches would show only as a difference, so `--snap` lists every
   byte of P_1's ranges that still differs after the restore, by core kind and field. On the chips the one marked word is
   hub 2's nine slots, which P_1's restore zeroes as intended. Still open here: the switch in the traced form (its
   allocations and host writes between replays) and the trace region per R, which is not measured yet.
7. **The round's cost.** A five-row verify pass is about 14.5 ms at 51 tokens with the measured GDN launch, against about 8.25
   for NOTES 30's "1.5x of the DRAM floor"; the GDN launch's growth at rows (the route's and the heads') is most of the gap.
8. **P_R's strips beside P_1's.** P_R lays out its own strips for all 48 layers and both leads, 807 MiB a chip, beside the
   served build's tensors and its 262,144-token context (section 5.11). If they do not fit, the first group fails at the
   layout, before anything launches; the run's DRAM lines give the room. Mitigation: helpers at rows, which let P_R run on
   P_1's strips.
9. **The commit's 0.2 ms a round** (GdnCommit's state copy) is an estimate; swapping state pointers per layer instead of copying
   would remove it, at the cost of a residue-like state slot argument in the traces.

## 7. What the other lanes must change first

- **`wt/reduce`:** the helpers at rows (HELPERS_AT_ROWS) when they are wanted back. `route_hub.hpp` carries this lane's
  ROUTE_QSA_INPUT (a QSA step at rows whose attention-output address is 0 or 1 reads nothing, and with 1 copies nothing) and
  ROUTE_P1_RESTORE (section 3.3: hub 0's end writes for P_1, in the rows path under the define, after `one_end`), which the
  route lane's copy of the hub should take.
- **`wt/qsarows`:** AGG_IN_HEAD.
- **This lane:** the traced verify pass per residue; the round (sections 5.12 to 5.14).
