# QSA rows: a QSA layer's attention at R rows (stage S4)

This note covers stage S4 of the rows-first decode (NOTES section 30): one QSA layer's attention for R consecutive tokens in one
launch. The R tokens sit at positions P .. P + R - 1, with P read on the device. Every row must be bit for bit the one-row launch
that a sequential decode would run for its token, on the same cache state and at the same position, including the K|V rows and
block keys it writes. The code is `b1/unified_kernels/qsa_rows.hpp` (layout, streamers' block, commit),
`b1/unified_kernels/qsa_rows_hub.hpp` (hub block), `b1/fused_ops/qsa_rows/` (op and kernels), and the chip probe
`b1/probes/qsa_rows_probe.py`.

**Status.** The base form passes on the chips: no hang; 24 of 24 cases bit-equal at 2K and 8K (R = 2, 3 and 5, every residue:
each row's output, kept blocks, K|V row and block key, the whole cache and block-key tensor, the layer's ring untouched, every
commit), 12 of 12 from the captured 8K context, and R = 5 at 16K and 32K. At R = 5 it takes 393.4 us at 8K against 639.3 us for
five one-row launches, 396.7 against 652.2 at 16K and 412.9 against 676.9 at 32K (section 3, with the measured breakdown). Row
r's attention output goes to row r of a DRAM output tensor (today's tensor form, with R rows), and with the rows program's
layout (`union=True`, section 2) to route hub r, whose handoff semaphore the hub raises. With the aggregators, the gated values
a row at a time and the rows program's layout, every case is bit-equal on the chips (runs/qsarowsv-20261221T000048Z: 72 of 72
synthetic and 72 of 72 from the captured 8K context at R = 2, 3 and 5, 2K and 8K, every residue), and every stand-in route hub
held its row bit for bit and woke once. With the hub's first three cuts as well (runs/qsarowsw-20261221T030217Z), 96 of 96
synthetic and 96 of 96 captured cases are bit-equal, and R = 5 at 8K takes 302.9 us with every switch the rows program can use
(1:1:1:1:1:7). With cuts 8 and 16 as well (runs/qsarowsx-20261221T033733Z), every case is bit-equal again (96 of 96 synthetic
and 96 of 96 captured with all five cuts, and each cut alone at R = 2 and 5), and R = 5 at 8K takes 257.4 us (1:1:1:1:1:31)
against 639.6 us for five one-row launches; R = 2 takes 154.8 us against 254.0. With cuts 32, 64 and 128 as well
(runs/qsarowsy-20261221T042130Z) every case is bit-equal (72 of 72 synthetic, 72 of 72 captured, each cut alone at R = 2 and
5), and R = 5 at 8K takes 243.5 us with 64 and 128 (1:1:1:1:1:159); R = 2 takes 141.3. Cut 32 is bit-equal but slower (section
3), and stays off on its own. With cuts 256, 512 and 1024 as well (runs/qsarowsz-20261221T044301Z) every case is bit-equal
(72 of 72 synthetic, 72 of 72 captured, each new cut alone at R = 2 and 5), and R = 5 at 8K takes 212.6 us with all eleven
(1:1:1:1:1:2047) against 641.1 us for five one-row launches; R = 2 takes 131.0 against 253.8. With cut 2048 as well
(runs/qsarowsa-20261221T051953Z) the 8K cases are bit-equal, and R = 5 takes 182.8 us (1:1:1:1:1:4095) and R = 2 118.5. Some 2K
launches with it stop on some chips (P 2047 at R = 2), and a build that moved its sends stopped at R = 3 and 5 wherever a row
completes a block, 8K included, so it was reverted; the cause is not found, and cuts 4096 and 8192 are built to find it (section
3).

**The cuts.** Four switches change how the launch runs, never what a row computes:
- `agg=True`: each row's sums of the selection rounds and its list merge run on an idle core of its own, the aggregator. On the
  chips it cuts the launch at R = 5, 8K from 393.7 to 332.3 us (the selection from 140.8 to 79.5).
- `xg=True`: each row's gated values are exchanged and multicast as soon as the row is gated, while the next row's attention
  runs, instead of all rows' after the last. With agg: 324.3 us (the output projection 26.7 against 34.5).
- `deep=True`: the fronts run ahead by a row, and the partial sums go out 8 pages to a flush. Bit-equal on the chips; about 6 us
  at R = 5.
- `split=2`: the odd rows' attention on a second set of 40 cores. Bit-equal and no hang on the chips, but it saves only about
  3 us at R = 5: two sets halve the compute a row, but their gathers then share the DRAM, which binds (section 3). It is not worth
  its 40 cores, and the rows program has no 40 free cores for it; `union=True` refuses it.

A fifth switch, `union=True`, changes where the launch keeps its state rather than how it runs: it is the rows program's layout
(ROWS_PROGRAM.md 2.4), with the handoff to the route hubs, the route's GO words zeroed, and the commit's P and n from device
scalars (section 2). With agg and xg it takes 335.6 us: its handoff added 9 us to the output (section 3).

A cuts word, `cuts` (bits `CUT_*`, 0 every build as before), changes how the launch moves bytes and multiplies, never which
bytes it computes (section 2): 1 sends the output's zero words back to back and hands each row over in one write; 2 reads the
input a tile face at a time and puts it in place with local NoC writes; 4 stamps each row's front on the hub's compute and two
points of the hub's preparation; 8 multiplies each weight tile of the projections and the output projection once into one 8x32
tile that holds the R rows (S1's unpacker gather, merged from `wt/rowtile`); 16 copies the further rows' scaler tiles from row
0's and converts the cos | sin rows a word a load in the hub's preparation; 32 runs the attention's six heads as the six rows
of one 8x32 tile on the streamers; 64 reads the selection's keys two a load in the streamers' rounds and emit; 128 (with agg)
has the streamers add each round's counts to their aggregators' words by NoC atomic increments; 256 (with 32 and the deep
form) stages a row's heads pages in the one-row layout before the row's PFREE and sends them in one write after it; 512 (with
64) stores the scores as their keys; 1024 (with 64 and the deep form) runs rounds 2 and 3 on round 1's list of matching keys;
2048 (with the deep form) runs each row's front in two halves on the hub's compute, the second halves (the cache rows and the
queries) while the selection runs. Two diagnostics for 2048's halves change no value: 4096 (with 2048 and 4) has each of the
hub's three compute threads write the last point of the fronts it passed into its own word, and 8192 (with 2048) has the hub's
BRISC wait for every second half before the index queries' exchange, so the second halves run with nothing else on the hub.
On the chips at R = 5, 8K, 1, 2 and 4 take the launch from 335.0 to 308.5 us (the output 18.8 to 8.8 us, the input 27.8 to
11.8), 8 and 16 take it to 261.2 (the projections 48.7 to 15.6 us, the output projection 25.8 to 13.6), and 64 and 128 take
it from 257.0 to 243.5 (the selection 80.7 to 66.6). 32 alone makes it 271.4 (the attention 87.8 to 102.2: section 3); with
256 as well the attention falls to 61.4 (8.8 us a row after the first), 512 and 1024 take the selection to 62.1, and all eleven
give 212.6 us. 2048 targets the fronts (40.4 us of the 212.6).

The probe runs any mix of them against the same references, prints each form as it completes, says where a row's kept blocks
and its selection differ, and reads the cores' state over the cluster when a launch hangs. Section 7 has the chip commands.

**The switch.** The rows form lives entirely in new files, so the one-row launch and every existing build compile to the same
code with the same arguments. A test (`test_qsa_rows_kernels_are_new_files_only`) checks that no existing kernel or op includes
the rows blocks. R is a compile-time argument (`qr_rows`) of the rows kernels, from 1 to R_MAX = 5, and so are the split
(`qr_split`, `qr_set`), the deep form (`qr_deep`, `qr_batch`), the aggregators (`qr_agg`, with their semaphore id `qr_agg_sem`),
the gated values a row at a time (`qr_xg`) and the rows program's layout (`qr_union`, with the route hubs' semaphore id
`qr_handoff_sem`).

## 1. The one-row launch, piece by piece

The one-row launch has two parts: the QsaStreamer block on 40 streamers, and the QsaHub block on the second hub core with the
fabric on its own core. The table sorts its work into what is tied to a row and what the R rows can share without changing any
row's bits.

| Piece (one-row phase, us at 8K) | Per row or shared | Why |
|---|---|---|
| Input exchange (part of 26.5) | shared | One exchange carries the R rows' 1,280-byte pieces, and one multicast puts them in the streamers' activation area. |
| Projections (most of 26.5) | shared weights, per-row sums | Each weight tile is read once from the F ring and multiplied into R rows (`matmul_block` with rt_dim R and the row stride as kt_dim). Row r's sums are the one-row unit's; R3 measured this bit-equal on the chips. |
| Norms, rotations, block mean (part of 10.4) | per row | The hub's compute runs the one-row `front()` once a row, on that row's own copy of the slots. |
| K\|V row, block key, queries | per row | Each is written at the row's own position: cache row p, and block p >> 2 when p completes it. |
| Index-query exchange (part of 10.4) | shared | One exchange carries the R rows' 256-byte pieces. |
| Key tile rows for scoring (3.4) | shared read, per-row scores | The streamers read the tile rows of the last row's complete blocks once. Each row scores them with its own index queries and marks a block not complete at its own position as -100, as the one-row launch marks its padding. |
| Selection rounds (4 x about 9.5) | shared exchanges, per-row decisions | Each round carries the R rows' histograms in one write a core and one exchange. Each row's key, need and quotas are its own. A row whose complete blocks all fit in K takes key 0 and unlimited quotas, as the one-row launch does. The rounds are skipped only when every row keeps every block. |
| Emit and lists (2.7 + 4.6 + 2.3) | shared exchange, per-row lists | A core writes R lists. One exchange carries them, and one multicast hands them to the streamers as they are. |
| Gather and attention product (26.7) | per row | A row's kept blocks go to the cores in the one-row order, so each core's groups, and with them every sum, are the one-row launch's. |
| Hub sums, division, gate (3.8) | per row | These are the one-row compute, with the row's own gate slabs. |
| Gated exchange (6.9) | shared | One exchange carries the R rows' 3,072-byte pieces. |
| Output projection (5.4) | shared weights, per-row sums | Rows mode, as for the projections. |
| Output sum and output (2.0) | per row | This is the one-row compute; row r is written to row r of the output tensor. |

**What cannot be shared: the union of the selected blocks.** A block's K|V rows could be read once for every row that selects
it, but only when the same core takes that block for both rows. The one-row order assigns block k of a row's list to core
k mod 40. Two rows' lists differ, so a shared block almost never lands on the same core with the same group position. Reading
the union and redistributing it would change each core's group composition, and with it the order of the sums. It would also
save only DRAM traffic, which does not bound the attention phase: a core takes about 13 blocks, 52 KB. So the gather and the
product stay per row.

## 2. The design

**Cores.** The launch uses the one-row launch's cores: 40 streamers and the second hub core, `qstep.second_hub` (core (4, 8) on
the mock grid, (5, 8) on the QuietBox), with the fabric on link 1 as today. With `split=2` it also uses set B, 40 of the cores
it otherwise leaves idle (`set_b_cores`: the first 40 in row order inside the multicast rectangles, which cover every core but
the two hub cores, that are not streamers). With `agg=True` it uses R more of those cores, the next R_MAX after set B's
(`agg_cores`), one a row. One hub that holds R rows does not fit unless it works through the rows in turn
where they cannot share and aliases every phase's arrays. It fits at R_MAX = 5.

**The hub's region (801,792 bytes at R_MAX = 5)**, every offset in `qsa_rows.hpp` and in op.py's `S` and `H` (a test checks
they agree):
- **Parameters:** the R rows' parameters (128 bytes each: key, tail block, 40 quotas), multicast as they are.
- **Gated exchange:** [row][rank] 3,072 bytes. A row takes 194 tiles: the four chips' 192, then two zero tiles, so a row's
  output projection never reads the next row.
- **PART:** 320 KB, one row's partial sums at a time. Before the attention, PART also holds the input, index-query and
  histogram exchanges, the cores' histograms, the cores' kept blocks ([row][core] 1,088 bytes) and the list exchange: 300,800
  bytes at R = 5. After the attention, it holds the output projection's slabs and the outputs, 102,400 bytes.
- **Front windows:** R of 56,320 bytes. Window r holds the one-row launch's slots, swapped pairs, gate slabs, scaler tile,
  rotation weights and cos|sin rows, with the one-row layout. The hub's compute runs row r's `front()` on the base
  `region + H_WIN0 - QS_SLOT + r * WIN`, so the one-row compute code and its compile-time offsets serve every row unchanged.
- **Landing area, scratch ring, the 12 layers' rings, and RAW:** the layers' raw index keys at R rows, 12 x R x 768 bytes.

**The streamers' region (129,472 bytes):** each row's own index queries, queries with their unit row, mask tile, scores and kept
blocks; the lists as [rank][row]; the activations, a row at 80 tiles for the input and 194 for the gated values; and the core's
stamps (256 bytes). Set B's cores use the same layout at the same address: every multicast already reaches them.

**The sequence.** The GO values are the one-row launch's: 1 projections, 2 scoring, 3-6 rounds, 7 emit, 8 attention, 9 output
projection.
1. The hub reads P and the R input rows, exchanges them once, multicasts them and P, and raises GO 1. While the streamers run
   the projections at R rows, it reads each row's rotation weights and table rows into the row's window, and copies the
   layer's ring into the scratch ring.
2. For each row in turn: the hub copies the row's raw index key from RAW into the scratch ring's slot (P + r) mod 4, then runs
   the compute's `front()` on the row's window with the scratch ring. It writes the row's K|V row (and its block key when the
   row completes a block) to DRAM and multicasts the row's queries. After the last row, one exchange carries the index queries,
   and the hub raises GO 2.
3. Scoring, rounds, emit and lists run as in section 1.
4. **The attention, a row at a time.** A streamer's reader gathers row r's groups and its compute runs row r's product (with
   row r's queries and mask). Its writer sends row r's 60 partial tiles to PART once the hub's PFREE word is at least r. The
   hub waits for the 40 partials, the compute sums and gates them, and the hub copies the gated values to the row's exchange
   slot, then multicasts PFREE = r + 1. The streamers' reader and compute run ahead into row r + 1 while the hub sums row r.
5. One exchange carries the gated values. The output projection runs at R rows, the compute sums each row's slabs, and the hub
   writes row r to row r of the output tensor. At the end the hub resets PFREE, GO and the exchange counters.

**The split (`split=2`).** Set A (the streamers) runs the even rows' attention and set B the odd rows'. Core j of set B takes
exactly core j's blocks for its row (the lists, the parameters and the queries are multicast to every core, set B included), so
a row's gather, product and partial sums are the one-set launch's. Set B writes its partial sums into PART_B on the hub, a
327,680-byte CB of the hub core alone (index 14; the hub's region has no room for a second PART, the hub's CB area does), and
counts its rows on a third semaphore. Each set has its own pacing word: set A writes its k-th row once PFREE is at least k, set
B once PFREE_B is. The hub takes the rows in order, row r from PART or PART_B, with the same sums code at the other base. So set
B's row 1 lands while the hub sums row 0, and set A's row 2 while it sums row 1: the products of two rows overlap each other and
the hub's sums and gate. The hub multicasts PART_B's address (S_PB) and zeroes PFREE_B at the start.

**The deep form (`deep=True`).**
- *The fronts run ahead by a row.* After the projections the hub builds every row's scratch ring at once (row r's: the launch's
  ring with rows 0 .. r's raw keys in their slots, in HIST's bytes, which the rounds use only after every front) and pushes
  every row's token. The hub's O1 and Q CBs hold two rows' pages, so the compute runs row r + 1's `front()` while the hub sends
  row r's index query, K|V row, block key and queries. A row's sends end in a flush rather than a barrier; one barrier before
  the index-query exchange puts every K|V row and block key in DRAM before GO 2.
- *The partial sums go out in batches.* The streamers' OUT CB holds 64 pages (a row's 60), so a row's product never waits for the
  hub to take the previous row, and the writer sends 8 pages to a flush instead of one. Each page's address wraps at the CB's
  end on its own, and the pages are popped one at a time: `cb_pop_front` wraps the read pointer only when it lands exactly on
  the CB's end, so popping 8 at once from an arbitrary page would leave it past the end.

**The aggregators (`agg=True`).** Each streamer sends row r's counts (32 bytes) each round, and row r's kept blocks after the
emit, to row r's aggregator instead of the hub, and raises the aggregator's semaphore (AGG_SEM). Aggregator r (the QsaRowsAgg
block, BRISC alone) sums its row's 40 cores' counts with the hub's code for one row, writes the row's 64-byte piece into the
hub's histogram exchange, and raises the hub's AGG_SEM; after the rounds it merges its row's 40 lists, in core order and cut at
543 entries as the hub does, into the hub's list-exchange piece. The hub waits for R raises where it summed or merged, then
runs the exchange and the decisions as before. The R rows' sums and merges thus run at once on R cores. The hub's quotas, which
split each row's blocks equal to its key over the cores in order, read each core's count of the last round, so the streamers
send the last round's counts to the hub as well, in every form.

**The gated values a row at a time (`xg=True`).** Once the hub has gated row r and raised PFREE, it exchanges row r's 3,072-byte
piece (an exchange a row: exchanges 7 .. 6 + R) and multicasts the row's 12,416 bytes to the streamers' activation area, while
the streamers send the next row's partial sums. The hub's BRISC is not the attention's bound (it waits about 10 us a row for
the next row's partials), so the exchanges hide behind the attention, and after the last row only that row's exchange and
multicast remain before GO 9. Each exchange still waits for its own pieces before the next starts, so the two exchange counters
alternate as before. An aggregator's arrays
sit above the streamers' region (129,472 .. 179,264 of the region tensor), where no multicast reaches; it reads GO to learn
whether the rounds run (at 2K every row may keep every block).

**The launch's own constants.** A one-row launch on the same cores writes over some bytes the rows launch reads as constants
(its parameters, index queries, lists and activations sit where the rows layout keeps the pacing words, the writer's zeros, the
ones tile and the unit rows). The rows launch therefore writes those itself each time: each streamer's reader writes the
writer's zeros, the ones tile and each row's unit row at its start; the hub writes each row's scaler tile while the projections
run, and multicasts PFREE = 0 (and PFREE_B = 0) before GO 1. It does not rewrite every zero of the hub's region (the gated rows'
padding tiles, for one), so `RowsAttention.reset` still comes first after a one-row launch on the same cores; the probe resets
before each launch.

**Stamps.** The hub's BRISC stamps every phase into 48 named words at QH_STAMP (`T_*` in `qsa_rows.hpp`, `qr.STAMP`): input,
exchange, preparation, projections, each row's front, the index-query exchange, scores; for each round the histograms in, the
sums done (SUMS), the exchange done (XH) and the decision (ROUND); emit, the lists merged (MERGE), exchanged (XI) and multicast
(LISTS); each row's partial sums in and gated; the gated exchange, the output projection, the outputs written and the end. Each
streamer and set B core stamps its own phases into 64 words at S_TRACE (`TN_*` NCRISC, `TB_*` BRISC, `TT_*` the compute's
packer; `qr.TRACE`): weights in, keys in, scores, histograms, emit, and for each row the gather, the tilize, the scores and
exponentials, the product, the PFREE wait and the last page sent. An aggregator stamps its sums' sends in the TB_HIST slots and
its list's in TB_EMIT. A zero word is a phase the core did not run (each launch zeroes its words first).

**The words the hub sets are 16-byte aligned.** The hub sets each streamer word it paces (S_GO, S_POS, S_PFREE, S_PFREE_B, S_PB,
S_PA) with a NoC write from its scratch word (QH_SCRATCH = 64). A NoC write keeps the low four address bits of its source, so a
word off that alignment would land on the aligned word before it. A static_assert and `test_qsa_rows_stamps_split_and_deep_fit`
hold this. S's first kilobyte holds those words at 0 to 80, the histogram counts at 96, the rows' flags at 256, the writer's
zeros at 320 and the stamps (256 bytes) at 384; the parameters start at 640.

**The raw index keys, the scratch ring and the commit.** Section 6 has the reason. The launch never writes the layer's ring.
Row r's raw key goes to RAW slot r; the scratch ring starts as the layer's ring and takes rows 0 .. r before row r's block mean,
exactly the ring the sequential decode would have at row r. `QsaRowsCommit` (`commit_program(q, P, n)`, BRISC on the hub core)
copies the first n rows' raw keys into the layer's ring in row order, once the verify step knows n. P and n are runtime
arguments, or (`commit_program(q, None, None, union=True)`) read from the position scalar and an n scalar (`n_tensor`,
`write_n`) at its start, so the commit sits in a trace; with union it reads the raw keys from the RAW tensor (below).

**Running one-row code once a row: the CBs start each row at their bases.** The one-row compute reads some CBs' pages by index
from the read pointer and packs runs of pages into others: the hub's `front()` packs eight or nine pages into X2 at once, reads
SS by address and RC by index, and its DM reads O1's pages as one run; the streamers' attention reads T and E by index. Neither
the unpacker's index nor the packer's run wraps at a CB's end. The one-row launch runs each once, from the CBs' bases, so it never
meets the end. At R rows each runs R times, so after each row the pages the row left unused are pushed and popped empty
(`skip_pages`): one page of X2, SS and RC and one of O1 after a row that completes no block, and 16 pages of T and 6 of E for each
of the four groups a row did not use. Every row then starts at the bases, as the one-row launch does. The page counts are the
one-row pieces' (`qstep.pieces`); the op checks them at build time, and a test checks the source. The streamers' output
projection packs its R rows a page at a time, since OUT (16 pages) can be anywhere by then.

**The rows program's layout (`union=True`).** ROWS_PROGRAM.md 2.4 gives every core of the rows program the same hub range,
565,376 bytes (`oneshot.HUB_BYTES`) at one address. The launch keeps its state there as follows (offsets from the range's base,
`U_*` in `qsa_rows.hpp`, `qr.U` in op.py, checked against each other by a test):

| Offsets | On hub 2 | On the other cores |
|---|---|---|
| 0 to 64,512 | the rows' parameters, the commit's scalars (1,152), the gated exchange (2,048, five rows of 12,416) | the route hubs' own layout |
| 64,512 to 370,688 | the launch's raw keys (five rows of 768), the five front windows (69,632), the landing area (351,232), the scratch ring (366,592) | likewise |
| 374,336 to 503,808: the broadcast span | free | S (129,216 bytes) during the attention; the route's activation rows at the span's top during the route |
| 503,808 to 565,376 | the 12 layers' rings, at the one-row hub's offset (`QS_RING`) | the route hubs' XOUT to TAIL |

- **PART is a buffer of hub 2** (CB 15, 40 pages of 8,192 bytes: 327,680), as the split's PART_B already is, so hub 2's buffers
  come to 489,472 bytes (the design allowed 497,664). Its parts keep their offsets from its start. The hub sends PART's address
  to every streamer's S_PA (and so to the aggregators') before GO 1, with a write barrier, and the streamers and aggregators
  write their histograms, kept blocks, list pieces and partial slabs there through it; the hub's compute reads it from the
  CB's read pointer.
- **RAW is in DRAM.** The projections write the launch's raw keys at 64,512 as before; once they are in, the hub copies the R
  rows (R x 768 bytes) to page q of the RAW tensor (`raw_tensor`, a 4,096-byte page a layer, interleaved), and the commit reads
  that page back.
- **S's base is a builder argument** (`program(..., s_base=)`); the rows program passes 374,336, the span's base. S's control
  words and stamps are in its first kilobyte, which the activation rows (at most 5 x 22,656 + 256 bytes, at the span's top)
  never reach.
- **The handoff.** After the output projection, the hub writes row r of the output tensor and hands row r to route hub r
  (`Handoff`: the hubs' NoC coordinates, two L1 addresses and the semaphore id, 9). With addresses, it writes its chip's 640
  values of the row straight into hub r's L1 (each of the 20 tiles' first 16 values at `attn` + 64 t, the second 16 at `stage`
  + 64 t, or with `CUT_OUT` and `stage` 0 the row in one write at `attn`), then raises hub r's handoff semaphore after a write
  barrier. The launch refuses a handoff without `attn`: a route hub that reads row r from the output tensor is not a form the
  rows program uses (`qsa_launch.handoff` always gives ATTN and STAGE), and the probe's stand-in for it hung (section 8). The
  output tensor stays available (`out=`), so the bit checks can read both.
- **The route's GO words.** S overwrites them on the streamers and helpers. After its last multicast into S and before the
  first handoff, the hub resets S's pacing words (PFREE, PFREE_B, GO) and multicasts zero to each address in `zero_words` (up
  to 8: the R rows' GO words and the union's ready word), then a write barrier.
- **The aggregators' semaphore** is an argument (`agg_sem`, default 15). All 16 ids are taken in the rows program, so it
  reuses one of the GDN ids (10 to 15), which a QSA launch does not use.

The probe stands five idle cores in for the route hubs: each runs `receiver_kernel` (BRISC: wait for the semaphore, then record
the time and the count), and the probe checks the handed values against the output tensor's, every route hub's count (exactly
one) and that every zeroed word reads zero on the streamers and the stand-ins.

**The aggregators in the rows program.** The design assumed the base form. The aggregators need R cores that are free during
the selection and an L1 span for their arrays (49,792 bytes at S + 129,216, inside the hub range: 503,552 to 553,344). In P_R
the 48 head cores are idle for the whole QSA launch, and that part of their hub range is free, so the cheapest place is five of
them: `QsaRowsAgg` as one more block in the head kernel, picked by the runtime word, about 1.6 KB of BRISC code (the head
kernel's 50,500 bytes to about 52,100 of the 70,656-byte kernel-config ring) and no cores taken from the core map. Five of the
15 helpers, idle during the attention, would also do; the head cores leave the helpers for later work.

**The cuts word (`cuts`, the hub's `qr_cuts`).** With 0 every kernel compiles to the code it had before the word (the binaries'
md5 sums are unchanged); each bit adds a branch the launch takes instead. The hub's word carries 1, 2, 4 and 16; 8 is the
streamers':
- `CUT_OUT` (1), the output. The resets (PFREE, PFREE_B, GO) and the words to zero are all zeros, so they go out from one
  scratch word back to back, with one flush before the first and none between (a flushed multicast a word took about 0.75 us
  each, seven before the first row with union). With a `Handoff` whose `stage` is 0, row r goes to route hub r in one write of
  the O3 page's first 1,280 bytes: a tile's 32 values in its 64 bytes, which is the layout the route hub builds at ATTN from
  the output tensor (its reads of row r's two halves, then its copy of the second half into place), so the route hub needs
  neither. The hub then raises the semaphore after a write barrier, and waits for the increments' acknowledgements once,
  after the last row, rather than after each. In the rows program the output tensor is left out (`out=None`).
- `CUT_IN` (2), the input. Row r of the input tile is 32 bytes at 32 r and 32 bytes at 512 + 32 r, so one read of R x 32 bytes a
  tile and face brings every row's halves (40 reads, not 200 of 32 bytes); they land at TMP + 512 t + 256 f + 32 r. Local NoC
  writes of 32 bytes (a NoC write keeps only its source's low four address bits) then put row r's halves in a row at its
  exchange piece, in place of the BRISC's repack (about 1,600 L1 loads and as many stores).
- `CUT_FTRACE` (4), a diagnostic: the hub's compute stamps each row's front() at H_CTRACE (1,280, below the gated exchange),
  which the BRISC zeroes at the start: the start by the unpacker once it has the row's token (the packer never waits on the
  token, so its own start stamp was the launch's start), the end by the packer. The BRISC adds two stamps in its preparation:
  its reads in, and the tables and scaler tiles written.
- `CUT_ROWTILE` (8), the streamers' (b1/ROWTILE.md, merged from `wt/rowtile` 690331991c). At R > 1 a projection unit and an
  output projection unit multiply each weight tile once against one 8x32 bf16 tile whose rows 0 .. R - 1 are the R rows' K
  tile, which the unpacker gathers from the rows' 1x32 tiles where they lie (`RowTile::Gather<STR>`, STR_IN = 80 for the
  projections and STR_G = 194 for the output projection: Z steps of 1 and 2), instead of once a row (`matmul_block` with rt_dim
  R). A unit's R rows come out as one 8x32 fp32 page, and the writer sends row r as face 0's row r and face 1's row r, the two
  halves of the 1x32 tile it sent before, to the same place. Before each phase's units the compute switches source B and the
  packer to the 8x32 tiles (`RowTile::shape`, the matmul init, `Gather::on`), and after them back to QI's and OUT's 1x32 tiles,
  the geometry `compute_kernel_hw_startup` set (`Gather::off` returns source B's YDim to 1). The kernel takes the define
  `QR_ROW_TILE`, the named args `qr_act8_cb` and `qr_out8_cb`, and two CBs at 15 and 16 (one 8x32 bf16 page; eight 8x32 fp32
  pages: 8,704 bytes a streamer), the rows program's own row-tile CBs on those cores, with the same formats. Set B and R = 1
  are unchanged.
- `CUT_PREP` (16), the hub's preparation beside the projections: row 0's scaler tile by stores as before, each further row's a
  local NoC copy of it (one write of 4 KB, not 1,024 stores), and the cos | sin rows converted from bf16 a word (two values) a
  load, which writes the same fp32 words.

**Position on the device.** The hub reads P from the position scalar, as the one-row launch does. The streamers derive their key
tile rows from (P + R) >> 2, and each row's complete count from P + r. The program depends on P mod 4 alone: the hub compute takes
it as a runtime argument, as the one-row launch takes "completing".

## 3. Cost at R rows: measured, where a row goes, and the cuts

**Measured** (the base form; the hub's start to end, median of 5; runs/qsarowsq-20261220T212550Z for R = 2 and 3, the
2026-12-20 runs qsarowsr, qsarowss and qsarowst for R = 5):

| Context | R | R one-row launches (us) | One launch at R rows (us) | Ratio | Selection (us) |
|---|---|---|---|---|---|
| 8K | 2 | 254.6 | 199.5 | 0.78 | |
| 8K | 3 | 383.3 | 265.2 | 0.69 | |
| 8K | 5 | 639.3 | 393.4 | 0.62 | 139.9 |
| 16K | 5 | 652.2 | 396.7 | 0.61 | 143.7 |
| 32K | 5 | 676.9 | 412.9 | 0.61 | 159.8 |

So a launch at R rows costs about 127 + 66 (R - 1) us at 8K. At five rows it runs in every QSA layer, 12 a round, so each 10 us
a launch is about 0.12 ms a round. Past 8K only the selection grows (scoring, and the rounds' and emit's loops over more key
tile rows); every other phase is flat, since a row keeps K = 512 blocks at every context past 2K.

**The breakdown at R = 5, 8K** (chip 0, us; the four chips' totals 392.1, 393.5, 395.0 and 400.9):

| Segment (stamps) | us | Inside it |
|---|---|---|
| Input (START to XIN) | 26.5 | the five rows read, exchanged and multicast |
| Projections (XIN to PROJ) | 48.7 | the rows-mode matmul (S1's unpacker gather takes this when the lanes merge) |
| Fronts (PROJ to FRONT 4) | 45.8 | 8.8, 8.8, 8.8, 10.5 and 8.8 a row, one row after another |
| Index queries and scores (to SCORES) | 16.1 | the exchange by 130.4, the scores by 137.1 |
| Rounds (to ROUND 3) | 99.7 | the cores' part (to HIST k) 5.1, 4.7, 4.7, 4.4; the hub's (HIST k to ROUND k) 18.4, 22.0, 19.6, 20.8 |
| Emit and lists (to LISTS) | 24.0 | quotas and emit 6.9; merge, exchange and multicast 17.1 |
| Attention (LISTS to GATE 4) | 86.7 | the first row 30.4, then 14.1 a row; the hub's sums and gate 4.1 a row |
| Output projection (to OUTP) | 34.8 | the gated exchange and multicast (to XG, 13.6), the rows-mode matmul |
| Output (OUTP to END) | 9.8 | each row's sum and writes |
| **Total** | **392.1** | |

**Where the selection goes.** At one row a round takes about 9.5 us: about 4 on the chip and 4.5 of exchange. At five rows it
takes about 24.5. The cores' part (the parameters' multicast and GO, R histograms a core, one write) stays at 4.4 to 5.1 us, and
the exchange carries the R rows' 64-byte pieces at once, so it barely grows (2.2 to 3.0 us of transfer at these sizes, about
4.5 with its handshakes). What grows is the hub's own work between "hist in" and "decided": the sums, 40 cores x 8 packed words
for every row (1,600 L1 loads a round at R = 5, each an uncached load), then the decisions, up to 16 bins x 4 chips a row. That
is about 15 of the 20 us at R = 5: about 3 to 3.5 us a row a round, or 13 of the 66 us a further row costs. The lists are the
same story: the hub merges about 512 entries a row from 40 cores' lists before the exchange, 17.1 us at R = 5 against about 7
at one row.

**The cut: the aggregators** (`agg=True`, section 2). The R rows' sums run at once, one row an aggregator. Measured at R = 5, 8K
(chip 0, runs/qsarowsu-20261220T230547Z, timed before the quotas read the hub's last-round counts, which adds one write a core
in the last round): the launch 332.5 us against 393.8 for the base form; the selection 79.4 against 140.9; a round's sums 3.7 us
against 17.2; the lists' merge 2.4 against 11.2.

**All the cuts at R = 5, 8K** (the same run, chip 0, us):

| Form | Launch | What moved |
|---|---|---|
| base (1:0) | 393.8 | selection 140.9 |
| agg (1:0:1) | 332.5 | selection 79.4 |
| agg and split (2:0:1) | 330.1 | attention 84.5 against 87.6: the first row 52.8 (31.2 without the split), then 7.9 a row (14.1) |
| agg and deep (1:1:1) | 325.7 | fronts 40.2 |
| all three (2:1:1) | 321.4 | |

Considered and not taken:
- *Fewer rounds once a row is settled.* A round's streamers' part and exchange serve every row, so a round could be skipped only
  when every row is settled, and with 16-bit keys and many ties among bf16 scores a row's need rarely meets a bin's count before
  the last rounds. A row stopped early would also carry a different key than the one-row launch's, so the bit argument would
  rest on the lists alone. The aggregators cut every round.
- *A radix of 8 bits (two rounds).* 256 bins a row make the sums and the decisions 16 times larger, more than two rounds save.
- *The decisions on the aggregators.* They need the four chips' sums, which reach the hub by the exchange; a further hop and
  raise to the aggregators would cost about what the 2.5 us of decisions do.

**The attention: compute and DRAM are matched.** A row's gather reads its 512 kept blocks, 4 positions of 1 KB each on every
chip: 2 MB a chip a row, about 12.8 us alone (the first row's gather, 263.3 to 276.1 us at R = 5, 8K: about 160 GB/s). Each
further row comes 14.1 us after the one before, and that is its compute: the tilize waits for the row before's product, and
then the exponentials (about 6 us) and the product (about 6 us) run; the gathers finish 5 to 20 us before their tilize. So
the base form is bound by the compute a row, with the DRAM just under it. The split shows the other side: two sets halve the
compute a row, the two sets' gathers then share the DRAM, and the attention falls only from 87.6 to 84.5 us (the first row
52.8 us, the further rows 7.9 apart: the five rows' 10 MB at the same rate).

The rows' kept blocks overlap (the references', runs/qsarowsv-20261221T000048Z; blocks read once against R x K):

| Context | R = 2 | R = 3 | R = 5 |
|---|---|---|---|
| 2K | 511 to 512 of 1,022 to 1,024 | 511 to 512 of 1,533 to 1,536 | 512 to 513 of 2,557 to 2,560 |
| 8K, synthetic | 883 to 909 of 1,024 | 1,140 to 1,201 of 1,536 | 1,505 to 1,547 of 2,560 |
| 8K, captured | 685 to 924 of 1,024 | 839 to 1,232 of 1,536 | 1,263 to 1,558 of 2,560 |

A gather of the union alone saves little: the further rows are bound by their compute, and the first row's gather is still
whole. It pays with more compute a row. With two sets and the union read once (40 to 51% fewer bytes at 8K, 80% at 2K), the
DRAM would take about 7.7 us a further row at 8K and the compute about 7.05: the attention about 31 + 4 x 7.7 = 62 us against
87.6, and about 59 at 2K. Two sets need 40 cores the rows program does not have, so the lever is the compute a row (the
exponentials and the product) first, and the union once the compute is below the DRAM.

**The hub's cuts on the chips** (R = 5, 8K, agg, xg and union; runs/qsarowsw-20261221T030217Z, chip 0, us):

| Form | Launch | What moved |
|---|---|---|
| 1:0:1:1:1 | 335.0 | output 18.8 |
| 1:0:1:1:1:1 (`CUT_OUT`) | 324.8 | output 8.8: the zeros out 5.2 after the output projection, the route hubs woke 322.4 to 324.7, each row in place as it woke |
| 1:0:1:1:1:3 (and `CUT_IN`) | 308.1 | input 11.8 against 27.8 (the hub's reads and placing 6.4 against 22.5); the projections end 16 us earlier with it |
| 1:0:1:1:1:7 (and the stamps) | 308.5 | |
| 1:1:1:1:1:7 (and deep) | 302.9 | fronts 40.3 against 46.0 |

**The DRAM handoff hung, in the probe's stand-in.** `--handoff dram` (P 8188 at R = 2 with cut 1, and R = 5 with cuts 3) hit the
120 s watchdog. The post-mortem has every chip's hub through END and both stand-ins woken on a count of 1: the hub was done.
The stand-ins were not: in that form the probe gave them `attn` 0 and `stage` 0 (the route hub's addresses, which a DRAM handoff
leaves out) as their own landing addresses, so each read its row's halves into L1 bytes 0 to 1,280, over its own BRISC's boot
code and mailboxes (from 96), and never reported done. The rows program never uses the form, so it is gone rather than fixed:
the launch refuses a handoff without `attn`, the stand-in's DRAM form and `--handoff dram` are removed, and the stand-in
refuses an address of 0. The hub's binaries are unchanged.

**The fronts on the hub's compute** (`CUT_FTRACE`, chip 0, us): without the deep form rows 1 to 4 take 8.7, 8.7, 10.2 and 9.0
from one packer end to the next; with it 7.2, 7.2, 8.7 and 7.2, back to back, and the hub's FRONT stamps follow them (7.4, 7.3,
9.0 and 7.1 apart). So with the deep form front() is the compute's own 7.2 us a row (8.7 for a row that completes a block), and
the BRISC does not gate it; without it the compute also waits about 1.5 us a row for the token, which the BRISC pushes only
after the row before's writes. (Row 0's start was not recorded: the packer took it at the launch's start, before the BRISC
zeroed the words; the unpacker stamps it now, after the token.)

*Batching the rows' norms phase by phase: not built.* What a front costs is its tile operations. A row that completes a block
does 15 more of them (the two ring means, a square, a reduction and a root more, the block key's four loads, and their packs)
and takes 1.5 us more: about 0.1 us an operation. A plain row does about 75 (47 unpacks of 4 KB fp32 tiles in the squares,
reductions, roots and rotations, 28 packs), which is its 7.2 us. Batching keeps every one of them and takes out only the inits
and pack-to-unpack waits between phases, an estimated 0.5 to 1 us a row, 2 to 5 us at R = 5; and it needs every row's X2, SS
and RC tiles at once (3 x 9 x 4 KB a row, 540 KB at R = 5) where the hub's union layout has about 12 KB free. The lever for
the fronts is the deep form in the rows program (46.0 to 40.3 us at R = 5).

**The projections and the output projection** (R = 5, 8K, cuts 7): the projections take 48.7 us (XIN 11.8 to PROJ 60.5) and the
output projection 25.8 (the gated exchange's last row 4.6 us, then about 21 us of units, packed by 299.0). Both are the
streamers' compute: the projections' weights are all in by 22.9 us, and the units' last page is packed at 60.4. The rows mode
pays R times one row's multiply a weight tile (199.5 ns a BF8 tile at R = 5); the gather pays 59.4 (43.0 at R = 2, 44.2 at R =
3; ROWTILE.md section 3). With `CUT_ROWTILE` (cuts 15) the output projection takes 12.5 us, and the projections 35.2: the
units are done early, and the hub's preparation binds (next paragraph).

*The hub's preparation then binds the projections.* Beside the projections the hub's BRISC reads each row's rotation weights
and table rows, converts the cos | sin rows to fp32 (256 two-byte loads and 256 stores a row) and writes the row's scaler tile
(1,024 stores): 7,680 L1 accesses at R = 5, 35.2 us (XIN to PREP, the same with every cut), which the 48.7 us of units hide
today. The hub waits for both, so with the gather alone PROJ would come at PREP's 47.0, not near 26. `CUT_PREP` writes the
scaler tile once and copies it (4 KB a further row by a local NoC write) and converts a word (two values) a load: 2,944 of the
7,680 accesses. With both (cuts 31) the preparation's writes end at 24.5 us and the projections take 15.6 us; the launch at
R = 5, 8K takes 261.2 us with cuts 31 and 257.4 with the deep form as well (1:1:1:1:1:31), against 302.9. The breakdown's
"preparation" line (cut 4) gives the preparation's reads, its writes and the ring copy against the projections' end, and the
streamers' line when their last unit was packed.

**Where the five-row layer still goes** (1:1:1:1:1:31, R = 5, 8K, chip 0, us; 257.4 against about 127 for one row):

| Segment | us | Inside it |
|---|---|---|
| Input | 11.6 | |
| Projections | 15.6 | the preparation's reads by 13.0, its writes by 24.4 |
| Fronts | 40.5 | about 7.2 a row on the hub's compute (8.7 for a row that completes a block) |
| Index queries and scores | 16.4 | the exchange by 77.5, the scores by 84.1 |
| Selection | 80.7 | four rounds of: the cores' histograms about 5.3, the aggregators' sums 3.7, the exchange 0.4 to 4.1, the decisions about 1; then the quotas and emit 7.1, the merge 2.4, the exchange 2.0 and the multicast 3.4 |
| Attention | 87.3 | the first row 30.9 (its gather 12.3 after the lists, then 13 of compute), then 14.1 a row; the hub's sums and gate 4.2 a row |
| Output projection | 13.6 | |
| Output | 8.8 | |

The rows' gathers end 9 to 10 us apart (161.7, 172.1, 181.2, 189.6 and 197.9 us), each before its tilize; each row's
exponentials take about 6 us and its product about 6, so the attention is the compute's, 14.1 us a row, with the DRAM at
about 9 under it.

**The cuts after the projections, on the chips and ranked** (R = 5, 8K; every one bit-equal by construction, section 5;
runs/qsarowsy-20261221T042130Z and runs/qsarowsz-20261221T044301Z for the measured ones):

| Cut | Phase it cuts | Measured or estimated (us) | State |
|---|---|---|---|
| 128 `CUT_ATOMIC`: the counts added at the aggregators as they come | selection, the sums 3.7 a round | -13.5 with 64 (the sums 0.3 a round) | on the chips |
| 64 `CUT_KEYS`: the keys two a load | selection, the cores' histograms and the emit | -3.6 alone | on the chips |
| 32 `CUT_HEADS`: the six heads in one 8x32 tile | attention's compute, 3.1 us a row against 13 | +14.4 alone: the row's transfer binds (below) | on the chips, with 256 |
| 256 `CUT_STAGE` with 32: the row staged before PFREE, sent in one write | attention, 14.1 a row to 8.8 | -27.7 (243.4 to 215.7 with 223) | on the chips |
| 512 `CUT_KEYED`: the scores stored as their keys | selection | -3.7 (239.7) | on the chips |
| 1024 `CUT_CANDS`: rounds 2 and 3 on round 1's list | selection | -2.7 (240.7) | on the chips |
| 2048 `CUT_PHASED`: the fronts in two halves, the second during the selection | fronts, 40.4 at R = 5 and 16.4 at R = 2 | -30.1 at R = 5 (212.9 to 182.8), -12.3 at R = 2 (130.8 to 118.5), 8K | on the chips at 8K; the 2K stop is found and fixed (below), the fix not yet on the chips |
| The union gather: each kept block read once, from a block store on set B's idle cores | attention, 8.8 a row to the hub's cycle (about 5.3) | about 13 at R = 5, 3.5 at R = 2 | not built: needs the store (below) |
| Raising PFREE once the hub's compute is past PART, before the gate | the hub's cycle, about 1 a row | 0 today (the gathers bind); about 4 at R = 5 with the union gather | not built |
| Three multicast rectangles (`QsaStep.three_rects`): the hub's arguments alone | every multicast, a command of four a call | 42 calls at R = 5 (34 with every block kept): at most 6.3 to 8.4 | in full.py: -3.6 a QSA layer, the step 6.857 to 6.813 ms, bit-equal |
| The selection in two rounds of 8 bits | selection, two of the four rounds (about 7.7 each) | 8 to 14, if a round of 8 bits costs under 1.5 rounds of 4 | not built |

**Where the five-row layer goes with all eleven cuts** (1:1:1:1:1:2047, R = 5, 8K, chip 0, us; 212.6, the four chips end 212.6,
214.9, 217.2 and 222.8): input 11.6, projections 15.6, fronts 40.4 (9.6, then 7.4, 7.3, 9.1 and 7.0), index queries and scores
16.6, the selection's rounds 30.8 and lists 14.6, attention 61.2 (the first row 26.2, then 8.8 a row), output projection 12.9,
output 8.8. At R = 2: 131.0, the attention's first row 25.5 and the second 9.9.

*The fronts (`CUT_PHASED`).* The hub's compute runs a row's front in 7.1 to 7.4 us, the rows back to back (cut 4's stamps), and
the compute runs nothing else from the projections to the attention. Before the attention only the index query and the block
key are needed: the scores read the exchanged index queries and the block keys in DRAM. The cache row and the six query rows
are read only after GO_ATTN. So 2048 runs a row's first half (the block mean when the row completes a block, the index query
and the block key: about a sixth of the front's tile operations) as the rows' tokens come, and then every row's second half
(K's norm and rotation with V, the six heads' norms and rotations) while the index queries are exchanged and the selection
runs: about 55 us at R = 5 for about 30 us of second halves. The BRISC sends a row's cache row and queries as their pages come,
without waiting, at GO_SCORE, at each round's GO (when the rounds run) and at GO_EMIT, and the rest after the lists exchange,
before the lists' multicast; a write barrier then puts the cache rows in DRAM before GO_ATTN. Measured at 8K
(runs/qsarowsa-20261221T051953Z, bit-equal): at R = 5 the launch from 212.9 to 182.8 us, the fronts 40.4 to 11.1, the second
halves 38.3 to 69.4 us into the launch and all five rows out before the lists; at R = 2 130.8 to 118.5, the fronts 16.4 to 4.0.

*The 2K stop.* Without the fix below, launches with 2048 stopped on one to four chips, more often at 2K than at 8K, at R = 2,
3 and 5, with a row completing a block or none (P 2044 at R = 2 stopped too), whether or not the hub's exchange ran beside the
second halves (8192 stopped as often), and seldom with 4096's stores in the fronts. The hub's state on every stopped chip, read
with its RISCs running (runs/qsarowsd-20261221T150810Z, six stops, section 7), is the same: in row 0's second half the unpacker
waits in cb_wait_front(RC, 7), the math thread and the packer wait in the mailbox read of that half's first scalar(), RC's
count is short by exactly the emit's seven pages (9 R received, while SS has 9 R + 7), every Tensix queue is empty, and nothing
moves in half a second. So the packer's RISC had gone past its emit to RC and its push, but the push never reached the pack
thread. A TRISC sends its Tensix instructions as stores, and the mailbox read is a load that blocks until the unpacker writes
the mailbox. That load passed the packer's last pushes (when the pack thread's queue is full, the stores wait in the RISC) and
then held them back, and the unpacker writes the mailbox only once it sees RC's pages: the three threads wait on each other.
Whether the queue is full when the packer reaches the read is a matter of a few cycles, hence the stop's randomness.

The fix (`pushes_in`, qsa_rows_hub.hpp): before a half's first scalar() the math thread and the packer call tensix_sync(), a
store and a load to the thread's PC buffer that return once the thread's earlier instructions are in and done; the mailbox read
after it holds nothing back. It costs nothing the threads do not wait for anyway, since the unpacker writes the mailbox only
after the pack thread's push has run. The unpacker's binary and every build without 2048 are unchanged (364 of 364 md5s at
R = 1, 2 and 5); the math thread and the packer grow by 48 bytes with 4095. The one-row front() reads its scales the same way
after its own emit to RC and has never stopped; it is left as it is, since changing it changes the one-row binaries.

What a drain sends depends only on the compute's pages, never on whether the rounds run: with every block kept the rounds' drain
points do not run, and the rows go at GO_SCORE, at GO_EMIT or after the lists exchange. `test_qsa_rows_phased_schedule` walks
the BRISC's steps from the source and every schedule of the compute's pushes against them, at positions where every row keeps
every block, where some do and the rest select, and where every row selects, for R = 1 to 5: each row goes once, in order, from
its own pages, and a barrier lands every row before GO_ATTN; with 8192 every row is out before the first exchange. On a hang the
probe prints each chip's NCRISC exchange index and, with cut 4, each row's front and the preparation's stamps; with 2048, the
second halves' start and end, the last row sent and how many were out before the last drain; with 4096, each compute thread's
last point.

*The hub's multicast rectangles (`QsaStep.three_rects`).* Each multicast the hub sends (a part's bytes or a GO) is one NoC
command a rectangle, and a command costs about 0.15 to 0.2 us whatever its size (the route lane's measure, its b1/REDUCE.md 23).
`qstep.geometry` leaves both hub cores, (5, 8) and (5, 9), out of four rectangles: logical columns 0 to 4 (50 cores), column 5
rows 0 to 7 (8), column 6 (10) and columns 7 to 10 (40). Column 6 (NoC x 7) and columns 7 to 10 (NoC x 10 to 13) are apart only
by NoC columns 8 and 9, which hold no Tensix core, so `merged_rects` makes them one, NoC x 7 to 13 and y 2 to 11 with 50 cores:
three rectangles over the same 108 cores, neither hub inside one. `QsaStep.three_rects` (off by default) gives the hub those
three: `pieces` writes `hub_rects()` into the hub's arguments (the count at arg 9, six words a rectangle), and the R-row launch
takes its rectangles from those arguments. So the one-row launch alone (qstep), with the route (attention_route), in the one
program (stage3_hubs) and at R rows all take it, and install sets it from full.py's `--qsa-three-rects`. The three hubs
(qc_hub_dm.cpp, qsa_hub.hpp and qsa_rows_hub.hpp) read the count at run time, so every binary is the same with it on or off (the
mock's 361 binaries of every form at R = 1, 2 and 5 have the same md5s with `--rects 3`). The hub sends the same bytes to the
same addresses in the same order to the same cores, and each GO still follows a flush of its bytes, so every output is
bit-equal.

The R-row hub's multicast calls a launch (a call is one command a rectangle, so three rectangles save one command a call):

| Form | Calls a launch | R = 2 | R = 5 | With every block kept |
|---|---|---:|---:|---|
| 1:0, the base form | 22 + 2 R | 26 | 32 | 8 fewer |
| 1:1:1:1:1:4095 (union, R words zeroed) | 22 + 4 R | 30 | 42 | 8 fewer |

The calls: the pacing words (1, one more with union, two more with the split), the input with its position and GO_PROJ (3), each
row's queries (R), the index queries and GO_SCORE (2), the rounds' parameters and GOs (8, none when every block is kept), the
emit's (2), the lists and GO_ATTN (2), each row's PFREE (R), the gated values (one a row with xg, one otherwise), GO_OUT (1),
and the words zeroed at the end (PFREE and GO, PFREE_B with the split, and the words the launch is given: R in the probe's union
forms). At 0.15 to 0.2 us a command, three rectangles save at most 6.3 to 8.4 us a launch at R = 5 (5.1 to 6.8 with every block
kept) and 4.5 to 6.0 at R = 2, if every command is on the path; the queries' sends during the selection (2048) and the PFREE
words during the attention mostly are not. The one-row hub's 28 calls a launch (20 with every block kept) save 4.2 to 5.6 us a
launch, 50 to 67 us a step of 12 QSA layers. The probe's `--rects 4,3` measures both, paired (section 7).

*The attention's rows with 256.* The rows follow the gathers: row r + 1's gather ends 8.3 to 9.6 us after row r's (143.6,
152.7, 162.3, 170.6 and 178.3 on the slowest core), and its tilize starts as it ends. From its gather a row takes 4.1 us to its
product (tilize 1.0, exponentials 1.1, product and sums 2.0), 3.3 more to its staged pages and 0.3 to 0.7 to send; the hub sums
and gates it in 4.3. A row's PFREE comes before the row has staged its pages (row 1: PFREE by 155.9, staged at 160.0), so PFREE
does not bind, and raising it earlier gains nothing until the gathers get faster. A row's gather reads 13 blocks a core (52 KB)
in two groups of eight, 2 MB a chip, in about 9 us: about 230 GB/s in 1 KB reads, the DRAM's floor for this cache layout.

*The union gather.* At 8K the five rows read 2,560 kept blocks, 1,549 of them different (a row shares 122 to 148 with the row
before and more with the rows before that), so reading each block once cuts the attention's DRAM bytes by 40%. A row still
takes its blocks in its one-row order (its k-th kept block on core k mod 40, in groups of eight) and its core sums them as
before; only where the bytes come from changes, so the bit equality holds by construction. What it needs is a place for a block
between the first row that reads it and the later rows that use it. The streamers have 69 KB of room left (103,552 less cut
32's 34,304), and the R rows' blocks need about 200 KB a core. Set B's 40 cores are idle in the split-1 forms with 659 KB free
each: as a block store indexed by block (block b on core b mod 40, slot b / 40, 4 KB a slot), they hold every block up to
about 26K positions (52 slots at 8K). A streamer would post each block of a group to its store core (the block, the rows to
copy, its IN slot's address); the store core reads the block from DRAM the first time, writes the requested rows into the
streamer's IN slot every time, and raises the streamer's semaphore, and the streamer pushes the group once its count is in.
The gathers then fall to about 5.5 us a row on average, below the hub's cycle (4.3, and about 1 between rows), so a row costs
about 5.3 us: about 13 us at R = 5 (3.5 at R = 2), and about 4 more with the earlier PFREE. It adds a store kernel on set B's
data-movement RISCs, a post and a semaphore a group, and an L1 hop a block; beyond about 26K positions the gather reads DRAM as
it does today. Row 0's blocks are all new, so the first row's fill (26.2: the gather 8 to 13 us across the cores, the compute
4.1, the stage 3.3, the send and the hub's 4.3) gains nothing, and the post and the hop add about 1 us to it.

*The selection's rounds.* A round at R = 5 is the cores' part (4.5, 4.2, 4.4, 3.8: from the decision to the slowest core's
counts; the fastest core's are in 2.0 to 2.2 us after the decision), the sums (0.2 to 0.3), the exchange (0.5, 4.1, 1.4, 3.3:
the wait for the slowest chip) and the decision (0.4 to 1.1). Rounds 2 and 3 scan a few candidate keys a row, and their cores'
part is still 3.8 to 4.4: what is left is a round's fixed cost (the decision's multicast, the spread between the cores, the
atomic increments), not the scan. So fewer rounds is the lever, not faster ones. A round of 8 bits finds the same key as two
rounds of 4 (the K-th largest key is one value whatever the radix), so two rounds of 8 bits are bit-equal. A row then has 256
counts a round: up to about 50 nonzero words a core a row in round 0 (250 atomic increments a core at R = 5, against at most
40), 1 KB a row through the exchange, and a decision over 256 counts on four chips (about 1,000 loads, some 10 us a row on one
RISC). It pays only with the decision split: the 16 coarse counts and the 256 fine ones counted in the same round, the coarse
nibble decided from 16 counts a chip and the fine one from the 16 under it. Overlapping round k's exchange with round k + 1's
scan is the same scheme: round k + 1's counts for every nibble round k can pick are the fine counts.

**What bounds a row of the attention** (the probe's per-row stamps, chip 0, us). A row's partial sums go to the hub once the
hub has taken the row before (PFREE), and the hub sums and gates a row in 4.1 us, so a row costs the larger of its compute
chain and the chain transfer, sums and gate, PFREE:
- *1:1:1:1:1:31: the compute.* Row 1's tilize starts at 177.3, 2.1 us after row 0's product ends (175.2); its exponentials end
  at 183.3 and its product at 189.3; its PFREE came at 180.7 and its last page left 0.3 us after the product. The gathers end at
  172.0, 180.7, 189.3 and 197.1, 8 to 22 us before their tilize. So each row is its tilize, 6 us of exponentials and 6 of
  product: 14.1.
- *1:1:1:1:1:63: the transfer.* The compute takes 3.1 us a row (tilize 1.0, exponentials 1.0, product and sums 2.1), and each
  row's product ends 5 us or more before its PFREE. From PFREE the slowest core's last write lands 12.3 us later (the fastest
  2.8): 40 cores send 7,680 bytes each, 307 KB, into the hub at once in 64-byte writes, about 25 GB/s. Then the hub's 4.1 us
  and about 1 us to the cores' PFREE: 17.6 us a row. The one-row form's 128-byte writes come out over the 6 us of the product
  and never queue like this.
- *The gathers* end 8.3 to 10.4 us apart in every form: the DRAM's floor for a row (2 MB a chip) at about 9 us.

So `CUT_STAGE` takes the transfer out of the PFREE chain as far as it can: with 32, each core puts its row's 120 pieces into
the one-row slot layout in its own L1 (local NoC writes, 2 to 3 us, while the hub takes the row before), and once PFREE comes
sends the 7,680 bytes in one write, at about the hub's link rate (307 KB in about 4 us, against 12.3). A row then costs about
4 + 4.1 + 1 = 9 to 10 us, level with the gathers: the attention about 87.8 to 70 us. The union gather is the lever after it.

*The attention's compute a row (`CUT_HEADS`).* A group of 8 kept blocks costs a row 48 score multiplies (6 heads x 8 K tiles),
6 mask multiplies on the partial last group, 6 exponentials and 6 packs of E; then 48 product multiplies and 6 sum multiplies:
every one with a 1x32 in0 tile, and a 1x32 in0 takes the matmul's partial-face path, 4 MVMULs a fidelity phase whatever its
rows (ROWTILE.md 2). With the six heads as the six rows of one 8x32 tile, a group costs 8 score multiplies (the queries'
tiles gathered at their stride: head h's tile k is 8 h + k), 1 mask multiply (the unit row once a head, in a CB of its own at
the same stride), 1 exponential and 1 pack, then 8 product multiplies and 1 sum multiply: about a sixth. The writer sends row
h of product page c where the one-row launch's page 8 h + c went, and row h of the sums page to pages 48 + 2 h and 49 + 2 h
(the one-row launch packs each head's sums twice), so the hub's PART is the one-row launch's byte for byte. On the chips the
compute falls to 3.1 us a row as expected, and the row to 17.6 us: the 120 writes of 64 bytes after PFREE bind it (above).

*Why the rows cannot share a multiply over each kept block's K and V.* A row's product and sums run over its own groups of 8
kept blocks, a tile a group, and the order of a sum follows the group: which blocks share a tile, and where, comes from that
row's list. The rows keep different blocks (they overlap 40 to 51% at 8K), so a block sits at different places in different
rows' groups, and one multiply for two rows would add a row's values in an order its one-row launch does not. What the rows
can share is the bytes: read each kept block from the DRAM once and forward it to every core that has it in a row's list.
The one-row launch places a row's k-th kept block on core k mod 40, so a block kept by two rows is usually on two cores, and
the forwarding needs each row's map. This is the union gather; once `CUT_STAGE` brings a row to the gathers' 9 us, it is the
next cut.

*The selection (`CUT_ATOMIC`, `CUT_KEYS`, `CUT_KEYED`, `CUT_CANDS`).* The counts are integers, the same whichever way they are read or summed. With
128 a streamer adds each nonzero pair of a row's counts (two 16-bit counts a word, as the aggregators sum them today) to its
row's aggregator's word of the round by a NoC atomic increment, instead of writing its 32 bytes to a slot the aggregator then
sums (320 loads, 3.7 us a round). The aggregator zeroes its words at its start and raises the hub once, which the hub waits
for before the first round's GO; the streamer's later semaphore increment goes on the same NoC, VC and command buffer, so the
aggregator sees it after the counts. With 64 the histograms and the emit read the keys a word (two keys) a load in the one-key
loops' order. On the chips (1:1:1:1:1:255) a round's cores' part is still 4.7 to 5.7 us, and the slowest core (64 keys a row,
320 at R = 5) takes about 12 ns a key: the load is one of about fourteen instructions a key, and five of the rest are qc_key.
512 stores each score's key once, when the score is stored, so the rounds and the emit test the key as it is. 1024 cuts the
keys a round tests: round 0 counts every key without the test (its prefix is empty), round 1 tests every key and lists the
matches (their keys, in the OUT CB's memory, idle from the scores to the attention), round 2 tests the list and keeps its
matches in place, round 3 tests those. A round's prefix is the round before's with a nibble (or 0 throughout for a row that
keeps every block), so the keys it counts are among the list. With 159 the selection is 66.6 us: four rounds of the cores'
part (5.9, 5.1, 5.6, 5.2), the sums (0.3), the exchange (0.7, 3.9, 1.4, 3.0) and the decisions (0.4 to 1.1), then the quotas
and emit 7.1, the merge 2.4, the exchange 2.3 and the multicast 3.2. The exchanges wait for the slowest chip (the four chips
end 243.6, 245.9, 247.6 and 252.8).

*The first row's fill.* The lists reach the cores at 149.4 us, and the first row's gather takes 12.3 us of DRAM: a row's 512
kept blocks are known only then. What follows the gather is the compute (13 us, 3.1 with 32) and the transfer, which 256 puts
in one write.

## 4. L1 and code size (mock builds, 2026-12-20)

The allocator's base is 111,616. The region tensor (801,792 bytes) is the lowest L1 tensor, at 770,944.

| Core | Buffers (bytes) | Room under the region (bytes) |
|---|---|---|
| Streamer | 549,632 (F ring of 240 BF8 tiles); 555,776 deep (OUT of 64 pages) | 109,696; 103,552 deep |
| Hub | 161,792; 499,712 split and deep (PART_B 327,680, O1 of 6 pages and Q of 4) | 497,536; 159,616 split and deep |
| Set B core | 305,536 (the streamers' CBs, deep, with F cut to 10 tiles: set B streams no weights) | 353,792 |
| Aggregator | none: its arrays (49,792 bytes) sit in the region tensor above the streamers' region | all |

Code, bytes a core (text + data, NCRISC / BRISC / TRISC0 / TRISC1 / TRISC2 = total). Set B runs the streamer kernel with
`qr_set` 1; with the split, each RISC's size is the larger of the two sets' binaries:

| Kernel | R = 1 | R = 2 | R = 5 | R = 5, union | R = 5, agg, xg and union | one-row block |
|---|---|---|---|---|---|---|
| Streamer | 3,148 / 3,988 / 6,820 / 8,584 / 5,244 = 27,784 | 29,616 | 3,304 / 4,340 / 7,012 / 9,608 / 5,572 = 29,836 | 29,816 | 30,352 | QsaStreamer: 27,440 |
| Hub | 3,160 / 15,172 / 13,768 / 10,908 / 6,776 = 49,784 | 52,012 | 3,620 / 17,488 / 13,944 / 10,976 / 6,852 = 52,880 | 53,396 | 52,748 | QsaHub: 47,252 |
| Aggregator | BRISC 1,600 (one binary for every R) | | | | | |
| Commit | BRISC 1,044 (P and n as arguments or device scalars, the raw keys from L1 or the RAW tensor) | | | | | |
| Stand-in route hub (probe) | BRISC 480 (the two handoff forms) | | | | | |

Every build is far inside the 70,656-byte kernel-config ring; the split and deep forms add at most about 700 bytes a kernel. With
`cuts` 0 every RISC's binary is the same as before the word. Cuts 32, 64 and 128 leave every other form's binaries as they
were: the md5 of each RISC's `objcopy -O binary`, 124 of 124 binaries at R = 1, 2 and 5 in the forms 1:0, 1:0:1:1:1, 2:1,
1:1:1:1:1:7, 1:0:1:1:1:3 and 1:1:1:1:1:31, are the same with and without them in the code.

With `CUT_ROWTILE` the streamer is 3,296 / 5,288 / 7,636 / 9,392 / 5,984 = 31,596 at R = 2 and 3,304 / 5,140 / 7,684 / 7,964 /
5,968 = 30,060 at R = 5 (with every cut and union; 31,700 at R = 5 split and deep): the math thread is smaller at R = 5, where
the rows mode's R-row multiply goes. Its two CBs add 8,704 bytes a streamer, inside the 103,552 bytes of room. With every cut
the hub is 52,320 at R = 5 (3,608 / 16,892 / 13,960 / 10,976 / 6,884; `CUT_PREP` adds about 180 bytes to the BRISC). With the three cuts at R = 5 (agg, xg and union) the hub is 3,608 /
16,728 / 13,940 / 10,976 / 6,892 = 52,144 (644 less than without: the BRISC's repack goes, the compute's stamps add 40), and
with cuts 2 and 4 alone (no union) 52,932.

With `CUT_HEADS` (cuts 63, union) the streamer is 3,368 / 5,600 / 8,016 / 8,076 / 5,960 = 31,020 at R = 5 (31,304 at R = 2):
the attention's math is smaller, its writer larger. Its three CBs add 25,600 bytes a streamer (3,072 + 4,096 + 18,432), 34,304
with the row tile's, inside the 103,552 bytes of room. `CUT_KEYS` adds about 200 bytes to the streamers' BRISC (4,536 at R = 5
against 4,340); with `CUT_ATOMIC` the aggregator is 1,680 bytes (BRISC; 1,600 without). With all eight cuts
at R = 5 the streamer is 3,368 / 5,764 / 8,016 / 8,076 / 5,960 = 31,184 and the hub 3,608 / 17,140 / 13,968 / 10,976 / 6,884 =
52,576. Cuts 256, 512 and 1024 change the streamers' BRISC alone: 6,388 bytes at R = 5 with all eleven cuts (5,808 with 64, 128,
512 and 1024; 6,192 with 255 and 256), and they add no CB and no L1 (the stage and the lists are the deep OUT CB's memory).
Without them every binary is unchanged (280 of 280 at R = 1, 2 and 5, in the forms 1:0 through 1:1:1:1:1:223). With
`CUT_PHASED` (cuts 4095, union, R = 5) the hub is 3,608 / 19,212 / 16,716 / 12,716 / 8,064 = 60,316 bytes: the two halves add
2,748, 1,740 and 1,180 bytes to the compute's threads, the first halves' loop and the drain 2,072 to the BRISC, inside the
70,656-byte ring. Its O1 of 3 R pages and Q of 2 R add 30,720 bytes to the hub's CBs at R = 5. Without 2048 every binary is
unchanged: 298 of 298 at R = 1, 2 and 5, in the forms 1:0 through 1:1:1:1:1:2047 and 2:1:1:1:0:2046. Cuts 4096 and 8192 leave
every other binary unchanged (4095's included). With 4096 (8191) the compute's threads are 17,324 / 13,192 / 8,464 bytes and
the BRISC 19,276; 8192 changes the BRISC alone (17,332 with 12287: its later drains find every row sent and compile away), and
16383 is 59,988 bytes.

**With union** (the rows program's layout): the hub's buffers are 489,472 bytes (PART 327,680 on top of 161,792), and the hub's
state in the hub range ends at 370,688 below the span and runs from 503,808 to 552,960 above it, of 565,376. The streamers'
buffers are unchanged; S takes 129,216 bytes of the span's 129,472, and an aggregator's arrays end at 553,344.

**R = 8 does not fit this layout.** The kept-block arrays alone would be 348 KB, more than PART, and the windows would add
169 KB. Beyond R_MAX = 5 the hub's region has to be rearranged first (next paragraph).

**For the fused launch with the route,** the streamers' F ring is 300 tiles (65 KB more), and the route's own buffers come on
top, which the 110 KB room does not hold. The region can shrink by about 235 KB: keep only each row's gate slabs (8 KB) out of
its window, and alias the rest of the windows (slots, pairs, scaler, rotation weights, cos|sin: 47 KB a row) in PART during the
fronts. PART is free then except the input and index-query exchanges.

## 5. Bit equality, piece by piece

Section 1's table holds most of the argument. The rest:
- **Projections and output projection:** `matmul_block` with rt_dim R and kt_dim the row stride runs each row's K loop in the
  one-row order. R3 measured this bit-equal on the chips for the route's units, and the probe checks it again here: the raw keys
  (via the commit), the K|V rows and the outputs.
- **Scoring with the last row's tile rows:** a row's extra slots (blocks not complete at its position, and whole extra tile
  rows) score -100, exactly like the one-row launch's padding. When a row does not keep every block, its complete count is
  above K (K = 512 is a multiple of 32), so its K-th key is a real score, at least 0, above -100. The extra slots therefore
  change neither the bins the rounds descend into, nor the need, nor the count of keys equal to the key. The emit never keeps a
  block that is not complete. `test_qsa_rows_padding_keeps_each_rows_lists` checks this with the selection's host rule on
  P = 2,040 .. 8,191 and R = 2, 3, 5.
- **Blocks completed inside the launch:** all R rows' K|V rows and block keys are written before GO 2, so a row that sees a block
  completed by an earlier row of the launch reads the same data as its one-row launch.
- **Block means:** row r's mean reads the scratch ring after rows 0 .. r, which is the ring the sequential decode has at that
  point.
- **The one-row compute, run R times:** every row's `front()` and attention start with their CBs at the bases (section 2), so
  they read and pack exactly the pages the one-row launch does, at the same offsets.
- **The split:** core j of set B builds row r's block list from the same lists and parameters as core j of the streamers, with
  the same rule, gathers the same cache rows into the same groups, and runs the same compute code on the same queries and mask,
  so its partial sums are core j's. The hub sums PART_B with the code that sums PART (the same order over the 40 slots). Partial
  sums are never combined across cores before the hub, which would change the order of the sums. Set B's compute starts from the
  same hardware start-up and runs the inits the streamers' projections and scoring leave behind before its attention.
- **The deep form:** row r's scratch ring is built as the scratch ring stands at row r (the launch's ring, then rows 0 .. r in
  order); a row's pages in O1 and Q start where a whole row fits, as at one row; the partial-sum pages go out in the same order
  to the same places. A CB's depth and a batch of sends change when a page moves, not its bits.
- **The aggregators:** an aggregator adds its row's 40 cores' packed words with the hub's code; integer sums do not depend on
  their order, so its 16 counts are the hub's. It merges its row's 40 lists in core order and stops at 543 entries, as the hub
  does, so the list piece it writes is the hub's byte for byte (the bytes past the count are never read). The decisions, the
  exchanges and everything after them are the hub's code on the same values.
- **Heads in one tile (`CUT_HEADS`):** a score is the sum over the same 8 K tiles in the same order (then the mask), into the
  same Dest row; an in0 tile of 8 rows takes the partial-face path that a 1x32 one takes, so each row's sums are the one-row
  launch's (ROWTILE.md 2; chip-proven for 8x32 in0 tiles by `CUT_ROWTILE`). The exponential is a lane's own; E8 holds fp32 like
  E, packed with E's hardware configuration; the product and the sums accumulate over the groups in the one-row order. Rows 6
  and 7 of each tile (zero queries) are never sent.
- **Keys two a load (`CUT_KEYS`), counts by atomic increments (`CUT_ATOMIC`):** the same integers. The two-key loops visit the
  keys in the one-key loops' order (the lower address first), so the emit's list, its count and its use of the quota are the
  same; the counts' words are the bytes the half-word stores give. An atomic sum does not depend on the order the cores'
  increments land, and the aggregator zeroes its words before the hub starts the first round.
- **The fronts in two halves (`CUT_PHASED`):** each vector goes through front()'s operations with front()'s arguments. Its
  square is a mul_tiles into a Dest tile of its own, its reduction and its rsqrt work on that tile alone, its eps is front()'s
  for its count of values (128 for the index query and the block mean, 256 for K and the heads), and its rotation is front()'s
  call with its own scale. None of these reads another vector's tile, so which vectors share an acquire or a CB run does not
  change a value. A test checks that the halves' mean, rotation and copy calls and their loads are front()'s, one for one.
  Which drain sends a row changes no value either: the BRISC sends the pages the compute pushed, a row's in order, from
  whichever drain point takes them (`test_qsa_rows_phased_schedule`, section 3).
- **Packed histogram sums:** a core's two 16-bit counts add as one word. A count is at most 32 x 16 = 512 a core, so 40 cores'
  stay below 65,536 and the low half never carries into the high one: the halves are the separate sums.

## 6. Answer to MTP5.md's open question (the compressed-row history)

MTP5 section 3.3 asks whether QSA's compressed-row (raw-key) history needs a commit beyond the position rewrite. **It does, on
the persistent path, for the raw index keys of the open block.** The other QSA state needs none.
- **K|V rows and block keys need no commit.** Both are written by position. A rejected row's K|V row (position >= P + a + 1)
  and a rejected row's block key (block >= (P + a + 1) >> 2) are masked by every later row's own count, until the next pass
  rewrites them before any row reads them. This is MTP5's argument, and it holds.
- **The raw-key ring needs a commit.** The persistent launch keeps the open block's raw index keys in a 4-slot ring a layer,
  slot p mod 4. The block mean at p ≡ 3 (mod 4) reads all four slots. A rejected row in the block *after* the open one
  overwrites a slot the open block still needs. For example, at P = 4B + 1 with R = 5 and one row accepted (a = 0), rows 4B + 4
  and 4B + 5 overwrite slots 0 and 1, which hold 4B and 4B + 1. The next pass starts at 4B + 2, and its row at 4B + 3 completes
  block B and would average the wrong keys. The same overwrite would happen inside a single launch of 5 rows. That is why the
  rows launch averages from a scratch ring, writes RAW, and commits only the accepted rows (section 2).
- **Production agrees.** `ttnn/qsa.py` (the MTP v2 verify comment, around lines 6563-6580) names the raw history "the only state
  with a commit": the next pass selects rows a + 1 .. a + 3 of [history | last raw rows] with the GDN selectors' history_select,
  the same rule as the FIR (conv) history. Production writes compressed blocks P // 4 and P // 4 + 1 every pass and relies on the
  per-row mask for them.

The commit costs one tiny DM-only launch a layer (or a few writes at the start of the next pass's launch); the probe checks it
for every n from 1 to R.

## 7. The chip probe

`b1/probes/qsa_rows_probe.py` takes a context of 2,048 and 8,192 tokens. The starting state is synthetic, drawn at the captured
8K context's scales (V rms 0.47, K 1.30, block keys 0.97, raw keys 0.91, layer input 0.31). With `--capture`, the 8K cases start
from the captured cache and block keys instead, and captured positions take their captured inputs and raw keys. The weights are
the checkpoint's. For each case (context, P = context - 4 + residue, R):
1. **Reference:** R one-row launches in sequence (QsaStreamer and QsaHub with the position on the device) from the starting
   state.
2. **The launch at R rows** from the same state. Compared bit for bit with the reference: each row's output and kept blocks, the
   whole cache, the whole block-key tensor, and the layer's ring (which must be untouched).
3. **Commit:** for n = 1 .. R, the commit from the starting ring, against the ring that reference launch n - 1 left.
4. **With `--timing N`:** N of the R one-row launches first, then N launches of each form: host time and the hubs' start-to-end
   stamps (the median, and every launch's), and the last launch's hub stamps by name (`rows_stamps_us`).
5. **With `--breakdown`:** the last launch's phases on chip 0 (all four chips in the JSON), in us from the hub's start: the hub's
   stamps, and for each core phase the slowest core (with its index) and the fastest; each row's gather, tilize, exponentials,
   product, PFREE wait and last page sent, from the set that ran the row; with `agg`, the aggregators' sends; and the segments
   (input, projections, each row's front, index queries and scores, selection, the attention's first row and each further row,
   the hub's sums and gate a row, the output projection and the output). The selection is split further: each round into the
   cores' part, the sums, the exchange and the decisions, and the lists into the quotas and emit, the merge, the exchange and the
   multicast.

`--forms split:deep[:agg[:xg[:union[:cuts]]]],...` (default `1:0`) runs every form against the same references, with every
comparison; the commits run once for each layout (the first form's, and the union layout's with device scalars and the RAW
tensor). For example `--forms 1:0,1:0:1,1:0:1:1,1:0:1:1:1,1:0:1:1:1:31,1:0:1:1:1:255` gives the launch as it is, with the
aggregators, with the gated values a row at a time as well, in the rows program's layout, with the five cuts on the chips so
far, and with all eight. A union form also checks the
handoff (section 2): each stand-in route hub does the route hub's part of the handoff's form (with cut 1, nothing: the row
lands in place; without, its copy of each tile's second half into place) and records when it woke and when its row was in
place; the probe checks the stand-in's row against the reference's, its semaphore's count, and the zeroed words. A union form
with cut 1 writes no output tensor (the rows' outputs are then the stand-ins'), unless `--union-out`. With cut 4 the breakdown
adds each row's front() on the hub's compute and a line for the hub's preparation (its reads in, its tables and scaler tiles
written, the ring copied, against the projections' end). Each form's result (and its breakdown) is printed as soon as the form
is done, and the JSON (`--out`) is rewritten after each form, the breakdowns included.

**When a launch at R rows hangs**, the probe reads, over the cluster and before it exits 3 (90 s at most): each chip's hub stamps
(cycles from its start, by name: the last one names the phase it stopped after) and the index of the exchange its NCRISC was
given (0 once the NCRISC is done); with cut 4 each row's front on the hub's compute and the preparation's stamps, and with 2048
the second halves' start and end, the last row the BRISC sent and how many were out before its last drain; with 4096 the last
point each of the compute's threads passed (the unpacker's, the math thread's and the packer's: the half, the row and the step);
and for set A, set B and the aggregators their GO, PFREE, PFREE_B and S_PB words, each row's flag, and how many cores passed
each of their stamps.  Then it reads each chip's hub core with its RISCs left running (probes/risc_state.py, from the host
alone, so the build is the one that hung): each RISC's program counter, eight samples on the debug bus, placed in the hub
kernel's code (the L1 bytes around it found in one of the kernel's built ELFs, then addr2line); every hub CB's pages received
and acknowledged in the launch; each compute thread's Tensix front end on the debug bus (the instruction at the head of its
queue, decoded for SEMWAIT and STALLWAIT, and the stall, semaphore and mailbox signals set); and half a second later which
program counters and CB counts moved.  The raw values and each RISC's local memory go to `--out` (hang-hub-<time>.npz).

When a row differs, the probe reports where:
- its front window against the one-row launch's, piece by piece (the projections before the norms and rotations, the swapped
  pairs, the scaler tile, the rotation weights, cos | sin);
- the cache row by part (V, the key's rotated 64 values, the rest of the key), by chip and by 32-value tile, with its largest
  difference, its zeros, and whether it equals another row's reference or the starting state;
- the output by chip, likewise;
- the readers' groups for each row.

When a row's kept blocks differ, the probe says where the lists first differ (the counts, the first index, and the blocks
kept by one and not the other), and prints, for that row, each round's histogram sums and decisions against the base form's.
For every case it prints the union of the R rows' kept blocks and their overlaps, which sizes a gather that reads the union
once (section 3).

`--rects 4,3` (default 4) sets the hub's multicast rectangles (`QsaStep.three_rects`). With 3, the R one-row launches run again
with three rectangles from the starting state and are compared bit for bit with the reference, which always has four: each row's
output, kept blocks, ring and front window, then the cache and the block keys. Every form then runs with each setting against
the same reference. With `--timing`, the R one-row launches and each form's launches run the settings in turns every round, and
each three-rectangle line gives the paired difference (the median of the rounds' differences). On the mock it builds every
launch with each setting (a further setting's builds under `_rects3`).

`--dump-rows r` saves row r's window, cache row and output for each form (npz in `--out`) and compares its projections with the one-row
launch's and the host's (float32 on the weights as the device holds them), whether or not the row differs.

Exit codes: 0 means everything equal, 4 a difference, 3 a launch that did not return. The 2,048 context puts the rows across the
point where every block stops being kept (P + r = 2,051 has 513 complete blocks), so one launch mixes kept rows with rows that
run the rounds. The four residues put the completing row in every slot of the launch.

## 8. Open risks

- **Hangs.** The PFREE handshake, the exchange counts with R pieces, and the hub's row loop are new synchronization; the split
  adds PFREE_B, S_PB, set B's DONE counter and the rows alternating between PART and PART_B; the deep form pushes every token
  before the first front; the aggregators add a semaphore on R cores and on the hub. A hang shows as exit 3 with the probe's
  read of the cores' state (section 7). The split and the aggregators have not run on the chips yet; the commands in section 7
  start with R = 2.
- **The aggregators' cores.** They take R_MAX more of the idle cores (45 with the split). In the fused launch with the route, or
  in a persistent program that keeps other work there, they need those cores free during the selection.
- **Set B's compute state.** Set B's compute runs no projections or scoring, so before its attention it runs the inits those
  leave behind on the streamers (`reconfig_data_format` and `matmul_block_init` for both, then `relu_tile_init`). Any further
  state the streamers' earlier phases leave and the attention depends on would make set B's rows differ; the probe's split forms
  compare every odd row bit for bit, so this shows as a difference in odd rows only.
- **Set B's cores.** Set B takes 40 of the cores this launch leaves idle. In the fused launch with the route, or in a persistent
  program that keeps other work on those cores, the split needs 40 cores free during the attention.
- **The one-row launch's bytes.** A one-row launch on the same cores writes over parts of the rows layout (section 2). The launch
  rewrites the constants it knows of; `RowsAttention.reset` still comes first after a one-row launch on the same cores.
- **Stamps across cores.** The breakdown compares each core's wall clock with the hub's. The cores' clocks start together; a
  skew between them shifts the core phases against the hub's by that skew, so the hub's own stamps are the ones to trust for a
  segment, the cores' for where a row's time goes inside it.
- **NoC alignment.** A NoC write keeps the low four address bits of its source. The hub reads row r of the input tile at 32 r,
  landing at the same offset within 64 bytes; the words the hub sets with its scratch word are 16-byte aligned (section 2);
  the aggregators' sources and destinations are 64-byte aligned. Tests check the layouts; any new word set over the NoC needs
  the same care.
- **The fused launch.** L1 room for the route's buffers needs the region change in section 4. PART_B (320 KB in the hub's CB area)
  and the deep form's 6 KB on the streamers come out of the same room.
- **The union layout.** PART's address reaches the streamers and aggregators by a word in S (S_PA) before GO 1; a core that read
  it late would write its histograms to the old PART. The hub's write barrier before GO 1 orders it. The handoff writes 32-byte
  pieces to the route hub's two addresses, which the builder holds to 16-byte alignment, as it does the zeroed words. The
  stand-in route hubs in the probe are idle cores, not the route hubs' kernel, so S5.2's probe in the rows program is where the
  handoff meets the real consumer.
- **The aggregators' semaphore id.** It is an argument now; in the rows program it must be a GDN id that no core of a QSA launch
  counts on, and the head cores that run the aggregators must start each QSA launch with it at zero.
- **The cuts.** `CUT_OUT` sends the zeros without flushes between them: they reach the cores before the first handoff only
  through that handoff's write barrier, which waits for every write the hub issued, the multicasts included. Its one-write
  handoff needs the route hub to take the row at ATTN as it is (no copy): a change on the route hub's side in the rows program.
  `CUT_IN`'s local writes move 32-byte pieces whose sources and destinations are 16-byte aligned (32 r and 64 t + 32 f from
  64-byte aligned bases). Cuts 1, 2, 4, 8 and 16 are bit-equal on the chips (96 of 96 cases, synthetic and captured, all five
  together, and each alone at R = 2 and 5), and so are 32, 64 and 128 (72 of 72 and 72 of 72); 256, 512 and 1024 have not run.
- **The row tile (`CUT_ROWTILE`).** It is bit-equal on the chips here as in the route's projections (ROWTILE.md). What it rests
  on: the gather's Z steps of 1 (STR_IN) and 2 (STR_G), source B's switch to 8x32 tiles and back between phases, and the
  packer's 8x32 fp32 page. If the switch back left any state behind, the rows' later 1x32 multiplies (the scores, the attention) would
  differ, which the bit checks see as every row differing after the projections. The gather leaves UNP1's Y stride at 32 (S1
  sets it the same way); the later phases' 1x32 unpacks do not step in Y. At R = 5 the unpacker is the gather's limit (about
  59 ns a weight tile against 43 at R = 2), so the projections' units run near the weights' arrival rather than well under it.
- **Heads in one tile (`CUT_HEADS`).** Bit-equal on the chips: the plain unpack of an 8x32 fp32 in0 tile (E8), and the
  exponential's row vector mode at four iterations, rows 0 to 7 (an iteration covers two Dest rows of faces 0 and 1; the
  one-row launch's two cover its row 0). Alone it is slower: its 120 writes of 64 bytes a row queue at the hub (section 3).
- **The stage (`CUT_STAGE`).** A row's pieces reach the stage by local NoC writes, and a write barrier lands them before the
  row's one write reads the stage; the barrier also waits for the row before's write, which the hub has by then. The stage is
  the OUT CB's memory (the deep form's 64 pages, 8,192 bytes), which the attention does not use with `CUT_HEADS`; the output
  projection packs into it only after GO_OUT, which follows the hub's taking the last row. A row with no blocks on a core
  still sends its zeros a page at a time.
- **The candidate lists (`CUT_CANDS`).** They live in the OUT CB's memory too, 1,040 bytes a row, between the scores (whose
  last page the BRISC has popped) and the attention (whose first page follows GO_ATTN, after every core's emit). A list is the
  row's matches of round 1, at most a row's keys (512), compacted in place in round 2; round 3 reads it as round 2 left it.
- **The heads' CBs in the rows program.** With `CUT_HEADS` the launch allocates CBs 17, 18 and 19 on the streamers (and on set
  B's cores with the split), 25,600 bytes a core, adds the define `QR_HEADS`, and adds the named args `qr_hu_cb` (NCRISC and
  TRISC), `qr_e8_cb` (TRISC) and `qr_ao8_cb` (BRISC and TRISC). The rows program's capture of the QSA block has to carry the
  three CBs, the define and the four named args, and keep the ids clear of its own.
- **The atomic counts (`CUT_ATOMIC`).** The aggregators' words are zeroed at the aggregator's start and announced by one more
  raise of the hub's aggregator semaphore a row, which the hub counts; the rows program's accounting of that semaphore has to
  include it. A streamer's atomic increments and its later semaphore increment to the same aggregator go on the same NoC, VC
  and command buffer, and land in order, the same ordering the data writes before them rely on today. The streamers' word
  (`qr_scuts`, define `QR_SCUTS`) and the aggregators' define (`QR_AGG_ATOMIC`) are new compile-time inputs for the capture.
- **The row-tile CBs in the rows program.** With `CUT_ROWTILE` the launch allocates CBs 15 and 16 on the streamers, the ids
  and formats the rows program's route allocates for its own row tile on the same cores (UNION_IDS). The rows program has to
  allocate them once, for both blocks, rather than twice.
- **The preparation (`CUT_PREP`).** Its scaler-tile copies are local NoC writes issued while the BRISC converts the next row's
  tables; the barrier after the scratch ring's copy lands them before the hub counts the projections done, and the compute reads
  a row's scaler tile only in its front, after that count. The word-at-a-time conversion is the same bf16-to-fp32 shift (a test
  checks it against the two-byte loop).
- **Three rectangles (`QsaStep.three_rects`).** The merged rectangle spans NoC columns 8 and 9, which hold no Tensix core: a
  multicast over them reaches the Tensix cores alone and counts their acknowledgements, as the route hub's one rectangle does on
  the chips (the route lane's b1/REDUCE.md 22 and 23). `merged_rects` refuses a rectangle whose count is not its Tensix columns
  times its rows, and a test checks that the three cover the four's cores and leave both hubs out.
- **The fronts in two halves (`CUT_PHASED`).** The cache rows reach DRAM before GO_ATTN rather than before GO_SCORE; nothing
  reads them in between (the scores read the block keys, which the first halves write before GO_SCORE). The streamers read their
  queries only after GO_ATTN. Without `pushes_in` its launches stop at random (section 3); it stays out of any preset until
  the 2K and 8K cases pass on the chips at R = 2, 3 and 5 with the fix. The hub's code is 60,316 bytes with every cut but 4096
  and 8192, 10,340 under the 70,656-byte ring; a further hub cut has to fit there. The rows program has to give the hub's O1 3 R
  pages and its Q 2 R with this cut.
