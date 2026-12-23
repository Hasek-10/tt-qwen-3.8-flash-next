// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA rows (stage S4, NOTES 30): one QSA layer's attention for R consecutive tokens at positions P .. P + R - 1 in one launch,
// R = 1 .. R_MAX, every row bit for bit the one-row launch (QsaStreamer and QsaHub) that a sequential decode would run for that
// token.  This header holds the rows layout (the streamers' region, the hub's and an aggregator's), the streamers' block
// (QsaRowsStreamer), a row's aggregator (QsaRowsAgg) and the commit of the raw index keys (QsaRowsCommit); qsa_rows_hub.hpp
// holds the hub's block.  P is read on the device (the
// position scalar); row r's position, block selection, index scoring and causal mask are its own (it sees positions <= P + r).
//
// What the rows share, and what each row keeps (QSA_ROWS.md):
//   * shared: the projections' and the output projection's weights (each weight tile is read once and multiplied into R rows,
//     matmul_block with rt_dim R; with CUT_ROWTILE once into one 8x32 tile that holds the R rows, which the unpacker gathers
//     (row_tile.hpp)), the key tile rows the index scoring reads (read once, for the last row's count of complete
//     blocks; a row masks the blocks that are not complete at its own position, as the one-row launch does), and every fabric
//     exchange and multicast (one exchange carries the R rows' pieces);
//   * per row: the hub's norms and rotations, the histograms and the rounds' decisions, the emit and the lists, the gather and
//     the attention product (the blocks a core takes, and so the order of every sum, are the one-row launch's), the hub's sums
//     and gate, and the output projection's sum.
//
// The raw index keys: the one-row launch writes the token's raw key into the layer's ring tile (slot p mod 4), which a later
// token's block mean reads.  A row of this launch writes its raw key to its own RAW slot instead; the hub copies the ring into a
// scratch ring (SCR) at the start and row r's raw key into SCR's slot before row r's norms, so row r's block mean sees what the
// sequential decode would.  The layer's ring itself is untouched: QsaRowsCommit copies the accepted rows' raw keys into it once
// the verify step knows how many rows it accepts (a rejected row must not overwrite a slot the open block still needs).
#pragma once

#include "block_common.hpp"
#include "row_tile.hpp"

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "../../kernels/qc_common.h"
#endif

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "sfpu/ckernel_sfpu_converter.h"
#endif

namespace pd_blocks {

// The rows layout, every offset from the region's base (the same address on every core).  Python's copy is
// b1/fused_ops/qsa_rows/op.py (S and H); test_stage3.py checks the two agree.
namespace qsa_rows {
constexpr uint32_t R_MAX = 5;
constexpr uint32_t CORES = 40, RANKS = 4, ROUNDS = 4;
constexpr uint32_t LIST = 1088;     // a list: a u16 count, then u16 block numbers (at most 543)
constexpr uint32_t PARAM_ROW = 128;  // a row's parameters: word 0 the nibbles fixed so far (at the emit, the key), word 1 the tail
                                     // block | its rows << 16, from +16 a u16 quota a core, from +PARAM_ROUNDS the decisions
constexpr uint32_t PARAM_ROUNDS = 96;  // a word a round, which the streamers never read: the row's prefix | its need << 16 after
                                       // the round (zero for a row that keeps every block), for the probe
constexpr uint32_t STR_IN = 80;      // a row's activation tiles for the projections: the layer input (2,560 values)
constexpr uint32_t STR_G = 194;      // for the output projection: the four chips' gated values (192 tiles), then two zero tiles
constexpr uint32_t ACT_ROW = STR_G * 64;
constexpr uint32_t OUTP_ROW = 4 * 4096;  // a row's four partial slabs of the output projection

// ---- the streamers' region.  Its first kilobyte holds the words a launch's other cores wait on, which the hub resets at the
//      launch's end, and the cores' stamps: in the rows program (ROWS_PROGRAM.md 2.4) the route's activation rows share the
//      bytes above it in time, and never cover these.
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_POS = 16;        // P, from the hub before GO_PROJ
constexpr uint32_t S_PFREE = 32;      // the rows of set A whose partial sums the hub has taken: set A's k-th row goes to the hub once
                                      // it is at least k (one set: row r once it is at least r)
constexpr uint32_t S_PFREE_B = 48;    // with the attention split over two sets of cores: set B's, likewise
constexpr uint32_t S_PB = 64;         // with the split: the address of the hub's second partial-sum area (PART_B), set B's rows
constexpr uint32_t S_PA = 80;         // with union: the address of the hub's partial-sum area (PART, a buffer of the hub core)
constexpr uint32_t S_HIST = 96;       // this round's counts, 32 bytes a row
constexpr uint32_t S_FLAG = 256;      // a word a row, set by the reader for the attention: 0x80000000 | groups | partial << 8
constexpr uint32_t S_ZERO = 320;      // 64 bytes that stay zero
constexpr uint32_t S_TRACE = 384;     // the core's wall-clock stamps (the low words), 64 words: NCRISC's, BRISC's, TRISC's (TN_, TB_, TT_)
constexpr uint32_t S_PARAM = 640;     // PARAM_ROW a row
constexpr uint32_t S_QI = 1280;       // a row's four index heads' queries (16 one-row tiles), 1,024 bytes a row
constexpr uint32_t S_QI_ROW = 1024;
constexpr uint32_t S_Q = 6400;        // a row's six heads' queries (48 one-row tiles), then the unit row, 3,200 bytes a row
constexpr uint32_t S_Q_ROW = 3200;
constexpr uint32_t S_ONES = 22528;    // a tile of ones
constexpr uint32_t S_MASK = 24576;    // a row's mask tile of a partial group
constexpr uint32_t S_MASK_ROW = 2048;
constexpr uint32_t S_SCORES = 34816;  // a row's bf16 scores, 32 a tile row (at most 16 rows)
constexpr uint32_t S_SCORES_ROW = 1024;
constexpr uint32_t S_LISTS = 39936;   // the lists of kept blocks: [rank][row], LIST bytes each (the hub's XI, as it is)
constexpr uint32_t S_IDS = 61696;     // the blocks this core keeps, LIST bytes a row
constexpr uint32_t S_ACT = 67136;     // the units' activations: a row's tiles, STR_IN (the input) or STR_G (the gated values) apart
constexpr uint32_t S_REGION = 129216;

// ---- the stamps.  The hub's (its BRISC, at QH_STAMP, a word each, zeroed at the launch's start): the phases in order, the
//      per-row ones at their first slot + r, the per-round ones at their first slot + round.  A round: HIST (the cores'
//      histograms in), SUMS (this chip's sums ready), XH (the exchange done), ROUND (every row decided).  The lists: EMIT (the
//      cores' lists in), MERGE (this chip's lists merged), XI (exchanged), LISTS (multicast, GO_ATTN raised).  A streamer's
//      (S_TRACE, zeroed by its NCRISC at the start): its NCRISC's from TN_, its BRISC's from TB_, its TRISC's (the packer's)
//      from TT_.  A zero word is a phase the core did not run.  The output: ZEROS (the words to zero sent), ROW0 (row 0's sum
//      in hand), OUT (every row written and handed).  The hub's compute stamps each row's front into H_CTRACE: the start at
//      word 2 r (its unpacker, once the row's token is in), the end at 2 r + 1 (its packer, the row's last page packed).
constexpr uint32_t T_START = 0, T_IN = 1, T_XIN = 2, T_PREP = 3, T_PROJ = 4, T_FRONT = 5, T_XQ = 10, T_SCORES = 11, T_HIST = 12;
constexpr uint32_t T_ROUND = 16, T_EMIT = 20, T_LISTS = 21, T_PART = 22, T_GATE = 27, T_XG = 32, T_OUTP = 33, T_OUT = 34, T_MERGE = 35;
constexpr uint32_t T_XI = 36, T_ZEROS = 37, T_ROW0 = 38, T_END = 39, T_SUMS = 40, T_XH = 44;
constexpr uint32_t T_WORDS = 48;
constexpr uint32_t TN_PROJ = 0, TN_KEYS = 1, TN_STRIP = 2, TN_ATTN = 3, TN_GATHER = 4;
constexpr uint32_t TB_PROJ = 12, TB_SCORES = 13, TB_HIST = 14, TB_EMIT = 18, TB_ATTN = 19, TB_PFREE = 20, TB_SENT = 25, TB_OUTS = 30;
constexpr uint32_t TT_PROJ = 32, TT_SCORES = 33, TT_ATTN = 34, TT_TILIZE = 35, TT_EXP = 40, TT_PRODUCT = 45, TT_OUTS = 50;
constexpr uint32_t TRACE_WORDS = 64;

// ---- the hub's region (on the hub core, from the same base)
constexpr uint32_t H_PARAM = 512;     // PARAM_ROW a row, multicast to S_PARAM as it is
constexpr uint32_t H_XG = 2048;       // the gated exchange: [row][rank] 3,072 bytes, ACT_ROW a row (its last 128 bytes stay zero)
constexpr uint32_t H_PART = 69632;    // 8,192 bytes a core: a row's partial sums (QH_PART; one row at a time)
// in PART before the attention: the exchanges and the selection's arrays
constexpr uint32_t H_XIN = 69632;     // the layer input exchange: [row][rank] 1,280 bytes, STR_IN * 64 a row
constexpr uint32_t H_XQ = 95232;      // the index query exchange: [row][rank] 256 bytes
constexpr uint32_t H_XH = 100352;     // the histogram exchange: [round][rank][row] 16 words
constexpr uint32_t H_HIST = 105472;   // the cores' histograms: [round][core][row] 16 u16
constexpr uint32_t H_SCR_ROWS = 105472;  // deep: row r's scratch ring, 4,096 bytes a row (HIST's bytes: the rounds come after every front)
constexpr uint32_t H_IDS = 131072;    // the cores' kept blocks: [row][core] LIST bytes
constexpr uint32_t H_XI = 348672;     // the list exchange: [rank][row] LIST bytes
constexpr uint32_t H_PRE_END = 370432;
// in PART after the attention
constexpr uint32_t H_OUTP = 69632;    // the output projection's partial slabs, OUTP_ROW a row
constexpr uint32_t H_OUT = 151552;    // the attention output, 4,096 bytes a row (640 fp32 values)
// above PART: row r's front window (the one-row launch's slots, swapped pairs, gate slabs, scaler, rotation weights and
// cos | sin rows, as qc_common.h lays them out from QS_SLOT) at H_WIN0 + r * WIN; the hub's compute runs row r's norms and
// rotations on the region base + H_WIN0 - QS_SLOT + r * WIN
constexpr uint32_t H_WIN0 = 405504;
constexpr uint32_t WIN = 56320;       // QS_TMP - QS_SLOT
constexpr uint32_t ONE_SLOT = 444416;  // QS_SLOT (qc_common.h, FRONT and STEP), for the compute RISCs
constexpr uint32_t H_TMP = 687104;    // landing, 3,072 bytes a row: four table rows of 128 bytes, then the input's 40 half rows
constexpr uint32_t H_SCR = 702464;    // the launch's ring tile: the layer's ring, then this launch's raw keys row by row
constexpr uint32_t H_RING = 706560;   // a tile a QSA layer (12): the committed raw index keys of the open block
constexpr uint32_t H_RAW = 755712;    // [layer][row] 768 bytes: a row's raw index key (512), then its first two rows swapped (256)
constexpr uint32_t RAW_ROW = 768;
constexpr uint32_t N_LAYERS = 12;
constexpr uint32_t H_REGION = 801792;
constexpr uint32_t H_COMMIT = 1152;  // the commit's P (and at + 64 its n) read from the device scalars, below the gated exchange
// the cuts (a compile-time word, qr_cuts, on the hub; 0 builds the launch as before): CUT_OUT the output's zeros back to back and
// each row handed in one write, CUT_IN the input read a tile face at a time and placed by local NoC writes, CUT_FTRACE the
// compute's front stamps (and the BRISC's two in its preparation), CUT_PREP the preparation's scaler tiles copied from row 0's
// and its tables converted a word (two values) a load.  CUT_ROWTILE is the streamers' (op.py takes it off the hub's word): at
// R > 1 the projections and the output projection multiply each weight tile once into one 8x32 tile that holds the R rows
// (the define QR_ROW_TILE on the streamer kernel; QsaRowsStreamer's act8_cb and out8_cb)
constexpr uint32_t CUT_OUT = 1;
constexpr uint32_t CUT_IN = 2;
constexpr uint32_t CUT_FTRACE = 4;
constexpr uint32_t CUT_ROWTILE = 8;
constexpr uint32_t CUT_PREP = 16;
// CUT_HEADS (the streamers', op.py takes it off the hub's word; the define QR_HEADS): a row's attention with its six heads as the
// rows of one 8x32 tile.  Each group's eight K tiles are multiplied once against the six heads' query tiles, which the unpacker
// gathers (RowTile::Gather<KT>: head h's tile k is 8 h + k), the exponentials run on that one tile, and the product and the row
// sums take the 8x32 exponentials as in0 (a plain 8x32 fp32 unpack): a group's 8 + 8 + 1 multiplies instead of 48 + 48 + 6.  An
// in0 tile of fewer than 16 rows takes the matmul's partial-face path whatever its rows, so each head's sums are the 1x32 tile's
// (row_tile.hpp).  Row h of a product page is the one-row launch's page 8 h + c; the writer sends it as face 0's and face 1's
// row h.  QsaRowsStreamer's hu_cb (the mask's unit rows, 512 bytes apart), e8_cb (a group's exponentials) and ao8_cb (a row's
// nine pages: eight chunks, then the sums)
constexpr uint32_t CUT_HEADS = 32;
// CUT_KEYS (the streamers'; the define QR_SCUTS with the named arg qr_scuts): the rounds' histograms and the emit read the keys
// a word (two keys) a load, and a row's counts go to S_HIST a word (two counts) a store.  CUT_ATOMIC (needs agg; the streamers',
// the aggregators' (define QR_AGG_ATOMIC) and the hub's word): a streamer adds a row's counts to its aggregator's word of the
// round with NoC atomic increments, two counts a word (each sum stays below 65,536: no carry into the high half), instead of
// writing them to a slot the aggregator then sums; the aggregator zeroes its words at its start and raises the hub once, which
// the hub waits for before the first round
constexpr uint32_t CUT_KEYS = 64;
constexpr uint32_t CUT_ATOMIC = 128;
// CUT_STAGE (the streamers' word; needs CUT_HEADS and the deep form's OUT CB of 64 pages): a row's nine 8x32 pages go into the
// one-row launch's slot layout in the OUT CB's memory (which the attention does not use with CUT_HEADS) by local NoC writes of 64
// bytes before the row waits for PFREE, and once PFREE comes the slot goes to the hub in one write of 7,680 bytes.  CUT_KEYED
// (the streamers' word; needs CUT_KEYS): the scores are stored as their keys (qc_key, once), which the rounds and the emit read
// as they are.  CUT_CANDS (the streamers' word; needs CUT_KEYS and the deep form): round 1 lists each row's keys that match its
// prefix in the OUT CB's memory, round 2 scans that list and keeps its matches in place, round 3 scans those; round 0 counts
// every key without the test (its prefix is empty).  A round's prefix extends the round before's, so its keys are among the list.
constexpr uint32_t CUT_STAGE = 256;
constexpr uint32_t CUT_KEYED = 512;
constexpr uint32_t CUT_CANDS = 1024;
// CUT_PHASED (the hub's word; needs the deep form): each row's front runs in two halves on the hub's compute.  The first half
// (the block mean when the row completes a block, the index query and the block key: what the scores need) runs a row at a
// time as the rows' tokens come; the second (the cache row and the six query rows: what only the attention needs) runs for
// every row after the first halves, while the index queries are exchanged and the selection runs.  The BRISC sends a row's
// cache row and queries as their pages come, between the selection's steps without waiting for them, and the rest before the
// lists go out with GO_ATTN.  Each vector goes through the operations front() gives it (its square, the reduction of that
// tile, the rsqrt of that tile and its rotation with its own scale), so the bytes are front()'s.  The hub's O1 holds 3 R pages
// (each row's index query and its block key or an empty page, then the R cache rows) and Q 2 R
constexpr uint32_t CUT_PHASED = 2048;
// CUT_TTRACE (the hub's word; needs CUT_PHASED and CUT_FTRACE): each of the hub's three compute threads writes the last point of
// the fronts it passed into a word of its own at H_TTRACE (the unpacker's, the math thread's, then the packer's; the BRISC zeroes
// them with the front stamps): the half (1 or 2) times 4096, plus the row times 256, plus the point (WP_*).  A thread that waits
// stays at the point before its wait, so after a hang the three words say where each thread stopped.
constexpr uint32_t CUT_TTRACE = 4096;
// CUT_SERIAL (the hub's word; needs CUT_PHASED): the BRISC waits for every row's second half before the index queries' exchange
// and sends them all then, so the second halves run on the hub after the first halves and before the selection, with nothing
// else on the hub but the BRISC's wait (the fronts' order and bytes are CUT_PHASED's; the later drains find nothing to send)
constexpr uint32_t CUT_SERIAL = 8192;
constexpr uint32_t STAGE_BYTES = 7680;  // a row's slot as the one-row launch writes it: 60 pages of 128 bytes
constexpr uint32_t CAND_ROW = 1040;     // a row's candidate list: its count word (16 bytes), then up to a row's keys
constexpr uint32_t A_HEADS = 6;   // the attention's heads
constexpr uint32_t A_CHUNKS = 8;  // a head's 32-value chunks (a row's 60 pages: 48 chunks, then 2 a head for its sums)
constexpr uint32_t HU_ROW = 512;  // the mask's unit rows in hu_cb: head h's at 512 h (the queries' stride, 8 tiles)
constexpr uint32_t H_CTRACE = 1280;  // CUT_FTRACE's stamps (C_WORDS words, zeroed by the BRISC): the compute's front a row, start
                                     // and end, at 2 r and 2 r + 1; the BRISC's preparation at C_PREP (its reads in) and + 1
                                     // (the tables converted and the scaler tiles written); with CUT_PHASED from C_SECOND: the
                                     // second halves' start (the unpacker's) and end (the packer's), the BRISC's last second
                                     // half sent, and how many it sent before the lists
constexpr uint32_t C_WORDS = 16;
constexpr uint32_t C_PREP = 2 * R_MAX;
constexpr uint32_t C_SECOND = C_PREP + 2;
constexpr uint32_t H_TTRACE = 1344;  // CUT_TTRACE's C_THREADS words, after the front stamps
constexpr uint32_t C_THREADS = 4;
// CUT_TTRACE's points: the last a thread passed in a half (each thread passes every point of its half, and waits only between them)
constexpr uint32_t WP_START = 1;    // the half begun (a first half: the row's token popped)
constexpr uint32_t WP_MEAN = 2;     // the block mean's two pages in M (a row that completes a block)
constexpr uint32_t WP_SQUARES = 3;  // the squares emitted to X2
constexpr uint32_t WP_SQ_IN = 4;    // X2's squares waited for
constexpr uint32_t WP_SUMS = 5;     // the sums pushed to SS and X2 popped
constexpr uint32_t WP_SUMS_IN = 6;  // SS's sums waited for
constexpr uint32_t WP_SCALES = 7;   // the scales emitted to RC
constexpr uint32_t WP_SC_IN = 8;    // RC's scales waited for
constexpr uint32_t WP_SCALAR = 16;  // plus i: scale i read (the unpacker's mailbox writes, the others' reads)
constexpr uint32_t WP_O1 = 24;      // the index query (a first half) or the cache row (a second) emitted to O1
constexpr uint32_t WP_KEY = 25;     // the block key emitted to O1 and M popped (a row that completes a block)
constexpr uint32_t WP_Q = 26;       // the six query rows emitted to Q
constexpr uint32_t WP_END = 27;     // the half's last pops
constexpr uint32_t WP_SKIP = 28;    // the unused pages of X2, SS and RC pushed and popped
constexpr uint32_t WP_EMPTY = 29;   // O1's empty page pushed (a first half without a block key)

// ---- the rows program's layout (union: ROWS_PROGRAM.md 2.4), offsets from the hub range's base.  The hub's region keeps its
//      header, gated exchange, the launch's raw keys, the R front windows, the landing area and the scratch ring below U_SPAN;
//      the broadcast span [U_SPAN, U_RING) is free on the hub, and carries S on the other cores during the attention (S's base,
//      U_SPAN in the rows program, is the builder's argument) and the route's activation rows at its top during the route; the
//      twelve rings sit at the one-row hub's own offset, so both programs share them.  PART is a buffer of the hub core alone
//      (PA_CB), whose address the hub multicasts to S_PA; the parts of PART keep their offsets from its start (H_* - H_PART).
//      The launch's raw keys (the projections write them at U_RAW) also go to a DRAM tensor of a RAW_PAGE page a layer, which
//      the commit reads.
constexpr uint32_t U_RAW = 64512;     // the launch's raw keys, RAW_ROW a row
constexpr uint32_t U_WIN0 = 69632;    // row r's front window at U_WIN0 + r * WIN
constexpr uint32_t U_TMP = 351232;    // landing, 3,072 bytes a row
constexpr uint32_t U_SCR = 366592;    // the launch's ring tile
constexpr uint32_t U_LOW_END = 370688;
constexpr uint32_t U_SPAN = 374336;   // the broadcast span's base
constexpr uint32_t U_RING = 503808;   // a tile a QSA layer (12), the one-row hub's QS_RING
constexpr uint32_t U_RANGE = 565376;  // the hub range (oneshot.HUB_BYTES)
constexpr uint32_t RAW_PAGE = 4096;   // the RAW tensor's page: a layer's R_MAX rows of RAW_ROW bytes
constexpr uint32_t PA_CB = 15;        // PART on the hub with union: 40 slots of 8,192 bytes (an index the hub's CBs leave free)

// ---- an aggregator's region (agg: R cores the launch otherwise leaves idle, one a row; above the streamers' region, which the
//      hub's multicasts reach on every core): the cores' counts of its row, a round at a time, and the cores' lists of its row
constexpr uint32_t A_HIST = 129216;    // [round][core] 32 bytes: a core's 16 u16 counts of the row (at S_REGION); CUT_ATOMIC: its first
                                       // [round] 32 bytes, the cores' counts summed as they come
constexpr uint32_t A_IDS = 134336;     // [core] LIST bytes: a core's kept blocks of the row
constexpr uint32_t A_SUM = 177856;     // the row's 16 counts summed over the cores, a word each (the exchange's piece)
constexpr uint32_t A_LIST = 177920;    // the row's list on this chip (the cores' lists in core order)
constexpr uint32_t A_END = 179008;
constexpr uint32_t AGG_SEM = 3;  // an aggregator counts its cores' sends on it, the hub the aggregators' on its own (the default id;
                                 // the kernels take it as an argument)

static_assert(H_XQ == H_XIN + R_MAX * RANKS * 1280 && H_XH == H_XQ + R_MAX * RANKS * 256, "layout");
static_assert(H_HIST == H_XH + ROUNDS * RANKS * R_MAX * 64 && H_IDS == H_HIST + ROUNDS * CORES * R_MAX * 32, "layout");
static_assert(H_XI == H_IDS + R_MAX * CORES * LIST && H_PRE_END == H_XI + RANKS * R_MAX * LIST, "layout");
static_assert(H_SCR_ROWS == H_HIST && H_SCR_ROWS + R_MAX * 4096 <= H_IDS, "deep: the rows' rings in HIST's bytes");
static_assert(H_PRE_END <= H_PART + CORES * 8192 && H_OUT + R_MAX * 4096 <= H_PART + CORES * 8192, "the aliases fit in PART");
static_assert(H_XG + R_MAX * ACT_ROW <= H_PART && H_PARAM + R_MAX * PARAM_ROW <= H_XG, "layout");
static_assert(H_WIN0 == H_PART + CORES * 8192 + 8192, "PART, then the one-row launch's GATE and RES, then the windows");
static_assert(H_TMP == H_WIN0 + R_MAX * WIN && H_SCR == H_TMP + R_MAX * 3072 && H_RING == H_SCR + 4096, "layout");
static_assert(H_RAW == H_RING + N_LAYERS * 4096 && H_REGION == H_RAW + N_LAYERS * R_MAX * RAW_ROW, "layout");
static_assert(H_PARAM + R_MAX * PARAM_ROW <= H_COMMIT && H_COMMIT % 64 == 0 && H_COMMIT + 68 <= H_XG, "the commit's scalars land 64-byte aligned");
static_assert(H_COMMIT + 68 <= H_CTRACE && H_CTRACE + 4 * C_WORDS <= H_XG && C_PREP + 2 <= C_WORDS, "the compute's front stamps");
static_assert(C_SECOND == C_PREP + 2 && C_SECOND + 4 <= C_WORDS, "CUT_PHASED's stamps");
static_assert(H_TTRACE == H_CTRACE + 4 * C_WORDS && H_TTRACE + 4 * C_THREADS <= H_XG, "CUT_TTRACE's words");
static_assert(H_XG + R_MAX * ACT_ROW <= U_RAW && U_RAW % 64 == 0 && U_RAW + R_MAX * RAW_ROW <= U_WIN0 && R_MAX * RAW_ROW <= RAW_PAGE, "union");
static_assert(U_TMP == U_WIN0 + R_MAX * WIN && U_SCR == U_TMP + R_MAX * 3072 && U_LOW_END == U_SCR + 4096 && U_LOW_END <= U_SPAN, "union");
static_assert(U_SPAN + S_REGION <= U_RING && U_RING + N_LAYERS * 4096 <= U_RANGE && U_SPAN + A_END <= U_RANGE, "union: the hub range");
static_assert(S_QI + R_MAX * S_QI_ROW <= S_Q && S_Q + R_MAX * S_Q_ROW <= S_ONES && S_MASK + R_MAX * S_MASK_ROW <= S_SCORES, "layout");
static_assert(S_SCORES + R_MAX * S_SCORES_ROW <= S_LISTS && S_LISTS + RANKS * R_MAX * LIST <= S_IDS, "layout");
static_assert(S_IDS + R_MAX * LIST <= S_ACT && S_ACT + R_MAX * ACT_ROW == S_REGION, "layout");
static_assert(S_HIST + R_MAX * 32 <= S_FLAG && S_FLAG + 4 * R_MAX <= S_ZERO && S_ZERO + 64 <= S_TRACE && S_PARAM + R_MAX * PARAM_ROW <= S_QI, "layout");
static_assert(S_TRACE + 4 * TRACE_WORDS <= S_PARAM && S_TRACE + 4 * TRACE_WORDS <= 1024, "the control words and the stamps in S's first kilobyte");
static_assert(16 + 2 * CORES <= PARAM_ROUNDS && PARAM_ROUNDS + 4 * ROUNDS <= PARAM_ROW, "a row's parameters");
static_assert(S_GO % 16 == 0 && S_POS % 16 == 0 && S_PFREE % 16 == 0 && S_PFREE_B % 16 == 0 && S_PB % 16 == 0 && S_PA % 16 == 0,
              "the hub's words (mc_go from QH_SCRATCH): 16-byte aligned, since a NoC write keeps the low four address bits");
static_assert(S_SCORES % 4 == 0 && S_SCORES_ROW % 4 == 0, "CUT_KEYS: a row's keys a word (two keys) a load");
static_assert(STAGE_BYTES == 60 * 128 && CAND_ROW == 16 + S_SCORES_ROW, "the slot's pages; a list's count and a row's keys");
static_assert(R_MAX * CAND_ROW <= 64 * 128 && STAGE_BYTES <= 64 * 128 && CAND_ROW % 16 == 0, "the deep OUT CB holds the lists and the stage");
static_assert(A_HIST == S_REGION && A_IDS == A_HIST + ROUNDS * CORES * 32 && A_SUM == A_IDS + CORES * LIST && A_LIST == A_SUM + 64, "layout");
static_assert(A_END == A_LIST + LIST && A_END <= H_REGION, "an aggregator's arrays in the region");
static_assert(T_FRONT + R_MAX <= T_XQ && T_HIST + ROUNDS <= T_ROUND && T_ROUND + ROUNDS <= T_EMIT && T_PART + R_MAX <= T_GATE, "stamps");
static_assert(T_GATE + R_MAX <= T_XG && T_OUT < T_MERGE && T_XI < T_END && T_END < T_SUMS, "stamps");
static_assert(T_SUMS + ROUNDS <= T_XH && T_XH + ROUNDS <= T_WORDS, "stamps");
static_assert(TN_GATHER + R_MAX <= TB_PROJ && TB_HIST + ROUNDS <= TB_EMIT && TB_PFREE + R_MAX <= TB_SENT && TB_SENT + R_MAX <= TB_OUTS, "trace");
static_assert(TB_OUTS < TT_PROJ && TT_TILIZE + R_MAX <= TT_EXP && TT_EXP + R_MAX <= TT_PRODUCT && TT_PRODUCT + R_MAX <= TT_OUTS, "trace");
static_assert(TT_OUTS < TRACE_WORDS, "trace");

// ---- the attention split over two sets of cores (SPLIT 2): set A (the streamers) takes the even rows, set B (40 cores the
//      launch otherwise leaves idle, core j of set B in core j's place) the odd ones.  A row's blocks, its gather, its product
//      and the order of every sum are the one-set launch's (core j of either set takes the blocks core j takes); set B's
//      partial sums go to the hub's second partial-sum area (PART_B, a buffer of the hub core alone) and raise the third
//      semaphore, so the hub can take row r + 1 from PART_B while set A writes row r + 2 into PART.  SPLIT 1: set A takes
//      every row.
constexpr uint32_t PB_CB = 14;        // PART_B on the hub: 40 slots of 8,192 bytes, as PART (an index the hub's CBs leave free)
constexpr uint32_t DONE_B_SEM = 2;    // set B's count of rows written, on the hub

// ---- the CBs a row leaves at their bases.  The one-row blocks' compute reads some CBs' pages by index from the read pointer
//      and packs runs of pages into others (the hub's front(): X2, SS, RC and O1, which its DM reads as one run; the
//      streamers' attention: T and E); neither the unpacker's index nor the packer's run wraps at a CB's end, and the one-row
//      launch runs each once, from the CBs' bases.  So after each row the pages the row did not use are pushed and popped
//      empty, and the next row starts at the base again.
constexpr uint32_t FRONT_PAGES = 9;  // the hub's X2, SS and RC (qstep.pieces): nine when the row completes a block, else eight
constexpr uint32_t O1_PAGES = 3;     // the hub's O1: the index query and the cache row, then the block key when the row completes one
constexpr uint32_t GROUPS = 4;       // the streamers' T (16 pages a group) and E (6 a group) hold four groups (qcore.GROUPS)
#if defined(COMPILE_FOR_TRISC)
inline void skip_pages(uint32_t cb, uint32_t pages) {
    if (pages) {
        cb_reserve_back(cb, pages);
        cb_push_back(cb, pages);
        cb_wait_front(cb, pages);
        cb_pop_front(cb, pages);
    }
}
// a stamp from the packer, the last of the compute's three RISCs through a step
inline void trace_stamp(uint32_t addr) {
    PACK((*reinterpret_cast<volatile uint32_t*>(addr) = ckernel::reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L)));
}
#endif

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
static_assert(QH_PART == H_PART, "PART is the one-row launch's");
static_assert(QH_STAMP + 4 * T_WORDS <= QH_POS, "the hub's stamps end below the position");
#ifdef STEP
static_assert(QS_SLOT == ONE_SLOT && QS_TMP - QS_SLOT == WIN, "a front window is the one-row launch's slots .. cos | sin rows");
static_assert(QH_POS < H_PARAM, "the position lands below the rows' parameters");
static_assert(QS_RING == U_RING, "union: the rings at the one-row hub's offset");
#endif
#endif
}  // namespace qsa_rows

struct QsaRowsStreamer {
    static constexpr uint32_t GB = 2, ROUNDS = 4;
    static constexpr uint32_t GO_PROJ = 1, GO_SCORE = 2, GO_EMIT = GB + ROUNDS + 1, GO_ATTN = GB + ROUNDS + 2, GO_OUT = GB + ROUNDS + 3;
    static constexpr uint32_t ROWS_DERIVED = 0x80000000u, ROW_RING = 4;

    // the key tile rows a core scores (qc_rows), for the compute RISCs: rank + 4 (core + 40 k) below the rows of `complete` blocks
    static FORCE_INLINE uint32_t rows_to_score(uint32_t rows_word, uint32_t complete) {
        const uint32_t tile_rows = (complete + 31) >> 5, first = (rows_word & 0xFF) + ROW_RING * ((rows_word >> 8) & 0xFF), stride = ROW_RING * 40;
        return tile_rows > first ? (tile_rows - first + stride - 1) / stride : 0;
    }

    // set: 0 the streamers (set A: everything, and the attention of the rows set, split), 1 set B (the attention of the odd rows
    // alone); split: 1 or 2 sets for the attention
    template <uint32_t set_, uint32_t split_>
    struct Sets {
        static constexpr uint32_t set = set_, split = split_;
        static_assert(split == 1 || split == 2, "one or two sets");
        static_assert(set < split, "set B only with the split");
    };

    // hu_cb (0: off): CUT_HEADS, the reader writes the mask's six unit rows there at its start
    template <uint32_t k_cb_, uint32_t in_cb_, uint32_t f_cb_, uint32_t f_ring_, uint32_t rows_, uint32_t set_, uint32_t split_,
              uint32_t hu_cb_ = 0>
    struct ReaderCTArgs : Sets<set_, split_> {
        static constexpr uint32_t k_cb = k_cb_, in_cb = in_cb_, f_cb = f_cb_, f_ring = f_ring_, rows = rows_, hu_cb = hu_cb_;
        static_assert(f_ring % 10 == 0, "the ring holds whole ten-tile chunks");
        static_assert(rows >= 1 && rows <= qsa_rows::R_MAX, "1 .. R_MAX rows");
    };

    // batch: the attention's partial sums go out this many pages to a flush (1 .. the OUT CB's pages); agg: each row's counts
    // and list also go to the row's aggregator, which sums and merges them for the hub, on semaphore agg_sem; uni: the rows
    // program's layout (the hub's PART is a buffer, at the address the hub sends to S_PA); out8_cb (R > 1, 0: off): rows in one
    // tile, a projection unit's or an output projection unit's R rows in one 8x32 fp32 page of out8_cb; ao8_cb (0: off): CUT_HEADS,
    // a row's attention in nine 8x32 fp32 pages; scuts: CUT_KEYS, CUT_ATOMIC, CUT_STAGE, CUT_KEYED and CUT_CANDS
    template <uint32_t out_cb_, uint32_t done_sem0_, uint32_t done_sem1_, uint32_t rows_, uint32_t set_, uint32_t split_, uint32_t batch_,
              uint32_t agg_, uint32_t agg_sem_, uint32_t union_, uint32_t out8_cb_ = 0, uint32_t ao8_cb_ = 0, uint32_t scuts_ = 0>
    struct WriterCTArgs : Sets<set_, split_> {
        static constexpr uint32_t out_cb = out_cb_, done_sem0 = done_sem0_, done_sem1 = done_sem1_, rows = rows_, batch = batch_;
        static constexpr uint32_t agg_sem = agg_sem_, out8_cb = out8_cb_, ao8_cb = ao8_cb_, scuts = scuts_;
        static constexpr bool agg = agg_ != 0, uni = union_ != 0;
        static_assert(rows >= 1 && rows <= qsa_rows::R_MAX, "1 .. R_MAX rows");
        static_assert(batch >= 1 && batch <= 16, "1 .. 16 pages a flush");
        static_assert(out8_cb == 0 || (rows > 1 && set_ == 0 && out8_cb != out_cb), "rows in one tile: R > 1, the streamers, a CB of its own");
        static_assert(ao8_cb == 0 || (ao8_cb != out_cb && ao8_cb != out8_cb), "heads in one tile: a CB of its own");
        static_assert((scuts & ~(qsa_rows::CUT_KEYS | qsa_rows::CUT_ATOMIC | qsa_rows::CUT_STAGE | qsa_rows::CUT_KEYED | qsa_rows::CUT_CANDS)) == 0 &&
                          (agg || !(scuts & qsa_rows::CUT_ATOMIC)),
                      "the streamers' word: CUT_KEYS, CUT_ATOMIC (with agg), CUT_STAGE, CUT_KEYED and CUT_CANDS");
        static_assert(ao8_cb != 0 || !(scuts & qsa_rows::CUT_STAGE), "CUT_STAGE stages CUT_HEADS's pages");
        static_assert((scuts & qsa_rows::CUT_KEYS) || !(scuts & (qsa_rows::CUT_KEYED | qsa_rows::CUT_CANDS)), "CUT_KEYED and CUT_CANDS: the two-key loops");
    };

    // act8_cb (R > 1, 0: off): rows in one tile; act8_cb an 8x32 bf16 CB that gives the matmul init in0's geometry (no tile is
    // written to it), out8_cb the units' 8x32 fp32 outputs
    template <uint32_t k_cb_, uint32_t qi_cb_, uint32_t out_cb_, uint32_t in_cb_, uint32_t t_cb_, uint32_t q_cb_, uint32_t e_cb_,
              uint32_t ones_cb_, uint32_t mask_cb_, uint32_t f_cb_, uint32_t act_cb_, uint32_t rows_, uint32_t set_, uint32_t split_,
              uint32_t act8_cb_ = 0, uint32_t out8_cb_ = 0, uint32_t hu_cb_ = 0, uint32_t e8_cb_ = 0, uint32_t ao8_cb_ = 0>
    struct ComputeCTArgs : Sets<set_, split_> {
        static constexpr uint32_t k_cb = k_cb_, qi_cb = qi_cb_, out_cb = out_cb_, in_cb = in_cb_, t_cb = t_cb_, q_cb = q_cb_, e_cb = e_cb_;
        static constexpr uint32_t ones_cb = ones_cb_, mask_cb = mask_cb_, f_cb = f_cb_, act_cb = act_cb_, rows = rows_;
        static constexpr uint32_t act8_cb = act8_cb_, out8_cb = out8_cb_, hu_cb = hu_cb_, e8_cb = e8_cb_, ao8_cb = ao8_cb_;
        static_assert(rows >= 1 && rows <= qsa_rows::R_MAX, "1 .. R_MAX rows");
        static_assert(act8_cb == 0 || (rows > 1 && set_ == 0 && out8_cb != 0 && act8_cb != act_cb && out8_cb != out_cb),
                      "rows in one tile: R > 1, the streamers, CBs of their own");
        static_assert(hu_cb == 0 || (e8_cb != 0 && ao8_cb != 0 && hu_cb != e8_cb && e8_cb != ao8_cb && ao8_cb != out_cb && ao8_cb != out8_cb),
                      "heads in one tile: three CBs of their own");
    };

    template <typename CT, bool IsActiveCore>
    class Op {
    public:
        void operator()(const Args& a) {
            if constexpr (IsActiveCore) {
                impl(a);
            }
        }

    private:
#if defined(COMPILE_FOR_NCRISC)
        // RT args: 0 bank, 1 the keys' address, 2 the cache's address, 3 region, 4 this core's index, 5 the zeros' address,
        //          6 the rows word (QC_ROWS_DERIVED | the chip's rank), 7 the strip's address in this bank, 8 its tiles, 9 how
        //          many of them are the projections' (set B reads 0, 2, 3, 4 and 5 alone)
        static void impl(const Args& a) {
            using namespace qsa_rows;
            constexpr uint32_t R = CT::rows, SET = CT::set, SPLIT = CT::split;
            constexpr uint32_t FCH = 10, F_DEPTH = 4;
            constexpr uint32_t RUN = 4096, GROUP = 8, MAX_BLOCKS = 32;
            const uint32_t bank = a[0], base = a[3], j = a[4];
            volatile tt_l1_ptr uint32_t* trace = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + S_TRACE);
            for (uint32_t w = 0; w < TRACE_WORDS; ++w) {
                trace[w] = 0;  // before the other RISCs' first stamps, which wait on this RISC's work or on GO
            }
            uint64_t cache8[8];
            for (uint32_t b = 0; b < 8; ++b) {
                cache8[b] = get_noc_addr_from_bank_id<true>(b, a[2]);
            }
            const uint64_t zeros = get_noc_addr_from_bank_id<true>(bank, a[5]);
            for (uint32_t r = 0; r < R; ++r) {
                pd_store(base + S_FLAG + 4 * r, 0);  // the other RISCs read a row's flag only after GO says the lists are out
            }
            // the launch's own constants (a one-row launch on the same region writes over these bytes): the writer's zeros, the
            // ones tile and each row's unit row after its queries, as RowsAttention.reset writes them
            for (uint32_t w = 0; w < 16; ++w) {
                pd_store(base + S_ZERO + 4 * w, 0);
            }
            for (uint32_t w = 0; w < 512; ++w) {
                pd_store(base + S_ONES + 4 * w, 0x3F803F80u);  // bf16 1.0, twice a word
            }
            for (uint32_t r = 0; r < R; ++r) {
                for (uint32_t w = 0; w < 32; ++w) {
                    pd_store(base + S_Q + r * S_Q_ROW + 3072 + 4 * w, w == 0 ? 0x3F80u : 0u);
                }
            }
            if constexpr (CT::hu_cb != 0) {
                // CUT_HEADS: the mask's unit row (bf16 1.0, then 31 zeros) once a head, HU_ROW apart, which the compute gathers as
                // the six rows of the mask multiply's in0, as it gathers the heads' query tiles
                const uint32_t hu = get_write_ptr(CT::hu_cb);
                for (uint32_t h = 0; h < A_HEADS; ++h) {
                    for (uint32_t w = 0; w < 16; ++w) {
                        pd_store(hu + h * HU_ROW + 4 * w, w == 0 ? 0x3F80u : 0u);
                    }
                }
            }
            if constexpr (SET == 0) {
                uint64_t keys8[8];
                for (uint32_t b = 0; b < 8; ++b) {
                    keys8[b] = get_noc_addr_from_bank_id<true>(b, a[1]);
                }
                // the weight strip, as QsaStreamer streams it: the projections' tiles, then the output projection's
                const uint64_t strip = get_noc_addr_from_bank_id<true>(bank, a[7]);
                const auto ring = Ring<CT::f_ring / FCH>::at(CT::f_cb, FCH * get_tile_size(CT::f_cb));
                uint32_t issued = 0, landed = 0;
                auto stream = [&](uint32_t upto) {
                    while (landed < upto) {
                        if (issued < upto && issued - landed < F_DEPTH && cb_pages_reservable_at_back(CT::f_cb, FCH * (issued - landed + 1))) {
                            noc_async_read_set_trid(1 + issued % F_DEPTH);
                            noc_async_read(strip + static_cast<uint64_t>(issued) * ring.chunk, ring.addr(issued), ring.chunk);
                            ++issued;
                        }
                        if (landed < issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + landed % F_DEPTH)) {
                            cb_push_back(CT::f_cb, FCH);
                            ++landed;
                        }
                    }
                    noc_async_read_set_trid(0);
                };
                const uint32_t all = a[8] / FCH;
                stream(a[9] / FCH);
                trace[TN_PROJ] = static_cast<uint32_t>(pd_clock());
                pd_wait_ge(base + S_GO, GO_SCORE);  // the block keys are read after the R rows' appends
                invalidate_l1_cache();
                // the key tile rows of the last row's complete blocks, once for every row
                const uint32_t position = pd_load(base + S_POS);
                const QcRows kr = qc_rows(a[6], j, (position + R) >> 2);
                for (uint32_t r = 0; r < kr.count; ++r) {
                    cb_reserve_back(CT::k_cb, 4);
                    const uint32_t tr = kr.first + r * QC_ROW_RING * CORES, kto = get_write_ptr(CT::k_cb);
                    for (uint32_t t = 0; t < 4; ++t) {
                        noc_async_read(keys8[((tr & 1) << 2) + t] + (static_cast<uint64_t>(tr >> 1) << 11), kto + t * 2048, 2048);
                    }
                    noc_async_read_barrier();
                    cb_push_back(CT::k_cb, 4);
                }
                trace[TN_KEYS] = static_cast<uint32_t>(pd_clock());
                stream(all);
                trace[TN_STRIP] = static_cast<uint32_t>(pd_clock());
            }

            pd_wait_ge(base + S_GO, GO_ATTN);
            invalidate_l1_cache();
            trace[TN_ATTN] = static_cast<uint32_t>(pd_clock());
            constexpr uint32_t VALID_SHIFT = 16;
            for (uint32_t row = SET; row < R; row += SPLIT) {
                // this row's blocks: the four lists in turn (a block to the cores in turn), its tail block last (QsaStreamer's rule)
                uint32_t mine[MAX_BLOCKS];
                uint32_t n = 0;
                {
                    uint32_t turn = 0;
                    for (uint32_t c = 0; c < RANKS; ++c) {
                        const tt_l1_ptr uint16_t* list = reinterpret_cast<const tt_l1_ptr uint16_t*>(base + S_LISTS + (c * R_MAX + row) * LIST);
                        const uint32_t count = list[0];
                        for (uint32_t i = 1; i <= count; ++i) {
                            if (turn == j && n < MAX_BLOCKS) {
                                mine[n++] = static_cast<uint32_t>(list[i]) | (4u << 16);
                            }
                            turn = turn + 1 == CORES ? 0 : turn + 1;
                        }
                    }
                    const uint32_t tail = pd_load(base + S_PARAM + row * PARAM_ROW + 4);
                    if ((tail >> 16) && turn == j && n < MAX_BLOCKS) {
                        mine[n++] = tail;
                    }
                }
                volatile tt_l1_ptr uint16_t* mask = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + S_MASK + row * S_MASK_ROW);
                for (uint32_t r = 0; r < 32; ++r) {
                    mask[((r >> 4) << 9) + ((r & 15) << 4)] = 0;
                }
                bool partial = (n % GROUP) != 0;
                for (uint32_t i = 0; i < n; ++i) {
                    partial = partial || (mine[i] >> VALID_SHIFT) < 4;
                }
                const uint32_t groups = (n + GROUP - 1) / GROUP;
                pd_store(base + S_FLAG + 4 * row, 0x80000000u | groups | (partial ? 0x100u : 0u));
                for (uint32_t g = 0; g < groups; ++g) {
                    cb_reserve_back(CT::in_cb, 16);
                    const uint32_t to = get_write_ptr(CT::in_cb);
                    for (uint32_t i = 0; i < GROUP; ++i) {
                        const uint32_t r = g * GROUP + i;
                        const uint32_t word = r < n ? mine[r] : 0;
                        const uint32_t valid = r < n ? word >> VALID_SHIFT : 0;
                        const uint32_t b = word & 0xFFFFu;
                        for (uint32_t q = 0; q < valid; ++q) {
                            noc_async_read(cache8[((b & 1) << 2) + q] + (static_cast<uint64_t>(b >> 1) << 10), to + i * RUN + q * 1024, 1024);
                        }
                        if (valid < 4) {
                            noc_async_read(zeros + valid * 1024, to + i * RUN + valid * 1024, (4 - valid) * 1024);
                        }
                        for (uint32_t m = 4 * i + valid; m < 4 * i + 4; ++m) {
                            mask[((m >> 4) << 9) + ((m & 15) << 4)] = 0xC2C8;  // -100.0
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(CT::in_cb, 16);
                }
                trace[TN_GATHER + row] = static_cast<uint32_t>(pd_clock());
            }
        }

#elif defined(COMPILE_FOR_BRISC)
        // ---- the streamers' word (scuts): a round's histograms of the R rows.  CUT_KEYS reads the keys a word (two keys) a load;
        //      each row's counts go to S_HIST two a word (count 2 w in the low half, the bytes the one-count stores give), and with
        //      CUT_ATOMIC each nonzero word is added to the row's aggregator's word of the round as it is made.  The counts are the
        //      same integers whichever way they are summed.
        typedef uint32_t __attribute__((may_alias)) key_pair_t;  // two keys the BRISC stored a half word each

        template <uint32_t SC>
        static FORCE_INLINE uint32_t key_of(uint32_t stored) {
            if constexpr ((SC & qsa_rows::CUT_KEYED) != 0) {
                return stored;  // CUT_KEYED: the scores were stored as their keys
            } else {
                return qc_key(stored);
            }
        }

        // CUT_CANDS: round 0 counts every key (its prefix is empty); round 1 tests every key and lists the matches (their keys);
        // round 2 tests the list and keeps its matches in place (a match is written at or before where it was read); round 3 tests
        // the list.  list: the row's count word, then its keys.
        template <uint32_t SC>
        static FORCE_INLINE void hist_cands(uint32_t keys, uint32_t list, uint32_t round, uint32_t shift, uint32_t n, uint32_t prefix, uint32_t* h) {
            const tt_l1_ptr key_pair_t* kw = reinterpret_cast<const tt_l1_ptr key_pair_t*>(keys);
            tt_l1_ptr key_pair_t* count = reinterpret_cast<tt_l1_ptr key_pair_t*>(list);
            tt_l1_ptr uint16_t* out = reinterpret_cast<tt_l1_ptr uint16_t*>(list + 16);
            if (round == 0) {
                for (uint32_t i = 0; i < n / 2; ++i) {
                    const uint32_t w = kw[i];
                    ++h[key_of<SC>(w & 0xFFFFu) >> 12];
                    ++h[key_of<SC>(w >> 16) >> 12];
                }
            } else if (round == 1) {
                uint32_t m = 0;
                for (uint32_t i = 0; i < n / 2; ++i) {
                    const uint32_t w = kw[i];
                    const uint32_t k0 = key_of<SC>(w & 0xFFFFu), k1 = key_of<SC>(w >> 16);
                    if ((k0 >> (shift + 4)) == prefix) {
                        ++h[(k0 >> shift) & 15];
                        out[m++] = static_cast<uint16_t>(k0);
                    }
                    if ((k1 >> (shift + 4)) == prefix) {
                        ++h[(k1 >> shift) & 15];
                        out[m++] = static_cast<uint16_t>(k1);
                    }
                }
                *count = m;
            } else {
                const uint32_t m = *count;
                const tt_l1_ptr key_pair_t* lw = reinterpret_cast<const tt_l1_ptr key_pair_t*>(list + 16);
                uint32_t kept = 0;
                for (uint32_t i = 0; i < m; i += 2) {
                    const uint32_t w = lw[i >> 1];
                    for (uint32_t e = 0; e < 2 && i + e < m; ++e) {
                        const uint32_t k = e ? w >> 16 : w & 0xFFFFu;
                        if ((k >> (shift + 4)) == prefix) {
                            ++h[(k >> shift) & 15];
                            if (round == 2) {
                                out[kept++] = static_cast<uint16_t>(k);
                            }
                        }
                    }
                }
                if (round == 2) {
                    *count = kept;
                }
            }
        }

        template <uint32_t SC, typename AggAt>
        static FORCE_INLINE void hist_rows(uint32_t base, uint32_t round, uint32_t shift, uint32_t n, AggAt agg_at) {
            using namespace qsa_rows;
            for (uint32_t row = 0; row < CT::rows; ++row) {
                const uint32_t prefix = pd_load(base + S_PARAM + row * PARAM_ROW);
                uint32_t h[16] = {0};
                if constexpr ((SC & CUT_CANDS) != 0) {
                    const uint32_t lists = get_local_cb_interface(CT::out_cb).fifo_limit - get_local_cb_interface(CT::out_cb).fifo_size;
                    hist_cands<SC>(base + S_SCORES + row * S_SCORES_ROW, lists + row * CAND_ROW, round, shift, n, prefix, h);
                } else if constexpr ((SC & CUT_KEYS) != 0) {
                    const tt_l1_ptr key_pair_t* kw = reinterpret_cast<const tt_l1_ptr key_pair_t*>(base + S_SCORES + row * S_SCORES_ROW);
                    for (uint32_t i = 0; i < n / 2; ++i) {  // n is 32 a key tile row
                        const uint32_t w = kw[i];
                        const uint32_t k0 = key_of<SC>(w & 0xFFFFu), k1 = key_of<SC>(w >> 16);
                        if ((k0 >> (shift + 4)) == prefix) {
                            ++h[(k0 >> shift) & 15];
                        }
                        if ((k1 >> (shift + 4)) == prefix) {
                            ++h[(k1 >> shift) & 15];
                        }
                    }
                } else {
                    const tt_l1_ptr uint16_t* keys = reinterpret_cast<const tt_l1_ptr uint16_t*>(base + S_SCORES + row * S_SCORES_ROW);
                    for (uint32_t i = 0; i < n; ++i) {
                        const uint32_t k = qc_key(keys[i]);
                        if ((k >> (shift + 4)) == prefix) {
                            ++h[(k >> shift) & 15];
                        }
                    }
                }
                volatile tt_l1_ptr uint32_t* hist = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + S_HIST + row * 32);
                for (uint32_t w = 0; w < 8; ++w) {
                    const uint32_t pair = h[2 * w] | (h[2 * w + 1] << 16);
                    hist[w] = pair;
                    if constexpr ((SC & CUT_ATOMIC) != 0) {
                        if (pair) {
                            noc_semaphore_inc(agg_at(row, base + A_HIST + round * 32 + 4 * w), pair);
                        }
                    }
                }
            }
        }

        // CUT_KEYS: a row's emit (the blocks it keeps on this core, in order) with the keys read two a load; returns the count
        template <uint32_t SC>
        static FORCE_INLINE uint32_t emit_row(uint32_t keys, volatile tt_l1_ptr uint16_t* ids, uint32_t rows, uint32_t first0, uint32_t step,
                                              uint32_t complete, uint32_t tau, uint32_t quota) {
            const tt_l1_ptr key_pair_t* kw = reinterpret_cast<const tt_l1_ptr key_pair_t*>(keys);
            uint32_t c = 0;
            for (uint32_t t = 0; t < rows; ++t) {
                const uint32_t first = first0 + t * step;
                for (uint32_t i = 0; i < 32; i += 2) {
                    const uint32_t w = kw[(32 * t + i) >> 1];
                    for (uint32_t e = 0; e < 2; ++e) {
                        const uint32_t b = first + i + e, k = key_of<SC>(e ? w >> 16 : w & 0xFFFFu);
                        if (b >= complete) {  // a block not complete at this row's position is never kept
                        } else if (k > tau) {
                            ids[1 + c++] = static_cast<uint16_t>(b);
                        } else if (k == tau && quota) {
                            ids[1 + c++] = static_cast<uint16_t>(b);
                            --quota;
                        }
                    }
                }
            }
            return c;
        }

        // CUT_STAGE: a row's nine 8x32 pages (CUT_HEADS) into the one-row launch's slot layout at stage, by local NoC writes of 64
        // bytes: page c's row h is head h's chunk c (page 8 h + c), page 8's row h is head h's sums (pages 48 + 2 h and 49 + 2 h)
        static FORCE_INLINE void stage_row(uint32_t stage) {
            using namespace qsa_rows;
            for (uint32_t c = 0; c <= A_CHUNKS; ++c) {
                cb_wait_front(CT::ao8_cb, 1);
                const uint32_t page = get_read_ptr(CT::ao8_cb);
                for (uint32_t h = 0; h < A_HEADS; ++h) {
                    const uint32_t lo = page + h * RowTile::OUT_ROW, hi = lo + RowTile::OUT_FACE;
                    const uint32_t first = c < A_CHUNKS ? A_CHUNKS * h + c : A_HEADS * A_CHUNKS + 2 * h;
                    for (uint32_t i = first; i <= first + (c < A_CHUNKS ? 0u : 1u); ++i) {
                        const uint64_t at = get_noc_addr(my_x[noc_index], my_y[noc_index], stage + i * 128);
                        noc_async_write(lo, at, 64);
                        noc_async_write(hi, at + 64, 64);
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(CT::ao8_cb, 1);
            }
            noc_async_write_barrier();  // the slot is whole before the row's one write reads it
        }

        // RT args: 0 region, 1 hub noc x, 2 hub noc y, 3 hub region, 4 this core's index, 5 the rows word, 6 output-projection
        //          units (2), 7.. their offsets in a row's partial slabs, 9 projection units (3), 10.. per unit: where row 0's
        //          output goes in the hub's region, where it goes a second time (0: nowhere), and the stride a row; then, with
        //          agg, each row's aggregator (noc x, noc y) (set B reads 0 .. 4 alone)
        static void impl(const Args& a) {
            using namespace qsa_rows;
            constexpr uint32_t R = CT::rows, SET = CT::set, SPLIT = CT::split, BATCH = CT::batch;
            constexpr uint32_t OUT_CB = CT::out_cb;
            const uint32_t base = a[0];
            const uint32_t hx = a[1], hy = a[2], hub = a[3];
            const uint32_t j = a[4];
            const uint64_t done0 = get_noc_addr(hx, hy, get_semaphore(CT::done_sem0)), done1 = get_noc_addr(hx, hy, get_semaphore(CT::done_sem1));
            volatile tt_l1_ptr uint32_t* trace = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + S_TRACE);
            auto stamp = [&](uint32_t w) { trace[w] = static_cast<uint32_t>(pd_clock()); };
            // an L1 address on row r's aggregator (agg): its coordinates follow the projection units' arguments
            auto agg_at = [&](uint32_t r, uint32_t addr) {
                const uint32_t at = 10 + 3 * a[9] + 2 * r;
                return get_noc_addr(a[at], a[at + 1], addr);
            };
            // PART on the hub: in its region, or (uni) a buffer of the hub core whose address the hub sent before GO_PROJ
            uint32_t pa = hub + H_PART;
            auto in_part = [&](uint32_t off) { return pa + (off - H_PART); };
            if constexpr (SET == 0) {
                // ---- the projections' rows: a unit gives R rows, each to its row's place in the hub (rows in one tile: one 8x32
                //      page, row r's 1x32 fp32 tile its face 0 row r and then its face 1 row r, two 64-byte writes)
                {
                    const uint32_t units = a[9];
                    for (uint32_t i = 0; i < units; ++i) {
                        const uint32_t first = a[10 + 3 * i], second = a[11 + 3 * i], stride = a[12 + 3 * i];
                        if constexpr (CT::out8_cb != 0) {
                            cb_wait_front(CT::out8_cb, 1);
                            const uint32_t page = get_read_ptr(CT::out8_cb);
                            for (uint32_t r = 0; r < R; ++r) {
                                const uint32_t lo = page + r * RowTile::OUT_ROW, hi = lo + RowTile::OUT_FACE;
                                const uint64_t at = get_noc_addr(hx, hy, hub + first + r * stride);
                                noc_async_write(lo, at, 64);
                                noc_async_write(hi, at + 64, 64);
                                if (second) {
                                    const uint64_t again = get_noc_addr(hx, hy, hub + second + r * stride);
                                    noc_async_write(lo, again, 64);
                                    noc_async_write(hi, again + 64, 64);
                                }
                            }
                            noc_async_writes_flushed();
                            cb_pop_front(CT::out8_cb, 1);
                            continue;
                        }
                        for (uint32_t r = 0; r < R; ++r) {
                            cb_wait_front(OUT_CB, 1);
                            noc_async_write(get_read_ptr(OUT_CB), get_noc_addr(hx, hy, hub + first + r * stride), 128);
                            if (second) {
                                noc_async_write(get_read_ptr(OUT_CB), get_noc_addr(hx, hy, hub + second + r * stride), 128);
                            }
                            noc_async_writes_flushed();
                            cb_pop_front(OUT_CB, 1);
                        }
                    }
                    stamp(TB_PROJ);
                    noc_semaphore_inc(done0, 1);
                }
                invalidate_l1_cache();
                const uint32_t position = pd_load(base + S_POS);  // the hub sent it (and PART's address) before GO_PROJ
                if constexpr (CT::uni) {
                    pa = pd_load(base + S_PA);
                }
                const QcRows kr = qc_rows(a[5], j, (position + R) >> 2);
                const uint32_t rows = kr.count;
                auto tile_row = [&](uint32_t r) { return kr.first + r * QC_ROW_RING * CORES; };
                const uint32_t n = 32 * rows;

                // ---- the scores: a tile row's R rows of fp32 scores, rounded to bf16; a block not complete at the row's position
                //      scores -100
                for (uint32_t t = 0; t < rows; ++t) {
                    const uint32_t first = 32 * tile_row(t);
                    for (uint32_t row = 0; row < R; ++row) {
                        const uint32_t complete = (position + row + 1) >> 2;
                        volatile tt_l1_ptr uint16_t* scores = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + S_SCORES + row * S_SCORES_ROW);
                        cb_wait_front(OUT_CB, 1);
                        invalidate_l1_cache();
                        const volatile tt_l1_ptr uint32_t* in = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(OUT_CB));
                        if constexpr ((CT::scuts & CUT_KEYED) != 0) {
                            for (uint32_t i = 0; i < 32; ++i) {  // CUT_KEYED: each score's key, once
                                scores[32 * t + i] = static_cast<uint16_t>(qc_key(first + i < complete ? (in[i] + 0x8000u) >> 16 : 0xC2C8u));
                            }
                        } else
                        for (uint32_t i = 0; i < 32; ++i) {
                            scores[32 * t + i] = first + i < complete ? static_cast<uint16_t>((in[i] + 0x8000u) >> 16) : 0xC2C8;
                        }
                        cb_pop_front(OUT_CB, 1);
                    }
                }
                stamp(TB_SCORES);
                noc_semaphore_inc(done0, 1);

                // ---- the selection's rounds: R histograms a round, one write
                invalidate_l1_cache();
                for (uint32_t round = 0; round < ROUNDS; ++round) {
                    pd_wait_ge(base + S_GO, GB + round + 1);
                    if (pd_load(base + S_GO) >= GO_EMIT) {
                        break;  // every row keeps every block: the hub skipped the rounds
                    }
                    const uint32_t shift = 12 - 4 * round;
                    if constexpr ((CT::scuts & (CUT_KEYS | CUT_ATOMIC)) != 0) {
                        hist_rows<CT::scuts>(base, round, shift, n, agg_at);
                    } else
                    for (uint32_t row = 0; row < R; ++row) {
                        const uint32_t prefix = pd_load(base + S_PARAM + row * PARAM_ROW);
                        const tt_l1_ptr uint16_t* keys = reinterpret_cast<const tt_l1_ptr uint16_t*>(base + S_SCORES + row * S_SCORES_ROW);
                        uint32_t h[16] = {0};
                        for (uint32_t i = 0; i < n; ++i) {
                            const uint32_t k = qc_key(keys[i]);
                            if ((k >> (shift + 4)) == prefix) {
                                ++h[(k >> shift) & 15];
                            }
                        }
                        volatile tt_l1_ptr uint16_t* hist = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + S_HIST + row * 32);
                        for (uint32_t b = 0; b < 16; ++b) {
                            hist[b] = static_cast<uint16_t>(h[b]);
                        }
                    }
                    if constexpr (CT::agg && (CT::scuts & CUT_ATOMIC) == 0) {
                        for (uint32_t row = 0; row < R; ++row) {  // each row's counts to its aggregator, which sums them for the hub
                            noc_async_write(base + S_HIST + row * 32, agg_at(row, base + A_HIST + (round * CORES + j) * 32), 32);
                        }
                    }
                    if (!CT::agg || round == ROUNDS - 1) {
                        // the hub's copy: its sums without agg, and in every form its quotas, which split each row's blocks equal
                        // to the key over the cores by the last round's counts of each core
                        noc_async_write(base + S_HIST, get_noc_addr(hx, hy, in_part(H_HIST) + (round * CORES + j) * R_MAX * 32), R * 32);
                    }
                    noc_async_writes_flushed();
                    stamp(TB_HIST + round);
                    if constexpr (CT::agg) {
                        for (uint32_t row = 0; row < R; ++row) {
                            noc_semaphore_inc(agg_at(row, get_semaphore(CT::agg_sem)), 1);
                        }
                    }
                    noc_semaphore_inc(done0, 1);
                }

                // ---- the emit: each row's kept blocks to the row's slot for this core in the hub
                pd_wait_ge(base + S_GO, GO_EMIT);
                invalidate_l1_cache();
                for (uint32_t row = 0; row < R; ++row) {
                    const uint32_t complete = (position + row + 1) >> 2;
                    const uint32_t tau = pd_load(base + S_PARAM + row * PARAM_ROW);
                    uint32_t quota = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + S_PARAM + row * PARAM_ROW + 16 + 2 * j);
                    const tt_l1_ptr uint16_t* keys = reinterpret_cast<const tt_l1_ptr uint16_t*>(base + S_SCORES + row * S_SCORES_ROW);
                    volatile tt_l1_ptr uint16_t* ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + S_IDS + row * LIST);
                    uint32_t c = 0;
                    if constexpr ((CT::scuts & CUT_KEYS) != 0) {
                        c = emit_row<CT::scuts>(base + S_SCORES + row * S_SCORES_ROW, ids, rows, 32 * tile_row(0), 32 * QC_ROW_RING * CORES, complete, tau, quota);
                    } else
                    for (uint32_t t = 0; t < rows; ++t) {
                        const uint32_t first = 32 * tile_row(t);
                        for (uint32_t i = 0; i < 32; ++i) {
                            const uint32_t k = qc_key(keys[32 * t + i]);
                            if (first + i >= complete) {  // a block not complete at this row's position is never kept
                            } else if (k > tau) {
                                ids[1 + c++] = static_cast<uint16_t>(first + i);
                            } else if (k == tau && quota) {
                                ids[1 + c++] = static_cast<uint16_t>(first + i);
                                --quota;
                            }
                        }
                    }
                    ids[0] = static_cast<uint16_t>(c);
                    const uint32_t bytes = (2 * (c + 1) + 63) & ~63u;
                    if constexpr (CT::agg) {
                        noc_async_write(base + S_IDS + row * LIST, agg_at(row, base + A_IDS + j * LIST), bytes);
                    } else {
                        noc_async_write(base + S_IDS + row * LIST, get_noc_addr(hx, hy, in_part(H_IDS) + (row * CORES + j) * LIST), bytes);
                    }
                }
                noc_async_writes_flushed();
                stamp(TB_EMIT);
                if constexpr (CT::agg) {
                    for (uint32_t row = 0; row < R; ++row) {
                        noc_semaphore_inc(agg_at(row, get_semaphore(CT::agg_sem)), 1);
                    }
                }
                noc_semaphore_inc(done0, 1);
            }

            // ---- the attention, a row of this set at a time: the set's k-th row goes to this core's slot (set A: PART, set B:
            //      PART_B) once the hub has taken the set's row k - 1.  The 60 pages go out BATCH to a flush; a run of pages may
            //      wrap at the CB's end, so each page's address wraps on its own, and the run is popped a page at a time.
            pd_wait_ge(base + S_GO, GO_ATTN);
            invalidate_l1_cache();
            stamp(TB_ATTN);
            const uint32_t slot = (SET == 0 ? pa : pd_load(base + S_PB)) + j * 8192;
            const uint32_t pfree = base + (SET == 0 ? S_PFREE : S_PFREE_B);
            const uint32_t limit = get_local_cb_interface(OUT_CB).fifo_limit, size = get_local_cb_interface(OUT_CB).fifo_size;
            for (uint32_t row = SET, k = 0; row < R; row += SPLIT, ++k) {
                uint32_t flag = 0;
                while (!(flag = pd_load(base + S_FLAG + 4 * row))) {
                }
                const uint32_t groups = flag & 0xFF;
                if constexpr ((CT::scuts & CUT_STAGE) != 0) {
                    if (groups) {
                        stage_row(limit - size);  // while the hub takes the row before
                    }
                }
                pd_wait_ge(pfree, k);
                stamp(TB_PFREE + row);
                if constexpr (CT::ao8_cb != 0) {
                    if (groups) {
                        if constexpr ((CT::scuts & CUT_STAGE) != 0) {
                            noc_async_write(limit - size, get_noc_addr(hx, hy, slot), STAGE_BYTES);  // the slot in one write
                            noc_async_writes_flushed();
                            noc_semaphore_inc(done1, 1);
                            stamp(TB_SENT + row);
                            continue;
                        }
                        // CUT_HEADS: the row's nine 8x32 pages.  Page c < 8: row h is head h's chunk c, the one-row launch's page
                        // 8 h + c; page 8: row h is head h's sums, its pages 48 + 2 h and 49 + 2 h.  Row h goes as face 0's row h
                        // and face 1's row h, the two halves of its 1x32 tile
                        static_assert(A_HEADS * A_CHUNKS + 2 * A_HEADS == 60, "the one-row launch's 60 pages");
                        for (uint32_t c = 0; c <= A_CHUNKS; ++c) {
                            cb_wait_front(CT::ao8_cb, 1);
                            const uint32_t page = get_read_ptr(CT::ao8_cb);
                            for (uint32_t h = 0; h < A_HEADS; ++h) {
                                const uint32_t lo = page + h * RowTile::OUT_ROW, hi = lo + RowTile::OUT_FACE;
                                const uint32_t first = c < A_CHUNKS ? A_CHUNKS * h + c : A_HEADS * A_CHUNKS + 2 * h;
                                for (uint32_t i = first; i <= first + (c < A_CHUNKS ? 0u : 1u); ++i) {
                                    const uint64_t at = get_noc_addr(hx, hy, slot + i * 128);
                                    noc_async_write(lo, at, 64);
                                    noc_async_write(hi, at + 64, 64);
                                }
                            }
                            noc_async_writes_flushed();
                            cb_pop_front(CT::ao8_cb, 1);
                        }
                        noc_semaphore_inc(done1, 1);
                        stamp(TB_SENT + row);
                        continue;
                    }
                }
                for (uint32_t i = 0; i < 60;) {
                    const uint32_t m = 60 - i < BATCH ? 60 - i : BATCH;
                    uint32_t from = 0;
                    if (groups) {
                        cb_wait_front(OUT_CB, m);
                        from = get_read_ptr(OUT_CB);
                    }
                    for (uint32_t e = 0; e < m; ++e, ++i) {
                        const uint32_t hd = i < 48 ? i / 8 : (i - 48) / 2;
                        const uint32_t at = i >= 48 ? 4096 + (16 + (i - 48)) * 128 : hd < 4 ? i * 128 : 4096 + (i - 32) * 128;
                        if (groups) {
                            noc_async_write(from, get_noc_addr(hx, hy, slot + at), 128);
                            from += 128;
                            if (from >= limit) {
                                from -= size;
                            }
                        } else {
                            noc_async_write(base + S_ZERO, get_noc_addr(hx, hy, slot + at), 64);
                            noc_async_write(base + S_ZERO, get_noc_addr(hx, hy, slot + at + 64), 64);
                        }
                    }
                    noc_async_writes_flushed();
                    if (groups) {
                        for (uint32_t e = 0; e < m; ++e) {
                            cb_pop_front(OUT_CB, 1);  // a page at a time: cb_pop_front wraps only when it lands on the CB's end
                        }
                    }
                }
                noc_semaphore_inc(done1, 1);
                stamp(TB_SENT + row);
            }

            if constexpr (SET == 0) {
                // ---- the output projection's partial rows: a unit gives R rows, each to its row's slabs (rows in one tile: as the
                //      projections')
                const uint32_t outs = a[6];
                for (uint32_t i = 0; i < outs; ++i) {
                    if constexpr (CT::out8_cb != 0) {
                        cb_wait_front(CT::out8_cb, 1);
                        const uint32_t page = get_read_ptr(CT::out8_cb);
                        for (uint32_t r = 0; r < R; ++r) {
                            const uint64_t at = get_noc_addr(hx, hy, in_part(H_OUTP) + r * OUTP_ROW + a[7 + i]);
                            noc_async_write(page + r * RowTile::OUT_ROW, at, 64);
                            noc_async_write(page + RowTile::OUT_FACE + r * RowTile::OUT_ROW, at + 64, 64);
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(CT::out8_cb, 1);
                        continue;
                    }
                    for (uint32_t r = 0; r < R; ++r) {
                        cb_wait_front(OUT_CB, 1);
                        noc_async_write(get_read_ptr(OUT_CB), get_noc_addr(hx, hy, in_part(H_OUTP) + r * OUTP_ROW + a[7 + i]), 128);
                        noc_async_writes_flushed();
                        cb_pop_front(OUT_CB, 1);
                    }
                }
                stamp(TB_OUTS);
                noc_semaphore_inc(done0, 1);
            }
            noc_async_atomic_barrier();
        }

#elif defined(COMPILE_FOR_TRISC)
        static constexpr uint32_t INDEX_HEADS = 4, KEY_TILES = 4, HEADS = 6, KT = 8, GT = 16;

#if defined(TRISC_MATH)
        // QsaStreamer's: the first row of 32 values of dest tiles 0..3: d0 = relu(d0) + relu(d1) + relu(d2) + relu(d3)
        static inline void relu_sum4() {
            using namespace sfpi;
            constexpr uint32_t T = 32;
            for (int d = 0; d < 2; ++d) {
                vFloat v = dst_reg[0];
                v_if(v < 0.0f) { v = 0.0f; }
                v_endif;
                for (uint32_t h = 1; h < INDEX_HEADS; ++h) {
                    vFloat u = dst_reg[h * T];
                    v_if(u < 0.0f) { u = 0.0f; }
                    v_endif;
                    v = v + u;
                }
                dst_reg[0] = v;
                dst_reg++;
            }
        }
#endif

        static FORCE_INLINE uint32_t wait_word(uint32_t addr, uint32_t value) {
            volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(addr);
            uint32_t v;
            while (static_cast<int32_t>((v = *p) - value) < 0) {
                asm volatile("fence");
            }
            return v;
        }

        static FORCE_INLINE uint32_t wait_set(uint32_t addr) {
            volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(addr);
            uint32_t v;
            while ((v = *p) == 0) {
                asm volatile("fence");
            }
            return v;
        }

        static FORCE_INLINE void to_pack() {
            tile_regs_commit();
            tile_regs_wait();
        }

        // One unit at R rows: kt weight tiles from the F ring, ten at a time, each against the R rows' activation tiles (row r's
        // at a0 + STR r); R rows out.  Each row's sums are the one-row unit's (matmul_block with rt_dim R).
        template <uint32_t STR>
        static FORCE_INLINE void unit_rows(uint32_t a0, uint32_t kt) {
            constexpr uint32_t R = CT::rows;
            tile_regs_acquire();
            for (uint32_t k0 = 0; k0 < kt; k0 += 10) {
                cb_wait_front(CT::f_cb, 10);
                for (uint32_t k = 0; k < 10; ++k) {
                    matmul_block(CT::act_cb, CT::f_cb, a0 + k0 + k, k, 0, 0, 1, R, STR);
                }
                cb_pop_front(CT::f_cb, 10);
            }
            tile_regs_commit();
            tile_regs_wait();
            // a page at a time: the packer does not wrap a reserved run past the CB's end, and OUT (16 pages) is anywhere by the
            // output projection's turn
            for (uint32_t r = 0; r < R; ++r) {
                cb_reserve_back(CT::out_cb, 1);
                pack_tile(r, CT::out_cb);
                cb_push_back(CT::out_cb, 1);
            }
            tile_regs_release();
        }

        // ---- rows in one tile (act8_cb != 0; b1/ROWTILE.md): each weight tile multiplied once against the 8x32 tile the unpacker
        //      gathers from the R rows' K tile (RowTile::Gather: row r's tile STR tiles after row 0's, nothing staged in L1), the
        //      rows' sums in its rows 0 .. R - 1 (every row's the one-row unit's).  rt8_on switches source B and the packer to the
        //      8x32 tiles and sets the gather up for the rows' stride; rt8_off switches back to the 1x32 tiles of QI and OUT (the
        //      geometry compute_kernel_hw_startup set) and leaves source B's YDim at the LLK's 1.
        template <uint32_t STR>
        static FORCE_INLINE void rt8_on() {
            RowTile::shape(CT::act8_cb, CT::out8_cb);
            matmul_block_init(CT::act8_cb, CT::f_cb, 0, 1, 1, 1);
            UNPACK((RowTile::Gather<STR>::on()));
        }
        template <uint32_t STR>
        static FORCE_INLINE void rt8_off() {
            UNPACK((RowTile::Gather<STR>::off()));
            RowTile::shape(CT::qi_cb, CT::out_cb);
        }
        // unit_rows() with the rows in one tile: kt weight tiles from the F ring, ten at a time, each against the R rows' K tile
        // (row 0's at act + 64 (a0 + k)); one 8x32 page out.  Not inlined: one copy of the gather's unrolled unpack a stride.
        template <uint32_t STR>
        static __attribute__((noinline)) void unit8([[maybe_unused]] uint32_t act, [[maybe_unused]] uint32_t a0, uint32_t kt) {
            tile_regs_acquire();
            for (uint32_t k0 = 0; k0 < kt; k0 += 10) {
                cb_wait_front(CT::f_cb, 10);
                for (uint32_t k = 0; k < 10; ++k) {
                    UNPACK((RowTile::Gather<STR>::template matmul<CT::rows>(act + (a0 + k0 + k) * 64, CT::f_cb, k)));
                    MATH((matmul_block_math_dynamic_throttle(CT::act8_cb, CT::f_cb, 0, 0, 1, 1)));
                }
                cb_pop_front(CT::f_cb, 10);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CT::out8_cb, 1);
            pack_tile(0, CT::out8_cb);
            cb_push_back(CT::out8_cb, 1);
            tile_regs_release();
        }

        static FORCE_INLINE void pack_to(uint32_t cb) {
            PACK((llk_pack_hw_configure<DST_ACCUM_MODE>(cb)));
            PACK((llk_pack_init<PackMode::Default>(cb)));
            PACK((llk_pack_dest_init<DST_ACCUM_MODE, PackMode::Default>(cb)));
        }

        // ---- heads in one tile (hu_cb != 0; CUT_HEADS): row `row`'s scores, exponentials, product and sums, after its tilize, with
        //      the six heads as the rows of one 8x32 tile, every multiply's sums the one-row launch's (qsa_rows::CUT_HEADS).  The
        //      packer keeps its hardware configuration (E's and OUT's: 1x32 fp32, which pack_to(E) gave it, as the one-row launch
        //      does) and only takes the 8x32 pack MOP (RowTile::shape), as rows in one tile does; source B takes the 8x32
        //      geometry, gathered for the scores and plain for the product, and both go back to QI's and OUT's 1x32 at the end.
        static __attribute__((noinline)) void heads8(uint32_t base, uint32_t row, uint32_t groups, uint32_t partial, uint32_t trace) {
            using namespace qsa_rows;
            constexpr uint32_t T_CB = CT::t_cb, Q_CB = CT::q_cb, E_CB = CT::e_cb, ONES_CB = CT::ones_cb, MASK_CB = CT::mask_cb;
            constexpr uint32_t HU = CT::hu_cb, E8 = CT::e8_cb, AO8 = CT::ao8_cb, KT = A_CHUNKS, GT = 2 * A_CHUNKS;
            static_assert(HU_ROW == 64 * KT, "the unit rows at the queries' stride");
            [[maybe_unused]] const uint32_t q = base + S_Q + row * S_Q_ROW;
            [[maybe_unused]] uint32_t unit = 0;
            UNPACK((unit = get_local_cb_interface(HU).fifo_rd_ptr << 4));
            pack_to(E_CB);
            reconfig_data_format(T_CB, Q_CB);
            RowTile::shape(HU, E8);
            for (uint32_t g = 0; g < groups; ++g) {
                matmul_block_init(HU, T_CB, 1, 1, 1, 1);
                UNPACK((RowTile::Gather<KT>::on()));
                tile_regs_acquire();
                for (uint32_t k = 0; k < KT; ++k) {
                    UNPACK((RowTile::Gather<KT>::template matmul<A_HEADS>(q + 64 * k, T_CB, g * GT + KT + k)));
                    MATH((matmul_block_math_dynamic_throttle(HU, T_CB, 0, 1, 1, 1)));
                }
                if (partial && g + 1 == groups) {
                    UNPACK((RowTile::Gather<KT>::template matmul<A_HEADS>(unit, MASK_CB, 0)));
                    MATH((matmul_block_math_dynamic_throttle(HU, MASK_CB, 0, 1, 1, 1)));
                }
                // the one-row launch's exponential on every head's row: the row vector mode's iterations (two dest rows of faces
                // 0 and 1 each; the one-row launch's two cover its row 0) taken to four, rows 0 .. 7, each value on its own lane
                exp_tile_init<false>();
                exp_tile<false, false, InputClamping::ClampToNegative, 4>(0, VectorMode::R);
                to_pack();
                cb_reserve_back(E8, 1);
                pack_tile(0, E8);
                cb_push_back(E8, 1);
                tile_regs_release();
            }
            cb_wait_front(E8, groups);
            trace_stamp(trace + 4 * (TT_EXP + row));

            UNPACK((RowTile::Gather<KT>::off()));
            reconfig_data_format(T_CB, E8);
            RowTile::shape(E8, AO8);
            matmul_block_init(E8, T_CB, 0, 1, 1, 1);
            tile_regs_acquire();
            for (uint32_t g = 0; g < groups; ++g) {
                for (uint32_t c = 0; c < KT; ++c) {
                    matmul_block(E8, T_CB, g, g * GT + c, c, 0, 1, 1, 1);
                }
            }
            to_pack();
            for (uint32_t c = 0; c < KT; ++c) {
                cb_reserve_back(AO8, 1);
                pack_tile(c, AO8);
                cb_push_back(AO8, 1);
            }
            tile_regs_release();
            reconfig_data_format(ONES_CB, E8);
            matmul_block_init(E8, ONES_CB, 0, 1, 1, 1);
            tile_regs_acquire();
            for (uint32_t g = 0; g < groups; ++g) {
                matmul_block(E8, ONES_CB, g, 0, 0, 0, 1, 1, 1);
            }
            to_pack();
            cb_reserve_back(AO8, 1);
            pack_tile(0, AO8);
            cb_push_back(AO8, 1);
            tile_regs_release();
            trace_stamp(trace + 4 * (TT_PRODUCT + row));
            cb_pop_front(E8, groups);
            skip_pages(E8, GROUPS - groups);  // the next row reads E8 by index from its base
            RowTile::shape(CT::qi_cb, CT::out_cb);
        }

        // RT args: 0 the rows word | this core's index << 8, 1 region, 2 output-projection units, 3.. their words (2 arguments):
        //          activation tile | weight tiles << 16; 5 projection units, 6.. their words (3 arguments) (set B reads 1 alone)
        static void impl(const Args& a) {
            using namespace qsa_rows;
            constexpr uint32_t R = CT::rows, SET = CT::set, SPLIT = CT::split;
            constexpr uint32_t K_CB = CT::k_cb, QI_CB = CT::qi_cb, OUT_CB = CT::out_cb, IN_CB = CT::in_cb, T_CB = CT::t_cb;
            constexpr uint32_t Q_CB = CT::q_cb, E_CB = CT::e_cb, ONES_CB = CT::ones_cb, MASK_CB = CT::mask_cb, F_CB = CT::f_cb;
            constexpr uint32_t ACT_CB = CT::act_cb;
            constexpr bool RT8 = CT::act8_cb != 0;
            const uint32_t rows_word = a[0], base = a[1];
            const uint32_t trace = base + S_TRACE;
            compute_kernel_hw_startup<SrcOrder::Reverse>(QI_CB, K_CB, OUT_CB);
            UNPACK((get_local_cb_interface(QI_CB).fifo_rd_ptr = (base + S_QI) >> 4));
            UNPACK((get_local_cb_interface(ONES_CB).fifo_rd_ptr = (base + S_ONES) >> 4));
            UNPACK((get_local_cb_interface(ACT_CB).fifo_rd_ptr = (base + S_ACT) >> 4));

            if constexpr (SET == 0) {
                // ---- the projections
                {
                    const uint32_t units_p = a[5];
                    if (units_p) {
                        wait_word(base + S_GO, GO_PROJ);
                        reconfig_data_format(F_CB, ACT_CB);
                        if constexpr (RT8) {
                            rt8_on<STR_IN>();
                        } else {
                            matmul_block_init(ACT_CB, F_CB, 0, 1, R, STR_IN);
                        }
                    }
                    for (uint32_t u = 0; u < units_p; ++u) {
                        const uint32_t word = a[6 + u];
                        if constexpr (RT8) {
                            unit8<STR_IN>(base + S_ACT, word & 0xFFFF, word >> 16);
                        } else {
                            unit_rows<STR_IN>(word & 0xFFFF, word >> 16);
                        }
                    }
                    if constexpr (RT8) {
                        if (units_p) {
                            rt8_off<STR_IN>();  // the scoring's 1x32 tiles
                        }
                    }
                }
                trace_stamp(trace + 4 * TT_PROJ);
                wait_word(base + S_GO, GO_SCORE);
                asm volatile("fence");  // as wait_word: the word came over the NoC
                const uint32_t position = *reinterpret_cast<volatile uint32_t*>(base + S_POS);
                const uint32_t rows = rows_to_score(rows_word, (position + R) >> 2);
                reconfig_data_format(K_CB, QI_CB);
                // ---- the index scoring: a key tile row against each row's index queries
                for (uint32_t t = 0; t < rows; ++t) {
                    cb_wait_front(K_CB, KEY_TILES);
                    for (uint32_t row = 0; row < R; ++row) {
                        matmul_block_init(QI_CB, K_CB, 1, 1, 1, 1);
                        tile_regs_acquire();
                        for (uint32_t h = 0; h < INDEX_HEADS; ++h) {
                            for (uint32_t k = 0; k < KEY_TILES; ++k) {
                                matmul_block(QI_CB, K_CB, row * 16 + h * KEY_TILES + k, k, h, 1, 1, 1, 1);
                            }
                        }
                        relu_tile_init();
                        MATH((_llk_math_eltwise_unary_sfpu_params_(relu_sum4, 0, VectorMode::R)));
                        to_pack();
                        cb_reserve_back(OUT_CB, 1);
                        pack_tile(0, OUT_CB);
                        cb_push_back(OUT_CB, 1);
                        tile_regs_release();
                    }
                    cb_pop_front(K_CB, KEY_TILES);
                }
                trace_stamp(trace + 4 * TT_SCORES);
            } else {
                // set B: the inits the streamers' projections and scoring leave behind, so the attention starts from the same
                // configuration
                reconfig_data_format(F_CB, ACT_CB);
                matmul_block_init(ACT_CB, F_CB, 0, 1, R, STR_IN);
                reconfig_data_format(K_CB, QI_CB);
                matmul_block_init(QI_CB, K_CB, 1, 1, 1, 1);
                relu_tile_init();
            }

            // ---- the attention, a row of this set at a time, on the blocks the lists give this core for the row
            wait_word(base + S_GO, GO_ATTN);
            trace_stamp(trace + 4 * TT_ATTN);
            for (uint32_t row = SET; row < R; row += SPLIT) {
                const uint32_t flag = wait_set(base + S_FLAG + 4 * row) & 0x7FFFFFFFu;
                const uint32_t groups = flag & 0xFF, partial = (flag >> 8) & 1;
                UNPACK((get_local_cb_interface(Q_CB).fifo_rd_ptr = (base + S_Q + row * S_Q_ROW) >> 4));
                UNPACK((get_local_cb_interface(MASK_CB).fifo_rd_ptr = (base + S_MASK + row * S_MASK_ROW) >> 4));
                if (groups) {
                    pack_to(T_CB);
                    tilize_init(IN_CB, GT, T_CB);
                    for (uint32_t g = 0; g < groups; ++g) {
                        cb_wait_front(IN_CB, GT);
                        cb_reserve_back(T_CB, GT);
                        tilize_block(IN_CB, GT, T_CB);
                        cb_push_back(T_CB, GT);
                        cb_pop_front(IN_CB, GT);
                    }
                    tilize_uninit(IN_CB, T_CB);
                    cb_wait_front(T_CB, GT * groups);
                    trace_stamp(trace + 4 * (TT_TILIZE + row));
                    if constexpr (CT::hu_cb != 0) {
                        heads8(base, row, groups, partial, trace);
                        cb_pop_front(T_CB, GT * groups);
                        skip_pages(T_CB, GT * (qsa_rows::GROUPS - groups));
                        continue;
                    }
                    pack_to(E_CB);

                    reconfig_data_format(T_CB, Q_CB);
                    for (uint32_t g = 0; g < groups; ++g) {
                        matmul_block_init(Q_CB, T_CB, 1, 1, 1, 1);
                        tile_regs_acquire();
                        for (uint32_t h = 0; h < HEADS; ++h) {
                            for (uint32_t k = 0; k < KT; ++k) {
                                matmul_block(Q_CB, T_CB, h * KT + k, g * GT + KT + k, h, 1, 1, 1, 1);
                            }
                            if (partial && g + 1 == groups) {
                                matmul_block(Q_CB, MASK_CB, HEADS * KT, 0, h, 1, 1, 1, 1);
                            }
                        }
                        exp_tile_init<false>();
                        for (uint32_t h = 0; h < HEADS; ++h) {
                            exp_tile<false, false, InputClamping::ClampToNegative, 2>(h, VectorMode::R);
                        }
                        to_pack();
                        cb_reserve_back(E_CB, HEADS);
                        for (uint32_t h = 0; h < HEADS; ++h) {
                            pack_tile(h, E_CB);
                        }
                        cb_push_back(E_CB, HEADS);
                        tile_regs_release();
                    }
                    cb_wait_front(E_CB, HEADS * groups);
                    trace_stamp(trace + 4 * (TT_EXP + row));

                    reconfig_data_format(T_CB, E_CB);
                    matmul_block_init(E_CB, T_CB, 0, 1, 1, 1);
                    for (uint32_t h = 0; h < HEADS; ++h) {
                        tile_regs_acquire();
                        for (uint32_t g = 0; g < groups; ++g) {
                            for (uint32_t c = 0; c < KT; ++c) {
                                matmul_block(E_CB, T_CB, g * HEADS + h, g * GT + c, c, 0, 1, 1, 1);
                            }
                        }
                        to_pack();
                        for (uint32_t c = 0; c < KT; ++c) {
                            cb_reserve_back(OUT_CB, 1);
                            pack_tile(c, OUT_CB);
                            cb_push_back(OUT_CB, 1);
                        }
                        tile_regs_release();
                    }
                    reconfig_data_format(ONES_CB, E_CB);
                    matmul_block_init(E_CB, ONES_CB, 0, 1, 1, 1);
                    tile_regs_acquire();
                    for (uint32_t h = 0; h < HEADS; ++h) {
                        for (uint32_t g = 0; g < groups; ++g) {
                            matmul_block(E_CB, ONES_CB, g * HEADS + h, 0, h, 0, 1, 1, 1);
                        }
                    }
                    to_pack();
                    for (uint32_t h = 0; h < HEADS; ++h) {
                        for (uint32_t twice = 0; twice < 2; ++twice) {
                            cb_reserve_back(OUT_CB, 1);
                            pack_tile(h, OUT_CB);
                            cb_push_back(OUT_CB, 1);
                        }
                    }
                    tile_regs_release();
                    trace_stamp(trace + 4 * (TT_PRODUCT + row));
                    cb_pop_front(E_CB, HEADS * groups);
                    cb_pop_front(T_CB, GT * groups);
                    // the next row reads T and E by index from their bases (qsa_rows::skip_pages)
                    skip_pages(T_CB, GT * (qsa_rows::GROUPS - groups));
                    skip_pages(E_CB, HEADS * (qsa_rows::GROUPS - groups));
                }
            }

            if constexpr (SET == 0) {
                // ---- the output projection's units at R rows
                const uint32_t units = a[2];
                if (units) {
                    wait_word(base + S_GO, GO_OUT);
                    reconfig_data_format(F_CB, ACT_CB);
                    if constexpr (RT8) {
                        rt8_on<STR_G>();
                    } else {
                        matmul_block_init(ACT_CB, F_CB, 0, 1, R, STR_G);
                    }
                }
                for (uint32_t u = 0; u < units; ++u) {
                    const uint32_t word = a[3 + u];
                    if constexpr (RT8) {
                        unit8<STR_G>(base + S_ACT, word & 0xFFFF, word >> 16);
                    } else {
                        unit_rows<STR_G>(word & 0xFFFF, word >> 16);
                    }
                }
                if constexpr (RT8) {
                    if (units) {
                        rt8_off<STR_G>();  // the cores as the launch without the switch leaves them, but for UNP1's Y stride
                    }
                }
                trace_stamp(trace + 4 * TT_OUTS);
            }
        }
#endif
    };  // class Op
};  // struct QsaRowsStreamer

// A row's aggregator (agg; BRISC alone, on a core the launch otherwise leaves idle, one a row).  Each round it sums the 40
// cores' 16 counts of its row, which every core sends here rather than to the hub, into the hub's piece of the round's exchange
// (the hub's sums, for one row: integer adds, two 16-bit counts a word, as the hub adds them); at the emit it puts the cores'
// lists of its row in core order into the hub's piece of the list exchange (the hub's merge, for one row).  So the hub's R rows of sums and merges
// run on R cores at once, and each result is the hub's own, bit for bit.  GO tells it whether the rounds run: from GO_SCORE
// it goes to the first round's value, or straight to the emit's when every row keeps every block.
// RT args: 0 region, 1 hub noc x, 2 hub noc y, 3 hub region, 4 the chip's rank, 5 the row, 6 the cores (40), 7 1 when the hub's
// PART is a buffer whose address is at S_PA (union), 8 the semaphore id it and the hub count on.
struct QsaRowsAgg {
    template <bool IsActiveCore>
    class Op {
    public:
        void operator()(const Args& a) {
#if defined(COMPILE_FOR_BRISC)
            if constexpr (IsActiveCore) {
                using namespace qsa_rows;
                using St = QsaRowsStreamer;
                const uint32_t base = a[0], hx = a[1], hy = a[2], hub = a[3], rank = a[4], r = a[5], cores = a[6];
                const uint32_t sem = get_semaphore(a[8]);
                const uint64_t hub_sem = get_noc_addr(hx, hy, sem);
                // its stamps in a streamer BRISC's slots: TB_HIST + round (the row's sums sent), TB_EMIT (its list sent)
                volatile tt_l1_ptr uint32_t* trace = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + S_TRACE);
                for (uint32_t w = 0; w < TRACE_WORDS; ++w) {
                    trace[w] = 0;
                }
#ifdef QR_AGG_ATOMIC
                // CUT_ATOMIC: the rounds' words the streamers add their counts to, zeroed before the hub, which waits for this
                // raise, starts the first round
                for (uint32_t w = 0; w < ROUNDS * 8; ++w) {
                    pd_store(base + A_HIST + 4 * w, 0);
                }
                asm volatile("fence" ::: "memory");
                noc_semaphore_inc(hub_sem, 1);
#endif
                pd_wait_ge(base + S_GO, St::GB + 1);
                const uint32_t rounds = pd_load(base + S_GO) >= St::GO_EMIT ? 0 : ROUNDS;
                const uint32_t part = a[7] ? pd_load(base + S_PA) : hub + H_PART;  // S_PA came before GO_PROJ
                uint32_t need = 0;
                for (uint32_t round = 0; round < rounds; ++round) {
                    pd_wait_ge(sem, need += cores);
                    invalidate_l1_cache();
                    uint32_t tot2[8] = {0};
#ifdef QR_AGG_ATOMIC
                    for (uint32_t w = 0; w < 8; ++w) {
                        tot2[w] = pd_load(base + A_HIST + round * 32 + 4 * w);  // summed as the cores' increments came
                    }
#else
                    for (uint32_t j = 0; j < cores; ++j) {
                        const tt_l1_ptr uint32_t* h = reinterpret_cast<const tt_l1_ptr uint32_t*>(base + A_HIST + (round * CORES + j) * 32);
                        for (uint32_t w = 0; w < 8; ++w) {
                            tot2[w] += h[w];
                        }
                    }
#endif
                    for (uint32_t w = 0; w < 8; ++w) {
                        pd_store(base + A_SUM + 8 * w, tot2[w] & 0xFFFFu);
                        pd_store(base + A_SUM + 8 * w + 4, tot2[w] >> 16);
                    }
                    noc_async_write(base + A_SUM, get_noc_addr(hx, hy, part + (H_XH - H_PART) + ((round * RANKS + rank) * R_MAX + r) * 64), 64);
                    noc_async_writes_flushed();
                    noc_semaphore_inc(hub_sem, 1);
                    trace[TB_HIST + round] = static_cast<uint32_t>(pd_clock());
                }
                pd_wait_ge(sem, need += cores);
                invalidate_l1_cache();
                volatile tt_l1_ptr uint16_t* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + A_LIST);
                uint32_t n = 0;
                for (uint32_t j = 0; j < cores; ++j) {
                    const volatile tt_l1_ptr uint16_t* ids = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(base + A_IDS + j * LIST);
                    const uint32_t c = ids[0];
                    for (uint32_t i = 0; i < c && n < 543; ++i) {
                        out[1 + n++] = ids[1 + i];
                    }
                }
                out[0] = static_cast<uint16_t>(n);
                noc_async_write(base + A_LIST, get_noc_addr(hx, hy, part + (H_XI - H_PART) + (rank * R_MAX + r) * LIST), (2 * (n + 1) + 63) & ~63u);
                noc_async_writes_flushed();
                noc_semaphore_inc(hub_sem, 1);
                trace[TB_EMIT] = static_cast<uint32_t>(pd_clock());
                noc_async_atomic_barrier();
                noc_async_write_barrier();
            }
#endif
        }
    };
};

// The commit: once the verify step knows that the first n rows of a launch at P stand, their raw index keys go into the layer's
// ring in row order (slot (P + r) mod 4), so the ring is what n one-row launches would have left.  BRISC only, on the hub core.
// P and n are the device's scalars when their addresses are given (word 0 of a DRAM tensor each, as the hub reads P), so the
// commit can sit in a trace; the raw keys are the hub region's (H_RAW, rings at H_RING) or, with the RAW tensor's address, the
// layer's page of that tensor (the rows program's layout: rings at U_RING).
// RT args: 0 region, 1 the layer's index q, 2 P, 3 n (1 .. R), 4 the position scalar (0: P is argument 2), 5 the n scalar
// (0: n is argument 3), 6 the RAW tensor (0: the raw keys in the hub's region).
struct QsaRowsCommit {
    template <bool IsActiveCore>
    class Op {
    public:
        void operator()(const Args& a) {
#if defined(COMPILE_FOR_BRISC)
            if constexpr (IsActiveCore) {
                using namespace qsa_rows;
                const uint32_t base = a[0], q = a[1], raw_t = a[6];
                uint32_t position = a[2], n = a[3];
                const uint64_t self = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);
                // a DRAM read lands at its source's offset within 64 bytes: each scalar's word 0 into a 64-byte-aligned word
                if (a[4]) {
                    noc_async_read(get_noc_addr_from_bank_id<true>(0, a[4]), base + H_COMMIT, 4);
                }
                if (a[5]) {
                    noc_async_read(get_noc_addr_from_bank_id<true>(0, a[5]), base + H_COMMIT + 64, 4);
                }
                uint32_t raw0 = base + H_RAW + q * R_MAX * RAW_ROW;
                if (raw_t) {
                    raw0 = base + U_RAW;
                    noc_async_read(get_noc_addr_from_bank_id<true>(q & 7, raw_t) + (q >> 3) * RAW_PAGE, raw0, R_MAX * RAW_ROW);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                if (a[4]) {
                    position = pd_load(base + H_COMMIT);
                }
                if (a[5]) {
                    n = pd_load(base + H_COMMIT + 64);
                }
                const uint32_t ring = base + (raw_t ? U_RING : H_RING) + q * 4096;
                for (uint32_t r = 0; r < n && r < R_MAX; ++r) {
                    const uint32_t slot = (position + r) & 3, raw = raw0 + r * RAW_ROW;
                    noc_async_write(raw, self | static_cast<uint64_t>(ring + slot * 512), 512);
                    noc_async_write(raw + 512, self | static_cast<uint64_t>(ring + 2048 + slot * 256), 256);
                    noc_async_write_barrier();  // a later row with the same slot lands after this one
                }
            }
#endif
        }
    };
};

// The probe's stand-in for route hub r of the rows program (the handoff): it waits on its handoff semaphore, then writes the
// clock, the count it saw and the semaphore's address to its receipt (three words), so a launch whose handoff never comes does
// not end, the probe can time each row's handoff, and it can read the semaphore's final count.  BRISC only.
// RT args: 0 the receipt's address, 1 the semaphore id.
struct QsaRowsReceiver {
    // The probe's stand-in for route hub r (BRISC).  RT args: 0 the receipt (four words: the clock at the wake, the count then,
    // the semaphore's address, the clock once the row is in place), 1 the semaphore id, 2 the handoff's form (0 whole: the row
    // lands at ATTN as the route hub uses it; 1 split: each tile's first 16 values at ATTN + 64 t and the second 16 at STAGE +
    // 64 t, then the route hub's copy of the second into place), 3 ATTN, 4 STAGE (both this core's own L1).  The row ends at
    // ATTN as 20 tiles of 64 bytes (a tile's 32 values: the first 16 of its row, then the second 16), in either form.
    template <bool IsActiveCore>
    class Op {
    public:
        void operator()(const Args& a) {
#if defined(COMPILE_FOR_BRISC)
            if constexpr (IsActiveCore) {
                const uint32_t receipt = a[0], sem = get_semaphore(a[1]), form = a[2], attn = a[3], stage = a[4];
                pd_wait_ge(sem, 1);
                pd_store(receipt, static_cast<uint32_t>(pd_clock()));
                pd_store(receipt + 4, pd_load(sem));
                pd_store(receipt + 8, sem);
                auto copy = [](uint32_t from, uint32_t to) {  // 32 bytes
                    for (uint32_t i = 0; i < 8; ++i) {
                        pd_store(to + 4 * i, *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(from + 4 * i));
                    }
                };
                if (form == 1) {
                    invalidate_l1_cache();
                    for (uint32_t t = 0; t < 20; ++t) {
                        copy(stage + 64 * t, attn + 64 * t + 32);
                    }
                }
                pd_store(receipt + 12, static_cast<uint32_t>(pd_clock()));
            }
#endif
        }
    };
};

}  // namespace pd_blocks
