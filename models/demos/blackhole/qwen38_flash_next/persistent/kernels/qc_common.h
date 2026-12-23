// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA stage 1, the selected-attention core as one program: index scoring, selection over the four chips, gather,
// attention product, the hub's sums, division and gate.  Offsets in the streamers' region (the same address on every
// core) and in the hub's region; all multiples of 64.
//
// With FRONT the launch starts from the layer input: the hubs exchange it (640 values a chip), every core gets all 2,560
// as activations, GO 1 starts the projection units (120 output tiles a chip: index query, raw index key, key, value, the
// six heads' queries and gates), whose rows go to slots in the hub; the hub's compute kernel norms and rotates them; the
// index queries are exchanged, the K|V row and (when the token completes a block) the block key are appended in DRAM,
// and GO 2 starts the scoring.  Every later GO value is two higher (QC_GB).
//
// The order of one launch (the hub's GO counter, multicast to every core), without FRONT:
//        scoring runs from the launch; each scoring core counts once on DONE 0
//   1-4  selection round r = GO - 1: a core counts its scores that carry the nibbles fixed so far into 16 bins, writes
//        them to the hub and counts on DONE 0; the hub sums its cores, the four hubs exchange their sums
//   5    emit: a core writes the block numbers it keeps to its slot in the hub (above the key, and its quota of the
//        blocks equal to it) and counts on DONE 0; the hubs exchange their lists
//   7    the output projection: the hubs have exchanged the gated values (1,536 a chip) and multicast all four to the
//        activation area; a core's two units (an output tile and a source chip each, 50 weight tiles) give partial rows
//        to the hub (DONE 0), whose compute kernel sums the four source chips' rows
//   6    gather and attention: the hub has multicast the four chips' lists; a core's reader takes its blocks from them
//        (a block is in DRAM bank b mod 8, and the bank's five streamers take its blocks in turn) and sets FLAG; the
//        partial sums go to the hub, one count a core on DONE 1
#pragma once

#include "pd_common.h"

// ---- the streamers' region
constexpr uint32_t QC_GO = 0;
constexpr uint32_t QC_COMPLETE = 64;   // the position on the device: the count of complete blocks, from the hub before GO_PROJ
constexpr uint32_t QC_PARAM = 128;     // word 0 the nibbles fixed so far (at the emit, the key); word 1 the tail block | its rows
                                       // << 16; from +16 a u16 quota a core
constexpr uint32_t QC_STAMP = 256;
constexpr uint32_t QC_HIST = 320;      // this round's 16 u16 counts
constexpr uint32_t QC_FLAG = 384;      // set by the reader for the attention: 0x80000000 | groups | partial << 8
constexpr uint32_t QC_ZERO = 448;      // 64 bytes that stay zero
constexpr uint32_t QC_QI = 512;        // the four index heads' queries: 16 one-row tiles
constexpr uint32_t QC_Q = 1536;        // the six heads' queries (48 one-row tiles), then the unit row
constexpr uint32_t QC_ONES = 6144;     // a tile of ones
constexpr uint32_t QC_MASK = 8192;     // the mask tile of a partial group
constexpr uint32_t QC_SCORES = 10240;  // this core's bf16 scores, 32 a tile row (at most 16 rows)
constexpr uint32_t QC_LISTS = 12288;   // the four chips' lists of kept blocks, 1,088 bytes each (a u16 count, then block numbers)
constexpr uint32_t QC_IDS = 18432;     // the blocks this core keeps: a u16 count, then u16 block numbers
constexpr uint32_t QC_ACT = 20480;     // the units' activations: one-row tiles (the gated values of the four chips, 3,072 bytes each)
constexpr uint32_t QC_REGION = 32768;

// ---- the hub's region
constexpr uint32_t QH_NC = 8;          // the exchange index for NCRISC
// the position on the device: where BRISC's read of the position scalar lands (NCRISC reads it).  A DRAM read on Blackhole needs its
// L1 destination at the source's offset within 64 bytes, and the scalar's page starts a DRAM page, so the slot is 64-byte aligned
// (past the stamps, below the histogram exchange)
constexpr uint32_t QH_POS = 448;
// The position on the device (SERVING.md 5.1).  The hub's runtime argument 7 is QC_POS_DEVICE and its first front argument the
// DRAM address of the device position scalar; a streamer's "tile rows here" word has QC_ROWS_DERIVED set and its low byte is the
// chip's rank in the line (the compute's word also carries the core's index from bit 8): the core scores the key tile rows
// r = rank + QC_ROW_RING (core + QH_CORES k) for k = 0, 1, .. while r < the tile rows that hold the complete blocks.
constexpr uint32_t QC_POS_DEVICE = 0xFFFFFFFFu, QC_ROWS_DERIVED = 0x80000000u, QC_ROW_RING = 4;
struct QcRows {
    uint32_t count, first;
    bool derived;
};
// rows_word: the launch's "tile rows here" argument; complete: the count of complete blocks
inline __attribute__((always_inline)) QcRows qc_rows(uint32_t rows_word, uint32_t core, uint32_t complete) {
    if (!(rows_word & QC_ROWS_DERIVED)) {
        return {rows_word, 0, false};
    }
    const uint32_t tile_rows = (complete + 31) >> 5, first = (rows_word & 0xFF) + QC_ROW_RING * core, stride = QC_ROW_RING * 40;
    return {tile_rows > first ? (tile_rows - first + stride - 1) / stride : 0, first, true};
}
constexpr uint32_t QH_SCRATCH = 64;
constexpr uint32_t QH_PARAM = 128;
constexpr uint32_t QH_STAMP = 256;
constexpr uint32_t QH_XH = 512;        // histogram exchange: 64 bytes a (round, rank)
constexpr uint32_t QH_XI = 2048;       // list exchange: 1,088 bytes a rank (a u16 count, then u16 block numbers)
constexpr uint32_t QH_XI_STRIDE = 1088;
constexpr uint32_t QH_HIST = 12288;    // 64 bytes a (round, core)
constexpr uint32_t QH_IDS = 24576;     // 1,088 bytes a core
constexpr uint32_t QH_PART = 69632;    // 8,192 bytes a core: the attention's partial sums
constexpr uint32_t QH_CORES = 40;
constexpr uint32_t QH_GATE = QH_PART + QH_CORES * 8192;
constexpr uint32_t QH_RES = QH_GATE + 4096;
constexpr uint32_t QH_XG = QH_RES + 4096;        // gated exchange: 3,072 bytes a rank
constexpr uint32_t QH_OUTP = QH_XG + 4 * 3072;   // the output projection's partial rows: an fp32 slab a source chip
constexpr uint32_t QH_OUT = QH_OUTP + 4 * 4096;  // the attention output: 640 fp32 values
constexpr uint32_t QH_REGION = QH_OUT + 4096;

constexpr uint32_t QH_XIN = QH_OUT + 4096;        // FRONT: layer input exchange, 1,280 bytes a rank
constexpr uint32_t QH_XQ = QH_XIN + 4 * 1280;     // index query exchange, 256 bytes a rank
constexpr uint32_t QH_SLOT = QH_XQ + 1024;        // 25 fp32 slots of 4,096 bytes: IQ, IQS, K, KS, V, Q0-5, QS0-5, RING0-3, RINGS0-3
constexpr uint32_t QH_GATEF = QH_SLOT + 25 * 4096;  // the gate as two fp32 slabs (heads 0..3; 4 and 5)
constexpr uint32_t QH_AB = QH_GATEF + 2 * 4096;   // eight fp32 slabs: A and B of the index query, the key, the query, the block key
constexpr uint32_t QH_ONES = QH_AB + 8 * 4096;    // the reduce's scaler tile (bf16)
constexpr uint32_t QH_FRONT_REGION = QH_ONES + 4096;

#ifdef STEP
// STEP (the launch in the decode step, FRONT with it): the hub is a second hub core beside the route launch's, whose L1
// range it shares on its own core; the layer input is today's block tensor, the K|V rows and block keys go to today's
// tensors, the RoPE rows come from today's table, the output goes to a tensor in today's form.  The region after QH_XQ:
constexpr uint32_t QS_SLOT = QH_XQ + 1024;         // nine fp32 slots of 4,096 bytes: IQ, K, V, Q0-5
constexpr uint32_t QS_SS = QS_SLOT + 9 * 4096;     // the swapped first two rows of IQ, K, Q0-5: 256 bytes each
constexpr uint32_t QS_GATEF = QS_SS + 2048;        // the gate as two fp32 slabs
constexpr uint32_t QS_ONES = QS_GATEF + 2 * 4096;  // the reduce's scaler tile (bf16)
constexpr uint32_t QS_W = QS_ONES + 4096;          // this layer's rotation weights, one fp32 tile read from DRAM each launch
constexpr uint32_t QS_CS = QS_W + 4096;            // cos | sin of the position as fp32 (512 bytes), then of the block's start
constexpr uint32_t QS_TMP = QS_CS + 1024;          // landing: four table rows of 128 bytes, then the input's 40 half rows, 64 apart
constexpr uint32_t QS_RING = QS_TMP + 512 + 2560;  // a tile a QSA layer: the open block's raw index keys (512 bytes a position), and
                                                   // from 2,048 their first two rows swapped (256 bytes a position)
#ifdef PD_QSA_MAXSUB
static_assert(QS_RING + 13 * 4096 == 503808 + 13 * 4096, "PD_QSA_MAXSUB: the hub's areas lie behind the thirteenth ring");
#endif
#endif

#ifdef PD_QSA_MAXSUB
// PD_QSA_MAXSUB (the draft layer's launch: b1/ROWS_PROGRAM.md 5.17, qsa_maxsub.py): the attention subtracts each head's maximum score.  After the gather
// every core writes its six maxima (a float each, 32 bytes) to its slot in the hub and counts on DONE 0; the hub takes the largest a head, rounds it up to
// bfloat16 and multicasts -M as six one-row tiles behind the six queries and the unit row (tile 49 on) and a flag word; the cores' second scoring adds the
// tile to every score.  The hub's two areas lie behind the thirteenth ring, inside the hub range (565,376 bytes): the maxima, then the six tiles.
// A NoC write lands right only when its source and its destination have the same offset within 64 bytes (as every transfer of these kernels has): the
// core's maxima, their slots in the hub, the flag word and the hub's scratch word are all 64-byte aligned.
constexpr uint32_t QH_MAXS = 503808 + 13 * 4096;        // the hub's offsets: 40 cores x 64 bytes, six floats used (QS_RING + 13 rings; checked below with STEP)
constexpr uint32_t QH_SHIFT = QH_MAXS + 40 * 64;        // six bfloat16 one-row tiles of 64 bytes
constexpr uint32_t QH_MSTAMP = 27;                      // stamp words 27..30: the phase entered, DONE 0 as last seen, the count it waited for, the shift sent
constexpr uint32_t QC_SHIFT_TILE = 49;                  // the streamers' region: the tile of head 0 in the query tiles (48 queries, the unit row)
constexpr uint32_t QC_SHIFT_FLAG = 1536 + 55 * 64;      // (QC_Q's tile 55, 64-byte aligned) 0x80000001 once the hub has sent the shift; the reader clears it at a launch's start
                                                        // (never the compute: three threads wait on it)
constexpr uint32_t QC_MPROG = 272;                      // two words behind the core's four stamps: the compute's progress, the writer's (the host reads them)
constexpr uint32_t QC_MAXOUT = 1536 + 56 * 64;          // (QC_Q's tile 56, 64-byte aligned) 32 bytes of a core's own: its six maxima on their way
static_assert(QC_SHIFT_FLAG % 64 == 0 && QC_MAXOUT % 64 == 0 && QH_MAXS % 64 == 0 && QH_SHIFT % 64 == 0 && QC_MAXOUT + 64 <= 6144, "PD_QSA_MAXSUB: 64-byte alignment");
static_assert(QH_SHIFT + 6 * 64 <= 565376, "PD_QSA_MAXSUB: the hub range");
#endif
constexpr uint32_t QC_ROUNDS = 4;
#ifdef FRONT
constexpr uint32_t QC_GB = 2;
#else
constexpr uint32_t QC_GB = 0;
#endif
constexpr uint32_t QC_GO_PROJ = 1, QC_GO_SCORE = 2;
constexpr uint32_t QC_GO_EMIT = QC_GB + QC_ROUNDS + 1, QC_GO_ATTN = QC_GB + QC_ROUNDS + 2, QC_GO_OUT = QC_GB + QC_ROUNDS + 3;

// Every scored block is kept when the scored slots, 32 a key tile row over the ceil(complete / 32) rows the host plans
// (qstep.plan_rows; the last row's padding scores -100 and counts), are at most K: the rounds would end at the lowest key with every
// slot kept.  The decode step (STEP) then skips the rounds and their exchanges: the hub multicasts the key 0 with unlimited quotas
// and raises GO to the emit at once, and a streamer that meets GO at the emit at a round's start leaves its rounds.  The lists are
// the same (every complete block, in each core's order), so the step is bitwise today's.  qstep.all_kept is the host's copy.
FORCE_INLINE bool qc_all_kept(uint32_t position, uint32_t k) {
    const uint32_t complete = (position + 1) >> 2;
    return ((complete + 31) >> 5) * 32 <= k;
}

FORCE_INLINE uint32_t qc_key(uint32_t bits) {
    return (bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits << 16) >> 31) | 0x8000u)) & 0xFFFFu;
}
