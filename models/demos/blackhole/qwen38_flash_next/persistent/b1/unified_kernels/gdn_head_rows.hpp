// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// GdnHeadRows: the MTP verify rows of one GDN layer on a head core, in the B1 unified-kernel format: rows 0..R-1 of the
// projection tile as R sequential tokens (R = the define GDN_HEAD_ROWS, 2 to 8) through the served one-row head's operations
// (GdnHead, gdn_head.hpp, with the served variants), for one (value head, part) item, the head split over GDN_SPLIT = 2 or 4
// cores of a head group.
//
// What runs once over all rows, and why each row still gets the one-row head's numbers:
//   * the gates: the one-row head's gate_scalars once a row, from that row's a and b (the reader puts row r's two scalars in
//     element [0][0] of the r-th a/b tile pair), each to its own page of CB_BETA and CB_DECAY;
//   * the conv and SiLU: one pass over NP "window" tiles.  For q/k/v tile t a block of R + 3 rows in each face column holds the
//     three history rows and then the R projection rows (the window); the conv's four operands are the window tiles seen 0, 1,
//     2 and 3 rows down (CB_WIN has 32-byte pages, so page 64 p + i is window tile p moved i rows), against pre-packed taps that
//     repeat tile t's tap row over its block's rows.  Row r of block t then gets slot0 = window row r, slot1 = r + 1, slot2 =
//     r + 2 and the newest = projection row r: the one-row packed conv's operands at step r, in its tap order, the same ELWMUL
//     accumulation in DST, bf16 rounding and SiLU.  The writer copies each block's R conv rows into rows 0..R-1 of CB_QKV's
//     tile t (rows R..31 stay zero), which is the one-row head's CB_QKV with R rows where it has one;
//   * both l2 norms (l2_norms_rne) and the gated norm (gated_norm, NORM_OWN) unchanged: every step is per row, and the row-only
//     SFPU steps cover rows 0..2 GDN_ROW_SFPU - 1 (GDN_ROW_SFPU 2 to 4 rows, 4 to 8).
// What runs row by row, in order: the delta-rule update and its read-out (recurrence_merged's operations on the row's decay,
// beta and one-hot row mask; k transposed once for all rows).  The state comes from CB_STATE on row 0 and from the row before's
// new state after (CB_SCARRY, an exact fp32 copy, as the one-row head's next step reads it back from DRAM).  Each new state is
// handed to the writer through CB_OUTS (the same bytes as CB_SCARRY's page, two states deep) and written as prefix slot r (the
// state after r + 1 rows).  Row r of each read-out goes to the writer, which assembles this core's o tiles row by row and, after
// the last row, gathers the head's four over the group (GdnHead's gather) for the gated norm.  Rows 0..R-1 of the gated tiles this
// core owns are written to the output tensor (the rest of the tensor is untouched), where hub r reads row r.
//
// Buffers are CT::cb0 plus: 0 history staging (24 x 128 B, 36 with GDN_HR_RING, the reader's own), 1 the window (32-byte pages), 2 taps (4 NP),
// 3 z, 4 a/b (2 R), 5 dt_bias / neg_exp_A, 6 norm weights, 7 state (HT NJ), 8 row masks (R), 9 reduce scalers, 10 conv sum,
// 11 q/k/v (12), 12 squares, 13 statistics, 14 units, 15 q rows, 16 k rows, 17 k columns, 18 beta (R), 19 decay (R),
// 20 decayed state, 21 its copy, 22 sigmoid(z), 23 delta, 24 new state, 25 the prefix state to the writer and 28 the carried
// state (one allocation of two or more states: the host's depth), 26 gated tiles, 27 norm statistic, 29 o rows (2 NJ), 30 the head's o tiles, 31 conv out
// (NP).  With GDN_HR_FUSED_CARRY nothing is carried (24 and 25 are the one allocation) and conv out is 28, so the buffers run 0
// to 30 (CONV_OUT; the kernel-config ring's buffer part runs to the highest index).  The compute needs HiFi4, fp32 DST and
// UnpackToDestFp32 on CT::cb0 + 5, 7, 18, 19, 21, 22 and the carried state's 28, and the defines
// INP_FLOAT32, GDN_SPLIT, GDN_ROW_SFPU, GDN_ROW_OPS, GDN_GATE_ROWS, GDN_NORMS_PAIRED, GDN_NORMS_RNE, GDN_NORMS_HALF and
// GDN_NORM_OWN (the served head's).  Semaphores: CT::sem0 and CT::sem0 + 1 on the reader (the group's multicast of the conv's
// inputs: the group's first core reads them), CT::gsem on the writer (the o gather).
//
// Positional compile-time args: NCRISC 0 rows, then the TensorAccessorArgs of projected (L1), history (DRAM), the rows' packed
// taps, the constant tiles, norm, state (and with GDN_HR_READER_WRITES prefix); BRISC 0 rows, then those of prefix and out (and
// with GDN_HR_STAMPS the stamps tensor).  Runtime args, NCRISC: projected, history (with GDN_HR_RING the ring's three older
// slots), taps, constants, norm and state addresses,
// items, receivers, the group's multicast rectangle x0 y0 x1 y1, the sender's NoC x y, role (0 the sender), then per item head
// and part (and with GDN_HR_READER_WRITES the prefix address).  BRISC: prefix and out addresses (and with GDN_HR_STAMPS the
// stamps address), items, the group's rectangle, its SPLIT cores' NoC x y, then per item head and part.  TRISC: items, the
// first value tile column this core owns.
//
// Variants (each define moves time, never a value; the default build has none of them):
//   * GDN_HR_FUSED_CARRY: row r + 1's decayed state is made in the acquires that make row r's new state, from the new state still
//     in DST: S_new x decay[r + 1] by the decay pass's SFPU multiply, on the fp32 value the pass would unpack from the carried
//     copy (the copy's pack and its UnpackToDestFp32 unpack are exact).  The carried copy (CB_SCARRY), its unpack and the decay
//     pass's acquires are gone.  CB_SNEW and CB_OUTS are then the one allocation (the served head's arrangement), and CB_SDECC
//     holds two decayed states (row r's is read while row r + 1's is packed).
//   * GDN_HR_READER_WRITES: NCRISC writes the prefix states on its own NoC once its reads are done (prefix_writes, which the kernel
//     calls after the reads signal), so the writer's barriers (the gather's, the gated rows') wait for none of them, the hubs are
//     signalled before the last states land, and NCRISC's closing barrier covers them before its next reads.
//   * GDN_HR_LEAN_GATES: the gates' five SFPU steps (sigmoid, add, softplus, product, exp) run two iterations on face 0 only
//     (VectorMode::None), where the served steps run GDN_ROW_SFPU iterations on faces 0 and 1 (four from five rows).  A gate tile
//     holds one value in every element, and what follows reads element [0][0] (beta: the pack to CB_STAT, then its scalar
//     broadcast) or the first SFPU vector (the decay's spread) only.  The face-0 call is the served one-row head's (GDN_ROW_SFPU 2):
//     the same instructions on the same values.
//   * GDN_HR_SENDER_GATES: the group's sender pushes its gates' tiles once its history and taps reads are issued, before the window's
//     reads, not after its whole issue loop; its compute then starts with its group's, and the o gather stops waiting for it.
//   * GDN_HR_RING: the conv history is the conv ring's three older slots (row 0 of each, oldest first), as the one-row head reads
//     them, not rows 0..2 of one history tensor; the host gives the three slots' addresses (the position's residue picks them),
//     so a verify pass and the one-row steps share the ring.  NCRISC's runtime args take the second and third slots' addresses
//     after the first's (the history's place), and every slot has the first's TensorAccessorArgs.  A slot's rows 0..1 of a face
//     column come in a 64-byte DRAM read into the staging (three pieces a face column: 36 pages of CB_HIST, not 24), and row 0
//     of each goes into the window in place, as rows 0..2 of the history tensor do: the same bytes at the same window rows.
//   * GDN_HR_STAMPS (study builds): NCRISC, BRISC and the unpack and pack threads write wall-clock stamps of their phases into 64
//     words each after the history staging in CB_HIST (head_rows.stamp_names names them; a thread's stamp waits for its Tensix
//     pipe to drain, so it marks work done, not work issued).  After the hub signals BRISC waits for the others' last stamp and
//     writes the 1,280 bytes to page head x SPLIT + part of the stamps tensor (dump_stamps).
#pragma once

#ifndef GDN_HEAD_ROWS
#error "GdnHeadRows takes its row count from the define GDN_HEAD_ROWS"
#endif
#if !defined(GDN_SPLIT) || (GDN_SPLIT != 2 && GDN_SPLIT != 4)
#error "GdnHeadRows runs a value head on two or four cores (GDN_SPLIT)"
#endif
#if !defined(GDN_ROW_OPS) || !defined(GDN_GATE_ROWS) || !defined(GDN_NORMS_RNE) || !defined(GDN_NORM_OWN)
#error "GdnHeadRows takes the served head's variants (GDN_ROW_OPS, GDN_GATE_ROWS, GDN_NORMS_PAIRED, GDN_NORMS_RNE, GDN_NORM_OWN)"
#endif

#include "block_common.hpp"

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"
#include "../../../ttnn/fused/kernels/row_mask.h"
#include "../../../ttnn/fused/kernels/zones.h"
#elif defined(COMPILE_FOR_TRISC)
#include "gdn_head.hpp"  // the served head's compute steps (gdn_head_compute::Kernel); its reader and writer are not compiled here
#endif

namespace pd_blocks {

namespace gdn_head_rows {
constexpr uint32_t ROWS = GDN_HEAD_ROWS;
#if defined(GDN_HR_FUSED_CARRY)
constexpr uint32_t CONV_OUT = 28;  // conv out (NP pages): the carried state's index, unused with the fused carry
#else
constexpr uint32_t CONV_OUT = 31;
#endif
constexpr uint32_t HEADS = 12, HT = 4, QKV_TILES = 12, HISTORY_ROWS = 3;
constexpr uint32_t SPLIT = GDN_SPLIT, NJ = HT / SPLIT, ST = HT * NJ;
constexpr uint32_t BF16_TILE = 2048, FP32_TILE = 4096, FACE_BYTES = 512, HALF_ROW = 32, FACE_ROWS = 16;
// The window: STRIDE rows a block, BH blocks in a face's 16 rows, BLOCKS (a top and a bottom half) a tile, NP tiles.
constexpr uint32_t STRIDE = ROWS + HISTORY_ROWS, BH = FACE_ROWS / STRIDE, BLOCKS = 2 * BH;
constexpr uint32_t NP = (QKV_TILES + BLOCKS - 1) / BLOCKS;
static_assert(ROWS >= 2 && ROWS <= 8, "2 to 8 rows");
static_assert(2 * GDN_ROW_SFPU >= ROWS, "the row-only SFPU steps cover rows 0 .. 2 GDN_ROW_SFPU - 1: every row");
// Byte offset of q/k/v tile t's block (its first row, left face column) in the window or in the conv's output tiles.
constexpr uint32_t block_offset(uint32_t t) {
    return (t / BLOCKS) * BF16_TILE + ((t % BLOCKS) / BH) * 2 * FACE_BYTES + ((t % BLOCKS) % BH) * STRIDE * HALF_ROW;
}
// CB_WIN's pages are a tile row's 32 bytes: page view(p, i) starts window tile p moved i rows down.  A view reads up to three
// rows past the last tile, so the buffer has four more pages.
constexpr uint32_t WIN_PAGE = HALF_ROW, WIN_PAGES = NP * (BF16_TILE / WIN_PAGE) + 4;
constexpr uint32_t view(uint32_t p, uint32_t i) { return p * (BF16_TILE / WIN_PAGE) + i; }
// The history's rows 0..2 of one face column come in a 128-byte DRAM read (rows 0..3, aligned), staged, then copied in place.
constexpr uint32_t HIST_PIECE = 128;
#if defined(GDN_HR_RING)
// GDN_HR_RING: a slot's rows 0..1 of a face column in a 64-byte DRAM read, three pieces (the slots, oldest first) a face column
constexpr uint32_t HIST_SLOT_PIECE = 64, HIST_BYTES = 2 * QKV_TILES * HISTORY_ROWS * HIST_SLOT_PIECE;
#else
constexpr uint32_t HIST_BYTES = 2 * QKV_TILES * HIST_PIECE;
#endif
#if defined(GDN_HR_STAMPS)
// The stamps: 64 words a RISC (slots: NCRISC 0, BRISC 1, unpack 2, math 3 (none: it has no CB pointers), pack 4) after the history
// staging in CB_HIST.  Word 0 is the RISC's start, word 63 its last stamp; a stamp is the wall clock's low word with bit 0 set
// (never zero).  head_rows.stamp_names has the same table.
constexpr uint32_t STAMP_WORDS = 64, STAMP_RISCS = 5, STAMP_BYTES = 4 * STAMP_WORDS * STAMP_RISCS;
constexpr uint32_t STAMP_OFFSET = HIST_BYTES, STAMP_END = 63;
// NCRISC's words (8 + r and 16 + r: GDN_HR_READER_WRITES' prefix slot r written and its state arrived)
constexpr uint32_t S_R_GATES = 1, S_R_INPUTS = 2, S_R_WINDOW = 3, S_R_SCALERS = 4, S_R_SMALL = 5, S_R_ITEM = 6, S_R_PREFIX0 = 8;
constexpr uint32_t S_R_OUTS0 = 16;
// BRISC's words (per row r: 8 + r its o row placed, 16 + r its state arrived, 24 + r its prefix slot's writes flushed)
constexpr uint32_t S_W_CONV = 1, S_W_QKV = 2, S_W_GATHER = 3, S_W_OUTG = 4, S_W_GATED = 5, S_W_OROW0 = 8, S_W_OUTS0 = 16;
constexpr uint32_t S_W_PREFIX0 = 24;
// the unpack and pack threads' words: per row r, 16 + 4 r + (0 the decayed state, 1 delta, 2 the new state, 3 the read-out)
constexpr uint32_t S_C_GATES = 1, S_C_CONV = 2, S_C_NORMS = 3, S_C_ROWS = 4, S_C_GATED = 5, S_C_ROW0 = 16;
inline uint32_t stamp_base = 0;  // zero on the math thread: no stamps
inline uint64_t stamp_dst = 0;   // BRISC: this core's page of the stamps tensor
FORCE_INLINE void stamp(uint32_t word) {
    if (stamp_base == 0) {
        return;
    }
#if defined(COMPILE_FOR_TRISC)
    ckernel::tensix_sync();  // the thread's issued work is done
#endif
    const uint32_t clock = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stamp_base)[word] = clock | 1u;
}
FORCE_INLINE void stamp_begin(uint32_t area, uint32_t slot) {
    stamp_base = area + 4 * STAMP_WORDS * slot;
    for (uint32_t k = 0; k < STAMP_WORDS; ++k) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stamp_base)[k] = 0;
    }
    stamp(0);
}
#define GDN_HR_STAMP(word) ::pd_blocks::gdn_head_rows::stamp(::pd_blocks::gdn_head_rows::word)
#define GDN_HR_STAMP_AT(word, k) ::pd_blocks::gdn_head_rows::stamp(::pd_blocks::gdn_head_rows::word + (k))
#else
#define GDN_HR_STAMP(word)
#define GDN_HR_STAMP_AT(word, k)
#endif
#if defined(COMPILE_FOR_NCRISC)
// eight stores an iteration (every count here is a multiple of eight)
inline void fill_words(uint32_t l1, uint32_t words, uint32_t value) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
    for (uint32_t k = 0; k < words; k += 8) {
        p[k] = value;
        p[k + 1] = value;
        p[k + 2] = value;
        p[k + 3] = value;
        p[k + 4] = value;
        p[k + 5] = value;
        p[k + 6] = value;
        p[k + 7] = value;
    }
}
#endif
}  // namespace gdn_head_rows

#if defined(COMPILE_FOR_TRISC)
namespace gdn_head_rows_compute {
using namespace ckernel;

template <uint32_t CB0>
struct Kernel : gdn_head_compute::Kernel<CB0> {
    using Base = gdn_head_compute::Kernel<CB0>;
    using Base::CB_AB, Base::CB_DTNA, Base::CB_STAT, Base::CB_BETA, Base::CB_DECAY, Base::CB_T, Base::CB_CONVSUM;
    using Base::CB_STATE, Base::CB_MASK, Base::CB_KROW, Base::CB_QROW, Base::CB_KCOL, Base::CB_QKV, Base::CB_SDEC, Base::CB_SDECC;
    using Base::CB_DELTAB, Base::CB_SNEW, Base::CB_OUTS, Base::CB_OO, Base::HT, Base::NJ;
    using Base::gdn_scale_row;  // GDN_SCALE's
    static constexpr uint32_t CB_WIN = CB0 + 1, CB_SCARRY = CB0 + 28, CB_QKVP = CB0 + gdn_head_rows::CONV_OUT;
    static constexpr uint32_t ROWS = gdn_head_rows::ROWS, NP = gdn_head_rows::NP, ST = Base::STATE_TILES;

#if defined(GDN_HR_LEAN_GATES)
    // The gates' SFPU steps (GDN_HR_LEAN_GATES): the served row-only steps (gdn_head.hpp's gdn_sigmoid_row, gdn_add_row,
    // gdn_softplus_row, gdn_mul_row, gdn_exp_row) with GATE_SFPU iterations on face 0 alone (VectorMode::None: the one call the
    // VectorMode::R steps make first, at the tile's start), where those run GDN_ROW_SFPU iterations on faces 0 and 1.
    using Base::F_ONE, Base::F_TWENTY;
    static constexpr int GATE_SFPU = 2;
    static ALWI void gate_sigmoid(uint32_t idst) {
        using namespace ckernel;
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid, (false, DST_ACCUM_MODE, GATE_SFPU), idst, VectorMode::None));
    }
    static ALWI void gate_add(uint32_t idst0, uint32_t idst1, uint32_t odst) {
        using namespace ckernel;
        MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary,
                               (APPROX, ckernel::BinaryOp::ADD, GATE_SFPU, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default), idst0, idst1,
                               odst, VectorMode::None)));
    }
    static ALWI void gate_softplus(uint32_t idst) {
        using namespace ckernel;
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_softplus, (APPROX, DST_ACCUM_MODE, GATE_SFPU), idst, VectorMode::None,
                             F_ONE, F_ONE, F_TWENTY));
    }
    static ALWI void gate_mul(uint32_t idst0, uint32_t idst1, uint32_t odst) {
        using namespace ckernel;
        MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul,
                               (APPROX, ckernel::BinaryOp::MUL, GATE_SFPU, DST_ACCUM_MODE), idst0, idst1, odst, VectorMode::None)));
    }
    static ALWI void gate_exp(uint32_t idst) {
        exp_tile<false, false, InputClamping::ClampToNegative, GATE_SFPU>(idst, VectorMode::None);
    }
#define GDN_HR_GATE(served, lean) lean
#else
#define GDN_HR_GATE(served, lean) Base::served
#endif

    // Every row's beta (bf16(sigmoid(b)) everywhere, fp32) and decay (exp(neg_exp_A * softplus(a + dt_bias)) everywhere, fp32):
    // gate_scalars' operations once a row, on the row's a/b tile pair (2 r, 2 r + 1), into page r of CB_BETA and CB_DECAY (with
    // GDN_HR_LEAN_GATES the SFPU steps on face 0 alone).
    static ALWI void gates_rows() {
        cb_wait_front(CB_AB, 2 * ROWS);
        cb_wait_front(CB_DTNA, 2);
        for (uint32_t r = 0; r < ROWS; ++r) {
            tile_regs_acquire();
            reconfig_data_format_srca(CB_AB);
            unary_bcast_init<BroadcastType::SCALAR>(CB_AB);
            unary_bcast<BroadcastType::SCALAR>(CB_AB, 2 * r + 1, 0);
            sigmoid_tile_init<false>();
            GDN_HR_GATE(gdn_sigmoid_row, gate_sigmoid)(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CB_STAT, 1);
            pack_reconfig_data_format(CB_STAT);
            pack_tile(0, CB_STAT);
            cb_push_back(CB_STAT, 1);
            tile_regs_release();

            cb_wait_front(CB_STAT, 1);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_STAT);
            unary_bcast_init<BroadcastType::SCALAR>(CB_STAT);
            unary_bcast<BroadcastType::SCALAR>(CB_STAT, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CB_BETA, 1);
            pack_reconfig_data_format(CB_BETA);
            pack_tile(0, CB_BETA);
            cb_push_back(CB_BETA, 1);
            tile_regs_release();
            cb_pop_front(CB_STAT, 1);

            tile_regs_acquire();
            reconfig_data_format_srca(CB_AB);
            unary_bcast_init<BroadcastType::SCALAR>(CB_AB);
            unary_bcast<BroadcastType::SCALAR>(CB_AB, 2 * r, 0);
            reconfig_data_format_srca(CB_DTNA);
            copy_init(CB_DTNA);
            copy_tile(CB_DTNA, 0, 1);
            add_binary_tile_init();
            GDN_HR_GATE(gdn_add_row, gate_add)(0, 1, 0);
            softplus_tile_init();
            GDN_HR_GATE(gdn_softplus_row, gate_softplus)(0);
            copy_tile(CB_DTNA, 1, 1);
            mul_binary_tile_init();
            GDN_HR_GATE(gdn_mul_row, gate_mul)(0, 1, 0);
            exp_tile_init<false>();
            GDN_HR_GATE(gdn_exp_row, gate_exp)(0);
            Base::gdn_spread_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CB_DECAY, 1);
            pack_reconfig_data_format(CB_DECAY);
            pack_tile(0, CB_DECAY);
            cb_push_back(CB_DECAY, 1);
            tile_regs_release();
        }
        cb_pop_front(CB_AB, 2 * ROWS);
        cb_pop_front(CB_DTNA, 2);
    }
#undef GDN_HR_GATE

    // conv[t] rows 0..R-1 = silu(bf16(sum_i window[r + i] * tap_i)) for the 12 q/k/v tiles, NP window tiles: conv_silu_packed's
    // operations with its four operands the window tile seen 0..3 rows down.
    static ALWI void conv_rows() {
        cb_wait_front(CB_WIN, gdn_head_rows::WIN_PAGES);
        cb_wait_front(CB_T, 4 * NP);
        for (uint32_t p = 0; p < NP; ++p) {
            tile_regs_acquire();
            reconfig_data_format(CB_WIN, CB_T);
            mul_tiles_init(CB_WIN, CB_T);
            for (uint32_t tap = 0; tap < 3; ++tap) {
                mul_tiles(CB_WIN, CB_T, gdn_head_rows::view(p, tap), 4 * p + tap, 0);
            }
            mul_tiles_init(CB_WIN, CB_T);
            mul_tiles(CB_WIN, CB_T, gdn_head_rows::view(p, 3), 4 * p + 3, 0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CB_CONVSUM, 1);
            pack_reconfig_data_format(CB_CONVSUM);
            pack_tile(0, CB_CONVSUM);
            cb_push_back(CB_CONVSUM, 1);
            tile_regs_release();

            cb_wait_front(CB_CONVSUM, 1);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_CONVSUM);
            copy_init(CB_CONVSUM);
            copy_tile(CB_CONVSUM, 0, 0);
            silu_tile_init();
            silu_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CB_QKVP, 1);
            pack_reconfig_data_format(CB_QKVP);
            pack_tile(0, CB_QKVP);
            cb_push_back(CB_QKVP, 1);
            tile_regs_release();
            cb_pop_front(CB_CONVSUM, 1);
        }
        cb_pop_front(CB_WIN, gdn_head_rows::WIN_PAGES);
        cb_pop_front(CB_T, 4 * NP);
    }

    // Row r of the delta-rule update and its read-out: recurrence_merged's operations with the row's decay (CB_DECAY page r), beta
    // (CB_BETA page r) and mask (CB_MASK page r, one-hot row r), the state from CB_STATE (row 0) or CB_SCARRY, the new state
    // packed to CB_SNEW (the read-out's operand) and CB_SCARRY (the next row's state; the writer's prefix slot r through CB_OUTS).
    // k's transposes (all rows) run once, on row 0.  The read-out's row r goes to CB_OO with the rest of its tile.
    static ALWI void recurrence_row(uint32_t r, uint32_t j0) {
        const uint32_t src = r == 0 ? CB_STATE : CB_SCARRY;
        cb_wait_front(src, ST);
        cb_wait_front(CB_DECAY, ROWS);
        cb_wait_front(CB_BETA, ROWS);
        cb_wait_front(CB_MASK, ROWS);
        cb_wait_front(CB_KROW, HT);
        cb_wait_front(CB_QROW, HT);
        cb_wait_front(CB_QKV, HT);  // v

        reconfig_data_format_srca(src);
        copy_init(src);
        mul_binary_tile_init();
        pack_reconfig_data_format(CB_SDEC);
        cb_reserve_back(CB_SDEC, ST);
        cb_reserve_back(CB_SDECC, ST);
        for (uint32_t t = 0; t < ST; t += 3) {
            const uint32_t n = ST - t < 3 ? ST - t : 3;
            tile_regs_acquire();
            copy_tile(CB_DECAY, r, 3);
            for (uint32_t k = 0; k < n; ++k) {
                copy_tile(src, t + k, k);
                mul_binary_tile(k, 3, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) {
                pack_tile(k, CB_SDEC);
            }
            for (uint32_t k = 0; k < n; ++k) {
                pack_tile(k, CB_SDECC);
            }
            tile_regs_release();
        }
        cb_push_back(CB_SDEC, ST);
        cb_push_back(CB_SDECC, ST);
        cb_pop_front(src, ST);
        GDN_HR_STAMP_AT(S_C_ROW0, 4 * r);

        if (r == 0) {
            reconfig_data_format_srca(CB_KROW);
            transpose_init(CB_KROW);
            pack_reconfig_data_format(CB_KCOL);
            cb_reserve_back(CB_KCOL, HT);
            tile_regs_acquire();
            for (uint32_t i = 0; i < HT; ++i) {
                transpose_tile(CB_KROW, i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < HT; ++i) {
                pack_tile(i, CB_KCOL);
            }
            tile_regs_release();
            cb_push_back(CB_KCOL, HT);
        }

        cb_wait_front(CB_SDEC, ST);
        cb_wait_front(CB_SDECC, ST);
        constexpr uint32_t C = NJ < 2 ? NJ : 2;  // value tiles an acquire: k^T S_dec in DST 0..C-1, v and the delta in C..2C-1
        pack_reconfig_data_format(CB_DELTAB);
        cb_reserve_back(CB_DELTAB, NJ);
        for (uint32_t j1 = 0; j1 < NJ; j1 += C) {
            tile_regs_acquire();
            reconfig_data_format<SrcOrder::Reverse>(CB_KROW, CB_SDEC);
            matmul_init(CB_KROW, CB_SDEC);
            for (uint32_t c = 0; c < C; ++c) {
                for (uint32_t i = 0; i < HT; ++i) {
                    matmul_tiles(CB_KROW, CB_SDEC, i, i * NJ + j1 + c, c);
                }
            }
            reconfig_data_format_srca(CB_QKV);
            copy_init(CB_QKV);
            for (uint32_t c = 0; c < C; ++c) {
                copy_tile(CB_QKV, j0 + j1 + c, C + c);
            }
            sub_binary_tile_init();
            for (uint32_t c = 0; c < C; ++c) {
                sub_binary_tile(C + c, c, C + c);
            }
            reconfig_data_format_srca(CB_MASK);
            copy_init(CB_MASK);
            copy_tile(CB_MASK, r, 0);
            mul_binary_tile_init();
            for (uint32_t c = 0; c < C; ++c) {
                mul_binary_tile(C + c, 0, C + c);
            }
            reconfig_data_format_srca(CB_BETA);
            copy_init(CB_BETA);
            copy_tile(CB_BETA, r, 0);
            for (uint32_t c = 0; c < C; ++c) {
                mul_binary_tile(C + c, 0, C + c);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < C; ++c) {
                pack_tile(C + c, CB_DELTAB);
            }
            tile_regs_release();
        }
        cb_push_back(CB_DELTAB, NJ);
        GDN_HR_STAMP_AT(S_C_ROW0, 4 * r + 1);

        cb_wait_front(CB_KCOL, HT);
        cb_wait_front(CB_DELTAB, NJ);
        cb_reserve_back(CB_OUTS, ST);  // the writer has drained the prefix state two rows back
        cb_reserve_back(CB_SNEW, ST);
        cb_reserve_back(CB_SCARRY, ST);
        pack_reconfig_data_format(CB_SNEW);
        constexpr uint32_t IPA = 4 / NJ;  // key tiles an acquire: IPA x NJ = 4 DST tiles
        for (uint32_t i1 = 0; i1 < HT; i1 += IPA) {
            tile_regs_acquire();
            reconfig_data_format_srca(CB_SDECC);
            copy_init(CB_SDECC);
            for (uint32_t ii = 0; ii < IPA; ++ii) {
                for (uint32_t j = 0; j < NJ; ++j) {
                    copy_tile(CB_SDECC, (i1 + ii) * NJ + j, ii * NJ + j);
                }
            }
            reconfig_data_format<SrcOrder::Reverse>(CB_KCOL, CB_DELTAB);
            matmul_init(CB_KCOL, CB_DELTAB);
            for (uint32_t ii = 0; ii < IPA; ++ii) {
                for (uint32_t j = 0; j < NJ; ++j) {
                    matmul_tiles(CB_KCOL, CB_DELTAB, i1 + ii, j, ii * NJ + j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < IPA * NJ; ++k) {
                pack_tile(k, CB_SNEW);
            }
            for (uint32_t k = 0; k < IPA * NJ; ++k) {
                pack_tile(k, CB_SCARRY);
            }
            tile_regs_release();
        }
        cb_push_back(CB_SNEW, ST);
        cb_push_back(CB_SCARRY, ST);
        cb_push_back(CB_OUTS, ST);  // the same bytes as CB_SCARRY's page: prefix slot r to the writer
        cb_pop_front(CB_SDEC, ST);
        cb_pop_front(CB_SDECC, ST);
        cb_pop_front(CB_DELTAB, NJ);
        GDN_HR_STAMP_AT(S_C_ROW0, 4 * r + 2);

        cb_wait_front(CB_SNEW, ST);
        reconfig_data_format<SrcOrder::Reverse>(CB_QROW, CB_SNEW);
        matmul_init(CB_QROW, CB_SNEW);
        pack_reconfig_data_format(CB_OO);
        tile_regs_acquire();
        for (uint32_t j = 0; j < NJ; ++j) {
            for (uint32_t i = 0; i < HT; ++i) {
                matmul_tiles(CB_QROW, CB_SNEW, i, i * NJ + j, j);
            }
        }
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < NJ; ++j) {
            GDN_SCALE(j);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(CB_OO, NJ);
        for (uint32_t j = 0; j < NJ; ++j) {
            pack_tile(j, CB_OO);
        }
        cb_push_back(CB_OO, NJ);
        tile_regs_release();
        cb_pop_front(CB_SNEW, ST);
        GDN_HR_STAMP_AT(S_C_ROW0, 4 * r + 3);
    }

    // After the last row: what the rows shared, and the last new state (the writer drains it through CB_OUTS).
    static ALWI void rows_done() {
        cb_pop_front(CB_QKV, HT);
        cb_pop_front(CB_KROW, HT);
        cb_pop_front(CB_QROW, HT);
        cb_pop_front(CB_KCOL, HT);
        cb_pop_front(CB_BETA, ROWS);
        cb_pop_front(CB_DECAY, ROWS);
        cb_wait_front(CB_SCARRY, ST);
        cb_pop_front(CB_SCARRY, ST);
    }

#if defined(GDN_HR_FUSED_CARRY)
    // Row r with row r + 1's decay fused in (GDN_HR_FUSED_CARRY): recurrence_row's operations on every element, grouped
    // differently.  Row 0 decays CB_STATE as recurrence_row does.  Row r's outer product runs two state tiles an acquire: the
    // decayed copy plus k^T delta in DST 0 and 1 (S_new, packed to CB_SNEW: the read-out's operand and, through CB_OUTS, prefix
    // slot r), decay[r + 1] in DST 3, then S_new x decay[r + 1] into DST 2 and 3 by the decay pass's SFPU multiply, packed to
    // CB_SDEC and CB_SDECC for row r + 1.  The pass would multiply the same fp32 S_new, unpacked from its exact copy.
    static ALWI void recurrence_row_fused(uint32_t r, uint32_t j0) {
        const bool last = r + 1 == ROWS;
        cb_wait_front(CB_DECAY, ROWS);
        cb_wait_front(CB_BETA, ROWS);
        cb_wait_front(CB_MASK, ROWS);
        cb_wait_front(CB_KROW, HT);
        cb_wait_front(CB_QROW, HT);
        cb_wait_front(CB_QKV, HT);  // v

        if (r == 0) {
            cb_wait_front(CB_STATE, ST);
            reconfig_data_format_srca(CB_STATE);
            copy_init(CB_STATE);
            mul_binary_tile_init();
            pack_reconfig_data_format(CB_SDEC);
            cb_reserve_back(CB_SDEC, ST);
            cb_reserve_back(CB_SDECC, ST);
            for (uint32_t t = 0; t < ST; t += 3) {
                const uint32_t n = ST - t < 3 ? ST - t : 3;
                tile_regs_acquire();
                copy_tile(CB_DECAY, 0, 3);
                for (uint32_t k = 0; k < n; ++k) {
                    copy_tile(CB_STATE, t + k, k);
                    mul_binary_tile(k, 3, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < n; ++k) {
                    pack_tile(k, CB_SDEC);
                }
                for (uint32_t k = 0; k < n; ++k) {
                    pack_tile(k, CB_SDECC);
                }
                tile_regs_release();
            }
            cb_push_back(CB_SDEC, ST);
            cb_push_back(CB_SDECC, ST);
            cb_pop_front(CB_STATE, ST);

            reconfig_data_format_srca(CB_KROW);
            transpose_init(CB_KROW);
            pack_reconfig_data_format(CB_KCOL);
            cb_reserve_back(CB_KCOL, HT);
            tile_regs_acquire();
            for (uint32_t i = 0; i < HT; ++i) {
                transpose_tile(CB_KROW, i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < HT; ++i) {
                pack_tile(i, CB_KCOL);
            }
            tile_regs_release();
            cb_push_back(CB_KCOL, HT);
        }
        GDN_HR_STAMP_AT(S_C_ROW0, 4 * r);

        cb_wait_front(CB_SDEC, ST);
        constexpr uint32_t C = NJ < 2 ? NJ : 2;  // value tiles an acquire: k^T S_dec in DST 0..C-1, v and the delta in C..2C-1
        pack_reconfig_data_format(CB_DELTAB);
        cb_reserve_back(CB_DELTAB, NJ);
        for (uint32_t j1 = 0; j1 < NJ; j1 += C) {
            tile_regs_acquire();
            reconfig_data_format<SrcOrder::Reverse>(CB_KROW, CB_SDEC);
            matmul_init(CB_KROW, CB_SDEC);
            for (uint32_t c = 0; c < C; ++c) {
                for (uint32_t i = 0; i < HT; ++i) {
                    matmul_tiles(CB_KROW, CB_SDEC, i, i * NJ + j1 + c, c);
                }
            }
            reconfig_data_format_srca(CB_QKV);
            copy_init(CB_QKV);
            for (uint32_t c = 0; c < C; ++c) {
                copy_tile(CB_QKV, j0 + j1 + c, C + c);
            }
            sub_binary_tile_init();
            for (uint32_t c = 0; c < C; ++c) {
                sub_binary_tile(C + c, c, C + c);
            }
            reconfig_data_format_srca(CB_MASK);
            copy_init(CB_MASK);
            copy_tile(CB_MASK, r, 0);
            mul_binary_tile_init();
            for (uint32_t c = 0; c < C; ++c) {
                mul_binary_tile(C + c, 0, C + c);
            }
            reconfig_data_format_srca(CB_BETA);
            copy_init(CB_BETA);
            copy_tile(CB_BETA, r, 0);
            for (uint32_t c = 0; c < C; ++c) {
                mul_binary_tile(C + c, 0, C + c);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < C; ++c) {
                pack_tile(C + c, CB_DELTAB);
            }
            tile_regs_release();
        }
        cb_push_back(CB_DELTAB, NJ);
        cb_pop_front(CB_SDEC, ST);  // its last use: the next row's decayed state is packed in its place
        GDN_HR_STAMP_AT(S_C_ROW0, 4 * r + 1);

        cb_wait_front(CB_SDECC, ST);
        cb_wait_front(CB_KCOL, HT);
        cb_wait_front(CB_DELTAB, NJ);
        cb_reserve_back(CB_OUTS, ST);  // the writer has drained this slot's prefix state (CB_SNEW's bytes)
        cb_reserve_back(CB_SNEW, ST);
        if (!last) {
            cb_reserve_back(CB_SDEC, ST);
            cb_reserve_back(CB_SDECC, ST);  // two deep: this row's is still being read
        }
        pack_reconfig_data_format(CB_SNEW);
        for (uint32_t t = 0; t < ST; t += 2) {
            tile_regs_acquire();
            reconfig_data_format_srca(CB_SDECC);
            copy_init(CB_SDECC);
            copy_tile(CB_SDECC, t, 0);
            copy_tile(CB_SDECC, t + 1, 1);
            if (!last) {
                copy_tile(CB_DECAY, r + 1, 3);
            }
            reconfig_data_format<SrcOrder::Reverse>(CB_KCOL, CB_DELTAB);
            matmul_init(CB_KCOL, CB_DELTAB);
            matmul_tiles(CB_KCOL, CB_DELTAB, t / NJ, t % NJ, 0);
            matmul_tiles(CB_KCOL, CB_DELTAB, (t + 1) / NJ, (t + 1) % NJ, 1);
            if (!last) {
                mul_binary_tile_init();
                mul_binary_tile(0, 3, 2);
                mul_binary_tile(1, 3, 3);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_SNEW);
            pack_tile(1, CB_SNEW);
            if (!last) {
                pack_tile(2, CB_SDEC);
                pack_tile(3, CB_SDEC);
                pack_tile(2, CB_SDECC);
                pack_tile(3, CB_SDECC);
            }
            tile_regs_release();
        }
        cb_push_back(CB_SNEW, ST);
        cb_push_back(CB_OUTS, ST);  // the same bytes as CB_SNEW's: prefix slot r to the writer, read beside the read-out
        if (!last) {
            cb_push_back(CB_SDEC, ST);
            cb_push_back(CB_SDECC, ST);
        }
        cb_pop_front(CB_SDECC, ST);
        cb_pop_front(CB_DELTAB, NJ);
        GDN_HR_STAMP_AT(S_C_ROW0, 4 * r + 2);

        cb_wait_front(CB_SNEW, ST);
        reconfig_data_format<SrcOrder::Reverse>(CB_QROW, CB_SNEW);
        matmul_init(CB_QROW, CB_SNEW);
        pack_reconfig_data_format(CB_OO);
        tile_regs_acquire();
        for (uint32_t j = 0; j < NJ; ++j) {
            for (uint32_t i = 0; i < HT; ++i) {
                matmul_tiles(CB_QROW, CB_SNEW, i, i * NJ + j, j);
            }
        }
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < NJ; ++j) {
            GDN_SCALE(j);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(CB_OO, NJ);
        for (uint32_t j = 0; j < NJ; ++j) {
            pack_tile(j, CB_OO);
        }
        cb_push_back(CB_OO, NJ);
        tile_regs_release();
        cb_pop_front(CB_SNEW, ST);
        GDN_HR_STAMP_AT(S_C_ROW0, 4 * r + 3);
    }

    static ALWI void rows_done_fused() {
        cb_pop_front(CB_QKV, HT);
        cb_pop_front(CB_KROW, HT);
        cb_pop_front(CB_QROW, HT);
        cb_pop_front(CB_KCOL, HT);
        cb_pop_front(CB_BETA, ROWS);
        cb_pop_front(CB_DECAY, ROWS);
    }
#endif
};
}  // namespace gdn_head_rows_compute
#endif

struct GdnHeadRows {
    template <uint32_t cb0_, uint32_t sem0_>
    struct ReaderCTArgs {
        static constexpr uint32_t cb0 = cb0_, sem0 = sem0_;
    };
    template <uint32_t cb0_, uint32_t gsem_>
    struct WriterCTArgs {
        static constexpr uint32_t cb0 = cb0_, gsem = gsem_;
    };
    template <uint32_t cb0_>
    struct ComputeCTArgs {
        static constexpr uint32_t cb0 = cb0_;
    };

    template <typename CT, bool IsActiveCore>
    class Op {
    public:
        FORCE_INLINE void operator()(Args args) {
            if constexpr (IsActiveCore) {
                run(args);
            }
        }

    private:
#if defined(COMPILE_FOR_NCRISC)
        static FORCE_INLINE void run(Args args) {
            using namespace gdn_head_rows;

            constexpr uint32_t CB_HIST = CT::cb0 + 0, CB_WIN = CT::cb0 + 1, CB_T = CT::cb0 + 2, CB_Z = CT::cb0 + 3, CB_AB = CT::cb0 + 4;
            constexpr uint32_t CB_DTNA = CT::cb0 + 5, CB_W = CT::cb0 + 6, CB_STATE = CT::cb0 + 7, CB_MASK = CT::cb0 + 8;
            constexpr uint32_t CB_SCALER = CT::cb0 + 9, SEM_READY = CT::sem0, SEM_VALID = CT::sem0 + 1;
            constexpr uint32_t K_TILE0 = 16, V_TILE0 = 32, Z_TILE0 = 80, A_TILE = 128, B_TILE = 129;
            // NoC read transaction ids: the history and the taps (DRAM), the window's rows, the small tiles and the state, the gates
            constexpr uint32_t TRID_HIST = 1, TRID_WIN = 2, TRID_SMALL = 3, TRID_GATES = 4;
            static_assert(get_compile_time_arg_val(0) == ROWS, "the host's rows are the define's");
            uint32_t arg = 0;
            const uint32_t p_addr = args[arg++];
            const uint32_t hist_addr = args[arg++];
#if defined(GDN_HR_RING)
            const uint32_t hist1_addr = args[arg++];  // the second and third older ring slots (hist_addr: the oldest)
            const uint32_t hist2_addr = args[arg++];
#endif
            const uint32_t taps_addr = args[arg++];
            const uint32_t dtna_addr = args[arg++];
            const uint32_t w_addr = args[arg++];
            const uint32_t state_addr = args[arg++];
            const uint32_t items = args[arg++];
            const uint32_t receivers = args[arg++];
            const uint32_t x0 = args[arg++];
            const uint32_t y0 = args[arg++];
            const uint32_t x1 = args[arg++];
            const uint32_t y1 = args[arg++];
            const uint32_t sx = args[arg++];
            const uint32_t sy = args[arg++];
            const uint32_t role = args[arg++];
#if defined(GDN_HR_QKV_OUT)
#if !defined(GDN_HR_RING) || defined(GDN_HR_READER_WRITES)
#error "GDN_HR_QKV_OUT: the q|k|v tensor has the ring slots' layout (GDN_HR_RING), and the reader's prefix writes count no such arg"
#endif
            const uint32_t qkv_addr = args[arg++];  // the rows' q|k|v for the commit: a DRAM tile tensor of the ring slots' layout
#endif

            constexpr auto p_args = TensorAccessorArgs<1>();
            constexpr auto hist_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
            constexpr auto taps_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
            constexpr auto dtna_args = TensorAccessorArgs<taps_args.next_compile_time_args_offset()>();
            constexpr auto w_args = TensorAccessorArgs<dtna_args.next_compile_time_args_offset()>();
            constexpr auto state_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
            const auto p = TensorAccessor(p_args, p_addr);
            const auto hist = TensorAccessor(hist_args, hist_addr);
#if defined(GDN_HR_RING)
            const auto hist1 = TensorAccessor(hist_args, hist1_addr);
            const auto hist2 = TensorAccessor(hist_args, hist2_addr);
#endif
#if defined(GDN_HR_QKV_OUT)
            const auto qkv = TensorAccessor(hist_args, qkv_addr);
#endif
            const auto taps = TensorAccessor(taps_args, taps_addr);
            const auto dtna = TensorAccessor(dtna_args, dtna_addr);
            const auto w = TensorAccessor(w_args, w_addr);
            const auto state = TensorAccessor(state_args, state_addr);

            const bool receiver = role != 0;
#if defined(GDN_HR_STAMPS)
            stamp_begin(get_write_ptr(CB_HIST) + STAMP_OFFSET, 0);
#endif
            volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_READY));
            volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_VALID));
            const uint32_t valid_addr = get_semaphore(SEM_VALID);
            auto mcast = [&](uint32_t l1, uint32_t bytes) {
                noc_async_write_multicast(l1, get_noc_multicast_addr(x0, y0, x1, y1, l1), bytes, receivers);
            };
            auto mcast_count = [&](uint32_t count) {
                // the data and the count share the NoC, VC and command buffer, so the count lands after the data
                noc_async_writes_flushed();
                *valid = count;
                noc_semaphore_set_multicast(valid_addr, get_noc_multicast_addr(x0, y0, x1, y1, valid_addr), receivers);
            };

            // The norm weights (read with the first item's small tiles) and the reduce scalers (filled in pieces inside the waits:
            // the compute needs them from the l2 norms on).
            cb_reserve_back(CB_W, HT);
            const uint32_t w_l1 = get_write_ptr(CB_W);
            cb_reserve_back(CB_SCALER, 2);
            const uint32_t scaler_l1 = get_write_ptr(CB_SCALER);
            constexpr uint32_t SCALER_WORDS = 2 * FP32_TILE / 4, SCALER_PIECE = 64;
            uint32_t scaler_filled = 0;
            auto fill_scalers_piece = [&]() {
                if (scaler_filled < SCALER_WORDS) {  // 1.0 for the sums, 1/128 for the means
                    fill_words(scaler_l1 + 4 * scaler_filled, SCALER_PIECE, scaler_filled < FP32_TILE / 4 ? 0x3F800000u : 0x3C000000u);
                    scaler_filled += SCALER_PIECE;
                }
            };
            auto fill_scalers_rest = [&]() {
                while (scaler_filled < SCALER_WORDS) {
                    fill_scalers_piece();
                }
                cb_push_back(CB_SCALER, 2);
            };

            for (uint32_t item = 0; item < items; ++item) {
                FUSED_ZONE("fz_ghr_r_item");
                const uint32_t head = args[arg++];
                const uint32_t part = args[arg++];
                const uint32_t qk_head = head / 3;
                uint32_t ids[QKV_TILES];
                for (uint32_t c = 0; c < HT; ++c) {
                    ids[c] = qk_head * HT + c;
                    ids[HT + c] = K_TILE0 + qk_head * HT + c;
                    ids[2 * HT + c] = V_TILE0 + head * HT + c;
                }

                noc_async_write_barrier();  // the previous item's multicasts have left the buffers
                cb_reserve_back(CB_WIN, WIN_PAGES);
                cb_reserve_back(CB_T, 4 * NP);
                cb_reserve_back(CB_Z, HT);
                cb_reserve_back(CB_AB, 2 * ROWS);
                cb_reserve_back(CB_DTNA, 2);
                cb_reserve_back(CB_STATE, ST);
                const uint32_t hist_l1 = get_write_ptr(CB_HIST);
                const uint32_t win_l1 = get_write_ptr(CB_WIN);
                const uint32_t t_l1 = get_write_ptr(CB_T);
                const uint32_t z_l1 = get_write_ptr(CB_Z);
                const uint32_t ab_l1 = get_write_ptr(CB_AB);
                const uint32_t dtna_l1 = get_write_ptr(CB_DTNA);
                const uint32_t state_l1 = get_write_ptr(CB_STATE);

                // the gates' tiles first, on every core: the a and b tiles in pair 0, the head's dt_bias and neg_exp_A
                noc_async_read_set_trid(TRID_GATES);
                noc_async_read_page(A_TILE, p, ab_l1);
                noc_async_read_page(B_TILE, p, ab_l1 + BF16_TILE);
                noc_async_read_page(head, dtna, dtna_l1);
                noc_async_read_page(HEADS + head, dtna, dtna_l1 + FP32_TILE);
                noc_async_read_set_trid(0);
                bool gates_pushed = false;
                auto push_gates = [&]() {
                    // element (r, head) of the a and b tiles -> element [0][0] of pair r (the compute broadcasts it); pair 0 last,
                    // since its tiles are the source
                    invalidate_l1_cache();  // the NoC wrote them
                    volatile tt_l1_ptr uint16_t* a = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ab_l1);
                    volatile tt_l1_ptr uint16_t* b = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ab_l1 + BF16_TILE);
                    for (uint32_t r = ROWS - 1; r > 0; --r) {
                        const uint32_t src = fused_rows::face_element(r, head);
                        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ab_l1 + 2 * r * BF16_TILE)[0] = a[src];
                        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ab_l1 + (2 * r + 1) * BF16_TILE)[0] = b[src];
                    }
                    const uint32_t src = fused_rows::face_element(0, head);
                    a[0] = a[src];
                    b[0] = b[src];
                    cb_push_back(CB_AB, 2 * ROWS);
                    cb_push_back(CB_DTNA, 2);
                    gates_pushed = true;
                    GDN_HR_STAMP(S_R_GATES);
                };
                auto read_state = [&]() {
                    for (uint32_t t = 0; t < ST; ++t) {
                        // key tile t / NJ, value column part * NJ + t % NJ of the head's 4 x 4 tiles
                        noc_async_read_page(head * HT * HT + (t / NJ) * HT + part * NJ + t % NJ, state, state_l1 + t * FP32_TILE);
                    }
                };
                auto finish_item = [&]() {
                    if (item == 0) {
                        cb_push_back(CB_W, HT);
                        // the rows' one-hot masks (bf16, 1.0 on row r): zeros from MEM_ZEROS, then the row's 32 elements
                        cb_reserve_back(CB_MASK, ROWS);
                        const uint32_t mask_l1 = get_write_ptr(CB_MASK);
                        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
                        for (uint32_t k = 0; k < ROWS * BF16_TILE / MEM_ZEROS_SIZE; ++k) {
                            noc_async_read(zeros, mask_l1 + k * MEM_ZEROS_SIZE, MEM_ZEROS_SIZE);
                        }
                        noc_async_read_barrier();
                        for (uint32_t r = 0; r < ROWS; ++r) {
                            volatile tt_l1_ptr uint16_t* e = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(mask_l1 + r * BF16_TILE);
                            const uint32_t left = fused_rows::face_element(r, 0);
                            for (uint32_t c = 0; c < 16; ++c) {
                                e[left + c] = 0x3F80;
                                e[left + fused_rows::FACE_ELEMS + c] = 0x3F80;
                            }
                        }
                        cb_push_back(CB_MASK, ROWS);
                    }
                    noc_async_read_barrier();
                    cb_push_back(CB_Z, HT);
                    cb_push_back(CB_STATE, ST);
                    GDN_HR_STAMP(S_R_ITEM);
                };

                if (receiver) {
                    noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(SEM_READY)), 1);
                    noc_async_read_barrier_with_trid(TRID_GATES);
                    push_gates();
                    while (true) {  // noc_semaphore_wait_min for the conv's inputs, the scalers filled meanwhile
                        invalidate_l1_cache();
                        if (*valid >= 1) {
                            break;
                        }
                        if (item == 0) {
                            fill_scalers_piece();
                        }
                    }
                    GDN_HR_STAMP(S_R_INPUTS);
                    cb_push_back(CB_WIN, WIN_PAGES);
                    cb_push_back(CB_T, 4 * NP);
                    GDN_HR_STAMP(S_R_WINDOW);
                    noc_async_read_set_trid(TRID_SMALL);
                    read_state();  // after the conv's inputs: the recurrence needs it two phases later
                    noc_async_read_set_trid(0);
                    if (item == 0) {
                        fill_scalers_rest();
                        GDN_HR_STAMP(S_R_SCALERS);
                    }
                    noc_semaphore_wait_min(valid, 2);
                    noc_semaphore_set(valid, 0);
                    GDN_HR_STAMP(S_R_SMALL);
                    finish_item();
                    continue;
                }

                // The sender: the taps' packed tiles and the history's rows (DRAM), the projection's rows straight into the window
                // (L1), then the small tiles and the state; the history goes into the window once its reads are in.
                noc_async_read_set_trid(TRID_HIST);
                for (uint32_t k = 0; k < 4 * NP; ++k) {
                    noc_async_read_page(4 * NP * head + k, taps, t_l1 + k * BF16_TILE);
                }
                for (uint32_t t = 0; t < QKV_TILES; ++t) {
                    for (uint32_t s = 0; s < 2; ++s) {
#if defined(GDN_HR_RING)
                        const uint32_t at = hist_l1 + (2 * t + s) * HISTORY_ROWS * HIST_SLOT_PIECE;
                        noc_async_read(hist.get_noc_addr(ids[t], s * FACE_BYTES), at, HIST_SLOT_PIECE);
                        noc_async_read(hist1.get_noc_addr(ids[t], s * FACE_BYTES), at + HIST_SLOT_PIECE, HIST_SLOT_PIECE);
                        noc_async_read(hist2.get_noc_addr(ids[t], s * FACE_BYTES), at + 2 * HIST_SLOT_PIECE, HIST_SLOT_PIECE);
#else
                        noc_async_read(hist.get_noc_addr(ids[t], s * FACE_BYTES), hist_l1 + (2 * t + s) * HIST_PIECE, HIST_PIECE);
#endif
                    }
                }
#if defined(GDN_HR_SENDER_GATES)
                // the gates' tiles (read first) are in by now, or nearly: the compute starts on them before the window's reads go
                // out, as on the group's other cores
                noc_async_read_barrier_with_trid(TRID_GATES);
                push_gates();
#endif
                noc_async_read_set_trid(TRID_WIN);
                for (uint32_t t = 0; t < QKV_TILES; ++t) {
                    for (uint32_t s = 0; s < 2; ++s) {  // projection rows 0..R-1 -> window rows 3..R+2 of the block
                        noc_async_read(p.get_noc_addr(ids[t], s * FACE_BYTES),
                                       win_l1 + block_offset(t) + s * FACE_BYTES + HISTORY_ROWS * HALF_ROW, ROWS * HALF_ROW);
                    }
                }
                noc_async_read_set_trid(TRID_SMALL);
                for (uint32_t c = 0; c < HT; ++c) {
                    noc_async_read_page(Z_TILE0 + head * HT + c, p, z_l1 + c * BF16_TILE);
                }
                read_state();
                if (item == 0) {
                    for (uint32_t c = 0; c < HT; ++c) {
                        noc_async_read_page(c, w, w_l1 + c * BF16_TILE);
                    }
                }
                noc_async_read_set_trid(0);
                while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, TRID_HIST)) {
                    if (!gates_pushed && ncrisc_noc_read_with_transaction_id_flushed(noc_index, TRID_GATES)) {
                        push_gates();
                    } else if (item == 0) {
                        fill_scalers_piece();
                    }
                }
                GDN_HR_STAMP(S_R_INPUTS);
                noc_async_read_set_trid(TRID_WIN);
                for (uint32_t t = 0; t < QKV_TILES; ++t) {
                    for (uint32_t s = 0; s < 2; ++s) {  // history rows 0..2 -> window rows 0..2 of the block
#if defined(GDN_HR_RING)
                        for (uint32_t k = 0; k < HISTORY_ROWS; ++k) {  // slot k's row 0 -> window row k
                            noc_async_read(get_noc_addr(hist_l1 + ((2 * t + s) * HISTORY_ROWS + k) * HIST_SLOT_PIECE),
                                           win_l1 + block_offset(t) + s * FACE_BYTES + k * HALF_ROW, HALF_ROW);
                        }
#else
                        noc_async_read(get_noc_addr(hist_l1 + (2 * t + s) * HIST_PIECE), win_l1 + block_offset(t) + s * FACE_BYTES,
                                       HISTORY_ROWS * HALF_ROW);
#endif
                    }
                }
                noc_async_read_set_trid(0);
                if (!gates_pushed) {
                    noc_async_read_barrier_with_trid(TRID_GATES);
                    push_gates();
                }
                noc_async_read_barrier_with_trid(TRID_WIN);
                cb_push_back(CB_WIN, WIN_PAGES);
                cb_push_back(CB_T, 4 * NP);
                GDN_HR_STAMP(S_R_WINDOW);
                if (receivers) {
                    noc_semaphore_wait(ready, receivers);
                    noc_semaphore_set(ready, 0);
                    mcast(win_l1, WIN_PAGES * WIN_PAGE);
                    mcast(t_l1, 4 * NP * BF16_TILE);
                    mcast_count(1);
                }
#if defined(GDN_HR_QKV_OUT)
                // GDN_HR_QKV_OUT: the projection's rows as this launch read them (window rows 3..R+2 of each block) go to rows
                // 0..R-1 of the q|k|v tensor's tiles, the bytes as they are, once the window has left for the compute and the
                // group: the commit takes the rows' conv slots from there, so no program runs between two launches to copy
                // them out of the projection tile before the tail overwrites it.  A q/k head's tiles are its three value
                // heads' alike; the first of them writes them.  The window stays as it is until the item's last barrier.
                // A write is a whole number of Blackhole's 64-byte DRAM grains, as the history's reads are: with an odd R the
                // window's next row goes along into row R of the tensor, which nothing reads (the buffer's four more pages
                // cover the last block's).
                constexpr uint32_t QKV_OUT_BYTES = (ROWS * HALF_ROW + 63) / 64 * 64;
                static_assert(QKV_OUT_BYTES <= FACE_BYTES && QKV_OUT_BYTES - ROWS * HALF_ROW <= 4 * WIN_PAGE, "a face column's rows");
                for (uint32_t t = (head % 3 == 0 ? 0 : 2 * HT); t < QKV_TILES; ++t) {
                    for (uint32_t s = 0; s < 2; ++s) {
                        noc_async_write(win_l1 + block_offset(t) + s * FACE_BYTES + HISTORY_ROWS * HALF_ROW,
                                        qkv.get_noc_addr(ids[t], s * FACE_BYTES), QKV_OUT_BYTES);
                    }
                }
#endif
                if (item == 0) {
                    fill_scalers_rest();
                    GDN_HR_STAMP(S_R_SCALERS);
                }
                noc_async_read_barrier_with_trid(TRID_SMALL);
                if (receivers) {
                    if (item == 0) {
                        mcast(w_l1, HT * BF16_TILE);
                    }
                    mcast(z_l1, HT * BF16_TILE);
                    mcast_count(2);
                    noc_async_write_barrier();
                    *valid = 0;
                }
                GDN_HR_STAMP(S_R_SMALL);
                finish_item();
            }
            noc_async_write_barrier();
            noc_async_atomic_barrier();
#if defined(GDN_HR_STAMPS) && !defined(GDN_HR_READER_WRITES)
            stamp(STAMP_END);
#endif
        }

    public:
#if defined(GDN_HR_READER_WRITES)
        // GDN_HR_READER_WRITES: the prefix states, on NCRISC's NoC after its reads and the reads signal.  Row r's new state comes
        // through CB_OUTS; its ST tiles go to prefix slot r, and the buffer is freed once they have left.
        static FORCE_INLINE void prefix_writes(Args args) {
            using namespace gdn_head_rows;
            constexpr uint32_t CB_OUTS = CT::cb0 + 25;
            constexpr auto p_args = TensorAccessorArgs<1>();
            constexpr auto hist_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
            constexpr auto taps_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
            constexpr auto dtna_args = TensorAccessorArgs<taps_args.next_compile_time_args_offset()>();
            constexpr auto w_args = TensorAccessorArgs<dtna_args.next_compile_time_args_offset()>();
            constexpr auto state_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
            constexpr auto prefix_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
#if defined(GDN_HR_RING)
            constexpr uint32_t ADDR_ARGS = 8;  // the ring's three slots in the history's place
#else
            constexpr uint32_t ADDR_ARGS = 6;
#endif
            constexpr uint32_t ITEMS_ARG = ADDR_ARGS, ITEM0_ARG = ADDR_ARGS + 9;  // the run's args: the addresses, items, eight group words
            const uint32_t items = args[ITEMS_ARG];
            const auto prefix = TensorAccessor(prefix_args, args[ITEM0_ARG + 2 * items]);
            for (uint32_t item = 0; item < items; ++item) {
                const uint32_t head = args[ITEM0_ARG + 2 * item];
                const uint32_t col0 = args[ITEM0_ARG + 2 * item + 1] * NJ;
                for (uint32_t r = 0; r < ROWS; ++r) {
                    cb_wait_front(CB_OUTS, ST);
                    GDN_HR_STAMP_AT(S_R_OUTS0, r);
                    const uint32_t s_l1 = get_read_ptr(CB_OUTS);
                    for (uint32_t t = 0; t < ST; ++t) {
                        const uint32_t page = (r * HEADS + head) * HT * HT + (t / NJ) * HT + col0 + t % NJ;
                        noc_async_write_page(page, prefix, s_l1 + t * FP32_TILE);
                    }
                    noc_async_writes_flushed();  // the state's bytes have left CB_OUTS: the compute may pack into it again
                    cb_pop_front(CB_OUTS, ST);
                    GDN_HR_STAMP_AT(S_R_PREFIX0, r);
                }
            }
            noc_async_write_barrier();
#if defined(GDN_HR_STAMPS)
            stamp(STAMP_END);
#endif
        }
#endif

    private:
#elif defined(COMPILE_FOR_BRISC)
        static FORCE_INLINE void run(Args args) {
            using namespace gdn_head_rows;

            constexpr uint32_t CB_QKV = CT::cb0 + 11, CB_OUTS = CT::cb0 + 25, CB_OUTG = CT::cb0 + 26, CB_OOWN = CT::cb0 + 29;
            constexpr uint32_t CB_OG = CT::cb0 + 30, CB_QKVP = CT::cb0 + gdn_head_rows::CONV_OUT, SEM_GATHER = CT::gsem;
            static_assert(get_compile_time_arg_val(0) == ROWS, "the host's rows are the define's");
            constexpr auto prefix_args = TensorAccessorArgs<1>();
            constexpr auto out_args = TensorAccessorArgs<prefix_args.next_compile_time_args_offset()>();
            uint32_t arg = 0;
            const uint32_t prefix_addr = args[arg++];
            const uint32_t out_addr = args[arg++];
#if defined(GDN_HR_STAMPS)
            constexpr auto stamps_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
            const auto stamps = TensorAccessor(stamps_args, args[arg++]);
            stamp_begin(get_write_ptr(CT::cb0 + 0) + STAMP_OFFSET, 1);
#endif
            const uint32_t items = args[arg++];
            const uint32_t gx0 = args[arg++];
            const uint32_t gy0 = args[arg++];
            const uint32_t gx1 = args[arg++];
            const uint32_t gy1 = args[arg++];
            uint32_t mx[SPLIT], my[SPLIT];
            for (uint32_t m = 0; m < SPLIT; ++m) {  // the group's cores' NoC x y
                mx[m] = args[arg++];
                my[m] = args[arg++];
            }
            const auto prefix = TensorAccessor(prefix_args, prefix_addr);
            const auto out = TensorAccessor(out_args, out_addr);
            {  // CB_QKV's rows past R stay zero: the conv's rows are copied over rows 0..R-1 only
                const uint32_t qkv = get_write_ptr(CB_QKV);
                const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
                for (uint32_t k = 0; k < QKV_TILES * BF16_TILE / MEM_ZEROS_SIZE; ++k) {
                    noc_async_read(zeros, qkv + k * MEM_ZEROS_SIZE, MEM_ZEROS_SIZE);
                }
                noc_async_read_barrier();
            }

            for (uint32_t item = 0; item < items; ++item) {
                FUSED_ZONE("fz_ghr_w_item");
                const uint32_t head = args[arg++];
                const uint32_t part = args[arg++];
                const uint32_t col0 = part * NJ;  // the first value tile column this core owns
#if defined(GDN_HR_STAMPS)
                stamp_dst = stamps.get_noc_addr(head * SPLIT + part);
#endif

                // each block's R conv rows into rows 0..R-1 of its q/k/v tile (a face column's rows are one contiguous piece)
                cb_wait_front(CB_QKVP, NP);
                GDN_HR_STAMP(S_W_CONV);
                cb_reserve_back(CB_QKV, QKV_TILES);
                {
                    const uint32_t src = get_read_ptr(CB_QKVP), dst = get_write_ptr(CB_QKV);
                    for (uint32_t t = 0; t < QKV_TILES; ++t) {
                        for (uint32_t s = 0; s < 2; ++s) {
                            noc_async_read(get_noc_addr(src + block_offset(t) + s * FACE_BYTES), dst + t * BF16_TILE + s * FACE_BYTES,
                                           ROWS * HALF_ROW);
                        }
                    }
                    noc_async_read_barrier();
                }
                cb_push_back(CB_QKV, QKV_TILES);
                cb_pop_front(CB_QKVP, NP);
                GDN_HR_STAMP(S_W_QKV);

                // row by row: prefix slot r's state tiles, and row r of the read-out into this core's o tiles (row 0's tiles whole:
                // their rows past R are zero, rows 1..R-1 are rewritten by the later rows)
                cb_reserve_back(CB_OG, HT);
                const uint32_t own = get_write_ptr(CB_OG) + col0 * BF16_TILE;
                auto o_row = [&](uint32_t r) {
                    cb_wait_front(CB_OOWN, NJ);
                    const uint32_t o = get_read_ptr(CB_OOWN);
                    if (r == 0) {
                        for (uint32_t k = 0; k < NJ; ++k) {
                            noc_async_read(get_noc_addr(o + k * BF16_TILE), own + k * BF16_TILE, BF16_TILE);
                        }
                        noc_async_read_barrier();
                    } else {
                        invalidate_l1_cache();  // the packer wrote them
                        for (uint32_t k = 0; k < NJ; ++k) {
                            fused_rows::copy_row_bf16(own + k * BF16_TILE, o + k * BF16_TILE, r);
                        }
                    }
                    cb_pop_front(CB_OOWN, NJ);
                    GDN_HR_STAMP_AT(S_W_OROW0, r);
                };
                auto gather = [&]() {
                    // this core's o tiles into slot col0 of every member's CB_OG (the same L1 address on each), acknowledged before
                    // the counts, so a member's count says its tiles are in place
                    noc_async_write_multicast_loopback_src(own, get_noc_multicast_addr(gx0, gy0, gx1, gy1, own), NJ * BF16_TILE, SPLIT);
                    noc_async_write_barrier();
                    for (uint32_t m = 0; m < SPLIT; ++m) {
                        noc_semaphore_inc(get_noc_addr(mx[m], my[m], get_semaphore(SEM_GATHER)), 1);
                    }
                    volatile tt_l1_ptr uint32_t* gathered = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_GATHER));
                    noc_semaphore_wait_min(gathered, SPLIT);
                    noc_semaphore_set(gathered, 0);  // no member's next count comes before this core's gated tiles are written
                    cb_push_back(CB_OG, HT);
                    GDN_HR_STAMP(S_W_GATHER);
                };
#if defined(GDN_HR_READER_WRITES)
                (void)prefix;
                for (uint32_t r = 0; r < ROWS; ++r) {  // the prefix states are NCRISC's (prefix_writes)
                    o_row(r);
                }
                gather();
#else
                for (uint32_t r = 0; r < ROWS; ++r) {
                    const bool last = r + 1 == ROWS;
                    if (last) {  // the gather first: its barrier then waits for no prefix state but the rows before's
                        o_row(r);
                        gather();
                    }
                    cb_wait_front(CB_OUTS, ST);
                    GDN_HR_STAMP_AT(S_W_OUTS0, r);
                    const uint32_t s_l1 = get_read_ptr(CB_OUTS);
                    for (uint32_t t = 0; t < ST; ++t) {
                        const uint32_t page = (r * HEADS + head) * HT * HT + (t / NJ) * HT + col0 + t % NJ;
                        noc_async_write_page(page, prefix, s_l1 + t * FP32_TILE);
                    }
                    if (!last) {
                        o_row(r);
                    }
                    noc_async_writes_flushed();  // the state's bytes have left CB_OUTS: the compute may pack into it again
                    cb_pop_front(CB_OUTS, ST);
                    GDN_HR_STAMP_AT(S_W_PREFIX0, r);
                }
#endif

                cb_wait_front(CB_OUTG, HT);
                GDN_HR_STAMP(S_W_OUTG);
                {
                    const uint32_t l1 = get_read_ptr(CB_OUTG);
                    for (uint32_t c = col0; c < col0 + NJ; ++c) {  // rows 0..R-1 of the gated tiles this core owns (rows R..31 untouched)
                        for (uint32_t s = 0; s < 2; ++s) {
                            noc_async_write(l1 + c * BF16_TILE + s * FACE_BYTES, out.get_noc_addr(head * HT + c, s * FACE_BYTES),
                                            ROWS * HALF_ROW);
                        }
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(CB_OUTG, HT);
                noc_async_atomic_barrier();  // the gather counts have landed
                GDN_HR_STAMP(S_W_GATED);
            }
        }

#if defined(GDN_HR_STAMPS)
    public:
        // After the hub signals: NCRISC's, the unpack thread's and the pack thread's last stamps, then the stamps to this core's
        // page of the stamps tensor.
        static FORCE_INLINE void dump_stamps() {
            using namespace gdn_head_rows;
            const uint32_t area = get_write_ptr(CT::cb0 + 0) + STAMP_OFFSET;
            for (uint32_t s = 0; s < STAMP_RISCS; ++s) {
                if (s == 1 || s == 3) {  // BRISC itself; the math thread stamps nothing
                    continue;
                }
                volatile tt_l1_ptr uint32_t* last = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + 4 * STAMP_WORDS * s) + STAMP_END;
                do {
                    invalidate_l1_cache();
                } while (*last == 0);
            }
            stamp(STAMP_END);
            invalidate_l1_cache();
            noc_async_write(area, stamp_dst, STAMP_BYTES);
            noc_async_write_barrier();
        }

    private:
#endif
#elif defined(COMPILE_FOR_TRISC)
        static FORCE_INLINE void run(Args args) {
            using K = gdn_head_rows_compute::Kernel<CT::cb0>;
            const uint32_t items = args[0];
            const uint32_t j0 = args[1];
#if defined(GDN_HR_STAMPS)
            {
                // CB_HIST's address: the unpack thread has the read pointers, the pack thread the write pointers, the math
                // thread neither (it stamps nothing)
                uint32_t hist = 0, slot = 0;
                UNPACK(hist = get_local_cb_interface(CT::cb0 + 0).fifo_rd_ptr << cb_addr_shift; slot = 2;)
                PACK(hist = get_local_cb_interface(CT::cb0 + 0).fifo_wr_ptr << cb_addr_shift; slot = 4;)
                if (hist != 0) {
                    gdn_head_rows::stamp_begin(hist + gdn_head_rows::STAMP_OFFSET, slot);
                }
            }
#endif
            compute_kernel_hw_startup(K::CB_WIN, K::CB_T, K::CB_CONVSUM);

            for (uint32_t item = 0; item < items; ++item) {
                {
                    FUSED_ZONE("fz_ghr_c_gates");
                    K::gates_rows();  // their tiles are read first: the gates fill the wait for the conv's inputs
                }
                GDN_HR_STAMP(S_C_GATES);
                {
                    FUSED_ZONE("fz_ghr_c_conv_silu");
                    K::conv_rows();
                }
                GDN_HR_STAMP(S_C_CONV);
                cb_wait_front(K::CB_QKV, 2 * K::HT);
                cb_wait_front(K::CB_SCALER, 2);  // reader-built: tile 0 = 1.0 (sums), tile 1 = 1/128 (means)
                {
                    FUSED_ZONE("fz_ghr_c_l2_norms");
                    K::l2_norms_rne();
                }
                cb_pop_front(K::CB_QKV, 2 * K::HT);
                GDN_HR_STAMP(S_C_NORMS);
                {
                    FUSED_ZONE("fz_ghr_c_recurrence");
                    for (uint32_t r = 0; r < K::ROWS; ++r) {
#if defined(GDN_HR_FUSED_CARRY)
                        K::recurrence_row_fused(r, j0);
#else
                        K::recurrence_row(r, j0);
#endif
                    }
#if defined(GDN_HR_FUSED_CARRY)
                    K::rows_done_fused();
#else
                    K::rows_done();
#endif
                }
                GDN_HR_STAMP(S_C_ROWS);
                {
                    FUSED_ZONE("fz_ghr_c_gated_norm");
                    K::gated_norm(j0);
                }
                GDN_HR_STAMP(S_C_GATED);
            }
            cb_pop_front(K::CB_W, K::HT);  // the run's set-up, so the block can run again in this launch
            cb_pop_front(K::CB_SCALER, 2);
            cb_pop_front(K::CB_MASK, K::ROWS);
#if defined(GDN_HR_STAMPS)
            gdn_head_rows::stamp(gdn_head_rows::STAMP_END);
#endif
        }
#endif
    };
};
}  // namespace pd_blocks
