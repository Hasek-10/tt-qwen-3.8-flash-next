// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// One GDN decode step for one (lane, value head) work item per loop: conv + SiLU, q/k l2 norm, the decay and write
// gates, the fp32 delta-rule state update, the read-out, the gated RMSNorm.  Rounding points follow tt/gdn.py (the
// oracle): fp32 conv sum -> bf16 -> silu -> bf16; the l2 norm's bf16 chain; beta in bf16; the state in fp32 (SFPU
// multiply / fp32 accumulate); matmul operands at HiFi4.  DST holds fp32 (4 tiles per acquire).
// Runtime args: 0 items on this core [, 1 j0: the first value tile column it owns, with GDN_SPLIT].  Define DEBUG_TAPS to
// also emit conv, decay/beta and o to CB 31.
// The head split (GDN_SPLIT = X > 1, one row): a value head runs on X cores, each owning NJ = 4 / X of its value tile
// columns: the recurrence runs on its NJ columns only (state tile i * NJ + jj is key tile i, value column j0 + jj; every
// column's sums over the key tiles are today's, in today's order), its o tiles go to the writer (CB_OOWN), which gathers
// the head's four into CB_OG on every core of the head, and the gated norm runs on the gathered tiles as today.

#include <cstdint>

#define REDUCE_OP (PoolType::SUM)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/transpose.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "../../kernels/zones.h"

using namespace ckernel;

namespace {
constexpr uint32_t CB_P = 0, CB_S = 1, CB_T = 2, CB_Z = 3, CB_AB = 4, CB_DTNA = 5, CB_W = 6, CB_STATE = 7;
constexpr uint32_t CB_MASK = 8, CB_SCALER = 9, CB_CONVSUM = 10, CB_QKV = 11, CB_SQ = 12, CB_STAT = 13, CB_UNIT = 14;
constexpr uint32_t CB_QROW = 15, CB_KROW = 16, CB_KCOL = 17, CB_BETA = 18, CB_DECAY = 19, CB_SDEC = 20, CB_SDECC = 21;
constexpr uint32_t CB_VREAD = 22, CB_DELTAB = 23, CB_SNEW = 24, CB_OUTS = 25, CB_OUTG = 26, CB_RS = 27, CB_OOWN = 29;
// CB_QKVP: the packed conv's output (GDN_PACKED)
constexpr uint32_t CB_OG = 30, CB_QKVP = 31, CB_DBG = 28;
// phase-E reuse of phase-D buffers (same format and depth)
constexpr uint32_t CB_OBF = CB_CONVSUM, CB_NRMW = CB_SQ, CB_NRM = CB_UNIT, CB_SIG = CB_VREAD, CB_SQO = CB_DELTAB;
#ifndef GDN_SPLIT
#define GDN_SPLIT 1
#endif
constexpr uint32_t SPLIT = GDN_SPLIT;
constexpr uint32_t NJ = 4 / SPLIT;  // value tile columns this core owns
// the o tiles: to the writer's gather with the split, else straight to the norm; the norm's input: the gathered tiles
constexpr uint32_t CB_OO = SPLIT > 1 ? CB_OOWN : CB_OBF, CB_ON = SPLIT > 1 ? CB_OG : CB_OBF;

constexpr uint32_t HT = 4;           // 128 / 32
constexpr uint32_t QKV_TILES = 12;   // q, k, v x HT
constexpr uint32_t STATE_TILES = 4 * NJ;  // key tiles x the value columns owned
constexpr uint32_t EPS_1E6 = 0x358637BD;    // 1e-6f: l2 norm eps and RMS_NORM_EPS
constexpr uint32_t QK_SCALE = 0x3DB504F3;   // 128^-0.5
constexpr uint32_t F_ONE = 0x3F800000, F_TWENTY = 0x41A00000;

#if defined(DEBUG_TAPS) && GDN_SPLIT > 1
#error "DEBUG_TAPS with the head split"
#endif
#ifdef DEBUG_TAPS
// pack DST tile idst a second time into the debug CB; restore_cb is the CB the surrounding code packs into
ALWI void tap(uint32_t idst, uint32_t restore_cb) {
    cb_reserve_back(CB_DBG, 1);
    pack_reconfig_data_format(CB_DBG);
    pack_tile(idst, CB_DBG);
    cb_push_back(CB_DBG, 1);
    pack_reconfig_data_format(restore_cb);
}
#endif

// conv[t] = silu(bf16(sum_i slot_i[t] * tap_i[t])) for the 12 q/k/v tiles; taps broadcast row 0.  The reader pushes
// the inputs per tile (CB_S tile-major: tile t's slots at 3t + i; CB_T: its taps at 4t + i), so tile t starts as soon
// as its own eight tiles landed.
#ifdef GDN_ROW_SFPU
// silu on faces 0 and 1 only, GDN_ROW_SFPU SFPU iterations each (VectorMode::R; 8 is the two faces whole).  Row 0, the only row the
// step reads, gets today's instruction sequence from 2 iterations on (1 misses part of it in fp32-dest mode: NOTES 25b); the rows
// past the iterations keep the conv sum (zero padding today, and every later phase treats rows separately or masks them).
ALWI void gdn_silu_row(uint32_t idst) {  // no nested namespace: gen_gdn_head.py lifts this section up to the first namespace close
    using namespace ckernel;
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, GDN_ROW_SFPU), idst, VectorMode::R));
}
#define GDN_SILU(idst) gdn_silu_row(idst)
#else
#define GDN_SILU(idst) silu_tile(idst)
#endif
#ifdef GDN_ROW_OPS
#ifndef GDN_ROW_SFPU
#error "GDN_ROW_OPS takes its iteration count from GDN_ROW_SFPU"
#endif
// The row-only SFPU steps (GDN_ROW_OPS): GDN_ROW_SFPU iterations on faces 0 and 1 (VectorMode::R) for the steps whose rows past 0
// are never read or are zero: the l2 and gated norms' eps, sqrt and reciprocal on their statistics (a row r > 0 is used only to
// scale row r of q, k or o, which is zero), the sigmoid of z and the final product (rows past 0 of the normed o are zero and stay
// as they are), the read-out's scale (likewise), and beta's sigmoid, which is then broadcast from element [0][0] as today's whole
// tile held it everywhere.  Rows 0 to 3 get today's instructions; the rest keep their input.
ALWI void gdn_add_eps_row(uint32_t idst) {
    using namespace ckernel;
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar, (APPROX, ADD_UNARY, GDN_ROW_SFPU, DST_ACCUM_MODE),
                         idst, VectorMode::R, EPS_1E6));
}
ALWI void gdn_rsqrt_row(uint32_t idst) {
    using namespace ckernel;
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sqrt, (APPROX, GDN_ROW_SFPU, DST_ACCUM_MODE, false), idst, VectorMode::R));
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_reciprocal, (APPROX, DST_ACCUM_MODE, GDN_ROW_SFPU, true), idst,
                         VectorMode::R));
}
ALWI void gdn_sigmoid_row(uint32_t idst) {
    using namespace ckernel;
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid, (false, DST_ACCUM_MODE, GDN_ROW_SFPU), idst, VectorMode::R));
}
ALWI void gdn_mul_row(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    using namespace ckernel;
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul,
                           (APPROX, ckernel::BinaryOp::MUL, GDN_ROW_SFPU, DST_ACCUM_MODE), idst0, idst1, odst, VectorMode::R)));
}
ALWI void gdn_scale_row(uint32_t idst) {
    using namespace ckernel;
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar, (APPROX, MUL_UNARY, GDN_ROW_SFPU, DST_ACCUM_MODE),
                         idst, VectorMode::R, QK_SCALE));
}
#ifdef GDN_GATE_ROWS
// The decay gate on rows (GDN_GATE_ROWS).  Its three inputs hold one scalar in every element (a broadcast from [0][0]; dt_bias and
// neg_exp_A as whole tiles of the head's value), so today's whole-tile result is 1,024 copies of one value, 32 SFPU iterations in
// each of the add, the softplus, the product and the exp.  Here the four steps run GDN_ROW_SFPU iterations on faces 0 and 1
// (today's instructions on rows 0 to 3), and the first SFPU vector, rows 0 and 1 of face 0, is then stored over the tile's other
// 31 vectors: the same 1,024 values for the state's whole-tile product.
ALWI void gdn_add_row(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    using namespace ckernel;
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary,
                           (APPROX, ckernel::BinaryOp::ADD, GDN_ROW_SFPU, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default), idst0, idst1,
                           odst, VectorMode::R)));
}
ALWI void gdn_softplus_row(uint32_t idst) {
    using namespace ckernel;
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_softplus, (APPROX, DST_ACCUM_MODE, GDN_ROW_SFPU), idst, VectorMode::R,
                         F_ONE, F_ONE, F_TWENTY));
}
ALWI void gdn_exp_row(uint32_t idst) {
    exp_tile<false, false, InputClamping::ClampToNegative, GDN_ROW_SFPU>(idst, VectorMode::R);
}
#ifdef TRISC_MATH
static inline void gdn_spread_vectors() {
    sfpi::vFloat first = sfpi::dst_reg[0];
#pragma GCC unroll 0
    for (int d = 1; d < 32; d++) {
        sfpi::dst_reg++;
        sfpi::dst_reg[0] = first;
    }
}
#endif
ALWI void gdn_spread_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(gdn_spread_vectors, idst, VectorMode::RC_custom)));
}
#endif
#ifdef GDN_NORMS_RNE
// fp32 -> bf16, round to nearest even, kept in DST as fp32 with the low 16 bits cleared (float32_to_bf16_rne): the packer's own
// conversion to bf16 (round to nearest even with stochastic rounding off, llk_defs.h), so a value rounded here and packed as fp32
// has the bits it would have after a pack to bf16 and an unpack.  Rows 0 to 3 of faces 0 and 1, as the other row-only steps.
#ifdef TRISC_MATH
template <int ITERATIONS>
static inline void gdn_rne_iters() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
#if defined(GDN_NORMS_HALF)
        // to nearest, a tie away from zero: half a bf16 step added to the magnitude, then the top half kept.  A tie is not rare
        // here (a square of a bf16 value has 16 significant bits), and it is where this differs from the round to nearest even
        sfpi::vFloat whole = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>((sfpi::as<sfpi::vUInt>(whole) + 0x8000U) & 0xFFFF0000U);
#elif defined(GDN_NORMS_TRUNC)
        // toward zero: the fp32 value's top half (the block probe: not the packer's conversion, 2026-12-19)
        sfpi::vFloat whole = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(whole) & 0xFFFF0000U);
#else
        sfpi::dst_reg[0] = float32_to_bf16_rne(sfpi::dst_reg[0]);
#endif
        sfpi::dst_reg++;
    }
}
#endif
ALWI void gdn_rne_row(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(gdn_rne_iters<GDN_ROW_SFPU>, idst, VectorMode::R)));
}
#endif
#define GDN_ADD_EPS(idst) gdn_add_eps_row(idst)
#define GDN_RSQRT(idst) gdn_rsqrt_row(idst)
#define GDN_SIGMOID_Z(idst) gdn_sigmoid_row(idst)
#define GDN_GATE_MUL(a, b, o) gdn_mul_row(a, b, o)
#define GDN_SCALE(idst) gdn_scale_row(idst)
#else
#define GDN_ADD_EPS(idst) add_unary_tile(idst, EPS_1E6)
#define GDN_RSQRT(idst) \
    sqrt_tile(idst);    \
    recip_tile(idst)
#define GDN_SIGMOID_Z(idst) sigmoid_tile<VectorMode::RC, false>(idst)
#define GDN_GATE_MUL(a, b, o) mul_binary_tile(a, b, o)
#define GDN_SCALE(idst) mul_unary_tile(idst, QK_SCALE)
#endif
#ifdef GDN_PACKED
// The packed conv (GDN_PACKED, the reader's header): the eight packed tiles' row 2t are tile t's inputs, so one tile carries the
// twelve q/k/v convolutions.  Each element gets today's instructions: the same ELWMUL accumulation in DST in the same tap order (no
// row broadcast: the tap's row 2t is tile t's row 0), the same bf16 rounding, the SiLU whole (all rows; 25b: row 0 bitwise with the
// row-only form).  The writer copies row 2t into row 0 of CB_QKV's tile t.
ALWI void conv_silu_packed() {
    cb_wait_front(CB_P, 1);
    cb_wait_front(CB_S, 3);
    cb_wait_front(CB_T, 4);
    tile_regs_acquire();
    reconfig_data_format(CB_S, CB_T);
    mul_tiles_init(CB_S, CB_T);
    for (uint32_t tap = 0; tap < 3; ++tap) {
        mul_tiles(CB_S, CB_T, tap, tap, 0);
    }
    reconfig_data_format(CB_P, CB_T);
    mul_tiles_init(CB_P, CB_T);
    mul_tiles(CB_P, CB_T, 0, 3, 0);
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
#endif
ALWI void conv_silu() {
    for (uint32_t t = 0; t < QKV_TILES; ++t) {
        cb_wait_front(CB_P, t + 1);
        cb_wait_front(CB_S, 3 * (t + 1));
        cb_wait_front(CB_T, 4 * (t + 1));
        tile_regs_acquire();
        reconfig_data_format(CB_S, CB_T);
        mul_bcast_rows_init(CB_S, CB_T);
        for (uint32_t tap = 0; tap < 3; ++tap) {
            mul_tiles_bcast_rows(CB_S, CB_T, 3 * t + tap, 4 * t + tap, 0);
        }
        reconfig_data_format(CB_P, CB_T);
        mul_bcast_rows_init(CB_P, CB_T);
        mul_tiles_bcast_rows(CB_P, CB_T, t, 4 * t + 3, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(CB_CONVSUM, 1);
        pack_reconfig_data_format(CB_CONVSUM);
        pack_tile(0, CB_CONVSUM);
        cb_push_back(CB_CONVSUM, 1);
#ifdef DEBUG_TAPS
        if (t == 0) {
            tap(0, CB_CONVSUM);
        }
#endif
        tile_regs_release();

        cb_wait_front(CB_CONVSUM, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_CONVSUM);
        copy_init(CB_CONVSUM);
        copy_tile(CB_CONVSUM, 0, 0);
        silu_tile_init();
        GDN_SILU(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(CB_QKV, 1);
        pack_reconfig_data_format(CB_QKV);
        pack_tile(0, CB_QKV);
        cb_push_back(CB_QKV, 1);
#ifdef DEBUG_TAPS
        tap(0, CB_QKV);
#endif
        tile_regs_release();
        cb_pop_front(CB_CONVSUM, 1);
    }
}

// unit = x * rsqrt(sum(x*x) + eps) in the oracle's bf16 chain; the fp32 copy of unit -> out_cb.
ALWI void l2_norm(uint32_t base, uint32_t out_cb) {
    reconfig_data_format(CB_QKV, CB_QKV);
    mul_init(CB_QKV, CB_QKV);
    pack_reconfig_data_format(CB_SQ);
    cb_reserve_back(CB_SQ, HT);
    tile_regs_acquire();  // the HT tiles in one acquire, tile t in DST slot t (fp32 half-sync DST holds four)
    for (uint32_t t = 0; t < HT; ++t) {
        mul_tiles(CB_QKV, CB_QKV, base + t, base + t, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < HT; ++t) {
        pack_tile(t, CB_SQ);
    }
    tile_regs_release();
    cb_push_back(CB_SQ, HT);

    cb_wait_front(CB_SQ, HT);
    reconfig_data_format(CB_SCALER, CB_SQ);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQ, CB_SCALER, CB_STAT);
    pack_reconfig_data_format(CB_STAT);
    tile_regs_acquire();
    for (uint32_t t = 0; t < HT; ++t) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQ, CB_SCALER, t, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_STAT, 1);
    pack_tile(0, CB_STAT);
    cb_push_back(CB_STAT, 1);
#ifdef DEBUG_TAPS
    if (base == 0) {
        tap(0, CB_STAT);
    }
#endif
    tile_regs_release();
    reduce_uninit();
    cb_pop_front(CB_SQ, HT);

    // + eps -> bf16, then rsqrt -> bf16
    for (uint32_t step = 0; step < 2; ++step) {
        cb_wait_front(CB_STAT, 1);
        reconfig_data_format_srca(CB_STAT);
        copy_init(CB_STAT);
        if (step == 0) {
            binop_with_scalar_tile_init();
        } else {
            sqrt_tile_init();
            recip_tile_init();
        }
        tile_regs_acquire();
        copy_tile(CB_STAT, 0, 0);
        if (step == 0) {
            GDN_ADD_EPS(0);
        } else {
            GDN_RSQRT(0);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(CB_STAT, 1);
        pack_tile(0, CB_STAT);
        cb_push_back(CB_STAT, 1);
#ifdef DEBUG_TAPS
        if (base == 0) {
            tap(0, CB_STAT);
        }
#endif
        tile_regs_release();
        cb_pop_front(CB_STAT, 1);
    }

    cb_wait_front(CB_STAT, 1);
    reconfig_data_format(CB_QKV, CB_STAT);
    mul_bcast_cols_init(CB_QKV, CB_STAT);
    pack_reconfig_data_format(CB_UNIT);
    cb_reserve_back(CB_UNIT, HT);
    tile_regs_acquire();
    for (uint32_t t = 0; t < HT; ++t) {
        mul_tiles_bcast_cols(CB_QKV, CB_STAT, base + t, 0, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < HT; ++t) {
        pack_tile(t, CB_UNIT);
    }
    tile_regs_release();
    cb_push_back(CB_UNIT, HT);
    cb_pop_front(CB_STAT, 1);

    cb_wait_front(CB_UNIT, HT);
    reconfig_data_format_srca(CB_UNIT);
    copy_init(CB_UNIT);
    pack_reconfig_data_format(out_cb);
    cb_reserve_back(out_cb, HT);
    tile_regs_acquire();
    for (uint32_t t = 0; t < HT; ++t) {
        copy_tile(CB_UNIT, t, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < HT; ++t) {
        pack_tile(t, out_cb);
    }
#ifdef DEBUG_TAPS
    if (base == 0) {
        tap(0, out_cb);
    }
#endif
    tile_regs_release();
    cb_push_back(out_cb, HT);
    cb_pop_front(CB_UNIT, HT);
}

#ifdef GDN_NORMS_PAIRED
// Both l2 norms, interleaved step by step (q's tiles at CB_QKV 0..HT-1, k's at HT..2HT-1): both squares, both row sums in one
// acquire, + eps of both, rsqrt of both, both products, both copies.  Every tile goes through l2_norm's operations in l2_norm's
// order, the bf16 packs between the steps included; only the two norms' steps interleave, so the unpack, math and pack threads
// drain between dependent steps half as often.  CB_SQ and CB_UNIT hold both norms' tiles (2 HT pages, split_cbs); CB_STAT holds
// the two row sums (its two pages).  Each norm's tiles are their own HT-page reservation and each sum its own page: the gated norm
// takes HT pages of CB_SQ and CB_UNIT an item and gate_scalars one of CB_STAT, so a 2 HT or 2-page reservation would start
// mid-buffer from the second item on and run past the buffer's end (the packer and unpacker do not wrap inside a reservation).
ALWI void l2_norms_paired() {
    reconfig_data_format(CB_QKV, CB_QKV);
    mul_init(CB_QKV, CB_QKV);
    pack_reconfig_data_format(CB_SQ);
    for (uint32_t n = 0; n < 2; ++n) {
        cb_reserve_back(CB_SQ, HT);
        tile_regs_acquire();
        for (uint32_t t = 0; t < HT; ++t) {
            mul_tiles(CB_QKV, CB_QKV, n * HT + t, n * HT + t, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < HT; ++t) {
            pack_tile(t, CB_SQ);
        }
        tile_regs_release();
        cb_push_back(CB_SQ, HT);
    }

    reconfig_data_format(CB_SCALER, CB_SQ);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQ, CB_SCALER, CB_STAT);
    pack_reconfig_data_format(CB_STAT);
    tile_regs_acquire();
    for (uint32_t n = 0; n < 2; ++n) {
        cb_wait_front(CB_SQ, HT);
        for (uint32_t t = 0; t < HT; ++t) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQ, CB_SCALER, t, 0, n);
        }
        cb_pop_front(CB_SQ, HT);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t n = 0; n < 2; ++n) {
        cb_reserve_back(CB_STAT, 1);
        pack_tile(n, CB_STAT);
        cb_push_back(CB_STAT, 1);
    }
    tile_regs_release();
    reduce_uninit();

    // + eps -> bf16, then rsqrt -> bf16, each step on both sums
    for (uint32_t step = 0; step < 2; ++step) {
        reconfig_data_format_srca(CB_STAT);
        copy_init(CB_STAT);
        if (step == 0) {
            binop_with_scalar_tile_init();
        } else {
            sqrt_tile_init();
            recip_tile_init();
        }
        tile_regs_acquire();
        for (uint32_t n = 0; n < 2; ++n) {
            cb_wait_front(CB_STAT, 1);
            copy_tile(CB_STAT, 0, n);
            cb_pop_front(CB_STAT, 1);
            if (step == 0) {
                GDN_ADD_EPS(n);
            } else {
                GDN_RSQRT(n);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t n = 0; n < 2; ++n) {
            cb_reserve_back(CB_STAT, 1);
            pack_tile(n, CB_STAT);
            cb_push_back(CB_STAT, 1);
        }
        tile_regs_release();
    }

    reconfig_data_format(CB_QKV, CB_STAT);
    mul_bcast_cols_init(CB_QKV, CB_STAT);
    pack_reconfig_data_format(CB_UNIT);
    for (uint32_t n = 0; n < 2; ++n) {
        cb_wait_front(CB_STAT, 1);
        cb_reserve_back(CB_UNIT, HT);
        tile_regs_acquire();
        for (uint32_t t = 0; t < HT; ++t) {
            mul_tiles_bcast_cols(CB_QKV, CB_STAT, n * HT + t, 0, t);
        }
        cb_pop_front(CB_STAT, 1);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < HT; ++t) {
            pack_tile(t, CB_UNIT);
        }
        tile_regs_release();
        cb_push_back(CB_UNIT, HT);
    }

    reconfig_data_format_srca(CB_UNIT);
    copy_init(CB_UNIT);
    for (uint32_t n = 0; n < 2; ++n) {
        const uint32_t out_cb = n == 0 ? CB_QROW : CB_KROW;
        cb_wait_front(CB_UNIT, HT);
        pack_reconfig_data_format(out_cb);
        cb_reserve_back(out_cb, HT);
        tile_regs_acquire();
        for (uint32_t t = 0; t < HT; ++t) {
            copy_tile(CB_UNIT, t, t);
        }
        cb_pop_front(CB_UNIT, HT);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < HT; ++t) {
            pack_tile(t, out_cb);
        }
        tile_regs_release();
        cb_push_back(out_cb, HT);
    }
}
#endif

#ifdef GDN_NORMS_RNE
#if !defined(GDN_NORMS_PAIRED) || !defined(GDN_ROW_OPS)
#error "GDN_NORMS_RNE needs GDN_NORMS_PAIRED and GDN_ROW_OPS"
#endif
// The paired l2 norms with the bf16 roundings between their steps done in DST (gdn_rne_row) instead of by a pack to a bf16 buffer
// and an unpack: both squares (packed to bf16 as today, the row sums read them), then in one acquire both row sums, each rounded,
// + eps, rounded, rsqrt (the pack to CB_STAT rounds the result, as today), then each product rounded in DST and packed straight to
// its fp32 row buffer (today: packed to bf16 in CB_UNIT, then copied).  Three dependent steps instead of six.  Elements the
// row-only rounding leaves (rows past 3) are zero in the products and are rounded by the bf16 pack in the sums, as today.
ALWI void l2_norms_rne() {
    reconfig_data_format(CB_QKV, CB_QKV);
    mul_init(CB_QKV, CB_QKV);
    pack_reconfig_data_format(CB_SQ);
    for (uint32_t n = 0; n < 2; ++n) {
        cb_reserve_back(CB_SQ, HT);
        tile_regs_acquire();
        for (uint32_t t = 0; t < HT; ++t) {
            mul_tiles(CB_QKV, CB_QKV, n * HT + t, n * HT + t, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < HT; ++t) {
            pack_tile(t, CB_SQ);
        }
        tile_regs_release();
        cb_push_back(CB_SQ, HT);
    }

    reconfig_data_format(CB_SCALER, CB_SQ);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQ, CB_SCALER, CB_STAT);
    pack_reconfig_data_format(CB_STAT);
    binop_with_scalar_tile_init();
    sqrt_tile_init();
    recip_tile_init();
    tile_regs_acquire();
    for (uint32_t n = 0; n < 2; ++n) {
        cb_wait_front(CB_SQ, HT);
        for (uint32_t t = 0; t < HT; ++t) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQ, CB_SCALER, t, 0, n);
        }
        cb_pop_front(CB_SQ, HT);
    }
    for (uint32_t n = 0; n < 2; ++n) {
        gdn_rne_row(n);
        GDN_ADD_EPS(n);
        gdn_rne_row(n);
        GDN_RSQRT(n);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t n = 0; n < 2; ++n) {
        cb_reserve_back(CB_STAT, 1);
        pack_tile(n, CB_STAT);
        cb_push_back(CB_STAT, 1);
    }
    tile_regs_release();
    reduce_uninit();

    reconfig_data_format(CB_QKV, CB_STAT);
    mul_bcast_cols_init(CB_QKV, CB_STAT);
    binop_with_scalar_tile_init();  // the SFPU's set-up for the rounding, after the multiply's
    for (uint32_t n = 0; n < 2; ++n) {
        const uint32_t out_cb = n == 0 ? CB_QROW : CB_KROW;
        pack_reconfig_data_format(out_cb);
        cb_wait_front(CB_STAT, 1);
        cb_reserve_back(out_cb, HT);
        tile_regs_acquire();
        for (uint32_t t = 0; t < HT; ++t) {
            mul_tiles_bcast_cols(CB_QKV, CB_STAT, n * HT + t, 0, t);
        }
        cb_pop_front(CB_STAT, 1);
        for (uint32_t t = 0; t < HT; ++t) {
            gdn_rne_row(t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < HT; ++t) {
            pack_tile(t, out_cb);
        }
        tile_regs_release();
        cb_push_back(out_cb, HT);
    }
}
#endif

// beta = bf16(sigmoid(b)) and decay = exp(neg_exp_A * softplus(a + dt_bias)) as full fp32 tiles.
ALWI void gate_scalars() {
    cb_wait_front(CB_AB, 2);
    cb_wait_front(CB_DTNA, 2);

    tile_regs_acquire();
    reconfig_data_format_srca(CB_AB);
    unary_bcast_init<BroadcastType::SCALAR>(CB_AB);
    unary_bcast<BroadcastType::SCALAR>(CB_AB, 1, 0);
    sigmoid_tile_init<false>();
#ifdef GDN_ROW_OPS
    gdn_sigmoid_row(0);
#else
    sigmoid_tile<VectorMode::RC, false>(0);
#endif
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
#ifdef GDN_ROW_OPS
    unary_bcast_init<BroadcastType::SCALAR>(CB_STAT);
    unary_bcast<BroadcastType::SCALAR>(CB_STAT, 0, 0);
#else
    copy_init(CB_STAT);
    copy_tile(CB_STAT, 0, 0);
#endif
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_BETA, 1);
    pack_reconfig_data_format(CB_BETA);
    pack_tile(0, CB_BETA);
    cb_push_back(CB_BETA, 1);
#ifdef DEBUG_TAPS
    tap(0, CB_BETA);
#endif
    tile_regs_release();
    cb_pop_front(CB_STAT, 1);

    tile_regs_acquire();
    reconfig_data_format_srca(CB_AB);
    unary_bcast_init<BroadcastType::SCALAR>(CB_AB);
    unary_bcast<BroadcastType::SCALAR>(CB_AB, 0, 0);
    reconfig_data_format_srca(CB_DTNA);
    copy_init(CB_DTNA);
    copy_tile(CB_DTNA, 0, 1);
#ifdef GDN_GATE_ROWS
    add_binary_tile_init();
    gdn_add_row(0, 1, 0);
    softplus_tile_init();
    gdn_softplus_row(0);
    copy_tile(CB_DTNA, 1, 1);
    mul_binary_tile_init();
    gdn_mul_row(0, 1, 0);
    exp_tile_init<false>();
    gdn_exp_row(0);
    gdn_spread_tile(0);
#else
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    softplus_tile_init();
    softplus_tile(0, F_ONE, F_ONE, F_TWENTY);
    copy_tile(CB_DTNA, 1, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    exp_tile_init<false>();
    exp_tile<false>(0);
#endif
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_DECAY, 1);
    pack_reconfig_data_format(CB_DECAY);
    pack_tile(0, CB_DECAY);
    cb_push_back(CB_DECAY, 1);
#ifdef DEBUG_TAPS
    tap(0, CB_DECAY);
#endif
    tile_regs_release();
    cb_pop_front(CB_AB, 2);
    cb_pop_front(CB_DTNA, 2);
}

// S' = S * decay; v_read = k S'; delta_b = ((v - v_read) * mask) * beta; S_new = S' + k^T delta_b; o = (q S_new) * 128^-0.5.
ALWI void recurrence(uint32_t j0) {
    cb_wait_front(CB_STATE, STATE_TILES);
    cb_wait_front(CB_DECAY, 1);
    cb_wait_front(CB_BETA, 1);
    cb_wait_front(CB_MASK, 1);
    cb_wait_front(CB_KROW, HT);
    cb_wait_front(CB_QROW, HT);
    cb_wait_front(CB_QKV, HT);  // v

    reconfig_data_format_srca(CB_STATE);
    copy_init(CB_STATE);
    mul_binary_tile_init();
    pack_reconfig_data_format(CB_SDEC);
    cb_reserve_back(CB_SDEC, STATE_TILES);
    cb_reserve_back(CB_SDECC, STATE_TILES);
    for (uint32_t t = 0; t < STATE_TILES; t += 2) {
        tile_regs_acquire();
        copy_tile(CB_STATE, t, 0);
        copy_tile(CB_DECAY, 0, 1);
        mul_binary_tile(0, 1, 0);
        copy_tile(CB_STATE, t + 1, 2);
        copy_tile(CB_DECAY, 0, 3);
        mul_binary_tile(2, 3, 2);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_SDEC);
        pack_tile(2, CB_SDEC);
        pack_tile(0, CB_SDECC);
        pack_tile(2, CB_SDECC);
#ifdef DEBUG_TAPS
        if (t == 0) {
            tap(0, CB_SDEC);
        }
#endif
        tile_regs_release();
    }
    cb_push_back(CB_SDEC, STATE_TILES);
    cb_push_back(CB_SDECC, STATE_TILES);
    cb_wait_front(CB_SDEC, STATE_TILES);
    cb_wait_front(CB_SDECC, STATE_TILES);

    reconfig_data_format<SrcOrder::Reverse>(CB_KROW, CB_SDEC);
    matmul_init(CB_KROW, CB_SDEC);
    pack_reconfig_data_format(CB_VREAD);
    tile_regs_acquire();
    for (uint32_t j = 0; j < NJ; ++j) {
        for (uint32_t i = 0; i < HT; ++i) {
            matmul_tiles(CB_KROW, CB_SDEC, i, i * NJ + j, j);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_VREAD, NJ);
    for (uint32_t j = 0; j < NJ; ++j) {
        pack_tile(j, CB_VREAD);
    }
    cb_push_back(CB_VREAD, NJ);
#ifdef DEBUG_TAPS
    tap(0, CB_VREAD);
#endif
    tile_regs_release();

    cb_wait_front(CB_VREAD, NJ);
    pack_reconfig_data_format(CB_DELTAB);
    cb_reserve_back(CB_DELTAB, NJ);
    for (uint32_t j = 0; j < NJ; ++j) {
        tile_regs_acquire();
        reconfig_data_format_srca(CB_QKV);
        copy_init(CB_QKV);
        copy_tile(CB_QKV, j0 + j, 0);
        reconfig_data_format_srca(CB_VREAD);
        copy_init(CB_VREAD);
        copy_tile(CB_VREAD, j, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        reconfig_data_format_srca(CB_MASK);
        copy_init(CB_MASK);
        copy_tile(CB_MASK, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        reconfig_data_format_srca(CB_BETA);
        copy_init(CB_BETA);
        copy_tile(CB_BETA, 0, 1);
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_DELTAB);
#ifdef DEBUG_TAPS
        if (j == 0) {
            tap(0, CB_DELTAB);
        }
#endif
        tile_regs_release();
    }
    cb_push_back(CB_DELTAB, NJ);
    cb_pop_front(CB_VREAD, NJ);
    cb_pop_front(CB_QKV, HT);

    reconfig_data_format_srca(CB_KROW);
    transpose_init(CB_KROW);
    pack_reconfig_data_format(CB_KCOL);
    cb_reserve_back(CB_KCOL, HT);
    for (uint32_t i = 0; i < HT; ++i) {
        tile_regs_acquire();
        transpose_tile(CB_KROW, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_KCOL);
#ifdef DEBUG_TAPS
        if (i == 0) {
            tap(0, CB_KCOL);
        }
#endif
        tile_regs_release();
    }
    cb_push_back(CB_KCOL, HT);
    cb_pop_front(CB_KROW, HT);

    cb_wait_front(CB_KCOL, HT);
    cb_wait_front(CB_DELTAB, NJ);
    cb_reserve_back(CB_OUTS, STATE_TILES);  // the writer has drained the previous item's state
    cb_reserve_back(CB_SNEW, STATE_TILES);
    pack_reconfig_data_format(CB_SNEW);
    for (uint32_t i = 0; i < HT; ++i) {
        tile_regs_acquire();
        reconfig_data_format_srca(CB_SDECC);
        copy_init(CB_SDECC);
        for (uint32_t j = 0; j < NJ; ++j) {
            copy_tile(CB_SDECC, i * NJ + j, j);
        }
        reconfig_data_format<SrcOrder::Reverse>(CB_KCOL, CB_DELTAB);
        matmul_init(CB_KCOL, CB_DELTAB);
        for (uint32_t j = 0; j < NJ; ++j) {
            matmul_tiles(CB_KCOL, CB_DELTAB, i, j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < NJ; ++j) {
            pack_tile(j, CB_SNEW);
        }
#ifdef DEBUG_TAPS
        if (i == 0) {
            tap(0, CB_SNEW);
        }
#endif
        tile_regs_release();
    }
    cb_push_back(CB_SNEW, STATE_TILES);
    cb_pop_front(CB_SDEC, STATE_TILES);
    cb_pop_front(CB_SDECC, STATE_TILES);
    cb_pop_front(CB_KCOL, HT);
    cb_pop_front(CB_DELTAB, NJ);
    cb_pop_front(CB_STATE, STATE_TILES);
    cb_pop_front(CB_DECAY, 1);
    cb_pop_front(CB_BETA, 1);
    cb_pop_front(CB_MASK, 1);

    cb_wait_front(CB_SNEW, STATE_TILES);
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
#ifdef DEBUG_TAPS
    for (uint32_t j = 0; j < NJ; ++j) {
        tap(j, CB_OBF);
    }
#endif
    tile_regs_release();
    cb_pop_front(CB_SNEW, STATE_TILES);
    cb_push_back(CB_OUTS, STATE_TILES);  // same bytes as CB_SNEW: hands the new state to the writer
    cb_pop_front(CB_QROW, HT);
}

#ifdef GDN_REC_MERGED
#ifdef DEBUG_TAPS
#error "GDN_REC_MERGED has no debug taps"
#endif
// recurrence() with fewer DST round trips; every tile goes through the same operations in the same order, so the result is the
// same bit for bit.  16 acquires an item at X = 2 become 8:
// - the decay three state tiles an acquire, the decay tile copied once into DST 3 (today once a tile);
// - k's transposes in one acquire, right after the decay: they need only CB_KROW, and fill the drain before the decayed state's
//   first reader;
// - k^T S_dec kept in DST for the delta, two value tiles an acquire (today packed to the fp32 CB_VREAD, which is copied back to
//   DST exactly, so nothing rounds in between);
// - the new state's copies and outer products 4 / NJ key tiles an acquire.
ALWI void recurrence_merged(uint32_t j0) {
    cb_wait_front(CB_STATE, STATE_TILES);
    cb_wait_front(CB_DECAY, 1);
    cb_wait_front(CB_BETA, 1);
    cb_wait_front(CB_MASK, 1);
    cb_wait_front(CB_KROW, HT);
    cb_wait_front(CB_QROW, HT);
    cb_wait_front(CB_QKV, HT);  // v

    reconfig_data_format_srca(CB_STATE);
    copy_init(CB_STATE);
    mul_binary_tile_init();
    pack_reconfig_data_format(CB_SDEC);
    cb_reserve_back(CB_SDEC, STATE_TILES);
    cb_reserve_back(CB_SDECC, STATE_TILES);
    for (uint32_t t = 0; t < STATE_TILES; t += 3) {
        const uint32_t n = STATE_TILES - t < 3 ? STATE_TILES - t : 3;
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
    cb_push_back(CB_SDEC, STATE_TILES);
    cb_push_back(CB_SDECC, STATE_TILES);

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

    cb_wait_front(CB_SDEC, STATE_TILES);
    cb_wait_front(CB_SDECC, STATE_TILES);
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
        copy_tile(CB_MASK, 0, 0);
        mul_binary_tile_init();
        for (uint32_t c = 0; c < C; ++c) {
            mul_binary_tile(C + c, 0, C + c);
        }
        reconfig_data_format_srca(CB_BETA);
        copy_init(CB_BETA);
        copy_tile(CB_BETA, 0, 0);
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
    cb_pop_front(CB_QKV, HT);
    cb_pop_front(CB_KROW, HT);

    cb_wait_front(CB_KCOL, HT);
    cb_wait_front(CB_DELTAB, NJ);
    cb_reserve_back(CB_OUTS, STATE_TILES);  // the writer has drained the previous item's state
    cb_reserve_back(CB_SNEW, STATE_TILES);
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
        for (uint32_t ii = 0; ii < IPA; ++ii) {
            for (uint32_t j = 0; j < NJ; ++j) {
                pack_tile(ii * NJ + j, CB_SNEW);
            }
        }
        tile_regs_release();
    }
    cb_push_back(CB_SNEW, STATE_TILES);
    cb_pop_front(CB_SDEC, STATE_TILES);
    cb_pop_front(CB_SDECC, STATE_TILES);
    cb_pop_front(CB_KCOL, HT);
    cb_pop_front(CB_DELTAB, NJ);
    cb_pop_front(CB_STATE, STATE_TILES);
    cb_pop_front(CB_DECAY, 1);
    cb_pop_front(CB_BETA, 1);
    cb_pop_front(CB_MASK, 1);

    cb_wait_front(CB_SNEW, STATE_TILES);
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
    cb_pop_front(CB_SNEW, STATE_TILES);
    cb_push_back(CB_OUTS, STATE_TILES);  // same bytes as CB_SNEW: hands the new state to the writer
    cb_pop_front(CB_QROW, HT);
}
#endif

// gated = bf16(bf16(w * bf16(o * rsqrt(mean(o^2) + eps))) * sigmoid(z)).
ALWI void gated_norm([[maybe_unused]] uint32_t j0) {
    cb_wait_front(CB_ON, HT);
    cb_wait_front(CB_W, HT);
    cb_wait_front(CB_Z, HT);

    reconfig_data_format(CB_ON, CB_ON);
    mul_init(CB_ON, CB_ON);
    pack_reconfig_data_format(CB_SQO);
    cb_reserve_back(CB_SQO, HT);
    tile_regs_acquire();
    for (uint32_t j = 0; j < HT; ++j) {
        mul_tiles(CB_ON, CB_ON, j, j, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < HT; ++j) {
        pack_tile(j, CB_SQO);
    }
    tile_regs_release();
    cb_push_back(CB_SQO, HT);

    cb_wait_front(CB_SQO, HT);
    reconfig_data_format(CB_SCALER, CB_SQO);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQO, CB_SCALER, CB_RS);
    pack_reconfig_data_format(CB_RS);
    binop_with_scalar_tile_init();
    sqrt_tile_init();
    recip_tile_init();
    tile_regs_acquire();
    for (uint32_t j = 0; j < HT; ++j) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQO, CB_SCALER, j, 1, 0);
    }
    GDN_ADD_EPS(0);
    GDN_RSQRT(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_RS, 1);
    pack_tile(0, CB_RS);
    cb_push_back(CB_RS, 1);
    tile_regs_release();
    reduce_uninit();
    cb_pop_front(CB_SQO, HT);

#if defined(GDN_NORM_OWN) && GDN_SPLIT > 1
    // GDN_NORM_OWN: from here on only this core's NJ o tiles (j0 .. j0 + NJ - 1).  The statistic above needs all four; the
    // products, the sigmoid of z and the gate do not, and the writer sends only the owned gated tiles (the others are another
    // core's).  The same operations on each owned tile; the intermediate buffers hold NJ pages, CB_OUTG's owned pages are packed in
    // place and its other pages are never read.
    cb_wait_front(CB_RS, 1);
    reconfig_data_format(CB_ON, CB_RS);
    mul_bcast_cols_init(CB_ON, CB_RS);
    pack_reconfig_data_format(CB_NRM);
    cb_reserve_back(CB_NRM, NJ);
    tile_regs_acquire();
    for (uint32_t k = 0; k < NJ; ++k) {
        mul_tiles_bcast_cols(CB_ON, CB_RS, j0 + k, 0, k);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t k = 0; k < NJ; ++k) {
        pack_tile(k, CB_NRM);
    }
    tile_regs_release();
    cb_push_back(CB_NRM, NJ);
    cb_pop_front(CB_RS, 1);
    cb_pop_front(CB_ON, HT);

#if defined(GDN_ROW_OPS) && defined(GDN_REC_MERGED) && GDN_SPLIT == 2 && defined(GDN_NORMS_RNE) && defined(GDN_NORMS_HALF)
    // Preserve the BF16 weighted norm boundary with the same in-DST
    // half-step rounding used by the paired norms.
    cb_wait_front(CB_NRM, NJ);
    reconfig_data_format(CB_NRM, CB_W);
    mul_bcast_rows_init(CB_NRM, CB_W);
    tile_regs_acquire();
    for (uint32_t k = 0; k < NJ; ++k) {
        mul_tiles_bcast_rows(CB_NRM, CB_W, k, j0 + k, k);
    }
    for (uint32_t k = 0; k < NJ; ++k) {
        gdn_rne_row(k);
    }
    // Two owned columns fit in DST alongside both FP32 sigmoid tiles.
    // CB_SIG would store FP32 without rounding, so keep that result live.
    reconfig_data_format_srca(CB_Z);
    copy_init(CB_Z);
    sigmoid_tile_init<false>();
    for (uint32_t k = 0; k < NJ; ++k) {
        copy_tile(CB_Z, j0 + k, NJ + k);
        GDN_SIGMOID_Z(NJ + k);
    }
    mul_binary_tile_init();
    for (uint32_t k = 0; k < NJ; ++k) {
        GDN_GATE_MUL(k, NJ + k, k);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUTG);
    cb_reserve_back(CB_OUTG, HT);
    for (uint32_t k = 0; k < NJ; ++k) {
        pack_tile<true>(k, CB_OUTG, j0 + k);
    }
    tile_regs_release();
    cb_push_back(CB_OUTG, HT);
    cb_pop_front(CB_Z, HT);
    cb_pop_front(CB_NRM, NJ);
#else
    cb_wait_front(CB_NRM, NJ);
    reconfig_data_format(CB_NRM, CB_W);
    mul_bcast_rows_init(CB_NRM, CB_W);
    pack_reconfig_data_format(CB_NRMW);
    cb_reserve_back(CB_NRMW, NJ);
    tile_regs_acquire();
    for (uint32_t k = 0; k < NJ; ++k) {
        mul_tiles_bcast_rows(CB_NRM, CB_W, k, j0 + k, k);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t k = 0; k < NJ; ++k) {
        pack_tile(k, CB_NRMW);
    }
    tile_regs_release();
    cb_push_back(CB_NRMW, NJ);
    cb_pop_front(CB_NRM, NJ);

    reconfig_data_format_srca(CB_Z);
    copy_init(CB_Z);
    sigmoid_tile_init<false>();
    pack_reconfig_data_format(CB_SIG);
    cb_reserve_back(CB_SIG, NJ);
    tile_regs_acquire();
    for (uint32_t k = 0; k < NJ; ++k) {
        copy_tile(CB_Z, j0 + k, k);
        GDN_SIGMOID_Z(k);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t k = 0; k < NJ; ++k) {
        pack_tile(k, CB_SIG);
    }
    tile_regs_release();
    cb_push_back(CB_SIG, NJ);
    cb_pop_front(CB_Z, HT);

    cb_wait_front(CB_NRMW, NJ);
    cb_wait_front(CB_SIG, NJ);
    pack_reconfig_data_format(CB_OUTG);
    cb_reserve_back(CB_OUTG, HT);
    mul_binary_tile_init();
    for (uint32_t b = 0; b < NJ; b += 2) {
        const uint32_t pair = NJ - b < 2 ? NJ - b : 2;
        tile_regs_acquire();
        for (uint32_t k = 0; k < pair; ++k) {
            reconfig_data_format_srca(CB_NRMW);
            copy_init(CB_NRMW);
            copy_tile(CB_NRMW, b + k, 2 * k);
            reconfig_data_format_srca(CB_SIG);
            copy_init(CB_SIG);
            copy_tile(CB_SIG, b + k, 2 * k + 1);
            GDN_GATE_MUL(2 * k, 2 * k + 1, 2 * k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < pair; ++k) {
            pack_tile<true>(2 * k, CB_OUTG, j0 + b + k);  // the owned tile's own page: the writer reads it there
        }
        tile_regs_release();
    }
    cb_push_back(CB_OUTG, HT);
    cb_pop_front(CB_NRMW, NJ);
    cb_pop_front(CB_SIG, NJ);
#endif
#else
    cb_wait_front(CB_RS, 1);
    reconfig_data_format(CB_ON, CB_RS);
    mul_bcast_cols_init(CB_ON, CB_RS);
    pack_reconfig_data_format(CB_NRM);
    cb_reserve_back(CB_NRM, HT);
    tile_regs_acquire();
    for (uint32_t j = 0; j < HT; ++j) {
        mul_tiles_bcast_cols(CB_ON, CB_RS, j, 0, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < HT; ++j) {
        pack_tile(j, CB_NRM);
    }
    tile_regs_release();
    cb_push_back(CB_NRM, HT);
    cb_pop_front(CB_RS, 1);
    cb_pop_front(CB_ON, HT);

    cb_wait_front(CB_NRM, HT);
    reconfig_data_format(CB_NRM, CB_W);
    mul_bcast_rows_init(CB_NRM, CB_W);
    pack_reconfig_data_format(CB_NRMW);
    cb_reserve_back(CB_NRMW, HT);
    tile_regs_acquire();
    for (uint32_t j = 0; j < HT; ++j) {
        mul_tiles_bcast_rows(CB_NRM, CB_W, j, j, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < HT; ++j) {
        pack_tile(j, CB_NRMW);
    }
    tile_regs_release();
    cb_push_back(CB_NRMW, HT);
    cb_pop_front(CB_NRM, HT);

    reconfig_data_format_srca(CB_Z);
    copy_init(CB_Z);
    sigmoid_tile_init<false>();
    pack_reconfig_data_format(CB_SIG);
    cb_reserve_back(CB_SIG, HT);
    tile_regs_acquire();
    for (uint32_t j = 0; j < HT; ++j) {
        copy_tile(CB_Z, j, j);
        GDN_SIGMOID_Z(j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < HT; ++j) {
        pack_tile(j, CB_SIG);
    }
    tile_regs_release();
    cb_push_back(CB_SIG, HT);
    cb_pop_front(CB_Z, HT);

    cb_wait_front(CB_NRMW, HT);
    cb_wait_front(CB_SIG, HT);
    pack_reconfig_data_format(CB_OUTG);
    cb_reserve_back(CB_OUTG, HT);
    mul_binary_tile_init();
    for (uint32_t j0 = 0; j0 < HT; j0 += 2) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < 2; ++k) {
            reconfig_data_format_srca(CB_NRMW);
            copy_init(CB_NRMW);
            copy_tile(CB_NRMW, j0 + k, 2 * k);
            reconfig_data_format_srca(CB_SIG);
            copy_init(CB_SIG);
            copy_tile(CB_SIG, j0 + k, 2 * k + 1);
            GDN_GATE_MUL(2 * k, 2 * k + 1, 2 * k);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_OUTG);
        pack_tile(2, CB_OUTG);
        tile_regs_release();
    }
    cb_push_back(CB_OUTG, HT);
    cb_pop_front(CB_NRMW, HT);
    cb_pop_front(CB_SIG, HT);
#endif
}
}  // namespace

void kernel_main() {
    const uint32_t items = get_arg_val<uint32_t>(0);
    const uint32_t j0 = SPLIT > 1 ? get_arg_val<uint32_t>(1) : 0;
    compute_kernel_hw_startup(CB_S, CB_T, CB_CONVSUM);

    for (uint32_t item = 0; item < items; ++item) {
#ifdef GDN_GATES_FIRST
        {
            FUSED_ZONE("fz_gs_c_gates");
            gate_scalars();  // their tiles are read first (reader.cpp): the gates fill the wait for the conv's inputs
        }
#endif
        {
            FUSED_ZONE("fz_gs_c_wait");
            cb_wait_front(CB_P, 1);  // the first tile's group; the conv waits for the rest tile by tile
            cb_wait_front(CB_S, 3);
            cb_wait_front(CB_T, 4);
        }
        {
            FUSED_ZONE("fz_gs_c_conv_silu");
#ifdef GDN_PACKED
            conv_silu_packed();
#else
            conv_silu();
#endif
        }
#ifdef GDN_PACKED
        cb_pop_front(CB_P, 1);
        cb_pop_front(CB_S, 3);
        cb_pop_front(CB_T, 4);
#else
        cb_pop_front(CB_P, QKV_TILES);
        cb_pop_front(CB_S, 3 * QKV_TILES);
        cb_pop_front(CB_T, 4 * QKV_TILES);
#endif

        cb_wait_front(CB_QKV, 2 * HT);
        cb_wait_front(CB_SCALER, 2);  // reader-built, after the first conv inputs: tile 0 = 1.0 (sums), tile 1 = 1/128 (means)
        {
            FUSED_ZONE("fz_gs_c_l2_norms");
#if defined(GDN_NORMS_RNE)
            l2_norms_rne();
#elif defined(GDN_NORMS_PAIRED)
            l2_norms_paired();
#else
            l2_norm(0, CB_QROW);
            l2_norm(HT, CB_KROW);
#endif
        }
        cb_pop_front(CB_QKV, 2 * HT);

#ifndef GDN_GATES_FIRST
        {
            FUSED_ZONE("fz_gs_c_gates");
            gate_scalars();
        }
#endif
        {
            FUSED_ZONE("fz_gs_c_recurrence");
#ifdef GDN_REC_MERGED
            recurrence_merged(j0);
#else
            recurrence(j0);
#endif
        }
        {
            FUSED_ZONE("fz_gs_c_gated_norm");
            gated_norm(j0);
        }
    }
}
