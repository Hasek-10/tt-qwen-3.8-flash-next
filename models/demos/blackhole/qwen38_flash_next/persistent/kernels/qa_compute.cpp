// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA stage 1, piece a: the attention product on one core's share of the selected rows, 32 rows (a "group") at a time.
// A cache row is 1,024 bytes, V (256 bf16) then K (256 bf16), as today's packed cache; the reader lands 32 rows as one
// row-major block, which is 16 tile columns: V 0..7, K 8..15.
//
//   A  tilize every group's block in hardware (16 tiles a group, kept)
//   B  a group and a head: 8 matmuls of the head's query row (one-row tiles, already divided by 16) with the K tiles
//      transposed give the 32 scores; a partial last group adds a mask tile's column 0 (-100 on the rows that are not
//      there); exp on the SFPU; the six rows of e are packed
//   C  a head: over its groups, 8 matmuls of the e row with the V tiles accumulate sum e V (8 rows out); then sum e
//      (a matmul with a tile of ones; packed twice, so the hub has a whole SFPU vector of it)
//
// A core sends 6 x 8 rows of sum e V, then 6 x 2 rows of sum e; the sums over the cores and the division are not here.
//
// DBG (a define): 1 sends the six rows of scores of each group instead (no exp, no phase C); 2 the six rows of e; 3 the
// first tile row of each of a group's 16 tilized tiles is not available as a row, so 3 sends, a group, the 8 rows
// q_0 . K tile k for k = 0..7 separately (one matmul each, transposed), to tell a wrong tile from a wrong sum.
//
// CT args: 0 IN_CB, 1 T_CB, 2 Q_CB, 3 E_CB, 4 OUT_CB, 5 ONES_CB, 6 MASK_CB, 7 Q offset in the region (49 one-row tiles:
//          6 heads x 8, then the unit row), 8 the ones tile's offset, 9 the mask tile's offset
// RT args: 0 groups, 1 region base, 2 whether the last group is partial
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"

constexpr uint32_t IN_CB = get_compile_time_arg_val(0), T_CB = get_compile_time_arg_val(1), Q_CB = get_compile_time_arg_val(2);
constexpr uint32_t E_CB = get_compile_time_arg_val(3), OUT_CB = get_compile_time_arg_val(4), ONES_CB = get_compile_time_arg_val(5);
constexpr uint32_t MASK_CB = get_compile_time_arg_val(6);
constexpr uint32_t Q_OFF = get_compile_time_arg_val(7), ONES_OFF = get_compile_time_arg_val(8), MASK_OFF = get_compile_time_arg_val(9);
constexpr uint32_t HEADS = 6, KT = 8, GT = 16;

FORCE_INLINE void to_pack() {
    tile_regs_commit();
    tile_regs_wait();
}

void kernel_main() {
    const uint32_t groups = get_arg_val<uint32_t>(0), base = get_arg_val<uint32_t>(1), partial = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup<SrcOrder::Reverse>(Q_CB, T_CB, T_CB);
    if (groups == 0) {
        return;
    }
    UNPACK((get_local_cb_interface(Q_CB).fifo_rd_ptr = (base + Q_OFF) >> 4));
    UNPACK((get_local_cb_interface(ONES_CB).fifo_rd_ptr = (base + ONES_OFF) >> 4));
    UNPACK((get_local_cb_interface(MASK_CB).fifo_rd_ptr = (base + MASK_OFF) >> 4));

    // ---- A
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

    // the packer now writes one-row fp32 tiles (E_CB and OUT_CB have the same shape and format)
    PACK((llk_pack_hw_configure<DST_ACCUM_MODE>(E_CB)));
    PACK((llk_pack_init<PackMode::Default>(E_CB)));
    PACK((llk_pack_dest_init<DST_ACCUM_MODE, PackMode::Default>(E_CB)));

    // ---- B
    reconfig_data_format(T_CB, Q_CB);
    for (uint32_t g = 0; g < groups; ++g) {
        matmul_block_init(Q_CB, T_CB, 1, 1, 1, 1);  // again after every SFPU pass, as the streamers do after their sigmoid
        tile_regs_acquire();
        for (uint32_t h = 0; h < HEADS; ++h) {
            for (uint32_t k = 0; k < KT; ++k) {
                matmul_block(Q_CB, T_CB, h * KT + k, g * GT + KT + k, h, 1, 1, 1, 1);
            }
            if (partial && g + 1 == groups) {
                matmul_block(Q_CB, MASK_CB, HEADS * KT, 0, h, 1, 1, 1, 1);
            }
        }
#if !defined(DBG) || DBG == 2
        exp_tile_init<false>();
        for (uint32_t h = 0; h < HEADS; ++h) {
            exp_tile<false, false, InputClamping::ClampToNegative, 2>(h, VectorMode::R);
        }
#endif
        to_pack();
#ifdef DBG
        for (uint32_t h = 0; h < HEADS; ++h) {
            cb_reserve_back(OUT_CB, 1);
            pack_tile(h, OUT_CB);
            cb_push_back(OUT_CB, 1);
        }
        tile_regs_release();
#if DBG == 3
        tile_regs_acquire();
        for (uint32_t k = 0; k < KT; ++k) {
            matmul_block(Q_CB, T_CB, k, g * GT + KT + k, k, 1, 1, 1, 1);
        }
        to_pack();
        for (uint32_t k = 0; k < KT; ++k) {
            cb_reserve_back(OUT_CB, 1);
            pack_tile(k, OUT_CB);
            cb_push_back(OUT_CB, 1);
        }
        tile_regs_release();
#endif
#else
        cb_reserve_back(E_CB, HEADS);
        for (uint32_t h = 0; h < HEADS; ++h) {
            pack_tile(h, E_CB);
        }
        cb_push_back(E_CB, HEADS);
        tile_regs_release();
#endif
    }
#ifdef DBG
    cb_pop_front(T_CB, GT * groups);
    return;
#endif
    cb_wait_front(E_CB, HEADS * groups);

    // ---- C
    reconfig_data_format(T_CB, E_CB);  // the left operand is fp32 rows now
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
    cb_pop_front(E_CB, HEADS * groups);
    cb_pop_front(T_CB, GT * groups);
}
