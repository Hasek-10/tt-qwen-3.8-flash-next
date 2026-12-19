// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA stage 1, piece c: index scoring on one core's share of the block keys.  The keys are today's [blocks, 128] bf16
// tiles: a tile row is 32 blocks, four tiles wide.  For a tile row and each of the four index heads, four matmuls of
// the head's query row (one-row tiles, already divided by sqrt(128)) with the key tiles transposed give 32 partial
// scores; relu, then the sum over the heads: one row of 32 block scores out.
//
// CT args: 0 K_CB, 1 Q_CB, 2 OUT_CB, 3 the queries' offset in the region (16 one-row tiles: head h, tile t at 4 h + t)
// RT args: 0 tile rows, 1 region base
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "sfpu/ckernel_sfpu_converter.h"

constexpr uint32_t K_CB = get_compile_time_arg_val(0), Q_CB = get_compile_time_arg_val(1), OUT_CB = get_compile_time_arg_val(2);
constexpr uint32_t Q_OFF = get_compile_time_arg_val(3);
constexpr uint32_t INDEX_HEADS = 4, KEY_TILES = 4;

#ifdef TRISC_MATH
namespace qs {
using namespace sfpi;
// the first row of 32 values of dest tiles 0..3 (two vectors a face, two faces): d0 = relu(d0) + relu(d1) + relu(d2) + relu(d3)
inline void relu_sum4() {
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
}  // namespace qs
#endif

void kernel_main() {
    const uint32_t rows = get_arg_val<uint32_t>(0), base = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(Q_CB, K_CB, OUT_CB);
    UNPACK((get_local_cb_interface(Q_CB).fifo_rd_ptr = (base + Q_OFF) >> 4));
    for (uint32_t r = 0; r < rows; ++r) {
        matmul_block_init(Q_CB, K_CB, 1, 1, 1, 1);
        cb_wait_front(K_CB, KEY_TILES);
        tile_regs_acquire();
        for (uint32_t h = 0; h < INDEX_HEADS; ++h) {
            for (uint32_t t = 0; t < KEY_TILES; ++t) {
                matmul_block(Q_CB, K_CB, h * KEY_TILES + t, t, h, 1, 1, 1, 1);
            }
        }
        relu_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(qs::relu_sum4, 0, VectorMode::R)));
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(OUT_CB, 1);
        pack_tile(0, OUT_CB);
        cb_push_back(OUT_CB, 1);
        tile_regs_release();
        cb_pop_front(K_CB, KEY_TILES);
    }
}
