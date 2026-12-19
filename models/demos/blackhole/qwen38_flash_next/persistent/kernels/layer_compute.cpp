// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Layer skeleton, TRISCs: per phase, wait the reader's gate token (the phase's activation exists), run the phase's
// matvec units (stream_compute.cpp's unit: n_out output columns of kt k tiles), pop the token.
// Phases A and B read the F ring (bf16), C the W ring (bfp4): the unpacker's srcA format is switched between them.
//
// CT args: 0 F_CB, 1 W_CB, 2 ACT_CB, 3 GATE_CB, 4 OUT_CB, 5 K_MAX
// RT args: 0 n_steps, 1 units A, 2 units B, 3 units C, 4.. per unit act_start | kt << 16 | n_out << 24 (A, B, C)
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

constexpr uint32_t F_CB = get_compile_time_arg_val(0);
constexpr uint32_t W_CB = get_compile_time_arg_val(1);
constexpr uint32_t ACT_CB = get_compile_time_arg_val(2);
constexpr uint32_t GATE_CB = get_compile_time_arg_val(3);
constexpr uint32_t OUT_CB = get_compile_time_arg_val(4);
constexpr uint32_t K_MAX = get_compile_time_arg_val(5);

FORCE_INLINE void units(uint32_t cb, uint32_t first, uint32_t count) {
    for (uint32_t u = 0; u < count; ++u) {
        const uint32_t word = get_arg_val<uint32_t>(4 + first + u);
        const uint32_t a0 = word & 0xFFFF;
        const uint32_t kt = (word >> 16) & 0xFF;
        const uint32_t n_out = word >> 24;
        const uint32_t tiles = kt * n_out;
        cb_wait_front(cb, tiles);
        for (uint32_t o = 0; o < n_out; ++o) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < kt; ++k) {
                matmul_block(ACT_CB, cb, a0 + k, o * kt + k, 0, 0, 1, 1, 1);
            }
            tile_regs_commit();
            cb_reserve_back(OUT_CB, 1);
            tile_regs_wait();
            pack_tile(0, OUT_CB);
            tile_regs_release();
            cb_push_back(OUT_CB, 1);
        }
        cb_pop_front(cb, tiles);
    }
}

void kernel_main() {
    const uint32_t n_steps = get_arg_val<uint32_t>(0);
    const uint32_t n_a = get_arg_val<uint32_t>(1);
    const uint32_t n_b = get_arg_val<uint32_t>(2);
    const uint32_t n_c = get_arg_val<uint32_t>(3);
    compute_kernel_hw_startup<SrcOrder::Reverse>(ACT_CB, F_CB, OUT_CB);
    matmul_block_init(ACT_CB, F_CB, 0, 1, 1, 1);
    cb_wait_front(ACT_CB, K_MAX);
    for (uint32_t s = 0; s < n_steps; ++s) {
        cb_wait_front(GATE_CB, 1);
        units(F_CB, 0, n_a);
        cb_pop_front(GATE_CB, 1);
        cb_wait_front(GATE_CB, 1);
        units(F_CB, n_a, n_b);
        cb_pop_front(GATE_CB, 1);
        reconfig_data_format_srca(F_CB, W_CB);
        matmul_block_init(ACT_CB, W_CB, 0, 1, 1, 1);
        cb_wait_front(GATE_CB, 1);
        units(W_CB, n_a + n_b, n_c);
        cb_pop_front(GATE_CB, 1);
        reconfig_data_format_srca(W_CB, F_CB);
        matmul_block_init(ACT_CB, F_CB, 0, 1, 1, 1);
    }
}
