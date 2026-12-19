// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Persistent strip matvec, TRISCs.  A unit is kt x n_out weight tiles in strip order: n_out output tile columns of kt
// k tiles each (kt = 20: a column's whole K chunk; kt = 5: columns of a hidden-unit slice's W2), each the
// partial y[n] = sum_k a[act_start + k] . W[k, n] with fp32 dest accumulation, one fp32 output tile per column (row 0
// carries the 32 outputs; the act tiles' row 0 is the activation, rows 1..31 zero).  (The DRAM-only arm runs no
// compute kernel: stream_writer drains the weight CB under DRAIN_W.)
//
// CT args: 0 w_cb, 1 act_cb, 2 out_cb, 3 K_MAX, 4 (unused)
// RT args: 0 n_steps, 1 n_units, 2.. per unit act_start | kt << 16 | n_out << 24
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"

constexpr uint32_t W_CB = get_compile_time_arg_val(0);
constexpr uint32_t ACT_CB = get_compile_time_arg_val(1);
constexpr uint32_t OUT_CB = get_compile_time_arg_val(2);
constexpr uint32_t K_MAX = get_compile_time_arg_val(3);
constexpr uint32_t KB = get_compile_time_arg_val(4);

void kernel_main() {
    const uint32_t n_steps = get_arg_val<uint32_t>(0);
    const uint32_t n_units = get_arg_val<uint32_t>(1);
    if (n_units == 0) {
        return;
    }
    compute_kernel_hw_startup<SrcOrder::Reverse>(ACT_CB, W_CB, OUT_CB);
    matmul_block_init(ACT_CB, W_CB, 0, 1, 1, 1);
    cb_wait_front(ACT_CB, K_MAX);
    for (uint32_t s = 0; s < n_steps; ++s) {
        for (uint32_t u = 0; u < n_units; ++u) {
            const uint32_t word = get_arg_val<uint32_t>(2 + u);
            const uint32_t a0 = word & 0xFFFF;
            const uint32_t kt = (word >> 16) & 0xFF;
            const uint32_t n_out = word >> 24;
            const uint32_t tiles = kt * n_out;
            cb_wait_front(W_CB, tiles);
            for (uint32_t o = 0; o < n_out; ++o) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < kt; ++k) {
                    matmul_block(ACT_CB, W_CB, a0 + k, o * kt + k, 0, 0, 1, 1, 1);
                }
                tile_regs_commit();
                cb_reserve_back(OUT_CB, 1);
                tile_regs_wait();
                pack_tile(0, OUT_CB);
                tile_regs_release();
                cb_push_back(OUT_CB, 1);
            }
            cb_pop_front(W_CB, tiles);
        }
    }
}
