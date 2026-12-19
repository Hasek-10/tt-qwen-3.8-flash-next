// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Several rows a step, a streamer's TRISCs.  Activations are 1x32 bf16 tiles; the act region has one part a phase with
// the rows side by side, so row r's tile is r x (the phase's tiles a row) after row 0's.
//   Fixed units: one matmul call applies every row to a loaded weight tile (rt_dim = ROWS, rows a stride apart).
//   ROW_CALLS (a fallback, slower): one call a row.
//   W01: each expert of the union once, applied to the rows that chose it; one output tile a row.
//   W2 and the shared down: 2 x ROWS output columns accumulate in dest over the union, MAX_ACC at a time; every batch
//   goes over the same tiles in L1.
// Outputs in order: a fixed unit's columns, rows inside a column; the union's experts, rows inside an expert; then the
// 2 x ROWS columns, rows inside a column.  dest: fp32, full sync (8 tiles).  All three threads read the union's words.
//
// CT args: 0 F_CB, 1 W_CB, 2 V_CB, 3 ACT_CB, 4 OUT_CB, 5 and 6 row 0's act index of the two slabs of h', 7 pairs, 8 MAXU
// Defines: STR_U, STR_LR, STR_BLK, STR_H (act tiles a row in each fixed phase's part)
// RT args: 0 n_steps, 1 act address, 2 union address, 3 GO address (ROWS words, 16 bytes apart), 4 W01 act index,
//          5.. units of each fixed phase, then the fixed units' words (fl_compute.cpp)
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "mr_union.h"

constexpr uint32_t F_CB = get_compile_time_arg_val(0), W_CB = get_compile_time_arg_val(1), V_CB = get_compile_time_arg_val(2);
constexpr uint32_t ACT_CB = get_compile_time_arg_val(3), OUT_CB = get_compile_time_arg_val(4);
constexpr uint32_t HP0 = get_compile_time_arg_val(5), HP1 = get_compile_time_arg_val(6);
constexpr uint32_t SLAB = 32;  // act tiles of one row in a slab of h'
constexpr uint32_t PAIRS = get_compile_time_arg_val(7), MAXU = get_compile_time_arg_val(8);
constexpr uint32_t FIXED = 2 * PAIRS + 2, PH = 2 * PAIRS + 5;
constexpr uint32_t OUT2 = 2, K2 = 5, MAX_ACC = 8;
#ifdef ROW_CALLS
constexpr uint32_t RT = 1;
#else
constexpr uint32_t RT = ROWS;
#endif

static uint32_t go;

// act tiles between two rows in fixed phase p: GRD and GRU of each pair, RTR, SHG
constexpr uint32_t stride_of(uint32_t p) { return p < 2 * PAIRS ? ((p & 1) ? STR_LR : STR_U) : (p == 2 * PAIRS ? STR_BLK : STR_H); }
// tile t of row r's h' (ten experts' 5 tiles each, then the shared expert's)
FORCE_INLINE uint32_t hp(uint32_t r, uint32_t t) { return t < SLAB ? HP0 + r * SLAB + t : HP1 + r * SLAB + t - SLAB; }

#if defined(TRISC_MATH) && defined(GATE_SIGMOID_FAST)
// The gate's sigmoid with the library's bf16-accurate exp and one Newton step of the reciprocal, left in fp32 (the
// library's own bf16 form also rounds the result).  Two SFPU vectors hold a face's row.
inline void gate_sigmoid() {
    for (int d = 0; d < 2; ++d) {
        sfpi::dst_reg[0] = ckernel::sfpu::_sfpu_sigmoid_<false>(sfpi::dst_reg[0]);
        sfpi::dst_reg++;
    }
}
#endif

FORCE_INLINE uint32_t l1(uint32_t addr) { return *reinterpret_cast<volatile uint32_t*>(addr); }

FORCE_INLINE void wait_word(uint32_t addr, uint32_t value) {
    while (static_cast<int32_t>(l1(addr) - value) < 0) {
        asm volatile("fence");
    }
}
FORCE_INLINE void wait_row(uint32_t r, uint32_t value) { UNPACK((wait_word(go + 16 * r, value))); }
FORCE_INLINE void wait_rows(uint32_t value) {
    for (uint32_t r = 0; r < ROWS; ++r) {
        wait_row(r, value);
    }
}

FORCE_INLINE void emit(uint32_t n) {
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t o = 0; o < n; ++o) {
        cb_reserve_back(OUT_CB, 1);
        pack_tile(o, OUT_CB);
        cb_push_back(OUT_CB, 1);
    }
    tile_regs_release();
}

FORCE_INLINE void weights(uint32_t from, uint32_t cb, uint32_t rows, uint32_t stride = 1) {
    if (from != cb) {
        reconfig_data_format_srca(from, cb);
    }
    matmul_block_init(ACT_CB, cb, 0, 1, rows, rows > 1 ? stride : 1);
}

FORCE_INLINE void fixed_unit(uint32_t word, bool gate, uint32_t stride) {
    const uint32_t a0 = word & 0xFFFF, kt = (word >> 16) & 0xFF, n_out = word >> 24;
    cb_wait_front(F_CB, kt * n_out);
    tile_regs_acquire();
    for (uint32_t o = 0; o < n_out; ++o) {
        for (uint32_t k = 0; k < kt; ++k) {
            for (uint32_t r = 0; r < ROWS; r += RT) {
                matmul_block(ACT_CB, F_CB, r * stride + a0 + k, o * kt + k, o * ROWS + r, 0, 1, RT, RT > 1 ? stride : 1);
            }
        }
    }
    if (gate) {
        sigmoid_tile_init();
        for (uint32_t d = 0; d < n_out * ROWS; ++d) {
#ifdef GATE_SIGMOID_FAST
            MATH((_llk_math_eltwise_unary_sfpu_params_(gate_sigmoid, d, VectorMode::R)));
#else
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::calculate_sigmoid<false, true, 2>, d, VectorMode::R)));
#endif
        }
    }
    emit(n_out * ROWS);
    cb_pop_front(F_CB, kt * n_out);
    if (gate) {
        weights(F_CB, F_CB, RT, stride);
    }
}

void kernel_main() {
    const uint32_t n_steps = get_arg_val<uint32_t>(0);
    const uint32_t act = get_arg_val<uint32_t>(1);
    const uint32_t ids = get_arg_val<uint32_t>(2);
    go = get_arg_val<uint32_t>(3);
    const uint32_t w01_act = get_arg_val<uint32_t>(4);
    compute_kernel_hw_startup<SrcOrder::Reverse>(ACT_CB, F_CB, OUT_CB);
    weights(F_CB, F_CB, RT, stride_of(0));
    UNPACK((get_local_cb_interface(ACT_CB).fifo_rd_ptr = act >> 4));
    for (uint32_t s = 0; s < n_steps; ++s) {
        uint32_t arg = 5 + FIXED;
        for (uint32_t p = 0; p < FIXED; ++p) {
            const uint32_t n = get_arg_val<uint32_t>(5 + p);
            if (n == 0) {
                continue;
            }
            wait_rows(PH * s + 1 + p);
            weights(F_CB, F_CB, RT, stride_of(p));
            for (uint32_t u = 0; u < n; ++u) {
                fixed_unit(get_arg_val<uint32_t>(arg++), p < 2 * PAIRS && (p & 1), stride_of(p));
            }
        }

        wait_word(go, PH * s + PH - 2);  // the union is there (every thread)
        asm volatile("fence");
        const uint32_t u = l1(ids);
        weights(F_CB, W_CB, 1);
        for (uint32_t e = 0; e < u; ++e) {
            const uint32_t word = l1(ids + 4 + 4 * e);
            cb_wait_front(W_CB, 20);
            tile_regs_acquire();
            uint32_t d = 0;
            for (uint32_t r = 0; r < ROWS; ++r) {
                if (mr_place(word, r) == MR_NOT_CHOSEN) {
                    continue;
                }
                for (uint32_t k = 0; k < 20; ++k) {
                    matmul_block(ACT_CB, W_CB, r * STR_H + w01_act + k, k, d, 0, 1, 1, 1);
                }
                ++d;
            }
            emit(d);
            cb_pop_front(W_CB, 20);
        }

        for (uint32_t a0 = 0; a0 < OUT2 * ROWS; a0 += MAX_ACC) {  // column a: output column a / ROWS of row a % ROWS
            const uint32_t n = OUT2 * ROWS - a0 < MAX_ACC ? OUT2 * ROWS - a0 : MAX_ACC;
            if (a0) {
                weights(F_CB, V_CB, 1);
            }
            tile_regs_acquire();
            for (uint32_t e = 0; e < u; ++e) {
                const uint32_t word = l1(ids + 4 + 4 * e);
                cb_wait_front(V_CB, (e + 1) * OUT2 * K2);
                for (uint32_t d = 0; d < n; ++d) {
                    const uint32_t o = (a0 + d) / ROWS, r = (a0 + d) % ROWS, place = mr_place(word, r);
                    if (place == MR_NOT_CHOSEN) {
                        continue;
                    }
                    wait_row(r, PH * s + (place < 6 ? PH - 1 : PH));  // the first slab of h' holds places 0-5 whole
                    for (uint32_t k = 0; k < K2; ++k) {
                        matmul_block(ACT_CB, V_CB, hp(r, place * K2 + k), (e * OUT2 + o) * K2 + k, d, 0, 1, 1, 1);
                    }
                }
            }
            weights(V_CB, F_CB, 1);
            cb_wait_front(F_CB, OUT2 * K2);
            for (uint32_t d = 0; d < n; ++d) {
                const uint32_t o = (a0 + d) / ROWS, r = (a0 + d) % ROWS;
                wait_row(r, PH * s + PH);
                for (uint32_t k = 0; k < K2; ++k) {
                    matmul_block(ACT_CB, F_CB, hp(r, MR_PICKS * K2 + k), o * K2 + k, d, 0, 1, 1, 1);
                }
            }
            emit(n);
        }
        cb_pop_front(F_CB, OUT2 * K2);
        cb_wait_front(V_CB, MAXU * OUT2 * K2);
        cb_pop_front(V_CB, MAXU * OUT2 * K2);
        weights(F_CB, F_CB, RT, stride_of(0));
    }
}
