// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Functional layer, a streamer's TRISCs: matvecs only.  Activations are 1x32 bf16 tiles (64 contiguous bytes) in an L1
// region the hub multicasts into; outputs are 1x32 fp32 tiles (128 contiguous bytes).  The unpacker waits for GO
// itself (phase p of step s: GO >= PH s + p); math and pack follow its tiles.
//
// The GRU units (the gate's matvec) return sigmoid(z).
//
// A unit (word: act index | kt << 16 | n_out << 24) is n_out output columns of kt weight tiles each.  After the fixed
// units and the ten gate|up units, the last block keeps OUT2 columns in dest across the ten W2 slices and the shared
// expert's: y[n] = sum_e h'_e . W2_e[:, n].
//
// CT args: 0 F_CB, 1 W_CB, 2 ACT_CB, 3 OUT_CB, 4 GO offset in the act region, 5 first act index of h',
//          6 gated-residual pairs (1 or 2)
// RT args: 0 n_steps, 1 act address, 2 W01 act index, 3.. units of each fixed phase (GRD and GRU per pair, RTR, SHG),
//          then the fixed units' words
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

constexpr uint32_t F_CB = get_compile_time_arg_val(0);
constexpr uint32_t W_CB = get_compile_time_arg_val(1);
constexpr uint32_t ACT_CB = get_compile_time_arg_val(2);
constexpr uint32_t OUT_CB = get_compile_time_arg_val(3);
constexpr uint32_t GO_OFF = get_compile_time_arg_val(4);
constexpr uint32_t HP = get_compile_time_arg_val(5);
constexpr uint32_t PAIRS = get_compile_time_arg_val(6);
constexpr uint32_t FIXED = 2 * PAIRS + 2, PH = 2 * PAIRS + 5;
#ifndef TAIL
#define TAIL 0  // fixed phases after the step's own (a one-shot launch's read for the next layer): GO PH s + PH + 1 + k, their
                // unit counts after the fixed phases' counts and their words after the fixed phases' words; odd ones are gates
#endif
#ifndef PRE
#define PRE 0  // 1: a fixed phase before the step's own (a one-shot launch's GDN output projection): GO PH s + 1, and every
               // other GO value one later; its unit count after the tail phases' counts, its words before all others
#endif
constexpr uint32_t N_SEL = 10, OUT2 = 2, K2 = 5;
#ifndef W_FIDELITY
#define W_FIDELITY 0  // the expert weights' (W_CB, bfp4) matmul fidelity: 0 MATH_FIDELITY; 3 HiFi3, HiFi4's bits for bfp4 (NOTES 27)
#endif

// matmul_block_init / matmul_block (one tile, no transpose) at the expert weights' fidelity when W (W_FIDELITY != 0): the same
// unpacker calls, and the math programmed for that fidelity, dynamic throttle included.  Every switch between the weights' CBs goes
// through an init, so the fixed weights' matmuls always run at the kernel's MATH_FIDELITY.
template <bool W>
FORCE_INLINE void mm_init(uint32_t cb) {
    if constexpr (W && W_FIDELITY != 0) {
        constexpr auto F = static_cast<ckernel::MathFidelity>(W_FIDELITY);
        state_configure(cb, ACT_CB, __builtin_LINE());
        UNPACK((llk_unpack_AB_matmul_init(ACT_CB, cb, 0, 1, 1, 1)));
        MATH((llk_math_matmul_init<F, MM_THROTTLE>(ACT_CB, cb, 0, 1, 1)));
#ifdef ARCH_BLACKHOLE
        MATH((throttled_mop_status = 0));
#endif
    } else {
        matmul_block_init(ACT_CB, cb, 0, 1, 1, 1);
    }
}
#ifdef TRISC_MATH
template <ckernel::MathFidelity F>
FORCE_INLINE void mm_math(uint32_t cb, uint32_t idst) {
#ifdef ARCH_BLACKHOLE
    if (*(throttle_ptr) % 2) {
        if (throttled_mop_status != 1) {
            llk_math_matmul_init<F, MM_THROTTLE_MAX>(ACT_CB, cb, 0, 1, 1);
            throttled_mop_status = 1;
        }
        llk_math_matmul<F, MM_THROTTLE_MAX>(idst, 1, 1);
        return;
    }
    if (throttled_mop_status != 0) {
        llk_math_matmul_init<F, MM_THROTTLE>(ACT_CB, cb, 0, 1, 1);
        throttled_mop_status = 0;
    }
#endif
    llk_math_matmul<F, MM_THROTTLE>(idst, 1, 1);
}
#endif
template <bool W>
FORCE_INLINE void mm(uint32_t cb, uint32_t i0, uint32_t i1, uint32_t idst) {
    if constexpr (W && W_FIDELITY != 0) {
        state_configure(cb, ACT_CB, __builtin_LINE());
        UNPACK((llk_unpack_AB_matmul(ACT_CB, cb, i0, i1, 1, 1, 1)));
        MATH((mm_math<static_cast<ckernel::MathFidelity>(W_FIDELITY)>(cb, idst)));
    } else {
        matmul_block(ACT_CB, cb, i0, i1, idst, 0, 1, 1, 1);
    }
}

FORCE_INLINE void wait_go(uint32_t addr, uint32_t value) {
#ifdef TRISC_UNPACK
    volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(addr);
    while (static_cast<int32_t>(*p - value) < 0) {
        asm volatile("fence");
    }
#endif
}

FORCE_INLINE void emit(uint32_t n) {
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t o = 0; o < n; ++o) {  // one page at a time: a core's outputs a step need not divide the ring
        cb_reserve_back(OUT_CB, 1);
        pack_tile(o, OUT_CB);
        cb_push_back(OUT_CB, 1);
    }
    tile_regs_release();
}

template <bool SIGMOID, bool W = false>
FORCE_INLINE void unit(uint32_t cb, uint32_t a0, uint32_t kt, uint32_t n_out) {
#ifdef F_RING
    // The ring is shorter than a step's strip: ten tiles at a time (the reader's chunk; kt is a multiple of ten), so no
    // batch lies on both sides of the ring's end.
    tile_regs_acquire();
    for (uint32_t o = 0; o < n_out; ++o) {
        for (uint32_t k0 = 0; k0 < kt; k0 += 10) {
            cb_wait_front(cb, 10);
            for (uint32_t k = 0; k < 10; ++k) {
                mm<W>(cb, a0 + k0 + k, k, o);
            }
            cb_pop_front(cb, 10);
        }
    }
#else
    cb_wait_front(cb, kt * n_out);
    tile_regs_acquire();
    for (uint32_t o = 0; o < n_out; ++o) {
        for (uint32_t k = 0; k < kt; ++k) {
            mm<W>(cb, a0 + k, o * kt + k, o);
        }
    }
#endif
    if constexpr (SIGMOID) {  // the 32 values of each output row: two faces, two SFPU vectors each
        sigmoid_tile_init();
        for (uint32_t o = 0; o < n_out; ++o) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::calculate_sigmoid<false, true, 2>, o, VectorMode::R)));
        }
    }
    emit(n_out);
#ifndef F_RING
    cb_pop_front(cb, kt * n_out);
#endif
    if constexpr (SIGMOID) {
        mm_init<W>(cb);
    }
}

template <bool W>
FORCE_INLINE void to_weights(uint32_t from, uint32_t cb) {
    reconfig_data_format_srca(from, cb);
    mm_init<W>(cb);
}

void kernel_main() {
    const uint32_t n_steps = get_arg_val<uint32_t>(0);
    const uint32_t act = get_arg_val<uint32_t>(1);
    const uint32_t w01_act = get_arg_val<uint32_t>(2);
    const uint32_t go = act + GO_OFF;
    compute_kernel_hw_startup<SrcOrder::Reverse>(ACT_CB, F_CB, OUT_CB);
    matmul_block_init(ACT_CB, F_CB, 0, 1, 1, 1);
    UNPACK((get_local_cb_interface(ACT_CB).fifo_rd_ptr = act >> 4));
    for (uint32_t s = 0; s < n_steps; ++s) {
        uint32_t arg = 3 + FIXED + TAIL + PRE;
#if PRE
        {
            const uint32_t n = get_arg_val<uint32_t>(3 + FIXED + TAIL);
            if (n) {
                wait_go(go, PH * s + 1);
            }
            for (uint32_t u = 0; u < n; ++u) {
                const uint32_t word = get_arg_val<uint32_t>(arg++);
                unit<false>(F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
            }
        }
#endif
        for (uint32_t p = 0; p < FIXED; ++p) {
            const uint32_t n = get_arg_val<uint32_t>(3 + p);
            if (n == 0) {
                continue;
            }
            wait_go(go, PH * s + 1 + p + PRE);
            for (uint32_t u = 0; u < n; ++u) {
                const uint32_t word = get_arg_val<uint32_t>(arg++);
                if (p < 2 * PAIRS && (p & 1)) {
                    unit<true>(F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                } else {
                    unit<false>(F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                }
            }
        }
        to_weights<true>(F_CB, W_CB);
        for (uint32_t e = 0; e < N_SEL; ++e) {  // the weights arrive only after the ids' GO, which follows h's
            unit<false, true>(W_CB, w01_act, 20, 1);
        }
        tile_regs_acquire();
        for (uint32_t e = 0; e < N_SEL; ++e) {
            if (e == 0) {
                wait_go(go, PH * s + PH - 1 + PRE);  // the first slab of h' holds experts 0-5 whole
            } else if (e == 6) {
                wait_go(go, PH * s + PH + PRE);
            }
            cb_wait_front(W_CB, OUT2 * K2);
            for (uint32_t o = 0; o < OUT2; ++o) {
                for (uint32_t k = 0; k < K2; ++k) {
                    mm<true>(W_CB, HP + e * K2 + k, o * K2 + k, o);
                }
            }
            cb_pop_front(W_CB, OUT2 * K2);
        }
        to_weights<false>(W_CB, F_CB);
        cb_wait_front(F_CB, OUT2 * K2);
        for (uint32_t o = 0; o < OUT2; ++o) {
            for (uint32_t k = 0; k < K2; ++k) {
                matmul_block(ACT_CB, F_CB, HP + N_SEL * K2 + k, o * K2 + k, o, 0, 1, 1, 1);
            }
        }
        emit(OUT2);
        cb_pop_front(F_CB, OUT2 * K2);
#if TAIL
        for (uint32_t k = 0; k < TAIL; ++k) {
            const uint32_t n = get_arg_val<uint32_t>(3 + FIXED + k);
            if (n == 0) {
                continue;
            }
            wait_go(go, PH * s + PH + 1 + k + PRE);
            for (uint32_t u = 0; u < n; ++u) {
                const uint32_t word = get_arg_val<uint32_t>(arg++);
                if (k & 1) {
                    unit<true>(F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                } else {
                    unit<false>(F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                }
            }
        }
#endif
    }
}
