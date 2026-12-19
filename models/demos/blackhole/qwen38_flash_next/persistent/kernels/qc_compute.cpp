// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA stage 1 core, a streamer's TRISCs (see qc_common.h): the index scoring of this core's tile rows of block keys
// (qs_compute.cpp), then, when the hub has given the core its blocks, the attention product on them (qa_compute.cpp).
//
// Last, when the hub has multicast the four chips' gated values: this core's units of the output projection (an output
// tile and a source chip each: 50 weight tiles from the F ring, ten at a time, against one-row activation tiles).
//
// CT args: 0 K_CB, 1 QI_CB, 2 OUT_CB, 3 IN_CB, 4 T_CB, 5 Q_CB, 6 E_CB, 7 ONES_CB, 8 MASK_CB, 9 F_CB, 10 ACT_CB
// FRONT: first of all, on GO 1, this core's units of the projections (80 weight tiles each, against the gathered layer
// input); the scoring then waits for GO 2 (the index queries are in the region), and the later GO values are two higher.
//
// RT args: 0 tile rows to score, 1 region, 2 units, 3.. their words (2 arguments): activation tile | weight tiles << 16;
//          FRONT: 5 projection units, 6.. their words (3 arguments)
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "sfpu/ckernel_sfpu_converter.h"

constexpr uint32_t K_CB = get_compile_time_arg_val(0), QI_CB = get_compile_time_arg_val(1), OUT_CB = get_compile_time_arg_val(2);
constexpr uint32_t IN_CB = get_compile_time_arg_val(3), T_CB = get_compile_time_arg_val(4), Q_CB = get_compile_time_arg_val(5);
constexpr uint32_t E_CB = get_compile_time_arg_val(6), ONES_CB = get_compile_time_arg_val(7), MASK_CB = get_compile_time_arg_val(8);
constexpr uint32_t F_CB = get_compile_time_arg_val(9), ACT_CB = get_compile_time_arg_val(10);
#ifdef FRONT
constexpr uint32_t QC_GB = 2;
#else
constexpr uint32_t QC_GB = 0;
#endif
constexpr uint32_t QC_ACT = 20480, QC_GO_PROJ = 1, QC_GO_SCORE = 2, QC_GO_OUT = QC_GB + 7;
// the region's offsets (qc_common.h; that header is for the data-movement RISCs)
constexpr uint32_t QC_GO = 0, QC_FLAG = 384, QC_QI = 512, QC_Q = 1536, QC_ONES = 6144, QC_MASK = 8192;
constexpr uint32_t INDEX_HEADS = 4, KEY_TILES = 4, HEADS = 6, KT = 8, GT = 16;

#ifdef TRISC_MATH
namespace qs {
using namespace sfpi;
// the first row of 32 values of dest tiles 0..3: d0 = relu(d0) + relu(d1) + relu(d2) + relu(d3)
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

// One L1 word on all three threads: spin until it is at least `value` (signed distance), return it.
FORCE_INLINE uint32_t wait_word(uint32_t addr, uint32_t value) {
    volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(addr);
    uint32_t v;
    while (static_cast<int32_t>((v = *p) - value) < 0) {
        asm volatile("fence");
    }
    return v;
}

// One L1 word on all three threads: spin until it is not zero, return it (it is written once a launch).
FORCE_INLINE uint32_t wait_set(uint32_t addr) {
    volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(addr);
    uint32_t v;
    while ((v = *p) == 0) {
        asm volatile("fence");
    }
    return v;
}

FORCE_INLINE void to_pack() {
    tile_regs_commit();
    tile_regs_wait();
}

// One unit: kt weight tiles from the F ring, ten at a time, against the one-row activation tiles from a0; one row out.
FORCE_INLINE void unit(uint32_t a0, uint32_t kt) {
    tile_regs_acquire();
    for (uint32_t k0 = 0; k0 < kt; k0 += 10) {
        cb_wait_front(F_CB, 10);
        for (uint32_t k = 0; k < 10; ++k) {
            matmul_block(ACT_CB, F_CB, a0 + k0 + k, k, 0, 0, 1, 1, 1);
        }
        cb_pop_front(F_CB, 10);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(OUT_CB, 1);
    pack_tile(0, OUT_CB);
    cb_push_back(OUT_CB, 1);
    tile_regs_release();
}

template <typename CB>
FORCE_INLINE void pack_to(CB cb) {
    PACK((llk_pack_hw_configure<DST_ACCUM_MODE>(cb)));
    PACK((llk_pack_init<PackMode::Default>(cb)));
    PACK((llk_pack_dest_init<DST_ACCUM_MODE, PackMode::Default>(cb)));
}

void kernel_main() {
    const uint32_t rows = get_arg_val<uint32_t>(0), base = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(QI_CB, K_CB, OUT_CB);
    UNPACK((get_local_cb_interface(QI_CB).fifo_rd_ptr = (base + QC_QI) >> 4));
    UNPACK((get_local_cb_interface(Q_CB).fifo_rd_ptr = (base + QC_Q) >> 4));
    UNPACK((get_local_cb_interface(ONES_CB).fifo_rd_ptr = (base + QC_ONES) >> 4));
    UNPACK((get_local_cb_interface(MASK_CB).fifo_rd_ptr = (base + QC_MASK) >> 4));
    UNPACK((get_local_cb_interface(ACT_CB).fifo_rd_ptr = (base + QC_ACT) >> 4));

#ifdef FRONT
    // ---- the projections
    {
        const uint32_t units_p = get_arg_val<uint32_t>(5);
        if (units_p) {
            wait_word(base + QC_GO, QC_GO_PROJ);
            reconfig_data_format(F_CB, ACT_CB);
            matmul_block_init(ACT_CB, F_CB, 0, 1, 1, 1);
        }
        for (uint32_t u = 0; u < units_p; ++u) {
            const uint32_t word = get_arg_val<uint32_t>(6 + u);
            unit(word & 0xFFFF, word >> 16);
        }
    }
    wait_word(base + QC_GO, QC_GO_SCORE);
    reconfig_data_format(K_CB, QI_CB);
#endif
    // ---- the index scoring
    for (uint32_t r = 0; r < rows; ++r) {
        matmul_block_init(QI_CB, K_CB, 1, 1, 1, 1);
        cb_wait_front(K_CB, KEY_TILES);
        tile_regs_acquire();
        for (uint32_t h = 0; h < INDEX_HEADS; ++h) {
            for (uint32_t t = 0; t < KEY_TILES; ++t) {
                matmul_block(QI_CB, K_CB, h * KEY_TILES + t, t, h, 1, 1, 1, 1);
            }
        }
        relu_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(qs::relu_sum4, 0, VectorMode::R)));
        to_pack();
        cb_reserve_back(OUT_CB, 1);
        pack_tile(0, OUT_CB);
        cb_push_back(OUT_CB, 1);
        tile_regs_release();
        cb_pop_front(K_CB, KEY_TILES);
    }

    // ---- the attention on the blocks the hub gave this core
    wait_word(base + QC_GO, QC_GB + 6);
    const uint32_t flag = wait_set(base + QC_FLAG) & 0x7FFFFFFFu;
    const uint32_t groups = flag & 0xFF, partial = (flag >> 8) & 1;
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
    cb_pop_front(E_CB, HEADS * groups);
    cb_pop_front(T_CB, GT * groups);
    }

    // ---- the output projection's units
    const uint32_t units = get_arg_val<uint32_t>(2);
    if (units) {
        wait_word(base + QC_GO, QC_GO_OUT);
        reconfig_data_format(F_CB, ACT_CB);
        matmul_block_init(ACT_CB, F_CB, 0, 1, 1, 1);
    }
    for (uint32_t u = 0; u < units; ++u) {
        const uint32_t word = get_arg_val<uint32_t>(3 + u);
        unit(word & 0xFFFF, word >> 16);
    }
}
