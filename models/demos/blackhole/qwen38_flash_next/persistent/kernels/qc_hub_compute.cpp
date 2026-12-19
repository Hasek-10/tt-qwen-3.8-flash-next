// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA stage 1 core, the hub's TRISCs (qa_hub_compute.cpp, then the output projection's sum): on a second token the four
// source chips' partial slabs (640 fp32 values each, unpacked straight to dest) are summed on the SFPU and packed as the
// attention output.
//
// The hub's part of the attention product: the cores' partial sums added up, the division by sum e, and
// the gate.  A core's slot is two fp32 slabs.  Slab A holds sum e V of heads 0..3 (head h is values 256 h .. 256 h +
// 255, one face); slab B holds heads 4 and 5 in its first two faces and, in its third, 64 copies of each head's sum e
// (head h at values 64 h), so each is two whole SFPU vectors.  The gate is two bf16 slabs laid out like A and B.
//
// The sums over the cores run on the FPU (its sources keep 11 bits of each partial).  Out: the gated values, bf16, two
// slabs: head-major, 1,536 values in the first 3,072 bytes.
//
// FRONT: before all that, on a first token, the projections' rows (fp32, in 25 slots of 4,096 bytes: IQ, IQS, K, KS, V,
// Q0-5, QS0-5, RING0-3, RINGS0-3; an "S" slot holds the vector's first two tiles swapped) become
//   the index query      (x A + xs B) r, r = rsqrt(mean x^2 + eps); A = (1 + w) cos / sqrt(128), B = (1 + w)[swapped] (-+sin) / sqrt(128)
//   the cache row        V, then the key normed and rotated the same way
//   the six query rows   normed, rotated, divided by 16
//   the block key        when the token completes a block: the mean of the four raw keys, normed and rotated at the block's start
// The A and B slabs are given per position (eight fp32 slabs: index query, key, query, block key).  mean x^2 is a
// tile-wise square on the FPU and a scalar reduce, one vector a tile.  The gate is then two fp32 slabs written by the
// streamers, not the bf16 ones.
//
// CT args: 0 VG, 1 VH (fp32 views), 2 VB (bf16 view), 3 TOK, 4 OUT_CB, 5 the partials' offset, 6 the gate's offset, 7 VF
//          (fp32 view, unpacked to dest), 8 O2_CB, 9 the output projection's partial slabs' offset; FRONT: 10 X2_CB, 11
//          SS_CB, 12 RC_CB, 13 M_CB (fp32), 14 O1_CB, 15 Q_CB (bf16), 16 the slots' offset, 17 the A/B slabs' offset, 18
//          the ones tile's offset, 19 the fp32 gate's offset, 20 eps as fp32 bits
// RT args: 0 region base, 1 cores (slots); FRONT: 2 whether the token completes a block
// RT args: 0 region base, 1 cores (slots)
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t VG = get_compile_time_arg_val(0), VH = get_compile_time_arg_val(1), VB = get_compile_time_arg_val(2);
constexpr uint32_t TOK = get_compile_time_arg_val(3), OUT_CB = get_compile_time_arg_val(4);
constexpr uint32_t PART_OFF = get_compile_time_arg_val(5), GATE_OFF = get_compile_time_arg_val(6);
constexpr uint32_t VF = get_compile_time_arg_val(7), O2_CB = get_compile_time_arg_val(8), OUTP_OFF = get_compile_time_arg_val(9);
constexpr uint32_t SLOT = 8192;
#ifdef FRONT
constexpr uint32_t X2_CB = get_compile_time_arg_val(10), SS_CB = get_compile_time_arg_val(11), RC_CB = get_compile_time_arg_val(12);
constexpr uint32_t M_CB = get_compile_time_arg_val(13), O1_CB = get_compile_time_arg_val(14), Q_CB = get_compile_time_arg_val(15);
constexpr uint32_t SLOTS = get_compile_time_arg_val(16), AB = get_compile_time_arg_val(17), ONES = get_compile_time_arg_val(18);
constexpr uint32_t GATEF = get_compile_time_arg_val(19), EPS_BITS = get_compile_time_arg_val(20);
// slots
#ifdef STEP
// STEP: nine slots (IQ, K, V, Q0-5), the swapped pairs apart (256 bytes each: IQ, K, Q0-5); CT arg 17 is the rotation
// weights' tile, 21 the swapped pairs' offset, 22 the cos|sin rows' offset, 23 O3_CB (the output as bf16).  RT arg 3:
// this layer's ring tile (an offset in the region).
constexpr uint32_t S_IQ = 0, S_K = 1, S_V = 2, S_Q = 3, SS_IQ = 0, SS_K = 1, SS_Q = 2;
constexpr uint32_t SS_OFF = get_compile_time_arg_val(21), CS_OFF = get_compile_time_arg_val(22), O3_CB = get_compile_time_arg_val(23);
// the weight tile's vectors: A of the index query 0-3, of the key 4-11, of the query 12-19, of the block key 20-23; B (two
// vectors each) 24, 26, 28, 30
constexpr uint32_t WA_IQ = 0, WA_K = 4, WA_Q = 12, WA_BK = 20, WB_IQ = 24, WB_K = 26, WB_Q = 28, WB_BK = 30;
#else
constexpr uint32_t S_IQ = 0, S_IQS = 1, S_K = 2, S_KS = 3, S_V = 4, S_Q = 5, S_QS = 11, S_RING = 17, S_RINGS = 21;
#endif
#endif

#ifdef TRISC_MATH
#include "sfpu/ckernel_sfpu_sigmoid.h"
namespace qa {
using namespace sfpi;
constexpr uint32_t T = 32;  // dst_reg entries a tile; a face is 8 of them
// the eight vectors at AT (one head's sum e V) times 1 / the vector at Z (its sum e): two Newton steps on the SFPU's estimate
template <uint32_t AT, uint32_t Z>
inline void divide_head() {
    vFloat z = dst_reg[Z];
    vFloat r = approx_recip(z);
    r = r * (2.0f - z * r);
    r = r * (2.0f - z * r);
#pragma GCC unroll 8
    for (uint32_t v = 0; v < 8; ++v) {
        dst_reg[AT + v] = dst_reg[AT + v] * r;
    }
}
// d0, d1: the summed slabs A and B.  Every head's sum e V becomes sum e V / sum e.
inline void divide() {
    divide_head<0, T + 16>();
    divide_head<8, T + 18>();
    divide_head<16, T + 20>();
    divide_head<24, T + 22>();
    divide_head<T, T + 24>();
    divide_head<T + 8, T + 26>();
}
// N vectors of the tile at dst_reg, times sigmoid of the tile two after it (the gate)
template <int N>
inline void gate() {
    for (int d = 0; d < N; ++d) {
        vFloat g = ckernel::sfpu::_sfpu_sigmoid_<true>(dst_reg[2 * T]);
        dst_reg[0] = dst_reg[0] * g;
        dst_reg++;
    }
}
#ifdef FRONT
// the first vector of the tile at dst_reg (a sum of squares in its first lane): rsqrt's argument, mean + eps
template <uint32_t INV_BITS>
inline void mean_eps() {
    for (int d = 0; d < 2; ++d) {
        dst_reg[0] = dst_reg[0] * ckernel::sfpu::Converter::as_float(INV_BITS) + ckernel::sfpu::Converter::as_float(EPS_BITS);
        dst_reg++;
    }
}
// N vectors at OUT = (X A + XS B) r; all offsets in vectors from the first dest tile
template <uint32_t OUT, uint32_t X, uint32_t XS, uint32_t A, uint32_t B, int N>
inline void rotate(uint32_t r) {
#pragma GCC unroll 8
    for (int v = 0; v < N; ++v) {
        vFloat a = dst_reg[X + v] * dst_reg[A + v];
        vFloat b = dst_reg[XS + v] * dst_reg[B + v];
        dst_reg[OUT + v] = (a + b) * ckernel::sfpu::Converter::as_float(r);
    }
}
#ifdef STEP
// N vectors at OUT = (X A C + XS B S) r on the first two vectors (the rotated 64 values; C and S are the table's rows
// at CS and CS + 2), X A r on the rest
template <uint32_t OUT, uint32_t X, uint32_t XS, uint32_t A, uint32_t B, uint32_t CS, int N>
inline void rotate_cs(uint32_t r) {
#pragma GCC unroll 2
    for (int v = 0; v < 2; ++v) {
        vFloat a = dst_reg[X + v] * dst_reg[A + v];
        a = a * dst_reg[CS + v];
        vFloat b = dst_reg[XS + v] * dst_reg[B + v];
        b = b * dst_reg[CS + 2 + v];
        dst_reg[OUT + v] = (a + b) * ckernel::sfpu::Converter::as_float(r);
    }
#pragma GCC unroll 8
    for (int v = 2; v < N; ++v) {
        vFloat a = dst_reg[X + v] * dst_reg[A + v];
        dst_reg[OUT + v] = a * ckernel::sfpu::Converter::as_float(r);
    }
}
// the ring tile is the second dest tile: d0 = the mean of its four raw keys (AT 0, four vectors each) or of their swapped
// pairs (AT 16, two vectors each); the rest of d0 is zero
template <uint32_t AT, int N>
inline void mean_ring() {
#pragma GCC unroll 4
    for (int v = 0; v < N; ++v) {
        vFloat s = dst_reg[T + AT + v];
        s = s + dst_reg[T + AT + N + v];
        s = s + dst_reg[T + AT + 2 * N + v];
        s = s + dst_reg[T + AT + 3 * N + v];
        dst_reg[v] = s * 0.25f;
    }
    vFloat zero = 0.0f;
#pragma GCC unroll 32
    for (int v = N; v < 32; ++v) {
        dst_reg[v] = zero;
    }
}
#endif
template <uint32_t OUT, uint32_t X, int N>
inline void copy() {
#pragma GCC unroll 8
    for (int v = 0; v < N; ++v) {
        vFloat a = dst_reg[X + v];
        dst_reg[OUT + v] = a;
    }
}
// d0 = (d0 + d1 + d2 + d3) / 4 on the first four vectors
inline void mean4() {
    for (int d = 0; d < 4; ++d) {
        vFloat v = dst_reg[0];
        v = v + dst_reg[T];
        v = v + dst_reg[2 * T];
        v = v + dst_reg[3 * T];
        dst_reg[0] = v * 0.25f;
        dst_reg++;
    }
}
#endif
// d0 = ((d0 + d1) + d2) + d3 on the first N vectors
template <int N>
inline void sum4() {
    for (int d = 0; d < N; ++d) {
        vFloat v = dst_reg[0];
        v = v + dst_reg[T];
        v = v + dst_reg[2 * T];
        v = v + dst_reg[3 * T];
        dst_reg[0] = v;
        dst_reg++;
    }
}
}  // namespace qa
#endif

FORCE_INLINE void view(uint32_t cb, uint32_t addr) { UNPACK((get_local_cb_interface(cb).fifo_rd_ptr = addr >> 4)); }

#ifdef FRONT
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reduce.h"

FORCE_INLINE void from_f() {
    reconfig_data_format_srca(VF);
    copy_init(VF);
}
FORCE_INLINE void load_f(uint32_t addr, uint32_t dst) {
    view(VF, addr);
    copy_tile(VF, 0, dst);
}
FORCE_INLINE void to_pack() {
    tile_regs_commit();
    tile_regs_wait();
}
FORCE_INLINE void emit(uint32_t dst, uint32_t cb, uint32_t n = 1) {
    pack_reconfig_data_format(cb);
    cb_reserve_back(cb, n);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(dst + i, cb);
    }
    cb_push_back(cb, n);
}
// One L1 word on all three threads (the fence drops the unpack RISC's cached copy).
FORCE_INLINE uint32_t scalar(uint32_t cb, uint32_t tile) {
    UNPACK({ asm volatile("fence"); })
    return read_tile_value(cb, tile, 0);
}

static void __attribute__((noinline)) front(uint32_t base, uint32_t completing, uint32_t ring) {
    const uint32_t slots = base + SLOTS, ab = base + AB;
    uint32_t m_base = 0, ss_base = 0;
    // ---- the block's mean raw key and its swapped copy
    if (completing) {
        for (uint32_t swapped = 0; swapped < 2; ++swapped) {
            from_f();
            tile_regs_acquire();
#ifdef STEP
            load_f(ring, 1);
            sigmoid_tile_init();
            if (swapped) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(qa::mean_ring<16, 2>, 0, VectorMode::None)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(qa::mean_ring<0, 4>, 0, VectorMode::None)));
            }
#else
            for (uint32_t i = 0; i < 4; ++i) {
                load_f(slots + ((swapped ? S_RINGS : S_RING) + i) * 4096, i);
            }
            sigmoid_tile_init();
            MATH((_llk_math_eltwise_unary_sfpu_params_(qa::mean4, 0, VectorMode::None)));
#endif
            to_pack();
            emit(0, M_CB);
            tile_regs_release();
        }
        cb_wait_front(M_CB, 2);
    }
    UNPACK((m_base = get_local_cb_interface(M_CB).fifo_rd_ptr << 4));

    // ---- sum of squares of the vectors that are normed: IQ, K, Q0..Q5, and the mean
    const uint32_t n = completing ? 9 : 8;
    reconfig_data_format(VG, VH);
    mul_init(VG, VH);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t at = slots + (i == 0 ? S_IQ : i == 1 ? S_K : S_Q + i - 2) * 4096;
        view(VG, at);
        view(VH, at);
        mul_tiles(VG, VH, 0, 0, i);
    }
    to_pack();
    emit(0, X2_CB, 8);
    tile_regs_release();
    if (completing) {
        tile_regs_acquire();
        view(VG, m_base);
        view(VH, m_base);
        mul_tiles(VG, VH, 0, 0, 0);
        to_pack();
        emit(0, X2_CB, 1);
        tile_regs_release();
    }
    cb_wait_front(X2_CB, n);
    view(VB, base + ONES);
    reconfig_data_format(X2_CB, VB);
    pack_reconfig_data_format(SS_CB);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(X2_CB, VB, SS_CB);
    for (uint32_t i = 0; i < n; ++i) {
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(X2_CB, VB, i, 0, 0);
        to_pack();
        cb_reserve_back(SS_CB, 1);
        pack_tile(0, SS_CB);
        cb_push_back(SS_CB, 1);
        tile_regs_release();
    }
    reduce_uninit();
    cb_pop_front(X2_CB, n);
    cb_wait_front(SS_CB, n);
    UNPACK((ss_base = get_local_cb_interface(SS_CB).fifo_rd_ptr << 4));

    // ---- r = rsqrt(mean + eps), a tile a vector (the value is the tile's first element)
    uint32_t r[9] = {0};
    for (uint32_t first = 0; first < n; first += 8) {
        const uint32_t count = n - first < 8 ? n - first : 8;
        from_f();
        tile_regs_acquire();
        for (uint32_t i = 0; i < count; ++i) {
            load_f(ss_base + (first + i) * 4096, i);
        }
        rsqrt_tile_init();
        for (uint32_t i = 0; i < count; ++i) {
            if (first + i == 0 || first + i == 8) {  // 128 values: the index query, the block key
                MATH((_llk_math_eltwise_unary_sfpu_params_(qa::mean_eps<0x3C000000>, i, VectorMode::None)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(qa::mean_eps<0x3B800000>, i, VectorMode::None)));
            }
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::calculate_rsqrt<false, 2, true, false, false>, i, VectorMode::None)));
        }
        to_pack();
        emit(0, RC_CB, count);
        tile_regs_release();
    }
    cb_wait_front(RC_CB, n);
    for (uint32_t i = 0; i < n; ++i) {
        r[i] = scalar(RC_CB, i);
    }
    cb_pop_front(SS_CB, n);

    // ---- the index query: four vectors
    from_f();
    tile_regs_acquire();
    load_f(slots + S_IQ * 4096, 1);
#ifdef STEP
    load_f(base + SS_OFF + SS_IQ * 256, 2);
    load_f(ab, 3);
    load_f(base + CS_OFF, 4);
    sigmoid_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate_cs<0, qa::T, 2 * qa::T, 3 * qa::T + WA_IQ, 3 * qa::T + WB_IQ, 4 * qa::T, 4>, 0, VectorMode::None, r[0])));
#else
    load_f(slots + S_IQS * 4096, 2);
    load_f(ab, 3);
    load_f(ab + 4096, 4);
    sigmoid_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate<0, qa::T, 2 * qa::T, 3 * qa::T, 4 * qa::T, 4>, 0, VectorMode::None, r[0])));
#endif
    to_pack();
    emit(0, O1_CB);
    tile_regs_release();

    // ---- the cache row: V in vectors 0..7, the key (vectors 8..15 of its slot and slabs) normed and rotated after it
    from_f();
    tile_regs_acquire();
    load_f(slots + S_K * 4096, 1);
#ifdef STEP
    load_f(base + SS_OFF + SS_K * 256, 2);
    load_f(ab, 3);
    load_f(base + CS_OFF, 4);
    load_f(slots + S_V * 4096, 5);
    sigmoid_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate_cs<8, qa::T + 8, 2 * qa::T, 3 * qa::T + WA_K, 3 * qa::T + WB_K, 4 * qa::T, 8>, 0, VectorMode::None, r[1])));
#else
    load_f(slots + S_KS * 4096, 2);
    load_f(ab + 2 * 4096, 3);
    load_f(ab + 3 * 4096, 4);
    load_f(slots + S_V * 4096, 5);
    sigmoid_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate<8, qa::T + 8, 2 * qa::T + 8, 3 * qa::T + 8, 4 * qa::T + 8, 8>, 0, VectorMode::None, r[1])));
#endif
    MATH((_llk_math_eltwise_unary_sfpu_params_(qa::copy<0, 5 * qa::T, 8>, 0, VectorMode::None)));
    to_pack();
    emit(0, O1_CB);
    tile_regs_release();

    // ---- the six query rows: heads 0..3 in the first tile (a face each), 4 and 5 in the second
    from_f();
    tile_regs_acquire();
#ifdef STEP
    load_f(ab, 4);
    load_f(base + CS_OFF, 5);
    sigmoid_tile_init();
    for (uint32_t h = 0; h < 6; ++h) {
        load_f(slots + (S_Q + h) * 4096, 2);
        load_f(base + SS_OFF + (SS_Q + h) * 256, 3);
        switch (h) {
            case 0: MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate_cs<0, 2 * qa::T, 3 * qa::T, 4 * qa::T + WA_Q, 4 * qa::T + WB_Q, 5 * qa::T, 8>, 0, VectorMode::None, r[2]))); break;
            case 1: MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate_cs<8, 2 * qa::T, 3 * qa::T, 4 * qa::T + WA_Q, 4 * qa::T + WB_Q, 5 * qa::T, 8>, 0, VectorMode::None, r[3]))); break;
            case 2: MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate_cs<16, 2 * qa::T, 3 * qa::T, 4 * qa::T + WA_Q, 4 * qa::T + WB_Q, 5 * qa::T, 8>, 0, VectorMode::None, r[4]))); break;
            case 3: MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate_cs<24, 2 * qa::T, 3 * qa::T, 4 * qa::T + WA_Q, 4 * qa::T + WB_Q, 5 * qa::T, 8>, 0, VectorMode::None, r[5]))); break;
            case 4: MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate_cs<qa::T, 2 * qa::T, 3 * qa::T, 4 * qa::T + WA_Q, 4 * qa::T + WB_Q, 5 * qa::T, 8>, 0, VectorMode::None, r[6]))); break;
            default: MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate_cs<qa::T + 8, 2 * qa::T, 3 * qa::T, 4 * qa::T + WA_Q, 4 * qa::T + WB_Q, 5 * qa::T, 8>, 0, VectorMode::None, r[7]))); break;
        }
    }
#else
    load_f(ab + 4 * 4096, 4);
    load_f(ab + 5 * 4096, 5);
    sigmoid_tile_init();
    for (uint32_t h = 0; h < 6; ++h) {
        load_f(slots + (S_Q + h) * 4096, 2);
        load_f(slots + (S_QS + h) * 4096, 3);
        switch (h) {
            case 0: MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate<0, 2 * qa::T, 3 * qa::T, 4 * qa::T, 5 * qa::T, 8>, 0, VectorMode::None, r[2]))); break;
            case 1: MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate<8, 2 * qa::T, 3 * qa::T, 4 * qa::T, 5 * qa::T, 8>, 0, VectorMode::None, r[3]))); break;
            case 2: MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate<16, 2 * qa::T, 3 * qa::T, 4 * qa::T, 5 * qa::T, 8>, 0, VectorMode::None, r[4]))); break;
            case 3: MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate<24, 2 * qa::T, 3 * qa::T, 4 * qa::T, 5 * qa::T, 8>, 0, VectorMode::None, r[5]))); break;
            case 4: MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate<qa::T, 2 * qa::T, 3 * qa::T, 4 * qa::T, 5 * qa::T, 8>, 0, VectorMode::None, r[6]))); break;
            default: MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate<qa::T + 8, 2 * qa::T, 3 * qa::T, 4 * qa::T, 5 * qa::T, 8>, 0, VectorMode::None, r[7]))); break;
        }
    }
#endif
    to_pack();
    emit(0, Q_CB, 2);
    tile_regs_release();

    // ---- the block key
    if (completing) {
        from_f();
        tile_regs_acquire();
        load_f(m_base, 1);
        load_f(m_base + 4096, 2);
#ifdef STEP
        load_f(ab, 3);
        load_f(base + CS_OFF + 512, 4);
        sigmoid_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate_cs<0, qa::T, 2 * qa::T, 3 * qa::T + WA_BK, 3 * qa::T + WB_BK, 4 * qa::T, 4>, 0, VectorMode::None, r[8])));
#else
        load_f(ab + 6 * 4096, 3);
        load_f(ab + 7 * 4096, 4);
        sigmoid_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate<0, qa::T, 2 * qa::T, 3 * qa::T, 4 * qa::T, 4>, 0, VectorMode::None, r[8])));
#endif
        to_pack();
        emit(0, O1_CB);
        tile_regs_release();
        cb_pop_front(M_CB, 2);
    }
    cb_pop_front(RC_CB, n);
}
#endif

void kernel_main() {
    const uint32_t base = get_arg_val<uint32_t>(0), cores = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(VG, VH, OUT_CB);
#ifdef FRONT
    cb_wait_front(TOK, 1);  // every core's projection rows are in the slots
    cb_pop_front(TOK, 1);
#ifdef STEP
    front(base, get_arg_val<uint32_t>(2), base + get_arg_val<uint32_t>(3));
#else
    front(base, get_arg_val<uint32_t>(2), 0);
#endif
#endif
    cb_wait_front(TOK, 1);  // every core's rows are in
    cb_pop_front(TOK, 1);

    reconfig_data_format(VG, VH);
    add_init(VG, VH, true);
    tile_regs_acquire();
    for (uint32_t slab = 0; slab < 2; ++slab) {
        for (uint32_t j = 0; j + 1 < cores; j += 2) {
            view(VG, base + PART_OFF + j * SLOT + slab * 4096);
            view(VH, base + PART_OFF + (j + 1) * SLOT + slab * 4096);
            add_tiles(VG, VH, 0, 0, slab);
        }
    }
#ifdef FRONT
    from_f();
    load_f(base + GATEF, 2);
    load_f(base + GATEF + 4096, 3);
#else
    reconfig_data_format_srca(VB);
    copy_init(VB);
    view(VB, base + GATE_OFF);
    copy_tile(VB, 0, 2);
    view(VB, base + GATE_OFF + 2048);
    copy_tile(VB, 0, 3);
#endif
    sigmoid_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(qa::divide, 0, VectorMode::None)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(qa::gate<32>, 0, VectorMode::None)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(qa::gate<16>, 1, VectorMode::None)));
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(OUT_CB);
    cb_reserve_back(OUT_CB, 2);
    pack_tile(0, OUT_CB);
    pack_tile(1, OUT_CB);
    cb_push_back(OUT_CB, 2);
    tile_regs_release();

    // ---- the output projection's partial slabs
    cb_wait_front(TOK, 1);
    cb_pop_front(TOK, 1);
    reconfig_data_format_srca(VF);
    copy_init(VF);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) {
        view(VF, base + OUTP_OFF + c * 4096);
        copy_tile(VF, 0, c);
    }
    sigmoid_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(qa::sum4<20>, 0, VectorMode::None)));
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(O2_CB);
    cb_reserve_back(O2_CB, 1);
    pack_tile(0, O2_CB);
    cb_push_back(O2_CB, 1);
#if defined(FRONT) && defined(STEP)
    pack_reconfig_data_format(O3_CB);
    cb_reserve_back(O3_CB, 1);
    pack_tile(0, O3_CB);
    cb_push_back(O3_CB, 1);
#endif
    tile_regs_release();
}
