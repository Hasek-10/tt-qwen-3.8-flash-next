// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Functional layer, the hub's TRISCs: every elementwise step of one GR read + MoE + GR write, on dense 32x32 slabs (a
// vector is contiguous in L1; element order inside a tile does not matter to an elementwise op).  One branch's 640
// values fill the head of one tile.  fp32 dest, full sync (8 tiles).
//
// The SFPU work is written as single passes over only the values that exist (pass<N>: N x 32 values from the head of
// the slab; N even), with the library's accurate sigmoid.  Sums of four fp32 partials run on the FPU (its sources keep
// 11 bits, as in the chain's reduce), except the router logits, which are summed exactly in rank order.
//
// Inputs that other cores or chips wrote into the hub's L1 region are read through two "view" CBs whose read pointer
// is set to the wanted address before each use; BRISC posts a token in TOK when the data is there.  Outputs are
// ordinary CBs that BRISC drains.  The region offsets are defines from layer.py (HUB_LAYOUT).
//
// RT args: 0 n_steps, 1 region base, 2 rank
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "fl_rank.h"

constexpr uint32_t VF = CB_VF;                  // fp32 view, unpacked straight to dest (exact)
constexpr uint32_t VG = CB_VG, VH = CB_VH;      // fp32 views for the FPU
constexpr uint32_t VB = CB_VB;                  // bf16 view

#ifdef TRISC_MATH
#include "sfpu/ckernel_sfpu_converter.h"
namespace pd {
using namespace sfpi;
constexpr uint32_t T = 32;  // dst_reg entries a tile
inline vFloat as_f(uint32_t bits) { return ckernel::sfpu::Converter::as_float(bits); }
template <typename F, typename... A>
inline void pass(F&& f, A... a) {
    _llk_math_eltwise_unary_sfpu_params_(f, 0, VectorMode::None, a...);
}
// d0 = rsqrt(d0 / 2560 + 1e-6)
inline void recip_in() {
    dst_reg[0] = dst_reg[0] * 0.000390625f + 1e-6f;
    dst_reg++;
    dst_reg[0] = dst_reg[0] * 0.000390625f + 1e-6f;
    dst_reg++;
}
// d0 = sum_b r_b d_b
template <int N>
inline void weighted_sum(uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    for (int d = 0; d < N; ++d) {
        vFloat v = dst_reg[0] * as_f(r0);
        v = v + dst_reg[T] * as_f(r1);
        v = v + dst_reg[2 * T] * as_f(r2);
        v = v + dst_reg[3 * T] * as_f(r3);
        dst_reg[0] = v;
        dst_reg++;
    }
}
template <int N>
inline void silu_and_2sigmoid() {
    for (int d = 0; d < N; ++d) {
        vFloat x = dst_reg[0];
        vFloat g = ckernel::sfpu::_sfpu_sigmoid_<true>(x);
        dst_reg[T] = g * 2.0f;
        dst_reg[0] = dst_reg[0] * g;
        dst_reg++;
    }
}
// d0 = ((d0 + d1) + d2) + d3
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
// d0 = silu(d0) d1 d2, with the library's bf16-accurate sigmoid: h' is packed to bf16
template <int N>
inline void weigh() {
    for (int d = 0; d < N; ++d) {
        vFloat g = ckernel::sfpu::_sfpu_sigmoid_<false>(dst_reg[0]);
        g = g * dst_reg[0];
        g = g * dst_reg[T];
        dst_reg[0] = g * dst_reg[2 * T];
        dst_reg++;
    }
}
// d(1 + b) += inject_b d0
template <int N>
inline void write(uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
    for (int d = 0; d < N; ++d) {
        vFloat o = dst_reg[0];
        dst_reg[T] = dst_reg[T] + o * as_f(i0);
        dst_reg[2 * T] = dst_reg[2 * T] + o * as_f(i1);
        dst_reg[3 * T] = dst_reg[3 * T] + o * as_f(i2);
        dst_reg[4 * T] = dst_reg[4 * T] + o * as_f(i3);
        dst_reg++;
    }
}
}  // namespace pd
#endif

FORCE_INLINE void view(uint32_t cb, uint32_t addr) { UNPACK((get_local_cb_interface(cb).fifo_rd_ptr = addr >> 4)); }

FORCE_INLINE void await() {
    cb_wait_front(CB_TOK, 1);
    cb_pop_front(CB_TOK, 1);
}

FORCE_INLINE void from_f() {
    reconfig_data_format_srca(VF);
    copy_init(VF);
}
FORCE_INLINE void from_b() {
    reconfig_data_format_srca(VB);
    copy_init(VB);
}
FORCE_INLINE void load_f(uint32_t addr, uint32_t dst) {
    view(VF, addr);
    copy_tile(VF, 0, dst);
}
FORCE_INLINE void load_b(uint32_t addr, uint32_t dst) {
    view(VB, addr);
    copy_tile(VB, 0, dst);
}
FORCE_INLINE void fpu_sums() {
    reconfig_data_format(VG, VH);
    add_init(VG, VH, true);
}
// dst (zero after acquire) += the four fp32 slabs at addr + i * stride
FORCE_INLINE void fpu_sum4(uint32_t addr, uint32_t stride, uint32_t dst) {
    view(VG, addr);
    view(VH, addr + stride);
    add_tiles(VG, VH, 0, 0, dst);
    view(VG, addr + 2 * stride);
    view(VH, addr + 3 * stride);
    add_tiles(VG, VH, 0, 0, dst);
}
FORCE_INLINE void emit(uint32_t dst, uint32_t cb, uint32_t n = 1) {
    pack_reconfig_data_format(cb);
    cb_reserve_back(cb, n);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(dst + i, cb);
    }
    cb_push_back(cb, n);
}
// One L1 word on all three threads (the fence drops the unpack RISC's cached copy of a previous step's value).
FORCE_INLINE uint32_t scalar(uint32_t cb, uint32_t element) {
    UNPACK({ asm volatile("fence"); })
    return read_tile_value(cb, 0, element);
}
FORCE_INLINE void to_pack() {
    tile_regs_commit();
    tile_regs_wait();
}

static uint32_t base, rank, u_base, recip[4];

// One gated-residual read of the residual at x (four bf16 slabs).  Emits u (CB_U) and sumsq (CB_SS); after X12 the low
// rank (CB_LR) and the injection (CB_INJ); after the gate matvec the block input (CB_BLK).
static void __attribute__((noinline)) gr_read(uint32_t x, uint32_t gamma, uint32_t x12) {
    // ---- 1. u_b = x_b (1 + w_b) / 4; sumsq_b = sum x_b^2 ----
    view(VB, x);
    view(VG, gamma);
    reconfig_data_format(VB, VG);
    mul_init(VB, VG);
    tile_regs_acquire();
    for (uint32_t b = 0; b < 4; ++b) {
        mul_tiles(VB, VG, b, b, b);
    }
    to_pack();
    emit(0, CB_U, 4);
    tile_regs_release();

    reconfig_data_format(VB, VB);
    mul_init(VB, VB);
    tile_regs_acquire();
    for (uint32_t b = 0; b < 4; ++b) {
        mul_tiles(VB, VB, b, b, b);
    }
    to_pack();
    emit(0, CB_X2, 4);
    tile_regs_release();
    cb_wait_front(CB_X2, 4);
    view(VB, base + ONES_OFF);
    reconfig_data_format(CB_X2, VB);
    pack_reconfig_data_format(CB_SS);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(CB_X2, VB, CB_SS);
    for (uint32_t b = 0; b < 4; ++b) {
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(CB_X2, VB, b, 0, 0);
        to_pack();
        cb_reserve_back(CB_SS, 1);
        pack_tile(0, CB_SS);
        cb_push_back(CB_SS, 1);
        tile_regs_release();
    }
    reduce_uninit();
    cb_pop_front(CB_X2, 4);

    // ---- 2. X12 landed: recip_b = rsqrt(sum_c sumsq / 2560 + eps); low rank = silu(sum_b recip_b sum_c P_cb) ----
    await();
    uint32_t sum_base = 0;
    fpu_sums();
    tile_regs_acquire();  // the branches' rows and the four sumsq are contiguous: 1412 values in two slabs
    fpu_sum4(x12, X12_STRIDE, 0);
    fpu_sum4(x12 + 4096, X12_STRIDE, 1);
    to_pack();
    emit(0, CB_SUM, 2);
    tile_regs_release();
    cb_wait_front(CB_SUM, 2);
    UNPACK((sum_base = get_local_cb_interface(CB_SUM).fifo_rd_ptr << 4));
    from_f();
    tile_regs_acquire();
    load_f(sum_base + X12_SS, 0);
    rsqrt_tile_init();
    MATH((pd::pass(pd::recip_in)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::calculate_rsqrt<false, 2, true, false, false>, 0, VectorMode::None)));
    to_pack();
    emit(0, CB_RC);
    tile_regs_release();
    cb_wait_front(CB_RC, 1);
    for (uint32_t b = 0; b < 4; ++b) {
        recip[b] = scalar(CB_RC, b);
    }
    tile_regs_acquire();
    for (uint32_t b = 0; b < 4; ++b) {
        load_f(sum_base + b * 1408, b);
    }
    sigmoid_tile_init();
    MATH((pd::pass(pd::weighted_sum<12>, recip[0], recip[1], recip[2], recip[3])));
    MATH((pd::pass(pd::silu_and_2sigmoid<12>)));
    to_pack();
    emit(0, CB_LR);
    emit(1, CB_INJ);
    tile_regs_release();
    cb_pop_front(CB_RC, 1);
    cb_pop_front(CB_SUM, 2);

    // ---- 3. the gates sigmoid(z_b) landed: block_in = sum_b recip_b (gate_b u_b) (the mean's 1/4 is in u) ----
    await();
    reconfig_data_format(VG, VB);
    mul_init(VG, VB);
    tile_regs_acquire();
    view(VB, u_base);
    for (uint32_t b = 0; b < 4; ++b) {
        view(VG, base + Z_OFF + b * 2560);
        mul_tiles(VG, VB, 0, b, b);
    }
    sigmoid_tile_init();
    MATH((pd::pass(pd::weighted_sum<20>, recip[0], recip[1], recip[2], recip[3])));
    to_pack();
    emit(0, CB_BLK);
    tile_regs_release();

}

// One gated-residual write: x_b + inject_b out, out already in dest 0; four bf16 slabs to `cb`.
static void __attribute__((noinline)) gr_write(uint32_t x, uint32_t cb) {
    uint32_t inj[4];
    cb_wait_front(CB_INJ, 1);
    for (uint32_t b = 0; b < 4; ++b) {
        inj[b] = scalar(CB_INJ, 320 + b);
    }
    from_b();
    for (uint32_t b = 0; b < 4; ++b) {
        load_b(x + b * 2048, 1 + b);
    }
    sigmoid_tile_init();
    MATH((pd::pass(pd::write<20>, inj[0], inj[1], inj[2], inj[3])));  // the 640 values; the tail stays zero
    to_pack();
    emit(1, cb, 4);
    tile_regs_release();
    cb_pop_front(CB_INJ, 1);
}

void kernel_main() {
    const uint32_t n_steps = get_arg_val<uint32_t>(0);
    base = get_arg_val<uint32_t>(1);
    rank = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup(VB, VG, CB_U);
    copy_dest_values_init();
    uint32_t xo_base = 0;
    UNPACK((xo_base = get_local_cb_interface(CB_XO).fifo_rd_ptr << 4));
    UNPACK((u_base = get_local_cb_interface(CB_U).fifo_rd_ptr << 4));  // 4-page CBs filled whole each time: constant
#if PAIRS == 2 || defined(ONESHOT)
    uint32_t xm_base = 0;
    UNPACK((xm_base = get_local_cb_interface(CB_XM).fifo_rd_ptr << 4));
#endif

    for (uint32_t s = 0; s < n_steps; ++s) {
        const uint32_t par = s & 1;
        // LAYERS steps are one pass through a chain of layers.  The first layer reads one of two inputs, which take turns
        // pass by pass, so a stale read cannot pass; every other layer reads the residual the step before it wrote.
        const uint32_t l = s % LAYERS, turn = (s / LAYERS) & 1;
        uint32_t x = l == 0 ? base + XIN_OFF + turn * 8192 : xo_base;
        await();
#if defined(RUN_STEPS) && defined(TAIL_READ)
        if (s > 0 && get_arg_val<uint32_t>(3)) {  // the step before's tail injection: BRISC has copied it (its only acknowledger is this RISC)
            cb_pop_front(CB_INJ, 1);
        }
#endif
#if PAIRS == 2
        // ---- the attention block's pair: read, then write with the attention output (a captured one, in L1) ----
        gr_read(x, base + GAMMA_OFF, base + X12_OFF + par * 4 * X12_STRIDE);
        await();  // the attention output is there
        from_b();
        tile_regs_acquire();
        load_b(base + ATTN_OFF + (turn * LAYERS + l) * 2048, 0);
        gr_write(x, CB_XM);
        cb_wait_front(CB_XM, 4);
        x = xm_base;
#endif
#ifdef ONESHOT
        {  // the attention pair's write, with today's attention output and injection (BRISC put both in L1)
            view(VF, base + INJA_OFF);
            uint32_t inj[4];
            for (uint32_t b = 0; b < 4; ++b) {
                inj[b] = scalar(VF, b);
            }
#ifdef GDN_OUT
            // the GDN output projection: this chip's 640 values as four fp32 slabs, one from each chip's gated values
            from_f();
            tile_regs_acquire();
            for (uint32_t c = 0; c < 4; ++c) {
                load_f(base + OUTP_OFF + c * 4096, c);
            }
            sigmoid_tile_init();
            MATH((pd::pass(pd::sum4<20>)));
            from_b();
#else
            from_b();
            tile_regs_acquire();
            load_b(base + ATTN_OFF, 0);
#endif
            for (uint32_t b = 0; b < 4; ++b) {
                load_b(x + b * 2048, 1 + b);
            }
            sigmoid_tile_init();
            MATH((pd::pass(pd::write<20>, inj[0], inj[1], inj[2], inj[3])));
            to_pack();
            emit(1, CB_XM, 4);
            tile_regs_release();
            cb_wait_front(CB_XM, 4);
            x = xm_base;
        }
#endif
        gr_read(x, base + GAMMA_OFF + (PAIRS - 1) * 16384, base + X12_OFF + ((PAIRS - 1) * 2 + par) * 4 * X12_STRIDE);

        // ---- 4. X3 landed: logits (512) and the shared gate's logit (value 512) summed over the chips in rank order ----
        await();
        from_f();
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; ++c) {
            load_f(base + X3_OFF + par * 4 * X3_STRIDE + X3_LOGITS + c * X3_STRIDE, c);
        }
        sigmoid_tile_init();
        MATH((pd::pass(pd::sum4<18>)));
        to_pack();
        emit(0, CB_LOG);
        tile_regs_release();

        // ---- 4b. each TRISC ranks a range of the logits (fl_rank.h) ----
        await();
        {
            const uint32_t logits = get_tile_address(CB_LOG, 0);  // a 1-page CB that BRISC pops: a constant address
            asm volatile("fence");
            rank_part(reinterpret_cast<const uint32_t*>(logits), COMPILE_FOR_TRISC, base + TOP_OFF, s + 1);
        }

        // ---- 5. BRISC merged the top-10: exp(l_i - l_0) of the ten, sigmoid of the shared gate ----
        await();
        view(VF, base + SCIN_OFF);
        const uint32_t top = scalar(VF, 0);
        tile_regs_acquire();
        load_f(base + SCIN_OFF, 0);
        copy_dest_values_init();
        copy_dest_values<DataFormat::Float32>(0, 1);
        binop_with_scalar_tile_init();
        sub_unary_tile(0, top);
        exp_tile_init<false>();
        exp_tile<false, false, InputClamping::ClampToNegative, 2>(0, VectorMode::None);
        sigmoid_tile_init();
        sigmoid_tile<VectorMode::None>(1);
        to_pack();
        emit(0, CB_SC, 2);
        tile_regs_release();

        // ---- 6. gate|up partials and the score vector landed: h' = score silu(g) u, 11 experts x 160, two slabs ----
        await();
        for (uint32_t t = 0; t < 2; ++t) {
            fpu_sums();
            tile_regs_acquire();
            fpu_sum4(base + GU_OFF + t * 4096, GU_STRIDE, 0);
            fpu_sum4(base + GU_OFF + GU_UP + t * 4096, GU_STRIDE, 1);
            from_f();
            load_f(base + SVEC_OFF + t * 4096, 2);
            sigmoid_tile_init();
            if (t == 0) {
                MATH((pd::pass(pd::weigh<32>)));
            } else {
                MATH((pd::pass(pd::weigh<24>)));
            }
            to_pack();
            emit(0, CB_HP);
            tile_regs_release();
        }

        // ---- 7. X4 landed: out = this chip's 640 of the summed partials; residual_b + inject_b out ----
        await();
        fpu_sums();
        tile_regs_acquire();
        fpu_sum4(base + X4_OFF + par * 4 * X4_STRIDE + rank * 2560, X4_STRIDE, 0);
        gr_write(x, CB_XO);
#if PAIRS == 2 || defined(ONESHOT)
        cb_pop_front(CB_XM, 4);
#endif
#ifdef TAIL_READ
        if (get_arg_val<uint32_t>(3)) {  // the next layer's attention pair reads the residual just written (BRISC says when)
            await();
#ifdef RUN_STEPS
            gr_read(xo_base, base + GAMMA_OFF + 16384, base + X12_OFF + (2 + par) * 4 * X12_STRIDE);  // the tail's X12, this step's parity
#else
            gr_read(xo_base, base + GAMMA_OFF + 16384, base + X12_OFF + 8 * X12_STRIDE);
#endif
        }
#endif
    }
}
