// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_fuse's norm core (stage D2): the eager MTP input mixer's RMS norm of one 640-wide slice (the embedding's, or one
// branch of the residual's) with fp32 statistics, as two phases of ONE kernel, the way ttnn/fused/gr_fold's
// stats_norm_compute.cpp has the GR norm:
//
//   statistics  the body of gr_read/kernels/stats_compute.cpp (= gr_fold/kernels/stats_norm_compute.cpp's first phase), the op
//               sequence of rmsnorm_pre_allgather.cpp for a BF16 input under a 32-bit dest: x * x on the FPU packed fp32, then
//               the row reduce against the 1.0 scaler.  The one difference is the output buffer's format: fp32 (the eager
//               mixer asks rms_norm_pre_all_gather for dtype float32), so the sum is not cut to BF16.
//   norm        the gathered statistics reduced against the AVG scaler, + eps, rsqrt, x * rsqrt (the body of
//               gr_read/kernels/norm_compute.cpp up to the unit row, = rmsnorm_post_allgather_metal2.cpp), then the eager
//               op's own gamma stage, which the GR chain does not have: the FPU row-broadcast multiply by the fp32 scale
//               (rmsnorm_post_allgather_metal2.cpp under FUSE_GAMMA), packed BF16.  The unit row is fp32, as the eager op's
//               x_normed buffer is under a 32-bit dest.
//
// What differs from the eager mixer by construction: the eager statistic of the residual is one core's sum over 80 tiles a
// chip, four statistics tiles reduced; here it is a sum over 20 tiles a norm core, sixteen tiles reduced (every norm core of
// the residual reduces all sixteen, in page order, so the four branches on the four chips divide by the same value).  The
// embedding's is the eager op's grouping: 20 tiles a chip, four tiles reduced.
//
// CBs: statistics phase 0 x (bf16, Wt), c_sscaler (fp32, 1), c_x2 (fp32, Wt), c_sout (fp32, 1); norm phase 0 x again
// (bf16, Wt), 1 gathered statistics (fp32, S), 2 scaler (bf16, 1), 3 eps (bf16, 1), 4 scale (fp32, Wt, a one-row tile each),
// 5 var (fp32, 1), 6 rsqrt (fp32, 1), 7 unit (fp32, Wt), c_out normalized (bf16, Wt).  Every fp32 buffer is unpacked through
// the source registers (the default), as in the eager programs.
// Compile-time args: 0 Wt, 1 S, 2 blk (divides Wt), 3 normalized out cb, 4 statistics scaler cb, 5 x2 cb, 6 statistics out cb.

#include <cstdint>

#define BCAST_LLKOP EltwiseBinaryType::ELWMUL
#define BCAST_DIM BroadcastType::COL

#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/layernorm.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

ALWI void ACQ() {
    tile_regs_acquire();
    tile_regs_wait();
}
ALWI void REL() {
    tile_regs_commit();
    tile_regs_release();
}

void kernel_main() {
    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t S = get_compile_time_arg_val(1);
    constexpr uint32_t blk = get_compile_time_arg_val(2);
    constexpr uint32_t c_out = get_compile_time_arg_val(3);
    constexpr uint32_t c_sscaler = get_compile_time_arg_val(4);
    constexpr uint32_t c_x2 = get_compile_time_arg_val(5);
    constexpr uint32_t c_sout = get_compile_time_arg_val(6);
    constexpr uint32_t c_res = 0;
    constexpr uint32_t c_stats = 1;
    constexpr uint32_t c_scaler = 2;
    constexpr uint32_t c_eps = 3;
    constexpr uint32_t c_gamma = 4;
    constexpr uint32_t c_var = 5;
    constexpr uint32_t c_recip = 6;
    constexpr uint32_t c_unit = 7;
    static_assert(Wt % blk == 0, "the multiply blocks are whole");

    // ---- statistics phase: stats_compute.cpp ----
    compute_kernel_hw_startup(c_res, c_sscaler, c_x2);
    {
        DataflowBuffer res(c_res);
        DataflowBuffer x2(c_x2);
        DataflowBuffer scaler(c_sscaler);

        reconfig_data_format(c_res, c_res);
        pack_reconfig_data_format(c_x2);
        mul_init(c_res, c_res);
        for (uint32_t wt = 0; wt < Wt; ++wt) {
            res.wait_front(wt + 1);
            x2.reserve_back(1);
            tile_regs_acquire();
            mul_tiles(c_res, c_res, wt, wt, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, c_x2);
            tile_regs_release();
            x2.push_back(1);
        }
        compute_kernel_lib::reduce<
            PoolType::AVG,
            ReduceDim::REDUCE_ROW,
            c_x2,
            c_sscaler,
            c_sout,
            compute_kernel_lib::ReduceInputPolicy::BulkWaitBulkPop,
            compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            ReduceFp32Mode::Fast>(compute_kernel_lib::ReduceInputBlockShape::row(Wt));
        res.pop_front(Wt);
        scaler.pop_front(1);
    }
    // ---- norm phase: rmsnorm_post_allgather_metal2.cpp with gamma, after its startup formats (x bf16 into both source
    // registers, the fp32 var packed) ----
    reconfig_data_format(c_res, c_res);
    pack_reconfig_data_format(c_var);
    {
        DataflowBuffer res(c_res);
        DataflowBuffer scaler(c_scaler);
        DataflowBuffer eps(c_eps);
        DataflowBuffer gamma(c_gamma);
        DataflowBuffer var(c_var);
        DataflowBuffer recip(c_recip);
        DataflowBuffer unit(c_unit);
        DataflowBuffer out(c_out);

        scaler.wait_front(1);
        eps.wait_front(1);

        compute_kernel_lib::reduce<PoolType::AVG, ReduceDim::REDUCE_ROW, c_stats, c_scaler, c_var>(
            compute_kernel_lib::ReduceInputBlockShape::row(S));

        var.wait_front(1);
        recip.reserve_back(1);
        reconfig_data_format(c_var, c_eps);
        pack_reconfig_data_format(c_recip);
        add_init(c_var, c_eps);
        ACQ();
        add_tiles(c_var, c_eps, 0, 0, 0);
        rsqrt_tile_init<false>();
        rsqrt_tile<false>(0);
        pack_tile(0, c_recip);
        REL();
        recip.push_back(1);
        var.pop_front(1);

        reconfig_data_format(c_res, c_recip);
        pack_reconfig_data_format(c_unit);
        mul_bcast_cols_init(c_res, c_recip);
        recip.wait_front(1);
        for (uint32_t wt = 0; wt < Wt; wt += blk) {
            res.wait_front(blk);
            unit.reserve_back(blk);
            ACQ();
            for (uint32_t wtr = 0; wtr < blk; ++wtr) {
                mul_tiles_bcast_cols(c_res, c_recip, wtr, 0, wtr);
                pack_tile(wtr, c_unit);
            }
            REL();
            unit.push_back(blk);
            res.pop_front(blk);
        }
        recip.pop_front(1);

        // x_normed * gamma: the eager op's FPU row-broadcast multiply (row 0 of each scale tile over the tile's rows)
        reconfig_data_format(c_unit, c_gamma);
        pack_reconfig_data_format(c_out);
        gamma.wait_front(Wt);
        mul_bcast_rows_init(c_unit, c_gamma);
        for (uint32_t wt = 0; wt < Wt; wt += blk) {
            unit.wait_front(blk);
            out.reserve_back(blk);
            ACQ();
            for (uint32_t wtr = 0; wtr < blk; ++wtr) {
                mul_tiles_bcast_rows(c_unit, c_gamma, wtr, wt + wtr, wtr);
                pack_tile(wtr, c_out);
            }
            REL();
            out.push_back(blk);
            unit.pop_front(blk);
        }
        gamma.pop_front(Wt);
        scaler.pop_front(1);
        eps.pop_front(1);
    }
}
