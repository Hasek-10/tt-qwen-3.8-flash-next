// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// GdnCommit: the rollback-commit of one GDN layer after an MTP verify pass of R rows (GdnRowsHead), in the B1 unified-kernel
// format.  The pass kept a of its rows' tokens plus one (a = the accept count, 0..R-1); the layer's state must become the state
// after a + 1 rows and its conv history the three window rows before the next pass's row 0.  Data movement only (NCRISC); no
// arithmetic, so the commit is exact.
//
//   * accepted: the pass's accept count, element [0, 0] of a one-tile fp32 tensor written on the device (production's
//     accept_rows scalar), read here so a replayed launch follows the rewritten value; clamped to 0..R-1.
//   * state items (head, col): the four fp32 tiles (kt, col) of prefix slot a (GdnRowsHead's prefix states, [R, 12, 128, 128])
//     are copied into the recurrent state ([1, 12, 128, 128]) -- production's gdn_rows_scan pick.cpp.
//   * conv items t (a q|k|v column tile, 0..79): the history tile ([1, 1, 32, 2560] bf16, rows 0..2 the three inputs before
//     row 0) and the pass's projection tile t ([1, 1, 32, 4160] bf16, rows 0..R-1) are read whole; history row j becomes window
//     row a + 1 + j, window = [history rows 0..2 | projection rows 0..R-1]; the tile is written back.  In place in L1: the source
//     row a + 1 + j is always past the rows already rewritten.  Whole-tile reads and writes (a bf16 tile row is two 32 B pieces,
//     below Blackhole's 64 B DRAM read alignment).  Each history tile must be one core's item: two cores on one tile race.
//
// The block must run after the pass's GdnRowsHead writes (prefix, projection) have landed and before the next pass's GdnRowsHead
// reads (recurrent, history): a separate launch, or a semaphore wait the caller adds.  It writes with a barrier before it
// returns (BUILDER-NOTES lesson 4: acknowledged writes before a caller's signal).
//
// CT: cb (one scratch buffer: 7 pages of 4096 B, never pushed), rows (R), acc0 (the first positional compile-time arg of the
// TensorAccessorArgs of accepted, prefix, recurrent, history, projected, in that order).  Runtime args from Args: 0 accepted,
// 1 prefix, 2 recurrent, 3 history, 4 projected addresses, 5 state items, 6 conv items, then (head, col) pairs, then tile ids.
// Semaphores: none.  BRISC and TRISC: nothing.
#pragma once

#include "block_common.hpp"

#if defined(COMPILE_FOR_NCRISC)
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"
#include "../../../ttnn/fused/kernels/row_mask.h"
#endif
#include "../../../ttnn/fused/kernels/zones.h"

namespace pd_blocks {

#if defined(COMPILE_FOR_NCRISC)
namespace gdn_commit_reader {
constexpr uint32_t HEADS = 12, HT = 4, STATE_TILES = HT * HT, HISTORY_ROWS = 3, QKV_TILES = 80;
constexpr uint32_t FP32_TILE = 4096, BF16_TILE = 2048;

// Copy tile row `from` of the bf16 tile at `src` into tile row `to` of the tile at `dst` (RISC word stores, 16 words).
inline void move_row_bf16(uint32_t dst, uint32_t to, uint32_t src, uint32_t from) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + fused_rows::bf16_row_offset(to));
    volatile tt_l1_ptr const uint32_t* s =
        reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(src + fused_rows::bf16_row_offset(from));
    for (uint32_t k = 0; k < fused_rows::HALF_ROW_BYTES / 4; ++k) {
        d[k] = s[k];
        d[k + fused_rows::FACE_BYTES / 4] = s[k + fused_rows::FACE_BYTES / 4];
    }
}
}  // namespace gdn_commit_reader
#endif

struct GdnCommit {
    template <uint32_t cb_, uint32_t rows_, uint32_t acc0_>
    struct ReaderCTArgs {
        static constexpr uint32_t cb = cb_, rows = rows_, acc0 = acc0_;
    };
    struct WriterCTArgs {};
    struct ComputeCTArgs {};

    template <typename CT, bool IsActiveCore>
    class Op {
    public:
        FORCE_INLINE void operator()(Args args) {
            if constexpr (IsActiveCore) {
                run(args);
            }
        }

    private:
#if defined(COMPILE_FOR_NCRISC)
        static FORCE_INLINE void run(Args args) {
            using namespace gdn_commit_reader;
            static_assert(CT::rows >= 1 && CT::rows <= 32 - HISTORY_ROWS, "the verify rows and the history fit one tile");
            constexpr auto accept_args = TensorAccessorArgs<CT::acc0>();
            constexpr auto prefix_args = TensorAccessorArgs<accept_args.next_compile_time_args_offset()>();
            constexpr auto state_args = TensorAccessorArgs<prefix_args.next_compile_time_args_offset()>();
            constexpr auto history_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
            constexpr auto projected_args = TensorAccessorArgs<history_args.next_compile_time_args_offset()>();
            const auto accept = TensorAccessor(accept_args, args[0]);
            const auto prefix = TensorAccessor(prefix_args, args[1]);
            const auto state = TensorAccessor(state_args, args[2]);
            const auto history = TensorAccessor(history_args, args[3]);
            const auto projected = TensorAccessor(projected_args, args[4]);
            const uint32_t state_items = args[5], conv_items = args[6];
            uint32_t arg = 7;

            cb_reserve_back(CT::cb, 7);  // scratch: page 0 the accept tile, 1..4 the state tiles, 5..6 the conv tiles
            const uint32_t l1 = get_write_ptr(CT::cb);
            const uint32_t tiles = l1 + FP32_TILE, hist = l1 + 5 * FP32_TILE, proj = hist + BF16_TILE;
            uint32_t accepted = 0;
            {
                FUSED_ZONE("pd_gc_accept");
                noc_async_read_page(0, accept, l1);
                noc_async_read_barrier();
                const float value = *reinterpret_cast<volatile tt_l1_ptr float*>(l1);
                accepted = value <= 0.0f ? 0u : static_cast<uint32_t>(value);
                if (accepted >= CT::rows) {
                    accepted = CT::rows - 1;
                }
            }
            for (uint32_t item = 0; item < state_items; ++item) {
                FUSED_ZONE("pd_gc_state");
                const uint32_t head = args[arg++];
                const uint32_t col = args[arg++];
                for (uint32_t kt = 0; kt < HT; ++kt) {
                    noc_async_read_page((accepted * HEADS + head) * STATE_TILES + kt * HT + col, prefix, tiles + kt * FP32_TILE);
                }
                noc_async_read_barrier();
                for (uint32_t kt = 0; kt < HT; ++kt) {
                    noc_async_write_page(head * STATE_TILES + kt * HT + col, state, tiles + kt * FP32_TILE);
                }
                noc_async_write_barrier();
            }
            for (uint32_t item = 0; item < conv_items; ++item) {
                FUSED_ZONE("pd_gc_conv");
                const uint32_t t = args[arg++];
                noc_async_read_page(t, history, hist);
                noc_async_read_page(t, projected, proj);
                noc_async_read_barrier();
                for (uint32_t j = 0; j < HISTORY_ROWS; ++j) {
                    const uint32_t w = accepted + 1 + j;  // window row: history rows 0..2, then the projection's rows
                    if (w < HISTORY_ROWS) {
                        move_row_bf16(hist, j, hist, w);
                    } else {
                        move_row_bf16(hist, j, proj, w - HISTORY_ROWS);
                    }
                }
                noc_async_write_page(t, history, hist);
                noc_async_write_barrier();
            }
        }
#else
        static FORCE_INLINE void run(Args) {}
#endif
    };
};

}  // namespace pd_blocks
