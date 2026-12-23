// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// MtpFuseStreamer: a streamer core's compute of the draft row's input fusion (fused_ops/mtp_fuse, stage D2), in the B1
// unified-kernel format.  The reader and the writer of such a core are LmHeadStreamer's, unchanged (one tile a read; the
// several-outputs writer with one tile a group); this block is LmHeadStreamer's compute with BRANCHES activation rows:
//
//   out[b] = sum over K of e[K] W_e[K, n]  +  sum over K of h_b[K] W_h[K, n]          (b < BRANCHES, n: the core's output tile)
//
// that is fc_embedding's product of the normalized embedding, broadcast over the branches, plus fc_hidden's product of
// each branch's normalized row: the two projections and the broadcast sum in one fp32 DST tile a branch, packed to BF16 once.
// (The eager mixer packs each projection to BF16 and adds the two BF16 rows: one rounding more a term.  The sums are the same
// K order as LmHeadStreamer's, which gave the eager linear's bits for each projection alone.)
//
// With eager_ != 0 the block keeps the eager mixer's cuts instead (D3B: the "eager" form): for an output tile it sums
// fc_embedding's product alone in every branch's DST tile (the same calls as above), packs those BRANCHES tiles (alike: the
// projected embedding, broadcast), then sums fc_hidden's product of each branch's row from a cleared DST and packs those: 2 x
// BRANCHES output tiles an output tile, each a projection cut to BF16 once, as LmHeadStreamer's straight sum cut it when it
// gave the eager linear's bits.  The writer puts the two sets in two tensors and the host adds them with the eager mixer's own
// ttnn.add (the third cut).  Nothing else differs: the ring is read in the same order, and each half is the acquire / sum /
// commit / pack / release cycle of the form above.
//
// The activation is ROWS = 1 + BRANCHES rows of K_TILES 1x32 BF16 tiles at the start of act_cb (row 0 the embedding, row
// 1 + b branch b), which the hub multicasts there; act_cb is never pushed, so its read pointer is its start.  A core's reader
// streams, for each of its output tiles, K_TILES tiles of W_e's column tile and then K_TILES tiles of W_h's, and it starts only
// once the hub has raised its hold semaphore, after the activation's multicast is acknowledged: so this block waits for
// nothing but the ring, and reads no flag.
//
// Buffers: f_cb (the ring, LmHeadStreamer's), act_cb (ROWS x K_TILES 1x32 BF16 tiles), out_cb (1x32 BF16 tiles, at least
// BRANCHES: the block reserves one at a time, and the writer takes them as they come).  Runtime args: 0 the core's output
// tiles.
#pragma once

#include "block_common.hpp"

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace pd_blocks {

struct MtpFuseStreamer {
    template <uint32_t f_cb_, uint32_t act_cb_, uint32_t out_cb_, uint32_t k_tiles_, uint32_t branches_, uint32_t eager_ = 0>
    struct ComputeCTArgs {
        static constexpr uint32_t f_cb = f_cb_, act_cb = act_cb_, out_cb = out_cb_, k_tiles = k_tiles_, branches = branches_;
        static constexpr bool eager = eager_ != 0;
        static_assert(branches >= 1 && branches <= 4, "one fp32 DST tile a branch, half-sync mode");
    };

    template <typename CT, bool IsActiveCore>
    class Op {
    public:
        void operator()([[maybe_unused]] const Args& a) {
            if constexpr (IsActiveCore) {
                impl(a);
            }
        }

    private:
#if defined(COMPILE_FOR_TRISC)
        static void impl(const Args& a) {
            constexpr uint32_t KT = CT::k_tiles, B = CT::branches;
            constexpr uint32_t F_CB = CT::f_cb, ACT_CB = CT::act_cb, OUT_CB = CT::out_cb;
            const uint32_t n_out = a[0];
            compute_kernel_hw_startup<SrcOrder::Reverse>(ACT_CB, F_CB, OUT_CB);
            matmul_block_init(ACT_CB, F_CB, 0, 1, 1, 1);
            for (uint32_t t = 0; t < n_out; ++t) {
                tile_regs_acquire();
                for (uint32_t kt = 0; kt < KT; ++kt) {  // W_e's column tile: the embedding's product into every branch's sum
                    cb_wait_front(F_CB, 1);
                    for (uint32_t b = 0; b < B; ++b) {
                        matmul_block(ACT_CB, F_CB, kt, 0, b, 0, 1, 1, 1);
                    }
                    cb_pop_front(F_CB, 1);
                }
                if constexpr (CT::eager) {  // the projected embedding cut to BF16 on its own, a copy a branch; then a cleared DST
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t b = 0; b < B; ++b) {
                        cb_reserve_back(OUT_CB, 1);
                        pack_tile(b, OUT_CB);
                        cb_push_back(OUT_CB, 1);
                    }
                    tile_regs_release();
                    tile_regs_acquire();
                }
                for (uint32_t kt = 0; kt < KT; ++kt) {  // W_h's column tile against each branch's row
                    cb_wait_front(F_CB, 1);
                    for (uint32_t b = 0; b < B; ++b) {
                        matmul_block(ACT_CB, F_CB, KT * (1 + b) + kt, 0, b, 0, 1, 1, 1);
                    }
                    cb_pop_front(F_CB, 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t b = 0; b < B; ++b) {
                    cb_reserve_back(OUT_CB, 1);
                    pack_tile(b, OUT_CB);
                    cb_push_back(OUT_CB, 1);
                }
                tile_regs_release();
            }
        }
#else
        static void impl(const Args&) {}
#endif
    };  // class Op
};  // struct MtpFuseStreamer

}  // namespace pd_blocks
