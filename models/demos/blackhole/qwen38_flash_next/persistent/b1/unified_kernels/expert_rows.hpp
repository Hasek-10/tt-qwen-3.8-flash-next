// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// ExpertRows: the routed experts of a block of rows (a prefill chunk) on one chip of the 1 x 4 tensor-parallel line, reading the
// persistent decode's quarter-expert banks in place, in the B1 unified-kernel format.
//
// Each chip holds a quarter of every expert's hidden units (columns 160 c .. 160 c + 159 of gate and of up, rows of the same range of
// down; layer.expert_banks): for a row r and an expert e the chip's share of the expert's output is
//     y = W2q (silu(Gq x) * (Uq x)),
// and the four chips' shares sum to the expert's output.  This block writes, for every (row r, top-k slot k), the chip's share for
// the expert routed there unweighted into row k R + r of a ROW_MAJOR [10 R, 2560] bf16 buffer: the layout of moe_compute's local
// combine buffer, so the caller's weighted reduce and reduce-scatter run unchanged.
//
// The banks (layer.expert_banks): streamer j = 5 b + s of 40 owns, in DRAM bank b at slot s, for every expert e in order, 30 tiles:
// 20 of the W01 slice (tile column n = j / 4 of 10, K tiles 20 (j % 4) .. + 19 of 80; tiles K x N, gate columns n < 5, up n >= 5)
// and 10 of the W2 slice (tile columns 2 j and 2 j + 1 of 80, K tiles 0..4 each).  Strip j's expert e starts at the tensor's
// address + ((j % 5) 512 + e) 30 tiles in bank j / 5.
//
// Work split: core c of C takes the experts e with e % C == c.  Its reader scans the routing indices once, lists each of its experts'
// (row, slot) entries, and sends them in groups of up to 32: per group the 32 rows of x (padded with the group's first row) and the
// expert's 1,200 quarter tiles, read from the 40 strips.  The compute tilizes the rows, multiplies, applies SiLU and the gate product,
// multiplies by W2 two output tile columns at a time and untilizes them from DST; the writer puts each valid row's 64 values at
// (row k R + r, columns 64 j).
//
// Compile-time arguments (named): xr_cb, xt_cb, w_cb, h_cb, act_cb, yr_cb, ctlc_cb, ctlw_cb, scr_cb, and (NCRISC) idx_bytes.
// NCRISC's positional: the TensorAccessorArgs of x (ROW_MAJOR bf16, a page a row of 2,560) and of the indices (ROW_MAJOR uint16, a
// page a row of 10, as the router writes them; each row lands in its own 64-byte slot of the scratch).  BRISC's positional: the output's (ROW_MAJOR bf16 [10 R, 2560], a page a row).
// Runtime arguments: NCRISC 0 core index c, 1 cores C, 2 rows R, 3 x, 4 indices, 5 the banks' address; BRISC 0 rows R, 1 output.
#pragma once

#include "block_common.hpp"

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#endif

namespace pd_blocks {

struct ExpertRows {
    static constexpr uint32_t EXPERTS = 512, TOP_K = 10, STRIPS = 40, PER_BANK = 5, SHARE = 30, W01_PER = 20, W2_PER = 10;
    static constexpr uint32_t K_TILES = 80, K_CHUNK = 20, N_TILES = 10, GATE = 5, GROUP = 32;
    static constexpr uint32_t ROW_BYTES = 5120, CHUNK_BYTES = 1280, W_TILE = 576, OUT_SEG = 128, MAX_LOCAL = 64, IDX_SLOT = 64;
    // a group's control page for the writer: [expert, valid rows, then valid entries (row | slot << 16)]
    static constexpr uint32_t CTL_WORDS = 2 + GROUP;

    template <uint32_t xr_cb_, uint32_t w_cb_, uint32_t ctlc_cb_, uint32_t ctlw_cb_, uint32_t scr_cb_, uint32_t idx_bytes_>
    struct ReaderCTArgs {
        static constexpr uint32_t xr_cb = xr_cb_, w_cb = w_cb_, ctlc_cb = ctlc_cb_, ctlw_cb = ctlw_cb_, scr_cb = scr_cb_;
        static constexpr uint32_t idx_bytes = idx_bytes_;
    };
    template <uint32_t yr_cb_, uint32_t ctlw_cb_>
    struct WriterCTArgs {
        static constexpr uint32_t yr_cb = yr_cb_, ctlw_cb = ctlw_cb_;
    };
    template <uint32_t xr_cb_, uint32_t xt_cb_, uint32_t w_cb_, uint32_t h_cb_, uint32_t act_cb_, uint32_t yr_cb_, uint32_t ctlc_cb_>
    struct ComputeCTArgs {
        static constexpr uint32_t xr_cb = xr_cb_, xt_cb = xt_cb_, w_cb = w_cb_, h_cb = h_cb_, act_cb = act_cb_, yr_cb = yr_cb_;
        static constexpr uint32_t ctlc_cb = ctlc_cb_;
    };

    template <typename CT, bool IsActiveCore>
    class Op {
    public:
        void operator()(const Args& a) {
            if constexpr (IsActiveCore) {
                impl(a);
            }
        }

    private:
#if defined(COMPILE_FOR_NCRISC)
        static void impl(const Args& a) {
            const uint32_t c = a[0], cores = a[1], rows = a[2];
            constexpr auto x_args = TensorAccessorArgs<0>();
            constexpr auto idx_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
            const auto x = TensorAccessor(x_args, a[3]);
            const auto idx = TensorAccessor(idx_args, a[4]);
            const uint32_t banks = a[5];

            // scratch: the indices (a row of ten in each 64-byte slot: a DRAM page lands at its offset within 64 bytes, and a page
            // starts a DRAM line), then the entries list (a word each), then the counts and offsets
            cb_reserve_back(CT::scr_cb, 1);
            const uint32_t scr = get_write_ptr(CT::scr_cb);
            for (uint32_t r = 0; r < rows; ++r) {
                noc_async_read_page(r, idx, scr + r * IDX_SLOT);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            volatile tt_l1_ptr uint16_t* ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr);
            volatile tt_l1_ptr uint32_t* entries = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + ((CT::idx_bytes + 63) & ~63u));
            // A slab can put almost every row on the same ten experts. Assign whole
            // 32-row matmuls round-robin, preserving each expert's original row order.
            // The two scans use only local L1. No core needs a device-wide barrier.
            auto* count = entries + rows * TOP_K;
            auto* cursor = count + EXPERTS;
            for (uint32_t e = 0; e < EXPERTS; ++e) count[e] = 0;
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t k = 0; k < TOP_K; ++k) {
                    ++count[ids[r * (IDX_SLOT / 2) + k]];
                }
            }
            uint32_t total = 0, at = 0;
            for (uint32_t e = 0; e < EXPERTS; ++e) {
                const uint32_t n = count[e];
                cursor[e] = at;
                at += n;
                total += (n + GROUP - 1) / GROUP;
            }
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t k = 0; k < TOP_K; ++k) {
                    const uint32_t e = ids[r * (IDX_SLOT / 2) + k];
                    entries[cursor[e]++] = r | (k << 16);
                }
            }
            const uint32_t groups = (total + cores - 1 - c) / cores;
            // the group count to the compute and to the writer
            cb_reserve_back(CT::ctlc_cb, 1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CT::ctlc_cb)) = groups;
            cb_push_back(CT::ctlc_cb, 1);
            cb_reserve_back(CT::ctlw_cb, 1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CT::ctlw_cb)) = groups;
            cb_push_back(CT::ctlw_cb, 1);

            uint32_t next = c;
            for (uint32_t e = 0; e < EXPERTS; ++e) {
                const uint32_t n = count[e];
                const uint32_t tiles = (n + GROUP - 1) / GROUP;
                const uint32_t begin = next;
                while (next < tiles) next += cores;
                next -= tiles;
                for (uint32_t g0 = begin * GROUP; g0 < n; g0 += cores * GROUP) {
                    const uint32_t valid = n - g0 < GROUP ? n - g0 : GROUP;
                    const uint32_t first = cursor[e] - n + g0;
                    // the writer's page: the expert, the valid rows, their (row, slot) entries
                    cb_reserve_back(CT::ctlw_cb, 1);
                    volatile tt_l1_ptr uint32_t* ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CT::ctlw_cb));
                    ctl[0] = e;
                    ctl[1] = valid;
                    for (uint32_t i = 0; i < valid; ++i) {
                        ctl[2 + i] = entries[first + i];
                    }
                    cb_push_back(CT::ctlw_cb, 1);
                    // the rows of x, a K chunk at a time (32 rows of 640 values: 20 tiles' worth, row-major)
                    for (uint32_t q = 0; q < K_TILES / K_CHUNK; ++q) {
                        cb_reserve_back(CT::xr_cb, K_CHUNK);
                        const uint32_t to = get_write_ptr(CT::xr_cb);
                        for (uint32_t i = 0; i < GROUP; ++i) {
                            const uint32_t r = entries[first + (i < valid ? i : 0)] & 0xFFFF;
                            noc_async_read(x.get_noc_addr(r, q * CHUNK_BYTES), to + i * CHUNK_BYTES, CHUNK_BYTES);
                        }
                        noc_async_read_barrier();
                        cb_push_back(CT::xr_cb, K_CHUNK);
                    }
                    // W01: tile column n, its four K chunks in turn (strips 4 n .. 4 n + 3)
                    for (uint32_t j = 0; j < STRIPS; ++j) {
                        cb_reserve_back(CT::w_cb, W01_PER);
                        const uint32_t src = banks + ((j % PER_BANK) * EXPERTS + e) * SHARE * W_TILE;
                        noc_async_read(get_noc_addr_from_bank_id<true>(j / PER_BANK, src), get_write_ptr(CT::w_cb), W01_PER * W_TILE);
                        noc_async_read_barrier();
                        cb_push_back(CT::w_cb, W01_PER);
                    }
                    // W2: output tile columns 2 j and 2 j + 1, five K tiles each
                    for (uint32_t j = 0; j < STRIPS; ++j) {
                        cb_reserve_back(CT::w_cb, W2_PER);
                        const uint32_t src = banks + (((j % PER_BANK) * EXPERTS + e) * SHARE + W01_PER) * W_TILE;
                        noc_async_read(get_noc_addr_from_bank_id<true>(j / PER_BANK, src), get_write_ptr(CT::w_cb), W2_PER * W_TILE);
                        noc_async_read_barrier();
                        cb_push_back(CT::w_cb, W2_PER);
                    }
                }
            }
        }
#elif defined(COMPILE_FOR_BRISC)
        static void impl(const Args& a) {
            const uint32_t rows = a[0];
            constexpr auto out_args = TensorAccessorArgs<0>();
            const auto out = TensorAccessor(out_args, a[1]);
            cb_wait_front(CT::ctlw_cb, 1);
            invalidate_l1_cache();
            const uint32_t groups = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CT::ctlw_cb));
            cb_pop_front(CT::ctlw_cb, 1);
            uint32_t pages[GROUP];
            for (uint32_t g = 0; g < groups; ++g) {
                cb_wait_front(CT::ctlw_cb, 1);
                invalidate_l1_cache();
                volatile tt_l1_ptr uint32_t* ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CT::ctlw_cb));
                const uint32_t valid = ctl[1];
                for (uint32_t i = 0; i < valid; ++i) {
                    const uint32_t entry = ctl[2 + i];
                    pages[i] = (entry >> 16) * rows + (entry & 0xFFFF);  // row k R + r of the combine buffer
                }
                cb_pop_front(CT::ctlw_cb, 1);
                for (uint32_t j = 0; j < STRIPS; ++j) {
                    cb_wait_front(CT::yr_cb, 2);
                    const uint32_t from = get_read_ptr(CT::yr_cb);
                    for (uint32_t i = 0; i < valid; ++i) {
                        noc_async_write(from + i * OUT_SEG, out.get_noc_addr(pages[i], j * OUT_SEG), OUT_SEG);
                    }
                    noc_async_write_barrier();
                    cb_pop_front(CT::yr_cb, 2);
                }
            }
        }
#elif defined(COMPILE_FOR_TRISC)
        static void impl(const Args&) {
            // the group count the reader wrote, on every TRISC (read_tile_value hands UNPACK's read to MATH and PACK)
            cb_wait_front(CT::ctlc_cb, 1);
            const uint32_t groups = read_tile_value(CT::ctlc_cb, 0, 0);
            cb_pop_front(CT::ctlc_cb, 1);

            compute_kernel_hw_startup<SrcOrder::Reverse>(CT::xt_cb, CT::w_cb, CT::h_cb);
            for (uint32_t g = 0; g < groups; ++g) {
                // ---- the rows, tilized: four chunks of 20 tiles into xt
                reconfig_data_format_srca(CT::xr_cb);
                pack_reconfig_data_format(CT::xt_cb);
                tilize_init(CT::xr_cb, K_CHUNK, CT::xt_cb);
                for (uint32_t q = 0; q < K_TILES / K_CHUNK; ++q) {
                    cb_wait_front(CT::xr_cb, K_CHUNK);
                    cb_reserve_back(CT::xt_cb, K_CHUNK);
                    tilize_block(CT::xr_cb, K_CHUNK, CT::xt_cb);
                    cb_push_back(CT::xt_cb, K_CHUNK);
                    cb_pop_front(CT::xr_cb, K_CHUNK);
                }
                tilize_uninit(CT::xr_cb, CT::xt_cb);

                // ---- h = x W01, one output tile column at a time over its four K chunks
                cb_wait_front(CT::xt_cb, K_TILES);
                reconfig_data_format(CT::w_cb, CT::xt_cb);
                pack_reconfig_data_format(CT::h_cb);
                matmul_block_init(CT::xt_cb, CT::w_cb, 0, 1, 1, 1);
                for (uint32_t n = 0; n < N_TILES; ++n) {
                    tile_regs_acquire();
                    for (uint32_t q = 0; q < K_TILES / K_CHUNK; ++q) {
                        cb_wait_front(CT::w_cb, W01_PER);
                        for (uint32_t t = 0; t < W01_PER; ++t) {
                            matmul_block(CT::xt_cb, CT::w_cb, q * K_CHUNK + t, t, 0, 0, 1, 1, 1);
                        }
                        cb_pop_front(CT::w_cb, W01_PER);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(CT::h_cb, 1);
                    pack_tile(0, CT::h_cb);
                    cb_push_back(CT::h_cb, 1);
                    tile_regs_release();
                }
                cb_pop_front(CT::xt_cb, K_TILES);

                // ---- act = silu(gate) * up
                cb_wait_front(CT::h_cb, N_TILES);
                reconfig_data_format_srca(CT::h_cb);
                pack_reconfig_data_format(CT::act_cb);
                for (uint32_t t = 0; t < GATE; ++t) {
                    tile_regs_acquire();
                    copy_init(CT::h_cb);
                    copy_tile(CT::h_cb, t, 0);
                    silu_tile_init();
                    silu_tile(0);
                    copy_init(CT::h_cb);
                    copy_tile(CT::h_cb, GATE + t, 1);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(CT::act_cb, 1);
                    pack_tile(0, CT::act_cb);
                    cb_push_back(CT::act_cb, 1);
                    tile_regs_release();
                }
                cb_pop_front(CT::h_cb, N_TILES);

                // ---- y = act W2, two output tile columns a strip, untilized from DST into yr
                cb_wait_front(CT::act_cb, GATE);
                reconfig_data_format(CT::w_cb, CT::act_cb);
                matmul_block_init(CT::act_cb, CT::w_cb, 0, 1, 1, 1);
                pack_untilize_dest_init<2>(CT::yr_cb);
                for (uint32_t j = 0; j < STRIPS; ++j) {
                    cb_wait_front(CT::w_cb, W2_PER);
                    tile_regs_acquire();
                    for (uint32_t t = 0; t < GATE; ++t) {
                        matmul_block(CT::act_cb, CT::w_cb, t, t, 0, 0, 1, 1, 1);
                    }
                    for (uint32_t t = 0; t < GATE; ++t) {
                        matmul_block(CT::act_cb, CT::w_cb, t, GATE + t, 1, 0, 1, 1, 1);
                    }
                    cb_pop_front(CT::w_cb, W2_PER);
                    tile_regs_commit();
                    tile_regs_wait();
                    cb_reserve_back(CT::yr_cb, 2);
                    pack_untilize_dest<2>(CT::yr_cb);
                    cb_push_back(CT::yr_cb, 2);
                    tile_regs_release();
                }
                pack_untilize_uninit(CT::yr_cb);
                cb_pop_front(CT::act_cb, GATE);
            }
        }
#endif
    };
};

}  // namespace pd_blocks
