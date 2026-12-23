// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// LmHeadRows: the LM head's streamer and hub (lm_head_streamer.hpp, lm_head_hub.hpp) for R activation rows in one launch.
// The weight is read once, as for one row (the NCRISC reader is LmHeadStreamer's own, unchanged); every matmul_block call
// multiplies a weight tile by an activation tile that holds the R rows, so the rows share the weight read and each row's sum is
// the one-row launch's: the same K order, the same K blocks and the same TF32 cut between blocks.
//
// The activation tile.  One row is a 1x32 BF16 tile (64 bytes); R rows are a TR x 32 BF16 tile, TR = 2, 4 or 8 (the tile
// shapes tt-metal has), 64 TR bytes: face 0's TR rows of 16 values, then face 1's.  Rows R to TR - 1 are zero (the hub clears
// them).  A tile of fewer than 16 rows takes the matmul's partial-face sequence whatever TR is (llk_math_matmul.h: three MVMULs
// a fidelity phase, each over eight rows of SrcB), so row r of the TR-row tile goes through the instructions row 0 of the
// one-row tile goes through; the FPU's rows do not interact.  With block_w > 0 the SFPU clears the low 13 mantissa bits of the
// rows in DST between blocks, as LmHeadStreamer does for row 0: two iterations a face cover rows 0 to 3, TR / 2 cover TR rows.
//
// TRISC   as LmHeadStreamer's, on TR-row activation and output tiles.
// BRISC   takes each TR x 32 output tile in order.  Page mode (the logits): the tile's face rows go to rows 0 to TR - 1 of the
//         output page (BF16 TILE [1, 1, R, n]: face 0's rows at offset 0, face 1's at 512; 32 TR bytes each, whole 64-byte
//         grains).  Rows R to TR - 1 are the zero activation rows' sums, written into the page's padding rows.  Lane mode
//         (several outputs, the PLE's key and value): row r goes to row 0 of page `first + o + r * stride` of the group's
//         output (BF16 TILE [1, R, 1, n]: `stride` its pages a lane), as two 64-byte grains, the second half of each zero.
//         At the end it waits for every write and raises the hub's DONE count once.
// Hub     BRISC reads rows 0 to TR - 1 of the K_TILES pages of the gathered hidden rows (BF16 TILE [1, 1, R, 32 K_TILES]) into
//         the image (K_TILES tiles of 64 TR bytes: the page's face-0 rows, then its face-1 rows), clears rows R to TR - 1,
//         multicasts the image to `act` in pieces of 64 K_TILES bytes (the one-row hub's multicast size), then GO; waits for
//         the streamers' DONE, sets GO back to zero.  No top-k.  NCRISC and TRISC: nothing.
//
// Runtime args.  Streamer NCRISC: LmHeadStreamer's.  TRISC: 0 groups, 1 act address, 2 go value.  BRISC, page mode: 0 groups,
// 1 the output's address, 2 hub NoC x, 3 hub NoC y, 4 unused, 5 the output row's pages, 6.. one word a group (its first
// page); lane mode: 0 groups, 2 and 3 the hub, 6.. three words a group: the output's address, first | real << 16, stride.
// Hub BRISC: LmHeadHub's (0 rank, 1 act, 2 go value, 3 hidden address, 10 stamps, 11 n_rects, 12.. the rectangles).
#pragma once

#include "lm_head_streamer.hpp"

namespace pd_blocks {

struct LmHeadRows {
    static constexpr uint32_t STAGE_SLOTS = 8;  // output writes in flight before a flush
    static constexpr uint32_t LANE_SLOT_BYTES = 128;

    // BRISC.  tile_rows: TR; rows: R; lanes: lane mode (several outputs).
    template <uint32_t out_cb_, uint32_t stage_cb_, uint32_t group_, uint32_t done_sem_, uint32_t tile_rows_, uint32_t rows_, bool lanes_,
              uint32_t tensor_cta_ = 0>
    struct WriterCTArgs {
        static constexpr uint32_t out_cb = out_cb_, stage_cb = stage_cb_, group = group_, done_sem = done_sem_;
        static constexpr uint32_t tile_rows = tile_rows_, rows = rows_, tensor_cta = tensor_cta_;
        static constexpr bool lanes = lanes_;
        static_assert(tile_rows == 2 || tile_rows == 4 || tile_rows == 8, "a tile of 2, 4 or 8 rows");
        static_assert(rows >= 2 && rows <= tile_rows, "2 to TR rows");
    };

    // TRISC.  As LmHeadStreamer's, and tile_rows.
    template <uint32_t f_cb_, uint32_t act_cb_, uint32_t out_cb_, uint32_t group_, uint32_t k_tiles_, uint32_t go_off_, uint32_t tile_rows_,
              uint32_t block_w_ = 0>
    struct ComputeCTArgs {
        static constexpr uint32_t f_cb = f_cb_, act_cb = act_cb_, out_cb = out_cb_, group = group_, k_tiles = k_tiles_, go_off = go_off_;
        static constexpr uint32_t tile_rows = tile_rows_, block_w = block_w_;
        static constexpr int tf32_iterations = tile_rows_ <= 4 ? 2 : int(tile_rows_ / 2);  // two SFPU rows an iteration
        static_assert(group >= 1 && group <= 4, "one fp32 DST tile an output tile, half-sync mode");
        static_assert(block_w == 0 || k_tiles % block_w == 0, "today's K blocks are whole");
        static_assert(tile_rows == 2 || tile_rows == 4 || tile_rows == 8, "a tile of 2, 4 or 8 rows");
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
#if defined(COMPILE_FOR_BRISC)
        // page mode: the tile as it is, face 0's rows to offset 0 of the page and face 1's to 512
        static FORCE_INLINE void run_page(const Args& a) {
            constexpr uint32_t G = CT::group, FACE = 32 * CT::tile_rows, SLOT = 2 * FACE;
            constexpr auto args = TensorAccessorArgs<CT::tensor_cta>();
            const auto out = TensorAccessor(args, a[1], 2048);
            const uint32_t n_groups = a[0];
            const uint32_t n_pages = a[5];
            const uint32_t stage = get_write_ptr(CT::stage_cb);  // scratch: never reserved or pushed
            uint32_t written = 0;
            for (uint32_t g = 0; g < n_groups; ++g) {
                const uint32_t first = a[6 + g];
                for (uint32_t o = 0; o < G; ++o) {
                    const uint32_t page = first + o;
                    cb_wait_front(CT::out_cb, 1);
                    if (page >= n_pages) {  // a padding column of the weight's last bank shard
                        cb_pop_front(CT::out_cb, 1);
                        continue;
                    }
                    invalidate_l1_cache();
                    const uint32_t slot_no = written % STAGE_SLOTS;
                    if (slot_no == 0 && written != 0) {
                        noc_async_writes_flushed();  // the slots' last writes have left this core
                    }
                    const uint32_t slot = stage + slot_no * SLOT;
                    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CT::out_cb));
                    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot);
                    for (uint32_t w = 0; w < SLOT / 4; ++w) {
                        dst[w] = src[w];
                    }
                    noc_async_write(slot, out.get_noc_addr(page, 0), FACE);
                    noc_async_write(slot + FACE, out.get_noc_addr(page, 512), FACE);
                    ++written;
                    cb_pop_front(CT::out_cb, 1);
                }
            }
            Handoff::Signal<Handoff::CTArgs<CT::done_sem>, true> done;  // every row acknowledged, then one count on the hub
            done({a[2], a[3]});
        }

        // lane mode: row r of the tile to row 0 of the lane's page, the one-row writer's two grains
        static FORCE_INLINE void run_lanes(const Args& a) {
            constexpr uint32_t G = CT::group, TR = CT::tile_rows, R = CT::rows;
            constexpr auto args = TensorAccessorArgs<CT::tensor_cta>();
            const uint32_t n_groups = a[0];
            const uint32_t stage = get_write_ptr(CT::stage_cb);  // scratch: never reserved or pushed
            volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
            for (uint32_t w = 0; w < STAGE_SLOTS * LANE_SLOT_BYTES / 4; ++w) {
                s[w] = 0;
            }
            uint32_t written = 0;
            for (uint32_t g = 0; g < n_groups; ++g) {
                const auto out = TensorAccessor(args, a[6 + 3 * g], 2048);
                const uint32_t word = a[7 + 3 * g];
                const uint32_t first = word & 0xFFFFu, real = word >> 16;
                const uint32_t stride = a[8 + 3 * g];
                for (uint32_t o = 0; o < G; ++o) {
                    cb_wait_front(CT::out_cb, 1);
                    if (o >= real) {
                        cb_pop_front(CT::out_cb, 1);
                        continue;
                    }
                    invalidate_l1_cache();
                    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CT::out_cb));
                    for (uint32_t r = 0; r < R; ++r) {
                        const uint32_t slot_no = written % STAGE_SLOTS;
                        if (slot_no == 0 && written != 0) {
                            noc_async_writes_flushed();  // the slots' last writes have left this core
                        }
                        const uint32_t slot = stage + slot_no * LANE_SLOT_BYTES;
                        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot);
                        for (uint32_t w = 0; w < 8; ++w) {
                            dst[w] = src[8 * r + w];                // row r of face 0: values 0..15
                            dst[16 + w] = src[8 * (TR + r) + w];    // row r of face 1: values 16..31
                        }
                        const uint32_t page = first + o + r * stride;
                        noc_async_write(slot, out.get_noc_addr(page, 0), 64);
                        noc_async_write(slot + 64, out.get_noc_addr(page, 512), 64);
                        ++written;
                    }
                    cb_pop_front(CT::out_cb, 1);  // the rows are in the slots
                }
            }
            Handoff::Signal<Handoff::CTArgs<CT::done_sem>, true> done;
            done({a[2], a[3]});
        }

        static void impl(const Args& a) {
            if constexpr (CT::lanes) {
                run_lanes(a);
            } else {
                run_page(a);
            }
        }

#elif defined(COMPILE_FOR_TRISC)
        static FORCE_INLINE void wait_go([[maybe_unused]] uint32_t addr, [[maybe_unused]] uint32_t value) {
#ifdef TRISC_UNPACK
            volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(addr);
            while (static_cast<int32_t>(*p - value) < 0) {
                asm volatile("fence");
            }
#endif
        }

        // LmHeadStreamer's compute, statement for statement; the buffers' tiles have TR rows and the TF32 cut covers them
        static void impl(const Args& a) {
            constexpr uint32_t G = CT::group, KT = CT::k_tiles;
            constexpr uint32_t F_CB = CT::f_cb, ACT_CB = CT::act_cb, OUT_CB = CT::out_cb;
            const uint32_t n_groups = a[0];
            const uint32_t act = a[1];
            compute_kernel_hw_startup<SrcOrder::Reverse>(ACT_CB, F_CB, OUT_CB);
            matmul_block_init(ACT_CB, F_CB, 0, 1, 1, 1);
            if constexpr (CT::block_w != 0) {
                MATH((_llk_math_eltwise_unary_sfpu_init_once_()));  // ADDR_MOD_7 (the matmul's are 0 to 6) and the SFPU config
            }
            // the unpacker reads the activation region through act_cb (its read pointer, restored at the end)
            [[maybe_unused]] uint32_t saved = 0;
            UNPACK((saved = get_local_cb_interface(ACT_CB).fifo_rd_ptr));
            UNPACK((get_local_cb_interface(ACT_CB).fifo_rd_ptr = act >> 4));
            wait_go(act + CT::go_off, a[2]);
            if constexpr (CT::block_w == 0) {
                for (uint32_t g = 0; g < n_groups; ++g) {
                    tile_regs_acquire();
                    for (uint32_t kt = 0; kt < KT; ++kt) {
                        cb_wait_front(F_CB, G);
                        for (uint32_t o = 0; o < G; ++o) {
                            matmul_block(ACT_CB, F_CB, kt, o, o, 0, 1, 1, 1);
                        }
                        cb_pop_front(F_CB, G);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t o = 0; o < G; ++o) {
                        cb_reserve_back(OUT_CB, 1);
                        pack_tile(o, OUT_CB);
                        cb_push_back(OUT_CB, 1);
                    }
                    tile_regs_release();
                }
            } else {
                // today's blocks: K rows b*BW .. b*BW+BW-1 accumulate in DST; between blocks the sums drop to TF32 (today's reload)
                constexpr uint32_t BW = CT::block_w, NB = KT / BW;
                for (uint32_t g = 0; g < n_groups; ++g) {
                    tile_regs_acquire();
                    for (uint32_t b = 0; b < NB; ++b) {
                        if (b > 0) {
                            for (uint32_t o = 0; o < G; ++o) {
                                MATH((_llk_math_eltwise_unary_sfpu_params_(lm_tf32_iters<CT::tf32_iterations>, o, VectorMode::R)));
                            }
                            MATH(TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU));  // the next block's FPU writes after the SFPU
                        }
                        for (uint32_t kt = b * BW; kt < b * BW + BW; ++kt) {
                            cb_wait_front(F_CB, G);
                            for (uint32_t o = 0; o < G; ++o) {
                                matmul_block(ACT_CB, F_CB, kt, o, o, 0, 1, 1, 1);
                            }
                            cb_pop_front(F_CB, G);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t o = 0; o < G; ++o) {
                        cb_reserve_back(OUT_CB, 1);
                        pack_tile(o, OUT_CB);
                        cb_push_back(OUT_CB, 1);
                    }
                    tile_regs_release();
                }
            }
            UNPACK((get_local_cb_interface(ACT_CB).fifo_rd_ptr = saved));
        }
#else
        static void impl(const Args&) {}  // NCRISC runs LmHeadStreamer's reader
#endif
    };  // class Op
};  // struct LmHeadRows

struct LmHeadRowsHub {
    static constexpr uint32_t RECT0 = 12;  // BRISC's first rectangle argument (LmHeadHub's)
    static constexpr uint32_t STAMPS = 8;  // 0 start, 1 GO raised, 2 every DONE, 7 end (LmHeadHub's indices)

    template <uint32_t img_cb_, uint32_t stage_cb_, uint32_t k_tiles_, uint32_t go_off_, uint32_t done_sem_, uint32_t streamers_,
              uint32_t tile_rows_, uint32_t rows_>
    struct WriterCTArgs {
        static constexpr uint32_t img_cb = img_cb_, stage_cb = stage_cb_, k_tiles = k_tiles_, go_off = go_off_;
        static constexpr uint32_t done_sem = done_sem_, streamers = streamers_, tile_rows = tile_rows_, rows = rows_;
        static_assert(go_off % 16 == 0, "the GO word is 16-byte aligned (a NoC write keeps the low four address bits)");
        static_assert(tile_rows == 2 || tile_rows == 4 || tile_rows == 8, "a tile of 2, 4 or 8 rows");
        static_assert(rows >= 2 && rows <= tile_rows, "2 to TR rows");
        static_assert(go_off >= 64 * tile_rows * k_tiles, "the GO word lies past the image");
    };

    struct OtherCTArgs {};

    template <typename CT, bool IsActiveCore>
    class Op {
    public:
        void operator()([[maybe_unused]] const Args& a) {
            if constexpr (IsActiveCore) {
                impl(a);
            }
        }

    private:
#if defined(COMPILE_FOR_BRISC)
        static FORCE_INLINE void stamp(uint32_t stamps, uint32_t i) {
            if (stamps != 0) {
                pd_store(stamps + 4 * i, reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L));
            }
        }

        static FORCE_INLINE void mc(const Args& a, uint32_t src, uint32_t dst, uint32_t bytes) {
            const uint32_t n_rects = a[11];
            for (uint32_t r = 0; r < n_rects; ++r) {
                const uint32_t b = RECT0 + 6 * r;
                const uint64_t to = get_noc_multicast_addr(a[b], a[b + 1], a[b + 2], a[b + 3], dst);
                if (a[b + 5]) {
                    noc_async_write_multicast_loopback_src(src, to, bytes, a[b + 4]);
                } else {
                    noc_async_write_multicast(src, to, bytes, a[b + 4]);
                }
            }
        }

        static FORCE_INLINE void mc_go(const Args& a, uint32_t scratch, uint32_t go_addr, uint32_t value) {
            noc_async_writes_flushed();  // the data leaves before the GO word, on the same VC
            pd_store(scratch, value);
            const uint32_t n_rects = a[11];
            for (uint32_t r = 0; r < n_rects; ++r) {
                const uint32_t b = RECT0 + 6 * r;
                const uint64_t to = get_noc_multicast_addr(a[b], a[b + 1], a[b + 2], a[b + 3], go_addr);
                if (a[b + 5]) {
                    noc_semaphore_set_multicast_loopback_src(scratch, to, a[b + 4]);
                } else {
                    noc_semaphore_set_multicast(scratch, to, a[b + 4]);
                }
            }
            noc_async_writes_flushed();
        }

        static void impl(const Args& a) {
            constexpr uint32_t KT = CT::k_tiles, N = CT::streamers, TR = CT::tile_rows, R = CT::rows;
            constexpr uint32_t FACE = 32 * TR, TILE = 2 * FACE, PIECE = 64 * KT;
            const uint32_t act = a[1], go_value = a[2], stamps = a[10];
            const uint32_t done = get_semaphore(CT::done_sem);
            stamp(stamps, 0);
            // 1. feed: rows 0 to TR - 1 of every page's two faces, straight into the image (whole 64-byte grains)
            constexpr auto hid_args = TensorAccessorArgs<0>();
            const auto hidden = TensorAccessor(hid_args, a[3], 2048);
            const uint32_t img = get_write_ptr(CT::img_cb), stage = get_write_ptr(CT::stage_cb);
            for (uint32_t p = 0; p < KT; ++p) {
                noc_async_read(hidden.get_noc_addr(p, 0), img + TILE * p, FACE);
                noc_async_read(hidden.get_noc_addr(p, 512), img + TILE * p + FACE, FACE);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            if constexpr (R < TR) {  // the rows past R are the tensor's padding: zero in the image
                volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(img);
                for (uint32_t p = 0; p < KT; ++p) {
                    for (uint32_t face = 0; face < 2; ++face) {
                        const uint32_t base = (TILE * p + FACE * face) / 4;
                        for (uint32_t w = 8 * R; w < 8 * TR; ++w) {
                            d[base + w] = 0;
                        }
                    }
                }
            }
            for (uint32_t off = 0; off < TILE * KT; off += PIECE) {
                mc(a, img + off, act + off, PIECE);
            }
            mc_go(a, stage, act + CT::go_off, go_value);
            stamp(stamps, 1);
            // 2. every streamer's count, then GO back to zero
            pd_wait_ge(done, N);
            stamp(stamps, 2);
            mc_go(a, stage, act + CT::go_off, 0);
            noc_async_write_barrier();
            stamp(stamps, 7);
        }
#else
        static void impl(const Args&) {}
#endif
    };  // class Op
};  // struct LmHeadRowsHub

}  // namespace pd_blocks
