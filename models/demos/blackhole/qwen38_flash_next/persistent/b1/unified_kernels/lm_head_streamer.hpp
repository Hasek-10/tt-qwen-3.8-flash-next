// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// LmHeadStreamer: a streamer core's share of the LM head's vocabulary matvec, in the B1 unified-kernel format.  Each streamer
// owns a list of column groups (GROUP output tiles of 32 vocabulary entries each) of a weight that is DRAM width-sharded over the
// banks, and reads them from its own bank only: the weight is read IN PLACE, in the layout today's DRAM-sharded linears keep it
// (a bank shard is K_TILES rows of `nc` tiles, row-major), so the block needs no weight of its own.
//
// NCRISC  streams each group's K_TILES chunks (GROUP contiguous tiles of one K row, one NoC read each) into the wrapping F ring,
//         up to F_DEPTH reads in flight, as the compute frees chunks.  The weights do not depend on the activation, so the stream
//         starts at once (or, with hold_sem, once this core's semaphore hold_sem - 1 is set by another core of the launch).
// TRISC   waits for the activation (the GO word at act + go_off reaches the go value), then a group at a time: K_TILES x GROUP
//         matmul_block calls into GROUP fp32 DST tiles (one per output tile), packed as BF16 1x32 tiles into OUT.  The activation
//         is K_TILES 1x32 BF16 tiles at `act`, an L1 region at the same address on every core (the hub multicasts it there).
//         With block_w > 0 it replays today's DRAM-sharded matmul (bmm_large_block_zm_fused_bias_activation) bit for bit: the K
//         rows go in blocks of block_w (today's in0_block_w), and between blocks the group's fp32 sums lose what today's partials
//         reload takes from them: today packs them to an fp32 buffer and copies them back through srcA (its factory leaves that
//         buffer at the default unpack), and srcA holds TF32 (e8m10), so the low 13 mantissa bits go.  Here the SFPU clears those
//         bits in DST, in place (row 0's two faces), and the next block accumulates on top.  (Packing to a 1x32 buffer and copying
//         back does not work: the unpacker puts a 1x32 tile's two faces in adjacent srcA rows while the datacopy moves 16-row
//         faces, so face 1, values 16 to 31, came back wrong: persist-lmblock2q, NOTES 27.)
// BRISC   takes each output tile in order: with `logits`, writes its 32 values as row 0 of the logits tensor's page (two 64-byte
//         grains, values 0..15 at offset 0 and 16..31 at 512, the rest of each grain zero); with topk > 0, keeps the core's top
//         `topk` (value, id) pairs in the total order (bf16 value descending, id ascending: greedy_tail's scan rule).  At the end
//         it writes the list to its slot on the hub, waits for every write to be acknowledged, and raises the hub's DONE count
//         once (Handoff::Signal), so the hub may read the list and the next launch may read the logits.
//
// Buffers: f_cb (the ring: f_ring tiles, F_RING / GROUP chunks; one RISC produces, one acknowledges), act_cb (1x32 BF16 tiles,
// never pushed: the unpacker reads the activation region through it), out_cb (1x32 BF16 tiles, TRISC -> BRISC), stage_cb (BRISC
// scratch, never pushed: 8 x 128 bytes of logits grains, then the 8 x topk bytes of the list).
//
// Runtime args.  NCRISC: 0 groups, 1 bank, then two words a group: the weight tensor's buffer address (the bank's shard base),
// and n0 | nc << 16 (the group's first column in the bank shard, the shard's width in tiles).  TRISC: 0 groups, 1 act address,
// 2 go value.  BRISC: 0 groups, 1 logits address, 2 hub NoC x, 3 hub NoC y, 4 the list's address on the hub, 5 the logits row's
// pages (an output at or past it is a padding column: dropped), 6 .. one word a group: its first output page (the local
// vocabulary tile of its first column).  A core's groups come in rising page order, which the top-k's tie rule relies on.
// With multi_out (rows only, no top-k) each group names its own output tensor instead: from 6, two words a group, the output's
// buffer address and first | real << 16 (the group's first page in that tensor; its outputs at or past `real` are the bank
// shard's padding, dropped).  Every output is read through the accessor at tensor_cta, so they are alike (BF16 TILE pages in
// DRAM, interleaved); args 1 and 5 are unused.  One launch then writes several matvecs' rows (the PLE's key and value).
//
// Top-k list on the hub: [values: topk fp32 words, the bf16 bits << 16 | local ids: topk words], best first; an unfilled entry is
// value 0, id 0xFFFFFFFF.  Its order is the total order of greedy_tail: the bf16 value descending (-0.0 = +0.0), then the id
// ascending; so the hub's merge of the lists is the shard's top-k and its first entry today's greedy token.
#pragma once

#include "block_common.hpp"
#include "handoff.hpp"

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"
#endif
#endif

namespace pd_blocks {

#if defined(COMPILE_FOR_TRISC) && defined(TRISC_MATH)
// fp32 -> TF32 kept as fp32 in DST: the low 13 mantissa bits cleared, as srcA's unpack of an fp32 tile drops them.  Two
// iterations a face: rows 0 to 3 of faces 0 and 1 (VectorMode::R), so row 0, the 1x32 tile's 32 values, is covered.
template <int ITERATIONS>
inline void lm_tf32_iters() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(sfpi::vFloat(sfpi::dst_reg[0]));
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(bits & 0xFFFFE000U);
        sfpi::dst_reg++;
    }
}
#endif

// bf16 order as unsigned order (greedy_tail's scan): zeros canonicalized to +0.0 first, so -0.0 and +0.0 tie.  Its fp32
// counterpart (the bits << 16 the list holds) is LmHeadHub::key32, the same order.
FORCE_INLINE uint16_t lm_canonical16(uint16_t bits) { return (bits & 0x7FFFu) ? bits : uint16_t(0); }
FORCE_INLINE uint32_t lm_key16(uint16_t bits) { return (bits & 0x8000u) ? (~bits & 0xFFFFu) : (bits | 0x8000u); }

struct LmHeadStreamer {
    static constexpr uint32_t STAGE_SLOTS = 8;  // logits grains in flight before a flush
    static constexpr uint32_t STAGE_SLOT_BYTES = 128;
    static constexpr uint32_t LIST_OFFSET = STAGE_SLOTS * STAGE_SLOT_BYTES;

    // NCRISC.  group: tiles a read (one K row of a group); k_tiles: K rows; f_ring: the ring's tiles (a multiple of group);
    // f_depth: reads in flight (transaction ids 1..f_depth); hold_sem: 0, or 1 + the semaphore id that holds the stream; lead:
    // empty pages pushed first, so that a ring a block before this one left at a page that is not a multiple of group starts
    // this block's chunks on a chunk boundary (the route's ten-tile chunks: lead = (-pages pushed before) mod group).
    template <uint32_t f_cb_, uint32_t group_, uint32_t k_tiles_, uint32_t f_ring_, uint32_t f_depth_, uint32_t hold_sem_ = 0, uint32_t lead_ = 0>
    struct ReaderCTArgs {
        static constexpr uint32_t f_cb = f_cb_, group = group_, k_tiles = k_tiles_, f_ring = f_ring_, f_depth = f_depth_;
        static constexpr uint32_t hold_sem = hold_sem_, lead = lead_;
        static_assert(lead < group, "a lead is less than one chunk");
        static_assert(f_depth >= 1 && f_depth <= 7, "transaction ids 1-7");
        static_assert(f_ring % group == 0 && f_ring / group >= f_depth + 1, "the ring holds whole chunks, more than are in flight");
    };

    // BRISC.  logits: write the logits rows (tensor accessor args at positional index tensor_cta); topk: 0, or the list length;
    // done_sem: the hub's DONE semaphore id.
    template <uint32_t out_cb_, uint32_t stage_cb_, uint32_t group_, bool logits_, uint32_t topk_, uint32_t done_sem_, uint32_t tensor_cta_ = 0,
              bool multi_out_ = false>
    struct WriterCTArgs {
        static constexpr uint32_t out_cb = out_cb_, stage_cb = stage_cb_, group = group_, topk = topk_, done_sem = done_sem_;
        static constexpr uint32_t tensor_cta = tensor_cta_;
        static constexpr bool logits = logits_, multi_out = multi_out_;
        static_assert(logits || topk > 0, "the block writes the logits, a top-k list, or both");
        static_assert(!multi_out || (logits && topk == 0), "several output tensors: their rows only, no top-k list");
    };

    // TRISC.  group <= 4: the fp32 DST tiles of half-sync mode; lead: the reader's empty pages, dropped first.
    template <uint32_t f_cb_, uint32_t act_cb_, uint32_t out_cb_, uint32_t group_, uint32_t k_tiles_, uint32_t go_off_, uint32_t lead_ = 0, uint32_t block_w_ = 0>
    struct ComputeCTArgs {
        static constexpr uint32_t f_cb = f_cb_, act_cb = act_cb_, out_cb = out_cb_, group = group_, k_tiles = k_tiles_, go_off = go_off_;
        static constexpr uint32_t lead = lead_, block_w = block_w_;
        static_assert(group >= 1 && group <= 4, "one fp32 DST tile an output tile, half-sync mode");
        static_assert(block_w == 0 || k_tiles % block_w == 0, "today's K blocks are whole");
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
            constexpr uint32_t G = CT::group, KT = CT::k_tiles, DEPTH = CT::f_depth, TRID = 1;
            const uint32_t n_groups = a[0];
            const uint32_t bank = a[1];
            const uint32_t tile = get_tile_size(CT::f_cb);
            const uint32_t chunk = G * tile;
            if constexpr (CT::lead != 0) {  // to a chunk boundary
                cb_reserve_back(CT::f_cb, CT::lead);
                cb_push_back(CT::f_cb, CT::lead);
            }
            const auto ring = Ring<CT::f_ring / G>::at(CT::f_cb, chunk);  // starts where a block before this one left the ring
            const uint32_t total = n_groups * KT;
            if constexpr (CT::hold_sem != 0) {
                pd_wait_ge(get_semaphore(CT::hold_sem - 1), 1);
            }
            uint32_t g = 0, kt = 0;
            uint64_t base = n_groups ? get_noc_addr_from_bank_id<true>(bank, a[2]) : 0;
            uint32_t word = n_groups ? a[3] : 0;
            uint32_t iss = 0, land = 0;
            while (land < total) {
                if (iss < total && iss - land < DEPTH && cb_pages_reservable_at_back(CT::f_cb, G * (iss - land + 1))) {
                    const uint32_t n0 = word & 0xFFFF, nc = word >> 16;
                    noc_async_read_set_trid(TRID + iss % DEPTH);
                    noc_async_read(base + (kt * nc + n0) * tile, ring.addr(iss), chunk);
                    ++iss;
                    if (++kt == KT) {
                        kt = 0;
                        if (++g < n_groups) {
                            base = get_noc_addr_from_bank_id<true>(bank, a[2 + 2 * g]);
                            word = a[3 + 2 * g];
                        }
                    }
                }
                if (land < iss && ncrisc_noc_read_with_transaction_id_flushed(noc_index, TRID + land % DEPTH)) {
                    cb_push_back(CT::f_cb, G);
                    ++land;
                }
            }
            noc_async_read_set_trid(0);
        }

#elif defined(COMPILE_FOR_BRISC)
        template <typename Tensor>
        static FORCE_INLINE void run(const Args& a, [[maybe_unused]] const Tensor& logits) {
            constexpr uint32_t G = CT::group, K = CT::topk;
            const uint32_t n_groups = a[0];
            const uint32_t stage = get_write_ptr(CT::stage_cb);  // scratch: never reserved or pushed
            if constexpr (CT::logits) {
                // each slot is two 64-byte grains: [values 0..15 | zeros] and [values 16..31 | zeros]
                volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
                for (uint32_t w = 0; w < STAGE_SLOTS * STAGE_SLOT_BYTES / 4; ++w) {
                    s[w] = 0;
                }
            }
            [[maybe_unused]] uint32_t ckey[K > 0 ? K : 1], cid[K > 0 ? K : 1];
            [[maybe_unused]] uint16_t cbits[K > 0 ? K : 1];
            [[maybe_unused]] uint32_t n = 0;
            const uint32_t n_pages = a[5];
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
                    volatile tt_l1_ptr uint16_t* h = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_read_ptr(CT::out_cb));
                    if constexpr (CT::logits) {
                        const uint32_t slot_no = written % STAGE_SLOTS;
                        if (slot_no == 0 && written != 0) {
                            noc_async_writes_flushed();  // the slots' last writes have left this core
                        }
                        const uint32_t slot = stage + slot_no * STAGE_SLOT_BYTES;
                        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CT::out_cb));
                        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot);
                        for (uint32_t w = 0; w < 8; ++w) {
                            dst[w] = src[w];
                            dst[16 + w] = src[8 + w];
                        }
                        noc_async_write(slot, logits.get_noc_addr(page, 0), 64);
                        noc_async_write(slot + 64, logits.get_noc_addr(page, 512), 64);
                        ++written;
                    }
                    if constexpr (K > 0) {
                        // the stable insertion of greedy_tail's scan: ids rise in this core's order, so an element enters only
                        // when strictly above the last kept key and moves left only past strictly smaller keys
                        for (uint32_t lane = 0; lane < 32; ++lane) {
                            const uint16_t bits = h[lane];
                            const uint32_t key = lm_key16(lm_canonical16(bits));
                            if (n == K && key <= ckey[K - 1]) {
                                continue;
                            }
                            uint32_t j = n < K ? n : K - 1;
                            while (j > 0 && ckey[j - 1] < key) {
                                ckey[j] = ckey[j - 1];
                                cbits[j] = cbits[j - 1];
                                cid[j] = cid[j - 1];
                                --j;
                            }
                            ckey[j] = key;
                            cbits[j] = bits;
                            cid[j] = page * 32 + lane;
                            if (n < K) {
                                ++n;
                            }
                        }
                    }
                    cb_pop_front(CT::out_cb, 1);
                }
            }
            if constexpr (K > 0) {
                // the list [values (fp32 bits of the bf16) | local ids], an unfilled slot: value 0, id 0xFFFFFFFF
                volatile tt_l1_ptr uint32_t* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + LIST_OFFSET);
                for (uint32_t i = 0; i < K; ++i) {
                    list[i] = i < n ? static_cast<uint32_t>(cbits[i]) << 16 : 0u;
                    list[K + i] = i < n ? cid[i] : 0xFFFFFFFFu;
                }
                noc_async_write(stage + LIST_OFFSET, get_noc_addr(a[2], a[3], a[4]), 8 * K);
            }
            // every logits row and the list acknowledged, then one count on the hub
            Handoff::Signal<Handoff::CTArgs<CT::done_sem>, true> done;
            done({a[2], a[3]});
        }

        // multi_out: each group's rows into its own tensor (args 6 + 2g, 7 + 2g); a padding output is popped, not written
        static FORCE_INLINE void run_multi(const Args& a) {
            constexpr uint32_t G = CT::group;
            constexpr auto args = TensorAccessorArgs<CT::tensor_cta>();
            const uint32_t n_groups = a[0];
            const uint32_t stage = get_write_ptr(CT::stage_cb);  // scratch: never reserved or pushed
            volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
            for (uint32_t w = 0; w < STAGE_SLOTS * STAGE_SLOT_BYTES / 4; ++w) {
                s[w] = 0;
            }
            uint32_t written = 0;
            for (uint32_t g = 0; g < n_groups; ++g) {
                const auto out = TensorAccessor(args, a[6 + 2 * g], 2048);
                const uint32_t word = a[7 + 2 * g];
                const uint32_t first = word & 0xFFFFu, real = word >> 16;
                for (uint32_t o = 0; o < G; ++o) {
                    cb_wait_front(CT::out_cb, 1);
                    if (o >= real) {
                        cb_pop_front(CT::out_cb, 1);
                        continue;
                    }
                    invalidate_l1_cache();
                    const uint32_t slot_no = written % STAGE_SLOTS;
                    if (slot_no == 0 && written != 0) {
                        noc_async_writes_flushed();  // the slots' last writes have left this core
                    }
                    const uint32_t slot = stage + slot_no * STAGE_SLOT_BYTES;
                    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CT::out_cb));
                    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot);
                    for (uint32_t w = 0; w < 8; ++w) {
                        dst[w] = src[w];
                        dst[16 + w] = src[8 + w];
                    }
                    noc_async_write(slot, out.get_noc_addr(first + o, 0), 64);
                    noc_async_write(slot + 64, out.get_noc_addr(first + o, 512), 64);
                    ++written;
                    cb_pop_front(CT::out_cb, 1);
                }
            }
            // every row acknowledged, then one count on the hub
            Handoff::Signal<Handoff::CTArgs<CT::done_sem>, true> done;
            done({a[2], a[3]});
        }

        static void impl(const Args& a) {
            if constexpr (CT::multi_out) {
                run_multi(a);
            } else if constexpr (CT::logits) {
                constexpr auto args = TensorAccessorArgs<CT::tensor_cta>();
                const auto logits = TensorAccessor(args, a[1], 2048);
                run(a, logits);
            } else {
                run(a, 0u);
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
            if constexpr (CT::lead != 0) {
                cb_wait_front(F_CB, CT::lead);
                cb_pop_front(F_CB, CT::lead);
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
                                MATH((_llk_math_eltwise_unary_sfpu_params_(lm_tf32_iters<2>, o, VectorMode::R)));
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
#endif
    };  // class Op
};  // struct LmHeadStreamer

}  // namespace pd_blocks
