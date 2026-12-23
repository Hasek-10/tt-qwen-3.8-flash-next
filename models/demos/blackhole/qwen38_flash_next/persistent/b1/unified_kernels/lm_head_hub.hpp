// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// LmHeadHub: one core a chip that feeds the LM head's streamers (LmHeadStreamer) and, with topk > 0, merges their top-k lists
// into the vocabulary's top-k over the chips of a 1 x RING fabric line.  In the B1 unified-kernel format.
//
// BRISC (NOC_1)
//   1. feed: reads row 0 of the K_TILES pages of the gathered hidden state (a BF16 TILE [1, 1, 1, 32 K_TILES] tensor, DRAM or
//      L1). Read each face row directly into the image from L1, or compact two 64-byte grains per page from DRAM. Then
//      multicasts the image to `act` on every core of the rectangles, then sets the GO word (act + go_off) to the go value
//      (the same rectangles, the data first on the same virtual channel, as the route hub's mc and mc_go).
//   2. waits for `streamers` counts on its program semaphore done_sem (one a streamer: its list and logits rows are written and
//      acknowledged), then sets GO back to zero on every core.
//   3. topk > 0: merges the streamers' lists (at `lists`, 8 topk bytes a streamer, in streamer order) into this shard's top topk
//      under the total order (bf16 value descending, id ascending) with global ids (local id + id base), writes them into its
//      own slot of the exchange region (xchg + rank x 8 topk, a persistent L1 tensor at the same address on every chip), and
//      releases NCRISC by raising done_sem once more (no streamer raises it again in this launch).  It sends the slot to the
//      ranks above (one fused write + atomic increment a peer, line multicast), waits until the exchange semaphore xsem (a
//      global semaphore) has RING - 1 arrivals, merges the RING shard heads into the greedy token (the largest value, the
//      lowest global id among equal values), and writes the token row (FP32 TILE [1, 1, 1, 32]: lane 0 = float(id), the
//      rest of row 0 zero) and the candidate row (FP32 ROW_MAJOR [1, 1, 1, 2 RING topk]: shard d's values, then its ids as
//      fp32, for d in rank order).  It resets xsem last.
// NCRISC (NOC_0), topk > 0: waits for BRISC's release, sends the same slot to the ranks below.
// TRISC: nothing.
//
// Cross-chip rule (as the route hub's): a peer may send its slot before this chip's launch has started, so the slots and xsem
// live in allocations that outlive a launch, each chip writes only its own rank's slot on its peers, and every count a launch
// receives is consumed and reset before the launch ends.  The next launch's sends cannot overtake the reset when every chip
// must pass a cross-chip exchange that needs this chip between two LM-head launches (any decode layer does); a probe that runs
// the op back to back relies on the matvec's few hundred microseconds instead (LM_HEAD.md, "Cross-chip safety").
//
// Buffers, hub only, never pushed (scratch): hid_cb (K_TILES x 128 bytes of grains), img_cb (K_TILES x 64 bytes), stage_cb
// (stage_bytes(): the GO scratch word, the token row's two grains, the candidate row).
//
// Runtime args.  BRISC: 0 rank, 1 act, 2 go value, 3 hidden address, 4 lists, 5 xchg, 6 xsem, 7 token row address, 8 candidate
// row address, 9 id base, 10 stamps (STAMPS words of L1 for wall-clock stamps; 0: none), 11 n_rects, 12.. six words a rectangle
// (NOC_1 corners x0 y0 x1 y1, cores, loopback), then (topk > 0) the forward fabric connection's args.  NCRISC: 0 rank, 1 xchg,
// 2 xsem, then the backward fabric connection's args.  BRISC's positional CT args: the hidden state's tensor accessor, then
// (topk > 0) the token row's and the candidate row's.
#pragma once

#include "block_common.hpp"

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "../../../ttnn/fused/gr_fold/kernels/transport_phase.h"  // LineSender: the line's connections, as the route hub's
#endif

namespace pd_blocks {

struct LmHeadHub {
    static constexpr uint32_t RECT0 = 12;  // BRISC's first rectangle argument
    static constexpr uint32_t STAMPS = 8;  // 0 start, 1 GO raised, 2 every DONE, 3 shard merged, 4 sent, 5 peers in, 6 rows written, 7 end
    static constexpr uint32_t TOKEN_OFF = 64, CAND_OFF = 192;  // in stage_cb, after the GO scratch word (64-byte grains)
    static constexpr uint32_t stage_bytes(uint32_t ring, uint32_t topk) { return CAND_OFF + ring * 8 * topk; }

    // fp32 bit patterns in unsigned order (greedy_tail's): +0.0 and -0.0 tie
    static FORCE_INLINE uint32_t key32(uint32_t bits) {
        bits = (bits & 0x7FFFFFFFu) ? bits : 0u;
        return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    }

    template <uint32_t hid_cb_, uint32_t img_cb_, uint32_t stage_cb_, uint32_t k_tiles_, uint32_t go_off_, uint32_t done_sem_,
              uint32_t streamers_, uint32_t topk_, uint32_t ring_>
    struct WriterCTArgs {
        static constexpr uint32_t hid_cb = hid_cb_, img_cb = img_cb_, stage_cb = stage_cb_, k_tiles = k_tiles_, go_off = go_off_;
        static constexpr uint32_t done_sem = done_sem_, streamers = streamers_, topk = topk_, ring = ring_;
        static_assert(go_off % 16 == 0, "the GO word is 16-byte aligned (a NoC write keeps the low four address bits)");
        static_assert(streamers >= 1 && streamers <= 64, "one merge cursor a streamer on the stack");
        static_assert(topk <= 64, "a list is at most 512 bytes");
    };

    template <uint32_t done_sem_, uint32_t streamers_, uint32_t topk_, uint32_t ring_>
    struct ReaderCTArgs {
        static constexpr uint32_t done_sem = done_sem_, streamers = streamers_, topk = topk_, ring = ring_;
    };

    struct ComputeCTArgs {};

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

        static FORCE_INLINE uint32_t fp32_of(uint32_t id) {
            const float f = static_cast<float>(id);  // exact below 2^24
            uint32_t u;
            __builtin_memcpy(&u, &f, 4);
            return u;
        }

        // The shard's top K from N sorted lists ([values | ids] each, at `lists`), ids plus id_add, into `slot`.  One key and id
        // a list's head on the stack, so a pick is N compares.
        template <uint32_t N, uint32_t K>
        static FORCE_INLINE void merge(uint32_t lists, uint32_t slot, uint32_t id_add) {
            volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lists);
            volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot);
            uint32_t at[N], hk[N], hid[N];
            for (uint32_t j = 0; j < N; ++j) {
                at[j] = 0;
                hid[j] = w[2 * K * j + K];
                hk[j] = hid[j] == 0xFFFFFFFFu ? 0u : key32(w[2 * K * j]);
            }
            for (uint32_t i = 0; i < K; ++i) {
                uint32_t best = N;
                for (uint32_t j = 0; j < N; ++j) {
                    if (hid[j] == 0xFFFFFFFFu) {
                        continue;
                    }
                    if (best == N || hk[j] > hk[best] || (hk[j] == hk[best] && hid[j] < hid[best])) {
                        best = j;
                    }
                }
                if (best == N) {
                    out[i] = 0;
                    out[K + i] = 0xFFFFFFFFu;
                    continue;
                }
                out[i] = w[2 * K * best + at[best]];
                out[K + i] = hid[best] + id_add;
                const uint32_t n = ++at[best];
                hid[best] = n < K ? w[2 * K * best + K + n] : 0xFFFFFFFFu;
                hk[best] = hid[best] == 0xFFFFFFFFu ? 0u : key32(w[2 * K * best + n]);
            }
        }

        static void impl(const Args& a) {
            constexpr uint32_t KT = CT::k_tiles, K = CT::topk, RING = CT::ring, N = CT::streamers;
            const uint32_t rank = a[0], act = a[1], go_value = a[2], stamps = a[10];
            const uint32_t done = get_semaphore(CT::done_sem);
            stamp(stamps, 0);
            [[maybe_unused]] size_t arg_idx = RECT0 + 6 * a[11];
            [[maybe_unused]] LineSender line;
            if constexpr (K > 0) {
                line.open<RING>(rank, arg_idx);  // forward: the ranks above
            }
            // 1. feed
            constexpr auto hid_args = TensorAccessorArgs<0>();
            const auto hidden = TensorAccessor(hid_args, a[3], 2048);
            const uint32_t hid = get_write_ptr(CT::hid_cb), img = get_write_ptr(CT::img_cb), stage = get_write_ptr(CT::stage_cb);
            if constexpr (!TensorAccessorArgs<0>::is_dram) {
                // L1 permits 32-byte transfers to both halves of a 1x32 tile.
                // Preserve face order without staging or a scalar repack.
                static_assert(32 % NOC_L1_READ_ALIGNMENT_BYTES == 0);
                for (uint32_t p = 0; p < KT; ++p) {
                    const uint64_t src = hidden.get_noc_addr(p, 0);
                    noc_async_read(src, img + 64 * p, 32);
                    noc_async_read(src + 512, img + 64 * p + 32, 32);
                }
                noc_async_read_barrier();
            } else {
                for (uint32_t p = 0; p < KT; ++p) {
                    noc_async_read(hidden.get_noc_addr(p, 0), hid + 128 * p, 64);
                    noc_async_read(hidden.get_noc_addr(p, 512), hid + 128 * p + 64, 64);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                {
                    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hid);
                    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(img);
                    for (uint32_t p = 0; p < KT; ++p) {
                        for (uint32_t w = 0; w < 8; ++w) {
                            d[16 * p + w] = s[32 * p + w];           // values 0..15 of the page's row 0 (face 0)
                            d[16 * p + 8 + w] = s[32 * p + 16 + w];  // values 16..31 (face 1)
                        }
                    }
                }
            }
            mc(a, img, act, 64 * KT);
            mc_go(a, stage, act + CT::go_off, go_value);
            stamp(stamps, 1);
            // 2. every streamer's count, then GO back to zero
            pd_wait_ge(done, N);
            stamp(stamps, 2);
            mc_go(a, stage, act + CT::go_off, 0);
            if constexpr (K > 0) {
                // 3. this shard's top K into this rank's exchange slot, then NCRISC's release and the forward sends
                const uint32_t lists = a[4], xchg = a[5], xsem = a[6];
                const uint32_t mine = xchg + rank * 8 * K;
                invalidate_l1_cache();
                merge<N, K>(lists, mine, a[9]);
                stamp(stamps, 3);
                pd_store(done, N + 1);  // every streamer's count is in: nothing else raises it in this launch
                if (line.has_peers) {
                    noc_async_writes_flushed();
                    fabric_multicast_noc_fused_unicast_with_atomic_inc(
                        &line.connection, line.header, mine, 8 * K,
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{safe_get_noc_addr(my_x[0], my_y[0], mine, 0),
                                                                             safe_get_noc_addr(my_x[0], my_y[0], xsem, 0), 1, true},
                        1, static_cast<uint8_t>(line.range));
                }
                stamp(stamps, 4);
                pd_wait_ge(xsem, RING - 1);
                stamp(stamps, 5);
                // the token: the best of the RING shard heads (slot d holds rank d's list, global ids)
                volatile tt_l1_ptr uint32_t* x = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xchg);
                uint32_t best = RING, best_key = 0;
                for (uint32_t d = 0; d < RING; ++d) {
                    const uint32_t id = x[2 * K * d + K];
                    if (id == 0xFFFFFFFFu) {
                        continue;
                    }
                    const uint32_t key = key32(x[2 * K * d]);
                    if (best == RING || key > best_key || (key == best_key && id < x[2 * K * best + K])) {
                        best = d;
                        best_key = key;
                    }
                }
                volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
                for (uint32_t w = 0; w < 32; ++w) {  // the token row's two grains: row 0 of faces 0 and 1
                    s[TOKEN_OFF / 4 + w] = 0;
                }
                s[TOKEN_OFF / 4] = best == RING ? 0u : fp32_of(x[2 * K * best + K]);
                for (uint32_t d = 0; d < RING; ++d) {
                    for (uint32_t i = 0; i < K; ++i) {
                        const uint32_t id = x[2 * K * d + K + i];
                        s[CAND_OFF / 4 + 2 * K * d + i] = x[2 * K * d + i];
                        s[CAND_OFF / 4 + 2 * K * d + K + i] = id == 0xFFFFFFFFu ? 0u : fp32_of(id);
                    }
                }
                // dependent on CT, so a feed-only build (no such args) never instantiates them
                constexpr auto tok_args = TensorAccessorArgs<(K > 0 ? hid_args.next_compile_time_args_offset() : 0)>();
                constexpr auto cand_args = TensorAccessorArgs<tok_args.next_compile_time_args_offset()>();
                const auto token = TensorAccessor(tok_args, a[7], 4096);
                const auto cand = TensorAccessor(cand_args, a[8], RING * 8 * K);
                noc_async_write(stage + TOKEN_OFF, token.get_noc_addr(0, 0), 64);
                noc_async_write(stage + TOKEN_OFF + 64, token.get_noc_addr(0, 1024), 64);
                noc_async_write(stage + CAND_OFF, cand.get_noc_addr(0, 0), RING * 8 * K);
                noc_async_write_barrier();
                stamp(stamps, 6);
                pd_store(xsem, 0);  // all RING - 1 arrivals of this launch are in and consumed
                line.close();
            }
            noc_async_write_barrier();
            stamp(stamps, 7);
        }

#elif defined(COMPILE_FOR_NCRISC)
        static void impl(const Args& a) {
            constexpr uint32_t K = CT::topk;
            if constexpr (K > 0) {
                const uint32_t rank = a[0], xchg = a[1], xsem = a[2];
                const uint32_t mine = xchg + rank * 8 * K;
                size_t arg_idx = 3;
                LineSender line;
                line.open<CT::ring>(rank, arg_idx);  // backward: the ranks below
                pd_wait_ge(get_semaphore(CT::done_sem), CT::streamers + 1);  // BRISC: this rank's slot is in place
                if (line.has_peers) {
                    noc_async_writes_flushed();
                    fabric_multicast_noc_fused_unicast_with_atomic_inc(
                        &line.connection, line.header, mine, 8 * K,
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{safe_get_noc_addr(my_x[0], my_y[0], mine, 0),
                                                                             safe_get_noc_addr(my_x[0], my_y[0], xsem, 0), 1, true},
                        1, static_cast<uint8_t>(line.range));
                }
                line.close();
            }
        }

#elif defined(COMPILE_FOR_TRISC)
        static void impl(const Args&) {}
#endif
    };  // class Op
};  // struct LmHeadHub

}  // namespace pd_blocks
