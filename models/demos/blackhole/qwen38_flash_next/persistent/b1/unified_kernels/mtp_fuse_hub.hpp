// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// MtpFuseHub: one core a chip that ties the draft row's input fusion together (fused_ops/mtp_fuse, stage D2).  In the B1
// unified-kernel format.  The program has three kinds of cores a chip:
//   norm cores (ROWS: one for the embedding's local slice, one a branch of the residual's): the eager norm's LLK sequence
//     (kernels/mtp_norm_compute.cpp) with gr_read's reader and gr_fold's two-phase writer, unchanged.  A norm core hands this hub
//     its fp32 statistics tile (phase A) and later its LT normalized BF16 tiles (phase B), each a 1 x 1 multicast into one of
//     this hub's landing buffers plus one count on a program semaphore of this hub;
//   streamers (LmHeadStreamer's reader and writer, unchanged, with MtpFuseStreamer's compute): the two projections and the sum;
//   this hub, which does what the transport cores and the LM-head hub do in the programs those kernels come from.
//
// BRISC (NOC_1)
//   1. waits for ROWS statistics tiles (stats_sem), releases NCRISC (nc_sem = 1) and sends each tile to the ranks above: one
//      fused write + atomic increment a tile (line multicast), the payload into the peer's page r * RING + rank of the gathered
//      statistics tensor, the count on the peer's word xs_stats (transport_phase.h's send, with this hub as the transport core).
//   2. waits until xs_stats has ROWS x (RING - 1) arrivals, sets it back to zero, and raises every norm core's gate semaphore
//      once (the norm cores' reader streams the gathered statistics at gate = 2: this count and the core's own, after its own
//      page is written).
//   3. waits for ROWS counts on rows_sem: every norm core's normalized tiles are in the landing buffer.
//   4. streamers == 0 (the norm alone): releases NCRISC (nc_sem = 2), sends one count to every rank above on xs_rows, waits
//      for RING - 1 and sets xs_rows back to zero.  This second round is what keeps a peer from starting its next launch
//      (and sending that launch's statistics here) before this chip's norm cores have read this launch's.
//   5. streamers > 0: copies row 0 of the landing tiles into this rank's slots of the image (img_cb: ROWS rows of
//      RING x LT 1x32 BF16 tiles, 64 bytes each; row r, rank d, tile j at ((r RING + d) LT + j) x 64), releases NCRISC
//      (nc_sem = 2) and sends each row's slot (LT x 64 bytes) to the ranks above, the payload into the same address on the
//      peer's hub, the count on xs_rows.  Waits for ROWS x (RING - 1) arrivals and sets xs_rows back to zero: the image is
//      whole.
//   6. multicasts the image, a row at a time (the LM head's size: RING LT x 64 bytes), to the address of act_cb on every core
//      of the rectangles (act_cb is declared on every core of this program, so the address is the buffer's on all of them and
//      in no other buffer; on a core outside the program it is free buffer space), waits for the acknowledgements, and raises
//      every streamer's hold semaphore once (their reader starts the weight stream on it: a program semaphore starts from zero
//      at every launch, which a GO word in buffer space would not).
//   7. waits for `streamers` counts on done_sem (each streamer's rows are written and acknowledged).
// NCRISC (NOC_0): waits for nc_sem = 1 and sends the statistics tiles to the ranks below; waits for nc_sem = 2 and sends the
//   rows (or the one count) to the ranks below.
// TRISC: nothing.
//
// Cross-chip rule.  xs_stats and xs_rows are two words of an L1 allocation that outlives the launch, at the same address on
// every chip (zero when it is made; a launch never sets them at its start).  A count is consumed and set back to zero right
// after its wait.  A peer's next launch cannot send before that: it starts after its own hub has finished this launch, which
// needs this chip's second-round sends (step 4 or 5), and those follow both resets of steps 2 and the wait of step 3.  The
// gathered statistics pages are DRAM and outlive the launch; the image is program buffer space, and a peer writes it only in
// its second round, which needs this chip's statistics of the same launch (so this chip's launch has started).
//
// Buffers, hub: stats_cb (ROWS fp32 tiles, landing; declared on the norm cores too, which only take its address), norm_cb
// (ROWS x LT BF16 tiles, landing; the same), img_cb (hub only), act_cb (every core of the program).  None is pushed.
//
// Notes (a[1], 0: none): 128 bytes of L1 the host reads after a stall.  Words 0..9: wall-clock stamps (0 start, 1 statistics
// in, 2 sent, 3 peers' statistics in, 4 gates raised, 5 rows in, 6 second round sent, 7 peers in, 8 fed, 9 done).  Words
// 16..25, a pair a wait k (0 stats_sem, 1 xs_stats, 2 rows_sem, 3 xs_rows, 4 done_sem): the count it waits for, the count it
// last saw | 0x80000000.  Words 1 to 31 are set to zero at a launch's start, so what a stalled launch shows is its own.
//
// Runtime args.  BRISC: 0 rank, 1 notes, 2 xs_stats, 3 xs_rows, 4 the gathered statistics tensor's address, 5 n_rects, 6.. six
// words a rectangle (NOC_1 corners x0 y0 x1 y1, cores, loopback), then ROWS words (norm core r's NoC x | y << 16), then
// `streamers` words (each streamer's NoC x | y << 16), then the forward fabric connection's args.  NCRISC: 0 rank, 1 xs_stats,
// 2 xs_rows, 3 the gathered statistics tensor's address, then the backward fabric connection's args.  Positional CT args, both
// RISCs: the gathered statistics tensor's accessor.
#pragma once

#include "block_common.hpp"

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "../../../ttnn/fused/gr_fold/kernels/transport_phase.h"  // LineSender: the line's connections, as the LM-head hub's
#endif

namespace pd_blocks {

struct MtpFuseHub {
    static constexpr uint32_t RECT0 = 6;       // BRISC's first rectangle argument
    static constexpr uint32_t NOTE_WAITS = 16;  // the notes' first wait word
    static constexpr uint32_t NOTE_CLEAR = 32;  // words 1 to 31 are set to zero at a launch's start (the cross-chip counts are words 64 and 80)
    static constexpr uint32_t STATS_TILE = 4096, NORM_TILE = 2048, ROW_TILE = 64;

    template <uint32_t stats_cb_, uint32_t norm_cb_, uint32_t img_cb_, uint32_t act_cb_, uint32_t rows_, uint32_t local_tiles_, uint32_t ring_,
              uint32_t streamers_, uint32_t stats_sem_, uint32_t rows_sem_, uint32_t nc_sem_, uint32_t gate_sem_, uint32_t hold_sem_,
              uint32_t done_sem_>
    struct WriterCTArgs {
        static constexpr uint32_t stats_cb = stats_cb_, norm_cb = norm_cb_, img_cb = img_cb_, act_cb = act_cb_, rows = rows_;
        static constexpr uint32_t local_tiles = local_tiles_, ring = ring_, streamers = streamers_, stats_sem = stats_sem_;
        static constexpr uint32_t rows_sem = rows_sem_, nc_sem = nc_sem_, gate_sem = gate_sem_, hold_sem = hold_sem_, done_sem = done_sem_;
        static_assert(rows >= 1 && rows <= 8 && ring >= 2 && local_tiles >= 1, "ROWS statistics tiles, a line of RING chips");
        static_assert(streamers <= 64, "one argument word a streamer");
        static_assert(local_tiles * ROW_TILE <= 4096, "a row's slot is one fabric payload");
    };

    template <uint32_t stats_cb_, uint32_t img_cb_, uint32_t rows_, uint32_t local_tiles_, uint32_t ring_, uint32_t streamers_, uint32_t nc_sem_>
    struct ReaderCTArgs {
        static constexpr uint32_t stats_cb = stats_cb_, img_cb = img_cb_, rows = rows_, local_tiles = local_tiles_, ring = ring_;
        static constexpr uint32_t streamers = streamers_, nc_sem = nc_sem_;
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
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
        // One statistics tile to this RISC's side of the line: transport_phase.h's send (the payload into the peer's page, then
        // one count on the peer's word).
        template <typename Stats>
        static FORCE_INLINE void send_stats(LineSender& line, const Stats& stats, uint32_t src, uint32_t page, uint32_t count_addr) {
            noc_async_writes_flushed();
            fabric_multicast_noc_fused_unicast_with_atomic_inc(
                &line.connection, line.header, src, STATS_TILE,
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{stats.get_noc_addr(page, 0, 0),
                                                                     safe_get_noc_addr(my_x[0], my_y[0], count_addr, 0), 1, true},
                1, static_cast<uint8_t>(line.range));
        }

        // One row's slot of the image to the same address on this RISC's side of the line: the LM-head hub's send of its list.
        static FORCE_INLINE void send_slot(LineSender& line, uint32_t slot, uint32_t bytes, uint32_t count_addr) {
            noc_async_writes_flushed();
            fabric_multicast_noc_fused_unicast_with_atomic_inc(
                &line.connection, line.header, slot, bytes,
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{safe_get_noc_addr(my_x[0], my_y[0], slot, 0),
                                                                     safe_get_noc_addr(my_x[0], my_y[0], count_addr, 0), 1, true},
                1, static_cast<uint8_t>(line.range));
        }
#endif

#if defined(COMPILE_FOR_BRISC)
        static FORCE_INLINE void stamp(uint32_t notes, uint32_t i) {
            if (notes != 0) {
                pd_store(notes + 4 * i, reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L));
            }
        }

        // pd_wait_ge, with the count it waits for and the count it last saw kept where the host can read them after a stall.
        static FORCE_INLINE void wait_note(uint32_t addr, uint32_t target, uint32_t notes, uint32_t k) {
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
            if (notes != 0) {
                pd_store(notes + 4 * (NOTE_WAITS + 2 * k), target);
            }
            invalidate_l1_cache();  // the word is written from other cores
            uint32_t v = *p;
            while (static_cast<int32_t>(v - target) < 0) {
                if (notes != 0) {
                    pd_store(notes + 4 * (NOTE_WAITS + 2 * k + 1), v | 0x80000000u);
                }
                invalidate_l1_cache();
                v = *p;
            }
            if (notes != 0) {
                pd_store(notes + 4 * (NOTE_WAITS + 2 * k + 1), v | 0x80000000u);
            }
        }

        // LmHeadHub::mc: `bytes` from `src` to `dst` on every core of the rectangles
        static FORCE_INLINE void mc(const Args& a, uint32_t src, uint32_t dst, uint32_t bytes) {
            const uint32_t n_rects = a[5];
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

        static void impl(const Args& a) {
            constexpr uint32_t ROWS = CT::rows, LT = CT::local_tiles, RING = CT::ring, N = CT::streamers;
            constexpr uint32_t SLOT = LT * ROW_TILE, ROW = RING * SLOT;
            const uint32_t rank = a[0], notes = a[1], xs_stats = a[2], xs_rows = a[3];
            const uint32_t norm0 = RECT0 + 6 * a[5], st0 = norm0 + ROWS;
            if (notes != 0) {  // the stamps and wait words of the launch before: a stall must not show them (the two counts are not here)
                for (uint32_t i = 1; i < NOTE_CLEAR; ++i) {
                    pd_store(notes + 4 * i, 0);
                }
            }
            stamp(notes, 0);
            size_t arg_idx = st0 + N;
            LineSender line;
            line.open<RING>(rank, arg_idx);  // forward: the ranks above
            constexpr auto stats_args = TensorAccessorArgs<0>();
            const auto stats = TensorAccessor(stats_args, a[4]);
            const uint32_t s_cb = get_write_ptr(CT::stats_cb), nc = get_semaphore(CT::nc_sem);
            // 1. this chip's statistics tiles, to the ranks above (NCRISC: below)
            wait_note(get_semaphore(CT::stats_sem), ROWS, notes, 0);
            stamp(notes, 1);
            pd_store(nc, 1);
            if (line.has_peers) {
                for (uint32_t r = 0; r < ROWS; ++r) {
                    send_stats(line, stats, s_cb + r * STATS_TILE, r * RING + rank, xs_stats);
                }
            }
            stamp(notes, 2);
            // 2. every peer's tiles are in the gathered pages: the count is consumed, the norm cores may read them
            wait_note(xs_stats, ROWS * (RING - 1), notes, 1);
            pd_store(xs_stats, 0);
            stamp(notes, 3);
            for (uint32_t r = 0; r < ROWS; ++r) {
                const uint32_t xy = a[norm0 + r];
                noc_semaphore_inc(get_noc_addr(xy & 0xFFFFu, xy >> 16, get_semaphore(CT::gate_sem)), 1);
            }
            noc_async_atomic_barrier();
            stamp(notes, 4);
            // 3. the normalized tiles of every norm core
            wait_note(get_semaphore(CT::rows_sem), ROWS, notes, 2);
            stamp(notes, 5);
            if constexpr (N == 0) {
                // 4. the norm alone: one count a peer closes the launch
                pd_store(nc, 2);
                line.arrive(xs_rows);
                stamp(notes, 6);
                wait_note(xs_rows, RING - 1, notes, 3);
                pd_store(xs_rows, 0);
                stamp(notes, 7);
            } else {
                // 5. row 0 of each landing tile (values 0..15 at the tile's byte 0, 16..31 at 512) into this rank's slots
                const uint32_t n_cb = get_write_ptr(CT::norm_cb), img = get_write_ptr(CT::img_cb), act = get_write_ptr(CT::act_cb);
                invalidate_l1_cache();
                for (uint32_t r = 0; r < ROWS; ++r) {
                    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(img + r * ROW + rank * SLOT);
                    for (uint32_t j = 0; j < LT; ++j) {
                        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(n_cb + (r * LT + j) * NORM_TILE);
                        for (uint32_t w = 0; w < 8; ++w) {
                            d[16 * j + w] = s[w];
                            d[16 * j + 8 + w] = s[128 + w];
                        }
                    }
                }
                pd_store(nc, 2);
                if (line.has_peers) {
                    for (uint32_t r = 0; r < ROWS; ++r) {
                        send_slot(line, img + r * ROW + rank * SLOT, SLOT, xs_rows);
                    }
                }
                stamp(notes, 6);
                wait_note(xs_rows, ROWS * (RING - 1), notes, 3);
                pd_store(xs_rows, 0);
                stamp(notes, 7);
                // 6. the image to every core, then the streamers' weight streams
                noc_async_writes_flushed();
                for (uint32_t r = 0; r < ROWS; ++r) {
                    mc(a, img + r * ROW, act + r * ROW, ROW);
                }
                noc_async_write_barrier();
                for (uint32_t s = 0; s < N; ++s) {
                    const uint32_t xy = a[st0 + s];
                    noc_semaphore_inc(get_noc_addr(xy & 0xFFFFu, xy >> 16, get_semaphore(CT::hold_sem)), 1);
                }
                noc_async_atomic_barrier();
                stamp(notes, 8);
                // 7. every streamer's rows are written
                wait_note(get_semaphore(CT::done_sem), N, notes, 4);
            }
            line.close();
            noc_async_write_barrier();
            noc_async_atomic_barrier();
            stamp(notes, 9);
        }

#elif defined(COMPILE_FOR_NCRISC)
        static void impl(const Args& a) {
            constexpr uint32_t ROWS = CT::rows, LT = CT::local_tiles, RING = CT::ring;
            constexpr uint32_t SLOT = LT * ROW_TILE, ROW = RING * SLOT;
            const uint32_t rank = a[0], xs_stats = a[1], xs_rows = a[2];
            size_t arg_idx = 4;
            LineSender line;
            line.open<RING>(rank, arg_idx);  // backward: the ranks below
            constexpr auto stats_args = TensorAccessorArgs<0>();
            const auto stats = TensorAccessor(stats_args, a[3]);
            const uint32_t s_cb = get_write_ptr(CT::stats_cb), nc = get_semaphore(CT::nc_sem);
            invalidate_l1_cache();  // nc is BRISC's store of this launch, never a value this RISC read before
            pd_wait_ge(nc, 1);  // BRISC: this chip's statistics tiles are in the landing buffer
            if (line.has_peers) {
                for (uint32_t r = 0; r < ROWS; ++r) {
                    send_stats(line, stats, s_cb + r * STATS_TILE, r * RING + rank, xs_stats);
                }
            }
            invalidate_l1_cache();
            pd_wait_ge(nc, 2);  // BRISC: this rank's slots of the image are in place (or, the norm alone, its rows are in)
            if constexpr (CT::streamers == 0) {
                line.arrive(xs_rows);
            } else {
                if (line.has_peers) {
                    const uint32_t img = get_write_ptr(CT::img_cb);
                    for (uint32_t r = 0; r < ROWS; ++r) {
                        send_slot(line, img + r * ROW + rank * SLOT, SLOT, xs_rows);
                    }
                }
            }
            line.close();
        }

#elif defined(COMPILE_FOR_TRISC)
        static void impl(const Args&) {}
#endif
    };  // class Op
};  // struct MtpFuseHub

}  // namespace pd_blocks
