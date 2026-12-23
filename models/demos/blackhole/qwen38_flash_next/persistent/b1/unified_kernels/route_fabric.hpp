// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// RouteFabric: the route's fabric core at several rows (the MTP verify pass, NOTES 29b, stage R2).  A chip pair has four
// (link, direction) sender channels, and the one-row route hub and the attention hub own all four, so the R route hubs of a
// row launch cannot each open their own.  This core owns the route's two instead (BRISC the forward one, NCRISC the backward
// one, as the one-row hub has them).  A hub hands over each exchange: its payload into its row's slot here, then a descriptor
// (route_rows.hpp), then its row's count.  Each RISC sends every row's handoffs, a row's in order, to that row's hub on the
// other chips: the payload at the address it had on the sending hub, in MAX_PAYLOAD packets, each a line multicast with a fused
// increment of the counter the descriptor names.  Those are the packets the one-row hub sends, so a hub's arrival counts are
// the one-row hub's.  A RISC with no peers in its direction sends nothing and does not read the handoffs.
//
// A slot (and its descriptor) is written again two handoffs later, after the hub has had the next exchange's arrivals from
// every other chip; those chips sent them only after this chip's payload in this slot had reached them, in both directions.
// A descriptor of 0 bytes is a row's stop.  NCRISC raises RF_DONE when it is done; BRISC then clears the counts and RF_DONE,
// so the next launch starts from zero.
//
// Stage S2 (b1/REDUCE.md; the define ROUTE_REDUCE, a mask of route_reduce.hpp's bits, absent by default): with RR_X4 a
// descriptor's word 3, when not 0, is a slice: each other chip needs only its own slice of the payload (X4: chip c sums only
// its quarter of every chip's partial), so each gets that slice alone, at its offset, in one unicast packet whose increment is
// the whole payload's packet count (the hub's arrival counts stay the one-row hub's).  The busiest link then carries a third
// of the bytes.
//
// Compile-time arguments (both RISCs, named): rows, max_payload (the hubs' MAX_PAYLOAD).  Runtime arguments: 0 rank, 1 the
// region base, 2.. rows x (the row's hub NOC x, y), then the fabric connection's.  TRISC: none (it returns at once).
#pragma once

#include "block_common.hpp"
#include "route_rows.hpp"
#include "route_reduce.hpp"

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "../../../ttnn/fused/gr_fold/kernels/transport_phase.h"
#endif

namespace pd_blocks {

struct RouteFabric {
    template <uint32_t rows_, uint32_t max_payload_>
    struct CTArgs {
        static constexpr uint32_t rows = rows_, max_payload = max_payload_;
        static_assert(rows >= 2 && rows <= route_rows::RF_MAX_ROWS, "rows 2-5 (one row needs no fabric core)");
        static_assert(max_payload != 0 && max_payload % 64 == 0, "the fabric's payload, a multiple of 64 bytes");
    };

    template <typename CT, bool IsActiveCore>
    class Op {
    public:
        FORCE_INLINE void operator()(Args args) {
            if constexpr (IsActiveCore) {
                run(args);
            }
        }

    private:
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
        static FORCE_INLINE void run(Args args) {
            using namespace route_rows;
            constexpr uint32_t RING = 4, R = CT::rows, MAX_PAYLOAD = CT::max_payload;
            const uint32_t rank = args[0], base = args[1];
            size_t arg_idx = args.base + 2 + 2 * R;
            LineSender line;
            line.open<RING>(rank, arg_idx);
            if (line.has_peers) {
                uint32_t seen[R] = {};
                bool stopped[R] = {};
                for (uint32_t live = R; live != 0;) {
                    for (uint32_t r = 0; r < R; ++r) {
                        if (stopped[r] || static_cast<int32_t>(pd_load(base + RF_COUNT + 4 * r) - (seen[r] + 1)) < 0) {
                            continue;
                        }
                        const uint32_t j = 2 * r + (seen[r] & 1);
                        const uint32_t d = base + RF_DESC + 16 * j;
                        const uint32_t to = pd_load(d), bytes = pd_load(d + 4), sem = pd_load(d + 8);
                        ++seen[r];
                        if (bytes == 0) {
                            stopped[r] = true;
                            --live;
                            continue;
                        }
                        const uint32_t hx = args[2 + 2 * r], hy = args[3 + 2 * r];
                        const uint32_t from = base + RF_SLOTS + j * RF_SLOT_BYTES;
                        if constexpr (RR_ON(RR_X4)) {
                            const uint32_t slice = pd_load(d + 12);
                            if (slice != 0) {  // each other chip in this direction gets its own slice, with the payload's count
                                const uint32_t packets = (bytes + MAX_PAYLOAD - 1) / MAX_PAYLOAD;
                                for (uint32_t hops = 1; hops <= line.range; ++hops) {
#if defined(COMPILE_FOR_BRISC)
                                    const uint32_t off = (rank + hops) * slice;  // forward: the ranks above
#else
                                    const uint32_t off = (rank - hops) * slice;  // backward: the ranks below
#endif
                                    noc_async_writes_flushed();
                                    fabric_unicast_noc_fused_unicast_with_atomic_inc(
                                        &line.connection, line.header, from + off, slice,
                                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                                            safe_get_noc_addr(hx, hy, to + off, 0), safe_get_noc_addr(hx, hy, sem, 0), packets, true},
                                        hops);
                                }
                                continue;
                            }
                        }
                        for (uint32_t off = 0; off < bytes; off += MAX_PAYLOAD) {
                            const uint32_t n = (bytes - off) < MAX_PAYLOAD ? (bytes - off) : MAX_PAYLOAD;
                            noc_async_writes_flushed();
                            fabric_multicast_noc_fused_unicast_with_atomic_inc(
                                &line.connection, line.header, from + off, n,
                                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                                    safe_get_noc_addr(hx, hy, to + off, 0), safe_get_noc_addr(hx, hy, sem, 0), 1, true},
                                1, line.range);
                        }
                    }
                }
            }
            line.close();
            noc_async_full_barrier();
#if defined(COMPILE_FOR_NCRISC)
            pd_store(base + RF_DONE, 1);
#else
            // NCRISC is done, and so is this RISC: every row's stop has come, which was each row's last count
            pd_wait_ge(base + RF_DONE, 1);
            for (uint32_t r = 0; r < R; ++r) {
                pd_store(base + RF_COUNT + 4 * r, 0);
            }
            pd_store(base + RF_DONE, 0);
#endif
        }
#else
        static FORCE_INLINE void run(Args) {}
#endif
    };
};

}  // namespace pd_blocks
