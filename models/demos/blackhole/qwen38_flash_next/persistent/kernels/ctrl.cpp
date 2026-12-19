// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Persistent CTRL + collective core, one per chip.  BRISC (NOC_1): the host mailbox, the GO multicasts, the DONE
// waits, the forward half of every cross-chip exchange, the device-clock timing ring.  NCRISC (NOC_0): the backward
// half of every exchange.  A fabric link's worker sender channel is one per direction, so each RISC owns one
// direction (gr_fold's LineSender, ttnn/fused/gr_fold/kernels/transport_phase.h).
//
// A step is PHASES phases.  Phase j: GO = PHASES * s + j + 1 multicast to the cores, wait DONE >= n_done x (that
// value) (every streamer raises DONE once per phase), then -- when PING_j > 0 -- the line all-gather of PING_j bytes:
// every chip line-multicasts its payload into slot [x & 1][rank] of every peer (x = the exchange's running index) in
// packets of at most MAX_PAYLOAD, each a fused write + atomic increment of the peer's parity counter (global
// semaphores: one address on every chip); the exchange is done when that counter reaches its running total.
// Monotonic and parity-split: no barrier round and no resets inside the loop (a chip can be at most one exchange
// ahead of a peer); BRISC zeroes the two counters at the end.  The payload's first word names the exchange (x + 1).
//
// Mailbox (L1 words at ctl; the host writes with ttnn.cluster.write_to_core_immediate, polls with read_from_core):
//   0 release (steps released, monotonic)   1 ack (steps done)   2 abort (host)   3 nc_stop (BRISC -> NCRISC)
//   4 GO value scratch   5 the exchange index scratch
// Timing ring at ctl + 64, 8 words a step (wall-clock low words): GO of phase 0, then per phase its DONE and its
// exchange end.
//
// CT args: 0 GO_SEM, 1 DONE_SEM, 2 RING, 3 PING_0, 4 NC_SEM, 5 MAX_PAYLOAD, 6 PHASES (1..3), 7 PING_1, 8 PING_2,
//          9 SLOT (bytes a slot: the largest PING, 16-aligned)
// RT args: 0 n_steps, 1 rank, 2 ctl, 3 n_done, 4 slots, 5 sem parity 0, 6 sem parity 1, 7 n_rects,
//          8.. n_rects x (x0, y0, x1, y1) in this RISC's NoC order, then n_rects x dests, then n_rects x loopback,
//          then the fabric connection args
#include "pd_common.h"
#include "../../ttnn/fused/gr_fold/kernels/transport_phase.h"

constexpr uint32_t GO_SEM = get_compile_time_arg_val(0);
constexpr uint32_t DONE_SEM = get_compile_time_arg_val(1);
constexpr uint32_t RING = get_compile_time_arg_val(2);
constexpr uint32_t NC_SEM = get_compile_time_arg_val(4);
constexpr uint32_t MAX_PAYLOAD = get_compile_time_arg_val(5);
constexpr uint32_t PHASES = get_compile_time_arg_val(6);
constexpr uint32_t PINGS[3] = {get_compile_time_arg_val(3), get_compile_time_arg_val(7), get_compile_time_arg_val(8)};
constexpr uint32_t SLOT = get_compile_time_arg_val(9);
constexpr bool ANY_PING = PINGS[0] + PINGS[1] + PINGS[2] > 0;

FORCE_INLINE uint32_t packets(uint32_t bytes) { return (bytes + MAX_PAYLOAD - 1) / MAX_PAYLOAD; }

FORCE_INLINE void send(LineSender& line, uint32_t x, uint32_t bytes, uint32_t rank, uint32_t slots, uint32_t sem0, uint32_t sem1) {
    if (!line.has_peers) {
        return;
    }
    const uint32_t mine = slots + ((x & 1) * RING + rank) * SLOT;
    const uint64_t sem_noc = safe_get_noc_addr(my_x[0], my_y[0], (x & 1) ? sem1 : sem0, 0);
    for (uint32_t off = 0; off < bytes; off += MAX_PAYLOAD) {
        const uint32_t n = (bytes - off) < MAX_PAYLOAD ? (bytes - off) : MAX_PAYLOAD;
        noc_async_writes_flushed();
        fabric_multicast_noc_fused_unicast_with_atomic_inc(
            &line.connection,
            line.header,
            mine + off,
            n,
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{safe_get_noc_addr(my_x[0], my_y[0], mine + off, 0), sem_noc, 1, true},
            1,
            line.range);
    }
}

void kernel_main() {
    const uint32_t n_steps = get_arg_val<uint32_t>(0);
    const uint32_t rank = get_arg_val<uint32_t>(1);
    const uint32_t ctl = get_arg_val<uint32_t>(2);
    const uint32_t slots = get_arg_val<uint32_t>(4);
    const uint32_t sem0 = get_arg_val<uint32_t>(5);
    const uint32_t sem1 = get_arg_val<uint32_t>(6);
    const uint32_t n_rects = get_arg_val<uint32_t>(7);
    const uint32_t nc_flag = get_semaphore(NC_SEM);
    size_t arg_idx = 8 + 6 * n_rects;
    LineSender line;
    if constexpr (ANY_PING) {
        line.open<RING>(rank, arg_idx);
    }
#if defined(COMPILE_FOR_BRISC)
    const uint32_t n_done = get_arg_val<uint32_t>(3);
    const uint32_t go_addr = get_semaphore(GO_SEM);
    const uint32_t done_addr = get_semaphore(DONE_SEM);
    volatile tt_l1_ptr uint32_t* ring_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctl + 64);
    auto go = [&](uint32_t value) {
        pd_store(ctl + 16, value);
        for (uint32_t r = 0; r < n_rects; ++r) {
            const uint32_t a = 8 + 4 * r;
            const uint64_t mc = get_noc_multicast_addr(
                get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), get_arg_val<uint32_t>(a + 2), get_arg_val<uint32_t>(a + 3), go_addr);
            const uint32_t dests = get_arg_val<uint32_t>(8 + 4 * n_rects + r);
            if (get_arg_val<uint32_t>(8 + 5 * n_rects + r)) {
                noc_semaphore_set_multicast_loopback_src(ctl + 16, mc, dests);
            } else {
                noc_semaphore_set_multicast(ctl + 16, mc, dests);
            }
        }
        noc_async_writes_flushed();
    };
    uint32_t x = 0, total[2] = {0, 0};
    uint32_t s = 0;
    for (; s < n_steps; ++s) {
        while (static_cast<int32_t>(pd_load(ctl) - (s + 1)) < 0) {
            if (pd_load(ctl + 8) != 0) {
                break;
            }
        }
        if (static_cast<int32_t>(pd_load(ctl) - (s + 1)) < 0) {
            break;  // aborted
        }
        volatile tt_l1_ptr uint32_t* w = ring_words + 8 * s;
        w[0] = static_cast<uint32_t>(pd_clock());
        for (uint32_t j = 0; j < PHASES; ++j) {
            const uint32_t v = PHASES * s + j + 1;
            go(v);
            pd_wait_ge(done_addr, n_done * v);
            w[1 + 2 * j] = static_cast<uint32_t>(pd_clock());
            if (PINGS[j] > 0) {
                pd_store(slots + ((x & 1) * RING + rank) * SLOT, x + 1);
                pd_store(nc_flag, x + 1);  // release NCRISC's backward half of exchange x
                send(line, x, PINGS[j], rank, slots, sem0, sem1);
                total[x & 1] += (RING - 1) * packets(PINGS[j]);
                pd_wait_ge((x & 1) ? sem1 : sem0, total[x & 1]);
                ++x;
            }
            w[2 + 2 * j] = static_cast<uint32_t>(pd_clock());
        }
        pd_store(ctl + 4, s + 1);
    }
    if (s < n_steps) {  // aborted: release every core to the end of its loop, stop NCRISC
        pd_store(ctl + 12, 1);
        go(PHASES * n_steps);
        pd_wait_ge(done_addr, n_done * PHASES * n_steps);
    }
    if constexpr (ANY_PING) {
        pd_store(sem0, 0);
        pd_store(sem1, 0);
    }
#else
    if constexpr (ANY_PING) {
        uint32_t x = 0;
        bool stop = false;
        for (uint32_t s = 0; s < n_steps && !stop; ++s) {
            for (uint32_t j = 0; j < PHASES && !stop; ++j) {
                if (PINGS[j] == 0) {
                    continue;
                }
                while (static_cast<int32_t>(pd_load(nc_flag) - (x + 1)) < 0) {
                    if (pd_load(ctl + 12) != 0) {
                        stop = true;
                        break;
                    }
                }
                if (!stop) {
                    send(line, x, PINGS[j], rank, slots, sem0, sem1);
                    ++x;
                }
            }
        }
    }
#endif
    if constexpr (ANY_PING) {
        line.close();
    }
    noc_async_full_barrier();
}
