// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Several rows a step: a core that owns one fabric channel's connections (one core a channel; row r belongs to core
// r % FABS).  The streamers write every row's
// partials into this core's send buffers, the hubs add their share, and this core sends each row's payload straight to
// that row's hub on every other chip (line multicast, fused write + increment of the hub's arrival counter) and copies
// it to the row's hub on this chip.  The last exchange is a reduce-scatter: a chip needs only its own 640 of every other
// chip's partial output, so each chip gets that slice alone, as one unicast packet (a quarter of the bytes at the source
// and a third of the load on the busiest link).  BRISC (NOC_1): the waits, the forward half, the local copies.  NCRISC (NOC_0): the
// backward half.  A send buffer is used once a step, and a row's hub cannot finish a step before every chip has had
// that step's payloads, so a buffer is never rewritten while it is still being sent.
//
// RT args: 0 n_steps, 1 rank, 2 region base (the same address on this core and on the hubs), 3 raisers of GRD, 4 of RTR,
//          5 of Y, 6 this core's rows, 7.. MAX_MINE x (row, hub noc x, y), then the fabric connection args
#include "pd_common.h"
#include "../../ttnn/fused/gr_fold/kernels/transport_phase.h"

constexpr uint32_t RING = 4, NX = PAIRS + 2, MAX_MINE = 5;
struct Exchange {
    uint32_t from, to, stride, bytes, sem;  // send buffers here, slots on the hub
    uint32_t slice;                         // 0: every chip gets the whole payload; else the bytes of one chip's slice
};
#ifdef X12_PROBE  // a timing probe, NOT a result: only the payload's bytes from X12_PROBE on are exchanged (one packet a row)
constexpr uint32_t X12_SKIP = X12_PROBE;
#else
constexpr uint32_t X12_SKIP = 0;
#endif
constexpr Exchange X[4] = {
    {FX12_OFF + X12_SKIP, X12_OFF + X12_SKIP, X12_STRIDE, X12_BYTES - X12_SKIP, 0, 0},
#if PAIRS == 2
    {FX12_OFF + ROWS * X12_STRIDE + X12_SKIP, X12_OFF + 8 * X12_STRIDE + X12_SKIP, X12_STRIDE, X12_BYTES - X12_SKIP, 0, 0},
#endif
    {FX3_OFF, X3_OFF, X3_STRIDE, X3_BYTES, 1, 0},
    {FX4_OFF, X4_OFF, X4_STRIDE, X4_BYTES, 2, X4_BYTES / RING}};
static_assert(X4_BYTES / RING <= MAX_PAYLOAD, "a slice is one packet");

void kernel_main() {
    const uint32_t n_steps = get_arg_val<uint32_t>(0);
    const uint32_t rank = get_arg_val<uint32_t>(1);
    const uint32_t base = get_arg_val<uint32_t>(2);
    const uint32_t mine = get_arg_val<uint32_t>(6);
    size_t arg_idx = 7 + 3 * MAX_MINE;
    LineSender line;
    line.open<RING>(rank, arg_idx);
    uint32_t seen[3] = {0, 0, 0};
    uint32_t x = 0;
    for (uint32_t s = 0; s < n_steps; ++s) {
        for (uint32_t kind = 0; kind < NX; ++kind, ++x) {
            const Exchange& e = X[kind];
#if defined(COMPILE_FOR_BRISC)
            seen[e.sem] += get_arg_val<uint32_t>(3 + e.sem);
            pd_wait_ge(get_semaphore(e.sem), seen[e.sem]);
            volatile tt_l1_ptr uint32_t* stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + FSTAMP_OFF + 8 * x);
            stamp[0] = static_cast<uint32_t>(pd_clock());  // every share of this exchange is in the send buffers
            pd_store(base + 8, x + 1);  // NCRISC's backward half
#else
            pd_wait_ge(base + 8, x + 1);
#endif
            const uint32_t to = base + e.to + (s & 1) * 4 * e.stride + rank * e.stride;
            const uint32_t counter = base + ARRIVE_OFF + 64 * (x & 1);
            for (uint32_t i = 0; i < mine; ++i) {
                const uint32_t r = get_arg_val<uint32_t>(7 + 3 * i);
                const uint32_t hx = get_arg_val<uint32_t>(8 + 3 * i), hy = get_arg_val<uint32_t>(9 + 3 * i);
                const uint32_t from = base + e.from + r * e.stride;
                if (e.slice) {
                    for (uint32_t hops = 1; hops <= line.range; ++hops) {
#if defined(COMPILE_FOR_BRISC)
                        const uint32_t off = (rank + hops) * e.slice;  // forward: the ranks above
#else
                        const uint32_t off = (rank - hops) * e.slice;  // backward: the ranks below
#endif
                        noc_async_writes_flushed();
                        fabric_unicast_noc_fused_unicast_with_atomic_inc(
                            &line.connection, line.header, from + off, e.slice,
                            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                                safe_get_noc_addr(hx, hy, to + off, 0), safe_get_noc_addr(hx, hy, counter, 0), 1, true},
                            hops);
                    }
                } else if (line.has_peers) {
                    for (uint32_t off = 0; off < e.bytes; off += MAX_PAYLOAD) {
                        const uint32_t n = (e.bytes - off) < MAX_PAYLOAD ? (e.bytes - off) : MAX_PAYLOAD;
                        noc_async_writes_flushed();
                        fabric_multicast_noc_fused_unicast_with_atomic_inc(
                            &line.connection, line.header, from + off, n,
                            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                                safe_get_noc_addr(hx, hy, to + off, 0), safe_get_noc_addr(hx, hy, counter, 0), 1, true},
                            1, line.range);
                    }
                }
#if defined(COMPILE_FOR_BRISC)
                if (e.slice) {
                    noc_async_write(from + rank * e.slice, get_noc_addr(hx, hy, to + rank * e.slice), e.slice);
                } else {
                    noc_async_write(from, get_noc_addr(hx, hy, to), e.bytes);
                }
                noc_async_writes_flushed();
                noc_semaphore_inc(get_noc_addr(hx, hy, counter), 1);
#endif
            }
#if defined(COMPILE_FOR_BRISC)
            stamp[1] = static_cast<uint32_t>(pd_clock());  // the forward half and the local copies are issued
#endif
        }
    }
    line.close();
    noc_async_full_barrier();
}
