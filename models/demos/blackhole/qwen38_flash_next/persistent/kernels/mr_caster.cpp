// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Several rows a step: the one core a chip that multicasts for every row.  The activation region has one part a phase
// with the rows side by side, at the same addresses on this core as on the streamers.  Each hub writes its row's share
// of a phase's input into this core's copy and raises a counter here; when every row's share is in, this core
// multicasts the part once, then the rows' GO words.  So a phase costs two multicasts a rectangle, however many rows.
//
// Events of a step, in order (GO value PH s + e + 1): u and the low rank of each gated-residual pair, block_in (own
// slice), h (the full block_in), the union (hub 0 alone raises it), h' slab 0, h' slab 1.  A hub may hand in slab 1
// before another has handed in slab 0, so consecutive events use different counters (semaphores 0 and 1).
//
// RT args: 0 n_steps, 1 act base, 2 region base (stamps: all in, cast issued, two words an event), 3 n_rects,
//          4.. n_rects x (x0, y0, x1, y1, dests, loopback)
#include "pd_common.h"

constexpr uint32_t PH = 2 * PAIRS + 5;
struct Event {
    uint32_t off, bytes, raisers;
};
constexpr Event E[PH] = {
    {ACT_U, ROWS * U_ROW, ROWS},
    {ACT_LR, ROWS * LR_ROW, ROWS},
#if PAIRS == 2
    {ACT_U, ROWS * U_ROW, ROWS},
    {ACT_LR, ROWS * LR_ROW, ROWS},
#endif
    {ACT_BLK, ROWS * BLK_ROW, ROWS},
    {ACT_H, ROWS * H_ROW, ROWS},
    {MR_UNION, 256, 1},
    {ACT_HP0, ROWS * HP_ROW, ROWS},
    {ACT_HP1, ROWS * HP_ROW, ROWS}};

#if defined(COMPILE_FOR_BRISC)
static uint32_t n_rects;
constexpr uint32_t RECT0 = 4;

FORCE_INLINE void mc(uint32_t addr, uint32_t bytes) {
    for (uint32_t r = 0; r < n_rects; ++r) {
        const uint32_t a = RECT0 + 6 * r;
        const uint64_t to = get_noc_multicast_addr(
            get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), get_arg_val<uint32_t>(a + 2), get_arg_val<uint32_t>(a + 3), addr);
        if (get_arg_val<uint32_t>(a + 5)) {
            noc_async_write_multicast_loopback_src(addr, to, bytes, get_arg_val<uint32_t>(a + 4));
        } else {
            noc_async_write_multicast(addr, to, bytes, get_arg_val<uint32_t>(a + 4));
        }
    }
}
#endif

void kernel_main() {
#if defined(COMPILE_FOR_BRISC)
    const uint32_t n_steps = get_arg_val<uint32_t>(0);
    const uint32_t act = get_arg_val<uint32_t>(1);
    const uint32_t base = get_arg_val<uint32_t>(2);
    n_rects = get_arg_val<uint32_t>(3);
    uint32_t seen[2] = {0, 0};
    uint32_t x = 0;
    for (uint32_t s = 0; s < n_steps; ++s) {
        for (uint32_t e = 0; e < PH; ++e, ++x) {
            seen[x & 1] += E[e].raisers;
            pd_wait_ge(get_semaphore(x & 1), seen[x & 1]);
            volatile tt_l1_ptr uint32_t* stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + STAMP_OFF + 8 * x);
            stamp[0] = static_cast<uint32_t>(pd_clock());  // every row's share is here
            mc(act + E[e].off, E[e].bytes);
            noc_async_writes_flushed();  // the data leaves before the counters, on the same VC
            for (uint32_t r = 0; r < ROWS; ++r) {
                pd_store(act + MR_GO + 16 * r, PH * s + e + 1);
            }
            mc(act + MR_GO, 16 * ROWS);
            noc_async_writes_flushed();
            stamp[1] = static_cast<uint32_t>(pd_clock());  // data and GO have left
        }
    }
    noc_async_full_barrier();
#endif
}
