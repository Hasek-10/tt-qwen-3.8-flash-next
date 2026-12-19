// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA measurement B, the hub (see sel_common.h).  Stamps: 0 the start, 1..4 after each round's bin is chosen, 5 after
// every scan core has emitted; then 6 the key of the K-th block, 7 the ties left unplaced (0 when all is well).
// RT args: 0 slot, 1 scan cores, 2 K, 3 n_rects, 4.. n_rects x (x0, y0, x1, y1, dests, loopback)
#include "sel_common.h"

static uint32_t n_rects;
constexpr uint32_t RECT0 = 4;

FORCE_INLINE void mc(uint32_t src, uint32_t dst, uint32_t bytes) {
    for (uint32_t r = 0; r < n_rects; ++r) {
        const uint32_t a = RECT0 + 6 * r;
        const uint64_t to = get_noc_multicast_addr(
            get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), get_arg_val<uint32_t>(a + 2), get_arg_val<uint32_t>(a + 3), dst);
        if (get_arg_val<uint32_t>(a + 5)) {
            noc_async_write_multicast_loopback_src(src, to, bytes, get_arg_val<uint32_t>(a + 4));
        } else {
            noc_async_write_multicast(src, to, bytes, get_arg_val<uint32_t>(a + 4));
        }
    }
}

FORCE_INLINE void mc_go(uint32_t scratch, uint32_t go_addr, uint32_t value) {
    noc_async_writes_flushed();  // the data leaves before the counter, on the same VC
    pd_store(scratch, value);
    for (uint32_t r = 0; r < n_rects; ++r) {
        const uint32_t a = RECT0 + 6 * r;
        const uint64_t to = get_noc_multicast_addr(
            get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), get_arg_val<uint32_t>(a + 2), get_arg_val<uint32_t>(a + 3), go_addr);
        if (get_arg_val<uint32_t>(a + 5)) {
            noc_semaphore_set_multicast_loopback_src(scratch, to, get_arg_val<uint32_t>(a + 4));
        } else {
            noc_semaphore_set_multicast(scratch, to, get_arg_val<uint32_t>(a + 4));
        }
    }
    noc_async_writes_flushed();
}

void kernel_main() {
    const uint32_t base = get_arg_val<uint32_t>(0), cores = get_arg_val<uint32_t>(1);
    uint32_t need = get_arg_val<uint32_t>(2);
    n_rects = get_arg_val<uint32_t>(3);
    const uint32_t sem = get_semaphore(0);
    volatile tt_l1_ptr uint32_t* stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + SEL_STAMP);
    uint32_t prefix = 0, bstar = 0;
    stamp[0] = static_cast<uint32_t>(pd_clock());
    for (uint32_t r = 0; r < SEL_ROUNDS; ++r) {
        pd_store(base + SEL_PARAM, prefix);
        mc(base + SEL_PARAM, base + SEL_PARAM, 16);
        mc_go(base + SEL_SCRATCH, base + SEL_GO, r + 1);
        pd_wait_ge(sem, cores * (r + 1));
        invalidate_l1_cache();
        const tt_l1_ptr uint32_t* h = reinterpret_cast<const tt_l1_ptr uint32_t*>(base + SEL_HUB_HIST + r * cores * 64);
        uint32_t tot[16] = {0};  // a core sends two 16-bit counts a word
        for (uint32_t j = 0; j < cores; ++j) {
            for (uint32_t w = 0; w < 8; ++w) {
                const uint32_t v = h[16 * j + w];
                tot[2 * w] += v & 0xFFFFu;
                tot[2 * w + 1] += v >> 16;
            }
        }
        uint32_t above = 0;
        bstar = 0;
        for (int32_t b = 15; b >= 0; --b) {
            const uint32_t c = tot[b];
            if (above + c >= need) {
                bstar = static_cast<uint32_t>(b);
                break;
            }
            above += c;
        }
        need -= above;
        prefix = (prefix << 4) | bstar;
        stamp[1 + r] = static_cast<uint32_t>(pd_clock());
    }
    // the blocks equal to the key: the first `need` of them in core order
    const tt_l1_ptr uint16_t* last = reinterpret_cast<const tt_l1_ptr uint16_t*>(base + SEL_HUB_HIST + (SEL_ROUNDS - 1) * cores * 64);
    volatile tt_l1_ptr uint16_t* quota = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + SEL_PARAM + 16);
    for (uint32_t j = 0; j < cores; ++j) {
        const uint32_t equal = last[32 * j + bstar];
        const uint32_t take = equal < need ? equal : need;
        need -= take;
        quota[j] = static_cast<uint16_t>(take);
    }
    pd_store(base + SEL_PARAM, prefix);
    mc(base + SEL_PARAM, base + SEL_PARAM, 128);
    mc_go(base + SEL_SCRATCH, base + SEL_GO, SEL_ROUNDS + 1);
    pd_wait_ge(sem, cores * (SEL_ROUNDS + 1));
    stamp[SEL_ROUNDS + 1] = static_cast<uint32_t>(pd_clock());
    stamp[SEL_ROUNDS + 2] = prefix;
    stamp[SEL_ROUNDS + 3] = need;
    mc_go(base + SEL_SCRATCH, base + SEL_GO, 0);  // the next launch starts from zero
    noc_async_write_barrier();
}
