// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA measurement B, a scan core (see sel_common.h).
// RT args: 0 slot, 1 hub noc x, 2 hub noc y, 3 this core's index, 4 scores here, 5 its first block number, 6 scan cores
#include "sel_common.h"

void kernel_main() {
    const uint32_t base = get_arg_val<uint32_t>(0);
    const uint32_t hx = get_arg_val<uint32_t>(1), hy = get_arg_val<uint32_t>(2);
    const uint32_t j = get_arg_val<uint32_t>(3), n = get_arg_val<uint32_t>(4), id0 = get_arg_val<uint32_t>(5);
    const uint32_t cores = get_arg_val<uint32_t>(6);
    const uint64_t done = get_noc_addr(hx, hy, get_semaphore(0));
    volatile tt_l1_ptr uint32_t* stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + SEL_STAMP);
    volatile tt_l1_ptr uint16_t* hist = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + SEL_HIST);
    invalidate_l1_cache();
    const tt_l1_ptr uint16_t* keys = reinterpret_cast<const tt_l1_ptr uint16_t*>(base + SEL_KEYS);
    for (uint32_t r = 0; r < SEL_ROUNDS; ++r) {
        pd_wait_ge(base + SEL_GO, r + 1);
        const uint32_t prefix = pd_load(base + SEL_PARAM);
        const uint32_t shift = 12 - 4 * r;
        uint32_t h[16] = {0};
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t k = sel_key(keys[i]);
            if ((k >> (shift + 4)) == prefix) {
                ++h[(k >> shift) & 15];
            }
        }
        for (uint32_t b = 0; b < 16; ++b) {
            hist[b] = static_cast<uint16_t>(h[b]);
        }
        noc_async_write(base + SEL_HIST, get_noc_addr(hx, hy, base + SEL_HUB_HIST + (r * cores + j) * 64), 32);
        noc_async_writes_flushed();
        noc_semaphore_inc(done, 1);  // same NoC, virtual channel and destination: it lands after the counts
    }
    pd_wait_ge(base + SEL_GO, SEL_ROUNDS + 1);
    const uint32_t tau = pd_load(base + SEL_PARAM);
    uint32_t quota = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + SEL_PARAM + 16 + 2 * j);
    volatile tt_l1_ptr uint16_t* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + SEL_RES + 64);
    uint32_t c = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t k = sel_key(keys[i]);
        if (k > tau) {
            out[c++] = static_cast<uint16_t>(id0 + i);
        } else if (k == tau && quota) {
            out[c++] = static_cast<uint16_t>(id0 + i);
            --quota;
        }
    }
    pd_store(base + SEL_RES, c);
    stamp[0] = static_cast<uint32_t>(pd_clock());
    noc_semaphore_inc(done, 1);
    noc_async_atomic_barrier();
}
