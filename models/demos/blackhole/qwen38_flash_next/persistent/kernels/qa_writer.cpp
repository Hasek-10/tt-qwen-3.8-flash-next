// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA stage 1, piece a: a core's partial sums (one-row fp32 tiles, 128 bytes) from the compute kernel to its own
// result area, where the host reads them; and the stamp after the last one.
//
// TO_HUB: the rows go to this core's slot in the hub's region instead, laid out for the hub's sums (qa_hub_compute.cpp):
// slab A is sum e V of heads 0..3, slab B heads 4 and 5 and then two rows of sum e a head; then one count on the hub's
// counter.  A core without rows writes zeros (the stamp area's upper half is kept zero for it).
//
// CT args: 0 OUT_CB
// RT args: 0 region base, 1 result offset, 2 stamp offset, 3 rows; TO_HUB: 4 hub noc x, 5 hub noc y, 6 this core's slot
//          address in the hub's region
#include "pd_common.h"

constexpr uint32_t OUT_CB = get_compile_time_arg_val(0);

void kernel_main() {
    const uint32_t base = get_arg_val<uint32_t>(0), res = base + get_arg_val<uint32_t>(1);
    volatile tt_l1_ptr uint32_t* stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + get_arg_val<uint32_t>(2));
    const uint32_t n = get_arg_val<uint32_t>(3);
#ifdef TO_HUB
    const uint32_t hx = get_arg_val<uint32_t>(4), hy = get_arg_val<uint32_t>(5), slot = get_arg_val<uint32_t>(6);
    (void)res;
    for (uint32_t i = 0; i < 60; ++i) {
        // rows 0..47: sum e V, head i / 8, row i % 8; rows 48..59: sum e, head (i - 48) / 2, twice
        const uint32_t h = i < 48 ? i / 8 : (i - 48) / 2;
        const uint32_t at = i >= 48 ? 4096 + (16 + (i - 48)) * 128 : h < 4 ? i * 128 : 4096 + (i - 32) * 128;
        if (n) {
            cb_wait_front(OUT_CB, 1);
            noc_async_write(get_read_ptr(OUT_CB), get_noc_addr(hx, hy, slot + at), 128);
            noc_async_writes_flushed();
            cb_pop_front(OUT_CB, 1);
        } else {
            noc_async_write(base + get_arg_val<uint32_t>(2) + 128, get_noc_addr(hx, hy, slot + at), 128);
        }
    }
    noc_async_writes_flushed();
    noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(0)), 1);
    noc_async_atomic_barrier();
#else
    const uint64_t self = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);
    for (uint32_t i = 0; i < n; ++i) {
        cb_wait_front(OUT_CB, 1);
        noc_async_write(get_read_ptr(OUT_CB), self | static_cast<uint64_t>(res + i * 128), 128);
        noc_async_writes_flushed();
        cb_pop_front(OUT_CB, 1);
    }
    noc_async_write_barrier();
#endif
    stamp[2] = static_cast<uint32_t>(pd_clock());
    stamp[3] = n;
}
