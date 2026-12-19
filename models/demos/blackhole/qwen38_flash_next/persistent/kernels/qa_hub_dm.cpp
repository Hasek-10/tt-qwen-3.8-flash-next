// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA stage 1, the hub's data movement for the attention product: wait until every attention core has written its
// partial sums into its slot (one count a core), let the compute kernel sum, divide and gate, and put the gated values
// (two bf16 slabs) where the host reads them.  Stamps: 0 the start, 1 every core's rows in, 2 the gated values out.
//
// CT args: 0 TOK, 1 OUT_CB
// RT args: 0 region base, 1 cores, 2 the result's offset, 3 the stamp offset
#include "pd_common.h"

constexpr uint32_t TOK = get_compile_time_arg_val(0), OUT_CB = get_compile_time_arg_val(1);

void kernel_main() {
    const uint32_t base = get_arg_val<uint32_t>(0), cores = get_arg_val<uint32_t>(1);
    volatile tt_l1_ptr uint32_t* stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + get_arg_val<uint32_t>(3));
    stamp[0] = static_cast<uint32_t>(pd_clock());
    pd_wait_ge(get_semaphore(0), cores);
    stamp[1] = static_cast<uint32_t>(pd_clock());
    cb_reserve_back(TOK, 1);
    cb_push_back(TOK, 1);
    cb_wait_front(OUT_CB, 2);
    const uint64_t self = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);
    noc_async_write(get_read_ptr(OUT_CB), self | static_cast<uint64_t>(base + get_arg_val<uint32_t>(2)), 4096);
    noc_async_write_barrier();
    cb_pop_front(OUT_CB, 2);
    stamp[2] = static_cast<uint32_t>(pd_clock());
}
