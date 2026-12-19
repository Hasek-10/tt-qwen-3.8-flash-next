// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Layer skeleton, BRISC: drains each phase's output tiles (the last step's go to the result tensor, pages base + i in
// A, B, C order) and raises CTRL's DONE once per phase.
//
// CT args: 0 OUT_CB, 1 DONE_SEM, 2.. TensorAccessorArgs(result)
// RT args: 0 n_steps, 1 outputs A, 2 outputs B, 3 outputs C, 4 ctrl_noc_x, 5 ctrl_noc_y, 6 result_addr, 7 base
#include "pd_common.h"

constexpr uint32_t OUT_CB = get_compile_time_arg_val(0);
constexpr uint32_t DONE_SEM = get_compile_time_arg_val(1);

void kernel_main() {
    const uint32_t n_steps = get_arg_val<uint32_t>(0);
    const uint32_t outs[3] = {get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3)};
    const uint64_t done_noc = get_noc_addr(get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5), get_semaphore(DONE_SEM));
    const uint32_t base = get_arg_val<uint32_t>(7);
    constexpr auto res_args = TensorAccessorArgs<2>();
    const auto result = TensorAccessor(res_args, get_arg_val<uint32_t>(6), get_tile_size(OUT_CB));
    for (uint32_t s = 0; s < n_steps; ++s) {
        uint32_t page = base;
        for (uint32_t p = 0; p < 3; ++p) {
            for (uint32_t i = 0; i < outs[p]; ++i, ++page) {
                cb_wait_front(OUT_CB, 1);
                if (s + 1 == n_steps) {
                    noc_async_write_page(page, result, get_read_ptr(OUT_CB));
                    noc_async_write_barrier();
                }
                cb_pop_front(OUT_CB, 1);
            }
            noc_semaphore_inc(done_noc, 1);
        }
    }
    noc_async_atomic_barrier();
}
