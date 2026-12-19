// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Persistent strip streamer, BRISC (writer config, NOC_1).  Drains each step's unit outputs; the LAST step's go to
// the result tensor (page unit_base + u) for the correctness check, the others are dropped (no DRAM writes inside
// the timed steps).  After a step's last unit it raises CTRL's DONE counter by one.  DRAIN_W (the DRAM-only arm, no
// compute kernel): it consumes the weight CB itself, DRAIN tiles a unit, so DONE means the bytes have landed in L1.
//
// CT args: 0 out_cb (the weight CB under DRAIN_W), 1 done_sem_id, 2 DRAIN (tiles a unit), 3.. TensorAccessorArgs(result)
// RT args: 0 n_steps, 1 n_units (output tiles a step; weight units under DRAIN_W), 2 ctrl_noc_x, 3 ctrl_noc_y, 4 result_addr, 5 unit_base
#include "pd_common.h"

constexpr uint32_t OUT_CB = get_compile_time_arg_val(0);
constexpr uint32_t DONE_SEM = get_compile_time_arg_val(1);
constexpr uint32_t DRAIN = get_compile_time_arg_val(2);

void kernel_main() {
    const uint32_t n_steps = get_arg_val<uint32_t>(0);
    const uint32_t n_units = get_arg_val<uint32_t>(1);
    const uint32_t ctrl_x = get_arg_val<uint32_t>(2);
    const uint32_t ctrl_y = get_arg_val<uint32_t>(3);
    const uint32_t result_addr = get_arg_val<uint32_t>(4);
    const uint32_t unit_base = get_arg_val<uint32_t>(5);
    constexpr auto res_args = TensorAccessorArgs<3>();
    const uint32_t tile = get_tile_size(OUT_CB);
    const auto result = TensorAccessor(res_args, result_addr, tile);
    const uint64_t done_noc = get_noc_addr(ctrl_x, ctrl_y, get_semaphore(DONE_SEM));
    for (uint32_t s = 0; s < n_steps; ++s) {
        const bool keep = s + 1 == n_steps;
        for (uint32_t u = 0; u < n_units; ++u) {
#ifdef DRAIN_W
            cb_wait_front(OUT_CB, DRAIN);
            cb_pop_front(OUT_CB, DRAIN);
#else
            cb_wait_front(OUT_CB, 1);
            if (keep) {
                noc_async_write_page(unit_base + u, result, get_read_ptr(OUT_CB));
                noc_async_write_barrier();
            }
            cb_pop_front(OUT_CB, 1);
#endif
        }
        noc_semaphore_inc(done_noc, 1);
    }
    noc_async_atomic_barrier();
}
