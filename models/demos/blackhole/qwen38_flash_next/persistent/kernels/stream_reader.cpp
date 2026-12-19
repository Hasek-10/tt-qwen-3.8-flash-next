// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Persistent strip streamer, NCRISC (reader config, NOC_0).  Each step (released by CTRL's GO counter) it streams
// this core's strips out of ONE DRAM bank into the weight ring (pd_ring.h), CH tiles a chunk, DEPTH chunks in flight.
// A strip is contiguous: the whole region of the dealt layout, or one expert's share of the expert-major layout (the
// address then jumps from expert to expert, as routing would make it).  The act CB is loaded once.
//
// CT args: 0 w_cb, 1 act_cb, 2 CH (tiles per chunk), 3 K_MAX (act tiles), 4 go_sem_id, 5 NSLOT, 6 DEPTH,
//          7.. TensorAccessorArgs(act)
// RT args: 0 n_steps, 1 bank_id, 2 w_base (bank-local), 3 act_addr, 4 chunks a step, 5 n_strips,
//          6.. n_strips x (offset bytes from w_base, chunks)
#include "pd_ring.h"

constexpr uint32_t W_CB = get_compile_time_arg_val(0);
constexpr uint32_t ACT_CB = get_compile_time_arg_val(1);
constexpr uint32_t CH = get_compile_time_arg_val(2);
constexpr uint32_t K_MAX = get_compile_time_arg_val(3);
constexpr uint32_t GO_SEM = get_compile_time_arg_val(4);
constexpr uint32_t NSLOT = get_compile_time_arg_val(5);
constexpr uint32_t DEPTH = get_compile_time_arg_val(6);

void kernel_main() {
    const uint32_t n_steps = get_arg_val<uint32_t>(0);
    const uint32_t bank = get_arg_val<uint32_t>(1);
    const uint32_t w_base = get_arg_val<uint32_t>(2);
    const uint32_t act_addr = get_arg_val<uint32_t>(3);
    const uint32_t total = get_arg_val<uint32_t>(4);
    const uint32_t n_strips = get_arg_val<uint32_t>(5);
    const uint32_t go_addr = get_semaphore(GO_SEM);

    if (total > 0) {
        constexpr auto act_args = TensorAccessorArgs<7>();
        load_act_once(ACT_CB, K_MAX, act_addr, act_args);
    }
    Ring<NSLOT, DEPTH> ring{W_CB, get_write_ptr(W_CB), CH * get_tile_size(W_CB), CH, 1, 0, 0};
    const uint64_t bank_base = get_noc_addr_from_bank_id<true>(bank, w_base);
    for (uint32_t s = 0; s < n_steps; ++s) {
        pd_wait_ge(go_addr, s + 1);
        ring.strips(bank_base, 6, n_strips, total);
    }
    noc_async_read_set_trid(0);
}
