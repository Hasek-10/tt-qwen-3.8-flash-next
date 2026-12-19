// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Functional layer, a streamer's BRISC: each 128-byte output tile goes straight to its place in the hub's L1 region.
// After the last tile of a phase, that phase's DONE counter on the hub is raised by one.
//
// CT args: 0 OUT_CB, 1 DONE_SEM0
// RT args: 0 n_steps, 1 hub noc x, 2 hub noc y, 3 region base, 4 outputs a step, 5.. per output (offset,
//          parity stride | (done index + 1 on a phase's last output))
//
// TENSOR_OUT: an output whose word has bit 31 set goes to a BF16 tile tensor instead (today's fused projection row): the
// offset is the tile's page, and the 32 FP32 values become row 0 of that tile, 32 bytes at 0 and 32 at 512, cut to BF16 in
// place.  CT args then continue with the tensor's accessor args; its address follows the outputs in the RT args.
#include "pd_common.h"

constexpr uint32_t OUT_CB = get_compile_time_arg_val(0);
constexpr uint32_t DONE_SEM0 = get_compile_time_arg_val(1);

void kernel_main() {
    const uint32_t n_steps = get_arg_val<uint32_t>(0);
    const uint32_t hx = get_arg_val<uint32_t>(1), hy = get_arg_val<uint32_t>(2);
    const uint32_t base = get_arg_val<uint32_t>(3);
    const uint32_t n = get_arg_val<uint32_t>(4);
#ifdef TENSOR_OUT
    constexpr auto tensor_args = TensorAccessorArgs<2>();
    const auto tensor = TensorAccessor(tensor_args, get_arg_val<uint32_t>(5 + 2 * n), 2048);
#endif
    for (uint32_t s = 0; s < n_steps; ++s) {
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t off = get_arg_val<uint32_t>(5 + 2 * i);
            const uint32_t word = get_arg_val<uint32_t>(6 + 2 * i);
            const uint32_t phase = word & 0xF;
            cb_wait_front(OUT_CB, 1);
#ifdef TENSOR_OUT
            if (word & 0x80000000u) {
                invalidate_l1_cache();
                const uint32_t page = get_read_ptr(OUT_CB);
                volatile tt_l1_ptr uint32_t* f = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
                volatile tt_l1_ptr uint16_t* h = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(page);
                for (uint32_t i = 0; i < 32; ++i) {  // ascending: value i's two bytes lie below word i
                    h[i] = static_cast<uint16_t>(f[i] >> 16);
                }
                noc_async_write(page, tensor.get_noc_addr(off, 0), 32);
                noc_async_write(page + 32, tensor.get_noc_addr(off, 512), 32);
                noc_async_writes_flushed();
                if (phase) {
                    noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(DONE_SEM0 + phase - 1)), 1);
                }
                cb_pop_front(OUT_CB, 1);
                continue;
            }
#endif
            noc_async_write(get_read_ptr(OUT_CB), get_noc_addr(hx, hy, base + off + (s & 1) * (word & ~0xFu)), 128);
            noc_async_writes_flushed();
            if (phase) {  // same NoC, same virtual channel, same destination: the increment lands after the tiles
                noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(DONE_SEM0 + phase - 1)), 1);
            }
            cb_pop_front(OUT_CB, 1);
        }
    }
    noc_async_atomic_barrier();
}
