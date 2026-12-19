// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Several rows a step, a streamer's BRISC: each 128-byte output tile goes to its place on its row's fabric core (the
// partials that an exchange sums over the chips; row r uses fabric core r % FABS) or on its row's hub, in
// mr_compute.cpp's output order.  After a phase's last tile its DONE counter is raised, on every fabric core or every hub.
//
// CT args: 0 OUT_CB, 1 phases a step, 2 the ids' phase
// RT args: 0 n_steps, 1 region base, 2-3 unused, 4 union address, 5 hub 0's GO address, 6 the offset
//          of this core's W01 output for place 0, 7 the offset of its first y column, 8 outputs of the fixed units,
//          9.. ROWS x (hub noc x, y), then FABS x (fabric core noc x, y), then per fixed output (offset, word): bit 0 the fabric core (else the hubs), bits
//          1-3 the DONE semaphore + 1 on a phase's last output, the rest the bytes between rows (a multiple of 64)
#include "pd_common.h"
#include "mr_union.h"

constexpr uint32_t OUT_CB = get_compile_time_arg_val(0);
constexpr uint32_t PH = get_compile_time_arg_val(1), IDS_PHASE = get_compile_time_arg_val(2);
constexpr uint32_t SEM_Y = 2, SEM_GU = 4;

FORCE_INLINE void put(uint64_t to) {
    cb_wait_front(OUT_CB, 1);
    noc_async_write(get_read_ptr(OUT_CB), to, 128);
    noc_async_writes_flushed();  // same NoC and virtual channel as the increments below: they land after the tiles
    cb_pop_front(OUT_CB, 1);
}

void kernel_main() {
    const uint32_t n_steps = get_arg_val<uint32_t>(0);
    const uint32_t base = get_arg_val<uint32_t>(1);
    const uint32_t ids = get_arg_val<uint32_t>(4), go = get_arg_val<uint32_t>(5);
    const uint32_t gu = base + get_arg_val<uint32_t>(6), y = base + get_arg_val<uint32_t>(7);
    const uint32_t n_fixed = get_arg_val<uint32_t>(8);
    uint32_t hx[ROWS], hy[ROWS];
    for (uint32_t r = 0; r < ROWS; ++r) {
        hx[r] = get_arg_val<uint32_t>(9 + 2 * r);
        hy[r] = get_arg_val<uint32_t>(10 + 2 * r);
    }
    uint32_t fx[ROWS], fy[ROWS];  // by row
    for (uint32_t r = 0; r < ROWS; ++r) {
        fx[r] = get_arg_val<uint32_t>(9 + 2 * ROWS + 2 * (r % FABS));
        fy[r] = get_arg_val<uint32_t>(10 + 2 * ROWS + 2 * (r % FABS));
    }
    constexpr uint32_t LIST = 9 + 2 * ROWS + 2 * FABS;
    auto raise = [&](bool fabric, uint32_t sem) {
        const uint32_t addr = get_semaphore(sem);
        if (fabric) {
            for (uint32_t f = 0; f < FABS && f < ROWS; ++f) {
                noc_semaphore_inc(get_noc_addr(fx[f], fy[f], addr), 1);
            }
        } else {
            for (uint32_t r = 0; r < ROWS; ++r) {
                noc_semaphore_inc(get_noc_addr(hx[r], hy[r], addr), 1);
            }
        }
    };
    for (uint32_t s = 0; s < n_steps; ++s) {
        for (uint32_t i = 0; i < n_fixed; ++i) {
            const uint32_t off = base + get_arg_val<uint32_t>(LIST + 2 * i), word = get_arg_val<uint32_t>(LIST + 1 + 2 * i);
            const bool fabric = word & 1;
            for (uint32_t r = 0; r < ROWS; ++r) {
                put(fabric ? get_noc_addr(fx[r], fy[r], off + r * (word & ~0x3Fu)) : get_noc_addr(hx[r], hy[r], off));
            }
            if ((word >> 1) & 7) {
                raise(fabric, ((word >> 1) & 7) - 1);
            }
        }
        pd_wait_ge(go, PH * s + IDS_PHASE);
        const uint32_t u = pd_load(ids);
        for (uint32_t e = 0; e < u; ++e) {
            const uint32_t word = pd_load(ids + 4 + 4 * e);
            for (uint32_t r = 0; r < ROWS; ++r) {
                const uint32_t place = mr_place(word, r);
                if (place != MR_NOT_CHOSEN) {
                    put(get_noc_addr(hx[r], hy[r], gu + place * 640));
                }
            }
        }
        raise(false, SEM_GU);
        for (uint32_t o = 0; o < 2; ++o) {
            for (uint32_t r = 0; r < ROWS; ++r) {
                put(get_noc_addr(fx[r], fy[r], y + r * X4_STRIDE + o * 128));
            }
        }
        raise(true, SEM_Y);
    }
    noc_async_atomic_barrier();
}
