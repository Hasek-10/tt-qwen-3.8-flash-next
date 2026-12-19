// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// A weight ring: a CB of exactly NSLOT chunks of `ch` tiles, chunk g in slot g % NSLOT under NoC transaction id
// trid0 + g % NSLOT, at most DEPTH chunks in flight (tt-lab's mvmul_blocks_dram, src/brisc.cpp:695-770, in CB terms).
// cb_reserve_back(ch x (in flight + 1)) before an issue proves the slot is free; land() waits that chunk's id and
// pushes it.  A chunk never wraps: the host keeps every unit inside the ring (layout.check_ring).
#pragma once
#include "pd_common.h"

template <uint32_t NSLOT, uint32_t DEPTH>
struct Ring {
    uint32_t cb, base, bytes, ch, trid0, issued, pushed;

    FORCE_INLINE void issue(uint64_t src) {
        cb_reserve_back(cb, ch * (issued - pushed + 1));
        const uint32_t slot = issued % NSLOT;
        noc_async_read_set_trid(trid0 + slot);
        noc_async_read(src, base + slot * bytes, bytes);
        ++issued;
    }

    FORCE_INLINE void land() {
        noc_async_read_barrier_with_trid(trid0 + pushed % NSLOT);
        cb_push_back(cb, ch);
        ++pushed;
    }

    // n chunks of one contiguous strip at src0, the first `pre` of them already issued
    FORCE_INLINE void strip(uint64_t src0, uint32_t n, uint32_t pre) {
        uint32_t k = pre;
        for (uint32_t c = 0; c < n; ++c) {
            while (k < n && issued - pushed < DEPTH) {
                issue(src0 + k * bytes);
                ++k;
            }
            land();
        }
    }

    // issue the first chunks of a strip ahead (read-ahead); returns how many
    FORCE_INLINE uint32_t prefetch(uint64_t src0, uint32_t n) {
        uint32_t k = 0;
        while (k < n && issued - pushed < DEPTH) {
            issue(src0 + k * bytes);
            ++k;
        }
        return k;
    }

    // a list of strips in one bank: RT args from arg0 are (offset bytes, chunks) pairs; the next strip's first chunks
    // are issued while the previous strip's last ones land (no drain between strips)
    FORCE_INLINE void strips(uint64_t bank_base, uint32_t arg0, uint32_t n_strips, uint32_t total) {
        uint32_t si = 0, ci = 0, done_issue = 0;
        uint32_t off = n_strips ? get_arg_val<uint32_t>(arg0) : 0;
        uint32_t nch = n_strips ? get_arg_val<uint32_t>(arg0 + 1) : 0;
        for (uint32_t landed = 0; landed < total; ++landed) {
            while (done_issue < total && issued - pushed < DEPTH) {
                while (ci == nch) {
                    ++si;
                    off = get_arg_val<uint32_t>(arg0 + 2 * si);
                    nch = get_arg_val<uint32_t>(arg0 + 2 * si + 1);
                    ci = 0;
                }
                issue(bank_base + off + ci * bytes);
                ++ci;
                ++done_issue;
            }
            land();
        }
    }
};

template <typename Args>
FORCE_INLINE void load_act_once(uint32_t act_cb, uint32_t k_max, uint32_t act_addr, const Args& act_args) {
    const uint32_t act_tile = get_tile_size(act_cb);
    const auto act = TensorAccessor(act_args, act_addr, act_tile);
    cb_reserve_back(act_cb, k_max);
    const uint32_t act_l1 = get_write_ptr(act_cb);
    for (uint32_t k = 0; k < k_max; ++k) {
        noc_async_read_page(k, act, act_l1 + k * act_tile);
    }
    noc_async_read_barrier();
    cb_push_back(act_cb, k_max);
}
