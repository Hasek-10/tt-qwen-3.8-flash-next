// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Persistent-decode spike: helpers shared by the persistent kernels.  Every cross-core and cross-step signal is a
// MONOTONIC counter (step s is "value >= s + 1"), so no kernel ever resets a semaphore inside the loop and a fast core
// can never mistake the previous step's signal for this one's.
#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

// The wall clock (AICLK cycles), the same counter the device profiler reads.  Reading LOW latches HIGH.
FORCE_INLINE uint64_t pd_clock() {
    const uint32_t lo = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t hi = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_H);
    return (static_cast<uint64_t>(hi) << 32) | lo;
}

// Spin until the L1 word at `addr` reaches `target` (wrap-safe signed compare).
FORCE_INLINE void pd_wait_ge(uint32_t addr, uint32_t target) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    while (static_cast<int32_t>(*p - target) < 0) {
        invalidate_l1_cache();
    }
}

FORCE_INLINE void pd_store(uint32_t addr, uint32_t value) {
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr) = value;
}

FORCE_INLINE uint32_t pd_load(uint32_t addr) {
    invalidate_l1_cache();
    return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}
