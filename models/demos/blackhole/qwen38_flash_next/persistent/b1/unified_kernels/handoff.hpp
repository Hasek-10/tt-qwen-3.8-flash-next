// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Handoff: one core tells another, inside one launch, that a result it wrote is in place.  The receiver's counter is a
// program semaphore on the receiving core (sem_id); a launch starts it from zero, so the n-th result of a launch is
// "counter >= n".  In the B1 unified-kernel format; data-movement RISCs only.
//
//   Signal (sender, after the result's writes): wait until every write this RISC issued has been acknowledged, then raise
//          the receiver's counter by one.  The acknowledgement covers DRAM as well as L1, so the receiver may read the
//          result from wherever it was written.
//   Wait   (receiver, before it reads the result): spin until its own counter reaches `value`.
#pragma once

#include "block_common.hpp"

namespace pd_blocks {

struct Handoff {
    template <uint32_t sem_id_>
    struct CTArgs {
        static constexpr uint32_t sem_id = sem_id_;
    };

    struct SignalArgs {
        uint32_t noc_x, noc_y;  // the receiving core
    };

    struct WaitArgs {
        uint32_t value;  // the count to wait for (1 for a launch's first result)
    };

    template <typename CT, bool IsActiveCore>
    class Signal {
    public:
        void operator()([[maybe_unused]] const SignalArgs& a) {
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
            if constexpr (IsActiveCore) {
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(a.noc_x, a.noc_y, get_semaphore(CT::sem_id)), 1);
                noc_async_atomic_barrier();
            }
#endif
        }
    };

    template <typename CT, bool IsActiveCore>
    class Wait {
    public:
        void operator()([[maybe_unused]] const WaitArgs& a) {
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
            if constexpr (IsActiveCore) {
                pd_wait_ge(get_semaphore(CT::sem_id), a.value);
            }
#endif
        }
    };
};

}  // namespace pd_blocks
