// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Persistent-decode blocks: shared pieces.  Every block in this folder follows tt-metal's DeepSeek B1 unified-kernel format
// (models/demos/deepseek_v3_b1/unified_kernels): one header per block, a struct holding the compile-time argument types of each
// RISC (ReaderCTArgs for NCRISC, WriterCTArgs for BRISC, ComputeCTArgs for TRISC), and an Op class template whose operator()
// runs the RISC's part, selected with COMPILE_FOR_NCRISC / COMPILE_FOR_BRISC / COMPILE_FOR_TRISC.  A fused kernel includes the
// blocks it needs and calls their Ops in order on each RISC.
//
// The blocks know nothing of Flash-Next's schedule (which layer is which, what follows what).  Everything a block depends on comes
// in through its compile-time arguments (circular buffers, semaphore ids, ring sizes, variants) or its runtime arguments.
//
// Runtime arguments: a fused kernel puts the blocks' runtime arguments one after the other in each RISC's argument array; a block
// reads its own through an Args view that starts at the block's first word, so its indices are the same as when it runs alone.
#pragma once

#include <cstdint>

#include "../../../../../deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "../../kernels/pd_common.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/common.h"
#endif

namespace pd_blocks {

// A block's runtime arguments: argument i of the block is argument base + i of this RISC.
struct Args {
    uint32_t base;
    FORCE_INLINE uint32_t operator[](uint32_t i) const { return get_arg_val<uint32_t>(base + i); }
};

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
// A wrapping ring of CHUNKS equal chunks on a circular buffer, for a reader that addresses its own landing slots (several
// reads in flight).  The block starts wherever the buffer's write pointer is, so blocks that run one after another in a
// launch can share one buffer: each streams its chunks in behind the last block's.  The buffer must hold exactly CHUNKS
// chunks, and every block that shares it must push whole chunks.
template <uint32_t CHUNKS>
struct Ring {
    uint32_t start, first, chunk;
    static FORCE_INLINE Ring at(uint32_t cb, uint32_t chunk_bytes) {
        const auto& i = get_local_cb_interface(cb);
        const uint32_t start = i.fifo_limit - i.fifo_size;  // byte addresses on the data-movement RISCs
        return {start, (i.fifo_wr_ptr - start) / chunk_bytes, chunk_bytes};
    }
    // where the block's chunk n lands
    FORCE_INLINE uint32_t addr(uint32_t n) const { return start + ((first + n) % CHUNKS) * chunk; }
};
#endif

}  // namespace pd_blocks
