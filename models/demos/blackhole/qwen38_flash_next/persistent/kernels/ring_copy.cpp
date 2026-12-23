// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// One core a chip, the QSA launch's hub: BYTES of that core's own L1 saved to a DRAM row, or put back from it
// (persistent/mtp_row.py Kit.ring_copy; stage D4, S2).  The bytes are the MTP layer's ring slot (qstep.py QH["RING"] +
// q * 4096: the open block's raw index keys and their swapped copy), which a round's extension rows overwrite and which
// must be the committed rows' again before the next alignment row.
//
// It runs ON the core whose L1 it copies, so the L1 end of each transfer is a local address: the save is a write from this
// core's L1 to DRAM, the restore a read from DRAM into this core's L1, the two transfers every reader and writer kernel
// makes.  No L1-to-L1 write, no semaphore, no flag, no wait but the barrier.  Both ends are at a multiple of 64 bytes (the
// caller checks the L1 address; the DRAM row is one page from its start).  The restore lands in L1 as the host's ring
// writes do (QsaStep.reset, draft_room.write_rings), which the hub's kernels already read after.
//
// Named compile-time arg: bytes (a multiple of 64; one page of the save tensor: UINT32 ROW_MAJOR [1,1,1,bytes / 4]).
// Compile-time args: TensorAccessorArgs(the save tensor).  Runtime args: 0 the L1 address, 1 the save tensor's buffer
// address, 2 the direction (0: save, L1 -> DRAM; otherwise restore, DRAM -> L1).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t BYTES = get_named_compile_time_arg_val("bytes");
static_assert(BYTES % 64 == 0 && BYTES > 0, "whole 64-byte grains");

void kernel_main() {
    constexpr auto a_save = TensorAccessorArgs<0>();
    const uint32_t l1 = get_arg_val<uint32_t>(0);
    const auto save = TensorAccessor(a_save, get_arg_val<uint32_t>(1), BYTES);
    if (get_arg_val<uint32_t>(2) == 0) {
        noc_async_write(l1, save.get_noc_addr(0, 0), BYTES);
        noc_async_write_barrier();
    } else {
        noc_async_read(save.get_noc_addr(0, 0), l1, BYTES);
        noc_async_read_barrier();
    }
}
