// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// A measurement, not part of the layer: scattered reads from a large DRAM buffer, as a sparse attention's K/V gather
// would issue them.  One reader a core.  Each read takes `bytes` from a pseudo-random run of the buffer's shard in one
// DRAM bank (this core's own bank, or the banks in turn) into a landing area in L1; up to `depth` reads are in flight.
// Stamps: the wall clock before the first read is issued and after the last has landed; then the reads landed, and the
// last read's bank, run and landing address, so the host can check what arrived.
//
// RT args: 0 bank, 1 the shard's address (the same in every bank), 2 runs in a shard, 3 reads, 4 bytes a read, 5 depth
//          (1..7), 6 seed, 7 stamp address, 8 landing address, 9 landing bytes, 10 banks to cycle through (1: own bank)
#include "pd_common.h"

void kernel_main() {
    const uint32_t bank = get_arg_val<uint32_t>(0), base = get_arg_val<uint32_t>(1), runs = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3), bytes = get_arg_val<uint32_t>(4), depth = get_arg_val<uint32_t>(5);
    uint32_t x = get_arg_val<uint32_t>(6);
    volatile tt_l1_ptr uint32_t* stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(7));
    const uint32_t land = (get_arg_val<uint32_t>(8) + 63) & ~63u;
    const uint32_t slots = (get_arg_val<uint32_t>(9) - 64) / bytes;
    const uint32_t n_banks = get_arg_val<uint32_t>(10);
    uint32_t iss = 0, done = 0;
    stamp[0] = static_cast<uint32_t>(pd_clock());
    while (done < n) {
        if (iss < n && iss - done < depth) {
            x = x * 1664525u + 1013904223u;
            const uint32_t run = (x >> 8) % runs;
            const uint32_t from = n_banks > 1 ? (bank + iss) % n_banks : bank;
            noc_async_read_set_trid(1 + iss % depth);
            noc_async_read(get_noc_addr_from_bank_id<true>(from, base) + static_cast<uint64_t>(run) * bytes, land + (iss % slots) * bytes, bytes);
            if (iss == n - 1) {
                stamp[3] = from;
                stamp[4] = run;
                stamp[5] = land + (iss % slots) * bytes;
            }
            ++iss;
        }
        if (done < iss && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + done % depth)) {
            ++done;
        }
    }
    stamp[1] = static_cast<uint32_t>(pd_clock());
    stamp[2] = done;
    noc_async_read_set_trid(0);
}
