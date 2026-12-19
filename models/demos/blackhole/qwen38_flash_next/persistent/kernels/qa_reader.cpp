// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA stage 1, piece a: a core's gather.  A block's four cache rows are one 4,096-byte run in this core's DRAM bank
// (measurement A's layout); eight runs make a group of 32 rows, landed as one row-major block.  A group that this
// core's blocks do not fill takes the cache's zero run for the rest, and the mask tile gets -100 in column 0 on every
// row that is not a selected token (the missing blocks, and the tail block's rows after its tokens).
//
// CT args: 0 IN_CB
// RT args: 0 bank, 1 the cache's address, 2 region base, 3 the mask tile's offset, 4 the stamp offset, 5 the zero run's
//          index, 6 runs, 7.. per run: its index in the bank's shard | its valid rows << 24
#include "pd_common.h"

constexpr uint32_t IN_CB = get_compile_time_arg_val(0);
constexpr uint32_t RUN = 4096, GROUP = 8;

void kernel_main() {
    const uint32_t bank = get_arg_val<uint32_t>(0), base = get_arg_val<uint32_t>(2);
    const uint64_t cache = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(1));
    volatile tt_l1_ptr uint16_t* mask = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + get_arg_val<uint32_t>(3));
    volatile tt_l1_ptr uint32_t* stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + get_arg_val<uint32_t>(4));
    const uint32_t zero = get_arg_val<uint32_t>(5), n = get_arg_val<uint32_t>(6);
    stamp[0] = static_cast<uint32_t>(pd_clock());
    for (uint32_t r = 0; r < 32; ++r) {  // row r, column 0 of a 32x32 bf16 tile
        mask[((r >> 4) << 9) + ((r & 15) << 4)] = 0;
    }
    for (uint32_t g = 0; g * GROUP < n; ++g) {
        cb_reserve_back(IN_CB, 16);
        const uint32_t to = get_write_ptr(IN_CB);
        for (uint32_t i = 0; i < GROUP; ++i) {
            const uint32_t r = g * GROUP + i;
            const uint32_t word = r < n ? get_arg_val<uint32_t>(7 + r) : zero;
            const uint32_t valid = r < n ? word >> 24 : 0;
            noc_async_read(cache + static_cast<uint64_t>(word & 0xFFFFFFu) * RUN, to + i * RUN, RUN);
            for (uint32_t row = 4 * i + valid; row < 4 * i + 4; ++row) {
                mask[((row >> 4) << 9) + ((row & 15) << 4)] = 0xC2C8;  // -100.0
            }
        }
        noc_async_read_barrier();
        cb_push_back(IN_CB, 16);
    }
    stamp[1] = static_cast<uint32_t>(pd_clock());
}
