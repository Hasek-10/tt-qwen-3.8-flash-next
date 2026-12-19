// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA stage 1, piece c: a scoring core's two data-movement kernels.
//   reader (ReaderConfig): this core's tile rows of the block keys, four tiles (8,192 bytes) each, from its DRAM bank
//   writer (WriterConfig): each row of 32 fp32 scores becomes 32 bf16 scores (rounded) in this core's score array
//
// CT args: 0 K_CB, 1 OUT_CB
// RT args: 0 bank, 1 the keys' address, 2 region base, 3 the score array's offset, 4 the stamp offset, 5 tile rows,
//          6.. per row: its index in the bank's shard (in runs of four tiles)
#include "pd_common.h"

constexpr uint32_t K_CB = get_compile_time_arg_val(0), OUT_CB = get_compile_time_arg_val(1);

void kernel_main() {
    const uint32_t base = get_arg_val<uint32_t>(2), rows = get_arg_val<uint32_t>(5);
    volatile tt_l1_ptr uint32_t* stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + get_arg_val<uint32_t>(4));
#ifdef QS_READER
    const uint64_t keys = get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1));
    stamp[0] = static_cast<uint32_t>(pd_clock());
    for (uint32_t r = 0; r < rows; ++r) {
        cb_reserve_back(K_CB, 4);
        noc_async_read(keys + static_cast<uint64_t>(get_arg_val<uint32_t>(6 + r)) * 8192, get_write_ptr(K_CB), 8192);
        noc_async_read_barrier();
        cb_push_back(K_CB, 4);
    }
#else
    volatile tt_l1_ptr uint16_t* scores = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + get_arg_val<uint32_t>(3));
    for (uint32_t r = 0; r < rows; ++r) {
        cb_wait_front(OUT_CB, 1);
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* row = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(OUT_CB));
        for (uint32_t i = 0; i < 32; ++i) {
            scores[32 * r + i] = static_cast<uint16_t>((row[i] + 0x8000u) >> 16);
        }
        cb_pop_front(OUT_CB, 1);
    }
    stamp[2] = static_cast<uint32_t>(pd_clock());
    stamp[3] = rows;
#endif
}
