// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA stage 1 core, a streamer's NCRISC (see qc_common.h): the block keys for the scoring, then the gather of the
// blocks the hub gave this core.
//
// First of all it streams this core's strip of the output projection's weights into the F ring (ten tiles a read,
// four reads in flight): the bytes do not depend on the data, and the units that take them run last.
//
// CT args: 0 K_CB, 1 IN_CB, 2 F_CB
// RT args: 0 bank, 1 the keys' address, 2 the cache's address, 3 region, 4 this core's index, 5 the cache's zero run,
//          6 tile rows here, 7.. the tile rows' run in this bank's shard of the keys (16 arguments), 23 the strip's
//          address in this bank, 24 its tiles, 25 how many of them are the projection's (FRONT; else 0)
// F_RING (a define): the F ring's tiles.
#include "qc_common.h"

constexpr uint32_t K_CB = get_compile_time_arg_val(0), IN_CB = get_compile_time_arg_val(1), F_CB = get_compile_time_arg_val(2);
constexpr uint32_t FCH = 10, F_DEPTH = 4;
constexpr uint32_t RUN = 4096, GROUP = 8, MAX_BLOCKS = 32;

void kernel_main() {
    const uint32_t bank = get_arg_val<uint32_t>(0), base = get_arg_val<uint32_t>(3), j = get_arg_val<uint32_t>(4);
#ifdef STEP
    // STEP: today's tensors.  A block key tile row's four tiles are in banks 4 (row & 1) + 0..3 at (row >> 1) * 2,048; cache
    // row p is in bank p & 7 at (p >> 3) * 1,024, so block b's four rows are in banks 4 (b & 1) + 0..3 at (b >> 1) * 1,024.
    // RT arg 5 is a tensor of zeros (4 KB a bank); args 7.. are the tile rows themselves.  The blocks go to the cores in
    // turn, in the order of the four lists, the tail block last.
    uint64_t keys8[8], cache8[8];
    for (uint32_t b = 0; b < 8; ++b) {
        keys8[b] = get_noc_addr_from_bank_id<true>(b, get_arg_val<uint32_t>(1));
        cache8[b] = get_noc_addr_from_bank_id<true>(b, get_arg_val<uint32_t>(2));
    }
    const uint64_t zeros = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(5));
    const uint32_t rows = get_arg_val<uint32_t>(6);
#else
    const uint64_t keys = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(1));
    const uint64_t cache = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(2));
    const uint32_t zero = get_arg_val<uint32_t>(5), rows = get_arg_val<uint32_t>(6);
#endif
    volatile tt_l1_ptr uint16_t* mask = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + QC_MASK);
    pd_store(base + QC_FLAG, 0);  // the other RISCs read it only after GO says the table is out, long after this
    // The weight strip: this core's projection units' tiles (FRONT), then its output-projection units'.  Ten tiles a read,
    // four reads in flight; the ring may be shorter than the strip (chunk i lands at i modulo the ring).
    const uint64_t strip = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(23));
    const uint32_t chunk = FCH * get_tile_size(F_CB), ring = get_write_ptr(F_CB), ring_chunks = F_RING / FCH;
    uint32_t issued = 0, landed = 0;
    auto stream = [&](uint32_t upto) {
        while (landed < upto) {
            if (issued < upto && issued - landed < F_DEPTH && cb_pages_reservable_at_back(F_CB, FCH * (issued - landed + 1))) {
                noc_async_read_set_trid(1 + issued % F_DEPTH);
                noc_async_read(strip + static_cast<uint64_t>(issued) * chunk, ring + (issued % ring_chunks) * chunk, chunk);
                ++issued;
            }
            if (landed < issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + landed % F_DEPTH)) {
                cb_push_back(F_CB, FCH);
                ++landed;
            }
        }
        noc_async_read_set_trid(0);
    };
    const uint32_t all = get_arg_val<uint32_t>(24) / FCH;
#ifdef FRONT
    stream(get_arg_val<uint32_t>(25) / FCH);  // the projection's tiles
    pd_wait_ge(base + QC_GO, QC_GO_SCORE);    // the block keys are read after this token's append
#endif
    for (uint32_t r = 0; r < rows; ++r) {
        cb_reserve_back(K_CB, 4);
#ifdef STEP
        const uint32_t tr = get_arg_val<uint32_t>(7 + r), kto = get_write_ptr(K_CB);
        for (uint32_t t = 0; t < 4; ++t) {
            noc_async_read(keys8[((tr & 1) << 2) + t] + (static_cast<uint64_t>(tr >> 1) << 11), kto + t * 2048, 2048);
        }
#else
        noc_async_read(keys + static_cast<uint64_t>(get_arg_val<uint32_t>(7 + r)) * 8192, get_write_ptr(K_CB), 8192);
#endif
        noc_async_read_barrier();
        cb_push_back(K_CB, 4);
    }
    stream(all);  // the output projection's tiles

    pd_wait_ge(base + QC_GO, QC_GO_ATTN);
    invalidate_l1_cache();
    // This core's blocks: the blocks of its bank, every fifth of them in the order of the four lists; then the tail block.
    // An entry is the block's run in the bank's shard | its valid rows << 13.
#ifdef STEP
    uint32_t mine[MAX_BLOCKS];  // the block | its valid rows << 16
    uint32_t n = 0;
    {
        uint32_t turn = 0;
        for (uint32_t c = 0; c < 4; ++c) {
            const tt_l1_ptr uint16_t* list = reinterpret_cast<const tt_l1_ptr uint16_t*>(base + QC_LISTS + c * 1088);
            const uint32_t count = list[0];
            for (uint32_t i = 1; i <= count; ++i) {
                if (turn == j && n < MAX_BLOCKS) {
                    mine[n++] = static_cast<uint32_t>(list[i]) | (4u << 16);
                }
                turn = turn + 1 == QH_CORES ? 0 : turn + 1;
            }
        }
        const uint32_t tail = pd_load(base + QC_PARAM + 4);
        if ((tail >> 16) && turn == j && n < MAX_BLOCKS) {
            mine[n++] = tail;
        }
    }
    constexpr uint32_t VALID_SHIFT = 16;
#else
    uint16_t mine[MAX_BLOCKS];
    uint32_t n = 0;
    constexpr uint32_t VALID_SHIFT = 13;
    {
        const uint32_t slot = j % 5;
        uint32_t turn = 0;
        for (uint32_t c = 0; c < 4; ++c) {
            const tt_l1_ptr uint16_t* list = reinterpret_cast<const tt_l1_ptr uint16_t*>(base + QC_LISTS + c * 1088);
            const uint32_t count = list[0];
            for (uint32_t i = 1; i <= count; ++i) {
                const uint32_t b = list[i];
                if ((b & 7) == bank) {
                    if (turn == slot && n < MAX_BLOCKS) {
                        mine[n++] = static_cast<uint16_t>((b >> 3) | (4u << 13));
                    }
                    turn = turn == 4 ? 0 : turn + 1;
                }
            }
        }
        const uint32_t tail = pd_load(base + QC_PARAM + 4);
        if ((tail >> 16) && ((tail & 7) == bank) && turn == slot && n < MAX_BLOCKS) {
            mine[n++] = static_cast<uint16_t>(((tail & 0xFFFFu) >> 3) | ((tail >> 16) << 13));
        }
    }
#endif
    for (uint32_t r = 0; r < 32; ++r) {
        mask[((r >> 4) << 9) + ((r & 15) << 4)] = 0;
    }
    bool partial = (n % GROUP) != 0;
    for (uint32_t i = 0; i < n; ++i) {
        partial = partial || (mine[i] >> VALID_SHIFT) < 4;
    }
    const uint32_t groups = (n + GROUP - 1) / GROUP;
    pd_store(base + QC_FLAG, 0x80000000u | groups | (partial ? 0x100u : 0u));
    for (uint32_t g = 0; g < groups; ++g) {
        cb_reserve_back(IN_CB, 16);
        const uint32_t to = get_write_ptr(IN_CB);
        for (uint32_t i = 0; i < GROUP; ++i) {
            const uint32_t r = g * GROUP + i;
            const uint32_t word = r < n ? mine[r] : 0;
            const uint32_t valid = r < n ? word >> VALID_SHIFT : 0;
#ifdef STEP
            const uint32_t b = word & 0xFFFFu;
            for (uint32_t q = 0; q < valid; ++q) {
                noc_async_read(cache8[((b & 1) << 2) + q] + (static_cast<uint64_t>(b >> 1) << 10), to + i * RUN + q * 1024, 1024);
            }
            if (valid < 4) {
                noc_async_read(zeros + valid * 1024, to + i * RUN + valid * 1024, (4 - valid) * 1024);
            }
#else
            noc_async_read(cache + static_cast<uint64_t>(r < n ? (word & 0x1FFFu) : zero) * RUN, to + i * RUN, RUN);
#endif
            for (uint32_t row = 4 * i + valid; row < 4 * i + 4; ++row) {
                mask[((row >> 4) << 9) + ((row & 15) << 4)] = 0xC2C8;  // -100.0
            }
        }
        noc_async_read_barrier();
        cb_push_back(IN_CB, 16);
    }
}
