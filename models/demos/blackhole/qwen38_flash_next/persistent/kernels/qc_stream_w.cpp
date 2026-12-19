// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA stage 1 core, a streamer's BRISC (see qc_common.h): the scores into this core's array, the selection's scan and
// emit, and the attention's partial sums to the hub.
//
// CT args: 0 OUT_CB
// RT args: 0 region, 1 hub noc x, 2 hub noc y, 3 hub region, 4 this core's index, 5 complete blocks, 6 tile rows here,
//          7.. the tile rows' numbers (16 arguments; tile row r is blocks 32 r .. 32 r + 31), 23 output-projection rows
//          here, 24.. their offsets in the hub's region (2 arguments); FRONT: 26 projection rows here, 27.. per row two
//          offsets in the hub's region (3 x 2 arguments): where the row goes, and where it goes a second time (0: nowhere;
//          the rotation needs the first two tiles of a vector swapped)
#include "qc_common.h"

constexpr uint32_t OUT_CB = get_compile_time_arg_val(0);
constexpr uint32_t MAX_ROWS = 16;

void kernel_main() {
    const uint32_t base = get_arg_val<uint32_t>(0);
    const uint32_t hx = get_arg_val<uint32_t>(1), hy = get_arg_val<uint32_t>(2), hub = get_arg_val<uint32_t>(3);
    const uint32_t j = get_arg_val<uint32_t>(4), complete = get_arg_val<uint32_t>(5), rows = get_arg_val<uint32_t>(6);
    const uint64_t done0 = get_noc_addr(hx, hy, get_semaphore(0)), done1 = get_noc_addr(hx, hy, get_semaphore(1));
    volatile tt_l1_ptr uint32_t* stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + QC_STAMP);
    volatile tt_l1_ptr uint16_t* scores = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + QC_SCORES);
    volatile tt_l1_ptr uint16_t* hist = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + QC_HIST);
    const uint32_t n = 32 * rows;
#ifdef FRONT
    // ---- the projection's rows, to their slots in the hub
    {
        const uint32_t rows_p = get_arg_val<uint32_t>(26);
        for (uint32_t i = 0; i < rows_p; ++i) {
            cb_wait_front(OUT_CB, 1);
            noc_async_write(get_read_ptr(OUT_CB), get_noc_addr(hx, hy, hub + get_arg_val<uint32_t>(27 + 2 * i)), 128);
            if (get_arg_val<uint32_t>(28 + 2 * i)) {
                noc_async_write(get_read_ptr(OUT_CB), get_noc_addr(hx, hy, hub + get_arg_val<uint32_t>(28 + 2 * i)), 128);
            }
            noc_async_writes_flushed();
            cb_pop_front(OUT_CB, 1);
        }
        noc_semaphore_inc(done0, 1);
    }
#endif

    // ---- the scores: fp32 rows from the compute kernel, rounded to bf16; a block that is not complete scores -100
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t first = 32 * get_arg_val<uint32_t>(7 + r);
        cb_wait_front(OUT_CB, 1);
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* row = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(OUT_CB));
        for (uint32_t i = 0; i < 32; ++i) {
            scores[32 * r + i] = first + i < complete ? static_cast<uint16_t>((row[i] + 0x8000u) >> 16) : 0xC2C8;
        }
        cb_pop_front(OUT_CB, 1);
    }
    stamp[0] = static_cast<uint32_t>(pd_clock());
    noc_semaphore_inc(done0, 1);

    // ---- the selection's rounds
    invalidate_l1_cache();
    const tt_l1_ptr uint16_t* keys = reinterpret_cast<const tt_l1_ptr uint16_t*>(base + QC_SCORES);
    for (uint32_t r = 0; r < QC_ROUNDS; ++r) {
        pd_wait_ge(base + QC_GO, QC_GB + r + 1);
        if (pd_load(base + QC_GO) >= QC_GO_EMIT) {
            break;  // every block is kept (qc_all_kept): the hub skipped the rounds.  Never otherwise: GO passes this round only
                    // once this core has counted it
        }
        const uint32_t prefix = pd_load(base + QC_PARAM);
        const uint32_t shift = 12 - 4 * r;
        uint32_t h[16] = {0};
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t k = qc_key(keys[i]);
            if ((k >> (shift + 4)) == prefix) {
                ++h[(k >> shift) & 15];
            }
        }
        for (uint32_t b = 0; b < 16; ++b) {
            hist[b] = static_cast<uint16_t>(h[b]);
        }
        noc_async_write(base + QC_HIST, get_noc_addr(hx, hy, hub + QH_HIST + (r * QH_CORES + j) * 64), 32);
        noc_async_writes_flushed();
        noc_semaphore_inc(done0, 1);
    }

    // ---- the emit: the blocks this core keeps, to its slot in the hub
    pd_wait_ge(base + QC_GO, QC_GO_EMIT);
    const uint32_t tau = pd_load(base + QC_PARAM);
    uint32_t quota = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + QC_PARAM + 16 + 2 * j);
    volatile tt_l1_ptr uint16_t* ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + QC_IDS);
    uint32_t c = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t first = 32 * get_arg_val<uint32_t>(7 + r);
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t k = qc_key(keys[32 * r + i]);
            if (first + i >= complete) {  // a block that is not complete is never kept (fewer than K complete blocks: all of them are)
            } else if (k > tau) {
                ids[1 + c++] = static_cast<uint16_t>(first + i);
            } else if (k == tau && quota) {
                ids[1 + c++] = static_cast<uint16_t>(first + i);
                --quota;
            }
        }
    }
    ids[0] = static_cast<uint16_t>(c);
    noc_async_write(base + QC_IDS, get_noc_addr(hx, hy, hub + QH_IDS + j * QH_XI_STRIDE), (2 * (c + 1) + 63) & ~63u);
    noc_async_writes_flushed();
    stamp[1] = static_cast<uint32_t>(pd_clock());
    noc_semaphore_inc(done0, 1);

    // ---- the attention: this core's partial sums to its slot in the hub (qa_hub_compute.cpp's layout); zeros without blocks
    pd_wait_ge(base + QC_GO, QC_GO_ATTN);
    uint32_t flag = 0;
    while (!(flag = pd_load(base + QC_FLAG))) {
    }
    const uint32_t groups = flag & 0xFF;
    const uint32_t slot = hub + QH_PART + j * 8192;
    for (uint32_t i = 0; i < 60; ++i) {
        const uint32_t hd = i < 48 ? i / 8 : (i - 48) / 2;
        const uint32_t at = i >= 48 ? 4096 + (16 + (i - 48)) * 128 : hd < 4 ? i * 128 : 4096 + (i - 32) * 128;
        if (groups) {
            cb_wait_front(OUT_CB, 1);
            noc_async_write(get_read_ptr(OUT_CB), get_noc_addr(hx, hy, slot + at), 128);
            noc_async_writes_flushed();
            cb_pop_front(OUT_CB, 1);
        } else {
            noc_async_write(base + QC_ZERO, get_noc_addr(hx, hy, slot + at), 64);
            noc_async_write(base + QC_ZERO, get_noc_addr(hx, hy, slot + at + 64), 64);
        }
    }
    noc_async_writes_flushed();
    stamp[2] = static_cast<uint32_t>(pd_clock());
    noc_semaphore_inc(done1, 1);

    // ---- the output projection's partial rows
    const uint32_t outs = get_arg_val<uint32_t>(23);
    for (uint32_t i = 0; i < outs; ++i) {
        cb_wait_front(OUT_CB, 1);
        noc_async_write(get_read_ptr(OUT_CB), get_noc_addr(hx, hy, hub + get_arg_val<uint32_t>(24 + i)), 128);
        noc_async_writes_flushed();
        cb_pop_front(OUT_CB, 1);
    }
    stamp[3] = static_cast<uint32_t>(pd_clock());
    noc_semaphore_inc(done0, 1);
    noc_async_atomic_barrier();
}
