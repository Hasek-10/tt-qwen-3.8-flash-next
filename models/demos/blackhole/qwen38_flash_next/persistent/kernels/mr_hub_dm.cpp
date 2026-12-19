// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Several rows a step: the hub of ONE row (the hub compute kernel is the one-row layer's, fl_hub_compute.cpp).  CASTER:
// BRISC writes this row's share of each phase's input into the caster core's copy of the act region and raises a counter
// there; the caster multicasts for every row (mr_caster.cpp).  Without CASTER, BRISC multicasts this row's share and
// raises the row's own GO word itself (SERIAL_MC: the hubs in strict turn); the streamers wait for every row's.
// The exchanges belong to the fabric cores (mr_fabric.cpp): this hub adds its own share of a payload there, and waits
// for the four chips' copies to land here.  Hub 0 also merges the rows' top-10s (mr_union.h) into the union.  NCRISC
// ranks a fifth of the logits.
//
// Phases and GO values are fl_hub_dm.cpp's; the ids' phase is raised by hub 0 only.  Region words: 0 release, 1 ack,
// 4 GO scratch, 8 and 9 NCRISC's ranking step and the logits' address.
//
// RT args: 0 n_steps, 1 rank, 2 region base, 3 act base, 4 row, 5-6 the fabric core's noc x y, 7-8 hub 0's noc x y,
//          9 cores raising GRU, 10 cores raising GU, 11-12 the caster's noc x y (without CASTER: the next hub's), 13 n_rects,
//          14.. n_rects x (x0, y0, x1, y1, dests, loopback)
#include "pd_common.h"
#include "fl_rank.h"
#include "mr_union.h"

constexpr uint32_t RING = 4, PH = 2 * PAIRS + 5;
constexpr uint32_t SEM_FAB_GRD = 0, SEM_FAB_RTR = 1, SEM_GRU = 3, SEM_GU = 4, SEM_IDS = 5, SEM_TURN = 6;
constexpr uint32_t packets(uint32_t bytes) { return (bytes + MAX_PAYLOAD - 1) / MAX_PAYLOAD; }

#if defined(COMPILE_FOR_BRISC)
static uint32_t n_rects;
constexpr uint32_t RECT0 = 14;

FORCE_INLINE void mc(uint32_t src, uint32_t dst, uint32_t bytes) {
    for (uint32_t r = 0; r < n_rects; ++r) {
        const uint32_t a = RECT0 + 6 * r;
        const uint64_t to = get_noc_multicast_addr(
            get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), get_arg_val<uint32_t>(a + 2), get_arg_val<uint32_t>(a + 3), dst);
        if (get_arg_val<uint32_t>(a + 5)) {
            noc_async_write_multicast_loopback_src(src, to, bytes, get_arg_val<uint32_t>(a + 4));
        } else {
            noc_async_write_multicast(src, to, bytes, get_arg_val<uint32_t>(a + 4));
        }
    }
}

FORCE_INLINE void mc_go(uint32_t scratch, uint32_t go_addr, uint32_t value) {
    noc_async_writes_flushed();  // the data leaves before the counter, on the same VC
    pd_store(scratch, value);
    for (uint32_t r = 0; r < n_rects; ++r) {
        const uint32_t a = RECT0 + 6 * r;
        const uint64_t to = get_noc_multicast_addr(
            get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), get_arg_val<uint32_t>(a + 2), get_arg_val<uint32_t>(a + 3), go_addr);
        if (get_arg_val<uint32_t>(a + 5)) {
            noc_semaphore_set_multicast_loopback_src(scratch, to, get_arg_val<uint32_t>(a + 4));
        } else {
            noc_semaphore_set_multicast(scratch, to, get_arg_val<uint32_t>(a + 4));
        }
    }
    noc_async_writes_flushed();
}

// SERIAL_MC (a fallback): the hubs multicast strictly in row order, one event at a time.  A hub's turn comes when the hub
// before it has had its event's multicasts acknowledged by every core; hub 0 starts, and follows the last hub's.
#ifdef SERIAL_MC
static uint32_t turns = 0;
FORCE_INLINE void turn_take(uint32_t row) { pd_wait_ge(get_semaphore(SEM_TURN), row == 0 ? turns : turns + 1); }
FORCE_INLINE void turn_pass() {
    ++turns;
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(11), get_arg_val<uint32_t>(12), get_semaphore(SEM_TURN)), 1);
}
#else
FORCE_INLINE void turn_take(uint32_t) {}
FORCE_INLINE void turn_pass() {}
#endif

FORCE_INLINE void token() {
    cb_reserve_back(CB_TOK, 1);
    cb_push_back(CB_TOK, 1);
}

// Merge the five ranked ranges (fl_rank.h) into the ten largest, descending; ranges are in index order, so the first
// of equal keys has the lower index.
FORCE_INLINE void merge_top10(uint32_t records, uint32_t* ids) {
    uint32_t at[RANK_PARTS] = {};
    int32_t head[RANK_PARTS];
    const int32_t* rec = reinterpret_cast<const int32_t*>(records);
    for (uint32_t q = 0; q < RANK_PARTS; ++q) {
        head[q] = rec[32 * q];
    }
    for (uint32_t j = 0; j < 10; ++j) {
        uint32_t best = 0;
        for (uint32_t q = 1; q < RANK_PARTS; ++q) {
            if (head[q] > head[best]) {
                best = q;
            }
        }
        ids[j] = static_cast<uint32_t>(rec[32 * best + 10 + at[best]]);
        head[best] = ++at[best] < 10 ? rec[32 * best + at[best]] : static_cast<int32_t>(0x80000000);
    }
}
#endif

void kernel_main() {
    const uint32_t n_steps = get_arg_val<uint32_t>(0);
    const uint32_t rank = get_arg_val<uint32_t>(1);
    const uint32_t base = get_arg_val<uint32_t>(2);
#if defined(COMPILE_FOR_BRISC)
    n_rects = get_arg_val<uint32_t>(13);
    const uint32_t row = get_arg_val<uint32_t>(4);
    const uint32_t shared_act = get_arg_val<uint32_t>(3);
    const uint32_t go_addr = shared_act + MR_GO + 16 * row;
    const uint64_t fab = get_noc_addr(get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(6), 0);
    const uint64_t hub0 = get_noc_addr(get_arg_val<uint32_t>(7), get_arg_val<uint32_t>(8), 0);
    constexpr uint32_t gamma_addrs[LAYERS] = {GAMMA_ADDRS};
    const uint32_t done_gru = get_semaphore(SEM_GRU), done_gu = get_semaphore(SEM_GU), done_ids = get_semaphore(SEM_IDS);
    const uint32_t cores_gru = get_arg_val<uint32_t>(9), cores_gu = get_arg_val<uint32_t>(10);
    const uint32_t scratch = base + 16;  // the GO word is 16-byte aligned, and a NoC write keeps the low 4 address bits
    constexpr auto gamma_args = TensorAccessorArgs<0>();
    auto fetch_gamma = [&](uint32_t l) {
        const auto gamma = TensorAccessor(gamma_args, gamma_addrs[l], 4096);  // (1 + w_b) / 4, streamed from DRAM every step like the other fixed weights
        for (uint32_t b = 0; b < 4 * PAIRS; ++b) {
            noc_async_read_page(b, gamma, base + GAMMA_OFF + b * 4096);
        }
    };
    uint32_t total[2] = {0, 0};
    uint32_t x = 0;
    // this row's payload from all four chips (this chip's own copy counts as one arrival)
    auto arrive = [&](uint32_t bytes) {  // bytes 0: the last exchange, one slice packet a chip
        total[x & 1] += (RING - 1) * (bytes ? packets(bytes) : 1) + 1;
        pd_wait_ge(base + ARRIVE_OFF + 64 * (x & 1), total[x & 1]);
        ++x;
    };
    const uint64_t self = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);

    const uint64_t caster = get_noc_addr(get_arg_val<uint32_t>(11), get_arg_val<uint32_t>(12), 0);
    uint32_t events = 0;
    // One event of the step: this row's share (parts x bytes, src_stride apart here, side by side there) and the GO value.
    // mine = false: another hub's event (the union is hub 0's), which every hub still counts.
    auto event = [&](uint32_t src, uint32_t src_stride, uint32_t dst, uint32_t bytes, uint32_t parts, uint32_t value, bool mine = true) {
#ifdef CASTER
        if (mine) {
            for (uint32_t i = 0; i < parts; ++i) {
                noc_async_write(src + i * src_stride, caster | static_cast<uint64_t>(dst + i * bytes), bytes);
            }
            noc_async_writes_flushed();  // the data leaves before the counter, on the same VC
            noc_semaphore_inc(caster | static_cast<uint64_t>(get_semaphore(events & 1)), 1);
        }
#else
        turn_take(row);
        if (mine) {
            for (uint32_t i = 0; i < parts; ++i) {
                mc(src + i * src_stride, dst + i * bytes, bytes);
            }
            mc_go(scratch, go_addr, value);
        }
        turn_pass();
#endif
        ++events;
    };
    static uint32_t seen[128];
    fetch_gamma(0);
    for (uint32_t s = 0; s < n_steps; ++s) {
        pd_wait_ge(base, s + 1);
        volatile tt_l1_ptr uint32_t* stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + STAMP_OFF + 4 * STAMP_WORDS * s);
        uint32_t at = 0;
        auto mark = [&]() { stamp[at++] = static_cast<uint32_t>(pd_clock()); };
        const uint32_t g0 = PH * s;
        const uint32_t x3 = base + X3_OFF + (s & 1) * 4 * X3_STRIDE;
        mark();  // start
        noc_async_read_barrier();
        token();
        for (uint32_t p = 0; p < PAIRS; ++p) {
            const uint32_t reads = PAIRS * s + p + 1;  // gated-residual reads up to and including this one
            cb_wait_front(CB_U, 4);
            event(get_read_ptr(CB_U), 0, shared_act + ACT_U + row * U_ROW, 8192, 1, g0 + 2 * p + 1);
            mark();  // u out
            cb_wait_front(CB_SS, 4);
            invalidate_l1_cache();
            for (uint32_t b = 0; b < 4; ++b) {
                pd_store(base + SS_OFF + 4 * b, pd_load(get_read_ptr(CB_SS) + b * 4096));
            }
            cb_pop_front(CB_SS, 4);
            noc_async_write(base + SS_OFF, fab | static_cast<uint64_t>(base + FX12_OFF + (p * ROWS + row) * X12_STRIDE + X12_SS), 16);
            noc_async_writes_flushed();
            noc_semaphore_inc(fab | static_cast<uint64_t>(get_semaphore(SEM_FAB_GRD)), 1);
            mark();  // sumsq sent
#ifdef X12_PROBE
            arrive(X12_BYTES - X12_PROBE);
#else
            arrive(X12_BYTES);
#endif
            token();
            mark();  // X12
            cb_wait_front(CB_LR, 1);
            event(get_read_ptr(CB_LR), 0, shared_act + ACT_LR + row * LR_ROW, 640, 1, g0 + 2 * p + 2);
            cb_pop_front(CB_LR, 1);
            mark();  // low rank out
            pd_wait_ge(done_gru, cores_gru * reads);
            token();
            mark();  // z gathered
            cb_wait_front(CB_BLK, 1);
            cb_pop_front(CB_U, 4);
            if (p + 1 < PAIRS) {  // the attention block's input is delivered (kept in L1); its output is already there
                noc_async_write(get_read_ptr(CB_BLK), self | static_cast<uint64_t>(base + BLKA_OFF + (s & 1) * 2048), 2048);
                noc_async_write_barrier();
                cb_pop_front(CB_BLK, 1);
                token();
                mark();  // attention block_in out
            }
        }
        event(get_read_ptr(CB_BLK), 0, shared_act + ACT_BLK + row * BLK_ROW, 1280, 1, g0 + PH - 4);
        noc_async_write(get_read_ptr(CB_BLK), fab | static_cast<uint64_t>(base + FX3_OFF + row * X3_STRIDE), 1280);
        noc_async_writes_flushed();
        noc_semaphore_inc(fab | static_cast<uint64_t>(get_semaphore(SEM_FAB_RTR)), 1);
        mark();  // block_in out
        noc_async_write_barrier();
        cb_pop_front(CB_BLK, 1);
        mark();  // block_in delivered
        arrive(X3_BYTES);
        token();
        mark();  // X3
        // the four chips' block_in slices, each at the start of its X3 payload as it landed
        event(x3, X3_STRIDE, shared_act + ACT_H + row * H_ROW, H_ROW / RING, RING, g0 + PH - 3);
        cb_wait_front(CB_LOG, 1);
        mark();  // logits summed
        invalidate_l1_cache();
        uint32_t ids[10];
        const uint32_t* logits = reinterpret_cast<const uint32_t*>(get_read_ptr(CB_LOG));
        pd_store(base + 36, get_read_ptr(CB_LOG));
        pd_store(base + 32, s + 1);  // NCRISC's range
        token();                     // the TRISCs' ranges
        rank_part(logits, RANK_PARTS - 1, base + TOP_OFF, s + 1);
        for (uint32_t q = 0; q + 1 < RANK_PARTS; ++q) {
            pd_wait_ge(base + TOP_OFF + 128 * q + 124, s + 1);
        }
        invalidate_l1_cache();
        merge_top10(base + TOP_OFF, ids);
        for (uint32_t i = 0; i < 10; ++i) {
            pd_store(base + IDS_OFF + 4 * i, ids[i]);
            pd_store(base + SCIN_OFF + 4 * i, logits[ids[i]]);
        }
        pd_store(base + SCIN_OFF + 4 * 16, logits[512]);
        cb_pop_front(CB_LOG, 1);
        token();
        if (row != 0) {
            noc_async_write(base + IDS_OFF, hub0 | static_cast<uint64_t>(base + UIN_OFF + 64 * row), 64);
            noc_async_writes_flushed();
            noc_semaphore_inc(hub0 | static_cast<uint64_t>(get_semaphore(SEM_IDS)), 1);
        } else {
            for (uint32_t i = 0; i < 10; ++i) {
                pd_store(base + UIN_OFF + 4 * i, ids[i]);
            }
            pd_wait_ge(done_ids, (ROWS - 1) * (s + 1));
            invalidate_l1_cache();
            mr_merge(reinterpret_cast<const uint32_t*>(base + UIN_OFF), ROWS, 16, reinterpret_cast<volatile uint32_t*>(base + UOUT_OFF), seen);
            event(base + UOUT_OFF, 0, shared_act + MR_UNION, 256, 1, g0 + PH - 2);
        }
        if (row != 0) {  // the union is hub 0's event
            event(0, 0, 0, 0, 0, 0, false);
        }
        mark();  // ids out
        cb_wait_front(CB_SC, 2);
        invalidate_l1_cache();
        {
            const float* e = reinterpret_cast<const float*>(get_read_ptr(CB_SC));
            float sum = e[0];
            for (uint32_t i = 1; i < 10; ++i) {
                sum += e[i];
            }
            const float inv = 1.0f / sum;
            volatile tt_l1_ptr float* sv = reinterpret_cast<volatile tt_l1_ptr float*>(base + SVEC_OFF);
            for (uint32_t i = 0; i < 11; ++i) {
                const float v = i < 10 ? e[i] * inv : e[1024 + 16];
                for (uint32_t j = 0; j < 160; ++j) {
                    *sv++ = v;
                }
            }
        }
        cb_pop_front(CB_SC, 2);
        pd_wait_ge(done_gu, cores_gu * (s + 1));
        token();
        mark();  // gate|up gathered
        cb_wait_front(CB_HP, 1);
        event(get_read_ptr(CB_HP), 0, shared_act + ACT_HP0 + row * HP_ROW, 2048, 1, g0 + PH - 1);
        cb_wait_front(CB_HP, 2);
        event(get_read_ptr(CB_HP) + 2048, 0, shared_act + ACT_HP1 + row * HP_ROW, 2048, 1, g0 + PH);
        cb_pop_front(CB_HP, 2);
        mark();  // h' out
        arrive(0);
        token();
        if (s + 1 < n_steps) {
            fetch_gamma((s + 1) % LAYERS);
        }
        mark();  // X4
        cb_wait_front(CB_XO, 4);
        mark();  // residual written
        if (s + 2 * LAYERS >= n_steps) {  // keep the last two passes' residuals (one per input) where the host reads them
            const uint32_t keep = ((s / LAYERS) & 1) * LAYERS + s % LAYERS;
            noc_async_write(get_read_ptr(CB_XO), self | static_cast<uint64_t>(base + XOUT_OFF + keep * 8192), 8192);
#if PAIRS == 2
            noc_async_write(get_write_ptr(CB_XM), self | static_cast<uint64_t>(base + XMID_OFF + (s & 1) * 8192), 8192);
#endif
            for (uint32_t i = 0; i < 16; ++i) {
                pd_store(base + KEPT_OFF + keep * 64 + 4 * i, i < 10 ? ids[i] : 0);
            }
            noc_async_write_barrier();
        }
#ifdef CHECK_STEPS
        {  // a checksum of every step's new residual (the 640 values of each branch)
            invalidate_l1_cache();
            uint32_t h = 0;
            for (uint32_t b = 0; b < 4; ++b) {
                const uint32_t* v = reinterpret_cast<const uint32_t*>(get_read_ptr(CB_XO) + b * 2048);
                for (uint32_t i = 0; i < 320; ++i) {
                    h = ((h << 5) | (h >> 27)) ^ v[i];
                }
            }
            pd_store(base + SUMS_OFF + 4 * s, h);
        }
#endif
        cb_pop_front(CB_XO, 4);
        pd_store(base + 4, s + 1);
    }
#else
    for (uint32_t s = 0; s < n_steps; ++s) {
        pd_wait_ge(base + 32, s + 1);
        invalidate_l1_cache();
        rank_part(reinterpret_cast<const uint32_t*>(pd_load(base + 36)), 3, base + TOP_OFF, s + 1);
    }
#endif
    noc_async_full_barrier();
}
