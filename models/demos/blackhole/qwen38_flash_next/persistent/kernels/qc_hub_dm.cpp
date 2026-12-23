// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA stage 1 core, the hub's data movement (see qc_common.h).  BRISC (NOC_1) sequences the launch, sums its chip's
// histograms, runs the forward half of the exchanges, builds the table of blocks for the gather and hands the partial
// sums to the compute kernel.  NCRISC (NOC_0) runs the backward half of the exchanges.
//
// Exchanges, in order: the four rounds' histogram sums (64 bytes a chip), the chips' lists of kept blocks (1,088), then
// the gated attention values (3,072) for the output projection.
// A chip keeps, of the blocks equal to the key, its share in rank order: the chips before it take theirs first.
//
// Stamps: 0 start, 1 scores in, 2-5 the rounds, 6 lists in, 7 lists exchanged, 8 lists out, 9 partial sums in, 10
// gated values out, 11 gated exchanged and out, 12 projection rows in, 13 attention output out; then 24 the key, 25 ties
// left unplaced, 26 blocks kept on the four chips.
//
// FRONT: two exchanges before those (the layer input, 1,280 bytes a chip; the index queries, 256), two more stamps after
// the start (projection rows in; the front's outputs out), and nine more RT args after the rectangles: whether this token
// completes a block, the cache's address, the bank and the byte offset of this token's K|V row, whether this chip owns
// the new block key, the keys' address, its bank, the byte offset of its tile row, the block's row in the tile.
// The key, the ties left and the blocks kept are stamps 24, 25, 26.
//
// CT args: 0 TOK, 1 OUT_CB (gated, two bf16 pages), 2 O2_CB (the attention output, one fp32 page); FRONT: 3 O1_CB (the
//          index query, the K|V row and the block key, a bf16 page each), 4 Q_CB (the six heads' queries, two bf16 pages)
//
// CT args: 0 TOK, 1 OUT_CB
// RT args: 0 rank, 1 hub region, 2 streamers' region, 3 and 4 the arrival counters, 5 cores, 6 K, 7 the tail block, 8 its
//          rows (0: none), 9 n_rects, 10.. n_rects x (x0, y0, x1, y1, dests, loopback); then the fabric connection
#include "qc_common.h"
#include "../../ttnn/fused/gr_fold/kernels/transport_phase.h"
// attention_route (b1/fused_ops/attention_route): this launch shares its program with the route launch, whose semaphores are
// 0..6, so the two DONE counters are QC_SEM0 and QC_SEM0 + 1; and once the attention output tensor is written, HANDOFF_SEM
// on the route hub (HANDOFF_X, HANDOFF_Y) is raised so the route hub can read it.
#ifndef QC_SEM0
#define QC_SEM0 0
#endif
#ifdef HANDOFF_SEM
#include "../b1/unified_kernels/handoff.hpp"
#endif

constexpr uint32_t TOK = get_compile_time_arg_val(0), OUT_CB = get_compile_time_arg_val(1), O2_CB = get_compile_time_arg_val(2);
#ifdef FRONT
constexpr uint32_t O1_CB = get_compile_time_arg_val(3), Q_CB = get_compile_time_arg_val(4);
#ifdef STEP
// STEP: ten RT args after the rectangles instead of nine: the position, the cache's address, the keys' address, the cos
// and the sin table's address, the weight tile's address, bank and byte offset, the input block tensor's address, the
// output tensor's address.  CT arg 5: O3_CB (the attention output as bf16, one page).
constexpr uint32_t O3_CB = get_compile_time_arg_val(5);
constexpr uint32_t XB = 2, FRONT_ARGS = 10;
#else
constexpr uint32_t XB = 2, FRONT_ARGS = 9;
#endif
#else
constexpr uint32_t XB = 0, FRONT_ARGS = 0;
#endif
constexpr uint32_t RING = 4, NX = XB + QC_ROUNDS + 2;

constexpr uint32_t packets(uint32_t bytes) { return (bytes + MAX_PAYLOAD - 1) / MAX_PAYLOAD; }

FORCE_INLINE void send(LineSender& line, uint32_t src, uint32_t bytes, uint32_t sem) {
    if (!line.has_peers) {
        return;
    }
    const uint64_t sem_noc = safe_get_noc_addr(my_x[0], my_y[0], sem, 0);
    for (uint32_t off = 0; off < bytes; off += MAX_PAYLOAD) {
        const uint32_t n = (bytes - off) < MAX_PAYLOAD ? (bytes - off) : MAX_PAYLOAD;
        noc_async_writes_flushed();
        fabric_multicast_noc_fused_unicast_with_atomic_inc(
            &line.connection, line.header, src + off, n,
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{safe_get_noc_addr(my_x[0], my_y[0], src + off, 0), sem_noc, 1, true},
            1, line.range);
    }
}

FORCE_INLINE uint32_t x_src(uint32_t base, uint32_t rank, uint32_t x) {
    if (x < XB) {
        return x == 0 ? base + QH_XIN + rank * 1280 : base + QH_XQ + rank * 256;
    }
    const uint32_t y = x - XB;
    return y < QC_ROUNDS ? base + QH_XH + (4 * y + rank) * 64 : y == QC_ROUNDS ? base + QH_XI + rank * QH_XI_STRIDE : base + QH_XG + rank * 3072;
}
constexpr uint32_t x_bytes(uint32_t x) {
    return x < XB ? (x == 0 ? 1280 : 256) : x - XB < QC_ROUNDS ? 64 : x - XB == QC_ROUNDS ? QH_XI_STRIDE : 3072;
}

#if defined(COMPILE_FOR_BRISC)
static uint32_t n_rects;
constexpr uint32_t RECT0 = 10;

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
#endif

void kernel_main() {
    const uint32_t rank = get_arg_val<uint32_t>(0), base = get_arg_val<uint32_t>(1);
    const uint32_t sems[2] = {get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4)};
    const uint32_t nc_flag = base + QH_NC;
    size_t arg_idx = 10 + 6 * get_arg_val<uint32_t>(9) + FRONT_ARGS;
    LineSender line;
    line.open<RING>(rank, arg_idx);
#if defined(COMPILE_FOR_BRISC)
    const uint32_t sreg = get_arg_val<uint32_t>(2), cores = get_arg_val<uint32_t>(5);
    uint32_t need = get_arg_val<uint32_t>(6);
    n_rects = get_arg_val<uint32_t>(9);
    volatile tt_l1_ptr uint32_t* stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + QH_STAMP);
    uint32_t at = 0;
    auto mark = [&]() { stamp[at++] = static_cast<uint32_t>(pd_clock()); };
    const uint32_t done0 = get_semaphore(QC_SEM0), done1 = get_semaphore(QC_SEM0 + 1);
    const uint32_t scratch = base + QH_SCRATCH, go = sreg + QC_GO;
    uint32_t total[2] = {0, 0}, x = 0;
    auto exchange = [&]() {
        pd_store(nc_flag, x + 1);
        send(line, x_src(base, rank, x), x_bytes(x), sems[x & 1]);
        total[x & 1] += (RING - 1) * packets(x_bytes(x));
        pd_wait_ge(sems[x & 1], total[x & 1]);
        ++x;
    };
    const uint64_t self = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);
    mark();
#ifdef FRONT
    // ---- the front: the layer input to every core, the projection units, the compute kernel's norms and rotations
    const uint32_t fa = 10 + 6 * n_rects;
#ifdef STEP
    // the position: the launch's argument, or (QC_POS_DEVICE) the device position scalar, read with the layer input
    uint32_t position = get_arg_val<uint32_t>(fa);
    const bool pos_device = get_arg_val<uint32_t>(7) == QC_POS_DEVICE;
    if (pos_device) {
        noc_async_read(get_noc_addr_from_bank_id<true>(0, position), base + QH_POS, 4);
    }
    {
        // the layer input from today's block tensor: 20 tiles, a tile's first row is 32 bytes at 0 and 32 at 512
        const uint32_t blk = get_arg_val<uint32_t>(fa + 8), tmp = base + QS_TMP + 512;
        for (uint32_t t = 0; t < 20; ++t) {
            const uint64_t tile = get_noc_addr_from_bank_id<true>(t & 7, blk + (t >> 3) * 2048);
            noc_async_read(tile, tmp + 128 * t, 32);
            noc_async_read(tile + 512, tmp + 128 * t + 64, 32);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* from = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(tmp);
        volatile tt_l1_ptr uint32_t* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + QH_XIN + rank * 1280);
        for (uint32_t h = 0; h < 40; ++h) {
            for (uint32_t w = 0; w < 8; ++w) {
                to[8 * h + w] = from[16 * h + w];
            }
        }
    }
    if (pos_device) {
        position = pd_load(base + QH_POS);  // landed under the barrier above
    }
#endif
    exchange();
    for (uint32_t c = 0; c < RING; ++c) {
        mc(base + QH_XIN + c * 1280, sreg + QC_ACT + c * 1280, 1280);
    }
#ifdef STEP
    if (pos_device) {
        mc_go(scratch, sreg + QC_COMPLETE, (position + 1) >> 2);  // the streamers derive their key rows from it
    }
#endif
    mc_go(scratch, go, QC_GO_PROJ);
#ifdef STEP
    {
        // while the projection runs: this layer's rotation weights, and the table's rows of the position and of its block's start
        noc_async_read(get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(fa + 6), get_arg_val<uint32_t>(fa + 5)) + get_arg_val<uint32_t>(fa + 7), base + QS_W, 4096);
        const uint32_t tmp = base + QS_TMP, p0 = position & ~3u;
        noc_async_read(get_noc_addr_from_bank_id<true>(position & 7, get_arg_val<uint32_t>(fa + 3)) + ((position >> 3) << 7), tmp, 128);
        noc_async_read(get_noc_addr_from_bank_id<true>(position & 7, get_arg_val<uint32_t>(fa + 4)) + ((position >> 3) << 7), tmp + 128, 128);
        noc_async_read(get_noc_addr_from_bank_id<true>(p0 & 7, get_arg_val<uint32_t>(fa + 3)) + ((p0 >> 3) << 7), tmp + 256, 128);
        noc_async_read(get_noc_addr_from_bank_id<true>(p0 & 7, get_arg_val<uint32_t>(fa + 4)) + ((p0 >> 3) << 7), tmp + 384, 128);
        noc_async_read_barrier();
        invalidate_l1_cache();
        // Expand two consecutive BF16 entries from one aligned little-endian load.
        const volatile tt_l1_ptr uint32_t* rows = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(tmp);
        volatile tt_l1_ptr uint32_t* cs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + QS_CS);
#pragma GCC unroll 4
        for (uint32_t i = 0; i < 128; ++i) {
            const uint32_t pair = rows[i];
            cs[2 * i] = pair << 16;
            cs[2 * i + 1] = pair & 0xffff0000u;
        }
    }
#endif
    uint32_t counted = cores;
    pd_wait_ge(done0, counted);  // every core's projection rows are in the slots
    mark();
    cb_reserve_back(TOK, 1);
    cb_push_back(TOK, 1);
    {
#ifdef STEP
        const uint32_t completing = (position & 3) == 3 ? 1 : 0;
#else
        const uint32_t completing = get_arg_val<uint32_t>(fa);
#endif
        cb_wait_front(O1_CB, 2 + completing);
        const uint32_t o1 = get_read_ptr(O1_CB);
        noc_async_write(o1, self | static_cast<uint64_t>(base + QH_XQ + rank * 256), 256);
        noc_async_write_barrier();
        exchange();  // the four index queries
        mc(base + QH_XQ, sreg + QC_QI, 1024);
#ifdef STEP
        // this token's row (V then K) into today's cache (row p is in bank p mod 8); the block key into today's tensor on
        // every chip (block b is row b mod 32 of tile row b / 32, whose four tiles are in four banks)
        noc_async_write(o1 + 2048, get_noc_addr_from_bank_id<true>(position & 7, get_arg_val<uint32_t>(fa + 1)) + ((position >> 3) << 10), 1024);
        if (completing) {
            const uint32_t block = position >> 2, tr = block >> 5, row = block & 31;
            const uint32_t in_tile = ((row >> 4) << 10) + ((row & 15) << 5);
            for (uint32_t t = 0; t < 4; ++t) {
                const uint64_t at = get_noc_addr_from_bank_id<true>(((tr & 1) << 2) + t, get_arg_val<uint32_t>(fa + 2)) + ((tr >> 1) << 11) + in_tile;
                noc_async_write(o1 + 4096 + 64 * t, at, 32);
                noc_async_write(o1 + 4096 + 64 * t + 32, at + 512, 32);
            }
        }
#else
        // this token's row (V then K) into the cache; the block key, on the chip that scores its tile row
        noc_async_write(o1 + 2048, get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(fa + 2), get_arg_val<uint32_t>(fa + 1)) + get_arg_val<uint32_t>(fa + 3), 1024);
        if (completing && get_arg_val<uint32_t>(fa + 4)) {
            const uint64_t at = get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(fa + 6), get_arg_val<uint32_t>(fa + 5)) + get_arg_val<uint32_t>(fa + 7);
            const uint32_t row = get_arg_val<uint32_t>(fa + 8);
            const uint32_t in_tile = ((row >> 4) << 10) + ((row & 15) << 5);  // row r of a bf16 tile: 32 bytes here, 32 at +512
            for (uint32_t t = 0; t < 4; ++t) {
                noc_async_write(o1 + 4096 + 64 * t, at + t * 2048 + in_tile, 32);
                noc_async_write(o1 + 4096 + 64 * t + 32, at + t * 2048 + in_tile + 512, 32);
            }
        }
#endif
        cb_wait_front(Q_CB, 2);
        mc(get_read_ptr(Q_CB), sreg + QC_Q, 3072);
        noc_async_write_barrier();
        cb_pop_front(O1_CB, 2 + completing);
        cb_pop_front(Q_CB, 2);
    }
    mark();
    mc_go(scratch, go, QC_GO_SCORE);
    counted += cores;
#else
    uint32_t counted = cores;
#endif
    pd_wait_ge(done0, counted);  // every core's scores are in its array
    mark();

    // ---- the rounds: 16 bits of the K-th largest key, four at a time, over the four chips
    uint32_t prefix = 0, bstar = 0;
#ifdef STEP
    const bool all_kept = qc_all_kept(position, need);  // every scored slot fits in K (qc_common.h): no rounds
#else
    const bool all_kept = false;
#endif
    if (all_kept) {
        // the key 0 and unlimited quotas keep every complete block, as the rounds would; the rounds' exchanges are passed over
        // here and on NCRISC (nc_skips), on every chip alike (the same position and K)
        volatile tt_l1_ptr uint16_t* quota = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + QH_PARAM + 16);
        for (uint32_t j = 0; j < cores; ++j) {
            quota[j] = 0xFFFFu;
        }
        stamp[25] = 0;
        x += QC_ROUNDS;
        pd_store(nc_flag, x);
        for (uint32_t r = 0; r < QC_ROUNDS; ++r) {
            mark();  // the rounds' stamps, empty
        }
    } else {
    for (uint32_t r = 0; r < QC_ROUNDS; ++r) {
        pd_store(base + QH_PARAM, prefix);
        mc(base + QH_PARAM, sreg + QC_PARAM, 16);
        mc_go(scratch, go, QC_GB + r + 1);
        counted += cores;
        pd_wait_ge(done0, counted);
        invalidate_l1_cache();
        const tt_l1_ptr uint32_t* h = reinterpret_cast<const tt_l1_ptr uint32_t*>(base + QH_HIST + r * QH_CORES * 64);
        // QC_SCORES holds at most 16 rows of 32 scores per streamer.
        // Even with every score in one bin, the low half cannot carry.
        static_assert(QH_CORES * 16u * 32u < 65536u);
        uint32_t pairs[8] = {};
        for (uint32_t j = 0; j < cores; ++j) {
#pragma GCC unroll 8
            for (uint32_t w = 0; w < 8; ++w) {
                pairs[w] += h[16 * j + w];
            }
        }
        for (uint32_t w = 0; w < 8; ++w) {
            const uint32_t dst = base + QH_XH + (4 * r + rank) * 64 + 8 * w;
            pd_store(dst, pairs[w] & 0xffffu);
            pd_store(dst + 4, pairs[w] >> 16);
        }
        exchange();
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* all = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(base + QH_XH + 4 * r * 64);
        uint32_t above = 0;
        bstar = 0;
        for (int32_t b = 15; b >= 0; --b) {
            const uint32_t c = all[b] + all[16 + b] + all[32 + b] + all[48 + b];
            if (above + c >= need) {
                bstar = static_cast<uint32_t>(b);
                break;
            }
            above += c;
        }
        need -= above;
        prefix = (prefix << 4) | bstar;
        mark();
    }

    // ---- the blocks equal to the key: the chips before this one take theirs first, then this chip's cores in order
    {
        const volatile tt_l1_ptr uint32_t* all = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(base + QH_XH + 4 * (QC_ROUNDS - 1) * 64);
        uint32_t before = 0;
        for (uint32_t c = 0; c < rank; ++c) {
            before += all[16 * c + bstar];
        }
        uint32_t take = need > before ? need - before : 0;
        const uint32_t mine = all[16 * rank + bstar];
        take = take < mine ? take : mine;
        const tt_l1_ptr uint16_t* last = reinterpret_cast<const tt_l1_ptr uint16_t*>(base + QH_HIST + (QC_ROUNDS - 1) * QH_CORES * 64);
        volatile tt_l1_ptr uint16_t* quota = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + QH_PARAM + 16);
        for (uint32_t j = 0; j < cores; ++j) {
            const uint32_t equal = last[32 * j + bstar];
            const uint32_t q = equal < take ? equal : take;
            take -= q;
            quota[j] = static_cast<uint16_t>(q);
        }
        stamp[25] = take;
    }
    }
    pd_store(base + QH_PARAM, prefix);
    mc(base + QH_PARAM, sreg + QC_PARAM, 128);
    mc_go(scratch, go, QC_GO_EMIT);
    counted += cores;
    pd_wait_ge(done0, counted);
    mark();

    // ---- this chip's list, the exchange, and the table: every block to a streamer of its bank, in turn
    invalidate_l1_cache();
    {
        volatile tt_l1_ptr uint16_t* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + QH_XI + rank * QH_XI_STRIDE);
        uint32_t n = 0;
        for (uint32_t j = 0; j < cores; ++j) {
            const volatile tt_l1_ptr uint16_t* ids = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(base + QH_IDS + j * QH_XI_STRIDE);
            const uint32_t c = ids[0];
            for (uint32_t i = 0; i < c && n < 543; ++i) {
                out[1 + n++] = ids[1 + i];
            }
        }
        out[0] = static_cast<uint16_t>(n);
    }
    exchange();
    mark();
    invalidate_l1_cache();
    {
        uint32_t kept = 0;
        for (uint32_t c = 0; c < RING; ++c) {
            kept += *reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(base + QH_XI + c * QH_XI_STRIDE);
        }
        stamp[26] = kept;
    }
    // the four lists and the tail block to every core: each takes its own blocks from them
#ifdef STEP
    {
        // the tail block (the count of complete blocks, if the open block has rows) and its rows
        const uint32_t tail_rows = get_arg_val<uint32_t>(8);
        const uint32_t tail_block = pos_device ? (tail_rows ? (position + 1) >> 2 : 0) : get_arg_val<uint32_t>(7);
        pd_store(base + QH_PARAM + 4, tail_block | (tail_rows << 16));
    }
#else
    pd_store(base + QH_PARAM + 4, get_arg_val<uint32_t>(7) | (get_arg_val<uint32_t>(8) << 16));
#endif
    mc(base + QH_PARAM, sreg + QC_PARAM, 16);
    mc(base + QH_XI, sreg + QC_LISTS, RING * QH_XI_STRIDE);
    mc_go(scratch, go, QC_GO_ATTN);
    mark();
#ifdef PD_QSA_MAXSUB
    {
        // the per-head maximum of the scores (qsa_maxsub.py): every core's six maxima arrive in its slot and count on DONE 0; the hub takes the
        // largest a head, rounds it up to bfloat16 (no exponent is then above zero), and multicasts -M as six one-row tiles and a flag
        volatile tt_l1_ptr uint32_t* ms = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + QH_STAMP + 4 * QH_MSTAMP);
        counted += cores;
        ms[0] = 1;       // the phase was entered
        ms[2] = counted;  // the count it waits for
        ms[3] = 0;
        uint32_t seen;
        do {
            seen = pd_load(done0);
            ms[1] = seen;  // DONE 0 as last seen: a hang names the cores that did not report
        } while (static_cast<int32_t>(seen - counted) < 0);
        invalidate_l1_cache();
        float top[6] = {-3.0e38f, -3.0e38f, -3.0e38f, -3.0e38f, -3.0e38f, -3.0e38f};
        for (uint32_t j = 0; j < cores; ++j) {
            const volatile tt_l1_ptr float* m = reinterpret_cast<const volatile tt_l1_ptr float*>(base + QH_MAXS + j * 64);
            for (uint32_t h = 0; h < 6; ++h) {
                if (m[h] > top[h]) {
                    top[h] = m[h];
                }
            }
        }
        volatile tt_l1_ptr uint16_t* tiles = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + QH_SHIFT);
        for (uint32_t h = 0; h < 6; ++h) {
            uint32_t bits = 0u;
            if (top[h] > -1.0e38f) {
                __builtin_memcpy(&bits, &top[h], 4);
            }
            // bfloat16 at or above the maximum: a positive value that loses bits steps up one unit, a negative one truncates toward zero
            if (bits != 0u && !(bits >> 31) && (bits & 0xFFFFu)) {
                bits += 0x10000u;
            }
            for (uint32_t i = 0; i < 32; ++i) {
                tiles[h * 32 + i] = 0;
            }
            tiles[h * 32] = static_cast<uint16_t>((bits >> 16) ^ 0x8000u);  // -M
        }
        mc(base + QH_SHIFT, sreg + QC_Q + QC_SHIFT_TILE * 64, 6 * 64);
        mc_go(scratch, sreg + QC_SHIFT_FLAG, 0x80000001u);
        ms[3] = 1;  // the shift was sent
        mark();
    }
#endif
    pd_wait_ge(done1, cores);  // every core's partial sums are in its slot
    mark();
    cb_reserve_back(TOK, 1);
    cb_push_back(TOK, 1);
    cb_wait_front(OUT_CB, 2);
    noc_async_write(get_read_ptr(OUT_CB), self | static_cast<uint64_t>(base + QH_RES), 4096);
    noc_async_write(get_read_ptr(OUT_CB), self | static_cast<uint64_t>(base + QH_XG + rank * 3072), 3072);
    noc_async_write_barrier();
    cb_pop_front(OUT_CB, 2);
    mark();

    // ---- the output projection: every chip's gated values to every core, the units, the sum of the four partial slabs
    exchange();
    for (uint32_t c = 0; c < RING; ++c) {
        mc(base + QH_XG + c * 3072, sreg + QC_ACT + c * 3072, 3072);
    }
    mc_go(scratch, go, QC_GO_OUT);
    mark();
    counted += cores;
    pd_wait_ge(done0, counted);
    mark();
    cb_reserve_back(TOK, 1);
    cb_push_back(TOK, 1);
    cb_wait_front(O2_CB, 1);
    noc_async_write(get_read_ptr(O2_CB), self | static_cast<uint64_t>(base + QH_OUT), 2560);
#if defined(FRONT) && defined(STEP)
    {
        // the attention output as today's [1,1,1,640] tensor: a tile's first row, 32 bytes at 0 and 32 at 512
        cb_wait_front(O3_CB, 1);
        const uint32_t o3 = get_read_ptr(O3_CB), outt = get_arg_val<uint32_t>(10 + 6 * n_rects + 9);
        for (uint32_t t = 0; t < 20; ++t) {
            const uint64_t tile = get_noc_addr_from_bank_id<true>(t & 7, outt + (t >> 3) * 2048);
            noc_async_write(o3 + 64 * t, tile, 32);
            noc_async_write(o3 + 64 * t + 32, tile + 512, 32);
        }
        noc_async_write_barrier();
        cb_pop_front(O3_CB, 1);
    }
#endif
    noc_async_write_barrier();
    cb_pop_front(O2_CB, 1);
#ifdef HANDOFF_SEM
    pd_blocks::Handoff::Signal<pd_blocks::Handoff::CTArgs<HANDOFF_SEM>, true>{}({HANDOFF_X, HANDOFF_Y});
#endif
    mark();
    stamp[24] = prefix;
    mc_go(scratch, go, 0);  // every core is past its last GO wait: the next launch starts from zero
    pd_store(sems[0], 0);
    pd_store(sems[1], 0);
#else
#ifdef STEP
    // the rounds' exchanges are passed over when every block is kept: BRISC's rule, from the step's position and K
    auto nc_skips = [&](uint32_t x) {
        if (x < XB || x >= XB + QC_ROUNDS) {
            return false;
        }
        uint32_t position = get_arg_val<uint32_t>(10 + 6 * get_arg_val<uint32_t>(9));
        if (get_arg_val<uint32_t>(7) == QC_POS_DEVICE) {  // BRISC's read landed before its first exchange raised nc_flag
            invalidate_l1_cache();
            position = pd_load(base + QH_POS);
        }
        return qc_all_kept(position, get_arg_val<uint32_t>(6));
    };
#else
    auto nc_skips = [](uint32_t) { return false; };
#endif
    for (uint32_t x = 0; x < NX; ++x) {
        pd_wait_ge(nc_flag, x + 1);
        if (nc_skips(x)) {
            continue;
        }
        send(line, x_src(base, rank, x), x_bytes(x), sems[x & 1]);
    }
    pd_store(nc_flag, 0);
#endif
    line.close();
    noc_async_full_barrier();
}
