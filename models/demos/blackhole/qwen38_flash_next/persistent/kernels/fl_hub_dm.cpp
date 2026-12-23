// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Functional layer, the hub's data-movement RISCs (one hub per chip).  BRISC (NOC_1) drives a step: it multicasts each
// activation to the streamers and raises GO (phase p of step s is GO >= PH s + p), waits the phase's DONE counter, runs
// the forward half of the exchanges, merges the router's top-10 (fl_rank.h) and normalises the ten scores
// (soft float), and stamps the wall clock.  NCRISC (NOC_0) runs the backward half of the exchanges and ranks a fifth of the logits.  Counters are
// monotonic; exchange payloads alternate between two parities (ctrl.cpp's scheme).
//
// PAIRS gated-residual pairs a step: 1 = the MLP's; 2 = the attention block's (read, then write with a captured attention
// output that is already in L1), then the MLP's.  Streamer phases, PH = 2 PAIRS + 5: GRD and GRU of each pair, then RTR,
// shared gate|up, expert ids, and the two slabs of h'.
// Mailbox at the region base: 0 release, 1 ack, 2 NCRISC's exchange index, 4 GO scratch, 8 and 9 NCRISC's ranking
// step and the logits' address.  Stamps: STAMP_OFF,
// STAMP_WORDS a step.
//
// RT args: 0 n_steps, 1 rank, 2 region base, 3 act base (streamers), 4 sem parity 0, 5 sem parity 1, 6 (unused),
//          7..11 cores raising DONE in GRD, GRU, RTR, GU, Y, 12 n_rects, 13.. n_rects x (x0, y0, x1, y1, dests,
//          loopback), then the fabric connection args; the
//          layers' gamma DRAM addresses are the defines' GAMMA_ADDRS
//
// ONESHOT: the program is launched once a layer inside today's decode step and runs one step.  Five more RT args follow
// the rectangles: the layer's gamma address, then the DRAM addresses of four of today's tensors (BF16 tiles, interleaved):
// the attention output [1,1,1,640], the attention pair's injection [1,1,1,4], the residual to read [1,4,1,640] (0: the one
// this hub kept in L1 from the launch before) and the residual to write.  Only row 0 of a tile is data: 32 bytes at 0
// and 32 at 512.  A read from DRAM lands only where the destination has the source's low six address bits (measured:
// a piece read to an address 32 past a 64-byte boundary never arrived), so the second pieces go to a staging area and
// BRISC copies them.  Nothing a launch counts with survives it: BRISC zeroes the counters and GO before it returns.
// An injection address of 0 means the launch before left the injection in L1.
//
// TAIL_READ (with ONESHOT): a sixth address, the next layer's attention input [1,1,1,640].  After the residual is written
// the hub runs the NEXT layer's attention GR read on it (the streamers' two tail phases, a fourth exchange in the second
// X12 region), writes the block input to that tensor and keeps the injection in L1 for the next launch.
//
// GDN_OUT (with ONESHOT): the layer's own attention is a GDN layer and the launch starts with its output projection.  The
// "attention tensor" is then today's gated tensor (48 tiles a chip, its own accessor args after gamma's); one more arg, the
// cores that raise the phase's counter (DONE counter 6).  The 1,536 gated values go round the chips in the X3 slots, every
// chip's go to the streamers (the head of the activation region), whose first phase gives 80 partial rows; the compute
// kernel sums them into the attention output.  Every GO value is one later than without it.
//
// GDN_PROJ (with TAIL_READ): two more args, a flag and the cores that raise the projection's counter.  When the flag is
// set the next layer is a GDN layer: the block input is gathered over the chips (the X3 slots again), all 2,560 values
// go to the streamers, and their third tail phase is the fused qkvzab projection, written by them into today's
// projection tensor.  DONE counter 5.
#include "pd_common.h"
// INPUT_SEM (attention_route, gdn_route): the attention output (a GDN layer's gated tensor) is written by other cores in the
// same launch, the QSA hub once or each GDN head core once; wait for INPUT_COUNT handoffs (b1/unified_kernels/handoff.hpp)
// before reading it.  The injection, the residual and gamma are read before the wait; stamp words 31 and 30 are the
// hub's start and the handoffs' arrival.  RUN_STEPS (patch_hub_run.py): several GDN layers as one launch.  READS_SEM (gdn_route's "reads" hold): before that wait, the hub waits for INPUT_COUNT
// counts of the heads' reads being done and sets PREFETCH_SEM on the streamers (stamp word 29).
#ifdef INPUT_SEM
#include "../b1/unified_kernels/handoff.hpp"
#ifndef INPUT_COUNT
#define INPUT_COUNT 1
#endif
#endif
#include "fl_rank.h"
#include "../../ttnn/fused/gr_fold/kernels/transport_phase.h"

constexpr uint32_t RING = 4;
constexpr uint32_t DONE_SEM0 = 0;

struct Exchange {
    uint32_t off, stride, bytes;
};
constexpr uint32_t NX = PAIRS + 2, PH = 2 * PAIRS + 5;
constexpr Exchange X[4] = {  // in step order; each has its own two-parity region
    {X12_OFF, X12_STRIDE, X12_BYTES},
#if PAIRS == 2
    {X12_OFF + 8 * X12_STRIDE, X12_STRIDE, X12_BYTES},
#endif
    {X3_OFF, X3_STRIDE, X3_BYTES},
    {X4_OFF, X4_STRIDE, X4_BYTES},
#if defined(TAIL_READ) && PAIRS == 1
    {X12_OFF + 8 * X12_STRIDE, X12_STRIDE, X12_BYTES},  // the tail read's, after the step's three
#endif
};

constexpr uint32_t packets(uint32_t bytes) { return (bytes + MAX_PAYLOAD - 1) / MAX_PAYLOAD; }

FORCE_INLINE void send(LineSender& line, uint32_t x, uint32_t src, uint32_t bytes, uint32_t sem) {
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

#if defined(COMPILE_FOR_BRISC)
static uint32_t n_rects;
constexpr uint32_t RECT0 = 13;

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

FORCE_INLINE void token() {
    cb_reserve_back(CB_TOK, 1);
    cb_push_back(CB_TOK, 1);
}

// Merge the five ranked ranges (fl_rank.h) into the ten largest, descending; ranges are in index order, so the first
// of equal keys has the lower index.
FORCE_INLINE void merge_top10(uint32_t records, uint32_t* ids) {
#ifdef PD_TAIL_EARLY
    // Keep one cursor per sorted range. Strict comparisons in increasing
    // range order preserve the smaller global index on tied keys.
    static_assert(RANK_PARTS == 5);
    const int32_t* rec = reinterpret_cast<const int32_t*>(records);
    const int32_t* p0 = rec;
    const int32_t* p1 = rec + 32;
    const int32_t* p2 = rec + 64;
    const int32_t* p3 = rec + 96;
    const int32_t* p4 = rec + 128;
#pragma GCC unroll 1
    for (uint32_t j = 0; j < 10; ++j) {
        const int32_t k0 = *p0, k1 = *p1, k2 = *p2, k3 = *p3, k4 = *p4;
        const int32_t* win = k1 > k0 ? p1 : p0;
        int32_t best = k1 > k0 ? k1 : k0;
        if (k2 > best) { win = p2; best = k2; }
        if (k3 > best) { win = p3; best = k3; }
        if (k4 > best) { win = p4; }
        ids[j] = static_cast<uint32_t>(win[10]);
        // Before the last iteration no range can have consumed ten.
        if (win == p0) { ++p0; }
        else if (win == p1) { ++p1; }
        else if (win == p2) { ++p2; }
        else if (win == p3) { ++p3; }
        else { ++p4; }
    }
#else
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
#endif
}
#endif

void kernel_main() {
    const uint32_t n_steps = get_arg_val<uint32_t>(0);
    const uint32_t rank = get_arg_val<uint32_t>(1);
    const uint32_t base = get_arg_val<uint32_t>(2);
    const uint32_t sems[2] = {get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5)};
    const uint32_t nc_flag = base + 8;
#ifdef GDN_OUT
    constexpr uint32_t PRE = 1;
#else
    constexpr uint32_t PRE = 0;
#endif
#if defined(ONESHOT) && defined(GDN_PROJ)
    constexpr uint32_t ONESHOT_ARGS = 8 + PRE;
#elif defined(ONESHOT) && defined(TAIL_READ)
    constexpr uint32_t ONESHOT_ARGS = 6 + PRE;
#elif defined(ONESHOT)
    constexpr uint32_t ONESHOT_ARGS = 5 + PRE;
#else
    constexpr uint32_t ONESHOT_ARGS = 0;
#endif
#ifdef RUN_STEPS
    // RUN_STEPS: one block of ONESHOT arguments a step, in step order, then the fabric's; a step's GO values are G apart
    size_t arg_idx = 13 + 6 * get_arg_val<uint32_t>(12) + ONESHOT_ARGS * n_steps;
    [[maybe_unused]] constexpr uint32_t G = PH + PRE + 3;
#else
    size_t arg_idx = 13 + 6 * get_arg_val<uint32_t>(12) + ONESHOT_ARGS;
    [[maybe_unused]] constexpr uint32_t G = PH;
#endif
    LineSender line;
    line.open<RING>(rank, arg_idx);
#if defined(COMPILE_FOR_BRISC)
    n_rects = get_arg_val<uint32_t>(12);
    const uint32_t act = get_arg_val<uint32_t>(3);
#ifdef ONESHOT
    const uint32_t xa = 13 + 6 * n_rects;
#ifdef RUN_STEPS
    auto gamma_address = [&](uint32_t l) { return get_arg_val<uint32_t>(xa + l * ONESHOT_ARGS); };  // step l's
#else
    const uint32_t gamma_addrs[1] = {get_arg_val<uint32_t>(xa)};
#endif
#else
    constexpr uint32_t gamma_addrs[LAYERS] = {GAMMA_ADDRS};
#endif
    uint32_t done[5], cores[5];
    for (uint32_t p = 0; p < 5; ++p) {
        done[p] = get_semaphore(DONE_SEM0 + p);
        cores[p] = get_arg_val<uint32_t>(7 + p);
    }
    const uint32_t go_addr = act + ACT_GO;
    const uint32_t scratch = base + 16;  // the GO word is 16-byte aligned, and a NoC write keeps the low 4 address bits
    constexpr auto gamma_args = TensorAccessorArgs<0>();
    auto fetch_gamma = [&](uint32_t l) {
#ifdef RUN_STEPS
        const auto gamma = TensorAccessor(gamma_args, gamma_address(l), 4096);
#else
        const auto gamma = TensorAccessor(gamma_args, gamma_addrs[l], 4096);  // (1 + w_b) / 4, streamed from DRAM every step like the other fixed weights
#endif
#ifdef TAIL_READ
        constexpr uint32_t gamma_pages = 4 * PAIRS + 4;  // the next layer's attention pair after this layer's
#else
        constexpr uint32_t gamma_pages = 4 * PAIRS;
#endif
        for (uint32_t b = 0; b < gamma_pages; ++b) {
            noc_async_read_page(b, gamma, base + GAMMA_OFF + b * 4096);
        }
    };
    uint32_t total[2] = {0, 0};
    uint32_t x = 0;
    auto exchange = [&](uint32_t kind, uint32_t s) {
        const uint32_t src = base + X[kind].off + (s & 1) * 4 * X[kind].stride + rank * X[kind].stride;
        pd_store(nc_flag, x + 1);
        send(line, x, src, X[kind].bytes, sems[x & 1]);
        total[x & 1] += (RING - 1) * packets(X[kind].bytes);
        pd_wait_ge(sems[x & 1], total[x & 1]);
        ++x;
    };
    const uint64_t self = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);

#ifdef ONESHOT
    const auto attn_t = TensorAccessor(gamma_args, get_arg_val<uint32_t>(xa + 1), 2048);
    const auto inj_t = TensorAccessor(gamma_args, get_arg_val<uint32_t>(xa + 2), 2048);
    const auto rin_t = TensorAccessor(gamma_args, get_arg_val<uint32_t>(xa + 3), 2048);
    const auto rout_t = TensorAccessor(gamma_args, get_arg_val<uint32_t>(xa + 4), 2048);
    auto read_inputs = [&]() {  // the injection and the residual: they do not depend on the attention output
        if (get_arg_val<uint32_t>(xa + 2)) {
            noc_async_read(inj_t.get_noc_addr(0, 0), base + INJB_OFF, 32);
        }
        if (get_arg_val<uint32_t>(xa + 3)) {
            for (uint32_t t = 0; t < 80; ++t) {  // branch b's tiles are 20 b .. 20 b + 19
                const uint32_t to = base + XIN_OFF + (t / 20) * 2048 + 64 * (t % 20);
                noc_async_read(rin_t.get_noc_addr(t, 0), to, 32);
                noc_async_read(rin_t.get_noc_addr(t, 512), base + STAGE_OFF + 64 * (20 + t), 32);
            }
        }
    };
#ifdef INPUT_SEM
    // The attention output is written by other cores of this launch: what does not depend on it is read first, so that it
    // overlaps their work, and only then the hub waits for their handoffs.  Stamp words 31 and 30 of step 0: the hub's start
    // and the handoffs' arrival (the step's own stamps start at word 0 after this).
    volatile tt_l1_ptr uint32_t* wait_stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + STAMP_OFF);
    wait_stamp[31] = static_cast<uint32_t>(pd_clock());
    read_inputs();
    fetch_gamma(0);
#ifdef READS_SEM
    // gdn_route's "reads" hold: once every head core's reader is done with DRAM, the streamers' weight stream may start beside
    // the heads' compute (their PREFETCH_SEM, set to 1 by multicast; the step's GO values are not touched).
    pd_blocks::Handoff::Wait<pd_blocks::Handoff::CTArgs<READS_SEM>, true>{}({INPUT_COUNT});
    mc_go(base + 48, get_semaphore(PREFETCH_SEM), 1);  // mailbox word 12: the multicast's source, 16-byte aligned like GO's
    wait_stamp[29] = static_cast<uint32_t>(pd_clock());
#endif
    pd_blocks::Handoff::Wait<pd_blocks::Handoff::CTArgs<INPUT_SEM>, true>{}({INPUT_COUNT});
    wait_stamp[30] = static_cast<uint32_t>(pd_clock());
#endif
#ifdef GDN_OUT
    constexpr auto gated_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();
    const auto gated_t = TensorAccessor(gated_args, get_arg_val<uint32_t>(xa + 1), 2048);
    const uint32_t gx = base + X[PAIRS].off;  // the X3 slots (parity 0), free until the router phase
    if (get_arg_val<uint32_t>(xa + 1)) {  // 0: the head cores wrote their rows into this slot before their handoffs (GDN_OUT_HUB)
        for (uint32_t t = 0; t < 48; ++t) {  // gated value j goes to byte 2 j of this chip's slot
            noc_async_read(gated_t.get_noc_addr(t, 0), gx + rank * X3_STRIDE + 64 * t, 32);
            noc_async_read(gated_t.get_noc_addr(t, 512), gx + rank * X3_STRIDE + 64 * t + 32, 32);
        }
    }
    (void)attn_t;
#else
    for (uint32_t t = 0; t < 20; ++t) {  // value j of the attention output goes to byte 2 j of its slab
        noc_async_read(attn_t.get_noc_addr(t, 0), base + ATTN_OFF + 64 * t, 32);
        noc_async_read(attn_t.get_noc_addr(t, 512), base + STAGE_OFF + 64 * t, 32);
    }
#endif
#ifndef INPUT_SEM
    read_inputs();
#endif
#endif
#if !defined(ONESHOT) || !defined(INPUT_SEM)
    fetch_gamma(0);
#endif
    for (uint32_t s = 0; s < n_steps; ++s) {
#ifndef ONESHOT
        pd_wait_ge(base, s + 1);
#endif
        volatile tt_l1_ptr uint32_t* stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + STAMP_OFF + 4 * STAMP_WORDS * s);
        uint32_t at = 0;
        auto mark = [&]() { stamp[at++] = static_cast<uint32_t>(pd_clock()); };
        const uint32_t g0 = G * s + PRE;
        const uint32_t x3 = base + X3_OFF + (s & 1) * 4 * X3_STRIDE;
#ifdef ONESHOT
#ifdef RUN_STEPS
        const uint32_t xs = xa + s * ONESHOT_ARGS;  // this step's ONESHOT arguments
        const uint32_t gxs = base + X[PAIRS].off + (s & 1) * 4 * X3_STRIDE;  // its gated values' X3 slots
        if (s > 0) {  // this step's heads have written their parts; each step's gated tensor is its own
#ifdef READS_SEM
            pd_blocks::Handoff::Wait<pd_blocks::Handoff::CTArgs<READS_SEM>, true>{}({INPUT_COUNT * (s + 1)});
            mc_go(base + 48, get_semaphore(PREFETCH_SEM), s + 1);  // this step's weights may stream
            stamp[29] = static_cast<uint32_t>(pd_clock());
#endif
            pd_blocks::Handoff::Wait<pd_blocks::Handoff::CTArgs<INPUT_SEM>, true>{}({INPUT_COUNT * (s + 1)});
            stamp[30] = static_cast<uint32_t>(pd_clock());
            const auto gated_s = TensorAccessor(gated_args, get_arg_val<uint32_t>(xs + 1), 2048);
            for (uint32_t t = 0; t < 48; ++t) {
                noc_async_read(gated_s.get_noc_addr(t, 0), gxs + rank * X3_STRIDE + 64 * t, 32);
                noc_async_read(gated_s.get_noc_addr(t, 512), gxs + rank * X3_STRIDE + 64 * t + 32, 32);
            }
        }
#else
        const uint32_t xs = xa;
#endif
#endif
        mark();  // start
        noc_async_read_barrier();
#ifdef ONESHOT
        invalidate_l1_cache();
        {
            auto half = [](uint32_t from, uint32_t to) {  // 32 bytes
                for (uint32_t i = 0; i < 8; ++i) {
                    pd_store(to + 4 * i, *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(from + 4 * i));
                }
            };
#ifndef GDN_OUT
            for (uint32_t t = 0; t < 20; ++t) {
                half(base + STAGE_OFF + 64 * t, base + ATTN_OFF + 64 * t + 32);
            }
#endif
            if (get_arg_val<uint32_t>(xs + 3)) {
                for (uint32_t t = 0; t < 80; ++t) {
                    half(base + STAGE_OFF + 64 * (20 + t), base + XIN_OFF + (t / 20) * 2048 + 64 * (t % 20) + 32);
                }
            }
        }
        for (uint32_t b = 0; b < 4 && get_arg_val<uint32_t>(xs + 2); ++b) {  // BF16 is the top half of FP32
            pd_store(base + INJA_OFF + 4 * b, static_cast<uint32_t>(reinterpret_cast<volatile uint16_t*>(base + INJB_OFF)[b]) << 16);
        }
#endif
#ifdef GDN_OUT
        exchange(PAIRS, s);  // every chip's gated values
#ifdef RUN_STEPS
        for (uint32_t c = 0; c < RING; ++c) {
            mc(gxs + c * X3_STRIDE, act + ACT_U + c * 3072, 3072);
        }
        mc_go(scratch, go_addr, G * s + 1);
        pd_wait_ge(get_semaphore(DONE_SEM0 + 6), get_arg_val<uint32_t>(xs + ONESHOT_ARGS - 1) * (s + 1));  // the partial rows are in
#else
        for (uint32_t c = 0; c < RING; ++c) {
            mc(gx + c * X3_STRIDE, act + ACT_U + c * 3072, 3072);
        }
        mc_go(scratch, go_addr, PH * s + 1);
        pd_wait_ge(get_semaphore(DONE_SEM0 + 6), get_arg_val<uint32_t>(xa + ONESHOT_ARGS - 1));  // the partial rows are in
#endif
#ifdef CHECK_STEPS
        // A checked build keeps the attention output for the host: the four partial slabs summed in soft float, as fp32 at
        // the attention slab's place (not used with GDN_OUT).  The partial rows themselves are overwritten later in the step.
        invalidate_l1_cache();
        for (uint32_t i = 0; i < 640; ++i) {
            float v = 0.0f;
            for (uint32_t c = 0; c < 4; ++c) {
                v += *reinterpret_cast<volatile float*>(base + OUTP_OFF + c * 4096 + 4 * i);
            }
            *reinterpret_cast<volatile float*>(base + ATTN_OFF + 4 * i) = v;
        }
#endif
#endif
        token();
        for (uint32_t p = 0; p < PAIRS; ++p) {
            const uint32_t x12 = base + X[p].off + (s & 1) * 4 * X12_STRIDE;
#ifdef RUN_STEPS
            const uint32_t reads = (PAIRS + 1) * s + p + 1;  // gated-residual reads up to and including this one, the tails' too
#else
            const uint32_t reads = PAIRS * s + p + 1;  // gated-residual reads up to and including this one
#endif
            cb_wait_front(CB_U, 4);
            mc(get_read_ptr(CB_U), act + ACT_U, 8192);
            mc_go(scratch, go_addr, g0 + 2 * p + 1);
            mark();  // u out
            cb_wait_front(CB_SS, 4);
            invalidate_l1_cache();
            for (uint32_t b = 0; b < 4; ++b) {
                pd_store(x12 + rank * X12_STRIDE + X12_SS + 4 * b, pd_load(get_read_ptr(CB_SS) + b * 4096));
            }
            cb_pop_front(CB_SS, 4);
            pd_wait_ge(done[0], cores[0] * reads);
            mark();  // GRD gathered
            exchange(p, s);
            token();
            mark();  // X12
            cb_wait_front(CB_LR, 1);
            mc(get_read_ptr(CB_LR), act + ACT_LR, 640);
            mc_go(scratch, go_addr, g0 + 2 * p + 2);
            cb_pop_front(CB_LR, 1);
            mark();  // low rank out
            pd_wait_ge(done[1], cores[1] * reads);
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
        mc(get_read_ptr(CB_BLK), act + ACT_BLK, 1280);
        noc_async_write(get_read_ptr(CB_BLK), self | static_cast<uint64_t>(x3 + rank * X3_STRIDE), 1280);
        mc_go(scratch, go_addr, g0 + PH - 4);
        mark();  // block_in out
        pd_wait_ge(done[2], cores[2] * (s + 1));
        noc_async_write_barrier();
        cb_pop_front(CB_BLK, 1);
        mark();  // router partials gathered
        exchange(PAIRS, s);
        token();
        mark();  // X3
        for (uint32_t c = 0; c < RING; ++c) {
            mc(x3 + c * X3_STRIDE, act + ACT_H + c * 1280, 1280);
        }
        mc_go(scratch, go_addr, g0 + PH - 3);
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
        mc(base + IDS_OFF, act + ACT_IDS, 64);
        mc_go(scratch, go_addr, g0 + PH - 2);
        token();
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
        pd_wait_ge(done[3], cores[3] * (s + 1));
        token();
        mark();  // gate|up gathered
        cb_wait_front(CB_HP, 1);
        mc(get_read_ptr(CB_HP), act + ACT_HP, 2048);
        mc_go(scratch, go_addr, g0 + PH - 1);
        cb_wait_front(CB_HP, 2);
        mc(get_read_ptr(CB_HP) + 2048, act + ACT_HP + 2048, 2048);
        mc_go(scratch, go_addr, g0 + PH);
        cb_pop_front(CB_HP, 2);
        mark();  // h' out
        pd_wait_ge(done[4], cores[4] * (s + 1));
        mark();  // y gathered
        exchange(PAIRS + 1, s);
        token();
#ifndef RUN_STEPS
        if (s + 1 < n_steps) {
            fetch_gamma((s + 1) % LAYERS);
        }
#endif
        mark();  // X4
        cb_wait_front(CB_XO, 4);
        mark();  // residual written
        if (s + 2 * LAYERS >= n_steps) {  // keep the last two passes' residuals (one per input) where the host reads them
            const uint32_t keep = ((s / LAYERS) & 1) * LAYERS + s % LAYERS;
            noc_async_write(get_read_ptr(CB_XO), self | static_cast<uint64_t>(base + XOUT_OFF + keep * 8192), 8192);
#if PAIRS == 2 || defined(ONESHOT)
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
#ifdef ONESHOT
        // the new residual: kept here for the next launch, and row 0 of the residual tensor's 80 tiles
        noc_async_write(get_read_ptr(CB_XO), self | static_cast<uint64_t>(base + XIN_OFF), 8192);
        if (get_arg_val<uint32_t>(xs + 4)) {
            const auto rout_x = TensorAccessor(gamma_args, get_arg_val<uint32_t>(xs + 4), 2048);  // this step's
            for (uint32_t t = 0; t < 80; ++t) {
                const uint32_t from = get_read_ptr(CB_XO) + (t / 20) * 2048 + 64 * (t % 20);
                noc_async_write(from, rout_x.get_noc_addr(t, 0), 32);
                noc_async_write(from + 32, rout_x.get_noc_addr(t, 512), 32);
            }
        }
        (void)rout_t;
        noc_async_write_barrier();
#ifdef TAIL_READ
        if (get_arg_val<uint32_t>(xs + 5)) {  // the next layer's attention GR read, on the residual just written
            const auto blk_t = TensorAccessor(gamma_args, get_arg_val<uint32_t>(xs + 5), 2048);
#ifdef RUN_STEPS
            const uint32_t x12 = base + X[PAIRS + 2].off + (s & 1) * 4 * X12_STRIDE;
#else
            const uint32_t x12 = base + X[PAIRS + 2].off;
#endif
            token();
            cb_wait_front(CB_U, 4);
            mc(get_read_ptr(CB_U), act + ACT_U, 8192);
            mc_go(scratch, go_addr, g0 + PH + 1);
            cb_wait_front(CB_SS, 4);
            invalidate_l1_cache();
            for (uint32_t b = 0; b < 4; ++b) {
                pd_store(x12 + rank * X12_STRIDE + X12_SS + 4 * b, pd_load(get_read_ptr(CB_SS) + b * 4096));
            }
            cb_pop_front(CB_SS, 4);
#ifdef RUN_STEPS
            pd_wait_ge(done[0], cores[0] * (PAIRS + 1) * (s + 1));
#else
            pd_wait_ge(done[0], cores[0] * 2);
#endif
            exchange(PAIRS + 2, s);
            token();
            mark();  // tail X12
            cb_wait_front(CB_LR, 1);
            mc(get_read_ptr(CB_LR), act + ACT_LR, 640);
            mc_go(scratch, go_addr, g0 + PH + 2);
            cb_pop_front(CB_LR, 1);
#ifdef RUN_STEPS
            pd_wait_ge(done[1], cores[1] * (PAIRS + 1) * (s + 1));
#else
            pd_wait_ge(done[1], cores[1] * 2);
#endif
            token();
            cb_wait_front(CB_BLK, 1);
            cb_pop_front(CB_U, 4);
#ifdef GDN_PROJ
            // the next layer is a GDN layer: its fused qkvzab projection starts first; the block's DRAM copy and the injection
            // stores below (read only by later launches and by the QSA hub's signal) are written while the streamers compute
            if (get_arg_val<uint32_t>(xs + 6)) {
#ifdef RUN_STEPS
                const uint32_t x3t = base + X[PAIRS].off + (s & 1) * 4 * X3_STRIDE;  // the X3 slots of this step's parity
#else
                const uint32_t x3t = base + X[PAIRS].off;  // the X3 slots (parity 0), free since the router phase
#endif
                noc_async_write(get_read_ptr(CB_BLK), self | static_cast<uint64_t>(x3t + rank * X3_STRIDE), 1280);
                noc_async_write_barrier();
                exchange(PAIRS, s);
                for (uint32_t c = 0; c < RING; ++c) {
                    mc(x3t + c * X3_STRIDE, act + ACT_H + c * 1280, 1280);
                }
                mc_go(scratch, go_addr, g0 + PH + 3);
            }
#endif
            for (uint32_t t = 0; t < 20; ++t) {
                noc_async_write(get_read_ptr(CB_BLK) + 64 * t, blk_t.get_noc_addr(t, 0), 32);
                noc_async_write(get_read_ptr(CB_BLK) + 64 * t + 32, blk_t.get_noc_addr(t, 512), 32);
            }
            cb_wait_front(CB_INJ, 1);
            invalidate_l1_cache();
            for (uint32_t b = 0; b < 4; ++b) {  // FP32 already: the next launch's write takes them as they are
                pd_store(base + INJA_OFF + 4 * b, pd_load(get_read_ptr(CB_INJ) + 4 * (320 + b)));
            }
            noc_async_write_barrier();
#ifdef GDN_PROJ
            if (get_arg_val<uint32_t>(xs + 6)) {  // the projection's DONE
#ifdef RUN_STEPS
                pd_wait_ge(get_semaphore(DONE_SEM0 + 5), get_arg_val<uint32_t>(xs + 7) * (s + 1));
                if (s + 1 < n_steps) {  // the next step's heads may read it (the streamers' writes are acknowledged)
                    mc_go(base + 48, get_semaphore(PROJ_SEM), s + 1);
                    stamp[28] = static_cast<uint32_t>(pd_clock());
                }
#else
                pd_wait_ge(get_semaphore(DONE_SEM0 + 5), get_arg_val<uint32_t>(xa + 7));
#endif
                mark();  // projection written
            }
#endif
            cb_pop_front(CB_BLK, 1);
#ifndef RUN_STEPS
            cb_pop_front(CB_INJ, 1);
#endif
            mark();  // tail block_in out
        }
#endif
#endif
#ifdef RUN_STEPS
        if (s + 1 < n_steps) {  // after the tail read, which still used this step's pages 4-7
            fetch_gamma(s + 1);
        }
#endif
        cb_pop_front(CB_XO, 4);
        pd_store(base + 4, s + 1);
    }
#ifdef ONESHOT
    mc_go(scratch, go_addr, 0);  // every streamer is past its last GO wait: the next launch starts from zero
    for (uint32_t q = 0; q < RANK_PARTS; ++q) {
        pd_store(base + TOP_OFF + 128 * q + 124, 0);
    }
#endif
    pd_store(sems[0], 0);
    pd_store(sems[1], 0);
#else
#if defined(ONESHOT) && defined(GDN_PROJ)
    // the output projection's gather (the X3 slots), the step's exchanges, the tail read's (the second X12 region), then
    // the projection's gather (the X3 slots again)
    const uint32_t xb = 13 + 6 * get_arg_val<uint32_t>(12);
    const uint32_t nx = PRE + NX + (get_arg_val<uint32_t>(xb + 5) ? 1 : 0) + (get_arg_val<uint32_t>(xb + 6) ? 1 : 0);
#elif defined(ONESHOT) && defined(TAIL_READ)
    const uint32_t nx = PRE + NX + (get_arg_val<uint32_t>(13 + 6 * get_arg_val<uint32_t>(12) + 5) ? 1 : 0);
#else
    constexpr uint32_t nx = PRE + NX;
#endif
    for (uint32_t x = 0; x < nx * n_steps; ++x) {
#if defined(ONESHOT) && (defined(GDN_PROJ) || defined(GDN_OUT))
        const uint32_t slot = x % nx, s = x / nx;
        const uint32_t kind = slot < PRE ? PAIRS : slot - PRE <= PAIRS + 2 ? slot - PRE : PAIRS;
#else
        const uint32_t kind = x % nx, s = x / nx;
#endif
        if (kind == PAIRS + 1) {  // between X3 and X4: this RISC's range of the logits
            pd_wait_ge(base + 32, s + 1);
            invalidate_l1_cache();
            rank_part(reinterpret_cast<const uint32_t*>(pd_load(base + 36)), 3, base + TOP_OFF, s + 1);
#if defined(ONESHOT) && !defined(RUN_STEPS)
            pd_store(base + 32, 0);  // this RISC is the word's only reader
#endif
        }
        pd_wait_ge(nc_flag, x + 1);
        const uint32_t src = base + X[kind].off + (s & 1) * 4 * X[kind].stride + rank * X[kind].stride;
        send(line, x, src, X[kind].bytes, sems[x & 1]);
    }
#ifdef ONESHOT
    pd_store(nc_flag, 0);  // after the last exchange this RISC waited for
#endif
#ifdef RUN_STEPS
    pd_store(base + 32, 0);  // after the last step's ranking
#endif
#endif
    line.close();
    noc_async_full_barrier();
}
