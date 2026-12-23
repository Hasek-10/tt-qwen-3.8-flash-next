// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QsaRowsHub: the QSA hub of a launch at R rows (qsa_rows.hpp), one core a chip, the one-row launch's second hub core.  It runs
// the one-row hub's work (QsaHub, qsa_hub.hpp) for R rows at once where the rows can share it and row by row where they cannot:
//   * the layer input of the R rows is read and exchanged in one exchange, and multicast to the streamers, which run the
//     projections at R rows;
//   * the norms and rotations run a row at a time on the hub's compute, each on its own front window (the one-row launch's
//     slots, at H_WIN0 + r WIN), with the one-row compute's front(); before row r's, row r's raw index key goes into the
//     launch's scratch ring (H_SCR).  Row r's cache row and (when it completes a block) block key go to DRAM, its queries to
//     the streamers; the R rows' index queries are exchanged in one exchange;
//   * the scoring is shared (the streamers read the key tile rows once); each round of the selection carries the R rows'
//     histograms in one exchange, and decides each row on its own (a row that keeps every block takes key 0 and unlimited quotas,
//     as the one-row launch does); the rounds are passed over only when every row keeps every block;
//   * the emit gives R lists a core, exchanged in one exchange and multicast as they are.  With agg, R aggregators (one a row,
//     QsaRowsAgg) sum each round's counts and merge the lists, a row each at once, into the hub's pieces of the exchanges;
//   * the attention runs a row at a time: row r's partial sums go to PART, the compute sums and gates them (the one-row sums,
//     with row r's gate slabs), and the hub raises the streamers' PFREE to r + 1 once the compute is past PART, so row r + 1's
//     partial sums may come in.  With the split (SPLIT 2, qsa_rows.hpp) the even rows come from the streamers (set A) into
//     PART and the odd rows from set B into PART_B, each set paced by its own PFREE word and counted by its own semaphore, so
//     one set's product runs while the hub takes the other set's row;
//   * the R rows' gated values go out in one exchange (with xg, a row's as soon as it is gated, while the streamers send the
//     next row), the output projection runs at R rows, and the compute sums each row's four slabs; row r's output goes to row
//     r of the output tensor (a tile row of R rows, today's [1, 1, R, 2560] form) when one is given, and with the handoff to
//     route hub r of the rows program, whose handoff semaphore it then raises (ROWS_PROGRAM.md 2.2).  Before the first
//     handoff the hub multicasts zero to the words it is given (the route's GO words, which S overwrites on the other cores).
// The DONE counters are the launch's semaphores (sem0 and sem0 + 1, and set B's DONE_B_SEM); the exchange counters are the one-row
// launch's.  BRISC stamps the phases at QH_STAMP (qsa_rows::T_*).
//
// With union, the region is the rows program's (qsa_rows.hpp, U_*): PART is a buffer of this core (PA_CB), whose address goes to
// S_PA with the attention's pacing words; the windows, landing area and scratch ring sit below the broadcast span and the rings
// at the one-row hub's offset; the projections write the launch's raw keys at U_RAW, and the hub copies them to the layer's page
// of the RAW tensor for the commit.
//
// Compile-time arguments: positional, the one-row hub's (BRISC and NCRISC: TOK, OUT_CB, O2_CB, O1_CB, Q_CB, O3_CB; TRISC: the
// 24 of qc_hub_compute.cpp); named (DmCTArgs): rows, sem0, split, deep, agg, xg, union, agg_sem, handoff_sem, cuts;
// (ComputeCTArgs): rows, split, deep, union, cuts.  Defines: FRONT, STEP, MAX_PAYLOAD.
//
// Runtime arguments, data-movement RISCs: 0 rank, 1 hub region, 2 streamers' region, 3 and 4 the exchange counters, 5 cores,
// 6 K, 7 n_rects, 8.. n_rects x (x0, y0, x1, y1, dests, loopback); then ARGS words: 0 the position scalar's address, 1 the
// cache, 2 the keys, 3 the cos and 4 the sin table, 5 the rotation weights' address, 6 their bank, 7 their byte offset, 8 the
// input tensor, 9 the output tensor (0: none), 10 the layer's index q, 11 the RAW tensor (union), 12 the rows handed to route
// hubs (0: none, else R), 13 the row's address on a route hub (ATTN; op.py requires one), 14 STAGE (each
// tile's second 16 values; with CUT_OUT, 0 sends the row in one write at ATTN), 15.. R_MAX x (noc x, noc y) the route hubs,
// then the count of words to zero and ZERO_MAX addresses; then the fabric connection's.  TRISC: 0 region base, 1 cores, 2 P
// mod 4.
#pragma once

#include "qsa_hub.hpp"
#include "qsa_rows.hpp"

namespace pd_blocks {

#if defined(COMPILE_FOR_TRISC)
// CUT_PHASED (qsa_rows.hpp): the hub's front() in two halves.  Each vector goes through front()'s operations with front()'s
// arguments: its square (a mul_tiles into a Dest tile of its own), the reduction of that tile, mean_eps (front()'s eps for its
// count of values) and the rsqrt of that tile, then its rotation with its own scale.  So its values do not depend on which
// other vectors share an acquire or a CB run with it.  The first half packs the index query into O1, then the block key when
// the row completes a block; the second packs the cache row into O1 and the six query rows into Q's two tiles.
namespace qsa_rows_front {
using namespace qsa_hub_compute;

// CUT_TTRACE (qsa_rows.hpp): each thread writes the last point it passed (row | point) into its own word at `at`; run() sets
// `at` and, at each half, `row` (the half times 4096 plus the row times 256).  Without the bit a point is no code.
template <bool TT>
struct Where {
    static inline uint32_t at = 0, row = 0;
    static FORCE_INLINE void passed(uint32_t point) {
        if constexpr (TT) {
            UNPACK((reinterpret_cast<volatile uint32_t*>(at)[0] = row | point));
            MATH((reinterpret_cast<volatile uint32_t*>(at)[1] = row | point));
            PACK((reinterpret_cast<volatile uint32_t*>(at)[2] = row | point));
        }
    }
};

// Before the math and pack threads' first scalar() of a half.  A thread's Tensix instructions go to the Tensix as stores, and
// the mailbox read in scalar() is a load that blocks until the unpacker writes the mailbox; that load can pass the thread's
// last pushes and then hold them back.  The unpacker writes the mailbox only once it sees RC's pages, and the pack thread's
// push of those pages is among the pushes held back, so the three threads wait on each other: the unpacker in
// cb_wait_front(RC), the math and pack threads in the mailbox read, RC's count short by the emit's pages and every Tensix
// queue empty, on each chip that stops.  tensix_sync() is a store and a load to the thread's PC buffer that returns once the
// thread's earlier instructions are in and done, so the mailbox read after it holds nothing back.  It costs nothing the threads
// do not wait for anyway: the unpacker writes the mailbox only after the pack thread's push has run.
static FORCE_INLINE void pushes_in() {
    MATH((ckernel::tensix_sync()));
    PACK((ckernel::tensix_sync()));
}

template <bool TT = false>
static void __attribute__((noinline)) front_a(uint32_t base, uint32_t completing, uint32_t ring) {
    using W = Where<TT>;
    const uint32_t slots = base + SLOTS, ab = base + AB;
    uint32_t m_base = 0, ss_base = 0;
    // ---- the block's mean raw key and its swapped copy (front()'s)
    if (completing) {
        for (uint32_t swapped = 0; swapped < 2; ++swapped) {
            from_f();
            tile_regs_acquire();
            load_f(ring, 1);
            sigmoid_tile_init();
            if (swapped) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(qa::mean_ring<16, 2>, 0, VectorMode::None)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(qa::mean_ring<0, 4>, 0, VectorMode::None)));
            }
            to_pack();
            emit(0, M_CB);
            tile_regs_release();
        }
        cb_wait_front(M_CB, 2);
        W::passed(qsa_rows::WP_MEAN);
    }
    UNPACK((m_base = get_local_cb_interface(M_CB).fifo_rd_ptr << 4));

    // ---- the squares of the index query and (completing) the mean, a tile each
    const uint32_t n = completing ? 2 : 1;
    reconfig_data_format(VG, VH);
    mul_init(VG, VH);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t at = i == 0 ? slots + S_IQ * 4096 : m_base;
        tile_regs_acquire();
        view(VG, at);
        view(VH, at);
        mul_tiles(VG, VH, 0, 0, 0);
        to_pack();
        emit(0, X2_CB, 1);
        tile_regs_release();
    }
    W::passed(qsa_rows::WP_SQUARES);
    cb_wait_front(X2_CB, n);
    W::passed(qsa_rows::WP_SQ_IN);
    view(VB, base + ONES);
    reconfig_data_format(X2_CB, VB);
    pack_reconfig_data_format(SS_CB);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(X2_CB, VB, SS_CB);
    for (uint32_t i = 0; i < n; ++i) {
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(X2_CB, VB, i, 0, 0);
        to_pack();
        cb_reserve_back(SS_CB, 1);
        pack_tile(0, SS_CB);
        cb_push_back(SS_CB, 1);
        tile_regs_release();
    }
    reduce_uninit();
    cb_pop_front(X2_CB, n);
    W::passed(qsa_rows::WP_SUMS);
    cb_wait_front(SS_CB, n);
    W::passed(qsa_rows::WP_SUMS_IN);
    UNPACK((ss_base = get_local_cb_interface(SS_CB).fifo_rd_ptr << 4));

    // ---- the scales: both vectors have 128 values (front()'s eps for its vectors 0 and 8)
    from_f();
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        load_f(ss_base + i * 4096, i);
    }
    rsqrt_tile_init();
    for (uint32_t i = 0; i < n; ++i) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(qa::mean_eps<0x3C000000>, i, VectorMode::None)));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::calculate_rsqrt<false, 2, true, false, false>, i, VectorMode::None)));
    }
    to_pack();
    emit(0, RC_CB, n);
    tile_regs_release();
    W::passed(qsa_rows::WP_SCALES);
    cb_wait_front(RC_CB, n);
    W::passed(qsa_rows::WP_SC_IN);
    pushes_in();
    const uint32_t r_iq = scalar(RC_CB, 0);
    W::passed(qsa_rows::WP_SCALAR);
    const uint32_t r_bk = completing ? scalar(RC_CB, 1) : 0;
    if constexpr (TT) {
        if (completing) {
            W::passed(qsa_rows::WP_SCALAR + 1);
        }
    }
    cb_pop_front(SS_CB, n);

    // ---- the index query: four vectors (front()'s)
    from_f();
    tile_regs_acquire();
    load_f(slots + S_IQ * 4096, 1);
    load_f(base + SS_OFF + SS_IQ * 256, 2);
    load_f(ab, 3);
    load_f(base + CS_OFF, 4);
    sigmoid_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate_cs<0, qa::T, 2 * qa::T, 3 * qa::T + WA_IQ, 3 * qa::T + WB_IQ, 4 * qa::T, 4>, 0, VectorMode::None, r_iq)));
    to_pack();
    emit(0, O1_CB);
    tile_regs_release();
    W::passed(qsa_rows::WP_O1);

    // ---- the block key (front()'s)
    if (completing) {
        from_f();
        tile_regs_acquire();
        load_f(m_base, 1);
        load_f(m_base + 4096, 2);
        load_f(ab, 3);
        load_f(base + CS_OFF + 512, 4);
        sigmoid_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate_cs<0, qa::T, 2 * qa::T, 3 * qa::T + WA_BK, 3 * qa::T + WB_BK, 4 * qa::T, 4>, 0, VectorMode::None, r_bk)));
        to_pack();
        emit(0, O1_CB);
        tile_regs_release();
        cb_pop_front(M_CB, 2);
        W::passed(qsa_rows::WP_KEY);
    }
    cb_pop_front(RC_CB, n);
    W::passed(qsa_rows::WP_END);
}

template <bool TT = false>
static void __attribute__((noinline)) front_b(uint32_t base) {
    using W = Where<TT>;
    const uint32_t slots = base + SLOTS, ab = base + AB;
    uint32_t ss_base = 0;
    constexpr uint32_t n = 7;  // K, then Q0 .. Q5: front()'s vectors 1 .. 7

    // ---- the squares, a Dest tile each
    reconfig_data_format(VG, VH);
    mul_init(VG, VH);
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t at = slots + (i == 0 ? S_K : S_Q + i - 1) * 4096;
        view(VG, at);
        view(VH, at);
        mul_tiles(VG, VH, 0, 0, i);
    }
    to_pack();
    emit(0, X2_CB, n);
    tile_regs_release();
    W::passed(qsa_rows::WP_SQUARES);
    cb_wait_front(X2_CB, n);
    W::passed(qsa_rows::WP_SQ_IN);
    view(VB, base + ONES);
    reconfig_data_format(X2_CB, VB);
    pack_reconfig_data_format(SS_CB);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(X2_CB, VB, SS_CB);
    for (uint32_t i = 0; i < n; ++i) {
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(X2_CB, VB, i, 0, 0);
        to_pack();
        cb_reserve_back(SS_CB, 1);
        pack_tile(0, SS_CB);
        cb_push_back(SS_CB, 1);
        tile_regs_release();
    }
    reduce_uninit();
    cb_pop_front(X2_CB, n);
    W::passed(qsa_rows::WP_SUMS);
    cb_wait_front(SS_CB, n);
    W::passed(qsa_rows::WP_SUMS_IN);
    UNPACK((ss_base = get_local_cb_interface(SS_CB).fifo_rd_ptr << 4));

    // ---- the scales: 256 values each (front()'s eps for its vectors 1 .. 7)
    from_f();
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        load_f(ss_base + i * 4096, i);
    }
    rsqrt_tile_init();
    for (uint32_t i = 0; i < n; ++i) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(qa::mean_eps<0x3B800000>, i, VectorMode::None)));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::calculate_rsqrt<false, 2, true, false, false>, i, VectorMode::None)));
    }
    to_pack();
    emit(0, RC_CB, n);
    tile_regs_release();
    W::passed(qsa_rows::WP_SCALES);
    cb_wait_front(RC_CB, n);
    W::passed(qsa_rows::WP_SC_IN);
    pushes_in();
    uint32_t r[n] = {0};
    for (uint32_t i = 0; i < n; ++i) {
        r[i] = scalar(RC_CB, i);
        W::passed(qsa_rows::WP_SCALAR + i);
    }
    cb_pop_front(SS_CB, n);

    // ---- the cache row: V in vectors 0..7, the key (vectors 8..15 of its slot and slabs) normed and rotated after it (front()'s)
    from_f();
    tile_regs_acquire();
    load_f(slots + S_K * 4096, 1);
    load_f(base + SS_OFF + SS_K * 256, 2);
    load_f(ab, 3);
    load_f(base + CS_OFF, 4);
    load_f(slots + S_V * 4096, 5);
    sigmoid_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate_cs<8, qa::T + 8, 2 * qa::T, 3 * qa::T + WA_K, 3 * qa::T + WB_K, 4 * qa::T, 8>, 0, VectorMode::None, r[0])));
    MATH((_llk_math_eltwise_unary_sfpu_params_(qa::copy<0, 5 * qa::T, 8>, 0, VectorMode::None)));
    to_pack();
    emit(0, O1_CB);
    tile_regs_release();
    W::passed(qsa_rows::WP_O1);

    // ---- the six query rows: heads 0..3 in the first tile (a face each), 4 and 5 in the second (front()'s)
    from_f();
    tile_regs_acquire();
    load_f(ab, 4);
    load_f(base + CS_OFF, 5);
    sigmoid_tile_init();
    for (uint32_t h = 0; h < 6; ++h) {
        load_f(slots + (S_Q + h) * 4096, 2);
        load_f(base + SS_OFF + (SS_Q + h) * 256, 3);
        switch (h) {
            case 0: MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate_cs<0, 2 * qa::T, 3 * qa::T, 4 * qa::T + WA_Q, 4 * qa::T + WB_Q, 5 * qa::T, 8>, 0, VectorMode::None, r[1]))); break;
            case 1: MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate_cs<8, 2 * qa::T, 3 * qa::T, 4 * qa::T + WA_Q, 4 * qa::T + WB_Q, 5 * qa::T, 8>, 0, VectorMode::None, r[2]))); break;
            case 2: MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate_cs<16, 2 * qa::T, 3 * qa::T, 4 * qa::T + WA_Q, 4 * qa::T + WB_Q, 5 * qa::T, 8>, 0, VectorMode::None, r[3]))); break;
            case 3: MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate_cs<24, 2 * qa::T, 3 * qa::T, 4 * qa::T + WA_Q, 4 * qa::T + WB_Q, 5 * qa::T, 8>, 0, VectorMode::None, r[4]))); break;
            case 4: MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate_cs<qa::T, 2 * qa::T, 3 * qa::T, 4 * qa::T + WA_Q, 4 * qa::T + WB_Q, 5 * qa::T, 8>, 0, VectorMode::None, r[5]))); break;
            default: MATH((_llk_math_eltwise_unary_sfpu_params_(qa::rotate_cs<qa::T + 8, 2 * qa::T, 3 * qa::T, 4 * qa::T + WA_Q, 4 * qa::T + WB_Q, 5 * qa::T, 8>, 0, VectorMode::None, r[6]))); break;
        }
    }
    to_pack();
    emit(0, Q_CB, 2);
    tile_regs_release();
    W::passed(qsa_rows::WP_Q);
    cb_pop_front(RC_CB, n);
    W::passed(qsa_rows::WP_END);
}
}  // namespace qsa_rows_front
#endif


struct QsaRowsHub {
    // deep: every row's scratch ring at once and the fronts run ahead by a row (O1 and Q hold two rows, qsa_rows.program);
    // agg: each row's sums of the rounds and its list merge come from the row's aggregator (QsaRowsAgg) rather than the hub;
    // xg: each row's gated values are exchanged and multicast as soon as the row is gated, while the next row's attention runs
    // uni: the rows program's region (union); agg_sem: the aggregators' semaphore id; handoff_sem: the route hubs' handoff id;
    // cuts: qsa_rows::CUT_* (0: the launch as before)
    template <uint32_t rows_, uint32_t sem0_, uint32_t split_, uint32_t deep_, uint32_t agg_, uint32_t xg_, uint32_t union_, uint32_t agg_sem_,
              uint32_t handoff_sem_, uint32_t cuts_ = 0>
    struct DmCTArgs {
        static constexpr uint32_t rows = rows_, sem0 = sem0_, split = split_, agg_sem = agg_sem_, handoff_sem = handoff_sem_, cuts = cuts_;
        static constexpr bool deep = deep_ != 0, agg = agg_ != 0, xg = xg_ != 0, uni = union_ != 0;
        static_assert(rows >= 1 && rows <= qsa_rows::R_MAX, "1 .. R_MAX rows");
        static_assert(split == 1 || split == 2, "one or two sets for the attention");
    };
    template <uint32_t rows_, uint32_t split_, uint32_t deep_, uint32_t union_, uint32_t cuts_ = 0>
    struct ComputeCTArgs {
        static constexpr uint32_t rows = rows_, split = split_, cuts = cuts_;
        static constexpr bool deep = deep_ != 0, uni = union_ != 0;
        static_assert(rows >= 1 && rows <= qsa_rows::R_MAX, "1 .. R_MAX rows");
        static_assert(split == 1 || split == 2, "one or two sets for the attention");
    };

    static constexpr uint32_t A_POS = 0, A_CACHE = 1, A_KEYS = 2, A_COS = 3, A_SIN = 4, A_W = 5, A_W_BANK = 6, A_W_OFF = 7;
    static constexpr uint32_t A_IN = 8, A_OUT = 9, A_LAYER = 10, A_RAW = 11, A_HANDS = 12, A_ATTN = 13, A_STAGE = 14, A_HUBS = 15;
    static constexpr uint32_t A_ZEROS = A_HUBS + 2 * qsa_rows::R_MAX, A_ZERO0 = A_ZEROS + 1, ZERO_MAX = 8, ARGS = A_ZERO0 + ZERO_MAX;

    template <typename CT, bool IsActiveCore>
    class Op {
    public:
        FORCE_INLINE void operator()(Args args) {
            if constexpr (IsActiveCore) {
                run(args);
            }
        }

    private:
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
        // The exchanges in order (x): the input, the index queries, the four rounds' histograms, the lists, the gated values (with
        // xg, an exchange a row: x = 7 + r).  A piece is a row's part when the layout is [row][rank], else the R rows' parts
        // together ([rank][row]).
        static constexpr uint32_t NXR = CT::xg ? 7 + CT::rows : 8;
        static FORCE_INLINE uint32_t pieces(uint32_t x) { return (x <= 1 || (x == 7 && !CT::xg)) ? CT::rows : 1; }
        static FORCE_INLINE uint32_t piece_bytes(uint32_t x) {
            using namespace qsa_rows;
            return x == 0 ? 1280 : x == 1 ? 256 : x < 6 ? CT::rows * 64 : x == 6 ? CT::rows * LIST : 3072;
        }
        // PART's address: in the region, or (uni) this core's buffer
        static FORCE_INLINE uint32_t part_at(uint32_t base) {
            using namespace qsa_rows;
            if constexpr (CT::uni) {
                return get_write_ptr(PA_CB);
            } else {
                return base + H_PART;
            }
        }
        static FORCE_INLINE uint32_t piece_src(uint32_t base, uint32_t part, uint32_t rank, uint32_t x, uint32_t i) {
            using namespace qsa_rows;
            if (x == 0) {
                return part + (H_XIN - H_PART) + i * STR_IN * 64 + rank * 1280;
            }
            if (x == 1) {
                return part + (H_XQ - H_PART) + i * RANKS * 256 + rank * 256;
            }
            if (x < 6) {
                return part + (H_XH - H_PART) + ((x - 2) * RANKS + rank) * R_MAX * 64;
            }
            return x == 6 ? part + (H_XI - H_PART) + rank * R_MAX * LIST : base + H_XG + (CT::xg ? x - 7 : i) * ACT_ROW + rank * 3072;
        }
        static FORCE_INLINE uint32_t exchange_packets(uint32_t x) { return pieces(x) * qsa_hub_dm::packets(piece_bytes(x)); }
        static FORCE_INLINE void send_pieces(LineSender& line, uint32_t base, uint32_t part, uint32_t rank, uint32_t x, uint32_t sem) {
            for (uint32_t i = 0; i < pieces(x); ++i) {
                qsa_hub_dm::send(line, piece_src(base, part, rank, x, i), piece_bytes(x), sem);
            }
        }
#if defined(COMPILE_FOR_BRISC)
        // CUT_PHASED: the second halves' pages, a row's cache row (O1) and its two query tiles (Q), out as they come: between the
        // selection's steps without waiting for them (block false), and the rest before GO_ATTN (block true)
        static FORCE_INLINE void drain(bool block, uint32_t& drained, const pd_blocks::Args& qa, uint32_t position, uint32_t sreg, uint32_t base) {
            using namespace qsa_hub_dm;
            using namespace qsa_rows;
            constexpr uint32_t R = CT::rows;
            while (drained < R && (block || (cb_pages_available_at_front(O1_CB, 1) && cb_pages_available_at_front(Q_CB, 2)))) {
                cb_wait_front(O1_CB, 1);
                cb_wait_front(Q_CB, 2);
                const uint32_t p = position + drained;
                noc_async_write(get_read_ptr(O1_CB), get_noc_addr_from_bank_id<true>(p & 7, qa[A_CACHE]) + ((p >> 3) << 10), 1024);
                mc(get_read_ptr(Q_CB), sreg + S_Q + drained * S_Q_ROW, 3072);
                noc_async_writes_flushed();
                cb_pop_front(O1_CB, 1);
                cb_pop_front(Q_CB, 2);
                if constexpr ((CT::cuts & CUT_FTRACE) != 0) {
                    if (drained + 1 == R) {
                        pd_store(base + H_CTRACE + 4 * (C_SECOND + 2), static_cast<uint32_t>(pd_clock()));
                    }
                }
                ++drained;
            }
        }
#endif

        static FORCE_INLINE void run(Args args) {
            using namespace qsa_hub_dm;
            using namespace qsa_rows;
            constexpr uint32_t R = CT::rows;
            const uint32_t rank = args[0], base = args[1];
            const uint32_t sems[2] = {args[3], args[4]};
            const uint32_t k_need = args[6], rects = args[7];
            const uint32_t nc_flag = base + QH_NC;
            const uint32_t part = part_at(base);
            const pd_blocks::Args qa{args.base + 8 + 6 * rects};
            size_t arg_idx = args.base + 8 + 6 * rects + ARGS;
            LineSender line;
            line.open<RING>(rank, arg_idx);
#if defined(COMPILE_FOR_BRISC)
            const uint32_t sreg = args[2], cores = args[5];
            auto in_part = [&](uint32_t off) { return part + (off - H_PART); };
            n_rects = rects;
            RECT0 = args.base + 8;
            volatile tt_l1_ptr uint32_t* stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + QH_STAMP);
            auto mark = [&](uint32_t w) { stamp[w] = static_cast<uint32_t>(pd_clock()); };
            for (uint32_t w = 1; w < T_WORDS; ++w) {
                stamp[w] = 0;
            }
            if constexpr ((CT::cuts & CUT_FTRACE) != 0) {
                for (uint32_t w = 0; w < C_WORDS; ++w) {
                    pd_store(base + H_CTRACE + 4 * w, 0);
                }
                if constexpr ((CT::cuts & CUT_TTRACE) != 0) {
                    for (uint32_t w = 0; w < C_THREADS; ++w) {
                        pd_store(base + H_TTRACE + 4 * w, 0);
                    }
                }
            }
            const uint32_t done0 = get_semaphore(CT::sem0), done1 = get_semaphore(CT::sem0 + 1), done1b = get_semaphore(DONE_B_SEM);
            const uint32_t aggs = get_semaphore(CT::agg_sem);  // agg: the aggregators' sends, R a round and R for the lists
            // the region's layout: today's rows layout, or (uni) the rows program's
            constexpr uint32_t WIN0 = CT::uni ? U_WIN0 : H_WIN0, TMP = CT::uni ? U_TMP : H_TMP, SCR = CT::uni ? U_SCR : H_SCR;
            constexpr uint32_t RINGS = CT::uni ? U_RING : H_RING;
            uint32_t agg_need = 0;
            const uint32_t scratch = base + QH_SCRATCH, go = sreg + S_GO;
            const uint64_t self = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);
            const uint32_t q = qa[A_LAYER];
            auto raw_at = [&](uint32_t r) { return CT::uni ? base + U_RAW + r * RAW_ROW : base + H_RAW + (q * R_MAX + r) * RAW_ROW; };
            uint32_t total[2] = {0, 0}, x = 0;
            auto exchange = [&]() {
                pd_store(nc_flag, x + 1);
                send_pieces(line, base, part, rank, x, sems[x & 1]);
                total[x & 1] += (RING - 1) * exchange_packets(x);
                pd_wait_ge(sems[x & 1], total[x & 1]);
                ++x;
            };
            uint32_t counted = 0;
            mark(T_START);
            // ---- the position and the R rows' layer input (row r of today's block tensor: 32 bytes at 32 r and at 512 + 32 r of
            //      a tile; a DRAM read lands at its source's offset within 64 bytes)
            noc_async_read(get_noc_addr_from_bank_id<true>(0, qa[A_POS]), base + QH_POS, 4);
            if constexpr ((CT::cuts & CUT_IN) != 0) {
                // a read a tile and face: the R rows' halves (32 bytes each, at 32 r) land at TMP + 512 t + 256 f + 32 r
                for (uint32_t t = 0; t < 20; ++t) {
                    const uint64_t tile = get_noc_addr_from_bank_id<true>(t & 7, qa[A_IN] + (t >> 3) * 2048);
                    noc_async_read(tile, base + TMP + 512 * t, R * 32);
                    noc_async_read(tile + 512, base + TMP + 512 * t + 256, R * 32);
                }
            } else {
                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t tmp = base + TMP + r * 3072 + 512 + (r & 1) * 32;
                    for (uint32_t t = 0; t < 20; ++t) {
                        const uint64_t tile = get_noc_addr_from_bank_id<true>(t & 7, qa[A_IN] + (t >> 3) * 2048) + r * 32;
                        noc_async_read(tile, tmp + 128 * t, 32);
                        noc_async_read(tile + 512, tmp + 128 * t + 64, 32);
                    }
                }
            }
            // while the reads land: the attention's pacing words from zero (another launch may have left these bytes set), with
            // the split PART_B's address for set B, and (uni) PART's for every core; they land before GO_PROJ
            mc_go(scratch, sreg + S_PFREE, 0);
            if constexpr (CT::split == 2) {
                mc_go(scratch, sreg + S_PFREE_B, 0);
                mc_go(scratch, sreg + S_PB, get_write_ptr(PB_CB));
            }
            if constexpr (CT::uni) {
                mc_go(scratch, sreg + S_PA, part);
            }
            noc_async_read_barrier();
            if constexpr ((CT::cuts & CUT_IN) != 0) {
                // row r's halves in a row (its 640 values, 1,280 bytes) by local NoC writes, which keep only a source's low four
                // address bits; the barrier also sees the pacing words above land
                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t to = in_part(H_XIN) + r * STR_IN * 64 + rank * 1280;
                    for (uint32_t t = 0; t < 20; ++t) {
                        noc_async_write(base + TMP + 512 * t + 32 * r, self | static_cast<uint64_t>(to + 64 * t), 32);
                        noc_async_write(base + TMP + 512 * t + 256 + 32 * r, self | static_cast<uint64_t>(to + 64 * t + 32), 32);
                    }
                }
                noc_async_write_barrier();
                invalidate_l1_cache();
            } else {
                noc_async_write_barrier();
                invalidate_l1_cache();
                for (uint32_t r = 0; r < R; ++r) {
                    const volatile tt_l1_ptr uint32_t* from = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(base + TMP + r * 3072 + 512 + (r & 1) * 32);
                    volatile tt_l1_ptr uint32_t* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(in_part(H_XIN) + r * STR_IN * 64 + rank * 1280);
                    for (uint32_t h = 0; h < 40; ++h) {
                        for (uint32_t w = 0; w < 8; ++w) {
                            to[8 * h + w] = from[16 * h + w];
                        }
                    }
                }
            }
            const uint32_t position = pd_load(base + QH_POS);
            mark(T_IN);
            exchange();
            mc(in_part(H_XIN), sreg + S_ACT, R * STR_IN * 64);
            mc_go(scratch, sreg + S_POS, position);
            mc_go(scratch, go, QC_GO_PROJ);
            mark(T_XIN);
            {
                // while the projections run: each row's rotation weights (this layer's) and table rows, in its window; the
                // launch's scratch ring from the layer's ring
                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t win = base + WIN0 - QS_SLOT + r * WIN, tmp = base + TMP + r * 3072;
                    const uint32_t p = position + r, p0 = p & ~3u;
                    noc_async_read(get_noc_addr_from_bank_id<true>(qa[A_W_BANK], qa[A_W]) + qa[A_W_OFF], win + QS_W, 4096);
                    noc_async_read(get_noc_addr_from_bank_id<true>(p & 7, qa[A_COS]) + ((p >> 3) << 7), tmp, 128);
                    noc_async_read(get_noc_addr_from_bank_id<true>(p & 7, qa[A_SIN]) + ((p >> 3) << 7), tmp + 128, 128);
                    noc_async_read(get_noc_addr_from_bank_id<true>(p0 & 7, qa[A_COS]) + ((p0 >> 3) << 7), tmp + 256, 128);
                    noc_async_read(get_noc_addr_from_bank_id<true>(p0 & 7, qa[A_SIN]) + ((p0 >> 3) << 7), tmp + 384, 128);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                if constexpr ((CT::cuts & CUT_FTRACE) != 0) {
                    pd_store(base + H_CTRACE + 4 * C_PREP, static_cast<uint32_t>(pd_clock()));
                }
                for (uint32_t r = 0; r < R; ++r) {
                    if constexpr ((CT::cuts & CUT_PREP) != 0) {
                        // the tables from bf16 to fp32 a word at a time (value 2 i is the word's low half, 2 i + 1 its high
                        // half); the scaler tile below written once, in row 0's window, and copied to each further row's by a
                        // local NoC write, which the barrier below lands
                        const volatile tt_l1_ptr uint32_t* words = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(base + TMP + r * 3072);
                        volatile tt_l1_ptr uint32_t* cs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + WIN0 - QS_SLOT + r * WIN + QS_CS);
                        for (uint32_t i = 0; i < 128; ++i) {
                            const uint32_t w = words[i];
                            cs[2 * i] = w << 16;
                            cs[2 * i + 1] = w & 0xFFFF0000u;
                        }
                        if (r) {
                            noc_async_write(base + WIN0 - QS_SLOT + QS_ONES, self | static_cast<uint64_t>(base + WIN0 - QS_SLOT + r * WIN + QS_ONES), 4096);
                        } else {
                            volatile tt_l1_ptr uint32_t* ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + WIN0 - QS_SLOT + QS_ONES);
                            for (uint32_t w = 0; w < 1024; ++w) {
                                ones[w] = w < 512 && (w & 127) < 8 ? 0x3F803F80u : 0u;
                            }
                        }
                        continue;
                    }
                    const volatile tt_l1_ptr uint16_t* rows = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(base + TMP + r * 3072);
                    volatile tt_l1_ptr uint32_t* cs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + WIN0 - QS_SLOT + r * WIN + QS_CS);
                    for (uint32_t i = 0; i < 256; ++i) {
                        cs[i] = static_cast<uint32_t>(rows[i]) << 16;  // bf16 to fp32
                    }
                    // the row's scaler tile, as RowsAttention.reset writes it (a one-row launch on the same region writes over
                    // these bytes): bf16 1.0 across the first row of each face, zeros elsewhere
                    volatile tt_l1_ptr uint32_t* ones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + WIN0 - QS_SLOT + r * WIN + QS_ONES);
                    for (uint32_t w = 0; w < 1024; ++w) {
                        ones[w] = w < 512 && (w & 127) < 8 ? 0x3F803F80u : 0u;
                    }
                }
                if constexpr ((CT::cuts & CUT_FTRACE) != 0) {
                    pd_store(base + H_CTRACE + 4 * (C_PREP + 1), static_cast<uint32_t>(pd_clock()));
                }
                noc_async_write(base + RINGS + q * 4096, self | static_cast<uint64_t>(base + SCR), 4096);
                noc_async_write_barrier();
            }
            mark(T_PREP);
            counted += cores;
            pd_wait_ge(done0, counted);  // every core's projection rows, every row's, are in their places
            mark(T_PROJ);
            if constexpr (CT::uni) {
                // the R rows' raw keys to the layer's page of the RAW tensor, for the commit (the launch's own copy stays here)
                noc_async_write(base + U_RAW, get_noc_addr_from_bank_id<true>(q & 7, qa[A_RAW]) + (q >> 3) * RAW_PAGE, R * RAW_ROW);
            }
            // ---- a row at a time: its raw key into the scratch ring, its norms and rotations, its appends and queries.  Deep:
            //      every row's ring first (SCR_ROWS + r: the launch's ring with rows 0 .. r's raw keys in their slots, what the
            //      scratch ring holds at row r's norms), then every row's token, so the compute runs row r + 1's front while row
            //      r's results go out (O1 and Q hold two rows); a flush a row, and one barrier before the queries' exchange
            if constexpr (CT::deep) {
                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t scr = in_part(H_SCR_ROWS) + r * 4096, slot = (position + r) & 3;
                    const uint32_t raw = raw_at(r);
                    noc_async_write(r ? scr - 4096 : base + SCR, self | static_cast<uint64_t>(scr), 4096);
                    noc_async_write_barrier();  // the copy lands before the row's slot is written over it
                    noc_async_write(raw, self | static_cast<uint64_t>(scr + slot * 512), 512);
                    noc_async_write(raw + 512, self | static_cast<uint64_t>(scr + 2048 + slot * 256), 256);
                    noc_async_write_barrier();
                }
                for (uint32_t r = 0; r < R; ++r) {
                    cb_reserve_back(TOK, 1);
                    cb_push_back(TOK, 1);
                }
            }
            if constexpr ((CT::cuts & CUT_PHASED) != 0) {
                // CUT_PHASED: a row's first half, its index query and (when it completes a block) its block key; its cache row and
                // queries come with the second halves (drain, below)
                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t p = position + r, completing = (p & 3) == 3 ? 1 : 0;
                    cb_wait_front(O1_CB, 2);  // the index query, then the block key or the empty page
                    const uint32_t o1 = get_read_ptr(O1_CB);
                    noc_async_write(o1, self | static_cast<uint64_t>(in_part(H_XQ) + r * RANKS * 256 + rank * 256), 256);
                    if (completing) {
                        const uint32_t block = p >> 2, tr = block >> 5, row = block & 31;
                        const uint32_t in_tile = ((row >> 4) << 10) + ((row & 15) << 5);
                        for (uint32_t t = 0; t < 4; ++t) {
                            const uint64_t to = get_noc_addr_from_bank_id<true>(((tr & 1) << 2) + t, qa[A_KEYS]) + ((tr >> 1) << 11) + in_tile;
                            noc_async_write(o1 + 2048 + 64 * t, to, 32);
                            noc_async_write(o1 + 2048 + 64 * t + 32, to + 512, 32);
                        }
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(O1_CB, 2);
                    mark(T_FRONT + r);
                }
            } else {
                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t p = position + r, slot = p & 3, completing = slot == 3 ? 1 : 0;
                    if constexpr (!CT::deep) {
                        const uint32_t raw = raw_at(r);
                        noc_async_write(raw, self | static_cast<uint64_t>(base + SCR + slot * 512), 512);
                        noc_async_write(raw + 512, self | static_cast<uint64_t>(base + SCR + 2048 + slot * 256), 256);
                        noc_async_write_barrier();
                        cb_reserve_back(TOK, 1);
                        cb_push_back(TOK, 1);
                    }
                    cb_wait_front(O1_CB, O1_PAGES);  // the row's pages, then the empty one when the row does not complete a block
                    const uint32_t o1 = get_read_ptr(O1_CB);
                    noc_async_write(o1, self | static_cast<uint64_t>(in_part(H_XQ) + r * RANKS * 256 + rank * 256), 256);
                    noc_async_write(o1 + 2048, get_noc_addr_from_bank_id<true>(p & 7, qa[A_CACHE]) + ((p >> 3) << 10), 1024);
                    if (completing) {
                        const uint32_t block = p >> 2, tr = block >> 5, row = block & 31;
                        const uint32_t in_tile = ((row >> 4) << 10) + ((row & 15) << 5);
                        for (uint32_t t = 0; t < 4; ++t) {
                            const uint64_t to = get_noc_addr_from_bank_id<true>(((tr & 1) << 2) + t, qa[A_KEYS]) + ((tr >> 1) << 11) + in_tile;
                            noc_async_write(o1 + 4096 + 64 * t, to, 32);
                            noc_async_write(o1 + 4096 + 64 * t + 32, to + 512, 32);
                        }
                    }
                    cb_wait_front(Q_CB, 2);
                    mc(get_read_ptr(Q_CB), sreg + S_Q + r * S_Q_ROW, 3072);
                    if constexpr (CT::deep) {
                        noc_async_writes_flushed();  // the pages may be packed over; the writes land by the barrier below
                    } else {
                        noc_async_write_barrier();
                    }
                    cb_pop_front(O1_CB, O1_PAGES);
                    cb_pop_front(Q_CB, 2);
                    mark(T_FRONT + r);
                }
            }
            if constexpr (CT::deep) {
                noc_async_write_barrier();  // the cache rows and block keys are in DRAM before GO_SCORE (the keys) and GO_ATTN
            }
            uint32_t drained = 0;  // CUT_PHASED: the rows whose second halves went out (drain)
            if constexpr ((CT::cuts & CUT_SERIAL) != 0) {
                static_assert((CT::cuts & CUT_PHASED) != 0, "CUT_SERIAL: the second halves' wait (CUT_PHASED)");
                // CUT_SERIAL: every row's second half sent before the index queries' exchange, so the second halves run alone
                drain(true, drained, qa, position, sreg, base);
                noc_async_write_barrier();
            }
            exchange();  // the R rows' index queries
            mc(in_part(H_XQ), sreg + S_QI, R * RANKS * 256);
            mc_go(scratch, go, QC_GO_SCORE);
            mark(T_XQ);
            if constexpr ((CT::cuts & CUT_PHASED) != 0) {
                drain(false, drained, qa, position, sreg, base);
            }
            counted += cores;
            pd_wait_ge(done0, counted);  // every core's scores, every row's
            mark(T_SCORES);

            // ---- the rounds: each row's 16 bits of its K-th largest key, four at a time, over the four chips
            uint32_t need[R_MAX], prefix[R_MAX], bstar[R_MAX];
            bool kept[R_MAX];
            for (uint32_t r = 0; r < R; ++r) {
                need[r] = k_need;
                prefix[r] = 0;
                bstar[r] = 0;
                kept[r] = qc_all_kept(position + r, k_need);
                for (uint32_t round = 0; round < QC_ROUNDS; ++round) {
                    pd_store(base + H_PARAM + r * PARAM_ROW + PARAM_ROUNDS + 4 * round, 0);
                }
            }
            const bool every_kept = kept[R - 1];  // qc_all_kept grows with the position: the last row's decides for all
            if constexpr (CT::agg && (CT::cuts & CUT_ATOMIC) != 0) {
                pd_wait_ge(aggs, agg_need += R);  // CUT_ATOMIC: each aggregator's words zeroed before a core adds to them
            }
            if (every_kept) {
                x += QC_ROUNDS;
                pd_store(nc_flag, x);
            } else {
                for (uint32_t round = 0; round < QC_ROUNDS; ++round) {
                    for (uint32_t r = 0; r < R; ++r) {
                        pd_store(base + H_PARAM + r * PARAM_ROW, prefix[r]);
                    }
                    mc(base + H_PARAM, sreg + S_PARAM, R * PARAM_ROW);
                    mc_go(scratch, go, QC_GB + round + 1);
                    if constexpr ((CT::cuts & CUT_PHASED) != 0) {
                        drain(false, drained, qa, position, sreg, base);
                    }
                    counted += cores;
                    pd_wait_ge(done0, counted);
                    mark(T_HIST + round);
                    invalidate_l1_cache();
                    if constexpr (CT::agg) {
                        pd_wait_ge(aggs, agg_need += R);  // each row's sums, in the row's piece
                    } else {
                        for (uint32_t r = 0; r < R; ++r) {
                            // a core sends two 16-bit counts a word; the words add as they are, since a count is at most 32 x 16
                            // a core and 40 cores' stay below 65,536 (no carry into the high half)
                            uint32_t tot2[8] = {0};
                            for (uint32_t j = 0; j < cores; ++j) {
                                const tt_l1_ptr uint32_t* h = reinterpret_cast<const tt_l1_ptr uint32_t*>(in_part(H_HIST) + ((round * CORES + j) * R_MAX + r) * 32);
                                for (uint32_t w = 0; w < 8; ++w) {
                                    tot2[w] += h[w];
                                }
                            }
                            for (uint32_t w = 0; w < 8; ++w) {
                                pd_store(in_part(H_XH) + ((round * RANKS + rank) * R_MAX + r) * 64 + 8 * w, tot2[w] & 0xFFFFu);
                                pd_store(in_part(H_XH) + ((round * RANKS + rank) * R_MAX + r) * 64 + 8 * w + 4, tot2[w] >> 16);
                            }
                        }
                    }
                    mark(T_SUMS + round);
                    exchange();
                    mark(T_XH + round);
                    invalidate_l1_cache();
                    for (uint32_t r = 0; r < R; ++r) {
                        if (kept[r]) {
                            continue;
                        }
                        auto all = [&](uint32_t c, uint32_t b) {
                            return *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(in_part(H_XH) + ((round * RANKS + c) * R_MAX + r) * 64 + 4 * b);
                        };
                        uint32_t above = 0;
                        bstar[r] = 0;
                        for (int32_t b = 15; b >= 0; --b) {
                            const uint32_t c = all(0, b) + all(1, b) + all(2, b) + all(3, b);
                            if (above + c >= need[r]) {
                                bstar[r] = static_cast<uint32_t>(b);
                                break;
                            }
                            above += c;
                        }
                        need[r] -= above;
                        prefix[r] = (prefix[r] << 4) | bstar[r];
                        pd_store(base + H_PARAM + r * PARAM_ROW + PARAM_ROUNDS + 4 * round, prefix[r] | (need[r] << 16));
                    }
                    mark(T_ROUND + round);
                }
            }
            // ---- each row's quotas: the blocks equal to its key, the chips before this one first, then this chip's cores in order
            for (uint32_t r = 0; r < R; ++r) {
                volatile tt_l1_ptr uint16_t* quota = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + H_PARAM + r * PARAM_ROW + 16);
                if (kept[r]) {
                    prefix[r] = 0;  // the key 0 and unlimited quotas keep every complete block (qc_all_kept)
                    for (uint32_t j = 0; j < cores; ++j) {
                        quota[j] = 0xFFFFu;
                    }
                } else {
                    auto all = [&](uint32_t c) {
                        return *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(in_part(H_XH) + (((QC_ROUNDS - 1) * RANKS + c) * R_MAX + r) * 64 + 4 * bstar[r]);
                    };
                    uint32_t before = 0;
                    for (uint32_t c = 0; c < rank; ++c) {
                        before += all(c);
                    }
                    uint32_t take = need[r] > before ? need[r] - before : 0;
                    const uint32_t mine = all(rank);
                    take = take < mine ? take : mine;
                    for (uint32_t j = 0; j < cores; ++j) {
                        const uint32_t equal = *reinterpret_cast<const tt_l1_ptr uint16_t*>(
                            in_part(H_HIST) + (((QC_ROUNDS - 1) * CORES + j) * R_MAX + r) * 32 + 2 * bstar[r]);
                        const uint32_t qj = equal < take ? equal : take;
                        take -= qj;
                        quota[j] = static_cast<uint16_t>(qj);
                    }
                }
                pd_store(base + H_PARAM + r * PARAM_ROW, prefix[r]);
                // the row's tail block (its count of complete blocks, if its open block has rows) and its rows
                const uint32_t p = position + r, tail_rows = (p + 1) & 3;
                pd_store(base + H_PARAM + r * PARAM_ROW + 4, (tail_rows ? (p + 1) >> 2 : 0) | (tail_rows << 16));
            }
            mc(base + H_PARAM, sreg + S_PARAM, R * PARAM_ROW);
            mc_go(scratch, go, QC_GO_EMIT);
            if constexpr ((CT::cuts & CUT_PHASED) != 0) {
                drain(false, drained, qa, position, sreg, base);
            }
            counted += cores;
            pd_wait_ge(done0, counted);
            mark(T_EMIT);

            // ---- each row's list on this chip, the exchange, and the lists to every core as they are
            invalidate_l1_cache();
            if constexpr (CT::agg) {
                pd_wait_ge(aggs, agg_need += R);  // each row's list, in the row's piece
            } else {
                for (uint32_t r = 0; r < R; ++r) {
                    volatile tt_l1_ptr uint16_t* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(in_part(H_XI) + (rank * R_MAX + r) * LIST);
                    uint32_t n = 0;
                    for (uint32_t j = 0; j < cores; ++j) {
                        const volatile tt_l1_ptr uint16_t* ids = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(in_part(H_IDS) + (r * CORES + j) * LIST);
                        const uint32_t c = ids[0];
                        for (uint32_t i = 0; i < c && n < 543; ++i) {
                            out[1 + n++] = ids[1 + i];
                        }
                    }
                    out[0] = static_cast<uint16_t>(n);
                }
            }
            mark(T_MERGE);
            exchange();
            mark(T_XI);
            if constexpr ((CT::cuts & CUT_PHASED) != 0) {
                if constexpr ((CT::cuts & CUT_FTRACE) != 0) {
                    pd_store(base + H_CTRACE + 4 * (C_SECOND + 3), drained);
                }
                drain(true, drained, qa, position, sreg, base);
                noc_async_write_barrier();  // the cache rows in DRAM before GO_ATTN (the gathers read the rows' own blocks)
            }
            mc(in_part(H_XI), sreg + S_LISTS, RANKS * R_MAX * LIST);
            mc_go(scratch, go, QC_GO_ATTN);
            mark(T_LISTS);
            // ---- the attention, a row at a time: the row's partial sums in its set's area, the compute's sums and gate, the
            //      area free again for the set's next row
            uint32_t done1_need[2] = {0, 0};
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t set = CT::split == 2 ? (r & 1) : 0, k = CT::split == 2 ? r >> 1 : r;
                pd_wait_ge(set ? done1b : done1, done1_need[set] += cores);
                mark(T_PART + r);
                cb_reserve_back(TOK, 1);
                cb_push_back(TOK, 1);
                cb_wait_front(OUT_CB, 2);
                noc_async_write(get_read_ptr(OUT_CB), self | static_cast<uint64_t>(base + H_XG + r * ACT_ROW + rank * 3072), 3072);
                noc_async_write_barrier();
                cb_pop_front(OUT_CB, 2);
                // the row's two zero tiles after the four chips' values: the output projection's last unit reads them (zero weights)
                volatile tt_l1_ptr uint32_t* pad = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + H_XG + r * ACT_ROW + RANKS * 3072);
                for (uint32_t i = 0; i < 32; ++i) {
                    pad[i] = 0;
                }
                mc_go(scratch, sreg + (set ? S_PFREE_B : S_PFREE), k + 1);  // the compute has packed the row: it is past the area
                mark(T_GATE + r);
                if constexpr (CT::xg) {
                    // the row's gated values from every chip, and to every core, while the streamers send the next row
                    exchange();
                    mc(base + H_XG + r * ACT_ROW, sreg + S_ACT + r * ACT_ROW, ACT_ROW);
                }
            }

            // ---- the output projection: every chip's gated values, every row's, to every core; the units; each row's sum
            if constexpr (!CT::xg) {
                exchange();
                mc(base + H_XG, sreg + S_ACT, R * ACT_ROW);
            }
            mc_go(scratch, go, QC_GO_OUT);
            mark(T_XG);
            counted += cores;
            pd_wait_ge(done0, counted);
            mark(T_OUTP);
            cb_reserve_back(TOK, 1);
            cb_push_back(TOK, 1);
            // every core is past its last wait on GO and PFREE: the next launch starts from zero.  Then the words the launch was
            // given to zero (the route's GO words, which S overwrites on the other cores), before any route hub may start; the
            // handoff's barrier sees them land.  CUT_OUT: every one of them is a zero from the one scratch word, so they go out
            // back to back without a flush between them
            if constexpr ((CT::cuts & CUT_OUT) != 0) {
                const uint32_t zeros = qa[A_ZEROS] < ZERO_MAX ? qa[A_ZEROS] : ZERO_MAX;
                noc_async_writes_flushed();  // the scratch word's last value has left
                pd_store(scratch, 0);
                auto zero = [&](uint32_t addr) {
                    for (uint32_t k = 0; k < n_rects; ++k) {
                        const uint32_t a = RECT0 + 6 * k;
                        const uint64_t to = get_noc_multicast_addr(get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), get_arg_val<uint32_t>(a + 2),
                                                                   get_arg_val<uint32_t>(a + 3), addr);
                        if (get_arg_val<uint32_t>(a + 5)) {
                            noc_semaphore_set_multicast_loopback_src(scratch, to, get_arg_val<uint32_t>(a + 4));
                        } else {
                            noc_semaphore_set_multicast(scratch, to, get_arg_val<uint32_t>(a + 4));
                        }
                    }
                };
                zero(sreg + S_PFREE);
                if constexpr (CT::split == 2) {
                    zero(sreg + S_PFREE_B);
                }
                zero(go);
                for (uint32_t z = 0; z < zeros; ++z) {
                    zero(qa[A_ZERO0 + z]);
                }
                mark(T_ZEROS);
            } else {
                mc_go(scratch, sreg + S_PFREE, 0);
                if constexpr (CT::split == 2) {
                    mc_go(scratch, sreg + S_PFREE_B, 0);
                }
                mc_go(scratch, go, 0);
                const uint32_t zeros = qa[A_ZEROS] < ZERO_MAX ? qa[A_ZEROS] : ZERO_MAX;
                for (uint32_t z = 0; z < zeros; ++z) {
                    mc_go(scratch, qa[A_ZERO0 + z], 0);
                }
            }
            // each row's sum: to row r of the output tensor (when one is given), and (handoff) to route hub r: with an ATTN
            // address and a STAGE address, each tile's first 16 values (32 bytes) at ATTN and its second 16 at STAGE, 64 bytes a
            // tile; with an ATTN address alone (CUT_OUT), the row's 1,280 bytes in one write at ATTN, which is the layout the route
            // hub builds there from the output tensor (a tile's 32 values in 64 bytes); op.py refuses a handoff without an ATTN
            // address (the rows program has none).  Then hub r's handoff semaphore, after a write barrier (CUT_OUT: the
            // increments' acknowledgements once, after the last row)
            const uint32_t hands = qa[A_HANDS], attn = qa[A_ATTN], stage = qa[A_STAGE];
            for (uint32_t r = 0; r < R; ++r) {
                cb_wait_front(O2_CB, 1);
                noc_async_write(get_read_ptr(O2_CB), self | static_cast<uint64_t>(in_part(H_OUT) + r * 4096), 2560);
                cb_wait_front(O3_CB, 1);
                const uint32_t o3 = get_read_ptr(O3_CB);
                if constexpr ((CT::cuts & CUT_OUT) != 0) {
                    if (r == 0) {
                        mark(T_ROW0);
                    }
                }
                if (qa[A_OUT]) {
                    for (uint32_t t = 0; t < 20; ++t) {
                        const uint64_t tile = get_noc_addr_from_bank_id<true>(t & 7, qa[A_OUT] + (t >> 3) * 2048) + r * 32;
                        noc_async_write(o3 + 64 * t, tile, 32);
                        noc_async_write(o3 + 64 * t + 32, tile + 512, 32);
                    }
                }
                if (r < hands) {
                    const uint32_t hx = qa[A_HUBS + 2 * r], hy = qa[A_HUBS + 2 * r + 1];
                    if constexpr ((CT::cuts & CUT_OUT) != 0) {
                        if (attn && !stage) {
                            noc_async_write(o3, get_noc_addr(hx, hy, attn), 1280);
                        } else if (attn) {
                            for (uint32_t t = 0; t < 20; ++t) {
                                noc_async_write(o3 + 64 * t, get_noc_addr(hx, hy, attn + 64 * t), 32);
                                noc_async_write(o3 + 64 * t + 32, get_noc_addr(hx, hy, stage + 64 * t), 32);
                            }
                        }
                        noc_async_write_barrier();
                        noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(CT::handoff_sem)), 1);
                    } else {
                        if (attn) {
                            for (uint32_t t = 0; t < 20; ++t) {
                                noc_async_write(o3 + 64 * t, get_noc_addr(hx, hy, attn + 64 * t), 32);
                                noc_async_write(o3 + 64 * t + 32, get_noc_addr(hx, hy, stage + 64 * t), 32);
                            }
                        }
                        pd_blocks::Handoff::Signal<pd_blocks::Handoff::CTArgs<CT::handoff_sem>, true>{}({hx, hy});  // after a write barrier
                    }
                } else {
                    noc_async_write_barrier();
                }
                cb_pop_front(O3_CB, 1);
                cb_pop_front(O2_CB, 1);
            }
            if constexpr ((CT::cuts & CUT_OUT) != 0) {
                noc_async_atomic_barrier();
            }
            mark(T_OUT);
            mark(T_END);
            pd_store(sems[0], 0);
            pd_store(sems[1], 0);
#else
            // the rounds' exchanges are passed over when every row keeps every block: BRISC's rule, from P (BRISC's read landed
            // before its first exchange raised nc_flag)
            invalidate_l1_cache();
            bool skip_rounds = false, known = false;
            for (uint32_t x = 0; x < NXR; ++x) {
                pd_wait_ge(nc_flag, x + 1);
                if (!known) {
                    invalidate_l1_cache();
                    skip_rounds = qc_all_kept(pd_load(base + QH_POS) + CT::rows - 1, k_need);
                    known = true;
                }
                if (x >= 2 && x < 2 + QC_ROUNDS && skip_rounds) {
                    continue;
                }
                send_pieces(line, base, part, rank, x, sems[x & 1]);
            }
            pd_store(nc_flag, 0);
#endif
            line.close();
            noc_async_full_barrier();
        }
#elif defined(COMPILE_FOR_TRISC)
        static FORCE_INLINE void run(Args args) {
            using namespace qsa_hub_compute;
            using namespace qsa_rows;
            constexpr uint32_t R = CT::rows;
            const uint32_t base = args[0], cores = args[1], p_mod4 = args[2];
            compute_kernel_hw_startup(VG, VH, OUT_CB);
            uint32_t part_b = 0, part = base + PART_OFF;  // PART_B, and (uni) PART: the unpacker's alone reads them (view)
            if constexpr (CT::split == 2) {
                UNPACK((part_b = get_local_cb_interface(PB_CB).fifo_rd_ptr << 4));
            }
            if constexpr (CT::uni) {
                UNPACK((part = get_local_cb_interface(PA_CB).fifo_rd_ptr << 4));
            }
            constexpr uint32_t WIN0 = CT::uni ? U_WIN0 : H_WIN0, SCR = CT::uni ? U_SCR : H_SCR;
            if constexpr ((CT::cuts & CUT_PHASED) != 0) {
                static_assert(CT::deep, "CUT_PHASED: the deep form (every row's scratch ring and token at once)");
                constexpr bool TT = (CT::cuts & CUT_TTRACE) != 0;
                static_assert(!TT || (CT::cuts & CUT_FTRACE) != 0, "CUT_TTRACE: with the front stamps (the BRISC zeroes its words)");
                using W = qsa_rows_front::Where<TT>;
                if constexpr (TT) {
                    W::at = base + H_TTRACE;
                }
                // ---- CUT_PHASED: every row's first half, a row at a time as its token comes (the block mean from the row's
                //      scratch ring), then every row's second half, while the selection runs
                for (uint32_t r = 0; r < R; ++r) {
                    cb_wait_front(TOK, 1);
                    cb_pop_front(TOK, 1);
                    if constexpr (TT) {
                        W::row = 4096 + (r << 8);
                        W::passed(WP_START);
                    }
                    const uint32_t completing = ((p_mod4 + r) & 3) == 3 ? 1 : 0;
                    if constexpr ((CT::cuts & CUT_FTRACE) != 0) {
                        UNPACK((*reinterpret_cast<volatile uint32_t*>(base + H_CTRACE + 8 * r) = ckernel::reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L)));
                    }
                    qsa_rows_front::front_a<TT>(base + WIN0 - SLOTS + r * WIN, completing, part + (H_SCR_ROWS - H_PART) + r * 4096);
                    if constexpr ((CT::cuts & CUT_FTRACE) != 0) {
                        trace_stamp(base + H_CTRACE + 8 * r + 4);
                    }
                    // the next half reads X2, SS and RC from their bases; a row's first-half run in O1 is two pages (the DM pops
                    // the empty one with the row's)
                    const uint32_t used = 1 + completing;
                    skip_pages(X2_CB, FRONT_PAGES - used);
                    skip_pages(SS_CB, FRONT_PAGES - used);
                    skip_pages(RC_CB, FRONT_PAGES - used);
                    W::passed(WP_SKIP);
                    if (!completing) {
                        cb_reserve_back(O1_CB, 1);
                        cb_push_back(O1_CB, 1);
                        W::passed(WP_EMPTY);
                    }
                }
                for (uint32_t r = 0; r < R; ++r) {
                    if constexpr ((CT::cuts & CUT_FTRACE) != 0) {
                        if (r == 0) {
                            UNPACK((*reinterpret_cast<volatile uint32_t*>(base + H_CTRACE + 4 * C_SECOND) = ckernel::reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L)));
                        }
                    }
                    if constexpr (TT) {
                        W::row = 8192 + (r << 8);
                        W::passed(WP_START);
                    }
                    qsa_rows_front::front_b<TT>(base + WIN0 - SLOTS + r * WIN);
                    skip_pages(X2_CB, FRONT_PAGES - 7);
                    skip_pages(SS_CB, FRONT_PAGES - 7);
                    skip_pages(RC_CB, FRONT_PAGES - 7);
                    W::passed(WP_SKIP);
                }
                if constexpr ((CT::cuts & CUT_FTRACE) != 0) {
                    trace_stamp(base + H_CTRACE + 4 * (C_SECOND + 1));
                }
            } else {
                // ---- a row at a time: the norms and rotations on the row's window, the block mean from the scratch ring
                for (uint32_t r = 0; r < R; ++r) {
                    cb_wait_front(TOK, 1);
                    cb_pop_front(TOK, 1);
                    const uint32_t completing = ((p_mod4 + r) & 3) == 3 ? 1 : 0;
                    if constexpr ((CT::cuts & CUT_FTRACE) != 0) {  // the unpacker's: past the row's token (the packer never waits on it)
                        UNPACK((*reinterpret_cast<volatile uint32_t*>(base + H_CTRACE + 8 * r) = ckernel::reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L)));
                    }
                    front(base + WIN0 - SLOTS + r * WIN, completing, CT::deep ? part + (H_SCR_ROWS - H_PART) + r * 4096 : base + SCR);
                    if constexpr ((CT::cuts & CUT_FTRACE) != 0) {
                        trace_stamp(base + H_CTRACE + 8 * r + 4);
                    }
                    // the next row's front() reads X2, SS, RC and O1 from their bases (qsa_rows::skip_pages); the DM pops O1's
                    // empty page with the row's
                    const uint32_t used = 8 + completing;
                    skip_pages(X2_CB, FRONT_PAGES - used);
                    skip_pages(SS_CB, FRONT_PAGES - used);
                    skip_pages(RC_CB, FRONT_PAGES - used);
                    if (O1_PAGES > 2 + completing) {
                        cb_reserve_back(O1_CB, O1_PAGES - 2 - completing);
                        cb_push_back(O1_CB, O1_PAGES - 2 - completing);
                    }
                }
            }
            // ---- a row at a time: the partial sums (from its set's area), the division and the gate with the row's gate slabs
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t win = base + WIN0 - SLOTS + r * WIN;
                const uint32_t from = CT::split == 2 && (r & 1) ? part_b : part;
                cb_wait_front(TOK, 1);
                cb_pop_front(TOK, 1);
                reconfig_data_format(VG, VH);
                add_init(VG, VH, true);
                tile_regs_acquire();
                for (uint32_t slab = 0; slab < 2; ++slab) {
                    for (uint32_t j = 0; j + 1 < cores; j += 2) {
                        view(VG, from + j * SLOT + slab * 4096);
                        view(VH, from + (j + 1) * SLOT + slab * 4096);
                        add_tiles(VG, VH, 0, 0, slab);
                    }
                }
                from_f();
                load_f(win + GATEF, 2);
                load_f(win + GATEF + 4096, 3);
                sigmoid_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(qa::divide, 0, VectorMode::None)));
                MATH((_llk_math_eltwise_unary_sfpu_params_(qa::gate<32>, 0, VectorMode::None)));
                MATH((_llk_math_eltwise_unary_sfpu_params_(qa::gate<16>, 1, VectorMode::None)));
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(OUT_CB);
                cb_reserve_back(OUT_CB, 2);
                pack_tile(0, OUT_CB);
                pack_tile(1, OUT_CB);
                cb_push_back(OUT_CB, 2);
                tile_regs_release();
            }
            // ---- each row's output projection slabs
            cb_wait_front(TOK, 1);
            cb_pop_front(TOK, 1);
            for (uint32_t r = 0; r < R; ++r) {
                reconfig_data_format_srca(VF);
                copy_init(VF);
                tile_regs_acquire();
                for (uint32_t c = 0; c < 4; ++c) {
                    view(VF, part + (H_OUTP - H_PART) + r * OUTP_ROW + c * 4096);
                    copy_tile(VF, 0, c);
                }
                sigmoid_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(qa::sum4<20>, 0, VectorMode::None)));
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(O2_CB);
                cb_reserve_back(O2_CB, 1);
                pack_tile(0, O2_CB);
                cb_push_back(O2_CB, 1);
                pack_reconfig_data_format(O3_CB);
                cb_reserve_back(O3_CB, 1);
                pack_tile(0, O3_CB);
                cb_push_back(O3_CB, 1);
                tile_regs_release();
            }
        }
#endif
    };
};

}  // namespace pd_blocks
