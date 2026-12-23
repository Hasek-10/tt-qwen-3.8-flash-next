// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QsaStreamer: a streamer core's part of one QSA layer's attention in the decode step (the projections, the index scoring,
// the selection's rounds and emit, the gather and the attention product, the output projection), in the B1 unified-kernel
// format.  The code is kernels/qc_stream_r.cpp (NCRISC), qc_stream_w.cpp (BRISC) and qc_compute.cpp (TRISC) built with FRONT
// and STEP, the form the decode step runs; the stage-1 forms without them stay in those files.  The region layout and the GO
// order are qc_common.h's; the runtime arguments are the old kernels', in the same order.
//
// The F ring (the projections' and the output projection's weights) is a wrapping ring of f_ring tiles that this block
// starts wherever the buffer's write pointer is, so a block after it can share the buffer and stream its own weights in as
// this block's are consumed.
#pragma once

#include "block_common.hpp"

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "../../kernels/qc_common.h"
#endif

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "sfpu/ckernel_sfpu_converter.h"
#endif

namespace pd_blocks {

struct QsaStreamer {
    // GO values in the decode-step form (FRONT): the projections on 1, the scoring on 2, the rounds 3-6, the emit 7, the
    // gather and attention 8, the output projection 9.
    static constexpr uint32_t GB = 2, ROUNDS = 4;
    static constexpr uint32_t GO_PROJ = 1, GO_SCORE = 2, GO_EMIT = GB + ROUNDS + 1, GO_ATTN = GB + ROUNDS + 2, GO_OUT = GB + ROUNDS + 3;
    // the streamers' region (qc_common.h; repeated here for the compute RISCs, which do not include it)
    static constexpr uint32_t R_GO = 0, R_FLAG = 384, R_QI = 512, R_Q = 1536, R_ONES = 6144, R_MASK = 8192, R_ACT = 20480;
    // The position on the device, as kernels/qc_common.h has it for the data-movement RISCs (the compute kernel does not take
    // that header): the count of complete blocks at R_COMPLETE (QC_COMPLETE), a rows word with R_ROWS_DERIVED (QC_ROWS_DERIVED)
    // set, its low byte the chip's rank and bits 8.. this core's index; the rows are rank + 4 (core + 40 k) below the tile rows
    // that hold the complete blocks (qc_rows).
    static constexpr uint32_t R_COMPLETE = 64, R_ROWS_DERIVED = 0x80000000u;
#ifdef PD_QSA_MAXSUB
    // PD_QSA_MAXSUB (qc_common.h): the shift flag's word and the first of the six -M tiles in the query region
    static constexpr uint32_t R_SHIFT_FLAG = 1536 + 55 * 64, R_SHIFT_TILE = 49, R_MPROG = 272;
#endif
    static FORCE_INLINE uint32_t rows_to_score(uint32_t rows_word, uint32_t complete) {
        if (!(rows_word & R_ROWS_DERIVED)) {
            return rows_word;
        }
        const uint32_t tile_rows = (complete + 31) >> 5, first = (rows_word & 0xFF) + 4 * ((rows_word >> 8) & 0xFF), stride = 4 * 40;
        return tile_rows > first ? (tile_rows - first + stride - 1) / stride : 0;
    }

    template <uint32_t k_cb_, uint32_t in_cb_, uint32_t f_cb_, uint32_t f_ring_>
    struct ReaderCTArgs {
        static constexpr uint32_t k_cb = k_cb_, in_cb = in_cb_, f_cb = f_cb_, f_ring = f_ring_;
        static_assert(f_ring % 10 == 0, "the ring holds whole ten-tile chunks");
    };

    template <uint32_t out_cb_, uint32_t done_sem0_, uint32_t done_sem1_>
    struct WriterCTArgs {
        static constexpr uint32_t out_cb = out_cb_, done_sem0 = done_sem0_, done_sem1 = done_sem1_;
    };

    template <uint32_t k_cb_, uint32_t qi_cb_, uint32_t out_cb_, uint32_t in_cb_, uint32_t t_cb_, uint32_t q_cb_, uint32_t e_cb_,
              uint32_t ones_cb_, uint32_t mask_cb_, uint32_t f_cb_, uint32_t act_cb_>
    struct ComputeCTArgs {
        static constexpr uint32_t k_cb = k_cb_, qi_cb = qi_cb_, out_cb = out_cb_, in_cb = in_cb_, t_cb = t_cb_, q_cb = q_cb_, e_cb = e_cb_;
        static constexpr uint32_t ones_cb = ones_cb_, mask_cb = mask_cb_, f_cb = f_cb_, act_cb = act_cb_;
    };

    template <typename CT, bool IsActiveCore>
    class Op {
    public:
        void operator()(const Args& a) {
            if constexpr (IsActiveCore) {
                impl(a);
            }
        }

    private:
#if defined(COMPILE_FOR_NCRISC)
        // RT args: 0 bank, 1 the keys' address, 2 the cache's address, 3 region, 4 this core's index, 5 the zeros' address,
        //          6 tile rows here, 7.. the tile rows (16 arguments), 23 the strip's address in this bank, 24 its tiles,
        //          25 how many of them are the projections'
        static void impl(const Args& a) {
            constexpr uint32_t FCH = 10, F_DEPTH = 4;
            constexpr uint32_t RUN = 4096, GROUP = 8, MAX_BLOCKS = 32;
            const uint32_t bank = a[0], base = a[3], j = a[4];
            // A block key tile row's four tiles are in banks 4 (row & 1) + 0..3 at (row >> 1) * 2,048; cache row p is in bank
            // p & 7 at (p >> 3) * 1,024, so block b's four rows are in banks 4 (b & 1) + 0..3 at (b >> 1) * 1,024.  The blocks
            // go to the cores in turn, in the order of the four lists, the tail block last.
            uint64_t keys8[8], cache8[8];
            for (uint32_t b = 0; b < 8; ++b) {
                keys8[b] = get_noc_addr_from_bank_id<true>(b, a[1]);
                cache8[b] = get_noc_addr_from_bank_id<true>(b, a[2]);
            }
            const uint64_t zeros = get_noc_addr_from_bank_id<true>(bank, a[5]);
            const uint32_t rows_word = a[6];
            volatile tt_l1_ptr uint16_t* mask = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + QC_MASK);
            pd_store(base + QC_FLAG, 0);  // the other RISCs read it only after GO says the table is out, long after this
#ifdef PD_QSA_MAXSUB
            pd_store(base + QC_SHIFT_FLAG, 0);  // the hub sets it after the maxima are in, long after GO_ATTN
            pd_store(base + QC_MPROG, 0);       // the compute's and the writer's progress through the maximum pass (the host reads them after a hang)
            pd_store(base + QC_MPROG + 4, 0);
#endif
            // The weight strip: this core's projection units' tiles, then its output-projection units'.  Ten tiles a read, four
            // reads in flight; chunk i lands at ring chunk (first + i) modulo the ring.
            const uint64_t strip = get_noc_addr_from_bank_id<true>(bank, a[23]);
            const auto ring = Ring<CT::f_ring / FCH>::at(CT::f_cb, FCH * get_tile_size(CT::f_cb));
            uint32_t issued = 0, landed = 0;
            auto stream = [&](uint32_t upto) {
                while (landed < upto) {
                    if (issued < upto && issued - landed < F_DEPTH && cb_pages_reservable_at_back(CT::f_cb, FCH * (issued - landed + 1))) {
                        noc_async_read_set_trid(1 + issued % F_DEPTH);
                        noc_async_read(strip + static_cast<uint64_t>(issued) * ring.chunk, ring.addr(issued), ring.chunk);
                        ++issued;
                    }
                    if (landed < issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + landed % F_DEPTH)) {
                        cb_push_back(CT::f_cb, FCH);
                        ++landed;
                    }
                }
                noc_async_read_set_trid(0);
            };
            const uint32_t all = a[24] / FCH;
            stream(a[25] / FCH);              // the projections' tiles
#ifdef PD_QSA_PREFETCH_OUT
            // With projection in the preceding tail the strip contains only output weights.
            // The later stream(all) resumes at landed == all, preserving the CB cursor.
            stream(all);
#endif
            pd_wait_ge(base + QC_GO, GO_SCORE);  // the block keys are read after this token's append
            invalidate_l1_cache();
            const QcRows kr = qc_rows(rows_word, j, pd_load(base + QC_COMPLETE));  // the hub sent the count before GO_PROJ
            const uint32_t rows =
#ifdef PD_QSA_LOCAL_LIST
                pd_load(base + QC_GO) >= GO_ATTN ? 0 :
#endif
                kr.count;
            for (uint32_t r = 0; r < rows; ++r) {
                cb_reserve_back(CT::k_cb, 4);
                const uint32_t tr = kr.derived ? kr.first + r * QC_ROW_RING * 40 : a[7 + r], kto = get_write_ptr(CT::k_cb);
                for (uint32_t t = 0; t < 4; ++t) {
                    noc_async_read(keys8[((tr & 1) << 2) + t] + (static_cast<uint64_t>(tr >> 1) << 11), kto + t * 2048, 2048);
                }
                noc_async_read_barrier();
                cb_push_back(CT::k_cb, 4);
            }
            stream(all);  // the output projection's tiles

            pd_wait_ge(base + QC_GO, GO_ATTN);
            invalidate_l1_cache();
            uint32_t mine[MAX_BLOCKS];  // the block | its valid rows << 16
            uint32_t n = 0;
            {
                uint32_t turn = 0;
#ifdef PD_QSA_LOCAL_LIST
                // IDs 0..N-1 are assigned in order, one per core for N <= 32.
                static_assert(QH_CORES > 32 && MAX_BLOCKS >= 1);
                const uint32_t local_count = pd_load(base + QC_PARAM + 8);
                if (local_count) {
                    turn = local_count - 1;
                    if (j < turn) mine[n++] = j | (4u << 16);
                } else
#endif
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
                cb_reserve_back(CT::in_cb, 16);
                const uint32_t to = get_write_ptr(CT::in_cb);
                for (uint32_t i = 0; i < GROUP; ++i) {
                    const uint32_t r = g * GROUP + i;
                    const uint32_t word = r < n ? mine[r] : 0;
                    const uint32_t valid = r < n ? word >> VALID_SHIFT : 0;
                    const uint32_t b = word & 0xFFFFu;
                    for (uint32_t q = 0; q < valid; ++q) {
                        noc_async_read(cache8[((b & 1) << 2) + q] + (static_cast<uint64_t>(b >> 1) << 10), to + i * RUN + q * 1024, 1024);
                    }
                    if (valid < 4) {
                        noc_async_read(zeros + valid * 1024, to + i * RUN + valid * 1024, (4 - valid) * 1024);
                    }
                    for (uint32_t row = 4 * i + valid; row < 4 * i + 4; ++row) {
                        mask[((row >> 4) << 9) + ((row & 15) << 4)] = 0xC2C8;  // -100.0
                    }
                }
                noc_async_read_barrier();
                cb_push_back(CT::in_cb, 16);
            }
        }

#elif defined(COMPILE_FOR_BRISC)
        // RT args: 0 region, 1 hub noc x, 2 hub noc y, 3 hub region, 4 this core's index, 5 complete blocks, 6 tile rows here,
        //          7.. the tile rows' numbers (16 arguments), 23 output-projection rows here (2), 24.. their offsets in the hub's
        //          region, 26 projection rows here, 27.. per row two offsets in the hub's region (where the row goes, and where
        //          it goes a second time; 0: nowhere)
        static void impl(const Args& a) {
            constexpr uint32_t OUT_CB = CT::out_cb;
            const uint32_t base = a[0];
            const uint32_t hx = a[1], hy = a[2], hub = a[3];
            const uint32_t j = a[4];
            uint32_t complete = a[5], rows = a[6];
            const uint64_t done0 = get_noc_addr(hx, hy, get_semaphore(CT::done_sem0)), done1 = get_noc_addr(hx, hy, get_semaphore(CT::done_sem1));
            volatile tt_l1_ptr uint32_t* stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + QC_STAMP);
            volatile tt_l1_ptr uint16_t* scores = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + QC_SCORES);
            volatile tt_l1_ptr uint16_t* hist = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + QC_HIST);
            // ---- the projection's rows, to their slots in the hub
            {
                const uint32_t rows_p = a[26];
#ifdef PD_FRONT
                pd_wait_ge(base + QC_GO, GO_PROJ);
#endif
                for (uint32_t i = 0; i < rows_p; ++i) {
                    cb_wait_front(OUT_CB, 1);
                    noc_async_write(get_read_ptr(OUT_CB), get_noc_addr(hx, hy, hub + a[27 + 2 * i]), 128);
                    if (a[28 + 2 * i]) {
                        noc_async_write(get_read_ptr(OUT_CB), get_noc_addr(hx, hy, hub + a[28 + 2 * i]), 128);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(OUT_CB, 1);
                }
                noc_semaphore_inc(done0, 1);
            }
#ifdef PD_QSA_LOCAL_LIST
            // The normal SCORE phase cannot advance until every writer reports done0.
            // On a direct ATTN signal no score or emit acknowledgment is expected.
            pd_wait_ge(base + QC_GO, GO_SCORE);
            if (pd_load(base + QC_GO) < GO_ATTN)
#endif
            {
                // the rows this core scores: the launch's, or derived from the count the hub sent before GO_PROJ (the projection's
                // rows above came after that GO)
                invalidate_l1_cache();
                const QcRows kr = qc_rows(rows, j, pd_load(base + QC_COMPLETE));
                if (kr.derived) {
                    complete = pd_load(base + QC_COMPLETE);
                }
                rows = kr.count;
                auto tile_row = [&](uint32_t r) { return kr.derived ? kr.first + r * QC_ROW_RING * 40 : a[7 + r]; };
                const uint32_t n = 32 * rows;

                // ---- the scores: fp32 rows from the compute kernel, rounded to bf16; a block that is not complete scores -100
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t first = 32 * tile_row(r);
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
                for (uint32_t r = 0; r < ROUNDS; ++r) {
                    pd_wait_ge(base + QC_GO, GB + r + 1);
                    if (pd_load(base + QC_GO) >= GO_EMIT) {
                        break;  // every block is kept (qc_all_kept): the hub skipped the rounds.  Never otherwise: GO passes this round
                                // only once this core has counted it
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
                pd_wait_ge(base + QC_GO, GO_EMIT);
                const uint32_t tau = pd_load(base + QC_PARAM);
                uint32_t quota = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + QC_PARAM + 16 + 2 * j);
                volatile tt_l1_ptr uint16_t* ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + QC_IDS);
                uint32_t c = 0;
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t first = 32 * tile_row(r);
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
            }
            // ---- the attention: this core's partial sums to its slot in the hub (qa_hub_compute.cpp's layout); zeros without blocks
            pd_wait_ge(base + QC_GO, GO_ATTN);
            uint32_t flag = 0;
            while (!(flag = pd_load(base + QC_FLAG))) {
            }
            const uint32_t groups = flag & 0xFF;
            const uint32_t slot = hub + QH_PART + j * 8192;
#ifdef PD_QSA_MAXSUB
            {
                // the raw scores (the compute kernel's first pass: six heads a group, the mask in) give this core's maximum a head; a core without blocks
                // reports the sentinel.  The hub counts on DONE 0 and answers with -M for the second pass.
                volatile tt_l1_ptr float* top = reinterpret_cast<volatile tt_l1_ptr float*>(base + QC_MAXOUT);
                pd_store(base + QC_MPROG + 4, 1 | (groups << 8));  // the flag seen, the groups it gave
                for (uint32_t h = 0; h < 8; ++h) {
                    top[h] = -3.0e38f;
                }
                for (uint32_t g = 0; g < groups; ++g) {
                    for (uint32_t h = 0; h < 6; ++h) {
                        cb_wait_front(OUT_CB, 1);
                        invalidate_l1_cache();
                        const volatile tt_l1_ptr float* row = reinterpret_cast<const volatile tt_l1_ptr float*>(get_read_ptr(OUT_CB));
                        float m = top[h];
                        for (uint32_t i = 0; i < 32; ++i) {
                            if (row[i] > m) {
                                m = row[i];
                            }
                        }
                        top[h] = m;
                        cb_pop_front(OUT_CB, 1);
                    }
                }
                pd_store(base + QC_MPROG + 4, 2 | (groups << 8));  // the raw scores read
                noc_async_write(base + QC_MAXOUT, get_noc_addr(hx, hy, hub + QH_MAXS + j * 64), 32);
                noc_async_writes_flushed();
                noc_semaphore_inc(done0, 1);
                pd_store(base + QC_MPROG + 4, 3 | (groups << 8));  // the maxima sent and counted
            }
#endif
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
            const uint32_t outs = a[23];
            for (uint32_t i = 0; i < outs; ++i) {
                cb_wait_front(OUT_CB, 1);
                noc_async_write(get_read_ptr(OUT_CB), get_noc_addr(hx, hy, hub + a[24 + i]), 128);
                noc_async_writes_flushed();
                cb_pop_front(OUT_CB, 1);
            }
            stamp[3] = static_cast<uint32_t>(pd_clock());
            noc_semaphore_inc(done0, 1);
            noc_async_atomic_barrier();
        }

#elif defined(COMPILE_FOR_TRISC)
        static constexpr uint32_t INDEX_HEADS = 4, KEY_TILES = 4, HEADS = 6, KT = 8, GT = 16;

#if defined(TRISC_MATH)
        // the first row of 32 values of dest tiles 0..3: d0 = relu(d0) + relu(d1) + relu(d2) + relu(d3)
        static inline void relu_sum4() {
            using namespace sfpi;
            constexpr uint32_t T = 32;
            for (int d = 0; d < 2; ++d) {
                vFloat v = dst_reg[0];
                v_if(v < 0.0f) { v = 0.0f; }
                v_endif;
                for (uint32_t h = 1; h < INDEX_HEADS; ++h) {
                    vFloat u = dst_reg[h * T];
                    v_if(u < 0.0f) { u = 0.0f; }
                    v_endif;
                    v = v + u;
                }
                dst_reg[0] = v;
                dst_reg++;
            }
        }
#endif

        // One L1 word on all three threads: spin until it is at least `value` (signed distance), return it.
        static FORCE_INLINE uint32_t wait_word(uint32_t addr, uint32_t value) {
            volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(addr);
            uint32_t v;
            while (static_cast<int32_t>((v = *p) - value) < 0) {
                asm volatile("fence");
            }
            return v;
        }

        // One L1 word on all three threads: spin until it is not zero, return it (it is written once a launch).
        static FORCE_INLINE uint32_t wait_set(uint32_t addr) {
            volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(addr);
            uint32_t v;
            while ((v = *p) == 0) {
                asm volatile("fence");
            }
            return v;
        }

        static FORCE_INLINE void to_pack() {
            tile_regs_commit();
            tile_regs_wait();
        }

        // One unit: kt weight tiles from the F ring, ten at a time, against the one-row activation tiles from a0; one row out.
        static FORCE_INLINE void unit(uint32_t a0, uint32_t kt) {
            tile_regs_acquire();
            for (uint32_t k0 = 0; k0 < kt; k0 += 10) {
                cb_wait_front(CT::f_cb, 10);
                for (uint32_t k = 0; k < 10; ++k) {
                    matmul_block(CT::act_cb, CT::f_cb, a0 + k0 + k, k, 0, 0, 1, 1, 1);
                }
                cb_pop_front(CT::f_cb, 10);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CT::out_cb, 1);
            pack_tile(0, CT::out_cb);
            cb_push_back(CT::out_cb, 1);
            tile_regs_release();
        }

        static FORCE_INLINE void pack_to(uint32_t cb) {
            PACK((llk_pack_hw_configure<DST_ACCUM_MODE>(cb)));
            PACK((llk_pack_init<PackMode::Default>(cb)));
            PACK((llk_pack_dest_init<DST_ACCUM_MODE, PackMode::Default>(cb)));
        }

        // RT args: 0 tile rows to score, 1 region, 2 output-projection units, 3.. their words (2 arguments): activation tile |
        //          weight tiles << 16; 5 projection units, 6.. their words (3 arguments)
        static void impl(const Args& a) {
            constexpr uint32_t K_CB = CT::k_cb, QI_CB = CT::qi_cb, OUT_CB = CT::out_cb, IN_CB = CT::in_cb, T_CB = CT::t_cb;
            constexpr uint32_t Q_CB = CT::q_cb, E_CB = CT::e_cb, ONES_CB = CT::ones_cb, MASK_CB = CT::mask_cb, F_CB = CT::f_cb;
            constexpr uint32_t ACT_CB = CT::act_cb;
            const uint32_t rows_word = a[0], base = a[1];
            compute_kernel_hw_startup<SrcOrder::Reverse>(QI_CB, K_CB, OUT_CB);
            UNPACK((get_local_cb_interface(QI_CB).fifo_rd_ptr = (base + R_QI) >> 4));
            UNPACK((get_local_cb_interface(Q_CB).fifo_rd_ptr = (base + R_Q) >> 4));
            UNPACK((get_local_cb_interface(ONES_CB).fifo_rd_ptr = (base + R_ONES) >> 4));
            UNPACK((get_local_cb_interface(MASK_CB).fifo_rd_ptr = (base + R_MASK) >> 4));
            UNPACK((get_local_cb_interface(ACT_CB).fifo_rd_ptr = (base + R_ACT) >> 4));

            // ---- the projections
            {
                const uint32_t units_p = a[5];
                if (units_p) {
                    wait_word(base + R_GO, GO_PROJ);
                    reconfig_data_format(F_CB, ACT_CB);
                    matmul_block_init(ACT_CB, F_CB, 0, 1, 1, 1);
                }
                for (uint32_t u = 0; u < units_p; ++u) {
                    const uint32_t word = a[6 + u];
                    unit(word & 0xFFFF, word >> 16);
                }
            }
#ifdef PD_QSA_LOCAL_LIST
            const bool local = wait_word(base + R_GO, GO_SCORE) >= GO_ATTN;
#else
            constexpr bool local = false;
            wait_word(base + R_GO, GO_SCORE);
#endif
            // the rows to score: the launch's count, or derived (the word's bits 8.. are this core's index) from the count of
            // complete blocks the hub sent before GO_PROJ
            asm volatile("fence");  // as wait_word: the word came over the NoC
            const uint32_t rows = local ? 0 : rows_to_score(rows_word, *reinterpret_cast<volatile uint32_t*>(base + R_COMPLETE));
            reconfig_data_format(K_CB, QI_CB);
            // ---- the index scoring
            for (uint32_t r = 0; r < rows; ++r) {
                matmul_block_init(QI_CB, K_CB, 1, 1, 1, 1);
                cb_wait_front(K_CB, KEY_TILES);
                tile_regs_acquire();
                for (uint32_t h = 0; h < INDEX_HEADS; ++h) {
                    for (uint32_t t = 0; t < KEY_TILES; ++t) {
                        matmul_block(QI_CB, K_CB, h * KEY_TILES + t, t, h, 1, 1, 1, 1);
                    }
                }
                relu_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(relu_sum4, 0, VectorMode::R)));
                to_pack();
                cb_reserve_back(OUT_CB, 1);
                pack_tile(0, OUT_CB);
                cb_push_back(OUT_CB, 1);
                tile_regs_release();
                cb_pop_front(K_CB, KEY_TILES);
            }

            // ---- the attention on the blocks the hub gave this core
            wait_word(base + R_GO, GB + 6);
            const uint32_t flag = wait_set(base + R_FLAG) & 0x7FFFFFFFu;
            const uint32_t groups = flag & 0xFF, partial = (flag >> 8) & 1;
            if (groups) {
                pack_to(T_CB);
                tilize_init(IN_CB, GT, T_CB);
                for (uint32_t g = 0; g < groups; ++g) {
                    cb_wait_front(IN_CB, GT);
                    cb_reserve_back(T_CB, GT);
                    tilize_block(IN_CB, GT, T_CB);
                    cb_push_back(T_CB, GT);
                    cb_pop_front(IN_CB, GT);
                }
                tilize_uninit(IN_CB, T_CB);
                cb_wait_front(T_CB, GT * groups);
                pack_to(E_CB);

                reconfig_data_format(T_CB, Q_CB);
#ifdef PD_QSA_MAXSUB
                // the progress word (the pack thread writes it): 1 the attention entered, 2 the raw scores pushed, 3 the shift seen, 4 exp pushed, 5 the sums pushed
                PACK((*reinterpret_cast<volatile uint32_t*>(base + R_MPROG) = 1));
                // the first pass: the raw scores (the mask in) to the writer, which takes each head's maximum and reports it; the hub answers with -M
                for (uint32_t g = 0; g < groups; ++g) {
                    matmul_block_init(Q_CB, T_CB, 1, 1, 1, 1);
                    tile_regs_acquire();
                    for (uint32_t h = 0; h < HEADS; ++h) {
                        for (uint32_t k = 0; k < KT; ++k) {
                            matmul_block(Q_CB, T_CB, h * KT + k, g * GT + KT + k, h, 1, 1, 1, 1);
                        }
                        if (partial && g + 1 == groups) {
                            matmul_block(Q_CB, MASK_CB, HEADS * KT, 0, h, 1, 1, 1, 1);
                        }
                    }
                    to_pack();
                    cb_reserve_back(OUT_CB, HEADS);
                    for (uint32_t h = 0; h < HEADS; ++h) {
                        pack_tile(h, OUT_CB);
                    }
                    cb_push_back(OUT_CB, HEADS);
                    tile_regs_release();
                }
                PACK((*reinterpret_cast<volatile uint32_t*>(base + R_MPROG) = 2));
                // all three TRISC threads run this line: the word must stay set once the hub has written it (a thread that cleared it here left the
                // other two spinning for good).  The reader clears it at the start of the next launch, as it does the attention flag.
                wait_set(base + R_SHIFT_FLAG);
                PACK((*reinterpret_cast<volatile uint32_t*>(base + R_MPROG) = 3));
#endif
                for (uint32_t g = 0; g < groups; ++g) {
                    matmul_block_init(Q_CB, T_CB, 1, 1, 1, 1);
                    tile_regs_acquire();
                    for (uint32_t h = 0; h < HEADS; ++h) {
                        for (uint32_t k = 0; k < KT; ++k) {
                            matmul_block(Q_CB, T_CB, h * KT + k, g * GT + KT + k, h, 1, 1, 1, 1);
                        }
                        if (partial && g + 1 == groups) {
                            matmul_block(Q_CB, MASK_CB, HEADS * KT, 0, h, 1, 1, 1, 1);
                        }
#ifdef PD_QSA_MAXSUB
                        matmul_block(Q_CB, ONES_CB, R_SHIFT_TILE + h, 0, h, 1, 1, 1, 1);  // -M added to every score of the head
#endif
                    }
                    exp_tile_init<false>();
                    for (uint32_t h = 0; h < HEADS; ++h) {
                        exp_tile<false, false, InputClamping::ClampToNegative, 2>(h, VectorMode::R);
                    }
                    to_pack();
                    cb_reserve_back(E_CB, HEADS);
                    for (uint32_t h = 0; h < HEADS; ++h) {
                        pack_tile(h, E_CB);
                    }
                    cb_push_back(E_CB, HEADS);
                    tile_regs_release();
                }
                cb_wait_front(E_CB, HEADS * groups);
#ifdef PD_QSA_MAXSUB
                PACK((*reinterpret_cast<volatile uint32_t*>(base + R_MPROG) = 4));
#endif

                reconfig_data_format(T_CB, E_CB);
                matmul_block_init(E_CB, T_CB, 0, 1, 1, 1);
                for (uint32_t h = 0; h < HEADS; ++h) {
                    tile_regs_acquire();
                    for (uint32_t g = 0; g < groups; ++g) {
                        for (uint32_t c = 0; c < KT; ++c) {
                            matmul_block(E_CB, T_CB, g * HEADS + h, g * GT + c, c, 0, 1, 1, 1);
                        }
                    }
                    to_pack();
                    for (uint32_t c = 0; c < KT; ++c) {
                        cb_reserve_back(OUT_CB, 1);
                        pack_tile(c, OUT_CB);
                        cb_push_back(OUT_CB, 1);
                    }
                    tile_regs_release();
                }
                reconfig_data_format(ONES_CB, E_CB);
                matmul_block_init(E_CB, ONES_CB, 0, 1, 1, 1);
                tile_regs_acquire();
                for (uint32_t h = 0; h < HEADS; ++h) {
                    for (uint32_t g = 0; g < groups; ++g) {
                        matmul_block(E_CB, ONES_CB, g * HEADS + h, 0, h, 0, 1, 1, 1);
                    }
                }
                to_pack();
                for (uint32_t h = 0; h < HEADS; ++h) {
                    for (uint32_t twice = 0; twice < 2; ++twice) {
                        cb_reserve_back(OUT_CB, 1);
                        pack_tile(h, OUT_CB);
                        cb_push_back(OUT_CB, 1);
                    }
                }
                tile_regs_release();
#ifdef PD_QSA_MAXSUB
                PACK((*reinterpret_cast<volatile uint32_t*>(base + R_MPROG) = 5));
#endif
                cb_pop_front(E_CB, HEADS * groups);
                cb_pop_front(T_CB, GT * groups);
            }

            // ---- the output projection's units
            const uint32_t units = a[2];
            if (units) {
                wait_word(base + R_GO, GO_OUT);
                reconfig_data_format(F_CB, ACT_CB);
                matmul_block_init(ACT_CB, F_CB, 0, 1, 1, 1);
            }
            for (uint32_t u = 0; u < units; ++u) {
                const uint32_t word = a[3 + u];
                unit(word & 0xFFFF, word >> 16);
            }
        }
#endif
    };  // class Op
};  // struct QsaStreamer

}  // namespace pd_blocks
