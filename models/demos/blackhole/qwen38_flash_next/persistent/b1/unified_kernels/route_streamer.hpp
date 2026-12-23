// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// RouteStreamer: a streamer core's part of the route launch (the attention pair's GR write, the MLP pair's GR read, the router,
// the ten selected experts and the shared expert, the MLP pair's GR write, and optional phases before and after), in the B1
// unified-kernel format.  The code is kernels/fl_reader.cpp (NCRISC), fl_writer.cpp (BRISC) and fl_compute.cpp (TRISC) as they
// were when this block was made, with their defines turned into compile-time arguments so that the block can share a kernel with
// other blocks.  The runtime arguments are the old kernels' own, in the same order (see those files' headers).
//
// NCRISC  two DRAM streams out of the core's bank, polled together: F, the fixed weights, into the F ring as the compute frees
//         chunks (no GO needed); W, the ten selected quarter-experts, when GO says the ids are in.
// BRISC   each 128-byte output tile to its place in the hub's L1 region; a phase's last tile raises its DONE counter.
// TRISC   the matvecs; the unpacker waits for GO itself (phase p of step s: GO >= PH s + p).
//
// Rows (MTP's verify pass, b1/MTP5.md 3.1, NOTES 29b): with rows R > 1 the block runs R rows a step, one route hub a row.  Row r's
// activation region is row 0's plus r x row_tiles 64-byte tiles, and its hub raises its own GO word there; each weight tile is
// unpacked once and applied to every row (matmul rt_dim = R, the row stride as kt_dim).  The experts are the rows' union
// (mr_union.h: hub 0 multicasts it after the rows' regions, with its count first): W01 streams once per union expert into
// a ring on w_cb and is applied to the rows that chose it, whose outputs leave; W2 units of the whole union stay on v_cb
// (padded to maxu units a step), so that each row sums its own ten experts in its own place order, then the shared down, as
// one row does: every row's sums are the one-row block's.  BRISC sends output (tile o, row r) to row r's hub.  rows = 1
// compiles to the one-row block: its compute is the served source as it is (impl), and the rows mode's is impl_rows.
//
// Stage S2's switch (route_reduce.hpp, b1/REDUCE.md; the define ROUTE_REDUCE, absent by default): with RR_UNION every streamer's
// reader merges the rows' tens itself (each hub multicasts its ten to its row's ids words with its own ids GO, as one row's
// does) and raises the union area's ready word for the compute; with RR_W2 the down projection waits for each place's own unit
// and runs its columns rows-major, and the writer sends those outputs in that order.
//
// Rows in one tile (b1/ROWTILE.md; the compute's act8_cb and out8_cb and the writer's out8_cb, 0 by default): at rows > 1 the fixed
// units multiply each weight tile once against an 8x32 bf16 tile whose rows 0 .. R - 1 are the rows' K tile, which the unpacker
// gathers from the rows' 1x32 tiles as it fills source B (row_tile.hpp's RowTile::Gather: nothing is staged in L1): the four
// MVMULs a fidelity phase of one row's 1x32 tile, for every row at once, with every row's sums as one row's.  A unit's outputs
// are 8x32 fp32 tiles on out8_cb (row r: face 0's and face 1's row r), which BRISC sends a row at a time in two 64-byte writes.
// The experts keep their 1x32 tiles (each row its own experts), and the unpacker and packer switch around them.
#pragma once

#include "block_common.hpp"
#include "row_tile.hpp"
#include "../../kernels/mr_union.h"
#include "route_reduce.hpp"

// Stage S2's switch (route_reduce.hpp): with the define ROUTE_REDUCE, a kernel that instantiates the rows mode puts the reader's
// named CT args rr_row_bytes and rr_ids_from_go after its ReaderCTArgs' last arguments; without it nothing.
#ifdef ROUTE_REDUCE
#define RS_REDUCE_READER_ARGS , get_named_compile_time_arg_val("rr_row_bytes"), get_named_compile_time_arg_val("rr_ids_from_go")
#else
#define RS_REDUCE_READER_ARGS
#endif

// A kernel that instantiates the rows mode puts these after its WriterCTArgs' and ComputeCTArgs' last arguments: with the define
// RS_ROW_TILE (b1/row_tile.py), rows in one tile and its named CT args; without it nothing, today's instantiation.
#ifdef RS_ROW_TILE
#define RS_ROW_TILE_WRITER_ARGS , get_named_compile_time_arg_val("out8_cb")
#define RS_ROW_TILE_COMPUTE_ARGS , get_named_compile_time_arg_val("act8_cb"), get_named_compile_time_arg_val("out8_cb")
#else
#define RS_ROW_TILE_WRITER_ARGS
#define RS_ROW_TILE_COMPUTE_ARGS
#endif

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#endif

// Diagnostic stamps (a probe defines RS_STAMPS, an L1 address on every streamer): the wall clock's low word at points of the
// rows mode's experts.  Not defined in any build that serves.  Words 0-15 are the experts'; words 16-63 (b1/ROWTILE.md) are the
// first RS_PHASES fixed phases': 16 + 8 p + r when the unpacker first saw row r's GO of phase p, 48 + p when it had unpacked the
// phase's last unit and 52 + p when the packer had packed it, and 56 + d the writer's last raise of DONE d.
#ifdef RS_STAMPS
#define RS_STAMP(i) (*reinterpret_cast<volatile uint32_t*>(RS_STAMPS + 4 * (i)) = *reinterpret_cast<volatile uint32_t*>(0xFFB121F0u))
#define RS_PHASES 4u
#else
#define RS_STAMP(i) ((void)0)
#endif

namespace pd_blocks {

struct RouteStreamer {
    static constexpr uint32_t N_SEL = 10, W01_TILES = 20, W2_TILES = 10, SHARE = W01_TILES + W2_TILES;
    static constexpr uint32_t OUT2 = 2, K2 = 5;
    // rows > 1: w_cb is a ring of whole W01 units; with the one-row buffer's N_SEL x SHARE pages, W_SLOTS of them
    static constexpr uint32_t W_SLOTS = N_SEL * SHARE / W01_TILES;
    static_assert(N_SEL * SHARE % W01_TILES == 0, "w_cb holds whole W01 units");

    // NCRISC.  f_ring: the F ring's tiles when a step's strip may be longer than the ring (it wraps, and it may be shared with
    // a block that runs before this one; 0: the ring is this block's alone and one step's share, as first built).  f_hold: the
    // fixed weights start to stream only once GO reaches this value (0: at once), so that a block on other cores of the same
    // launch has DRAM to itself until the hub's first GO.  f_hold_sem: the same, until this core's semaphore f_hold_sem - 1 is
    // set by another core of the launch (0: no such hold).  Both hold every step of a launch that runs several: step k's
    // chunks start at GO >= ph k + f_hold, or once the semaphore reaches k + 1.  rt_variant: one binary for launches of either
    // layer kind; ids_phase is then the runtime word after the layers' addresses (a[5 + 2 layers]), and the f_hold_sem hold
    // applies only when the word after it is not 0 (a GDN launch's hold; a QSA launch's attention holds the stream itself).
    // ids_phase 0 (rt_variant only): a lead launch or a helper core, which streams no experts.  The hold word's bit 1
    // (rt_variant only): the fixed weights wait for the route's first GO of the step.
    template <uint32_t f_cb_, uint32_t w_cb_, uint32_t go_from_ids_, uint32_t fch_, uint32_t f_depth_, uint32_t w_depth_,
              uint32_t f_depth_w_, uint32_t ph_, uint32_t ids_phase_, uint32_t f_ring_, uint32_t f_hold_ = 0, uint32_t f_hold_sem_ = 0,
              uint32_t rt_variant_ = 0, uint32_t rows_ = 1, uint32_t v_cb_ = 0, uint32_t maxu_ = 0, uint32_t w_slots_ = 0,
              uint32_t rr_row_bytes_ = 0, uint32_t rr_ids_from_go_ = 0>
    struct ReaderCTArgs {
        static constexpr uint32_t f_cb = f_cb_, w_cb = w_cb_, go_from_ids = go_from_ids_, fch = fch_;
        static constexpr uint32_t f_depth = f_depth_, w_depth = w_depth_, f_depth_w = f_depth_w_, ph = ph_, ids_phase = ids_phase_;
        static constexpr uint32_t f_ring = f_ring_, f_hold = f_hold_, f_hold_sem = f_hold_sem_, rt_variant = rt_variant_;
        // rows > 1: a[4] is the union's address and go_from_ids takes it to hub 0's GO word; v_cb holds maxu W2 units; w_cb is a
        // ring of w_slots W01 units (0: the one-row buffer's N_SEL x SHARE pages, W_SLOTS units)
        static constexpr uint32_t rows = rows_, v_cb = v_cb_, maxu = maxu_, w_slots = w_slots_ != 0 ? w_slots_ : W_SLOTS;
        static_assert(f_depth <= 7 && w_depth <= 7, "transaction ids 1-7 and 8-14");
        static_assert(rows >= 1 && rows <= MR_MAX_ROWS && (rows == 1 || maxu >= rows * N_SEL), "rows 1-5; maxu holds the largest union");
        // RR_UNION (route_reduce.hpp): row r's GO word is rr_row_bytes after row r - 1's (row 0's is the reader's go), and a row's ten
        // experts are rr_ids_from_go bytes after its GO word (mod 2^32)
        static constexpr uint32_t rr_row_bytes = rr_row_bytes_, rr_ids_from_go = rr_ids_from_go_;
        static_assert(!RR_ON(RR_UNION) || rows == 1 || rr_row_bytes != 0, "RR_UNION at rows > 1: the rows' stride");
    };

    // BRISC.  tensor_out: an output whose word has bit 31 set goes to a BF16 tile tensor (today's fused projection row); its
    // accessor args are the kernel's positional compile-time args from tensor_cta, its address follows the outputs.
    // tensor_ack: such a row's writes are acknowledged before its phase's DONE count, so another core of the same launch may
    // read the tensor once the hub has the count (0: they have only left this core, enough when the next launch reads it).
    // rows > 1: a[5] the union's address, a[6] the index of the first of the ten experts' outputs, a[7 ..] rows 1 .. R - 1's
    // hubs (x, y); the outputs follow.  A projection row's tensor output (bit 31) is not taken at rows > 1 yet.
    // out8_cb (rows > 1, 0: off): rows in one tile; every output but the experts' and the shared down's (X4) comes as one 8x32
    // fp32 page on out8_cb, which holds every row.
    template <uint32_t out_cb_, uint32_t done_sem0_, bool tensor_out_, uint32_t tensor_cta_, bool tensor_ack_ = false, uint32_t rows_ = 1,
              uint32_t out8_cb_ = 0>
    struct WriterCTArgs {
        static constexpr uint32_t out_cb = out_cb_, done_sem0 = done_sem0_, tensor_cta = tensor_cta_;
        static constexpr bool tensor_ack = tensor_ack_;
        static constexpr bool tensor_out = tensor_out_;
        static constexpr uint32_t rows = rows_;
        static constexpr uint32_t out8_cb = out8_cb_;
        static_assert(out8_cb == 0 || (rows > 1 && out8_cb != out_cb), "rows in one tile: rows > 1, a CB of its own");
    };

    // TRISC.  tail: fixed phases after the step's own (the next layer's attention GR read, and with 3 its GDN projection); pre: 1
    // for a fixed phase before the step's own (a GDN layer's output projection); f_ring as for the reader.  stride: GO values a
    // step when a launch runs several (0: 2 pairs + 5, the step's own phases; with pre or tail it must cover them too, and the
    // reader's ph and the hub's step stride must be the same).  rt_variant: one binary for launches of either layer kind (tail 3
    // and pre 1, the layout's maxima): the counts are always the fixed phases', the tail's three and the output projection's,
    // then a word that is 1 when the launch has its output projection (it moves every later GO value by one), with bit 1 set
    // for a lead launch (the tail phases alone: no experts and no shared down), then the units.
    template <uint32_t f_cb_, uint32_t w_cb_, uint32_t act_cb_, uint32_t out_cb_, uint32_t go_off_, uint32_t hp_, uint32_t pairs_,
              uint32_t tail_, uint32_t pre_, uint32_t f_ring_, uint32_t stride_ = 0, uint32_t w_fidelity_ = 0, uint32_t rt_variant_ = 0,
              uint32_t rows_ = 1, uint32_t row_tiles_ = 0, uint32_t v_cb_ = 0, uint32_t maxu_ = 0, uint32_t act8_cb_ = 0,
              uint32_t out8_cb_ = 0>
    struct ComputeCTArgs {
        static constexpr uint32_t f_cb = f_cb_, w_cb = w_cb_, act_cb = act_cb_, out_cb = out_cb_, go_off = go_off_, hp = hp_;
        static constexpr uint32_t pairs = pairs_, tail = tail_, pre = pre_, f_ring = f_ring_, stride = stride_;
        // w_fidelity: the expert weights' (w_cb, bfp4) matmul fidelity: 0 the kernel's MATH_FIDELITY; 3 HiFi3, which gives HiFi4's
        // bits for a bfp4 weight (NOTES 27).  The fixed weights (f_cb) always take MATH_FIDELITY.
        static constexpr uint32_t w_fidelity = w_fidelity_;
        static constexpr uint32_t rt_variant = rt_variant_;
        static_assert(rt_variant == 0 || (tail_ == 3 && pre_ == 1), "rt_variant: the layout has the tail's three counts and the output projection's");
        // rows > 1: row r's activations are row_tiles tiles after row r - 1's (its GO word too); the union follows the rows'
        // regions; v_cb holds maxu W2 units
        static constexpr uint32_t rows = rows_, row_tiles = row_tiles_, v_cb = v_cb_, maxu = maxu_;
        static_assert(rows >= 1 && rows <= MR_MAX_ROWS && (rows == 1 || (row_tiles != 0 && maxu >= rows * N_SEL)), "rows 1-5 (mr_union.h)");
        // act8_cb (rows > 1, 0: off): rows in one tile; act8_cb an 8x32 bf16 CB that gives the matmul init in0's geometry (no tile
        // is written to it), out8_cb the units' 8x32 fp32 outputs.
        static constexpr uint32_t act8_cb = act8_cb_, out8_cb = out8_cb_;
        static_assert(act8_cb == 0 || (rows > 1 && out8_cb != 0 && act8_cb != act_cb && out8_cb != out_cb),
                      "rows in one tile: rows > 1, CBs of their own");
    };

    template <typename CT, bool IsActiveCore>
    class Op {
    public:
        void operator()(const Args& a) {
            if constexpr (IsActiveCore) {
#if defined(COMPILE_FOR_TRISC)
                if constexpr (CT::rows > 1) {  // the compute's rows mode has its own function: rows = 1 is the served impl
                    impl_rows(a);
                } else {
                    impl(a);
                }
#else
                impl(a);
#endif
            }
        }

    private:
#if defined(COMPILE_FOR_NCRISC)
#ifdef ROUTE_REDUCE
        // The experts' GO: hub 0's ids phase, or with RR_UNION at rows > 1 every row's (each hub raises its own with its ten).
        static FORCE_INLINE bool ids_in(uint32_t go, uint32_t value) {
            if constexpr (CT::rows > 1 && RR_ON(RR_UNION)) {
                for (uint32_t r = 0; r < CT::rows; ++r) {
                    if (static_cast<int32_t>(pd_load(go + r * CT::rr_row_bytes) - value) < 0) {
                        return false;
                    }
                }
                return true;
            } else {
                return static_cast<int32_t>(pd_load(go) - value) >= 0;
            }
        }
#endif
        static void impl(const Args& a) {
            constexpr uint32_t F_TRID = 1, W_TRID = 8;
            constexpr uint32_t FCH = CT::fch, F_DEPTH = CT::f_depth, W_DEPTH = CT::w_depth, F_DEPTH_W = CT::f_depth_w;
            const uint32_t n_steps = a[0];
            const uint32_t bank = a[1];
            const uint32_t f_tiles = a[3];
            const uint32_t layers = a[2];
            const uint32_t ids_phase = CT::rt_variant != 0 ? a[5 + 2 * layers] : CT::ids_phase;
            // rt_variant's hold word: bit 0 the f_hold_sem hold; bit 1 a hold until the route's first GO of the step (a helper
            // core in a QSA layer's launch: it runs no attention, and the attention keeps DRAM to itself)
            [[maybe_unused]] const uint32_t hold_word = CT::rt_variant != 0 ? a[6 + 2 * layers] : 1;
            [[maybe_unused]] const bool hold_sem = (hold_word & 1) != 0;
            [[maybe_unused]] const bool hold_go = CT::rt_variant != 0 && (hold_word & 2) != 0;
            auto f_of = [&](uint32_t l) { return get_noc_addr_from_bank_id<true>(bank, a[5 + 2 * l]); };
            auto w_of = [&](uint32_t l) { return get_noc_addr_from_bank_id<true>(bank, a[6 + 2 * l]); };
            uint32_t f_layer = 0, w_layer = 0;
            uint64_t f_src = f_of(0), w_src = w_of(0);
            const uint32_t ids_addr = a[4];
            const uint32_t go = ids_addr + CT::go_from_ids;
            const uint32_t f_tile = get_tile_size(CT::f_cb), w_tile = get_tile_size(CT::w_cb);
            const uint32_t f_l1 = get_write_ptr(CT::f_cb), w_l1 = get_write_ptr(CT::w_cb);
            const uint32_t f_chunk = FCH * f_tile;
            const uint32_t nf = f_tiles / FCH;  // chunks a step (= ring slots when f_ring is 0)
            // f_ring: the ring may be shared with a block before this one (it starts where that block's chunks end)
            const auto ring = Ring<(CT::f_ring != 0 ? CT::f_ring / FCH : 1)>::at(CT::f_cb, f_chunk);
            const uint32_t f_end = nf * n_steps;

            uint32_t f_step = 0;  // the step whose chunks are issued next
            auto f_open = [&]() -> bool {  // may step f_step's chunks be issued (the holds)?
                if constexpr (CT::f_hold != 0) {
                    if (static_cast<int32_t>(pd_load(go) - (CT::ph * f_step + CT::f_hold)) < 0) {
                        return false;
                    }
                }
                if constexpr (CT::f_hold_sem != 0) {
                    if (hold_sem && static_cast<int32_t>(pd_load(get_semaphore(CT::f_hold_sem - 1)) - (f_step + 1)) < 0) {
                        return false;
                    }
                }
                if constexpr (CT::rt_variant != 0) {
                    if (hold_go && static_cast<int32_t>(pd_load(go) - (CT::ph * f_step + 1)) < 0) {
                        return false;
                    }
                }
                return true;
            };
            uint32_t f_iss = 0, f_land = 0, f_slot = 0;
            // rt_variant's ids phase 0: a lead launch (the tail phases alone), which streams no experts
            constexpr bool ROWS = CT::rows > 1;
            uint32_t w_n = ROWS ? 0 : 2 * N_SEL;  // W units a step: W01 then W2 of each selected expert (rows: of each union expert)
            uint32_t w_step = (CT::rt_variant != 0 && ids_phase == 0) ? n_steps : 0, w_iss = w_n, w_land = w_n;
            uint32_t w_open = 0;  // tiles issued and not yet pushed
            uint32_t ids[ROWS ? MR_MAX_ROWS * N_SEL : N_SEL];  // rows: the union's words
            [[maybe_unused]] uint32_t u = 0, w_ring_n = 0, v_open = 0;
            // rows: W01 units in a ring of whole units on w_cb (its pages hold an exact number of units), W2 units in place on v_cb
            [[maybe_unused]] const auto w_ring = Ring<(ROWS ? CT::w_slots : 1)>::at(CT::w_cb, W01_TILES * w_tile);
            [[maybe_unused]] const uint32_t v_l1 = ROWS ? get_write_ptr(CT::v_cb) : 0;
            if constexpr (ROWS && RR_ON(RR_UNION)) {
                // the union's ready word starts the launch at zero (the compute reaches its first wait only after pages this RISC
                // pushes later)
                pd_store(ids_addr + route_reduce::RR_READY, 0);
            }
            while (f_land < f_end || w_step < n_steps || w_land < w_n) {
                if (w_land == w_n && w_step < n_steps &&
#ifdef ROUTE_REDUCE
                    ids_in(go, CT::ph * w_step + ids_phase)) {
#else
                    static_cast<int32_t>(pd_load(go) - (CT::ph * w_step + ids_phase)) >= 0) {
#endif
                    if constexpr (ROWS) {
                        if constexpr (RR_ON(RR_UNION)) {
                            // every row's ten is in its region's ids words (its hub's multicast, before its GO): merge them into the
                            // union area, which the compute and the writer read, then raise the area's ready word for the compute
                            static uint32_t seen[128];
                            RS_STAMP(13);
                            invalidate_l1_cache();
                            mr_merge(reinterpret_cast<const uint32_t*>(go + CT::rr_ids_from_go), CT::rows, CT::rr_row_bytes / 4,
                                     reinterpret_cast<volatile uint32_t*>(ids_addr), seen);
                            asm volatile("fence");  // the union's words before the ready word
                            pd_store(ids_addr + route_reduce::RR_READY, w_step + 1);
                        }
                        u = pd_load(ids_addr);
                        for (uint32_t i = 0; i < u; ++i) {
                            ids[i] = pd_load(ids_addr + 4 + 4 * i);
                        }
                        w_n = 2 * u;
                        RS_STAMP(0);
                    } else {
                        for (uint32_t i = 0; i < N_SEL; ++i) {
                            ids[i] = pd_load(ids_addr + 4 * i);
                        }
                    }
                    w_iss = w_land = 0;
                    w_src = w_of(w_layer);
                    w_layer = w_layer + 1 == layers ? 0 : w_layer + 1;
                    ++w_step;
                }
                const bool w_busy = w_land < w_n;
                bool issued = false;
                if constexpr (ROWS) {
                    if (w_iss < w_n && w_iss - w_land < W_DEPTH) {
                        const bool first = w_iss < u;
                        const uint32_t i = first ? w_iss : w_iss - u;
                        if (first ? cb_pages_reservable_at_back(CT::w_cb, w_open + W01_TILES) : cb_pages_reservable_at_back(CT::v_cb, v_open + W2_TILES)) {
                            const uint64_t src = w_src + (mr_id(ids[i]) * SHARE + (first ? 0 : W01_TILES)) * w_tile;
                            noc_async_read_set_trid(W_TRID + w_iss % W_DEPTH);
                            if (first) {
                                noc_async_read(src, w_ring.addr(w_ring_n++), W01_TILES * w_tile);
                                w_open += W01_TILES;
                            } else {
                                if (i == 0) {
                                    RS_STAMP(1);
                                }
                                noc_async_read(src, v_l1 + i * W2_TILES * w_tile, W2_TILES * w_tile);
                                v_open += W2_TILES;
                            }
                            ++w_iss;
                            issued = true;
                        }
                    }
                } else if (w_iss < 2 * N_SEL && w_iss - w_land < W_DEPTH) {
                    const bool first = w_iss < N_SEL;
                    const uint32_t i = first ? w_iss : w_iss - N_SEL;
                    const uint32_t n = first ? W01_TILES : W2_TILES;
                    if (cb_pages_reservable_at_back(CT::w_cb, w_open + n)) {
                        const uint32_t slot = first ? i * W01_TILES : N_SEL * W01_TILES + i * W2_TILES;
                        noc_async_read_set_trid(W_TRID + w_iss % W_DEPTH);
                        noc_async_read(w_src + (ids[i] * SHARE + (first ? 0 : W01_TILES)) * w_tile, w_l1 + slot * w_tile, n * w_tile);
                        w_open += n;
                        ++w_iss;
                        issued = true;
                    }
                }
                if (!issued && f_iss < f_end && f_iss - f_land < (w_busy ? F_DEPTH_W : F_DEPTH) &&
                    cb_pages_reservable_at_back(CT::f_cb, FCH * (f_iss - f_land + 1)) && f_open()) {
                    noc_async_read_set_trid(F_TRID + f_iss % F_DEPTH);
                    if constexpr (CT::f_ring != 0) {
                        noc_async_read(f_src + f_slot * f_chunk, ring.addr(f_iss), f_chunk);
                    } else {  // the ring is this block's alone and one step's share: chunk f_slot keeps its slot
                        noc_async_read(f_src + f_slot * f_chunk, f_l1 + f_slot * f_chunk, f_chunk);
                    }
                    if (++f_slot == nf) {
                        f_slot = 0;
                        f_layer = f_layer + 1 == layers ? 0 : f_layer + 1;
                        f_src = f_of(f_layer);
                        ++f_step;
                    }
                    ++f_iss;
                }
                if (w_land < w_iss && ncrisc_noc_read_with_transaction_id_flushed(noc_index, W_TRID + w_land % W_DEPTH)) {
                    if constexpr (ROWS) {
                        if (w_land < u) {
                            cb_push_back(CT::w_cb, W01_TILES);
                            w_open -= W01_TILES;
                        } else {
                            cb_push_back(CT::v_cb, W2_TILES);
                            v_open -= W2_TILES;
                        }
                        ++w_land;
                        if (w_land == u) {
                            RS_STAMP(2);
                        }
                        if (w_land == w_n) {
                            RS_STAMP(3);
                        }
                        if (w_land == w_n && u < CT::maxu) {  // the rest of the step's maxu units, empty: the compute pops them all
                            cb_push_back(CT::v_cb, (CT::maxu - u) * W2_TILES);
                        }
                    } else {
                        const uint32_t n = w_land < N_SEL ? W01_TILES : W2_TILES;
                        cb_push_back(CT::w_cb, n);
                        w_open -= n;
                        ++w_land;
                    }
                }
                if (f_land < f_iss && ncrisc_noc_read_with_transaction_id_flushed(noc_index, F_TRID + f_land % F_DEPTH)) {
                    cb_push_back(CT::f_cb, FCH);
                    ++f_land;
                }
            }
            invalidate_l1_cache();
            noc_async_read_set_trid(0);
        }

#elif defined(COMPILE_FOR_BRISC)
        template <typename Tensor>
        static FORCE_INLINE void run(const Args& a, uint32_t n_steps, uint32_t hx, uint32_t hy, uint32_t base, uint32_t n,
                                     [[maybe_unused]] const Tensor& tensor) {
            for (uint32_t s = 0; s < n_steps; ++s) {
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t off = a[5 + 2 * i];
                    const uint32_t word = a[6 + 2 * i];
                    const uint32_t phase = word & 0xF;
                    cb_wait_front(CT::out_cb, 1);
                    if constexpr (CT::tensor_out) {
#ifdef PD_FRONT
                        if (word & 0x40000000u) {
                            const uint32_t page = get_read_ptr(CT::out_cb);
                            noc_async_write(page, get_noc_addr(PD_RELAY_X, PD_RELAY_Y, base + off), 128);
                            const uint32_t second = word & 0x3ffffff0u;
                            if (second) {
                                noc_async_write(page, get_noc_addr(PD_RELAY_X, PD_RELAY_Y, base + second), 128);
                            }
                            noc_async_writes_flushed();
                            if (phase) {
                                noc_async_write_barrier();
                                noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(CT::done_sem0 + phase - 1)), 1);
                            }
                            cb_pop_front(CT::out_cb, 1);
                            continue;
                        }
#endif
                        if (word & 0x80000000u) {
                            invalidate_l1_cache();
                            const uint32_t page = get_read_ptr(CT::out_cb);
                            volatile tt_l1_ptr uint32_t* f = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
                            // BF16 truncation, two adjacent values per little-endian store.
                            // Read both FP32 words before overwriting the earlier slot.
                            #pragma GCC unroll 4
                            for (uint32_t v = 0; v < 16; ++v) {
                                const uint32_t lo = f[2 * v], hi = f[2 * v + 1];
                                f[v] = (lo >> 16) | (hi & 0xffff0000u);
                            }
                            noc_async_write(page, tensor.get_noc_addr(off, 0), 32);
                            noc_async_write(page + 32, tensor.get_noc_addr(off, 512), 32);
                            if constexpr (CT::tensor_ack) {
                                noc_async_write_barrier();
                            } else {
                                noc_async_writes_flushed();
                            }
                            if (phase) {
                                noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(CT::done_sem0 + phase - 1)), 1);
                            }
                            cb_pop_front(CT::out_cb, 1);
                            continue;
                        }
                    }
                    noc_async_write(get_read_ptr(CT::out_cb), get_noc_addr(hx, hy, base + off + (s & 1) * (word & ~0xFu)), 128);
                    noc_async_writes_flushed();
                    if (phase) {  // same NoC, same virtual channel, same destination: the increment lands after the tiles
                        noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(CT::done_sem0 + phase - 1)), 1);
                    }
                    cb_pop_front(CT::out_cb, 1);
                }
            }
        }

        // Rows in one tile: an 8x32 fp32 output page, row r to row r's hub (its 1x32 tile there: face 0's row r, then face 1's), or
        // with bit 31 row r of a projection row's BF16 tile, converted in place; a row's DONE count rises after its writes, as below.
        template <typename Tensor>
        static FORCE_INLINE void out8(uint32_t off, uint32_t word, uint32_t s, uint32_t base, const uint32_t* hx, const uint32_t* hy,
                                      [[maybe_unused]] const Tensor& tensor) {
            constexpr uint32_t R = CT::rows;
            const uint32_t phase = word & 0xF;
            cb_wait_front(CT::out8_cb, 1);
            const uint32_t page = get_read_ptr(CT::out8_cb);
            if constexpr (CT::tensor_out) {
                if (word & 0x80000000u) {
                    invalidate_l1_cache();
                    for (uint32_t r = 0; r < R; ++r) {
                        for (uint32_t f = 0; f < 2; ++f) {
                            const uint32_t seg = page + f * RowTile::OUT_FACE + r * RowTile::OUT_ROW;
                            volatile tt_l1_ptr uint32_t* v32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(seg);
                            volatile tt_l1_ptr uint16_t* v16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(seg);
                            for (uint32_t v = 0; v < 16; ++v) {  // ascending: value v's two bytes lie below word v
                                v16[v] = static_cast<uint16_t>(v32[v] >> 16);
                            }
                            noc_async_write(seg, tensor.get_noc_addr(off, 512 * f + 32 * r), 32);
                        }
                        if constexpr (CT::tensor_ack) {
                            noc_async_write_barrier();
                        } else {
                            noc_async_writes_flushed();
                        }
                        if (phase) {
                            noc_semaphore_inc(get_noc_addr(hx[r], hy[r], get_semaphore(CT::done_sem0 + phase - 1)), 1);
                            RS_STAMP(56 + phase - 1);
                        }
                    }
                    cb_pop_front(CT::out8_cb, 1);
                    return;
                }
            }
            for (uint32_t r = 0; r < R; ++r) {
                const uint64_t dst = get_noc_addr(hx[r], hy[r], base + off + (s & 1) * (word & ~0xFu));
                noc_async_write(page + r * RowTile::OUT_ROW, dst, 64);
                noc_async_write(page + RowTile::OUT_FACE + r * RowTile::OUT_ROW, dst + 64, 64);
                noc_async_writes_flushed();
                if (phase) {
                    noc_semaphore_inc(get_noc_addr(hx[r], hy[r], get_semaphore(CT::done_sem0 + phase - 1)), 1);
                    RS_STAMP(56 + phase - 1);
                }
            }
            cb_pop_front(CT::out8_cb, 1);
        }

        // rows > 1: output i goes to every row's hub, rows in order (the compute's order: a unit's tiles, rows inside a tile);
        // the ten experts' outputs (w01_first on) follow the union instead: each union expert's chosen rows, each to its place.
        // A row's DONE count for a phase rises after its last tile of the phase, as one row's does.
        template <typename Tensor>
        static FORCE_INLINE void run_rows(const Args& a, uint32_t n_steps, uint32_t base, uint32_t n, [[maybe_unused]] const Tensor& tensor) {
            constexpr uint32_t R = CT::rows, OUT0 = 7 + 2 * (R - 1);
            const uint32_t union_addr = a[5], w01_first = a[6];
            uint32_t hx[R], hy[R];
            hx[0] = a[1];
            hy[0] = a[2];
            for (uint32_t r = 1; r < R; ++r) {
                hx[r] = a[7 + 2 * (r - 1)];
                hy[r] = a[8 + 2 * (r - 1)];
            }
            for (uint32_t s = 0; s < n_steps; ++s) {
                for (uint32_t i = 0; i < n; ++i) {
                    if (i == w01_first) {
                        uint32_t place_off[N_SEL];
                        for (uint32_t p = 0; p < N_SEL; ++p) {
                            place_off[p] = a[OUT0 + 2 * (i + p)];
                        }
                        const uint32_t done_phase = a[OUT0 + 2 * (i + N_SEL - 1) + 1] & 0xF;
                        cb_wait_front(CT::out_cb, 1);  // the compute read the union before its first output: it is in L1
                        RS_STAMP(11);
                        invalidate_l1_cache();
                        const uint32_t u = pd_load(union_addr);
                        uint32_t count[R] = {};
                        for (uint32_t e = 0; e < u; ++e) {
                            const uint32_t word = pd_load(union_addr + 4 + 4 * e);
                            for (uint32_t r = 0; r < R; ++r) {
                                const uint32_t p = mr_place(word, r);
                                if (p == MR_NOT_CHOSEN) {
                                    continue;
                                }
                                cb_wait_front(CT::out_cb, 1);
                                noc_async_write(get_read_ptr(CT::out_cb), get_noc_addr(hx[r], hy[r], base + place_off[p]), 128);
                                noc_async_writes_flushed();
                                if (++count[r] == N_SEL && done_phase) {
                                    noc_semaphore_inc(get_noc_addr(hx[r], hy[r], get_semaphore(CT::done_sem0 + done_phase - 1)), 1);
                                    RS_STAMP(56 + done_phase - 1);
                                }
                                cb_pop_front(CT::out_cb, 1);
                            }
                        }
                        i += N_SEL - 1;
                        continue;
                    }
                    if constexpr (RR_ON(RR_W2)) {
                        if (i == w01_first + N_SEL) {  // the down projection's OUT2 outputs, rows-major, as the compute packs them
                            for (uint32_t r = 0; r < R; ++r) {
                                for (uint32_t o = 0; o < OUT2; ++o) {
                                    const uint32_t off = a[OUT0 + 2 * (i + o)], word = a[OUT0 + 2 * (i + o) + 1], phase = word & 0xF;
                                    cb_wait_front(CT::out_cb, 1);
                                    noc_async_write(get_read_ptr(CT::out_cb), get_noc_addr(hx[r], hy[r], base + off + (s & 1) * (word & ~0xFu)), 128);
                                    noc_async_writes_flushed();
                                    if (phase) {
                                        noc_semaphore_inc(get_noc_addr(hx[r], hy[r], get_semaphore(CT::done_sem0 + phase - 1)), 1);
                                    }
                                    cb_pop_front(CT::out_cb, 1);
                                }
                            }
                            i += OUT2 - 1;
                            continue;
                        }
                    }
                    const uint32_t off = a[OUT0 + 2 * i];
                    const uint32_t word = a[OUT0 + 2 * i + 1];
                    const uint32_t phase = word & 0xF;
                    if constexpr (CT::out8_cb != 0) {
                        if (i < w01_first + N_SEL || i >= w01_first + N_SEL + OUT2) {  // a fixed unit's: every row in one 8x32 page
                            out8(off, word, s, base, hx, hy, tensor);
                            continue;
                        }
                    }
                    for (uint32_t r = 0; r < R; ++r) {
                        cb_wait_front(CT::out_cb, 1);
                        if constexpr (CT::tensor_out) {
                            if (word & 0x80000000u) {  // a projection row: row r of the tile (R < 16: face 0's and face 1's row r)
                                invalidate_l1_cache();
                                const uint32_t page = get_read_ptr(CT::out_cb);
                                volatile tt_l1_ptr uint32_t* f = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
                                volatile tt_l1_ptr uint16_t* h = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(page);
                                for (uint32_t v = 0; v < 32; ++v) {
                                    h[v] = static_cast<uint16_t>(f[v] >> 16);
                                }
                                noc_async_write(page, tensor.get_noc_addr(off, 32 * r), 32);
                                noc_async_write(page + 32, tensor.get_noc_addr(off, 512 + 32 * r), 32);
                                if constexpr (CT::tensor_ack) {
                                    noc_async_write_barrier();
                                } else {
                                    noc_async_writes_flushed();
                                }
                                if (phase) {
                                    noc_semaphore_inc(get_noc_addr(hx[r], hy[r], get_semaphore(CT::done_sem0 + phase - 1)), 1);
                                    RS_STAMP(56 + phase - 1);
                                }
                                cb_pop_front(CT::out_cb, 1);
                                continue;
                            }
                        }
                        noc_async_write(get_read_ptr(CT::out_cb), get_noc_addr(hx[r], hy[r], base + off + (s & 1) * (word & ~0xFu)), 128);
                        noc_async_writes_flushed();
                        if (phase) {
                            noc_semaphore_inc(get_noc_addr(hx[r], hy[r], get_semaphore(CT::done_sem0 + phase - 1)), 1);
                            RS_STAMP(56 + phase - 1);
                        }
                        cb_pop_front(CT::out_cb, 1);
                    }
                }
            }
        }

        static void impl(const Args& a) {
            const uint32_t n_steps = a[0];
            const uint32_t hx = a[1], hy = a[2];
            const uint32_t base = a[3];
            const uint32_t n = a[4];
            if constexpr (CT::rows > 1) {
                constexpr uint32_t OUT0 = 7 + 2 * (CT::rows - 1);
                if constexpr (CT::tensor_out) {
                    constexpr auto tensor_args = TensorAccessorArgs<CT::tensor_cta>();
                    const auto tensor = TensorAccessor(tensor_args, a[OUT0 + 2 * n], 2048);
                    run_rows(a, n_steps, base, n, tensor);
                } else {
                    run_rows(a, n_steps, base, n, 0u);
                }
                noc_async_atomic_barrier();
                RS_STAMP(12);
                return;
            }
            if constexpr (CT::tensor_out) {
                constexpr auto tensor_args = TensorAccessorArgs<CT::tensor_cta>();
                const auto tensor = TensorAccessor(tensor_args, a[5 + 2 * n], 2048);
                run(a, n_steps, hx, hy, base, n, tensor);
            } else {
                run(a, n_steps, hx, hy, base, n, 0u);
            }
            noc_async_atomic_barrier();
        }

#elif defined(COMPILE_FOR_TRISC)
        static FORCE_INLINE void wait_go([[maybe_unused]] uint32_t addr, [[maybe_unused]] uint32_t value) {
#ifdef TRISC_UNPACK
            volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(addr);
            while (static_cast<int32_t>(*p - value) < 0) {
                asm volatile("fence");
            }
#endif
        }

        // matmul_block_init / matmul_block (one tile, no transpose) at the expert weights' fidelity when W (W_FIDELITY != 0): the same
        // unpacker calls, and the math programmed for that fidelity, dynamic throttle included.  Every switch between the weights' CBs goes
        // through an init, so the fixed weights' matmuls always run at the kernel's MATH_FIDELITY.
        template <bool W>
        static FORCE_INLINE void mm_init(uint32_t cb) {
            if constexpr (W && CT::w_fidelity != 0) {
                constexpr auto F = static_cast<ckernel::MathFidelity>(CT::w_fidelity);
                state_configure(cb, CT::act_cb, __builtin_LINE());
                UNPACK((llk_unpack_AB_matmul_init(CT::act_cb, cb, 0, 1, 1, 1)));
                MATH((llk_math_matmul_init<F, MM_THROTTLE>(CT::act_cb, cb, 0, 1, 1)));
        #ifdef ARCH_BLACKHOLE
                MATH((throttled_mop_status = 0));
        #endif
            } else {
                matmul_block_init(CT::act_cb, cb, 0, 1, 1, 1);
            }
        }
        #ifdef TRISC_MATH
        template <ckernel::MathFidelity F>
        static FORCE_INLINE void mm_math(uint32_t cb, uint32_t idst) {
        #ifdef ARCH_BLACKHOLE
            if (*(throttle_ptr) % 2) {
                if (throttled_mop_status != 1) {
                    llk_math_matmul_init<F, MM_THROTTLE_MAX>(CT::act_cb, cb, 0, 1, 1);
                    throttled_mop_status = 1;
                }
                llk_math_matmul<F, MM_THROTTLE_MAX>(idst, 1, 1);
                return;
            }
            if (throttled_mop_status != 0) {
                llk_math_matmul_init<F, MM_THROTTLE>(CT::act_cb, cb, 0, 1, 1);
                throttled_mop_status = 0;
            }
        #endif
            llk_math_matmul<F, MM_THROTTLE>(idst, 1, 1);
        }
        #endif
        template <bool W>
        static FORCE_INLINE void mm(uint32_t cb, uint32_t i0, uint32_t i1, uint32_t idst) {
            if constexpr (W && CT::w_fidelity != 0) {
                state_configure(cb, CT::act_cb, __builtin_LINE());
                UNPACK((llk_unpack_AB_matmul(CT::act_cb, cb, i0, i1, 1, 1, 1)));
                MATH((mm_math<static_cast<ckernel::MathFidelity>(CT::w_fidelity)>(cb, idst)));
            } else {
                matmul_block(CT::act_cb, cb, i0, i1, idst, 0, 1, 1, 1);
            }
        }

        static FORCE_INLINE void emit(uint32_t n) {
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t o = 0; o < n; ++o) {  // one page at a time: a core's outputs a step need not divide the ring
                cb_reserve_back(CT::out_cb, 1);
                pack_tile(o, CT::out_cb);
                cb_push_back(CT::out_cb, 1);
            }
            tile_regs_release();
        }

        template <bool SIGMOID, bool W = false>
        static FORCE_INLINE void unit(uint32_t cb, uint32_t a0, uint32_t kt, uint32_t n_out) {
            if constexpr (CT::f_ring != 0) {
                // The ring is shorter than a step's strip: ten tiles at a time (the reader's chunk; kt is a multiple of ten), so no
                // batch lies on both sides of the ring's end.
                tile_regs_acquire();
                for (uint32_t o = 0; o < n_out; ++o) {
                    for (uint32_t k0 = 0; k0 < kt; k0 += 10) {
                        cb_wait_front(cb, 10);
                        for (uint32_t k = 0; k < 10; ++k) {
                            mm<W>(cb, a0 + k0 + k, k, o);
                        }
                        cb_pop_front(cb, 10);
                    }
                }
            } else {
                cb_wait_front(cb, kt * n_out);
                tile_regs_acquire();
                for (uint32_t o = 0; o < n_out; ++o) {
                    for (uint32_t k = 0; k < kt; ++k) {
                        mm<W>(cb, a0 + k, o * kt + k, o);
                    }
                }
            }
            if constexpr (SIGMOID) {  // the 32 values of each output row: two faces, two SFPU vectors each
                sigmoid_tile_init();
                for (uint32_t o = 0; o < n_out; ++o) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::calculate_sigmoid<false, true, 2>, o, VectorMode::R)));
                }
            }
            emit(n_out);
            if constexpr (CT::f_ring == 0) {
                cb_pop_front(cb, kt * n_out);
            }
            if constexpr (SIGMOID) {
                mm_init<W>(cb);
            }
        }

        template <bool W>
        static FORCE_INLINE void to_weights(uint32_t from, uint32_t cb) {
            reconfig_data_format_srca(from, cb);
            mm_init<W>(cb);
        }

        // ---- rows > 1: one matmul call applies a weight tile to every row (rt_dim = rows, rows row_tiles apart: kt_dim), into
        // rows consecutive dest tiles; at the expert weights' fidelity when W, as mm<W>.
        static constexpr uint32_t R = CT::rows, STR = CT::rows > 1 ? CT::row_tiles : 1;
        template <bool W>
        static FORCE_INLINE void mm_init_rows(uint32_t cb) {
            if constexpr (W && CT::w_fidelity != 0) {
                constexpr auto F = static_cast<ckernel::MathFidelity>(CT::w_fidelity);
                state_configure(cb, CT::act_cb, __builtin_LINE());
                UNPACK((llk_unpack_AB_matmul_init(CT::act_cb, cb, 0, 1, R, STR)));
                MATH((llk_math_matmul_init<F, MM_THROTTLE>(CT::act_cb, cb, 0, 1, R)));
        #ifdef ARCH_BLACKHOLE
                MATH((throttled_mop_status = 0));
        #endif
            } else {
                matmul_block_init(CT::act_cb, cb, 0, 1, R, STR);
            }
        }
        #ifdef TRISC_MATH
        template <ckernel::MathFidelity F>
        static FORCE_INLINE void mm_math_rows(uint32_t cb, uint32_t idst) {
        #ifdef ARCH_BLACKHOLE
            if (*(throttle_ptr) % 2) {
                if (throttled_mop_status != 1) {
                    llk_math_matmul_init<F, MM_THROTTLE_MAX>(CT::act_cb, cb, 0, 1, R);
                    throttled_mop_status = 1;
                }
                llk_math_matmul<F, MM_THROTTLE_MAX>(idst, 1, R);
                return;
            }
            if (throttled_mop_status != 0) {
                llk_math_matmul_init<F, MM_THROTTLE>(CT::act_cb, cb, 0, 1, R);
                throttled_mop_status = 0;
            }
        #endif
            llk_math_matmul<F, MM_THROTTLE>(idst, 1, R);
        }
        #endif
        template <bool W>
        static FORCE_INLINE void mm_rows(uint32_t cb, uint32_t i0, uint32_t i1, uint32_t idst) {
            if constexpr (W && CT::w_fidelity != 0) {
                state_configure(cb, CT::act_cb, __builtin_LINE());
                UNPACK((llk_unpack_AB_matmul(CT::act_cb, cb, i0, i1, 1, R, STR)));
                MATH((mm_math_rows<static_cast<ckernel::MathFidelity>(CT::w_fidelity)>(cb, idst)));
            } else {
                matmul_block(CT::act_cb, cb, i0, i1, idst, 0, 1, R, STR);
            }
        }
        // every row's GO (the unpacker waits, as wait_go); go_all: every thread waits, for words all three read
        static FORCE_INLINE void wait_go_rows(uint32_t go, uint32_t value) {
            for (uint32_t r = 0; r < R; ++r) {
                wait_go(go + r * STR * 64, value);
            }
        }
#ifdef RS_STAMPS
        // wait_go_rows for a diagnostic build: stamp word + r is when the unpacker first saw row r's GO (rows in any order)
        static FORCE_INLINE void wait_go_rows_stamped([[maybe_unused]] uint32_t go, [[maybe_unused]] uint32_t value,
                                                      [[maybe_unused]] uint32_t word) {
#ifdef TRISC_UNPACK
            uint32_t seen = 0;
            while (seen != (1u << R) - 1) {
                for (uint32_t r = 0; r < R; ++r) {
                    volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(go + r * STR * 64);
                    if (!((seen >> r) & 1) && static_cast<int32_t>(*p - value) >= 0) {
                        RS_STAMP(word + r);
                        seen |= 1u << r;
                    }
                }
                asm volatile("fence");
            }
#endif
        }
#endif
        static FORCE_INLINE void wait_go_all(uint32_t addr, uint32_t value) {
            volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(addr);
            while (static_cast<int32_t>(*p - value) < 0) {
                asm volatile("fence");
            }
            asm volatile("fence");  // the words the GO covers are read next: none from before it
        }
        // unit() for every row: a DST acquire holds the rows of 8 / rows output tiles, packed tile by tile, rows inside a tile
        template <bool SIGMOID, bool W = false>
        static FORCE_INLINE void unit_rows(uint32_t cb, uint32_t a0, uint32_t kt, uint32_t n_out) {
            constexpr uint32_t PASS = 8 / R;
            if constexpr (CT::f_ring == 0) {
                cb_wait_front(cb, kt * n_out);
            }
            for (uint32_t o0 = 0; o0 < n_out; o0 += PASS) {
                const uint32_t np = n_out - o0 < PASS ? n_out - o0 : PASS;
                tile_regs_acquire();
                for (uint32_t o = 0; o < np; ++o) {
                    if constexpr (CT::f_ring != 0) {
                        for (uint32_t k0 = 0; k0 < kt; k0 += 10) {
                            cb_wait_front(cb, 10);
                            for (uint32_t k = 0; k < 10; ++k) {
                                mm_rows<W>(cb, a0 + k0 + k, k, o * R);
                            }
                            cb_pop_front(cb, 10);
                        }
                    } else {
                        for (uint32_t k = 0; k < kt; ++k) {
                            mm_rows<W>(cb, a0 + k, (o0 + o) * kt + k, o * R);
                        }
                    }
                }
                if constexpr (SIGMOID) {
                    sigmoid_tile_init();
                    for (uint32_t d = 0; d < np * R; ++d) {
                        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::calculate_sigmoid<false, true, 2>, d, VectorMode::R)));
                    }
                }
                emit(np * R);
                if constexpr (SIGMOID) {
                    mm_init_rows<W>(cb);
                }
            }
            if constexpr (CT::f_ring == 0) {
                cb_pop_front(cb, kt * n_out);
            }
        }

        // ---- rows in one tile (act8_cb != 0, rows > 1; b1/ROWTILE.md): a weight tile multiplied once for every row, against the
        // 8x32 tile the unpacker gathers from the rows (RowTile::Gather).  mm_init8 is the matmul init for the 8x32 in0 with the
        // gather's run of 16 values; the gather's source B setup (Gather::on) follows the first one and the experts.
        static constexpr bool RT8 = CT::act8_cb != 0;
        static constexpr int SIGMOID_ITERS8 = R <= 4 ? 2 : 4;  // an SFPU vector pair covers four rows of a face
        using Gather8 = RowTile::Gather<STR>;
        static FORCE_INLINE void mm_init8(uint32_t cb) {
            matmul_block_init(CT::act8_cb, cb, 0, 1, 1, 1);
            UNPACK((Gather8::x_end()));
        }
        // in1 tile i1 of cb against the rows' activation tile a (act: the rows' region), into dest tile idst
        static FORCE_INLINE void mm8([[maybe_unused]] uint32_t act, uint32_t cb, [[maybe_unused]] uint32_t a, [[maybe_unused]] uint32_t i1, uint32_t idst) {
            UNPACK((Gather8::template matmul<R>(act + a * 64, cb, i1)));
            MATH((matmul_block_math_dynamic_throttle(CT::act8_cb, cb, idst, 0, 1, 1)));
        }
        static FORCE_INLINE void emit8(uint32_t n) {
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t o = 0; o < n; ++o) {
                cb_reserve_back(CT::out8_cb, 1);
                pack_tile(o, CT::out8_cb);
                cb_push_back(CT::out8_cb, 1);
            }
            tile_regs_release();
        }
        // unit_rows() on 8x32 tiles: eight outputs an acquire, each output's rows in its one tile.  Not inlined: one copy of the
        // gather's unrolled unpack a variant, not one a call site.
        template <bool SIGMOID>
        static __attribute__((noinline)) void unit8(uint32_t act, uint32_t cb, uint32_t a0, uint32_t kt, uint32_t n_out) {
            if constexpr (CT::f_ring == 0) {
                cb_wait_front(cb, kt * n_out);
            }
            for (uint32_t o0 = 0; o0 < n_out; o0 += 8) {
                const uint32_t np = n_out - o0 < 8 ? n_out - o0 : 8;
                tile_regs_acquire();
                for (uint32_t o = 0; o < np; ++o) {
                    if constexpr (CT::f_ring != 0) {
                        for (uint32_t k0 = 0; k0 < kt; k0 += 10) {
                            cb_wait_front(cb, 10);
                            for (uint32_t k = 0; k < 10; ++k) {
                                mm8(act, cb, a0 + k0 + k, k, o);
                            }
                            cb_pop_front(cb, 10);
                        }
                    } else {
                        for (uint32_t k = 0; k < kt; ++k) {
                            mm8(act, cb, a0 + k, (o0 + o) * kt + k, o);
                        }
                    }
                }
                if constexpr (SIGMOID) {
                    sigmoid_tile_init();
                    for (uint32_t d = 0; d < np; ++d) {
                        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::calculate_sigmoid<false, true, SIGMOID_ITERS8>, d, VectorMode::R)));
                    }
                }
                emit8(np);
                if constexpr (SIGMOID) {
                    mm_init8(cb);
                }
            }
            if constexpr (CT::f_ring == 0) {
                cb_pop_front(cb, kt * n_out);
            }
        }

        // The experts at rows > 1 (the union's words at `un`: count, then one a union expert).  W01: each union expert once, for
        // the rows that chose it.  W2 and the shared down: output column (o, r) sums row r's ten experts in its place order,
        // then the shared down, as one row's dest tile o does; columns o-major, eight to an acquire.
        static FORCE_INLINE void experts_rows(uint32_t go, uint32_t un, uint32_t w01_act, uint32_t h0, uint32_t h1) {
            constexpr uint32_t V_CB = CT::v_cb, COLS = OUT2 * R;
            UNPACK((RS_STAMP(4)));
            const uint32_t u = *reinterpret_cast<volatile uint32_t*>(un);
            uint8_t slot[R][N_SEL];
            for (uint32_t e = 0; e < u; ++e) {
                const uint32_t word = *reinterpret_cast<volatile uint32_t*>(un + 4 + 4 * e);
                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t p = mr_place(word, r);
                    if (p != MR_NOT_CHOSEN) {
                        slot[r][p] = static_cast<uint8_t>(e);
                    }
                }
            }
            // W01: a union expert's unit times each row that chose it (one call a row and tile, as one row's; a call for every row
            // would multiply the rows that did not choose it too: 4.5x the math at five rows, measured 2026-12-20)
            to_weights<true>(CT::f_cb, CT::w_cb);
            for (uint32_t e = 0; e < u; ++e) {
                const uint32_t word = *reinterpret_cast<volatile uint32_t*>(un + 4 + 4 * e);
                cb_wait_front(CT::w_cb, W01_TILES);
                tile_regs_acquire();
                uint32_t d = 0;
                for (uint32_t r = 0; r < R; ++r) {
                    if (mr_place(word, r) == MR_NOT_CHOSEN) {
                        continue;
                    }
                    for (uint32_t k = 0; k < W01_TILES; ++k) {
                        mm<true>(CT::w_cb, w01_act + r * STR + k, k, d);
                    }
                    ++d;
                }
                emit(d);
                cb_pop_front(CT::w_cb, W01_TILES);
            }
            UNPACK((RS_STAMP(5)));
            reconfig_data_format_srca(CT::w_cb, V_CB);
            mm_init<true>(V_CB);
            // RR_W2 (route_reduce.hpp): no wait for the whole union; a place waits for its own unit, and the columns are rows-major
            // (column c is (o, r) = (c % OUT2, c / OUT2)), so the passes before the last row's run while its units stream
            constexpr bool W2E = RR_ON(RR_W2);
            if constexpr (!W2E) {
                cb_wait_front(V_CB, CT::maxu * W2_TILES);
                UNPACK((RS_STAMP(6)));
            }
            cb_wait_front(CT::f_cb, OUT2 * K2);  // the shared down's tiles, read in every pass
            for (uint32_t c0 = 0; c0 < COLS; c0 += 8) {
                const uint32_t nc = COLS - c0 < 8 ? COLS - c0 : 8;
                tile_regs_acquire();
                for (uint32_t d = 0; d < nc; ++d) {
                    const uint32_t c = c0 + d, o = W2E ? c % OUT2 : c / R, r = W2E ? c / OUT2 : c % R, hp = CT::hp + r * STR;
                    for (uint32_t p = 0; p < N_SEL; ++p) {
                        if (p == 0) {
                            wait_go(go + r * STR * 64, h0);  // the first slab of h' holds places 0-5 whole
                        } else if (p == 6) {
                            wait_go(go + r * STR * 64, h1);
                        }
                        const uint32_t e = slot[r][p];
                        if constexpr (W2E) {
                            cb_wait_front(V_CB, (e + 1) * W2_TILES);  // this place's unit has landed (they land in the union's order)
                        }
                        for (uint32_t k = 0; k < K2; ++k) {
                            mm<true>(V_CB, hp + p * K2 + k, (e * OUT2 + o) * K2 + k, d);
                        }
                    }
                }
                to_weights<false>(V_CB, CT::f_cb);
                for (uint32_t d = 0; d < nc; ++d) {
                    const uint32_t c = c0 + d, o = W2E ? c % OUT2 : c / R, r = W2E ? c / OUT2 : c % R, hp = CT::hp + r * STR;
                    for (uint32_t k = 0; k < K2; ++k) {
                        matmul_block(CT::act_cb, CT::f_cb, hp + N_SEL * K2 + k, o * K2 + k, d, 0, 1, 1, 1);
                    }
                }
                emit(nc);
                if (c0 == 0) {
                    UNPACK((RS_STAMP(7)));
                    PACK((RS_STAMP(9)));
                }
                if (c0 + 8 < COLS) {
                    to_weights<true>(CT::f_cb, V_CB);
                }
            }
            cb_pop_front(CT::f_cb, OUT2 * K2);
            if constexpr (W2E) {
                cb_wait_front(V_CB, CT::maxu * W2_TILES);  // every unit and the step's padding, before the pop
                UNPACK((RS_STAMP(6)));
            }
            cb_pop_front(V_CB, CT::maxu * W2_TILES);
            UNPACK((RS_STAMP(8)));
            PACK((RS_STAMP(10)));
        }

        // rows = 1: the one-row block, the served source as it is (P_1 compiles to the served binaries; b1/REDUCE.md section 12)
        static void impl(const Args& a) {
            constexpr uint32_t PAIRS = CT::pairs, TAIL = CT::tail;
            constexpr uint32_t FIXED = 2 * PAIRS + 2, PH = 2 * PAIRS + 5;
            constexpr bool RV = CT::rt_variant != 0;
            // the output projection's phase: rt_variant's runtime word, else the compile-time pre
            const uint32_t pre_word = RV ? a[3 + FIXED + TAIL + 1] : CT::pre;
            const uint32_t PRE = pre_word & 1;
            // rt_variant's word with bit 1: a lead launch, the tail phases alone (no experts, no shared down)
            const bool LEAD = RV && (pre_word & 2) != 0;
            constexpr uint32_t GO_STEP = CT::stride != 0 ? CT::stride : PH;  // GO values a step
            constexpr uint32_t F_CB = CT::f_cb, W_CB = CT::w_cb, ACT_CB = CT::act_cb, HP = CT::hp;
            const uint32_t n_steps = a[0];
            const uint32_t act = a[1];
            const uint32_t w01_act = a[2];
            const uint32_t go = act + CT::go_off;
            compute_kernel_hw_startup<SrcOrder::Reverse>(ACT_CB, F_CB, CT::out_cb);
            matmul_block_init(ACT_CB, F_CB, 0, 1, 1, 1);
            UNPACK((get_local_cb_interface(ACT_CB).fifo_rd_ptr = act >> 4));
            for (uint32_t s = 0; s < n_steps; ++s) {
                uint32_t arg = 3 + FIXED + TAIL + (RV ? 2 : CT::pre);
                if (PRE != 0) {
                    const uint32_t n = a[3 + FIXED + TAIL];
                    if (n) {
                        wait_go(go, GO_STEP * s + 1);
                    }
                    for (uint32_t u = 0; u < n; ++u) {
                        const uint32_t word = a[arg++];
                        unit<false>(F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                    }
                }
                for (uint32_t p = 0; p < FIXED; ++p) {
                    const uint32_t n = a[3 + p];
                    if (n == 0) {
                        continue;
                    }
                    wait_go(go, GO_STEP * s + 1 + p + PRE);
                    for (uint32_t u = 0; u < n; ++u) {
                        const uint32_t word = a[arg++];
                        if (p < 2 * PAIRS && (p & 1)) {
                            unit<true>(F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                        } else {
                            unit<false>(F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                        }
                    }
                }
                if (!LEAD) {  // the ten experts and the shared down
                    to_weights<true>(F_CB, W_CB);
                    for (uint32_t e = 0; e < N_SEL; ++e) {  // the weights arrive only after the ids' GO, which follows h's
                        unit<false, true>(W_CB, w01_act, 20, 1);
                    }
                    tile_regs_acquire();
                    for (uint32_t e = 0; e < N_SEL; ++e) {
                        if (e == 0) {
                            wait_go(go, GO_STEP * s + PH - 1 + PRE);  // the first slab of h' holds experts 0-5 whole
                        } else if (e == 6) {
                            wait_go(go, GO_STEP * s + PH + PRE);
                        }
                        cb_wait_front(W_CB, OUT2 * K2);
                        for (uint32_t o = 0; o < OUT2; ++o) {
                            for (uint32_t k = 0; k < K2; ++k) {
                                mm<true>(W_CB, HP + e * K2 + k, o * K2 + k, o);
                            }
                        }
                        cb_pop_front(W_CB, OUT2 * K2);
                    }
                    to_weights<false>(W_CB, F_CB);
                    cb_wait_front(F_CB, OUT2 * K2);
                    for (uint32_t o = 0; o < OUT2; ++o) {
                        for (uint32_t k = 0; k < K2; ++k) {
                            matmul_block(ACT_CB, F_CB, HP + N_SEL * K2 + k, o * K2 + k, o, 0, 1, 1, 1);
                        }
                    }
                    emit(OUT2);
                    cb_pop_front(F_CB, OUT2 * K2);
                }
                if constexpr (TAIL != 0) {
                    for (uint32_t k = 0; k < TAIL; ++k) {
                        const uint32_t n = a[3 + FIXED + k];
                        if (n == 0) {
                            continue;
                        }
                        wait_go(go, GO_STEP * s + PH + 1 + k + PRE);
                        for (uint32_t u = 0; u < n; ++u) {
                            const uint32_t word = a[arg++];
                            if (k & 1) {
                                unit<true>(F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                            } else {
                                unit<false>(F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                            }
                        }
                    }
                }
            }
        }

        // rows > 1: the rows mode (rows = 1 runs impl above, the one-row block's own source)
        static void impl_rows(const Args& a) {
            static_assert(CT::rows > 1, "impl_rows is the rows mode's");
            constexpr uint32_t PAIRS = CT::pairs, TAIL = CT::tail;
            constexpr uint32_t FIXED = 2 * PAIRS + 2, PH = 2 * PAIRS + 5;
            constexpr bool RV = CT::rt_variant != 0;
            // the output projection's phase: rt_variant's runtime word, else the compile-time pre
            const uint32_t pre_word = RV ? a[3 + FIXED + TAIL + 1] : CT::pre;
            const uint32_t PRE = pre_word & 1;
            // rt_variant's word with bit 1: a lead launch, the tail phases alone (no experts, no shared down)
            const bool LEAD = RV && (pre_word & 2) != 0;
            constexpr uint32_t GO_STEP = CT::stride != 0 ? CT::stride : PH;  // GO values a step
            constexpr uint32_t F_CB = CT::f_cb, W_CB = CT::w_cb, ACT_CB = CT::act_cb, HP = CT::hp;
            const uint32_t n_steps = a[0];
            const uint32_t act = a[1];
            const uint32_t w01_act = a[2];
            const uint32_t go = act + CT::go_off;
            [[maybe_unused]] const uint32_t un = act + R * STR * 64;  // rows: the union, after the rows' regions
            // a phase's GO: every row's
            auto wait_phase = [&](uint32_t value) {
                wait_go_rows(go, value);
            };
            compute_kernel_hw_startup<SrcOrder::Reverse>(ACT_CB, F_CB, CT::out_cb);
            if constexpr (RT8) {
                RowTile::shape(CT::act8_cb, CT::out8_cb);
                mm_init8(F_CB);
                UNPACK((Gather8::on()));
            } else {
                mm_init_rows<false>(F_CB);
            }
            UNPACK((get_local_cb_interface(ACT_CB).fifo_rd_ptr = act >> 4));
            for (uint32_t s = 0; s < n_steps; ++s) {
                uint32_t arg = 3 + FIXED + TAIL + (RV ? 2 : CT::pre);
                if (PRE != 0) {
                    const uint32_t n = a[3 + FIXED + TAIL];
                    if (n) {
                        wait_phase(GO_STEP * s + 1);
                    }
                    for (uint32_t u = 0; u < n; ++u) {
                        const uint32_t word = a[arg++];
                        if constexpr (RT8) {
                            unit8<false>(act, F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                        } else {
                            unit_rows<false>(F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                        }
                    }
                }
                for (uint32_t p = 0; p < FIXED; ++p) {
                    const uint32_t n = a[3 + p];
                    if (n == 0) {
                        continue;
                    }
#ifdef RS_STAMPS
                    if (p < RS_PHASES) {  // words 16 + 8 p + r: row r's GO first seen
                        wait_go_rows_stamped(go, GO_STEP * s + 1 + p + PRE, 16 + 8 * p);
                    } else {
                        wait_phase(GO_STEP * s + 1 + p + PRE);
                    }
#else
                    wait_phase(GO_STEP * s + 1 + p + PRE);
#endif
                    for (uint32_t u = 0; u < n; ++u) {
                        const uint32_t word = a[arg++];
                        const bool gate = p < 2 * PAIRS && (p & 1);
                        if constexpr (RT8) {
                            if (gate) {
                                unit8<true>(act, F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                            } else {
                                unit8<false>(act, F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                            }
                        } else if (gate) {
                            unit_rows<true>(F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                        } else {
                            unit_rows<false>(F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                        }
                    }
#ifdef RS_STAMPS
                    if (p < RS_PHASES) {  // words 48 + p and 52 + p: the phase's last unit unpacked, then packed
                        UNPACK((RS_STAMP(48 + p)));
                        PACK((RS_STAMP(52 + p)));
                    }
#endif
                }
                if (!LEAD) {  // the ten experts and the shared down
                    if constexpr (RR_ON(RR_UNION)) {
                        wait_go_all(un + route_reduce::RR_READY, s + 1);  // this core's reader has merged step s's union
                    } else {
                        wait_go_all(go, GO_STEP * s + PH - 2 + PRE);  // hub 0's ids phase: the union is in (every thread reads it)
                    }
                    if constexpr (RT8) {  // the experts' 1x32 tiles
                        UNPACK((Gather8::off()));
                        RowTile::shape(ACT_CB, CT::out_cb);
                    }
                    experts_rows(go, un, w01_act, GO_STEP * s + PH - 1 + PRE, GO_STEP * s + PH + PRE);
                    if constexpr (RT8) {
                        RowTile::shape(CT::act8_cb, CT::out8_cb);
                        mm_init8(F_CB);
                        UNPACK((Gather8::on()));
                    } else {
                        mm_init_rows<false>(F_CB);
                    }
                }
                if constexpr (TAIL != 0) {
                    for (uint32_t k = 0; k < TAIL; ++k) {
                        const uint32_t n = a[3 + FIXED + k];
                        if (n == 0) {
                            continue;
                        }
                        wait_phase(GO_STEP * s + PH + 1 + k + PRE);
                        for (uint32_t u = 0; u < n; ++u) {
                            const uint32_t word = a[arg++];
                            if constexpr (RT8) {
                                if (k & 1) {
                                    unit8<true>(act, F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                                } else {
                                    unit8<false>(act, F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                                }
                            } else if (k & 1) {
                                unit_rows<true>(F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                            } else {
                                unit_rows<false>(F_CB, word & 0xFFFF, (word >> 16) & 0xFF, word >> 24);
                            }
                        }
                    }
                }
            }
        }
#endif
    };  // class Op
};  // struct RouteStreamer

}  // namespace pd_blocks
