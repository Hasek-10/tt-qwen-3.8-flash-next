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
#pragma once

#include "block_common.hpp"

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#endif

namespace pd_blocks {

struct RouteStreamer {
    static constexpr uint32_t N_SEL = 10, W01_TILES = 20, W2_TILES = 10, SHARE = W01_TILES + W2_TILES;
    static constexpr uint32_t OUT2 = 2, K2 = 5;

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
              uint32_t rt_variant_ = 0>
    struct ReaderCTArgs {
        static constexpr uint32_t f_cb = f_cb_, w_cb = w_cb_, go_from_ids = go_from_ids_, fch = fch_;
        static constexpr uint32_t f_depth = f_depth_, w_depth = w_depth_, f_depth_w = f_depth_w_, ph = ph_, ids_phase = ids_phase_;
        static constexpr uint32_t f_ring = f_ring_, f_hold = f_hold_, f_hold_sem = f_hold_sem_, rt_variant = rt_variant_;
        static_assert(f_depth <= 7 && w_depth <= 7, "transaction ids 1-7 and 8-14");
    };

    // BRISC.  tensor_out: an output whose word has bit 31 set goes to a BF16 tile tensor (today's fused projection row); its
    // accessor args are the kernel's positional compile-time args from tensor_cta, its address follows the outputs.
    // tensor_ack: such a row's writes are acknowledged before its phase's DONE count, so another core of the same launch may
    // read the tensor once the hub has the count (0: they have only left this core, enough when the next launch reads it).
    template <uint32_t out_cb_, uint32_t done_sem0_, bool tensor_out_, uint32_t tensor_cta_, bool tensor_ack_ = false>
    struct WriterCTArgs {
        static constexpr uint32_t out_cb = out_cb_, done_sem0 = done_sem0_, tensor_cta = tensor_cta_;
        static constexpr bool tensor_ack = tensor_ack_;
        static constexpr bool tensor_out = tensor_out_;
    };

    // TRISC.  tail: fixed phases after the step's own (the next layer's attention GR read, and with 3 its GDN projection); pre: 1
    // for a fixed phase before the step's own (a GDN layer's output projection); f_ring as for the reader.  stride: GO values a
    // step when a launch runs several (0: 2 pairs + 5, the step's own phases; with pre or tail it must cover them too, and the
    // reader's ph and the hub's step stride must be the same).  rt_variant: one binary for launches of either layer kind (tail 3
    // and pre 1, the layout's maxima): the counts are always the fixed phases', the tail's three and the output projection's,
    // then a word that is 1 when the launch has its output projection (it moves every later GO value by one), with bit 1 set
    // for a lead launch (the tail phases alone: no experts and no shared down), then the units.
    template <uint32_t f_cb_, uint32_t w_cb_, uint32_t act_cb_, uint32_t out_cb_, uint32_t go_off_, uint32_t hp_, uint32_t pairs_,
              uint32_t tail_, uint32_t pre_, uint32_t f_ring_, uint32_t stride_ = 0, uint32_t w_fidelity_ = 0, uint32_t rt_variant_ = 0>
    struct ComputeCTArgs {
        static constexpr uint32_t f_cb = f_cb_, w_cb = w_cb_, act_cb = act_cb_, out_cb = out_cb_, go_off = go_off_, hp = hp_;
        static constexpr uint32_t pairs = pairs_, tail = tail_, pre = pre_, f_ring = f_ring_, stride = stride_;
        // w_fidelity: the expert weights' (w_cb, bfp4) matmul fidelity: 0 the kernel's MATH_FIDELITY; 3 HiFi3, which gives HiFi4's
        // bits for a bfp4 weight (NOTES 27).  The fixed weights (f_cb) always take MATH_FIDELITY.
        static constexpr uint32_t w_fidelity = w_fidelity_;
        static constexpr uint32_t rt_variant = rt_variant_;
        static_assert(rt_variant == 0 || (tail_ == 3 && pre_ == 1), "rt_variant: the layout has the tail's three counts and the output projection's");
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
            uint32_t w_step = (CT::rt_variant != 0 && ids_phase == 0) ? n_steps : 0, w_iss = 2 * N_SEL, w_land = 2 * N_SEL;
            uint32_t w_open = 0;  // tiles issued and not yet pushed
            uint32_t ids[N_SEL];
            while (f_land < f_end || w_step < n_steps || w_land < 2 * N_SEL) {
                if (w_land == 2 * N_SEL && w_step < n_steps &&
                    static_cast<int32_t>(pd_load(go) - (CT::ph * w_step + ids_phase)) >= 0) {
                    for (uint32_t i = 0; i < N_SEL; ++i) {
                        ids[i] = pd_load(ids_addr + 4 * i);
                    }
                    w_iss = w_land = 0;
                    w_src = w_of(w_layer);
                    w_layer = w_layer + 1 == layers ? 0 : w_layer + 1;
                    ++w_step;
                }
                const bool w_busy = w_land < 2 * N_SEL;
                bool issued = false;
                if (w_iss < 2 * N_SEL && w_iss - w_land < W_DEPTH) {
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
                    const uint32_t n = w_land < N_SEL ? W01_TILES : W2_TILES;
                    cb_push_back(CT::w_cb, n);
                    w_open -= n;
                    ++w_land;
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
                        if (word & 0x80000000u) {
                            invalidate_l1_cache();
                            const uint32_t page = get_read_ptr(CT::out_cb);
                            volatile tt_l1_ptr uint32_t* f = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
                            volatile tt_l1_ptr uint16_t* h = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(page);
                            for (uint32_t v = 0; v < 32; ++v) {  // ascending: value v's two bytes lie below word v
                                h[v] = static_cast<uint16_t>(f[v] >> 16);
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

        static void impl(const Args& a) {
            const uint32_t n_steps = a[0];
            const uint32_t hx = a[1], hy = a[2];
            const uint32_t base = a[3];
            const uint32_t n = a[4];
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

        static void impl(const Args& a) {
            constexpr uint32_t PAIRS = CT::pairs, TAIL = CT::tail;
            constexpr uint32_t FIXED = 2 * PAIRS + 2, PH = 2 * PAIRS + 5;
            constexpr bool RV = CT::rt_variant != 0;
            // the output projection's phase: rt_variant's runtime word, else the compile-time pre
            const uint32_t pre_word = RV ? a[3 + FIXED + TAIL + 1] : CT::pre;
            const uint32_t PRE = pre_word & 1;
            // rt_variant's word with bit 1: a lead launch, the tail phases alone (no experts, no shared down)
            const bool LEAD = RV && (pre_word & 2) != 0;
            constexpr uint32_t STEP = CT::stride != 0 ? CT::stride : PH;  // GO values a step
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
                        wait_go(go, STEP * s + 1);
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
                    wait_go(go, STEP * s + 1 + p + PRE);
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
                            wait_go(go, STEP * s + PH - 1 + PRE);  // the first slab of h' holds experts 0-5 whole
                        } else if (e == 6) {
                            wait_go(go, STEP * s + PH + PRE);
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
                        wait_go(go, STEP * s + PH + 1 + k + PRE);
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
#endif
    };  // class Op
};  // struct RouteStreamer

}  // namespace pd_blocks
