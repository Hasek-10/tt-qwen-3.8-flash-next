// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Rows in one tile (b1/ROWTILE.md), the single-core probe of rowtile_probe.py: U units of KT weight tiles each (one output column
// a unit, as the route's GRD units) applied to R activation rows, ITERS times over, in one of five modes:
//   mode 0  today's rows mode: each weight tile against the R rows' 1x32 tiles (matmul rt_dim = R, the rows STR tiles apart as
//           kt_dim), R 1x32 fp32 outputs a unit.  At R = 1 it is the one-row block's matmul.
//   mode 1  each weight tile against one 8x32 tile whose rows 0 .. R - 1 are the rows' K tile (the host lays the tiles out), one
//           8x32 fp32 output a unit.
//   mode 2  mode 1 with the 8x32 tiles staged by the unpack thread (stage below) from the rows' 1x32 tiles just before their
//           first matmul: a unit's K tiles into KT scratch slots, once an iteration when the units share their activation tiles.
//   mode 3  mode 1 with the unpacker gathering each 8x32 tile from the rows' 1x32 tiles itself (RowTile::Gather): nothing staged.
//   mode 4  the staging alone: the unpack thread stages an iteration's distinct K tiles (no matmul; its own stamps).
// Every mode starts as RouteStreamer does (compute_kernel_hw_startup on the 1x32 activation and output CBs); modes 1 to 3 then
// switch to the 8x32 CBs with RowTile::shape (mode 3 also to the gather, RowTile::Gather::on).  After the timed iterations they
// make the round trip the streamer makes every step around its experts: unit 0 on row 0 alone with 1x32 tiles (to `side`), then
// unit 0 again with 8x32 tiles (to output tile U).
// The weights sit in w_cb (NCRISC reads them from DRAM once); the activation, the 8x32 tiles and the outputs live in an L1 arena
// that the host writes and reads (the unpacker's and packer's CB pointers are pointed there, as RouteStreamer points ACT_CB at the
// activation region).
//
// Named CT args.  NCRISC: n_w (weight tiles), w_page.  TRISC: mode, rows, str, kt, units, share, iters.
// Positional CT args (NCRISC): the weights' TensorAccessorArgs.
// RT args.  NCRISC: the weights' address.  TRISC: act (row 0's first 1x32 tile), pre8 (mode 1's tiles), scratch (mode 2's slots),
// out, stamps, side.
// Stamps, the wall clock's low word: word 0 when the unpack thread starts (the weights in), word 1 + i when the pack thread has
// packed iteration i and the Tensix engines are idle (tensix_sync); in mode 4 both by the unpack thread.
#include "../../unified_kernels/block_common.hpp"
#include "../../unified_kernels/row_tile.hpp"

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#endif

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

constexpr uint32_t W_CB = 0, ACT_CB = 1, ACT8_CB = 2, OUT_CB = 3, OUT8_CB = 4;

#define PROBE_STAMP(base, i) \
    (*reinterpret_cast<volatile uint32_t*>((base) + 4 * (i)) = *reinterpret_cast<volatile uint32_t*>(0xFFB121F0u))

// K tile t's R rows (row 0's 1x32 tile at src, row r's STR tiles further on) into the rows 0 .. R - 1 of the 8x32 tile at dst,
// with plain loads and stores of the unpack thread (eight loads, then eight stores, twice a row), committed before it returns: a
// store drops its line from the data cache, so a load of each stored 32 bytes' last word goes to L1 and comes back after the
// stores ahead of it on the same port, and the fence waits for those loads.  An unpacker instruction issued after the call reads
// the stored tile.
template <uint32_t R, uint32_t STR>
inline __attribute__((always_inline)) void stage(uint32_t src, uint32_t dst) {
    using blk::RowTile;
#pragma GCC unroll 8
    for (uint32_t r = 0; r < R; ++r) {
        const volatile uint32_t* s = reinterpret_cast<const volatile uint32_t*>(src + r * STR * 64);
        volatile uint32_t* d = reinterpret_cast<volatile uint32_t*>(dst + RowTile::ROW * r);
#pragma GCC unroll 2
        for (uint32_t f = 0; f < 2; ++f) {
            uint32_t v[8];
#pragma GCC unroll 8
            for (uint32_t i = 0; i < 8; ++i) {
                v[i] = s[8 * f + i];
            }
#pragma GCC unroll 8
            for (uint32_t i = 0; i < 8; ++i) {
                d[f * RowTile::FACE / 4 + i] = v[i];
            }
        }
    }
#pragma GCC unroll 8
    for (uint32_t r = 0; r < R; ++r) {
        const volatile uint32_t* d = reinterpret_cast<const volatile uint32_t*>(dst + RowTile::ROW * r);
        (void)d[7];
        (void)d[RowTile::FACE / 4 + 7];
    }
    asm volatile("fence" ::: "memory");
}

#if defined(COMPILE_FOR_TRISC)
// Unit u's KT weight tiles on 8x32 tiles (mode 1: the host's, by activation tile from a0; mode 2: staged into slots 0 .. KT - 1
// when `stage`, else the slots as they are; mode 3: gathered by the unpacker from the rows at act, from activation tile a0), its
// output to OUT8 page `page`.
template <uint32_t MODE, uint32_t R, uint32_t STR, uint32_t KT>
inline void unit8(uint32_t act, uint32_t scratch, uint32_t a0, uint32_t u, bool fresh, uint32_t page) {
    tile_regs_acquire();
    for (uint32_t k = 0; k < KT; ++k) {
        if constexpr (MODE == 1) {
            matmul_block(ACT8_CB, W_CB, a0 + k, u * KT + k, 0, 0, 1, 1, 1);
        } else if constexpr (MODE == 2) {
            if (fresh) {
                UNPACK((stage<R, STR>(act + (a0 + k) * 64, scratch + k * blk::RowTile::BYTES)));
            }
            matmul_block(ACT8_CB, W_CB, k, u * KT + k, 0, 0, 1, 1, 1);
        } else {
            UNPACK((blk::RowTile::Gather<STR>::template matmul<R>(act + (a0 + k) * 64, W_CB, u * KT + k)));
            MATH((matmul_block_math_dynamic_throttle(ACT8_CB, W_CB, 0, 0, 1, 1)));
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, OUT8_CB, page);
    tile_regs_release();
}

// Modes 1 to 3: in0 the 8x32 tiles (shape, matmul init), the gather's source B for mode 3.
template <uint32_t MODE, uint32_t STR>
inline void to8() {
    blk::RowTile::shape(ACT8_CB, OUT8_CB);
    matmul_block_init(ACT8_CB, W_CB, 0, 1, 1, 1);
    if constexpr (MODE == 3) {
        UNPACK((blk::RowTile::Gather<STR>::on()));
    }
}
#endif

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t N_W = CTA("n_w"), PAGE = CTA("w_page");
    constexpr auto w_args = TensorAccessorArgs<0>();
    const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(0), PAGE);
    cb_reserve_back(W_CB, N_W);
    const uint32_t l1 = get_write_ptr(W_CB);
    for (uint32_t i = 0; i < N_W; ++i) {
        noc_async_read(w.get_noc_addr(i), l1 + i * PAGE, PAGE);
    }
    noc_async_read_barrier();
    cb_push_back(W_CB, N_W);
#elif defined(COMPILE_FOR_TRISC)
    constexpr uint32_t MODE = CTA("mode"), R = CTA("rows"), STR = CTA("str"), KT = CTA("kt"), U = CTA("units"), SHARE = CTA("share"),
                       ITERS = CTA("iters");
    static_assert(MODE <= 4 && R >= 1 && R <= 8 && (MODE != 2 || KT >= 3), "mode 2's slots: a slot is restaged three tiles on");
    const uint32_t act = get_arg_val<uint32_t>(0), pre8 = get_arg_val<uint32_t>(1), scratch = get_arg_val<uint32_t>(2);
    const uint32_t out = get_arg_val<uint32_t>(3), stamps = get_arg_val<uint32_t>(4), side = get_arg_val<uint32_t>(5);
    if constexpr (MODE == 4) {
#ifdef TRISC_UNPACK
        constexpr uint32_t K8 = SHARE ? KT : U * KT;
        PROBE_STAMP(stamps, 0);
        for (uint32_t it = 0; it < ITERS; ++it) {
            asm volatile("fence" ::: "memory");
            for (uint32_t t = 0; t < K8; ++t) {
                stage<R, STR>(act + t * 64, scratch + (t % KT) * blk::RowTile::BYTES);
            }
            PROBE_STAMP(stamps, 1 + it);
        }
#endif
        return;
    }
    compute_kernel_hw_startup<SrcOrder::Reverse>(ACT_CB, W_CB, OUT_CB);
    if constexpr (MODE == 0) {
        matmul_block_init(ACT_CB, W_CB, 0, 1, R, R > 1 ? STR : 1);
        UNPACK((get_local_cb_interface(ACT_CB).fifo_rd_ptr = act >> 4));
        PACK((get_local_cb_interface(OUT_CB).fifo_wr_ptr = out >> 4));
    } else {
        to8<MODE, STR>();
        UNPACK((get_local_cb_interface(ACT8_CB).fifo_rd_ptr = (MODE == 1 ? pre8 : scratch) >> 4));
        UNPACK((get_local_cb_interface(ACT_CB).fifo_rd_ptr = act >> 4));
        PACK((get_local_cb_interface(OUT8_CB).fifo_wr_ptr = out >> 4));
        PACK((get_local_cb_interface(OUT_CB).fifo_wr_ptr = side >> 4));
    }
    cb_wait_front(W_CB, U * KT);
    UNPACK((PROBE_STAMP(stamps, 0)));
    for (uint32_t it = 0; it < ITERS; ++it) {
#ifdef TRISC_UNPACK
        if constexpr (MODE == 2) {
            asm volatile("fence" ::: "memory");  // as after a GO: no stale line of the rows in the data cache
        }
#endif
        for (uint32_t u = 0; u < U; ++u) {
            const uint32_t a0 = SHARE ? 0 : u * KT;
            if constexpr (MODE == 0) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < KT; ++k) {
                    matmul_block(ACT_CB, W_CB, a0 + k, u * KT + k, 0, 0, 1, R, R > 1 ? STR : 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t r = 0; r < R; ++r) {
                    pack_tile<true>(r, OUT_CB, u * R + r);
                }
                tile_regs_release();
            } else {
                unit8<MODE, R, STR, KT>(act, scratch, a0, u, !SHARE || u == 0, u);
            }
        }
        PACK((ckernel::tensix_sync()));
        PACK((PROBE_STAMP(stamps, 1 + it)));
    }
    if constexpr (MODE != 0) {  // the round trip: 1x32 tiles for unit 0 on row 0, then 8x32 tiles again
        if constexpr (MODE == 3) {
            UNPACK((blk::RowTile::Gather<STR>::off()));
        }
        blk::RowTile::shape(ACT_CB, OUT_CB);
        matmul_block_init(ACT_CB, W_CB, 0, 1, 1, 1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < KT; ++k) {
            matmul_block(ACT_CB, W_CB, k, k, 0, 0, 1, 1, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, OUT_CB, 0);
        tile_regs_release();
        to8<MODE, STR>();
        unit8<MODE, R, STR, KT>(act, scratch, 0, 0, true, U);
    }
#endif
}
