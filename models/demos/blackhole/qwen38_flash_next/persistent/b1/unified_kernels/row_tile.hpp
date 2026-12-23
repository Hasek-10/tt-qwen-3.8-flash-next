// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Rows in one tile (b1/ROWTILE.md): the R rows of a multi-row activation as the rows of one 8x32 bf16 tile a K tile, so that one
// matmul applies a weight tile to every row.  An in0 tile with fewer than 16 rows takes llk_math_matmul.h's partial-face path,
// four MVMULs a fidelity phase whatever its rows (an MVMUL takes eight rows of source B), and each row's sums come from its own
// lanes; a 1x32 tile takes the same four.
//
// Layouts.  The rows arrive side by side: row r's K tile t is a 1x32 tile (64 bytes: values 0-15, then 16-31) at
// src + (r x STR + t) x 64.  An 8x32 bf16 tile is face 0 (rows 0-7 of values 0-15, 32 bytes a row) and then face 1 (values 16-31)
// 256 bytes on; row r of a face is 32 r bytes into it.  An 8x32 fp32 output tile is the same with 64 bytes a row: row r's values
// 0-15 at 64 r and 16-31 at 512 + 64 r, which are the two halves of that row's 1x32 fp32 tile.
//
// The unpacker gathers the rows (Gather): the 8x32 tile is never written to L1.  For the matmul's in0 (source B, unpacker 1),
// the unpack thread issues one 16-value UNPACR a row and face instead of the LLK's one a face, each reading its row's half of
// the K tile where it lies and writing it to its row of source B (face 0's row r is source B row r, face 1's is row 16 + r, as
// the LLK's partial-face unpack of an 8x32 tile puts them).  Source A (the weight tile) is the LLK's.
#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/reconfig_data_format.h"
#endif

namespace pd_blocks {

struct RowTile {
    static constexpr uint32_t ROWS = 8, BYTES = 512, FACE = 256, ROW = 32;
    static constexpr uint32_t OUT_BYTES = 1024, OUT_FACE = 512, OUT_ROW = 64;

#if defined(COMPILE_FOR_TRISC)
    // The unpacker's source B (the matmul's in0, SrcOrder::Reverse) and the packer switched to the tiles of in0_cb and out_cb:
    // source B's face geometry (compute_kernel_hw_startup programs its first in0 CB's, and a matmul init does not touch it) and
    // the pack MOP (the face rows of the output CB).  Every TRISC calls it; a matmul init for in0_cb follows.  The data formats
    // stay (bf16 in, fp32 out, both shapes).
    static inline __attribute__((always_inline)) void shape([[maybe_unused]] uint32_t in0_cb, [[maybe_unused]] uint32_t out_cb) {
        UNPACK((llk_unpack_reconfig_tile_shape_srcb(in0_cb)));
        PACK((llk_pack_init(out_cb)));
    }
#endif

#if defined(TRISC_UNPACK)
    // The gather, on the unpack thread; the rows STR 1x32 tiles apart.
    //
    // An uncompressed UNPACR on unpacker 1 reads its run of values from value ((Z x YDim + Y) x XDim + X) after its base, with Z
    // from its channel 0 address counter and X, Y from the same counter (the tt-isa-documentation UNPACR functional model), and
    // writes them from (ch1 Y x Ystride + ch1 Z x Zstride) bytes into source B.  The gather sets XDim 16 and YDim = 2 STR / ZINC
    // and steps Z by ZINC a row: row r (Z = ZINC r) starts 2 STR x 16 values (STR tiles) on, and Y = 1 is the face-1 half 16
    // values on.  On the output side ch1 Y steps a row with Ystride 32 bytes (a row of bf16 source B) and ch1 Z = 1 is face 1
    // (Zstride 512 bytes, 16 rows: configure_unpack_AB's).  Each UNPACR is 16 values from a 16-byte aligned address into one
    // whole row of source B: no tileize, no burst across a group of 16 rows, no misaligned start.
    template <uint32_t STR>
    struct Gather {
        static constexpr uint32_t ZINC = 2 * STR <= 255 ? 1 : (STR <= 255 ? 2 : 3);
        static constexpr uint32_t YDIM = 2 * STR / ZINC;
        static_assert((2 * STR) % ZINC == 0 && YDIM >= 2 && YDIM <= 255,
                      "YDim is 8 bits and Z steps 3 at most: STR of 255 or less, or a multiple of 3 up to 382");
        // an UNPACR's counter steps: ch1 Y + 1 (source B's next row), ch0 Z + ZINC (the next row in L1)
        static constexpr uint32_t ADDR = (1 << 6) | ZINC;

        // Source B set up for the gather: the descriptor's XDim 16 and YDim, ch1's Y stride, and a run of 16 values (x_end).
        // After a matmul init for the 8x32 in0 CB (the math's partial-face MOP and the srcA MOP; its X end of 128 values is
        // replaced).  The LLK's unpacks of source B never step ch1 Y (only Z), so the Y stride is not read by them.
        static inline __attribute__((always_inline)) void on() {
            TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK1);
            cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32, 0, 0xffff0000>(16u << 16);
            cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1, 0, 0xff>(YDIM);
            cfg_reg_rmw_tensix<UNP1_ADDR_CTRL_XY_REG_1_Ystride_RMW>(32);
            x_end();
        }
        // A run of 16 values: after any later matmul init for the 8x32 in0 CB.
        static inline __attribute__((always_inline)) void x_end() { TTI_SETADCXX(p_setadc::UNP_B, 15, 0); }
        // Back to the LLK's source B: YDim 1 (configure_unpack_AB's).  XDim stays 16, a 1x32 tile's; shape() and the matmul init
        // for the next in0 CB program its XDim and X end.
        static inline __attribute__((always_inline)) void off() {
            TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK1);
            cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1, 0, 0xff>(1);
        }

        // One matmul's unpack, as llk_unpack_AB_matmul for ct = rt = kt = 1 does it, with source B gathered: the R rows' K tile
        // whose row 0 is at act (bytes, 16-byte aligned), and in1 tile i1 of cb as source A through the matmul init's MOP.
        // Source B's rows R .. 7 and 16 + R .. 23 are zero (the LLK's ZEROSRC for a partial face).
        template <uint32_t R>
        static inline __attribute__((always_inline)) void matmul(uint32_t act, uint32_t cb, uint32_t i1) {
            static_assert(R >= 1 && R <= ROWS && ZINC * R <= 255, "up to eight rows");
            volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
            const uint32_t w = get_local_cb_interface(cb).fifo_rd_ptr - 1 + get_local_cb_interface(cb).fifo_page_size * i1;
            wait_for_next_context(2);
            _llk_unpack_configure_addresses_(w, (act >> 4) - 1, cfg);  // the weight tile to SEC0, the rows to SEC1
            semaphore_post(semaphore::UNPACK_SYNC);
            TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
            TTI_UNPACR_NOP(SrcB, 0, 0, 0, 0, 0, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
#pragma GCC unroll 8
            for (uint32_t r = 0; r < R; ++r) {  // face 0: row r's values 0-15 to source B row r
                TTI_UNPACR(SrcB, ADDR, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
            }
            TTI_SETADCXY(p_setadc::UNP_B, 0, 0, 1, 0, 0b1010);  // face 1: ch0 Y 1 (16 values on), ch1 Y 0
            TTI_SETADCZW(p_setadc::UNP_B, 0, 1, 0, 0, 0b0101);  // ch0 Z 0 (row 0), ch1 Z 1 (source B row 16)
#pragma GCC unroll 8
            for (uint32_t r = 0; r + 1 < R; ++r) {  // face 1: values 16-31 to source B row 16 + r; the last hands the bank over
                TTI_UNPACR(SrcB, ADDR, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
            }
            TTI_UNPACR(SrcB, ADDR, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
            TTI_SETADCXY(p_setadc::UNP_B, 0, 0, 0, 0, 0b1010);
            TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0101);
            TT_MOP(0, 0, unp_cfg_context == 0 ? 0 : 0xff);  // source A: the weight tile
            t6_semaphore_get(semaphore::UNPACK_SYNC);
            switch_config_context(unp_cfg_context);
        }
    };
#elif defined(COMPILE_FOR_TRISC)
    template <uint32_t STR>
    struct Gather {};  // the math and pack threads name it only inside UNPACK(())
#endif
};

}  // namespace pd_blocks
