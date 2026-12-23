// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// One core a chip: the device-token embedding as one program (persistent/embed_row.py; serving/install.py's embed_fused).
// In: the persistent token row (fp32 TILE [1,1,1,32], replicated; lane 0 = the token id as an integer-valued fp32) and
// this chip's hidden-sharded copy of the embedding table (bf16 ROW_MAJOR [VOCAB, 640]: row v = the chip's 640 columns of
// token v, one 1,280-byte page).  Out: row 0 of the 80 tiles of the residual (bf16 TILE [1,4,1,640]; branch b's tiles
// are pages 20 b .. 20 b + 19): the token's row in every branch, or zeros for an id outside [0, VOCAB).
// This is what today's chain leaves there (subtract, clamp, typecast, untilize, embedding, all_reduce, mesh_partition,
// repeat_interleave): one owner's row plus three exact zero rows.  A copy equals that sum only for a table without
// -0.0, denormals and exponent-255 values; embed_row.py refuses a table that holds one.
//
// Data movement only, one RISC, no compute kernel.  Every NoC read and write here is DRAM <-> this core's L1 with both
// ends at a multiple of 64 bytes: row 0 of a bf16 tile is 32 bytes at tile offset 0 (face 0, columns 0-15) and 32
// bytes at tile offset 512 (face 1, columns 16-31), so the second halves are first copied to 64-byte slots of their
// own.  The same reads and writes as ttnn/fused/greedy_tail/kernels/resolve.cpp (the stage CB, a grain read, a page
// read, writes from the stage) and the same tile offsets as the route hub's residual read and write
// (b1/unified_kernels/route_hub.hpp: get_noc_addr(t, 0) and get_noc_addr(t, 512), 32 bytes each).
//
// Named compile-time args: cb_stage, vocab, branches, tiles.  Compile-time args: TensorAccessorArgs(token row),
// (table), (residual).  Runtime args: the three buffer addresses in that order.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t CB_STAGE = get_named_compile_time_arg_val("cb_stage");
constexpr uint32_t VOCAB = get_named_compile_time_arg_val("vocab");
constexpr uint32_t BRANCHES = get_named_compile_time_arg_val("branches");
constexpr uint32_t TILES = get_named_compile_time_arg_val("tiles");  // the tiles of one branch's row: 640 / 32
constexpr uint32_t GRAIN = 64;                // the DRAM read grain, and one tile's share of a table row (32 bf16)
constexpr uint32_t HALF = 32;                 // row 0 of one face: 16 bf16
constexpr uint32_t FACE1 = 512;               // face 1 of a bf16 tile
constexpr uint32_t ROW_BYTES = TILES * GRAIN;  // one table row: 1,280 bytes
// the stage (embed_row.py STAGE_*): the token grain, the table row, the second halves at 64-byte slots
constexpr uint32_t STAGE_TOKEN = 0, STAGE_ROW = GRAIN, STAGE_HALF = STAGE_ROW + ROW_BYTES;

void kernel_main() {
    constexpr auto a_token = TensorAccessorArgs<0>();
    constexpr auto a_table = TensorAccessorArgs<a_token.next_compile_time_args_offset()>();
    constexpr auto a_out = TensorAccessorArgs<a_table.next_compile_time_args_offset()>();
    const auto token = TensorAccessor(a_token, get_arg_val<uint32_t>(0));
    const auto table = TensorAccessor(a_table, get_arg_val<uint32_t>(1));
    const auto out = TensorAccessor(a_out, get_arg_val<uint32_t>(2));

    Noc noc;
    DataflowBuffer stage(CB_STAGE);
    stage.reserve_back(1);
    const uint32_t base = stage.get_write_ptr();

    // lane 0 of the token row: the first fp32 of the tile (face 0, row 0, column 0)
    noc.async_read(token, stage, GRAIN, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = STAGE_TOKEN});
    noc.async_read_barrier();
    const uint32_t bits = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + STAGE_TOKEN)[0];

    // The id as an integer, without soft float (embed_row.token_id_of_bits is this, tested against int() for every id):
    // +-0.0 is token 0; a negative value, a value of 2^24 or more, an infinity or a NaN is outside the vocabulary;
    // otherwise the integer part (the row holds integer-valued ids, so nothing is cut off).
    uint32_t id = VOCAB;
    if ((bits << 1) == 0) {
        id = 0;
    } else if ((bits >> 31) == 0) {
        const uint32_t exponent = bits >> 23;
        if (exponent < 127) {
            id = 0;
        } else if (exponent < 127 + 24) {
            id = ((bits & 0x7FFFFFu) | 0x800000u) >> (23 - (exponent - 127));
        }
    }

    volatile tt_l1_ptr uint32_t* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + STAGE_ROW);
    if (id < VOCAB) {
        noc.async_read(table, stage, ROW_BYTES, {.page_id = id, .offset_bytes = 0}, {.offset_bytes = STAGE_ROW});
        noc.async_read_barrier();
    } else {
        for (uint32_t w = 0; w < ROW_BYTES / 4; ++w) {
            row[w] = 0;
        }
    }

    // tile t's share of the row is bytes 64 t .. 64 t + 63: columns 0-15 stay where they are (a 64-byte boundary),
    // columns 16-31 (at 64 t + 32) go to a 64-byte slot of their own
    volatile tt_l1_ptr uint32_t* half = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + STAGE_HALF);
    for (uint32_t t = 0; t < TILES; ++t) {
        for (uint32_t w = 0; w < HALF / 4; ++w) {
            half[(GRAIN / 4) * t + w] = row[(GRAIN / 4) * t + HALF / 4 + w];
        }
    }

    for (uint32_t b = 0; b < BRANCHES; ++b) {
        for (uint32_t t = 0; t < TILES; ++t) {
            const uint32_t page = b * TILES + t;
            noc.async_write(
                stage, out, HALF, {.offset_bytes = STAGE_ROW + GRAIN * t}, {.page_id = page, .offset_bytes = 0});
            noc.async_write(
                stage, out, HALF, {.offset_bytes = STAGE_HALF + GRAIN * t}, {.page_id = page, .offset_bytes = FACE1});
        }
    }
    noc.async_write_barrier();
    stage.push_back(1);
}
