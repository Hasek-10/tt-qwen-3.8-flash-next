// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// One core a chip: a round's draft tokens gathered into one device row (persistent/mtp_row.py Kit.lanes; stage D4, S1).
// In: ROWS token rows (fp32 TILE [1,1,1,32], replicated; lane 0 = a token id as an integer-valued fp32: what the LM head's
// top-k launch leaves, one row a draft).  Out: one row of the same kind whose lanes 0 .. ROWS - 1 are those ids in the order
// of the runtime arguments, and whose lanes ROWS .. 15 are the fill word.  Lanes 16 .. 31 (face 1) are not written: the row
// is made of zeros and nothing else writes it.  This is production's token-rows tile (ttnn/embedding.py
// embed_device_token_rows reads a token a lane).
//
// Data movement only, one RISC, no compute kernel, no wait but the two barriers.  Every NoC read and write is DRAM <-> this
// core's L1 with both ends at a multiple of 64 bytes: lane 0 of a token row is the first word of its tile's first 64-byte
// grain, and row 0 of face 0 of the output (16 fp32) is one grain at tile offset 0.  The calls are kernels/embed_row.cpp's
// (the stage buffer, a grain read of a token row at page 0 offset 0, a write from the stage to page 0 offset 0), which runs
// on the chips; the 64-byte write of a token row's first grain is lm_head_hub.hpp's.
//
// Named compile-time args: cb_stage, rows (1 .. 16).  Compile-time args: TensorAccessorArgs(a token row) (the input rows
// are alike: one accessor, ROWS addresses), then (the output row).  Runtime args: 0 .. ROWS - 1 the input rows' buffer
// addresses, ROWS the output's, ROWS + 1 the fill word (fp32 bits).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t CB_STAGE = get_named_compile_time_arg_val("cb_stage");
constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr uint32_t GRAIN = 64;   // the DRAM read grain: 16 fp32
constexpr uint32_t LANES = 16;   // the lanes of one grain
// the stage: grain j is input row j's first grain, then the output grain
constexpr uint32_t STAGE_OUT = GRAIN * ROWS;
static_assert(ROWS >= 1 && ROWS <= LANES, "one output grain holds sixteen lanes");

void kernel_main() {
    constexpr auto a_token = TensorAccessorArgs<0>();
    constexpr auto a_out = TensorAccessorArgs<a_token.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(a_out, get_arg_val<uint32_t>(ROWS));
    const uint32_t fill = get_arg_val<uint32_t>(ROWS + 1);

    Noc noc;
    DataflowBuffer stage(CB_STAGE);
    stage.reserve_back(1);
    const uint32_t base = stage.get_write_ptr();

    for (uint32_t j = 0; j < ROWS; ++j) {
        const auto token = TensorAccessor(a_token, get_arg_val<uint32_t>(j));
        noc.async_read(token, stage, GRAIN, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = GRAIN * j});
    }
    noc.async_read_barrier();

    volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    volatile tt_l1_ptr uint32_t* lanes = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + STAGE_OUT);
    for (uint32_t w = 0; w < LANES; ++w) {
        lanes[w] = w < ROWS ? in[(GRAIN / 4) * w] : fill;  // lane 0 of input row w
    }

    noc.async_write(stage, out, GRAIN, {.offset_bytes = STAGE_OUT}, {.page_id = 0, .offset_bytes = 0});
    noc.async_write_barrier();
    stage.push_back(1);
}
