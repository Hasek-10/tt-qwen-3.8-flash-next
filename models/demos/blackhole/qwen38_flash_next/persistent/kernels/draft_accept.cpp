// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// One core a chip: the greedy accept of an MTP round on the device (persistent/round_accept.py; stage D4, S3).
// In: ROWS verify token rows (fp32 TILE [1,1,1,32], replicated; lane 0 of row i = g_i, the target's greedy token after verify
// row i, an integer-valued fp32) and the draft row (the same kind; lanes 0 .. ROWS - 2 = d_1 .. d_{ROWS-1}: draft_lanes.cpp's
// output).  The rule is mtp5.accept_greedy's (production's decide_greedy): d_{i+1} is kept while it equals g_i; a drafts are
// kept and the round's next token is g_a.
// Out:
//   n        uint32 ROW_MAJOR [1,1,1,1], word 0 = a + 1: the rows the commit keeps (QsaRowsCommit's n scalar has this form);
//   next     a token row, lane 0 = g_a, lanes 1 .. 15 zero: the next round's last token, as the LM head leaves a token;
//   emitted  a token-rows tile, lanes 0 .. a - 1 = d_1 .. d_a, lane a = g_a, lanes a + 1 .. 15 the fill word;
//   accepted fp32 TILE [1,1,1,1], element [0, 0] = a as a float (the rest of its first grain zero): production's accept count,
//            which its selectors read (ttnn/fused/gdn_rows_scan/kernels/pick.cpp takes the prefix state slot from it).
// Lanes 16 .. 31 (face 1) of the two rows are not written: they are made of zeros and nothing else writes them.
//
// Two ids are equal when their fp32 words are equal, +0.0 and -0.0 taken as one (ids are integer-valued and not negative, so
// equal values have equal words but for the sign of zero).  No float arithmetic.
//
// Data movement only, one RISC, no compute kernel, no semaphore, no wait but the two barriers.  Every NoC read and write is
// DRAM <-> this core's L1 at multiples of 64 bytes: the calls are kernels/draft_lanes.cpp's and kernels/embed_row.cpp's
// (a 64-byte grain read of a token row at page 0 offset 0; a write from the stage to page 0 offset 0), and the scalar's
// 4-byte write from a 64-byte-aligned stage offset is ttnn/fused/position_derive/kernels/advance.cpp's.
//
// Named compile-time args: cb_stage, rows (2 .. 16).  Compile-time args: TensorAccessorArgs(a token row) (the verify rows,
// the draft row, next and emitted are alike: one accessor), then (n), then (accepted).  Runtime args: 0 .. ROWS - 1 the verify
// rows' buffer addresses, ROWS the draft row's, ROWS + 1 next's, ROWS + 2 emitted's, ROWS + 3 n's, ROWS + 4 the fill word
// (fp32 bits), ROWS + 5 accepted's.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t CB_STAGE = get_named_compile_time_arg_val("cb_stage");
constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr uint32_t GRAIN = 64;  // the DRAM read grain: 16 fp32
constexpr uint32_t LANES = 16;
constexpr uint32_t SCALAR_BYTES = 4;
// the stage: grains 0 .. ROWS - 1 the verify rows' first grains, then the draft row's, then the three outputs
constexpr uint32_t STAGE_DRAFT = GRAIN * ROWS, STAGE_NEXT = GRAIN * (ROWS + 1), STAGE_EMIT = GRAIN * (ROWS + 2), STAGE_N = GRAIN * (ROWS + 3);
constexpr uint32_t STAGE_ACC = GRAIN * (ROWS + 4);
static_assert(ROWS >= 2 && ROWS <= LANES, "ROWS - 1 drafts and the next token fit one grain");

static inline uint32_t canonical(uint32_t bits) { return (bits << 1) == 0 ? 0u : bits; }  // -0.0 as +0.0

// The fp32 word of a small count (0 .. 15), without float code: 0 is +0.0; otherwise 2^e times 1.f with e the top bit's place.
static inline uint32_t fp32_of_count(uint32_t v) {
    if (v == 0) {
        return 0u;
    }
    uint32_t e = 0;
    while ((v >> (e + 1)) != 0) {
        ++e;
    }
    return ((127u + e) << 23) | ((v - (1u << e)) << (23 - e));
}

void kernel_main() {
    constexpr auto a_token = TensorAccessorArgs<0>();
    constexpr auto a_n = TensorAccessorArgs<a_token.next_compile_time_args_offset()>();
    const auto next = TensorAccessor(a_token, get_arg_val<uint32_t>(ROWS + 1));
    const auto emitted = TensorAccessor(a_token, get_arg_val<uint32_t>(ROWS + 2));
    constexpr auto a_acc = TensorAccessorArgs<a_n.next_compile_time_args_offset()>();
    const auto n = TensorAccessor(a_n, get_arg_val<uint32_t>(ROWS + 3));
    const auto accepted = TensorAccessor(a_acc, get_arg_val<uint32_t>(ROWS + 5));
    const uint32_t fill = get_arg_val<uint32_t>(ROWS + 4);

    Noc noc;
    DataflowBuffer stage(CB_STAGE);
    stage.reserve_back(1);
    const uint32_t base = stage.get_write_ptr();

    for (uint32_t j = 0; j <= ROWS; ++j) {  // the ROWS verify rows, then the draft row
        const auto row = TensorAccessor(a_token, get_arg_val<uint32_t>(j));
        noc.async_read(row, stage, GRAIN, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = GRAIN * j});
    }
    noc.async_read_barrier();

    volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    volatile tt_l1_ptr uint32_t* draft = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + STAGE_DRAFT);
    uint32_t a = 0;  // drafts kept: d_{a+1} (lane a) against g_a (lane 0 of verify row a)
    while (a < ROWS - 1 && canonical(draft[a]) == canonical(in[(GRAIN / 4) * a])) {
        ++a;
    }
    const uint32_t token = in[(GRAIN / 4) * a];  // g_a

    volatile tt_l1_ptr uint32_t* o_next = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + STAGE_NEXT);
    volatile tt_l1_ptr uint32_t* o_emit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + STAGE_EMIT);
    volatile tt_l1_ptr uint32_t* o_n = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + STAGE_N);
    for (uint32_t w = 0; w < LANES; ++w) {
        o_next[w] = w == 0 ? token : 0u;
        o_emit[w] = w < a ? draft[w] : (w == a ? token : fill);
    }
    o_n[0] = a + 1;
    volatile tt_l1_ptr uint32_t* o_acc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + STAGE_ACC);
    for (uint32_t w = 0; w < LANES; ++w) {
        o_acc[w] = w == 0 ? fp32_of_count(a) : 0u;
    }

    noc.async_write(stage, next, GRAIN, {.offset_bytes = STAGE_NEXT}, {.page_id = 0, .offset_bytes = 0});
    noc.async_write(stage, emitted, GRAIN, {.offset_bytes = STAGE_EMIT}, {.page_id = 0, .offset_bytes = 0});
    noc.async_write(stage, n, SCALAR_BYTES, {.offset_bytes = STAGE_N}, {.page_id = 0, .offset_bytes = 0});
    noc.async_write(stage, accepted, GRAIN, {.offset_bytes = STAGE_ACC}, {.page_id = 0, .offset_bytes = 0});
    noc.async_write_barrier();
    stage.push_back(1);
}
