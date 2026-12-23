// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// PLE rows commit (persistent/ple_rows.py): the nine conv state rows after n of a verify pass's R rows.  With W = the nine
// state rows followed by the pass's R normalized rows, state row j becomes W[j + n].  One core a column block of T tiles
// (tiles first..first+T-1 of every tensor): the nine sources into the staging CB, one read barrier, then the nine writes.
// Every source is read before any state row is written, so the order of the rows does not matter.  Whole tiles, no arithmetic.
// Compile-time args: 0 T, then TensorAccessorArgs (one set: the tensors are alike, bf16 TILE [1,1,4,640] in DRAM).
// Runtime args: 0-8 the sources' buffer addresses (W[n] .. W[n + 8]), 9-17 the nine state rows' addresses, 18 the first tile.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "../../kernels/zones.h"

constexpr uint32_t T = get_compile_time_arg_val(0);
constexpr uint32_t ROWS = 9;
constexpr uint32_t BF16_TILE = 2048;
constexpr uint32_t c_stage = 0;

void kernel_main() {
    constexpr auto a0 = TensorAccessorArgs<1>();
    const uint32_t first = get_arg_val<uint32_t>(2 * ROWS);
    Noc noc;
    DataflowBuffer stage(c_stage);
    FUSED_ZONE("fz_pl_state_shift");
    stage.reserve_back(ROWS * T);
    for (uint32_t j = 0; j < ROWS; ++j) {
        const auto src = TensorAccessor(a0, get_arg_val<uint32_t>(j));
        for (uint32_t t = 0; t < T; ++t) {
            noc.async_read(src, stage, BF16_TILE, {.page_id = first + t, .offset_bytes = 0}, {.offset_bytes = (j * T + t) * BF16_TILE});
        }
    }
    noc.async_read_barrier();
    stage.push_back(ROWS * T);
    stage.wait_front(ROWS * T);
    for (uint32_t j = 0; j < ROWS; ++j) {
        const auto dst = TensorAccessor(a0, get_arg_val<uint32_t>(ROWS + j));
        for (uint32_t t = 0; t < T; ++t) {
            noc.async_write(stage, dst, BF16_TILE, {.offset_bytes = (j * T + t) * BF16_TILE}, {.page_id = first + t, .offset_bytes = 0});
        }
    }
    noc.async_write_barrier();
    stage.pop_front(ROWS * T);
}
