// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The writer of a PLE normalize core whose output is all-gathered inside the program (ple.normalize_gather): each of
// its TILES packed tiles goes into this chip's own page of the gathered tensor (the page ttnn.all_gather writes it to)
// and into a slot of a transport core's scratch CB (the same L1 address on every core that declares the CB), and that
// core's scratch semaphore steps by one a tile; gr_fold's transport (transport_phase.h, SOURCE 1) waits for its count
// of tiles and sends them to the same pages on the other chips.  Tiles come from the compute kernel BATCH at a time.
// The handover is gr_read's mcast_phase.h: a 1x1 multicast on this writer's NoC, the write barrier, then the semaphore.
// Compile-time args: 0 src cb, 1 scratch cb, 2 TILES, 3 BATCH (divides TILES), 4 scratch semaphore id,
//   5.. TensorAccessorArgs of the gathered tensor.
// Runtime args: 0 first scratch slot, 1 slot stride, 2-3 the transport core's NoC x y, 4 gathered tensor address,
//   5 first page, 6 page stride.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "../../kernels/zones.h"

constexpr uint32_t SRC_CB = get_compile_time_arg_val(0);
constexpr uint32_t SCRATCH_CB = get_compile_time_arg_val(1);
constexpr uint32_t TILES = get_compile_time_arg_val(2);
constexpr uint32_t BATCH = get_compile_time_arg_val(3);
constexpr uint32_t SEM_SCRATCH = get_compile_time_arg_val(4);
constexpr uint32_t ACCESSOR_BASE = 5;
static_assert(BATCH > 0 && TILES % BATCH == 0, "the tiles come in whole batches");

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<ACCESSOR_BASE>();
    const uint32_t slot_first = get_arg_val<uint32_t>(0);
    const uint32_t slot_stride = get_arg_val<uint32_t>(1);
    const uint32_t x = get_arg_val<uint32_t>(2);
    const uint32_t y = get_arg_val<uint32_t>(3);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(4));
    const uint32_t page_first = get_arg_val<uint32_t>(5);
    const uint32_t page_stride = get_arg_val<uint32_t>(6);
    const uint32_t tile_bytes = get_tile_size(SRC_CB);

    Noc noc;
    DataflowBuffer src(SRC_CB);
    DataflowBuffer scratch(SCRATCH_CB);
    Semaphore<> scratch_ready(SEM_SCRATCH);
    const uint32_t scratch_addr = scratch.get_write_ptr();  // the CB sits at one address on every core that declares it
    MulticastEndpoint mcast;
    {
        FUSED_ZONE("fz_ple_nfw_main");
        for (uint32_t done = 0; done < TILES; done += BATCH) {
            src.wait_front(BATCH);
            const uint32_t src_addr = src.get_read_ptr();
            for (uint32_t t = 0; t < BATCH; ++t) {
                noc.async_write_multicast(
                    CoreLocalMem<uint32_t>(src_addr + t * tile_bytes),
                    mcast,
                    tile_bytes,
                    1,
                    {},
                    {.noc_x_start = x,
                     .noc_y_start = y,
                     .noc_x_end = x,
                     .noc_y_end = y,
                     .addr = scratch_addr + (slot_first + (done + t) * slot_stride) * tile_bytes});
                noc.async_write(
                    src, out, tile_bytes, {.offset_bytes = t * tile_bytes}, {.page_id = page_first + (done + t) * page_stride});
            }
            noc.async_write_barrier();
            scratch_ready.up(noc, x, y, BATCH);
            src.pop_front(BATCH);
        }
        noc.async_atomic_barrier();
    }
}
