// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// A GDN layer's conv ring slots after an MTP verify pass, by the DEVICE's accept count (persistent/round_accept.py
// conv_commit; stage D4, S4).  The pass's q|k|v rows are rows 0 .. ROWS - 1 of a bf16 TILE tensor [1,1,H,W] (H = ROWS or 32 for direct launch, one tile row:
// W / 32 column tiles); row r belongs in the conv slot of token position + r, a bf16 TILE [1,1,1,W] tensor (the host's
// commit: rows_served.committed_slots, a ttnn.slice of row r and a copy).  The commit keeps rows 0 .. a, a the accept count:
// fp32 [1,1,1,1], element [0, 0] of one tile, read here as ttnn/fused/gdn_rows_scan/kernels/pick.cpp reads it, so a replayed
// launch follows the rewritten value.  Where two kept rows share a slot (at five rows, rows 0 and 4) the later row is the
// slot's, as in the host's order of copies: the earlier one is not written.
//
// Data movement only, one RISC a core, no compute kernel, no semaphore, no wait but the barriers.  A core takes a range of
// column tiles.  For a tile: the q|k|v tile is read whole (2,048 bytes, as pick.cpp reads a page); row r of a bf16 tile is 32
// bytes at tile offset 32 r (face 0, columns 0-15) and 32 bytes at 512 + 32 r (face 1, columns 16-31); each piece is copied to
// a 64-byte slot of the stage and written as row 0 of the slot tensor's tile: 32 bytes at tile offsets 0 and 512, the writes
// of kernels/embed_row.cpp and of the route hub's residual (b1/unified_kernels/route_hub.hpp).  Every NoC transfer is
// DRAM <-> this core's L1 with both ends at a multiple of 64 bytes.
//
// Compile-time args: 0 ROWS (1 .. 16); then TensorAccessorArgs of accepted, of the q|k|v tensor, of a conv slot (the slots
// are alike: one accessor).  Runtime args: 0 accepted, 1 q|k|v addresses, 2 the core's first tile, 3 its tiles, then ROWS
// slot addresses: row r's slot.

#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t CB_ACCEPT = 0, CB_TILE = 1, CB_STAGE = 2;
constexpr uint32_t ROWS = get_compile_time_arg_val(0);
constexpr uint32_t HALF = 32, FACE1 = 512, SLOT = 64;  // a face's row; face 1 of a bf16 tile; a stage slot
static_assert(ROWS >= 1 && ROWS <= 16, "the rows are rows of faces 0 and 1");
}  // namespace

void kernel_main() {
    constexpr auto accept_args = TensorAccessorArgs<1>();
    constexpr auto qkv_args = TensorAccessorArgs<accept_args.next_compile_time_args_offset()>();
    constexpr auto slot_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    const uint32_t accept_addr = get_arg_val<uint32_t>(0);
    const uint32_t qkv_addr = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t tiles = get_arg_val<uint32_t>(3);
    const auto accept = TensorAccessor(accept_args, accept_addr);
    const auto qkv = TensorAccessor(qkv_args, qkv_addr);

    uint32_t accepted = 0;
    {
        cb_reserve_back(CB_ACCEPT, 1);
        const uint32_t l1 = get_write_ptr(CB_ACCEPT);
        noc_async_read_page(0, accept, l1);
        noc_async_read_barrier();
        const float value = *reinterpret_cast<volatile tt_l1_ptr float*>(l1);
        accepted = value <= 0.0f ? 0u : static_cast<uint32_t>(value);
        if (accepted >= ROWS) {
            accepted = ROWS - 1;
        }
    }
    // a kept row is written unless a later kept row has its slot
    bool writes[ROWS];
    for (uint32_t r = 0; r < ROWS; ++r) {
        writes[r] = r <= accepted;
        for (uint32_t later = r + 1; later <= accepted; ++later) {
            if (get_arg_val<uint32_t>(4 + later) == get_arg_val<uint32_t>(4 + r)) {
                writes[r] = false;
            }
        }
    }
    cb_reserve_back(CB_TILE, 1);
    cb_reserve_back(CB_STAGE, 1);
    const uint32_t tile = get_write_ptr(CB_TILE);
    const uint32_t stage = get_write_ptr(CB_STAGE);
    volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
    for (uint32_t t = first; t < first + tiles; ++t) {
        noc_async_read_page(t, qkv, tile);
        noc_async_read_barrier();
        for (uint32_t r = 0; r < ROWS; ++r) {
            if (!writes[r]) {
                continue;
            }
            for (uint32_t w = 0; w < HALF / 4; ++w) {
                out[(2 * SLOT / 4) * r + w] = in[(HALF / 4) * r + w];                        // face 0, row r
                out[(2 * SLOT / 4) * r + SLOT / 4 + w] = in[FACE1 / 4 + (HALF / 4) * r + w];  // face 1, row r
            }
            const auto slot = TensorAccessor(slot_args, get_arg_val<uint32_t>(4 + r));
            noc_async_write(stage + 2 * SLOT * r, slot.get_noc_addr(t, 0), HALF);
            noc_async_write(stage + 2 * SLOT * r + SLOT, slot.get_noc_addr(t, FACE1), HALF);
        }
        noc_async_write_barrier();  // the stage and the tile are reused by the next tile
    }
}
