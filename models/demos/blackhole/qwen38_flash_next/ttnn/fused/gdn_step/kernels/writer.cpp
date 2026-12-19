// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Per (lane, head) item: the 16 new state tiles to the lane's state, the head's 4 gated tiles to the output (whole
// tiles when rows == 1, else only the lane's row of each tile), and with DEBUG_TAPS the item's 18 tap tiles.
// Compile-time args: 0 rows; then TensorAccessorArgs of state, out [, debug].  Runtime args: 0 state, 1 out
// [, 2 debug] addresses, then items, [with GDN_SPLIT: the head's NoC rectangle as this RISC's multicast corners (4) and
// its X cores' NoC x y (2 X),] then (lane, head [, part]) per item.
// The head split (GDN_SPLIT = X > 1, one row): before the state, this core's NJ o tiles (CB_OOWN) go into slot part * NJ of
// CB_OG on every core of the head, itself included, and raise each one's gather semaphore; once all X are in, CB_OG goes to
// the compute's gated norm.  Then the owned state tiles, and the owned gated tiles.
// The gated rows to the route hub (GDN_OUT_HUB, gdn_route at one row): runtime args 2-4 (after the addresses) are the route hub's
// NoC x y and this chip's X3 slot in its L1.  Each gated tile this core owns also goes, as its row 0 (32 B of face 0 and 32 B of face
// 1), to slot + 64 page, before the tile's DRAM write; the handoff's write barrier covers both, so the hub skips its 96 reads of the
// gated tensor.  The same bytes the hub would have read from the tile in DRAM.
// The packed conv (GDN_PACKED): first, row 2t of the compute's packed conv tile (CB_QKVP) into row 0 of CB_QKV's tile t, whose
// other rows this RISC zeroes once a launch (CB_QKV holds exactly the item's 12 tiles, so every item uses the same pages).

#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"
#include "../../kernels/zones.h"

namespace {
constexpr uint32_t CB_OUTS = 25, CB_OUTG = 26, CB_OOWN = 29, CB_OG = 30, CB_DBG = 28;
constexpr uint32_t HEADS = 12, HT = 4, DBG_TILES = 28;
#ifndef GDN_SPLIT
#define GDN_SPLIT 1
#endif
constexpr uint32_t SPLIT = GDN_SPLIT, NJ = 4 / SPLIT, STATE_TILES = HT * NJ;
constexpr uint32_t SEM_GATHER = 2;
#ifdef GDN_PACKED
constexpr uint32_t CB_QKV_W = 11, CB_QKVP_W = 31, QKV_TILES_W = 12;
#endif
constexpr uint32_t BF16_TILE = 2048, FP32_TILE = 4096, FACE_BYTES = 512, HALF_ROW_BYTES = 32;
}  // namespace

void kernel_main() {
    constexpr uint32_t ROWS = get_compile_time_arg_val(0);
    constexpr auto state_args = TensorAccessorArgs<1>();
    constexpr auto out_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
#ifdef DEBUG_TAPS
    constexpr auto dbg_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
#endif
    uint32_t arg = 0;
    const uint32_t state_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t out_addr = get_arg_val<uint32_t>(arg++);
#ifdef DEBUG_TAPS
    const uint32_t dbg_addr = get_arg_val<uint32_t>(arg++);
    const auto dbg = TensorAccessor(dbg_args, dbg_addr);
#endif
#ifdef GDN_OUT_HUB
    static_assert(ROWS == 1, "the gated rows go to the route hub at one row");
    const uint32_t hub_x = get_arg_val<uint32_t>(arg++);
    const uint32_t hub_y = get_arg_val<uint32_t>(arg++);
    const uint32_t hub_slot = get_arg_val<uint32_t>(arg++);
#endif
    const uint32_t items = get_arg_val<uint32_t>(arg++);
    uint32_t gx0 = 0, gy0 = 0, gx1 = 0, gy1 = 0, mx[SPLIT], my[SPLIT];
    if constexpr (SPLIT > 1) {
        gx0 = get_arg_val<uint32_t>(arg++);
        gy0 = get_arg_val<uint32_t>(arg++);
        gx1 = get_arg_val<uint32_t>(arg++);
        gy1 = get_arg_val<uint32_t>(arg++);
        for (uint32_t m = 0; m < SPLIT; ++m) {  // the X cores' NoC x y
            mx[m] = get_arg_val<uint32_t>(arg++);
            my[m] = get_arg_val<uint32_t>(arg++);
        }
    }
    const auto state = TensorAccessor(state_args, state_addr);
    const auto out = TensorAccessor(out_args, out_addr);
#ifdef GDN_PACKED
    {
        const uint32_t qkv = get_write_ptr(CB_QKV_W);
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t k = 0; k < QKV_TILES_W * BF16_TILE / MEM_ZEROS_SIZE; ++k) {
            noc_async_read(zeros, qkv + k * MEM_ZEROS_SIZE, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
    }
#endif

    for (uint32_t item = 0; item < items; ++item) {
        FUSED_ZONE("fz_gs_w_item");
        const uint32_t lane = get_arg_val<uint32_t>(arg++);
        const uint32_t head = get_arg_val<uint32_t>(arg++);

        const uint32_t part = SPLIT > 1 ? get_arg_val<uint32_t>(arg++) : 0;
        const uint32_t col0 = part * NJ;  // the first value tile column this core owns
#ifdef GDN_PACKED
        {
            cb_wait_front(CB_QKVP_W, 1);
            cb_reserve_back(CB_QKV_W, QKV_TILES_W);
            volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_QKVP_W));
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_QKV_W));
            for (uint32_t t = 0; t < QKV_TILES_W; ++t) {
                const uint32_t row = ((t >= 8 ? 2 * FACE_BYTES : 0) + ((2 * t) & 15) * HALF_ROW_BYTES) / 4;  // packed row 2t
                const uint32_t tile = t * BF16_TILE / 4;
                for (uint32_t w = 0; w < HALF_ROW_BYTES / 4; ++w) {
                    dst[tile + w] = src[row + w];                                       // its left half to face 0 row 0
                    dst[tile + FACE_BYTES / 4 + w] = src[row + FACE_BYTES / 4 + w];     // its right half to face 1 row 0
                }
            }
            cb_push_back(CB_QKV_W, QKV_TILES_W);
            cb_pop_front(CB_QKVP_W, 1);
        }
#endif
        if constexpr (SPLIT > 1) {
            // this core's o tiles into slot part * NJ of every member's CB_OG (the same L1 address on each), acknowledged
            // before the counts, so a member's count says its tile is in place
            cb_wait_front(CB_OOWN, NJ);
            cb_reserve_back(CB_OG, HT);
            const uint32_t slot = get_write_ptr(CB_OG) + col0 * BF16_TILE;
            noc_async_write_multicast_loopback_src(
                get_read_ptr(CB_OOWN), get_noc_multicast_addr(gx0, gy0, gx1, gy1, slot), NJ * BF16_TILE, SPLIT);
            noc_async_write_barrier();
            for (uint32_t m = 0; m < SPLIT; ++m) {
                noc_semaphore_inc(get_noc_addr(mx[m], my[m], get_semaphore(SEM_GATHER)), 1);
            }
            cb_pop_front(CB_OOWN, NJ);
            volatile tt_l1_ptr uint32_t* gathered = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_GATHER));
            noc_semaphore_wait_min(gathered, SPLIT);
            // reset before the norm runs: no member's next count can come before this core's gated tiles are written
            noc_semaphore_set(gathered, 0);
            cb_push_back(CB_OG, HT);
        }
        cb_wait_front(CB_OUTS, STATE_TILES);
        {
            const uint32_t l1 = get_read_ptr(CB_OUTS);
            for (uint32_t t = 0; t < STATE_TILES; ++t) {
                const uint32_t page = (lane * HEADS + head) * HT * HT + (t / NJ) * HT + col0 + t % NJ;
                noc_async_write_page(page, state, l1 + t * FP32_TILE);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(CB_OUTS, STATE_TILES);

        cb_wait_front(CB_OUTG, HT);
        {
            const uint32_t l1 = get_read_ptr(CB_OUTG);
            for (uint32_t c = 0; c < HT; ++c) {
                if (SPLIT > 1 && (c < col0 || c >= col0 + NJ)) {
                    continue;  // another core of the head writes this gated tile
                }
                const uint32_t page = head * HT + c;
                const uint32_t src = l1 + c * BF16_TILE;
#ifdef GDN_OUT_HUB
                {  // row 0 to the hub's slot first: the hub's step starts from it
                    const uint64_t to = get_noc_addr(hub_x, hub_y, hub_slot + 64 * page);
                    noc_async_write(src, to, HALF_ROW_BYTES);
                    noc_async_write(src + FACE_BYTES, to + HALF_ROW_BYTES, HALF_ROW_BYTES);
                }
#endif
                if constexpr (ROWS == 1) {
                    noc_async_write_page(page, out, src);
                } else {
                    const uint32_t row = ((lane >> 4) * 2) * FACE_BYTES + (lane & 15) * HALF_ROW_BYTES;
                    noc_async_write(src + row, out.get_noc_addr(page, row), HALF_ROW_BYTES);
                    noc_async_write(
                        src + row + FACE_BYTES, out.get_noc_addr(page, row + FACE_BYTES), HALF_ROW_BYTES);
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(CB_OUTG, HT);
        if constexpr (SPLIT > 1) {
            noc_async_atomic_barrier();  // the gather counts have landed
        }

#ifdef DEBUG_TAPS
        cb_wait_front(CB_DBG, DBG_TILES);
        {
            const uint32_t l1 = get_read_ptr(CB_DBG);
            for (uint32_t t = 0; t < DBG_TILES; ++t) {
                noc_async_write_page((lane * HEADS + head) * DBG_TILES + t, dbg, l1 + t * FP32_TILE);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(CB_DBG, DBG_TILES);
#endif
    }
}
