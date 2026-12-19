// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Several rows a step, a streamer's NCRISC: fl_reader.cpp's two DRAM streams, with the experts taken from the rows'
// union (mr_union.h), each read once: W01's 20 tiles of every expert, then W2's 10 of every expert.
//   F  the fixed strip, one step's share a ring, reading ahead into the next step.
//   W  W01 units in a ring of WSLOTS units.
//   V  W2 units; the compute goes over them twice when the rows need more output columns than dest holds, so the ring
//      holds the largest union and the read pointer returns to its start every step (the unused rest is pushed empty).
//
// CT args: 0 F_CB, 1 W_CB, 2 V_CB, 3 F chunk tiles, 4 F depth, 5 W depth, 6 F depth while W streams, 7 WSLOTS, 8 MAXU,
//          9 phases a step, 10 the ids' phase
// RT args: 0 n_steps, 1 bank, 2 F tiles a step, 3 the union's address, 4 hub 0's GO address, 5 F address, 6 W address
#include "pd_common.h"
#include "mr_union.h"

constexpr uint32_t F_CB = get_compile_time_arg_val(0), W_CB = get_compile_time_arg_val(1), V_CB = get_compile_time_arg_val(2);
constexpr uint32_t FCH = get_compile_time_arg_val(3), F_DEPTH = get_compile_time_arg_val(4);
constexpr uint32_t W_DEPTH = get_compile_time_arg_val(5), F_DEPTH_W = get_compile_time_arg_val(6);
constexpr uint32_t WSLOTS = get_compile_time_arg_val(7), MAXU = get_compile_time_arg_val(8);
constexpr uint32_t PH = get_compile_time_arg_val(9), IDS_PHASE = get_compile_time_arg_val(10);
constexpr uint32_t F_TRID = 1, W_TRID = 8;
constexpr uint32_t W01_TILES = 20, W2_TILES = 10, SHARE = W01_TILES + W2_TILES;
static_assert(F_DEPTH <= 7 && W_DEPTH <= 7, "transaction ids 1-7 and 8-14");

void kernel_main() {
    const uint32_t n_steps = get_arg_val<uint32_t>(0);
    const uint32_t bank = get_arg_val<uint32_t>(1);
    const uint32_t f_tiles = get_arg_val<uint32_t>(2);
    const uint32_t ids_addr = get_arg_val<uint32_t>(3), go = get_arg_val<uint32_t>(4);
    const uint64_t f_src = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(5));
    const uint64_t w_src = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(6));
    const uint32_t f_l1 = get_write_ptr(F_CB), w_l1 = get_write_ptr(W_CB), v_l1 = get_write_ptr(V_CB);
    const uint32_t w_tile = get_tile_size(W_CB);
    const uint32_t f_chunk = FCH * get_tile_size(F_CB);
    const uint32_t nf = f_tiles / FCH, f_end = nf * n_steps;

    uint32_t f_iss = 0, f_land = 0, f_slot = 0;
    uint32_t w_step = 0, u = 0, w_iss = 0, w_land = 0, w_slot = 0;
    uint32_t w_open = 0, v_open = 0;  // tiles issued and not yet pushed
    uint32_t words[MR_MAX_ROWS * MR_PICKS];
    while (f_land < f_end || w_step < n_steps || w_land < 2 * u) {
        if (w_land == 2 * u && w_step < n_steps && static_cast<int32_t>(pd_load(go) - (PH * w_step + IDS_PHASE)) >= 0) {
            u = pd_load(ids_addr);
            for (uint32_t i = 0; i < u; ++i) {
                words[i] = pd_load(ids_addr + 4 + 4 * i);
            }
            w_iss = w_land = 0;
            ++w_step;
        }
        const bool w_busy = w_land < 2 * u;
        bool issued = false;
        if (w_iss < 2 * u && w_iss - w_land < W_DEPTH) {
            const bool first = w_iss < u;
            const uint32_t i = first ? w_iss : w_iss - u;
            if (first ? cb_pages_reservable_at_back(W_CB, w_open + W01_TILES) : cb_pages_reservable_at_back(V_CB, v_open + W2_TILES)) {
                const uint64_t src = w_src + (mr_id(words[i]) * SHARE + (first ? 0 : W01_TILES)) * w_tile;
                noc_async_read_set_trid(W_TRID + w_iss % W_DEPTH);
                if (first) {
                    noc_async_read(src, w_l1 + w_slot * W01_TILES * w_tile, W01_TILES * w_tile);
                    w_slot = w_slot + 1 == WSLOTS ? 0 : w_slot + 1;
                    w_open += W01_TILES;
                } else {
                    noc_async_read(src, v_l1 + i * W2_TILES * w_tile, W2_TILES * w_tile);
                    v_open += W2_TILES;
                }
                ++w_iss;
                issued = true;
            }
        }
        if (!issued && f_iss < f_end && f_iss - f_land < (w_busy ? F_DEPTH_W : F_DEPTH) &&
            cb_pages_reservable_at_back(F_CB, FCH * (f_iss - f_land + 1))) {
            noc_async_read_set_trid(F_TRID + f_iss % F_DEPTH);
            noc_async_read(f_src + f_slot * f_chunk, f_l1 + f_slot * f_chunk, f_chunk);
            f_slot = f_slot + 1 == nf ? 0 : f_slot + 1;
            ++f_iss;
        }
        if (w_land < w_iss && ncrisc_noc_read_with_transaction_id_flushed(noc_index, W_TRID + w_land % W_DEPTH)) {
            if (w_land < u) {
                cb_push_back(W_CB, W01_TILES);
                w_open -= W01_TILES;
            } else {
                cb_push_back(V_CB, W2_TILES);
                v_open -= W2_TILES;
            }
            ++w_land;
            if (w_land == 2 * u && u < MAXU) {
                cb_push_back(V_CB, (MAXU - u) * W2_TILES);
            }
        }
        if (f_land < f_iss && ncrisc_noc_read_with_transaction_id_flushed(noc_index, F_TRID + f_land % F_DEPTH)) {
            cb_push_back(F_CB, FCH);
            ++f_land;
        }
    }
    noc_async_read_set_trid(0);
}
