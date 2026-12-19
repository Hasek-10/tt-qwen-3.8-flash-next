// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Functional layer, a streamer's NCRISC (NOC_0): two independent DRAM streams out of this core's bank, polled together.
//   F  the fixed weights (bf16): this core's share of one step is one contiguous strip, re-read every step into a ring
//      of exactly one step's share, so the stream runs ahead into the next step as the compute frees chunks.  No GO
//      is needed: the bytes do not depend on the data.
//   W  the ten selected quarter-experts (bfp4): when GO says the ids are in, W01's 20 tiles of each, then W2's 10 tiles
//      of each.  The ring holds exactly one step's 300 tiles, so every read keeps a fixed slot.  W issues first.
//
// CT args: 0 F_CB, 1 W_CB, 2 GO offset from the ids, 3 F chunk tiles, 4 F depth, 5 W depth, 6 F depth while W streams,
//          7 phases a step, 8 the ids' phase
// RT args: 0 n_steps, 1 bank, 2 layers, 3 F tiles a step, 4 ids address, 5.. per layer (F address, W address: this core's
//          expert 0).  Step s runs layer s % layers, so the read-ahead crosses from one layer's weights to the next's.
#include "pd_common.h"

constexpr uint32_t F_CB = get_compile_time_arg_val(0);
constexpr uint32_t W_CB = get_compile_time_arg_val(1);
constexpr uint32_t GO_FROM_IDS = get_compile_time_arg_val(2);
constexpr uint32_t FCH = get_compile_time_arg_val(3);
constexpr uint32_t F_DEPTH = get_compile_time_arg_val(4);
constexpr uint32_t W_DEPTH = get_compile_time_arg_val(5);
constexpr uint32_t F_DEPTH_W = get_compile_time_arg_val(6);
constexpr uint32_t PH = get_compile_time_arg_val(7), IDS_PHASE = get_compile_time_arg_val(8);
// F_RING (a define, tiles): the F ring is that long whatever the step's share, and a strip longer than the ring wraps round
// it (the compute kernel then takes its tiles a chunk at a time).  Without it the ring is the step's share, as first built.
constexpr uint32_t F_TRID = 1, W_TRID = 8;
constexpr uint32_t N_SEL = 10, W01_TILES = 20, W2_TILES = 10, SHARE = W01_TILES + W2_TILES;
static_assert(F_DEPTH <= 7 && W_DEPTH <= 7, "transaction ids 1-7 and 8-14");

void kernel_main() {
    const uint32_t n_steps = get_arg_val<uint32_t>(0);
    const uint32_t bank = get_arg_val<uint32_t>(1);
    const uint32_t f_tiles = get_arg_val<uint32_t>(3);
    const uint32_t layers = get_arg_val<uint32_t>(2);
    auto f_of = [&](uint32_t l) { return get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(5 + 2 * l)); };
    auto w_of = [&](uint32_t l) { return get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(6 + 2 * l)); };
    uint32_t f_layer = 0, w_layer = 0;
    uint64_t f_src = f_of(0), w_src = w_of(0);
    const uint32_t ids_addr = get_arg_val<uint32_t>(4);
    const uint32_t go = ids_addr + GO_FROM_IDS;
    const uint32_t f_tile = get_tile_size(F_CB), w_tile = get_tile_size(W_CB);
    const uint32_t f_l1 = get_write_ptr(F_CB), w_l1 = get_write_ptr(W_CB);
    const uint32_t f_chunk = FCH * f_tile;
    const uint32_t nf = f_tiles / FCH;  // chunks a step = ring slots
    const uint32_t f_end = nf * n_steps;

    uint32_t f_iss = 0, f_land = 0, f_slot = 0;
    uint32_t w_step = 0, w_iss = 2 * N_SEL, w_land = 2 * N_SEL;
    uint32_t w_open = 0;  // tiles issued and not yet pushed
    uint32_t ids[N_SEL];
    while (f_land < f_end || w_step < n_steps || w_land < 2 * N_SEL) {
        if (w_land == 2 * N_SEL && w_step < n_steps && static_cast<int32_t>(pd_load(go) - (PH * w_step + IDS_PHASE)) >= 0) {
            for (uint32_t i = 0; i < N_SEL; ++i) {
                ids[i] = pd_load(ids_addr + 4 * i);
            }
            w_iss = w_land = 0;
            w_src = w_of(w_layer);
            w_layer = w_layer + 1 == layers ? 0 : w_layer + 1;
            ++w_step;
        }
        const bool w_busy = w_land < 2 * N_SEL;
        bool issued = false;
        if (w_iss < 2 * N_SEL && w_iss - w_land < W_DEPTH) {
            const bool first = w_iss < N_SEL;
            const uint32_t i = first ? w_iss : w_iss - N_SEL;
            const uint32_t n = first ? W01_TILES : W2_TILES;
            if (cb_pages_reservable_at_back(W_CB, w_open + n)) {
                const uint32_t slot = first ? i * W01_TILES : N_SEL * W01_TILES + i * W2_TILES;
                noc_async_read_set_trid(W_TRID + w_iss % W_DEPTH);
                noc_async_read(w_src + (ids[i] * SHARE + (first ? 0 : W01_TILES)) * w_tile, w_l1 + slot * w_tile, n * w_tile);
                w_open += n;
                ++w_iss;
                issued = true;
            }
        }
        if (!issued && f_iss < f_end && f_iss - f_land < (w_busy ? F_DEPTH_W : F_DEPTH) &&
            cb_pages_reservable_at_back(F_CB, FCH * (f_iss - f_land + 1))) {
            noc_async_read_set_trid(F_TRID + f_iss % F_DEPTH);
#ifdef F_RING
            noc_async_read(f_src + f_slot * f_chunk, f_l1 + (f_iss % (F_RING / FCH)) * f_chunk, f_chunk);
#else
            noc_async_read(f_src + f_slot * f_chunk, f_l1 + f_slot * f_chunk, f_chunk);
#endif
            if (++f_slot == nf) {
                f_slot = 0;
                f_layer = f_layer + 1 == layers ? 0 : f_layer + 1;
                f_src = f_of(f_layer);
            }
            ++f_iss;
        }
        if (w_land < w_iss && ncrisc_noc_read_with_transaction_id_flushed(noc_index, W_TRID + w_land % W_DEPTH)) {
            const uint32_t n = w_land < N_SEL ? W01_TILES : W2_TILES;
            cb_push_back(W_CB, n);
            w_open -= n;
            ++w_land;
        }
        if (f_land < f_iss && ncrisc_noc_read_with_transaction_id_flushed(noc_index, F_TRID + f_land % F_DEPTH)) {
            cb_push_back(F_CB, FCH);
            ++f_land;
        }
    }
    invalidate_l1_cache();
    noc_async_read_set_trid(0);
}
