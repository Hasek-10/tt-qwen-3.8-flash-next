// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Per (lane, head) item: the projection's q/k/v/z/a/b tiles, the three older conv ring slots' q/k/v tiles, the four
// taps' q/k/v tiles (tile-major: CB_S holds tile t's three slots at 3t.., CB_T its four taps at 4t.., pushed per
// tile), the head's dt_bias / neg_exp_A tiles, the lane's state tiles, and the lane's row mask; writes the
// projection's q/k/v tiles into the newest ring slot.  Tile ids: q 4(h/3)+c, k 16+4(h/3)+c, v 32+4h+c,
// z 80+4h+c, a 128, b 129 (one tile row of the [1,1,rows,4160] projection); state ((lane*12+h)*16 + t).
//
// The lanes form (rows > 1): the B lanes of one value head read IDENTICAL projection, ring-slot, tap, constant and
// norm tiles (the B rows sit in one tile; only the a/b element, the row mask and the state are the lane's own), so
// the cores of one head form one NoC rectangle whose first core (the sender) reads those tiles once and multicasts
// them into the other cores' CBs (the same L1 addresses on every core) group by group as they land, raising the
// receivers' semaphore to t + 1 after conv group t and to 13 after the small tiles; a receiver reads only its own
// state, signals the sender's semaphore 0 once its CBs are reserved, and pushes each group as its count arrives, so
// its conv starts tile by tile like the sender's.  A core with no receivers (rows == 1, or the fallback with several
// items per core) reads everything itself as before.  A tap tile is read as its row 0 only (two 64 B reads: face 0
// rows 0-1 and face 1 rows 0-1); the compute's row broadcast reads nothing else of it.  The newest ring slot is
// written by the items whose write flag the host sets (one per tile).
//
// Compile-time args: 0 rows; then TensorAccessorArgs of projected, slot0, slot1, slot2, tap0..tap3, dtna, norm,
// state, newest.  Runtime args: 0 projected, 1-3 slots, 4-7 taps, 8 dtna, 9 norm, 10 state, 11 newest addresses,
// 12 items, 13 receivers (0: no multicast), 14-17 x0 y0 x1 y1 (the head group's NoC rectangle, top-left first),
// 18-19 the sender's NoC x y, 20 role (0 sender / alone, 1 receiver), then (lane, head, write_newest [, part with GDN_SPLIT]) per item.
// The head split (GDN_SPLIT = X > 1, one row): the X cores of a value head are its group (the sender reads the shared tiles
// and multicasts them, as for lanes), and core `part` reads only the state tiles of its value columns part * NJ ..
// A receiver or a sender with receivers carries exactly one item.
// The packed conv (GDN_PACKED, one row): the item's conv inputs as eight tiles instead of 96: CB_P one (the projection), CB_S three
// (the slots), CB_T four (the taps), row 2t of each holding row 0 of that input's tile t (64 B reads of rows 0-1 from its faces 0
// and 1; rows 24-31 are never written and never used).  The newest ring slot gets the projection tiles' rows 0-1 (the only rows
// this path reads back).  With receivers the eight tiles go out in one count.  The newest slot's writes are issued after the eight
// tiles are pushed (and multicast), so they are off the conv's path.
// The gates first (GDN_GATES_FIRST): every core reads the item's a/b tiles and the head's dt_bias / neg_exp_A tiles itself, first,
// under their own NoC transaction id (TRID_GATES), and pushes them as soon as they land, so the compute's gates run while the conv's
// inputs are still on their way.  The sender's multicast then leaves them out (a receiver's copy is its own read, edited before the
// push: a multicast after it would undo the edit).  The same tiles from the same DRAM pages: bitwise.
// The pre-packed taps (GDN_PACKED_TAPS, with GDN_PACKED): the taps are constants, so the host packs them once (gdn_step.packed_taps):
// t0 is then a [1, 1, 32, 48 x 32] tensor whose page 4 * head + tap is that tap's packed tile for the head (row 2t: tile t's row 0,
// every other row zero), and CB_T is four page reads instead of 96 row reads; t1 to t3 are not read.  Bitwise: row 2t of each
// tile holds the same values, and the rows the conv's output never uses differ (zero instead of the tap tile's padding row 1).

#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"
#include "../../kernels/zones.h"

namespace {
constexpr uint32_t CB_P = 0, CB_S = 1, CB_T = 2, CB_Z = 3, CB_AB = 4, CB_DTNA = 5, CB_W = 6, CB_STATE = 7;
constexpr uint32_t CB_MASK = 8, CB_SCALER = 9;
constexpr uint32_t HEADS = 12, HT = 4, QKV_TILES = 12;
#ifndef GDN_SPLIT
#define GDN_SPLIT 1
#endif
constexpr uint32_t SPLIT = GDN_SPLIT, NJ = 4 / SPLIT, STATE_TILES = HT * NJ;
constexpr uint32_t K_TILE0 = 16, V_TILE0 = 32, Z_TILE0 = 80, A_TILE = 128, B_TILE = 129;
constexpr uint32_t BF16_TILE = 2048, FP32_TILE = 4096, FACE_ELEMS = 256, FACE_BYTES = 512, TAP_ROW_BYTES = 64;
constexpr uint32_t SEM_READY = 0, SEM_VALID = 1, SMALL_COUNT = QKV_TILES + 1;
// GDN_FAST_READS (with the packed conv): the three older slots and (unless pre-packed) the four taps are DRAM-interleaved bf16
// tiles, so a page id lands in the same bank at the same offset in each, past its tensor's base address (the host checks the
// layouts).  Per input tile the sender reads the projection's two rows through its accessor (the decode step's projection is in
// L1, so not at those offsets), makes one accessor call for the slots' bank, sets that bank's NoC endpoint and the 64-byte length
// once (noc_async_read_one_packet_set_state), then issues its six or fourteen reads writing only the two addresses.  The same
// bytes to the same L1, under the same transaction id.
#if defined(GDN_FAST_READS) && !defined(GDN_PACKED)
#error "GDN_FAST_READS needs GDN_PACKED"
#endif
// GDN_GATES_EARLY (with the gates first and the fast reads): the head's first dependent step is the gates, and on a sender their
// four tiles were pushed only after the whole issue loop (about 3 us).  The sender now pushes them from inside the loop as soon
// as they are in, pushes its own conv inputs before it multicasts them (the multicast reads the pushed pages, which nothing
// rewrites before the item's write barrier), and both roles fill the reduce scalers in pieces inside the wait for the conv's
// inputs instead of after it.  The same bytes to the same buffers; only the order of independent pushes changes.
// GDN_STATE_LATE (with the packed conv): a receiver issues its state reads after the conv's inputs are in instead of at its
// start, so 32 KB a receiver no longer sits in the DRAM banks' queues ahead of the senders' 64-byte conv reads.
#if defined(GDN_GATES_EARLY) && !(defined(GDN_FAST_READS) && defined(GDN_GATES_FIRST))
#error "GDN_GATES_EARLY needs GDN_GATES_FIRST and GDN_FAST_READS"
#endif
#if defined(GDN_STATE_LATE) && !defined(GDN_PACKED)
#error "GDN_STATE_LATE needs GDN_PACKED"
#endif
constexpr uint32_t TRID_SMALL = QKV_TILES + 1;  // NoC read transaction ids 1..QKV_TILES are the conv groups'
constexpr uint32_t TRID_GATES = QKV_TILES + 2;  // GDN_GATES_FIRST: the a/b and dt_bias / neg_exp_A tiles
static_assert(TRID_SMALL <= 15, "NoC transaction ids are 0..15");
#ifdef GDN_PACKED
constexpr uint32_t P_TILES = 1, PACKED_ROWS_BYTES = 64;
// row 2t of a packed tile: face 0 (t < 8) or face 2, row 2t mod 16 (32 B a bf16 face row); the next face holds its other half
constexpr uint32_t packed_offset(uint32_t t) { return (t >= 8 ? 2 * FACE_BYTES : 0) + ((2 * t) & 15) * 32; }
#else
constexpr uint32_t P_TILES = QKV_TILES;
#endif
#if defined(GDN_PACKED_TAPS) && !defined(GDN_PACKED)
#error "GDN_PACKED_TAPS needs GDN_PACKED"
#endif

constexpr uint32_t face_element(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * FACE_ELEMS + (row & 15) * 16 + (col & 15);
}

template <typename Acc>
void read_tiles_at(uint32_t l1, const Acc& acc, const uint32_t* ids, uint32_t count, uint32_t tile_bytes) {
    for (uint32_t t = 0; t < count; ++t) {
        noc_async_read_page(ids[t], acc, l1 + t * tile_bytes);
    }
}

// the tap tile's row 0 (face 0 rows 0-1 and face 1 rows 0-1, 64 B each, DRAM-aligned): all the row broadcast reads
template <typename Acc>
void read_tap_row0(const Acc& acc, uint32_t id, uint32_t l1) {
    noc_async_read(acc.get_noc_addr(id, 0), l1, TAP_ROW_BYTES);
    noc_async_read(acc.get_noc_addr(id, FACE_BYTES), l1 + FACE_BYTES, TAP_ROW_BYTES);
}

#ifdef GDN_PACKED
// rows 0-1 of tile id (face 0 and face 1, 64 B each, DRAM-aligned) into packed rows 2t and 2t + 1
template <typename Acc>
void read_packed(const Acc& acc, uint32_t id, uint32_t l1_tile, uint32_t t) {
    const uint32_t dst = l1_tile + packed_offset(t);
    noc_async_read(acc.get_noc_addr(id, 0), dst, PACKED_ROWS_BYTES);
    noc_async_read(acc.get_noc_addr(id, FACE_BYTES), dst + FACE_BYTES, PACKED_ROWS_BYTES);
}
#endif

// eight stores an iteration (every count here is a multiple of eight): the loop's own instructions were most of its time
void fill_words(uint32_t l1, uint32_t words, uint32_t value) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
    for (uint32_t k = 0; k < words; k += 8) {
        p[k] = value;
        p[k + 1] = value;
        p[k + 2] = value;
        p[k + 3] = value;
        p[k + 4] = value;
        p[k + 5] = value;
        p[k + 6] = value;
        p[k + 7] = value;
    }
}
}  // namespace

void kernel_main() {
    uint32_t arg = 0;
    const uint32_t p_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t s0_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t s1_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t s2_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t t0_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t t1_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t t2_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t t3_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t dtna_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t w_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t state_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t newest_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t items = get_arg_val<uint32_t>(arg++);
    const uint32_t receivers = get_arg_val<uint32_t>(arg++);
    const uint32_t x0 = get_arg_val<uint32_t>(arg++);
    const uint32_t y0 = get_arg_val<uint32_t>(arg++);
    const uint32_t x1 = get_arg_val<uint32_t>(arg++);
    const uint32_t y1 = get_arg_val<uint32_t>(arg++);
    const uint32_t sx = get_arg_val<uint32_t>(arg++);
    const uint32_t sy = get_arg_val<uint32_t>(arg++);
    const uint32_t role = get_arg_val<uint32_t>(arg++);

    constexpr auto p_args = TensorAccessorArgs<1>();
    constexpr auto s0_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto s1_args = TensorAccessorArgs<s0_args.next_compile_time_args_offset()>();
    constexpr auto s2_args = TensorAccessorArgs<s1_args.next_compile_time_args_offset()>();
    constexpr auto t0_args = TensorAccessorArgs<s2_args.next_compile_time_args_offset()>();
    constexpr auto t1_args = TensorAccessorArgs<t0_args.next_compile_time_args_offset()>();
    constexpr auto t2_args = TensorAccessorArgs<t1_args.next_compile_time_args_offset()>();
    constexpr auto t3_args = TensorAccessorArgs<t2_args.next_compile_time_args_offset()>();
    constexpr auto dtna_args = TensorAccessorArgs<t3_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<dtna_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto newest_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();

    const auto p = TensorAccessor(p_args, p_addr);
    const auto s0 = TensorAccessor(s0_args, s0_addr);
    const auto s1 = TensorAccessor(s1_args, s1_addr);
    const auto s2 = TensorAccessor(s2_args, s2_addr);
    const auto t0 = TensorAccessor(t0_args, t0_addr);
    const auto t1 = TensorAccessor(t1_args, t1_addr);
    const auto t2 = TensorAccessor(t2_args, t2_addr);
    const auto t3 = TensorAccessor(t3_args, t3_addr);
    const auto dtna = TensorAccessor(dtna_args, dtna_addr);
    const auto w = TensorAccessor(w_args, w_addr);
    const auto state = TensorAccessor(state_args, state_addr);
    const auto newest = TensorAccessor(newest_args, newest_addr);

    const bool receiver = role != 0;
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_READY));
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_VALID));
    const uint32_t valid_addr = get_semaphore(SEM_VALID);
    auto mcast = [&](uint32_t l1, uint32_t bytes) {
        noc_async_write_multicast(l1, get_noc_multicast_addr(x0, y0, x1, y1, l1), bytes, receivers);
    };
    auto mcast_count = [&](uint32_t count) {
        // the data and the count share the NoC, VC and command buffer, so the count lands after the data; the
        // previous count's multicast has read this core's word before the word changes (writes flushed)
        noc_async_writes_flushed();
        *valid = count;
        noc_semaphore_set_multicast(valid_addr, get_noc_multicast_addr(x0, y0, x1, y1, valid_addr), receivers);
    };

    // The norm weights (CB_W, read with the first item's small tiles) and the reduce scalers (CB_SCALER, filled once the first
    // item's conv inputs are pushed: the compute needs them only from the l2 norms on) stay off the conv's path.
    cb_reserve_back(CB_W, HT);
    const uint32_t w_l1 = get_write_ptr(CB_W);
    cb_reserve_back(CB_SCALER, 2);
    const uint32_t scaler_l1 = get_write_ptr(CB_SCALER);
#ifdef GDN_GATES_EARLY
    // the same two tiles in pieces of 64 words (a tile is 16 pieces), so a wait can be filled without outlasting it
    constexpr uint32_t SCALER_WORDS = 2 * FP32_TILE / 4, SCALER_PIECE = 64;
    uint32_t scaler_filled = 0;
    auto fill_scalers_piece = [&]() {
        fill_words(scaler_l1 + 4 * scaler_filled, SCALER_PIECE, scaler_filled < FP32_TILE / 4 ? 0x3F800000u : 0x3C000000u);
        scaler_filled += SCALER_PIECE;
    };
    auto fill_scalers_rest = [&]() {
        while (scaler_filled < SCALER_WORDS) {
            fill_scalers_piece();
        }
        cb_push_back(CB_SCALER, 2);
    };
#endif
    auto fill_scalers = [&]() {
        // reduce scalers (fp32, whole tiles): 1.0 for sums, 1/128 for means
        fill_words(scaler_l1, FP32_TILE / 4, 0x3F800000u);
        fill_words(scaler_l1 + FP32_TILE, FP32_TILE / 4, 0x3C000000u);
        cb_push_back(CB_SCALER, 2);
    };

    for (uint32_t item = 0; item < items; ++item) {
        FUSED_ZONE("fz_gs_r_item");
        const uint32_t lane = get_arg_val<uint32_t>(arg++);
        const uint32_t head = get_arg_val<uint32_t>(arg++);
        const uint32_t write_newest = get_arg_val<uint32_t>(arg++);
        const uint32_t part = SPLIT > 1 ? get_arg_val<uint32_t>(arg++) : 0;
        const uint32_t qk_head = head / 3;

        uint32_t ids[QKV_TILES];
        for (uint32_t c = 0; c < HT; ++c) {
            ids[c] = qk_head * HT + c;
            ids[HT + c] = K_TILE0 + qk_head * HT + c;
            ids[2 * HT + c] = V_TILE0 + head * HT + c;
        }
        uint32_t state_ids[STATE_TILES];
        for (uint32_t t = 0; t < STATE_TILES; ++t) {
            // key tile t / NJ, value column part * NJ + t % NJ of the head's 4 x 4 tiles (t itself without the split)
            state_ids[t] = (lane * HEADS + head) * HT * HT + (t / NJ) * HT + part * NJ + t % NJ;
        }

        noc_async_write_barrier();  // the previous item's newest-slot writes have left the CB_P slot
        cb_reserve_back(CB_P, P_TILES);
        cb_reserve_back(CB_S, 3 * P_TILES);
        cb_reserve_back(CB_T, 4 * P_TILES);
        cb_reserve_back(CB_Z, HT);
        cb_reserve_back(CB_AB, 2);
        cb_reserve_back(CB_DTNA, 2);
        cb_reserve_back(CB_STATE, STATE_TILES);
        const uint32_t p_l1 = get_write_ptr(CB_P);
        const uint32_t s_l1 = get_write_ptr(CB_S);
        const uint32_t t_l1 = get_write_ptr(CB_T);
        const uint32_t z_l1 = get_write_ptr(CB_Z);
        const uint32_t ab_l1 = get_write_ptr(CB_AB);
        const uint32_t dtna_l1 = get_write_ptr(CB_DTNA);
        const uint32_t state_l1 = get_write_ptr(CB_STATE);

        const uint32_t ab_ids[2] = {A_TILE, B_TILE};
        const uint32_t dtna_ids[2] = {head, HEADS + head};
        auto push_gates = [&]() {
            // element (lane, head) of the a and b tiles -> element (0, 0): the compute broadcasts [0, 0]
            volatile tt_l1_ptr uint16_t* a = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ab_l1);
            volatile tt_l1_ptr uint16_t* b = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ab_l1 + BF16_TILE);
            const uint32_t src = face_element(lane, head);
            a[0] = a[src];
            b[0] = b[src];
            cb_push_back(CB_AB, 2);
            cb_push_back(CB_DTNA, 2);
        };
#ifdef GDN_GATES_FIRST
        // the gates' tiles first, on every core (a receiver too): read, edited and pushed before the conv's inputs land
        noc_async_read_set_trid(TRID_GATES);
#if defined(GDN_GATE_ROWS) && defined(GDN_FAST_READS) && GDN_SPLIT > 1
        // Only lane zero is decoded here. A and B broadcast one of twelve
        // values from face 0. Decay spreads the first FP32 vector over DST.
        static_assert(HEADS <= 16);
        for (uint32_t t = 0; t < 2; ++t) {
            noc_async_read(p.get_noc_addr(ab_ids[t], 0), ab_l1 + t * BF16_TILE, 64);
            noc_async_read(dtna.get_noc_addr(dtna_ids[t], 0), dtna_l1 + t * FP32_TILE, 256);
        }
#else
        read_tiles_at(ab_l1, p, ab_ids, 2, BF16_TILE);
        read_tiles_at(dtna_l1, dtna, dtna_ids, 2, FP32_TILE);
#endif
        noc_async_read_set_trid(0);
#endif
        auto finish_item = [&]() {
#ifndef GDN_GATES_FIRST
            push_gates();
#endif
            cb_push_back(CB_Z, HT);
            cb_push_back(CB_STATE, STATE_TILES);
            cb_reserve_back(CB_MASK, 1);
            const uint32_t l1 = get_write_ptr(CB_MASK);
            fill_words(l1, BF16_TILE / 4, 0);
            volatile tt_l1_ptr uint16_t* elems = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1);
            const uint32_t left = face_element(lane, 0);
            for (uint32_t c = 0; c < 16; ++c) {
                elems[left + c] = 0x3F80;
                elems[left + FACE_ELEMS + c] = 0x3F80;
            }
            cb_push_back(CB_MASK, 1);
        };

        if (receiver) {
#ifndef GDN_STATE_LATE
            // the lane's own state now; the head's shared tiles arrive from the sender group by group
            read_tiles_at(state_l1, state, state_ids, STATE_TILES, FP32_TILE);
#endif
            noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(SEM_READY)), 1);
#ifdef GDN_GATES_FIRST
            noc_async_read_barrier_with_trid(TRID_GATES);
            push_gates();
#endif
#ifdef GDN_PACKED
#ifdef GDN_GATES_EARLY
            while (*valid < 1) {  // noc_semaphore_wait_min, with the scalers filled inside it
                if (item == 0 && scaler_filled < SCALER_WORDS) {
                    fill_scalers_piece();
                }
            }
#else
            noc_semaphore_wait_min(valid, 1);
#endif
            cb_push_back(CB_P, 1);
            cb_push_back(CB_S, 3);
            cb_push_back(CB_T, 4);
#ifdef GDN_STATE_LATE
            // the lane's own state, after the conv's inputs: the recurrence needs it two phases later
            read_tiles_at(state_l1, state, state_ids, STATE_TILES, FP32_TILE);
#endif
            if (item == 0) {
#ifdef GDN_GATES_EARLY
                fill_scalers_rest();
#else
                fill_scalers();
#endif
            }
#else
            for (uint32_t t = 0; t < QKV_TILES; ++t) {
                noc_semaphore_wait_min(valid, t + 1);
                cb_push_back(CB_P, 1);
                cb_push_back(CB_S, 3);
                cb_push_back(CB_T, 4);
                if (item == 0 && t == 0) {
                    fill_scalers();
                }
            }
#endif
            noc_semaphore_wait_min(valid, SMALL_COUNT);
            noc_semaphore_set(valid, 0);
            cb_push_back(CB_W, HT);
            noc_async_read_barrier();
            finish_item();
            continue;
        }

        // The conv inputs go out per output tile t (P[t], the three slots' tile t at CB_S 3t.., the four taps' tile t
        // at CB_T 4t..). Every read of the item is issued at once, each conv group under its own NoC transaction id
        // (1 + t) and the small tiles and the state under one more (TRID_SMALL), so the conv waits only for its own
        // group and the state no longer waits for the conv (the same tiles to the same L1: bitwise).
        auto issue_group = [&](uint32_t t) {
            noc_async_read_page(ids[t], p, p_l1 + t * BF16_TILE);
            noc_async_read_page(ids[t], s0, s_l1 + (3 * t + 0) * BF16_TILE);
            noc_async_read_page(ids[t], s1, s_l1 + (3 * t + 1) * BF16_TILE);
            noc_async_read_page(ids[t], s2, s_l1 + (3 * t + 2) * BF16_TILE);
            read_tap_row0(t0, ids[t], t_l1 + (4 * t + 0) * BF16_TILE);
            read_tap_row0(t1, ids[t], t_l1 + (4 * t + 1) * BF16_TILE);
            read_tap_row0(t2, ids[t], t_l1 + (4 * t + 2) * BF16_TILE);
            read_tap_row0(t3, ids[t], t_l1 + (4 * t + 3) * BF16_TILE);
        };
        uint32_t z_ids[HT];
        for (uint32_t c = 0; c < HT; ++c) {
            z_ids[c] = Z_TILE0 + head * HT + c;
        }
#ifdef GDN_PACKED
        noc_async_read_set_trid(1);
#ifdef GDN_PACKED_TAPS
        // the four taps' packed tiles for this head, first: the four largest reads of the group
        for (uint32_t k = 0; k < 4; ++k) {
            noc_async_read_page(4 * head + k, t0, t_l1 + k * BF16_TILE);
        }
#endif
#ifdef GDN_GATES_EARLY
        bool gates_pushed = false;
#endif
#ifdef GDN_FAST_READS
        for (uint32_t t = 0; t < QKV_TILES; ++t) {
#ifdef GDN_GATES_EARLY
            // the gates' four reads went out before this loop: pushed as soon as they are in (a status read, no NoC command)
            if (!gates_pushed && ncrisc_noc_read_with_transaction_id_flushed(noc_index, TRID_GATES)) {
                push_gates();
                gates_pushed = true;
            }
#endif
            read_packed(p, ids[t], p_l1, t);  // first: a plain read rewrites the command buffer the stateful reads keep
            const uint64_t at = s0.get_noc_addr(ids[t], 0);
            const uint32_t in_bank = static_cast<uint32_t>(at) - s0_addr;  // the page's place in its bank, the same in every DRAM input
            const uint32_t dst = packed_offset(t);
            noc_async_read_one_packet_set_state(at, PACKED_ROWS_BYTES);
            auto rows = [&](uint32_t base, uint32_t l1) {  // rows 0-1 of face 0 and of face 1 into packed rows 2t and 2t + 1
                noc_async_read_one_packet_with_state(base + in_bank, l1 + dst);
                noc_async_read_one_packet_with_state(base + in_bank + FACE_BYTES, l1 + dst + FACE_BYTES);
            };
            rows(s0_addr, s_l1);
            rows(s1_addr, s_l1 + BF16_TILE);
            rows(s2_addr, s_l1 + 2 * BF16_TILE);
#ifndef GDN_PACKED_TAPS
            rows(t0_addr, t_l1);
            rows(t1_addr, t_l1 + BF16_TILE);
            rows(t2_addr, t_l1 + 2 * BF16_TILE);
            rows(t3_addr, t_l1 + 3 * BF16_TILE);
#endif
        }
#else
        for (uint32_t t = 0; t < QKV_TILES; ++t) {
            read_packed(p, ids[t], p_l1, t);
            read_packed(s0, ids[t], s_l1, t);
            read_packed(s1, ids[t], s_l1 + BF16_TILE, t);
            read_packed(s2, ids[t], s_l1 + 2 * BF16_TILE, t);
#ifndef GDN_PACKED_TAPS
            read_packed(t0, ids[t], t_l1, t);
            read_packed(t1, ids[t], t_l1 + BF16_TILE, t);
            read_packed(t2, ids[t], t_l1 + 2 * BF16_TILE, t);
            read_packed(t3, ids[t], t_l1 + 3 * BF16_TILE, t);
#endif
        }
#endif
#else
        for (uint32_t t = 0; t < QKV_TILES; ++t) {
            noc_async_read_set_trid(1 + t);
            issue_group(t);
        }
#endif
        noc_async_read_set_trid(TRID_SMALL);
        read_tiles_at(z_l1, p, z_ids, HT, BF16_TILE);
#ifndef GDN_GATES_FIRST
        read_tiles_at(ab_l1, p, ab_ids, 2, BF16_TILE);
        read_tiles_at(dtna_l1, dtna, dtna_ids, 2, FP32_TILE);
#endif
        read_tiles_at(state_l1, state, state_ids, STATE_TILES, FP32_TILE);
        if (item == 0) {
            const uint32_t w_ids[HT] = {0, 1, 2, 3};
            read_tiles_at(w_l1, w, w_ids, HT, BF16_TILE);
        }
        noc_async_read_set_trid(0);
#ifdef GDN_GATES_EARLY
        if (!gates_pushed) {
            noc_async_read_barrier_with_trid(TRID_GATES);
            push_gates();
        }
        while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1)) {  // the eight packed tiles' barrier, the scalers inside it
            if (item == 0 && scaler_filled < SCALER_WORDS) {
                fill_scalers_piece();
            }
        }
        // this core's conv first, then the receivers' copies of the same pages
        cb_push_back(CB_P, 1);
        cb_push_back(CB_S, 3);
        cb_push_back(CB_T, 4);
        if (receivers) {
            noc_semaphore_wait(ready, receivers);
            noc_semaphore_set(ready, 0);
            mcast(p_l1, BF16_TILE);
            mcast(s_l1, 3 * BF16_TILE);
            mcast(t_l1, 4 * BF16_TILE);
            mcast_count(1);
        }
#else
#ifdef GDN_GATES_FIRST
        noc_async_read_barrier_with_trid(TRID_GATES);  // issued first: they land first
        push_gates();
#endif
#ifdef GDN_PACKED
        noc_async_read_barrier_with_trid(1);  // the eight packed tiles landed
        if (receivers) {
            noc_semaphore_wait(ready, receivers);
            noc_semaphore_set(ready, 0);
            mcast(p_l1, BF16_TILE);
            mcast(s_l1, 3 * BF16_TILE);
            mcast(t_l1, 4 * BF16_TILE);
            mcast_count(1);
        }
        cb_push_back(CB_P, 1);
        cb_push_back(CB_S, 3);
        cb_push_back(CB_T, 4);
#endif
#endif
#ifdef GDN_PACKED
        // the newest slot from CB_P's rows, after the push: nothing writes CB_P's pages before the next item's write barrier
        if (write_newest) {
            for (uint32_t t = 0; t < QKV_TILES; ++t) {
                const uint32_t src = p_l1 + packed_offset(t);
                noc_async_write(src, newest.get_noc_addr(ids[t], 0), PACKED_ROWS_BYTES);
                noc_async_write(src + FACE_BYTES, newest.get_noc_addr(ids[t], FACE_BYTES), PACKED_ROWS_BYTES);
            }
        }
        if (item == 0) {
#ifdef GDN_GATES_EARLY
            fill_scalers_rest();
#else
            fill_scalers();
#endif
        }
#else
        for (uint32_t t = 0; t < QKV_TILES; ++t) {
            noc_async_read_barrier_with_trid(1 + t);  // group t landed: to the compute, P[t] to the newest slot
            if (write_newest) {
                noc_async_write_page(ids[t], newest, p_l1 + t * BF16_TILE);
            }
            if (receivers) {
                if (t == 0) {
                    noc_semaphore_wait(ready, receivers);
                    noc_semaphore_set(ready, 0);
                }
                mcast(p_l1 + t * BF16_TILE, BF16_TILE);
                mcast(s_l1 + 3 * t * BF16_TILE, 3 * BF16_TILE);
                mcast(t_l1 + 4 * t * BF16_TILE, 4 * BF16_TILE);
                mcast_count(t + 1);
            }
            cb_push_back(CB_P, 1);
            cb_push_back(CB_S, 3);
            cb_push_back(CB_T, 4);
            if (item == 0 && t == 0) {
                fill_scalers();
            }
        }
#endif

        noc_async_read_barrier_with_trid(TRID_SMALL);
        if (item == 0) {
            cb_push_back(CB_W, HT);  // read with the small tiles
        }
        if (receivers) {
            // the small tiles (the a/b tiles before this core edits its copy), then the final count
            mcast(w_l1, HT * BF16_TILE);
            mcast(z_l1, HT * BF16_TILE);
#ifndef GDN_GATES_FIRST
            mcast(ab_l1, 2 * BF16_TILE);
            mcast(dtna_l1, 2 * FP32_TILE);
#endif
            mcast_count(SMALL_COUNT);
            noc_async_write_barrier();
            *valid = 0;
        }
        finish_item();
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
