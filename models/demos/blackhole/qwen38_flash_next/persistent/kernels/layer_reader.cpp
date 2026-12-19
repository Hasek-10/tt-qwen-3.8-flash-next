// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Layer skeleton, NCRISC: one MoE + GR layer's weight bytes in the dependency order of the design, three phases a
// step (CTRL multicasts GO = 3s + p + 1 when phase p's inputs exist on the chip):
//   A  the fixed weights that need only the step's input (GR down|inject)             -> F ring (bf16)
//   B  the fixed weights that need the X12 result (GR up, router rows, shared expert)  -> F ring
//   C  the routed experts' strips, addressable only once routing is known (after X3)  -> W ring (bfp4)
// F is a 3-slot ring of FCH bf16 tiles, W a 4-slot ring of WCH bfp4 tiles (pd_ring.h), two chunks in flight each.  Read-ahead (PREFETCH): the
// fixed weights do not depend on the data, so as soon as a fixed segment's last chunk is issued, the next fixed
// segment's first two chunks are issued too (B's during X12; the next step's A's during the expert tail and X4):
// tt-lab's NextStrips / mvmul_bf16_read_ahead, src/brisc.cpp:695-782.  The compute is gated per phase by a token
// pushed into GATE_CB when GO says the phase's activation exists; the experts' reads wait for GO.
//
// CT args: 0 F_CB, 1 W_CB, 2 ACT_CB, 3 GATE_CB, 4 FCH, 5 WCH, 6 K_MAX, 7 GO_SEM, 8 PREFETCH, 9.. TensorAccessorArgs(act)
// RT args: 0 n_steps, 1 bank, 2 f_addr, 3 A offset (bytes), 4 A chunks, 5 B offset, 6 B chunks, 7 w_addr, 8 act_addr,
//          9 C chunks, 10 C strips, 11.. (offset bytes from w_addr, chunks) per strip: the selected experts' shares
#include "pd_ring.h"

constexpr uint32_t F_CB = get_compile_time_arg_val(0);
constexpr uint32_t W_CB = get_compile_time_arg_val(1);
constexpr uint32_t ACT_CB = get_compile_time_arg_val(2);
constexpr uint32_t GATE_CB = get_compile_time_arg_val(3);
constexpr uint32_t FCH = get_compile_time_arg_val(4);
constexpr uint32_t WCH = get_compile_time_arg_val(5);
constexpr uint32_t K_MAX = get_compile_time_arg_val(6);
constexpr uint32_t GO_SEM = get_compile_time_arg_val(7);
constexpr bool PREFETCH = get_compile_time_arg_val(8) != 0;

FORCE_INLINE void gate() {
    cb_reserve_back(GATE_CB, 1);
    cb_push_back(GATE_CB, 1);
}

void kernel_main() {
    const uint32_t n_steps = get_arg_val<uint32_t>(0);
    const uint32_t bank = get_arg_val<uint32_t>(1);
    const uint32_t f_addr = get_arg_val<uint32_t>(2);
    const uint32_t a_off = get_arg_val<uint32_t>(3);
    const uint32_t n_a = get_arg_val<uint32_t>(4);
    const uint32_t b_off = get_arg_val<uint32_t>(5);
    const uint32_t n_b = get_arg_val<uint32_t>(6);
    const uint32_t w_addr = get_arg_val<uint32_t>(7);
    const uint32_t act_addr = get_arg_val<uint32_t>(8);
    const uint32_t n_c = get_arg_val<uint32_t>(9);
    const uint32_t n_c_strips = get_arg_val<uint32_t>(10);
    const uint32_t go = get_semaphore(GO_SEM);

    {
        constexpr auto act_args = TensorAccessorArgs<9>();
        load_act_once(ACT_CB, K_MAX, act_addr, act_args);
    }
    Ring<3, 2> f{F_CB, get_write_ptr(F_CB), FCH * get_tile_size(F_CB), FCH, 1, 0, 0};
    Ring<4, 2> w{W_CB, get_write_ptr(W_CB), WCH * get_tile_size(W_CB), WCH, 4, 0, 0};
    const uint64_t src_a = get_noc_addr_from_bank_id<true>(bank, f_addr + a_off);
    const uint64_t src_b = get_noc_addr_from_bank_id<true>(bank, f_addr + b_off);
    const uint64_t w_base = get_noc_addr_from_bank_id<true>(bank, w_addr);
    uint32_t pre_a = 0;
    for (uint32_t s = 0; s < n_steps; ++s) {
        pd_wait_ge(go, 3 * s + 1);
        gate();
        f.strip(src_a, n_a, pre_a);
        const uint32_t pre_b = PREFETCH ? f.prefetch(src_b, n_b) : 0;
        pd_wait_ge(go, 3 * s + 2);
        gate();
        f.strip(src_b, n_b, pre_b);
        pd_wait_ge(go, 3 * s + 3);
        gate();
        w.strips(w_base, 11, n_c_strips, n_c);
        pre_a = (PREFETCH && s + 1 < n_steps) ? f.prefetch(src_a, n_a) : 0;
    }
    noc_async_read_set_trid(0);
}
