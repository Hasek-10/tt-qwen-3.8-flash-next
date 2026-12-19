// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA stage 1, the hub's part of the attention product: the cores' partial sums added up, the division by sum e, and
// the gate.  A core's slot is two fp32 slabs.  Slab A holds sum e V of heads 0..3 (head h is values 256 h .. 256 h +
// 255, one face); slab B holds heads 4 and 5 in its first two faces and, in its third, 64 copies of each head's sum e
// (head h at values 64 h), so each is two whole SFPU vectors.  The gate is two bf16 slabs laid out like A and B.
//
// The sums over the cores run on the FPU (its sources keep 11 bits of each partial).  Out: the gated values, bf16, two
// slabs: head-major, 1,536 values in the first 3,072 bytes.
//
// CT args: 0 VG, 1 VH (fp32 views), 2 VB (bf16 view), 3 TOK, 4 OUT_CB, 5 the partials' offset, 6 the gate's offset
// RT args: 0 region base, 1 cores (slots)
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t VG = get_compile_time_arg_val(0), VH = get_compile_time_arg_val(1), VB = get_compile_time_arg_val(2);
constexpr uint32_t TOK = get_compile_time_arg_val(3), OUT_CB = get_compile_time_arg_val(4);
constexpr uint32_t PART_OFF = get_compile_time_arg_val(5), GATE_OFF = get_compile_time_arg_val(6);
constexpr uint32_t SLOT = 8192;

#ifdef TRISC_MATH
#include "sfpu/ckernel_sfpu_sigmoid.h"
namespace qa {
using namespace sfpi;
constexpr uint32_t T = 32;  // dst_reg entries a tile; a face is 8 of them
// the eight vectors at AT (one head's sum e V) times 1 / the vector at Z (its sum e): two Newton steps on the SFPU's estimate
template <uint32_t AT, uint32_t Z>
inline void divide_head() {
    vFloat z = dst_reg[Z];
    vFloat r = approx_recip(z);
    r = r * (2.0f - z * r);
    r = r * (2.0f - z * r);
#pragma GCC unroll 8
    for (uint32_t v = 0; v < 8; ++v) {
        dst_reg[AT + v] = dst_reg[AT + v] * r;
    }
}
// d0, d1: the summed slabs A and B.  Every head's sum e V becomes sum e V / sum e.
inline void divide() {
    divide_head<0, T + 16>();
    divide_head<8, T + 18>();
    divide_head<16, T + 20>();
    divide_head<24, T + 22>();
    divide_head<T, T + 24>();
    divide_head<T + 8, T + 26>();
}
// N vectors of the tile at dst_reg, times sigmoid of the tile two after it (the gate)
template <int N>
inline void gate() {
    for (int d = 0; d < N; ++d) {
        vFloat g = ckernel::sfpu::_sfpu_sigmoid_<true>(dst_reg[2 * T]);
        dst_reg[0] = dst_reg[0] * g;
        dst_reg++;
    }
}
}  // namespace qa
#endif

FORCE_INLINE void view(uint32_t cb, uint32_t addr) { UNPACK((get_local_cb_interface(cb).fifo_rd_ptr = addr >> 4)); }

void kernel_main() {
    const uint32_t base = get_arg_val<uint32_t>(0), cores = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(VG, VH, OUT_CB);
    cb_wait_front(TOK, 1);  // every core's rows are in
    cb_pop_front(TOK, 1);

    reconfig_data_format(VG, VH);
    add_init(VG, VH, true);
    tile_regs_acquire();
    for (uint32_t slab = 0; slab < 2; ++slab) {
        for (uint32_t j = 0; j + 1 < cores; j += 2) {
            view(VG, base + PART_OFF + j * SLOT + slab * 4096);
            view(VH, base + PART_OFF + (j + 1) * SLOT + slab * 4096);
            add_tiles(VG, VH, 0, 0, slab);
        }
    }
    reconfig_data_format_srca(VB);
    copy_init(VB);
    view(VB, base + GATE_OFF);
    copy_tile(VB, 0, 2);
    view(VB, base + GATE_OFF + 2048);
    copy_tile(VB, 0, 3);
    sigmoid_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(qa::divide, 0, VectorMode::None)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(qa::gate<32>, 0, VectorMode::None)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(qa::gate<16>, 1, VectorMode::None)));
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(OUT_CB);
    cb_reserve_back(OUT_CB, 2);
    pack_tile(0, OUT_CB);
    pack_tile(1, OUT_CB);
    cb_push_back(OUT_CB, 2);
    tile_regs_release();
}
