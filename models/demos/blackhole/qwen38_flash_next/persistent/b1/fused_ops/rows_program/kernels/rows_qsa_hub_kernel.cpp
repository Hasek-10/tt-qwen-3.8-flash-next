// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// rows_program (P_R) as one program, hub 2's core: qsa_rows_hub_kernel.cpp with a first runtime word on every RISC that says
// whether the launch is a QSA layer's (1) or a GDN layer's (0: the hub has nothing to do, and its other arguments are zeros),
// so that both kinds of launch at R rows are one program (rows_program/one.py), as layer_route's QSA hub kernel is at one
// row.  RT args: 0 that word; 1.. qsa_rows_hub_kernel.cpp's (the QsaRowsHub block's, then the fabric connection's, which the
// block reads from its own base).  Named and positional CT args and defines: qsa_rows_hub_kernel.cpp's.
#include "../../../unified_kernels/qsa_rows_hub.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
    if (get_arg_val<uint32_t>(0) == 0) {
        return;
    }
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
    using CT = blk::QsaRowsHub::DmCTArgs<CTA("qr_rows"), CTA("qr_sem0"), CTA("qr_split"), CTA("qr_deep"), CTA("qr_agg"), CTA("qr_xg"), CTA("qr_union"),
                                         CTA("qr_agg_sem"), CTA("qr_handoff_sem"), CTA("qr_cuts")>;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::QsaRowsHub::ComputeCTArgs<CTA("qr_rows"), CTA("qr_split"), CTA("qr_deep"), CTA("qr_union"), CTA("qr_cuts")>;
#endif
    blk::QsaRowsHub::Op<CT, true> hub;
    hub(blk::Args{1});
}
