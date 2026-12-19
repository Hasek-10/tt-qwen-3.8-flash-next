// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// layer_route, the QSA hub's core: stage3_hubs' qsa_hub_kernel.cpp with a first runtime word that says whether this launch is a
// QSA layer's (1) or a GDN layer's (0: the hub has nothing to do, and its other arguments are zeros), so that every layer's launch
// is one program.  RT args: 0 that word; 1.. qsa_hub_kernel.cpp's (the QsaHub block's, then the fabric connection's).
#include "../../../unified_kernels/qsa_hub.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
    if (get_arg_val<uint32_t>(0) == 0) {
        return;
    }
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
    using CT = blk::QsaHub::DmCTArgs<CTA("qh_has"), CTA("qh_sem0"), CTA("qh_handoff_sem"), CTA("qh_handoff_x"), CTA("qh_handoff_y"), CTA("qh_in_sem")>;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::QsaHub::ComputeCTArgs<0>;
#endif
    blk::QsaHub::Op<CT, true> hub;
    hub(blk::Args{1});
}
