// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// layer_route, the GDN head cores: gdn_route_head_kernel.cpp with a first runtime word that says whether this launch is a GDN
// layer's (1) or a QSA layer's (0, the heads have nothing to do and the rest of the arguments are zeros), so that every layer's
// launch is one program.  RT args: 0 that word; 1.. gdn_route_head_kernel.cpp's.
#include "../../../unified_kernels/gdn_head.hpp"
#include "../../../unified_kernels/handoff.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
    if (get_arg_val<uint32_t>(0) == 0) {
        return;
    }
#if defined(COMPILE_FOR_NCRISC)
    using CT = blk::GdnHead::ReaderCTArgs<CTA("gdn_cb0"), CTA("gdn_sem0")>;
#elif defined(COMPILE_FOR_BRISC)
    using CT = blk::GdnHead::WriterCTArgs<CTA("gdn_cb0"), CTA("gdn_gsem")>;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::GdnHead::ComputeCTArgs<CTA("gdn_cb0")>;
#endif
    blk::GdnHead::Op<CT, true> head;
    for (uint32_t s = 0; s < CTA("steps"); ++s) {
#if defined(COMPILE_FOR_NCRISC)
        if (s > 0) {  // the layer before has written this layer's projection
            pd_wait_ge(get_semaphore(CTA("proj_sem")), s);
        }
#endif
        head(blk::Args{1 + s * CTA("head_stride")});
#if defined(COMPILE_FOR_NCRISC)
        if constexpr (CTA("reads_signal") != 0) {  // this head's reads are done: the route's weights may stream beside its compute
            blk::Handoff::Signal<blk::Handoff::CTArgs<CTA("reads_sem")>, true> reads;
            reads({CTA("hub_x"), CTA("hub_y")});
        }
#endif
#if defined(COMPILE_FOR_BRISC)
        blk::Handoff::Signal<blk::Handoff::CTArgs<CTA("handoff_sem")>, true> done;
        done({CTA("hub_x"), CTA("hub_y")});
#endif
    }
}
