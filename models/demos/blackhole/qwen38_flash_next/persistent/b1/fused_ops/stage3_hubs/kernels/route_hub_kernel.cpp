// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// stage3_hubs, the route hub core: the RouteHub block (b1/unified_kernels/route_hub.hpp) alone, from runtime argument 0 on each
// RISC.  One build of this kernel runs today's route hub variants as runtime branches: rh_has says which variants it carries,
// rh_on which of them every step runs (so a one-variant build folds its tests away), and each step's flags pick among the rest.
//
// Named CT args: rh_has, rh_on (all RISCs); rh_go_stride, rh_done_sem0, rh_input_sem, rh_reads_sem, rh_prefetch_sem,
// rh_proj_sem, rh_qsa_sem, rh_qsa_x, rh_qsa_y, rh_rows (NCRISC and BRISC).  Positional CT args (NCRISC and BRISC): the gamma tensor's
// accessor args, then the gated tensor's (gamma's again when no step reads a gated tensor).  RT args: the block's (route_hub.hpp).
#include "../../../unified_kernels/route_hub.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
    using CT = blk::RouteHub::DmCTArgs<CTA("rh_has"), CTA("rh_on"), CTA("rh_go_stride"), CTA("rh_done_sem0"), CTA("rh_input_sem"),
                                       CTA("rh_reads_sem"), CTA("rh_prefetch_sem"), CTA("rh_proj_sem"), CTA("rh_qsa_sem"), CTA("rh_qsa_x"),
                                       CTA("rh_qsa_y"), CTA("rh_rows")>;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::RouteHub::ComputeCTArgs<CTA("rh_has"), CTA("rh_on")>;
#endif
    blk::RouteHub::Op<CT, true> hub;
    hub(blk::Args{0});
}
