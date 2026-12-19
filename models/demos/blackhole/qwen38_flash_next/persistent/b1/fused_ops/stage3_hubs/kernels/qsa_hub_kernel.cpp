// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// stage3_hubs, the QSA hub core: the QsaHub block (b1/unified_kernels/qsa_hub.hpp) alone, from runtime argument 0 on each RISC.
//
// Named CT args (NCRISC and BRISC): qh_has, qh_sem0, qh_handoff_sem, qh_handoff_x, qh_handoff_y, qh_in_sem.  Positional CT
// args: today's (NCRISC and BRISC: TOK, OUT_CB, O2_CB, O1_CB, Q_CB, O3_CB; TRISC: the 24 of qc_hub_compute.cpp).  Defines:
// FRONT, STEP, MAX_PAYLOAD.  RT args: the block's (qsa_hub.hpp).
#include "../../../unified_kernels/qsa_hub.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
    using CT = blk::QsaHub::DmCTArgs<CTA("qh_has"), CTA("qh_sem0"), CTA("qh_handoff_sem"), CTA("qh_handoff_x"), CTA("qh_handoff_y"), CTA("qh_in_sem")>;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::QsaHub::ComputeCTArgs<0>;
#endif
    blk::QsaHub::Op<CT, true> hub;
    hub(blk::Args{0});
}
