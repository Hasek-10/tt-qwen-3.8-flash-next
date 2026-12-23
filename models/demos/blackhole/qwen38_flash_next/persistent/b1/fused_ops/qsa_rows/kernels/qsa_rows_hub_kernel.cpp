// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_rows, the QSA hub core: the QsaRowsHub block alone (b1/unified_kernels/qsa_rows_hub.hpp), from runtime argument 0 on each
// RISC.  Named CT args: qr_rows (R), qr_split (1 or 2 sets for the attention), qr_deep (the fronts run ahead by a row) and
// qr_union (the rows program's region: PART a buffer, the windows below the broadcast span) on every RISC; qr_sem0 (the DONE
// counters' first semaphore id), qr_agg (the rows' aggregators), qr_xg (the gated values exchanged a row at a time), qr_agg_sem
// (the aggregators' semaphore id) and qr_handoff_sem (the route hubs' handoff id) on the data-movement RISCs; qr_cuts (the cuts,
// qsa_rows::CUT_*; 0 builds the launch as before) on every RISC.  Positional CT args: the
// one-row hub's (NCRISC and BRISC: TOK, OUT_CB, O2_CB, O1_CB, Q_CB, O3_CB; TRISC: the 24 of qc_hub_compute.cpp).
// Defines: FRONT, STEP, MAX_PAYLOAD.
#include "../../../unified_kernels/qsa_rows_hub.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
    using CT = blk::QsaRowsHub::DmCTArgs<CTA("qr_rows"), CTA("qr_sem0"), CTA("qr_split"), CTA("qr_deep"), CTA("qr_agg"), CTA("qr_xg"), CTA("qr_union"),
                                         CTA("qr_agg_sem"), CTA("qr_handoff_sem"), CTA("qr_cuts")>;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::QsaRowsHub::ComputeCTArgs<CTA("qr_rows"), CTA("qr_split"), CTA("qr_deep"), CTA("qr_union"), CTA("qr_cuts")>;
#endif
    blk::QsaRowsHub::Op<CT, true> hub;
    hub(blk::Args{0});
}
