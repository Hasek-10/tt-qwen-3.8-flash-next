// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_rows' reference, the streamer cores of the one-row launch: the QsaStreamer block alone (b1/unified_kernels/qsa_streamer.hpp),
// from runtime argument 0 on each RISC, with attention_route's names for its CT args (without the route's).  Defines: FRONT, STEP.
#include "../../../unified_kernels/qsa_streamer.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    using CT = blk::QsaStreamer::ReaderCTArgs<CTA("qsa_k_cb"), CTA("qsa_in_cb"), CTA("f_cb"), CTA("f_ring")>;
#elif defined(COMPILE_FOR_BRISC)
    using CT = blk::QsaStreamer::WriterCTArgs<CTA("qsa_out_cb"), CTA("qsa_done_sem0"), CTA("qsa_done_sem1")>;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::QsaStreamer::ComputeCTArgs<CTA("qsa_k_cb"), CTA("qsa_qi_cb"), CTA("qsa_out_cb"), CTA("qsa_in_cb"), CTA("qsa_t_cb"), CTA("qsa_q_cb"),
                                               CTA("qsa_e_cb"), CTA("qsa_ones_cb"), CTA("qsa_mask_cb"), CTA("f_cb"), CTA("qsa_act_cb")>;
#endif
    blk::QsaStreamer::Op<CT, true> streamer;
    streamer(blk::Args{0});
}
