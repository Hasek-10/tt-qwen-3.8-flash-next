// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lm_head, the streamer cores: the LmHeadStreamer block alone.  Each core streams its groups of the vocabulary's weight columns
// from its own DRAM bank (today's bf8 chunk tensors, read in place), multiplies them by the activation the hub multicast, and
// writes its logits rows (lm_logits) and/or sends its top-k list to the hub (lm_topk > 0).
//
// RT args: the block's, from 0.  Named CT args: see the three branches.  f_cb and f_ring keep the route's names, so a launch
// that runs the route block first can hand this block its ring (lm_lead: the empty pages that bring the ring to a chunk
// boundary).  BRISC's positional CT args: the logits tensor's accessor (lm_multi_out: the first output's, which every output
// shares).
#include "../../../unified_kernels/lm_head_streamer.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    using CT = blk::LmHeadStreamer::ReaderCTArgs<CTA("f_cb"), CTA("lm_group"), CTA("lm_k_tiles"), CTA("f_ring"), CTA("lm_f_depth"),
                                                 CTA("lm_hold_sem"), CTA("lm_lead")>;
#elif defined(COMPILE_FOR_BRISC)
    using CT = blk::LmHeadStreamer::WriterCTArgs<CTA("lm_out_cb"), CTA("lm_stage_cb"), CTA("lm_group"), CTA("lm_logits") == 1, CTA("lm_topk"),
                                                 CTA("lm_done_sem"), 0, CTA("lm_multi_out") == 1>;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::LmHeadStreamer::ComputeCTArgs<CTA("f_cb"), CTA("lm_act_cb"), CTA("lm_out_cb"), CTA("lm_group"), CTA("lm_k_tiles"),
                                                  CTA("lm_go_off"), CTA("lm_lead"), CTA("lm_block_w")>;
#endif
    blk::LmHeadStreamer::Op<CT, true> lm_head;
    lm_head(blk::Args{0});
}
