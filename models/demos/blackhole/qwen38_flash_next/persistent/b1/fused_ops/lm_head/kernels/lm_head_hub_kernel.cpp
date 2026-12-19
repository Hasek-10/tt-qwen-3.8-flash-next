// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lm_head, the hub core (one a chip): the LmHeadHub block alone.  BRISC feeds the streamers the gathered hidden state and GO,
// counts their DONE, and (lm_topk > 0) merges their lists, exchanges the shard's list over the fabric line and writes the
// token row and the candidate row.  NCRISC sends the shard's list backward along the line.  TRISC has nothing to do.
//
// RT args: the block's, from 0, then the fabric connection's (BRISC forward, NCRISC backward).  Named CT args: see the
// branches.  BRISC's positional CT args: the hidden state's tensor accessor, then the token row's and the candidate row's.
#include "../../../unified_kernels/lm_head_hub.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    using CT = blk::LmHeadHub::ReaderCTArgs<CTA("lm_done_sem"), CTA("lm_streamers"), CTA("lm_topk"), CTA("lm_ring")>;
#elif defined(COMPILE_FOR_BRISC)
    using CT = blk::LmHeadHub::WriterCTArgs<CTA("lm_hid_cb"), CTA("lm_img_cb"), CTA("lm_stage_cb"), CTA("lm_k_tiles"), CTA("lm_go_off"),
                                            CTA("lm_done_sem"), CTA("lm_streamers"), CTA("lm_topk"), CTA("lm_ring")>;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::LmHeadHub::ComputeCTArgs;
#endif
    blk::LmHeadHub::Op<CT, true> hub;
    hub(blk::Args{0});
}
