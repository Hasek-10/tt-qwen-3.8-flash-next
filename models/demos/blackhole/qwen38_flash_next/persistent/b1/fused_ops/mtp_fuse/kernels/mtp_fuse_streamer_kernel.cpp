// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_fuse, the streamer cores: LmHeadStreamer's reader (one tile a read, held until the hub raises mf_hold_sem - 1) and its
// several-outputs writer (one tile a group), unchanged, around MtpFuseStreamer's compute (the two projections of the five
// activation rows and their sum, four output tiles an output column tile).
//
// RT args: each block's, from 0.  NCRISC (LmHeadStreamer): 0 groups (two an output tile: fc_embedding's column tile, then
// fc_hidden's), 1 bank, then two words a group.  TRISC (MtpFuseStreamer): 0 output tiles.  BRISC (LmHeadStreamer, multi_out):
// 0 groups (four an output tile: one a branch; eight with mf_eager: the projected embedding's four copies into one tensor,
// then the four branches' projections into the other), 2 hub NoC x, 3 hub NoC y, from 6 two words a group.  BRISC's
// positional CT args: the output tensor's accessor (both outputs are alike).
#include "../../../unified_kernels/lm_head_streamer.hpp"
#include "../../../unified_kernels/mtp_fuse_streamer.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    using CT = blk::LmHeadStreamer::ReaderCTArgs<CTA("f_cb"), 1, CTA("mf_k_tiles"), CTA("f_ring"), CTA("mf_f_depth"), CTA("mf_hold_sem"), 0>;
    blk::LmHeadStreamer::Op<CT, true> op;
#elif defined(COMPILE_FOR_BRISC)
    using CT = blk::LmHeadStreamer::WriterCTArgs<CTA("mf_out_cb"), CTA("mf_stage_cb"), 1, true, 0, CTA("mf_done_sem"), 0, true>;
    blk::LmHeadStreamer::Op<CT, true> op;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::MtpFuseStreamer::ComputeCTArgs<CTA("f_cb"), CTA("mf_act_cb"), CTA("mf_out_cb"), CTA("mf_k_tiles"), CTA("mf_branches"), CTA("mf_eager")>;
    blk::MtpFuseStreamer::Op<CT, true> op;
#endif
    op(blk::Args{0});
}
