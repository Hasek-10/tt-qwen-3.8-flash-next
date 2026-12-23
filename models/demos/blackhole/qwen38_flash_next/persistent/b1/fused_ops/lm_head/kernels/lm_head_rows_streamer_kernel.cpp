// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lm_head at R rows, the streamer cores: LmHeadStreamer's reader unchanged (the weight is read once), LmHeadRows' compute and
// writer (R activation rows in tiles of lm_tile_rows rows; unified_kernels/lm_head_rows.hpp).
//
// RT args: the blocks', from 0.  Named CT args: see the three branches.  BRISC's positional CT args: the output tensor's
// accessor (lm_lanes: the first output's, which every output shares).
#include "../../../unified_kernels/lm_head_rows.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    using CT = blk::LmHeadStreamer::ReaderCTArgs<CTA("f_cb"), CTA("lm_group"), CTA("lm_k_tiles"), CTA("f_ring"), CTA("lm_f_depth"), 0, 0>;
    blk::LmHeadStreamer::Op<CT, true> lm_head;
#elif defined(COMPILE_FOR_BRISC)
    using CT = blk::LmHeadRows::WriterCTArgs<CTA("lm_out_cb"), CTA("lm_stage_cb"), CTA("lm_group"), CTA("lm_done_sem"), CTA("lm_tile_rows"),
                                             CTA("lm_rows"), CTA("lm_lanes") == 1, 0>;
    blk::LmHeadRows::Op<CT, true> lm_head;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::LmHeadRows::ComputeCTArgs<CTA("f_cb"), CTA("lm_act_cb"), CTA("lm_out_cb"), CTA("lm_group"), CTA("lm_k_tiles"),
                                              CTA("lm_go_off"), CTA("lm_tile_rows"), CTA("lm_block_w")>;
    blk::LmHeadRows::Op<CT, true> lm_head;
#endif
    lm_head(blk::Args{0});
}
