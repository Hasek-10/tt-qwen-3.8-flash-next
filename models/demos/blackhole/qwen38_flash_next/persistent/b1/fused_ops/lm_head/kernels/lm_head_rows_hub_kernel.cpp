// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lm_head at R rows, the hub core (one a chip): the LmHeadRowsHub block alone (unified_kernels/lm_head_rows.hpp).  BRISC feeds
// the streamers the R gathered hidden rows and GO and counts their DONE.  NCRISC and TRISC have nothing to do.
//
// RT args: the block's, from 0.  Named CT args: see the branch.  BRISC's positional CT args: the hidden rows' tensor accessor.
#include "../../../unified_kernels/lm_head_rows.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
#if defined(COMPILE_FOR_BRISC)
    using CT = blk::LmHeadRowsHub::WriterCTArgs<CTA("lm_img_cb"), CTA("lm_stage_cb"), CTA("lm_k_tiles"), CTA("lm_go_off"), CTA("lm_done_sem"),
                                                CTA("lm_streamers"), CTA("lm_tile_rows"), CTA("lm_rows")>;
#else
    using CT = blk::LmHeadRowsHub::OtherCTArgs;
#endif
    blk::LmHeadRowsHub::Op<CT, true> hub;
    hub(blk::Args{0});
}
