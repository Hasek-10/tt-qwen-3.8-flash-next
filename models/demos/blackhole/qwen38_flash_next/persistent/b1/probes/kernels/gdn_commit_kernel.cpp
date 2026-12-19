// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The GdnCommit block alone, for gdn_rollback_probe.py (on the chips) and its mock build: NCRISC runs the block once a step
// (one GDN layer's commit a step), step s's args from s commit_stride.  BRISC and TRISC do nothing.
// Named CT args (NCRISC): commit_cb, rows, steps, commit_stride.  Positional CT args (NCRISC): the TensorAccessorArgs of
// accepted, prefix, recurrent, history, projected.  RT args: GdnCommit's, one block a step.
#include "../../unified_kernels/gdn_commit.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    using CT = blk::GdnCommit::ReaderCTArgs<CTA("commit_cb"), CTA("rows"), 0>;
    blk::GdnCommit::Op<CT, true> commit;
    for (uint32_t s = 0; s < CTA("steps"); ++s) {
        commit(blk::Args{s * CTA("commit_stride")});
    }
#endif
}
