// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// expert_rows: the ExpertRows block alone, on every worker core of a chip (unified_kernels/expert_rows.hpp).  RT args: the block's,
// from 0.  Named CT args: the block's buffers (xr_cb .. scr_cb) and, on NCRISC, idx_bytes.  Positional CT args: NCRISC the tensor
// accessors of x and of the indices; BRISC the output's.
#include "../../../unified_kernels/expert_rows.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    using CT = blk::ExpertRows::ReaderCTArgs<CTA("xr_cb"), CTA("w_cb"), CTA("ctlc_cb"), CTA("ctlw_cb"), CTA("scr_cb"), CTA("idx_bytes")>;
#elif defined(COMPILE_FOR_BRISC)
    using CT = blk::ExpertRows::WriterCTArgs<CTA("yr_cb"), CTA("ctlw_cb")>;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::ExpertRows::ComputeCTArgs<CTA("xr_cb"), CTA("xt_cb"), CTA("w_cb"), CTA("h_cb"), CTA("act_cb"), CTA("yr_cb"), CTA("ctlc_cb")>;
#endif
    blk::ExpertRows::Op<CT, true> experts;
    experts(blk::Args{0});
}
