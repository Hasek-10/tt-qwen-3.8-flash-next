// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_fuse, the hub core (one a chip): the MtpFuseHub block alone.  BRISC and NCRISC exchange the norm cores' statistics tiles
// and normalized rows along the fabric line, gate the norm cores, feed the streamers the five activation rows and count their
// DONE.  TRISC has nothing to do.  mf_streamers = 0 is the norm alone (no rows exchanged, no streamers).
//
// RT args: the block's, from 0, then the fabric connection's (BRISC forward, NCRISC backward).  Positional CT args, BRISC and
// NCRISC: the gathered statistics tensor's accessor.
#include "../../../unified_kernels/mtp_fuse_hub.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    using CT = blk::MtpFuseHub::ReaderCTArgs<CTA("mf_stats_cb"), CTA("mf_img_cb"), CTA("mf_rows"), CTA("mf_local_tiles"), CTA("mf_ring"),
                                             CTA("mf_streamers"), CTA("mf_nc_sem")>;
#elif defined(COMPILE_FOR_BRISC)
    using CT = blk::MtpFuseHub::WriterCTArgs<CTA("mf_stats_cb"), CTA("mf_norm_cb"), CTA("mf_img_cb"), CTA("mf_act_cb"), CTA("mf_rows"),
                                             CTA("mf_local_tiles"), CTA("mf_ring"), CTA("mf_streamers"), CTA("mf_stats_sem"), CTA("mf_rows_sem"),
                                             CTA("mf_nc_sem"), CTA("mf_gate_sem"), CTA("mf_hold_sem"), CTA("mf_done_sem")>;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::MtpFuseHub::ComputeCTArgs;
#endif
    blk::MtpFuseHub::Op<CT, true> hub;
    hub(blk::Args{0});
}
