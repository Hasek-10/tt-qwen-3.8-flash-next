// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_route, the head cores: one GDN layer's step for one value head a core (GdnHead), then, on BRISC once the gated output
// and the state are written, one count on the route hub's input semaphore (Handoff), so the route hub can read the gated
// output in the same launch.  The route hub waits for one count a head core.
//
// With reads_signal, NCRISC also raises the hub's reads_sem once, when the block's reader is done with DRAM (its last read is
// the state), so the hub can let the route's weights stream beside the head's compute.
//
// With steps > 1 the launch runs that many GDN layers, one after another: step s's block args start at s head_stride (each
// RISC its own stride), and from step 1 on NCRISC waits for proj_sem to reach s, which the hub sets once the layer before has
// written this layer's projection.  Each step raises the hub's semaphores once more.
//
// RT args: the GdnHead block's, from 0 (gdn_step's, in its order), one block a step.  Named CT args: gdn_cb0, steps,
// head_stride (all RISCs), gdn_sem0, reads_signal, reads_sem, proj_sem, hub_x, hub_y (NCRISC), and on BRISC handoff_sem, hub_x,
// hub_y.  Positional CT args: gdn_step's (NCRISC: its reader's, BRISC: its writer's), the same for every step.
//
// With the define GDN_ROWS = R (the MTP verify rows), the block is GdnRowsHead (gdn_rows_head.hpp, generated from production's
// gdn_rows_scan kernels): rows 0..R-1 of the projection tile as R sequential tokens, every prefix state written.  Its RT and
// positional CT args are gdn_rows_scan's (TRISC too: rows, vbt); BRISC's column-block exchange semaphore is gdn_sem0.
#if defined(GDN_ROWS)
#include "../../../unified_kernels/gdn_rows_head.hpp"
#else
#include "../../../unified_kernels/gdn_head.hpp"
#endif
#include "../../../unified_kernels/handoff.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)
#if defined(GDN_ROWS)
using HeadBlock = blk::GdnRowsHead;
#define GDN_WRITER_SEM "gdn_sem0"
#else
using HeadBlock = blk::GdnHead;
#define GDN_WRITER_SEM "gdn_gsem"
#endif

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    using CT = HeadBlock::ReaderCTArgs<CTA("gdn_cb0"), CTA("gdn_sem0")>;
#elif defined(COMPILE_FOR_BRISC)
    using CT = HeadBlock::WriterCTArgs<CTA("gdn_cb0"), CTA(GDN_WRITER_SEM)>;
#elif defined(COMPILE_FOR_TRISC)
    using CT = HeadBlock::ComputeCTArgs<CTA("gdn_cb0")>;
#endif
    HeadBlock::Op<CT, true> head;
    for (uint32_t s = 0; s < CTA("steps"); ++s) {
#if defined(COMPILE_FOR_NCRISC)
        if (s > 0) {  // the layer before has written this layer's projection
            pd_wait_ge(get_semaphore(CTA("proj_sem")), s);
        }
#endif
        head(blk::Args{s * CTA("head_stride")});
#if defined(COMPILE_FOR_NCRISC)
        if constexpr (CTA("reads_signal") != 0) {  // this head's reads are done: the route's weights may stream beside its compute
            blk::Handoff::Signal<blk::Handoff::CTArgs<CTA("reads_sem")>, true> reads;
            reads({CTA("hub_x"), CTA("hub_y")});
        }
#endif
#if defined(COMPILE_FOR_BRISC)
        blk::Handoff::Signal<blk::Handoff::CTArgs<CTA("handoff_sem")>, true> done;
        done({CTA("hub_x"), CTA("hub_y")});
#endif
    }
}
