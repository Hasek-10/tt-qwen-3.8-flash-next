// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// layer_route, the GDN head cores: gdn_route_head_kernel.cpp with a first runtime word that says whether this launch is a GDN
// layer's (1) or a QSA layer's (0, the heads have nothing to do and the rest of the arguments are zeros), so that every layer's
// launch is one program.  RT args: 0 that word; 1.. gdn_route_head_kernel.cpp's.
//
// With the define GDN_ROWS = R (the MTP verify pass, NOTES 29b stage R4; b1/fused_ops/gdn_rows builds it), the block is
// GdnRowsHead (gdn_rows_head.hpp): rows 0..R-1 of the projection tile as R sequential tokens, every prefix state written, the
// gated rows written to the block's output tensor.  The launch has one route hub a row, so BRISC raises the input semaphore of
// each of the R hubs once its gated tiles and states are written; BRISC's RT args are then 0 the word, 1..2R the hubs' NoC x y
// in row order, 2R + 1.. the block's.  NCRISC's reads signal goes to hub_x, hub_y (row 0's hub, which holds the reads hold for
// every row).  One step a launch.  BRISC's exchange semaphore is gdn_sem0; TRISC's positional CT args are gdn_rows_scan's (rows,
// vbt).  With the define GDN_HEAD_ROWS = R instead (b1/fused_ops/gdn_rows with head="rows"), the block is GdnHeadRows
// (gdn_head_rows.hpp, the served one-row head's operations over R rows, a head on GDN_SPLIT cores), with the same hub signals and
// RT args; its writer's gather semaphore is gdn_gsem.  With GDN_HR_READER_WRITES NCRISC writes the prefix states after its reads
// signal (so the hubs' signals no longer wait for them), and with GDN_HR_STAMPS BRISC writes the block's stamps after the hubs'
// signals.  Without either define the kernel is the one-row kernel.
#if defined(GDN_HEAD_ROWS)
#include "../../../unified_kernels/gdn_head_rows.hpp"
#elif defined(GDN_ROWS)
#include "../../../unified_kernels/gdn_rows_head.hpp"
#else
#include "../../../unified_kernels/gdn_head.hpp"
#endif
#include "../../../unified_kernels/handoff.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
    if (get_arg_val<uint32_t>(0) == 0) {
        return;
    }
#if defined(GDN_HEAD_ROWS)
    static_assert(CTA("steps") == 1, "the verify rows run one GDN layer a launch");
#if defined(COMPILE_FOR_NCRISC)
    using CT = blk::GdnHeadRows::ReaderCTArgs<CTA("gdn_cb0"), CTA("gdn_sem0")>;
#elif defined(COMPILE_FOR_BRISC)
    using CT = blk::GdnHeadRows::WriterCTArgs<CTA("gdn_cb0"), CTA("gdn_gsem")>;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::GdnHeadRows::ComputeCTArgs<CTA("gdn_cb0")>;
#endif
    blk::GdnHeadRows::Op<CT, true> head;
#if defined(COMPILE_FOR_BRISC)
    head(blk::Args{1 + 2 * GDN_HEAD_ROWS});  // after the hubs' NoC x y
    // the gated tiles are written (the block's last writes are barriered; without GDN_HR_READER_WRITES this core's prefix states
    // too): each row's hub may read its row of them
    blk::Handoff::Signal<blk::Handoff::CTArgs<CTA("handoff_sem")>, true> done;
    for (uint32_t r = 0; r < GDN_HEAD_ROWS; ++r) {
        done({get_arg_val<uint32_t>(1 + 2 * r), get_arg_val<uint32_t>(2 + 2 * r)});
    }
#if defined(GDN_HR_STAMPS)
    head.dump_stamps();
#endif
#else
    head(blk::Args{1});
#endif
#if defined(COMPILE_FOR_NCRISC)
    if constexpr (CTA("reads_signal") != 0) {  // this head's reads are done: the route's weights may stream beside its compute
        blk::Handoff::Signal<blk::Handoff::CTArgs<CTA("reads_sem")>, true> reads;
        reads({CTA("hub_x"), CTA("hub_y")});
    }
#if defined(GDN_HR_READER_WRITES)
    head.prefix_writes(blk::Args{1});
#endif
#endif
#elif defined(GDN_ROWS)
    static_assert(CTA("steps") == 1, "the verify rows run one GDN layer a launch");
#if defined(COMPILE_FOR_NCRISC)
    using CT = blk::GdnRowsHead::ReaderCTArgs<CTA("gdn_cb0"), CTA("gdn_sem0")>;
#elif defined(COMPILE_FOR_BRISC)
    using CT = blk::GdnRowsHead::WriterCTArgs<CTA("gdn_cb0"), CTA("gdn_sem0")>;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::GdnRowsHead::ComputeCTArgs<CTA("gdn_cb0")>;
#endif
    blk::GdnRowsHead::Op<CT, true> head;
#if defined(COMPILE_FOR_BRISC)
    head(blk::Args{1 + 2 * GDN_ROWS});  // after the hubs' NoC x y
    // the gated tiles and this core's prefix states are written (the block's last writes are barriered): each row's hub may
    // read its row of them
    blk::Handoff::Signal<blk::Handoff::CTArgs<CTA("handoff_sem")>, true> done;
    for (uint32_t r = 0; r < GDN_ROWS; ++r) {
        done({get_arg_val<uint32_t>(1 + 2 * r), get_arg_val<uint32_t>(2 + 2 * r)});
    }
#else
    head(blk::Args{1});
#endif
#if defined(COMPILE_FOR_NCRISC)
    if constexpr (CTA("reads_signal") != 0) {  // this head's reads are done: the route's weights may stream beside its compute
        blk::Handoff::Signal<blk::Handoff::CTArgs<CTA("reads_sem")>, true> reads;
        reads({CTA("hub_x"), CTA("hub_y")});
    }
#endif
#else
#if defined(COMPILE_FOR_NCRISC)
    using CT = blk::GdnHead::ReaderCTArgs<CTA("gdn_cb0"), CTA("gdn_sem0")>;
#elif defined(COMPILE_FOR_BRISC)
    using CT = blk::GdnHead::WriterCTArgs<CTA("gdn_cb0"), CTA("gdn_gsem")>;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::GdnHead::ComputeCTArgs<CTA("gdn_cb0")>;
#endif
    blk::GdnHead::Op<CT, true> head;
    for (uint32_t s = 0; s < CTA("steps"); ++s) {
#if defined(COMPILE_FOR_NCRISC)
        if (s > 0) {  // the layer before has written this layer's projection
            pd_wait_ge(get_semaphore(CTA("proj_sem")), s);
        }
#endif
        head(blk::Args{1 + s * CTA("head_stride")});
#if defined(COMPILE_FOR_NCRISC) && !defined(PD_RELEASE_READS)
        if constexpr (CTA("reads_signal") != 0) {  // this head's reads are done: the route's weights may stream beside its compute
            blk::Handoff::Signal<blk::Handoff::CTArgs<CTA("reads_sem")>, true> reads;
            reads({CTA("hub_x"), CTA("hub_y")});
        }
#endif
#if defined(COMPILE_FOR_BRISC) && !defined(PD_HEAD_READY)
        blk::Handoff::Signal<blk::Handoff::CTArgs<CTA("handoff_sem")>, true> done;
        done({CTA("hub_x"), CTA("hub_y")});
#endif
    }
#endif
}
