// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// A probe kernel: RouteStreamer alone, as layer_route's streamer kernel instantiates it (rt_variant, tail 3 and pre 1, the shared
// ring), with its row count and the reader's depths as named CT args, so that route_rows_build.py can build it at 1 and at R
// rows and route_rows_probe.py can run a route-only launch with it.  With the define RS_ROW_TILE the rows mode puts the rows in
// one tile (b1/row_tile.py: the named CT args out8_cb on BRISC, act8_cb, out8_cb and act8_slots on TRISC).  With the define
// ROUTE_REDUCE (stage S2, route_reduce.hpp) the reader also takes the named CT args rr_row_bytes and rr_ids_from_go.
#include "../../unified_kernels/route_streamer.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
    const blk::Args args{0};
#if defined(COMPILE_FOR_NCRISC)
    using CT = blk::RouteStreamer::ReaderCTArgs<CTA("f_cb"), CTA("w_cb"), CTA("go_from_ids"), CTA("fch"), CTA("f_depth"), CTA("w_depth"),
                                                CTA("f_depth_w"), CTA("ph"), 0, CTA("f_ring"), 0, 0, 1, CTA("rows"), CTA("v_cb"), CTA("maxu"),
                                                CTA("w_slots") RS_REDUCE_READER_ARGS>;
#elif defined(COMPILE_FOR_BRISC)
    using CT = blk::RouteStreamer::WriterCTArgs<CTA("out_cb"), CTA("done_sem0"), true, 0, false, CTA("rows") RS_ROW_TILE_WRITER_ARGS>;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::RouteStreamer::ComputeCTArgs<CTA("f_cb"), CTA("w_cb"), CTA("act_cb"), CTA("out_cb"), CTA("go_off"), CTA("hp"), 1, 3, 1,
                                                 CTA("f_ring"), 0, CTA("w_fidelity"), 1, CTA("rows"), CTA("row_tiles"), CTA("v_cb"), CTA("maxu")
                                                 RS_ROW_TILE_COMPUTE_ARGS>;
#endif
    blk::RouteStreamer::Op<CT, true> route;
    route(args);
}
