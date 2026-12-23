// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_rows, the streamer cores: the RouteStreamer block alone, as layer_route's streamer kernel instantiates it for a GDN
// layer's launch (rt_variant, tail 3 and pre 1, the shared ring, the GDN heads' reads hold on route_f_hold_sem), with the row
// count and the rows mode's buffers as named CT args.  At rows = 1 the block's code is layer_route's route block (a GDN launch
// there runs no attention); at rows R > 1 it is RouteStreamer's rows mode (each weight tile applied to every row, the experts of
// the rows' union, each row's outputs to its own hub).  A GDN layer's launch has no attention, so this kernel has no QsaStreamer.
//
// RT args, every RISC: the route block's, from 0 (layer_route's word 0 says where they start; here they start at 0).
// Named CT args: NCRISC f_cb, w_cb, go_from_ids, fch, f_depth, w_depth, f_depth_w, ph, f_ring, f_hold_sem, rows, v_cb, maxu,
// w_slots; BRISC out_cb, done_sem0, rows; TRISC f_cb, w_cb, act_cb, out_cb, go_off, hp, pairs, f_ring, w_fidelity, rows,
// row_tiles, v_cb, maxu.  BRISC's positional CT args: the projection row's tensor accessor.  With the define RS_ROW_TILE the rows
// mode puts the rows in one tile (b1/row_tile.py: the named CT args out8_cb on BRISC, act8_cb and out8_cb on TRISC).
// With the define ROUTE_REDUCE (stage S2, route_reduce.hpp) the reader also takes the named CT args rr_row_bytes and
// rr_ids_from_go.
#include "../../../unified_kernels/route_streamer.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
    const blk::Args args{0};
#if defined(COMPILE_FOR_NCRISC)
    using CT = blk::RouteStreamer::ReaderCTArgs<CTA("f_cb"), CTA("w_cb"), CTA("go_from_ids"), CTA("fch"), CTA("f_depth"), CTA("w_depth"),
                                                CTA("f_depth_w"), CTA("ph"), 0, CTA("f_ring"), 0, CTA("f_hold_sem"), 1, CTA("rows"),
                                                CTA("v_cb"), CTA("maxu"), CTA("w_slots") RS_REDUCE_READER_ARGS>;
#elif defined(COMPILE_FOR_BRISC)
    using CT = blk::RouteStreamer::WriterCTArgs<CTA("out_cb"), CTA("done_sem0"), true, 0, false, CTA("rows") RS_ROW_TILE_WRITER_ARGS>;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::RouteStreamer::ComputeCTArgs<CTA("f_cb"), CTA("w_cb"), CTA("act_cb"), CTA("out_cb"), CTA("go_off"), CTA("hp"), CTA("pairs"), 3,
                                                 1, CTA("f_ring"), 0, CTA("w_fidelity"), 1, CTA("rows"), CTA("row_tiles"), CTA("v_cb"),
                                                 CTA("maxu") RS_ROW_TILE_COMPUTE_ARGS>;
#endif
    blk::RouteStreamer::Op<CT, true> route;
    route(args);
}
