// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_route, the streamer cores: the route block alone (a GDN layer's launch: its output projection first, then the GR write,
// the MLP GR read, the MoE, the GR write and the next layer's read).  The GDN step runs on the head cores of the same launch.
//
// RT args: the RouteStreamer block's, from 0 (fl_*.cpp's, in their order).  Named CT args: see the three branches;
// route_f_hold (NCRISC): the route's fixed weights stream only from the hub's first GO on (0: at once); route_f_hold_sem: or
// only once the hub sets this core's semaphore route_f_hold_sem - 1 (the heads' reads are done).  route_stride (TRISC): GO
// values a step when the launch runs several GDN layers (0: one); route_tensor_ack (BRISC): the projection row's writes are
// acknowledged before their DONE count (the next step's heads read it in this launch).  BRISC's positional CT args are the
// route block's tensor accessor (route_tensor_out).
#include "../../../unified_kernels/route_streamer.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    using RouteCT = blk::RouteStreamer::ReaderCTArgs<CTA("f_cb"), CTA("route_w_cb"), CTA("route_go_from_ids"), CTA("route_fch"), CTA("route_f_depth"),
                                                     CTA("route_w_depth"), CTA("route_f_depth_w"), CTA("route_ph"), CTA("route_ids_phase"), CTA("f_ring"),
                                                     CTA("route_f_hold"),
                                                     CTA("route_f_hold_sem")>;
#elif defined(COMPILE_FOR_BRISC)
    using RouteCT = blk::RouteStreamer::WriterCTArgs<CTA("route_out_cb"), CTA("route_done_sem0"), CTA("route_tensor_out") == 1, 0,
                                                     CTA("route_tensor_ack") == 1>;
#elif defined(COMPILE_FOR_TRISC)
    using RouteCT = blk::RouteStreamer::ComputeCTArgs<CTA("f_cb"), CTA("route_w_cb"), CTA("route_act_cb"), CTA("route_out_cb"), CTA("route_go_off"),
                                                      CTA("route_hp"), CTA("route_pairs"), CTA("route_tail"), CTA("route_pre"), CTA("f_ring"),
                                                      CTA("route_stride"), CTA("route_w_fidelity")>;
#endif
    blk::RouteStreamer::Op<RouteCT, true> route;
    route(blk::Args{0});
}
