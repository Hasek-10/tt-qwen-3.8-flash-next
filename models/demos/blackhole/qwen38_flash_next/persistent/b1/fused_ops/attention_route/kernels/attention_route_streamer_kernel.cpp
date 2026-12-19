// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// attention_route, the streamer cores: a QSA layer's attention and its route (GR write, MLP GR read, MoE, GR write, and the
// next layer's read) as one launch.  Each RISC runs QsaStreamer's part, then RouteStreamer's.
//
// Buffers: the QSA block's own, the route block's own, and one weight ring (f_cb, f_ring tiles) that both stream through:
// the QSA block's projection and output-projection weights, then the route's fixed weights, which start to stream in as the
// output projection consumes its own.
//
// RT args, every RISC: 0 the route block's first argument; 1.. the QSA block's arguments; then the route block's.  Each
// block's arguments are those of its own kernels (qc_*.cpp, fl_*.cpp), in the same order.
//
// Named CT args: see the three branches; route_hold (NCRISC) holds the route's stream until the attention's output projection.  BRISC's positional CT args are the route block's tensor accessor (route_tensor_out).
#include "../../../unified_kernels/qsa_streamer.hpp"
#include "../../../unified_kernels/route_streamer.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
    const blk::Args qsa_args{1};
    const blk::Args route_args{get_arg_val<uint32_t>(0)};
#if defined(COMPILE_FOR_NCRISC)
    using QsaCT = blk::QsaStreamer::ReaderCTArgs<CTA("qsa_k_cb"), CTA("qsa_in_cb"), CTA("f_cb"), CTA("f_ring")>;
    using RouteCT = blk::RouteStreamer::ReaderCTArgs<CTA("f_cb"), CTA("route_w_cb"), CTA("route_go_from_ids"), CTA("route_fch"), CTA("route_f_depth"),
                                                     CTA("route_w_depth"), CTA("route_f_depth_w"), CTA("route_ph"), CTA("route_ids_phase"), CTA("f_ring")>;
#elif defined(COMPILE_FOR_BRISC)
    using QsaCT = blk::QsaStreamer::WriterCTArgs<CTA("qsa_out_cb"), CTA("qsa_done_sem0"), CTA("qsa_done_sem1")>;
    using RouteCT = blk::RouteStreamer::WriterCTArgs<CTA("route_out_cb"), CTA("route_done_sem0"), CTA("route_tensor_out") == 1, 0>;
#elif defined(COMPILE_FOR_TRISC)
    using QsaCT = blk::QsaStreamer::ComputeCTArgs<CTA("qsa_k_cb"), CTA("qsa_qi_cb"), CTA("qsa_out_cb"), CTA("qsa_in_cb"), CTA("qsa_t_cb"), CTA("qsa_q_cb"),
                                                  CTA("qsa_e_cb"), CTA("qsa_ones_cb"), CTA("qsa_mask_cb"), CTA("f_cb"), CTA("qsa_act_cb")>;
    using RouteCT = blk::RouteStreamer::ComputeCTArgs<CTA("f_cb"), CTA("route_w_cb"), CTA("route_act_cb"), CTA("route_out_cb"), CTA("route_go_off"),
                                                      CTA("route_hp"), CTA("route_pairs"), CTA("route_tail"), CTA("route_pre"), CTA("f_ring"),
                                                      0, CTA("route_w_fidelity")>;
#endif
    blk::QsaStreamer::Op<QsaCT, true> attention;
    blk::RouteStreamer::Op<RouteCT, true> route;
    attention(qsa_args);
#if defined(COMPILE_FOR_NCRISC)
    if constexpr (CTA("route_hold") != 0) {
        // route_hold: the route's weights start to stream only when the attention reaches its output projection.  The QSA
        // reader has already seen GO at GO_ATTN, so GO is at least that here; it reaches GO_OUT, and goes back to 0 only once
        // the attention is over, so either value means go on.
        volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(qsa_args[3] + QC_GO);
        for (;;) {
            invalidate_l1_cache();
            const uint32_t v = *go;
            if (v >= blk::QsaStreamer::GO_OUT || v == 0) {
                break;
            }
        }
    }
#endif
    route(route_args);
}
