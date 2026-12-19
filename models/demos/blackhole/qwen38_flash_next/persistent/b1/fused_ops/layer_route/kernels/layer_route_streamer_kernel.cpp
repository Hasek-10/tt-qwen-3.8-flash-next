// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// layer_route, the streamer cores: one binary for every layer's launch.  A QSA layer's launch runs QsaStreamer's part, then
// RouteStreamer's (as attention_route_streamer_kernel.cpp); a GDN layer's runs RouteStreamer's alone (as
// gdn_route_streamer_kernel.cpp).  RouteStreamer runs in its rt_variant mode, so the layer kind's differences (the output
// projection's phase, the ids phase, the reads hold) are runtime words, and every layer's launch is the same program.
//
// RT args, every RISC: 0 the route block's first argument; 1 the layer kind (1: a QSA layer, the attention runs first; 0: a
// GDN layer); 2.. the QSA block's arguments (zeros in a GDN launch, the same count); then the route block's.
//
// Named CT args: attention_route's, and route_f_hold_sem (NCRISC: the GDN heads' reads hold, applied when the route's runtime
// word says so).  BRISC's positional CT args are the route block's tensor accessor (the projection row's tensor, in every build).
#include "../../../unified_kernels/qsa_streamer.hpp"
#include "../../../unified_kernels/route_streamer.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
    const uint32_t qsa = get_arg_val<uint32_t>(1);
    const blk::Args qsa_args{2};
    const blk::Args route_args{get_arg_val<uint32_t>(0)};
#if defined(COMPILE_FOR_NCRISC)
    using QsaCT = blk::QsaStreamer::ReaderCTArgs<CTA("qsa_k_cb"), CTA("qsa_in_cb"), CTA("f_cb"), CTA("f_ring")>;
    using RouteCT = blk::RouteStreamer::ReaderCTArgs<CTA("f_cb"), CTA("route_w_cb"), CTA("route_go_from_ids"), CTA("route_fch"), CTA("route_f_depth"),
                                                     CTA("route_w_depth"), CTA("route_f_depth_w"), CTA("route_ph"), 0, CTA("f_ring"), 0,
                                                     CTA("route_f_hold_sem"), 1>;
#elif defined(COMPILE_FOR_BRISC)
    using QsaCT = blk::QsaStreamer::WriterCTArgs<CTA("qsa_out_cb"), CTA("qsa_done_sem0"), CTA("qsa_done_sem1")>;
    using RouteCT = blk::RouteStreamer::WriterCTArgs<CTA("route_out_cb"), CTA("route_done_sem0"), true, 0>;
#elif defined(COMPILE_FOR_TRISC)
    using QsaCT = blk::QsaStreamer::ComputeCTArgs<CTA("qsa_k_cb"), CTA("qsa_qi_cb"), CTA("qsa_out_cb"), CTA("qsa_in_cb"), CTA("qsa_t_cb"), CTA("qsa_q_cb"),
                                                  CTA("qsa_e_cb"), CTA("qsa_ones_cb"), CTA("qsa_mask_cb"), CTA("f_cb"), CTA("qsa_act_cb")>;
    using RouteCT = blk::RouteStreamer::ComputeCTArgs<CTA("f_cb"), CTA("route_w_cb"), CTA("route_act_cb"), CTA("route_out_cb"), CTA("route_go_off"),
                                                      CTA("route_hp"), CTA("route_pairs"), 3, 1, CTA("f_ring"), 0, CTA("route_w_fidelity"), 1>;
#endif
    blk::QsaStreamer::Op<QsaCT, true> attention;
    blk::RouteStreamer::Op<RouteCT, true> route;
    if (qsa != 0) {
        attention(qsa_args);
#if defined(COMPILE_FOR_NCRISC)
        if constexpr (CTA("route_hold") != 0) {
            // as attention_route's: the route's weights stream once the attention reaches its output projection (GO at
            // GO_OUT, or back to 0 once the attention is over)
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
    }
    route(route_args);
}
