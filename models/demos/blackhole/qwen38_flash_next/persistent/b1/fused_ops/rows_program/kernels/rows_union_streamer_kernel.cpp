// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// rows_program (P_R), the streamer cores: one binary for every launch of a verify pass at R rows, as layer_route's streamer
// kernel is at one row.  A QSA layer's launch runs QsaRowsStreamer's part (the attention at R rows), then RouteStreamer's at R
// rows; a GDN layer's launch and a lead launch run RouteStreamer's alone.  The route block is gdn_rows' (rows mode, the rows in
// one tile with RS_ROW_TILE, ROUTE_REDUCE's switches), so its named CT args are gdn_rows_streamer_kernel.cpp's; the QSA block's
// are qsa_rows_streamer_kernel.cpp's (qr_*).  The two share the fixed-weight ring (f_cb, f_ring).  With QR_ROW_TILE (qsa_rows'
// CUT_ROWTILE) the QSA block's projections take rows in one tile too, on the route's row-tile buffers (qr_act8_cb and qr_out8_cb
// name the same ids as act8_cb and out8_cb); without it the QSA block's instantiation is the one before the switch.  QR_HEADS
// (CUT_HEADS: the heads in one tile, qr_hu_cb, qr_e8_cb and qr_ao8_cb) and QR_SCUTS (the streamers' cuts word qr_scuts) are
// qsa_rows_streamer_kernel.cpp's, argument for argument, with a 0 for an absent one.  The helpers run this kernel too and never
// run the QSA part (their layer-kind word is 0).
//
// RT args, every RISC: 0 the route block's first argument; 1 the layer kind (0: a GDN layer or a lead launch; otherwise a QSA
// layer, the attention runs first, and the word is the address of the last row's GO word); 2 P_1's restore (0: none; otherwise
// the hub range's base, on the 40 streamers); 3.. the QSA block's arguments (zeros otherwise, the same count); then the route
// block's.
//
// P_1's restore (b1/ROWS_PROGRAM.md 3.3).  V lies over the one-row QSA streamer region at the hub range's base, so after the route
// the BRISC writes back the words of that region a one-row QSA launch reads before it writes them, as QsaStep.reset leaves them:
// the GO word, the 64 zero bytes, the ones tile and the unit row after the queries (P1_QC_*, qc_common.h's offsets).  The BRISC
// is the last RISC to use V: the compute has read every V page before it packs the last output the writer sends.  It stamps the
// restore's start and end in words 14 and 15 of the one-row streamer's stamp words (P1_QC_STAMP; the one-row launch writes
// words 0 to 3 and reads none), so a probe can time it against the route hubs' last stamps.
//
// The QSA hold.  S covers some rows' GO words (at three rows and more), and the QSA rows hub zeroes them only once every core is
// past its output projection, so a RISC that went on to the route at once could read S's bytes as a GO: the reader's ids phase
// and the unpacker's first wait on row 0 would pass early.  So after the QSA block every RISC waits for the last row's GO word to
// reach 1.  S never writes that word nonzero (it is the end of S's fifth ACT row, which only a launch at five rows fills, and
// that row's last 128 bytes are the hub's zero pad), and route hub R - 1 raises it only after its handoff, which follows the
// hub's zeroing and its write barrier (b1/ROWS_PROGRAM.md 5.6).  The hold is also the one-row kernel's route_hold: the route's weight stream starts after the attention's.
#include "../../../unified_kernels/qsa_rows.hpp"
#include "../../../unified_kernels/route_streamer.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)
#ifdef QR_ROW_TILE
#define QR_ROW_TILE_WRITER_ARGS , CTA("qr_out8_cb")
#define QR_ROW_TILE_COMPUTE_ARGS , CTA("qr_act8_cb"), CTA("qr_out8_cb")
#elif defined(QR_HEADS)
#define QR_ROW_TILE_WRITER_ARGS , 0
#define QR_ROW_TILE_COMPUTE_ARGS , 0, 0
#elif defined(QR_SCUTS)
#define QR_ROW_TILE_WRITER_ARGS , 0
#define QR_ROW_TILE_COMPUTE_ARGS
#else
#define QR_ROW_TILE_WRITER_ARGS
#define QR_ROW_TILE_COMPUTE_ARGS
#endif
#ifdef QR_HEADS
#define QR_HEADS_READER_ARGS , CTA("qr_hu_cb")
#define QR_HEADS_WRITER_ARGS , CTA("qr_ao8_cb")
#define QR_HEADS_COMPUTE_ARGS , CTA("qr_hu_cb"), CTA("qr_e8_cb"), CTA("qr_ao8_cb")
#elif defined(QR_SCUTS)
#define QR_HEADS_READER_ARGS
#define QR_HEADS_WRITER_ARGS , 0
#define QR_HEADS_COMPUTE_ARGS
#else
#define QR_HEADS_READER_ARGS
#define QR_HEADS_WRITER_ARGS
#define QR_HEADS_COMPUTE_ARGS
#endif
#ifdef QR_SCUTS
#define QR_SCUTS_WRITER_ARGS , CTA("qr_scuts")
#else
#define QR_SCUTS_WRITER_ARGS
#endif

void kernel_main() {
    const uint32_t qsa = get_arg_val<uint32_t>(1);
    [[maybe_unused]] const uint32_t restore = get_arg_val<uint32_t>(2);
    const blk::Args qsa_args{3};
    const blk::Args route_args{get_arg_val<uint32_t>(0)};
#if defined(COMPILE_FOR_NCRISC)
    using QsaCT = blk::QsaRowsStreamer::ReaderCTArgs<CTA("qr_k_cb"), CTA("qr_in_cb"), CTA("f_cb"), CTA("f_ring"), CTA("qr_rows"), CTA("qr_set"),
                                                     CTA("qr_split") QR_HEADS_READER_ARGS>;
    using RouteCT = blk::RouteStreamer::ReaderCTArgs<CTA("f_cb"), CTA("w_cb"), CTA("go_from_ids"), CTA("fch"), CTA("f_depth"), CTA("w_depth"),
                                                     CTA("f_depth_w"), CTA("ph"), 0, CTA("f_ring"), 0, CTA("f_hold_sem"), 1, CTA("rows"),
                                                     CTA("v_cb"), CTA("maxu"), CTA("w_slots") RS_REDUCE_READER_ARGS>;
#elif defined(COMPILE_FOR_BRISC)
    using QsaCT = blk::QsaRowsStreamer::WriterCTArgs<CTA("qr_out_cb"), CTA("qr_done_sem0"), CTA("qr_done_sem1"), CTA("qr_rows"), CTA("qr_set"),
                                                     CTA("qr_split"), CTA("qr_batch"), CTA("qr_agg"), CTA("qr_agg_sem"), CTA("qr_union")
                                                     QR_ROW_TILE_WRITER_ARGS QR_HEADS_WRITER_ARGS QR_SCUTS_WRITER_ARGS>;
    using RouteCT = blk::RouteStreamer::WriterCTArgs<CTA("out_cb"), CTA("done_sem0"), true, 0, false, CTA("rows") RS_ROW_TILE_WRITER_ARGS>;
#elif defined(COMPILE_FOR_TRISC)
    using QsaCT = blk::QsaRowsStreamer::ComputeCTArgs<CTA("qr_k_cb"), CTA("qr_qi_cb"), CTA("qr_out_cb"), CTA("qr_in_cb"), CTA("qr_t_cb"),
                                                      CTA("qr_q_cb"), CTA("qr_e_cb"), CTA("qr_ones_cb"), CTA("qr_mask_cb"), CTA("f_cb"),
                                                      CTA("qr_act_cb"), CTA("qr_rows"), CTA("qr_set"), CTA("qr_split")
                                                      QR_ROW_TILE_COMPUTE_ARGS QR_HEADS_COMPUTE_ARGS>;
    using RouteCT = blk::RouteStreamer::ComputeCTArgs<CTA("f_cb"), CTA("w_cb"), CTA("act_cb"), CTA("out_cb"), CTA("go_off"), CTA("hp"), CTA("pairs"),
                                                      3, 1, CTA("f_ring"), 0, CTA("w_fidelity"), 1, CTA("rows"), CTA("row_tiles"), CTA("v_cb"),
                                                      CTA("maxu") RS_ROW_TILE_COMPUTE_ARGS>;
#endif
    blk::QsaRowsStreamer::Op<QsaCT, true> attention;
    blk::RouteStreamer::Op<RouteCT, true> route;
    if (qsa != 0) {
        attention(qsa_args);
        // the QSA hold (the header)
#if defined(COMPILE_FOR_TRISC)
        volatile uint32_t* last_go = reinterpret_cast<volatile uint32_t*>(qsa);
        while (static_cast<int32_t>(*last_go - 1) < 0) {
            asm volatile("fence");
        }
#else
        pd_wait_ge(qsa, 1);
#endif
    }
    route(route_args);
#if defined(COMPILE_FOR_BRISC)
    if (restore != 0) {  // P_1's restore (the header)
        const uint32_t t0 = static_cast<uint32_t>(pd_clock());
        pd_store(restore, 0);  // the one-row QSA's GO word (qc_common.h QC_GO)
        for (uint32_t w = 0; w < 16; ++w) {
            pd_store(restore + P1_QC_ZERO + 4 * w, 0);
        }
        for (uint32_t w = 0; w < 512; ++w) {
            pd_store(restore + P1_QC_ONES + 4 * w, 0x3F803F80u);  // bf16 1.0, twice a word
        }
        for (uint32_t w = 0; w < 16; ++w) {
            pd_store(restore + P1_QC_UNIT + 4 * w, w == 0 ? 0x3F80u : 0u);  // bf16 1.0, then 31 zeros
        }
        pd_store(restore + P1_QC_STAMP + 4 * 14, t0);
        pd_store(restore + P1_QC_STAMP + 4 * 15, static_cast<uint32_t>(pd_clock()));
    }
#endif
}
