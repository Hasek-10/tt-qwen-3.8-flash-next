// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_rows, the streamer cores and (with the split) set B's: the QsaRowsStreamer block alone (b1/unified_kernels/qsa_rows.hpp),
// from runtime argument 0 on each RISC.  Named CT args: qr_rows (R), qr_set (0 the streamers, 1 set B) and qr_split (1 or 2)
// on every RISC, f_cb and f_ring (NCRISC), qr_k_cb, qr_in_cb (NCRISC), qr_out_cb, qr_done_sem0, qr_done_sem1, qr_batch, qr_agg,
// qr_agg_sem and qr_union (BRISC), and the eleven buffers (TRISC).  Defines: FRONT, STEP; with QR_ROW_TILE (op.py: cuts &
// CUT_ROWTILE at R > 1, the streamers) rows in one tile and its named CT args, qr_out8_cb (BRISC), qr_act8_cb and qr_out8_cb
// (TRISC); with QR_HEADS (op.py: cuts & CUT_HEADS, both sets) the attention's heads in one tile and its named CT args, qr_hu_cb
// (NCRISC), qr_ao8_cb (BRISC), qr_hu_cb, qr_e8_cb and qr_ao8_cb (TRISC), after the row tile's (0 without QR_ROW_TILE); with
// QR_SCUTS (op.py: cuts & (CUT_KEYS | CUT_ATOMIC), the streamers) the BRISC's word qr_scuts after both (0 for an absent one).
// Without any of them the instantiation is the one before the switches, argument for argument.
#include "../../../unified_kernels/qsa_rows.hpp"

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
#if defined(COMPILE_FOR_NCRISC)
    using CT = blk::QsaRowsStreamer::ReaderCTArgs<CTA("qr_k_cb"), CTA("qr_in_cb"), CTA("f_cb"), CTA("f_ring"), CTA("qr_rows"), CTA("qr_set"),
                                                  CTA("qr_split") QR_HEADS_READER_ARGS>;
#elif defined(COMPILE_FOR_BRISC)
    using CT = blk::QsaRowsStreamer::WriterCTArgs<CTA("qr_out_cb"), CTA("qr_done_sem0"), CTA("qr_done_sem1"), CTA("qr_rows"), CTA("qr_set"),
                                                  CTA("qr_split"), CTA("qr_batch"), CTA("qr_agg"), CTA("qr_agg_sem"), CTA("qr_union")
                                                  QR_ROW_TILE_WRITER_ARGS QR_HEADS_WRITER_ARGS QR_SCUTS_WRITER_ARGS>;
#elif defined(COMPILE_FOR_TRISC)
    using CT = blk::QsaRowsStreamer::ComputeCTArgs<CTA("qr_k_cb"), CTA("qr_qi_cb"), CTA("qr_out_cb"), CTA("qr_in_cb"), CTA("qr_t_cb"), CTA("qr_q_cb"),
                                                   CTA("qr_e_cb"), CTA("qr_ones_cb"), CTA("qr_mask_cb"), CTA("f_cb"), CTA("qr_act_cb"), CTA("qr_rows"),
                                                   CTA("qr_set"), CTA("qr_split") QR_ROW_TILE_COMPUTE_ARGS QR_HEADS_COMPUTE_ARGS>;
#endif
    blk::QsaRowsStreamer::Op<CT, true> streamer;
    streamer(blk::Args{0});
}
