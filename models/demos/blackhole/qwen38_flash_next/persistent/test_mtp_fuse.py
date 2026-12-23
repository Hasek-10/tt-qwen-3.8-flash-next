# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""mtp_fuse's host model (stage D2).  No device: bin/offchip draft98 py -m pytest -q .../test_mtp_fuse.py"""

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import reference as ref


def toy(seed=0):
    g = np.random.default_rng(seed)
    w = ref.weights(1.0 + ref.bf16(g.normal(0, 0.1, ref.HIDDEN).astype(np.float32)), 1.0 + ref.bf16(g.normal(0, 0.1, (4, ref.HIDDEN)).astype(np.float32)),
                    ref.bf16(g.normal(0, 0.02, (ref.HIDDEN, ref.HIDDEN)).astype(np.float32)), ref.bf16(g.normal(0, 0.02, (ref.HIDDEN, ref.HIDDEN)).astype(np.float32)))
    e = ref.bf16(g.normal(0, 0.05, ref.HIDDEN).astype(np.float32))
    h = ref.bf16(g.normal(0, 3.0, (4, ref.HIDDEN)).astype(np.float32))
    return w, e, h


def rms_rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2) / np.mean(b**2)))


def test_bf16_rounds_to_nearest_even_and_keeps_bf16_values():
    one = np.float32(1.0)
    step = np.float32(2.0**-7)  # BF16 has 8 significant bits: the step at 1 is 2^-7
    assert ref.bf16(one + step / 4) == one and ref.bf16(one + 3 * step / 4) == one + step
    assert ref.bf16(one + step / 2) == one and ref.bf16(one + 3 * step / 2) == one + 2 * step  # ties to even
    x = ref.bf16(np.random.default_rng(1).normal(size=100).astype(np.float32))
    assert np.array_equal(ref.bf16(x), x) and not (x.view(np.uint32) & 0xFFFF).any()


def test_the_fusion_is_the_formula_in_float64_up_to_the_bf16_cuts():
    w, e, h = toy()
    e64, h64 = e.astype(np.float64), h.astype(np.float64)
    ne = e64 / np.sqrt(np.mean(e64**2) + 1e-6) * w["embedding_norm_scale"]
    nh = h64 / np.sqrt(np.mean(h64**2) + 1e-6) * w["hidden_norm_scale"]  # one statistic over the 10,240 values, not one a branch
    want = nh @ w["fc_hidden"].astype(np.float64) + (ne @ w["fc_embedding"].astype(np.float64))[None]
    assert rms_rel(ref.fuse(e, h, w, exact=True), want) < 1e-12
    got = ref.fuse(e, h, w)
    assert got.shape == (4, ref.HIDDEN) and got.dtype == np.float32 and np.array_equal(ref.bf16(got), got)
    assert rms_rel(ref.fuse(e, h, w, scaler="exact"), want) < 5e-3  # the BF16 cuts alone
    assert rms_rel(got, want) < 1e-2


def test_the_hidden_norm_is_over_all_four_branches():
    w, e, h = toy()
    h2 = h.copy()
    h2[3] *= 4.0  # a louder branch changes every branch's normalized row
    a, b = ref.normalize(h, w["hidden_norm_scale"]), ref.normalize(h2, w["hidden_norm_scale"])
    assert not np.array_equal(a[0], b[0])
    with pytest.raises(ValueError):
        ref.normalize(h, w["embedding_norm_scale"])


def test_chip_sums_group_the_last_axis_by_chip():
    x = np.zeros((4, ref.HIDDEN), np.float32)
    x[:, ref.LOCAL : 2 * ref.LOCAL] = 2.0
    assert ref.chip_sums(x).tolist() == [0.0, 4 * 4.0 * ref.LOCAL, 0.0, 0.0]
    assert ref.chip_sums(np.ones(ref.HIDDEN, np.float32)).tolist() == [ref.LOCAL] * 4


def test_rows_are_independent_and_equal_the_one_row_form():
    w, e, h = toy()
    _, e2, h2 = toy(5)
    rows = ref.fuse_rows([e, e2, e], [h, h2, h2], w)
    assert rows.shape == (3, 4, ref.HIDDEN)
    assert np.array_equal(rows[0], ref.fuse(e, h, w)) and np.array_equal(rows[1], ref.fuse(e2, h2, w)) and np.array_equal(rows[2], ref.fuse(e, h2, w))
    with pytest.raises(ValueError):
        ref.fuse_rows([e], [h, h2], w)


def test_bit_equal_counts_elements():
    a = np.array([1.0, 2.0, 3.0], np.float32)
    assert ref.bit_equal(a, a) == (3, 3) and ref.bit_equal(a, np.array([1.0, 2.5, 3.0], np.float32)) == (2, 3)
    assert ref.bit_equal(np.array([0.0], np.float32), np.array([-0.0], np.float32)) == (0, 1)
    with pytest.raises(ValueError):
        ref.bit_equal(a, a[:2])


def test_the_chain_scaler_is_the_truncated_bf16_reciprocal_and_makes_the_rows_larger():
    assert ref.bf16_truncated(1.0 / 2560).view(np.uint32) == 0x39CC0000 and 1.0 / ref.bf16_truncated(1.0 / 2560) == pytest.approx(2569.6, abs=0.5)
    assert ref.bf16_truncated(1.0 / 10240) == ref.bf16_truncated(1.0 / 2560) / 4
    w, e, h = toy()
    chain, exact = ref.normalize(h, w["hidden_norm_scale"]).astype(np.float64), ref.normalize(h, w["hidden_norm_scale"], scaler="exact").astype(np.float64)
    ratio = np.sqrt(np.mean(chain**2) / np.mean(exact**2))
    assert ratio == pytest.approx(np.sqrt((1.0 / 2560) / float(ref.bf16_truncated(1.0 / 2560))), rel=1e-3) and 1.0015 < ratio < 1.0025
    with pytest.raises(ValueError):
        ref.normalize(h, w["hidden_norm_scale"], scaler="rne")


# ---- the projection half as a launch of the lm_head op's kernels (b1/fused_ops/mtp_fuse/op.py)
def test_the_two_projections_plan_writes_every_output_tile_once():
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import reference as lm
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import op

    p = op.plan()
    assert p.pages == 2 * op.OUT // lm.TILE and len(p.chunks) == 2 and p.group == 1  # one tile a read, as the PLE's value weight (the same shape) is read
    assert all(g.real == 1 for _, _, groups in p.cores() for g in groups)  # no padded group
    written = {0: [], 1: []}
    for _, _, groups in p.cores():
        for g in groups:
            first = g.page - p.chunks[g.chunk].first_page
            written[g.chunk] += [first + o for o in range(p.group) if o < g.real]
    assert sorted(written[0]) == sorted(written[1]) == list(range(op.OUT // lm.TILE))


def test_the_streamers_partial_products_are_the_two_projections_of_the_model():
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import reference as lm
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import op

    g = np.random.default_rng(4)
    kt = 4
    p = op.plan(k_tiles=kt)
    row = ref.bf16(g.standard_normal(kt * lm.TILE).astype(np.float32))
    weights = [ref.bf16(g.standard_normal((kt * lm.TILE, op.OUT)).astype(np.float32) * 0.05) for _ in op.NAMES]
    got = lm.assemble(p, lm.streamer_logits(p, row, weights))
    want = np.concatenate([row.astype(np.float64) @ w.astype(np.float64) for w in weights])
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def test_fuse_proj_hands_the_lm_head_op_both_weights_and_one_output_a_weight(monkeypatch):
    import types

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import op as lm_op
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import op

    seen = {}

    def parts(mesh, geo, chunks, hidden, **kw):
        seen.update(kw, chunks=chunks, hidden=hidden)
        return types.SimpleNamespace(tensors=list(chunks) + [hidden] + list(kw["outputs"]))

    monkeypatch.setattr(lm_op, "parts", parts)
    act = types.SimpleNamespace(buffer_address=lambda: 4096)
    f = op.FuseProj("mesh", "geo", act, "E", "H", copy=lambda t, m, k, n: (t, k, n), row=lambda m, n: ("row", n, object()))
    p = f.parts("normalized")
    assert seen["chunks"] == [("E", 2560, 640), ("H", 2560, 640)] and seen["mode"] == "logits" and seen["columns"] == (640, 640) and seen["act"] == 4096
    assert seen["group"] == 1
    assert len(seen["outputs"]) == 2 and seen["outputs"][0] is not seen["outputs"][1] and p.tensors[2] == "normalized"
    with pytest.raises(RuntimeError):
        op.FuseProj("mesh", "geo", None, "E", "H", copy=lambda *a: a, row=lambda *a: a)


# ---- the device op (b1/fused_ops/mtp_fuse/op.py Fuse; its kernels in unified_kernels/mtp_fuse_*.hpp and mtp_fuse/kernels)
def test_the_ops_one_cut_is_the_eager_three_cuts_up_to_a_bf16_step():
    w, e, h = toy(5)
    eager, one = ref.fuse(e, h, w), ref.fuse(e, h, w, cuts="op")
    assert one.shape == eager.shape and np.array_equal(one, ref.bf16(one)) and not np.array_equal(one, eager)
    assert rms_rel(one, eager) < 4e-3 and rms_rel(one, ref.fuse(e, h, w, exact=True)) <= rms_rel(eager, ref.fuse(e, h, w, exact=True))
    with pytest.raises(ValueError):
        ref.fuse(e, h, w, cuts="none")


def test_the_fuse_plan_gives_every_output_tile_to_one_core_of_its_bank():
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import op

    plan = op.fuse_plan()
    assert [sum(w is not None for w in bank) for bank in plan] == [3, 3, 3, 3, 3, 3, 2, 0]
    assert sorted(w[0] for bank in plan for w in bank if w is not None) == list(range(20))
    assert all(w == (3 * b + r, r) for b, bank in enumerate(plan) for r, w in enumerate(bank) if w is not None)
    with pytest.raises(ValueError):
        op.fuse_plan(bank_tiles=2)  # 16 tiles of 20
    with pytest.raises(ValueError):
        op.fuse_plan(bank_tiles=8, readers=5)  # more column tiles in a bank than streamers


def test_a_streamers_arguments_are_the_lm_head_reader_and_writer_layouts_in_the_computes_order():
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import op

    rows = op.streamer_args(op.fuse_plan(), (0x1000, 0x2000), 0x9000, 3, (7, 8))
    assert len(rows) == 40 and sum(cp[0] for *_, cp, _ in rows) == 20
    b, r, rd, cp, wr = rows[5 * 2 + 1]  # bank 2, reader 1: output tile 7, column 1 of the bank shard
    assert (b, r, cp) == (2, 1, [1])
    assert rd == [2, 2, 0x1000, 1 | 3 << 16, 0x2000, 1 | 3 << 16]  # groups, bank, then fc_embedding's column tile, then fc_hidden's
    assert wr == [4, 0, 7, 8, 0, 0, 0x9000, 7 | 1 << 16, 0x9000, 27 | 1 << 16, 0x9000, 47 | 1 << 16, 0x9000, 67 | 1 << 16]  # branch b's tile n: page 20 b + n
    b, r, rd, cp, wr = rows[5 * 7]  # bank 7 holds none: a core with no group still counts DONE
    assert rd == [0, 7] and cp == [0] and wr == [0, 0, 7, 8, 0, 0]
    pages = sorted(w & 0xFFFF for *_, wr in rows for w in wr[7::2])
    assert pages == list(range(80))  # every page of the [1, 4, 1, 640] output once


def test_the_eager_form_writes_the_projected_embeddings_copies_and_then_the_branches_projections():
    from pathlib import Path

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import op

    once = op.streamer_args(op.fuse_plan(), (0x1000, 0x2000), 0x9000, 3, (7, 8))
    rows = op.streamer_args(op.fuse_plan(), (0x1000, 0x2000), 0x9000, 3, (7, 8), projected=0xA000)
    assert [(b, r, rd, cp) for b, r, rd, cp, _ in rows] == [(b, r, rd, cp) for b, r, rd, cp, _ in once]  # the reader and the compute's argument as before
    wr = rows[5 * 2 + 1][4]  # output tile 7
    pages = [7 | 1 << 16, 27 | 1 << 16, 47 | 1 << 16, 67 | 1 << 16]
    assert wr == [8, 0, 7, 8, 0, 0, *[w for page in pages for w in (0xA000, page)], *[w for page in pages for w in (0x9000, page)]]
    assert rows[5 * 7][4] == [0, 0, 7, 8, 0, 0]
    for address in (0x9000, 0xA000):  # every page of each [1, 4, 1, 640] tensor once
        assert sorted(wr[7 + 2 * g] & 0xFFFF for *_, wr in rows for g in range(wr[0]) if wr[6 + 2 * g] == address) == list(range(80))
    assert op.FORMS == ("once", "eager")
    with pytest.raises(ValueError):
        op.Fuse(None, None, [], [], form="twice")
    # the compute: with eager the embedding's sums are committed, packed a branch and released before the branches' sums start from a cleared DST;
    # each half is the cycle of the proven form (acquire, matmul_block sums, commit, wait, pack a branch, release), and no call is new
    text = (Path(op.__file__).resolve().parents[2] / "unified_kernels" / "mtp_fuse_streamer.hpp").read_text()
    body = " ".join(text[text.index("static void impl(const Args& a) {") :].split())
    cycle = "tile_regs_commit(); tile_regs_wait(); for (uint32_t b = 0; b < B; ++b) { cb_reserve_back(OUT_CB, 1); pack_tile(b, OUT_CB); cb_push_back(OUT_CB, 1); } tile_regs_release();"
    assert body.count(cycle) == 2 and body.count("tile_regs_acquire();") == 2 and body.count("if constexpr (CT::eager) {") == 1
    first, second = body.index("matmul_block(ACT_CB, F_CB, kt, 0, b, 0, 1, 1, 1);"), body.index("matmul_block(ACT_CB, F_CB, KT * (1 + b) + kt, 0, b, 0, 1, 1, 1);")
    assert first < body.index("if constexpr (CT::eager) {") < body.index(cycle) < body.index("tile_regs_acquire();", first) < second
    kernel = (op.KDIR / "mtp_fuse_streamer_kernel.cpp").read_text()
    assert 'CTA("mf_branches"), CTA("mf_eager")>' in kernel and "eager_ = 0>" in text


def test_the_buffer_layout_replays_one_address_a_buffer_at_the_highest_end_of_its_cores():
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import op

    a, b, c = (0, 0), (1, 0), (2, 0)
    offsets, end = op.buffer_layout([(100, [a, b, c]), (64, [a]), (10, [a, b]), (64, [c])])
    assert offsets == [0, 128, 192, 128] and end == {a: 202, b: 202, c: 192}  # 100 rounds up to 128; the shared third buffer clears a's second


def test_the_notes_lines_name_the_last_stamp_and_each_waits_count():
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import op

    notes = 0x4000
    w = np.zeros(op.NOTES_BYTES // 4, np.uint32)
    w[0:3] = [1000, 1100, 1250]  # stopped after "statistics sent"
    w[3] = 40  # an older launch's stamp: earlier than word 2
    w[16:20] = [5, 5 | 0x80000000, 15, 10 | 0x80000000]
    w[op.XS_STATS // 4], w[op.XS_ROWS // 4] = 10, 0
    raw = w.tobytes()
    read = lambda d, noc, address, n: raw[address - notes : address - notes + n]  # noqa: E731
    line, = op.notes_lines(read, [0], (1, 2), notes, mhz=[10.0])
    assert "last stamp 2 (statistics sent, 25.0 us after the start)" in line
    assert "the norm cores' statistics tiles 5/5; the peers' statistics tiles 10/15" in line and "statistics 10, rows 0" in line
    assert line.startswith("HANG mtp_fuse hub chip 0:")
    assert len(op.STAMPS) == 10 and len(op.WAITS) == 5
    hub = (__import__("pathlib").Path(op.__file__).resolve().parents[2] / "unified_kernels" / "mtp_fuse_hub.hpp").read_text()
    # a launch clears its stamps and wait words before its first stamp, and the clear stops short of the two cross-chip counts
    assert hub.index("for (uint32_t i = 1; i < NOTE_CLEAR; ++i)") < hub.index("stamp(notes, 0);") and "NOTE_CLEAR = 32;" in hub
    assert 4 * 32 <= min(op.XS_STATS, op.XS_ROWS) and op.XS_ROWS + 4 <= op.NOTES_BYTES and 16 + 2 * len(op.WAITS) <= 32


def _block(text: str, start: str, end: str) -> str:
    return " ".join(text[text.index(start) : text.index(end, text.index(start))].split())


def test_the_norm_kernels_bodies_are_the_working_kernels_they_are_copied_from():
    from pathlib import Path

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import op

    root = Path(op.__file__).resolve().parents[4] / "ttnn" / "fused"
    mine = op.NORM_KERNEL.read_text()
    fold = (root / "gr_fold" / "kernels" / "stats_norm_compute.cpp").read_text()
    # the statistics phase: gr_fold's (= gr_read's stats_compute.cpp), token for token
    assert _block(mine, "reconfig_data_format(c_res, c_res);", "res.pop_front(Wt);") == _block(fold, "reconfig_data_format(c_res, c_res);", "res.pop_front(Wt);")
    # the norm phase up to the unit row: gr_fold's (= rmsnorm_post_allgather_metal2.cpp), token for token
    assert _block(mine, "scaler.wait_front(1);", "recip.pop_front(1);") == _block(fold, "scaler.wait_front(1);", "recip.pop_front(1);")
    # the gamma stage is the eager op's FPU row broadcast, not the GR chain's SFPU product
    eager = (Path(op.__file__).resolve().parents[8] / "ttnn/cpp/ttnn/operations/normalization/rmsnorm_distributed/device/kernels/compute/rmsnorm_post_allgather_metal2.cpp").read_text()
    for call in ("mul_bcast_rows_init(", "mul_tiles_bcast_rows("):
        assert call in mine and call in eager and call not in fold
    assert "mul_binary_tile" not in mine and "mul_tiles_bcast_rows(c_unit, c_gamma, wtr, wt + wtr, wtr);" in mine
    assert "rsqrt_tile<false>(0);" in mine  # the eager default (legacy_rsqrt off)


def test_the_hub_never_sets_a_cross_chip_count_before_its_wait_and_the_streamer_compute_reads_no_flag():
    from pathlib import Path

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import op

    blocks = Path(op.__file__).resolve().parents[2] / "unified_kernels"
    hub = (blocks / "mtp_fuse_hub.hpp").read_text()
    code = "\n".join(line for line in hub.splitlines() if not line.lstrip().startswith("//"))
    brisc = code[code.index("static void impl(const Args& a) {") : code.index("#elif defined(COMPILE_FOR_NCRISC)")]
    for name in ("xs_stats", "xs_rows"):
        assert brisc.count(f"pd_store({name}, 0);") == (1 if name == "xs_stats" else 2)  # xs_rows: one in each of the two forms
        for at in [i for i in range(len(brisc)) if brisc.startswith(f"pd_store({name}, 0);", i)]:
            assert brisc.rfind(f"wait_note({name},", 0, at) > brisc.rfind("pd_store(", 0, at)  # the store right before a reset is not one; the wait is
    # the order of a launch: statistics out, the peers' in, the gates, the rows in, the second round, the feed, DONE
    order = ["wait_note(get_semaphore(CT::stats_sem)", "pd_store(nc, 1);", "wait_note(xs_stats,", "CT::gate_sem", "wait_note(get_semaphore(CT::rows_sem)",
             "pd_store(nc, 2);", "wait_note(xs_rows,"]
    at = [brisc.index(s) for s in order]
    assert at == sorted(at)
    feed = brisc[brisc.index("mc(a, img + r * ROW, act + r * ROW, ROW);") :]
    assert feed.index("noc_async_write_barrier();") < feed.index("CT::hold_sem") < feed.index("wait_note(get_semaphore(CT::done_sem), N")
    ncrisc = code[code.index("#elif defined(COMPILE_FOR_NCRISC)") : code.index("#elif defined(COMPILE_FOR_TRISC)")]
    assert ncrisc.index("pd_wait_ge(nc, 1);") < ncrisc.index("send_stats(") < ncrisc.index("pd_wait_ge(nc, 2);") < ncrisc.index("send_slot(")
    assert "pd_store(" not in ncrisc  # NCRISC sets nothing
    streamer = (blocks / "mtp_fuse_streamer.hpp").read_text()
    body = streamer[streamer.index("static void impl(const Args& a) {") :]
    assert "volatile" not in body and "wait_go" not in body and "fifo_rd_ptr" not in body  # it waits for the ring alone (three TRISC threads)
    assert body.count("matmul_block(") == 2 and "matmul_block(ACT_CB, F_CB, KT * (1 + b) + kt, 0, b, 0, 1, 1, 1);" in body
    kernel = (op.KDIR / "mtp_fuse_streamer_kernel.cpp").read_text()
    assert 'CTA("mf_hold_sem")' in kernel and "LmHeadStreamer::ReaderCTArgs" in kernel and "LmHeadStreamer::WriterCTArgs" in kernel
    lm = (blocks / "lm_head_streamer.hpp").read_text()
    assert "pd_wait_ge(get_semaphore(CT::hold_sem - 1), 1);" in lm  # the reader's hold, which the hub raises after the activation is acknowledged
    assert op.SEM["hold"] != op.SEM["done"] and len(set(op.SEM.values())) == len(op.SEM) and len(set(op.CB.values())) == len(op.CB)
