# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of mtp5.py (the R-row verify-and-commit logic) and of the GdnRowsHead block's generation.  No device: run with
``bin/offchip mtp py -m pytest -q -p no:cacheprovider $P/test_mtp5.py``."""

import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.persistent import mtp5

HERE = Path(__file__).resolve().parent
FUSED = HERE.parent / "ttnn" / "fused"


# ---------------------------------------------------------------------------------------------------------------- acceptance


@pytest.mark.parametrize("seed", range(40))
def test_accept_greedy_matches_production(seed):
    mtp_v2 = pytest.importorskip("models.demos.blackhole.qwen38_flash_next.ttnn.mtp_v2")
    rng = np.random.default_rng(seed)
    rows = int(rng.integers(2, 6))
    argmaxes = [int(x) for x in rng.integers(0, 4, rows)]
    drafts = [g if rng.random() < 0.6 else int(rng.integers(0, 4)) for g in argmaxes[:-1]]
    accepted, token = mtp5.accept_greedy(drafts, argmaxes)
    head = types.SimpleNamespace(argmaxes=tuple(argmaxes), accepted=accepted, next_token=token)
    decision = mtp_v2.decide_greedy([7, *drafts], head)  # raises unless production computes the same (a, t)
    assert (decision.accepted, decision.next_token) == (accepted, token)


def test_accept_greedy_cases():
    assert mtp5.accept_greedy([5, 6, 7, 8], [5, 6, 7, 8, 9]) == (4, 9)  # all kept: the bonus
    assert mtp5.accept_greedy([5, 6, 7, 8], [4, 6, 7, 8, 9]) == (0, 4)
    assert mtp5.accept_greedy([5, 6, 7, 8], [5, 6, 1, 8, 9]) == (2, 1)
    with pytest.raises(ValueError):
        mtp5.accept_greedy([1, 2], [1, 2])


def _distribution(rng, vocab, dtype):
    n = int(rng.integers(1, vocab + 1))
    tokens = rng.permutation(vocab)[:n].astype(np.int64)
    p = rng.random(n) ** 3
    p[rng.random(n) < 0.2] = 0.0
    if not p.sum() > 0:
        p[0] = 1.0
    return tokens, (p / p.sum()).astype(dtype)


@pytest.mark.parametrize("seed", range(60))
def test_point_mass_acceptance_matches_production(seed):
    ss = pytest.importorskip("models.demos.blackhole.qwen38_flash_next.ttnn.speculative_sampling")
    sampling = pytest.importorskip("models.demos.blackhole.qwen38_flash_next.ttnn.sampling")
    rng = np.random.default_rng(seed)
    dtype = np.float64 if seed % 2 else np.float32
    rows = int(rng.integers(2, 6))
    dists = [_distribution(rng, 6, dtype) for _ in range(rows)]
    drafts = [int(t[np.argmax(p)]) if rng.random() < 0.7 else int(rng.integers(0, 6)) for t, p in dists[:-1]]
    uniforms = [float(x) for x in rng.random(rows + 1)]

    def stream():
        it = iter(uniforms)
        return lambda: next(it)

    ours = mtp5.accept_point_mass(lambda j: mtp5.RowDistribution(*dists[j]), drafts, stream())
    try:
        theirs = ss.accept_point_mass(
            lambda j: sampling.Qwen38RowDistribution(torch.from_numpy(dists[j][0]), torch.from_numpy(dists[j][1])), drafts, stream())
    except ValueError:  # production refuses a row that names no mass without the draft; ours must refuse it too
        with pytest.raises(ValueError):
            mtp5.accept_point_mass(lambda j: mtp5.RowDistribution(*dists[j]), drafts, stream())
        return
    assert (ours.accepted, ours.token, ours.draws, ours.rejected) == (theirs.accepted, theirs.token, theirs.draws, theirs.resampled)
    assert ours.probabilities == pytest.approx(tuple(theirs.acceptance_probabilities))


@pytest.mark.parametrize("seed", range(30))
def test_inverse_cdf_matches_production(seed):
    sampling = pytest.importorskip("models.demos.blackhole.qwen38_flash_next.ttnn.sampling")
    rng = np.random.default_rng(seed)
    _, p = _distribution(rng, 9, np.float32)
    for u in list(rng.random(8)) + [0.0, 0.999999, float(np.cumsum(p)[0])]:
        assert mtp5.inverse_cdf(p, u) == sampling._inverse_cdf(torch.from_numpy(p), torch.tensor(u, dtype=torch.float32))


# ---------------------------------------------------------------------------------------------------------------- bookkeeping


@pytest.mark.parametrize("a", range(5))
def test_commit_bookkeeping(a):
    c = mtp5.commit(100, 5, [11, 12, 13, 14], a, 99)
    assert c.next_position == 100 + a + 1
    assert list(c.kept) == list(range(100, 101 + a)) and list(c.stale) == list(range(101 + a, 105))
    assert c.gdn_slot == a and c.conv_window == (a + 1, a + 4)
    assert c.emitted == (11, 12, 13, 14)[:a] + (99,)
    assert len(c.emitted) == a + 1 == c.next_position - 100  # one position a token


def test_commit_refuses():
    with pytest.raises(ValueError):
        mtp5.commit(0, 5, [1, 2, 3, 4], 5, 0)
    with pytest.raises(ValueError):
        mtp5.commit(0, 5, [1, 2, 3], 0, 0)


# ---------------------------------------------------------------------------------------------------------------- GDN


def _gdn_inputs(seed, pad=0.6):
    rng = np.random.default_rng(seed)
    f = np.float32
    proj = (rng.standard_normal((32, mtp5.PROJECTION_WIDTH)) * 0.6).astype(f)
    proj[8:] = (rng.standard_normal((24, mtp5.PROJECTION_WIDTH)) * pad).astype(f)  # padding rows past any R used here
    history = (rng.standard_normal((3, mtp5.QKV_WIDTH)) * 0.6).astype(f)
    taps = (rng.standard_normal((4, mtp5.QKV_WIDTH)) * 0.5).astype(f)
    dt_bias = (rng.random(mtp5.HEADS) * 2 - 1).astype(f)
    neg_exp_a = (-(rng.random(mtp5.HEADS) * 7.5 + 0.5)).astype(f)
    norm = (1 + rng.standard_normal(mtp5.HEAD_DIM) * 0.1).astype(f)
    state = (rng.standard_normal((mtp5.HEADS, 128, 128)) * 0.05).astype(f)
    return proj, history, taps, dt_bias, neg_exp_a, norm, state


@pytest.mark.parametrize("rows", [1, 2, 3, 5, 8])
def test_rows_tile_form_is_sequential(rows):
    """The kernel's tile form (whole-tile conv and norms, gates of every row at once, masked per-row recurrence) is R one-row steps."""

    args = _gdn_inputs(rows)
    prefix_t, gated_t = mtp5.gdn_rows_tile(*args, rows)
    prefix_s, gated_s = mtp5.gdn_rows_sequential(*args, rows)
    np.testing.assert_allclose(prefix_t, prefix_s, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(gated_t, gated_s, rtol=2e-4, atol=2e-5)


def test_padding_rows_do_not_leak():
    a = _gdn_inputs(3, pad=0.6)
    b = _gdn_inputs(3, pad=40.0)  # the same rows 0..7, wild padding rows
    pa, ga = mtp5.gdn_rows_tile(*a, 5)
    pb, gb = mtp5.gdn_rows_tile(*b, 5)
    assert np.array_equal(pa, pb) and np.array_equal(ga, gb)


@pytest.mark.parametrize("a", range(5))
def test_rollback_equals_rerun(a):
    """Pass 1 of 5 rows, accept a, commit (prefix slot a, window rows a+1..a+3), pass 2: equal to rows 0..a of pass 1 then pass 2's
    rows one at a time."""

    proj1, history, taps, dt_bias, neg_exp_a, norm, state = _gdn_inputs(10 + a)
    proj2 = _gdn_inputs(20 + a)[0]
    prefix1, _ = mtp5.gdn_rows_sequential(proj1, history, taps, dt_bias, neg_exp_a, norm, state, 5)
    s = mtp5.commit_state(prefix1, a)
    h = mtp5.commit_history(history, proj1[:5, : mtp5.QKV_WIDTH], a)
    prefix2, gated2 = mtp5.gdn_rows_sequential(proj2, h, taps, dt_bias, neg_exp_a, norm, s, 5)
    rows = np.concatenate([proj1[: a + 1], proj2[:5]])
    prefix_all, gated_all = mtp5.gdn_rows_sequential(rows, history, taps, dt_bias, neg_exp_a, norm, state, a + 6)
    assert np.array_equal(prefix2, prefix_all[a + 1 :]) and np.array_equal(gated2, gated_all[a + 1 :])


@pytest.mark.parametrize("a", [0, 2, 4])
def test_commit_window_matches_production_reference(a):
    """The commit's history window, in production's own arithmetic (gdn_rows_scan.reference_rows over gdn_step.reference_step, torch,
    bf16 rounding points): pass 2 from (prefix slot a, window rows a+1..a+3) equals one pass over rows 0..a of pass 1 then pass 2."""

    grs = pytest.importorskip("models.demos.blackhole.qwen38_flash_next.ttnn.fused.gdn_rows_scan")
    g = torch.Generator().manual_seed(31 + a)
    w, q = grs.PROJECTION_WIDTH, grs.QKV_WIDTH
    proj = [(torch.randn(32, w, generator=g) * 0.6).bfloat16() for _ in range(2)]
    history = torch.zeros(32, q).bfloat16()
    history[:3] = (torch.randn(3, q, generator=g) * 0.6).bfloat16()
    taps = [(torch.randn(q, generator=g) * 0.5).bfloat16() for _ in range(4)]
    dt_bias, neg_exp_a = torch.rand(12, generator=g) * 2 - 1, -(torch.rand(12, generator=g) * 7.5 + 0.5)
    norm = (1 + torch.randn(128, generator=g) * 0.1).bfloat16()
    state = torch.randn(12, 128, 128, generator=g) * 0.05
    prefix1, _ = grs.reference_rows(proj[0], history, taps, dt_bias, neg_exp_a, norm, state, 5)
    committed = torch.zeros(32, q).bfloat16()
    committed[:3] = torch.from_numpy(mtp5.commit_history(history.float().numpy(), proj[0][:5, :q].float().numpy(), a)).bfloat16()
    prefix2, gated2 = grs.reference_rows(proj[1], committed, taps, dt_bias, neg_exp_a, norm, prefix1[a], 5)
    joined = torch.cat([proj[0][: a + 1], proj[1][: 31 - a]])
    prefix_all, gated_all = grs.reference_rows(joined, history, taps, dt_bias, neg_exp_a, norm, state, a + 6)
    assert torch.equal(prefix2, prefix_all[a + 1 :]) and torch.equal(gated2, gated_all[a + 1 :])


def test_l1_of_the_rows_block():
    """GdnRowsHead's buffers a head core at R = 5 (the mock build prints the same): split 4 fits beside the route launch's L1 tensors
    (816 KB free, BUILDER-NOTES 2), a whole head a core does not."""

    grs = pytest.importorskip("models.demos.blackhole.qwen38_flash_next.ttnn.fused.gdn_rows_scan")
    tile = {grs.BF16: 2048, grs.FP32: 4096}

    def l1(rows, vbt):
        return sum(pages * tile[dtype] for _, dtype, pages in grs.cb_table(rows, vbt)) + 2 * 4 * vbt * 4096

    assert l1(5, 1) == 491520 and l1(5, 4) == 854016
    assert l1(5, 1) < 816 * 1024 < l1(5, 4)


# ---------------------------------------------------------------------------------------------------------------- the block


def test_gdn_rows_head_block_is_generated_from_gdn_rows_scan(tmp_path):
    """b1/unified_kernels/gdn_rows_head.hpp must be gen_gdn_rows_head.py's output for today's gdn_rows_scan kernels."""

    out = tmp_path / "gdn_rows_head.hpp"
    subprocess.run([sys.executable, str(HERE / "b1/tools/gen_gdn_rows_head.py"), str(FUSED / "gdn_rows_scan/kernels"), str(out)],
                   check=True, capture_output=True)
    assert out.read_text() == (HERE / "b1/unified_kernels/gdn_rows_head.hpp").read_text(), "rerun b1/tools/gen_gdn_rows_head.py"


@pytest.mark.parametrize("edit", [("reader.cpp", "const uint32_t items = get_arg_val<uint32_t>(arg++);",
                                   "const uint32_t items = get_arg_val<uint32_t>(arg++);\n    const uint32_t extra = get_arg_val<uint32_t>(arg++);"),
                                  ("writer.cpp", "get_semaphore(0)", "get_semaphore(1)"),
                                  ("compute.cpp", "ALWI void gated_norm() {", "ALWI void gated_norm2() {\n}\nALWI void gated_norm() {"),
                                  ("compute.cpp", "constexpr uint32_t F_ONE", "constexpr uint32_t F_TWO = 2;\nconstexpr uint32_t F_ONE")])
def test_generator_refuses_what_it_cannot_parse(tmp_path, edit):
    kernels = tmp_path / "kernels"
    shutil.copytree(FUSED / "gdn_rows_scan/kernels", kernels)
    name, old, new = edit
    text = (kernels / name).read_text()
    assert text.count(old) == 1
    (kernels / name).write_text(text.replace(old, new))
    done = subprocess.run([sys.executable, str(HERE / "b1/tools/gen_gdn_rows_head.py"), str(kernels), str(tmp_path / "out.hpp")],
                          capture_output=True)
    assert done.returncode != 0


# ---------------------------------------------------------------------------------------------------------------- projection


def test_every_figure_is_marked():
    for name, f in mtp5.FIGURES.items():
        assert f.kind in ("measured", "estimated") and f.source, name


def test_tokens_from_histogram():
    # every pass keeps all four drafts: R rows give R tokens; none kept: one token whatever R
    assert [mtp5.tokens_from_histogram((0, 0, 0, 0, 7), r) for r in range(1, 6)] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert [mtp5.tokens_from_histogram((7, 0, 0, 0, 0), r) for r in range(1, 6)] == [1.0] * 5
    # five rows: the server's own tokens a pass, (drafts kept + passes) / passes
    for histogram in mtp5.ACCEPTANCE.values():
        passes, kept = sum(histogram), sum(a * c for a, c in enumerate(histogram))
        assert mtp5.tokens_from_histogram(histogram, 5) == pytest.approx((kept + passes) / passes)
        tokens = [mtp5.tokens_from_histogram(histogram, r) for r in range(1, 6)]
        assert tokens[0] == 1.0 and all(0 <= b - a <= 1 for a, b in zip(tokens, tokens[1:]))  # each row adds at most a token
        assert all(c - b <= b - a + 1e-12 for a, b, c in zip(tokens, tokens[1:], tokens[2:]))  # and no more than the row before
    with pytest.raises(ValueError):
        mtp5.tokens_from_histogram((1, 1, 1, 1, 1), 6)
    assert sum(sum(h) for h in mtp5.ACCEPTANCE.values()) == 18296


def test_project_measured():
    for workload in mtp5.ACCEPTANCE:
        one = mtp5.project_measured(1, workload)
        assert one["tokens"] == 1.0 and one["speedup"] == 1.0 and one["per_token"] == mtp5.FIGURES_NOW["step_1row"].value
        for rows in range(2, 6):
            p, base = mtp5.project_measured(rows, workload), mtp5.project(rows, "greedy", mtp5.FIGURES_NOW)
            assert p["round"] == base["round"]  # the same round; only the tokens are measured
            assert p["per_token"] == pytest.approx(p["round"] / p["tokens"])
    assert set(mtp5.FIGURES_NOW) >= set(mtp5.FIGURES) and set(mtp5.FIGURES_HEAD_TUNED) == set(mtp5.FIGURES_NOW)
    # a figure for R rows is used as it is; without one the heads are a line between one and five rows
    fig = dict(mtp5.FIGURES_NOW)
    measured = mtp5.project(3, "greedy", fig)["round"]
    del fig["gdn_head_wait_3row"]
    line = mtp5.project(3, "greedy", fig)["round"]
    want = 36 * (80.5 - (23.5 + (90.6 - 23.5) / 2)) / 1000
    assert measured - line == pytest.approx(want)
    for rows in range(2, 6):  # fewer microseconds a row in the heads: a shorter round at every R
        assert mtp5.project(rows, "greedy", mtp5.FIGURES_HEAD_TUNED)["round"] < mtp5.project(rows, "greedy", mtp5.FIGURES_NOW)["round"]
    assert "tool calls" in mtp5.table_measured() and mtp5.table_measured().count("\n") == len(mtp5.ACCEPTANCE) + 1


def test_projection_shape():
    one = mtp5.project(1)
    assert one["per_token"] == mtp5.FIGURES["step_1row"].value
    five = mtp5.project(5)
    assert five["tokens"] == pytest.approx(2.06, abs=1e-6)  # alpha fitted to production's tokens a pass
    assert mtp5.project(5, "sampled")["tokens"] == pytest.approx(1.88, abs=1e-6)
    rounds = [mtp5.project(r)["round"] for r in range(1, 6)]
    assert rounds == sorted(rounds)
    assert five["break_even_round"] == pytest.approx(2.06 * 10.159)
