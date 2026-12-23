# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Off-chip tests of the spike (no device: run under ~/flash-next-persistent/bin/nodev):

  python -m pytest -q models/demos/blackhole/qwen38_flash_next/persistent/test_persistent.py

- the numpy bfp4 decoder equals ttnn's host decode on a real layer's expert weights, value for value;
- the strip layout covers every unit exactly once, balances banks, and the bank matrix rebuilds every weight tile;
- the CPU reference of the experts agrees with an fp64 recomputation and with the unit reassembly;
- the placement rule gives distinct cores, R per bank, none reserved."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.persistent import bfp, layout, reference_np

LAYER = int(os.environ.get("PD_LAYER", "2"))


@pytest.fixture(scope="module", autouse=True)
def clone_ttnn():
    from models.demos.blackhole.qwen38_flash_next.persistent.bench import require_clone_ttnn

    require_clone_ttnn()


@pytest.fixture(scope="module")
def real_mats():
    from models.demos.blackhole.qwen38_flash_next.persistent.bench import load_expert_mats

    return load_expert_mats(LAYER, [0, 1])


def test_bfp4_decoder_matches_ttnn(real_mats, tmp_path):
    import ttnn

    for key, m in real_mats.items():
        K, N = m.shape
        host = ttnn.from_torch(torch.from_numpy(m).reshape(1, 1, K, N), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
        theirs = ttnn.to_torch(host).float().numpy().reshape(K, N)
        path = tmp_path / "t.tensorbin"
        ttnn.dump_tensor(str(path), host)
        ours = bfp.untile(bfp.decode_bfp4_tiles(bfp.tensorbin_tile_blob(str(path), (K // 32) * (N // 32))), K // 32, N // 32)
        assert np.array_equal(ours, theirs), f"{key}: {np.sum(ours != theirs)} values differ"
        # and the quantisation is what bfp4 should be: a relative error of a few percent, not garbage
        rel = np.sqrt(np.mean((ours - m) ** 2)) / np.sqrt(np.mean(m**2))
        assert 0.01 < rel < 0.2, rel


def test_bfp4_requantisation_is_lossless(real_mats, tmp_path):
    """The bench uploads decoded tiles; ttnn's quantiser must give back the same values."""

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.persistent.bench import quantize_bfp4

    os.environ["PD_SCRATCH"] = str(tmp_path)
    dec = quantize_bfp4({("w2", 0): real_mats[("w2", 0)]})[("w2", 0)]
    again = ttnn.to_torch(
        ttnn.from_torch(torch.from_numpy(dec).reshape(1, 1, *dec.shape), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
    ).float().numpy().reshape(dec.shape)
    assert np.array_equal(dec, again)


def grid_banks(readers):
    primaries = [(0, 0), (0, 3), (0, 6), (0, 9), (10, 1), (10, 4), (10, 7), (10, 8)]
    return layout.place_streamers(primaries, readers, 11, 10, reserved=[(5, 9)])


@pytest.mark.parametrize("readers", [1, 2, 6, 10, 12])
def test_placement(readers):
    banks = grid_banks(readers)
    flat = [c for b in banks for c in b]
    assert all(len(b) == readers for b in banks)
    assert len(set(flat)) == len(flat)
    assert (5, 9) not in flat
    assert all(0 <= x < 11 and 0 <= y < 10 for x, y in flat)


@pytest.mark.parametrize("experts,readers,ch", [(1, 2, 1), (3, 6, 1), (4, 10, 2), (8, 12, 1)])
def test_layout_roundtrip(experts, readers, ch):
    rng = np.random.default_rng(0)
    mats = {}
    for e in range(experts):
        mats[("w01", e)] = rng.standard_normal((2560, 1280)).astype(np.float32)
        mats[("w2", e)] = rng.standard_normal((640, 2560)).astype(np.float32)
    units = layout.expert_units(experts)
    assert len(units) == 240 * experts
    banks = grid_banks(readers)
    per_core = layout.deal(units, banks)
    seen = sorted(u for us in per_core for u in us)
    assert seen == list(range(len(units)))
    counts = [len(us) for us in per_core]
    assert max(counts) - min(counts) <= 1
    matrix, info = layout.build_banks(units, per_core, banks, mats, ch)
    T = matrix.shape[1] // (8 * 32)
    tiles = matrix.reshape(32, 8, T, 32).transpose(1, 2, 0, 3)  # bank, t, 32, 32
    for j, (b, off, total) in enumerate(info):
        assert total % (ch * layout.KB) == 0
        for i, u in enumerate(per_core[j]):
            for k in range(layout.KB):
                assert np.array_equal(tiles[b, off + i * layout.KB + k], layout.tile_of(mats, units[u], k))
    per_bank = [sum(t for (b2, _, t) in info if b2 == b) for b in range(8)]
    assert max(per_bank) - min(per_bank) <= readers * ch * layout.KB


def test_reference_and_assembly():
    rng = np.random.default_rng(1)
    experts = 2
    dec = {}
    for e in range(experts):
        dec[("w01", e)] = (rng.standard_normal((2560, 1280)) * 0.02).astype(np.float32)
        dec[("w2", e)] = (rng.standard_normal((640, 2560)) * 0.02).astype(np.float32)
    x = reference_np.bf16(rng.standard_normal(2560).astype(np.float32))
    ref = reference_np.experts_reference(x, dec, experts)
    for e in range(experts):
        gu64 = x.astype(np.float64) @ dec[("w01", e)].astype(np.float64)
        assert np.allclose(ref["gu"][e], gu64, rtol=1e-4, atol=1e-4)
    # the device's partials, emulated exactly: per unit, x[k-chunk] @ W[k-chunk, n-tile]
    units = layout.expert_units(experts)
    banks = grid_banks(6)
    per_core = layout.deal(units, banks)
    unit_base, acc, rows = [], 0, []
    for us in per_core:
        unit_base.append(acc)
        for u in us:
            un = units[u]
            m = dec[(un.mat, un.expert)]
            a = x if un.mat == "w01" else ref["h_bf16"][un.expert]
            k = un.k0 * 32
            rows.append(a[k : k + layout.KB * 32] @ m[k : k + layout.KB * 32, un.n * 32 : (un.n + 1) * 32])
        acc += len(us)
    got = reference_np.assemble(units, per_core, unit_base, np.array(rows), experts)
    for e in range(experts):
        assert np.allclose(got["gu"][e], ref["gu"][e], rtol=1e-4, atol=1e-4)
        assert np.allclose(got["y"][e], ref["y"][e], rtol=1e-4, atol=1e-4)


def test_bf16_rounding():
    v = np.array([1.0, 1.00390625, 1.005859375, -3.14159, 0.0], dtype=np.float32)
    assert np.array_equal(reference_np.bf16(v), torch.from_numpy(v).bfloat16().float().numpy())


def test_expert_slicing_identity_real_weights(real_mats):
    """Sum over the four chips' hidden-unit slices == the whole expert (fp64), and the slices are whole tiles."""

    from models.demos.blackhole.qwen38_flash_next.persistent.bench import quantize_bfp4

    dec = quantize_bfp4(real_mats)
    rng = np.random.default_rng(3)
    for e in (0, 1):
        w01, w2 = dec[("w01", e)].astype(np.float64), dec[("w2", e)].astype(np.float64)
        x = reference_np.bf16(rng.standard_normal(2560).astype(np.float32)).astype(np.float64)
        gu = x @ w01
        full = (reference_np.silu(gu[:640]) * gu[640:]) @ w2
        parts = sum(reference_np.expert_slice_partial(x, w01, w2, c, round_h=False) for c in range(4))
        assert np.max(np.abs(parts - full)) <= 1e-12 * np.max(np.abs(full))
        for c in range(4):
            s01, s2 = reference_np.expert_slice(w01, w2, c)
            assert s01.shape == (2560, 320) and s2.shape == (160, 2560)
            assert (160 * c) % 32 == 0 and 160 % 32 == 0


def test_slice_quantisation_is_tile_local(real_mats, tmp_path):
    """bfp4 of a slice == the same region of bfp4 of the whole matrix: slicing by whole tiles changes no byte."""

    from models.demos.blackhole.qwen38_flash_next.persistent.bench import quantize_bfp4

    os.environ["PD_SCRATCH"] = str(tmp_path)
    w01 = real_mats[("w01", 0)]
    s01, _ = reference_np.expert_slice(w01, real_mats[("w2", 0)], 2)
    whole = quantize_bfp4({("a", 0): w01})[("a", 0)]
    part = quantize_bfp4({("a", 0): np.ascontiguousarray(s01)})[("a", 0)]
    ws, _ = reference_np.expert_slice(whole, np.zeros((640, 2560), np.float32), 2)
    assert np.array_equal(part, ws)


def test_router_split_sums_in_rank_order():
    rng = np.random.default_rng(5)
    rt = (rng.standard_normal((2560, 512)) * 0.02).astype(np.float32)
    h = reference_np.bf16(rng.standard_normal(2560).astype(np.float32))
    a, b = reference_np.router_chain_logits(h, rt), reference_np.router_split_logits(h, rt)
    exact = h.astype(np.float64) @ rt.astype(np.float64)
    assert np.max(np.abs(a - exact)) < 1e-4 and np.max(np.abs(b - exact)) < 1e-4
    assert np.array_equal(reference_np.router_split_logits(h, rt), b)  # deterministic: every chip sums alike


def test_uniform_emax():
    u = reference_np.uniform_max_chip_count(n_draws=100_000)
    assert abs(u.mean() - 4.18) < 0.03, u.mean()


@pytest.mark.parametrize("kind,n,r", [("q", 3, 5), ("q", 3, 10), ("e", 2, 5), ("e", 2, 10)])
def test_expert_major_layout(kind, n, r):
    """Every core holds an equal share of every expert, no unit wraps the ring, and the strips hold the right tiles."""

    cores_by_bank = [[(b, i) for i in range(r)] for b in range(8)]
    shapes = {"q": (("w01q", 2560, 320), ("w2q", 160, 2560)), "e": (("w01", 2560, 1280), ("w2", 640, 2560))}[kind]
    rng = np.random.default_rng(0)
    mats = {(m, e): rng.standard_normal((a, b)).astype(np.float32) for m, a, b in shapes for e in range(n)}
    units, per_core, share = layout.expert_major(kind, n, 8 * r)
    assert sorted(u for p in per_core for u in p) == list(range(len(units)))
    assert share == sum(a * b for _, a, b in shapes) // 1024 // (8 * r)
    ch = share if kind == "q" else share // 4
    matrix, info = layout.build_expert_major(units, per_core, share, n, cores_by_bank, mats, ch)
    T = matrix.shape[1] // 32 // 8
    banks = matrix.reshape(32, 8, T, 32).transpose(1, 2, 0, 3)
    seen = {k: np.full(v.shape, np.nan, np.float32) for k, v in mats.items()}
    for j, (bank, strips) in enumerate(info):
        layout.check_ring([units[u].tiles for u in per_core[j]], ch, 4)
        tiles = np.concatenate([banks[bank, o : o + c] for o, c in strips])
        i = 0
        for u in (units[k] for k in per_core[j]):
            for o in range(u.n_out):
                for k in range(u.kt):
                    seen[(u.mat, u.expert)][(u.k0 + k) * 32 : (u.k0 + k + 1) * 32, (u.n + o) * 32 : (u.n + o + 1) * 32] = tiles[i]
                    i += 1
    for k, v in mats.items():
        assert np.array_equal(seen[k], v), k


def test_check_ring_refuses_a_wrap():
    with pytest.raises(ValueError):
        layout.check_ring([20, 20, 20], 25, 2)


@pytest.mark.parametrize("pairs", [1, 2])
def test_fixed_plan(pairs):
    """Every fixed tile is streamed once, the banks are balanced, and every output has its own place on the hub."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

    plan = fl.fixed_plan(pairs)
    tiles = [sum(u.tiles for _, u, _, _ in p) for p in plan]
    assert sum(tiles) == pairs * (880 + 800) + 340 + 800 + 400
    banks = [sum(tiles[b * fl.R : (b + 1) * fl.R]) for b in range(fl.BANKS)]
    assert max(banks) - min(banks) <= 20
    assert all([q for q, *_ in p] == sorted(q for q, *_ in p) for p in plan)  # phases in consumption order
    for phase in range(2 * pairs + 2):
        places = [o for p in plan for q, _, offs, _ in p for o in offs if q == phase]
        assert len(places) == len(set(places))
    cells = [(u.mat, u.expert, u.k0 + k, u.n + o) for p in plan for _, u, _, _ in p for o in range(u.n_out) for k in range(u.kt)]
    assert len(cells) == len(set(cells)) == sum(tiles)


def test_hub_regions_do_not_overlap():
    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

    assert fl.HUB["KEPT_OFF"] - fl.HUB["XOUT_OFF"] >= 2 * fl.MAX_LAYERS * 8192
    assert fl.HUB_BYTES < 1_100_000 and all(v % 64 == 0 for v in fl.HUB.values())


# ------------------------------------------------------------------------------------------------ several rows a step


def _ids(kind: str, rows: int, rng) -> np.ndarray:
    if kind == "all shared":
        ten = rng.choice(512, 10, replace=False)
        return np.stack([rng.permutation(ten) for _ in range(rows)])
    if kind == "none shared":
        return rng.choice(512, 10 * rows, replace=False).reshape(rows, 10)
    pool = rng.choice(512, 18, replace=False)  # some shared
    return np.stack([rng.choice(pool, 10, replace=False) for _ in range(rows)])


@pytest.fixture(scope="module")
def kernel_code(tmp_path_factory):
    """The kernels' own ranking and union code, built for the host."""

    import ctypes
    import subprocess

    d = tmp_path_factory.mktemp("kernel_code")
    kernels = os.path.join(os.path.dirname(os.path.abspath(layout.__file__)), "kernels")
    (d / "k.cpp").write_text('''
#include "fl_rank.h"
#include "mr_union.h"
extern "C" unsigned merge(const unsigned* ids, unsigned rows, unsigned stride, unsigned* out) {
    unsigned seen[128];
    return mr_merge(reinterpret_cast<const uint32_t*>(ids), rows, stride, reinterpret_cast<volatile uint32_t*>(out), reinterpret_cast<uint32_t*>(seen));
}
extern "C" void rank(const unsigned* logits, unsigned part, unsigned* record, unsigned stamp) {
    // a record address is 32 bits on the device; here the part's record is ranked into a buffer below 4 GB or not at all
    static_assert(RANK_LEN * 4 + rank_len(4) == 512, "the ranges cover the logits");
    (void)logits; (void)part; (void)record; (void)stamp;
}
''')
    built = subprocess.run(["g++", "-O1", "-std=c++17", "-fpermissive", "-w", "-shared", "-fPIC", f"-I{kernels}", str(d / "k.cpp"), "-o", str(d / "k.so")], capture_output=True, text=True)
    if built.returncode:
        pytest.skip(f"no host compiler for the kernel code: {built.stderr[:300]}")
    return ctypes.CDLL(str(d / "k.so"))


@pytest.mark.parametrize("kind", ["all shared", "none shared", "some shared"])
@pytest.mark.parametrize("rows", [2, 3, 5])
def test_union_words(kind, rows, kernel_code):
    import ctypes

    from models.demos.blackhole.qwen38_flash_next.persistent import rows as mr

    rng = np.random.default_rng(rows)
    for _ in range(50):
        ids = _ids(kind, rows, rng)
        words = mr.union_words(ids)
        assert len(words) == len(np.unique(ids)) and all(w < 2**32 for w in words)
        assert len(words) == {"all shared": 10, "none shared": 10 * rows}.get(kind, len(words))
        for r in range(rows):  # every row finds each of its ten at its place, and nothing else
            assert {mr.place(w, r): w & 0x1FF for w in words if mr.place(w, r) is not None} == dict(enumerate(ids[r].tolist()))
        assert all(mr.place(w, r) is None for w in words for r in range(rows, 5))
        padded = np.full((rows, 16), 0xFFFFFFFF, np.uint32)
        padded[:, :10] = ids
        out = (ctypes.c_uint32 * 64)()
        n = kernel_code.merge(padded.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), rows, 16, out)
        assert n == out[0] == len(words) and list(out[1 : 1 + n]) == words  # hub 0's code, same words, same order


@pytest.mark.parametrize("rows", [2, 3, 5])
def test_union_merged_on_the_streamers(rows, kernel_code):
    """Stage S2's RR_UNION (b1/REDUCE.md): a streamer merges the rows' tens where each hub multicast its own (a row's ids words in
    its activation region, ACT_BYTES apart); the union is hub 0's, word for word."""

    import ctypes

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

    rng = np.random.default_rng(10 + rows)
    stride = fl.ACT_BYTES // 4
    for kind in ("all shared", "none shared", "some shared"):
        ids = _ids(kind, rows, rng)
        hub0 = np.full((rows, 16), 0xFFFFFFFF, np.uint32)
        hub0[:, :10] = ids
        regions = np.full((rows, stride), 0xDEADBEEF, np.uint32)
        at = fl.ACT["ACT_IDS"] // 4
        regions[:, at : at + 10] = ids
        a, b = (ctypes.c_uint32 * 64)(), (ctypes.c_uint32 * 64)()
        na = kernel_code.merge(hub0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), rows, 16, a)
        nb = kernel_code.merge(regions.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if at == 0 else
                               ctypes.cast(regions.ctypes.data + 4 * at, ctypes.POINTER(ctypes.c_uint32)), rows, stride, b)
        assert na == nb and list(a[: 1 + na]) == list(b[: 1 + nb])


@pytest.mark.parametrize("kind", ["all shared", "none shared", "some shared"])
def test_union_experts_equal_separate_rows(kind):
    """Each expert fetched once and applied by the words == every row computed alone."""

    from models.demos.blackhole.qwen38_flash_next.persistent import rows as mr

    rng = np.random.default_rng(1)
    ids = _ids(kind, 5, rng)
    w01 = {int(e): rng.standard_normal((64, 32)) for e in np.unique(ids)}
    w2 = {int(e): rng.standard_normal((16, 64)) for e in np.unique(ids)}
    h, scores = rng.standard_normal((5, 64)), rng.random((5, 10))
    y, fetched = mr.emulate_experts(h, ids, scores, w01, w2)
    silu = lambda v: v / (1 + np.exp(-v))
    for r in range(5):
        alone = sum(s * ((silu((h[r] @ w01[int(e)])[:16]) * (h[r] @ w01[int(e)])[16:]) @ w2[int(e)]) for e, s in zip(ids[r], scores[r]))
        assert np.allclose(y[r], alone, rtol=0, atol=1e-12 * np.abs(alone).max() + 1e-12)
    assert fetched == 2 * len(np.unique(ids)) == {"all shared": 20, "none shared": 100}.get(kind, fetched)


def test_union_of_captured_rows():
    """Real consecutive rows: unions fit the rings, and the merged words give every row its own experts back."""

    from models.demos.blackhole.qwen38_flash_next.persistent import rows as mr

    path = os.path.expanduser("~/flash-next-persistent/captures-attn/layer2.npz")
    if not os.path.exists(path):
        pytest.skip("no captured rows on this machine")
    ids = np.load(path)["indices"].reshape(-1, 10)
    for i in range(len(ids) - 4):
        words = mr.union_words(ids[i : i + 5])
        assert 10 <= len(words) <= 50
        for r in range(5):
            assert [next(w & 0x1FF for w in words if mr.place(w, r) == p) for p in range(10)] == ids[i + r].tolist()


@pytest.mark.parametrize("rows", [2, 3, 5])
@pytest.mark.parametrize("pairs", [1, 2])
def test_rows_outputs_have_their_own_places(rows, pairs):
    """Every output tile of every row lands in its own place, inside its region, and the raisers add up."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import rows as mr

    L = mr.act_layout(rows)
    plan = fl.fixed_plan(pairs, rows, mr.plan_act(L), mr.H_STRIDE)
    # the parts follow each other without overlap, rows side by side in whole tiles; GO and the union come after them
    at = 0
    for name, row_bytes in mr.ACT_PARTS.items():
        assert L[name] == at and row_bytes % 64 == 0
        at += rows * row_bytes
    assert L["MR_GO"] == at and L["MR_UNION"] >= at + 16 * rows and L["BYTES"] == L["MR_UNION"] + 256
    assert mr.ROW_BYTES == {"U_ROW": mr.ACT_PARTS["ACT_U"], "LR_ROW": mr.ACT_PARTS["ACT_LR"], "BLK_ROW": mr.ACT_PARTS["ACT_BLK"],
                            "H_ROW": mr.ACT_PARTS["ACT_H"], "HP_ROW": mr.ACT_PARTS["ACT_HP0"]} and mr.ACT_PARTS["ACT_HP1"] == mr.ACT_PARTS["ACT_HP0"]
    # every act tile a fixed unit reads lies inside row 0's share of its own phase's part
    part = {"grd0": "ACT_U", "grd1": "ACT_U", "gru0": "ACT_LR", "gru1": "ACT_LR", "rtr": "ACT_BLK", "shg": "ACT_H"}
    for p in plan:
        for q, u, _, _ in p:
            if u.mat in part:
                lo = L[part[u.mat]] // 64
                assert lo <= u.act_start and u.act_start + u.kt <= lo + mr.ACT_PARTS[part[u.mat]] // 64, (u.mat, u.act_start)
    shg = sorted({u.act_start for p in plan for q, u, _, _ in p if u.mat == "shg"})
    assert shg == [L["ACT_H"] // 64 + mr.H_STRIDE * c for c in range(4)]  # chip c's slice of block_in
    assert 11 * 5 <= 2 * mr.ACT_PARTS["ACT_HP0"] // 64  # h': ten experts' and the shared one's 5 tiles in two slabs
    assert all(u.n_out * rows <= 8 for p in plan for q, u, _, _ in p if q < 2 * pairs + 2)
    assert [sum(u.tiles for _, u, _, _ in p) for p in plan] == [sum(u.tiles for _, u, _, _ in p) for p in fl.fixed_plan(pairs)]
    fab, hub, raised = [], [], []
    for j, p in enumerate(plan):
        fixed, gu, y = mr.streamer_outputs(p, j, rows, pairs)
        for off, word in fixed:
            stride = word & ~0x3F
            (fab if word & 1 else hub).extend((r, off + r * stride) if word & 1 else (0, off) for r in (range(rows) if word & 1 else (0,)))
            raised.append((word >> 1) & 7)
        hub += [(0, gu + 640 * place) for place in range(10)]
        fab += [(r, y + r * fl.SIZES["X4_STRIDE"] + 128 * o) for o in (0, 1) for r in range(rows)]
    z = [o for _, o in hub if mr.HUB["Z_OFF"] <= o < mr.HUB["Z_OFF"] + 10240]
    assert len(z) == 80 * pairs and len(set(z)) == 80  # the pairs reuse z's region, one after the other
    rest = [o for _, o in hub if not mr.HUB["Z_OFF"] <= o < mr.HUB["Z_OFF"] + 10240]
    assert len(rest) == len(set(rest)) == 11 * 40
    places = [o for _, o in fab]
    assert len(places) == len(set(places)) == rows * (44 * pairs + 17 + 80)
    assert max(places) + 128 <= mr.FAB_BYTES and max(o for _, o in hub) + 128 <= mr.HUB_BYTES
    assert raised.count(mr.SEMS["GRD"] + 1) == raised.count(mr.SEMS["GRU"] + 1) == 40 * pairs


def test_rows_batches_fit_dest():
    from models.demos.blackhole.qwen38_flash_next.persistent import rows as mr

    for rows in (2, 3, 4, 5):
        b = mr.batches(rows)
        assert all(len(v) <= 8 for v in b) and [c for v in b for c in v] == [(o, r) for o in range(2) for r in range(rows)]
    assert len(mr.batches(4)) == 1 and len(mr.batches(5)) == 2


@pytest.mark.parametrize("rows", [2, 3, 5])
def test_pick_windows(rows):
    """The extreme pair really is the most and the least shared; the typical pair does not overlap."""

    from models.demos.blackhole.qwen38_flash_next.persistent import rows as mr

    rng = np.random.default_rng(rows)
    pool = rng.choice(512, 25, replace=False)
    ids = np.stack([rng.choice(pool if i < 25 else 512, 10, replace=False) for i in range(51)])
    (most, least), (a, b) = mr.pick_windows(ids, rows)
    size = lambda i: len(np.unique(ids[i : i + rows]))
    every = [size(i) for i in range(51 - rows + 1)]
    assert size(most) == min(every) and size(least) == max(every)
    assert abs(a - b) >= rows and all(0 <= i <= 51 - rows for i in (most, least, a, b))
    assert abs(size(a) - sorted(every)[len(every) // 2]) == 0


def test_per_window_timing():
    from models.demos.blackhole.qwen38_flash_next.persistent import rows as mr

    starts = np.cumsum([0] + [135_000 if i % 2 == 0 else 162_000 for i in range(199)]) + (1 << 32) - 5_000_000  # wraps
    even, odd = mr.per_window([(starts % (1 << 32)).reshape(-1, 1).tolist()], 1350.0)
    assert abs(even["median"] - 100.0) < 1e-6 and abs(odd["median"] - 120.0) < 1e-6


# The GDN head split (NOTES.md 25): placement, buffers and arguments, on this grid's geometry without a device.
def _split_geo(readers=5):
    from types import SimpleNamespace

    from models.demos.blackhole.qwen38_flash_next.persistent.bench import mock_noc_map

    streamers = {c for b in grid_banks(readers) for c in b}
    idle = [(x, y) for y in range(10) for x in range(11) if (x, y) not in streamers and (x, y) != (5, 9)]
    return SimpleNamespace(grid=(11, 10), idle=idle, noc=mock_noc_map((11, 10)))


@pytest.mark.parametrize("split", [2, 4])
def test_head_split_groups(split):
    from models.demos.blackhole.qwen38_flash_next.persistent import gdn_route

    geo = _split_geo()
    avoid = [geo.idle[len(geo.idle) // 2]]
    groups = gdn_route.head_groups(geo, split, avoid)
    flat = [c for g in groups for c in g]
    assert len(groups) == 12 and all(len(g) == split for g in groups)
    assert len(set(flat)) == len(flat) and set(flat) <= set(geo.idle) and not set(flat) & set(avoid)
    for g in groups:  # a rectangle, contiguous on the NoC, so one multicast reaches exactly the group
        xs, ys = sorted({x for x, _ in g}), sorted({y for _, y in g})
        assert len(xs) * len(ys) == split
        nx, ny = sorted({geo.noc[c][0] for c in g}), sorted({geo.noc[c][1] for c in g})
        assert nx == list(range(nx[0], nx[0] + len(nx))) and ny == list(range(ny[0], ny[0] + len(ny)))


@pytest.mark.parametrize("split", [1, 2, 4])
def test_head_split_buffers_and_args(split):
    from models.demos.blackhole.qwen38_flash_next.persistent import gdn_route
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs

    cbs = {i: (d, n) for i, d, n in gs.split_cbs(split)}
    assert [i for i, _, _ in gs.split_cbs(1)] == [i for i, _, _ in gs.CBS]
    for i in gs.STATE_SIZED:
        assert cbs[i][1] == 16 // split
    assert (gs.CB_OOWN in cbs) == (gs.CB_OG in cbs) == (split > 1)
    if split == 1:
        return
    assert cbs[gs.CB_OOWN][1] == 4 // split and cbs[gs.CB_OG][1] == 4
    geo = _split_geo()
    work, ranges = gs.split_placement(gdn_route.head_groups(geo, split), geo.noc)
    assert len(work) == 12 * split and len(ranges.ranges()) == 12
    senders = 0
    for core, items, group, gather in work:
        (lane, head, newest, part), = items
        assert lane == 0 and 0 <= part < split and newest == (part == 0) and group[0] == split - 1 and group[-1] == (part != 0)
        writer, compute = gs.split_args(split, items, gather)
        assert len(writer) == 4 + 2 * split + 3 and writer[-3:] == [0, head, part] and compute == [part * (4 // split)]
        rect, members = gather
        assert geo.noc[(core.x, core.y)] in members and len(members) == split
        senders += part == 0
    assert senders == 12
    with pytest.raises(ValueError):
        gs.split_cbs(3)


def test_packed_taps_match_the_readers_packed_rows():
    """gdn_step.pack_taps_rows puts, for every head and tap, tile t's row 0 at row 2t of tile 4 * head + tap, as the reader's
    read_packed does from the tap tiles (rows 0-1 of faces 0 and 1 to rows 2t, 2t + 1), and nothing else; and the q and k tiles are
    the head's group's (head // 3), the v tiles its own."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs

    torch.manual_seed(7)
    rows = [torch.randn(2560).to(torch.bfloat16) for _ in range(4)]
    packed = gs.pack_taps_rows(rows)
    assert packed.shape == (32, 48 * 32) and packed.dtype == torch.bfloat16
    assert gs.qkv_tile_ids(0) == [0, 1, 2, 3, 16, 17, 18, 19, 32, 33, 34, 35]
    assert gs.qkv_tile_ids(5) == [4, 5, 6, 7, 20, 21, 22, 23, 52, 53, 54, 55]
    seen = torch.zeros_like(packed, dtype=torch.bool)
    for head in range(12):
        for k in range(4):
            col = (4 * head + k) * 32
            for t, tile in enumerate(gs.qkv_tile_ids(head)):
                assert torch.equal(packed[2 * t, col:col + 32], rows[k][tile * 32:(tile + 1) * 32])
                seen[2 * t, col:col + 32] = True
    assert not packed[~seen].any()


def test_gdn_head_block_is_generated_from_gdn_step(tmp_path):
    """b1/unified_kernels/gdn_head.hpp must be gen_gdn_head.py's output for today's gdn_step kernels: a kernel edit without the
    regeneration leaves the fused launch running the old code (it happened with the row-only SiLU, NOTES 25b)."""
    import subprocess
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parent
    kernels = here.parent / "ttnn/fused/gdn_step/kernels"
    out = tmp_path / "gdn_head.hpp"
    subprocess.run([sys.executable, str(here / "b1/tools/gen_gdn_head.py"), str(kernels), str(out)], check=True, capture_output=True)
    assert out.read_text() == (here / "b1/unified_kernels/gdn_head.hpp").read_text(), "rerun b1/tools/gen_gdn_head.py"


def _route_work(args, tail: int, pre: int, uniform: bool = False):
    """The order in which RouteStreamer's compute (route_streamer.hpp impl, one step) takes its units: (GO value, word) pairs,
    decoded from its runtime args as the kernel decodes them with route_tail ``tail`` and route_pre ``pre``."""

    fixed, ph = 4, 7
    at = 3 + fixed + tail + pre
    work = []
    if pre:
        n = args[3 + fixed + tail]
        work += [(1, args[at + u]) for u in range(n)]
        at += n
    for p in range(fixed):
        n = args[3 + p]
        work += [(1 + p + pre, args[at + u]) for u in range(n)]
        at += n
    for k in range(tail):
        n = args[3 + fixed + k]
        work += [(ph + 1 + k + pre, args[at + u]) for u in range(n)]
        at += n
    return work


@pytest.mark.parametrize("kind", [(True, True, True), (True, False, True), (False, False, True)])
def test_uniform_gdn_layout_is_todays_work(kind):
    """OneShot.pieces(uniform=True): every GDN kind's streamer args, decoded as the kernel decodes them with route_tail 3, give
    each core today's units in today's order at today's GO values, and the writer today's outputs; each core's args fit the
    longest of the GDN kinds (uniform_caps), so every GDN layer's launch can be one program."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    region = dict.fromkeys(("X120", "X121", "X3", "X4", "Z", "GU", "OUTP"), 0)
    plans = {k: osh.launch_plan(*k) for k in [(True, True, True), (True, False, True), (False, False, True)]}
    tail, proj, pre = kind
    caps = {}
    for k, plan in plans.items():
        for j in range(fl.S):
            units, first, outs = osh.core_lists(plan, j, *k, region)
            c = (3 + osh.UNIFORM_COUNTS + 1 + len(first) + sum(len(u) for u in units), 5 + 2 * len(outs) + 1)
            caps[j] = tuple(max(x, y) for x, y in zip(caps.get(j, (0, 0)), c))
    for j in range(fl.S):
        units, first, outs = osh.core_lists(plans[kind], j, tail, proj, pre, region)
        words = [u.word for u in first] + [u.word for us in units for u in us]
        today = [1, 0, 0, *[len(u) for u in units], len(first), *words]
        uniform = [1, 0, 0, *osh.uniform_counts(units, tail, proj), len(first), *words]
        assert len(uniform) <= caps[j][0]
        uniform += [0] * (caps[j][0] - len(uniform))
        ct_tail = (3 if proj else 2) if tail else 0
        assert _route_work(uniform, 3, 1) == _route_work(today, ct_tail, 1)
        assert len(_route_work(today, ct_tail, 1)) == len(words)
        writer = [1, 0, 0, 0, len(outs), *[v for e in outs for v in e], 1234]
        assert len(writer) <= caps[j][1]
        n = writer[4]
        assert [tuple(writer[5 + 2 * i: 7 + 2 * i]) for i in range(n)] == outs and writer[5 + 2 * n] == 1234
        if not proj:  # with the tensor always present, no output may take the tensor path
            assert not any(word & 0x80000000 for _, word in outs)


def test_pieces_assigns_the_hub_counts_once():
    """OneShot.pieces builds the hub's DONE counts once and reads them for every rank's hub args after the streamers' loop: a
    per-streamer list under the same name (stage A did that) gave the hub a streamer's unit counts."""

    import ast
    import inspect
    import textwrap

    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    tree = ast.parse(textwrap.dedent(inspect.getsource(osh.OneShot.pieces)))
    stores = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "counts" and isinstance(n.ctx, ast.Store)]
    assert len(stores) == 1
def _route_work_rv(args):
    """``_route_work`` for RouteStreamer's rt_variant mode (route_tail 3, route_pre 1): the output projection's phase is the word
    after the counts, and the units start after it."""

    fixed, ph, tail = 4, 7, 3
    pre = args[3 + fixed + tail + 1]
    at = 3 + fixed + tail + 2
    work = []
    if pre:
        n = args[3 + fixed + tail]
        work += [(1, args[at + u]) for u in range(n)]
        at += n
    for p in range(fixed):
        n = args[3 + p]
        work += [(1 + p + pre, args[at + u]) for u in range(n)]
        at += n
    for k in range(tail):
        n = args[3 + fixed + k]
        work += [(ph + 1 + k + pre, args[at + u]) for u in range(n)]
        at += n
    return work


ALL_KINDS = [(True, True, True), (True, False, True), (False, False, True), (True, True, False), (False, False, False)]


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_uniform_all_layout_is_todays_work(kind):
    """OneShot.pieces(uniform="all") (layer_route: every layer's launch one program): every kind's streamer args, decoded as
    RouteStreamer's rt_variant mode decodes them, give each core today's units in today's order at today's GO values; each core's
    args fit the longest of all kinds."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    region = dict.fromkeys(("X120", "X121", "X3", "X4", "Z", "GU", "OUTP"), 0)
    plans = {k: osh.launch_plan(*k) for k in ALL_KINDS}
    caps = osh.uniform_caps(plans, fl.S, True)
    tail, proj, pre = kind
    for j in range(fl.S):
        units, first, outs = osh.core_lists(plans[kind], j, tail, proj, pre, region)
        words = [u.word for u in first] + [u.word for us in units for u in us]
        today = [1, 0, 0, *[len(u) for u in units], *([len(first)] if pre else []), *words]
        every = [1, 0, 0, *osh.uniform_counts(units, tail, proj), len(first), int(pre), *words]
        assert len(every) <= caps[j][0]
        every += [0] * (caps[j][0] - len(every))
        ct_tail = (3 if proj else 2) if tail else 0
        assert _route_work_rv(every) == _route_work(today, ct_tail, int(pre))
        assert len(_route_work(today, ct_tail, int(pre))) == len(words)
        writer = [1, 0, 0, 0, len(outs), *[v for e in outs for v in e], 1234]
        assert len(writer) <= caps[j][1]
        if not proj:
            assert not any(word & 0x80000000 for _, word in outs)


def test_layer_route_kernels_and_ids():
    """layer_route's ids are attention_route's with gdn_route's head ids, and they do not collide where they share cores."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.layer_route import op

    i = op.ids()
    route_sems = set(range(i.route_sem0, i.route_sem0 + 7))
    assert route_sems.isdisjoint({i.attention_sem0, i.attention_sem0 + 1, i.handoff, i.gdn_sem0, i.gdn_sem0 + 1, i.reads, i.prefetch, i.proj, i.gather})
    assert len({i.attention_sem0, i.attention_sem0 + 1, i.handoff, i.reads, i.prefetch}) == 5
    assert i.attention["F"] == i.route["F"]
    streamer_cbs = list(i.attention.values()) + [i.route["W"], i.route["ACT"], i.route["OUT"]]
    assert len(set(streamer_cbs)) == len(streamer_cbs)  # F once: the ring both blocks stream through
    for k in (op.STREAMER_KERNEL, op.HEAD_KERNEL, op.QSA_HUB_KERNEL):
        assert k.exists()


def test_skip_rout_rule():
    """--skip-rout: only a one-step launch with a tail step (the next launch reads the hubs' L1 copy) leaves the residual's DRAM
    copy alone; layer 0 (the PLE reads it) and the last layer (the mixer) always write it; off by default."""

    import types

    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    one = types.SimpleNamespace(skip_rout=False, t={l: {"tail": l in range(1, 47)} for l in range(48)})
    rule = lambda l, steps=1: osh.OneShot.rout_skipped(one, l, steps)
    assert not any(rule(l) for l in range(48))
    one.skip_rout = True
    assert [l for l in range(48) if not rule(l)] == [0, 47]
    assert not rule(4, 2)


def test_ple_full_row_install_and_dispatch():
    """--ple-full-row: install patches the PLE module's upload and validation and the fused PLE's body, the body takes the
    whole-row path only for the replicated tile, and uninstall restores all three."""

    pytest.importorskip("ttnn")
    import types

    from models.demos.blackhole.qwen38_flash_next.persistent import ple_row
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple as fple

    module = types.SimpleNamespace(mesh_device=None, mesh_contract=None)
    model = types.SimpleNamespace(layers=[types.SimpleNamespace(ple=None), types.SimpleNamespace(ple=module)])
    original = fple._body
    calls = []
    fple._body = lambda *a, **k: calls.append("today") or "today"
    try:
        row = ple_row.FullRow(model).install()
        assert callable(module._upload_embedding) and callable(module._validate_prepared_row)
        shard = types.SimpleNamespace(shape=(1, 1, 1, 640), layout="row", dtype=None)
        prepared = types.SimpleNamespace(embedding_sharded=shard)
        assert fple._body(module, None, prepared, None) == "today" and calls == ["today"]
        row.uninstall()
        assert "_upload_embedding" not in module.__dict__ and "_validate_prepared_row" not in module.__dict__
        assert fple._body(module, None, prepared, None) == "today"
    finally:
        fple._body = original


def test_lead_layout_is_the_tail_alone():
    """A lead launch (persistent/lead.py, OneShot.pieces(lead=True)): its streamer args, decoded as RouteStreamer's rt_variant mode
    decodes them with the lead bit (no experts, no shared down), give each core exactly the tail units of a launch with a tail and
    a projection (phases 5, 6 and 7), in the same order at the same GO values; its writer's outputs are that launch's tail outputs
    and nothing of the experts'; each core's args fit the union's caps."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    region = dict.fromkeys(("X120", "X121", "X3", "X4", "Z", "GU", "OUTP"), 0)
    plans = {k: osh.launch_plan(*k) for k in ALL_KINDS}
    caps = osh.uniform_caps(plans, fl.S, True)
    lead, full = osh.lead_plan(), osh.proj_plan()
    fixed, ph, tail = 4, 7, 3
    for j in range(fl.S):
        assert [e[0] for e in lead[j]] and all(e[0] in (5, 6, 7) for e in lead[j])
        assert [e[1].word for e in lead[j]] == [e[1].word for e in full[j] if e[0] >= 5]
        units, first, outs = osh.core_lists(lead, j, True, True, False, region, lead=True)
        assert not first and not any(units[:4])
        words = [u.word for us in units for u in us]
        args = [1, 0, 0, *osh.uniform_counts(units, True, True), 0, 2, *words]
        assert len(args) <= caps[j][0]
        word = args[3 + fixed + tail + 1]
        pre, is_lead = word & 1, bool(word & 2)
        assert is_lead and not pre
        at, work = 3 + fixed + tail + 2, []
        for p in range(fixed):
            assert args[3 + p] == 0
        for k in range(tail):
            n = args[3 + fixed + k]
            work += [(ph + 1 + k + pre, args[at + u]) for u in range(n)]
            at += n
        f_units, _, f_outs = osh.core_lists(full, j, True, True, False, region)
        assert work == [(ph + 1 + k, u.word) for k, us in enumerate(f_units[4:]) for u in us]
        own = len(f_outs) - len(outs)
        assert outs == f_outs[own:]
        assert own == sum(1 for e in full[j] if e[0] in (0, 1, 2) for _ in e[2]) + 1 + fl.N_SEL + 2
        assert [w & 0xF for _, w in outs if w & 0xF] == [1, 2, 6]  # the tail's DONE 0, DONE 1, the projection's DONE 5
        assert sum(e[1].tiles for e in lead[j]) == sum(e[1].tiles for e in full[j] if e[0] >= 5)
        writer = [1, 0, 0, 0, len(outs), *[v for e in outs for v in e], 1234]
        assert len(writer) <= caps[j][1]


def test_lead_layers_and_union_refusal():
    """The leading layers are the GDN layers whose launch before runs no tail (0 and 1 with --tail), and the union refuses a
    lead launch before it has seen a GDN launch (it takes the heads' and the route hub's shape from one)."""

    import types

    from models.demos.blackhole.qwen38_flash_next.persistent import lead
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.layer_route import op

    gdn = {l for l in range(48) if l % 4 != 3}
    assert lead.lead_layers(48, set(range(1, 47)), gdn) == [0, 1]
    assert lead.lead_layers(48, set(), gdn) == sorted(gdn)
    with pytest.raises(RuntimeError, match="GDN launch first"):
        op.Union.program(types.SimpleNamespace(heads=None, h=None), None, lead=True)
    with pytest.raises(ValueError, match="no attention parts"):
        op.Union.program(types.SimpleNamespace(heads=1, h=1), None, a=1, lead=True)
    # a route-only launch (today's attention before it) is refused the same two ways
    with pytest.raises(RuntimeError, match="GDN launch first"):
        op.Union.program(types.SimpleNamespace(heads=None, h=None), None, route_only=True)
    with pytest.raises(ValueError, match="no attention parts"):
        op.Union.program(types.SimpleNamespace(heads=1, h=1), None, g=1, route_only=True)


@pytest.mark.parametrize("helpers", [0, 25, 40])
@pytest.mark.parametrize("kind", ALL_KINDS)
def test_helper_plans_are_the_same_work(kind, helpers):
    """``launch_plan`` with helper cores holds the same units with the same outputs as without, each once: the helpers (after
    the streamers) take units of the two projections alone, the streamers keep everything else, and with 40 helpers no core
    multiplies more than two of the fused projection's output tiles or more than one of the output projection's."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    key = lambda e: (e[0], repr(e[1]), tuple(map(tuple, e[2])), e[3])
    base, plan = osh.launch_plan(*kind), osh.launch_plan(*kind, helpers=helpers)
    assert len(plan) == fl.S + helpers and len(osh.core_banks(helpers)) == len(plan)
    assert sorted(key(e) for p in plan for e in p) == sorted(key(e) for p in base for e in p)
    for j in range(fl.S):
        assert [key(e) for e in plan[j] if e[0] not in (-1, 7)] == [key(e) for e in base[j] if e[0] not in (-1, 7)]
        assert [e[0] for e in plan[j]] == sorted(e[0] for e in plan[j])  # consumed in the strip's order
    for p in plan[fl.S :]:
        assert {e[0] for e in p} <= {-1, 7} and [e[0] for e in p] == sorted(e[0] for e in p)
    if helpers == 0:
        assert [[key(e) for e in p] for p in plan] == [[key(e) for e in p] for p in base]
    if helpers == 40:
        assert max(sum(e[0] == 7 for e in p) for p in plan) == (2 if kind[1] else 0)
        assert max(sum(e[0] == -1 for e in p) for p in plan) == (1 if kind[2] else 0)

        def spread(pl, banks):
            tiles = [0] * fl.BANKS
            for j, b in enumerate(banks):
                tiles[b] += sum(e[1].tiles for e in pl[j])
            return max(tiles) - min(tiles)

        # the banks stay as level as they were: one projection unit at most on top of the streamers' own spread
        assert spread(plan, osh.core_banks(helpers)) <= spread(base, osh.core_banks()) + 80


def test_helper_core_lists():
    """A helper core's arguments in a GDN launch with both projections: no unit in the step's own or the tail read's phases, its
    output projection's unit first (GO 1) and its fused-projection units last (GO PH + 3 + 1), decoded as RouteStreamer's
    rt_variant decodes them with the lead bit; its writer's outputs are those units' alone, the last of each phase raising that
    phase's DONE counter; the arguments fit the caps computed for every core."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    helpers = 40
    region = dict.fromkeys(("X120", "X121", "X3", "X4", "Z", "GU", "OUTP"), 0)
    plans = {k: osh.launch_plan(*k, helpers=helpers) for k in ALL_KINDS}
    caps = osh.uniform_caps(plans, fl.S + helpers, True)
    assert len(caps) == fl.S + helpers
    plan = plans[(True, True, True)]
    pages = []
    for j in range(fl.S + helpers):
        units, first, outs = osh.core_lists(plan, j, True, True, True, region)
        pages += [o for o, w in outs if w & 0x80000000]
        if j < fl.S:
            continue
        assert not any(units[:6]) and len(first) == 1 and 1 <= len(units[6]) <= 2
        args = [1, 0, 0, *osh.uniform_counts(units, True, True), len(first), 1 | 2, *[u.word for u in first], *[u.word for us in units for u in us]]
        assert len(args) <= caps[j][0] and 5 + 2 * len(outs) + 1 <= caps[j][1]
        assert _route_work_rv([*args[:11], args[11] & 1, *args[12:]]) == [(1, first[0].word)] + [(7 + 3 + 1, u.word) for u in units[6]]
        assert [w & 0xF for _, w in outs] == [7] + [0] * (len(units[6]) - 1) + [6]
        assert [bool(w & 0x80000000) for _, w in outs] == [False] + [True] * len(units[6])
    assert sorted(pages) == list(range(osh.PROJ_TILES))
    # the hub's DONE counts follow the plan: the cores that raise each projection's counter
    assert len({j for j, p in enumerate(plan) if any(e[0] == 7 for e in p)}) == fl.S + helpers
    assert len({j for j, p in enumerate(plan) if any(e[0] == -1 for e in p)}) == 2 * fl.S


def test_fixed_banks_places_each_cores_strip_in_its_bank(monkeypatch):
    """``fixed_banks`` with the cores' banks: every core's tiles lie in its bank at its offset, in the plan's order, and the
    default (the streamers alone) is what naming their banks gives."""

    import types

    import numpy as np

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    monkeypatch.setattr(fl.layout, "tile_of", lambda mats, u, i: np.full((32, 32), u.tag * 16 + i, np.float32))
    w = types.SimpleNamespace(fixed=lambda chip: {})
    unit = lambda j, k: (0, types.SimpleNamespace(tiles=1 + (j + k) % 3, tag=4 * j + k), [], 0)
    for helpers in (0, 6):
        plan = [[unit(j, k) for k in range(1 + j % 2)] for j in range(fl.S + helpers)]
        banks = osh.core_banks(helpers)
        out, info, T = fl.fixed_banks(w, plan, banks)
        grid = out.reshape(fl.RING, 32, fl.BANKS, T, 32)
        filled = [0] * fl.BANKS
        for j, p in enumerate(plan):
            assert info[j] == (filled[banks[j]], sum(e[1].tiles for e in p))
            t = info[j][0]
            for _, u, _, _ in p:
                for i in range(u.tiles):
                    assert (grid[:, :, banks[j], t, :] == u.tag * 16 + i).all()
                    t += 1
            filled[banks[j]] = t
        assert T == max(filled)
        if helpers == 0:
            out0, info0, T0 = fl.fixed_banks(w, plan)
            assert info0 == info and T0 == T and (out0 == out).all()
    with pytest.raises(ValueError):
        fl.fixed_banks(w, [[] for _ in range(fl.S + 1)])


def test_split_links_give_each_sender_channel_one_owner():
    """layer_route's split links: a hub's backward sender takes the other hub's fabric link, and each of the four (link,
    direction) sender channels still has one hub (a link's worker sender channel is one per direction)."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.layer_route import op

    assert set(op.BACKWARD_LINKS) == set(op.LINKS) == {"route", "attention"}
    assert all(op.BACKWARD_LINKS[n] != op.LINKS[n] for n in op.LINKS)
    owners = [(op.LINKS[n], "forward") for n in op.LINKS] + [(op.BACKWARD_LINKS[n], "backward") for n in op.LINKS]
    assert len(set(owners)) == 4 and {l for l, _ in owners} == {0, 1}



def test_full_row_upload_follows_projection_hook(monkeypatch):
    import types

    ttnn = pytest.importorskip("ttnn")
    torch = pytest.importorskip("torch")
    from models.demos.blackhole.qwen38_flash_next.persistent import ple_row

    module = types.SimpleNamespace(mesh_device=None, mesh_contract=None)
    row = ple_row.FullRow(types.SimpleNamespace(layers=[types.SimpleNamespace(ple=module)])).install()
    try:
        monkeypatch.setattr(ttnn, "ShardTensor2dMesh", lambda *args, **kwargs: None)
        monkeypatch.setattr(ttnn, "from_torch", lambda data, **kwargs: kwargs["memory_config"])
        monkeypatch.setattr(module, "_validate_prepared_row", lambda *args, **kwargs: None)
        embedding = torch.zeros((1, 1, 2560), dtype=torch.bfloat16)
        for hook, expected in ((None, ttnn.DRAM_MEMORY_CONFIG), (object(), ttnn.L1_MEMORY_CONFIG)):
            monkeypatch.setattr(ple_row, "PROJECT", hook)
            assert module._upload_embedding(embedding) == expected
    finally:
        row.uninstall()


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_first_gate_slab_signal(kind):
    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    region = dict.fromkeys(("X120", "X121", "X3", "X4", "Z", "GU", "OUTP"), 0)
    plan = osh.launch_plan(*kind)
    for j in range(fl.S):
        old = osh.core_lists(plan, j, *kind, region)[2]
        new = osh.core_lists(plan, j, *kind, region, early_gu=True)[2]
        n, kc = divmod(j, 4)
        changed = [(a, b) for a, b in zip(old, new) if a != b]
        off = fl.gu_offset(kc, n, 6)
        assert len(old) == len(new) and changed == [((off, 0), (off, 3))]
        assert new.index((off, 3)) < new.index((fl.gu_offset(kc, n, 9), 4))
        assert 6 * 160 < 1024 <= 7 * 160
