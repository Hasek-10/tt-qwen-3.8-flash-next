# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Off-chip tests of the lm_head op (b1/fused_ops/lm_head): no device, run through bin/offchip.

  bin/offchip LANE py -m pytest -q models/demos/blackhole/qwen38_flash_next/persistent/test_lm_head.py -p no:cacheprovider

- the split covers every logits tile of a chip once, keeps each group inside one chunk and one bank, gives every core rising
  pages, and balances the banks;
- the readers' byte offsets fetch exactly the group's tiles from today's bank-shard layout;
- the plan's per-core partial logits, assembled, equal the full matvec;
- a core's top-k insertion, the hub's merge of 40 lists and the merge of the four shards equal a sort under greedy_tail's
  order (value descending, -0.0 = +0.0, id ascending), on data full of ties; the token is today's greedy rule;
- the token row and candidate row have today's formats;
- the kernels' scratch offsets agree with what op.py allocates;
- with today's cached bf8 chunk weights and a real run's hidden states: the numpy bf8 decoder and tile order reproduce today's
  logits (skipped when the cache or the run is absent)."""

from __future__ import annotations

import glob
import os
import re
from pathlib import Path

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import reference as ref

HERE = Path(__file__).resolve().parent
OP_DIR = HERE / "b1" / "fused_ops" / "lm_head"
BLOCKS = HERE / "b1" / "unified_kernels"
PD = Path(os.environ.get("PD", "/home/ttuser/flash-next-persistent"))
NPZ = Path(os.environ.get("LM_HEAD_NPZ", PD / "runs" / "full-qsa51c-20261218T184115Z" / "hybrid.npz"))


def today_plan(workers=1):
    return ref.plan(ref.chunks_of(workers=workers))


# ------------------------------------------------------------------------------------------------------------------- split


@pytest.mark.parametrize("workers", [1, 2])
def test_split_covers_every_page_once(workers):
    p = today_plan(workers)
    assert [c.bank_tiles for c in p.chunks] == [32] * 5 + [28] * 3
    assert p.group == 4 and p.pages == ref.PAGES == 1940
    seen = np.zeros(p.pages, dtype=int)
    for b, r, groups in p.cores():
        pages = []
        for g in groups:
            c = p.chunks[g.chunk]
            assert g.bank == b
            assert 0 <= g.n0 and g.n0 + p.group <= c.bank_tiles, "a group leaves its chunk's bank shard"
            assert g.page == c.first_page + b * c.bank_tiles + g.n0
            for o in range(g.real):
                seen[g.page + o] += 1
                pages.append(g.page + o)
            assert all(g.page + o >= p.pages or g.page + o >= c.first_page + c.tiles for o in range(g.real, p.group))
        assert pages == sorted(pages), f"core ({b}, {r}): pages must rise (the top-k's tie rule)"
    assert np.all(seen == 1)


def test_split_balance():
    p = today_plan()
    counts = [len(p.work[b][r]) for b in range(p.banks) for r in range(p.readers)]
    assert sum(counts) == 485 and max(counts) == 13 and min(counts) == 11
    assert [sum(len(p.work[b][r]) for r in range(p.readers)) for b in range(p.banks)] == [61] * 7 + [58]
    # every byte a chip streams: 1,940 tiles x 80 K rows x 1,088 bytes, the busiest bank 61 groups of 4 x 80 tiles
    assert sum(p.bank_bytes(b) for b in range(p.banks)) == 1940 * 80 * 1088
    assert max(p.bank_bytes(b) for b in range(p.banks)) == 61 * 4 * 80 * 1088


def test_group_falls_back_when_shards_are_odd():
    chunks = ref.chunks_of(shard_tiles=[35] * 5 + [35] * 3)  # five readers a bank would pad 8192 columns to 35 tiles a bank
    p = ref.plan(chunks)
    assert p.group == 1  # 35 = 5 x 7: no group of 2 to 4 divides it
    seen = np.zeros(p.pages, dtype=int)
    for _, _, groups in p.cores():
        for g in groups:
            seen[g.page : g.page + g.real] += 1
    assert np.all(seen == 1)


def test_reads_fetch_the_group_tiles():
    rng = np.random.default_rng(3)
    k = 4 * ref.TILE  # four K rows: the layout is the same for eighty
    chunk = ref.Chunk(tiles=220, bank_tiles=28, first_page=0)
    w = rng.standard_normal((k, 220 * ref.TILE)).astype(np.float32)
    shards = ref.bank_shards(w, chunk)
    flat = shards.reshape(ref.BANKS, -1)  # each bank's bytes, tile after tile (one float a "byte" here)
    tile = ref.TILE * ref.TILE
    p = ref.plan([chunk], k_tiles=4)
    for b, r, groups in p.cores():
        reads = ref.streamer_reads(p, b, r, tile_bytes=tile)
        assert len(reads) == len(groups) * 4
        for n, (ci, off) in enumerate(reads):
            g, kt = groups[n // 4], n % 4
            got = flat[b, off : off + p.group * tile].reshape(p.group, ref.TILE, ref.TILE)
            for o in range(p.group):
                col = (b * chunk.bank_tiles + g.n0 + o) * ref.TILE
                want = w[kt * ref.TILE : (kt + 1) * ref.TILE, col : col + ref.TILE] if col < w.shape[1] else np.zeros((ref.TILE, ref.TILE))
                np.testing.assert_array_equal(got[o], want)


def test_partial_logits_equal_full_matvec():
    rng = np.random.default_rng(5)
    kt = 4
    p = ref.plan(ref.chunks_of(), k_tiles=kt)
    h = ref.bf16(rng.standard_normal(kt * ref.TILE).astype(np.float32))
    weights = [ref.bf16(rng.standard_normal((kt * ref.TILE, n)).astype(np.float32) * 0.05) for n in ref.CHUNK_COLUMNS]
    got = ref.assemble(p, ref.streamer_logits(p, h, weights))
    want = ref.logits_reference(h, np.concatenate(weights, axis=1))
    assert got.shape == (ref.LOCAL_VOCAB,)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


# ------------------------------------------------------------------------------------------------------------------- top-k


def tied_logits(rng, n, distinct=40):
    """bf16 logits full of ties, with both zeros."""

    pool = np.concatenate([ref.bf16(rng.standard_normal(distinct - 2).astype(np.float32) * 3), np.array([0.0, -0.0], dtype=np.float32)])
    return ref.bf16_bits(rng.choice(pool, size=n))


def test_core_topk_is_the_sort():
    rng = np.random.default_rng(11)
    for n in (5, 31, 32, 33, 500, 1664):
        bits = tied_logits(rng, n, distinct=12)
        ids = np.arange(n) * 3 + 7
        v, i = ref.core_topk(bits, ids, 32)
        fv, fi = ref.full_topk(bits, ids, 32)
        np.testing.assert_array_equal(i, fi)
        np.testing.assert_array_equal(ref.key32(v), ref.key32(fv))  # -0.0 and +0.0 are one key


def test_shard_and_chip_merge_is_the_full_topk():
    rng = np.random.default_rng(13)
    p = today_plan()
    chips = [tied_logits(rng, ref.LOCAL_VOCAB) for _ in range(ref.RING)]
    shards = [ref.shard_topk(p, chips[d], d) for d in range(ref.RING)]
    for d in range(ref.RING):
        ids = np.arange(ref.LOCAL_VOCAB) + d * ref.LOCAL_VOCAB
        fv, fi = ref.full_topk(chips[d], ids)
        np.testing.assert_array_equal(shards[d][1], fi)
        np.testing.assert_array_equal(ref.key32(shards[d][0]), ref.key32(fv))
    every = np.concatenate(chips)
    _, best = ref.full_topk(every, np.arange(ref.VOCAB), 1)
    assert ref.token_of(shards) == int(best[0])
    # today's greedy rule (resolve_greedy): each chip's first maximum, then the first owner among equal maxima
    keys = [ref.key16(c) for c in chips]
    local = [int(np.argmax(k)) for k in keys]
    owner = int(np.argmax([keys[d][local[d]] for d in range(ref.RING)]))
    assert ref.token_of(shards) == owner * ref.LOCAL_VOCAB + local[owner]


def test_token_on_a_tie_across_chips_is_the_lowest_id():
    p = today_plan()
    chips = [np.full(ref.LOCAL_VOCAB, ref.bf16_bits(np.float32(-1.0)), dtype=np.uint16) for _ in range(ref.RING)]
    chips[3][17] = chips[1][62000] = chips[2][5] = ref.bf16_bits(np.float32(2.5))
    chips[0][9] = ref.bf16_bits(np.float32(2.0))
    shards = [ref.shard_topk(p, chips[d], d) for d in range(ref.RING)]
    assert ref.token_of(shards) == 1 * ref.LOCAL_VOCAB + 62000


def test_output_rows():
    p = today_plan()
    rng = np.random.default_rng(17)
    logits = [rng.standard_normal(ref.LOCAL_VOCAB).astype(np.float32) for _ in range(ref.RING)]
    out = ref.lm_head_reference(p, logits)
    row = out["token_row"]
    assert row.shape == (32,) and row.dtype == np.float32 and row[0] == out["token"] and not row[1:].any()
    cand = out["candidate_row"]
    assert cand.shape == (2 * ref.RING * ref.TOPK,) and cand.dtype == np.float32
    for d in range(ref.RING):
        vals = cand[2 * ref.TOPK * d : 2 * ref.TOPK * d + ref.TOPK]
        ids = cand[2 * ref.TOPK * d + ref.TOPK : 2 * ref.TOPK * (d + 1)].astype(np.int64)
        order = np.lexsort((np.arange(ref.LOCAL_VOCAB), -ref.bf16(logits[d]).astype(np.float64)))[: ref.TOPK]
        np.testing.assert_array_equal(ids, order + d * ref.LOCAL_VOCAB)
        np.testing.assert_array_equal(vals, ref.bf16(logits[d])[order])
    assert out["token"] == int(np.argmax(np.concatenate([ref.bf16(l) for l in logits])))


def test_bf16_rounding_is_torch():
    torch = pytest.importorskip("torch")
    x = np.random.default_rng(19).standard_normal(100000).astype(np.float32) * 100
    want = torch.from_numpy(x).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    np.testing.assert_array_equal(ref.bf16_bits(x), want)


# ------------------------------------------------------------------------------------------------------------------- kernels


def test_kernel_offsets_match_the_op():
    hub = (BLOCKS / "lm_head_hub.hpp").read_text()
    streamer = (BLOCKS / "lm_head_streamer.hpp").read_text()
    op = (OP_DIR / "op.py").read_text()
    token, cand = map(int, re.search(r"TOKEN_OFF = (\d+), CAND_OFF = (\d+)", hub).groups())
    slots = int(re.search(r"STAGE_SLOTS = (\d+)", streamer).group(1))
    slot_bytes = int(re.search(r"STAGE_SLOT_BYTES = (\d+)", streamer).group(1))
    assert token == 64 and cand == 192 and f"hub_stage = {cand} + ref.RING" in op
    assert f"stage_bytes = {slots} * {slot_bytes} +" in op
    assert int(re.search(r"RECT0 = (\d+)", hub).group(1)) == 12
    for name in ("lm_head_streamer_kernel.cpp", "lm_head_hub_kernel.cpp"):
        assert (OP_DIR / "kernels" / name).is_file()


def test_op_ids_are_distinct():
    pytest.importorskip("ttnn")
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import op

    i = op.ids()
    cbs = [i.f, i.act, i.out, i.stage, i.hid, i.img, i.hub_stage]
    assert len(set(cbs)) == len(cbs) and i.f == 0 and i.done == 0
    assert op.ids(15).done == 15


def test_block_w_is_todays_in0_block_w():
    """The op replays today's K blocks: the schedule reads them from today's chunk program configs, which must agree, and the
    kernel keeps the block in step with the kernel's K loop and the partials buffer."""

    pytest.importorskip("ttnn")
    import types

    from models.demos.blackhole.qwen38_flash_next.persistent import lm_head

    cfg = lambda w: types.SimpleNamespace(in0_block_w=w)  # noqa: E731
    assert lm_head.today_block_w(types.SimpleNamespace(chunk_program_configs=(cfg(2), cfg(2)))) == 2
    with pytest.raises(RuntimeError):
        lm_head.today_block_w(types.SimpleNamespace(chunk_program_configs=(cfg(2), cfg(4))))
    src = (Path(__file__).resolve().parent / "b1/unified_kernels/lm_head_streamer.hpp").read_text()
    assert "lm_tf32_iters<2>, o, VectorMode::R" in src and "bits & 0xFFFFE000U" in src and "PART_CB" not in src
    kernel = (Path(__file__).resolve().parent / "b1/fused_ops/lm_head/kernels/lm_head_streamer_kernel.cpp").read_text()
    assert 'CTA("lm_lead"), CTA("lm_block_w")>' in kernel


def test_constants_are_todays():
    pytest.importorskip("ttnn")
    from models.demos.blackhole.qwen38_flash_next.ttnn import embedding as e

    assert tuple(e.LM_HEAD_CHUNK_COLUMNS) == ref.CHUNK_COLUMNS
    assert (e.VOCAB_SIZE, e.LOCAL_VOCAB_SIZE, e.HIDDEN_SIZE, e.TP_SIZE) == (ref.VOCAB, ref.LOCAL_VOCAB, ref.HIDDEN, ref.RING)
    assert e.SAMPLING_CANDIDATES_PER_DEVICE == ref.TOPK


# ------------------------------------------------------------------------------------------------------------------- today's weights


def chunk_cache_dir():
    if os.environ.get("LM_HEAD_CHUNK_DIR"):
        return Path(os.environ["LM_HEAD_CHUNK_DIR"])
    found = glob.glob(str(PD / "chain-cache" / "caches" / "*" / "model-io" / "*" / "*" / "lm-head-chunk-dram-sharded-bf8b-00-cols-0-8192.tensorbin"))
    return Path(max(found, key=os.path.getmtime)).parent if found else None


@pytest.mark.skipif(not NPZ.exists() or chunk_cache_dir() is None, reason="today's cached bf8 chunks or the hybrid run are absent")
def test_bf8_chunks_reproduce_todays_logits():
    """Chunks 0 (8,192 columns) and 7 (7,040, the padded one) of every chip, from today's cache, against a real run's
    logits: the decoder, the tile order and the vocabulary split are today's if the float64 matvec of the run's hidden state
    lands within today's own arithmetic error of today's logits.  (The decoder alone equals ttnn's host decode bit for bit:
    checked once by hand, LM_HEAD.md.)"""

    z = np.load(NPZ)
    rows = [0, 25, 50]
    hidden = z["hidden"][rows].astype(np.float64)
    logits = z["logits"][rows]
    d = chunk_cache_dir()
    report = []
    for name, first, width in (("00-cols-0-8192", 0, 8192), ("07-cols-55040-62080", 55040, 7040)):
        w = ref.read_chunk_tensorbin(d / f"lm-head-chunk-dram-sharded-bf8b-{name}.tensorbin", width)
        for chip in range(ref.RING):
            want = logits[:, chip * ref.LOCAL_VOCAB + first : chip * ref.LOCAL_VOCAB + first + width].astype(np.float64)
            got = hidden @ w[chip].astype(np.float64)
            err = np.abs(got - want)
            rel = np.sqrt(np.mean(err**2) / np.mean(want**2))
            exact = float(np.mean(ref.bf16(got.astype(np.float32)) == want))
            report.append((name, chip, rel, float(err.max()), exact))
            # today's chunk linears run HiFi2, which drops low bits of the products: about 1% rms from the exact matvec of the
            # same bf8 weights (measured 0.5-0.9%), where a wrong tile order or vocabulary split gives about 140%
            assert rel < 2e-2, report
    print("chunk, chip, rel rms, max abs, bf16 equal:", *(f"{n} {c} {r:.2e} {m:.3g} {e:.4f}" for n, c, r, m, e in report), sep="\n  ")
