# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Off-chip tests of the PLE projection launch (``persistent/ple_proj.py``: the lm_head op with two outputs): no device.

- the plan over the key (80 tiles a chip, 10 a bank) and the value (20 tiles, 3 a bank; 4 checked too) writes every page of each output
  exactly once, from the right chunk, and drops only the bank shards' padding;
- the per-core partial products, assembled, equal the two full matvecs;
- the op's per-group writer words and the block's decoding of them agree (first page in the output | real tiles << 16), and the
  several-outputs path is rows only;
- ple_row's hook keeps the persistent outputs alive."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import reference as ref

HERE = Path(__file__).resolve().parent
KEY, VALUE = 2560, 640


def ple_plan(value_bank_tiles, k_tiles=ref.K_TILES):
    return ref.plan(ref.chunks_of((KEY, VALUE), [10, value_bank_tiles]), k_tiles=k_tiles)


@pytest.mark.parametrize("vbt, group", [(3, 1), (4, 2)])
def test_every_output_page_written_once(vbt, group):
    p = ple_plan(vbt)
    assert p.group == group and p.pages == (KEY + VALUE) // ref.TILE
    written = {0: [], 1: []}
    for b, r, groups in p.cores():
        for g in groups:
            first = g.page - p.chunks[g.chunk].first_page  # what the op sends, low half of the word
            assert 0 <= first < p.chunks[g.chunk].tiles and 1 <= g.real <= p.group and first < 1 << 16
            for o in range(p.group):
                if o < g.real:  # the block's rule: o >= real is padding, popped
                    written[g.chunk].append(first + o)
    assert sorted(written[0]) == list(range(KEY // ref.TILE))
    assert sorted(written[1]) == list(range(VALUE // ref.TILE))


@pytest.mark.parametrize("vbt", [3, 4])
def test_partial_products_equal_the_two_matvecs(vbt):
    rng = np.random.default_rng(11)
    kt = 4
    p = ple_plan(vbt, k_tiles=kt)
    h = ref.bf16(rng.standard_normal(kt * ref.TILE).astype(np.float32))
    weights = [ref.bf16(rng.standard_normal((kt * ref.TILE, n)).astype(np.float32) * 0.05) for n in (KEY, VALUE)]
    got = ref.assemble(p, ref.streamer_logits(p, h, weights))
    want = ref.logits_reference(h, np.concatenate(weights, axis=1))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


def test_bank_balance():
    for vbt in (3, 4):
        p = ple_plan(vbt)
        tiles = [sum(p.reads(b, r) for r in range(p.readers)) * p.group for b in range(p.banks)]
        assert max(tiles) <= (1040 if vbt == 3 else 1120), tiles


def test_writer_words_agree_with_the_block():
    op_src = (HERE / "b1/fused_ops/lm_head/op.py").read_text()
    block = (HERE / "b1/unified_kernels/lm_head_streamer.hpp").read_text()
    kernel = (HERE / "b1/fused_ops/lm_head/kernels/lm_head_streamer_kernel.cpp").read_text()
    assert "(g.page - plan.chunks[g.chunk].first_page) | g.real << 16" in op_src
    assert "first = word & 0xFFFFu, real = word >> 16" in block and "a[6 + 2 * g]" in block and "a[7 + 2 * g]" in block
    assert "!multi_out || (logits && topk == 0)" in block
    assert 'CTA("lm_multi_out") == 1' in kernel and '"lm_multi_out": int(multi)' in op_src


def test_ple_row_keeps_persistent_outputs():
    src = (HERE / "ple_row.py").read_text()
    assert "PROJECT = None" in src and "key_flat, value = PROJECT(module, full_embedding)" in src
    assert "if not persistent:\n        pm._deallocate(key_flat)" in src and "if not persistent:\n        ttnn.deallocate(value)" in src


@pytest.mark.parametrize("count", [1, 2])
def test_ple_norm_tile_order(monkeypatch, count):
    """Exercise the actual program builders without a mesh, including the ordinary convolution norm."""
    from types import SimpleNamespace
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple

    fp = ple.fp
    readers, writers = [], []

    def tensor(addr, width, dtype=ple.BF16):
        return SimpleNamespace(shape=(1, 1, ple.BRANCHES, width), dtype=dtype, layout=ple.ttnn.TILE_LAYOUT,
                               device=lambda: None, buffer_address=lambda: addr)

    monkeypatch.setattr(fp, "allocate", lambda shape, *args: tensor(100, shape[-1]))
    for name in ("cb_descriptor", "program_descriptor", "program_meta", "compute_kernel"):
        monkeypatch.setattr(fp, name, lambda *args, **kw: None)
    monkeypatch.setattr(fp, "run_program", lambda io, *args, **kw: io[-1])
    monkeypatch.setattr(fp, "accessor_args", lambda t: [])
    monkeypatch.setattr(fp, "reader_kernel", lambda *args: readers.append(args[3]))
    monkeypatch.setattr(fp, "writer_kernel", lambda *args: writers.append(args[3]))

    k, q = tensor(1, 640), tensor(2, 640) if count == 2 else None
    wk, wq = tensor(3, 640, ple.FP32), tensor(4, 640, ple.FP32) if count == 2 else None
    assert ple.stats(k, query=q).shape[-1] == 32 * count
    stats = tensor(5, 128 * count)
    out = ple.normalize(k, stats, wk, query=q, query_weight=wq)
    assert out.shape[-1] == 640 * count
    assert [len(r) for r in readers] == [count, count]
    for i in range(count):
        assert readers[0][i][1][0] == 1 + i
        assert writers[0][i][1] == [100, 1, i, 1, 1]
        args = readers[1][i][1]
        assert args[:7] == [5, 1, 4, i, count, 0, 4]
        assert (args[7], args[14]) == (1 + i, 3 + i)
        assert writers[1][i][1] == [100, 20, i, count, 4]
