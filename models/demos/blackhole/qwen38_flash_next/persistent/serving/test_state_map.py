# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the state-layout maps (serving/state_map.py): what a handoff between production's generic state and the
persistent launches must move, and what goes wrong when it does not."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.persistent.serving import _source
from models.demos.blackhole.qwen38_flash_next.persistent.serving import position as pos
from models.demos.blackhole.qwen38_flash_next.persistent.serving import state_map as sm

A = 256  # a small allocation, a multiple of 32
RNG = np.random.default_rng(20261219)


def rows(n, width=sm.KV_ROW_VALUES):
    return sm.bf16_round(RNG.standard_normal((n, width)).astype(np.float32))


def production_run(kv_rows, upto, cache=None, staging=None, start=0):
    cache = np.zeros((A, sm.KV_ROW_VALUES), np.float32) if cache is None else cache
    staging = np.zeros((pos.CACHE_WRITE_ROWS, sm.KV_ROW_VALUES), np.float32) if staging is None else staging
    for p in range(start, upto):
        sm.generic_kv_write(cache, staging, kv_rows[p], p)
    return cache, staging


def test_kv_row_location_is_interleaved_pages():
    for row in range(0, 64):
        bank, offset = sm.kv_row_location(row)
        page = row  # ROW_MAJOR [A, 512] bf16: one page a row
        assert (bank, offset) == (page % 8, (page // 8) * 1024)
    v, k = rows(1, 256)[0], rows(1, 256)[0]
    packed = sm.kv_row_pack(v, k)
    assert np.array_equal(packed[:256], v) and np.array_equal(sm.kv_row_unpack(packed)[1], k)


def test_production_cache_is_complete_through_p():
    kv = rows(A)
    for p in (0, 1, 31, 32, 33, 100):
        cache, _ = production_run(kv, p + 1)
        assert np.array_equal(cache[: p + 1], kv[: p + 1])


@pytest.mark.parametrize("p0,p1", [(0, 40), (32, 70), (37, 64), (5, 6), (64, 129)])
def test_to_persistent_needs_no_cache_conversion(p0, p1):
    kv = rows(A)
    reference, _ = production_run(kv, p1)
    cache, _ = production_run(kv, p0)
    for p in range(p0, p1):
        sm.persistent_kv_write(cache, kv[p], p)
    assert np.array_equal(cache[:p1], reference[:p1])


@pytest.mark.parametrize("p0,p1,p2", [(0, 45, 80), (8, 33, 34), (40, 63, 100), (0, 64, 70)])
def test_to_production_needs_the_staging_rebuilt(p0, p1, p2):
    """Persistent steps p0..p1-1, then production's body p1..p2-1: with the staging tile rebuilt the cache equals an
    all-production run's; without it, production's next block write puts stale staging rows over rows p1 & ~31 .. p1-1."""

    kv = rows(A)
    reference, _ = production_run(kv, p2)
    cache, staging = production_run(kv, p0)
    for p in range(p0, p1):
        sm.persistent_kv_write(cache, kv[p], p)
    broken_cache, broken_staging = cache.copy(), staging.copy()
    staging = sm.staging_for_hand_back(cache, p1)
    assert np.array_equal(staging, sm.staging_from_block(cache[p1 & ~31 : (p1 & ~31) + 32], p1))
    production_run(kv, p2, cache, staging, start=p1)
    assert np.array_equal(cache[:p2], reference[:p2])
    production_run(kv, p2, broken_cache, broken_staging, start=p1)
    block = slice(p1 & ~31, p1)
    if p1 % 32:  # rows max(p0, p1 & ~31) .. p1 - 1 come back from the stale staging tile
        assert not np.array_equal(broken_cache[block], reference[block])
    else:  # the block starts at p1: nothing before p1 is rewritten
        assert np.array_equal(broken_cache[:p2], reference[:p2])


def test_staging_rebuild_is_nothing_at_a_block_start():
    cache = np.ones((A, sm.KV_ROW_VALUES), np.float32)
    assert not sm.staging_for_hand_back(cache, 64).any()


def test_chunk_handoff_staging():
    kept = rows(32)
    assert np.array_equal(sm.chunk_handoff_staging(kept, 70), kept)
    assert not sm.chunk_handoff_staging(kept, 64).any()


def production_ring_select():
    return _source.load_function(_source.MODEL / "ttnn" / "qsa.py", "chunk_handoff_ring_select_rows",
                                 {"torch": torch, "CHUNK_ROWS": 32, "COMPRESS_RATIO": 4})


@pytest.mark.parametrize("prefilled", [0, 1, 2, 3, 4, 33, 62, 63, 64, 1027])
def test_ring_select_is_productions_and_gives_the_open_block(prefilled):
    mine = sm.ring_select_rows(prefilled)
    theirs = production_ring_select()(prefilled).float().numpy()[0, 0]
    assert np.array_equal(mine, theirs)
    # kept raw keys of the last chunk: positions (prefilled & ~31) .. + 31 (a chunk starts at P % 32 == 0)
    base = prefilled & ~31
    keys = rows(32, sm.INDEX_HEAD_DIM)
    ring = mine @ keys
    open_rows = prefilled % 4
    expected = np.stack([keys[(prefilled & ~3) + j - base] for j in range(open_rows)]) if open_rows else np.zeros((0, 128))
    assert np.array_equal(ring[:open_rows], expected)
    assert not ring[open_rows:].any()
    assert np.array_equal(sm.generic_ring_from_open_keys(expected.astype(np.float32), prefilled), ring)


@pytest.mark.parametrize("p", [1, 2, 3, 5, 6, 7, 1029])
def test_hub_ring_image_round_trip(p):
    keys = rows(p % 4, sm.INDEX_HEAD_DIM)
    image = sm.hub_ring_image(keys, p)
    assert image.size == 1024 and image.dtype == np.float32
    assert np.array_equal(sm.open_keys_from_hub_ring(image, p), keys)
    # only the open slots and their swapped copies are written
    written = np.zeros(1024, bool)
    for s in range(p % 4):
        written[s * 128 : s * 128 + 128] = True
        written[512 + s * 64 : 512 + s * 64 + 64] = True
    assert not image[~written].any()


def test_hub_ring_swapped_copy_is_checked():
    keys = rows(2, sm.INDEX_HEAD_DIM)
    image = sm.hub_ring_image(keys, 6)
    image[512 + 64 + 3] += 1.0
    with pytest.raises(ValueError):
        sm.open_keys_from_hub_ring(image, 6)


def run_block(raw, start, open_after_handoff, exact=True):
    """Production writes the ring for positions start .. start + open - 1, the hub takes over and writes the rest of the
    block: -> (production's pooled key over the whole block, the hub's block mean after the handover)."""

    ring = np.zeros((32, sm.INDEX_HEAD_DIM), np.float32)
    for j in range(4):
        sm.generic_ring_write(ring, raw[j], start + j)
    p = start + open_after_handoff
    partial = np.zeros((32, sm.INDEX_HEAD_DIM), np.float32)
    for j in range(open_after_handoff):
        sm.generic_ring_write(partial, raw[j], start + j)
    image = sm.hub_ring_image(sm.open_block_keys_from_generic_ring(partial, p), p)
    for j in range(open_after_handoff, 4):  # the streamers' writes on the following tokens
        for n in range(4, 8):
            main, pair = pos.ring_places(n, start + j)
            t = n - 4
            image[main // 4 : main // 4 + 32] = raw[j][t * 32 : t * 32 + 32]
            if pair:
                image[pair // 4 : pair // 4 + 32] = raw[j][t * 32 : t * 32 + 32]
    return sm.generic_block_mean(ring), sm.hub_block_mean(image)


@pytest.mark.parametrize("open_rows", [0, 1, 2, 3])
def test_block_key_after_a_ring_handover(open_rows):
    raw = rows(4, sm.INDEX_HEAD_DIM)  # bf16 values: both rings hold the same numbers
    produced, hub = run_block(raw, 40, open_rows)
    np.testing.assert_allclose(hub, produced, rtol=0, atol=1e-6)


def test_fp32_hub_keys_differ_from_bf16_ring_by_bf16_rounding():
    raw = RNG.standard_normal((4, sm.INDEX_HEAD_DIM)).astype(np.float32)  # not bf16 values
    exact_mean = raw.astype(np.float64).mean(0)
    produced, _ = run_block(raw, 0, 4)  # production rounds each raw key to bf16 in the ring
    image = np.zeros(1024, np.float32)
    for j in range(4):
        image[j * 128 : j * 128 + 128] = raw[j]  # the hub keeps the streamers' fp32 rows
    hub = sm.hub_block_mean(image)
    assert np.abs(hub - exact_mean).max() < 1e-6
    rel = np.abs(produced - exact_mean).max() / np.abs(raw).max()
    assert 0 < rel < 2.0**-8


def test_conv_window_and_launch_slots():
    assert sm.conv_window(0) == (1, 2, 3, 0)
    assert sm.gdn_launch_slots(2) == ((3, 0, 1), 2)
    assert [sm.conv_phase_at(p) for p in range(6)] == [0, 1, 2, 3, 0, 1]


def test_state_sizes():
    assert sm.gdn_state_bytes() == 786_432  # NOTES.md section 13: 786 KB a layer a chip
    assert sm.gdn_state_bytes() * len(pos.GDN_LAYERS) == 28_311_552  # 28.3 MB a chip
    assert sm.kv_cache_bytes(262_144) == 256 * 2**20
    assert sm.compressed_index_bytes(262_144) == (65_536 + 32) * 256  # 16.8 MB, NOTES.md section 16


def test_handoff_plan_costs():
    assert sm.handoff_bytes(64, "to_persistent") == 0
    assert sm.handoff_bytes(65, "to_persistent") == 12 * 4096
    assert sm.handoff_bytes(65, "to_persistent", ring_in_dram=True) == 0
    assert sm.handoff_bytes(64, "to_production", ring_in_dram=True) == 0
    worst = max(sm.handoff_bytes(p, "to_production") for p in range(64, 96))
    assert worst == 12 * (2 * 31 * 1024) + 12 * (4096 + 8192)  # 0.9 MB a chip at P % 32 == 31
    kinds = {a.what: a.how for a in sm.handoff_plan(95, "to_production")}
    assert kinds["K|V cache"] == "none" and kinds["K|V staging"] == "device copy" and kinds["raw-key ring"] == "read"
    with pytest.raises(ValueError):
        sm.handoff_plan(1, "sideways")


def test_bf16_round():
    x = np.array([1.0, 1.0 + 2**-8, 1.0 + 3 * 2**-9, -2.5, 0.0], np.float32)
    assert np.array_equal(sm.bf16_round(x), torch.from_numpy(x).to(torch.bfloat16).float().numpy())
