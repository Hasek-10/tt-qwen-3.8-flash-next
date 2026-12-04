# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The multi-snapshot cache without a device (``tools/qwen38_snapshot_cache.py``, ``ttnn/snapshot_store.py``, the
session's exact path): where snapshots are taken (slab boundaries a fresh prefill reaches), how a prompt meets them
(the longest key it starts with, the device record first on a tie), what a save shares (whole chunks below both
positions whose ids agree past their last row) and drops (the records it supersedes, then the least recently used
until the budget holds), the store's counted buffers and pools with its device calls stubbed, and the session's
split prefill against a scripted chain: the chunk-driver stretches of a resumed prompt are the fresh prompt's own."""

from __future__ import annotations

import contextlib
import inspect
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.tools import qwen38_snapshot_cache as cache_module
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_prefill_driver import (
    Qwen38PrefillResult,
    Qwen38PrefillTiming,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import snapshot_store as store_module

SLAB = 8
CHUNK = 4


# ---------------------------------------------------------------- the store with its device calls stubbed


class FakeTensor:
    def __init__(self, content=None):
        self.content = content


class FakeFamily:
    def __init__(self, name, shard_dim=None):
        self.name, self.shard_dim, self.placement, self.dtype, self.layout = name, shard_dim, "p", "bf16", "rm"

    def allocate(self, mesh, *, device):
        assert not device
        return FakeTensor()


class FakeCache:
    """A KV cache whose rows hold ``(label, row)``: a slice reads them, a chunk write replaces them."""

    def __init__(self, label, rows):
        self.label = label
        self.rows = [(label, row) for row in range(rows)]


class FakePager:
    def __init__(self, label, layers, context):
        self.mesh_device = "mesh"
        self.cq_id = 0
        self.layout = SimpleNamespace(
            lanes=1, allocated_context=context, kv=[FakeCache(f"{label}{layer}", context) for layer in range(layers)]
        )
        self.families = {"kv": FakeFamily("kv", 1), "compressed": FakeFamily("compressed")}
        self.packs = {"compressed": FakeTensor(f"{label}-compressed")}
        self.calls = []

    def _run_pack(self, lane):
        self.calls.append(("pack", lane))

    def _run_unpack(self, lane):
        self.calls.append(("unpack", lane))

    def _fence(self):
        pass


@pytest.fixture
def fake_ttnn(monkeypatch):
    log = {"slices": [], "writes": []}

    def slice_owned(cache, start, end):
        log["slices"].append((cache.label, start[2], end[2]))
        return FakeTensor(tuple(cache.rows[start[2] : end[2]]))

    def copy_device_to_host_tensor(source, target, blocking=False, cq_id=0):
        target.content = source.content

    def copy_host_to_device_tensor(source, target, cq_id=0):
        target.content = source.content

    def update_padded_kv_cache(cache, part, a, b, c, row, axis):
        log["writes"].append((cache.label, row))
        cache.rows[row : row + len(part.content)] = list(part.content)
        return cache

    fake = SimpleNamespace(
        corruptible_allocation_scope=lambda mesh: contextlib.nullcontext(),
        copy_device_to_host_tensor=copy_device_to_host_tensor,
        copy_host_to_device_tensor=copy_host_to_device_tensor,
        to_device=lambda tensor, mesh, memory_config=None: FakeTensor(tensor.content),
        DRAM_MEMORY_CONFIG="dram",
        experimental=SimpleNamespace(deepseek_prefill=SimpleNamespace(update_padded_kv_cache=update_padded_kv_cache)),
    )
    monkeypatch.setattr(store_module, "ttnn", fake)
    monkeypatch.setattr(store_module, "slice_owned", slice_owned)
    monkeypatch.setattr(store_module, "_deallocate", lambda *tensors: None)
    monkeypatch.setattr(store_module, "_landed", lambda result, target, label: None)
    monkeypatch.setattr(store_module, "host_tensor_like", lambda template, mesh: FakeTensor())
    monkeypatch.setattr(store_module, "host_tensor_bytes", lambda tensor: 10)
    monkeypatch.setattr(store_module, "Qwen38LaneFamily", lambda *args: FakeFamily("kv", 1))
    return log


def _store(context=32, layers=2):
    pagers = {"backbone": FakePager("b", layers, context), "alignment": FakePager("a", 1, context)}
    return store_module.Qwen38TTNNSnapshotStore(pagers, chunk_rows=CHUNK), pagers


def test_the_store_copies_new_chunks_shares_held_ones_and_pools_freed_buffers(fake_ttnn) -> None:
    store, pagers = _store()
    assert store.chunks(9) == 3 and store.complete_chunks(9) == 2 and store.total_kv_layers == 3
    first = store.save(12)
    assert [len(layer) for layer in first.kv["backbone"]] == [3, 3] and len(first.kv["alignment"][0]) == 3
    assert fake_ttnn["slices"][:3] == [("b0", 0, 4), ("b0", 4, 8), ("b0", 8, 12)]
    assert store.chunks_live == 9 and store.packs_live == 1
    # a later snapshot of the same ids holds the first two chunks and copies only from row 8
    fake_ttnn["slices"].clear()
    held = store.hold(first, 2)
    second = store.save(20, held=held)
    assert fake_ttnn["slices"] == [(label, start, start + 4) for label in ("b0", "b1") for start in (8, 12, 16)] + [
        ("a0", 8, 12),
        ("a0", 12, 16),
        ("a0", 16, 20),
    ]
    assert second.kv["backbone"][0][:2] == first.kv["backbone"][0][:2]
    assert all(chunk.refs == 2 for chunk in first.kv["backbone"][0][:2])
    # releasing the first frees its packs and its third chunks only
    freed = store.release(first)
    assert freed == store.pack_bytes + 3 * store.chunk_bytes
    assert store.chunks_live == 15 and len(store.chunk_pool) == 3 and len(store.pack_pool) == 1
    # the next save reuses pooled buffers before allocating
    allocated = store.chunks_allocated
    store.release(store.save(4))
    assert store.chunks_allocated == allocated


def test_reserve_fills_the_pools_and_writes_every_pooled_buffer_once(fake_ttnn, expect_error) -> None:
    store, pagers = _store()
    record = store.reserve(5, 2)
    assert store.chunks_allocated == 5 and len(store.chunk_pool) == 5 and store.chunks_live == 0
    assert store.packs_allocated == 2 and len(store.pack_pool) == 2 and store.packs_live == 0
    # every pooled chunk was written from one chunk-shaped slice, every pooled pack set from the pagers' packs
    assert fake_ttnn["slices"] == [("b0", 0, 4)]
    assert all(tensor.content == (("b0", 0), ("b0", 1), ("b0", 2), ("b0", 3)) for tensor in store.chunk_pool)
    assert [packs["backbone"]["compressed"].content for packs in store.pack_pool] == ["b-compressed"] * 2
    assert record["chunks"] == 5 and record["pack_sets"] == 2 and record["bytes"] == store.pooled_bytes
    # saves take reserved buffers before allocating, and a second reserve tops up without shrinking
    store.release(store.save(12))
    assert store.chunks_allocated == 9 and store.packs_allocated == 2
    store.reserve(3)
    assert store.chunks_allocated == 9 and len(store.chunk_pool) == 9
    with expect_error(ValueError, match="pack sets"):
        store.reserve(1, store_module.PACK_POOL_MAX + 1)
    with expect_error(ValueError, match="chunk count"):
        store.reserve(-1)


def test_a_restore_writes_every_held_chunk_at_its_rows_and_leaves_the_rest(fake_ttnn) -> None:
    store, pagers = _store()
    snapshot = store.save(10)
    cache = pagers["backbone"].layout.kv[1]
    original = list(cache.rows)
    cache.rows = [("other", row) for row in range(32)]
    store.restore(snapshot)
    assert cache.rows[:12] == original[:12]  # three whole chunks back (rows 10, 11 ride with the last one)
    assert cache.rows[12:] == [("other", row) for row in range(12, 32)]
    assert ("b1", 8) in fake_ttnn["writes"] and pagers["backbone"].calls[-1] == ("unpack", 0)


def test_the_store_refuses_bad_holds_and_returns_them(fake_ttnn) -> None:
    store, _ = _store()
    first = store.save(10)
    with pytest.raises(ValueError):  # allow-pytest.raises
        store.hold(first, 3)  # the third chunk is not wholly below 10
    held = store.hold(first, 2)
    with pytest.raises(ValueError):  # allow-pytest.raises
        store.save(4, held=held)  # two held chunks past the one complete chunk below 4
    assert all(chunk.refs == 1 for chunk in first.kv["backbone"][0])  # the holds went back


# ---------------------------------------------------------------- the policy over a counting store


class CountingStore:
    """The policy's view of a store: sizes, holds and counted chunks, no device."""

    chunk_rows = CHUNK
    chunk_bytes = 10
    pack_bytes = 100
    total_kv_layers = 1

    def __init__(self):
        self.refs = {}
        self.live_packs = 0
        self.restored = []

    def chunks(self, position):
        return -(-position // CHUNK)

    def complete_chunks(self, position):
        return position // CHUNK

    def bytes_needed(self, position, shared=0):
        return self.pack_bytes + (self.chunks(position) - shared) * self.chunk_bytes

    @property
    def live_bytes(self):
        return self.live_packs * self.pack_bytes + len(self.refs) * self.chunk_bytes

    pooled_bytes = 0

    def hold(self, snapshot, count):
        held = snapshot["chunks"][:count]
        for chunk in held:
            self.refs[chunk] += 1
        return held

    def unhold(self, held):
        for chunk in held:
            self._drop(chunk)

    def _drop(self, chunk):
        self.refs[chunk] -= 1
        if not self.refs[chunk]:
            del self.refs[chunk]

    def save(self, position, held=None):
        chunks = list(held or [])
        for index in range(len(chunks), self.chunks(position)):
            chunk = object()
            self.refs[chunk] = 1
            chunks.append(chunk)
        self.live_packs += 1
        return {"position": position, "chunks": chunks}

    def release(self, snapshot):
        for chunk in snapshot["chunks"]:
            self._drop(chunk)
        self.live_packs -= 1

    def restore(self, snapshot):
        self.restored.append(snapshot["position"])


def _cache(capacity=10_000, **kwargs):
    return cache_module.Qwen38SnapshotCache(CountingStore(), capacity_bytes=capacity, slab_rows=SLAB, **kwargs)


def test_save_positions_are_the_fresh_prefills_last_slab_boundary() -> None:
    assert cache_module.save_position(21, 0, SLAB) == 16
    assert cache_module.save_position(17, 0, SLAB) == 16  # N - 1 = 16: the whole prompt but its last id is slabs
    assert cache_module.save_position(16, 0, SLAB) == 8
    assert cache_module.save_position(8, 0, SLAB) is None and cache_module.save_position(21, 16, SLAB) is None
    assert cache_module.common_prefix(range(9000), [*range(5000), -1]) == 5000
    assert cache_module.shared_chunks(tuple(range(13)), tuple(range(20)), chunk_rows=CHUNK, limit=9) == 3
    assert cache_module.shared_chunks(tuple(range(12)), tuple(range(20)), chunk_rows=CHUNK, limit=9) == 2


def test_a_prompt_meets_the_longest_key_and_the_device_record_on_a_tie() -> None:
    cache = _cache()
    a = list(range(100, 140))
    record, account = cache.save(a, 16, ("ctx", 16))
    assert account["saved"] and record.key == tuple(a[:17])
    assert cache.plan(a) == ("host", record)
    assert cache.plan(a[:17]) == ("host", record)  # N - 1 = 16: the restore, then the last id forced
    assert cache.plan(a[:16]) == ("reset", None)  # the key's last id (the MTP row's) is missing
    assert cache.plan(a[:16] + [7, 8, 9]) == ("reset", None)  # the id at the position differs
    cache.device = cache_module.Qwen38SnapshotRecord(tuple(a[:17]), ("ctx", 16))
    assert cache.plan(a)[0] == "device"
    longer, _ = cache.save(a, 32, ("ctx", 32))
    assert cache.plan(a) == ("host", longer)  # the host key is longer than the device's


def test_a_conversations_next_snapshot_shares_its_chunks_and_supersedes_the_last() -> None:
    cache = _cache()
    a = list(range(100, 160))
    first, _ = cache.save(a, 16, None)
    second, account = cache.save(a, 40, None)
    assert account["shared_chunks"] == 4 and account["superseded"] == 1
    assert cache.records == [second] and cache.store.live_packs == 1 and len(cache.store.refs) == 10
    other = [7] * 60
    third, account = cache.save(other, 24, None)
    assert account["shared_chunks"] == 0 and len(cache.records) == 2


def test_the_budget_evicts_the_least_recently_used_and_skips_a_state_that_alone_exceeds_it() -> None:
    cache = _cache(capacity=500)  # 100 per pack set, 10 per chunk
    a, b, c = ([n] * 120 for n in (1, 2, 3))
    ra, _ = cache.save(a, 80, None)  # 100 + 200
    rb, _ = cache.save(b, 8, None)  # 100 + 20: 420 live
    cache.restore(ra)  # a is now the most recent
    rc, account = cache.save(c, 40, None)  # needs 200: b goes
    assert account["evicted"] == 1 and cache.records == [ra, rc]
    skipped, account = cache.save(a, 112, None)  # 100 + 280 = 380 fits alone; sharing a's 20 chunks
    assert skipped is not None and account["superseded"] == 1
    assert cache.records == [skipped]  # a's older state superseded, c evicted for the room
    too_big, account = cache.save([9] * 999, 480, None)  # 100 + 1200 > 500
    assert too_big is None and account["reason"] == "over_budget" and cache.records == [skipped]


def test_the_record_cap_holds() -> None:
    cache = _cache(max_records=2)
    for n in range(4):
        cache.save([n] * 30, 8, None)
    assert len(cache.records) == 2 and cache.counts["evicted"] == 2


# ---------------------------------------------------------------- the session's split prefill


class ScriptedChain:
    """The primitives the exact path calls; ``chunk_prefill`` records its stretches."""

    chunk_trace_id = 1
    allocated_context = 1024
    slab_state = SimpleNamespace(rows=SLAB)

    def __init__(self):
        self.calls = []

    def chunk_prefill(self, token_ids, *, start_position, ple_context, forced_step, following_token, should_stop):
        self.calls.append(("chunks", start_position, len(token_ids), following_token))
        end = start_position + len(token_ids)
        timing = Qwen38PrefillTiming(0, 1, 0, (), (), None, 1.0, 2.0, slabs=len(token_ids) // SLAB)
        return Qwen38PrefillResult(end, ("ctx", end), timing)

    def capture_prompt_snapshot(self, position):
        self.calls.append(("capture", position))

    def restore_prompt_snapshot(self):
        self.calls.append(("device-restore",))

    def set_restored_position(self, position):
        self.calls.append(("position", position))

    def reset_and_seed(self, token):
        self.calls.append(("reset",))


def _exact_session():
    chain = ScriptedChain()
    session = Qwen38ChatSession(chain, SimpleNamespace(), context_limit=1000, allocated_context=1024)
    session.snapshot_cache = _cache()
    return session, chain


def _run(session, ids, mode="chunked"):
    kind, record = session._exact_plan(ids, None, mode)
    if record is None:
        session.reset()
        start = 0
    else:
        session._exact_restore(kind, record)
        start = record.position
    if session._exact_splits(len(ids), start):
        session._exact_prefill(ids, start, None)
    return kind, start


def test_a_fresh_prompt_splits_at_its_last_slab_boundary_and_leaves_the_device_record() -> None:
    session, chain = _exact_session()
    a = list(range(1000, 1021))  # N = 21: slabs to 16, the rest 16..19, the last id forced
    assert _run(session, a) == ("reset", 0)
    assert chain.calls == [("reset",), ("chunks", 0, 16, a[16]), ("capture", 16), ("chunks", 16, 4, a[20])]
    assert session.committed == a[:20] and session.snapshot_cache.device.key == tuple(a[:17])
    assert [r.position for r in session.snapshot_cache.records] == [16]


def test_the_next_turn_resumes_from_the_device_and_a_turn_after_another_conversation_from_the_host() -> None:
    session, chain = _exact_session()
    a = list(range(1000, 1021))
    _run(session, a)
    a2 = a + list(range(2000, 2010))  # N = 31: resumes at 16, slabs to 24, the rest 24..29
    chain.calls.clear()
    assert _run(session, a2) == ("device", 16)
    assert chain.calls == [("device-restore",), ("chunks", 16, 8, a2[24]), ("capture", 24), ("chunks", 24, 6, a2[30])]
    b = list(range(5000, 5012))  # another conversation (N = 12: slabs to 8)
    chain.calls.clear()
    assert _run(session, b) == ("reset", 0)
    a3 = a2 + [7, 7, 7]
    chain.calls.clear()
    assert _run(session, a3) == ("host", 24)
    assert chain.calls == [
        ("position", 24),
        ("capture", 24),
        ("chunks", 24, 8, a3[32]),
        ("capture", 32),
        ("chunks", 32, 1, a3[33]),
    ]
    assert session.snapshot_cache.store.restored == [24]
    assert session.snapshot_cache.counts["host"] == 1 and session.snapshot_cache.counts["device"] == 1


def test_a_resumed_prompts_stretches_start_on_slab_boundaries_and_cover_it() -> None:
    # The chunk driver's plan is slabs from the stretch's start, then the remainder: stretches that start on slab
    # boundaries of the fresh plan keep every row in the body that computes it in a fresh prefill.
    for first, length in ((17, 23), (17, 41), (25, 40), (9, 9), (30, 33)):
        session, chain = _exact_session()
        prompt = list(range(3000, 3000 + length))
        _run(session, prompt[:first])
        chain.calls.clear()
        kind, start = _run(session, prompt)
        assert start == ((first - 1) // SLAB * SLAB if first > SLAB else 0)
        stretches = [(begin, count) for name, begin, count, _ in (c for c in chain.calls if c[0] == "chunks")]
        assert all(begin % SLAB == 0 for begin, _ in stretches)
        covered = start
        for begin, count in stretches:
            assert begin == covered
            covered += count
        assert covered == (length - 1 if length - 1 > start else start)
        assert len(stretches) <= 2 and all(count % SLAB == 0 for _, count in stretches[:-1])


def test_short_prompts_and_teacher_forced_requests_take_no_snapshot() -> None:
    session, chain = _exact_session()
    assert _run(session, list(range(7))) == ("reset", 0)
    assert session.snapshot_cache.records == [] and session.snapshot_cache.device is None
    assert session._exact_plan(list(range(40)), None, "teacher_forced") == ("reset", None)


def test_complete_routes_the_cache_and_keeps_the_prompt_end_snapshot_off() -> None:
    source = inspect.getsource(Qwen38ChatSession.complete)
    assert "reuse, cache_record = self._exact_plan(token_ids, vision, mode) if use_snapshot_cache else (" in source
    assert 'cache_account["restore_seconds"] = round(self._exact_restore(reuse, cache_record), 4)' in source
    assert "before_last: Callable[[], None] | None = None if exact else capture" in source
    assert "if chunked.stopped is None and not exact:" in source
    reset = inspect.getsource(Qwen38ChatSession.reset)
    assert "self.snapshot_cache.device = None" in reset
