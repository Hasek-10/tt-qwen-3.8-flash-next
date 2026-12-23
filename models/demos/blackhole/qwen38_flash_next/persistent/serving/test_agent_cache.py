# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_snapshot_cache import PersistentTextCache


class Store:
    chunk_rows = 128
    live_bytes = 0

    def bytes_needed(self, position, shared):
        assert shared == 0
        return position

    def save(self, position, held=None):
        assert not held
        self.live_bytes += position
        return position

    def release(self, snapshot):
        self.live_bytes -= snapshot

    def restore(self, snapshot):
        self.restored = snapshot


def make_session(budget=2048):
    events = []
    chain = NS(
        persistent=NS(restorable=lambda n: n % 4 == 0),
        allocated_context=32768,
        restore_prompt_snapshot=lambda: events.append("spill"),
        reset_and_seed=lambda _: events.append("reset"),
        set_restored_position=events.append,
    )
    chat = session.Qwen38ChatSession(chain, template=None)
    chat.agent_cache = PersistentTextCache(Store(), budget, 4)
    return chat, events


def prime(chat, token, length=512, vision=()):
    ids = (token,) * length
    chat.committed = list(ids) + [9, 10]
    chat.snapshot = session.Qwen38PromptSnapshot(ids, (token, 7), "chunked", vision)


def test_switch_prefix_keeps_ple_and_rechecks_key():
    chat, events = make_session()
    prime(chat, 1)
    assert chat._switch_text_prefix([2] * 520)[:2] == (0, "reset")
    assert chat.agent_cache.plan([1] * 512 + [8])[0] == "reset"
    prime(chat, 2)
    assert chat._switch_text_prefix([1] * 512 + [9, 6])[:2] == (512, "host")
    assert chat.committed == [1] * 512 and chat.ple_context == (1, 7)
    assert events == ["spill", "spill", 512]
    assert chat.agent_cache.store.restored == 512
    assert chat.agent_cache.donor([1] * 520, 512) == (None, 0)


@pytest.mark.parametrize("length,vision", [(511, ()), (513, ()), (512, ((0, 10, "image"),))])
def test_unsafe_prefix_never_spilled(length, vision):
    chat, events = make_session()
    prime(chat, 2, length, vision)
    assert chat._switch_text_prefix([3] * 600)[:2] == (0, "reset")
    assert not events and not chat.agent_cache.records


def test_evicted_record_cannot_be_restored():
    chat, events = make_session(512)
    prime(chat, 1)
    chat._switch_text_prefix([2] * 520)
    prime(chat, 2)
    assert chat._switch_text_prefix([1] * 512 + [9])[:2] == (0, "reset")
    assert chat.agent_cache.counts["evicted"] == 1
    assert events == ["spill", "spill"]


def test_persistent_slabs_are_explicit_and_one_call(monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.persistent.serving import server_mode

    args = NS(prefill_mode="chunked", prefill_slab=2048, prefill_tail_slabs=(1024, 512))
    monkeypatch.delenv("QWEN38_PERSISTENT_SLAB", raising=False)
    with pytest.raises(server_mode.ModeLimitError, match="prefill-slab"):
        server_mode.apply_mode_limits(args)
    monkeypatch.setenv("QWEN38_PERSISTENT_SLAB", "1")
    monkeypatch.setenv("QWEN38_MOE_SLAB_ONE_CALL", "1")
    assert server_mode.apply_mode_limits(args)
    args.prefill_tail_slabs = (256,)
    with pytest.raises(server_mode.ModeLimitError):
        server_mode.apply_mode_limits(args)
    args.prefill_tail_slabs = ()
    monkeypatch.setenv("QWEN38_MOE_SLAB_ONE_CALL", "0")
    with pytest.raises(server_mode.ModeLimitError):
        server_mode.apply_mode_limits(args)
