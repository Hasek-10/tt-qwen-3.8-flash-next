# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""serving/prefill.py without a device: where the chunked part of a prompt ends, the bank source, and the MoE dispatch."""

import types

import pytest

from models.demos.blackhole.qwen38_flash_next.persistent.serving import prefill, server_mode


@pytest.mark.parametrize("committed", [0, 1, 2, 3, 32, 37, 4096])
@pytest.mark.parametrize("count", [0, 1, 3, 4, 5, 31, 32, 127, 128, 129, 1000])
def test_the_chunked_part_ends_on_a_block_boundary(committed, count):
    tail = prefill.forced_tail(committed, count)
    assert 0 <= tail <= min(count, 3) if count >= 4 else tail == count
    if count >= 4:
        assert (committed + count - tail) % 4 == 0
    assert server_mode.PersistentDecodeMode.forced_tail(committed, count) == tail


def test_forced_tail_refuses_negative_counts():
    with pytest.raises(ValueError):
        prefill.forced_tail(0, -1)


class Streamer:
    def __init__(self):
        self.calls = []

    def layer(self, index, *, namespace="backbone"):
        import contextlib

        @contextlib.contextmanager
        def ctx():
            self.calls.append((namespace, index))
            yield ("w01", "w2")

        return ctx()


def test_the_bank_source_yields_the_layers_banks_and_falls_back_for_the_mtp_layer():
    fallback = Streamer()
    source = prefill.BankSource({0: "banks0", 1: "banks1"}, fallback=fallback)
    with source.layer(1) as tensors:
        assert isinstance(tensors[0], prefill.Banks) and tensors[0].tensor == "banks1" and tensors[0] is tensors[1]
        with pytest.raises(RuntimeError):
            with source.layer(0):
                pass
    with source.layer(0, namespace="mtp") as tensors:
        assert tensors == ("w01", "w2")
    assert fallback.calls == [("mtp", 0)]
    with pytest.raises(RuntimeError):
        with prefill.BankSource({}).layer(3):
            pass


def test_install_swaps_the_streamers_and_dispatches_on_banks(monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.expert_rows import op as expert_rows
    from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module

    calls = []
    monkeypatch.setattr(prefill, "tp_expert_mapping", lambda mesh: "mapping")
    monkeypatch.setattr(prefill, "routed_partial", lambda moe, *a, **k: calls.append(("ours", a[2].layer)) or "partial")
    monkeypatch.setattr(expert_rows, "worker_cores", lambda mesh: [(0, 0), (1, 0)])
    original = moe_module.Qwen38TTNNMoE._routed_partial
    monkeypatch.setattr(moe_module.Qwen38TTNNMoE, "_routed_partial",
                        lambda self, *a, **k: calls.append(("today", a[2])) or "today")
    streamers = [Streamer() for _ in range(3)]
    model = types.SimpleNamespace(layers=[types.SimpleNamespace(expert_streamer=s) for s in streamers])
    installed = types.SimpleNamespace(one=types.SimpleNamespace(t={i: {"w": f"banks{i}"} for i in range(3)}))
    state = prefill.install(installed, model, mesh=None)
    try:
        assert all(isinstance(layer.expert_streamer, prefill.BankSource) for layer in model.layers)
        moe = object.__new__(moe_module.Qwen38TTNNMoE)
        with model.layers[2].expert_streamer.layer(2) as (w01, w2):
            assert moe._routed_partial("x", "routing", w01, w2) == "partial"
        assert moe._routed_partial("x", "routing", "resident", "pair") == "today"
        assert calls == [("ours", 2), ("today", "resident")]
        assert state.summary()["layers"] == 3 and state.summary()["cores"] == 2
        with pytest.raises(RuntimeError):
            prefill.install(installed, model, mesh=None)
    finally:
        prefill.uninstall(model)
    assert [layer.expert_streamer for layer in model.layers] == streamers
    assert "prefill" not in prefill._STATE
    del original


def test_install_needs_every_layers_banks():
    model = types.SimpleNamespace(layers=[types.SimpleNamespace(expert_streamer=None) for _ in range(2)])
    with pytest.raises(RuntimeError):
        prefill.install(types.SimpleNamespace(one=types.SimpleNamespace(t={0: {"w": 1}})), model, mesh=None)
    with pytest.raises(RuntimeError):
        prefill.install(types.SimpleNamespace(one=None), model, mesh=None)


HUB = 565376


def test_the_hub_region_frees_alone_when_it_is_lowest_and_adjacent():
    rows = [(1000, HUB), (1000 + HUB, 4096), (1000 + HUB + 4096, 64)]
    assert prefill.hub_layout(rows, 1000, HUB) is None
    assert prefill.hub_layout([(1000, HUB)], 1000, HUB) is None


def test_the_hub_layout_names_what_lies_below_or_between():
    below = prefill.hub_layout([(936, 64), (1000, HUB), (1000 + HUB, 64)], 1000, HUB)
    assert below is not None and "64 bytes lie below it" in below and str(prefill.HUB_RESERVE + 64) in below
    gap = prefill.hub_layout([(1000, HUB), (1000 + HUB + 128, 64)], 1000, HUB)
    assert gap is not None and "128 free bytes" in gap
    assert "cannot be listed" in prefill.hub_layout([("unavailable", "x")], 1000, HUB)
    assert "cannot be listed" in prefill.hub_layout([], 1000, HUB)


def test_the_reserve_is_the_launches_later_l1_tensors():
    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

    assert prefill.HUB_RESERVE == fl.ACT_BYTES + 11 * 64 + 4096 + prefill.INSTALL_TEMPORARY and prefill.HUB_RESERVE % 64 == 0


class _Room:
    def __init__(self, one, step, mesh, *, size, log=None):
        self.args, self.events = (one, step, mesh, size), []
        self.frees = self.keeps = 0
        _Room.last = self

    def layout(self):
        return None

    def _scope(self, name):
        import contextlib

        @contextlib.contextmanager
        def scope():
            self.events.append(f"{name}+")
            yield
            self.events.append(f"{name}-")

        return scope()

    def freed(self):
        return self._scope("freed")

    def kept(self):
        return self._scope("kept")


def test_install_frees_the_hub_around_chunk_bodies_and_keeps_it_across_replays(monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.expert_rows import op as expert_rows
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session_module

    monkeypatch.setattr(prefill, "tp_expert_mapping", lambda mesh: "mapping")
    monkeypatch.setattr(expert_rows, "worker_cores", lambda mesh: [(0, 0)])
    monkeypatch.setattr(prefill, "HubRoom", _Room)
    original_chunk_prefill = session_module.Qwen38TracedChain.chunk_prefill
    seen = []

    class Model:
        def __init__(self):
            self.layers = [types.SimpleNamespace(expert_streamer=None)]

        def forward_prefill_chunk_generic(self, chunk_state, state, **kwargs):
            seen.append(("forward", list(_Room.last.events)))
            return "forward"

        def capture_prefill_chunk(self, chunk_state, state, **kwargs):
            seen.append(("capture", list(_Room.last.events)))
            return self.forward_prefill_chunk_generic(chunk_state, state)

    model = Model()
    one = types.SimpleNamespace(t={0: {"w": "banks0"}}, hub_t=object())
    step = object()
    state = prefill.install(types.SimpleNamespace(one=one, step=step), model, mesh="mesh")
    try:
        room = _Room.last
        assert room.args[0] is one and room.args[1] is step and room.args[2] == "mesh" and room.args[3] > 0
        assert model.forward_prefill_chunk_generic("c", "s") == "forward"
        assert seen[-1] == ("forward", ["freed+"]) and room.events == ["freed+", "freed-"]
        room.events.clear()
        assert model.capture_prefill_chunk("c", "s") == "forward"
        # the capture's own call of the body goes through the wrapper too (HubRoom.freed passes nested calls through)
        assert [name for name, _ in seen[-2:]] == ["capture", "forward"] and room.events == ["freed+", "freed+", "freed-", "freed-"]
        assert session_module.Qwen38TracedChain.chunk_prefill is not original_chunk_prefill
        assert state.summary()["hub_frees"] == 0
    finally:
        prefill.uninstall(model)
    assert session_module.Qwen38TracedChain.chunk_prefill is original_chunk_prefill
    assert "forward_prefill_chunk_generic" not in model.__dict__ and "capture_prefill_chunk" not in model.__dict__


def test_the_chain_wrapper_keeps_the_hub_only_for_its_own_model(monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.expert_rows import op as expert_rows
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session_module

    monkeypatch.setattr(prefill, "tp_expert_mapping", lambda mesh: "mapping")
    monkeypatch.setattr(expert_rows, "worker_cores", lambda mesh: [(0, 0)])
    monkeypatch.setattr(prefill, "HubRoom", _Room)
    calls = []
    monkeypatch.setattr(session_module.Qwen38TracedChain, "chunk_prefill",
                        lambda chain, *a, **k: calls.append((chain.name, list(_Room.last.events))) or "result")
    model = types.SimpleNamespace(layers=[types.SimpleNamespace(expert_streamer=None)], forward_prefill_chunk_generic=None,
                                  capture_prefill_chunk=None)
    prefill.install(types.SimpleNamespace(one=types.SimpleNamespace(t={0: {"w": "b"}}, hub_t=object())), model, mesh="mesh")
    try:
        ours = types.SimpleNamespace(name="ours", built_target=types.SimpleNamespace(model=model))
        other = types.SimpleNamespace(name="other", built_target=types.SimpleNamespace(model=object()))
        assert session_module.Qwen38TracedChain.chunk_prefill(ours, [1, 2]) == "result"
        assert session_module.Qwen38TracedChain.chunk_prefill(other, [1, 2]) == "result"
        assert calls == [("ours", ["kept+"]), ("other", ["kept+", "kept-"])]
    finally:
        prefill.uninstall(model)


def test_the_server_mode_passes_the_reserve_only_for_the_chunked_prefill(monkeypatch):
    seen = {}

    def install(model, state, **kwargs):
        seen.update(kwargs)
        return types.SimpleNamespace(one=None)

    modes = {chunked: server_mode.PersistentDecodeMode(chunked=chunked) for chunked in (False, True)}
    monkeypatch.setattr(server_mode.install_module, "install", install)
    monkeypatch.setattr(server_mode, "require_launch_checkpoint", lambda builder: None)
    monkeypatch.setattr(prefill, "install", lambda installed, model, mesh, log=None: "prefill")
    builder = types.SimpleNamespace(identity=types.SimpleNamespace(expert_residency=server_mode.EXPERT_RESIDENCY), mesh_device="mesh")
    for chunked, mode in modes.items():
        seen.clear()
        mode.install_hook(builder, types.SimpleNamespace(model="model"), "state")
        assert seen.get("hub_reserve") == (prefill.HUB_RESERVE if chunked else None)
        assert seen.get("hub_spare") == (prefill.HUB_SPARE if chunked else None)
        assert mode.prefill == ("prefill" if chunked else None)


def test_install_dispatches_both_post_forms_on_banks_and_restores_them(monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.expert_rows import op as expert_rows
    from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module

    monkeypatch.setattr(prefill, "tp_expert_mapping", lambda mesh: "mapping")
    monkeypatch.setattr(expert_rows, "worker_cores", lambda mesh: [(0, 0)])
    seen = []
    monkeypatch.setattr(prefill, "routed_local_sum", lambda *a, **k: seen.append(("banks", k["sparse_rows"])) or "local sum")
    before = moe_module.Qwen38TTNNMoE._routed_local_sum, moe_module.Qwen38TTNNMoE._routed_partial
    model = types.SimpleNamespace(layers=[types.SimpleNamespace(expert_streamer=None)])
    installed = types.SimpleNamespace(one=types.SimpleNamespace(t={0: {"w": "b"}}))
    prefill.install(installed, model, mesh=None)
    try:
        moe = object.__new__(moe_module.Qwen38TTNNMoE)
        banks = prefill.Banks(0, "b")
        assert moe._routed_local_sum("x", "r", banks, banks, "shared", phase_observer=None, sparse_rows="rows") == "local sum"
        assert seen == [("banks", "rows")]
    finally:
        prefill.uninstall(model)
    assert (moe_module.Qwen38TTNNMoE._routed_local_sum, moe_module.Qwen38TTNNMoE._routed_partial) == before

def test_prepare_builds_the_lazy_ccl_manager_and_nothing_else():
    calls = []
    prefill.prepare(types.SimpleNamespace(tt_ccl=types.SimpleNamespace(_resolve=lambda: calls.append("ccl"))))
    prefill.prepare(types.SimpleNamespace())  # a builder without one: nothing to do
    assert calls == ["ccl"]


def test_same_buffer_compares_buffers_not_objects():
    class Mc:
        def __init__(self, kind):
            self.buffer_type = kind

    class T:
        def __init__(self, address, kind="dram"):
            self.address, self.kind = address, kind

        def buffer_address(self):
            return self.address

        def memory_config(self):
            return Mc(self.kind)

    a = T(100)
    assert prefill._same_buffer(a, a)
    assert prefill._same_buffer(a, T(100))
    assert not prefill._same_buffer(a, T(100, "l1"))
    assert not prefill._same_buffer(a, T(200))
    assert not prefill._same_buffer(a, object())


def test_freed_reports_the_body_error_when_the_region_cannot_come_back(monkeypatch):
    import contextlib as _contextlib

    logs = []
    room = prefill.HubRoom.__new__(prefill.HubRoom)
    room.one, room.step, room.mesh, room.size, room.log = types.SimpleNamespace(hub_t="hub"), None, None, 1, logs.append
    room.address, room.released, room.frees, room.keeps, room.mapped = 0, False, 0, 0, True
    monkeypatch.setattr(room, "layout", lambda: None)

    def allocate(saved):
        raise RuntimeError("came back elsewhere")

    monkeypatch.setattr(room, "_allocate", allocate)
    fake_ttnn = types.SimpleNamespace(synchronize_device=lambda mesh: None, from_device=lambda t: "saved", deallocate=lambda t: None)
    monkeypatch.setitem(__import__("sys").modules, "ttnn", fake_ttnn)
    try:
        with room.freed():
            raise ValueError("the body")
    except ValueError as exc:
        assert str(exc) == "the body"
    else:
        raise AssertionError("the body's error must propagate")
    assert logs and "came back elsewhere" in logs[-1] and room.frees == 0


def test_install_runs_the_layers_moe_unfenced_and_uninstall_restores_it(monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.expert_rows import op as expert_rows
    from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module

    monkeypatch.setattr(prefill, "tp_expert_mapping", lambda mesh: "mapping")
    monkeypatch.setattr(expert_rows, "worker_cores", lambda mesh: [(0, 0)])
    fenced, unfenced = moe_module.Qwen38TTNNMoESyncPolicy.CORRECTNESS_FENCED, moe_module.Qwen38TTNNMoESyncPolicy.RESIDENT_ASYNC
    layer = types.SimpleNamespace(expert_streamer=None, mlp=types.SimpleNamespace(synchronization_policy=fenced))
    model = types.SimpleNamespace(layers=[layer])
    prefill.install(types.SimpleNamespace(one=types.SimpleNamespace(t={0: {"w": "b"}})), model, mesh=None)
    try:
        assert layer.mlp.synchronization_policy is unfenced
    finally:
        prefill.uninstall(model)
    assert layer.mlp.synchronization_policy is fenced
