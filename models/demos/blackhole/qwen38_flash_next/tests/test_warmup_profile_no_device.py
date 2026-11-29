"""tools/warmup_profile.py against a fake ttnn module and layer class (no device)."""

from __future__ import annotations

import json
import types

from models.demos.blackhole.qwen38_flash_next.tools import warmup_profile


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class FakeMesh:
    def __init__(self):
        self.entries = 5

    def num_program_cache_entries(self):
        return self.entries


def _fakes(clock, mesh):
    def synchronize_device(device):
        clock.now += 0.25

    def to_torch(tensor):
        clock.now += 0.5
        return tensor

    def from_device(tensor, blocking=True):
        clock.now += 10.0
        return tensor

    module = types.SimpleNamespace(synchronize_device=synchronize_device, to_torch=to_torch, from_device=from_device)

    class Layer:
        def __init__(self, index):
            self.layer_index = index
            self.layer_type = types.SimpleNamespace(value="linear_attention")

        def forward_decode_generic(self, residual):
            clock.now += 0.01
            if self.layer_index == 0:
                mesh.entries += 3
            return residual

    return module, Layer


def test_phases_split_host_and_device_and_layers_record_program_growth(tmp_path):
    clock, mesh = Clock(), FakeMesh()
    module, Layer = _fakes(clock, mesh)
    original_sync = module.synchronize_device
    path = tmp_path / "profile.jsonl"
    profile = warmup_profile.WarmupProfile(str(path), ttnn_module=module, layer_class=Layer, clock=clock)
    profile.install()
    assert module.synchronize_device is not original_sync and module.synchronize_device.__wrapped__ is original_sync
    profile.marker("before-chat-warm-pass")
    module.synchronize_device(mesh)  # also learns the mesh
    Layer(0).forward_decode_generic("r")
    Layer(1).forward_decode_generic("r")
    module.to_torch("t")
    module.from_device("t", blocking=False)  # not wrapped: not counted as a wait
    clock.now += 1.0
    profile.marker("chat-server-ready")
    assert module.synchronize_device is original_sync  # uninstalled at ready
    records = [json.loads(line) for line in path.read_text().splitlines()]
    phase = [r for r in records if r["kind"] == "phase" and r["phase"] == "before-chat-warm-pass"][0]
    assert phase["device_wait_s"] == 0.75 and phase["wait_calls"] == 2 and phase["entries_at_end"] == 8
    assert round(phase["wall_s"], 2) == 11.77
    layers = [r for r in records if r["kind"] == "layer"]
    assert [(r["layer_index"], r["entries_before"], r["entries_after"]) for r in layers] == [(0, 5, 8), (1, 8, 8)]
    assert all(r["phase"] == "before-chat-warm-pass" and r["method"] == "forward_decode_generic" for r in layers)


def test_off_without_the_variable(monkeypatch):
    monkeypatch.delenv(warmup_profile.ENV, raising=False)
    assert warmup_profile.from_environment({}) is None
    assert "from_device" not in warmup_profile.WAIT_FUNCTIONS
