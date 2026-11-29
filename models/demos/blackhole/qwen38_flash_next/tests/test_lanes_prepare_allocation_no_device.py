# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The lanes prepare's allocation switches without a device: the legacy switch, the direct host slot, the device-zero
sample windows and the sample check (``tools/qwen38_lanes_session.py``)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tools import qwen38_lanes_session as session_module
from models.demos.blackhole.qwen38_flash_next.ttnn import lanes as lanes_module


@pytest.mark.parametrize(
    "value,legacy",
    (
        (None, False),
        ("", False),
        ("0", False),
        ("off", False),
        ("1", True),
        ("true", True),
        (" YES ", True),
        ("on", True),
    ),
)
def test_legacy_prepare_switch(monkeypatch, value, legacy) -> None:
    if value is None:
        monkeypatch.delenv(lanes_module.LEGACY_PREPARE_ENV, raising=False)
    else:
        monkeypatch.setenv(lanes_module.LEGACY_PREPARE_ENV, value)
    assert lanes_module.legacy_lane_prepare() is legacy


def test_host_tensor_like_copies_the_template_spec_and_topology(monkeypatch) -> None:
    calls = []

    class Host:
        def __init__(self, spec):
            self.spec, self.topology = spec, None

        def update_tensor_topology(self, topology):
            self.topology = topology

    def allocate(spec, mesh):
        calls.append((spec, mesh))
        return Host(spec)

    monkeypatch.setattr(lanes_module, "ttnn", SimpleNamespace(allocate_tensor_on_host=allocate))
    template = SimpleNamespace(spec="spec-of-slot-0", tensor_topology=lambda: "topology-of-slot-0")
    tensor = lanes_module.host_tensor_like(template, "mesh")
    assert calls == [("spec-of-slot-0", "mesh")]
    assert tensor.spec == "spec-of-slot-0" and tensor.topology == "topology-of-slot-0"


@pytest.mark.parametrize(
    "height,windows",
    (
        (32, [(0, 32)]),
        (16416, [(0, 32), (8192, 8224), (16384, 16416)]),
        (6 * 65536 + 4096, [(0, 32), (198656, 198688), (397280, 397312)]),
    ),
)
def test_zero_windows_sample_the_start_the_middle_and_the_end(height, windows) -> None:
    tensor = SimpleNamespace(shape=(1, 1, height, 512))
    assert session_module._zero_windows(tensor, session_module.ZERO_CHECK_ROWS) == windows


class _Device:
    """A device tensor over one host tensor: ``device()`` is None once released, as for a freed buffer."""

    def __init__(self, host: torch.Tensor) -> None:
        self.host, self.alive = host, True

    @property
    def shape(self):
        return tuple(self.host.shape)

    def device(self):
        return "mesh" if self.alive else None


def _fake_slicing(monkeypatch, host: torch.Tensor):
    """``ttnn.slice`` as ``slice.cpp`` does it (the whole tensor returns its INPUT; a window is a copy), ``clone``,
    ``deallocate`` (frees: the tensor's ``device()`` becomes None), for both the session and ``lanes.slice_owned``;
    ``_device_rows`` the four devices' copies of a window."""

    released = []

    def slice_(tensor, start, end, memory_config=None):
        if all(v == 0 for v in start) and tuple(end) == tensor.shape:
            return tensor  # the no-op path
        return _Device(tensor.host[tuple(slice(a, b) for a, b in zip(start, end))].clone())

    def deallocate(part):
        assert part.alive, "double deallocation"
        part.alive = False
        released.append(part.shape)

    fake = SimpleNamespace(
        TILE_SIZE=32,
        DRAM_MEMORY_CONFIG="DRAM",
        slice=slice_,
        clone=lambda tensor, memory_config=None: _Device(tensor.host.clone()),
        deallocate=deallocate,
    )
    monkeypatch.setattr(session_module, "ttnn", fake)
    monkeypatch.setattr(lanes_module, "ttnn", fake)
    monkeypatch.setattr(session_module, "_device_rows", lambda part: [part.host.clone() for _ in range(4)])
    return _Device(host), released


def test_device_zero_check_passes_zeros_and_names_the_switch_on_a_stale_byte(monkeypatch) -> None:
    host = torch.zeros(1, 1, 4096, 512, dtype=torch.bfloat16)
    tensor, released = _fake_slicing(monkeypatch, host)
    assert session_module._assert_device_zeros("QSA lane packed KV cache", tensor) == 3 * 32
    assert released == [(1, 1, 32, 512)] * 3
    host[0, 0, 4095, 7] = -0.0  # a sign bit is not a zero bit pattern
    with pytest.raises(session_module.Qwen38LanesSessionError, match="QWEN38_LANES_LEGACY_PREPARE=1"):
        session_module._assert_device_zeros("QSA lane packed KV cache", tensor)
    assert len(released) == 6  # the failing window is released too
    assert tensor.alive and tensor.device() is not None  # never the sampled tensor itself


@pytest.mark.parametrize("shape", ((1, 6, 32, 512), (1, 6, 32, 128), (1, 1, 30, 512)))
def test_device_zero_check_never_releases_a_whole_window_tensor(monkeypatch, shape) -> None:
    """A staging tile or raw-key ring (32 rows: one window is the whole tensor) is read through an owned copy;
    the lane state stays device resident (the first verify pass found layer 3's staging freed, 2026-11-29)."""

    tensor, released = _fake_slicing(monkeypatch, torch.zeros(shape, dtype=torch.bfloat16))
    assert session_module._assert_device_zeros("QSA lane KV staging", tensor) == shape[2]
    assert released == [shape]  # the clone
    assert tensor.alive and tensor.device() is not None
