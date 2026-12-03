# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttnn.parallel_load integration with a built ttnn.

The host-only tests need no device.  ``test_upload_matches_the_one_call_load`` checks, on a
device, that the GIL-free upload path produces the same tensor and placement as the native
one-call ``load_tensor_flatbuffer(file, device)``.
"""

import pytest
import torch

import ttnn
from ttnn.operations import core


def _counting_source(value):
    calls = []

    def source():
        calls.append(1)
        return value

    return source, calls


def test_as_tensor_calls_a_lazy_source_only_on_a_cache_miss(tmp_path):
    value = torch.arange(32 * 64, dtype=torch.float32).reshape(32, 64).bfloat16()
    cache = str(tmp_path / "w")

    source, calls = _counting_source(value)
    first = ttnn.as_tensor(source, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, cache_file_name=cache)
    assert len(calls) == 1

    source, calls = _counting_source(value)
    second = ttnn.as_tensor(source, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, cache_file_name=cache)
    assert calls == []  # a warm cache never reads the checkpoint
    assert torch.equal(ttnn.to_torch(first), ttnn.to_torch(second))


def test_as_tensor_still_takes_a_plain_tensor_and_no_cache(tmp_path):
    value = torch.ones(32, 32, dtype=torch.bfloat16)
    source, calls = _counting_source(value)
    lazy = ttnn.as_tensor(source, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    plain = ttnn.as_tensor(value, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    assert len(calls) == 1 and torch.equal(ttnn.to_torch(lazy), ttnn.to_torch(plain))


def test_as_tensor_rebuilds_a_corrupt_cache_from_the_lazy_source(tmp_path):
    value = torch.full((32, 32), 3.0, dtype=torch.bfloat16)
    cache = str(tmp_path / "w")
    ttnn.as_tensor(value, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, cache_file_name=cache)
    (path,) = tmp_path.glob("w*.tensorbin")
    path.write_bytes(b"not a flatbuffer")
    source, calls = _counting_source(value)
    rebuilt = ttnn.as_tensor(source, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, cache_file_name=cache)
    assert len(calls) == 1 and torch.equal(ttnn.to_torch(rebuilt), value)


@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG])
def test_upload_matches_the_one_call_load(device, tmp_path, monkeypatch, memory_config):
    value = torch.randn(64, 128).bfloat16()
    host = ttnn.from_torch(value, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=memory_config)
    path = str(tmp_path / "w.tensorbin")
    ttnn._ttnn.tensor.dump_tensor_flatbuffer(path, host)

    monkeypatch.setenv("TT_PARALLEL_LOAD", "0")
    native = core._load_flatbuffer(path, device)
    monkeypatch.setenv("TT_PARALLEL_LOAD", "1")
    split = core._load_flatbuffer(path, device)

    assert split.storage_type() == native.storage_type() == ttnn.StorageType.DEVICE
    assert split.memory_config() == native.memory_config()
    assert torch.equal(ttnn.to_torch(split), ttnn.to_torch(native))
