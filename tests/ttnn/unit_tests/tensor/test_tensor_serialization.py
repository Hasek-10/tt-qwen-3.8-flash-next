# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

import os
import pathlib

import torch
import numpy as np

import ttnn
from tests.ttnn.utils_for_testing import tt_dtype_to_torch_dtype, TORCH_INTEGER_DTYPES

pytestmark = pytest.mark.use_module_device


@pytest.mark.parametrize("shape", [(2, 3, 64, 96)])
@pytest.mark.parametrize(
    "tt_dtype",
    [
        ttnn.uint16,
        ttnn.uint32,
        ttnn.float32,
        ttnn.bfloat16,
        ttnn.bfloat8_b,
        ttnn.bfloat4_b,
    ],
)
def test_serialization(tmp_path, shape, tt_dtype):
    torch.manual_seed(0)

    dtype = tt_dtype_to_torch_dtype[tt_dtype]

    if dtype in TORCH_INTEGER_DTYPES:
        torch_tensor = torch.randint(0, 1024, shape, dtype=dtype)
    else:
        torch_tensor = torch.rand(shape, dtype=dtype)

    tt_tensor = ttnn.Tensor(torch_tensor, tt_dtype)

    file_name = tmp_path / pathlib.Path("tensor.tensorbin")
    ttnn.dump_tensor(str(file_name), tt_tensor)
    torch_tensor_from_file = ttnn.load_tensor(str(file_name)).to_torch()

    torch_tensor_from_file = torch_tensor_from_file.to(torch_tensor.dtype)

    assert torch_tensor.dtype == torch_tensor_from_file.dtype
    assert torch_tensor.shape == torch_tensor_from_file.shape

    allclose_kwargs = {}
    if tt_dtype == ttnn.bfloat8_b:
        allclose_kwargs = dict(atol=1e-2)
    elif tt_dtype == ttnn.bfloat4_b:
        allclose_kwargs = dict(atol=0.2)

    passing = torch.allclose(torch_tensor, torch_tensor_from_file, **allclose_kwargs)
    assert passing


def test_large_read_only_file_backed_tensor_upload(tmp_path, device):
    # Deliberately ungated. Uploading a read-only file mapping must produce the right tensor on every
    # system: with device-read-only pinning it takes the pinned path, and without it (older KMD, no
    # IOMMU, or pinning disabled) try_pin returns nullptr and the upload falls back to a copy. Gating
    # this on the KMD version would have left the fallback path -- the one every current CI runner
    # takes -- with no coverage at all.
    # 1024 * 9216 * 4 bytes = 36 MiB, above Metal's 32 MiB pinned H2D threshold.
    shape = (1, 1, 1024, 9216)
    # Position-dependent values, not a constant fill: a uniform buffer compares equal even if the pinned
    # path transfers the wrong offset, repeats a page, or drops the mapping's base offset.
    torch_tensor = torch.arange(1024 * 9216, dtype=torch.float32).reshape(shape)
    host_tensor = ttnn.from_torch(torch_tensor, dtype=ttnn.float32)
    file_name = tmp_path / "large_read_only.tensorbin"
    ttnn.dump_tensor(str(file_name), host_tensor)

    # load_tensor opens the file O_RDONLY and maps it PROT_READ | MAP_SHARED (MAP_PRIVATE where the
    # filesystem refuses a shared mapping) before uploading.
    device_tensor = ttnn.load_tensor(str(file_name), device=device)
    result = ttnn.to_torch(device_tensor)
    assert torch.equal(result, torch_tensor)


def _dump_host_tensor(directory, name="tensor.tensorbin", seed=0):
    torch.manual_seed(seed)
    torch_tensor = torch.rand((1, 1, 64, 96), dtype=torch.bfloat16)
    file_name = directory / name
    ttnn.dump_tensor(str(file_name), ttnn.from_torch(torch_tensor, dtype=ttnn.bfloat16))
    return file_name, torch_tensor


def _mapping_permissions(file_name):
    """The permission fields of this process's mappings of `file_name`, from /proc/self/maps."""
    target = os.path.realpath(file_name)
    permissions = []
    with open("/proc/self/maps") as maps:
        for line in maps:
            fields = line.rstrip("\n").split(maxsplit=5)
            if len(fields) == 6 and fields[5] == target:
                permissions.append(fields[1])
    return permissions


def test_load_tensor_maps_the_file_shared(tmp_path):
    """load_tensor maps the file MAP_SHARED (r--s). A device-read-only pin of a MAP_PRIVATE file mapping first
    copies every page, and where the page cache holds the file in PMD-sized folios it never returns on kernels
    without the PMD unshare fix (ttnn/core/tensor/flatbuffer/tensor_file_io.hpp)."""
    file_name, torch_tensor = _dump_host_tensor(tmp_path)
    loaded = ttnn.load_tensor(str(file_name))
    assert _mapping_permissions(file_name) == ["r--s"]
    assert torch.equal(ttnn.to_torch(loaded), torch_tensor)


def test_dump_tensor_replaces_a_loaded_file(tmp_path):
    """Dumping over a file a tensor was loaded from replaces the file instead of rewriting it: the loaded tensor,
    which maps the old file, keeps its contents, and no temporary file is left behind."""
    file_name, original = _dump_host_tensor(tmp_path, seed=0)
    loaded = ttnn.load_tensor(str(file_name))
    inode = file_name.stat().st_ino
    _, replacement = _dump_host_tensor(tmp_path, seed=1)
    assert not torch.equal(original, replacement)
    assert file_name.stat().st_ino != inode
    assert torch.equal(ttnn.to_torch(loaded), original)
    assert torch.equal(ttnn.to_torch(ttnn.load_tensor(str(file_name))), replacement)
    assert sorted(path.name for path in tmp_path.iterdir()) == [file_name.name]


@pytest.mark.parametrize("mode", [0o600, 0o664])
def test_dump_tensor_keeps_the_replaced_files_permissions(tmp_path, mode):
    """The replacement gets the replaced file's exact mode, so under umask 022 replacing a 0600 cache file does not
    publish it as 0644 and replacing a 0664 one does not drop group write; a new file still follows the umask."""
    file_name, torch_tensor = _dump_host_tensor(tmp_path)
    file_name.chmod(mode)
    old_umask = os.umask(0o022)
    try:
        _dump_host_tensor(tmp_path)
        fresh, _ = _dump_host_tensor(tmp_path, name="fresh.tensorbin")
    finally:
        os.umask(old_umask)
    assert file_name.stat().st_mode & 0o777 == mode
    assert fresh.stat().st_mode & 0o777 == 0o644
    assert torch.equal(ttnn.to_torch(ttnn.load_tensor(str(file_name))), torch_tensor)


core_ranges = ttnn.num_cores_to_corerangeset(56, [8, 7], True)


@pytest.mark.parametrize(
    "tensor_spec",
    [
        ttnn.TensorSpec((1, 2, 3, 4), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
        ttnn.TensorSpec((2, 3, 10, 20), ttnn.float32, ttnn.TILE_LAYOUT),
        ttnn.TensorSpec((2, 3, 10, 20), ttnn.float32, ttnn.TILE_LAYOUT, tile=ttnn.Tile([16, 16])),
        ttnn.TensorSpec((2, 3, 10, 20), ttnn.float32, ttnn.TILE_LAYOUT, buffer_type=ttnn.BufferType.L1),
        ttnn.TensorSpec(
            (2, 3, 40, 50), ttnn.float32, ttnn.TILE_LAYOUT, buffer_type=ttnn.BufferType.L1
        ).sharded_across_dims_except([0], core_ranges),
        ttnn.TensorSpec((2, 3, 40, 50), ttnn.float32, ttnn.TILE_LAYOUT, buffer_type=ttnn.BufferType.L1).block_sharded(
            core_ranges
        ),
        ttnn.TensorSpec((2, 3, 40, 50), ttnn.float32, ttnn.TILE_LAYOUT, buffer_type=ttnn.BufferType.L1).height_sharded(
            core_ranges
        ),
        ttnn.TensorSpec((2, 3, 40, 50), ttnn.float32, ttnn.TILE_LAYOUT, buffer_type=ttnn.BufferType.L1).width_sharded(
            core_ranges
        ),
        ttnn.TensorSpec((2, 3, 40, 50), ttnn.float32, ttnn.TILE_LAYOUT, buffer_type=ttnn.BufferType.L1).sharded(
            (1, 37, 37), core_ranges, ttnn.ShardShapeAlignment.RECOMMENDED
        ),
    ],
)
def test_sharded_tensor_serialization(tmp_path, device, tensor_spec):
    torch.manual_seed(0)
    dtype = tt_dtype_to_torch_dtype[tensor_spec.dtype]
    py_tensor = torch.rand(list(tensor_spec.shape), dtype=dtype)
    tt_tensor = ttnn.from_torch(py_tensor, spec=tensor_spec, device=device)
    file_name = tmp_path / pathlib.Path("tensor.tensorbin")
    ttnn.dump_tensor(str(file_name), tt_tensor)
    ttnn_tensor_from_file = ttnn.load_tensor(str(file_name), device=device)
    assert ttnn_tensor_from_file.spec == tensor_spec
    torch_tensor_from_file = ttnn.to_torch(ttnn_tensor_from_file)
    assert torch.allclose(py_tensor, torch_tensor_from_file)
