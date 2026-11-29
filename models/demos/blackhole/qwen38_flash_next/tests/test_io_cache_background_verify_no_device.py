# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The model I/O cache's background verification: a background digest is taken only for the exact file it hashed.

``Qwen38IOCache.start_background_verification`` hashes every manifest artifact on a small pool; ``_artifact`` then
returns without hashing when that digest equals the manifest's and the file at the path is the one that was hashed,
and otherwise runs the synchronous size/hash check, whose error is the established one.
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("ttnn")

from models.demos.blackhole.qwen38_flash_next.checkpoint import (  # noqa: E402
    CHECKPOINT_FILE_MANIFEST_SHA256,
    CHECKPOINT_TENSOR_MANIFEST_SHA256,
    PINNED_CHECKPOINT_REVISION,
)
from models.demos.blackhole.qwen38_flash_next.config import CONFIG_SHA256  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn import embedding  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import Qwen38MeshContract  # noqa: E402

PHYSICAL_IDS = (0, 1, 2, 3)
ARTIFACTS = {"embedding": 3 << 20, "lm-head-chunk-00": (1 << 20) + 17, "lm-head-chunk-01": 4096}


def _cache(tmp_path):
    identity = embedding.Qwen38IOCacheIdentity(
        checkpoint_revision=PINNED_CHECKPOINT_REVISION,
        checkpoint_config_sha256=CONFIG_SHA256,
        checkpoint_file_manifest_sha256=CHECKPOINT_FILE_MANIFEST_SHA256,
        checkpoint_hash_manifest_sha256=CHECKPOINT_TENSOR_MANIFEST_SHA256,
        tt_metal_revision="1" * 40,
        ttnn_runtime_sha256="2" * 64,
        mesh_shape=(1, 4),
        physical_ids=PHYSICAL_IDS,
    )
    return embedding.Qwen38IOCache(tmp_path, identity, Qwen38MeshContract(PHYSICAL_IDS))


def _published(tmp_path):
    """A cache whose manifest records three artifacts, written and hashed the way ``load_or_create`` publishes."""

    cache = _cache(tmp_path)
    cache.root.mkdir(parents=True)
    for index, (name, size) in enumerate(ARTIFACTS.items()):
        path = cache.root / f"{name}.tensorbin"
        path.write_bytes(bytes((index * 31 + offset) % 251 for offset in range(size)))
        cache._record(
            embedding._IOArtifact(
                name=name,
                relative_path=path.name,
                sha256=embedding._sha256(path),
                bytes=size,
                global_shape=(1,),
                local_shape=(1,),
                layout="Layout.TILE",
                placement="replicated",
                shard_dim=0,
            )
        )
    return cache


def _forbid_synchronous_hash(monkeypatch):
    def refuse(path, *args, **kwargs):
        raise AssertionError(f"synchronous hash of {path}")

    monkeypatch.setattr(embedding, "_sha256", refuse)


def test_background_digests_vouch_for_unchanged_artifacts(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(embedding.IO_BACKGROUND_VERIFY_VARIABLE, raising=False)
    cache = _published(tmp_path)
    reader = _cache(tmp_path)  # a new process's cache object over the same root
    assert reader.start_background_verification() == len(ARTIFACTS)
    _forbid_synchronous_hash(monkeypatch)
    for name, size in ARTIFACTS.items():
        artifact = reader._artifact(name)
        assert artifact.name == name and artifact.bytes == size
    assert reader._background == {}  # every digest was used once
    del cache


def test_a_digest_matches_the_hasher_the_manifest_used(tmp_path) -> None:
    cache = _published(tmp_path)
    for name in ARTIFACTS:
        path = cache.root / f"{name}.tensorbin"
        digest, signature = embedding._hash_with_signature(path)
        assert digest == embedding._sha256(path) and signature[2] == path.stat().st_size


@pytest.mark.parametrize("change", ("rewrite_same_bytes", "flip_one_byte", "replace_file"))
def test_a_file_changed_after_its_background_hash_is_checked_synchronously(
    tmp_path, monkeypatch, expect_error, change
) -> None:
    monkeypatch.delenv(embedding.IO_BACKGROUND_VERIFY_VARIABLE, raising=False)
    _published(tmp_path)
    reader = _cache(tmp_path)
    reader.start_background_verification()
    reader._background["embedding"].result()  # the background hash has finished before the change
    path = reader.root / "embedding.tensorbin"
    data = bytearray(path.read_bytes())
    if change == "flip_one_byte":
        data[12345] ^= 0x40
    if change == "replace_file":
        replacement = path.with_suffix(".new")
        replacement.write_bytes(bytes(data))
        os.replace(replacement, path)
    else:
        stat = path.stat()
        path.write_bytes(bytes(data))
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    synchronous = []
    original = embedding._sha256
    monkeypatch.setattr(embedding, "_sha256", lambda p, *a, **k: synchronous.append(p) or original(p, *a, **k))
    if change == "flip_one_byte":
        with expect_error(RuntimeError, "failed size/hash verification"):  # the established error
            reader._artifact("embedding")
    else:
        assert reader._artifact("embedding").name == "embedding"
    assert synchronous == [path]


def test_a_corrupt_artifact_fails_with_the_established_error(tmp_path, monkeypatch, expect_error) -> None:
    monkeypatch.delenv(embedding.IO_BACKGROUND_VERIFY_VARIABLE, raising=False)
    cache = _published(tmp_path)
    path = cache.root / "lm-head-chunk-00.tensorbin"
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01
    path.write_bytes(bytes(data))
    reader = _cache(tmp_path)
    reader.start_background_verification()
    with expect_error(RuntimeError, "failed size/hash verification"):
        reader._artifact("lm-head-chunk-00")
    assert reader._artifact("embedding").name == "embedding"


def test_switched_off_or_without_a_manifest_nothing_is_queued(tmp_path, monkeypatch, expect_error) -> None:
    _published(tmp_path)
    monkeypatch.setenv(embedding.IO_BACKGROUND_VERIFY_VARIABLE, "0")
    reader = _cache(tmp_path)
    assert reader.start_background_verification() == 0 and reader._background == {}
    assert reader._artifact("embedding").name == "embedding"  # the synchronous check
    monkeypatch.setenv(embedding.IO_BACKGROUND_VERIFY_VARIABLE, "yes")
    with expect_error(ValueError, embedding.IO_BACKGROUND_VERIFY_VARIABLE):
        reader.start_background_verification()
    monkeypatch.delenv(embedding.IO_BACKGROUND_VERIFY_VARIABLE)
    assert _cache(tmp_path / "empty").start_background_verification() == 0


def test_the_builder_starts_the_verification_when_it_constructs_the_cache() -> None:
    import inspect

    from models.demos.blackhole.qwen38_flash_next.ttnn import builder

    source = inspect.getsource(builder.Qwen38TTNNBuilder.__init__)
    construct = source.index("self.io_cache = Qwen38IOCache(io_cache_root, io_identity, mesh_contract)")
    assert source.index("self.io_cache.start_background_verification()") > construct
