# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The dense cache key follows the bytes, not the commit (ttnn/dense_cache.py); no device, no ttnn import."""

from __future__ import annotations

import ast
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import dense_cache as dc

REPO = dc.REPO_ROOT
Q38 = "models/demos/blackhole/qwen38_flash_next"
PKG = "models.demos.blackhole.qwen38_flash_next"
RUNTIME = "b" * 64
COMMIT = "c" * 40

# The symbols whose code builds each dense cache entry (a weights class's from_checkpoint, the prefill residents'
# builder, the model-I/O cache): the guard below proves every cached as_tensor call is reached from one of them.
WRITER_ROOTS = (
    (f"{Q38}/ttnn/gdn.py", "Qwen38TTNNGDNWeights"),
    (f"{Q38}/ttnn/gr.py", "Qwen38TTNNGatedResidualWeights"),
    (f"{Q38}/ttnn/moe.py", "Qwen38TTNNMoEWeights"),
    (f"{Q38}/ttnn/qsa.py", "Qwen38TTNNQSAWeights"),
    (f"{Q38}/ttnn/ple.py", "Qwen38TTNNPLEWeights"),
    (f"{Q38}/ttnn/final_mixer.py", "Qwen38TTNNFinalMixerWeights"),
    (f"{Q38}/ttnn/mtp.py", "Qwen38TTNNMTPInputWeights"),
    (f"{Q38}/ttnn/prefill_dense.py", "build_prefill_dense_weights"),
    (f"{Q38}/ttnn/embedding.py", "Qwen38IOCache"),
    (f"{Q38}/ttnn/embedding.py", "Qwen38TTNNModelIOWeights"),
    (f"{Q38}/ttnn/vision_weights.py", "tower_weights"),
)
# Cached as_tensor calls that are not the dense caches: the BF4 expert cache has its own converter-digest identity.
OTHER_CACHES = {f"{Q38}/ttnn/bf4.py"}


def _copy_sources(root: Path, extra: tuple[str, ...] = ()) -> None:
    for relative in dc.DENSE_CACHE_SOURCES + extra:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / relative, target)


def _revision(root: Path, *, runtime: str = RUNTIME, native=(("_ttnncpp.so", "1" * 64), ("libtt_metal.so", "2" * 64))):
    return dc.dense_cache_revision(
        ttnn_runtime_sha256=runtime, sources=dc.dense_cache_source_identity(root), native=tuple(native)
    )


def test_revision_ignores_files_outside_the_converter_sources(tmp_path: Path) -> None:
    unrelated = (f"{Q38}/tests/test_dense_cache_key_no_device.py", f"{Q38}/tools/run_qwen38_chat_server.sh")
    _copy_sources(tmp_path, unrelated)
    before = _revision(tmp_path)
    for relative in unrelated:
        with (tmp_path / relative).open("a") as stream:
            stream.write("\n# an unrelated edit\n")
    assert _revision(tmp_path) == before
    assert len(before) == 40 and all(character in "0123456789abcdef" for character in before)


@pytest.mark.parametrize("relative", dc.DENSE_CACHE_SOURCES)
def test_revision_changes_with_every_converter_source(tmp_path: Path, relative: str) -> None:
    _copy_sources(tmp_path)
    before = _revision(tmp_path)
    with (tmp_path / relative).open("a") as stream:
        stream.write("\n# a converter edit\n")
    assert _revision(tmp_path) != before


def test_revision_changes_with_the_format_the_runtime_and_the_native_libraries(tmp_path: Path) -> None:
    _copy_sources(tmp_path)
    sources = dc.dense_cache_source_identity(tmp_path)
    native = (("_ttnncpp.so", "1" * 64), ("libtt_metal.so", "2" * 64))
    base = dc.dense_cache_revision(ttnn_runtime_sha256=RUNTIME, sources=sources, native=native)
    assert dc.dense_cache_revision(ttnn_runtime_sha256=RUNTIME, sources=sources, native=native) == base
    assert dc.dense_cache_revision(ttnn_runtime_sha256="d" * 64, sources=sources, native=native) != base
    assert (
        dc.dense_cache_revision(
            ttnn_runtime_sha256=RUNTIME,
            sources=sources,
            native=native,
            format_version=dc.DENSE_CACHE_FORMAT_VERSION + 1,
        )
        != base
    )
    rebuilt = (("_ttnncpp.so", "1" * 64), ("libtt_metal.so", "3" * 64))
    assert dc.dense_cache_revision(ttnn_runtime_sha256=RUNTIME, sources=sources, native=rebuilt) != base


def _payload(*, commit: str = COMMIT, checkpoint_index: str = "e" * 64) -> dict:
    return {
        "provenance": {
            "checkpoint_revision": "pinned",
            "checkpoint_index_sha256": checkpoint_index,
            "tt_metal_sha": commit,
            "ttnn_runtime_sha256": RUNTIME,
            "format_version": 1,
        },
        "mesh_shape": [1, 4],
        "physical_ids": [1, 0, 3, 2],
        "qsa_cache_capacity": 65536,
    }


def _identity(mode: str = "content", revision: str = "a" * 40) -> dc.DenseCacheIdentity:
    return dc.DenseCacheIdentity(mode, revision, dc.DENSE_CACHE_FORMAT_VERSION, (), ())


def test_root_key_drops_the_commit_and_keeps_every_other_field() -> None:
    identity = _identity()
    key = dc.dense_cache_root_key(_payload(), identity, legacy_key="0" * 64)
    assert dc.dense_cache_root_key(_payload(commit="f" * 40), identity, legacy_key="1" * 64) == key
    assert dc.dense_cache_root_key(_payload(checkpoint_index="9" * 64), identity, legacy_key="0" * 64) != key
    changed_mesh = _payload()
    changed_mesh["physical_ids"] = [0, 1, 2, 3]
    assert dc.dense_cache_root_key(changed_mesh, identity, legacy_key="0" * 64) != key
    assert dc.dense_cache_root_key(_payload(), _identity(revision="b" * 40), legacy_key="0" * 64) != key
    assert len(key) == 64 and key != "0" * 64


def test_root_key_is_a_new_namespace_and_the_commit_mode_is_the_old_key() -> None:
    from models.demos.blackhole.qwen38_flash_next.ttnn.builder import _payload_key

    payload = _payload()
    legacy = _payload_key(payload)
    assert dc.dense_cache_root_key(payload, _identity(), legacy_key=legacy) != legacy
    assert dc.dense_cache_root_key(payload, _identity("commit", COMMIT), legacy_key=legacy) == legacy
    with pytest.raises(dc.DenseCacheIdentityError):  # allow-pytest.raises: pure contract
        dc.dense_cache_root_key({"provenance": {}}, _identity(), legacy_key=legacy)


def test_mode_and_resolution(tmp_path: Path) -> None:
    assert dc.dense_cache_mode({}) == "content"
    assert dc.dense_cache_mode({dc.DENSE_CACHE_KEY_ENV: "Content"}) == "content"
    assert dc.dense_cache_mode({dc.DENSE_CACHE_KEY_ENV: "commit"}) == "commit"
    with pytest.raises(ValueError):  # allow-pytest.raises: pure contract
        dc.dense_cache_mode({dc.DENSE_CACHE_KEY_ENV: "head"})
    provenance = SimpleNamespace(tt_metal_sha=COMMIT, ttnn_runtime_sha256=RUNTIME)
    legacy = dc.resolve_dense_cache_identity(provenance, environ={dc.DENSE_CACHE_KEY_ENV: "commit"})
    assert (legacy.mode, legacy.revision) == ("commit", COMMIT)

    _copy_sources(tmp_path)
    libraries = tmp_path / "build" / "lib"
    libraries.mkdir(parents=True)
    for name in dc.NATIVE_LIBRARIES:
        (libraries / name).write_bytes(name.encode())
    maps = tmp_path / "maps"
    maps.write_text(
        "".join(f"7f00-7f01 r-xp 00000000 103:02 1 {libraries / name}\n" for name in dc.NATIVE_LIBRARIES)
        + "7f02-7f03 rw-p 00000000 00:00 0 [heap]\n"
    )
    content = dc.resolve_dense_cache_identity(provenance, environ={}, root=tmp_path, maps=maps)
    again = dc.resolve_dense_cache_identity(
        SimpleNamespace(tt_metal_sha="0" * 40, ttnn_runtime_sha256=RUNTIME), environ={}, root=tmp_path, maps=maps
    )
    assert content.mode == "content" and content.revision == again.revision != COMMIT
    assert [name for name, _ in content.native] == sorted(dc.NATIVE_LIBRARIES)
    assert content.summary()["sources"] == len(dc.DENSE_CACHE_SOURCES)


def test_native_libraries_come_from_the_process_maps(tmp_path: Path) -> None:
    one = tmp_path / "a" / "_ttnncpp.so"
    two = tmp_path / "b" / "_ttnncpp.so"
    metal = tmp_path / "a" / "libtt_metal.so"
    for path in (one, two, metal):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    maps = tmp_path / "maps"
    maps.write_text(f"1-2 r-xp 0 0:0 1 {one}\n1-2 r--p 0 0:0 1 {one}\n1-2 r-xp 0 0:0 1 {metal}\n")
    assert dc.loaded_native_libraries(maps) == {"_ttnncpp.so": one.resolve(), "libtt_metal.so": metal.resolve()}
    maps.write_text(f"1-2 r-xp 0 0:0 1 {one}\n")
    with pytest.raises(dc.DenseCacheIdentityError, match="not loaded"):  # allow-pytest.raises: pure contract
        dc.loaded_native_libraries(maps)
    maps.write_text(f"1-2 r-xp 0 0:0 1 {one}\n1-2 r-xp 0 0:0 1 {two}\n1-2 r-xp 0 0:0 1 {metal}\n")
    with pytest.raises(dc.DenseCacheIdentityError, match="more than one"):  # allow-pytest.raises: pure contract
        dc.loaded_native_libraries(maps)


# -- the guard: no dense converter escapes the digest -------------------------------------------------------------


def _path_of(module: str) -> Path | None:
    if module == "models" or module.startswith("models."):
        base = REPO / module.replace(".", "/")
    elif module == "ttnn" or module.startswith("ttnn."):
        base = REPO / "ttnn" / module.replace(".", "/")
    else:
        return None
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.exists():
            return candidate
    return None


def _module_name(path: Path) -> tuple[str, bool]:
    parts = list(path.relative_to(REPO).with_suffix("").parts)
    if parts[0] == "ttnn":
        parts = parts[1:]
    package = parts[-1] == "__init__"
    return ".".join(parts[:-1] if package else parts), package


_INFO: dict[Path, tuple[dict, dict]] = {}


def _info(path: Path) -> tuple[dict, dict]:
    if path not in _INFO:
        tree = ast.parse(path.read_text())
        module, package = _module_name(path)
        base_package = module if package else module.rsplit(".", 1)[0]
        imported: dict[str, tuple[str, str, str | None]] = {}
        definitions: dict[str, ast.AST] = {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                target = node.module or ""
                if node.level:
                    parts = base_package.split(".")
                    target = ".".join(parts[: len(parts) - (node.level - 1)] + ([node.module] if node.module else []))
                for alias in node.names:
                    imported[alias.asname or alias.name] = ("from", target, alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name if alias.asname else alias.name.split(".")[0]
                    imported[alias.asname or alias.name.split(".")[0]] = ("import", name, None)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                definitions[node.name] = node
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    if isinstance(target, ast.Name):
                        definitions[target.id] = node
        _INFO[path] = (imported, definitions)
    return _INFO[path]


def _reached_symbols() -> set[tuple[Path, str]]:
    """Every (file, top-level symbol) the writer roots' code reaches inside this package and ``ttnn.*``."""

    reached: set[tuple[Path, str]] = set()

    def internal(module: str) -> bool:  # every in-repo models package (qwen38 imports qwen36 helpers) and ttnn
        return module.startswith("models.") or module.startswith("ttnn.")

    def visit(path: Path | None, symbol: str | None) -> None:
        if path is None or (path, symbol or "<module>") in reached:
            return
        reached.add((path, symbol or "<module>"))
        imported, definitions = _info(path)
        if symbol is None:
            return
        if symbol not in definitions:
            if symbol in imported:
                follow(imported, symbol, [])
            return
        for node in ast.walk(definitions[symbol]):
            if isinstance(node, ast.Attribute):
                chain, value = [], node
                while isinstance(value, ast.Attribute):
                    chain.append(value.attr)
                    value = value.value
                if isinstance(value, ast.Name) and value.id in imported:
                    follow(imported, value.id, list(reversed(chain)))
            elif isinstance(node, ast.Name):
                if node.id in definitions and node.id != symbol:
                    visit(path, node.id)
                elif node.id in imported:
                    follow(imported, node.id, [])

    def through(module: str, chain: list[str]) -> tuple[Path | None, str | None]:
        current = module
        for attribute in chain:
            if _path_of(f"{current}.{attribute}") is not None:
                current = f"{current}.{attribute}"
                continue
            return _path_of(current), attribute
        return _path_of(current), None

    def follow(imported: dict, name: str, chain: list[str]) -> None:
        kind, module, attribute = imported[name]
        if kind == "from":
            if not internal(module):
                return
            if _path_of(f"{module}.{attribute}") is not None:
                visit(*through(f"{module}.{attribute}", chain))
            else:
                visit(_path_of(module), attribute)
        elif module == "ttnn":
            return  # ttnn's own Python on this path (as_tensor, from_torch, dump_tensor) is listed explicitly
        elif internal(module):
            visit(*through(module, chain))

    for relative, symbol in WRITER_ROOTS:
        visit(REPO / relative, symbol)
    return reached


def _cached_as_tensor_owners(path: Path) -> set[str]:
    """Top-level symbols of ``path`` whose code calls ``as_tensor(..., cache_file_name=...)``."""

    owners = set()
    for node in ast.parse(path.read_text()).body:
        for inner in ast.walk(node):
            if (
                isinstance(inner, ast.Call)
                and getattr(inner.func, "attr", getattr(inner.func, "id", None)) == "as_tensor"
                and any(keyword.arg == "cache_file_name" for keyword in inner.keywords)
            ):
                owners.add(getattr(node, "name", "<module>"))
    return owners


def test_every_cached_as_tensor_call_is_reached_from_a_writer_root() -> None:
    reached = _reached_symbols()
    unreached = []
    for path in sorted((REPO / Q38).rglob("*.py")):
        relative = path.relative_to(REPO).as_posix()
        if "/tests/" in relative or relative in OTHER_CACHES:
            continue
        for owner in _cached_as_tensor_owners(path):
            if (path, owner) not in reached:
                unreached.append(f"{relative}:{owner}")
    assert not unreached, f"dense cache writers no WRITER_ROOTS entry reaches (add the root): {unreached}"


def test_every_file_the_writer_roots_reach_is_a_digested_source() -> None:
    files = {path.relative_to(REPO).as_posix() for path, _ in _reached_symbols()}
    missing = sorted(files - set(dc.DENSE_CACHE_SOURCES))
    assert not missing, f"the dense conversion reaches sources DENSE_CACHE_SOURCES does not digest: {missing}"
    unused = sorted(set(dc.DENSE_CACHE_SOURCES) - files - {"ttnn/ttnn/operations/core.py"})
    assert not unused, f"DENSE_CACHE_SOURCES lists files the conversion no longer reaches: {unused}"


def test_ttnns_conversion_and_serialization_path_is_digested() -> None:
    core = "ttnn/ttnn/operations/core.py"
    assert core in dc.DENSE_CACHE_SOURCES
    defined = {node.name for node in ast.parse((REPO / core).read_text()).body if isinstance(node, ast.FunctionDef)}
    assert {"as_tensor", "from_torch", "dump_tensor"} <= defined


def test_the_builder_keys_every_dense_path_by_the_content_revision() -> None:
    tree = ast.parse((REPO / Q38 / "ttnn" / "builder.py").read_text())
    revisions, io_revisions, roots = [], [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg == "tt_metal_sha":
                    revisions.append(ast.unparse(keyword.value))
                elif keyword.arg == "tt_metal_revision":
                    io_revisions.append(ast.unparse(keyword.value))
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.BinOp):
            text = ast.unparse(node.value)
            if text.startswith(("cache_roots.component_weights /", "cache_roots.model_io /")):
                roots.append(text)
    assert revisions and set(revisions) == {"self.dense_cache.revision"}, revisions
    assert io_revisions == ["dense_cache.revision"], io_revisions
    assert sorted(roots) == [
        "cache_roots.component_weights / dense_cache_key",
        "cache_roots.model_io / dense_cache_key",
    ], roots
