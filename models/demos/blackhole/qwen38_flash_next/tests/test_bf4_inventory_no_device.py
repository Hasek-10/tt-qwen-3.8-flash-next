# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The per-start BF4 inventory without a device or a built ttnn.

``missing_bf4_layers`` (tools/live_decode_diagnostic.py), ``Qwen38BF4Cache.verify_layers`` (ttnn/bf4.py) and
``EXPECTED_SLOTS`` (diagnostic_bf4.py) are lifted from their sources with ``ast`` and run against fakes, with the
standard-library ``ttnn/ttnn/parallel_load.py`` loaded from its file, so this runs on any Python 3.10+ with pytest:
``pytest --noconftest models/demos/blackhole/qwen38_flash_next/tests/test_bf4_inventory_no_device.py``.

The inventory is a start's first full verification of the BF4 cache, so it is where the SHA-256 cost lands; it has
to go through the parallel ``verify_layers`` or the builder's later parallel verification only finds cached trust.
"""

from __future__ import annotations

import __future__
import ast
import importlib.util
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

MODEL = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[5]
DIAGNOSTIC_SOURCE = MODEL / "tools" / "live_decode_diagnostic.py"
BF4_SOURCE = MODEL / "ttnn" / "bf4.py"
SLOTS_SOURCE = MODEL / "diagnostic_bf4.py"

_SPEC = importlib.util.spec_from_file_location(
    "tt_parallel_load_for_bf4_inventory", REPO / "ttnn" / "ttnn" / "parallel_load.py"
)
pl = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = pl
_SPEC.loader.exec_module(pl)


def _exec_nodes(source: Path, nodes: list[ast.stmt], namespace: dict) -> None:
    module = ast.Module(body=nodes, type_ignores=[])
    code = compile(module, str(source), "exec", flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, namespace)


def _function(source: Path, name: str, namespace: dict, *, owner: str | None = None):
    body = ast.parse(source.read_text(encoding="utf-8")).body
    if owner is not None:
        body = next(node for node in body if isinstance(node, ast.ClassDef) and node.name == owner).body
    node = next(node for node in body if isinstance(node, ast.FunctionDef) and node.name == name)
    _exec_nodes(source, [node], namespace)
    return namespace[name]


def _expected_slots() -> tuple[tuple[str, int], ...]:
    namespace: dict = {}
    body = ast.parse(SLOTS_SOURCE.read_text(encoding="utf-8")).body
    node = next(
        node
        for node in body
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "EXPECTED_SLOTS" for t in node.targets)
    )
    _exec_nodes(SLOTS_SOURCE, [node], namespace)
    return namespace["EXPECTED_SLOTS"]


EXPECTED_SLOTS = _expected_slots()


class LiveDecodeDiagnosticError(RuntimeError):
    pass


missing_bf4_layers = _function(
    DIAGNOSTIC_SOURCE,
    "missing_bf4_layers",
    {"EXPECTED_SLOTS": EXPECTED_SLOTS, "LiveDecodeDiagnosticError": LiveDecodeDiagnosticError},
)


def _record(slot: tuple[str, int]) -> SimpleNamespace:
    return SimpleNamespace(slot=slot, w0_w1=SimpleNamespace(bytes=3), w2=SimpleNamespace(bytes=4))


class FakeCache:
    """``verify_layer`` stands in for the hash of one slot; ``verify_layers`` is the real method from bf4.py."""

    verify_layers = _function(BF4_SOURCE, "verify_layers", {"time": time, "parallel_load": pl}, owner="Qwen38BF4Cache")

    def __init__(self, missing=(), failing=(), delay: float = 0.0) -> None:
        self.missing = set(missing)
        self.failing = set(failing)
        self.delay = delay
        self.calls: list[tuple[str, int]] = []
        self.batches: list[tuple[tuple[str, int], ...]] = []
        self._lock = threading.Lock()
        self._active = 0
        self.peak = 0

    @staticmethod
    def _validate_layer_request(namespace: str, layer_index: int) -> None:
        if (namespace, layer_index) not in EXPECTED_SLOTS:
            raise ValueError(f"unexpected slot {(namespace, layer_index)}")

    def verify_layer(self, namespace: str, layer_index: int):
        slot = (namespace, layer_index)
        with self._lock:
            self.calls.append(slot)
            self._active += 1
            self.peak = max(self.peak, self._active)
        try:
            if self.delay:
                time.sleep(self.delay)
            if slot in self.failing:
                raise RuntimeError(f"BF4 artifact failed hash validation: {slot}")
            return None if slot in self.missing else _record(slot)
        finally:
            with self._lock:
                self._active -= 1


class SpyCache(FakeCache):
    def verify_layers(self, slots):
        self.batches.append(tuple(slots))
        return FakeCache.verify_layers(self, slots)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (pl.ENABLE_ENV, pl.WORKERS_ENV, pl.LOOKAHEAD_ENV, pl.PREFETCH_BYTES_ENV, pl.REPORT_ENV):
        monkeypatch.delenv(name, raising=False)


def test_the_slots_are_the_49_moe_layers():
    assert EXPECTED_SLOTS == tuple(("backbone", index) for index in range(48)) + (("mtp", 0),)


def test_inventory_verifies_every_slot_once_through_verify_layers():
    cache = SpyCache(missing={("backbone", 7), ("mtp", 0)})
    missing = missing_bf4_layers(SimpleNamespace(bf4_cache=cache))
    assert missing == (("backbone", 7), ("mtp", 0))
    assert cache.batches == [EXPECTED_SLOTS]
    assert sorted(cache.calls) == sorted(EXPECTED_SLOTS)


def test_inventory_hashes_the_slots_concurrently(monkeypatch):
    monkeypatch.setenv(pl.WORKERS_ENV, "8")
    cache = FakeCache(delay=0.02)
    started = time.perf_counter()
    assert missing_bf4_layers(SimpleNamespace(bf4_cache=cache)) == ()
    elapsed = time.perf_counter() - started
    assert cache.peak >= 2
    assert elapsed < 0.6 * len(EXPECTED_SLOTS) * cache.delay


def test_inventory_is_serial_and_in_order_under_the_kill_switch(monkeypatch):
    monkeypatch.setenv(pl.ENABLE_ENV, "0")
    cache = FakeCache(missing={("backbone", 47)}, delay=0.001)
    assert missing_bf4_layers(SimpleNamespace(bf4_cache=cache)) == (("backbone", 47),)
    assert cache.calls == list(EXPECTED_SLOTS)
    assert cache.peak == 1


def test_inventory_raises_the_first_failing_slot_in_order(monkeypatch):
    monkeypatch.setenv(pl.WORKERS_ENV, "8")
    cache = FakeCache(failing={("backbone", 5), ("backbone", 40)})
    with pytest.raises(RuntimeError, match=r"hash validation: \('backbone', 5\)"):
        missing_bf4_layers(SimpleNamespace(bf4_cache=cache))


def test_inventory_walks_a_cache_without_verify_layers_serially():
    calls = []

    def verify_layer(namespace, layer_index):
        calls.append((namespace, layer_index))
        return None if layer_index == 3 else _record((namespace, layer_index))

    cache = SimpleNamespace(verify_layer=verify_layer)
    assert missing_bf4_layers(SimpleNamespace(bf4_cache=cache)) == (("backbone", 3),)
    assert calls == list(EXPECTED_SLOTS)


def test_inventory_refuses_a_short_verification_result():
    cache = SimpleNamespace(verify_layers=lambda slots: tuple(_record(slot) for slot in slots)[:-1])
    with pytest.raises(LiveDecodeDiagnosticError, match="48 records for 49 expected slots"):
        missing_bf4_layers(SimpleNamespace(bf4_cache=cache))
