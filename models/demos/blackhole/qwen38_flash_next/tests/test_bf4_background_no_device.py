"""ttnn/bf4_background.py: the BF4 layers verify on a pool while the dense weights build (no device, no cache files).

The real ``Qwen38BF4BackgroundCache`` runs against fakes of the base cache's hashing (``verify_layer``) and read-ahead
(``prefetch_layer``), which record the threads that call them and can be held, failed or released per slot.
"""

from __future__ import annotations

import ast
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import bf4, bf4_background
from models.demos.blackhole.qwen38_flash_next.ttnn.bf4_background import Qwen38BF4BackgroundCache
from ttnn import parallel_load

PACKAGE = Path(__file__).resolve().parents[1]
SLOTS = tuple(("backbone", index) for index in range(48)) + (("mtp", 0),)


class FakeBase:
    """Stands in for the base cache's per-slot hashing and read-ahead."""

    def __init__(self):
        self.lock = threading.Lock()
        self.verify_calls: list[tuple[tuple[str, int], str]] = []
        self.prefetch_calls: list[tuple[str, int]] = []
        self.gates: dict[tuple[str, int], threading.Event] = {}
        self.failing: set[tuple[str, int]] = set()
        self.barrier: threading.Barrier | None = None

    def verify_layer(self, cache, namespace, layer_index):
        slot = (namespace, layer_index)
        with self.lock:
            self.verify_calls.append((slot, threading.current_thread().name))
        if self.barrier is not None and slot[1] < self.barrier.parties and namespace == "backbone":
            self.barrier.wait(timeout=10)
        gate = self.gates.get(slot)
        if gate is not None:
            assert gate.wait(timeout=10), f"{slot} was never released"
        if slot in self.failing:
            raise RuntimeError(
                f"BF4 artifact failed hash validation: /cache/{namespace}/layer-{layer_index:02d}/w2.tensorbin"
            )
        return SimpleNamespace(w0_w1=SimpleNamespace(bytes=943719648), w2=SimpleNamespace(bytes=471860448))

    def prefetch_layer(self, cache, namespace, layer_index):
        with self.lock:
            self.prefetch_calls.append((namespace, layer_index))
        return 1415580096


@pytest.fixture
def base(monkeypatch):
    fake = FakeBase()
    monkeypatch.setattr(bf4.Qwen38BF4Cache, "verify_layer", lambda self, ns, i: fake.verify_layer(self, ns, i))
    monkeypatch.setattr(bf4.Qwen38BF4Cache, "prefetch_layer", lambda self, ns, i: fake.prefetch_layer(self, ns, i))
    monkeypatch.delenv(bf4_background.BACKGROUND_ENV, raising=False)
    monkeypatch.delenv(bf4_background.WORKERS_ENV, raising=False)
    monkeypatch.delenv("TT_PARALLEL_LOAD", raising=False)
    parallel_load.TIMELINE.reset()
    return fake


@pytest.fixture
def cache():
    instance = Qwen38BF4BackgroundCache.__new__(Qwen38BF4BackgroundCache)
    instance._init_background()
    instance._read_manifest = lambda: {"layers": {f"{ns}:{i}": {} for ns, i in SLOTS}}
    yield instance
    instance.cancel_background_verification()


def _stages():
    return parallel_load.TIMELINE.summary().get("stages", {})


def test_the_inventory_reads_only_the_manifest(base, cache):
    assert cache.unrecorded_layers(SLOTS) == ()
    cache._read_manifest = lambda: {"layers": {"backbone:0": {}, "mtp:0": {}}}
    assert cache.unrecorded_layers(SLOTS) == SLOTS[1:48]
    cache._read_manifest = lambda: None
    assert cache.unrecorded_layers(SLOTS) == SLOTS
    assert base.verify_calls == []


def test_a_complete_cache_starts_every_layer_and_reports_nothing_missing(base, cache):
    assert cache.background_inventory(SLOTS) == ()
    assert cache.background_verification_active()
    cache.wait_background_verification()
    assert sorted(slot for slot, _ in base.verify_calls) == sorted(SLOTS)
    assert all(name.startswith("qwen38-bf4-verify") for _, name in base.verify_calls)
    assert _stages()["bf4_verify"]["count"] == len(SLOTS)
    assert _stages()["bf4_background_verify_wall"]["count"] == 1


def test_a_missing_layer_leaves_the_hashing_inventory_to_run(base, cache):
    cache._read_manifest = lambda: {"layers": {f"{ns}:{i}": {} for ns, i in SLOTS[:-1]}}
    assert cache.background_inventory(SLOTS) is None
    assert not cache.background_verification_active() and base.verify_calls == []


@pytest.mark.parametrize("variable, value", [(bf4_background.BACKGROUND_ENV, "0"), ("TT_PARALLEL_LOAD", "0")])
def test_switched_off(base, cache, monkeypatch, variable, value):
    monkeypatch.setenv(variable, value)
    assert cache.background_inventory(SLOTS) is None
    assert not cache.background_verification_active()


def test_layers_verify_concurrently(base, cache):
    base.barrier = threading.Barrier(4)
    cache.start_background_verification(SLOTS[:4], workers=4)
    cache.wait_background_verification()  # would time out in the barrier if the pool ran them one at a time
    assert len(base.verify_calls) == 4


def test_the_preload_read_ahead_waits_for_its_layers_verification_and_reads_nothing(base, cache):
    slot = ("backbone", 3)
    base.gates[slot] = threading.Event()
    cache.start_background_verification(SLOTS[:5], workers=2)
    result = {}
    reader = threading.Thread(target=lambda: result.setdefault("bytes", cache.prefetch_layer(*slot)))
    reader.start()
    time.sleep(0.2)
    assert reader.is_alive(), "the read-ahead returned before its layer was verified"
    base.gates[slot].set()
    reader.join(timeout=10)
    assert result == {"bytes": 0} and base.prefetch_calls == []
    assert cache.prefetch_layer("backbone", 9) == 1415580096  # not started in the background: the base read-ahead
    assert base.prefetch_calls == [("backbone", 9)]


def test_verify_layer_waits_for_the_background_then_revalidates_through_the_base(base, cache):
    slot = ("backbone", 7)
    base.gates[slot] = threading.Event()
    cache.start_background_verification(SLOTS[:8], workers=8)
    done = threading.Event()
    threading.Thread(target=lambda: (cache.verify_layer(*slot), done.set())).start()
    assert not done.wait(0.2)
    base.gates[slot].set()
    assert done.wait(10)
    callers = [name for seen, name in base.verify_calls if seen == slot]
    assert len(callers) == 2 and callers[0].startswith("qwen38-bf4-verify")


def test_a_failed_verification_names_the_file_wherever_it_is_seen(base, cache, expect_error):
    base.failing = {("backbone", 20), ("backbone", 30)}
    cache.start_background_verification(SLOTS, workers=8)
    with expect_error(RuntimeError, match=r"failed hash validation: /cache/backbone/layer-20/w2\.tensorbin"):
        cache.prefetch_layer("backbone", 20)
    with expect_error(RuntimeError, match="layer-20"):  # the first failing slot in slot order
        cache.verify_layers(SLOTS)
    with expect_error(RuntimeError, match="layer-20"):
        cache.wait_background_verification()
    with expect_error(RuntimeError, match="failed hash validation"):
        cache.raise_background_failure()


def test_the_between_layer_check_is_quiet_until_something_fails(base, cache):
    cache.raise_background_failure()
    cache.start_background_verification(SLOTS[:3], workers=1)
    cache.wait_background_verification()
    cache.raise_background_failure()


def test_cancel_drops_queued_verifications(base, cache):
    base.gates[SLOTS[0]] = threading.Event()
    cache.start_background_verification(SLOTS[:6], workers=1)
    time.sleep(0.1)
    cache.cancel_background_verification()
    base.gates[SLOTS[0]].set()
    time.sleep(0.2)
    assert [slot for slot, _ in base.verify_calls] == [SLOTS[0]]
    assert all(cache._background[slot].cancelled() for slot in SLOTS[1:6])


def test_starting_twice_queues_each_layer_once(base, cache):
    cache.start_background_verification(SLOTS[:10], workers=4)
    cache.start_background_verification(SLOTS[:20], workers=4)
    cache.wait_background_verification()
    assert sorted(slot for slot, _ in base.verify_calls) == sorted(SLOTS[:20])


def test_worker_count(monkeypatch, expect_error):
    monkeypatch.delenv(bf4_background.WORKERS_ENV, raising=False)
    assert bf4_background.configured_verify_workers() == max(1, parallel_load.configured_workers())
    assert bf4_background.configured_verify_workers({bf4_background.WORKERS_ENV: "3"}) == 3
    for bad in ("0", "-1", "x"):
        with expect_error(ValueError):
            bf4_background.configured_verify_workers({bf4_background.WORKERS_ENV: bad})


def test_bf4_background_is_not_a_converter_source():
    # the cache key pins the converter sources; this module must stay outside them so it never re-keys the cache
    assert all(Path(path).name != "bf4_background.py" for path in bf4.CONVERTER_SOURCES)


# -- the wiring: the inventory and the target build ------------------------------------------------------------------


def _lift(source: Path, name: str, namespace: dict, owner: str | None = None):
    body = ast.parse(source.read_text(encoding="utf-8")).body
    if owner is not None:
        body = next(node for node in body if isinstance(node, ast.ClassDef) and node.name == owner).body
    node = next(node for node in body if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[name]


class _InventoryError(RuntimeError):
    pass


missing_bf4_layers = _lift(
    PACKAGE / "tools" / "live_decode_diagnostic.py",
    "missing_bf4_layers",
    {"EXPECTED_SLOTS": SLOTS, "LiveDecodeDiagnosticError": _InventoryError},
)


class _InventoryCache:
    def __init__(self, answer):
        self.answer = answer
        self.hashed = []

    def background_inventory(self, slots):
        assert tuple(slots) == SLOTS
        return self.answer

    def verify_layers(self, slots):
        self.hashed.append(tuple(slots))
        return tuple(None if slot == ("backbone", 5) else object() for slot in slots)


def test_the_inventory_uses_the_background_answer_and_hashes_nothing():
    cache = _InventoryCache(())
    assert missing_bf4_layers(SimpleNamespace(bf4_cache=cache)) == ()
    assert cache.hashed == []


def test_the_inventory_hashes_when_the_cache_declines():
    cache = _InventoryCache(None)
    assert missing_bf4_layers(SimpleNamespace(bf4_cache=cache)) == (("backbone", 5),)
    assert cache.hashed == [SLOTS]


def _method_source(name: str) -> str:
    source = (PACKAGE / "ttnn" / "builder.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(source, node)
    raise AssertionError(f"{name} not found in builder.py")


def test_the_target_build_verifies_every_layer_before_it_returns():
    body = _method_source("_build_target_components")
    first_require = body.index("self.require_complete_backbone_bf4()")
    assert "if not background:" in body[:first_require].splitlines()[-1] + body[first_require - 40 : first_require]
    loop = body.index("for spec in BACKBONE_PLAN:")
    assert body.index("check_background()", loop) < body.index("self._build_backbone_layer(spec)", loop)
    preload = body.index("self.expert_streamer.preload_backbone()")
    wait = body.index("self.bf4_cache.wait_background_verification()")
    assert (
        preload
        < wait
        < body.index("self.require_complete_backbone_bf4()", wait)
        < body.index("result = Qwen38TTNNTargetComponents")
    )


def test_the_builder_constructs_the_background_cache_and_cancels_it_on_failure():
    source = (PACKAGE / "ttnn" / "builder.py").read_text(encoding="utf-8")
    assert "bf4_cache = Qwen38BF4BackgroundCache(routed_cache_root, bf4_identity, mesh_contract)" in source
    assert "cancel_background_verification" in _method_source("_close_resident_after_build_failure")


def test_the_construction_does_not_wait_for_the_hashes_before_the_target_build():
    # construct_live_decode_diagnostic attached every BF4 record right after the inventory, which waited 5.2 s for
    # every background hash before the dense weights could build (2026-11-29, wl-warm2); it must skip that while the
    # background verification is active and leave it to the target build.
    source = (PACKAGE / "tools" / "live_decode_diagnostic.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "construct_live_decode_diagnostic"
    )
    body = ast.get_source_segment(source, function)
    start = body.index('"before-diagnostic-record-attachment"')
    end = body.index('"after-diagnostic-record-attachment"')
    block = body[start:end]
    guard = block.index("background_verification_active")
    assert guard < block.index("require_complete_backbone_bf4()") and guard < block.index("require_bf4_layers(")
    assert "if not getattr(builder.bf4_cache" in block
