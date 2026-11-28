# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttnn.parallel_load without a device or a built ttnn.

The module is standard-library only, so it is loaded from its file: these tests run on any
Python 3.10+ with pytest (``pytest --noconftest tests/ttnn/unit_tests/test_parallel_load_no_device.py``).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[3] / "ttnn" / "ttnn" / "parallel_load.py"
_SPEC = importlib.util.spec_from_file_location("tt_parallel_load_under_test", _PATH)
pl = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = pl
_SPEC.loader.exec_module(pl)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (pl.ENABLE_ENV, pl.WORKERS_ENV, pl.LOOKAHEAD_ENV, pl.PREFETCH_BYTES_ENV, pl.REPORT_ENV):
        monkeypatch.delenv(name, raising=False)


# ------------------------------------------------------------------ configuration


def test_defaults_and_kill_switch():
    assert pl.enabled({}) and pl.configured_lookahead({}) == pl.DEFAULT_LOOKAHEAD
    assert 1 <= pl.configured_workers({}) <= pl.DEFAULT_MAX_WORKERS
    for off in ("0", "false", "OFF", " no "):
        env = {pl.ENABLE_ENV: off, pl.WORKERS_ENV: "16"}
        assert not pl.enabled(env)
        assert pl.configured_workers(env) == 0 and pl.configured_lookahead(env) == 0
        assert pl.configured_prefetch_budget(env, available=1 << 40) == 0
    assert pl.configured_workers({pl.WORKERS_ENV: "3"}) == 3
    assert pl.configured_workers({pl.WORKERS_ENV: "0"}) == 0
    with pytest.raises(ValueError, match=pl.WORKERS_ENV):
        pl.configured_workers({pl.WORKERS_ENV: "many"})
    with pytest.raises(ValueError, match=pl.LOOKAHEAD_ENV):
        pl.configured_lookahead({pl.LOOKAHEAD_ENV: "-1"})


def test_prefetch_budget_stays_inside_free_memory():
    gib = 1 << 30
    assert pl.configured_prefetch_budget({}, available=40 * gib) == 10 * gib
    assert pl.configured_prefetch_budget({}, available=1024 * gib) == pl.DEFAULT_PREFETCH_CAP_BYTES
    assert pl.configured_prefetch_budget({pl.PREFETCH_BYTES_ENV: "123"}, available=gib) == 123


def test_mem_available_parses_proc_meminfo(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       263842232 kB\nMemAvailable:   200000000 kB\n")
    assert pl.mem_available_bytes(meminfo) == 200000000 * 1024
    assert pl.mem_available_bytes(tmp_path / "absent") is None


# ------------------------------------------------------------------ read_file


@pytest.mark.parametrize("size", [0, 1, 4095, (1 << 20) + 17])
def test_read_file_hashes_in_the_same_pass(tmp_path, size):
    payload = os.urandom(size)
    path = tmp_path / "w.tensorbin"
    path.write_bytes(payload)
    result = pl.read_file(path, sha256=True, chunk_bytes=64 << 10)
    assert result.bytes == size and result.sha256 == hashlib.sha256(payload).hexdigest()
    assert pl.read_file(path).sha256 is None


def test_read_file_on_a_descriptor_keeps_its_offset_and_leaves_it_open(tmp_path):
    path = tmp_path / "w.tensorbin"
    path.write_bytes(b"abcdef" * 1000)
    fd = os.open(path, os.O_RDONLY)
    try:
        os.lseek(fd, 7, os.SEEK_SET)
        result = pl.read_file(fd=fd, sha256=True, chunk_bytes=100)
        assert result.sha256 == hashlib.sha256(b"abcdef" * 1000).hexdigest()
        assert os.lseek(fd, 0, os.SEEK_CUR) == 7
        os.fstat(fd)  # still open
    finally:
        os.close(fd)
    with pytest.raises(ValueError):
        pl.read_file()
    with pytest.raises(ValueError):
        pl.read_file(path, fd=0)


def test_read_file_records_into_a_timeline(tmp_path):
    path = tmp_path / "w.tensorbin"
    path.write_bytes(b"x" * 5000)
    timeline = pl.LoadTimeline("t")
    pl.read_file(path, timeline=timeline, stage="bf4_readahead")
    pl.read_file(path, timeline=timeline, stage="bf4_readahead")
    stage = timeline.summary()["stages"]["bf4_readahead"]
    assert stage["count"] == 2 and stage["bytes"] == 10000


# ------------------------------------------------------------------ parallel_map


def test_parallel_map_keeps_order_and_runs_concurrently():
    def slow(value):
        time.sleep(0.05)
        return value * value

    start = time.perf_counter()
    assert pl.parallel_map(slow, range(16), workers=8) == [v * v for v in range(16)]
    assert time.perf_counter() - start < 0.05 * 16 / 2  # well under the serial 0.8 s


def test_parallel_map_raises_the_first_failure_in_item_order():
    def fn(value):
        if value == 5:
            time.sleep(0.05)
            raise KeyError("five")
        if value == 9:
            raise ValueError("nine")  # fails first in time, later in order
        return value

    with pytest.raises(KeyError, match="five"):
        pl.parallel_map(fn, range(12), workers=4)


def test_parallel_map_serial_when_disabled(monkeypatch):
    monkeypatch.setenv(pl.ENABLE_ENV, "0")
    threads = set()
    pl.parallel_map(lambda v: threads.add(threading.get_ident()), range(5))
    assert threads == {threading.get_ident()}


# ------------------------------------------------------------------ pipeline


def test_pipeline_consumes_in_order_on_the_calling_thread_and_bounds_lookahead():
    caller = threading.get_ident()
    lock = threading.Lock()
    prepared_not_consumed = []
    high_water = [0]
    consumed = []

    def prepare(item):
        time.sleep(0.01)
        with lock:
            prepared_not_consumed.append(item)
            high_water[0] = max(high_water[0], len(prepared_not_consumed))
        return item * 10

    def consume(item, prepared):
        assert threading.get_ident() == caller
        assert prepared == item * 10
        with lock:
            prepared_not_consumed.remove(item)
        consumed.append(item)
        time.sleep(0.01)
        return -item

    assert pl.pipeline(range(20), prepare, consume, workers=8, lookahead=3) == [-i for i in range(20)]
    assert consumed == list(range(20))
    assert high_water[0] <= 3


def test_pipeline_overlaps_prepare_with_consume():
    def prepare(item):
        time.sleep(0.05)
        return item

    def consume(item, prepared):
        time.sleep(0.05)
        return item

    start = time.perf_counter()
    pl.pipeline(range(10), prepare, consume, workers=4, lookahead=2)
    overlapped = time.perf_counter() - start
    start = time.perf_counter()
    pl.pipeline(range(10), prepare, consume, workers=0, lookahead=0)
    serial = time.perf_counter() - start
    assert serial >= 0.95 and overlapped < 0.8 * serial


def test_pipeline_prepare_error_surfaces_after_earlier_items_are_consumed():
    consumed = []

    def prepare(item):
        if item == 4:
            raise OSError("disk")
        return item

    with pytest.raises(OSError, match="disk"):
        pl.pipeline(range(10), prepare, lambda item, _: consumed.append(item), workers=4, lookahead=3)
    assert consumed == [0, 1, 2, 3]


def test_pipeline_consume_error_stops_scheduling():
    prepared = []
    lock = threading.Lock()

    def prepare(item):
        with lock:
            prepared.append(item)
        return item

    def consume(item, _):
        if item == 2:
            raise RuntimeError("upload failed")

    with pytest.raises(RuntimeError, match="upload failed"):
        pl.pipeline(range(50), prepare, consume, workers=2, lookahead=2)
    assert max(prepared) <= 2 + 2  # never more than the lookahead past the failure


def test_pipeline_serial_mode_matches_the_plain_loop():
    log = []
    pl.pipeline(range(4), lambda i: log.append(("p", i)) or i, lambda i, _: log.append(("c", i)), workers=0)
    assert log == [("p", 0), ("c", 0), ("p", 1), ("c", 1), ("p", 2), ("c", 2), ("p", 3), ("c", 3)]


# ------------------------------------------------------------------ prefetch


def test_iter_files_and_prefetch_budget(tmp_path):
    for index in range(5):
        sub = tmp_path / f"layer-{index:02d}"
        sub.mkdir()
        (sub / f"w_{index}.tensorbin").write_bytes(b"z" * 1000)
        (sub / "manifest.json").write_text("{}")
    (tmp_path / "link.tensorbin").symlink_to(tmp_path / "layer-00" / "w_0.tensorbin")
    files = pl.iter_files(tmp_path)
    assert [path.name for path in files] == [f"w_{index}.tensorbin" for index in range(5)]
    assert pl.iter_files(tmp_path / "absent") == []

    report = pl.prefetch_files(files, budget_bytes=3500, workers=2)
    assert report.files == 3 and report.bytes == 3000 and report.skipped_over_budget == 2
    report = pl.prefetch_files(files + [tmp_path / "gone.tensorbin"], budget_bytes=10**9, workers=2)
    assert report.files == 5 and len(report.errors) == 1


def test_background_prefetch_finishes_and_is_a_noop_when_disabled(tmp_path, monkeypatch):
    path = tmp_path / "w.tensorbin"
    path.write_bytes(b"q" * 4096)
    timeline = pl.LoadTimeline("t")
    with pl.BackgroundPrefetch([path], budget_bytes=1 << 20, workers=2, timeline=timeline) as background:
        pass
    assert background.finish(wait=True).bytes in (0, 4096)  # finished or stopped before it started
    report = pl.BackgroundPrefetch([path], budget_bytes=1 << 20, workers=2).finish(wait=True)
    assert report.files == 1 and report.bytes == 4096

    monkeypatch.setenv(pl.ENABLE_ENV, "0")
    assert pl.BackgroundPrefetch([path]).finish(wait=True).files == 0


# ------------------------------------------------------------------ timeline


def test_timeline_emits_one_json_line_and_never_raises(tmp_path, monkeypatch):
    timeline = pl.LoadTimeline("weights")
    timeline.add("tensorbin_upload", 2.0, 4 << 30)
    with timeline.stage("bf4_verify", 1 << 30):
        pass
    report = tmp_path / "load.jsonl"
    monkeypatch.setenv(pl.REPORT_ENV, str(report))
    record = timeline.emit("qwen38-target-build", run="test")
    line = json.loads(report.read_text().strip())
    assert line == record and line["run"] == "test"
    assert line["stages"]["tensorbin_upload"]["gib_per_s"] == 2.0
    assert line["stages"]["bf4_verify"]["count"] == 1

    monkeypatch.setenv(pl.REPORT_ENV, str(tmp_path / "no-such-dir" / "x.jsonl"))
    assert "report_error" in timeline.emit("unwritable")
    monkeypatch.setenv(pl.WORKERS_ENV, "bad")
    assert "error" in timeline.emit("bad-env")


def test_timeline_is_thread_safe():
    timeline = pl.LoadTimeline()
    pl.parallel_map(lambda _: [timeline.add("s", 0.001, 1) for _ in range(200)], range(8), workers=8)
    assert timeline.summary()["stages"]["s"]["count"] == 1600
