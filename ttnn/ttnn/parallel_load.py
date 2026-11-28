# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Parallel host-side weight loading: overlap disk reads, hashing and device uploads.

Standard library only, so it imports and tests without a built ``ttnn`` or a device.
The pieces are independent:

* ``read_file``      one sequential pass over a file that leaves it in the page cache,
                     optionally computing its SHA-256 in the same pass.
* ``parallel_map``   a function over items on a thread pool, results in item order.
* ``pipeline``       ``prepare(item)`` on a pool up to ``lookahead`` items ahead, while
                     ``consume(item, prepared)`` runs on the calling thread in order.
                     The device upload stays the single ordered consumer, so device
                     allocation order (and so every DRAM address) is unchanged.
* ``prefetch_files`` / ``BackgroundPrefetch``  warm the page cache for a set of
                     tensorbins under a byte budget, in the background.
* ``LoadTimeline``   thread-safe per-stage seconds and bytes, emitted as one JSON line.

Threads are enough: ``os.preadv``, ``hashlib`` updates over 2 KiB, and ttnn's
``Tensor.to(device)`` all release the GIL.

Environment:

* ``TT_PARALLEL_LOAD=0``           every helper runs serially, in order, on the caller's
                                   thread, and ``ttnn.load_tensor`` keeps its old one-call
                                   form: the A/B baseline.
* ``TT_PARALLEL_LOAD_WORKERS``     pool size (default ``min(8, cpu_count)``).
* ``TT_PARALLEL_LOAD_LOOKAHEAD``   items prepared ahead of the consumer (default 3).
* ``TT_PARALLEL_LOAD_PREFETCH_BYTES``  page-cache prefetch budget (default: a quarter of
                                   ``MemAvailable``, at most 32 GiB).
* ``TT_PARALLEL_LOAD_REPORT``      a path; ``LoadTimeline.emit`` appends its JSON line there.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence, TypeVar

T = TypeVar("T")
P = TypeVar("P")
R = TypeVar("R")

ENABLE_ENV = "TT_PARALLEL_LOAD"
WORKERS_ENV = "TT_PARALLEL_LOAD_WORKERS"
LOOKAHEAD_ENV = "TT_PARALLEL_LOAD_LOOKAHEAD"
PREFETCH_BYTES_ENV = "TT_PARALLEL_LOAD_PREFETCH_BYTES"
REPORT_ENV = "TT_PARALLEL_LOAD_REPORT"

DEFAULT_MAX_WORKERS = 8
DEFAULT_LOOKAHEAD = 3
DEFAULT_PREFETCH_CAP_BYTES = 32 << 30
CHUNK_BYTES = 16 << 20

_THREAD_PREFIX = "tt-parallel-load"


# --------------------------------------------------------------------------------------------
# configuration


def _env(environ: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    return os.environ if environ is None else environ


def _positive_int(environ: Mapping[str, str], name: str, default: int, *, allow_zero: bool) -> int:
    raw = environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from error
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'>= 0' if allow_zero else '> 0'}, got {value}")
    return value


def enabled(environ: Optional[Mapping[str, str]] = None) -> bool:
    """False only when ``TT_PARALLEL_LOAD`` is ``0``, ``false``, ``off`` or ``no``."""

    raw = _env(environ).get(ENABLE_ENV, "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def configured_workers(environ: Optional[Mapping[str, str]] = None) -> int:
    """Pool size; 0 means serial on the calling thread."""

    environ = _env(environ)
    if not enabled(environ):
        return 0
    default = max(1, min(DEFAULT_MAX_WORKERS, os.cpu_count() or 1))
    return _positive_int(environ, WORKERS_ENV, default, allow_zero=True)


def configured_lookahead(environ: Optional[Mapping[str, str]] = None) -> int:
    environ = _env(environ)
    if not enabled(environ):
        return 0
    return _positive_int(environ, LOOKAHEAD_ENV, DEFAULT_LOOKAHEAD, allow_zero=True)


def mem_available_bytes(meminfo: str | os.PathLike = "/proc/meminfo") -> Optional[int]:
    try:
        with open(meminfo, encoding="ascii") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def configured_prefetch_budget(environ: Optional[Mapping[str, str]] = None, *, available: Optional[int] = None) -> int:
    """Bytes the page-cache prefetch may read ahead of use.

    The default stays well inside free memory so prefetching never evicts what a run
    keeps resident in the page cache (the Flash-Next n-gram table, for one).
    """

    environ = _env(environ)
    if not enabled(environ):
        return 0
    raw = environ.get(PREFETCH_BYTES_ENV, "").strip()
    if raw:
        return _positive_int(environ, PREFETCH_BYTES_ENV, 0, allow_zero=True)
    available = mem_available_bytes() if available is None else available
    if available is None:
        return 0
    return max(0, min(DEFAULT_PREFETCH_CAP_BYTES, available // 4))


# --------------------------------------------------------------------------------------------
# timeline


@dataclass
class _Stage:
    count: int = 0
    seconds: float = 0.0
    bytes: int = 0


class LoadTimeline:
    """Per-stage call count, summed seconds and bytes; safe to record from any thread.

    Summed seconds can exceed wall time when a stage runs on several threads at once; the
    gap between ``wall_seconds`` and the summed stages is the overlap the pipeline won.
    """

    def __init__(self, name: str = "weights") -> None:
        self.name = name
        self._lock = threading.Lock()
        self._stages: dict[str, _Stage] = {}
        self._started = time.perf_counter()

    def reset(self) -> None:
        with self._lock:
            self._stages.clear()
            self._started = time.perf_counter()

    def add(self, stage: str, seconds: float, nbytes: int = 0) -> None:
        with self._lock:
            entry = self._stages.setdefault(stage, _Stage())
            entry.count += 1
            entry.seconds += float(seconds)
            entry.bytes += int(nbytes)

    @contextmanager
    def stage(self, stage: str, nbytes: int = 0) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(stage, time.perf_counter() - start, nbytes)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            stages = {
                name: {
                    "count": entry.count,
                    "seconds": round(entry.seconds, 4),
                    "bytes": entry.bytes,
                    "gib_per_s": round(entry.bytes / entry.seconds / (1 << 30), 3) if entry.seconds > 0 else None,
                }
                for name, entry in sorted(self._stages.items())
            }
            wall = time.perf_counter() - self._started
        return {
            "timeline": self.name,
            "wall_seconds": round(wall, 4),
            "parallel": enabled(),
            "workers": configured_workers(),
            "lookahead": configured_lookahead(),
            "stages": stages,
        }

    def emit(self, label: str, *, path: Optional[str | os.PathLike] = None, **extra: Any) -> dict[str, Any]:
        """Return the summary and, when a path (or ``TT_PARALLEL_LOAD_REPORT``) is set, append it as JSON.

        Telemetry never fails a load: a bad setting or an unwritable path is reported in the record.
        """

        try:
            record = {"label": label, "unix_time": round(time.time(), 3), **extra, **self.summary()}
        except ValueError as error:
            return {"label": label, "error": str(error)}
        target = path if path is not None else os.environ.get(REPORT_ENV, "").strip() or None
        if target is not None:
            try:
                with open(target, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, sort_keys=True) + "\n")
            except OSError as error:
                record["report_error"] = str(error)
        return record


TIMELINE = LoadTimeline("weights")
"""Process-wide timeline that ttnn's loaders and model integrations record into."""


# --------------------------------------------------------------------------------------------
# file reads


@dataclass(frozen=True)
class FileRead:
    path: Optional[str]
    bytes: int
    seconds: float
    sha256: Optional[str] = None


def _advise_sequential(descriptor: int, size: int) -> None:
    advise = getattr(os, "posix_fadvise", None)
    if advise is None or size <= 0:
        return
    try:
        advise(descriptor, 0, size, os.POSIX_FADV_SEQUENTIAL)
        advise(descriptor, 0, size, os.POSIX_FADV_WILLNEED)
    except OSError:
        pass  # advice only


def read_file(
    path: Optional[str | os.PathLike] = None,
    *,
    fd: Optional[int] = None,
    sha256: bool = False,
    chunk_bytes: int = CHUNK_BYTES,
    timeline: Optional[LoadTimeline] = None,
    stage: str = "read",
) -> FileRead:
    """Read a whole file once, sequentially, through the page cache.

    Pass ``fd`` to read an already-open descriptor without moving its offset (``preadv``);
    the descriptor is not closed.  With ``sha256=True`` the digest is computed from the
    same buffer, so verification and page-cache warming cost one read, not two.  One
    reusable buffer per call: no per-chunk allocations.
    """

    if (path is None) == (fd is None):
        raise ValueError("read_file needs exactly one of path or fd")
    if chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")
    start = time.perf_counter()
    owned = fd is None
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)) if owned else fd
    try:
        size = os.fstat(descriptor).st_size
        _advise_sequential(descriptor, size)
        digest = hashlib.sha256() if sha256 else None
        buffer = bytearray(min(chunk_bytes, max(size, 1)))
        view = memoryview(buffer)
        offset = 0
        preadv = getattr(os, "preadv", None)
        while True:
            if preadv is not None:
                count = preadv(descriptor, [view], offset)
                chunk = view[:count]
            else:  # pragma: no cover - platforms without preadv
                data = os.pread(descriptor, len(buffer), offset)
                count = len(data)
                chunk = memoryview(data)
            if count == 0:
                break
            if digest is not None:
                digest.update(chunk)
            offset += count
    finally:
        if owned:
            os.close(descriptor)
    seconds = time.perf_counter() - start
    if timeline is not None:
        timeline.add(stage, seconds, offset)
    return FileRead(
        path=None if path is None else os.fspath(path),
        bytes=offset,
        seconds=seconds,
        sha256=None if digest is None else digest.hexdigest(),
    )


# --------------------------------------------------------------------------------------------
# scheduling


def parallel_map(fn: Callable[[T], R], items: Iterable[T], *, workers: Optional[int] = None) -> list[R]:
    """``[fn(item) for item in items]`` on a thread pool, results in item order.

    The first failing item in item order raises, after every started call has finished
    (calls not yet started are cancelled).  Later items may already have run, so ``fn``
    must be safe to run for items past a failure: reads and verifications, not writes.
    """

    items = list(items)
    workers = configured_workers() if workers is None else workers
    if workers <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=min(workers, len(items)), thread_name_prefix=_THREAD_PREFIX) as pool:
        futures = [pool.submit(fn, item) for item in items]
        try:
            return [future.result() for future in futures]
        except BaseException:
            for future in futures:
                future.cancel()
            raise


def pipeline(
    items: Iterable[T],
    prepare: Callable[[T], P],
    consume: Callable[[T, P], R],
    *,
    workers: Optional[int] = None,
    lookahead: Optional[int] = None,
) -> list[R]:
    """``[consume(item, prepare(item)) for item in items]`` with ``prepare`` run ahead.

    ``prepare`` runs on a pool for at most ``lookahead`` items beyond the one being
    consumed; ``consume`` always runs on the calling thread, strictly in item order, so
    whatever it touches (a device command queue, an allocator, an ownership ledger) sees
    exactly the serial sequence.

    A ``prepare`` error surfaces when its item is reached, after every earlier item was
    consumed: the serial order of effects.  A ``consume`` error stops scheduling, cancels
    queued ``prepare`` calls, waits for running ones and re-raises.
    """

    items = list(items)
    workers = configured_workers() if workers is None else workers
    lookahead = configured_lookahead() if lookahead is None else lookahead
    if workers <= 0 or lookahead <= 0 or len(items) <= 1:
        return [consume(item, prepare(item)) for item in items]

    results: list[R] = []
    pending: deque[Future] = deque()
    with ThreadPoolExecutor(max_workers=min(workers, lookahead), thread_name_prefix=_THREAD_PREFIX) as pool:
        next_index = 0

        def fill() -> None:
            nonlocal next_index
            while next_index < len(items) and len(pending) < lookahead:
                pending.append(pool.submit(prepare, items[next_index]))
                next_index += 1

        try:
            fill()
            for item in items:
                prepared = pending.popleft().result()
                # Top up before consuming so the pool reads ahead while the consumer works.
                fill()
                results.append(consume(item, prepared))
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    return results


# --------------------------------------------------------------------------------------------
# page-cache prefetch


@dataclass
class PrefetchReport:
    files: int = 0
    bytes: int = 0
    seconds: float = 0.0
    skipped_over_budget: int = 0
    errors: list[str] = field(default_factory=list)


def iter_files(root: str | os.PathLike, pattern: str = "*.tensorbin") -> list[Path]:
    """Regular files under ``root`` whose name matches ``pattern``, sorted; missing root -> []."""

    root = Path(root)
    if not root.is_dir():
        return []
    found: list[Path] = []
    for directory, _subdirs, names in os.walk(root):
        for name in names:
            if fnmatch.fnmatch(name, pattern):
                path = Path(directory) / name
                if path.is_file() and not path.is_symlink():
                    found.append(path)
    return sorted(found)


def prefetch_files(
    paths: Sequence[str | os.PathLike],
    *,
    budget_bytes: Optional[int] = None,
    workers: Optional[int] = None,
    timeline: Optional[LoadTimeline] = None,
    stop: Optional[threading.Event] = None,
) -> PrefetchReport:
    """Read files into the page cache, in order, until ``budget_bytes`` is spent.

    Best effort and trust-free: nothing read here is used as data or as proof of
    integrity; it only makes the later real read a page-cache hit.  Errors are recorded,
    never raised.
    """

    budget = configured_prefetch_budget() if budget_bytes is None else budget_bytes
    workers = configured_workers() if workers is None else workers
    report = PrefetchReport()
    start = time.perf_counter()
    selected: list[str] = []
    spent = 0
    for path in paths:
        try:
            size = os.stat(path).st_size
        except OSError as error:
            report.errors.append(f"{os.fspath(path)}: {error}")
            continue
        if spent + size > budget:
            report.skipped_over_budget += 1
            continue
        spent += size
        selected.append(os.fspath(path))

    def one(path: str) -> int:
        if stop is not None and stop.is_set():
            return 0
        try:
            return read_file(path, timeline=timeline, stage="prefetch").bytes
        except OSError as error:
            report.errors.append(f"{path}: {error}")
            return 0

    report.bytes = sum(parallel_map(one, selected, workers=max(1, workers)))
    report.files = len(selected)
    report.seconds = time.perf_counter() - start
    return report


class BackgroundPrefetch:
    """Run ``prefetch_files`` on a daemon thread; ``finish()`` stops it early and returns its report.

    A no-op when parallel loading is disabled or the budget is zero.
    """

    def __init__(
        self,
        paths: Sequence[str | os.PathLike],
        *,
        budget_bytes: Optional[int] = None,
        workers: Optional[int] = None,
        timeline: Optional[LoadTimeline] = None,
    ) -> None:
        self._stop = threading.Event()
        self._report: Optional[PrefetchReport] = None
        self._thread: Optional[threading.Thread] = None
        budget = configured_prefetch_budget() if budget_bytes is None else budget_bytes
        workers = configured_workers() if workers is None else workers
        if workers <= 0 or budget <= 0 or not paths:
            self._report = PrefetchReport()
            return
        paths = list(paths)

        def run() -> None:
            self._report = prefetch_files(
                paths, budget_bytes=budget, workers=workers, timeline=timeline, stop=self._stop
            )

        self._thread = threading.Thread(target=run, name=f"{_THREAD_PREFIX}-prefetch", daemon=True)
        self._thread.start()

    def finish(self, *, wait: bool = False, timeout: Optional[float] = None) -> PrefetchReport:
        if self._thread is not None:
            if not wait:
                self._stop.set()
            self._thread.join(timeout)
        return self._report if self._report is not None else PrefetchReport()

    def __enter__(self) -> "BackgroundPrefetch":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.finish()


__all__ = [
    "BackgroundPrefetch",
    "FileRead",
    "LoadTimeline",
    "PrefetchReport",
    "TIMELINE",
    "configured_lookahead",
    "configured_prefetch_budget",
    "configured_workers",
    "enabled",
    "iter_files",
    "mem_available_bytes",
    "parallel_map",
    "pipeline",
    "prefetch_files",
    "read_file",
]
