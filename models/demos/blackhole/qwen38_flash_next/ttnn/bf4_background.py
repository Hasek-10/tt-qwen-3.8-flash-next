"""Hash-verify the BF4 expert cache in the background while the dense weights build.

Every start SHA-256 verifies every BF4 artifact against the manifest (``Qwen38BF4Cache.verify_layer``: the whole file,
plus the descriptor and stat identity).  Done up front, the inventory costs 6.2 s warm and 13.4 s cold on the QuietBox 2
(64.6 GiB on 8 workers).  The resident preload then read every artifact again into a discarded buffer while it uploaded,
which cost upload bandwidth: the host's memory bandwidth is shared, so uploads ran at 9.1 GiB/s against 13.7 GiB/s
alone, and 8 hashing threads cut a concurrent upload to 5.8 GiB/s (2026-11-29, 1x4 mesh microbenchmark).

``Qwen38BF4BackgroundCache`` keeps the full verification and moves it off the critical path:

* the inventory reads only the manifest (which layers exist) and starts verifying every layer on a pool;
* the dense components build meanwhile (host Python and small uploads, little memory traffic), checking for a failed
  verification between layers so a bad artifact still stops the start early;
* the resident preload's read-ahead for a layer waits for that layer's verification instead of reading it again (the
  verification has just read it into the page cache), and ``load_layer`` revalidates the session trust as before;
* the target build waits for every started verification, the MTP layer's included, before it returns, so no start
  reaches READY with an unverified artifact, and a failure names the file exactly as the up-front inventory did.

Nothing here changes what is hashed or the bytes of any cache: ``bf4.py`` (a BF4 converter source) is untouched, so the
cache key and the converted slots stay as they are.  ``QWEN38_BF4_BACKGROUND_VERIFY=0`` or ``TT_PARALLEL_LOAD=0``
restores the up-front inventory and the read-ahead.  ``QWEN38_BF4_VERIFY_WORKERS`` sets the pool size (default: the
``ttnn.parallel_load`` worker count).

Between starts, a layer whose two artifacts are unchanged since their last full hash, less than a day ago, is trusted
without hashing (``ttnn/verification_ledger.py``; ``QWEN38_VERIFY_MODE=full`` hashes every layer): its session trust
is seeded from the ledger, so ``load_layer`` still revalidates the record, the retained descriptors and their
signatures exactly as after a hash.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Optional

from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import BF4Artifact, BF4LayerRecord, Qwen38BF4Cache
from models.demos.blackhole.qwen38_flash_next.ttnn.verification_ledger import VerificationLedger
from ttnn import parallel_load

BACKGROUND_ENV = "QWEN38_BF4_BACKGROUND_VERIFY"
WORKERS_ENV = "QWEN38_BF4_VERIFY_WORKERS"
_FALSE = ("0", "false", "no", "off")
Slot = tuple[str, int]


def background_verification_enabled(environ: Optional[Mapping[str, str]] = None) -> bool:
    """On unless ``QWEN38_BF4_BACKGROUND_VERIFY`` is off, and only while ``ttnn.parallel_load`` is enabled."""

    environ = os.environ if environ is None else environ
    if environ.get(BACKGROUND_ENV, "1").strip().lower() in _FALSE:
        return False
    return parallel_load.enabled(environ)


def configured_verify_workers(environ: Optional[Mapping[str, str]] = None) -> int:
    environ = os.environ if environ is None else environ
    raw = environ.get(WORKERS_ENV, "").strip()
    if not raw:
        return max(1, parallel_load.configured_workers(environ))
    try:
        workers = int(raw)
    except ValueError as error:
        raise ValueError(f"{WORKERS_ENV} must be a positive integer, got {raw!r}") from error
    if workers <= 0:
        raise ValueError(f"{WORKERS_ENV} must be a positive integer, got {raw!r}")
    return workers


class Qwen38BF4BackgroundCache(Qwen38BF4Cache):
    """``Qwen38BF4Cache`` whose layer verifications can run on a background pool (see the module docstring)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._init_background()

    def _init_background(self) -> None:
        self._background: dict[Slot, Future] = {}
        self._background_lock = threading.Lock()
        # separate from _background_lock: add_done_callback runs the callback at once (under that lock) for a
        # future that has already finished
        self._failure_lock = threading.Lock()
        self._background_executor: ThreadPoolExecutor | None = None
        self._background_started_at: float | None = None
        self._background_failure: BaseException | None = None
        self._background_wall_recorded = False
        # (A cache built without the base initializer, a test double, has no manifest: no ledger, every layer hashes.)
        manifest_path = getattr(self, "manifest_path", None)
        self._ledger = None if manifest_path is None else VerificationLedger(manifest_path)
        self._trusted_slots: set[Slot] = set()

    # -- trust between starts (ttnn/verification_ledger.py) --------------------------------------------------------

    def _manifest_record(self, slot: Slot) -> BF4LayerRecord | None:
        """The slot's manifest record parsed exactly as ``Qwen38BF4Cache.verify_layer`` parses it, or ``None`` when
        absent or malformed (the base method then raises its own error).  A record this parse builds differently would
        fail the base method's ``cached[0] == record`` check, which hashes: a mismatch costs a hash, never trust."""

        try:
            document = self._read_manifest()
            raw = None if document is None else document["layers"].get(f"{slot[0]}:{slot[1]}")
            if type(raw) is not dict:
                return None
            artifacts = {}
            for name in ("w0_w1", "w2"):
                data = dict(raw[name])
                if type(data["logical_shape"]) is not list:
                    return None
                data["logical_shape"] = tuple(data["logical_shape"])
                artifacts[name] = BF4Artifact(**data)
            if type(raw["expert_ranges"]) is not list or any(type(pair) is not list for pair in raw["expert_ranges"]):
                return None
            return BF4LayerRecord(
                namespace=raw["namespace"],
                layer_index=raw["layer_index"],
                expert_ranges=tuple(tuple(pair) for pair in raw["expert_ranges"]),
                ring_size=raw["ring_size"],
                **artifacts,
            )
        except Exception:  # noqa: BLE001 - any doubt hashes (the base method reports the record's own error)
            return None

    def _trust_from_ledger(self, slot: Slot) -> bool:
        """Seed the slot's session trust from the ledger when both artifacts are unchanged since a recent full hash."""

        if self._ledger is None:
            return False
        record = self._manifest_record(slot)
        if record is None:
            return False
        try:
            w01_path, w2_path = self._validate_record(record, namespace=slot[0], layer_index=slot[1])
        except Exception:  # noqa: BLE001 - the base method raises the record's own error
            return False
        signatures = self._ledger.trusted_signatures(
            f"{slot[0]}:{slot[1]}",
            {"w0_w1": (record.w0_w1.sha256, w01_path), "w2": (record.w2.sha256, w2_path)},
        )
        if signatures is None:
            return False
        self._verified_layers[slot] = (record, (signatures["w0_w1"], signatures["w2"]))
        return True

    def _verify_with_ledger(self, slot: Slot) -> tuple[BF4LayerRecord | None, str]:
        """``Qwen38BF4Cache.verify_layer`` with trust between starts: (record, ``"trusted"`` | ``"hashed"`` |
        ``"session"``); a layer hashed here gets its ledger entry (written by ``flush_verification_ledger``)."""

        verified = getattr(self, "_verified_layers", None)
        if self._ledger is None or verified is None:
            return Qwen38BF4Cache.verify_layer(self, *slot), "hashed"
        known = slot in verified
        trusted = not known and self._trust_from_ledger(slot)
        record = Qwen38BF4Cache.verify_layer(self, *slot)
        if record is None or known:
            return record, "session"
        if trusted:
            self._trusted_slots.add(slot)
            self._ledger.note_trusted()
            return record, "trusted"
        cached = self._verified_layers.get(slot)
        if cached is not None and cached[0] == record:
            self._ledger.record(
                f"{slot[0]}:{slot[1]}",
                {"w0_w1": (record.w0_w1.sha256, cached[1][0]), "w2": (record.w2.sha256, cached[1][1])},
            )
        return record, "hashed"

    def flush_verification_ledger(self) -> None:
        if self._ledger is not None:
            self._ledger.flush()

    def verification_summary(self) -> dict | None:
        return None if self._ledger is None else self._ledger.summary()

    # -- the inventory ------------------------------------------------------------------------------------------

    def unrecorded_layers(self, slots: Iterable[Slot]) -> tuple[Slot, ...]:
        """The slots the manifest holds no record for (the inventory's "missing"), without hashing anything.

        A record that is present but bad (schema, files, sizes, hash) is not judged here: its verification raises.
        """

        slots = tuple(slots)
        for namespace, layer_index in slots:
            self._validate_layer_request(namespace, layer_index)
        document = self._read_manifest()
        if document is None:
            return slots
        layers = document["layers"]
        return tuple(slot for slot in slots if f"{slot[0]}:{slot[1]}" not in layers)

    def background_inventory(self, slots: Iterable[Slot]) -> tuple[Slot, ...] | None:
        """The inventory without the up-front hash: ``()`` with every slot's verification started, else ``None``.

        ``None`` (background verification switched off, or some layer missing and about to be staged) means the
        caller runs the ordinary hashing inventory.
        """

        slots = tuple(slots)
        if not background_verification_enabled():
            return None
        if self.unrecorded_layers(slots):
            return None
        self.start_background_verification(slots)
        return ()

    def start_background_verification(self, slots: Iterable[Slot], *, workers: int | None = None) -> None:
        """Queue ``verify_layer`` for each slot not already queued, in slot order, on one pool."""

        slots = tuple(slots)
        for namespace, layer_index in slots:
            self._validate_layer_request(namespace, layer_index)
        with self._background_lock:
            pending = [slot for slot in slots if slot not in self._background]
            if not pending:
                return
            if self._background_executor is None:
                self._background_executor = ThreadPoolExecutor(
                    max_workers=configured_verify_workers() if workers is None else workers,
                    thread_name_prefix="qwen38-bf4-verify",
                )
                self._background_started_at = time.perf_counter()
                # ThreadPoolExecutor's shutdown hook runs every queued item before the interpreter exits; a start
                # that fails elsewhere should not hash the rest of the cache first.  threading's exit hooks run
                # in reverse order, so this one (registered after concurrent.futures') cancels the queue first.
                register = getattr(threading, "_register_atexit", None)
                if register is not None:
                    register(self.cancel_background_verification)
            for slot in pending:
                future = self._background_executor.submit(self._verify_in_background, slot)
                future.add_done_callback(self._note_failure)
                self._background[slot] = future

    def _verify_in_background(self, slot: Slot) -> BF4LayerRecord | None:
        start = time.perf_counter()
        # Not ``self.verify_layer``: this is the verification the others wait for.
        record, outcome = self._verify_with_ledger(slot)
        nbytes = 0 if record is None else record.w0_w1.bytes + record.w2.bytes
        stage = "bf4_verify_trusted" if outcome == "trusted" else "bf4_verify"
        parallel_load.TIMELINE.add(stage, time.perf_counter() - start, nbytes)
        return record

    def _note_failure(self, future: Future) -> None:
        if future.cancelled():
            return
        error = future.exception()
        if error is not None:
            with self._failure_lock:
                if self._background_failure is None:
                    self._background_failure = error

    # -- waiting ------------------------------------------------------------------------------------------------

    def background_verification_active(self) -> bool:
        return bool(self._background)

    def raise_background_failure(self) -> None:
        """Re-raise the first background verification failure, if any (cheap; for checks between build steps)."""

        failure = self._background_failure
        if failure is not None:
            raise failure

    def _wait(self, slot: Slot) -> None:
        future = self._background.get(slot)
        if future is None:
            return
        if not future.done():
            start = time.perf_counter()
            future.result()
            parallel_load.TIMELINE.add("bf4_verify_wait", time.perf_counter() - start)
        else:
            future.result()

    def wait_background_verification(self) -> None:
        """Wait for every started verification; the first failure in slot order raises."""

        for slot in tuple(self._background):
            self._wait(slot)
        with self._background_lock:
            executor, self._background_executor = self._background_executor, None
            record_wall = self._background_started_at is not None and not self._background_wall_recorded
            self._background_wall_recorded = self._background_wall_recorded or record_wall
        if executor is not None:
            executor.shutdown(wait=True)
        if record_wall:
            parallel_load.TIMELINE.add("bf4_background_verify_wall", time.perf_counter() - self._background_started_at)
        self.flush_verification_ledger()

    def cancel_background_verification(self) -> None:
        """Cancel verifications that have not started (a failed start); running ones finish their file."""

        with self._background_lock:
            executor, self._background_executor = self._background_executor, None
            futures = tuple(self._background.values())
        for future in futures:
            future.cancel()
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    # -- the base API, made to wait for a slot's background verification -----------------------------------------

    def verify_layer(self, namespace: str, layer_index: int) -> BF4LayerRecord | None:
        self._wait((namespace, layer_index))
        return self._verify_with_ledger((namespace, layer_index))[0]

    def verify_layers(self, slots) -> tuple[BF4LayerRecord | None, ...]:
        slots = tuple(slots)
        for slot in slots:  # in slot order: the first failing slot raises, as the base method's does
            self._wait(slot)
        records = super().verify_layers(slots)  # each slot through ``self.verify_layer``
        self.flush_verification_ledger()
        return records

    def prefetch_layer(self, namespace: str, layer_index: int) -> int:
        """A verified-in-background layer was just read in full by its verification: wait for it, read nothing.  A
        layer trusted from the ledger was not read: the kernel is asked to read it ahead instead (``_advise_trusted``),
        without the ordinary read-ahead's copy through a discarded buffer, which on a warm page cache only takes memory
        bandwidth from the uploads (2026-11-29: target build 9.8 s against 7.6 s hashing, warm)."""

        slot = (namespace, layer_index)
        if slot in self._background:
            self._wait(slot)
            return self._advise_trusted(slot) if slot in self._trusted_slots else 0
        if slot in self._trusted_slots:
            return self._advise_trusted(slot)
        return super().prefetch_layer(namespace, layer_index)

    def _advise_trusted(self, slot: Slot) -> int:
        """``posix_fadvise(WILLNEED)`` on a trusted layer's two artifacts: nothing for pages already cached, an
        asynchronous read from disk otherwise (a cold start).  Best effort; reads no bytes itself."""

        cached = self._verified_layers.get(slot)
        if cached is None:
            return 0
        try:
            paths = self._validate_record(cached[0], namespace=slot[0], layer_index=slot[1])
        except Exception:  # noqa: BLE001 - load_layer reports the record's own error
            return 0
        for path in paths:
            try:
                descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
                try:
                    os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_WILLNEED)
                finally:
                    os.close(descriptor)
            except OSError:
                pass
        return 0
