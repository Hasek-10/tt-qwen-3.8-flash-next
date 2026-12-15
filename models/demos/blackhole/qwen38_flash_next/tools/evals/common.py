"""Shared pieces of the QuietBox 2 eval harness: the HTTP client, the record writer, the phase markers and the
natural-text prompts.

Every script talks to the server's OpenAI-compatible endpoint with urllib (no client library), writes one JSON line
per request to its raw file with the server's own ``qwen38`` block kept whole, and writes a start and an end marker to
``raw/markers.jsonl`` so the power log can be cut into phases afterwards.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from typing import Any

TOKENIZER = "/data/Qwen3.8-Flash-Next/tokenizer.json"
CORPUS = "/data/q38-validate/ctx256/corpus.txt"

_write_lock = threading.Lock()


def post(url: str, body: dict[str, Any], timeout: float = 7200.0) -> tuple[int, dict[str, Any], float, float]:
    """POST /v1/chat/completions; returns (status, document, wall seconds, start epoch)."""

    data = json.dumps(body).encode()
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=data, method="POST")
    request.add_header("content-type", "application/json")
    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            document, status = json.loads(response.read().decode()), response.status
    except urllib.error.HTTPError as error:
        document, status = {"error": error.read().decode(errors="replace")[:4000]}, error.code
    except Exception as error:  # timeouts, resets: kept as a record, never raised
        document, status = {"error": f"{type(error).__name__}: {error}"}, -1
    return status, document, time.time() - started, started


def get_json(url: str, path: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(url.rstrip("/") + path, timeout=timeout) as response:
        return json.loads(response.read().decode())


def wait_idle(url: str, limit: float = 900.0) -> dict[str, Any]:
    """Wait until the server is ready with nothing running or queued; raise after ``limit`` seconds."""

    deadline = time.time() + limit
    while True:
        try:
            health = get_json(url, "/health")
            lanes = health.get("lanes") or {}
            busy = health.get("busy") or (isinstance(lanes, dict) and lanes.get("active"))
            if health.get("status") == "ready" and not busy and not health.get("queue_depth"):
                return health
        except Exception:
            pass
        if time.time() > deadline:
            raise SystemExit(f"server at {url} not idle after {limit:.0f} s")
        time.sleep(2)


def append(path: str, record: dict[str, Any]) -> None:
    with _write_lock, open(path, "a") as handle:
        handle.write(json.dumps(record) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def marker(out_dir: str, phase: str, event: str, **extra: Any) -> None:
    append(os.path.join(out_dir, "raw", "markers.jsonl"), {"t": time.time(), "phase": phase, "event": event, **extra})


def message(document: dict[str, Any]) -> dict[str, Any]:
    return ((document.get("choices") or [{}])[0].get("message")) or {}


def summary_fields(document: dict[str, Any]) -> dict[str, Any]:
    """The fields every record keeps beside the whole ``qwen38`` block."""

    q = document.get("qwen38") or {}
    usage = document.get("usage") or {}
    choice = (document.get("choices") or [{}])[0]
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "finish_reason": choice.get("finish_reason"),
        "ttft": q.get("ttft_seconds"),
        "prefill_seconds": q.get("prefill_seconds"),
        "decode_seconds": q.get("decode_seconds"),
        "tokens_per_second": q.get("tokens_per_second"),
        "queue_wait": q.get("queue_wait_seconds"),
        "prefix_reused": q.get("prefix_reused"),
        "reasoning_tokens": q.get("reasoning_tokens"),
        "qwen38": q,
        "timings": document.get("timings"),
        "error": document.get("error"),
    }


class Corpus:
    """Fresh slices of a natural-text corpus, each with a random nonce line first, so no prompt shares a prefix
    with any other (the server's reuse needs 128 shared tokens from position 0)."""

    def __init__(self, seed: str, path: str = CORPUS) -> None:
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(TOKENIZER)
        self.ids = self.tokenizer.encode(open(path, errors="ignore").read()).ids
        self.rng = random.Random(seed)
        self.cursor = self.rng.randrange(0, len(self.ids) // 4)

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text).ids)

    def nonce(self) -> str:
        return f"Collection {self.rng.getrandbits(64):016x}. The documents below are reference material.\n\n"

    def ids_of(self, n: int) -> list[int]:
        if self.cursor + n > len(self.ids):
            self.cursor = 0
        start, self.cursor = self.cursor, self.cursor + n
        return self.ids[start : start + n]

    def text(self, n: int) -> str:
        return self.nonce() + self.tokenizer.decode(self.ids_of(n))


def percentile(values: list[float], q: float) -> float | None:
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)
