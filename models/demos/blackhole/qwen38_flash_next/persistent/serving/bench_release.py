# SPDX-License-Identifier: Apache-2.0
"""Benchmark an idle localhost 256K persistent server. Writes one JSON object per request."""

import argparse
import base64
import hashlib
import json
import struct
import time
import urllib.request
import zlib


def image(rgb):
    def chunk(label, data):
        return struct.pack(">I", len(data)) + label + data + struct.pack(">I", zlib.crc32(label + data))

    header = struct.pack(">IIBBBBB", 448, 448, 8, 2, 0, 0, 0)
    pixels = (b"\0" + bytes(rgb) * 448) * 448
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(data).decode()


def chat(base, case, content, cap):
    for _ in range(120):
        with urllib.request.urlopen(base + "/health", timeout=10) as response:
            h = json.load(response)
        if h["status"] == "ready" and not h["busy"] and not h["queue_depth"]:
            break
        time.sleep(2)
    else:
        raise RuntimeError("server not idle")
    body = dict(
        model=h["model"],
        messages=[dict(role="user", content=content)],
        temperature=0,
        enable_thinking=False,
        stream=True,
        max_tokens=cap,
        snapshot_cache=False,
        stream_options={"include_usage": True},
    )
    req = urllib.request.Request(
        base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    first = last = usage = None
    chunks = []
    done = False
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=1800) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                delta = choice["delta"].get("content")
                if delta:
                    last = time.monotonic()
                    first = first or last
                    chunks.append(delta)
    end = time.monotonic()
    if not (done and first and usage):
        raise RuntimeError("incomplete stream")
    text = "".join(chunks)
    n, out = usage["prompt_tokens"], usage["completion_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if cached or (cap == 512 and out != cap):
        raise RuntimeError(f"unexpected cache hit or completion length {cached=} {out=}")
    if case == "vision" and text.strip().lower().rstrip(".") != "green, red":
        raise RuntimeError("unexpected image answer")
    print(
        json.dumps(
            dict(
                case=case,
                prompt=n,
                out=out,
                cached=cached,
                first_s=first - start,
                stream_s=last - first,
                total_s=end - start,
                input_tps=n / (first - start),
                stream_tps=(out - 1) / (last - first) if last > first else None,
                digest=hashlib.sha256(text.encode()).hexdigest()[:16],
                preview=text[:40],
            )
        ),
        flush=True,
    )
    return n


def run(port):
    base = f"http://127.0.0.1:{port}"
    with urllib.request.urlopen(base + "/v1/models", timeout=10) as response:
        model = json.load(response)["data"][0]
    if model["max_model_len"] != 262080:
        raise RuntimeError("expected 262080 usable positions")
    pictures = [dict(type="image_url", image_url=dict(url=image(rgb))) for rgb in ((0, 255, 0), (255, 0, 0))]
    prompt = "What are the two colors in order? Reply with two English color names separated by a comma."
    chat(base, "vision", pictures + [dict(type="text", text=prompt)], 36)
    task = "Write a numbered list of integers from 1 to 1000 with English names, one line per integer. Begin at 1."
    for _ in range(3):
        chat(base, "short", task, 512)
    for label, target, repeats in [("Alpha", 8221, 3), ("Bravo", 65024, 1), ("Delta", 261568, 1)]:

        def filler(count):
            return label + " benchmark. Ignore the filler below.\n" + " one" * count + "\n" + task

        overhead = chat(base, "calibration", filler(15), 4) - 15
        for _ in range(repeats):
            actual = chat(base, label, filler(target - overhead), 512)
            if actual != target:
                raise RuntimeError(f"unexpected prompt length {actual} vs {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    run(parser.parse_args().port)
