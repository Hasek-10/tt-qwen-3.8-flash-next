# SPDX-License-Identifier: Apache-2.0
"""Stream a deterministic two-agent transcript against a local Qwen server, never sending user data."""

import argparse
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier


def submit(port, messages, cache):
    body = dict(
        model="Qwen/Qwen3.8-Flash-Next",
        messages=messages,
        stream=True,
        temperature=0,
        enable_thinking=False,
        max_tokens=56,
        snapshot_cache=cache,
        stream_options={"include_usage": True},
    )
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    start = time.monotonic()
    first = None
    answer = ""
    usage = info = None
    with urllib.request.urlopen(req, timeout=600) as f:
        for line in f:
            if not line.startswith(b"data:") or b"[DONE]" in line:
                continue
            j = json.loads(line[5:])
            if "error" in j:
                raise ValueError(j["error"])
            if j.get("usage"):
                usage, info = j["usage"], j.get("qwen38") or {}
            for choice in j["choices"]:
                part = choice["delta"].get("content")
                if part:
                    if first is None:
                        first = time.monotonic()
                    answer += part
    if not usage or not first or not answer:
        raise RuntimeError("missing usage or empty stream")
    return answer, dict(
        first=round(first - start, 4),
        wall=round(time.monotonic() - start, 4),
        prompt=usage["prompt_tokens"],
        out=usage["completion_tokens"],
        cached=usage["prompt_tokens_details"]["cached_tokens"],
        digest=hashlib.sha256(answer.encode()).hexdigest()[:16],
        plan=info.get("snapshot_cache"),
        prefill=info.get("prefill_seconds"),
        ttft=info.get("ttft_seconds"),
        wait=usage.get("queue_wait_seconds"),
    )


def run(port, size, plan, baseline, size_b=None, pairs=0):
    histories = {}

    def turn_for(agent, cache, gate=None):
        code = {"A": "ORCHID", "B": "MAPLE"}[agent]
        count = size_b if agent == "B" and size_b is not None else size
        if agent not in histories:
            histories[agent] = [
                dict(role="system", content=f"Your project is {code}. Reference notes." + " test" * count)
            ]
        msgs = histories[agent]
        turn = len(msgs) // 2 + 1
        msgs.append(
            dict(
                role="user",
                content=f"Round {turn}. Ignore the repeated filler. Reply with only your uppercase project name and the round number followed by the numbers 1 to 10 separated by spaces.",
            )
        )
        if gate:
            gate.wait(timeout=30)
        answer, row = submit(port, msgs, cache)
        if code not in answer or ("MAPLE" if agent == "A" else "ORCHID") in answer:
            raise RuntimeError("wrong agent")
        msgs.append(dict(role="assistant", content=answer))
        return dict(agent=agent, turn=turn, paired=gate is not None, **row)

    last = None
    for agent in plan:
        print(json.dumps(turn_for(agent, not baseline or last == agent)), flush=True)
        last = agent
    if pairs:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for _ in range(pairs):
                gate = Barrier(2)
                tasks = [pool.submit(turn_for, a, not baseline, gate) for a in "AB"]
                for task in tasks:
                    print(json.dumps(task.result()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("size", type=int, help="repetitions of a one-token filler")
    parser.add_argument("plan", help="sequential turns, e.g. AAABABAB")
    parser.add_argument(
        "mode", choices=("cache", "control"), help="control disables caching on switches and paired requests"
    )
    parser.add_argument("--size-b", type=int)
    parser.add_argument("--pairs", type=int, default=0, help="additional rounds with A and B submitted together")
    args = parser.parse_args()
    if not args.plan or set(args.plan) - set("AB") or min(args.size, args.size_b or 0, args.pairs) < 0:
        parser.error("expected A/B turns and nonnegative lengths")
    run(args.port, args.size, args.plan, args.mode == "control", args.size_b, args.pairs)
