"""Item 7: concurrency on the lanes server: 1, 2, 4 and 6 requests at once.

  python -I concurrency.py --url URL --out-dir DIR [--levels 1,2,4,6] [--rounds 2]

Every request: its own fresh 8k corpus slice (random nonce first, so no lane reuses another's prefix), 1,024 output
tokens with ignore_eos, temperature 0, thinking off, "snapshot_cache": false.  A round starts its n requests together
(a barrier) and ends when the last one returns; the server is idle between rounds.  Per round: aggregate tokens per
second = the round's completion tokens / its wall clock (first send to last reply, prefill and admission included).
Per request: decode tok/s ((tokens - 1) / decode seconds, the server's) and time to first token (server-measured from
submission, so it includes the wait for a lane's admission).  Markers per level cut the power log.
"""

import argparse
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--levels", default="1,2,4,6")
ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--input", type=int, default=8192)
ap.add_argument("--output", type=int, default=1024)
ap.add_argument("--seed", default="concurrency-20261215")
args = ap.parse_args()

out = os.path.join(args.out_dir, "raw", "concurrency.jsonl")
corpus = common.Corpus(args.seed)
ASK = "\n\nWrite a long essay about these documents."
common.wait_idle(args.url)
for level in [int(n) for n in args.levels.split(",")]:
    common.marker(args.out_dir, f"concurrency_{level}", "start")
    for round_index in range(args.rounds):
        bodies = [
            {
                "messages": [{"role": "user", "content": corpus.text(args.input - 40 - corpus.count(ASK)) + ASK}],
                "max_tokens": args.output,
                "ignore_eos": True,
                "temperature": 0,
                "enable_thinking": False,
                "snapshot_cache": False,
            }
            for _ in range(level)
        ]
        common.wait_idle(args.url)
        barrier = threading.Barrier(level)
        results = [None] * level

        def worker(i):
            barrier.wait()
            results[i] = common.post(args.url, bodies[i])

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(level)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        first = min(r[3] for r in results)
        last = max(r[3] + r[2] for r in results)
        tokens = sum(((r[1].get("usage") or {}).get("completion_tokens") or 0) for r in results)
        for i, (status, document, wall, started) in enumerate(results):
            common.append(
                out,
                {
                    "level": level,
                    "round": round_index,
                    "request": i,
                    "status": status,
                    "wall": round(wall, 3),
                    "t_start": started,
                    "round_start": first,
                    "round_end": last,
                    "round_tokens": tokens,
                    **common.summary_fields(document),
                },
            )
        print(
            f"concurrency {level} round {round_index}: {tokens} tokens in {last - first:.1f} s = "
            f"{tokens / (last - first):.1f} tok/s aggregate; statuses {[r[0] for r in results]}",
            flush=True,
        )
    common.marker(args.out_dir, f"concurrency_{level}", "end")
