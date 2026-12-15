"""Item 2: SPEED-Bench (nvidia/SPEED-Bench) throughput split, low_entropy class, batch 1, greedy.

  python -I speed_bench.py --url URL --out-dir DIR --data DIR [--buckets 1k,8k] [--per-bucket 32] [--max-tokens 1024]

docs/NUMERICS.md ran the authors' framework (specdec_bench) over the 1k/8k/16k buckets, 32 prompts per entropy class
on 1k and 8k, thinking off, greedy, 4096 tokens per turn.  The framework is not on this box, so this script reads the
dataset's parquet directly: low_entropy rows only, the rows that hold a placeholder notice instead of a prompt
("FULL BENCHMARK DATA SHOULD BE FETCHED ...": their text comes from third-party hosts via the framework's script)
are left out and counted, and the prompts are taken round-robin over the sub-categories (code_completion, sort) in
dataset order.  Thinking off, temperature 0, max_tokens 1024, EOS honoured, "snapshot_cache": false.

Per request it keeps the server's MTP record; the acceptance length here is the server's committed tokens per
verify pass (``qwen38.mtp.tokens_per_pass``), which counts the free token of every pass like the paper's AL but
not the framework's convention for the prefill token and the EOS (docs/NUMERICS.md), so it reads slightly
differently from the framework's Request_AL.
"""

import argparse
import os
import sys

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--buckets", default="1k,8k")
ap.add_argument("--per-bucket", type=int, default=32)
ap.add_argument("--max-tokens", type=int, default=1024)
args = ap.parse_args()

PLACEHOLDER = "FULL BENCHMARK DATA SHOULD BE FETCHED"
out = os.path.join(args.out_dir, "raw", "speed_bench.jsonl")
common.marker(args.out_dir, "speed_bench", "start")
for bucket in args.buckets.split(","):
    frame = pq.read_table(os.path.join(args.data, f"speed-bench-throughput_{bucket}.parquet")).to_pandas()
    low = frame[frame.category == "low_entropy"]
    real = low[~low.turns.map(lambda turns: PLACEHOLDER in turns[0])]
    queues = {name: list(group.itertuples()) for name, group in real.groupby("sub_category", sort=True)}
    chosen = []
    while len(chosen) < args.per_bucket and any(queues.values()):
        for name in sorted(queues):
            if queues[name] and len(chosen) < args.per_bucket:
                chosen.append(queues[name].pop(0))
    common.append(
        os.path.join(args.out_dir, "raw", "speed_bench_selection.jsonl"),
        {
            "bucket": bucket,
            "low_entropy_rows": int(len(low)),
            "placeholder_rows": int(len(low) - len(real)),
            "chosen": [row.question_id for row in chosen],
        },
    )
    for index, row in enumerate(chosen):
        body = {
            "messages": [{"role": "user", "content": row.turns[0]}],
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "enable_thinking": False,
            "snapshot_cache": False,
        }
        common.wait_idle(args.url)
        status, document, wall, started = common.post(args.url, body)
        record = {
            "bucket": bucket,
            "index": index,
            "question_id": row.question_id,
            "sub_category": row.sub_category,
            "status": status,
            "wall": round(wall, 3),
            "t_start": started,
            **common.summary_fields(document),
        }
        common.append(out, record)
        mtp = (record.get("qwen38") or {}).get("mtp") or {}
        print(
            f"speed_bench {bucket} {index} {row.sub_category}: status {status}, prompt {record['prompt_tokens']}, "
            f"out {record['completion_tokens']}, {record['tokens_per_second']} tok/s, "
            f"tokens/pass {mtp.get('tokens_per_pass')}",
            flush=True,
        )
common.marker(args.out_dir, "speed_bench", "end")
