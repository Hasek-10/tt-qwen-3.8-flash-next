"""Item 9: GPQA Diamond (Idavidrein/gpqa, 198 questions) -- only with Hugging Face credentials already on the box.

  python -I gpqa.py --url URL --out-dir DIR [--workers 6] [--deadline EPOCH]

The dataset is gated.  This script never logs in, accepts terms or reads a mirror: with no token configured, or a
token that cannot read the file, it records the skip and its reason and exits 0.  When it can read the file it asks
each question as a four-choice problem (the choices shuffled with a per-question fixed seed), thinking on, greedy,
answer as \\boxed{LETTER}, graded on the reply's content.
"""

import argparse
import concurrent.futures
import csv
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--deadline", type=float, default=None)
args = ap.parse_args()
out = os.path.join(args.out_dir, "raw", "gpqa.jsonl")

try:
    import huggingface_hub

    token = huggingface_hub.get_token()
except Exception as error:  # no hub library: no credentials either
    token, huggingface_hub = None, None
if not token:
    common.append(
        out,
        {
            "skipped": True,
            "reason": "no Hugging Face token on the box (HF_TOKEN unset, no token file); "
            "the dataset is gated (an anonymous read returns HTTP 401)",
        },
    )
    print("gpqa: skipped, no Hugging Face credentials on the box", flush=True)
    sys.exit(0)
try:
    path = huggingface_hub.hf_hub_download(
        "Idavidrein/gpqa",
        "gpqa_diamond.csv",
        repo_type="dataset",
        token=token,
        local_dir=os.path.join(args.out_dir, "data"),
    )
except Exception as error:
    common.append(
        out, {"skipped": True, "reason": f"the box's token cannot read the gated file: {type(error).__name__}"}
    )
    print("gpqa: skipped, the token on the box cannot read the dataset", flush=True)
    sys.exit(0)

rows = list(csv.DictReader(open(path, newline="")))
health = common.wait_idle(args.url)
limit = int(health["context_limit"])


def ask(row):
    choices = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
    order = list(range(4))
    random.Random(row["Record ID"]).shuffle(order)
    letters = "ABCD"
    gold = letters[order.index(0)]
    text = (
        row["Question"].strip()
        + "\n\n"
        + "\n".join(f"{letters[i]}) {choices[k].strip()}" for i, k in enumerate(order))
        + "\n\nPlease reason step by step, and put the letter of your final answer within \\boxed{}."
    )
    if args.deadline is not None and time.time() >= args.deadline:
        return {"id": row["Record ID"], "outcome": "not_started_cap"}
    body = {
        "messages": [{"role": "user", "content": text}],
        "max_tokens": limit - 2048,
        "temperature": 0,
        "enable_thinking": True,
        "reasoning_effort": "xhigh",
        "snapshot_cache": False,
    }
    timeout = 7200.0 if args.deadline is None else max(1.0, args.deadline - time.time())
    status, document, wall, started = common.post(args.url, body, timeout=timeout)
    content = common.message(document).get("content") or ""
    start = content.rfind("\\boxed{")
    letter = content[start + 7 : start + 8] if start >= 0 else None
    record = {
        "id": row["Record ID"],
        "gold": gold,
        "predicted": letter,
        "correct": letter == gold,
        "status": status,
        "wall": round(wall, 3),
        "t_start": started,
        **common.summary_fields(document),
    }
    record["outcome"] = (
        "error"
        if status != 200
        else "truncated"
        if record["finish_reason"] == "length"
        else "correct"
        if record["correct"]
        else "wrong"
    )
    common.append(out, record)
    return record


common.marker(args.out_dir, "gpqa", "start")
with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
    results = list(pool.map(ask, rows))
for result in results:
    if result.get("outcome") == "not_started_cap":
        common.append(out, result)
common.marker(args.out_dir, "gpqa", "end")
