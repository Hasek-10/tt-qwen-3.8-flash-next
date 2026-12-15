"""Item 8: AIME 2025 (MathArena/aime_2025, all 30 problems), greedy, thinking on, on the lanes server.

  python -I aime.py --url URL --out-dir DIR --data FILE [--workers 6] [--deadline EPOCH]

Prompt: the problem, then "Please reason step by step, and put your final answer within \\boxed{}." (the prompt
Qwen's model cards use for math).  Thinking on with reasoning_effort "xhigh" (the template's unbounded level: only
the answer reserve limits the reasoning), temperature 0 (the lanes decode greedily), and max_tokens as large as the
lane's window allows: the server's context limit less the prompt's tokens and a 128-token margin.  Six workers, so
the six lanes stay full.  Graded on the reply's content only (not the reasoning): the last \\boxed{...}, as an
integer, against the dataset's answer.  A request still running at --deadline is cut by its client timeout and
counted as unfinished.
"""

import argparse
import concurrent.futures
import os
import re
import sys
import time

import pyarrow.parquet as pq
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--deadline", type=float, default=None)
args = ap.parse_args()

SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
out = os.path.join(args.out_dir, "raw", "aime.jsonl")
problems = pq.read_table(args.data).to_pandas().to_dict("records")
tokenizer = Tokenizer.from_file(common.TOKENIZER)
health = common.wait_idle(args.url)
limit = int(health["context_limit"])


def last_boxed(text):
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, i = 0, start + len("\\boxed{") - 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i + 1 : j]
    return None


def as_int(value):
    if value is None:
        return None
    value = re.sub(r"\\text\{[^}]*\}|\\,|\s|\$|\^\{?\\circ\}?", "", str(value))
    value = value.replace("\\!", "").rstrip(".")
    try:
        return int(value)
    except ValueError:
        try:
            number = float(value)
            return int(number) if number.is_integer() else None
        except ValueError:
            return None


def solve(problem):
    content = str(problem["problem"]) + SUFFIX
    budget = limit - len(tokenizer.encode(content).ids) - 128
    body = {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": budget,
        "temperature": 0,
        "enable_thinking": True,
        "reasoning_effort": "xhigh",
        "snapshot_cache": False,
    }
    timeout = 7200.0 if args.deadline is None else max(1.0, args.deadline - time.time())
    if args.deadline is not None and time.time() >= args.deadline:
        return {"problem_idx": int(problem["problem_idx"]), "outcome": "not_started_cap"}
    status, document, wall, started = common.post(args.url, body, timeout=timeout)
    msg = common.message(document)
    answer = last_boxed(msg.get("content") or "")
    reasoning_answer = last_boxed(msg.get("reasoning_content") or "")
    gold = as_int(problem["answer"])
    predicted = as_int(answer)
    record = {
        "problem_idx": int(problem["problem_idx"]),
        "gold": gold,
        "boxed": answer,
        "predicted": predicted,
        "correct": predicted is not None and predicted == gold,
        "boxed_in_reasoning_only": reasoning_answer,
        "max_tokens": budget,
        "status": status,
        "wall": round(wall, 3),
        "t_start": started,
        "content_tail": (msg.get("content") or "")[-600:],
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
    print(
        f"aime {record['problem_idx']}: {record['outcome']} (pred {predicted}, gold {gold}, "
        f"{record['completion_tokens']} tokens, {wall:.0f} s)",
        flush=True,
    )
    return record


common.marker(args.out_dir, "aime", "start", workers=args.workers, context_limit=limit)
began = time.time()
with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
    results = list(pool.map(solve, problems))
for result in results:
    if result.get("outcome") == "not_started_cap":
        common.append(out, result)
common.marker(args.out_dir, "aime", "end", wall=time.time() - began)
