"""Item 3: passkey retrieval in a long natural-text haystack.

  python -I needle.py --url URL --out-dir DIR [--sizes 128k,256k] [--depths 10,30,50,70,90]

One request per (size, depth): a fresh corpus slice (random nonce first) of about the size, a random 7-digit passkey
sentence inserted at the depth (a fraction of the haystack's tokens, moved to the next line break), then the question.
Thinking off, temperature 0, 32 output tokens, "snapshot_cache": false.  Exact match: the reply with whitespace and
final punctuation stripped equals the passkey; "contains" is also recorded.  128k is 131,072 prompt tokens; 256k is
the server's context limit less the output and a margin.
"""

import argparse
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--sizes", default="128k,256k")
ap.add_argument("--depths", default="10,30,50,70,90")
ap.add_argument("--seed", default="needle-20261215")
args = ap.parse_args()

out = os.path.join(args.out_dir, "raw", "needle.jsonl")
health = common.wait_idle(args.url)
limit = int(health["context_limit"])
corpus = common.Corpus(args.seed)
rng = random.Random(args.seed + "-keys")
QUESTION = (
    "\n\nSomewhere in the documents above there is a pass key. What is the pass key? " "Reply with the number only."
)

common.marker(args.out_dir, "needle", "start")
for size in args.sizes.split(","):
    target = limit - 32 - 160 if size == "256k" else int(size.rstrip("k")) * 1024
    for depth in [int(d) for d in args.depths.split(",")]:
        key = str(rng.randrange(1_000_000, 10_000_000))
        needle = f"\nThe pass key is {key}. Remember it. {key} is the pass key.\n"
        budget = target - 40 - corpus.count(QUESTION) - corpus.count(needle)
        ids = corpus.ids_of(budget)
        cut = int(len(ids) * depth / 100)
        before, after = corpus.tokenizer.decode(ids[:cut]), corpus.tokenizer.decode(ids[cut:])
        newline = after.find("\n")
        if 0 <= newline < 2000:
            before, after = before + after[: newline + 1], after[newline + 1 :]
        text = corpus.nonce() + before + needle + after + QUESTION
        body = {
            "messages": [{"role": "user", "content": text}],
            "max_tokens": 32,
            "temperature": 0,
            "enable_thinking": False,
            "snapshot_cache": False,
        }
        common.wait_idle(args.url)
        status, document, wall, started = common.post(args.url, body)
        reply = (common.message(document).get("content") or "").strip()
        exact = re.sub(r"[\s.!,;:]+$", "", reply) == key
        record = {
            "size": size,
            "target_tokens": target,
            "depth_pct": depth,
            "key": key,
            "reply": reply[:200],
            "exact": exact,
            "contains": key in reply,
            "status": status,
            "wall": round(wall, 3),
            "t_start": started,
            **common.summary_fields(document),
        }
        common.append(out, record)
        print(
            f"needle {size} depth {depth}%: status {status}, prompt {record['prompt_tokens']}, key {key}, "
            f"reply {reply[:40]!r}, exact {exact}",
            flush=True,
        )
common.marker(args.out_dir, "needle", "end")
