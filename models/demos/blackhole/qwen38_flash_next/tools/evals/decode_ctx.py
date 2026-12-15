"""Item 1 (and the power phases of item 6): batch-1 time to first token and decode speed against prompt length.

  python -I decode_ctx.py --url URL --out-dir DIR [--sizes 1k,2k,...] [--reps 3] [--sampled 2k,32k] [--power-phases]

Each request: a fresh corpus slice with a random nonce first, "snapshot_cache": false (no restore, no save), thinking
off, 256 output tokens with ignore_eos, temperature 0 (the greedy MTP loop as the server is configured).  The sampled
rows send temperature 1.0, top_p 0.95, top_k 20 (the model card's thinking-mode values) with thinking still off.
"256k" is the server's context limit less the 256 output tokens and a small margin for the chat template.

--offset N adds N tokens to every size: the sweep's sizes land a few tokens under a multiple of 2,048, so the prompt's
last ~2,040 tokens prefill as 128-row chunks after the last full slab; --offset 24 --phase decode_ctx_aligned puts
them just past it (the same sizes with the tail in slabs) to show what that costs.

--power-phases adds, first, 60 s of idle (nothing sent) and, last, one long decode (2k prompt, 2,048 tokens) so the
power log has a steady decode window; the 128k prefills of the sweep give the prefill window.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--sizes", default="1k,2k,8k,16k,32k,64k,128k,256k")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--sampled", default="2k,32k")
ap.add_argument("--power-phases", action="store_true")
ap.add_argument("--seed", default="decode-ctx-20261215")
ap.add_argument(
    "--offset",
    type=int,
    default=0,
    help="tokens added to each size (e.g. 24 puts a prompt just past a 2,048-row slab boundary)",
)
ap.add_argument("--phase", default="decode_ctx", help="the records' phase and the marker name")
args = ap.parse_args()

out = os.path.join(args.out_dir, "raw", "decode_ctx.jsonl")
health = common.wait_idle(args.url)
limit = int(health["context_limit"])
corpus = common.Corpus(args.seed)
ASK = "\n\nWrite a long essay about these documents."
TEMPLATE = 40  # the chat template's tokens around the user message, measured below and recorded


def target_of(size: str) -> int:
    if size == "256k":
        return limit - 256 - 96
    return int(size.rstrip("k")) * 1024 + args.offset


def run(size, rep, sampled, max_tokens=256, phase=args.phase):
    target = target_of(size)
    text = corpus.text(target - TEMPLATE - corpus.count(ASK)) + ASK
    body = {
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "enable_thinking": False,
        "snapshot_cache": False,
    }
    body.update({"temperature": 1.0, "top_p": 0.95, "top_k": 20} if sampled else {"temperature": 0})
    common.wait_idle(args.url)
    status, document, wall, started = common.post(args.url, body)
    record = {
        "phase": phase,
        "size": size,
        "target_tokens": target,
        "rep": rep,
        "sampled": sampled,
        "max_tokens": max_tokens,
        "status": status,
        "wall": round(wall, 3),
        "t_start": started,
        **common.summary_fields(document),
    }
    common.append(out, record)
    tps = record.get("tokens_per_second")
    print(
        f"{phase} {size} rep {rep} {'sampled' if sampled else 'greedy'}: status {status}, prompt "
        f"{record['prompt_tokens']}, ttft {record['ttft']}, decode {tps} tok/s",
        flush=True,
    )


if args.power_phases:
    common.marker(args.out_dir, "idle", "start")
    time.sleep(60)
    common.marker(args.out_dir, "idle", "end")

common.marker(args.out_dir, args.phase, "start", context_limit=limit, offset=args.offset)
for size in args.sizes.split(","):
    for rep in range(args.reps):
        run(size, rep, sampled=False)
for size in [s for s in args.sampled.split(",") if s]:
    for rep in range(args.reps):
        run(size, rep, sampled=True)
common.marker(args.out_dir, args.phase, "end")

if args.power_phases:
    common.marker(args.out_dir, "power_decode", "start")
    run("2k", 0, sampled=False, max_tokens=2048, phase="power_decode")
    common.marker(args.out_dir, "power_decode", "end")
