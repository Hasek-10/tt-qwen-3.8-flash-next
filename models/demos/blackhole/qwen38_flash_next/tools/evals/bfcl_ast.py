"""Item 4: tool calling on BFCL's non-live AST categories, graded by the gorilla harness's own AST checker.

  <bfcl venv>/bin/python -I bfcl_ast.py --url URL --out-dir DIR [--subset simple_python:100,multiple:50,parallel:50]

Runs in a venv with the PyPI package bfcl-eval (gorilla's berkeley-function-call-leaderboard), which ships the data
and the checker.  Per category the first N entries in file order.  Each entry's functions go out as OpenAI tools
through the harness's own ``convert_to_tool`` (gorilla types to JSON-schema types; a "." in a name becomes "_",
as BFCL does for every OpenAI-style function-calling model), the entry's first-turn messages go out unchanged, no
system prompt, thinking off, temperature 0, 1,024 tokens.  The reply's tool_calls are decoded the way BFCL's OpenAI
function-calling handler decodes them ([{name: json.loads(arguments)}]) and graded with
``eval_checker.ast_eval.ast_checker.ast_checker`` (language python, the entry's category; model name
"qwen3-0.6b-FC", used by the checker only for its underscore_to_dot setting, which BFCL sets for Qwen FC models).

Counts: pass (checker valid), fail (calls decoded, checker says wrong), malformed (no tool call, arguments that are
not JSON, or a tool-call parse error reported by the server), error (HTTP or transport failure).
"""

import argparse
import json
import os
import re
import sys

import bfcl_eval
from bfcl_eval.constants.enums import Language, ModelStyle
from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
from bfcl_eval.model_handler.utils import convert_to_tool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--subset", default="simple_python:100,multiple:50,parallel:50")
ap.add_argument("--model-name", default="qwen3-0.6b-FC")
args = ap.parse_args()

DATA = os.path.join(os.path.dirname(bfcl_eval.__file__), "data")
out = os.path.join(args.out_dir, "raw", "bfcl.jsonl")


def load(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


common.wait_idle(args.url)
common.marker(args.out_dir, "bfcl", "start")
for spec in args.subset.split(","):
    category, count = spec.split(":")
    prefix = next(n for n in sorted(os.listdir(DATA)) if re.fullmatch(rf"BFCL_v\d+_{category}\.json", n))
    entries = load(os.path.join(DATA, prefix))[: int(count)]
    answers = {a["id"]: a for a in load(os.path.join(DATA, "possible_answer", prefix))}
    for entry in entries:
        tools = convert_to_tool(entry["function"], GORILLA_TO_OPENAPI, ModelStyle.OPENAI_COMPLETIONS)
        tools = [t if "type" in t and "function" in t else {"type": "function", "function": t} for t in tools]
        body = {
            "messages": entry["question"][0],
            "tools": tools,
            "max_tokens": 1024,
            "temperature": 0,
            "enable_thinking": False,
            "snapshot_cache": False,
        }
        common.wait_idle(args.url)
        status, document, wall, started = common.post(args.url, body)
        msg = common.message(document)
        calls = msg.get("tool_calls") or []
        q = document.get("qwen38") or {}
        outcome, decoded, check = None, None, None
        if status != 200:
            outcome = "error"
        elif not calls or q.get("tool_parse_errors"):
            outcome = "malformed"
        else:
            try:
                decoded = [{c["function"]["name"]: json.loads(c["function"]["arguments"])} for c in calls]
            except (KeyError, TypeError, ValueError):
                outcome = "malformed"
        if outcome is None:
            check = ast_checker(
                entry["function"],
                decoded,
                answers[entry["id"]]["ground_truth"],
                Language.PYTHON,
                category,
                args.model_name,
            )
            outcome = "pass" if check.get("valid") else "fail"
        record = {
            "id": entry["id"],
            "category": category,
            "data_file": prefix,
            "outcome": outcome,
            "decoded": decoded,
            "content": (msg.get("content") or "")[:1000],
            "check": check,
            "status": status,
            "wall": round(wall, 3),
            "t_start": started,
            **common.summary_fields(document),
        }
        common.append(out, record)
        print(
            f"bfcl {entry['id']}: {outcome} {'' if not check or check.get('valid') else check.get('error_type')}",
            flush=True,
        )
common.marker(args.out_dir, "bfcl", "end")
