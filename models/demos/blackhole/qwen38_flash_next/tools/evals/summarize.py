"""Builds summary.md from the raw records, the phase markers and the power logs.

  python -I summarize.py --out-dir DIR

Hand-written sections are included verbatim when present: notes.md (run notes and flags, first) and readonly.md
(items 10-12, last).  Missing raw files are reported as "not run".
"""

import argparse
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import percentile  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", required=True)
args = ap.parse_args()
D = args.out_dir


def load(name):
    path = os.path.join(D, "raw", name)
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path) if line.strip()]


def f(value, digits=1):
    if value is None:
        return "–"
    return f"{value:,.{digits}f}" if isinstance(value, float) else f"{value:,}"


markers = load("markers.jsonl")
power = [
    s
    for path in sorted(glob.glob(os.path.join(D, "raw", "power-*.jsonl")))
    for s in (json.loads(line) for line in open(path) if line.strip())
    if "dies" in s
]
dies = sorted({pci for s in power for pci in s["dies"]})


def span(phase):
    start = next((m["t"] for m in markers if m["phase"] == phase and m["event"] == "start"), None)
    end = next((m["t"] for m in reversed(markers) if m["phase"] == phase and m["event"] == "end"), None)
    return start, end


def watts(windows):
    samples = [s for s in power if any(a <= s["t"] <= b for a, b in windows)]
    if not samples:
        return None
    row = {
        "n": len(samples),
        "total_mean": statistics.mean(s["total_w"] for s in samples),
        "total_max": max(s["total_w"] for s in samples),
    }
    for pci in dies:
        values = [s["dies"][pci]["w"] for s in samples if s["dies"].get(pci, {}).get("w") is not None]
        row[pci] = (statistics.mean(values), max(values)) if values else (None, None)
    return row


lines = ["# Qwen3.8-Flash-Next on the QuietBox 2: eval run 2026-12-15", ""]
if os.path.exists(os.path.join(D, "notes.md")):
    lines += [open(os.path.join(D, "notes.md")).read().rstrip(), ""]

# 1. decode against context
rows = [r for r in load("decode_ctx.jsonl") if r.get("phase") == "decode_ctx"]
lines += ["## 1. Batch-1 time to first token and decode speed against prompt length", ""]
if rows:
    lines += [
        "Server: `qwen38-server-256k` as configured (`--mtp 4 --prefill-slab 2048 --snapshot-cache-gb 64`). "
        'Each request: fresh natural text with a random nonce first, `"snapshot_cache": false`, thinking off, '
        "256 output tokens (`ignore_eos`). Greedy rows send `temperature 0`; sampled rows send `temperature 1.0, "
        "top_p 0.95, top_k 20`. TTFT is the server's `ttft_seconds`; decode tok/s is the server's "
        "(tokens - 1) / decode seconds. MTP tokens/pass is committed tokens per verify pass.",
        "",
        "| prompt | decoding | N (ok) | prompt tokens | TTFT p50 | TTFT min | TTFT max | decode tok/s p50 (min-max) | MTP tokens/pass p50 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for sampled in (False, True):
        for size in dict.fromkeys(r["size"] for r in rows):
            group = [r for r in rows if r["size"] == size and r["sampled"] == sampled]
            if not group:
                continue
            ok = [r for r in group if r["status"] == 200]
            ttft = [r["ttft"] for r in ok]
            tps = [r["tokens_per_second"] for r in ok if r["tokens_per_second"]]
            tpp = [((r["qwen38"] or {}).get("mtp") or {}).get("tokens_per_pass") for r in ok]
            tpp = [x for x in tpp if x]
            lines.append(
                f"| {size} | {'sampled T=1.0' if sampled else 'greedy'} | {len(group)} ({len(ok)}) | "
                f"{f(int(statistics.median(r['prompt_tokens'] for r in ok))) if ok else '–'} | "
                f"{f(percentile(ttft, .5), 2)} s | {f(min(ttft), 2) if ttft else '–'} s | "
                f"{f(max(ttft), 2) if ttft else '–'} s | {f(percentile(tps, .5))} "
                f"({f(min(tps)) if tps else '–'}-{f(max(tps)) if tps else '–'}) | "
                f"{f(percentile(tpp, .5), 2) if tpp else '– (no passes)'} |"
            )
    aligned = [r for r in load("decode_ctx.jsonl") if r.get("phase") == "decode_ctx_aligned" and r["status"] == 200]
    if aligned:
        lines += [
            "",
            "Slab alignment: the sizes above land a few tokens under a multiple of 2,048, so each prompt's last "
            "~2,040 tokens prefill as 128-row chunks after the last full 2,048-row slab. The same sizes plus 24 "
            "tokens (one greedy request each) put the tail inside the slabs:",
            "",
            "| prompt tokens | slabs / 128-row chunks | TTFT | the sweep's p50 (tokens, slabs / chunks) |",
            "|---|---|---|---|",
        ]
        for r in aligned:
            base = [x for x in rows if x["size"] == r["size"] and not x["sampled"] and x["status"] == 200]
            q, qb = r["qwen38"], (base[0]["qwen38"] if base else {})
            lines.append(
                f"| {f(r['prompt_tokens'])} | {q.get('prefill_slabs')} / {q.get('prefill_long_chunks')} | "
                f"{f(r['ttft'], 2)} s | {f(percentile([x['ttft'] for x in base], .5), 2)} s "
                f"({f(base[0]['prompt_tokens']) if base else '–'}, {qb.get('prefill_slabs')} / {qb.get('prefill_long_chunks')}) |"
            )
    bad = [r for r in rows if r["status"] != 200]
    lines += ["", f"Errors: {len(bad)}." + (f" Statuses {[r['status'] for r in bad]}." if bad else ""), ""]
else:
    lines += ["Not run.", ""]

# 2. SPEED-Bench
sel = load("speed_bench_selection.jsonl")
rows = load("speed_bench.jsonl")
lines += ["## 2. SPEED-Bench throughput split, low_entropy class (batch 1, greedy, thinking off, max_tokens 1024)", ""]
if rows:
    lines += [
        "| bucket | low_entropy rows | placeholder rows left out | N run (ok) | sub-categories | MTP tokens/pass, mean over requests | pooled (tokens / passes) | decode tok/s mean | output tokens mean | hit max_tokens | TTFT p50 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in sel:
        group = [r for r in rows if r["bucket"] == s["bucket"]]
        ok = [r for r in group if r["status"] == 200]
        mtps = [(r["qwen38"].get("mtp") or {}) for r in ok]
        tpp = [m.get("tokens_per_pass") for m in mtps if m.get("tokens_per_pass")]
        committed = sum(r["completion_tokens"] or 0 for r in ok)
        passes = sum(m.get("passes") or 0 for m in mtps)
        subs = {}
        for r in group:
            subs[r["sub_category"]] = subs.get(r["sub_category"], 0) + 1
        tps = [r["tokens_per_second"] for r in ok if r["tokens_per_second"]]
        lines.append(
            f"| {s['bucket']} | {s['low_entropy_rows']} | {s['placeholder_rows']} | {len(group)} ({len(ok)}) | "
            f"{', '.join(f'{k} {v}' for k, v in sorted(subs.items()))} | "
            f"{f(statistics.mean(tpp), 2) if tpp else '–'} | {f(committed / passes, 2) if passes else '–'} | "
            f"{f(statistics.mean(tps)) if tps else '–'} | "
            f"{f(statistics.mean(r['completion_tokens'] for r in ok), 0) if ok else '–'} | "
            f"{sum(1 for r in ok if r['finish_reason'] == 'length')} | "
            f"{f(percentile([r['ttft'] for r in ok], .5), 2)} s |"
        )
    lines.append("")
else:
    lines += ["Not run.", ""]

# 3. needle
rows = load("needle.jsonl")
lines += ["## 3. Long-context needle (random 7-digit passkey; thinking off, greedy)", ""]
if rows:
    lines += [
        "| size | prompt tokens | depths | exact match | reply contains the key | errors |",
        "|---|---|---|---|---|---|",
    ]
    for size in dict.fromkeys(r["size"] for r in rows):
        group = [r for r in rows if r["size"] == size]
        lines.append(
            f"| {size} | {f(min(r['prompt_tokens'] or 0 for r in group))}-{f(max(r['prompt_tokens'] or 0 for r in group))} | "
            f"{', '.join(str(r['depth_pct']) + '%' for r in group)} | "
            f"{sum(r['exact'] for r in group)}/{len(group)} | {sum(r['contains'] for r in group)}/{len(group)} | "
            f"{sum(r['status'] != 200 for r in group)} |"
        )
    misses = [r for r in rows if not r["exact"]]
    for r in misses:
        lines.append(f"- miss: {r['size']} at {r['depth_pct']}%: key {r['key']}, reply {r['reply'][:80]!r}")
    lines.append("")
else:
    lines += ["Not run.", ""]

# 4. BFCL
rows = load("bfcl.jsonl")
lines += ["## 4. Tool calling: BFCL non-live AST subset (gorilla `bfcl-eval` checker)", ""]
if rows:
    files = sorted({r["data_file"] for r in rows})
    lines += [
        f"Data files: {', '.join(files)}. Thinking off, greedy, no system prompt, first N entries in file order.",
        "",
        "Outcomes: pass (the checker accepts the calls), fail (calls made, the checker rejects them), no call (the "
        "reply is prose with no tool call, or a call the server could not parse), error (HTTP or transport).",
        "",
        "| category | N | pass | fail | no call | error | pass rate |",
        "|---|---|---|---|---|---|---|",
    ]
    for category in dict.fromkeys(r["category"] for r in rows):
        group = [r for r in rows if r["category"] == category]
        counts = {k: sum(r["outcome"] == k for r in group) for k in ("pass", "fail", "malformed", "error")}
        lines.append(
            f"| {category} | {len(group)} | {counts['pass']} | {counts['fail']} | {counts['malformed']} | "
            f"{counts['error']} | {100 * counts['pass'] / len(group):.1f}% |"
        )
    counts = {k: sum(r["outcome"] == k for r in rows) for k in ("pass", "fail", "malformed", "error")}
    lines.append(
        f"| all | {len(rows)} | {counts['pass']} | {counts['fail']} | {counts['malformed']} | {counts['error']} | "
        f"{100 * counts['pass'] / len(rows):.1f}% |"
    )
    nocall = [r for r in rows if r["outcome"] == "malformed"]
    if nocall:
        parse = sum(bool((r.get("qwen38") or {}).get("tool_parse_errors")) for r in nocall)
        lines += [
            "",
            f"No call: {len(nocall)} replies, {len(nocall) - parse} of them prose answers with no tool call "
            f"({sum(r['finish_reason'] == 'length' for r in nocall)} cut at max_tokens) and {parse} with a tool-call "
            f"parse error: {', '.join(r['id'] for r in nocall)}.",
        ]
    types = {}
    for r in rows:
        if r["outcome"] == "fail":
            key = (r.get("check") or {}).get("error_type")
            types[key] = types.get(key, 0) + 1
    if types:
        lines += [
            "",
            "Checker error types of the fails: "
            + ", ".join(f"{k} {v}" for k, v in sorted(types.items(), key=lambda kv: -kv[1]))
            + ".",
        ]
    lines.append("")
else:
    lines += ["Not run.", ""]

# 5. JSON schema
rows = load("json_schema.jsonl")
lines += ["## 5. Strict JSON schema (16 Draft 2020-12 schemas, prompt-only)", ""]
if rows:
    probe = next((r for r in rows if r.get("case") == "response_format_probe"), None)
    formats = next((r for r in rows if r.get("case") == "format_checker"), {}).get("formats_checked", [])
    cases = [r for r in rows if r.get("case") not in ("response_format_probe", "format_checker")]
    if probe:
        lines += [
            f"Enforcement: none. A `response_format` of type `json_schema` is refused with HTTP {probe['status']}: "
            f"`{(probe.get('error') or '')[:240]}`. The schema goes in the system prompt only.",
            "",
        ]
    strict = sum(r["strict"]["valid"] for r in cases)
    lines += [
        f"Strict (whole reply parses and validates): **{strict}/{len(cases)}**. Lenient (fence or braces "
        f"stripped): {sum(r['lenient']['valid'] for r in cases)}/{len(cases)}. Replies that did not parse "
        f"strictly: {sum(not r['strict']['parsed'] for r in cases)}. Errors: {sum(r['status'] != 200 for r in cases)}.",
        "",
        f"Formats asserted by the validator: {', '.join(formats) or 'none'}.",
        "",
    ]
    for r in cases:
        if not r["strict"]["valid"]:
            lines.append(f"- {r['case']}: {r['strict']['errors'][:2]}")
    lines.append("")
else:
    lines += ["Not run.", ""]

# 6. power
lines += ["## 6. Board power (hwmon sysfs of the four Blackhole dies, 1 Hz)", ""]
if power:
    phases = []
    a, b = span("idle")
    if a:
        phases.append(("idle (server up, no request, 60 s)", [(a + 2, b - 1)]))
    pre = [r for r in load("decode_ctx.jsonl") if r.get("size") == "128k" and not r["sampled"] and r["status"] == 200]
    if pre:
        phases.append(
            (
                f"128k prefill ({len(pre)} requests)",
                [(r["t_start"] + 1, r["t_start"] + r["prefill_seconds"]) for r in pre],
            )
        )
    dec = [r for r in load("decode_ctx.jsonl") if r.get("phase") == "power_decode" and r["status"] == 200]
    if dec:
        phases.append(
            (
                "batch-1 decode (2k prompt, 2,048 tokens, greedy)",
                [(r["t_start"] + r["ttft"] + 1, r["t_start"] + r["wall"] - 1) for r in dec],
            )
        )
    conc = load("concurrency.jsonl")
    for level in sorted({r["level"] for r in conc}):
        windows = []
        for rnd in sorted({r["round"] for r in conc if r["level"] == level}):
            group = [r for r in conc if r["level"] == level and r["round"] == rnd and r["status"] == 200 and r["ttft"]]
            if group:
                a2 = max(r["t_start"] + r["ttft"] for r in group) + 1
                b2 = min(r["t_start"] + r["wall"] for r in group) - 1
                if b2 > a2:
                    windows.append((a2, b2))
        if windows:
            phases.append((f"lanes server, {level} decoding at once", windows))
    a, b = span("aime")
    if a and b:
        phases.append(("lanes server, AIME run (whole run)", [(a, b)]))
    lines += [
        "| phase | samples | " + " | ".join(f"die {p} mean / max W" for p in dies) + " | total mean W | total max W |",
        "|---|---|" + "---|" * len(dies) + "---|---|",
    ]
    for name, windows in phases:
        row = watts(windows)
        if row:
            lines.append(
                f"| {name} | {row['n']} | "
                + " | ".join(f"{f(row[p][0])} / {f(row[p][1])}" for p in dies)
                + f" | {f(row['total_mean'])} | {f(row['total_max'])} |"
            )
    lines += [
        "",
        "Source: `/sys/class/hwmon/hwmon*/power1_input` of the `blackhole` driver (one node per die, 1 W "
        "resolution); the chips' own telemetry, not wall power: host CPU, memory, fans and PSU losses are not in it.",
        "",
    ]
else:
    lines += ["Not run.", ""]

# 7. concurrency
rows = load("concurrency.jsonl")
lines += ["## 7. Concurrency on the six-lane 64k server (8k input, 1,024 output, greedy, thinking off)", ""]
if rows:
    lines += [
        "| at once | rounds | requests ok | aggregate tok/s (mean of rounds) | per-request decode tok/s p50 (min-max) | TTFT p50 | TTFT max | MTP tokens/pass p50 | board W (all decoding) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for level in sorted({r["level"] for r in rows}):
        group = [r for r in rows if r["level"] == level]
        ok = [r for r in group if r["status"] == 200]
        rounds = sorted({r["round"] for r in group})
        agg = [
            next(r for r in group if r["round"] == k)["round_tokens"]
            / (
                next(r for r in group if r["round"] == k)["round_end"]
                - next(r for r in group if r["round"] == k)["round_start"]
            )
            for k in rounds
        ]
        tps = [r["tokens_per_second"] for r in ok if r["tokens_per_second"]]
        ttft = [r["ttft"] for r in ok if r["ttft"] is not None]
        tpp = [((r["qwen38"] or {}).get("mtp") or {}).get("tokens_per_pass") for r in ok]
        tpp = [x for x in tpp if x]
        windows = []
        for k in rounds:
            g = [r for r in ok if r["round"] == k and r["ttft"]]
            if g:
                a2, b2 = max(r["t_start"] + r["ttft"] for r in g) + 1, min(r["t_start"] + r["wall"] for r in g) - 1
                if b2 > a2:
                    windows.append((a2, b2))
        w = watts(windows) if windows else None
        lines.append(
            f"| {level} | {len(rounds)} | {len(ok)}/{len(group)} | {f(statistics.mean(agg))} | "
            f"{f(percentile(tps, .5))} ({f(min(tps)) if tps else '–'}-{f(max(tps)) if tps else '–'}) | "
            f"{f(percentile(ttft, .5), 2)} s | {f(max(ttft), 2) if ttft else '–'} s | "
            f"{f(percentile(tpp, .5), 2) if tpp else '–'} | {f(w['total_mean']) if w else '–'} |"
        )
    lines.append("")
else:
    lines += ["Not run.", ""]

# 8. AIME
rows = [r for r in load("aime.jsonl") if "outcome" in r]
lines += [
    "## 8. AIME 2025 (MathArena/aime_2025, 30 problems; lanes server, greedy, thinking on, reasoning_effort xhigh)",
    "",
]
if rows:
    a, b = span("aime")
    wall = (b - a) if a and b else None
    done = [r for r in rows if r["outcome"] != "not_started_cap"]
    tokens = sum(r.get("completion_tokens") or 0 for r in done)
    counts = {
        k: sum(r["outcome"] == k for r in rows) for k in ("correct", "wrong", "truncated", "error", "not_started_cap")
    }
    lens = [r["completion_tokens"] for r in done if r.get("completion_tokens")]
    lines += [
        f"Correct: **{counts['correct']}/30**. Wrong (finished, wrong answer): {counts['wrong']}. Truncated at max_tokens: "
        f"{counts['truncated']}. Errors: {counts['error']}. Not started before the cap: {counts['not_started_cap']}.",
        "",
        f"Wall time {f(wall / 60 if wall else None)} min; {f(tokens)} completion tokens; aggregate "
        f"{f(tokens / wall if wall else None)} tok/s over six lanes. Output tokens per problem: median "
        f"{f(percentile(lens, .5), 0)}, max {f(max(lens)) if lens else '–'}; max_tokens per request "
        f"{f(min(r.get('max_tokens') or 0 for r in done))}-{f(max(r.get('max_tokens') or 0 for r in done))}.",
        "",
    ]
    lines.append("| problem | gold | predicted | outcome | completion tokens | wall s |")
    lines.append("|---|---|---|---|---|---|")
    for r in sorted(done, key=lambda r: r["problem_idx"]):
        lines.append(
            f"| {r['problem_idx']} | {r.get('gold')} | {r.get('predicted')} | {r['outcome']} | "
            f"{f(r.get('completion_tokens'))} | {f(r.get('wall'), 0)} |"
        )
    lines.append("")
else:
    lines += ["Not run.", ""]

# 9. GPQA
rows = load("gpqa.jsonl")
lines += ["## 9. GPQA Diamond", ""]
if rows and rows[0].get("skipped"):
    lines += [f"Skipped: {rows[0]['reason']}.", ""]
elif rows:
    done = [r for r in rows if r.get("outcome") not in (None, "not_started_cap")]
    lines += [
        f"Correct {sum(r['outcome'] == 'correct' for r in done)}/{len(done)} of 198 (truncated "
        f"{sum(r['outcome'] == 'truncated' for r in done)}, errors {sum(r['outcome'] == 'error' for r in done)}).",
        "",
    ]
else:
    lines += ["Not run.", ""]

if os.path.exists(os.path.join(D, "readonly.md")):
    lines += [open(os.path.join(D, "readonly.md")).read().rstrip(), ""]
open(os.path.join(D, "summary.md"), "w").write("\n".join(lines) + "\n")
print(f"wrote {os.path.join(D, 'summary.md')} ({len(lines)} lines)")
