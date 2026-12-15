# Eval harness for the QuietBox 2 report

Scripts behind the 2026-12-15 eval run (`/data/q38-validate/evals-20261215/` on the box): speed against context,
SPEED-Bench, long-context needles, BFCL tool calling, strict JSON schema, board power, lane concurrency, AIME 2025 and
GPQA Diamond. Each script talks to a running chat server's OpenAI-compatible endpoint with the standard library only
(`urllib`) and writes one JSON line per request with the server's own `qwen38` block kept whole, so every summary number
can be recomputed from the raw files.

| script | item | notes |
|---|---|---|
| `decode_ctx.py` | batch-1 TTFT and decode tok/s at 1k-256k; the idle and decode power windows | `snapshot_cache: false`, a random nonce first, 256 tokens with `ignore_eos`; `--offset 24` puts the prompt tail inside the 2,048-row slabs |
| `speed_bench.py` | SPEED-Bench throughput split, `low_entropy` | reads `nvidia/SPEED-Bench` parquet directly; placeholder rows (third-party data the authors' framework fetches) are left out and counted |
| `needle.py` | passkey retrieval at 128k and 256k, five depths | exact match on the reply |
| `bfcl_ast.py` | BFCL non-live AST (simple, multiple, parallel) | runs in a venv with PyPI `bfcl-eval`; its own tool conversion and AST checker |
| `json_schema.py` | 16 Draft 2020-12 schemas, prompt-only | the server refuses `response_format` other than text; validated with `jsonschema` |
| `power.py` | per-die board power at 1 Hz | hwmon sysfs of the `blackhole` driver; nothing opens the chips |
| `concurrency.py` | 1/2/4/6 requests at once on a `--lanes` server | 8k in, 1,024 out, greedy |
| `aime.py` | AIME 2025, 30 problems | `MathArena/aime_2025`, thinking on, greedy, max_tokens to the lane's window |
| `gpqa.py` | GPQA Diamond | only with Hugging Face credentials already on the host; it never accepts terms or uses a mirror |
| `summarize.py` | `summary.md` from the raw records, the phase markers and the power log | includes `notes.md` and `readonly.md` from the results folder |
| `job.fish` | the driver: `phase1`, `phase1-aligned`, `lanes-up`, `phase2`, `restore`, `summary` | copy it into the results folder and run it from there |

Python: the checkout's `python_env` (it has `tokenizers`, `pyarrow` and `jsonschema`); `bfcl_ast.py` alone needs the
separate venv (`python3.12 -m venv venv-bfcl && venv-bfcl/bin/pip install bfcl-eval==2026.3.23 soundfile`;
`soundfile` is a missing dependency of `qwen-agent`, which `bfcl-eval` imports).
