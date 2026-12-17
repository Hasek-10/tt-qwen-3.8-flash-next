# Qwen3.8-Flash-Next on one Tenstorrent QuietBox 2

A 256K-context, OpenAI-compatible server for Qwen3.8-Flash-Next on one Tenstorrent QuietBox 2 (four Blackhole dies),
plus a six-lane 64K configuration for multi-agent serving. This branch, `quietbox2`, carries all of the QuietBox 2
work in one line: batched lanes with prompt and conversation reuse, a 23.5 s warm start, a host-RAM snapshot cache
that resumes a 190K-token conversation in about 5 s, a faster 256K prefill, and fixes for tt-metal under IOMMU
translation. Every number below was measured on one QuietBox 2 unless the row says otherwise, with its date.

## At a glance

| | |
|---|---|
| Model | Qwen3.8-Flash-Next (`Qwen/Qwen3.8-Flash-Next`, ModelScope release `2741eec155`): Qwen's card gives 125B parameters, 6B active, 51B of them in the PLE n-gram table. 48 hybrid layers (36 gated delta-net, 12 sparse attention with an indexer), a 512-expert MoE with 10 routed per token in every layer, one MTP layer |
| Hardware | one Tenstorrent QuietBox 2: two p300c cards, four Blackhole dies (`--profile qb2`), $10,110 as bought in September 2026 |
| Precision | routed experts BFP4_b (4.5 bits per weight, cast from BF16, no calibration); dense projections, shared experts and LM head BFP8_b (8.5); router, embeddings, norms and KV cache BF16; [table below](#quantization-and-precision) |
| Context | 262,144 tokens on one stream, or six lanes of 65,536 |
| Serving | OpenAI-compatible `/v1/chat/completions` with tools, thinking, streaming and per-response MTP statistics |
| Quality, 2026-12-15 | AIME 2025 29/30 (greedy, 64K window), BFCL tool calling 170/200, JSON schema 16/16, passkey 10/10 at 128K and 256K; GPQA Diamond not run ([details](#quality)) |
| License | Apache-2.0, as upstream |

## Headline numbers

Measured on 2026-12-15 on the 256K server as it runs in service (`--mtp 4 --prefill-slab 2048 --snapshot-cache-gb 64`,
`QWEN38_HOISTED_MASK_BYTES_MAX=256M`), 36 requests, all of them successful, and within 1 % of the 2026-12-07 run
except where noted. Other rows give their own dates.

| Metric | Value | Setting | Measured |
|---|---|---|---|
| Prefill, 256K server | **0.578 ms per prompt token** (about 1,730 tok/s) from 32K to 250K tokens | 256K single stream | 2026-12-15 |
| Time to first token, cold | 1.77 s at 2K, 2.75 s at 4K, 19.1 s at 33K, 75.8 s at 131K, 144.7 s at 250K, **155.7 s at 261,945 tokens** (the context limit) | same | 2026-12-15 |
| Time to first token, next turn of the same conversation | **0.75 s** for +30 tokens and 2.2 to 2.5 s for +2,048, at 32K and 128K (a fresh first turn takes 19 s and 78 s) | same | 2026-12-15 |
| Time to first token, resumed from the snapshot cache | **5.2 to 6.5 s at 186K to 199K tokens** against 107 s cold; 3.0 to 4.7 s at 56K to 66K; 2.0 to 3.5 s at 26K to 31K | `--snapshot-cache-gb 64` | 2026-12-15 |
| Snapshot restore alone | 0.15 to 0.93 s from host RAM (26K to 199K tokens); about 5 ms from the device copy; saving a snapshot 0.1 to 0.7 s | same | 2026-12-15 |
| Decode, 256K server | **48.3 tok/s at 2K and 49.9 tok/s at 128K** context, temperature 0, 256 tokens | `--mtp 4` | 2026-12-15 |
| MTP acceptance, code | **4.18 tokens per pass** greedy, 4.06 sampled, **3.74 with thinking on** (SPEED-Bench coding, 205 requests); about 3.41 at MTP 3 with InferenceX's sampling, against their interim 3.24 | `--mtp 4` | 2026-12-16 |
| MTP acceptance, essay text | 2.59 to 2.66 tokens per pass (greedy, thinking off); 3.05 averaged over all traffic since the server started | `--mtp 4` | 2026-12-15 |
| Decode in agent runs | about 66 tok/s (Hermes agent traffic) | `--mtp 4` | 2026-12 |
| Decode, single stream, code prompt | 111.6 tok/s (4.49 tokens per pass, 40.2 ms per pass) | 64K, `--mtp 4` | 2026-10-13 |
| Decode with host drafting, edit task | 276.2 tok/s (14.14 tokens per pass) | `--mtp 15`, `draft_source: hybrid` (branch `perf/flash-next-qb2-v2`) | 2026-10-13 |
| Six lanes, real agent traffic | 35.9 tok/s median per request with all six decoding (68,071 requests) | 64K, `--lanes 6 --mtp 4` | 2026-10-20 to 10-29 |
| Six lanes, burst | 226 tok/s aggregate, 43 to 75 per request | 64K, `--lanes 6 --mtp 4` | 2026-10-13 |
| Warm start to READY | **23.5 s** (was 158.3 s); 38.7 s from a cold page cache; 61.4 s with the startup acceptance | 64K lanes unit | 2026-11-29 |
| Front-end restart | 2 s | two-process server (`--device-socket`) | 2026-11-29 |
| Exactness | every resumed reply matched a fresh prefill in its tokens and top-5 logprobs, 20 of 20 turns | snapshot cache | 2026-12-01 |
| Prefill speedup from the mask hoist | about 14 % | `QWEN38_HOISTED_MASK_BYTES_MAX=256M`, against the 64 MiB default cap | 2026-12-01 |

**MTP acceptance in detail.** Acceptance depends on the text far more than on the settings: code is easy for the
drafter and prose is hard. On 2026-12-16 we ran the 70 SPEED-Bench coding prompts that have real text (qualitative
split, category coding; 61 HumanEvalPack, 9 Spec-Bench; the 10 competitive-programming rows that SPEED-Bench fetches
at prepare time were not run, and they are harder, so read these as slightly high) against the live 256K server, one
request at a time, snapshot cache off, 4,096 output tokens:

| Setting | Tokens per pass at k = 4 | Estimated at k = 3 | Decode tok/s, mean per request |
|---|---|---|---|
| Thinking off, greedy (79 requests) | **4.18** | 3.50 | 85.0 |
| Thinking off, T 0.7, top-p 0.8, top-k 20, presence 1.5 (79) | 4.06 | 3.41 | 78.0 |
| Thinking on, T 1.0, top-p 0.95, top-k 20 (47) | 3.74 | 3.20 | 71.0 |

The k = 3 column is derived from the same k = 4 passes (1 + mean of min(accepted, 3)); the server runs only at k = 4.
Per-depth conditional acceptance is flat, 0.91 at every depth greedy and about 0.85 thinking on, and 68 % of greedy
code passes accept all four drafts. InferenceX's published numbers for this model (vLLM MTP on the FP8 checkpoint,
B300, same prompts and sampling) are 3.24 at MTP 3 with thinking off (an interim value), and 2.32 at MTP 3 and 2.47 at
MTP 4 with thinking on. On essay text the 2026-12-15 run measured 2.59 to 2.66 tokens per pass, with per-draft
acceptance 0.73 / 0.60 / 0.63 / 0.56 at 2K and 0.71 / 0.71 / 0.58 / 0.54 at 128K (greedy, thinking off).

Every response reports acceptance in its `qwen38.mtp` field (a histogram of accepted drafts and a per-pass list), and
`/health` keeps the running total, so no extra logging is needed. Requests sent with logprobs decode one token at a
time. Upstream's 4x p150 line measured 3.25 tokens per pass on SPEED-Bench across all categories (32K, greedy,
672 prompts, 2026-09-30; `models/demos/blackhole/qwen38_flash_next/docs/NUMERICS.md`).

**Cache size.** A 262K-token prompt plus 128K-token conversations overflows the 64 GiB snapshot cache, and the
least-recently-used states are evicted. Size `--snapshot-cache-gb` for the conversations you want kept.

## Quality

Run on 2026-12-15 on this QuietBox 2 with the harness in
[`tools/evals/`](models/demos/blackhole/qwen38_flash_next/tools/evals/README.md), which logs every request with the
server's own `qwen38` block, so each number can be recomputed from the raw records. The scores are for this port as
served (BFP4 experts, BFP8 dense weights), not for the BF16 model. Brackets are 95 % Wilson intervals; with N this
small they are wide.

| Eval | Server and settings | Score | Errors and truncations | Wall time | Qwen's published score (BF16) |
|---|---|---|---|---|---|
| AIME 2025 (`MathArena/aime_2025`, 30 problems) | six-lane 64K server; greedy; thinking on, `reasoning_effort: xhigh`; `max_tokens` up to the lane's window (64,532 to 65,300) | **29/30** (96.7 %, [83, 99]) | 0 errors, 0 wrong answers, 1 truncated: problem 14 used 65,196 tokens and gave no answer | 27.1 min; 424,963 completion tokens at 261 tok/s across six lanes; median 8,628 tokens per problem | none published |
| GPQA Diamond | not run | – | the dataset is gated, and the box has no Hugging Face credentials | – | 91.7 |
| Tool calling: BFCL non-live AST, first N of each category (`bfcl-eval` 2026.3.23 checker) | 256K server; greedy; thinking off; no system prompt | **170/200** (85.0 %, [79, 89]): simple_python 87/100, multiple 46/50, parallel 37/50 | 0 errors; 9 replies answered in prose with no tool call (1 of them cut at `max_tokens`); parallel failures are mostly a wrong number of calls (7) | in the 62 min first phase | none published |
| Strict JSON schema (16 Draft 2020-12 schemas, 20 string formats) | 256K server; greedy; the schema in the system prompt only | **16/16** strict (whole reply parses and validates; [81, 100]) | 0 | in the first phase | – |
| Passkey needle (random 7-digit key at depths 10, 30, 50, 70 and 90 %) | 256K server; greedy; thinking off | **5/5 at 128K, 5/5 at 256K** (261,883 to 261,886 prompt tokens) | 0 | in the first phase | – |

**Read these with care.**

- **Not like-for-like.** AIME ran greedy because the lanes decode greedily, and it was bounded by the lane's 64K
  window. Qwen recommends temperature 1.0, top_p 0.95, top_k 20 and up to 262,144 reasoning tokens, and the
  QuietBox 2 card on Hugging Face that we set our reporting against ran at temperature 1.0. So 29/30 compares with
  neither. AIME 2025 (February 2025) also predates the model, so contamination cannot be ruled out.
- **The JSON suite is at its ceiling.** It is too easy to separate configurations, and the server has no constrained
  decoding: it refuses a `response_format` other than text, so the schema is enforced by the prompt alone.
- **Not run:** GPQA Diamond (gated), SWE-bench and Qwen's other published benchmarks (LiveCodeBench v6 91.9,
  SWE-bench Pro 62.5, IFBench 81.3 and the rest in the model card).

## Speed by protocol

Same run, 2026-12-15. 0 errors in every table. Power is the chips' own telemetry (hwmon on the four Blackhole dies,
1 Hz, 1 W resolution), not wall power: host CPU, memory, fans and PSU losses are not in it. Tokens per second per
$1K uses the $10,110 the QuietBox 2 cost in September 2026.

### Batch-1 time to first token and decode against prompt length

The 256K server as served. Each request: fresh natural text with a random nonce first, `"snapshot_cache": false`,
thinking off, 256 output tokens with `ignore_eos`. Decode tok/s is the server's (tokens - 1) / decode seconds.

Prefill runs in 2,048-token slabs, and the tail after the last full slab runs in slower 128-row chunks, so a prompt
a few tokens short of a multiple of 2,048 pays about 1.7 s more than one just past it. The sweep's sizes landed just
short, so the table gives both where we measured both.

| Prompt | TTFT just past a slab boundary (1 request) | TTFT a few tokens short, p50 (min to max), 3 requests | Decode tok/s, p50 (min to max) | MTP tokens per pass |
|---|---|---|---|---|
| 1K | – | 1.56 s (1.55 to 1.56) at 1,021 tokens | 49.3 (49.3 to 54.1) | 2.55 |
| 2K | 1.77 s at 2,093 tokens (headline run, same day) | 3.01 s (3.01 to 3.03) at 2,044 | 47.2 (47.2 to 49.7) | 2.53 |
| 8K | **4.75 s** at 8,213 | 6.59 s (6.56 to 6.61) at 8,189 | 44.5 (43.7 to 50.7) | 2.40 |
| 16K | – | 11.19 s (11.19 to 11.23) at 16,381 | 51.8 (48.2 to 53.0) | 2.77 |
| 32K | **18.69 s** at 32,790 | 20.53 s (20.47 to 20.53) at 32,764 | 48.6 (46.4 to 54.8) | 2.62 |
| 64K | – | 39.14 s (39.12 to 39.19) at 65,534 | 46.8 (42.6 to 50.2) | 2.50 |
| 128K | **75.08 s** at 131,092 | 76.79 s (76.71 to 76.84) at 131,069 | 47.2 (46.8 to 47.3) | 2.53 |
| 256K | – | 151.57 s (151.27 to 152.26) at 261,725 | 47.3 (44.6 to 54.8) | 2.54 |
| 2K, sampled | – | 3.02 s (3.02 to 3.05) at 2,046 | 43.6 (40.7 to 46.3) | 2.54 |
| 32K, sampled | – | 20.57 s (20.52 to 20.60) at 32,765 | 40.1 (35.1 to 41.6) | 2.30 |

Greedy rows send `temperature 0`; sampled rows `temperature 1.0, top_p 0.95, top_k 20`. Greedy decode is flat at
about 47 tok/s from 1K to 256K on essay text and varies about ±10 % between repetitions. Sampling costs about 8 % at 2K and 18 % at 32K.
At 190 W (chip telemetry) batch-1 decode is about 0.25 tok/s per W and 4.7 tok/s per $1K.

### SPEED-Bench, throughput split, low_entropy class

Batch 1 on the 256K server, greedy, thinking off, `max_tokens` 1,024. We read `nvidia/SPEED-Bench` directly
because the authors' framework is not on the box. The class's `sort` rows are placeholders whose text the framework
fetches from a third-party host (90 of 512 rows at 1K, 186 at 8K), so only code-completion prompts ran. Acceptance
here is the server's committed tokens per verify pass, not the framework's `Request_AL`.

| Bucket | N (ok) | Sub-category | MTP tokens per pass, mean (pooled) | Decode tok/s, mean | Output tokens, mean | Hit the 1,024 cap | TTFT p50 |
|---|---|---|---|---|---|---|---|
| 1K | 32 (32) | code_completion | 3.60 (3.57) | 68.4 | 414 | 1 | 1.64 s |
| 8K | 32 (32) | code_completion | 3.80 (3.87) | 70.5 | 695 | 15 | 5.67 s |

Upstream's 4x p150 line measured 3.60 and 3.72 on the same class, including the sort prompts, with a 4,096-token cap
(`docs/NUMERICS.md`), so the 8K rows here are shorter answers than upstream's.

### Concurrency on the six-lane 64K server

8K-token prompts, 1,024 output tokens, greedy, thinking off, two rounds per level. A round sends its requests
together and ends when the last returns; aggregate tok/s is the round's completion tokens over its wall clock,
prefill and admission included.

| At once | Requests ok | Aggregate tok/s | Per-request decode tok/s, p50 (min to max) | TTFT p50 / max | MTP tokens per pass | Board W | tok/s per W | tok/s per $1K |
|---|---|---|---|---|---|---|---|---|
| 1 | 2/2 | 37.5 | 45.1 (43.9 to 46.4) | 4.60 / 4.61 s | 2.74 | 190.5 | 0.20 | 3.7 |
| 2 | 4/4 | 62.5 | 40.2 (36.7 to 44.9) | 7.07 / 9.59 s | 2.78 | 197.2 | 0.32 | 6.2 |
| 4 | 8/8 | 92.2 | 32.9 (25.9 to 44.4) | 11.97 / 19.48 s | 2.74 | 195.7 | 0.47 | 9.1 |
| 6 | 12/12 | **109.8** | 26.7 (21.0 to 41.7) | 17.04 / 29.52 s | 2.79 | 202.9 | 0.54 | **10.9** |

Every request here brings a fresh 8K prompt, and admitting one (about 4.6 s of prefill) pauses the lanes already
decoding; at six, the stalls cost a median 11.5 s per request. Without them each lane decodes at 41 to 45 tok/s,
about 250 tok/s across six. Long outputs with few admissions get close to that: the AIME run held **261 tok/s across
six lanes at 205 W** (1.28 tok/s per W, 25.8 tok/s per $1K). The 226 tok/s burst and the 35.9 tok/s production median
in the headline table are other workloads.

### Board power

| Phase | Mean W | Max W |
|---|---|---|
| Idle, server up | 142 | 145 |
| 128K prefill | 220 | 352 |
| Batch-1 decode | 190 | 213 |
| Six-lane server, 1 to 6 decoding | 191 to 203 | 216 to 241 |
| Six-lane server, AIME run | 205 | 266 |

**What the run cost.** The speed sweep, the needles, SPEED-Bench, BFCL and the JSON suite took 62 minutes together
on the running 256K server, with no restart. The six-lane phase (concurrency about 5 minutes, AIME 27) took the
256K service down for 34 minutes, switch and restore included.

## Hardware and software

| Item | Value |
|---|---|
| System | Tenstorrent QuietBox 2: two p300c cards, four Blackhole dies, a 1x4 line mesh (`--profile qb2`) |
| PCIe | each die links at Gen4 x4 |
| Host memory | 249 GB; the n-gram table (104 GB) stays in the page cache beside the 64 GiB snapshot budget |
| Firmware / driver | firmware 19.17.1, tt-kmd 2.12.0 on all four dies |
| Model | Qwen3.8-Flash-Next, BF4 experts (64.6 GiB cache), BF8 dense weights; checkpoint about 360 GB |
| Context | 262,144 tokens allocated on the 256K server (prompt plus `max_tokens` must fit); 65,536 per lane on the six-lane server |

## Quantization and precision

The checkpoint is BF16 throughout (`config.json` `dtype: bfloat16`; 179,999,981,424 BF16 elements in 131 shards).
The port converts it once on the first start; nothing is calibrated, and no second quantization is applied.

| Component | On-device format | Bits per weight | Notes |
|---|---|---|---|
| Routed experts (512 per layer, top-10; gate, up and down) in all 48 layers and the MTP layer | BFP4_b | 4.5 | 69.4 GB cache; round-to-nearest-even onto a shared 8-bit exponent per 16 values (`tools/bf4_host_packer.cpp`, mirroring tt-metal's `convert_u32_to_bfp<Bfp4_b>`); every start re-packs one expert and compares it byte for byte with the cache |
| Shared experts | BFP8_b | 8.5 | HiFi2 matmuls |
| Gated delta-net projections (q, k, v, z and the a/b gates packed together; out) | BFP8_b | 8.5 | HiFi2 |
| Sparse-attention projections (q, k, v, o) and indexer projections | BFP8_b | 8.5 | HiFi2; the indexer's score op runs HiFi4 |
| LM head and final mixer | BFP8_b | 8.5 | HiFi2 |
| MTP input projections and attention | BFP8_b | 8.5 | its routed experts are BFP4_b, as above |
| MoE router | BF16 | 16 | HiFi4; logits taken as FP32 for softmax and top-k |
| Token embeddings, hyper-connection mixers, PLE device weights | BF16 | 16 | |
| Norms | BF16, some FP32 | 16 / 32 | the hyper-connection, final-mixer and PLE norm scales are FP32 |
| Gated delta-net recurrent state | FP32 | 32 | conv taps and conv state BF16; `A_log` and `dt_bias` FP32 |
| KV cache (sparse attention, packed k and v; index cache) | BF16 | 16 | |
| PLE n-gram table (51.2B parameters) | BF16 on the host | 16 | read from the checkpoint shards through the page cache, 16 rows of 320 bytes per token; never copied to the device |
| Accumulation | FP32 | | `fp32_dest_acc_en` on every matmul, no approximate math; HiFi4 for BF16 weights, HiFi2 for BFP8, LoFi for BFP4 |

`QWEN38_DENSE_WEIGHT_DTYPE=bf16` restores BF16 dense weights (per module with `QWEN38_DENSE_WEIGHT_DTYPE_<MODULE>`);
the BFP8 default measured a KL divergence of 0.007 against the CPU BF16 oracle and 3 % faster decode (2026-09-24).

## Quickstart on a fresh QuietBox 2

**Requirements**

| Item | Needed | Why |
|---|---|---|
| Hardware | QuietBox 2 (2x p300c, four Blackhole dies); Linux x86_64 | the `qb2` profile and mesh descriptor |
| Firmware and driver | tested on firmware 19.17.1 and tt-kmd 2.12.0 on all four dies | older stacks are untested on this branch |
| Host RAM | about 256 GB (this box has 249 GB) | the 104 GB n-gram table is read through the page cache on every token and must stay resident; the 256K server process holds up to 68 GiB beside it (64 GiB is the snapshot cache), and the six-lane config up to 68 GB of conversation checkpoints at `--lanes-conversations 20` |
| Disk | about 470 GB free: 360 GB checkpoint, 69 GB expert cache, about 23 GB of caches for the 32K context and 10 GB for each other context, 1.3 GB of kernel cache to start | measured sizes, `docs/SERVER.md`; old cache generations are kept and the kernel cache grows (8 GiB on this box), so leave headroom |
| Build tools | what tt-metal's `install_dependencies.sh` installs (clang-20 or gcc-12, cmake, ninja, Python 3.10, `uv`) | standard tt-metal build |

**Steps**

```bash
git clone --branch quietbox2 https://github.com/Hasek-10/tt-qwen-3.8-flash-next.git
cd tt-qwen-3.8-flash-next
git submodule update --init tt_metal/third_party/umd tt_metal/third_party/tracy tt_metal/third_party/tt-cluster-descriptors
./build_metal.sh            # 684 s on a 32-core QuietBox host (2026-09-06)
./create_venv.sh            # python_env/ with ttnn from this tree

# The checkpoint: Qwen/Qwen3.8-Flash-Next from ModelScope at the pinned release, SHA-256 verified, resumable (360 GB)
python_env/bin/python -m models.demos.blackhole.qwen38_flash_next.tools.download_checkpoint --out /data/Qwen3.8-Flash-Next

# Load the n-gram table into the page cache (13 s when already warm)
python_env/bin/python -m models.demos.blackhole.qwen38_flash_next.tools.prewarm_ple_table --checkpoint /data/Qwen3.8-Flash-Next

# First start: converts the routed experts to the BFP4 cache (1,448 s measured 2026-09-25), builds the context
# caches, compiles, and replays the CPU acceptance records before it serves
models/demos/blackhole/qwen38_flash_next/tools/run_qwen38_chat_server.sh --profile qb2 \
    --checkpoint /data/Qwen3.8-Flash-Next --cache-root /data/qwen38-cache --acceptance --require-json-96
```

Then start one of the two configurations below. To check it:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"Qwen/Qwen3.8-Flash-Next","messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":32}'
curl -s http://127.0.0.1:8000/health
```

## The two server configurations

### 256K single stream with the snapshot cache (for one agent with long, growing conversations)

```bash
QWEN38_HOISTED_MASK_BYTES_MAX=256M \
models/demos/blackhole/qwen38_flash_next/tools/run_qwen38_chat_server.sh \
    --profile qb2 --host 127.0.0.1 --port 8000 --allocated-context 262144 \
    --mtp 4 --prefill-slab 2048 --snapshot-cache-gb 64 \
    --checkpoint /data/Qwen3.8-Flash-Next --cache-root /data/qwen38-cache
```

| Setting | Why |
|---|---|
| `--allocated-context 262144` | the full 256K window, one request at a time; two 256K lanes do not fit beside the slab by default |
| `--mtp 4` | four drafted tokens per pass, exact acceptance |
| `--prefill-slab 2048` | long prompts prefill in 2,048-row slabs; the snapshot cache saves states on these boundaries |
| `--snapshot-cache-gb 64` | keeps many conversations' states in host RAM (0.99 GB per state plus 52 KB per prompt token; about four 200K conversations) |
| `--snapshot-cache-reserve-gb GB` (optional) | fills and pins the host pools at start; set `TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES` above it under IOMMU translation |
| `QWEN38_HOISTED_MASK_BYTES_MAX=256M` | hoists the QSA block masks once per slab instead of in each of the 12 QSA layers (about 14 % faster prefill at 256K) |
| request field `"snapshot_cache": false` | forces a fresh, unsplit prefill |

Not cached: image prompts, teacher-forced requests and prompts shorter than one slab.

### 64K, six lanes (for many agents at once)

```bash
models/demos/blackhole/qwen38_flash_next/tools/run_qwen38_chat_server.sh \
    --profile qb2 --host 127.0.0.1 --port 8000 --allocated-context 65536 \
    --mtp 4 --lanes 6 --prefill-slab 2048 --lanes-prefix-reuse --lanes-conversations 20 \
    --checkpoint /data/Qwen3.8-Flash-Next --cache-root /data/qwen38-cache
```

Add `--device-socket PATH` and serve HTTP with `tools/run_qwen38_chat_frontend.sh` to restart the front end in 2 s
without touching the chips. The lanes are greedy only.

### Settings that apply to both

| Setting | Effect |
|---|---|
| `--acceptance --require-json-96` | replays the CPU greedy records before READY (adds 38 s); run once after any change to code, tt-metal, firmware or caches |
| `GLIBC_TUNABLES` (set by the launcher) | larger malloc caches, about 1.3 s off a warm start; `QWEN38_MALLOC_TUNABLES=0` turns it off |
| `QWEN38_VERIFY_MODE=full`, `QWEN38_VERIFY_TRUST_HOURS` | cache verification: by default an unchanged artifact hashed in the last 24 h is trusted |
| `TT_PARALLEL_LOAD`, `TT_PARALLEL_LOAD_WORKERS` | parallel, overlapped weight loading (on by default) |
| `QWEN38_LAUNCHER_RESET_RETRY=1` | resets and retries at once after a skipped board reset fails |
| `tools/reset_if_needed.py` as `ExecStartPre` | resets the boards (43 s) only when the last run did not stop cleanly |
| `LimitMEMLOCK=infinity` | required in the systemd unit, because tt-metal pins host memory |

The full systemd unit, startup options and known issues are in
[docs/QUIETBOX2.md](models/demos/blackhole/qwen38_flash_next/docs/QUIETBOX2.md); the snapshot cache in
[docs/SERVER.md](models/demos/blackhole/qwen38_flash_next/docs/SERVER.md#the-snapshot-cache---snapshot-cache-gb-opt-in-the-single-stream);
prefill in [docs/PREFILL.md](models/demos/blackhole/qwen38_flash_next/docs/PREFILL.md).

## What this branch adds to upstream

| Area | Change | First commit |
|---|---|---|
| Multi-agent serving | `--lanes` reaches the server; shared-prefix reuse; per-conversation checkpoints | `94f71eec69`, `cd9f47955d`, `eaff88b62f` |
| Upstream prefill | 14 cherry-picked upstream commits of 2026-10-10 to 10-15 (slab forms, 8192 B fabric packets) | `9d1b7068df` |
| Startup | parallel weight loading; background verification; content-keyed caches; reset only after an unclean stop; acceptance opt-in | `5435cef58b` to `ee4ffdabaa` |
| Two-process server | device daemon on a Unix socket plus an HTTP front end | `d4cbb35c4c` |
| 256K prefill | mask-hoist cap override | `4f824efac4` |
| Snapshot cache | multi-snapshot host cache with exact resumes; reserved and pinned pools | `0736ddce65`, `364323ad86` |
| tt-metal fixes | `MAP_SHARED` tensor files (port of tenstorrent/tt-metal#57982); no read-only pin of private file mappings (port of #64033); pinned memory released before close | `2808e110e0`, `a077afa290`, `e7644d4402` |
| Tools | warm-start timing scripts (fish), warm-up profile, `bench_agents.py` | `396b76d251`, `039e1655ad`, `7fe34afb39` |
| Evals | the harness behind the quality and speed tables: context sweep, SPEED-Bench, needles, BFCL, JSON schema, power, concurrency, AIME, GPQA | `c9fda50bde` |

The older branches (`perf/lanes-upstream-oct15`, `perf/flash-next-qb2-v2` and the rest) stay for history;
[docs/QUIETBOX2.md](models/demos/blackhole/qwen38_flash_next/docs/QUIETBOX2.md#branches) lists them.

## Known limits

- One request at a time at 256K. Two 256K lanes need opt-in settings not on this branch and give up the snapshot cache.
- Cold prompts cost the full prefill: a first turn at 190K tokens still takes about 107 s.
- The lanes are greedy only; sampling fields are refused there.
- No constrained decoding: `response_format` other than text is refused, so structured output relies on the prompt.
- On the six-lane server, admitting a new prompt pauses the lanes already decoding (about 4.6 s per 8K prompt), so
  aggregate throughput with fresh prompts arriving is about 110 tok/s, against about 250 tok/s when lanes only decode.
- The quality numbers come from one greedy pass with small N, and AIME was bounded by the 64K lane window; GPQA
  Diamond was not run.
- The server has no authentication. Keep it on loopback or a private network.
- The model's own [README](models/demos/blackhole/qwen38_flash_next/README.md) was written on 4x p150 hosts; its
  numbers are not QuietBox 2 numbers.

## Credits and license

Built on [sjettTT/tt-qwen-3.8-flash-next](https://github.com/sjettTT/tt-qwen-3.8-flash-next) (GitHub fork parent:
[msollanych-tt/tt-qwen-3.8-flash-next](https://github.com/msollanych-tt/tt-qwen-3.8-flash-next)), itself a fork of
[tenstorrent/tt-metal](https://github.com/tenstorrent/tt-metal). Apache-2.0, as upstream ([LICENSE](LICENSE)).

---

*The upstream tt-metal README follows.*

[![tt-metal CI](https://github.com/tenstorrent/tt-metal/actions/workflows/sanity-tests.yaml/badge.svg)](https://github.com/tenstorrent/tt-metal/actions/workflows/sanity-tests.yaml)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/tenstorrent/tt-metal)

<div align="center">

<h1>

[Hardware](https://tenstorrent.com/hardware/blackhole) | [Install](./INSTALLING.md) |  [Discord](https://discord.gg/tvhGzHQwaj) | [Join Us](https://boards.greenhouse.io/tenstorrent/jobs/4155609007) | [Bounty $](https://github.com/tenstorrent/tt-metal/issues?q=is%3Aissue%20state%3Aopen%20label%3Abounty)

</h1>

<img src="https://raw.githubusercontent.com/tenstorrent/tt-metal/main/docs/source/common/_static/tt_nn_w_logo.png" alt="ttnn logo" height="180"/>

**TT-NN** is a Python & C++ Neural Network OP library.

<h3>

[API Reference](https://docs.tenstorrent.com/tt-metal/latest/ttnn/index.html) | [Model Demos](./models/demos/)

</h3>

</div>

## Featured Models

The Models team is focused on developing the following models, optimizing them for performance, accuracy, and compatibility. Follow each model link for more details.

>[!IMPORTANT]
> For a **full model list** see the **[Model Matrix](https://github.com/tenstorrent/tt-metal/blob/main/models/README.md)**, or visit the **[Developer Hub](https://tenstorrent.com/developers)**.

>[!NOTE]
> Performance Metrics:
> - Time to First Token (TTFT) measures the time (in milliseconds) it takes to generate the first output token after input is received.
> - T/S/U (Tokens per Second per User): Represents the throughput of first-token generation after prefill. It is calculated as 1 / inter-token latency.
> - T/S (Tokens per Second): Represents total token throughput, calculated as T/S = T/S/U x batch size.
> - TP (Tensor Parallel) and DP (Data Parallel): Indicate the parallelization factors across multiple devices.
> - Reported LLM Performance: Based on an input sequence length of 128 tokens for all models.
> - Performance Data Source: Metrics were collected using the tt-metal model demos (linked above). Results may vary when using other runtimes such as the vLLM inference server.

### [Llama 3.3 70B (TP=32)](./models/demos/llama3_70b_galaxy)
| Batch | Hardware | TTFT (MS) | T/S/U | Target<br>T/S/U | T/S | TT-Metalium Release | vLLM Tenstorrent Repo Release |
|-------|----------|-----------|-------|-----------------|-----|---------------------|-------------------------------|
| 32    | [Galaxy (Wormhole)](https://tenstorrent.com/hardware/galaxy) | 53      | 72.5  | 80              | 2268.8  | [v0.65.0-rc7](https://github.com/tenstorrent/tt-metal/tree/v0.65.0-rc7) | [59be953](https://github.com/tenstorrent/vllm/tree/59be953f2bbd21e227f9ef4b779f545f9c3bf599/tt_metal) |

### [Qwen 2.5 7B (TP=2)](https://github.com/tenstorrent/tt-metal/tree/main/models/tt_transformers)
| Batch | Hardware | TTFT (MS) | T/S/U | Target<br>T/S/U | T/S  | TT-Metalium Release | vLLM Tenstorrent Repo Release |
|-------|----------|-----------|-------|-----------------|------|---------------------|-------------------------------|
| 32 | [n300 (Wormhole)](https://tenstorrent.com/hardware/wormhole) | 109 | 22.1 | 30 | 707.2 | [v0.62.0-rc35](https://github.com/tenstorrent/tt-metal/tree/v0.62.0-rc35) | [ced0161](https://github.com/tenstorrent/vllm/tree/ced0161dc223e6d8aca5f44a6c43d13070c3fba6/tt_metal) |

### [Qwen 2.5 72B (TP=8)](https://github.com/tenstorrent/tt-metal/tree/main/models/tt_transformers)
| Batch | Hardware | TTFT (MS) | T/S/U | Target<br>T/S/U | T/S | TT-Metalium Release | vLLM Tenstorrent Repo Release |
|-------|----------|-----------|-------|-----------------|-----|---------------------|-------------------------------|
| 32 | [QuietBox (Wormhole)](https://tenstorrent.com/hardware/tt-quietbox) | 223 | 15.4 | 20 | 492.8 | [v0.62.0-rc25](https://github.com/tenstorrent/tt-metal/tree/v0.62.0-rc25) | [e7c329b](https://github.com/tenstorrent/vllm/tree/e7c329b1664f8591ae8b4269bed9690726e52a24/tt_metal) |

### [Whisper (distil-large-v3)](https://github.com/tenstorrent/tt-metal/tree/main/models/demos/audio/whisper)
| Batch | Hardware | TTFT (MS) | T/S/U | Target<br>T/S/U | T/S | TT-Metalium Release |
|-------|----------|-----------|-------|-----------------|-----|---------------------|
| 1     | [n150 (Wormhole)](https://tenstorrent.com/hardware/wormhole)        | 163       | 105.0  | 45           | 105.0   | [v0.65.0-dev20251208](https://github.com/tenstorrent/tt-metal/tree/v0.65.0-dev20251208) |
| 1     | [p150 (Blackhole)](https://tenstorrent.com/hardware/blackhole)        | 63       | 263.4  |            | 263.4   | [v0.65.0-dev20251208](https://github.com/tenstorrent/tt-metal/tree/v0.65.0-dev20251208) |

### [Mixtral 8x7B (TP=8)](https://github.com/tenstorrent/tt-metal/tree/main/models/tt_transformers)
| Batch | Hardware | TTFT (MS) | T/S/U | Target<br>T/S/U | T/S | TT-Metalium Release |
|-------|----------|-----------|-------|-----------------|-----|---------------------|
| 32 | [QuietBox (Wormhole)](https://tenstorrent.com/hardware/tt-quietbox) | 122 | 24.9 | 33 | 796.8 | [v0.62.0-dev20251015](https://github.com/tenstorrent/tt-metal/tree/v0.62.0-dev20251015) |

Blackhole software optimization is under active development.  Please join us in shaping the future of open source AI! <br> [\[Discord\]](https://discord.gg/tenstorrent) [\[Developer Hub\]](https://tenstorrent.com/developers)

For more information regarding vLLM installation and environment creation visit the [Tenstorrent vLLM TT plugin README](https://github.com/tenstorrent/vllm/blob/dev/plugins/vllm-tt-plugin/README.md).

## Model Updates

For the latest model updates and features, please see [MODEL_UPDATES.md](models/docs/MODEL_UPDATES.md)

## Model Bring-Up and Testing

For information on initial model procedures, please see [Model Bring-Up and Testing](https://github.com/tenstorrent/tt-metal/blob/main/models/docs/model_bring_up.md)

## TT-NN Tech Reports

- [Advanced Performance Optimizations for Models](./tech_reports/AdvancedPerformanceOptimizationsForModels/AdvancedPerformanceOptimizationsForModels.md) (updated March 4th, 2025)
- [ViT Implementation in TT-NN on GS](./tech_reports/ViT-TTNN/vit.md)  (updated Sept 22nd, 2024)
- [LLMs Bring up in TT-NN](./tech_reports/LLMs/llms.md)  (updated Oct 29th, 2024)
- [CNN Bring up & Optimization in TT-NN](./tech_reports/CNNs/cnn_optimizations.md) (updated Jan 22nd, 2025)

## Benchmarks

- [Matrix Multiply FLOPS on Wormhole and Blackhole](./tech_reports/GEMM_FLOPS/GEMM_FLOPS.md)  (updated June 17th, 2025)

---

<div align="center">

<img src="https://raw.githubusercontent.com/tenstorrent/tt-metal/main/docs/source/common/images/tt_refresh_metalium_w_icon.png" alt="TT-Metalium logo" height="180"/>

**TT-Metalium** is our low-level programming model, enabling kernel development for Tenstorrent hardware.

<h3>

[Programming Guide](./METALIUM_GUIDE.md) | [API Reference](https://docs.tenstorrent.com/tt-metal/latest/tt-metalium/tt_metal/apis/index.html)

</h3>
</div>

## Getting started

Get started with [simple kernels](https://docs.tenstorrent.com/tt-metal/latest/tt-metalium/tt_metal/examples/index.html).

## TT-Metalium Tech Reports

- [Matrix Engine](./tech_reports/matrix_engine/matrix_engine.md) (updated Sept 6th, 2024)
- [Data Formats](./tech_reports/data_formats/data_formats.md) (updated Sept 7th, 2024)
- [Reconfiguring Data Formats](./tech_reports/data_formats/reconfig_data_format.md) (updated Oct 17th, 2024)
- [Handling special floating-point numbers](./tech_reports/Handling_Special_Value/special_values.md) (updated Oct 5th, 2024)
- [Allocator](./tech_reports/memory/allocator.md) (Updated Dec 19th, 2024)
- [Tensor Layouts](./tech_reports/tensor_layouts/tensor_layouts.md) (updated Sept 6th, 2024)
- [Saturating DRAM Bandwidth](./tech_reports/Saturating_DRAM_bandwidth/Saturating_DRAM_bandwidth.md) (updated Sept 6th, 2024)
- [Flash Attention on Wormhole](./tech_reports/FlashAttention/FlashAttention.md) (updated Sept 6th, 2024)
- [CNNs on TT Architectures](./tech_reports/CNNs/ttcnn.md) (updated Sept 6th, 2024)
- [Ethernet and Multichip Basics](./tech_reports/EthernetMultichip/BasicEthernetGuide.md) (Updated Sept 20th, 2024)
- [Blackhole Bring-Up Programming Guide](./tech_reports/Blackhole/BlackholeBringUpProgrammingGuide.md) (Updated Dec 18th, 2024)
- [Sub-Devices](./tech_reports/SubDevices/SubDevices.md) (Updated Jan 7th, 2025)

## Scaleout Tech Reports

- [Programming Mesh of Devices (Scale-Up)](./tech_reports/Programming_Mesh_of_Devices/Programming_Mesh_of_Devices_with_TT-NN.md) (updated Jan 6th, 2026)
- [CCL Performance Tuning Tips](./tech_reports/Programming_Mesh_of_Devices/CCL_Performance_Best_Practices.md) (updated Jul 10th, 2026)
- [Programming Multiple Meshes (Scale-Out)](./tech_reports/Programming_Multiple_Meshes/Programming_Multiple_Meshes.md) (updated Jan 19th, 2026)
- [TT-Fabric Architecture](./tech_reports/TT-Fabric/TT-Fabric-Architecture.md) (updated Dec 1st, 2025)
- [TT-Distributed Architecture](./tech_reports/TT-Distributed/TT-Distributed-Architecture-1219.md) (updated Oct 20th, 2025)

## TT-Metalium Programming Examples

### Hello World

- [Hello World! Compute Kernel](https://github.com/tenstorrent/tt-metal/blob/main/tt_metal/programming_examples/hello_world_compute_kernel/hello_world_compute.md)
- [Hello World! Data Movement Kernel](https://github.com/tenstorrent/tt-metal/blob/main/tt_metal/programming_examples/hello_world_datamovement_kernel/hello_world_data_movement.md)

### Add Integers

- [Add 2 Integers in Baby RiscV](https://github.com/tenstorrent/tt-metal/blob/main/tt_metal/programming_examples/add_2_integers_in_riscv/add_2_integers_in_riscv.md)
- [Add 2 Integers in Compute Kernel](https://github.com/tenstorrent/tt-metal/blob/main/tt_metal/programming_examples/add_2_integers_in_compute/add_2_integers_in_compute.md)

### Simple Tensor Manipulation

- [Sharding](./tech_reports/prog_examples/shard_data_rm/shard_data_rm.md)
- [Padding](./tech_reports/prog_examples/pad_multi_core/pad_multi_core.md)

### DRAM Data Movement

- [Dram Loopback Data Movement](https://github.com/tenstorrent/tt-metal/blob/main/tt_metal/programming_examples/loopback/dram_loopback.md)

### Eltwise

- [Eltwise Unary OP in Vector Engine (SFPU)](https://github.com/tenstorrent/tt-metal/blob/main/tt_metal/programming_examples/eltwise_sfpu/eltwise_sfpu.md)
- [Eltwise Binary OP in Matrix Engine (FPU)](https://github.com/tenstorrent/tt-metal/blob/main/tt_metal/programming_examples/eltwise_binary/eltwise_binary.md)

### Matmul

- [Matmul OP on a Single_core](https://github.com/tenstorrent/tt-metal/blob/main/tt_metal/programming_examples/matmul/matmul_single_core/matmul_single_core.md)
- [Matmul OP on Multi_core (Basic)](https://github.com/tenstorrent/tt-metal/blob/main/tt_metal/programming_examples/matmul/matmul_multi_core/matmul_multi_core.md)
- [Matmul Multi_core Reuse (Optimized)](./tech_reports/prog_examples/matmul_multi_core_optimized/data_reuse.md)
- [Matmul Multi_core Multi-Cast (Optimized)](./tech_reports/prog_examples/matmul_multi_core_optimized/data_mcast.md)

### Tools and Instruments

#### [TT-NN Visualizer](https://github.com/tenstorrent/ttnn-visualizer)
A comprehensive tool for visualizing and analyzing model execution, offering interactive graphs, memory plots, tensor details, buffer overviews, operation flow graphs, and multi-instance support with file or SSH-based report loading.

#### [TT-Exalens](https://github.com/tenstorrent/tt-exalens)
The TT-Exalens repository describes TT-Lensium, a low-level debugging tool for Tenstorrent hardware. It allows developers to access and communicate with Wormhole and Blackhole devices.

#### [TT-SMI](https://github.com/tenstorrent/tt-smi)
The TT-SMI repository describes the Tenstorrent System Management Interface. This command line utility can interact with Tenstorrent devices on host. TT-SMI provides an easy to use interface displaying device, telemetry, and firmware information.

#### [Model Explorer](https://github.com/tenstorrent/model-explorer)
The Model Explorer is an intuitive and hierarchical visualization tool using model graphs. It organizes model operations into nested layers and provides features for model exploration and debugging.

#### [Tracy Profiler](https://github.com/tenstorrent/tracy)
The Tracy Profiler is a real-time nanosecond resolution, remote telemetry, hybrid frame, and sampling tool. Tracy supports profiling CPU, GPU, memory allocation, locks, context switches, and more.

#### [Device Print Debug](https://docs.tenstorrent.com/tt-metal/latest/tt-metalium/tools/device_print.html)
`DPRINT` can print variables, addresses, and circular buffer data from kernels to the host terminal or log file. This feature is useful for debugging issues with kernels.

#### [Watcher](https://github.com/tenstorrent/tt-metal/blob/main/docs/source/tt-metalium/tools/watcher.rst)
Watcher monitors firmware and kernels for common programming errors, and overall device status. If an error or hang occurs, Watcher displays log data of that occurrence.

#### [Inspector](https://github.com/tenstorrent/tt-metal/blob/main/docs/source/tt-metalium/tools/inspector.rst)
Inspector provides insights into host runtime. It logs necessary data for investigation and allows queries to host runtime data.

## Related Tenstorrent Projects
- [TT-Forge](https://github.com/tenstorrent/tt-forge/tree/main)
- [TT-Forge-FE](https://github.com/tenstorrent/tt-forge-fe)
- [TT-Torch](https://github.com/tenstorrent/tt-torch)
- [TT-XLA](https://github.com/tenstorrent/tt-xla)
- [TT-MLIR](https://github.com/tenstorrent/tt-mlir)
- [TT-TVM](https://github.com/tenstorrent/tt-tvm)

## Latest Releases

| Release | Release Date | FW Version | KMD Version | SMI Version |
|:---------:|:--------------:|:------------:|:--------:|:--------:|
| 0.68.0 | ETA Apr 30, 2026 | 19.2.0 | 2.5.0 | 3.0.38 |
| [0.67.4](https://github.com/tenstorrent/tt-metal/releases/tag/v0.67.4) | Mar 30, 2026 | 19.2.0 | 2.5.0 | 3.0.38 |
| [0.67.0](https://github.com/tenstorrent/tt-metal/releases/tag/v0.67.0) | Mar 25, 2026 | 19.2.0 | 2.5.0 | 3.0.38 |
| [0.66.0](https://github.com/tenstorrent/tt-metal/releases/tag/v0.66.0) | Feb 18, 2026 | 19.2.0 | 2.5.0 | 3.0.38 |
| [0.65.1](https://github.com/tenstorrent/tt-metal/releases/tag/v0.65.1) | Jan 12, 2026 | 19.2.0 | 2.5.0 | 3.0.38 |
| [0.65.0](https://github.com/tenstorrent/tt-metal/releases/tag/v0.65.0) | Dec 15, 2025 | 19.2.0 | 2.5.0 | 3.0.38 |
| [0.64.5](https://github.com/tenstorrent/tt-metal/releases/tag/v0.64.5) | Dec  1, 2025 | 18.12.0 | 2.4.1 | 3.0.32 |
| [0.64.4](https://github.com/tenstorrent/tt-metal/releases/tag/v0.64.4) | Nov 24, 2025 | 18.12.0 | 2.4.1 | 3.0.32 |
| [0.64.3](https://github.com/tenstorrent/tt-metal/releases/tag/v0.64.3) | Nov 14, 2025 | 18.12.0 | 2.4.1 | 3.0.32 |
| [0.64.0](https://github.com/tenstorrent/tt-metal/releases/tag/v0.64.0) | Oct 29, 2025 | 18.12.0 | 2.4.1 | 3.0.32 |
| [0.63.0](https://github.com/tenstorrent/tt-metal/releases/tag/v0.63.0) | Sep 22, 2025 | 18.8.0 | 2.3.0 | 3.0.28 |
| [0.62.2](https://github.com/tenstorrent/tt-metal/releases/tag/v0.62.2) | Aug 20, 2025 | 18.6.0 | 2.0.0 | 3.0.20 |
| 0.61.0 | Skipped | - | - | - |
| [0.60.1](https://github.com/tenstorrent/tt-metal/releases/tag/v0.60.1) | Jul 22, 2025 | 18.6.0 | 2.0.0 | 3.0.20 |
| [0.59.0](https://github.com/tenstorrent/tt-metal/releases/tag/v0.59.0) | Jun 18, 2025 | - | - | - |
| [0.58.0](https://github.com/tenstorrent/tt-metal/releases/tag/v0.58.0) | May 13, 2025 | - | - | - |
| [0.57.0](https://github.com/tenstorrent/tt-metal/releases/tag/v0.57.0) | Apr 15, 2025 | - | - | - |
| [0.56.0](https://github.com/tenstorrent/tt-metal/releases/tag/v0.56.0) | Mar 7, 2025  | - | - | - |

Visit the [releases](https://github.com/tenstorrent/tt-metal/tree/main/releases) folder for details on releases, release notes, and estimated release dates.

## Tenstorrent Bounty Program Terms and Conditions
This repo is a part of Tenstorrent’s bounty program. If you are interested in helping to improve tt-metal, please make sure to read the [Tenstorrent Bounty Program Terms and Conditions](https://docs.tenstorrent.com/bounty_terms.html) before heading to the issues tab. Look for the issues that are tagged with both “bounty” and difficulty level!

## License
TT-Metalium and TTNN are licensed under the Apache 2.0 License, as detailed in [LICENSE](LICENSE) and [LICENSE_understanding.txt](LICENSE_understanding.txt).

Some distributable forms of this project—such as manylinux-compliant wheels—may need to bundle additional libraries beyond the standard Linux system libraries. For example:

- libnuma
- libhwloc
- openmpi (when built with multihost support)
- libevent (when built with multihost support)

These libraries are bound by their own license terms.
