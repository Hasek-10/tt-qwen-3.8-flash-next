# Qwen3.8-Flash-Next on one Tenstorrent QuietBox 2

A 256K-context, OpenAI-compatible server for Qwen3.8-Flash-Next on one Tenstorrent QuietBox 2 (four Blackhole dies),
plus a six-lane 64K configuration for multi-agent serving. This branch, `quietbox2`, carries all of the QuietBox 2
work in one line: batched lanes with prompt and conversation reuse, a 23.5 s warm start, a host-RAM snapshot cache
that resumes a 190K-token conversation in about 5 s, a faster 256K prefill, and fixes for tt-metal under IOMMU
translation. Every number below was measured on one QuietBox 2 unless the row says otherwise, with its date.

## Headline numbers

Measured on 2026-12-15 on the 256K server as it runs in service (`--mtp 4 --prefill-slab 2048 --snapshot-cache-gb 64`,
`QWEN38_HOISTED_MASK_BYTES_MAX=256M`), 36 requests, all of them successful, and within 1 % of the 2026-12-07 run
except where noted. Older rows give their own dates.

| Metric | Value | Setting | Measured |
|---|---|---|---|
| Prefill, 256K server | **0.578 ms per prompt token** (about 1,730 tok/s) from 32K to 250K tokens | 256K single stream | 2026-12-15 |
| Time to first token, cold | 1.77 s at 2K, 2.75 s at 4K, 19.1 s at 33K, 75.8 s at 131K, 144.7 s at 250K, **155.7 s at 261,945 tokens** (the context limit) | same | 2026-12-15 |
| Time to first token, next turn of the same conversation | **0.75 s** for +30 tokens and 2.2 to 2.5 s for +2,048, at 32K and 128K (a fresh first turn takes 19 s and 78 s) | same | 2026-12-15 |
| Time to first token, resumed from the snapshot cache | **5.2 to 6.5 s at 186K to 199K tokens** against 107 s cold; 3.0 to 4.7 s at 56K to 66K; 2.0 to 3.5 s at 26K to 31K | `--snapshot-cache-gb 64` | 2026-12-15 |
| Snapshot restore alone | 0.15 to 0.93 s from host RAM (26K to 199K tokens); about 5 ms from the device copy; saving a snapshot 0.1 to 0.7 s | same | 2026-12-15 |
| Decode, 256K server | **48.3 tok/s at 2K and 49.9 tok/s at 128K** context, temperature 0, 256 tokens | `--mtp 4` | 2026-12-15 |
| MTP acceptance | **2.94 tokens per pass** over 333 passes (essays and tool calls); 2.59 to 2.66 on essay text; each draft accepted 71 to 75 % of the time; 3.05 tokens per pass since the server started | `--mtp 4` | 2026-12-15 |
| Decode in agent runs | about 66 tok/s (Hermes agent traffic) | `--mtp 4` | 2026-12 |
| Decode, single stream, code prompt | 111.6 tok/s (4.49 tokens per pass, 40.2 ms per pass) | 64K, `--mtp 4` | 2026-10-13 |
| Decode with host drafting, edit task | 276.2 tok/s (14.14 tokens per pass) | `--mtp 15`, `draft_source: hybrid` (branch `perf/flash-next-qb2-v2`) | 2026-10-13 |
| Six lanes, real agent traffic | 35.9 tok/s median per request with all six decoding (68,071 requests) | 64K, `--lanes 6 --mtp 4` | 2026-10-20 to 10-29 |
| Six lanes, burst | 226 tok/s aggregate, 43 to 75 per request | 64K, `--lanes 6 --mtp 4` | 2026-10-13 |
| Warm start to READY | **23.5 s** (was 158.3 s); 38.7 s from a cold page cache; 61.4 s with the startup acceptance | 64K lanes unit | 2026-11-29 |
| Front-end restart | 2 s | two-process server (`--device-socket`) | 2026-11-29 |
| Exactness | every resumed reply matched a fresh prefill in its tokens and top-5 logprobs, 20 of 20 turns | snapshot cache | 2026-12-01 |
| Prefill speedup from the mask hoist | about 14 % | `QWEN38_HOISTED_MASK_BYTES_MAX=256M`, against the 64 MiB default cap | 2026-12-01 |

**MTP acceptance in detail.** Every response reports it in its `qwen38.mtp` field (a histogram of accepted drafts
and a per-pass list), and `/health` keeps the running total, so no extra logging is needed. On 2026-12-15 the
per-draft conditional acceptance (the chance a draft is accepted, given the drafts before it were) was
0.73 / 0.60 / 0.63 / 0.56 at 2K and 0.71 / 0.71 / 0.58 / 0.54 at 128K on essay text, at temperature 0 with thinking
off. Sampled requests (temperature 0.6 with logprobs) decode one token at a time. For comparison, the upstream 4x p150
line measured 3.25 tokens per pass on SPEED-Bench (32K, greedy, 672 prompts, 2026-09-30;
`models/demos/blackhole/qwen38_flash_next/docs/NUMERICS.md`).

**Cache size.** A 262K-token prompt plus 128K-token conversations overflows the 64 GiB snapshot cache, and the
least-recently-used states are evicted. Size `--snapshot-cache-gb` for the conversations you want kept.

## Hardware and software

| Item | Value |
|---|---|
| System | Tenstorrent QuietBox 2: two p300c cards, four Blackhole dies, a 1x4 line mesh (`--profile qb2`) |
| PCIe | each die links at Gen4 x4 |
| Host memory | 249 GB; the n-gram table (104 GB) stays in the page cache beside the 64 GiB snapshot budget |
| Firmware / driver | firmware 19.17.1, tt-kmd 2.12.0 on all four dies |
| Model | Qwen3.8-Flash-Next, BF4 experts (64.6 GiB cache), BF8 dense weights; checkpoint about 360 GB |
| Context | 262,144 tokens allocated on the 256K server (prompt plus `max_tokens` must fit); 65,536 per lane on the six-lane server |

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

The older branches (`perf/lanes-upstream-oct15`, `perf/flash-next-qb2-v2` and the rest) stay for history;
[docs/QUIETBOX2.md](models/demos/blackhole/qwen38_flash_next/docs/QUIETBOX2.md#branches) lists them.

## Known limits

- One request at a time at 256K. Two 256K lanes need opt-in settings not on this branch and give up the snapshot cache.
- Cold prompts cost the full prefill: a first turn at 190K tokens still takes about 107 s.
- The lanes are greedy only; sampling fields are refused there.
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
