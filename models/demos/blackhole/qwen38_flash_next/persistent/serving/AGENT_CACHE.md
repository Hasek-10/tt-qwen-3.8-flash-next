# Fast multi-turn serving on QuietBox 2

A single persistent decode lane handles text and images at 262,080 usable tokens. The server can now keep multiple text histories warm. The four devices still process one generation at a time. A long generation can block a second client.

## Configuration

Use these environment variables with the existing qb2 low latency profile and add `--persistent-decode --prefill-mode chunked --prefill-slab 2048` to the chat server launcher. Keep the existing context, vision and weight cache options.

```bash
export QWEN38_AGENT_CACHE_GIB=16
export QWEN38_PREFILL_DEVICE_RESET=1
export QWEN38_PERSISTENT_SLAB=1
export QWEN38_PERSISTENT_TAIL_SLABS=1024,512
export QWEN38_TRACE_HANDOFF=1
```

All changes are opt-in. To revert, remove the five settings and the slab argument, then restart. Keep one-call slab MoE enabled. The older exact slab snapshot cache, MTP and batched lanes remain disabled for this profile.

## What gets reused

* Continue a matching device history first. On a text miss, spill the previous aligned prompt snapshot to the existing host pager if it contains at least 512 tokens. Save after restoring its recurrent state, while its positional cache is still resident. The history key includes the next forced token. Recheck the incoming key after the spill, since it can cause eviction.
* Restore the longest matching host record, set the device position and GDN phases, restore the PLE context and force the suffix. The old row is overwritten by the first suffix token. Four-token alignment avoids depending on uncheckpointed QSA keys. Image snapshots are excluded. Modified prefixes and evicted histories may prefill from scratch.
* Use a byte-bounded LRU. Superseded histories are released. Each record owns its own pages because different chunk schedules can round differently. Two very long histories may not fit. The budget covers live records, and the pager also uses pooled and device packing buffers. Inspect `/health` under `agent_cache` for counts, positions and byte totals.
* This is a shared, token-keyed cache for a trusted server. There is no tenant ID in the key. Only enable it within a shared trust boundary. A request with `snapshot_cache: false` skips lookup and capture and resets the active sequence. It does not purge stored records.
* Reuse the older server's slab schedule and reduction over the persistent quarter-expert banks. Each chip owns part of every expert. Giving the slab reducer the old per-chip expert mask would silently discard partials. The final reduce-scatter adds all four shares. Smaller slab traces cover remainders before falling back to 128 and 32 rows.
* Rebuild QSA scratch with a zero fill and sparse writes on the device. Two handoff traces cover aligned positions with a complete or partial 32-row staging tile. The four-row block is closed in both cases. The zero selector is allocated before capture. Dynamic position, rotary shift and the accepted-row scalar stay outside the traces. Other shapes use the original eager path.

## Streaming measurements

Four Blackhole chips, resident vision, direct loopback chat completions, greedy sampling, thinking disabled, December 23, 2026. TTFT runs from HTTP submission to first nonempty content. It includes client and queue time. These are synthetic transcripts shaped like agent turns. They exclude the exchange, Hermes process startup and tool execution.

Run from the model directory on a fresh staging process per configuration. Use the control and cache scripts on the same chunk-only configuration with device reset and agent caching enabled. Run the cached plan first so the control starts by resetting the active state.

```bash
B=persistent/serving/bench_agent_cache.py
python3 "$B" 8012 11730 AAABABAB cache
python3 "$B" 8012 11730 AAABABAB control
python3 "$B" 8012 11980 AAABABAB cache --pairs 6
python3 "$B" 8012 11980 AAABABAB control --pairs 6
python3 "$B" 8012 42940 AAABAABA cache --size-b 380
```

| Configuration | Cold A/B median | Next A turn median | Return after switch median |
|---|---:|---:|---:|
| Chunks, reset on switch | 16.905 s | 233 ms | 17.207 s |
| Chunks, host cache | 17.002 s | 232 ms | 493 ms |
| 1,024-row slabs | 8.190 s | 234 ms | 494 ms |
| 2,048-row slabs | 8.682 s | 232 ms | 494 ms |
| 2,048 + 1,024 + 512, traced handoff, direct restore | 7.499 s | 227 ms | 481 ms |

Each row covers two cold starts around 11,790 tokens, two same-agent turns and four returns. The four final returns reused 11,936, 11,788, 12,012 and 11,860 tokens. All eight visible reply digests matched across configurations. This sample does not establish bitwise equivalence for other prompts. Slabs and forced tails can differ from fresh chunk arithmetic. The isolated cache comparison saves 16.71 seconds per median switch. The final row changes three things together, so its gains cannot be attributed to tracing alone. Device reset is common to the table and has no independent measured gain here.

With six additional pairs of simultaneous submissions, the faster request reached first text at median 0.473 s and the slower at 1.055 s, including queue time. Disabling cache reuse for the paired requests on the same mixed-slab build gave 8.095 s and 16.300 s respectively. All 20 replies including setup matched by digest and token count. Both agents reused context in all six cached pairs. The control overlapped off-device tests, so host load may differ. Replies were short, about 26 tokens. The 43,001-token scenario started cold in 27.16 s. After 440- and 513-token helper prompts the long agent resumed in 560 and 619 ms. Its three uninterrupted follow-ups took 225–231 ms.

A separate recall probe alternated two 4.3K histories with different labels for six returns. Each returned its own label. Changing the system label yielded zero cached tokens and the new label. The image smoke test answered `green, red` for the two images. After the maximum context request and recall probe, three host records occupied 16.47 GB, including a 261,564-token record. Seven evictions had occurred across the run. A mix of very long sessions can thrash the 16 GiB budget.

## Cold long context

The same synthetic numbered-list workload reserved 512 output tokens and streamed all 512. The previous figures are from an earlier run of the deployed chunk-only server. Each figure is one sample with zero cached tokens. The new run used the final configuration above. These tests measure latency and throughput, not retrieval quality.

| Total context | Prompt | Previous first text | New first text | Previous stream | New stream |
|---:|---:|---:|---:|---:|---:|
| 65,536 | 65,024 | 94.33 s | 41.37 s | 151.1 tok/s | 149.1 tok/s |
| 262,080 | 261,568 | 379.69 s | 164.94 s | 144.1 tok/s | 138.8 tok/s |

The full-context cold start is still nearly three minutes. At 256K, effective input throughput grew from 689 to 1,586 tokens/s. Stream throughput was 3.7% lower in this run. The 512-token request finished in 168.62 s, down from 383.24 s. The different runs do not isolate the cause of the stream-rate change.
