# Balanced experts and causal score windows

December 23, 2026, QuietBox 2, four Blackhole dies. Start with [the agent cache profile](AGENT_CACHE.md). Add `QWEN38_PREFIX_TRACES=1` to capture narrower QSA score traces alongside the full main slab. The allocation remains 262,144 positions, with 262,080 usable. Clearing the variable retains the balanced expert kernel with full-width QSA.

## Direct cold prefill

| Input | Mixed slabs + cache | Balanced experts only | Balanced + 64K window | Balanced + 16K/64K/128K windows |
|---|---:|---:|---:|---:|
| 8,221 repeated | 1,603 | 1,870 | 2,908 | 3,402 |
| 8,221 varied | 1,521 | 1,849 | 2,832 | 3,335 |
| 65,024 repeated | 1,572 | — | — | 2,975 |
| 261,568 repeated | 1,586 | — | — | 2,224 |

Values are prompt tokens divided by client seconds to first visible content. Every request reported zero cached tokens. Short tests average two rates per cell on the same machine, alternating filler and a deterministic word mixture with a short arithmetic question. All answers were correct. Long tests use one streamed numbered-list request per length with room for 512 generated tokens. The baseline long samples are from the earlier mixed-slab run. No exchange or agent runtime is included.

| Total context | First text before | First text after | Saved | Stream before / after |
|---|---:|---:|---:|---:|
| 65,536 | 41.37 s | 21.86 s | 19.52 s | 149.1 / 149.6 tok/s |
| 262,080 | 164.94 s | 117.59 s | 47.35 s | 138.8 / 144.0 tok/s |

## How it works

A hot expert used to serialize every tile on one core. The reader now builds a stable per-expert list in L1, then distributes whole 32-row groups cyclically across workers. The two 512-word tables require 4 KiB extra per core. Routing order inside each expert, gate arithmetic and destination pages stay unchanged.

The 256K service previously reduced and ranked scores for the entire allocation on every main slab. During warmup and capture only, the prefix variants crop local score columns and the matching causal mask before ranking. The index cache remains full size. The existing reduction order is unchanged. Replay chooses the smallest width covering the absolute end of the slab, including any restored history and preceding tail slabs. Full width is always available. Small chunks and tail slabs still use their original traces.

The alternating 11.8K two-agent script reached first content in 3.95 s cold, 222 ms on follow-up and 476 ms on return (medians of two, two and four). Four additional simultaneous pairs gave 418 ms and 1.04 s, including queue time. The changed-prefix recall and two-image probes passed. These are smoke tests. Compare retrieval, exact outputs and latency on representative prompts before enabling for a production workload.
