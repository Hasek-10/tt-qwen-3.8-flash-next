# Persistent decode preview on the QuietBox 2: benchmark report, 2026-12-19

This report measures the persistent decode path of `persistent/README.md` on a QuietBox 2 (2x p300c, four Blackhole dies;
firmware bundle 19.17.1, tt-kmd 2.12.0). It follows the section order of the served line's eval run of 2026-12-15
(`tools/evals/`), so the two can be read side by side. The persistent path is not served, so every number here comes from the
harness `persistent/full.py`, and the sections that need a server say so and give the served line's value.

## Run record

- **Build**: the `perf/persistent-decode` line with the options listed under "Running it" in `persistent/README.md`, and
  production's 262,144-token context allocation.
- **51 tokens**: the repository's captured prompt, teacher-forced. The step is captured as a trace at position 51 and replayed;
  a step time is the mean of 120 replays, taken three times.
- **Longer contexts** (2,048 and 8,192 tokens): the corpus item `long-moby-dick-32704`, teacher-forced through the decode step up
  to the context, then 40 further tokens compared and the step timed after them.
- **Checks**: the 51-token comparison, the 8,192-token comparison and the acceptance replay, as `persistent/README.md` describes.
- The served model (`qwen38-server-256k`) was stopped throughout, and nothing else used the chips.

## Choices and deviations

- **One row a step, no drafts.** The path decodes one token a step. The served line's decode speeds are with multi-token
  prediction (`--mtp 4`), which verifies five rows a pass and keeps 2.4 to 2.8 tokens of them on this kind of text.
- **A step time is the device's time for one token's decode**, replayed from a trace at one position. It has no sampling on
  the host, no tokenizer and no HTTP in it, so `1 / step` is an upper bound for a served stream, not a served speed.
- **No time to first token.** The harness builds a context by decoding it token by token without a trace (about 0.36 s a
  token on the host), because it does not hold the weights the chunked prefill uses. A served path would prefill as today.
- **The existing decode body** is this repository's decode step run in the same harness with the same allocation, so the
  comparison is like for like. It is not the served stream's speed either.

## 1. Decode step against context length

| context (tokens) | persistent step | 1 / step | existing decode body, same harness | faster by | served line 2026-12-15, `--mtp 4`, greedy |
|---|---:|---:|---:|---:|---|
| 51 | 6.628 ms | 150.9 /s | 28.53 ms | 4.30x | 49.3 tok/s at 1k (2.55 tokens a pass) |
| 2,088 | 7.342 ms | 136.2 /s | not measured | | 47.2 tok/s at 2k (2.53 tokens a pass) |
| 8,232 | 7.349 ms | 136.1 /s | 29.33 ms | 3.99x | 44.5 tok/s at 8k (2.40 tokens a pass) |

The step grows with context only in the 12 QSA layers, and it has stopped growing by 2,088 tokens: the attention reads up to
512 kept blocks of the cache and selects them from every completed block, and at these lengths the work it does no longer
changes. A QSA layer's launch is 194 µs at 51 tokens and 257 µs at 2,088 and at 8,232; a GDN layer's is 151 µs at all three
(each timed alone, with the host's round trip in it).

## 2. Correctness

| check | result |
|---|---|
| 51 teacher-forced tokens against the reference run: final hidden states, logits, token ids | bit-equal on every array; top-1 equal on 51 of 51 |
| context of 8,192 tokens, then 40 tokens: 1,926 recorded arrays against the accepted run | 1,926 bit-equal, 0 different |
| every QSA launch against a float64 reference on the device's own inputs | 480 of 480 consistent |
| the repository's acceptance replay, decode only (twelve CPU greedy records) | the JSON record exact; 9 of 12 pinned indices met (the existing decode body: 8 of 12 in the same harness); every build's record byte-identical to the accepted one |
| the release's tree (the served line's head with this work on top), 51 tokens | bit-equal on every array; top-1 equal on 51 of 51; 6.627 ms a step |
| device-free tests | 492 pass |

The reference run is an earlier whole-model run of this path, accepted by the replay above. The path is not bit-equal to the
existing decode body: the two differ in the low bits where this path computes a layer's input read inside the previous launch.
Task-level scores (section 6) have not been run on it.

## 3. Board power

| phase | samples | die 01:00.0 mean / max W | die 02:00.0 mean / max W | die 03:00.0 mean / max W | die 04:00.0 mean / max W | total mean W | total max W |
|---|---|---|---|---|---|---|---|
| idle (no process on the chips, 60 s) | 62 | 16.0 / 17.0 | 12.6 / 13.0 | 14.2 / 15.0 | 13.6 / 15.0 | 56.4 | 60.0 |
| the persistent step replayed for 100 s (6.627 ms a step, 51 tokens) | 98 | 48.4 / 54.0 | 43.7 / 49.0 | 45.8 / 50.0 | 46.1 / 51.0 | 184.1 | 191.0 |

At 184.1 W and 6.627 ms a step the four dies use **1.22 J a decode step**. The served line's batch-1 decode drew 190.4 W at
47.2 tokens a second, 4.0 J a token, with multi-token prediction.

Source: `/sys/class/hwmon/hwmon*/power1_input` of the `blackhole` driver (one node per die, 1 W resolution), sampled at 1 Hz by
`tools/evals/power.py`. It is the chips' own telemetry, not wall power: the host, the fans and the supply's losses are not in
it. The idle row here is with no process holding the chips; the served line's idle (142.1 W) is with the server up.

## 4. Where a step's time goes

At 51 tokens a step is 48 launches (5.7 ms) and four programs around them (0.95 ms):

| part | time | bound by |
|---|---:|---|
| 36 GDN layers, a launch each | about 108 µs each | the head cores' recurrence (23.5 µs), then the route: six exchanges between the chips, the hub's math, the routed experts at DRAM's full rate (18 µs), two projections |
| 12 QSA layers, a launch each | about 150 µs each | the attention (74 µs; 135 µs at 8,232 tokens), then the same route |
| the LM head | 0.37 ms | DRAM: 169 MB a chip at 89 % of its rate |
| the parallel-lookup-embedding layer | 0.23 ms | five small programs |
| the first two layers' input reads | 0.27 ms | the existing programs, kept so that the output stays bit-equal |
| the final mixer | 0.07 ms | |

Reading a token's weights once takes 3.20 ms at 51 tokens and 3.26 ms at 8,232 (`ROOFLINE.md`). The step is at 48 % and 44 %
of that floor. What is left above it is a chain of short dependent phases, each of which crosses the four chips before the next
can start.

## 5. Multi-row decode: a projection from measured acceptance

The path does not verify draft rows yet. `b1/MTP5.md` projects what it would gain from the served line's measured acceptance
(314 requests, 18,296 passes of the 2026-12-15 run) and a model of the multi-row step:

| workload | tokens a round at 2 / 3 / 4 / 5 rows (measured) | gain over one row at 2 / 3 / 4 / 5 rows (estimated) |
|---|---|---|
| tool calls (BFCL), greedy | 1.92 / 2.81 / 3.65 / 4.45 | 1.20x / 1.44x / 1.60x / 1.70x |
| JSON schema, greedy | 1.84 / 2.68 / 3.49 / 4.25 | 1.15x / 1.38x / 1.53x / 1.63x |
| SPEED-Bench code completion, greedy | 1.86 / 2.60 / 3.23 / 3.76 | 1.16x / 1.34x / 1.42x / 1.44x |
| decode at context (essay text), greedy | 1.70 / 2.16 / 2.44 / 2.62 | 1.06x / 1.11x / 1.07x / 1.00x |
| decode at context, sampled | 1.62 / 2.01 / 2.22 / 2.36 | 1.01x / 1.03x / 0.97x / 0.91x |

The tokens a round are exact for the recorded traffic. The gains rest on a round of 10.6 / 12.9 / 15.1 / 17.3 ms at 2 / 3 / 4 / 5
rows, of which only the GDN heads' part is measured on the chips (75 to 91 µs a pass for the multi-row head as it is). The
multi-row head and its rollback block are bit-equal on the chips to the kernels they replace; the rest of a multi-row step is
not built.

## 6. What needs a server

These sections of the served line's report cannot be measured on this path until it is wired into the server. The values are
the served line's, for reference.

| section | served line, 2026-12-15 |
|---|---|
| time to first token | 1.56 s at 1k, 4.75 s at 8k, 75.1 s at 128k (slab-aligned prompts) |
| SPEED-Bench throughput, code completion | 68.4 tok/s at 1k and 70.5 at 8k, 3.6 to 3.9 tokens a pass |
| long-context needle | 5 of 5 at 128k and at 256k |
| tool calling, BFCL non-live AST | 170 of 200 (85.0 %): simple 87 of 100, multiple 46 of 50, parallel 37 of 50 |
| strict JSON schema, prompt-only | 16 of 16 replies parse and validate |
| six requests at once | 109.8 tok/s aggregate on fresh 8k prompts; 226 tok/s in the first release's agent benchmark |
| AIME 2025 | 29 of 30, greedy, thinking on |

## 7. Raw records

On the box, under the work directory's `runs/`: the 51-token run, the 8,192-token run, the accuracy-gate run, the power log
and the context runs each keep their `bench.log` and saved arrays. `NOTES.md` section 27 names each run's directory beside its
result.
