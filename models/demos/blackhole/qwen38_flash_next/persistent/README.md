# Persistent decode for Qwen3.8 Flash-Next on the QuietBox 2

This directory holds a decode path for Qwen3.8 Flash-Next on four Blackhole chips (a QuietBox 2, one 1x4 line) in which every
layer of the model is one launch of a single program that stays loaded on the chips. It exists because the served decode path
spends most of a token in program changes and small data movements rather than in reading weights, and the weights are the only
part of a token that has to take time. The work here is a measured prototype: it decodes real tokens from the real checkpoint
and is checked bit for bit against a reference run, but it is not wired into the server.

## What it achieves

The numbers below are one decode step (one token, one row) with production's 262,144-token context allocation. "Eager body" is
this repository's existing decode body run the same way in the same harness, so the two columns are like for like.

| Context | Persistent step | Eager body | Faster by |
|---|---:|---:|---:|
| 51 tokens | **6.628 ms** | 28.53 ms | 4.3x |
| 8,232 tokens | **7.349 ms** | 29.33 ms | 4.0x |

A step reads about 1.64 GB of weights on each chip. At the chips' 512 GB/s that takes 3.20 ms, which is the floor for a step of
this model on this hardware; the step above is at 48 % of that floor. `ROOFLINE.md` derives the floor and a practical optimum
for this design (4.51 ms).

## How it works

A decode step is 48 launches of one program, `layer_route`, one launch a layer. The program places four kinds of kernel on each
chip and keeps them there, so a launch changes only runtime arguments:

- **Streamers** (40 cores) read weights from DRAM into a ring in L1 and multiply: the fixed projections, the low-rank gated
  residuals, the router and the ten routed experts of the layer.
- **Helpers** (40 otherwise idle cores) take a share of the two projections' output tiles, because those phases are bound by
  tiles a core, not by DRAM.
- **Head cores** (24) run a GDN layer's recurrence: the convolution, the norms, the gates, the state update and the gated norm.
- **Two hubs** sequence the phases, do the small per-token math (norms, the top-10 expert selection, the gates) and exchange
  partial results with the other three chips over the fabric. One hub serves the routed MoE and gated residuals of every layer;
  the other serves a QSA layer's attention.

A GDN layer's launch runs the head cores, then the route. A QSA layer's launch runs the attention, then the route. The end of
each launch computes the next layer's input projection, so the next launch starts with its inputs in place. The embedding
lookup, the first two layers' input reads, the final mixer and the LM head are separate programs around the 48 launches.

Every kernel is written as a block in the format of tt-metal's DeepSeek B1 model and lives in `b1/`, apart from the schedule
that decides which layer runs what. `b1/README.md` describes that split, and `BUILDER-NOTES.md` records each block's interface
and the lessons a reusable fused-kernel builder would need.

## How it is checked

Each change is accepted only if it leaves the output unchanged, and three checks establish that:

1. **A 51-token teacher-forced run is compared bit for bit with a reference run.** The final hidden states, the logits and the
   token ids of all 51 positions must be identical. `cmp_npz.py` does the comparison.
2. **The same comparison runs at a context of 8,192 tokens**, where the QSA attention's block selection and cache reads do real
   work, on 1,926 recorded arrays.
3. **The repository's acceptance replay runs on the persistent path**, as far as the harness can run it (decode only, without
   the chunked prefill): twelve shipped CPU greedy records are replayed and the first token at which each stream parts from its
   record is compared with the pinned index. The JSON record is reproduced exactly and nine of the twelve pins are met, where
   the existing decode body meets eight in the same harness. Every later build must write a byte-identical record.

Blocks are also probed alone on the chips against the kernels they replace, and `test_persistent.py`, `test_stage3.py`,
`test_lm_head.py`, `test_mtp5.py`, `test_roofline.py`, `test_ple_proj.py` and `serving/` run without a device (473 tests).

## Running it

The harness is `full.py`. It needs the four chips to itself, so stop any server that holds them first. Set the environment the
way `windows/common.fish` and the lines below do, then run the step with the options of the validated build. The command decodes
51 teacher-forced tokens, checks every QSA launch against a float64 reference, and times the traced step.

```fish
set -gx TT_MESH_GRAPH_DESC_PATH $TT_METAL_HOME/models/demos/blackhole/qwen38_flash_next/tools/qb2_p300_1x4_line_mesh_graph_descriptor.textproto
set -x QWEN38_CHECKPOINT /path/to/Qwen3.8-Flash-Next
set -x QWEN38_CACHE_ROOT /path/to/a/cache/directory
set -x QWEN38_HARDWARE_MODE diagnostic_non_promoting
set -x QWEN38_FUSED final_mixer
python -m models.demos.blackhole.qwen38_flash_next.persistent.full --out OUT_DIR --path hybrid \
    --tail --proj --outproj --fixed bf8 --qsa --fuse --fuse-gdn --fuse-gdn-hold reads --fuse-gdn-split 2 --fuse-gdn-row-sfpu 2 \
    --fuse-gdn-packed --fuse-gdn-packed-taps --fuse-gdn-gates-first --hub-blocks --fuse-gdn-row-ops --fuse-gdn-out-hub \
    --expert-fidelity HiFi3 --fuse-gdn-fast-reads --fuse-gdn-rec-merged --one-program --skip-rout --fuse-gdn-norms-paired \
    --ple-full-row --ple-proj --lm-head logits --helpers 40 --split-links --ple-gate-rows --fuse-gdn-norms-half \
    --fuse-gdn-early gate_rows,gates_early,state_late,norm_own \
    --qsa-check --allocated-context 262144 --time 120 --time-layers 4,3,44,47
```

The run prints the step time as `== hybrid: N ms a step` and writes `hybrid.npz` for the comparison. Add `--corpus-item
long-moby-dick-32704 --context 8192 --qsa-compare 40` for the long-context check, or replace the timing options with `--gates`
for the accuracy gates. A first run compiles every kernel and takes several minutes before the first token.

## What is not done

- **Serving.** The server still runs the existing path. `SERVING.md` and `serving/` hold the adapter design and its
  device-free tests. The traced step is bound to one position; serving needs a position-generic step.
- **Multi-row decode (MTP).** The path decodes one row a step. `b1/MTP5.md` holds the design for verifying several draft rows
  a step and a projection from the served line's measured acceptance: four or five rows would give 1.4x to 1.7x more tokens a
  second on tool calls, JSON and code, and three rows about 1.1x on prose. The two GDN blocks it needs are bit-equal on the
  chips; the route, the QSA attention, the LM head and the embedding programs do not take rows yet.
- **One program across the layers.** The 48 launches are still 48 dispatches. `b1/STAGE3.md` holds the design for one launch
  a token.

## Where to read more

| File | What it holds |
|---|---|
| `NOTES.md` | The working log: every measurement, every change tried, and what did not work. Section 0 is the dated status line and section 28 the architectural summary. |
| `BUILDER-NOTES.md` | Block interface cards, program-wide budgets, and the lessons for a reusable fused-kernel builder. |
| `ROOFLINE.md` | The DRAM floor and the practical optimum, with their derivation. |
| `b1/README.md` | The block format and the fused ops built from blocks. |
| `b1/LM_HEAD.md`, `b1/MTP5.md`, `b1/STAGE3.md` | The LM head block, the multi-row design, and the one-launch-a-token design. |
| `SERVING.md` | How the persistent path would sit under the server. |
| `spike-report.md` | The first report of this work: one MoE layer with its gated residuals. |
