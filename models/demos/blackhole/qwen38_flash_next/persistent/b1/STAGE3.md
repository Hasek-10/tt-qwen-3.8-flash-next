# Stage 3, off-chip pieces: the hub blocks, the layer table, the id registry, the cross-layer weight plan

Lane 4 wrote this on 2026-12-19 on branch `offchip/hubs` (base `c7c15552c3`). Stage 3 keeps one program loaded across the 48
layers, so the two hub kernels, which today are built with variant defines a layer, must become blocks that pick each layer's
variant at run time. This document gives the design, says what is measured and what is estimated, and lists what lane 0 should
deploy and test on the chips, in order. No chip was used: every result here comes from mock builds on the 11 x 10 mock cluster or
from CPU tests. Nothing in this branch changes an existing file; the one change to a shared file is a proposal patch (section 7).

**Answers first.**

- **The route hub's variants fit in one core together.** The block built with every variant measures 65,636 bytes over its five
  RISCs (64.1 KiB), against the 69 KiB (70,656 bytes) kernel-config buffer. That leaves 5,020 bytes for the runtime arguments and
  the buffer and semaphore configuration. No two-core split is needed. This was measured with mock builds, not estimated
  (section 3). The earlier estimate was about 62 KB, and BUILDER-NOTES section 2 expected that it would not fit.
- **The runtime-argument area cannot hold 48 layers.** A kernel takes at most 341 runtime-argument words a core
  (`max_runtime_args`, `tt_metal/api/tt-metalium/kernel_types.hpp:49`). The route hub needs 17 words a layer, so 47 layers would
  need 799 words on each data-movement RISC. Stage 3 therefore needs the layer table (section 4); about 15 route-hub steps is the
  most one launch can carry in runtime arguments.
- **The blocks are generated, not hand-written.** `b1/tools/gen_hubs.py` turns today's hub kernels into `route_hub.hpp` and
  `qsa_hub.hpp`, and a test checks that the committed blocks are its output. No define had to change the arithmetic to become a
  branch. Whether the blocks are bit-equal to today's kernels on chips is **not verified**: the probe is written and not run
  (section 9).

## 1. Files

| File | What it is |
|---|---|
| `b1/tools/gen_hubs.py` | The generator: `gen_hubs.py <persistent/kernels> <out dir>` writes `route_hub.hpp` and `qsa_hub.hpp` |
| `b1/unified_kernels/route_hub.hpp`, `qsa_hub.hpp` | The generated blocks (1,036 and 829 lines) |
| `b1/fused_ops/stage3_hubs/` | The blocks' kernels (`kernels/route_hub_kernel.cpp`, `qsa_hub_kernel.cpp`) and `op.py`, which turns a launch's parts into the blocks' arguments and rebuilds `gdn_route`'s and `attention_route`'s programs with the hubs replaced |
| `b1/registry.py` | Semaphore and buffer ids for a whole program, with the budget checks and lints of BUILDER-NOTES sections 2 and 8 |
| `layer_table.py` | The layer table's packer, unpacker and layout |
| `cross_layer_plan.py` | Each streamer's fixed weights as one strip across the 48 layers |
| `b1/probes/mock_hubs.py`, `mock_hubs.fish` | Mock builds of every hub variant, today's and the blocks', with code sizes a RISC |
| `b1/probes/hub_probe.py`, `hub_probe.fish` | The chip probe (written, not run) |
| `b1/proposals/args_l1_page.patch` | `block_common.hpp`: `Args` reads from an L1 page; `LayerPages` fetches a layer's page |
| `test_stage3.py` | 23 CPU tests (section 10) |

All paths are under `models/demos/blackhole/qwen38_flash_next/persistent/`.

## 2. The hubs' variants, and which layers use which

The best build is `--path hybrid --tail --proj --outproj --fixed bf8 --qsa --fuse --fuse-gdn --fuse-gdn-hold reads` (NOTES,
10.215 ms a step). `full.py` sets the tail reads on layers 1 to 46 (layer 0's launch has none, because layer 1's PLE changes the
order), the projection on the tail layers whose next layer is a GDN layer, and the output projection on every GDN layer. Every
fourth layer (3, 7, ..., 47) is a QSA layer.

### 2.1 The route hub (`kernels/fl_hub_dm.cpp`, `fl_hub_compute.cpp`)

Each define, what it adds, and what it became in the block:

| Define | What it adds to a launch | In the block |
|---|---|---|
| `ONESHOT` | One launch a layer (the hub runs the whole layer, then exits) | Fixed on (the block is always this form) |
| `PAIRS` | The gated-residual pairs a step (always 1 here) | Kept as a define; the block asserts it is 1 |
| `RUN_STEPS` with `LAYERS` | Several steps (layers) in one launch, with running GO values | Fixed on: the block is always the multi-step form, and the step count is a runtime argument |
| `GDN_OUT` | The GDN layer's own output projection before the pair (phase -1): the hub gathers it, exchanges it across chips and reads the gated tensor | Flag `F_OUT` |
| `TAIL_READ` | The next layer's attention read after the pair (phases 5 and 6): the injection page from the next layer's block tensor, and the block tensor written | Flag `F_TAIL` |
| `GDN_PROJ` | The next GDN layer's fused projection (phase 7) | Flag `F_PROJ` |
| `INPUT_SEM`, `INPUT_COUNT` | The hub waits for its input's producers (the GDN head cores, or the QSA hub's handoff) | Flag `F_INPUT`; the semaphore id is a compile-time argument and the count is a step argument |
| `READS_SEM`, `PREFETCH_SEM` | The `reads` hold: the hub waits for the head cores' DRAM reads, then raises the streamers' prefetch semaphore | Flag `F_READS`; both ids are compile-time arguments, the count a step argument |
| `PROJ_SEM` | With `RUN_STEPS`: the hub counts the projections it has written, for the next step's heads | A compile-time argument; the count is a running total |
| (none) | New for stage 3: after a tail's block-tensor writes, raise the QSA hub's input semaphore | Flag `F_SIGNAL` |

The layers of the best build (flags as `route_hub::F_*`):

| Layers | Kind | Route-hub flags | Launches |
|---|---|---|---|
| 0 | GDN, no tail | `F_OUT`, `F_INPUT` (12 heads), `F_READS` | 1 |
| 1, 4, 5, 8, 9, ..., 44, 45 | GDN, next layer GDN | `F_OUT`, `F_TAIL`, `F_PROJ`, `F_INPUT`, `F_READS` | 23 |
| 2, 6, 10, ..., 46 | GDN, next layer QSA | `F_OUT`, `F_TAIL`, `F_INPUT`, `F_READS` (stage 3 adds `F_SIGNAL`) | 12 |
| 3, 7, ..., 43 | QSA, next layer GDN | `F_TAIL`, `F_PROJ`, `F_INPUT` (1, the QSA hub) | 11 |
| 47 | QSA, last | `F_INPUT` (1) | 1 |

With `--fuse-gdn-pairs` (not the best build), layers 4 and 5, 8 and 9, and so on run as one launch of two steps (`RUN_STEPS`,
`PROJ_SEM`).

### 2.2 The QSA hub (`kernels/qc_hub_dm.cpp`, `qc_hub_compute.cpp`)

| Define | What it adds | In the block |
|---|---|---|
| `FRONT`, `STEP` | The decode step's configuration (the front's norms and rotations, and the step's selection) | Required, kept as defines; the block refuses a build without them |
| `MAX_PAYLOAD` | The exchange's largest payload | Kept as a define |
| `QC_SEM0` | The first of its two DONE semaphores (7 in `attention_route`) | Compile-time argument |
| `HANDOFF_SEM`, `HANDOFF_X`, `HANDOFF_Y` | The fused launch: raise the route hub's handoff semaphore once the attention output is written | Flag `Q_HANDOFF`; the id and core are compile-time arguments |
| (none) | New for stage 3: wait for the route hub's signal before the step reads its input | Flag `Q_WAIT` |

All 12 QSA layers use `FRONT`, `STEP` and the handoff.

## 3. The blocks, and their measured code size

### 3.1 How the variants became runtime branches

`gen_hubs.py` reads the hub kernels and parses every preprocessor conditional as a whole. Each symbol is in one of three classes:
fixed (the generator takes the branch: `ONESHOT`, `PAIRS`, `RUN_STEPS`; `FRONT`, `STEP`), variant (the conditional becomes
`if (RH_ON(F_TAIL)) { ... }` or `QH_ON(...)`), or kept (`COMPILE_FOR_*`, `TRISC_*`, `CHECK_STEPS`). The generator fails on an
unknown symbol, a condition that mixes a kept and a variant symbol, unbalanced directives, an include it was not told about, and an
anchored substitution that does not match exactly as often as expected. The tests check each refusal.

`RH_ON(f)` is `((has & f) != 0) && (((on & f) != 0) || ((step_flags & f) != 0))`: `has` (compile time) says which variants the
binary contains, `on` (compile time) which are always on, and the step's flags word picks the rest. A build with `has = on` is the
same code path as today's single-variant kernel; `has = F_ALL`, `on = 0` is the stage-3 binary.

Besides the branches, the generator makes a few changes that a step loop needs; they do not change any arithmetic:

- DONE waits use running totals (`need[p] += count`) instead of `count * (s + 1)`, since a step's core counts differ by layer.
- The projection count is `++proj_written`; the prefetch value stays `s + 1`; the output keep slot is `s % KEEP_SLOTS` (16).
- The tail's injection page (`CB_INJ`, index 10) has one acknowledger, the compute: it pops the page at the next step's start, and
  at the end BRISC posts a token the compute waits for before its last pop. Today BRISC pops it in one-step launches, which the
  registry flags as two acknowledgers (lesson 1); it is safe only while a launch runs one step.
- The QSA hub runs several steps: per-step arguments, a `Q_WAIT` per step (`++waited`), running totals for its counters, an
  exchange index that is global over steps (its kind `x % NX`, NX = 8), and the exchange counters reset only after the last step.
  It resets GO to 0 **before** the handoff signal, whose write barrier then covers it, so no core can meet a stale GO at the next
  QSA layer.
- `get_arg_val<uint32_t>(E)` becomes `args[E]` (`pd_blocks::Args`), so the arguments can later come from the layer table.

I checked by reading the code, not on chips, that the multi-step form with one step is today's code path for every variant, except
the `CB_INJ` acknowledger and the final drain.

### 3.2 Measured code sizes (mock builds, bytes)

Measured with `b1/probes/mock_hubs.fish` (run `mock-hubs-1`: every build compiled, no errors; the only warning, "variable 'r' set
but not used", is also in today's kernel). The size is text plus data of each RISC's ELF, from a fresh JIT cache. NCRISC, BRISC,
TRISC0, TRISC1, TRISC2, then the total:

| Route hub variant | Today's kernels | Block (has = on = the variant) |
|---|---|---|
| L0: out (0x19) | 4,128 / 17,368 / 14,340 / 12,092 / 9,584 = 57,512 | 4,416 / 18,924 / 14,348 / 12,092 / 9,584 = 59,364 |
| L1: tail, proj, out (0x1f) | 4,180 / 20,684 / 14,580 / 12,120 / 9,616 = 61,180 | 4,472 / 22,920 / 14,860 / 12,096 / 9,588 = 63,936 |
| L2: tail, out (0x1b) | 4,148 / 19,876 / 14,580 / 12,120 / 9,616 = 60,340 | 4,488 / 21,664 / 14,860 / 12,096 / 9,588 = 62,696 |
| L3: tail, proj; QSA (0x0e) | 4,180 / 19,748 / 14,076 / 11,724 / 9,616 = 59,344 | 4,476 / 21,788 / 14,424 / 11,700 / 9,588 = 61,976 |
| L47: input only (0x08) | 4,140 / 16,424 / 13,900 / 11,696 / 9,584 = 55,744 | 4,336 / 17,664 / 13,916 / 11,696 / 9,584 = 57,196 |
| Pair, two steps | 4,184 / 21,732 / 14,724 / 12,120 / 9,616 = 62,376 | 4,472 / 22,924 (compute as L1's) = 63,940 |
| **Every variant (has 0x1f, on 0)** | | 4,460 / 23,704 / 15,192 / 12,412 / 9,640 = **65,408** |
| **Every variant and the QSA signal (has 0x3f, on 0)** | | 4,460 / 23,932 / 15,192 / 12,412 / 9,640 = **65,636** |

| QSA hub | Sizes |
|---|---|
| Today's | 3,112 / 12,328 / 13,404 / 10,892 / 6,292 = 46,028 |
| Block, handoff (has 0x1) | 3,048 / 12,512 / 13,588 / 10,956 / 6,360 = 46,464 |
| Block, handoff and wait (has 0x3) | 3,048 / 12,608 (compute as 0x1's) = 46,560 |

The block costs 1.4 to 2.8 KB more than today's kernel for the same variant, mostly on BRISC (the step loop and the running
totals). The all-variants build is 2.2 KB over the largest single variant.

**Fit.** 65,636 bytes of code leaves 5,020 bytes of the 70,656-byte buffer. With the layer table, the route hub's runtime arguments
are its header only (13 words plus 6 a multicast rectangle, plus the fabric connection's), so the arguments and the configuration of
18 buffers and up to 16 semaphores should take well under 2 KB. That last figure is an **estimate**: the mock builds do not report
the kernel-config buffer's other contents. If a later change outgrows the core, the natural split is by RISC role: the exchange and
GO multicasts (BRISC, 23.9 KB) stay, and the tail read's injection and block-tensor writes move to a neighbor core that the hub
signals; I did not build that split, because it is not needed.

**L1 (from the op's descriptors).** Route hub core: buffers 116,736 B, plus the hub region (565,376 B) and the activation region
(22,528 B), which every core pays: 704,640 B of 1,536 KB. QSA hub core: buffers 161,792 B plus the same two regions: 749,696 B.
The layer table adds two slots and 64 bytes of flags a core (section 4).

## 4. The layer table

**Why.** A stage-3 launch runs 48 layers, and each layer has its own arguments: tensor addresses, unit counts, flags. They do not
fit in the 341-word runtime-argument area, so they live in a DRAM table that the cores read a layer at a time.

**Layout** (`layer_table.py`). One table a chip, since the values differ by rank. One page a layer: page l holds layer l's
arguments for every (core, RISC) that has any, each in a section at the same word offset in every page. A section is a count word
and the arguments, padded to 16 words (64 bytes), because a DRAM read lands at its source's low six address bits and a 64-byte
aligned piece is one burst. A section is as large as the most that (core, RISC) needs in any layer. `pack` and `unpack` are numpy
only and round-trip exactly (tested). For the route hub alone the page is 80 words: 32 for each data-movement RISC (17 words and
the count, padded) and 16 for the compute (its flags word). The size of a whole page with the streamers' and heads' sections is an
**estimate**, about 20 to 30 KB a layer (40 streamers times three RISCs times up to 48 words, plus the heads), so about 1.4 MB of
DRAM a chip for 48 layers; each core reads only its own sections, at most a few hundred bytes a layer.

**Who reads it, and when.** Each core's NCRISC fetches its sections of page l + 1 into the other of two L1 slots while layer l
runs, after its first wait of layer l. Once the read barrier has passed it invalidates its data cache and raises a flag word to
l + 2. The core's other data-movement RISC waits for the flag, invalidates its cache, and marks layer l + 1 started; the fetcher
overwrites a slot only after every reader has started the layer after the slot's last one. A block then reads its arguments through
`pd_blocks::Args{0, slot}`. This is the proposal patch `b1/proposals/args_l1_page.patch` (`Args` gains a `page` member, and
`LayerPages<SLOT_BYTES, READERS>` gives `slot`, `fetch` and `wait`). `Args{base}` keeps today's meaning, so no existing block changes.

A compute RISC does not poll L1 in this design: its reader pushes the compute's section as a one-page circular buffer, and the
compute reads it after `cb_wait_front`. That part is **not written**.

**What stays in the runtime arguments.** The constants of a core across layers: rank, the hub region's and activation region's
addresses, the exchange semaphores, the multicast rectangles and the fabric connections.

**Per-token values are a separate problem.** Some arguments change every token, not every layer: the QSA step's position and the
addresses derived from it, whether the step completes a key block, the tail rows, and the streamers' row plans and row places
(`qstep.pieces`). They cannot live in a table written once. Two options: a per-token page that the host writes before each step (a
few words a chip), or a position counter on the device from which the blocks derive the rest. I did not decide this; it is an open
question for lane 0.

## 5. Counters across layers

Today every launch starts with its semaphores at 0, so counters only need to be monotonic within a launch. In one program they
run on across layers (and across tokens, if the program also persists across tokens). The rule stays the one in `pd_common.h`:
every signal is a monotonic counter, waits are `>=` with a wrap-safe signed compare, and nothing is reset inside the loop. The blocks
keep it as follows:

- **Route hub DONE counters (0 to 6, or the registry's ids)**: a running total of the cores expected a phase, added step by step.
- **GO values**: step s's phase p is `G(s) + p`, with a fixed stride of 11 (the pair's 7 phases, the output projection's 1, the
  tail's 3) so that every layer has the same numbering. The streamers must use the same stride; today's `RouteStreamer` computes its
  stride from its own compile-time variants. That needs a streamer change, not written here (section 11).
- **Handoff, reads, input**: running totals of the expected signals (`F_INPUT`, `F_READS` add their step's count).
- **Projection count**: `++proj_written` a projection step; the heads wait for their layer's value.
- **Prefetch**: the value `s + 1`.
- **Exchange slots**: the route hub's keep slot is `s % 16`; the QSA hub's exchange index runs over all its steps, its kind
  `x % 8`, and its counters reset only after the last step.
- **QSA GO**: reset to 0 before the handoff signal, so the next QSA layer cannot see a stale value.
- **Layer table flags**: `l + 1` for layer l's copy, `l + 1` for "reader started layer l".

## 6. The semaphore and buffer registry, and id 15

`b1/registry.py` describes a program as plain data (kernels with their code sizes, buffers, semaphores and their reach, L1 tensors,
fabric senders) and checks it on the CPU, without ttnn. Ids are per core: an id is occupied on a core when a semaphore with that id
is declared there, or when some semaphore's reach (a multicast or a remote increment) covers it. `sem()` hands out the lowest id
free on the semaphore's cores and reach, or checks a fixed id.

**How it resolves id 15.** Today `gdn_route` declares the route's DONE semaphores 0 to 6 on the whole grid, and with the head split
the gather takes 15 on the head cores; the LM head's DONE also claims 15. In one program that is a conflict only where the two
cores sets or reaches overlap. The gather lives on the head cores and the LM head's DONE on the LM hub's core, and neither reaches the
other, so they may share an id; the registry checks that. In the stage-3 assignment the registry produces, the DONE semaphores are
declared on the hubs only (the streamers raise them remotely, which needs no slot on the streamer), so no core needs more than 11
ids, and the prefetch and projection semaphores, which the route hub multicasts over the grid, get ids that are free everywhere.

Checks: `budget.code`, `budget.sems`, `budget.l1`, `budget.fabric`, `budget.cores`, and the lints `lint.producer` (one producer
and one acknowledger a buffer), `lint.drain`, `lint.define` (conflicting values, the reserved `RUN`, unprefixed defines in a
multi-block kernel), `lint.signal` (a signal without an acknowledged write barrier), `lint.size` (one index with two sizes), and
`lint.reach`.

**Results.** Today's `gdn_route` and `attention_route`, described with their own ids (`op.ids()`, which a test checks against the
registry's copy), are clean except one finding: `lint.producer` on the route hub's `CB_INJ`, where today's one-step kernel lets
BRISC and the compute both pop. The two-step (`RUN_STEPS`) description and the stage-3 description are clean. The code sizes in the
registry are the measured ones for the hubs; the streamer and head sizes are copied from NOTES and BUILDER-NOTES.

## 7. The cross-layer weight plan

`cross_layer_plan.py` chains each streamer's units across the 48 launches of the best build, in the order the compute takes them
(`oneshot.launch_plan` for each launch's kind). A streamer's strip is its units of layer 0, then of layer 1, and so on; a bank holds
its five streamers' strips one after another. Every unit is a whole number of the reader's 10-tile chunks, so the wrapping ring runs
straight from one layer into the next.

Computed on the CPU (exact, not estimates):

- 729,440 tiles in all, each streamed exactly once (the test checks every (owner layer, matrix, expert, column, k tile)).
- Each layer's MLP pair, router and shared expert; each GDN layer's output projection; the attention pair and the GDN projection
  of layers 2 to 47 (read by the launch before). Layers 0 and 1 take their attention pair and projection outside the routes, as today.
- Strips of 16,960 to 20,640 tiles a streamer. Banks 0 and 1 hold 102,200 and 101,280 tiles, the other six 87,640 to 87,680: within
  a launch, the units beyond one a core always start at the same cores. Rotating that start by layer would even out the banks'
  totals but not a layer's slowest streamer, so it is not worth doing for speed.
- The largest bank holds 106 MiB of BF8 tiles (1,088 bytes each).

## 8. What is Flash-Next-specific and what is reusable

| Decision | Flash-Next-specific | Reusable |
|---|---|---|
| Hub variants as runtime branches | The flags (`F_OUT` ... `F_SIGNAL`, `Q_HANDOFF`, `Q_WAIT`), the 17- and 13-word steps | The generator's method: parse conditionals whole, classify every symbol, refuse what it cannot place, and use `has`/`on` masks so a single-variant build is today's code |
| Code size by mock build | The numbers | `mock_hubs.py`'s method: a fresh JIT cache, builds attributed by the directories they add |
| Layer table | Which arguments go in it | The packer, the 64-byte sections, the two-slot fetch with a release word, `Args{base, page}` |
| Registry | The roles, the hub buffer table | Per-core ids with reach, and the lints |
| Counters | The phase count and the stride of 11 | Running totals over steps; reset nothing inside the loop; reset a GO before the signal that releases the next user |
| Cross-layer plan | The launch kinds and phases | Chaining per-launch plans into one strip a streamer, and the exactly-once coverage test |
| Probe | The full.py command | Replacing an op's `program` in-process and comparing saved arrays bit for bit |

## 9. What lane 0 should deploy and test, in order

1. **Review and merge** `offchip/hubs`. It adds files only. Run `py -m pytest -q test_stage3.py test_persistent.py` (78 passed here).
2. **Chip probe, best build.** `fish b1/probes/hub_probe.fish best` (with `HUB_PROBE_R=$PD/wt/hubs` to run this checkout before the
   merge). It runs the best build's decode for 12 tokens three times (today's hub kernels; the blocks built per variant; the blocks
   built with every variant) and compares the token ids, logits, hidden and final states, and every layer's residual of every token,
   bit for bit. Pass: `HUBPROBE PASS` for both comparisons. A failure names the first token and layer that differ. This is the test
   that the runtime branches, the running totals and the new `CB_INJ` acknowledger change nothing.
3. **Chip probe, pairs.** `fish b1/probes/hub_probe.fish pairs --path hybrid --tail --proj --outproj --fixed bf8 --qsa --fuse
   --fuse-gdn --fuse-gdn-hold --fuse-gdn-pairs --observe --allocated-context 262144 --tokens 12`, which runs `RUN_STEPS` with two steps.
4. **Timing.** The best build with the all-variants blocks against today's (`--time 120`): the branches should cost at most a few
   microseconds a layer. This is not measured.
5. **The layer table.** Apply `args_l1_page.patch`, add the fetch to the hub blocks, and test a launch of two layers whose arguments
   come from the table against two launches.
6. **Stage 3 proper**: the streamers per step (section 11), then launches of 2, 4, 12 and 48 layers, each bit-equal to today's.

## 10. Tests (`test_stage3.py`, 23 tests, all passing on the CPU through `bin/offchip`)

- The committed blocks equal the generator's output; the generator refuses an unknown symbol, an unbalanced conditional, a missing
  anchor, an unknown include, and a mixed condition; no variant conditional is left in the blocks; the op's constants match the
  headers.
- `route_steps` converts today's layout for each of the six variants; `route_hub`'s masks, defines and arguments.
- The registry: its ids match the ops'; today's programs (with the one `CB_INJ` finding); the stage-3 assignment; each lint.
- The layer table: a random round trip, and the 48 route-hub steps of the best build in one table.
- The cross-layer plan: every tile once, whole matrix blocks, the layers each matrix belongs to, strip order and bank offsets.
- The probe's comparison on synthetic arrays (one ulp in one layer is found and named).

The ops' `program` functions in `stage3_hubs/op.py` copy `gdn_route`'s and `attention_route`'s at `c7c15552c3` with only the hub
kernels replaced. If those ops change, the copies must follow; the probe would show the drift as a failure.

## 11. Open questions and what is left

- **On-chip bit-equality is unverified** (the probe is written, not run). In particular, the QSA hub's multi-step form is reasoned
  safe (each op reconfigures its formats at its start) but untested with more than one step.
- **Streamers.** Stage 3 needs `RouteStreamer` to take `pre` and the tail per step at run time with the fixed GO stride of 11, and
  the heads to wait on the running projection count. These are changes to shared blocks; I did not write them as patches.
- **Compute sections of the layer table** (a one-page buffer from the reader) are designed but not written.
- **Per-token arguments** (section 4): a host-written token page or a device position counter.
- **Two-core split**: not needed at 65.6 KB; the split sketched in section 3.2 is not built.
- **Kernel-config overhead** beyond code (arguments, buffer and semaphore configuration) is estimated, not measured.
