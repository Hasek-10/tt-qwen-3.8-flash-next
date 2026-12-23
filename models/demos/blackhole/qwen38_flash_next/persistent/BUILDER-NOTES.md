# Fused-kernel builder: running notes

These notes collect what a reusable single-pass fused-kernel builder (or compiler) needs to know, as the persistent decode's
blocks get built. The working log of the spike is `NOTES.md` beside this file; this file is the part of it that should outlive
Flash-Next. Each time a B1-format block is finished or changed, its interface card below is updated, the schedule decisions it
needed are sorted into Flash-Next-specific and reusable, and any lesson goes into the lessons list with its evidence.

Started 2026-12-19 01:00Z and backfilled from everything built up to then (`b1/` at the commit that adds this file). Local only:
committed on `perf/persistent-decode`, never pushed.

**How the numbers here were taken.** Every size is in KiB (1,024 bytes). Code sizes are the text plus data of each RISC's ELF in
the JIT cache (`$PD/jit-cache/tt-metal-cache*/kernels/<kernel>/<hash>/<risc>/*.elf`, `riscv-tt-elf-size`), as a range over the
variants built so far; a total's ends add the per-RISC ends, so it brackets the real variants. The limit they count against is the
69 KB kernel-config buffer a core, all five RISCs together; the buffer also holds the runtime arguments and the buffer and semaphore
configuration, so the binaries cannot use all of it. L1 footprints are the circular buffers' sizes from the modules' own constants
(`tmp/footprint.py`, no device opened), against 1,536 KB of L1 a core.

## 1. The layers, and which of them are reusable

| Layer | Where | Depends on | Reusable as is? |
|---|---|---|---|
| Shared block pieces | `b1/unified_kernels/block_common.hpp`, `handoff.hpp` | tt-metal, B1's `kernel_op_api.hpp` | Yes |
| Blocks | `b1/unified_kernels/*.hpp` | the shared pieces | The format is; each block's math is model-specific |
| Block generator | `b1/tools/gen_gdn_head.py` | an existing kernel's source | The method is (an existing kernel turned into a block by script, bit for bit) |
| Builder helpers | `b1/builder.py` (`Ids`, `rectangle`, `core_set`, `compute_config`, `unified_kernel`) | tt-metal, B1's `unified_kernel_descriptor.py` | Yes |
| Fused ops | `b1/fused_ops/<op>/op.py` and `kernels/` | the blocks' parts, `builder.py` | The pattern is; each op is a fixed composition |
| Schedule | `persistent/attention_route.py`, `persistent/gdn_route.py` | the op, Flash-Next's modules | No: this is Flash-Next |

The direction of dependencies is the rule that makes extraction possible: a block knows nothing of the op, an op knows nothing of
the schedule, and the schedule knows the model.

## 2. Program-wide budgets (Blackhole, this mesh)

| Resource | Budget | Used by the largest program so far | Note |
|---|---|---|---|
| Kernel code a core | 69 KB (kernel-config buffer, all RISCs) | GDN head core 55.2 to 57.8 KB; route hub 54.3 to 60.5 KB; **the route hub block with every variant 65.6 KB** (lane 4, mock) | The variants as runtime branches fit one core with 5.0 KB left, before the layer table's code and the config words (under 2 KB, estimated) |
| Program semaphores a core | 16 ids | 15 (route 0 to 6, attention 7 and 8, handoff 9, GDN 10 and 11, reads 12, prefetch 13, proj 14); **16 with the head split** (gather 15) | **None left with the split, and the LM head's DONE also claims 15.** Fine in separate launches (ids are per program); one stage-3 program needs an allocation scheme (ids reused across phases), not more ids |
| L1 a core | 1,536 KB | the hub's L1 region 552 KB plus the activation region 22 KB, **on every core** | L1 tensors are allocated in lockstep: one core's tensor costs every core |
| L1 left for buffers on a streamer | 816 KB beside today's L1 tensors | attention_route 789 KB (with the ring shared; 1,049 KB without) | Sharing one ring between consecutive blocks is what made it fit |
| Fabric senders | one open sender a link and direction a program | route hub on link 0, QSA hub on link 1 | Two hubs that exchange need two links |
| Runtime arguments a kernel | 341 words (`kernel_types.hpp:49`) | route hub 17 words a layer | 47 layers would need 799: a loaded program must read its arguments from a layer table |
| Cores a chip | 110 (11 x 10) | 40 streamers, 2 hubs, 12 GDN heads: 54 | 56 idle |

## 3. Block interface cards

Each card gives the block's RISC parts, inputs, outputs, buffers, semaphores, arguments, footprint, code size, variants, and the
checks it has passed.

### 3.1 `Args` and the ring helper (`block_common.hpp`)

- **`pd_blocks::Args{base}`**: a block reads its runtime argument i as argument base + i of the RISC. A fused kernel lays the
  blocks' runtime arguments one after another, and a block that runs several steps reads step s at s times its stride
  (`gdn_route`'s heads). Stage 3's layer table needs only this struct to change (read from an L1 page instead of the argument area).
- **The wrapping ring**: CHUNKS equal chunks on one circular buffer, which a block starts wherever the buffer's write pointer is, so
  consecutive blocks can share the buffer and the next block's weights stream in as the last block's are consumed. Rule: the buffer
  holds exactly CHUNKS chunks, and every block that shares it pushes whole chunks.

### 3.2 `Handoff` (`handoff.hpp`)

- **What**: one core tells another, inside one launch, that a result it wrote is in place. Data-movement RISCs only.
- **Signal** (sender, after the result's writes): waits until every write this RISC issued is acknowledged (DRAM included), then
  raises the receiver's program semaphore by one. **Wait** (receiver): spins until its own semaphore reaches the value.
- **Interface**: compile-time `CTArgs<sem_id>`; runtime `{noc_x, noc_y}` of the receiver (Signal) or the value (Wait). A launch
  starts the semaphore at zero, so the n-th result is "counter >= n"; a launch of several steps counts on (`INPUT_COUNT (s + 1)`).
- **Code size**: inlined, a few hundred bytes.
- **Used by**: the QSA hub to the route hub (attention_route), each GDN head's BRISC to the route hub (handoff, 12 a step), each head's
  NCRISC to the route hub (`reads`).

### 3.3 `RouteStreamer` (`route_streamer.hpp`)

- **What**: a streamer core's part of the route launch: the attention pair's GR write, the MLP pair's GR read, the router, the ten
  selected quarter-experts and the shared expert, the MLP pair's GR write, and optional phases before (a GDN layer's output
  projection, `pre`) and after (the next layer's GR read, and with `tail = 3` its fused GDN projection). Ported from
  `kernels/fl_{reader,writer,compute}.cpp` with their defines turned into compile-time arguments.
- **RISCs**: NCRISC polls two DRAM streams from its bank (F, the fixed weights, as the compute frees chunks; W, the selected experts,
  once GO says the ids are in). BRISC writes each 128-byte output tile to its place in the hub's L1, and a phase's last tile raises
  its DONE counter. TRISC runs the matvecs and waits for GO itself.
- **Inputs**: the F strip (BF8 or BF16, one per streamer in its bank), the expert banks (BFP4), the activation region (multicast by
  the hub into an L1 tensor at the same address on every core), the GO word in that region.
- **Outputs**: 128-byte tiles in the hub's L1 region, each at a page offset the writer's arguments give (plus the step's parity
  stride), its 32 values becoming row 0 of that page; with `tensor_out`, pages of a DRAM tensor (the next layer's projection).
- **Buffers**: F (the wrapping ring, 300 BF8 tiles, 318.8 KB, or the strip's length without a ring), W (`N_SEL x SHARE` = 10 x 30
  BFP4 tiles, 168.8 KB), ACT (4 x 64 B) and OUT (8 x 128 B fp32). About 488 KB a core.
- **Semaphores**: the hub's DONE counters 0 to 6 (raised remotely, not on this core); with `f_hold_sem`, one local semaphore set by
  the hub (prefetch, 13).
- **Compile-time arguments**: reader (f_cb, w_cb, go_from_ids, fch, f_depth, w_depth, f_depth_w, ph, ids_phase, f_ring, f_hold,
  f_hold_sem), writer (out_cb, done_sem0, tensor_out, tensor_cta, tensor_ack), compute (f_cb, w_cb, act_cb, out_cb, go_off, hp,
  pairs, tail, pre, f_ring, stride). New arguments always take a default that keeps the old behavior, so existing kernels compile
  unchanged.
- **Runtime arguments**: the old kernels', in their order. Reader: steps, bank, layers, strip length, the ids' address, then F and W
  addresses per layer. Compute: steps, activation base, its activation offset, unit counts per phase, unit words. Writer: steps, the
  hub's NoC coordinates and base, the output count, (offset, flags) pairs, the projection's address.
- **Protocol**: phase p of step s starts at GO >= stride s + p (stride is the step's own 2 pairs + 5, plus `pre` and `tail` when a
  launch runs several steps); DONE counters are monotonic over the steps.
- **Holds**: `f_hold` (F waits for GO >= ph k + f_hold in step k), `f_hold_sem` (F waits until a semaphore reaches k + 1). The best
  measured is the semaphore form, released when every competing reader is done with DRAM (section 5).
- **Code size**: alone (gdn_route's streamer kernel) NCRISC 1.8 to 1.9 KB, BRISC 0.8 to 1.2 KB, TRISC 4.6 to 5.9 + 6.1 to 7.0 +
  2.5 to 3.2 KB, so 15.9 to 19.2 KB.
- **Checks passed**: bit-equal to the original kernels in every whole-model run since 2026-12-18 (`full-qsa51c` reference).
- **Variant: the experts at HiFi3** (`68324bd7cf` on `offchip/hifi3`, 2026-12-19; compiled on the mock, not yet on the chips).
  - *Added compile-time argument*: compute `w_fidelity` (after `stride`; 0 keeps `MATH_FIDELITY`, 3 is HiFi3), named
    `route_w_fidelity` in both streamer kernels (attention_route's passes `stride` 0 explicitly to reach it).
  - *Code*: `mm_init<W>` and `mm<W>` stand in for `matmul_block_init` and `matmul_block` on the expert buffer. The fidelity is a
    template argument of the LLK math calls (`llk_math_matmul_init<F, THROTTLE>`, `llk_math_matmul<F, THROTTLE>`), and the unpacker
    calls do not depend on it, so a kernel can mix fidelities as long as every switch between operands re-runs an init. The
    Blackhole dynamic throttle re-initializes at `MATH_FIDELITY` inside `matmul_block`; the helper repeats that logic at its own
    fidelity, and the switch back to the fixed weights goes through a standard init, so no HiFi3 program is left behind.
  - *Why it is exact*: a bfp4 weight's mantissa fits in the bits the first three fidelity phases multiply, so the fourth phase adds
    an exact zero (the fidelity probe: all outputs equal). DST starts at +0 and never becomes -0 by addition, so the added zero
    cannot change a sign bit.
  - *Reusable*: "the lowest fidelity that is exact for the operand formats" is a property of the formats alone (bf16 x bfp4:
    HiFi3; bf16 x bf8 and bf16 x bf16: HiFi4). A builder can choose it per matmul from the buffers' data formats.
- **Variant: the lead launch** (`wt/lead2`, 2026-12-19; mock-built, queued on the chips as `persist-leadq`).
  - *No new compile-time argument*; `rt_variant` only. Compute: bit 1 of the output-projection word (`pre_word & 2`) means a lead
    launch, which skips the ten experts and the shared down (the `if (!LEAD)` block); bit 0 is the output projection as before.
    Reader: an ids phase of 0 means no expert stream (`w_step` starts at `n_steps`); the host sends hold word 0 too.
  - *Interface*: the strip holds only the tail's units (phases 5, 6 and 7 of `proj_plan`), the writer's outputs are the tail's alone,
    and GO values are the tail's (PH + 1 + k), so the hub's tail drives it unchanged.
  - *Reusable*: "a block's optional middle section skipped by a runtime bit" keeps one binary for a launch that runs only a later
    part; the argument layout stays the same, so the shape check still sees one program.
- **Variant: a helper core** (`e5a0b1e50e` on the main branch, 2026-12-19; **on the chips 6.949 ms a step, bit-equal, 244 µs less**;
  the step gained about 110 µs less than the stamps' 7.9 µs a launch predicted; how much of that is dispatch is not measured). An idle core
  runs this block for projection units alone, inside an ordinary launch: the lead bit and ids phase 0 as above, phase counts of 0
  for everything but the output projection (`pre`) and the fused projection (tail phase 3), so its units wait for the launch's own
  GO values.
  - *Added runtime bit*: rt_variant's hold word, bit 1: the fixed weights wait for the route's first GO of the step. A helper sets
    it in a QSA layer's launch, where the streamers hold their route weights behind the attention and a helper has no attention.
  - *Interface*: its strip is its units in order (50 + 80 or 160 tiles, inside the 300-tile ring), in a DRAM bank of its own
    choice; its writer raises DONE 7 (pre) and DONE 5 (projection); it needs the F ring, the tiny ACT and OUT buffers and the
    prefetch semaphore, nothing of the experts'.
  - *Reusable*: a streamer block whose every phase may be empty is also the builder's "extra worker" for any phase made of
    independent output tiles. The hub side needs nothing if its DONE counts come from the plan and its multicasts cover the grid.

### 3.4 `QsaStreamer` (`qsa_streamer.hpp`)

- **What**: a streamer core's part of one QSA layer's attention in the decode step: the projections, the index scoring, the
  selection's rounds and emit, the gather and the attention product, the output projection. Ported from `kernels/qc_stream_r.cpp`,
  `qc_stream_w.cpp` and `qc_compute.cpp` built with `FRONT` and `STEP`; the region layout and the GO order are `qc_common.h`'s.
- **Buffers**: its own K, QI, OUT, IN, T, Q, E, ONES, MASK and ACT, plus the F ring it shares with `RouteStreamer` (it starts the
  ring wherever the write pointer is).
- **Semaphores**: the QSA hub's DONE counters (attention 7 and 8).
- **Code size**: with `RouteStreamer` in one kernel (attention_route's streamer): NCRISC 4.3 to 4.4 KB, BRISC 4.1 to 4.5 KB,
  TRISC 10.1 to 11.3 + 13.7 to 14.1 + 6.4 to 7.0 KB, so 38.6 to 41.2 KB together, about 22 KB of it QsaStreamer's.
- **To fill in** when the block is next touched: its inputs and outputs by name (the cache rows, block keys, rotation rows), each
  buffer's size, and its runtime arguments. They are in `qc_common.h` and the old kernels' headers today.
- **Change: rounds skipped when every block is kept** (`5e1b95c387` on `offchip/allkept`, 2026-12-19, hand port of
  `qc_stream_w.cpp`'s; mock-built, queued on the chips). At a round's start, after its GO wait, a streamer that reads GO at the emit
  (`GO_EMIT`) or above leaves its rounds. No new argument, buffer or semaphore: the signal is the GO value the hub already
  multicasts, and the test cannot fire otherwise because GO passes a round only after every core has counted it. Code size: two
  instructions.

### 3.5 `GdnHead` (`gdn_head.hpp`, generated)

- **What**: one GDN decode step on a head core for its (lane, value head) items: conv and SiLU, the q and k l2 norms, the decay and
  write gates, the fp32 delta-rule state update, the read-out and the gated RMSNorm. **Generated** by `b1/tools/gen_gdn_head.py` from
  `ttnn/fused/gdn_step/kernels/{reader,writer,compute}.cpp`, verbatim except the debug taps; edit gdn_step and regenerate.
- **Inputs** (a chip's share, one row): the fused projection (bf16, 4,160 wide), three older conv-ring slots (bf16, 2,560 each,
  oldest first) and four conv taps (bf16, 2,560), the constants (dt bias and -exp(A), fp32, 12 each), the norm weight (bf16, 128),
  the recurrent state (fp32, 12 heads x 128 x 128, 768 KB).
- **Outputs**: the state in place, the newest conv-ring slot (bf16, 2,560), the gated output (bf16, 1,536 = 12 heads x 128).
- **Buffers**: 28 ids from `cb0`; 24 (the new state, read back by the compute) and 25 (drained by the writer) are one 16-tile fp32
  allocation. **638 KB a head core.**
- **Semaphores**: `sem0` and `sem0 + 1` for a head group spread over several cores; unused at one core a head.
- **Compute configuration**: HiFi4, fp32 dest, unpack-to-dest fp32 on `cb0` + 5, 7, 18, 19, 21, 22; the define `INP_FLOAT32`.
- **Arguments**: gdn_step's own. Positional compile-time arguments: NCRISC the rows, then the tensor accessors of projected, the
  three slots, four taps, constants, norm, state, newest; BRISC the rows, then state and out. Runtime: 24 words on NCRISC, 5 on
  BRISC, 1 on TRISC a step.
- **Runs more than once a launch**: since the pairs work (NOTES 24c) the compute pops what a run sets up once (the norm weights, the reduce
  scalers), so a core can run the block for a second layer.
- **Code size** (with gdn_route's handoffs around it): NCRISC 6.8 to 8.4 KB, BRISC 1.5 to 1.7 KB, TRISC 11.6 to 12.2 + 19.2 to
  19.4 + 16.1 to 16.2 KB, so **55.2 to 57.8 KB of 69**. Nothing else of size fits on a head core.
- **Checks passed**: `tmp/gdn_probe.py` (one step) and `tmp/gdn_probe2.py` (two steps, two layers' inputs): state, newest slot and
  gated output bit-equal to gdn_step on 4 of 4 chips; whole-model runs bit-equal.
- **Variant: the head split** (`GDN_SPLIT` = X, 2 or 4; built off-chip 2026-12-19, NOTES 25a; on the chips 02:24Z, NOTES 25b:
  bit-equal to today at X = 1, 2, 4 standalone and in gdn_route's head kernel at X = 2, 4; an item 71.5 / 66.3 / 63.3 µs at
  X = 1 / 2 / 4, because only the recurrence divides; merged as `f4da695096`). In the whole model at 51 tokens, bit-equal at both X;
  X = 2 takes the step from 10.215 to 10.159 ms, X = 4 to 10.530 ms (12 core ranges cost dispatch; NOTES 25b).
- **Variant: the row-only SiLU** (`GDN_ROW_SFPU` = N SFPU iterations on faces 0 and 1; gdn_step `634413370d`, in this block only
  from `28dbdc1307`): N = 2 is bit-equal and saves 9.6 µs a head (71.5 to 61.9 µs standalone); N = 1 is not bit-equal. In the
  launch the saving arrives almost whole: the hub's wait 70.7 to 60.9 µs at X = 1 and 66.0 to 58.7 µs at X = 2; the step 9.907 ms
  at 51 tokens and 10.197 ms at 8K with X = 2 (NOTES 25b), the best build. No buffer, semaphore or argument changes; code size within a
  few hundred bytes. One value head on X cores, core `part` owning value columns `part·4/X` onward.
  - *Added inputs*: on the compute, runtime word 1 is the first owned column. On the writer, after the items, the head's
    rectangle as writer-NoC multicast corners and its X cores' NoC x y; each item is (lane, head, part).
  - *Added buffers*: `cb0` + 29 (`CB_OOWN`, this core's o tiles, compute to writer) and `cb0` + 30 (`CB_OG`, the head's four o tiles,
    gathered). 7, 20, 21 and 24/25 shrink to 16 / X tiles. **522 KB a head core at X = 2 and 456 KB at X = 4**, from 638 KB.
  - *Added semaphore*: the compile-time `gsem` (`WriterCTArgs<cb0, gsem>`), the gather arrivals; id 15 in gdn_route.
  - *Code*: about 58.6 KB at X = 2 and 56.7 KB at X = 4 in gdn_route's head kernel without the reads signal.
  - *Shared tiles* are read once by a group's first core and multicast to the others with gdn_step's lanes machinery (`sem0`,
    `sem0 + 1`), so a split head core reads only its own state columns from DRAM.
  - *At X = 1* the code is today's (same sizes on all three RISCs).
- **Reads in flight at once** (`973714edd9`, 2026-12-19): the reader issues every read of an item at its start, each conv group
  under its own NoC transaction id (1 to 12; `noc_async_read_set_trid`, `noc_async_read_barrier_with_trid`), the small tiles and the
  state under 13. No interface change. Bit-equal; the reader's item 20.6 to 15.5 µs at X = 2, the step 9.907 to 9.901 ms.
- **Variant: the packed conv** (`GDN_PACKED`, one row; `0b45c87200` on `offchip/packconv`, not yet on the chips). The conv inputs
  as eight tiles with input tile t's row 0 at row 2t; the conv and SiLU once on one tile; the writer copies the result's rows back.
  - *Buffers*: `cb0` + 0, 1, 2 hold 1, 3 and 4 tiles instead of 12, 36 and 48 (**176 KB less a head core**); `cb0` + 31
    (`CB_QKVP`, one bf16 tile, compute to writer) is new; `cb0` + 11 (`CB_QKV`) is now written by the writer, not the compute.
  - *Writer*: zeroes `CB_QKV` (12 tiles) once a launch from `MEM_ZEROS_BASE`, then per item copies 12 x 2 half-rows (192 words).
  - *Requires*: one row (MTP's five rows need the unpacked path), `CB_QKV` exactly 12 pages (its pages must be the same every item).
  - *Reusable*: "pack the one real row of many tiles into one tile" applies to any elementwise chain on one-row tiles; it is bitwise
    when every op is per element, and the unpack is a copy. It does not apply to reductions across tiles (their order changes).
  - *On the chips* (07:05Z): bit-equal; the conv's own work 9.4 to 0.9 µs on the unpacker, the head's step 56.6 to 52.2 µs at X = 2;
    the whole step 9.886 to 9.692 ms. On the main branch as `43e1400c80`.
- **Variant: the row-only SFPU steps** (`GDN_ROW_OPS` with `GDN_ROW_SFPU` = N; `737451ce6b` on the main branch): the norms' eps,
  sqrt and reciprocal on their statistics, the sigmoid of z and the final product, the read-out's scale and beta's sigmoid run N
  SFPU iterations on faces 0 and 1 (`VectorMode::R`). Beta's tile is consumed whole, so its sigmoid runs on row 0 and element
  [0][0] is broadcast (`unary_bcast<SCALAR>` of a bf16 tile, exact). The decay stays whole: it scales every state element. No
  interface change. Bit-equal; the gated norm 11.2 to 5.4 µs, the head's step 52.2 to 41.9 µs at X = 2 (with the packed conv).
- **Set-up off the conv's path** (`5497e99d8d` on `offchip/setup`, queued): no interface change; the norm weights' read joins the
  small tiles' transaction id, the reduce scalers are filled after the first conv inputs are pushed, and the compute waits for them
  before the l2 norms. `fill_words` stores eight words an iteration.
- **Norms four tiles to a DST acquire** (`255d3605a5` on `offchip/batch`, queued): no interface change; fp32 half-sync DST holds
  four tiles, so each four-tile step takes one acquire and four packs in order. On the chips: bit-equal, no measurable gain
  (9.146 against 9.141 ms a step).
- **Variant: the gates first** (`GDN_GATES_FIRST`; `51c7755101` on `offchip/gates`, mock-built, queued): every core of a head,
  receivers included, reads the item's a/b tiles and the head's dt_bias / neg_exp_A tiles itself, first, under NoC transaction id
  `TRID_GATES` (14), edits its a/b copy and pushes `CB_AB` and `CB_DTNA` as soon as they land; the compute runs `gate_scalars()`
  before its conv wait. The sender's multicast drops those four tiles. Interface: no new buffer or semaphore; one more transaction
  id on NCRISC (ids now 1 to 14); with debug taps refused (their order changes). Flash-Next-specific: which work is independent of
  the conv; reusable: a block's independent sub-steps ordered by when their inputs land.
- **Variant: the gated rows into the consumer's L1** (`GDN_OUT_HUB`, one row, gdn_route only; `5cd3a103e1` on `offchip/outhub`,
  mock-built, queued). The writer also writes row 0 of each gated tile it owns (32 B of face 0, 32 B of face 1) to
  `hub_slot + 64 page` on the hub core, before the tile's DRAM write. *Added inputs*: BRISC runtime words 2 to 4, the hub's NoC x, y
  and its X3 slot for this chip (`op.out_hub_writer` fills them per chip; `head_part` refuses the define without them). No buffer
  or semaphore. *Requires*: the receiver's slot free from the launch's start until its handoff count, which holds because only this
  chip's own hub and heads write that slot. *Reusable*: a producer whose consumer waits on a Handoff can deliver into the
  consumer's L1 at the cost of a few small writes, since `Handoff::Signal` already waits for every write the RISC issued.
- **Change: the two l2 norms interleaved** (`GDN_NORMS_PAIRED`, `72ae408d8d` on `offchip/normpair`, mock-built, queued). Same
  inputs and outputs; `CB_SQ` and `CB_UNIT` grow from 4 to 8 bf16 pages (+16 KB L1 a head core, `split_cbs(norms_paired=True)`);
  code +120 lines on the TRISCs. Each of the six norm steps runs for q and k before the next step, so the unpack, math and pack
  threads drain between dependent steps 6 times an item instead of 12. *Reusable*: any block that applies the same short chain to
  several independent operands should interleave them step by step, which costs only buffer depth.
  **Bug found on the chips and fixed** (`663436517b` on `offchip/normfix`, lesson 37): it reserved 8 pages of `CB_SQ` and `CB_UNIT`
  and 2 of `CB_STAT` at once, buffers the gated norm (`CB_NRMW = CB_SQ`, `CB_NRM = CB_UNIT`, 4 pages) and `gate_scalars` (`CB_STAT`,
  1 page) share, so from a core's second item the reservation straddled the buffer's end and k's products overwrote `CB_QROW`.
  Now every reservation is 4 pages (one norm) or 1 (one statistic). Reservation sizes, by buffer: `CB_SQ` 4 (squares; gated norm's
  `CB_NRMW`), `CB_UNIT` 4 (products; `CB_NRM`), `CB_STAT` 1 (row sums, + eps, rsqrt; beta's sigmoid), on 8, 8 and 2 pages.
- **Change: the recurrence merged** (`GDN_REC_MERGED`, `281b9f4964` on `offchip/recmerged`, in the stack as `f8ccff0b3e`). Same
  interface, buffers and footprint; no debug taps with it. The same operations on every tile in the same order, grouped into 8
  DST acquires an item at X = 2 instead of 16: three decay tiles an acquire with the decay tile copied once; k's transposes in one
  acquire, placed where the decayed state's pack drains; k^T S_dec kept in DST for the delta (today it round-trips through an fp32
  buffer that copies back exactly); the new state four tiles an acquire. *Reusable*: a builder can fuse consecutive steps into one
  acquire whenever the buffer between them is fp32 and read back by an exact copy, and should order independent steps into the
  drains of dependent ones.
- **Change: the norms' bf16 roundings in DST** (`GDN_NORMS_RNE`, needs `GDN_NORMS_PAIRED` and `GDN_ROW_OPS`; `b73b7d84c7` on
  `offchip/normrne`, mock-built, queued; bitwise only if the packer rounds to nearest even, which the probe will decide). The round
  trips through bf16 buffers become an SFPU rounding of rows 0 to 3 in DST (`gdn_rne_row`, `float32_to_bf16_rne`), so the norms are
  3 dependent steps instead of 6, and `CB_UNIT` goes unused by the norms. *Reusable*: a chain of ttnn ops that rounds to bf16 between
  ops can keep its exact rounding inside one acquire, if the builder emits an in-DST rounding wherever the original packed to bf16.

- **Variant: the early start** (`GDN_GATE_ROWS`, `GDN_GATES_EARLY`, `GDN_STATE_LATE`, `GDN_NORM_OWN`; gdn_step's `HEAD_EARLY`,
  full.py's `--fuse-gdn-early gate_rows,gates_early,state_late,norm_own`; main branch `f0a75aef09` and `d7be26e001`, 2026-12-19;
  **on the chips 6.628 ms a step, bit-equal, from 6.841**; NOTES 27). No interface change: the same tensors, buffers, semaphores
  and arguments. What changes is inside the block:
  - *compute*: the decay gate's add, softplus, product and exp on rows 0 to 3 of faces 0 and 1, then the first SFPU vector stored
    over the tile (lesson 51); with the head split, the gated norm's last four steps on the core's own `NJ` o tiles, its owned
    gated tiles packed at their own pages of the output buffer (`pack_tile<true>`), the other pages left unwritten and unread.
  - *reader*: a sender pushes the gates' four tiles from inside its issue loop (a poll of their transaction id at the top of each
    conv group) and its own conv inputs before the multicast; both roles fill the reduce scalers in pieces of 64 words inside the
    wait for the conv's inputs; a receiver issues its state reads after the conv's inputs (lessons 52 and 53).
  - **Code size** in `layer_route`'s head kernel with all four: NCRISC 7,868 B, BRISC 2,812, TRISC 11,700 + 14,536 + 10,444:
    **47.4 KB**.
  - **Schedule facts a builder needs**: the head's cores have roles (a sender that reads the shared inputs and multicasts them, a
    receiver); the next block (the route hub) waits for the later core's last write, so the block's time is the sender's chain. Its
    first bound is now the conv's inputs (about 3.5 µs after the item starts), then five dependent compute phases.
  - **Flash-Next-specific**: which reads are urgent (the gates and the conv before the state) follows from GDN's dependency
    order. **Reusable**: the three reader patterns and the scalar-tile form.
- **Variant: the slot mirrors** (`GDN_SLOT_MIRRORS`, `--fuse-gdn-slot-mirrors`; `wt/mirror` `8c88a27230`, 2026-12-19; the
  five-step block probe passes at X = 1 and 2; the whole step not yet measured; NOTES 27). **Interface change**: four more
  tensors (a mirror per ring slot in the window's order: one bf16 tile a value head, DRAM), one more tensor accessor in NCRISC's
  positional compile-time arguments (the four share a layout), five more NCRISC runtime words after the newest slot's address
  (the four mirrors' addresses and a three-bit mask of the older slots whose mirror is current): 29 words on NCRISC a step.
  The sender writes the newest slot's mirror whole from the projection's packed tile, beside the slot's own writes. **State a
  builder must track**: a mirror is derived state, current only if this block wrote it and nothing else has written the slot
  since; `GdnRoute._ring` holds that per GDN state and the mask falls back to the slot itself.

### 3.6 Not blocks yet: the hubs

- **Route hub** (`kernels/fl_hub_dm.cpp`, `fl_hub_compute.cpp`): one core a chip, (5, 9). It multicasts activations and GO, waits for
  DONE counts, exchanges with the other chips over fabric link 0, and runs the GR math and the token's top-k. Variants by define:
  `ONESHOT`, `TAIL_READ`, `GDN_PROJ`, `GDN_OUT`, `INPUT_SEM` with `INPUT_COUNT`, `READS_SEM` with `PREFETCH_SEM`, `RUN_STEPS` with
  `PROJ_SEM`. Code: BRISC 15.9 to 20.8 KB (`RUN_STEPS` the largest), NCRISC 4.0 to 4.1 KB, TRISC 13.6 to 14.4 + 11.4 to 11.8 + 9.4
  KB, so **54.3 to 60.5 KB** for one variant. Buffers 114 KB (18 ids), plus its 552 KB L1 region, which every core pays.
- **QSA hub** (`kernels/qc_hub_*.cpp`): one core, the idle core nearest the route hub in its own column (`qstep.second_hub`). Code:
  BRISC 11.9 to 12.0 KB, NCRISC 3.0 KB, TRISC 13.1 + 10.6 + 6.1 KB, so 44.8 to 44.9 KB.
- **Change: the gated rows may already be in L1** (`5cd3a103e1`, also in the generated `RouteHub`): a GDN step's step-0 reads of
  the gated tensor run only when its argument (word 1 of the step) is nonzero; 0 means the head cores wrote the rows into this
  chip's X3 slot before their handoffs (`GdnHead`'s `GDN_OUT_HUB`). No interface change beyond the meaning of 0.
- Stage 3 needs both as blocks, with the variants as runtime branches. **Done off-chip by lane 4** (cards 3.11 and 3.12): the route
  hub with every variant is 65.6 KB, so it fits one core and needs no split.

### 3.7 `LmHeadStreamer` (`lm_head_streamer.hpp`; on the main branch as `c01e95299f`; bit-equal on the chips 2026-12-19, 187 µs
less a step than today's head)

- **What**: a streamer core's share of the vocabulary matvec. For each group of four output tiles it reads 80 rows of four bf8 tiles
  (4,352 B a row) from its own DRAM bank, multiplies them by the activation at HiFi2 with fp32 accumulation, and writes logits in
  today's layout and/or keeps the core's top 32 (greedy_tail's stable rule: the lower id wins a tie).
- **Inputs**: today's DRAM-sharded bf8 chunk tensors, read in place (no extra DRAM; groups never cross a chunk, all-padding groups
  are skipped), and the activation image in OneShot's act region, with a GO word at `go_off`.
- **Outputs**: logits row 0 (bf16, today's `Qwen38ShardedLogits` tile layout, so today's consumers work unchanged) and/or a list of
  2 x 32 words at `lists + core x 256` on the hub.
- **Buffers**: the F ring (`f_cb`, 64 bf8 tiles standalone, or the route's 300-tile ring shared, with `lead` empty pages to a chunk
  boundary and an optional `hold_sem`), ACT (256 B), OUT (512 B), STAGE (1,024 or 1,280 B). **About 71 KB of its own, 94 KB with the
  act region**, against 816 KB free; about 2 KB beyond a shared ring.
- **Semaphores**: an increment of the hub's DONE once a core; the optional hold.
- **Arguments**: named CT on NCRISC `f_cb, lm_group, lm_k_tiles, f_ring, lm_f_depth, lm_hold_sem, lm_lead`, BRISC `lm_out_cb,
  lm_stage_cb, lm_group, lm_logits, lm_topk, lm_done_sem`, TRISC `f_cb, lm_act_cb, lm_out_cb, lm_group, lm_k_tiles, lm_go_off, lm_lead`;
  positional CT the logits accessor. RT: NCRISC [groups, bank, (addr, n0 | nc << 16) a group]; TRISC [groups, act, go]; BRISC
  [groups, logits address, hub x, hub y, list address, pages, first page a group].
- **Code size**: 6.0 to 6.8 KB (7.0 KB sharing a 300-tile ring with a lead). Small enough to join the last layer's route streamers.
- **Reusable**: a DRAM-sharded matvec reading weights in place, plus a streaming top-k with a stated tie rule. **Flash-Next-specific**:
  the vocabulary shard widths (32 tiles x 5 chunks, 28 x 3) and today's output layouts.
- **Checks passed**: 15 CPU tests against a numpy reference (split and balance, read offsets against today's shard layout, partial
  logits, top-k and merges with ties, both output rows, today's cached chunks 0 and 7 against `full-qsa51c`'s logits); mock builds of
  every mode with no warnings.
- **Changes since (2026-12-19)**:
  - *Today's K blocks* (`block_w`, TRISC named CT `lm_block_w`): the K rows in blocks of today's `in0_block_w`, and between blocks
    the SFPU clears the sums' low 13 mantissa bits in DST (TF32, what today's reload through srcA keeps), row 0 of faces 0 and 1.
    One acquire a group; no partials buffer. Needs `_llk_math_eltwise_unary_sfpu_init_once_` (ADDR_MOD_7) and a
    `STALLWAIT(STALL_MATH, WAIT_SFPU)` before the next block's matmuls. Code 6.7 KB. First chip run (with a 1x32 partials buffer)
    gave values 0 to 15 bit-equal and 16 to 31 wrong: lesson 41.
  - *Several outputs* (`multi_out`, BRISC named CT `lm_multi_out`; `wt/pleproj` `f623c0a149`): each group names its own output
    tensor. BRISC RT from 6 is two words a group: the output's address and `first | real << 16` (its first page in that tensor, its
    real tiles; the rest is the bank shard's padding, popped). Every output shares the accessor at `tensor_cta` (DRAM-interleaved
    BF16 pages alike). Rows only, no top-k. `op.parts(outputs=[...])`, one a chunk. First user: the PLE's key and value in one
    launch (two chunks of 80 and 20 tiles a chip, one-tile groups, bf16 weights at HiFi4, ring 64 bf16 tiles = 131 KB). Code 6.0 KB.
  - *Reusable*: with both, the block is a general "several DRAM-sharded matvecs of one activation in one launch", each bit-matching a
    stated reference K order (straight, or a DRAM-sharded linear's blocks).

### 3.8 `LmHeadHub` (`lm_head_hub.hpp`; lane 1, same commit)

- **What**: one hub core a chip. BRISC reads and multicasts the hidden state and raises GO, waits for DONE, resets GO, merges the 40
  lists into the shard's top 32 with global ids, sends forward across the 1x4 line, waits for the other chips' lists, and writes the
  token row and the 256-wide candidate row. NCRISC waits for DONE, then sends backward. TRISC is empty.
- **Inputs**: the gathered hidden state (bf16 [1,1,1,2560], replicated, DRAM); the streamers' lists.
- **Outputs**: the token row (fp32 tile, lane 0 the global id; today's TOKEN_ROW) and the candidate row (fp32 row-major 256; today's
  layout), replicated; optional stamps. A tie across chips goes to the lowest id (today's rule); the candidates follow greedy_tail's
  total order, not `ttnn.topk`'s unstated one.
- **Buffers**: HID (10,240 B), IMG (5,120 B), STAGE (192 or 1,216 B); L1 tensors for the lists and stamps (10,304 B) and the exchange
  slots (1,024 B). **About 27 KB.**
- **Semaphores**: DONE (program semaphore `first_sem`) and the exchange count (a global semaphore, reset at the end). Fabric: one
  sender a direction, link 0 standalone.
- **Code size**: 2.6 KB in logits mode, 8.7 KB with top-k. Not on the route hub's core: 54 to 60 KB plus 8.7 KB would not reliably
  fit in 69 KB.
- **K blocks** (2026-12-19, lane `wt/lmblock` `ef65d1f5aa`, queued on the chips): TRISC CT `lm_block_w`, `lm_part_cb`. With
  `block_w` > 0 the streamer replays today's DRAM-sharded matmul (lesson 39): K rows in blocks of `block_w`, and between blocks the
  group's fp32 sums go out to `part_cb` (FP32 1x32 tiles, `group` pages, 512 B) and come back through srcA. `LmHead(blocks="today")`
  reads `in0_block_w` (2) from today's chunk program configs. Code: 8.6 KB a streamer core in logits mode (from 6.0 to 6.8).
- **Open**: bit-equality with today's logits depends on matching the DRAM-sharded matmul's K blocking (the probe's pass bar is "no
  worse than today against float64, within 25 %", plus exact rows against the reference on the op's own logits); whether compute keeps
  pace with DRAM (about 130 cycles a weight tile needed); back-to-back standalone launches rely on timing for cross-chip safety, and a
  formal version needs an epoch counter. Estimate, not measured: about 371 µs a step at 455 GB/s.
- **Probe, written, not run**: `b1/probes/lm_probe.fish [CHECKOUT]` (loads today's chunk tensors from `$PD/chain-cache`; up to 900 s).

### 3.9 `GdnRowsHead` (`gdn_rows_head.hpp`, generated; lane 2, commit `1cbd6694c2` on `offchip/mtp`, not yet run on chips)

- **What**: one GDN layer's MTP verify rows: R sequential tokens from rows 0 to R-1 of the projection tile, each row's state update
  after the last. Generated by `b1/tools/gen_gdn_rows_head.py` from production's `ttnn/fused/gdn_rows_scan/kernels/{reader,writer,
  compute}.cpp`, verbatim without the debug taps, like `GdnHead`. Production's module states `gdn_rows_scan` is bitwise equal to R
  sequential `gdn_step` calls from the same state. NCRISC reads and replicates the gates; BRISC writes the o rows, runs the
  column-block exchange, and writes the prefix states and the gated tiles; TRISC computes.
- **Inputs**: projected [1,1,32,4160] bf16; history [1,1,32,2560] bf16 (rows 0 to 2); 4 taps [1,1,1,2560]; constants [1,24,32,32]
  fp32; norm; recurrent state [1,12,128,128] fp32, read only.
- **Outputs**: prefix states [R,12,128,128] fp32 (slot a = the state after a + 1 rows); out [1,1,32,1536] bf16, rows R and up exact
  zeros.
- **Buffers**: `CT::cb0` + 0 to 31 except 28 (25 and 30 share an allocation). **L1 480 KiB a core at 4 cores a head; 834 KiB at one
  core a head, which does not fit** beside the route launch's lockstep tensors (816 KB left). `gdn_rows_scan` has no 2-core form.
- **Semaphores**: the exchange reuses `gdn_sem0` (id 10); `gather` (15) and id 11 are unused at R rows. No new ids.
- **Code size** (R = 5, with the head kernel and `Handoff`): 56.9 KB at 4 cores a head, 57.9 KB at one; both fit 69 KB.
- **Checks passed**: mock builds; a test that the block is the generator's current output; tests that the generator refuses four
  kinds of kernel edit. Its use in `gdn_route` is a patch (`b1/proposals/gdn_route_rows.patch`, applies at the main branch's head):
  the define `GDN_ROWS=R` and `gdn_rows_pieces()`.
- **Probe, written, not run**: `b1/probes/gdn_rows_probe.fish [CHECKOUT]` (against `gdn_step` R times and `gdn_rows_scan`).

### 3.10 `GdnCommit` (`gdn_commit.hpp`; lane 2, same commit)

- **What**: the rollback after a verify pass, exact copies only: the state from prefix slot a, and history rows 0 to 2 from window
  rows a + 1 to a + 3, where a is the accepted count read from a device fp32 scalar. NCRISC only; its own launch.
- **Buffers**: one of 7 pages of 4,096 B, never pushed (28 KiB scratch). **Semaphores**: none.
- **Rules**: each history tile is one core's item; it runs after the pass's writes land and before the next verify reads.
- **Code size**: 4.4 KB. **Estimate**: about 0.2 ms a pass for 36 layers (about 74 MB of DRAM traffic a device); production's pick
  takes 36 x 8.9 µs. Prefix states take 3.75 MiB a layer at R = 5, 135 MiB for 36 layers.
- **Checks passed**: mock build. **Probe, written, not run**: `b1/probes/gdn_rollback_probe.fish` (a = 0, 2 and R - 1).

### 3.11 `RouteHub` (`route_hub.hpp`, generated; lane 4, commit `05413201f8` on `offchip/hubs`, not yet run on chips)

- **What**: the route hub as a block running n steps (layers). Each step multicasts activations and GO, waits for DONE counts,
  exchanges with the other chips over fabric link 0, and runs the GR math and the top-k. Generated by `b1/tools/gen_hubs.py` from
  `fl_hub_dm.cpp` and `fl_hub_compute.cpp`; the generator parses every conditional whole, classifies each symbol as fixed, variant or
  kept, and fails on anything else. Today's defines become flags (`F_OUT` 1, `F_TAIL` 2, `F_PROJ` 4, `F_INPUT` 8, `F_READS` 16, and
  a new `F_SIGNAL` 32 that raises the QSA hub's input), tested by `RH_ON(f)` against compile-time `has` and `on` masks and the step's
  flags word: a build with `has` = `on` is today's code path. Passing a variant define is a build error.
- **Protocol changes, checked by reading, none in the arithmetic**: DONE, input and reads counters as running totals; a fixed GO stride
  of 11; the projection count `++proj_written`; `CB_INJ` acknowledged by the compute only (today's one-step builds acknowledge it on
  BRISC too, `fl_hub_dm.cpp:609` and `fl_hub_compute.cpp:284`, safe only for one step a launch: confirmed by lane 0).
- **Inputs**: the streamers' tiles in the hub region; gamma and gated tensors; injection, rin and block tensors per step; the
  activation region. **Outputs**: the residual, the next layer's block tensor, GO and signals.
- **Buffers**: the 18 `fl.HUB_CBS`, 116,736 B (704,640 B on the core with the hub and activation regions).
- **Semaphores**: DONE x 7 from `rh_done_sem0`, `rh_input_sem`, `rh_reads_sem`, `rh_prefetch_sem` and `rh_proj_sem` (multicast),
  `rh_qsa_sem` raised remotely, the two exchange semaphores (runtime arguments 4 and 5).
- **Arguments**: named CT `rh_has`, `rh_on`, `rh_go_stride` and the semaphore ids; DM runtime [n_steps, rank, base, act, exchange
  semaphores, step-0 counts, rectangles, then 17 words a step, then fabric]; TRISC [n_steps, base, rank, flags a step].
- **Code size (mock)**: 59.4 to 63.9 KB per variant, 1.4 to 2.8 KB over today's kernel for the same variant (mostly BRISC); **65.6
  KB with every variant** (NCRISC 4.5, BRISC 23.9, TRISC 15.2 + 12.4 + 9.6), of 69.
- **Checks passed**: mock builds of every variant; the generator-equality test and five refusal tests; the registry is clean on
  the stage-3 description. **Probe, written, not run**: `b1/probes/hub_probe.fish best` (12 tokens, today's hubs against the blocks
  per variant and the all-variant blocks, bit for bit on ids, logits, hidden, final and every layer's residual).
- **Change: the next projection's GO before the block's DRAM copy** (`d7e4dcb829` on the main branch; on the chips 7.393 ms, 44 µs
  less, bit-equal). In a tail step BRISC now writes the block to the X3 slot, exchanges it and raises the projection's GO first, then
  writes the block's 40 DRAM copies and the injection while the streamers compute; the projection's DONE wait stays last. Data
  movement only. **Reusable**: issue the consumer's GO before writes that only later launches read.
- **Variant: `F_LEAD` (64; `F_ALL` is now 127)** (`wt/lead2`; mock-built, queued as `persist-leadq`). A lead step runs only the tail:
  the own phases, the residual write and the `CB_XO` pop are skipped, the tail reads the residual BRISC read into `XIN`, NCRISC sends
  the tail's two exchanges, and TRISC runs one `gr_read` on `XIN`. It is added through `gen_hubs.py`'s substitutions only (four
  `#ifndef LEAD_TAIL` insertions on BRISC, a lead branch in NCRISC's exchange loop and in TRISC's step), so `fl_hub_dm.cpp` and
  today's kernels are unchanged. The all-variant build is 65,924 B (+244 B), under the 70,656 B ring.
  - *Lesson for the generator*: an anchor that includes a line another test edits (the refusal test rewrites `#ifdef GDN_OUT`)
    turns that test's expected error into an anchor miss. Anchor insertions on lines nothing else rewrites.

### 3.12 `QsaHub` (`qsa_hub.hpp`, generated; lane 4, same commit)

- **What**: the QSA attention hub (FRONT and STEP) as a block running n QSA steps; `Q_HANDOFF` (1) raises the route hub's handoff,
  `Q_WAIT` (2) waits each step for the route hub's input signal; GO is reset before the handoff signal. Fabric link 1.
- **Buffers**: 161,792 B; its region lies inside the shared hub region. **Semaphores**: DONE `qh_sem0` and `qh_sem0 + 1`, the
  handoff (remote, on the route hub), `qh_in_sem`.
- **Code size (mock)**: 46.5 KB (handoff), 46.6 KB (with the wait), against 46.0 KB today.
- **Checks passed**: mock builds; the generator-equality test. Multi-step state reasoned safe, not tested.
- **Change: rounds skipped when every block is kept** (`5e1b95c387`, generated from `qc_hub_dm.cpp`; mock-built, queued on the
  chips). `qc_all_kept(position, K)` (`qc_common.h`): the scored slots, 32 a key tile row over ceil(complete / 32) rows, at most K.
  Then BRISC writes key 0 and quotas 0xFFFF to the parameter block, multicasts it, raises GO to the emit, advances its exchange
  index by the four rounds and stamps four empty rounds; NCRISC skips exchanges `XB` to `XB + 3` of each step by the same rule (its
  step's position read from that step's argument block). The DONE count adds nothing for the skipped rounds. Flash-Next-specific:
  K and the slot count; reusable: a selection that is the identity below its K can skip its exchanges when every chip can decide
  that from data it already has.

### 3.13 `layer_route` (`b1/fused_ops/layer_route/`; `edcc7bd883` on the main branch, stage B of one program; **on the chips: 7.784 ms a step, bit-equal, one program over 2,544 launches**, 552 µs better than the per-kind programs)

- **What**: every decoder layer's launch as one program, so the binaries stay in the kernel-config ring (lesson 30). It is the union
  of `attention_route` and `gdn_route` on one core layout, with each variant a runtime branch:
  - *Streamer kernel* (`layer_route_streamer_kernel.cpp`): its first word says whether this launch is a QSA layer's. If so it runs
    `QsaStreamer` and then `RouteStreamer` through the shared ring; if not, only `RouteStreamer`.
  - *GDN head kernel* (`layer_route_head_kernel.cpp`): word 0 is 0 on a QSA launch, and the cores return at once; else `GdnHead`.
  - *QSA hub kernel* (`layer_route_qsa_hub_kernel.cpp`): the same rule the other way.
  - *Route hub*: `RouteHub` with every variant built in (`has` = all, `on` = 0) and the step's flags word choosing the path.
- **`RouteStreamer`'s `rt_variant` mode** (new template argument, default 0, so today's kernels compile unchanged): the reader's
  ids phase and reads hold, and the compute's output-projection phase, come from runtime words instead of compile-time arguments.
  The compute's counts are always laid out as tail 3, pre 1, followed by a word saying whether the launch has the projection.
  The mock compiles both modes; `test_uniform_all_layout_is_todays_work` decodes every kind's words as `rt_variant` does and
  checks them against today's layout.
- **Host side**: `op.Union` takes the QSA side's template from every QSA layer's `pieces()` at install (several positions, so the
  ring slot's argument counts are covered). It copies the latest GDN launch's compile-time content into a QSA launch, and pads
  each core's runtime arguments to one count (generic_op refuses a cached program whose count changes: `kernel.cpp:821`).
  `op.shape()` fingerprints a program the way generic_op's cache hashes it, plus each core's runtime-argument count. A launch
  with a new shape is reported with its first difference; more than four shapes is refused.
- **Buffers and semaphores**: the union of both ops' ids, which were numbered to share: route sems 0 to 6, attention 7 and 8,
  handoff 9, GDN 10 and 11, reads 12, prefetch 13, proj 14, gather 15. Buffer F (the ring) is one id used by both blocks.
- **Flash-Next-specific**: which layers are QSA, the ring size, the four position classes of the QSA argument counts.
  **Reusable**: the rule "one program, variants as runtime words, per-core argument counts padded to the maximum", the shape
  fingerprint, and the template taken from every instance before the first launch.
- **Checks passed**: 430 CPU tests; mock builds of the streamer (both expert fidelities), today's two streamer kernels in
  `rt_variant` 0, and the QSA hub wrapper; the shape fingerprint on real descriptors (runtime values do not change it, a count does).
- **Mode: the lead launch** (`Union.program(r, lead=True)`, `wt/lead2`). Neither attention part: heads and the QSA hub idle as in a
  QSA launch, the streamers' QSA words zero, the route hub's compile-time content copied from the latest GDN launch. It needs one
  GDN launch first, since the heads' shape comes from it; the schedule (`persistent/lead.py`) runs today's read until then.
  **Reusable**: a union whose templates are learned at run time needs a ready test, and every caller a fallback for before it.

## 4. Fused ops

| Op | Cores | Blocks | Ids | Switches |
|---|---|---|---|---|
| `attention_route` | 40 streamers, QSA hub, route hub (5, 9) | `QsaStreamer` then `RouteStreamer` on each streamer RISC, through one 300-tile ring | route sems 0 to 6, attention 7 and 8, handoff 9; links: route 0, attention 1 | `hold` (route waits for the attention's output projection) |
| `gdn_route` | 40 streamers, route hub, 12 head cores (0, 4) to (3, 6) | `GdnHead` and `Handoff` on the heads; `RouteStreamer` alone on the streamers | route 0 to 6, handoff 9, GDN 10 and 11, reads 12, prefetch 13, proj 14 | `hold` "", "go", "reads"; `steps` (two GDN layers a launch) |
| `layer_route` | both ops' cores | both ops' blocks, the variant a runtime word on each core | the union of both ops' ids (they were numbered to share) | `--one-program`; with `--skip-rout` the tail layers pass the route hub 0 for the residual |

Both ops take their parts from the two launches' own `pieces()`, so the unfused path still runs bit for bit, and both check that
their parts were built with their ids (`check()`).

## 5. Schedule decisions: Flash-Next-specific or reusable

| Decision | Flash-Next-specific | Reusable |
|---|---|---|
| Which layers fuse (QSA with its route, GDN with its route, GDN pairs followed by a GDN layer) | the layer pattern (3 GDN, 1 QSA) | the rule "fuse a producer into its consumer's launch when the consumer waits for it anyway" |
| How a call is captured (`defer`: record the module's arguments, launch at the route) | the hooked methods (`_step`, `_route_through_gr_and_moe`, `attention_gr.read`, `_project`) | defer, hold, `protect` (keep a deferred input alive) as a pattern for any model with Python modules |
| Core roles (40 streamers = 8 banks x 5, hubs at (5, 9) and (5, 8), heads in one rectangle of idle cores) | the counts | `builder.rectangle` over idle cores, avoiding other blocks' cores; one rectangle so the dispatcher sends binaries once |
| Ids (buffers, semaphores) | the numbering shared by the two ops | `builder.Ids` ranges; **needed**: one registry for a whole program, since grid-wide multicasts land in every core's slot of an id |
| Weight plans (`fixed_plan`, `tail_plan`, `proj_plan`: phase, unit, outputs, parity stride) | the contents | the plan representation, and the rule that consecutive steps alternate their exchange slots by parity |
| GO and DONE protocol | the phase count | GO values per phase, DONE counters per phase, monotonic over steps, a step stride that covers every phase |
| When a block's DRAM stream starts beside another block | which blocks | a DRAM gate between blocks, released when the competing reader is done (the `reads` hold) |
| Saving and restoring the residual's topology around `generic_op` | none | a tt-metal workaround any multi-input op needs |
| The `early` residual for `--observe` | harness only | none |
| Which launches write the residual to DRAM (`--skip-rout`: all but layers 0 and 47, unless observing) | the readers (PLE, mixer) | address 0 means skip; derive it from each tensor's readers |
| Lead launches (`--lead-tail`: layers 0 and 1 run their read and projection as the route's tail alone) | which layers have no tail before them (the embedding, the PLE) | a producer with no launch before it gets a launch of its own on the same program, built as the tail it would have been |
| Helper cores (`--helpers 40`: idle cores take one or two of each projection's output tiles) | how many cores are idle (44), which phases are tile-bound (the two projections) | deal a phase's independent output tiles over every core idle in that phase; each tile stays one core's whole product |

## 6. Lessons

Each lesson has its date, the symptom, the cause, the rule for a builder, and how it was found.

1. **One acknowledger per circular buffer** (2026-12-19, the GDN pairs' hang). Symptom: the first launch of two GDN layers hung in
   step 1's tail. Cause: `CB_INJ` on the route hub had two consumers on different RISC types: the compute popped the pair read's
   injection and BRISC the tail read's. The unpacker acknowledges by writing its own running count (`llk_pop_tiles`), so BRISC's
   acknowledgment in step 0 was overwritten in step 1 and the page never came free. A one-step launch never met it, because BRISC's
   pop was the buffer's last use. Rule: a buffer has one producer RISC and one acknowledging RISC; another reader may wait on it and
   read it, but only one RISC pops. A builder can lint this from the source (push and pop calls per buffer per RISC). Found with
   `tools/tt-triage.py --run=dump_callstacks` on the live hang: the packer at `cb_reserve_back(CB_INJ)`, BRISC at the next block's
   `cb_wait_front`, every streamer at its GO wait.
2. **A block must leave its buffers as it found them** (2026-12-19). `GdnHead` pushed its norm weights and reduce scalers once a run
   and never popped them, which is harmless once a program and a deadlock the second time. Rule: every block drains what it sets up,
   so it can run again in the same launch. Check: run the block twice in one launch against two single runs (`gdn_probe2.py`).
3. **Defines share a namespace with tt-metal's headers** (2026-12-19). `-DRUN=1` broke `fabric_common.h`, which has
   `RouterCommand::RUN`. Rule: prefix every define a builder emits; a mock build catches it in minutes.
4. **Writes another core reads in the same launch must be acknowledged before the signal** (2026-12-19). The next step's heads read
   the projection the streamers write in the same launch, so those writes now use a write barrier before their DONE count
   (`tensor_ack`). Between launches, flushed writes were enough. `Handoff::Signal` already does this.
5. **Two blocks in one launch compete for DRAM** (2026-12-18). Fusing the GDN step into the route launch made it 8.6 µs a layer
   slower: the route's weights (12.8 MB a chip) queued in front of the step's state (768 KB a chip) on the same banks. Holding the
   route until the step's output was in fixed the step but cost the route 7.5 µs; releasing it when the heads' reads are done fixed
   both (196.1 µs a layer, against 199.9 µs as two launches). Rule: a builder needs a DRAM gate between blocks, and the right release
   point is the end of the competing block's reads, not its result.
6. **Inside a trace, a boundary costs what the program change costs, not what the launch costs** (2026-12-19, corrected by the launch
   ring, NOTES 27; the first version of this lesson said fewer launches were not the lever). Two GDN layers as one launch saved
   nothing because the boundary it removed joined two launches of the same program, which costs 1.7 µs; a boundary between two
   different programs costs 16 to 18 µs. See lesson 30.
7. **A buffer's size is set per core range** (2026-12-18). Two sizes of one buffer index inside a merged range gave some cores the
   smaller ring, and their last unit read wrapped tiles. Rule: one size per buffer index across the cores of a range.
8. **`generic_op` imputes its output's topology from all inputs** (2026-12-18). With the QSA cache among the inputs, the residual's
   topology changed. Save it before the launch and restore it after.
9. **A hub's multicasts reach every core** (from the code). The multicast rectangles cover every core of the grid but the two hubs
   (`qstep.geometry` checks `W * H - 2`), so GO, the activations and the semaphore sets also land on the twelve GDN head cores. That is
   safe because L1 tensors sit at the same address on every core and the head cores do not use those ids. Rule: a program-wide id
   registry, and multicast targets checked against every block's ids and L1 ranges.
10. **Turning an existing kernel into a block by script keeps it bit-exact** (2026-12-18, `gen_gdn_head.py`). Copying the code
    verbatim, renaming buffer ids to `cb0 + i` and reading arguments through `Args` gave a block bit-equal to `gdn_step` on 4 of 4
    chips (`gdn_probe.py`); a multiset comparison of the code lines shows only those changes. Rule: port by generator where a kernel
    already works; edit the source kernel, not the block.
11. **Stamps and triage.** The hubs' wall-clock stamp words (`hub_stamps`) answered every timing question of 24b and 24c without a
    profiler, and `tt-triage` found the one hang in minutes. A builder should emit a stamp word at each block boundary by default.
12. **The mock cluster's NoC map is all zeros** (2026-12-19, the head split). `gr_read.noc_map(mesh)` returns (0, 0) for every
    core on the mock, so any placement that checks NoC contiguity finds no rectangle there. `bench.mock_noc_map(grid)` is the
    mock's real map; off-chip placement code must take the map as an input, not read it from the device.
13. **Packing groups needs an exact search, not a greedy fill** (2026-12-19). Twelve 2x2/4x1/1x4 rectangles of idle cores
    exist on this grid, but `gdn_step.head_groups`' greedy fill does not find them. The NoC skips between logical columns 6 and
    7, so no multicast rectangle may span that boundary, and the idle cells are ragged around the streamers. A backtracking search
    over the 47 candidate rectangles finds a packing at once. A builder's placer should search, and report the most groups that fit
    when none packs.
14. **A group all-gather is four steps, each needing care** (2026-12-19, the head split). First, one CB at the same L1 address on
    every core of the group (the same CB layout on all of them, and the same number of pushes per step). Second, a loopback
    multicast of each core's slice into its slot. Third, a write barrier before the arrival semaphore is raised on each member, so
    the data lands first. Fourth, a wait for X arrivals, then a reset, which is safe when semaphores restart at each launch and a
    launch runs one step. This is a candidate reusable sub-block (`GroupGather`), as the lanes form's ready/valid multicast is.
15. **Lane worktrees must not share the main clone's `generated/`** (2026-12-19). `wt-setup` linked it, so a lane's pytest run
    overwrote the main clone's `generated/test_reports/most_recent_tests.xml`, and a lane's mock build would recreate
    `generated/inspector/`. tt-metal rewrites those logs at each device open, and `tt-triage` reads them during a hang, so a mock build
    running beside a chip job could overwrite the evidence for that job's hang. Everything in `generated/` is written, never read, so
    each worktree now has its own directory (found by lane 3, fixed 02:10Z).

16. **Profile the phases before choosing what to divide** (2026-12-19, the head split). The split was designed on the assumption
    that a head's time follows its state (reads and recurrence) and was estimated to save up to 53 µs. The first profile
    showed the head compute-bound: the recurrence is 22 % of it, and the phases on one-row tensors stored as full tiles (conv
    and SiLU, norms, gates) are 78 %. The split, bit-equal and correct, saves 8 µs. The `FUSED_ZONE` markers already
    existed, so the profile was a ten-minute probe. A builder should emit per-phase zones by default and its planner should
    read them. Also: a one-row tensor in a 32x32 tile wastes 31 rows of every SFPU and FPU op on it. A builder could carry a
    "row tensor" type so blocks use row-only SFPU modes (`VectorMode::R`, one iteration) or tiny tiles for it.
17. **Row-only SFPU modes need a bit-equality test, not an argument from the docs** (2026-12-19). `VectorMode::R` with one SFPU
    iteration a face looked like "row 0 only", but in fp32-dest mode it left part of row 0 unprocessed. The state then differed in
    nearly every element. Two iterations are bit-equal. The probe that settled it (8 steps, four chips, saved outputs from a fixed
    seed compared byte for byte) took three minutes. A builder's "row tensor" type should carry the iteration count that was
    measured, per data format.
18. **More cores cost dispatch in a traced launch** (2026-12-19, NOTES 25b). The head split at X = 4 put 48 head cores in 12 core
    ranges, against one rectangle at X = 1. The GDN launch grew by about 15 µs outside the hub's window, more than the heads
    saved, and the step got 315 µs slower. The likely cause, not yet measured, is that each range receives the kernel's binary
    (about 57 KB) at every launch. A placer should count core ranges as well as cores, and prefer one rectangle.
19. **A generated block needs a test that it is current** (2026-12-19, NOTES 25b). The row-only SiLU went into gdn_step's
    `compute.cpp`, but the fused launch runs `gdn_head.hpp`, generated from it, and the generator was not rerun. Two whole-model
    runs with the flag ran the old code. They were bit-equal and showed no speedup, and a hypothesis was drawn from that before
    the cause was found. A unit test now regenerates the block and compares it with the committed file. Two more rules for a
    builder: a define that no kernel source reads should be an error, and a generator should fail on input it cannot parse
    whole (here a `}  // namespace` comment cut a section short, silently).
20. **A parameter's name does not say what it means** (2026-12-19, lane 2). `gdn_step` has "rows", but they are independent lanes:
    each row has its own state. MTP's verify needs rows that are sequential tokens of one sequence, which production built as a
    separate kernel (`gdn_rows_scan`). Patching `gdn_step` for R rows would have produced a block that compiles and computes the
    wrong thing. A builder's block parameters need their meaning recorded on the card (independent lanes or a sequence), not only
    their count.
21. **A budget guess is not a fit answer** (2026-12-19, lane 4). Section 2 said the route hub's variants together would not fit
    69 KB, from the per-variant sizes; a mock build of the all-variants block measured 65.6 KB, which fits. Each variant's size
    overlaps the others' (the shared code counts once), so the sum of the differences was the wrong model. A builder should
    answer fit questions by building the combination, which the mock cluster does in about two seconds a program.
22. **A generator that reads raw text must see balanced braces in each preprocessor branch** (2026-12-19). `gen_gdn_head.py` finds
    a function's body by counting braces in the source text, ignoring `#ifdef`. A `}` closing a block in both branches of an
    `#ifdef GDN_PACKED` counted twice, so the compute's body was cut short and the mock build failed at the end of the file. Keep
    braces outside conditional branches, or give a builder a real parser.
23. **Measure which RISC bounds a phase before speeding up its inputs** (2026-12-19, NOTES 27). The conv's time spread from 16.5 to
    26.6 µs across zones looked read-bound in 25b; reading every input at once made the reader 5 µs shorter and the conv no shorter,
    because the math RISC's own zone was already 21 µs. Compare the zone on the math RISC with the reader's before choosing.

24. **Once the compute shrinks, the set-up becomes the path** (2026-12-19, NOTES 27). After the packed conv, the heads' conv waited
    4.9 µs for the reader's set-up: a barrier on the norm weights' read and 2,048 one-at-a-time `volatile` stores of the reduce
    scalers, all before the first read of the item was issued. In a fused kernel, issue the item's reads first and do RISC-side
    fills while they are in flight, after whatever the consumer needs first; unroll store loops (their loop overhead dominates).
25. **One DST acquire a tile is a round trip a tile** (2026-12-19). The norms' four-tile steps acquired, computed, committed,
    waited, packed and released once a tile. Putting each step's tiles in DST slots 0 to 3 under one acquire gives the same bits
    (each slot starts zeroed by the previous pack) with a quarter of the synchronization. A builder can batch any run of
    independent single-tile operations up to DST's capacity (four fp32 tiles in half-sync).
26. **The lowest exact fidelity depends only on the operand formats** (2026-12-19, the fidelity probe). bf16 x bfp4 is exact at
    HiFi3; bf16 x bf8 and bf16 x bf16 need HiFi4; LoFi and HiFi2 are never exact here. Measure it once per format pair with a
    bit-equality probe and let the builder choose, rather than one fidelity a kernel.

27. **A data-dependent skip across chips must be decided from data every chip already has** (2026-12-19, the QSA all-kept path).
    Skipping the selection's rounds removes four fabric exchanges, so every chip must skip them together or the exchange counters
    diverge and the next exchange hangs. The position and K are the same on every chip and on both data-movement RISCs, so each
    decides alone; a skip decided from a chip's own scores would need an exchange of its own first.

28. **Count the reads a RISC issues before the consumer can start, not only their bytes** (2026-12-19, NOTES 27; a hypothesis
    until the reader's zones are measured). The heads' conv inputs are about 16 KB, a fraction of a microsecond of DRAM, yet the
    conv waits about 8.5 µs, and the reader issues about 100 small reads one at a time from one RISC first. A builder should cost a block's inputs by reads issued as well as bytes, and prefer
    layouts that make the first consumer's inputs a few whole pages (a packed ring), or spread the issue over both NoCs' RISCs.
29. **Moving work into a wait only pays where that wait exists in the deployed schedule** (2026-12-19, NOTES 27, the gates first).
    Standalone, a head waited about 8 µs for its conv inputs, and computing the gates in that wait shortened an item by 3.1 µs. In the
    fused launch the same item gained 0.4 µs (the whole step 17 µs): there the inputs are mostly in L1 before the compute starts, so
    there was little wait to fill. A builder that reorders a block's steps to fill waits must measure the waits in the schedule the
    block runs in, not in its standalone harness.
30. **A program's identity is a performance property** (2026-12-19, NOTES 27, the launch ring). tt-metal's trace keeps a program's
    binaries in the workers' 70,656-byte kernel-config ring by program id and skips resending them while they are resident. With
    about 64 KB of binaries on the largest core, only one program is ever resident, so a step that alternates between four layer
    programs pays a drain and a resend (16 to 18 µs) at every change. A builder should emit one program for every launch of a
    repeated structure, with the variants as runtime branches and the per-instance data as runtime arguments, and should report the
    largest per-core binary against the config ring: two programs fit only if each stays under half of it.
31. **Lanes stacked on lanes must reach the main branch as a stack** (2026-12-19). Four lanes were each built on the previous lane;
    cherry-picking them one at a time onto a main branch that had moved (another lever landed in the same plumbing lines) made the
    second conflict and starved the rest. Rebuilding them in order on the main branch's head applied cleanly. Shared plumbing (one
    parameter list threaded through four files a switch) is what conflicts; a builder that generates that plumbing from one
    table of switches would remove the conflicts altogether.
32. **The device profiler's zone hash includes the file path** (2026-12-19). A zone is keyed by a 16-bit hash of its name, file and
    line, and the file path includes the worktree's directory, so a phase run can fail with "source location hashes are colliding"
    in one worktree and not another. Profile from a worktree whose path is known to be clean, and do not let a profiler failure
    decide whether a lever is kept.
33. **A probe must build its tensors with the deployed memory configs** (2026-12-19, the fast reads). The stateful conv reads
    took every input's DRAM bank offsets from the projection. The block probe passed bit for bit because it put the projection in
    DRAM; the decode step keeps it in L1, so the whole-model run refused the switch. A builder's probe should take each tensor's
    memory config from the schedule it serves (or test every config the schedule can give), and a kernel that assumes a layout
    should state which tensors the assumption covers.
34. **A queue that waits must check its own preconditions again when it starts** (2026-12-19). A waiting queue was killed and
    restarted to change what it waited for, but it had already seen its trigger and cherry-picked its commit. The restarted queue
    still worked, because it checks the branch's log before picking. Every step a queue takes should be idempotent in that way.
35. **Remove a write that no reader needs instead of speeding it up** (2026-12-19, `--skip-rout`). The route hub wrote each layer's
    residual to DRAM and waited for it on the critical path (about 5 µs), although the next launch reads the hub's own L1 copy and
    only three readers (the host while observing, the PLE after layer 0, the mixer after layer 47) use the DRAM copy. The hub
    already skipped the write for an address of 0, so the change was host-only. A builder that knows each tensor's readers can
    drop such writes on its own.
36. **A refactor must test every argument list it touches, not only the one it was for** (2026-12-19, stage A). Factoring a
    streamer's work lists out of `pieces` named its per-core counts after the hub's DONE counts, which the same function read again
    after the loop. The new test decoded the streamers' arguments and passed; the hub's arguments were wrong on every launch. A
    builder should check each kernel's runtime-argument layout against what the kernel reads (a decoder per kernel, run in the CPU
    tests), and a host function that builds several kernels' arguments should keep each kernel's names apart.

37. **Every user of a shared circular buffer must reserve the same size, or sizes that never straddle its end** (2026-12-19,
    the paired l2 norms). The packer and unpacker address the tiles of one reservation (or one wait) from its first page and do not
    wrap inside it. The paired norms reserved 2 x 4 pages of two buffers the gated norm takes 4 at a time, and 2 pages of a buffer
    `gate_scalars` takes 1 at a time; from a core's second item on, the 8-page reservation started at page 4 of 8 and its second
    half landed in the next buffer's L1. Nothing failed to compile, no assertion fired, the first item was right, and the variant
    whose overflow hit dead pages looked like a rounding difference. A builder can check this statically: for each CB, collect the
    reserve, push, wait and pop sizes of every block that touches it (aliases included, such as `CB_NRMW = CB_SQ`) and refuse a
    CB whose users' sizes differ, unless the CB's pages are a multiple of the largest and every user's sizes per item sum to a
    multiple of it. Each block card's CB list should carry those sizes.
38. **A layer timed alone is not its share of the step** (2026-12-19, stage B). With one program for every layer, each layer
    timed alone got 6 to 13 µs slower, yet the step fell by 552 µs: the alone timing repeats one layer and so loses the overlap of
    one launch's dispatch with the previous launch's tail that the step has. Judge a schedule change by the step's own time.
39. **Today's DRAM-sharded matmuls reload their fp32 partial sums through srcA** (2026-12-19, LM head; to be confirmed on the
    chips by `persist-lmblockq`). With fp32 DST and no packer L1 accumulation, `bmm_large_block_zm_fused_bias_activation` packs
    each K block's sums to an fp32 partials buffer and copies them back at the next block. The 1D and 2D mcast factories mark that
    buffer `UnpackToDestFp32`, so their reload is exact and their result is a straight fp32 sum over K; the DRAM-sharded factory
    does not, so each reload passes through srcA and is rounded to TF32 (10 mantissa bits; the 2D factory's own comment says so),
    once every `in0_block_w` K tiles. A fused matvec that must match a DRAM-sharded linear bit for bit replays its blocks (the LM
    head's `block_w`); one that must match a 1D or 2D mcast linear sums straight through. **Reusable**: a builder's matvec takes
    the reference's K block and reload kind as parameters, read from the reference's program config, not assumed.
40. **Before adding cores to a phase, check that it is compute-bound** (2026-12-19, the LoFi run). The fixed weights' matmuls at
    LoFi (a quarter of HiFi4's passes) moved the step by 231 µs and the next projection's phase by 3 µs of 26, where 16 µs of
    HiFi4 compute was assumed. A lower-fidelity build is a cheap, measurement-only test of a phase's bound: if the phase does
    not shrink, more cores will not shrink it either; it waits on its data.
41. **A 1x32 tile does not survive a trip through srcA's datacopy** (2026-12-19, LM head; `persist-lmblock2q`). The K-block
    replay packed each block's fp32 sums to a 1x32 tile and copied them back with `copy_tile`. On the chips, values 0 to 15 of
    every output tile came out bit-equal to today's and values 16 to 31 wrong: the unpacker writes a 1x32 tile's two faces to
    adjacent srcA rows, while the A-to-DST datacopy moves 16-row faces (`MOV_8_ROWS` twice a face), so face 1 is read from stale
    rows. Tiny tiles are fine as a matmul's in0 (srcB) and as a pack target, not as a datacopy source. When what a round trip does
    to the data is known (here: srcA keeps TF32, so the low 13 mantissa bits go), do it in DST with the SFPU instead: exact for
    both faces, and cheaper. **Reusable**: a builder must not route tiny tiles through `copy_tile`; a lane's first chip check
    should compare per lane of a tile, since a half-right tile hides in summary statistics (the rms here was NaN, the token 0/51).

42. **A phase's bound is read from stamps on the cores that run it, not from the hub** (2026-12-19, `persist-fstamp2q`). The hub
    saw the next projection's phase take 26 µs and its weights' bytes fit a bank's bandwidth for that time, so it was read as
    DRAM-bound; depth 2 and 3 on the weight stream changed nothing, and LoFi moved it 3 µs, which ruled out the math passes.
    Stamps on the streamers (each chunk's issue and landing, each phase's GO and DONE) showed all but two chunks resident before
    GO and 42 ns a K tile on the ten cores with four output tiles: the bound is tiles a core (unpack and call overhead), which
    neither bandwidth nor fidelity touches. **Reusable**: a builder's phase report needs, per core, bytes landed before GO, the
    last landing, and tiles multiplied; with output tiles atomic (one core's whole sum over K, to keep the bits), a compute-bound
    phase shrinks only by dealing its tiles over more cores, so the plan should deal each phase over every core idle at that time.
43. **A generator anchor that includes a line another test edits turns that test's expected error into an anchor miss**
    (2026-12-19, the lead step). Anchor insertions on lines nothing else rewrites.

44. **Two blocks that compute the same quantity are not interchangeable bit for bit until that has been checked bit for bit**
    (2026-12-19, the lead launches; `persist-leadq`, 7.087 ms and not bit-equal). The tail read was introduced against today's
    read with a tolerance check (`bench.compare`: correlation, relative rms), and the reference run has had tail reads for layers 2
    to 47 and today's read for layers 0 and 1 ever since. Moving layers 0 and 1 onto the tail's arithmetic therefore changed the
    bits: at the least the injection, which a tail step keeps as FP32 and today's read hands on as a BF16 tensor. **Reusable**: a
    block's card should say against what it is bit-equal (which reference block, which rounding at each output), and a builder
    should treat "same quantity, tolerance-checked" as a different numeric contract from "same bits".
45. **Count a core's dispatch against what it saves** (2026-12-19, helper cores). 40 more cores in every launch took 7.9 µs off a
    GDN launch's phases, and the step gained about 2.3 µs a launch less than that predicted. Each core's runtime arguments are
    written per RISC before every launch, resident binaries or not, so dispatch is one candidate (at most 57 ns a core a launch by
    this difference); the QSA launches not gaining and the last layer's launch losing 7.7 µs alone are others (NOTES section 27,
    "The helpers' gap, re-read"). Measure a core's dispatch directly before designing around it. A phase needs enough cores to reach its tile bound and no more (65 cores hold the fused
    projection at two tiles a core; the 15 beyond that only serve the output projection's 1.4 µs).
46. **Check a speculation's hit rate before designing it** (2026-12-19, considered and set aside). Reading a layer's routed experts
    ahead, while DRAM is idle before the router's ids, needs them guessed: the previous token's ten experts of the same layer hit
    3.0 of 10 on average over six captured layers (2.2 to 4.3), the last two tokens' 17 candidates 3.7, the last three's 23
    candidates 4.3. At 30 % the experts' 12.6 µs of DRAM time shrinks by about 4 µs for a second expert ring on every streamer
    and twice the DRAM traffic, so it was not built.

47. **A reading of stamps is a hypothesis until the run that isolates it** (2026-12-19, the exchanges). Per-chip stamps showed
    one direction of each fabric link about 1.3 µs slow. Two readings each explained every number: a router that sends one
    direction and receives the other, and the routers' idle context switches to base firmware (read from tt-metal's source).
    Each had a switch that isolates it (the backward senders on the second link; tt-metal's single-erisc mode), each was one
    10-minute run, and both were wrong: 11 µs, and 133 µs slower. **Reusable**: a cross-chip exchange on this fabric costs
    about 2 to 3.8 µs whatever its size up to a packet, so a builder should count exchanges on the serial chain first and bytes
    second, and should not plan on tuning the transport from the kernels.

48. **A lever that lives in one launch path must be checked on every path that launches** (2026-12-19, helper cores at 8K). The
    helpers were validated at 51 tokens, bit-equal, and adopted; the 8K run then stopped at once, because its 8,192-token prefix
    launches a QSA layer's route alone through the op's older program, which has no helpers. The guard that said so cost one
    queue slot; without it the launch would have run with a third of each projection's tiles never computed. **Reusable**: a
    builder should have one program builder for every launch shape (here: fused GDN, fused QSA, lead, route only), and a
    feature that changes the plan should refuse, loudly, any builder that does not know it.

49. **The packer rounds fp32 to bf16 to nearest, a tie away from zero; the unpacker cuts fp32 to TF32 by truncation**
    (2026-12-19; three block probes of the GDN heads' norms). A step that packs to a bf16 buffer and unpacks it only to round can
    round in DST instead, with the SFPU: half a bf16 step added to the magnitude and the low 16 bits cleared
    (`(bits + 0x8000) & 0xFFFF0000`). The round to nearest even (tt-metal's `float32_to_bf16_rne`) is wrong on ties only, and
    ties are common wherever the value is a product or sum of bf16 values (a square has 16 significant bits, so the dropped half
    is often exactly a half): that variant failed by one bf16 step in a few elements; truncation failed in half of them; the
    tie-away form is bit-equal at X = 1 and 2. For srcA the rule is the other one: an fp32 value unpacked into srcA keeps its top
    bits (TF32, e8m10) by truncation, which the LM head's K-block replay uses. **Reusable**: a builder can then drop a pack and
    an unpack wherever the next step is an SFPU step or a pack to fp32; it cannot where the next step is an FPU step, which
    takes its operands from the unpacker.

50. **Time a multi-core block's cores apart, by role** (2026-12-19, the GDN head). The head's median timeline over all its cores
    hid that its two cores ran 1.9 µs apart and that the later one, the sender, set the head's time: its gates' tiles were pushed
    after its whole issue loop although they were the first reads out. A builder's profile of a block with roles should report
    each role's chain, and name which role's last step the next block waits for.
51. **An SFPU step on a tile of one scalar is 32 iterations for one value** (2026-12-19, the head's decay gate: 4.6 µs, of which
    3.4 went). When every element of a step's inputs is the same scalar (a broadcast from one element, or a constant tile), run
    the step on one or two SFPU vectors and store the first vector over the others in DST (one SFPLOAD and 31 SFPSTOREs under
    `VectorMode::RC_custom`): bit-equal to the whole-tile step, and exact for fp32, which a broadcast through the unpacker is
    not (the source registers keep 19 bits). **Reusable**: a builder can mark a value as "scalar in a tile" and emit this form.
52. **Large reads issued early by one core queue ahead of another core's small urgent reads** (2026-12-19, 50 µs a step). The
    DRAM banks serve requests in arrival order across requesters: a head's receiver core issued 32 KB of state reads at its
    start, and every sender's 64-byte conv reads, issued over the next 3 µs, waited behind 384 KB a chip. Issue a block's reads
    in the order its chain needs them *across its cores*, not per core: the state is needed two phases after the conv.
53. **Push a dependent step's inputs when they land, not when the issue loop ends** (2026-12-19). A reader that issues a long
    run of reads can poll an earlier group's transaction id between issues (a status-register read, no NoC command) and push
    that group as soon as it is in; and it can fill constant buffers in pieces inside a wait instead of after it. Neither
    changes any byte.

54. **Confirm a bound inside the whole step before building on it** (2026-12-19, the slot mirrors: built, bit-equal, 0 µs).
    A block's standalone timeline named the conv's inputs as its first bound; inside the step the same block gained nothing
    from getting them 1.4 µs sooner. A standalone run differs from the step in where its inputs live, what else holds the
    DRAM, and what it hands off to. Give every block's kernel the profiler's zones in the program it ships in (the unified
    kernels were built without the zones define), and take the block's timeline there first.
55. **Semaphore ids are a per-core budget of 16, and a multicast's reach is the real constraint** (2026-12-19). Declare a
    counter where it is waited on; a remote increment needs no slot on the sender. One global numbering made a program look
    full at 16 names while no core used more than 10. A builder should allocate ids per core set, and check every multicast
    semaphore write's rectangle for other uses of its id (`b1/registry.py` does both).

56. **A DRAM read's L1 destination must sit at the source's offset within 64 bytes** (2026-12-19, Blackhole; the device
    position's first run). A 4-byte read from the start of a DRAM page into an L1 word at offset 16 of a 64-byte line did not
    land where the code read it, and nothing failed: the kernel used a stale word. A builder should allocate every DRAM-read
    landing slot 64-byte aligned (or at the source's offset modulo 64) and check it, as it checks NoC write alignment.
57. **Choose a block's mode by an argument value when the program must stay one** (2026-12-19, the device position). A define
    would make a second program; a sentinel value in an existing runtime word (the hub's tail-block word = 0xFFFFFFFF, bit 31
    of a streamer's rows word) keeps the binaries and the argument counts identical, so both modes run in one loaded program and
    can be compared within it.

## 7. Off-chip tools that exist

- **Mock cluster**: `TT_METAL_MOCK_CLUSTER_DESC_PATH=$PD/mock/qb2_11x10.yaml` with `bin/nodev` (no device, no network) builds and
  enqueues programs without the chips (`windows/mock.fish`). It catches compile errors, argument and descriptor mismatches, and gives
  code sizes. It does not catch hangs, races or numerics. **Use a separate `TT_METAL_CACHE`** (for example `$PD/jit-cache-mock`):
  the default cache is the one the chip runs build into.
- **Unit tests**: `persistent/test_persistent.py` (21 test functions, 49 cases, 8 s). They need the mock cluster's description set
  as `windows/mock.fish` sets it; without it they fail with "No chips detected".
- **References**: the float64 checks in `bench.compare`, the captured inputs (`captures-attn/`, `captures-full/oracle.npz`), and the
  reference arrays of earlier runs (`runs/full-qsa51c-*/hybrid.npz` and the 8K set).
- **Hang diagnosis**: `tools/tt-triage.py --run=dump_callstacks --llm-output-path=...` on the live hang, before the board reset.
- **A kernel alone on the mock** (`tmp/stream_mock.py`, 2026-12-19): one compute kernel on one core with dummy buffers and named
  arguments, the program on every coordinate of the mock's 1 x 4 mesh (a program on fewer coordinates crashes the mock's enqueue), and
  two dummy io tensors (`generic_op` needs two). A compile check for a block's TRISC code without building its op's whole program.
- **The fidelity probe** (`tmp/fidelity_probe.py`): ttnn.matmul at each fidelity against HiFi4, bit for bit, per weight format.

## 8. What extraction would look like

1. Move `builder.py`, `block_common.hpp` and `handoff.hpp` into a shared package; give every block a machine-readable interface
   card (the fields of section 3) beside its header.
2. A program composer that takes blocks and core roles, assigns buffer and semaphore ids from one registry, and checks the budgets of
   section 2 (code size from a mock build, L1, ids, fabric links) before anything runs.
3. Lints that would have caught this spike's bugs: one acknowledger and one producer per buffer (lesson 1), every block drains its
   buffers (lesson 2), prefixed defines (lesson 3), acknowledged writes before a signal to a core that reads them (lesson 4), one
   buffer size per range (lesson 7), multicast targets against the id registry (lesson 9).
4. The schedule stays model code. What the composer gives it is the op's `program(parts, ids)` and the checks.

## 9. Plan: the remaining work, on-chip and off-chip

Written 2026-12-19 01:00Z at the user's request; nothing in this section has been started.

### 9.1 The constraint

The chips are one serial resource: one job holds all four, a 51-token run takes about 10 minutes, an 8K run about 32, and a hang costs
its timeout plus a reset. Everything else can run in parallel: writing code, CPU references, unit tests, and mock builds under
`nodev`. So the plan keeps the chips on one critical path and has each parallel task deliver something that needs as little chip time
as possible: code that already builds on the mock cluster, a CPU reference, and a probe script ready to run (like `gdn_probe2.py`).

### 9.2 The items

**GDN fold, done; the GDN head split, next.** the owner's "GDN fold" was the one-launch-per-layer work, finished in 24b (every
layer one launch, 10.215 ms). The **head split** is the next chip work, approved on 2026-12-19 01:31Z: the route hub waits 70.8 µs for
the twelve heads in each of the 36 GDN layers, about 2.55 ms of the 10.2 ms step, all of it on the critical path. Each head's step
would split over several cores, for example 4 a head on 48 of the 56 idle cores, by value columns of the state (each core keeps 32
of the 128 columns, so the state reads split too), with a cross-core sum for the gated RMSNorm, inside `gdn_route`. Perfect scaling
would save about 1.7 ms a step; it will be less, because the heads' DRAM reads are a third of the 70.8 µs and the cross-core sum adds
an exchange. Estimate, not measured.
- Off-chip: the split's design; a CPU reference of the split recurrence and its tolerance against gdn_step (the norm's sum order
  changes, so it will not be bit-equal); the generator change or a hand-written block; the pieces; mock builds for code size (the
  block is 58 KB today and must shrink, not grow, per core).
- On-chip: a two-step probe against gdn_step with a tolerance, then full runs at 51 tokens and 8K, then A3. About 4 to 6 runs.
- Chip-bound, so it is the main lane's work.

**Stage 3** (one program across the 48 layers):
- Off-chip, and parallel to the head split:
  - the route hub and the QSA hub as blocks (generator or hand port, defines to runtime branches), with mock builds to see whether
    the variants fit in 69 KB;
  - the layer table: a DRAM page a layer, its packer in Python with a CPU round-trip test, and `Args` reading from an L1 page;
  - the semaphore registry (one id is left today) and the lints of section 8;
  - the cross-layer weight plan (pure Python on `fixed_plan` and its relatives, CPU-testable).
- On-chip: every integration step (each hub block bit-equal to the kernels it replaces, then the loaded program on 2, 4, then 48
  layers). Many runs; it follows the head split on the chips.

**Five-row MTP** (an MTP-4 verify pass decodes 5 rows a step):
- Off-chip: multi-row `GdnHead` (gdn_step already has lanes; the schedule refuses more than one row today); the 5-row route as a
  `RouteStreamer` variant (the 8r work is in the old `fl_*` kernels); the MTP draft layer's composition from existing blocks; the
  verify and commit logic and the GDN state's snapshot and restore (not in the design yet), with a CPU reference of acceptance; mock
  builds.
- On-chip: probes and timing. Needs the 5-row decision of `spike-report.md` (next step 1) to stand.

**LM head** (runs today's code, part of the 2.6 ms outside the layers):
- Off-chip: an LM-head block: the final norm, the vocabulary matvec streamed through the same F-stream structure as
  `RouteStreamer`, and an argmax (or top-k) merged across chips on a hub; the vocabulary's split over streamers and chips; a numpy
  reference against today's logits from a saved run; a probe script; mock builds.
- On-chip: one probe, one full run. It does not touch the files the head split or stage 3 change.

**Serving integration**:
- Off-chip: read the production server's decode path (its position-generic traced step, prefill, the runner's probes); write the
  integration design: the position as a runtime value instead of a value baked into the trace (section 21), the handoff from today's
  prefill (KV cache and GDN state into the persistent layout), hang handling without a board reset in service; an adapter skeleton
  with CPU tests of the state conversion. No server is started.
- On-chip: A1 on the corpus and A3 through a test build of the server, which needs the chips for hours. It comes last, and the 256K
  production server stays down throughout.

### 9.3 Lanes

| Lane | Who | Work | Files it owns | Chip time |
|---|---|---|---|---|
| 0 | main thread | 8K and A3 of the best build, the GDN head split, then stage 3 integration; reviews and deploys every other lane's work | `route_streamer.hpp`, `gdn_head` generator, hub kernels, `oneshot.py`, `gdn_route.py`, `full.py` | all of it |
| 1 | subagent | LM-head block, op, reference, probe | new files: `b1/LM_HEAD.md`, `b1/unified_kernels/lm_head*.hpp`, `b1/fused_ops/lm_head/`, `lm_head.py`, `test_lm_head.py`, `b1/probes/` | none until review |
| 2 | subagent, after the head-split design | five-row MTP: multi-row GdnHead and RouteStreamer variants **as proposals**, the verify and commit logic, the state snapshot design | new files only; changes to shared blocks come back as patches for lane 0 | none until review |
| 3 | subagent | serving integration survey, design and adapter skeleton | new files: `SERVING.md`, the `serving/` package and its CPU tests; production's `/data/flash-next` read only | none |
| 4 | subagent, after the head-split design | stage 3's off-chip pieces: hub blocks by generator, the layer table, the id registry and lints | new files; the hub blocks replace the kernels only when lane 0 deploys them | none until review |

Rules for the subagents:
- No device access: everything they run on the box goes through `bin/nodev`, with `TT_METAL_CACHE` set to a cache of their own.
- No edits to files another lane owns, and nothing deployed into the tree the chip runs use. They work in a separate checkout on the
  box: a git worktree of `perf/persistent-decode`, with R's untracked `runtime/` (the RISC-V toolchain) and build outputs linked in.
  Lane 0 sets it up and proves it with one mock build before any lane starts; lane 0 reviews, deploys and runs.
- Everything a lane runs on the box goes through `bin/offchip LANE CMD...`, which sources the lane's environment, runs CMD under
  `nice -n 19 ionice -c3` and inside `bin/nodev`. The host's CPU is shared with the chip job, so lane 0 compares any timing run that
  overlapped a lane's build against a repeat or an earlier run of the same build.
- Each delivers: the code, a mock build log with code sizes, the CPU reference or unit tests, a probe script, and a short interface
  card for this file.
- Nothing is pushed; commits stay local.

### 9.4 Tooling for the lanes (set up 2026-12-19 01:40Z)

- `$PD/bin/wt-setup LANE` makes `$PD/wt/LANE`, a git worktree on local branch `offchip/LANE` from the spike's current commit. It
  links in what the clone does not track and the kernels' compile needs: the three submodules, `runtime/` (the RISC-V toolchain),
  `build_persistent/` (and `build`), `tt_metal/llrt/hal/generated/`, `tt_metal/pre-compiled/` and `ttnn/_ttnn.so`. It
  writes `$PD/wt/LANE.env.fish`: the checkout as `TT_METAL_HOME` and on `PYTHONPATH`, its own `TT_METAL_CACHE` (`$PD/jit-cache-LANE`),
  its own ttnn cache and scratch, and the mock cluster's description.
- `$PD/bin/offchip LANE CMD...` runs CMD in that checkout and environment, at the lowest CPU and IO priority, with the devices and
  the network hidden. `py` as the first word is the project's Python (without `-I`, which would drop the lane's `PYTHONPATH`).
- `git status` in a worktree shows the three submodules as typechanged (they are symlinks); a lane stages its own files by path only.
- Proven on `lm-head`: the unit tests (49 passed) and a mock build of the route launch (`oneshot --mode self --layers 2`, 12 s), whose
  objects record the worktree's kernel sources, in the lane's own cache.

### 9.5 Order

1. **Started 2026-12-19 01:40Z** (the owner's go-ahead): lane 0 runs the best build at 8K and through A3 (queue `persist-fuse-i`),
   then designs and builds the GDN head split. Lanes 1 (`wt/lm-head`) and 3 (`wt/serving`) run as subagents, since they touch nothing
   lane 0 changes.
2. When lane 0's head-split design is settled: lane 2 (it changes `GdnHead` too) and lane 4 (it ports the hubs lane 0 is editing).
3. Chip slots between lane 0's runs go to the other lanes' probes, a few minutes each.
4. Serving integration's on-chip work comes last, after stage 3.

Progress, 2026-12-19 02:10Z: the best build at 8K is bit-equal to the earlier 8K build on all 1,926 arrays, at 10.505 ms a step
(NOTES 24c); A3 is byte-identical to the earlier builds' (02:22Z). The head split is designed and built off-chip (NOTES 25a; commit `299ae989eb` on `offchip/headsplit`),
with its chip probe written and queued after A3. Lanes 2 and 4 have not started: The owner's go-ahead covered lanes 1 and 3.

**Lane 1 done** (02:17Z; commit `92de76d603` on `offchip/lm-head`, 14 new files, nothing else changed; 15 CPU tests pass, rerun by
lane 0; cards 3.7 and 3.8). Its finding on today's LM head: today's logits differ from the exact float64 matvec of the same bf8
weights by 0.75 to 0.92 % rms, and only 11 to 19 % of the bf16 logits equal the exactly rounded value. The gap is HiFi2's
truncation of the activation, not the data (the lane's bf8 decoder is bit-exact with ttnn's). Bit-equality with today therefore
needs today's fidelity and summation order. Its chip probe waits for a chip slot.

**Lane 3 done** (02:09Z; commit `924283705d` on `offchip/serving`, 13 new files, nothing else changed; 148 CPU tests pass, rerun
by lane 0). `persistent/SERVING.md` is the design: where the hooks attach in the server's generic body, the state handoff with
exact byte counts, a hang policy (step watchdog, `/health` 503, bounded mesh close, exit 1), a position-generic step (the QSA hub
reads the position from the device's own scalar, since a trace bakes runtime arguments in), and a staged plan for the chips.
`persistent/serving/` is the adapter skeleton: a numpy backend for the tests and a chip backend that raises `ChipRequired`. Two
proposed patches to production code are under `serving/proposals/` and are not applied. Checked by lane 0: `generic_op` hashes
the runtime arguments' count, not their values (`generic_op_device_operation.cpp:53-68`), so an untraced launch at a new position
reuses the cached program.

**Lanes 2 and 4 started** (03:27Z; the owner's "Start both lanes", relayed and checked). Their worktrees branch from the main
branch's `634413370d` with the GdnHead regeneration fix (`28dbdc1307`) cherry-picked on top, so both see the current block:
`wt/mtp` on `offchip/mtp` at `1199b4ffcf`, and `wt/hubs` on `offchip/hubs` at `c7c15552c3`. Each was proven before its lane
started: 55 unit tests pass, and a mock build compiled 65 kernels. Lane 2's brief: the design `b1/MTP5.md`, the rollback of the
GDN state, conv state and KV rows, a per-token projection with today's numbers, the multi-row GdnHead and five-row RouteStreamer
as patches, and the verify-and-commit logic with CPU tests. Lane 4's brief, in this order: the hubs as generated blocks with the
fit question answered by mock builds (do the route hub's variants fit 69 KB a core as runtime branches?), the registry and lints,
the layer table, a probe, and the cross-layer weight plan. Their mock builds share the host's CPU with chip runs from 03:27Z on.
Any timing from a run that overlapped them (the X = 2 build at 8K, and later runs) is compared with an earlier run or a repeat
before it counts.

**Lane 2 done** (04:00Z; commit `1cbd6694c2` on `offchip/mtp`, 12 new files, nothing else changed; 214 CPU tests pass and the patch
applies at the main branch's head, both rechecked by lane 0; cards 3.9 and 3.10; lesson 20). `b1/MTP5.md` is the design:
- **GDN verify rows** as a block generated from production's `gdn_rows_scan` (not from `gdn_step`, whose rows are lanes), and the
  rollback as a separate copy launch (`GdnCommit`). QSA and the MTP layer's KV need no rollback: the next pass rewrites by position
  and causal masks hide stale rows, production's rule. The MTP draft layer is composed from existing blocks and lane 1's LM head.
- **Not delivered: the five-row `RouteStreamer`.** The `mr_*` kernels cover only MoE + GR, without the route launch's `pre`, `tail`,
  ring, hold and stride phases, so a generated block would compile but could not run in `gdn_route`. It needs phase-by-phase chip
  work; its time at 2, 3 and 5 rows is already measured in the 8r harness, so the projection does not wait for it.
- **Projection, estimated** (inputs measured where marked in `mtp5.py`, among them the 10.159 ms step and the 8r times; the LM head,
  the five-row GDN wait, QSA growth and acceptance by position are estimates): per token against one row a step, R = 2 is 1.22x
  ahead greedy (1.18x sampled), R = 3 1.20x (1.13x), R = 4 1.11x (1.03x), **R = 5 1.02x greedy and 0.93x sampled, about break-even
  and a loss**. Five rows do worse here than in production because drafting grows about 0.62 ms a draft step while the persistent
  verify is 3.2 times smaller than production's. The lane's order of measurements to decide: production's acceptance at each draft
  position, `GdnRowsHead` in the route launch at R = 2, 3 and 5, one persistent draft step with the LM head, then five-row MoE + GR
  inside a route launch.
- **Open**: QSA's compressed rows or raw-key history may need a commit beyond the position rewrite (not traced); the 48 head cores at
  4 a head make 48 core ranges (lesson 18); where each layer's projection is kept for the conv commit (9.1 MiB a device); sampled
  acceptance on the device or via the host.

**Lane 4 done** (04:13Z; commit `05413201f8` on `offchip/hubs`, 17 new files, nothing else changed; 78 CPU tests pass, the patch
applies at the main branch's head, and the all-variants size matches the mock log, all rechecked by lane 0; cards 3.11 and 3.12).
`b1/STAGE3.md` is the design. Findings:
- **The route hub fits one core with every variant: 65.6 KB of 69** (mock builds of every variant). Margin 5.0 KB, before the
  layer table's code and the configuration words; so stage 3 keeps one route hub core, and code added to it later must be measured.
- **The layer table is required, not optional**: a kernel takes at most 341 runtime-argument words, and the route hub needs 17 a
  layer. Layout: a DRAM page a layer, a 64 B section per core and RISC; each core's NCRISC fetches layer l + 1 into the other of two
  L1 slots while layer l runs. `Args` reading from that page is a patch to `block_common.hpp` (`b1/proposals/args_l1_page.patch`,
  not yet compiled).
- **The registry assigns ids per core**, so ids whose semaphores never reach the same cores can share a number: the head split's
  gather and the LM head's DONE can both be 15. In the stage-3 assignment no core needs more than 11 ids.
- **Cross-layer plan**: 729,440 weight tiles, each streamed exactly once; strips of 16,960 to 20,640 tiles a streamer; banks 0 and 1
  hold about 102k tiles, the other six about 87.6k.
- **Not done**: no chip runs (probe written); only hub-only programs mock-built (whole programs need the weights); `RouteStreamer`'s
  run-time `pre`, tail and GO stride, and the heads' wait on the running projection count, are designed but not written as patches;
  the compute RISC's layer-table section; **per-token arguments** (the QSA position, block completion, tail rows, the streamers' row
  plans change every token, so they need a host-written token page or a position counter on the device; lane 3's design reads the
  position from a device scalar).

**All four lanes merged** (05:25Z) into `perf/persistent-decode`: `08cf33f551` (lane 1), `c77fe43bd6` (lane 3), `92bc7ab649` (lane 2),
`dffdbbe94e` (lane 4). The merges add 56 files and change none; all 400 CPU tests pass on the merged tree (55 + 15 + 159 + 23 + 148).
Nothing they add is on the chip path yet: each block replaces or joins a launch only after its chip probe passes. **Milestone**
(NOTES 26): the GDN heads, 9.907 ms a step at 51 tokens and 10.197 ms at 8K.

**Lane 5 done** (07:05Z; commit `9a97494fab` on `offchip/roofline`, 3 new files; 19 CPU tests pass, rechecked by lane 0):
`persistent/roofline.py` counts every byte a step reads per chip from the code and the checkpoint's shapes, gives the DRAM floor
(3.20 ms at 512 GB/s, 3.56 ms at 460) and the practical optimum (4.51 ms as built), and its `gap RUN_DIR` ranks today's time
against both from any run directory (absolute paths under `bin/offchip`). Reusable for a builder: a roofline per launch class from
the plan functions, so a schedule can be scored before it runs.
