# The LM head as a B1 block and fused op

This note describes the LM head of the persistent decode in tt-metal's DeepSeek B1 block format: what the model does today, the
two blocks and the fused op that replace it, what they cost on a core, what they write, and how they plug into Flash-Next's
schedule. It also lists, at the end, every number that is an estimate rather than a measurement. All sizes are in KiB (1,024
bytes) unless they are given in bytes.

The work lives in these files (all under `models/demos/blackhole/qwen38_flash_next/persistent/`):

| File | What it is |
|---|---|
| `b1/unified_kernels/lm_head_streamer.hpp` | The `LmHeadStreamer` block: a streamer core's share of the vocabulary matvec |
| `b1/unified_kernels/lm_head_hub.hpp` | The `LmHeadHub` block: the feed, the DONE count, the top-k merge and the cross-chip exchange |
| `b1/fused_ops/lm_head/op.py`, `kernels/` | The fused op: `ids()`, `parts()`, `check()`, `program()`, and the two unified kernels |
| `b1/fused_ops/lm_head/reference.py` | What the op computes, in numpy: the split, the per-core partial results, the top-k merge, the output rows |
| `test_lm_head.py` | CPU unit tests (15), run through `bin/offchip` |
| `lm_head.py` | The schedule stub that would install the op in the harness (not wired into `full.py`) |
| `b1/probes/lm_build.py`, `lm_mock.fish` | The mock build: compiles the op in every mode and reports code size and L1 |
| `b1/probes/lm_probe.py`, `lm_probe.fish` | The chip probe: the op against today's LM head on the four chips (written, not run) |

## 1. Today's LM head

### The code path

The decode step reaches the LM head at the end of `forward_decode` in `ttnn/model.py`. Line 1994 runs the terminal mixer
(`hidden = self.final_mixer(residual)`), line 2003 runs the LM head (`logits = self.model_io.lm_head(hidden)`), and lines 2009
and 2012 resolve the greedy token (`self.model_io.lm_head.greedy_token(logits)`) when the caller asks for one.

There is no standalone final norm. The checkpoint's final norm weights are listed in `FORBIDDEN_STANDALONE_NORMS`
(`ttnn/embedding.py:112`) and refused at load. The model's "final norm" is the terminal hyper-connection mixer,
`Qwen38TTNNFinalMixer.__call__` (`ttnn/final_mixer.py:372`). It takes the four-branch residual ([1, 1, 1, 4 x 640] a chip),
computes an RMS norm over it with its statistics gathered across the chips, scales it, runs the small down projection
(10240 to 320, all-reduced), a SiLU, the up projection (320 to 10240) and a sigmoid gate, and sums the four branches. Its output
is the LM head's input: BF16 [1, 1, 1, 640] a chip, sharded on the hidden dimension. It has the same shape as the route hub's GR
read, which is why stage 3 can run it as the last layer's route tail (section 5). This op leaves the mixer as it is.

`Qwen38TTNNLMHead` (`ttnn/embedding.py:1941`) does the rest. Its `__call__` (lines 2038 to 2086) does the following:

1. It gathers the hidden state over the four chips with `ttnn.all_gather(dim=3)` into a replicated BF16 [1, 1, 1, 2560] tensor
   in DRAM.
2. It moves that tensor into width-sharded L1 over 40 cores (`hidden_act_memory_config`).
3. It runs eight `ttnn.linear` calls, one a weight chunk, with DRAM-sharded program configurations
   (`decode_matmul.dram_sharded_matmul_configs`, `num_cores=40`, two readers a bank by default). The compute configuration is
   the weight format's fidelity (HiFi2 for bf8), with fp32 accumulation in DST and no packer L1 accumulation.
4. It moves each chunk's BF16 output to DRAM and concatenates the eight outputs into the chip's logits row.

The result is a `Qwen38ShardedLogits`: a BF16 TILE [1, 1, 1, 62080] tensor a chip, in DRAM, interleaved, marked as sharded on
dimension 3 over the mesh, with chip `d` holding the vocabulary ids `[62080 d, 62080 (d + 1))`.

### The weights

`Qwen38TTNNModelIOWeights.from_checkpoint` (`ttnn/embedding.py:1301`) builds the weights from `lm_head.weight` (BF16
[248320, 2560] in the checkpoint). Each chip's 62,080 rows are cut into eight chunks of `LM_HEAD_CHUNK_COLUMNS = (8192,) x 5 +
(7040,) x 3` (`embedding.py:135`); line 1359 slices each chip's rows from its own vocabulary range. Each chunk is transposed to
[1, 1, 2560, width] and stored in the dense weight format, which is bf8 by default (`DEFAULT_DENSE_DTYPE_NAME = "bf8"`,
`decode_matmul.py:98`). The harness's chain cache holds them as `lm-head-chunk-dram-sharded-bf8b-*.tensorbin`.

On the device each chunk is DRAM width-sharded over the eight banks (`dram_sharded_weight_memory_config`, `decode_matmul.py:433`).
A bank's shard holds all 2,560 rows of `bank_tiles` columns of tiles (`decode_matmul.py:423`): 32 tiles for the 8,192-column chunks
and 28 for the 7,040-column chunks, with one or two readers a bank alike. The last bank of a 7,040-column chunk holds 24 real tile
columns and 4 of padding. A chip streams 1,940 tile columns x 80 tile rows = 155,200 bf8 tiles, 168.9 MB, each step.

### Greedy token and sampling candidates

`greedy_token` (`embedding.py:2479`) runs `greedy_candidates` (line 2121: each chip's argmax over its BF16 logits) and
`resolve_greedy` (line 2186) on the host: the owner with the largest value wins, the first owner on ties, and the token is that
owner's first id plus its local index. `resolve_greedy_on_device` (line 2210) does the same on the device and writes the
`TOKEN_ROW`, an FP32 TILE [1, 1, 1, 32] replicated tensor whose lane 0 is the global id; it lowers owner `d`'s value by
`d x 2^-16` so that the device argmax keeps the lowest owner on ties. With `QWEN38_FUSED=greedy_tail`, three fused programs
(`ttnn/fused/greedy_tail/kernels/scan.cpp`, `merge.cpp`, `resolve.cpp`) do the scan and resolve with an explicit total order:
-0.0 and +0.0 compare equal, a larger BF16 value wins, and the lower id wins among equal values.

The sampler's candidate row (`sampling_candidates`, line 2313; format at `embedding.py:145` to `155`) is an FP32 ROW_MAJOR
[1, 1, 1, 256] replicated row: for each shard in order, its 32 best values and then their global ids as fp32. Today it comes from
`ttnn.topk` per shard (sorted, no stated tie order), or from greedy_tail's scan with the candidate-row option.

### What today's arithmetic is worth

`test_lm_head.py::test_bf8_chunks_reproduce_todays_logits` decodes today's cached bf8 chunks on the host (the numpy decoder equals
ttnn's host decode bit for bit; checked by hand on chunk 7 of all four chips) and multiplies them by the hidden states of a real run
(`runs/full-qsa51c-20261218T184115Z/hybrid.npz`) in float64. Against that run's logits, today's LM head is 0.75 % to 0.92 % rms
from the exact matvec of its own weights, and only 11 % to 19 % of its BF16 logits equal the exactly rounded value. The tile order
and the vocabulary split are right (a wrong order gives about 140 %). The error is HiFi2's: truncating the activation to six
mantissa bits on the host gives 0.52 % and 34 % equal values, so the hardware drops about that much. This matters for two
reasons. The new op can only match today's logits bit for bit if it uses the same fidelity and the same summation order, and
"closer to float64 than today" is a fair bar for it.

### Time

`decode_matmul.py:45` records today's chunk linears at 93 and 107 µs a call with two readers a bank (2026-09-16, on 4 x p150), so
the eight calls take about 786 µs of kernel time, about 215 GB/s. NOTES.md section 12 puts everything outside the layers
(embedding, PLE, final mixer, LM head) at 2.6 ms a step today and 0.8 ms on the hybrid at 51 tokens (1.5 ms after the later cut);
the LM head's own share in this harness has not been measured. The probe measures both sides on the QuietBox.

## 2. The blocks and the fused op

### Roles and counts

| Core | Count a chip | Block | What it does |
|---|---|---|---|
| Streamer | 40 (5 a DRAM bank, `bench.geometry`'s) | `LmHeadStreamer` | Streams its share of the vocabulary columns from its own bank, multiplies by the activation, writes logits and/or keeps a top-k list |
| Hub | 1 (`geometry.ctrl`) | `LmHeadHub` | Feeds the activation and GO, counts DONE, merges the lists, exchanges across the chips, writes the token and candidate rows |

The op runs in one of three modes. **`logits`** is the first variant: it writes the logits row in today's layout and nothing else,
so lane 0 can compare it with today's logits. **`topk`** is the second variant: each core keeps its top 32, the hub merges them and
exchanges the shard lists over the fabric, and the op writes the token row and the candidate row, but no logits. **`both`** does
both; the logits writes are 248 KB a chip against 169 MB of reads, so they cost almost nothing.

### The split (`reference.plan`)

The weights are read in place, from today's chunk tensors, so the op needs no DRAM of its own and its weights are today's bytes.
A streamer reads only from its own bank. Each bank's real tile columns are cut into groups of four (one fp32 DST tile each, half-sync
mode). A group's four tiles in one K row are contiguous in the bank shard (`(kt x bank_tiles + n0) x 1088` bytes from the shard's
base), so one NoC read of 4,352 bytes fetches a K row of a group. Both 32 and 28 are multiples of four, so no group leaves its chunk;
when they are not (five readers a bank would give 35), `choose_group` falls back to the largest group that divides every shard width.
A group that lies wholly in the padding is never read, so bank 7 has three groups fewer.

Each bank's groups, in chunk and column order, are dealt to its five cores in contiguous runs of 13, 12, 12, 12 and 12 (bank 7:
12, 12, 12, 11, 11). That makes 485 groups (1,940 tile columns) a chip. The busiest bank streams 61 groups x 4 tiles x 80 rows x
1,088 bytes = 21.24 MB. A core's output pages rise from group to group, which the top-k's tie rule relies on.

### `LmHeadStreamer` (`lm_head_streamer.hpp`)

- **NCRISC** streams each group's 80 K rows into a wrapping ring (the B1 `Ring` helper), with up to seven reads in flight on
  transaction ids 1 to 7, as the route's F stream does. The weights do not depend on the activation, so the stream starts at once.
  It can be held until a semaphore is set (`hold_sem`), and it can start with `lead` empty pages, so that a ring that another block
  left off a chunk boundary still gives this block whole chunks (the route's chunks are ten tiles).
- **TRISC** points the activation buffer's read pointer at the activation region, waits for GO, and then, a group at a time,
  accumulates 80 x 4 `matmul_block` calls (a 1x32 BF16 activation tile by a 32x32 bf8 weight tile) into four fp32 DST tiles and
  packs them as four 1x32 BF16 tiles into OUT. This is the route streamer's matvec, with the weight tile index running over the
  group instead of over K.
- **BRISC** takes the output tiles in order. With logits, it copies each tile's 32 values into two 64-byte grains (values 0 to 15,
  then 16 to 31, each padded with zeros) and writes them to row 0 of the logits tensor's page, at offsets 0 and 512, flushing every
  eight tiles so the staging slots can be reused. With top-k, it keeps the core's 32 best (value, id) pairs by greedy_tail's stable
  insertion: a value enters only if it beats the last kept one, and moves left only past strictly smaller ones, so among equal
  values the lower id stays first. At the end it writes its list to its slot on the hub, waits until every write is acknowledged,
  and raises the hub's DONE semaphore once (`Handoff::Signal`).

### `LmHeadHub` (`lm_head_hub.hpp`)

- **BRISC**, the feed: it reads row 0 of the gathered hidden state's 80 pages (two 64-byte grains a page, because a DRAM read keeps
  the source's low six address bits), compacts them into 80 1x32 BF16 tiles (5,120 bytes), multicasts the image over the GO
  rectangles, and sets GO. It uses the route hub's `mc` and `mc_go` pattern: the data and the GO word go out on the same virtual
  channel, the data first.
- **BRISC**, the count: it waits for 40 DONE counts, then sets GO back to zero on every core.
- **BRISC**, the merge (top-k modes): it merges the 40 sorted lists into the shard's top 32, with global ids (local id plus
  62,080 x rank), into its own slot of the exchange region. It keeps each list's head key and id on the stack, so a pick is 40
  compares. It releases NCRISC by raising DONE once more, sends the slot to the ranks above it (one fused write and atomic
  increment, a line multicast, as the route hub's exchanges do), waits for three arrivals on the exchange semaphore, picks the
  best of the four shard heads as the token, and writes the token row and the candidate row. It resets the exchange semaphore last.
- **NCRISC** (top-k modes) waits for the release and sends the same slot to the ranks below.
- **TRISC** has nothing to do.

### Output contract

- **Variant 1 (`logits`)**: the logits tensor the caller hands in, BF16 TILE [1, 1, 1, 62080] a chip in DRAM (interleaved), row 0
  written, the other rows of each tile written as zeros in the two grains and otherwise untouched. That is today's
  `Qwen38ShardedLogits.tensor` layout; the schedule stub marks its topology with today's `_mark_vocab_shard`, so today's consumers
  (greedy, sampling, `gather_full_logits`) take it as they are. Logical row 0 is the comparison.
- **Variant 2 (`topk`)**: the token row, FP32 TILE [1, 1, 1, 32] replicated, lane 0 the global id of the largest BF16 logit (the
  lowest id among equal values, so the lowest chip on a tie across chips, which is today's rule), the rest of row 0 zero; and the
  candidate row, FP32 ROW_MAJOR [1, 1, 1, 256] replicated, today's layout: for each shard in rank order, its 32 best BF16 values
  widened to fp32 and then their global ids as fp32. The candidates follow greedy_tail's total order, so on ties they can differ
  from today's `ttnn.topk` path, which states no tie order.

## 3. Budgets (BUILDER-NOTES section 2)

### Code size (measured, mock build, text plus data of each ELF)

| Kernel | NCRISC | BRISC | TRISC 0 / 1 / 2 | Core total |
|---|---|---|---|---|
| Streamer, `logits` | 980 B | 1,156 B | 1,324 / 1,492 / 1,240 B | 6,192 B (6.0 KB) |
| Streamer, `topk` | 980 B | 1,288 B | 1,324 / 1,492 / 1,240 B | 6,324 B (6.2 KB) |
| Streamer, `both` | 980 B | 1,744 B | 1,324 / 1,492 / 1,240 B | 6,780 B (6.6 KB) |
| Streamer, `both`, 300-tile ring with a lead of 2 | 1,092 B | 1,744 B | 1,436 / 1,492 / 1,240 B | 7,004 B (6.8 KB) |
| Hub, `logits` | 304 B | 1,660 B | 240 / 244 / 228 B | 2,676 B (2.6 KB) |
| Hub, `topk` and `both` | 2,632 B | 5,560 B | 240 / 244 / 228 B | 8,904 B (8.7 KB) |

Against the 69 KB a core: alone, both kernels are small. Beside attention_route's streamer kernel (38.6 to 41.2 KB, the QSA layer
47's launch in stage 3), the streamer block brings a streamer core to about 46 to 48 KB, which fits. The hub is the tight one. The
route hub already takes 54.3 to 60.5 KB for one variant, so adding the 8.7 KB hub block to it would reach 63 to 69 KB, which may
not fit. Stage 3 should therefore put the hub block on its own idle core and let the route hub carry only the cross-chip send
(section 5).

### L1 (computed from the buffers the op declares; the mock build allocated and enqueued every layout without complaint, though whether the mock checks buffers against L1 tensors is not known)

| Core | Buffers | L1 tensors it is handed |
|---|---|---|
| Streamer, standalone | 71,424 B (`logits`) or 71,680 B: the ring 69,632 B (64 bf8 tiles), the activation buffer 256 B (its interface only), OUT 512 B, staging 1,024 or 1,280 B | OneShot's activation region, 22,656 B, lockstep on every core |
| Streamer, sharing the route's ring | 2,048 B beyond the shared 300-tile ring (326,400 B) | the same |
| Hub | 15,552 B (`logits`) or 16,576 B: the hidden grains 10,240 B, the image 5,120 B, staging 192 or 1,216 B | the lists and stamps 10,304 B, the exchange slots 1,024 B |

Standalone, a streamer core uses about 94 KB in all, well inside the 816 KB free. Sharing the route's ring in attention_route's
launch, the block adds about 2 KB to that launch's 789 KB, which leaves about 25 KB. The exchange slots are an L1 tensor, so in
stage 3 they would cost every core 1 KB, unless they go into the route hub's region (its 4 KB `TAIL` region is allocated and no
kernel uses it today).

### Semaphores, links and cores

- **Semaphores**: one program semaphore (DONE, on the hub) and one global semaphore (the exchange count). Standalone the op takes
  id 0; in stage 3's program it would take id 15, the last free one. `ttnn.setup_fabric_connection` also adds the connection's own
  semaphores to the program, which is a second reason for stage 3 to use the route hub's existing connection.
- **Fabric**: the top-k modes open one sender a direction on the hub. Standalone that is link 0, which nothing else holds during
  the launch. Beside the route hub in one program it would have to be link 1, which the QSA hub holds; hence the plan to send
  through the route hub.
- **Cores**: 40 streamers (today's) and one hub. Standalone the hub is the route hub's core (`geometry.ctrl`); in stage 3 it would be
  one of the 56 idle cores.

## 4. Data flow and protocol in one launch

1. The hub reads the gathered hidden state, multicasts its image, and raises GO. The streamers' NCRISCs have been streaming weights
   since the launch began.
2. Each streamer's TRISC waits for GO, then computes its groups; its BRISC writes the logits rows and keeps its list as tiles come
   out.
3. Each streamer's BRISC writes its list to the hub, waits for every write to be acknowledged (the logits rows included), and raises
   DONE (BUILDER-NOTES lesson 4: a write another core reads in the same launch is acknowledged before the signal).
4. After 40 DONE counts the hub lowers GO, merges the lists into its exchange slot, raises DONE once more for its NCRISC, and both
   RISCs send the slot along the line. After three arrivals it writes the two rows and resets the exchange count.

### Cross-chip safety

A peer can send its slot before this chip's launch has started, so the slots and the exchange count live in allocations that
outlive a launch, each chip writes only its own rank's slot on its peers, and every count a launch receives is consumed and reset
before the launch ends (the route hub's rule). The remaining risk is a peer's next launch overtaking this launch's reset. Inside
the model that cannot happen: between two LM-head launches every chip passes the layers' cross-chip exchanges, which no chip can
pass before every chip has finished its LM head. A probe that runs the op back to back relies instead on time: a chip's next send
comes a whole matvec (a few hundred microseconds) after its previous launch ended, while this chip's window between its last
arrival and its reset is a few microseconds. The probe runs it that way; a fully formal version would need a launch epoch in the
count (wait for 3 x epoch, never reset).

## 5. How it plugs into the schedule

### Standalone, now (`persistent/lm_head.py`)

`LmHead(model, mode).install()` puts a stand-in at `model.model_io.lm_head`. Its call keeps today's all-gather, runs the op on the
gathered hidden state and today's chunk tensors, marks the logits with today's topology, and returns today's
`Qwen38ShardedLogits`. In mode `both` its `greedy_token` reads the op's token row instead of running today's argmax chain, and
`candidate_row()` hands out the op's candidate row. Every other attribute is today's LM head's, and `uninstall()` puts today's back.
It allocates its own L1 regions (an activation region with OneShot's layout, the lists, the exchange slots) and the global
semaphore once.

The flag I would add to `full.py` (not added):

```python
ap.add_argument("--lm-head", default="today", choices=("today", "logits", "both"),
                help="the LM head as one launch (b1/fused_ops/lm_head): 'logits' writes today's logits; 'both' also the "
                     "greedy token and the candidate row, merged across the chips on the hubs")
...
if a.lm_head != "today":
    lm_head.LmHead(model, mode=a.lm_head).install()
```

### Stage 3 (one persistent program)

- The terminal mixer runs as the last layer's route tail. It is the route's GR read pattern (an RMS norm over the four-branch
  residual, a small down projection, a gate and the branch sum), so it reuses that code path; its 2,560-value output is gathered
  on the hubs the way the GDN projection's input is.
- The LM head's streamers join the last layer's launch (layer 47, a QSA layer, so attention_route's launch). They share its F ring
  (300 bf8 tiles, so `lead = (-pages pushed before) mod 4`), and their stream can be held until DRAM is free (`hold_sem`). The
  activation image goes into `ACT_U` (free once the route is done) and GO continues the launch's GO sequence (the streamer waits
  for GO at or above a value, so any later value works). The route hub, not the LM head hub, sets GO back to zero at the end.
- The hub block runs on an idle core. The lists go into its own buffers or into the route hub's X4 region, which is free by then.
  The route hub carries the cross-chip send on its existing link-0 connection: the LM head hub writes the shard list into the route
  hub's L1 and raises a count there; the route hub sends it and passes back the peers' lists. That keeps the fabric at one sender a
  link and direction and avoids adding 8.7 KB to the route hub.
- Semaphore ids come from the program's registry (`ids(first_sem)`); DONE takes the last free id.

## 6. What is Flash-Next-specific and what is reusable

| Reusable as it is | Flash-Next-specific |
|---|---|
| Both blocks: any DRAM width-sharded weight read in place, any K that is whole tiles, any group that divides the shard widths | The vocabulary split (62,080 a chip, contiguous ranges), the eight chunk widths, `LM_HEAD_CHUNK_COLUMNS` |
| The plan (`reference.plan`): groups dealt to a bank's readers in rising page order | Five readers a bank and the hub at `geometry.ctrl` (the harness's geometry) |
| The top-k and merge rules (greedy_tail's total order) and their numpy reference | k = 32 and the candidate row's layout (today's sampler), the token row (today's embedding input) |
| The line exchange of a small slot (`LineSender`, fused write and atomic increment) | A 1 x 4 line, rank = mesh column = vocabulary range |
| The `lead` and `hold_sem` arguments for sharing a ring | OneShot's activation region layout (`ACT_GO`), the regions named in section 5 |

## 7. Tests, the mock build and the probe

- **Unit tests**: `bin/offchip lm-head py -m pytest -q models/demos/blackhole/qwen38_flash_next/persistent/test_lm_head.py -p no:cacheprovider`.
  All 15 pass. They cover the split (every page once, groups inside one chunk and one bank, rising pages, balance), the readers' byte
  offsets against today's shard layout, the per-core partial logits against the full matvec, the top-k insertion and both merges
  against a sort on data full of ties (both zeros included), the token rule against today's, the two output formats, the kernels'
  scratch offsets against op.py's, the model's constants, and today's cached weights against a real run's logits.
- **Mock build**: `bin/offchip lm-head fish models/demos/blackhole/qwen38_flash_next/persistent/b1/probes/lm_mock.fish`. It runs the
  tests, then builds each mode in its own process on the 11 x 10 mock cluster (so every mode's report holds all ten binaries), then
  the shared-ring configuration. Every build compiles with no warnings; the logs are in `$LANE_RUNS/lm-mock-*.log`.
- **Probe** (lane 0 runs it; production must be down): `fish b1/probes/lm_probe.fish [CHECKOUT]`. It builds today's model I/O with
  today's builder (`_build_model_io`, the same LM head the harness builds, with the run's cache label), takes four hidden-state
  rows of the reference run, and for each row runs today's chain and the op in all three modes. It reports the logits against
  today's (the bit-equal fraction, max difference, rms) and against float64 on the device's own bf8 weights; the token and candidate
  rows against the numpy reference applied to the op's own logits, and across the four chips; the token against today's and
  float64's; and host times plus the hub's stamps. It also reports how many of the run's logits its "today" path reproduces. Launches are
  guarded (a hang exits 3 and the wrapper resets the boards).

## 8. Open questions

1. **Bit equality with today's logits.** Both sides accumulate in fp32 DST at HiFi2, but today's DRAM-sharded matmul may split K
   into blocks and reload partial sums, and its per-core K order may differ. The probe measures it. If lane 0 wants bit equality
   and it is not there, matching today's block order is the next step; if accuracy is the goal, HiFi4 is one argument away
   (`FIDELITY`), at a compute cost the probe would show.
2. **Does compute keep up with DRAM?** For the chip to stream at 455 GB/s, a streamer must take a 4,352-byte chunk about every
   0.38 µs: four tiny-tile matmuls, about 130 cycles a weight tile at an assumed 1.35 GHz clock. The route streamer's matvec keeps
   up at that rate today, but it runs ten tiles a K strip into one output rather than four outputs a K row.
3. **Ring depth.** 64 tiles and seven reads in flight a core (35 a bank, 152 KB) are guesses from the route's settings.
4. **Mock geometry.** The mock's DRAM-to-worker assignment differs from the chips': the mock puts the hub at (4, 9), the chips at
   (5, 9) (BUILDER-NOTES 3.6). The op takes the geometry from `bench.geometry`, so it follows either.
5. **The candidate row's tie order** follows greedy_tail, not `ttnn.topk`. A sampler that depends on the order of equal values
   would see a difference.

## 9. Estimated, not measured

- The op's time: about 371 µs a step at 455 GB/s (the route's five-reader figure), 332 µs at the 509 GB/s reader-only peak, and
  484 µs at one reader's 349 GB/s; DRAM-bound by assumption (question 2).
- The hub's merge time: 32 picks over 40 heads, a few thousand cycles, a few microseconds (not counted on a core).
- Today's LM head time on this box: only the September p150 figure (93 and 107 µs a chunk, about 786 µs for eight) is recorded;
  the probe measures it here.
- The saving: today's chain (eight linears, eight moves, a concat, and the greedy programs) against one launch; unknown until the
  probe runs.
- Stage 3's code and L1 figures (46 to 48 KB on a streamer, 2 KB added to 789 KB) add this op's measured sizes to the
  BUILDER-NOTES figures for attention_route; they were not built together.
- The safety window of back-to-back launches in the probe (section 4).
- Everything in section 5's stage-3 plan is a design, not code.

Measured: the code sizes (mock build), the buffer sizes (from the op's declarations, accepted by the mock dispatch), the split's
numbers (unit tests), today's accuracy against float64 (CPU, real weights and a real run), and the bf8 decoder (bit-equal to ttnn).
