# Persistent decode spike: one MoE layer with its gated residuals

2026-12-17 and 18, QuietBox (4 Blackhole chips, 1x4 line). Branch `perf/persistent-decode` in
`~/flash-next-persistent/flash-next`, local only. Working notes and run paths: `NOTES.md`.

## Executive summary

**The gate passes in both scopes, and the speedup holds side by side.** "GR pair" means one gated-residual read, gate and write.

| Scope | Persistent | Today, measured | Faster by | Against 70 µs |
|---|---:|---:|---:|---|
| MoE + its own GR pair | **50.0 µs** | 232 µs | 4.6x | pass, by 20 µs |
| MoE + both GR pairs (MLP and attention) | **63.5 µs** | 294 µs | 4.6x | pass, by 6.5 µs |

Medians over layers 2, 12 and 47. Both paths ran on the same chips in the same 10-minute window, on captured rows. Today's path was launched
as a trace, back to back, the way production runs it. The earlier estimates of 222 and 290 µs, summed from a profile, were 4% and 1% low.

- **It holds over real layers in sequence.** Layers 2, 3, 4 and 5, each with its own weights and reading the residual the one before it
  wrote, take **63.6 µs a layer** with both pairs. All checked outputs are right.
- **As first built, the two-pair step took 75.7 µs and missed by 5.7 µs.** Moving the gate's sigmoid off the hub core, splitting
  the top-10 scan, removing waits and reading ahead less brought it to 63.5 µs.
- **Attention itself is not in either number.** In the two-pair step, a captured attention output for the same row stands
  in for it and is already in memory, so the step does not wait for attention.
- **Accuracy meets the component rule on every row**, and the new residual is closer to the float64 reference than today's path
  on all 150 rows in both scopes.
- **KL was not measured.** It needs the layer inside the 48-layer decode.
- **Several rows per step work, with about half the lead.** At the 5 rows of an MTP-4 verify pass the persistent step takes 131.3 µs
  with one pair and 163.2 µs with both, against 322 and 375 µs for today's 5-row path on the same rows: **2.5x and 2.3x**, not 4.6x.
  A row costs 26 and 33 µs at five rows a step, against 50.0 and 63.5 µs alone.
- **Per token, one row a step still comes out ahead (a projection).** A verify pass yielded 2.06 tokens in the morning profile, so five
  rows a step cost about 79 µs per token and layer, against 63.5 µs for one row a step. Five rows would have to take 131 µs to match;
  they take 163.

- **The whole 48-layer decode step is now measured, with real attention: 15.3 ms a token against 26.6 ms (1.74x) for the same step on
  today's eager decode body with 32,768 tokens allocated.** That baseline is not production's step: production runs the
  position-generic body with 262,144 allocated, 32.6 ms a one-row step in the morning profile. See "Which today" below. The MoE and
  both gated-residual pairs run as one launched program per layer inside the eager step; attention is today's, unchanged. This form is not
  persistent: each launch costs about 29 µs on top of the kernels' own time. Its logits agree with today's path on the top token for 47 of
  51 teacher-forced tokens, and it is as close to the CPU oracle as today's path is. Details in "The whole decode step" below.

**Recommendation: go on, but decide first which decode mode matters.** One row at a time is strong and, by the projection, also the
cheaper way per token for this part of the layer. For MTP's 5 rows the lead is 2.3x after three rounds of tuning, and the step is 32 µs
above the break-even. I can see 12 to 20 µs more with changes I understand; the rest needs a redesign of how the reader cores apply a
weight tile to several rows, which is untested.

## What a step does

1. Two-pair scope only: attention GR read, then the captured attention output, then GR write.
2. MLP GR read, router and top-10, shared expert, ten routed experts, combine, GR write.

All weights are real and stream from DRAM in every step: 13.5 MB a chip with one pair, 17.0 MB with both. The chips choose the
experts. Each step starts from a captured residual row.

## How it works

| Part | Today | Persistent program |
|---|---|---|
| Control | the host launches many programs per layer | one program per chip that loops; the host writes a step count to a mailbox |
| Weights | read when an op runs | 40 reader cores (5 per DRAM bank) stream strips and read ahead into the next step |
| Experts | 128 whole experts per chip; load depends on routing | every chip holds a quarter of every expert, so the load is always 10 quarters (6.9 MB) |
| Router | a full copy on each chip | each chip handles its own 640 inputs; partial logits travel with an exchange that was needed anyway |
| Exchanges | 5 for MoE + one GR pair | 3 (4 with both pairs), sent from inside the kernels |
| Small math | separate programs | one hub core per chip |

**Code size:** 54.2 KB on the hub core with both pairs (52.3 KB with one) and 14.5 KB on each reader core, of the 69 KB limit. The
hub has about 15 KB left, so attention's small math will probably need a second hub core.

## Speed

Device clock, 200 free-running steps for each of 25 row pairs per layer, slowest chip.

| Scope | Layer | Median µs | Range of medians | Worst p99 |
|---|---:|---:|---:|---:|
| One pair | 2 | 50.03 | 49.75 - 50.22 | 50.87 |
| One pair | 12 | 49.84 | 49.60 - 50.35 | 50.90 |
| One pair | 47 | 49.94 | 49.65 - 50.09 | 50.82 |
| Both pairs | 2 | 63.55 | 63.23 - 63.71 | 64.37 |
| Both pairs | 12 | 63.32 | 63.10 - 63.87 | 64.59 |
| Both pairs | 47 | 63.41 | 63.11 - 63.57 | 64.33 |

The host's clock gives 64.4 to 64.6 µs (both pairs) and 51.7 to 52.1 µs (one pair), including its polling.

### Side by side with today's path

21:54 to 22:04Z. Today: 10 rows per layer, 3 runs of 200 launches each, host clock. Persistent: the same window, device clock, on **one
pair of rows per layer** (rows 50 and 17). The persistent step does the same work for every row, and the gate runs covered 50 rows per layer
at the same times, so one pair is enough here; it is still one pair.

| Scope | Layer | Today, median µs | Today, range over rows | Persistent, µs |
|---|---:|---:|---:|---:|
| One pair | 2 | 231.8 | 225.5 - 248.6 | 49.99 |
| One pair | 12 | 231.5 | 225.6 - 247.3 | 50.00 |
| One pair | 47 | 232.0 | 226.8 - 241.6 | 49.84 |
| Both pairs | 2 | 294.5 | 288.2 - 310.6 | 63.50 |
| Both pairs | 12 | 294.0 | 288.0 - 308.7 | 63.48 |
| Both pairs | 47 | 293.7 | 288.7 - 302.2 | 63.33 |

- **The traced work was right:** its output equals the untraced run bit for bit on all 60 row and scope combinations.
- **Today's time depends on routing:** about 226 µs when no chip holds more than 3 of a row's 10 experts, and 240 to 249 µs at 5 or 6. The
  persistent time does not change, because every chip always streams a quarter of each expert.
- **The first attempt to time today's path hung** and needed a board reset. The test harness syncs the device between the MoE's stages, which a
  trace capture does not allow. It ran correctly with the served model's own setting. No data came from the hung attempt.
- On the host's clock the persistent steps took 52.6 to 52.8 µs and 63.8 to 66.4 µs in this window, so the choice of clock does not matter.

### Real layers in sequence

Layers 2, 3, 4 and 5 with both pairs, three row pairs, 200 steps each: **63.54, 63.61 and 63.72 µs a layer**, worst p99 64.6. One layer re-read
every step takes 63.5, so moving between layers costs nothing measurable.

Largest relative error of the new residual after each layer, against the same sequence in float64 (6 rows):

| After layer | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|
| Error | 2.8e-3 | 3.8e-3 | 4.6e-3 | 5.1e-3 |

The top-10 set matched at every layer for all 6 rows, and 408 checksummed steps were consistent. The error grows more slowly with each layer.
Today's path was not run as a sequence, so there is nothing to compare this growth with.

**Where the time goes with both pairs** (layer 2, µs):

| Part | µs |
|---|---:|
| Four exchanges between chips | 13.3 |
| Experts, first half (gate and up) | 12.2 |
| MLP GR read, with the attention pair's write | 10.9 |
| Attention GR read | 9.5 |
| Router and top-10 | 8.9 |
| Experts, second half (activation and down) | 7.7 |
| Final residual write | 0.7 |

DRAM is not the limit overall: 17.0 MB would take about 38 µs at the 450 GB/s measured. It does set the pace of the experts' first
half.

## Several rows per step

An MTP-4 verify pass decodes 5 rows together. The multi-row step reads the fixed weights once for all rows, reads each expert the rows
picked once, and uses one hub core per row. It ran at 2, 3 and 5 rows; each row is checked as if it had run alone.

**Speed** (µs per step, median over layers 2, 12 and 47; 4 windows of consecutive captured rows per layer, 200 steps each):

| Scope | 1 row | 2 rows | 3 rows | 5 rows | µs a row at 5 | Today, 5 rows | Faster by |
|---|---:|---:|---:|---:|---:|---:|---:|
| One pair | 50.0 | 68.5 | 89.9 | **131.3** | 26.3 | 322.3 (294 - 346) | 2.46x |
| Both pairs | 63.5 | 85.9 | 113.1 | **163.2** | 32.6 | 375.0 (348 - 398) | 2.30x |

- **Today's 5-row path was measured, not taken from the profile:** the verify pass's own steps without attention, launched as a trace on the
  same windows. Its traced output equals the untraced run on 24 of 24. The profile's sums (268 and 329 µs) were 17% and 12% below these times.
- **Worst p99 at 5 rows:** 136.5 µs with one pair, 168.3 µs with both.
- **The one-row step did not regress:** 49.98 and 63.52 µs in the same window.

**How the 5-row step got here** (µs, one pair and both pairs):

| Step | One pair | Both pairs |
|---|---:|---:|
| As first built | 219 | 273 |
| Each chip gets only its own slice of the final exchange; one multicast of the block input instead of four | 203 | 257 |
| The hubs multicast in strict turn order | 164 | 206 |
| Second fabric channel | 160.5 | 200.8 |
| **One multicast per phase for all rows** | **131.3** | **163.2** |

- **The first 50 µs were contention.** Five hubs multicasting to the same cores at the same moment held each other up, and held up the
  exchanges' deliveries too. Taking turns removed it and cut the worst p99 from over 300 µs to 204 µs.
- **The next 29 and 38 µs were the turns themselves.** Each hub now writes its row's share to one core, which multicasts every row's
  share at once. That core's own time is 13 µs a step, and it is inside the numbers above.
- **Three changes I had proposed, measured on the turn-taking step** (5 rows; one pair / both pairs):
  - Second fabric channel: 3.4 / 5.0 µs faster. Kept.
  - Cheaper gate sigmoid: 0.5 / 0.9 µs, within noise, and one more near-tie miss in 60 rows. Not kept.
  - Smaller GR exchange: a timing probe that sends a quarter of the payload (its results are wrong by design) was 2.7 / 6.7 µs faster. The
    real change needs one more small exchange, so it would gain less. Not built.
- **My earlier reading was wrong.** I had said the links limit the exchanges, at about 3.5 GB/s. On the contended step none of the three
  changes showed at all.

**Accuracy and routing:**
- All 7,200 checksummed steps in the scope runs were consistent, with two different windows alternating, as were the 1,218 of the correctness part.
- Top-10 set equal to float64 on 118 of 120 rows with one pair and 119 of 120 with both.
- Block input within 4.3e-3 of float64; new residual 1.7e-3 to 2.5e-3 (median by layer). Today's 5-row path: 5.8e-3 to 1.3e-2.
- **Two rows are far off: 2.9e-2 and 3.2e-2.** They are layer 12 row 19 (one pair) and layer 12 row 22 (both pairs), and every other row is
  within 2.6e-3. Both are top-10 near-ties: the tenth and eleventh logits differ by 8e-4 and 2e-3, the chips take the eleventh, and the block
  input is right (2.5e-3 and 2.8e-3). Today's 5-row path has 3.1e-2 and 3.5e-2 on the same two rows.
- Windows whose rows share no expert at all (2 rows with 20 experts, 3 with 30) and windows with up to 46 of 50 distinct experts all pass.

**What is still above the DRAM floor at 5 rows** (both pairs, layer 47, 35 or 36 experts; µs). The floor is the time DRAM alone needs
for every byte a step reads, at its peak rate: 10 MB of fixed weights and 0.69 MB per quarter-expert on each chip.

| Part | Measured | DRAM alone | Above | Reachable, in my view |
|---|---:|---:|---:|---|
| The two GR reads | 63.8 | 15.3 | 48.5 | 5 to 8 µs with changes I understand; about 20 only with a redesign |
| Reading and applying the experts, with the final exchange | 82.4 | 56.3 | 26.1 | 5 to 10 µs |
| Block-input exchange with the router | 9.3 | 1.5 | 7.8 | 1 to 2 µs |
| Top-10 and merging the rows' picks | 7.5 | 3.6 | 3.9 | 1 to 2 µs |
| Residual write | 0.8 | 0 | 0.8 | none |
| **Step** | **163.8** | **76.8** | **87.0** | **12 to 20 µs, so about 145 to 150 µs** |

- **The GR reads are the largest part above the floor.** One read costs 13.5 µs at one row and 32 µs at five. The reader cores apply each
  weight tile once per row (about 13 µs of a read), and the rows' exchange payloads land one after another (7 µs, then 3 µs of waiting).
  - Understood: a smaller exchange payload (under 3 µs a read by the probe) and a more compact first multicast (under 1 µs a read).
  - The redesign: put the rows in one tile, so a weight tile is applied once for all rows. I have not tested that the kernels' matmul
    takes such tiles here, and both the hubs and the reader cores would change. I would not count on it.
- **The experts read at about 1.3 times the floor.** A deeper read-ahead and a shorter second pass over W2 (5 rows need 10 accumulators
  and 8 fit) are the understood parts. The rest is work per row and expert.
- **The exchanges take 23 µs a step in sends and arrivals,** against about 14 µs at one row. I see no large cut there.
- For comparison, the one-row step is 25.8 µs above its own floor (63.5 against 37.7 µs).
- The step time does not depend on how many experts the rows share: 29 or 45 distinct experts give the same time within 5%.

### Per token (a projection, not a measurement)

The steps above are per verify pass. The morning profile's MTP-4 pass yielded 2.06 tokens greedy and 1.88 sampled on its 8K prompt
(`~/flash-next-profile/summary.md`). Dividing by that, for this part of the layer with both pairs:

| Path | µs a step | µs per token and layer, greedy | sampled |
|---|---:|---:|---:|
| Persistent, one row a step | 63.5 | **63.5** | 63.5 |
| Persistent, five rows a step | 163.2 | **79.2** | 86.8 |
| Today, five rows a step (traced) | 375.0 | 182.0 | 199.5 |
| Today, one row a step (traced) | 294 | 294 | 294 |

- **Break-even:** five rows a step must take 131 µs (greedy) or 119 µs (sampled) to match one row a step. The measured 163.2 µs is 32 µs
  above the greedy figure, 1.25 times it.
- **So with the persistent program, one row at a time is still the cheaper way per token** for this part of the layer, by 1.25x greedy.
  Today it is the other way round: five rows cost 0.62 of one row per token.
- **The DRAM floor:** five rows read 68 to 93 µs' worth of bytes a step (30 to 46 quarter-experts, 46 to 71 µs of it, plus the fixed
  weights). The break-even is 38 to 63 µs above that; the measured step is 87 µs above it at 35 experts.
- **Estimate, not measured:** the changes I understand would bring five rows to about 145 to 150 µs, 1.11 to 1.15 times the break-even.
  Two of my estimates in this spike were wrong, so treat this one as a guess.
- **Not in this projection:**
  - attention, which a verify pass also runs for five rows;
  - the MTP draft layers that produce the four extra rows;
  - other prompts: the 2.06 and 1.88 are one 8K prompt's acceptance;
  - the host: one row a step needs 2.06 times as many steps for the same tokens.

## The whole decode step

Measured on 2026-12-18 at one row a step, on a 51-token prompt fed one token at a time (no prefill).

**How it is put together.** Today's attention cannot share cores with a program that stays loaded, so for this measurement the
kernels are launched once per layer as an ordinary program. One launch runs the attention pair's write, the MLP pair's read, the MoE,
the MLP pair's write and the next layer's attention read: everything between two attentions. Today's GDN, QSA, embedding, PLE, final
mixer and LM head run unchanged. Nothing is read ahead across layers, and every launch pays the dispatcher for the kernels.

**Which "today" this is.** Every "today" number in this section is **today's eager decode body with 32,768 tokens allocated**: the
harness runs production's one-row decode code position by position (`forward_decode` with prepared inputs). Production's server runs a
different body, the position-generic one, with 262,144 allocated. The two differ in QSA attention only:

| Per layer | Eager body, 32,768 allocated (measured here, 51 tokens) | Production's body, 262,144 allocated (morning profile) |
|---|---:|---:|
| GR and MoE part ("route") | 294 µs | 294 µs |
| GDN attention | 149 µs | 148 µs |
| QSA attention | 370 to 390 µs | 815 µs |
| One-row step | 26.6 ms | 32.6 ms |

- Production's body scores every allocated block and ranks all 65,536 of them at every position, from the first token. Its QSA cost
  is flat in context and set by the allocation. The eager body scores only the blocks that are complete, so it is cheaper at short
  context and grows with it (a QSA layer alone: 685 µs at 51 tokens, 731 µs at 600).
- **So 26.6 to 15.3 ms is a gain against the eager body.** Against production's step the same change removes the same microseconds from
  the route and from nothing else, which is a smaller ratio of 32.6 ms. That has not been measured: it needs these hooks on the
  position-generic body (NOTES.md section 20 lists what that takes).
- An earlier version of this report said the context explained the gap between 26.6 and 32.6 ms. That was wrong.

**Speed** (the step as a trace, 120 launches three times, both paths in the same window; eager body, 32,768 allocated):

| | Today's eager body | One launch a layer, cut at attention | Faster by | First form (today's attention read kept) |
|---|---:|---:|---:|---:|
| **Whole step with GDN's two projections also in the launch** | 26.65 ms | **13.68 ms** | **1.95x** | |
| **Whole step, 48 layers, 51-token context** | **26.64 ms** | **15.30 ms** | **1.74x** | 17.33 ms |
| One GDN layer alone | 443 µs | 241 µs | 1.83x | 296 µs |
| One QSA layer alone | 660 to 685 µs | 423 to 436 µs | 1.57x | 490 µs |
| The GR and MoE part of a layer | 294 to 298 µs | 92.5 µs | 3.2x | 147.6 µs |

- **GDN's projections in the launch** (17:20Z): the launch before a GDN layer runs its input projection and the layer's own launch
  starts with its output projection, so a GDN layer is one launch (123.6 µs) and today's recurrence. A GDN layer alone takes 198 to
  200 µs against 442 µs. Checked on layers 2 to 5 against today's projections of the same inputs (4.0e-3 and 6.0e-3) and on the whole
  step: top token equal to the eager body's on 46 of 51, KL to the oracle 0.172 against the eager body's 0.192, closer to the oracle
  on 47 of 48 layers. The gates were not rerun on this build. GDN stops here for now.
- **Where the eager body's 26.6 ms go:** 36 GDN layers 15.9 ms, 12 QSA layers 8.1 ms, the rest 2.6 ms. With the launches: 8.7, 5.2 and 1.5 ms.
  In the first form, today's layers cost about 38 µs more inside the step than alone and the others did not; I have not found the reason.
- **A launch costs about 29 µs** beyond the persistent step's 63.5 µs for the same work. As first built it cost about 80 µs: the
  dispatcher relays every kernel once per core range on every launch, and the streamers were 40 ranges. They are 9 now.
- **What is left is attention.** Of the 241 µs of a GDN layer, about 149 µs are today's GDN; of a QSA layer's 430 µs, about 340 µs.
- **Inside attention on production's body** (morning profile, 262,144 allocated): GDN 148 µs a layer, of which the fused recurrence 72,
  the two projections 50, the two collectives 25. QSA 815 µs, of which top-k over 65,536 scores 280, sparse SDPA 252, indexer score 71.
  The eager body's attention was not profiled.

**Accuracy** (51 teacher-forced tokens; the oracle is the CPU model with BF16 experts, the chips use 4-bit experts on both paths):

| | Today against the oracle | New against the oracle | New against today |
|---|---:|---:|---:|
| Top token equal | 40 of 51 | 40 of 51 | 47 of 51 |
| KL of the next-token distribution, mean (nats) | 0.192 | 0.175 | 0.039 |
| Final hidden state, PCC median | 0.9781 | 0.9758 | 0.9917 |

- Layer by layer, the new path's residual is closer to the oracle than today's on 47 of 48 layers.
- On layers 2 to 5 alone, with the oracle's inputs, every launch was checked against the hubs' own copy and checksum (204 of 204), and
  the 153 attention reads done inside a launch are within 4.5e-3 of today's read of the same residual.
- In the first form the top token equalled today's on 49 of 51.
- **I timed one wrong build before checking it.** Merging the core ranges mixed two ring sizes and 21 streamers read wrapped tiles; the
  first whole-step time (17.37 ms) came from that build. It was found at layer 0 of the full run, fixed, checked and re-measured (17.33 ms).
  Since then nothing is timed before its check has passed.

**The repo's gates, as far as they run here:**
- **A3, greedy replay of the twelve shipped CPU records**, with the prompt teacher-forced instead of prefilled. The json record matches on
  every token on every path.
  - With the cut at attention: the path leaves the CPU's stream at the pinned index on 9 of 12 records and at the eager body's index on
    8 of 12. It misses the pin on chat (1 against 56), list (41 against 56) and summary (27 against 75).
  - In the first form: at the eager body's index on 9 of 12, earlier on 2 (chat 1 against 8, story 2 against 6), later on 1 (summary 61
    against 1).
- The eager body in this harness matches the served pins on 7 of 12, so the pins are a guide here, not a pass or fail.
- **A1 (36-item corpus agreement) was not run**, nor prefill, MTP, sampling or the server's own traced step.

**QSA attention as one launch** (decided 2026-12-18: production pays 815 µs for it in every QSA layer at every position, 9.8 ms of its
32.6 ms step). One QSA layer's whole attention, from the layer input to the attention output, runs as one program on the four chips,
on inputs captured from a real 8,192-token context:

| | One launch | Today |
|---|---:|---:|
| Live block count (2,048 blocks; six captured cases) | **123 to 126 µs** | 815 µs on production's body; about 790 µs on the eager body |
| 16,384 blocks | 135 µs | 815 µs on production's body |
| 65,536 blocks (production's allocation) | **164 µs** | 815 µs on production's body |
| Attention output against float64 | 1.3e-2 to 1.9e-2 | 3.0e-2 to 4.0e-2 |

- It does the projections, norms and rotations, index scoring, the selection of the 512 best blocks across the chips, the gather,
  the attention product, the gate, the output projection and this token's cache append. Every piece is checked against float64.
- It is not yet inside the decode step: it runs standalone on captured inputs, one token at a time, with the position's rotation
  rows given. The larger contexts are the captured blocks repeated. NOTES.md sections 16 to 22.

## What this does not show

1. **Attention in the loaded program.** The 50.0 and 63.5 µs steps use a captured attention output. The whole-step measurement uses
   today's attention and launches the kernels per layer; nothing persistent has run with real attention yet.
2. **A whole model, persistent.** The persistent step ran four layers in sequence; the 48-layer measurement is the launched form.
3. **Production's served path.** The single-layer comparisons ran production's one-row route code from this clone, which is the same
   on both bodies. The whole-step comparison is against the eager body with 32,768 allocated, not against production's
   position-generic body with 262,144 allocated.
4. **Broad inputs.** The rows come from one 51-token prompt.
5. **Failure handling.** A hang needs a board reset: twice while bringing the layer up, once for the first timing of today's path, and
   once for a trace captured at a position today's QSA had not run.

Deviations from production's math: shared-expert weights in bf16 instead of bf8 (more bytes to stream), scores applied before the
experts' down projection, and the normalisation applied after the GR's down projection.

## Next steps

1. **Decide between one row and five rows a step.** Per token, one row is ahead for this part of the layer (see the projection). If five rows
   stay the target, the GR reads come first (NOTES.md 8r).
2. Attention inside the loaded program, QSA first (815 µs a layer on production's body at every position), so nothing is launched
   per layer. Design note: NOTES.md section 16.
3. A1 on the corpus and A3 through the server need prefill on this path, or a served build of it.

## Runs

QSA: `full-ctx8k-today-20261218T161540Z` (capture), `qcore-k2-*`, `qcore-k2big-*`, `qattn-*`, `qscore-*`, `select-real8k-*`, `gather-a1-*`.
GDN projections in the launch: `full-hybridout3-*` with `full-today7-*`, `oneshot-m2out3-*`.
Whole step: `full-today5-*` and `full-hybridtail1-*` (cut at attention), `full-today{3,4}-*` and `full-hybrid{2,3}-*` (first form), gates
`full-gates-{today,hybrid}-*`; the cut on layers 2 to 5 `oneshot-selftail1-*`, `oneshot-m2tail-*`; layers 2 to 5 `oneshot-m2a-*`, `oneshot-m2time-*`,
`oneshot-m2fix{0,2}-*`; tools `persistent/analysis/full_compare.py`, `persistent/full.py`, `hybrid.py`, `oneshot.py`. Notes: sections 10 to 12.

Under `~/flash-next-persistent/runs/`: `layer-ev-p{1,2}-{time,check}-L{2,12,47}-*`, today's path `chain-ev-p2-*` (both pairs), `chain-l2-*` and
`chain-l12-47-*` (one pair), `chain-bf16shared-*`. As built: `layer-p2-first-time-*`. Summary tool: `persistent/analysis/evidence.py`.
Several rows: `rows-p{1,2}-L{2,12,47}-20261218T003*`, `chain-today-five-20261218T0033*`; before one multicast a phase
`rows-p{1,2}-L{2,12,47}-20261218T0015*..0017*`; each change `rows-vs{base,fab2,fast,probe,conc}-*`
(on the contended step `rows-v{base,fast,probe}-*`, `fab2-rows-*`), before turn order `opt1-rows-*`, as built `asbuilt-rows-*`; tools
`persistent/analysis/rows_summary.py`, `variants_summary.py`, `outliers.py`.
Side by side: `layer-side-p{1,2}-L{2,12,47}-*`, `chain-today-time-20261217T220409Z`; layers in sequence: `layer-seq-{check,time}-*`.
The first report's one-pair figure (57.4 to 57.6 µs) was measured before the hub changes.
