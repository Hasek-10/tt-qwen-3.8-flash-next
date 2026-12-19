# The roofline of one Flash-Next decode step on the QuietBox

This note defines the theoretical optimum of one decode step of Qwen3.8-Flash-Next on the QuietBox (four Blackhole chips in a
1x4 mesh, tensor and expert parallel), so that progress can be reported as a percentage of it. It gives three numbers:

- the **DRAM floor**: the time it takes the busiest chip to move every byte the step reads and writes, at 512, 509 and 460 GB/s;
- the **practical optimum**: for each launch, the larger of its DRAM time and its serial chain (the work that must happen one
  step after another however fast DRAM is), summed over the 48 launches, plus the same for the work outside the launches;
- the **gaps**: where today's 9.907 ms (51 tokens) and 10.197 ms (8,232 tokens) go against both, ranked by µs a step.

Everything here comes from `roofline.py` in this directory, which prints every figure with a mark:

- **C** (counted): exact, read from the code and the checkpoint's tensor shapes; the source file and line are printed with it.
- **M** (measured): from a saved run or a measurement recorded in `NOTES.md`; the run or the section is printed with it.
- **E** (estimated): a model; its basis is printed with it.

```
bin/offchip roofline py $P/roofline.py floors                 # bytes by component, floors at 51 and 8,232 tokens
bin/offchip roofline py $P/roofline.py serial                 # the serial chain a launch class, and the practical optimum
bin/offchip roofline py $P/roofline.py gap /abs/path/RUN_DIR  # a run against both floors (absolute path: offchip cd's to the checkout)
bin/offchip roofline py $P/roofline.py all /abs/path/RUN_DIR ... [--bandwidth reader-only|with\ compute] [--json OUT]
bin/offchip roofline py -m pytest -q -p no:cacheprovider $P/test_roofline.py
```

The tool imports nothing from ttnn, so it also runs as plain `python -I roofline.py`. It reads the checkpoint's `config.json`
(`QWEN38_CHECKPOINT`, default `/data/Qwen3.8-Flash-Next`) and falls back to the values it was written against.

## 1. Method

### The launches

The best build runs one launch a layer, 48 in all (`full.py:446-449`). Each launch reads its layer's attention input, runs the
attention and the MLP, and writes the residual. Most launches also carry a **tail**: the next layer's attention GR read, and, when
the next layer is GDN, that layer's fused projection. The five classes that result are:

| Class | Layers | Launches | What the launch does |
|---|---|---:|---|
| gdn+out | 0 | 1 | GDN heads, output projection, MLP (no tail) |
| gdn+tail+proj+out | 1, 4, 5, 8, 9, ..., 44, 45 | 23 | as above, plus the next layer's GR read and GDN projection |
| gdn+tail+out | 2, 6, ..., 46 | 12 | as above, but the next layer is QSA, so the tail has no projection |
| qsa+tail+proj | 3, 7, ..., 43 | 11 | QSA attention, MLP, the next layer's GR read and GDN projection |
| qsa | 47 | 1 | QSA attention and MLP (no tail) |

Layers 0 and 1 have their GR reads and projections done by today's ops before the first launch, and the embedding, PLE, final
mixer and LM head also run as today's ops. Those are the work **outside the launches**.

### Counting bytes

The count follows the build's own plans, formats and splits, not the model's ideal. For each launch class the tool rebuilds the
streamers' plans (`layer.fixed_plan`, `oneshot.launch_plan`, `qlayer.layer_plan`), counts tiles by phase and by DRAM bank, and
multiplies by the tile size of the format the build uses: BF16 2,048 B, BF8 1,088 B, BFP4 576 B, FP32 4,096 B. The CPU tests
compare those plans with the build's plan functions and the per-chip splits with the checkpoint's tensor shapes (section 7).

- **Fixed weights a launch** (BF8): the GR pair, the router with the shared-expert gate, and the shared expert come to 3,220 tiles a
  chip; the tail adds 1,680 (a second GR pair). The next layer's GDN projection is 10,400 tiles, and the GDN output projection is
  4,000. QSA's attention weights are 13,600 tiles. These reconcile with lane 4's count of 729,440 fixed tiles a step
  (48 x 3,220 + 46 x 1,680 + 36 x 4,000 + 34 x 10,400).
- **Routed experts** (BFP4): each chip streams a quarter of each of the 10 selected experts, 6,912,000 B a layer and 864,000 B a
  bank. Every expert's quarter is spread over all eight banks, so the count does not depend on which experts the router picks.
- **GDN heads** (`gdn_step` reader and writer): 3,022,848 B a layer a chip. That covers the conv ring slots, read as full bf16
  tiles with q and k read three times across value heads (884,736 B), the tap rows (73,728), dt_bias and A (98,304), the norm
  weight (98,304), and the fp32 state read and written (786,432 each), plus the newest ring slot written (294,912).
- **QSA**: each K|V row is 1,024 B, and row p sits in bank p mod 8. The kept blocks are min(complete, 512) plus the tail block, dealt
  round-robin to 40 cores with padded slots read as zeros. Key tile rows go to chip r mod 4. On top of that come the hub's reads and
  the cache row, block key and output writes.
- **Outside the launches**: the embedding row; the BF16 GR pairs and BF8 projections of layers 0 and 1; PLE in BF16; the final mixer
  in BF8; and the LM head, 155,200 BF8 tiles a chip plus 248 KB of logits.

Next to each count the tool prints a **required** count: the same formats without padding rows, zero fill or repeated reads.

### The bandwidths

| Name | GB/s a chip | Mark | Source |
|---|---:|---|---|
| peak | 512 | C | 8 banks x 64 GB/s (NOTES.md section 2) |
| reader-only | 509 | M | the reader-only bench, 63.65 GB/s a bank (NOTES.md section 2) |
| with compute | 460 | M | the best streaming measured while computing (NOTES.md 8b, W2, R=2) |

### The serial chain

The serial chain of a launch is the work that depends on this token and must happen in order. It covers:

- the cross-chip exchanges, at their measured minimum (2.2 µs, and 3.0 µs for X12 and X4; NOTES.md 8b);
- the matvecs' compute on the busiest of the 40 streamers at HiFi4, 50.1 ns a tile (M, NOTES.md 8b W1). The fixed weights do not
  depend on the token, so they can stream ahead, but their compute cannot start before the activation arrives;
- the router before the experts. The experts' bytes cannot be read before the top-10 is known, so their DRAM time sits on the
  chain;
- the GDN heads and QSA's selection, which are estimates (section 3);
- the small hub steps (norms, gates, sums, multicasts), which are estimates from the NOTES.md 6.5 budget.

The phases are named and ordered exactly like the hub's stamp words (`fl_hub_dm.cpp`), so the gap tool can set each measured phase
against its floor.

## 2. The DRAM floor

**Chip 0 is the busiest chip**, but only by 98,304 B a step (0.19 µs at 512 GB/s), at both contexts. The cause is QSA's key tile
rows. At 51 tokens chip 0 holds the only row; at 8,232 tokens it holds 17 of the 65 rows and the other chips 16. Every other
component is split evenly by construction.

Bytes a step on chip 0, by component (C, except the bandwidths as marked above):

| Component | MB at 51 | MB at 8,232 | Share | Required MB | µs at 512 | at 509 | at 460 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Next layer's GDN projection, in the tails (34 launches), BF8 | 384.717 | 384.717 | 23.5 % | 381.018 | 751.4 | 755.8 | 836.3 |
| Routed experts, BFP4 (48 layers x 10 quarter-experts) | 331.776 | 331.776 | 20.2 % | 331.776 | 648.0 | 651.8 | 721.3 |
| GR pairs, router, shared expert, BF8 | 252.242 | 252.242 | 15.4 % | 244.071 | 492.7 | 495.6 | 548.4 |
| QSA attention weights, BF8 | 177.562 | 177.562 | 10.8 % | 175.473 | 346.8 | 348.8 | 386.0 |
| LM head and logits, BF8 | 169.106 | 169.106 | 10.3 % | 168.858 | 330.3 | 332.2 | 367.6 |
| GDN output projection, BF8 | 156.672 | 156.672 | 9.6 % | 150.405 | 306.0 | 307.8 | 340.6 |
| GDN recurrent state, fp32, read and written | 56.623 | 56.623 | 3.5 % | 56.623 | 110.6 | 111.2 | 123.1 |
| GDN conv ring slots, taps, constants, norm weight | 52.199 | 52.199 | 3.2 % | 1.487 | 102.0 | 102.6 | 113.5 |
| Embedding, layers 0/1 GR and projections, PLE, final mixer | 50.587 | 50.587 | 3.1 % | 47.133 | 98.8 | 99.4 | 110.0 |
| QSA K\|V rows, zero runs, block keys, hub reads, writes | 5.311 | 33.227 | 0.3 % / 2.0 % | 0.750 / 26.857 | 10.4 / 64.9 | 10.4 / 65.3 | 11.5 / 72.2 |
| GR gamma and route-hub rows | 2.107 | 2.107 | 0.1 % | 2.107 | 4.1 | 4.1 | 4.6 |
| **Step** | **1,638.903** | **1,666.818** | | **1,559.702 / 1,585.808** | | | |

The floors a step that follow from those bytes are:

| Floor (µs a step) | 51 tokens | 8,232 tokens |
|---|---:|---:|
| At 512 GB/s (C) | **3,201.0** | **3,255.5** |
| At 509 GB/s (M) | 3,219.8 | 3,274.7 |
| At 460 GB/s (M) | 3,562.8 | 3,623.5 |
| At 512 GB/s, each launch at its busiest bank | 3,390.4 | 3,444.9 |
| At 512 GB/s, required bytes only (no padding or repeated reads) | 3,046.3 | 3,097.3 |
| At 512 GB/s, GDN state resident in L1 (not built; 28.3 MB a chip) | 3,090.4 | 3,144.9 |

Four things stand out in these numbers.

- **The weights are about 93 % of the bytes.** The rest is the GDN state and conv ring, QSA's rows and the logits. The context adds
  only 27.9 MB a step at 8,232 tokens (54.5 µs at peak), because QSA keeps at most 512 blocks.
- **The projection deal (changed after this count).** `oneshot.proj_plan` dealt unit n of the 130 projection units to streamer
  n mod 40, so streamers 0 to 9 (banks 0 and 1) took four units and the rest three: banks 0 and 1 held 2,730 and 2,710 tiles in a
  projection launch against 2,310 on the others, 5.4 µs in each of the 34 projection launches (184 µs a step) once a launch is
  DRAM-bound. It now deals them with the banks interleaved, as `fixed_plan` deals its extra units: banks 0 and 1 carry 17 units
  and the rest 16, 2,490 and 2,470 tiles against 2,390, a spread of 100 tiles. The busiest streamer still has four units, so the
  projection's compute does not change. The floors below were counted before the change; the busiest-bank figures are lower now.
- **Padding and repeated reads cost 79 MB a step (155 µs at peak).** Of that, 50.7 MB is the GDN conv ring: every slot is read as
  full 32-row tiles with one real row, and q and k are read three times. This is the "row-only reads" item in NOTES.md 25b.
- **Keeping the GDN state in L1 would save 56.6 MB a step (111 µs at peak).** It needs 28.3 MB of L1 a chip.

## 3. The serial chain and the practical optimum

The serial chain of each launch class, at 512 GB/s, with matvecs on the 40 streamers at HiFi4 (the build's current choice):

| Phase (stamp words) | GDN tail+proj | QSA tail+proj, 51 | QSA tail+proj, 8,232 | Composition |
|---|---:|---:|---:|---|
| Pre-step: GDN heads, or QSA attention (31 to 30) | 15.0 E | 33.9 E | 43.4 E | see below |
| Handoff (30 to 0) | 0.5 E | 0.5 E | 0.5 E | a semaphore and the hub's read of the output rows |
| Output projection and u (0 to 1) | 9.7 | 1.5 | 1.5 | gated all-gather 2.2 M; 100 tiles a streamer, 5.0 µs at 50.1 ns M; sum, residual and norm E |
| MLP GR read (1 to 6) | 8.1 | 8.1 | 8.1 | GRD 2.0, X12 3.0 M, low rank 0.8 E, GRU 1.0, gate 0.8 E, block multicast 0.5 E |
| Router and top-10 (6 to 10) | 6.2 | 6.2 | 6.2 | router partials 1.0, X3 2.2 M, sum 0.5 E, top-10 2.0 E, ids out 0.5 E |
| Experts, X4, residual (10 to 15) | 20.0 | 20.0 | 20.0 | W01 compute 10.0 (> its 9.0 µs of bytes), h' 1.0 E, W2 compute 5.0 (> the rest of 13.5 µs of expert bytes), X4 3.0 M, residual 1.0 M |
| Next layer's GR read to X12 (15 to 16) | 7.0 | 7.0 | 7.0 | residual written, norm 1.5 E, GRD 2.0, X12 3.0 M |
| Rest of that read and the next projection (16 to 18) | 21.3 | 21.3 | 21.3 | low rank, GRU, gate, block rows, block all-gather 2.2 M, projection 16.0 (4 units of 80 tiles on the busiest streamer) |
| **Serial chain** | **87.9** | **98.6** | **108.1** | |
| DRAM time (balanced; busiest bank) | 60.5; 65.9 | 75.9; 81.3 | 80.4; 85.8 | |

The pre-step floors are estimates, built as follows.

- **GDN heads, 15 µs (E).** The recurrence takes 5.9 µs at four cores a head (M, NOTES.md 25b, standalone). The conv, the q and k
  norms, the gates and the gated norm are each taken at about 2 µs, done on the one real row instead of today's 32. The handoff is
  added on top.
- **QSA attention, 33.9 µs at 51 tokens and 43.4 µs at 8,232 (E).** The parts are:
  - the input exchange, 2.2 µs;
  - the projection's compute, 240 tiles a streamer, 12.0 µs;
  - norms and rotations, 2.0 µs E;
  - the index-query exchange, 2.2 µs;
  - the scores, 3.4 µs (M, NOTES.md 23);
  - selection: none at 51 tokens (13 blocks, all kept), and 6.4 µs E at 8,232 for a top-512 over the four chips in two exchanges and
    a local pass;
  - the gather of the kept rows, 1.0 µs at 51 and 4.1 µs at 8,232 (2.1 MB at 512 GB/s);
  - attend 2.0 µs E, the gated exchange 2.2 µs, the output projection 5.0 µs and the write 0.9 µs M.

Every launch class is **serial-bound**: its chain is longer than its DRAM time, by 20 to 31 µs. The classes compare as follows.

| Class | n | DRAM µs (51) | Serial µs (51) | Practical µs (51) | Practical µs (8,232) |
|---|---:|---:|---:|---:|---:|
| gdn+out | 1 | 34.8 | 59.5 | 59.5 | 59.5 |
| gdn+tail+proj+out | 23 | 60.5 | 87.9 | 87.9 | 87.9 |
| gdn+tail+out | 12 | 38.4 | 69.7 | 69.7 | 69.7 |
| qsa+tail+proj | 11 | 75.9 | 98.6 | 98.6 | 108.1 |
| qsa | 1 | 50.2 | 70.3 | 70.3 | 79.8 |
| Outside the launches | | 431.1 | 73.3 | 436.4 | 436.4 |

Outside the launches, the DRAM time is the larger part, and the LM head alone is 332.3 µs at its busiest bank.

**The practical optimum** a step is therefore:

| Practical optimum (µs a step) | 51 tokens | 8,232 tokens |
|---|---:|---:|
| As built (40 streamers, HiFi4), one launch after another, at 512 GB/s (E) | **4,508.1** | **4,622.1** |
| The same at 460 GB/s (E) | 4,554.5 | 4,674.1 |
| One program streaming the next launches' weights during the chain, as built (E) | 4,145.0 | 4,259.0 |
| Matvecs at HiFi2 over 110 cores, one launch after another, banks as dealt today (E) | 3,633.6 | 3,693.0 |
| Matvecs at HiFi2 over 110 cores, one program, at 512 GB/s (E) | 3,201.0 (= the DRAM floor) | 3,255.5 (= the DRAM floor) |
| Matvecs at HiFi2 over 110 cores, one program, at 460 GB/s (E) | 3,562.8 (= the DRAM floor) | 3,623.5 (= the DRAM floor) |

Read the first row as "the best this design can do": it keeps the build's compute choices and launches one layer at a time. Read the
last two rows as "the best this machine can do". With compute made about 5.5 times cheaper and the stream never pausing, the
token-dependent chain (2,992 µs, E) falls below the stream (3,201 µs), and the step becomes DRAM-bound.

## 4. Where today's time goes

The gap tool reads a run's `hybrid.json` and finds the time of each launch from the hub's stamp words of the layers the run timed
alone. A layer that was timed counts as measured. A layer of the same class that was not timed takes the class median, also
measured. A class that no timed layer belongs to is put together from timed layers of the same kind and the same tail, and is marked
as estimated. The time outside the launches is what remains of the traced step after the 48 windows and 48 launch boundaries. A
boundary is taken as 11.8 µs (M, NOTES.md 24: what the step gained per removed boundary).

The saved runs time layers 3, 4, 44 and 47. That covers the two largest classes and layer 47 directly. Layer 0 and the 12 GDN
launches without a projection are therefore estimated. Lane 0's `--time-layers` run of all 48 layers replaces every estimate with a
measurement, and the tool needs no change for it.

Per launch class, today against both floors (µs a launch):

| Class | n | Today, 51 | Today, 8,232 | How | DRAM | Practical | Today's share of practical |
|---|---:|---:|---:|---|---:|---:|---:|
| gdn+out | 1 | 124.3 | 124.0 | E, put together | 34.8 | 59.5 | 48 % |
| gdn+tail+proj+out | 23 | 163.0 | 162.8 | M (layers 4, 44) | 60.5 | 87.9 | 54 % |
| gdn+tail+out | 12 | 143.3 | 142.0 | E, put together | 38.4 | 69.7 | 49 % |
| qsa+tail+proj | 11 | 201.5 | 229.2 | M (layer 3) | 75.9 / 80.4 | 98.6 / 108.1 | 49 % / 47 % |
| qsa | 1 | 162.1 | 185.0 | M (layer 47) | 50.2 / 54.7 | 70.3 / 79.8 | 43 % |

At the step level:

| µs a step | 51 tokens | 8,232 tokens |
|---|---:|---:|
| Today's step (M: `full-rowsilu2r51-20261219T042412Z`, `full-rowsilu28k-20261219T043315Z`) | 9,907.0 | 10,197.5 |
| Of which the 48 hub windows (M where timed, else as above) | 7,971.3 | 8,277.9 |
| Of which the 48 launch boundaries (M, 48 x 11.8) | 566.4 | 566.4 |
| Of which outside the launches (derived: the remainder) | 1,369.2 | 1,353.2 |
| **Today as a share of the DRAM floor at 512 / 509 / 460 GB/s** | **32.3 / 32.5 / 36.0 %** | **31.9 / 32.1 / 35.5 %** |
| **Today as a share of the practical optimum as built** | **45.5 %** | **45.3 %** |
| Today as a share of the machine's practical optimum (HiFi2 over 110 cores, one program, 460 GB/s) | 36.0 % | 35.5 % |

The 1.37 ms outside the launches is close to the 1.5 ms that NOTES.md section 12 gives for "the rest" of an earlier hybrid step.

### The gaps ranked by µs a step (51 tokens; 8,232 in brackets)

The gaps add up to today's step less the practical optimum as built: 5,399 µs at 51 tokens (5,575 at 8,232).

| # | Gap | µs a step | Today a launch | Floor | What closing it needs |
|---:|---|---:|---:|---:|---|
| 1 | GDN heads (pre-step), 36 launches | 1,571 (1,598) | 58.6 M | 15.0 E | The heads' DRAM reads finish 26.3 µs after the hub starts (M, word 29) for 1.94 MB a chip, about 74 GB/s: they are bound by latency, not bandwidth. Read one row a ring slot instead of 32, and read q and k once. Read the state ahead during the previous launch. Run the conv, norms and gates on row 0 only (today 21.2, 7.7 and 6.2 µs, NOTES.md 25b). Run the recurrence on four cores a head (5.9 µs against 9.2). |
| 2 | Outside the launches | 933 (917) | 1,369 M, derived | 436 E | The LM head at bandwidth is 332 µs. Today's chunked LM head took about 786 µs on September's p150 (`decode_matmul.py:45` via LM_HEAD.md, about 215 GB/s), which is about half this gap. The embedding, layers 0 and 1, PLE and the mixer belong in the program. |
| 3 | QSA attention (pre-step), 12 launches | 895 (1,108) | 108.5 (135.8) M | 33.9 (43.4) E | The projection at its compute: 12 µs against 26.5 µs measured for input and projection (NOTES.md 23). Selection as one top-512 in two exchanges: 6.4 µs E against four rounds of 9.2 to 10.0 µs plus 9.6 µs of lists. Partial sums near the rows' DRAM time: 4.1 µs at 8,232 against 26.7 µs. |
| 4 | Launch boundaries, 48 | 566 (566) | 11.8 M | 0 | One loaded program for all 48 layers (stage 3). |
| 5 | GDN router and top-10 | 225 (169) | 12.5 M | 6.2 | X3 takes 3.7 µs against 2.2 µs at the exchange floor. Logits to ids take 4.5 µs against a 2.0 µs top-10 and 0.5 µs ids out. |
| 6 | GDN output projection and u | 216 (118) | 15.7 (13.0) M | 9.7 | The gated all-gather at its 2.2 µs exchange floor and the 100 tiles a streamer at their 5.0 µs of compute. The phase varies between runs (13.0 µs at 8,232), so part of it is waiting. |
| 7 | GDN next layer's GR read to X12 | 199 (162) | 12.7 M | 7.0 | Residual write, norm and GRD back to back, and X12 at 3.0 µs. |
| 8 | GDN experts, X4, residual | 142 (192) | 24.0 M | 20.0 | Already at 83 % of its floor. The floor is the HiFi4 compute of 300 tiles a streamer. HiFi2 or more cores lower the floor itself. |
| 9 | GDN rest of the read and the next projection | 108 (134) | 26.0 M | 21.3 | Compute-bound: 4 of the 130 units of 80 tiles on the busiest streamer at HiFi4 is 16.0 µs. Lowering it takes more cores or HiFi2. |
| 10 | GDN handoff | 91 (91) | 3.0 M | 0.5 | Word 30 to word 0 is the hub's read of the heads' output rows. It should be one round trip. |
| 11 | GDN MLP GR read | 84 (152) | 10.4 M | 8.1 | Close to its floor. |
| 12 | QSA rest of the read and the next projection | 66 (67) | 27.4 M | 21.3 | As in row 9. |
| 13 | QSA router and top-10 | 61 (56) | 11.3 M | 6.2 | As in row 5. |
| 14 | QSA experts, X4, residual | 59 (63) | 24.9 M | 20.0 | As in row 8. |
| 15 | QSA next layer's GR read to X12 | 53 (51) | 11.8 M | 7.0 | As in row 7. |
| 16 | QSA MLP GR read | 49 (54) | 12.2 M | 8.1 | As in row 11. |
| 17 | GDN rest of the read, no projection, 12 launches | 39 (40) | 6.4 E | 3.1 | As in row 7. |
| 18 | QSA u | 33 (32) | 4.3 M | 1.5 | Fold the attention output into the residual with no extra round trip. |
| 19 | QSA handoff | 8 (7) | 1.1 M | 0.5 | |

The first four rows are 3,965 µs at 51 tokens (73 % of the gap) and 4,189 µs at 8,232 (75 %). They are the attention side and the
launch structure, which run at 3 to 4 times their floors. The MLP phases (rows 5, 7, 8, 9 and 11 to 17) run at 1.2 to 2 times theirs.

## 5. What 99 % of each optimum would require

| Optimum | 51 tokens | 99 % of it | 8,232 tokens | 99 % of it | Cut from today |
|---|---:|---:|---:|---:|---:|
| DRAM floor at 512 GB/s | 3,201.0 | 3,233.3 | 3,255.5 | 3,288.4 | 6,674 / 6,909 µs (67 %) |
| DRAM floor at 509 GB/s | 3,219.8 | 3,252.3 | 3,274.7 | 3,307.8 | 6,655 / 6,890 µs |
| DRAM floor at 460 GB/s | 3,562.8 | 3,598.8 | 3,623.5 | 3,660.1 | 6,308 / 6,537 µs (64 %) |
| Practical optimum as built | 4,508.1 | 4,553.6 | 4,622.1 | 4,668.8 | 5,353 / 5,529 µs (54 %) |

- **99 % of the practical optimum as built (4.55 ms at 51 tokens)** means closing all 19 gaps in section 4 to within 45 µs in total.
  That is less than 1 µs a launch over every phase. Several of the floors are estimates whose own uncertainty is larger than that,
  so 99 % of this optimum is below the resolution of the estimate. A target of 90 % (5.01 ms) is the meaningful one. Closing the
  first four gaps (heads, outside, QSA attention, boundaries) reaches 5.94 ms, 76 % of the optimum. Reaching 90 % also needs about
  two thirds of the remaining 1,433 µs, which sits in the MLP phases.
- **99 % of the DRAM floor** means a step of 3.23 ms at 512 GB/s or 3.60 ms at 460 GB/s. Three things must hold at once:
  - every launch must be DRAM-bound with no exposed chain, which needs one program in which the next launches' weights stream
    while the chain runs;
  - the token-dependent chain must total less than the stream, which needs the matvecs about 5.5 times cheaper than today's HiFi4
    on 40 streamers (HiFi2 over 110 cores gives 2,992 µs E against the 3,201 µs stream) and every pre-step at its estimated floor;
  - DRAM must sustain 99 % of the chosen bandwidth while the cores compute.

## 6. Is 99 % of the DRAM floor physically reachable here?

**No, not for the 512 GB/s floor, and only marginally for the 460 GB/s floor.**

1. **Bandwidth.** 99 % of the 512 GB/s floor needs 507 GB/s sustained while the cores compute. The best streaming measured with
   compute is 460 GB/s (89.8 % of peak, NOTES.md 8b). Only the reader-only bench, with no compute, reaches 509 GB/s (99.4 %). Even a
   perfectly overlapped step at 460 GB/s is 3,562.8 µs, which is 89.8 % of the 512 GB/s floor. So 99 % of the 512 GB/s floor
   would need a streaming rate that nothing on this machine has shown while computing.
2. **The serial chain.** As built, the token-dependent chain alone is 4,145 µs a step (E). That is 129 % of the 512 GB/s floor, and
   it holds even if every weight byte is hidden. No amount of overlap brings the build's current compute choices within 99 % of the
   DRAM floor. Only with matvecs about 5.5 times cheaper (HiFi2 over 110 cores, E) does the chain fall to 2,992 µs, 93.5 % of the
   stream. That leaves 6.5 % of slack for everything the estimate leaves out.
3. **The router dependency.** The routed experts are 20 % of the step's bytes (332 MB, 648 µs at peak). They cannot be read before
   the router's top-10 for the same layer. That top-10 comes about 40 µs (E) into a GDN launch's chain (heads, output projection,
   GR read, router). To stay DRAM-bound, the program must keep the other banks' streams busy with the next launches' fixed weights
   for those 40 µs. That needs about 20 MB a chip of L1 buffer (40 µs x 512 GB/s, E), on top of today's L1 use.

So the highest defensible target on this machine is the 460 GB/s floor: 3.56 ms at 51 tokens and 3.62 ms at 8,232, which is 2.8
times faster than today. Reaching 99 % of it (3.60 ms) needs one program, cheaper matvecs and the attention side at its floors all
together. Against the design as built, the ceiling is the practical optimum of 4.51 ms. Today stands at 45.5 % of that and at
32.3 % of the 512 GB/s floor.

## 7. Tests

`test_roofline.py` runs on the CPU. On the QuietBox under `bin/offchip`, all 19 tests run, with none skipped.

- **Against the checkpoint's shapes.** The tests read the safetensors headers only, never the weights. They check that four
  chips' shares of each tensor add up to the whole tensor. The tensors covered are:
  - the GR pairs, the router and the shared-expert gate;
  - the shared expert and the routed experts;
  - the GDN projections, output projection, state and conv;
  - the QSA projections, including the replicated index key and the key and value shared by two chips;
  - the LM head, the final mixer, PLE, and the layers 0 and 1 projections and GR pairs.
- **Sums.** The plans total 3,220, 4,900, 19,300 and 13,600 tiles, and the step totals lane 4's 729,440 fixed tiles. The bank
  tallies sum to the plan, and the projection deal spreads the banks to within 100 tiles. The items sum to the launches. The chips differ only by
  QSA's key rows, which add up to all the rows. QSA's reads at 51 and 8,232 tokens match hand counts.
- **Against the build.** The per-streamer tiles of `oneshot.launch_plan` (all five classes) and `qlayer.layer_plan` equal the
  tool's. The constants of `layer` and `oneshot` match. These tests are skipped where ttnn does not import.
- **The gap tool.** It reads the best 51-token run and gets the step (9,907.0 µs), the timed layers, layer 4's window (162.3 µs
  from words 31 and 18 of chip 0) and the gaps adding up to step less optimum. It reads the 8,232-token run, parses `bench.log`,
  and handles a synthetic run with all 48 layers timed, where every row comes out measured.

## 8. What I could not find

- **No in-trace time for the work outside the launches or for one boundary.** The 1,369 µs outside is a remainder. The 11.8 µs a
  boundary is one measurement (NOTES.md 24), applied to all 48 boundaries. A trace with device stamps around today's ops and the
  first launch would split them.
- **No recent time for the LM head alone.** The only one on record is the September p150 figure quoted in LM_HEAD.md (about 786 µs
  for the eight chunk calls), and it was used here only to size gap 2.
- **No timed layer for three classes.** Layer 0 and the 12 GDN launches without a projection have no timed layer in the saved runs,
  so their windows are estimated. Lane 0's `--time-layers` run of all 48 layers will replace them.
- **No standalone measurement of the estimated floors.** These are the GDN heads on one row, QSA's two-exchange top-512, the
  attend, and the hub's small steps (norms, gates, top-10). Each carries the E mark and its basis in `roofline.py`'s `FLOORS`.
- **No per-token routing ids in the saved runs.** They are not needed for the floor: each chip reads a quarter of every selected
  expert, spread over all eight banks, so the per-chip and per-bank bytes do not depend on the routing.
