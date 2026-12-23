# Persistent Flash-Next decode spike: working notes

Owner: Claude (for the owner). Started 2026-12-17. The go/no-go spike: one MoE layer plus its gated-residual (GR) read,
gate and write, as a single persistent tt-metal program on the 1x4 QuietBox mesh. Gate: 70 µs or less per layer, at
today's PCC/KL bounds.

Status lines are newest first. Each section says what is known (with file:line) and what is next.

## 0. Status

- 2026-12-20 01:50Z: **THE FUSED-KERNEL SERVER'S SWEEP: DECODE 130 TO 143 TOKENS A SECOND AT EVERY CONTEXT TO 30K, 2.6 TO 2.9 TIMES
  THE SERVED PATH WITH MTP-4; THE FIRST TOKEN 4.5 TO 11 TIMES SLOWER** (the prompt goes through the decode step at 7.5 ms a token).
  `/data/q38-validate/evals-20261220-persistent`, 16 requests, no error; 185 W decoding, 1.40 J a token against 4.0. The test
  server stays up on 127.0.0.1:8012 (tmux `persist-srv8012`); production is down.
- 2026-12-20 01:15Z: **THE FUSED-KERNEL SERVER RUNS: READY ON PORT 8012, FIRST ANSWER COHERENT AT 137 TOKENS A SECOND** (A2; the
  main checkout on branch `serve/next` = `wt/next` plus the server lane's seven commits; `serving/run_test_server.sh`). The
  first start (00:54Z) took 10 min, most of it the launches' weights (10 s a layer); its server was a child of my start script
  and ended with it after the first answer, so the board was reset (`reset_if_needed.py`, 42.7 s) and the server restarted in
  its own tmux session (`persist-srv8012`, `tmp/srv8012.sh`). The TTFT and decode sweep (`persist-ttft2q`) waits for READY.
- 2026-12-20 00:05Z: **A1 IS DONE: THE QSA LAUNCH WITH ITS POSITION ON THE DEVICE IS BIT-EQUAL AT 51 TOKENS AND AT 2,088**
  (`persist-posq`: 1,926 of 1,926 arrays at 2K, 480 of 480 QSA launches; 7.358 ms against 7.342). On the integration lane
  `wt/next` (`a6a631d527`, `f963963243`). Waiting on the server-side lane (`wt/srv2`); then A2, the test server on port 8012.
  The production server is down; the chips are free.
- 2026-12-19 23:45Z: **A1 PASSES AT 51 TOKENS: THE QSA LAUNCH WITH ITS POSITION ON THE DEVICE IS BIT-EQUAL** (`wt/pos` `e3e090239d`;
  all five arrays, 51 of 51, 612 of 612 QSA launches consistent; 6.640 ms a step against 6.628). The first run (21:31Z) failed:
  the position's DRAM read landed at a hub offset with the wrong 64-byte alignment; fixed by moving the slot to 448. The
  2,048-token check is running. The server-side lane (`wt/srv2`) was stopped by a usage limit at about 21:40Z and resumed at
  23:30Z. A note from another session at 23:27Z asked for the TTFT and tokens-a-second run; that run on the served path was
  done at 21:06-21:30Z (the baseline below), and the owner's later instruction (21:15Z) is the fused-kernel server, so the
  production server stays down while the chips are on this work.
- 2026-12-19 21:35Z: **A1 IS BUILT AND ON THE CHIPS: THE QSA LAUNCH READS ITS POSITION FROM THE DEVICE** (`wt/pos` `35ce3be304`,
  `QsaStep.position_source = "device"`; section 27). 473 tests, the union's streamer kernel and the hub blocks build on the
  mock. `persist-posq` runs the 51 tokens and a 2,048-token context against the runtime-argument build. The server baseline is
  in (`/data/q38-validate/evals-20261219`: the same TTFT and tokens a second as on 12-15); the production server was stopped
  again at 21:31Z for the probe, as the owner was told it would be. A parallel off-chip lane (`wt/srv2`) is preparing the
  server side of A2.
- 2026-12-19 21:20Z: **NEW DIRECTION FROM THE OWNER (21:10Z and 21:15Z): GET THE FUSED-KERNEL SERVER PREPARED, AND AN MTP BUILD OF
  IT READY.** Section 29 is the plan. The owner first asked for the server and for TTFT and tokens a second; the production
  unit `qwen38-server-256k` was started at 21:05Z (ready in 81 s) and the first report's sweep is running against it as the
  baseline (`/data/q38-validate/evals-20261219`). The 32,640-token benchmark was stopped at 1,024 tokens to free the chips.
  The production server stays up until the first chip probe of the new work needs the chips. New work is built on the
  published commit (`c73cce371f`), not on the old working branch.
- 2026-12-19 20:55Z: **PUBLISHED: THE PERSISTENT DECODE PREVIEW** (the owner's instruction of 19:15Z and 19:40Z, which lifts the
  earlier "push nothing" for this release). On the fork: branch `perf/persistent-decode` at `c73cce371f` (the served line
  `quietbox2` at `64e66f3053` plus three commits), annotated tag `qb2-persistent-decode-2026-12-19`, and a GitHub pre-release
  with the headline numbers. Nothing it adds carries the owner's name (files, authors, committers, the tagger, messages:
  checked before the push and again through GitHub's API after). The release's tree passed its own chip check (6.627 ms,
  bit-equal) and 492 device-free tests. How releases are organized: `docs/RELEASES.md`. **This working branch stays local**: its
  history holds earlier versions of the notes. A later change goes onto the published branch as a new commit on top of it
  (`wt/release`), never as a rebuild. Still running: the step at 32,640 tokens (`persist-rcq`); its row joins the report after.
  Open with the owner: whether to rewrite the fork's older branches, which carry the owner's name as author and committer.
- 2026-12-19 20:10Z: **THE MTP LANE'S BLOCKS PASS ON THE CHIPS, AND MULTI-ROW DECODE PROJECTS TO 1.4x-1.7x ON STRUCTURED OUTPUT**
  (`persist-mtpq`, section 27; `b1/MTP5.md` rewritten to the measured state). GdnRowsHead is bit-equal to production's rows scan
  and to one-row steps at 2, 3 and 5 rows; GdnCommit's rollback is bit-equal for every accept count tried; the rows scan takes
  75.4 / 80.5 / 90.6 µs a pass. The release is being prepared: the branch `release/persistent-decode` (the served line's head
  plus three commits, nothing of the owner's name in what it adds), `docs/RELEASES.md`, `persistent/README.md`. On the chips:
  `persist-benchq` (power, the step at 2,048 tokens), then `persist-rcq` (the release tree's 51 tokens, then 32,640 tokens).
- 2026-12-19 19:50Z: **THE HEAD STACK IS VALIDATED: 6.628 MS A STEP AT 51 TOKENS AND 7.349 MS AT 8K, BIT-EQUAL, A3 BYTE-IDENTICAL**
  (`persist-valq2`, `wt/headearly` `be8968e8a5` = the main branch's code; section 27). 8K: all 1,926 arrays bit-equal to
  `full-rowsilu28k`'s, 480 of 480 QSA launches, 3.99 times the eager body. These are the validated best flags now: the milestone's
  with `--fuse-gdn-norms-half --fuse-gdn-early gate_rows,gates_early,state_late,norm_own`. The owner's instructions of 19:15Z and
  19:40Z: finish the MTP work, organize the releases, run benchmarks as for the first release, publish, and keep the owner's name
  out of anything published. Queued on the chips: `persist-hstepq` (the head's zones in the step), `persist-mtpq` (the MTP lane's
  probes), `persist-benchq` (board power, the step at 2,048 and 32,640 tokens).
- 2026-12-19 18:30Z: **The slot mirrors are bit-equal and no faster in the whole step (6.634 against 6.628 ms): not adopted.** The
  standalone timeline's first bound (the conv's inputs) is not the head's bound inside the step. `persist-valq2` is validating the
  four-part head stack (`wt/headearly` `be8968e8a5` = the main branch's code `d7be26e001`): A3, then 8K. Behind it `persist-hstepq`
  takes the head's zones inside the real step, by role (`wt/hstep`, measurement only). The owner asked about semaphores for stage 3:
  none needs freeing (section 27, "Semaphore slots").
- 2026-12-19 18:16Z: **6.628 ms a step with the gated norm on a core's own tiles** (`norm_own`, `be8968e8a5`; `persist-early2q`): bit-equal,
  51 of 51 (6.639 with three parts). The best 51-token build is now `wt/headearly` with `--fuse-gdn-norms-half --fuse-gdn-early
  gate_rows,gates_early,state_late,norm_own`: 48.3 % of the DRAM floor, 68.0 % of the practical optimum. On the chips next:
  `persist-mirrorq` (the older ring slots from mirrors, `wt/mirror` `8c88a27230`: a five-step block probe, then the 51 tokens),
  then `persist-valq2` (A3 and 8K on whichever stack `mirrorq` chooses).
- 2026-12-19 18:05Z: **THE HEAD'S EARLY START IS BIT-EQUAL AND THE STEP IS 6.639 MS** (6.841 before; `persist-earlyq`, `wt/headearly`
  `7311dcbb7c`, `--fuse-gdn-early gate_rows,gates_early,state_late`): all five arrays bit-equal to `full-qsa51c`, 51 of 51; the
  heads' handoff 29.2 to 23.5 µs. 48.2 % of the DRAM floor, 67.9 % of the practical optimum. Without `state_late` 6.689 ms, so the
  receivers' state reads were queued ahead of the conv's reads in DRAM (50 µs). Next on the same lane: the gated norm's products on
  a core's own tiles (`norm_own`, `be8968e8a5`; `persist-early2q` running). Not yet at 8K or through A3.
- 2026-12-19 17:45Z: **The GDN heads' first 8 µs, measured: the gates are the head's critical first step, and they are slow for
  two fixable reasons** (`persist-hzonesq`, section 27). Built behind `--fuse-gdn-early` on `wt/headearly` (`7311dcbb7c`, 471
  tests, mock builds at X = 1 and 2): the decay gate on rows, the sender's gates pushed from inside its issue loop, a receiver's
  state reads after the conv's inputs. `persist-earlyq` is on the chips: the block probe for each part, the timelines, then the 51
  tokens. Expected 2 to 5 µs a GDN launch (70 to 180 µs a step) if bit-equal.
- 2026-12-19 17:25Z: **The norms' roundings in DST (a tie away from zero) are bit-equal at 51 tokens: 6.841 ms, 13 µs less** than the
  milestone build (`persist-halfq`). On the main branch behind `--fuse-gdn-norms-half` (`9434620dfe`); it joins the best flags after
  its own 8K and A3. The heads' handoff moved by 0.3 to 0.7 µs only: the norms' round trips were not on the heads' path the way
  their zone time suggested.
- 2026-12-19 17:15Z: **MILESTONE: THE BEST BUILD IS 6.854 MS A STEP AT 51 TOKENS AND 7.577 MS AT 8K, BIT-EQUAL, A3 BYTE-IDENTICAL** (section
  28, the executive architectural summary). 8K: all 1,926 arrays bit-equal to the last 8K run, 480 of 480 QSA launches, 3.87 times the
  eager body. The route-only launch that 8K needed is on the main branch (`3daa07f090`). 46.7 % of the DRAM floor, 65.8 % of the
  practical optimum as built; the 99 % is not reachable on this design. In progress: the heads' norm roundings in DST, a tie away from
  zero, which **passed the block probe** (the packer's rule); its 51 tokens are running.
- 2026-12-19 16:20Z: **The norms' roundings toward zero fail the block probe** (the state by 2.3e-3, more than the round to nearest
  even's 9.9e-4), so the packer rounds to nearest and its tie rule is what is left; a tie-away variant (`GDN_NORMS_HALF`, `wt/normtrunc`
  `8ad9b4a131`) is queued behind the 8K rerun, which is on the chips now.
- 2026-12-19 16:10Z: **A3 passes on the best build**: `gates-hybrid.json` byte-identical to the last A3 run's
  (`persist-gates2q`, `wt/stack3`, against `full-gates-rowsilu2`). Running: the norms' probe, then 8K on `wt/ronly`.
- 2026-12-19 15:55Z: **The 8K run of the best build stopped at layer 3 with a refusal, not a wrong result**: during the 8,192-token
  prefix a QSA layer's route launches alone (today's attention before it), outside `layer_route`, where helper cores cannot run.
  Fixed in `wt/ronly` `c62818d6d6`: that launch is now built as the layers' program too (`Union.program(route_only=True)`). 8K
  is requeued on it (`persist-best8k2q`) after A3 and the norms' probe.
- 2026-12-19 15:45Z: **The best build profiled** (`persist-prof5q`): 84 programs a step, 47 launches at 123 µs on average, 0.95 ms
  outside them (the LM head 372 µs, the PLE 225, the eager reads of layers 0 and 1 about 219 with 48 µs of program-change gaps, the
  final mixer 69). The PLE gate is 37 µs (54 before). Built and queued behind 8K and A3: the heads' norm roundings in DST toward
  zero (`wt/normtrunc` `dc99e68c66`).
- 2026-12-19 15:30Z: **The best build is 6.854 ms a step, bit-equal** (`persist-best3q`, `wt/stack3`: helpers, the final mixer on BF8,
  split links, the PLE gate's rows; 46.7 % of the 512 GB/s DRAM floor, 51.9 % of the 460 GB/s floor, 65.8 % of the practical optimum as
  built). All of it is on the main branch (`ec0de8b79f`). **The best flags**: `--path hybrid --tail --proj --outproj --fixed bf8 --qsa
  --fuse --fuse-gdn --fuse-gdn-hold reads --fuse-gdn-split 2 --fuse-gdn-row-sfpu 2 --fuse-gdn-packed --fuse-gdn-packed-taps
  --fuse-gdn-gates-first --hub-blocks --fuse-gdn-row-ops --fuse-gdn-out-hub --expert-fidelity HiFi3 --fuse-gdn-fast-reads
  --fuse-gdn-rec-merged --one-program --skip-rout --fuse-gdn-norms-paired --ple-full-row --ple-proj --lm-head logits --helpers 40
  --split-links --ple-gate-rows --allocated-context 262144`, under `QWEN38_FUSED=final_mixer`. Running on it: the zoned profile,
  then 8K and A3.
- 2026-12-19 15:20Z: **The PLE gate's rows are bit-equal at 6.865 ms (19 µs less) and adopted; the fabric's single-erisc mode is
  slower (7.017 ms) and not adopted.** Neither of the two readings of the exchanges' stamps held: the times a chip are the same with
  a link a direction and with no idle context switches. Running on `wt/stack3` (helpers, final mixer, split links, gate rows): the
  stacked 51 tokens, the zoned profile, 8K, A3.
- 2026-12-19 15:00Z: **Split links are bit-equal and worth only 11 µs** (6.873 ms), so the routers' sharing of a link was not the
  exchanges' cost. tt-metal's fabric router on Blackhole leaves for base firmware whenever it has been idle for 32 loop passes,
  and its sending and receiving eriscs both stop while it does; `persist-aeriscq` runs the best build with that mode off
  (`TT_METAL_DISABLE_MULTI_AERISC=1`, tt-metal's own switch). Running: the PLE gate's rows.
- 2026-12-19 14:47Z: **The best build is 6.884 ms a step, bit-equal** (`persist-best2q`: the helper cores and the final mixer on BF8
  together; 46.5 % of the 512 GB/s DRAM floor, 51.7 % of the 460 GB/s floor, 65.5 % of the practical optimum as built). Its flags are
  the 7.193 build's with `--helpers 40`, under `QWEN38_FUSED=final_mixer`; the code is the main branch's.
- 2026-12-19 14:45Z: **Two more bitwise levers built and queued**: `--split-links` (`wt/split` `ad441ca07b`: each hub's backward
  exchanges on the other hub's fabric link, from the exchanges' stamps; host side only) and `--ple-gate-rows` (`wt/plerows`
  `e534e214df`: the PLE gate's 179 whole-tile SFPU calls on the four branch rows). Queue: the stacked build with the final mixer,
  split links, the gate rows, the zoned profile, then 8K and A3 on the best build.
- 2026-12-19 14:27Z: **The lead launches cannot be bit-equal to the reference** (`persist-leadchkq`): the tail read's arithmetic and
  today's read's give different bits for the same residual (170 to 460 of a chip's 640 block values, by BF16 steps; the injection by
  two BF16 steps), and the reference runs today's read for layers 0 and 1. They stay off (106 µs measured) unless speedups are
  judged by the accuracy gates. Queue: the exchanges' stamps, the stacked build with the final mixer, the zoned profile, then 8K and
  A3 on the best build.
- 2026-12-19 14:20Z: **Helper cores: 6.949 ms a step, bit-equal** (`persist-helpq`, 244 µs less than the stacked 7.193; 46.1 % of the
  512 GB/s DRAM floor, 51.2 % of the 460 GB/s floor, 64.9 % of the practical optimum as built). On the main branch (`e5a0b1e50e`, with the
  lead commit `be4dbe7588`, whose flag stays off). The best flags are now the 7.193 build's with `--helpers 40`; `persist-best2q` adds
  the final mixer on BF8 to it.
- 2026-12-19 14:15Z: **The stacked best build is 7.193 ms, bit-equal** (`persist-bestq`; 44.5 % of the 512 GB/s DRAM floor, 62.7 % of the
  practical optimum). The lead launches run at **7.087 ms but are not bit-equal** to the reference (not adopted): a tail step keeps the
  injection as FP32 where today's read, which the reference runs for layers 0 and 1, hands on BF16, and its block input was only ever
  checked against today's read by tolerance; `persist-leadchkq` compares them bit for bit, `wt/lead3` holds the BF16 fix for the
  injection. Running or queued: helper cores, the lead check, the exchanges' stamps, a zoned step profile.
- 2026-12-19 13:55Z: **The streamers' stamps redraw a GDN launch**: the next projection's weights are in L1 before its GO, and its
  phase (13.6 µs) is the compute of the ten streamers that multiply four of its 130 output tiles; the experts' 18 µs is DRAM at full
  bandwidth; about 46 µs is the hub's serial steps between phases. **Helper cores** (`wt/helpers` `2b4ec4ff44`, `--helpers 40`: idle
  cores take a share of both projections' output tiles, bitwise by construction, about 300 µs a step expected) are built and queued
  (`persist-helpq`). The fused final mixer on BF8 is bit-equal at 7.406 ms (31 µs less) and on the main branch (`0f0fc4fd34`).
- 2026-12-19 13:30Z: **The PLE projections as one launch and the block-copy reorder are bit-equal on the chips**: 7.423 ms
  (`--ple-proj`, 14 µs less than 7.437, not the 55 expected) and 7.393 ms (the next projection's GO before the block's DRAM copy,
  44 µs less). Both are on the main branch (`815dfc0b6e`, `d7e4dcb829`; 441 tests pass). Stacked with the LM head the best build
  should be about 7.19 ms; `persist-bestq` measures it. The lead launches for layers 0 and 1 are built (`wt/lead2`, 443 tests, every
  hub variant mock-built) and queued as `persist-leadq`.
- 2026-12-19 13:10Z: **The LM head as one launch is bit-equal on the chips: 7.290 ms a step** (`runs/full-lmblock351-20261219T125453Z`,
  `--lm-head logits` on the 7.477 build without `--ple-full-row`, so 187 µs less; all five arrays bit-equal, the logits included, 51 of
  51). Cherry-picked onto the main branch (`cca43fc165`, `8413986bcb`, `c01e95299f`; 434 tests pass). With `--ple-full-row` the best
  build should be about 7.25 ms; the runs queued behind it (PLE projections, block-copy reorder, fused final mixer) each measure
  against 7.437 ms.
- 2026-12-19 12:40Z: **7.437 ms a step at 51 tokens, bit-equal** (`runs/full-plerow251-20261219T122455Z`: the PLE row uploaded
  whole, on the 7.477 build; all five arrays and 51 of 51). The LM head op ran at 7.300 ms with values 16 to 31 of each logits tile
  wrong (the 1x32 partials reload); fixed as an in-place TF32 cut and requeued. The PLE projections as one launch are built and
  queued.
- 2026-12-19 11:35Z: **7.477 ms a step at 51 tokens, bit-equal** (`runs/full-normfix51-20261219T111642Z`: the paired l2 norms,
  fixed, on the 7.559 build; all five arrays and 51 of 51). 42.8 % of the DRAM floor, 60.3 % of the practical optimum as built.
  Best flags now add `--fuse-gdn-norms-paired`. The head split at 4 was bit-equal and slower (7.621), not adopted. Queued: the
  LoFi timing run, then the LM head op replaying today's K blocks (`wt/lmblock`), which should make its logits bit-equal.
- 2026-12-19 11:15Z: **7.559 ms a step at 51 tokens, bit-equal** (`runs/full-routskip51-20261219T104557Z`: the residual skip on
  stage B). 42.3 % of the DRAM floor, 59.7 % of the practical optimum as built. The step's profile puts 1,344 µs outside the fused
  launches (the LM head 577, the PLE 273, layers 0 and 1's eager pieces about 260, the final mixer 111). On the chips: the head
  split at 4, the paired-norms fix, then a timing-only run at LoFi to see which route phases are compute-bound (section 27).
- 2026-12-19 10:50Z: **7.784 ms a step at 51 tokens, bit-equal** (`runs/full-oneprog51-20261219T103458Z`: stage B, every layer's
  launch one program, on the head-levers stack's 8.336 ms build). That is 41.1 % of the DRAM floor (3.20 ms) and 57.9 % of the
  practical optimum as built (4.51 ms). The paired-norms bug is found and fixed off-chip (`663436517b` on `offchip/normfix`: a
  2-norm reservation in buffers the gated norm shares straddled the buffer's end). On the chips now: the residual skip, then the
  one-step profile, the head split at 4, and the paired-norms probe and 51 tokens (section 27).
- 2026-12-19 10:25Z: best bit-equal step **8.432 ms** (the gated rows into the hub's slot). Built on the main branch, each behind
  its own switch: stage B, every layer's launch as one program (`--one-program`, about 0.56 ms expected), and the tail layers
  skipping the residual's DRAM copy (`--skip-rout`, about 0.2 ms). Fixed: the fast reads with the projection in L1, and stage A's
  hub-argument bug. Queued on the chips in this order: the head-levers stack, stage B, the residual skip, and a one-step device
  profile of the work outside the launches (section 27).
- 2026-12-19 09:40Z: **the launch boundaries are program changes, not launches** (`tail2q`'s launch ring, below): a launch costs
  1.7 µs when the next layer runs the same program and 16 to 18 µs when the program changes, because tt-metal keeps a program's
  kernel binaries in the workers' 70,656-byte config ring only while it is the last one resident, and a route program is about 64 KB
  on the hub core. 35 of the 47 in-step boundaries change programs: about 600 µs a step. One program for every layer launch (stage 3's
  binaries without its layer table) is the largest bitwise lever left; design under way. Also queued: the gated rows rerun (an
  assembly bug, fixed as `50c600fcb0`) and the four head levers as one stack.
- 2026-12-19 09:20Z: **8.532 ms a step at 51 tokens, bit-equal** (`runs/full-gates51-20261219T085236Z`: the heads' gates before
  the conv, `10a86d77e1`, on the 8.549 build). 37.5 % of the DRAM floor, 52.8 % of the practical optimum. Queued: the launch ring and
  tail stamps (measurement), the gated rows into the hub's L1, the reader's zones, the stateful reads, the paired l2 norms, the norms'
  roundings in DST, the 47 layers timed alone.
- 2026-12-19 08:55Z: **8.549 ms a step at 51 tokens, bit-equal** (`runs/full-allkept51-20261219T083943Z`: QSA's attention
  skips the selection's four rounds when every block is kept, `5324b7a399`, on top of the 8.973 build). That is 37.4 % of the DRAM
  floor (3.20 ms) and 52.7 % of the practical optimum as built (4.51 ms). The LM head op on the 8.973 build gave 8.783 ms but is
  not bit-equal in the logits (it picks float64's token on the two rows where the heads differ); it waits for the owner's decision.
  Queued: the gates first, the launch ring and tail stamps (measurement), the gated rows into the hub's L1, the reader's zones, the
  stateful reads, the 47 layers timed alone.
- 2026-12-19 08:30Z: **8.973 ms a step at 51 tokens, bit-equal** (`runs/full-taps51-20261219T080818Z`: the conv taps packed at
  load, on top of the 9.107 build). That is 35.7 % of the DRAM floor (3.20 ms) and 50.3 % of the practical optimum as built
  (4.51 ms). Queued on the chips: the 47 layers timed alone, the LM head op in the whole step, QSA's all-kept path, the gates
  first, the gated rows into the hub's L1 (section 27) and a zoned measurement of the heads' reader.
- 2026-12-19 08:15Z: **9.107 ms a step at 51 tokens, bit-equal** (`runs/full-hifi351-20261219T075559Z`: the experts at HiFi3,
  with the hub blocks, the packed conv, the row-only steps and the set-up off the conv's path), from 9.907 at 06:00Z. That is 35.1 %
  of the 512 GB/s DRAM floor (3.20 ms) and 49.5 % of the practical optimum as built (4.51 ms); 99 % of the DRAM floor is not
  reachable here (section 27). On the chips now, each checked against `full-qsa51c` bit for bit: the packed taps, layers 1 to 47
  timed alone, the LM head op (not bit-equal by design: its own K order), the QSA attention without the selection's rounds when every
  block is kept, and the heads' gates before the conv.
- 2026-12-19 06:16Z: **STAGE 3, STEP 1 PASSES ON THE CHIPS: THE HUB BLOCKS ARE BIT-EQUAL TO TODAY'S HUB KERNELS** at the 24b build
  and at the best build, both built per variant and with every variant as runtime branches (12 tokens, ids, logits, hidden, final
  and all 48 layers' residuals; 432 GDN and 144 QSA launches swapped). New goal from the owner: keep going until the step is at 99 % of
  the theoretical optimum (section 27).
- 2026-12-19 05:22Z: **MILESTONE, THE GDN HEADS: 9.907 MS A STEP AT 51 TOKENS AND 10.197 MS AT 8K, 2.88X THE EAGER BODY** (`--fuse
  --fuse-gdn --fuse-gdn-hold reads --fuse-gdn-split 2 --fuse-gdn-row-sfpu 2`, 262,144 allocated), from 10.215 and 10.505 ms this
  morning. Bit-equal at both lengths (612 of 612 and 1,926 of 1,926 arrays), A3's gates byte-identical, and the 51-token times
  repeat to 1 µs. The executive architectural summary is section 26. The four off-chip lanes (LM head, serving, five-row MTP,
  stage 3's hubs) are merged as new files, none deployed.
- 2026-12-19 03:56Z: **THE GDN HEAD SPLIT AT 2 CORES A HEAD IS THE NEW BEST BUILD: 10.159 MS A STEP AT 51 TOKENS AND 10.450 MS
  AT 8K** (`--fuse-gdn-split 2`, 262,144 allocated), against 10.215 and 10.505 ms one core a head, and **29.33 ms for the eager body
  at 8K (2.81x)**. Bit-equal to the earlier builds at both lengths (612 of 612 and 1,926 of 1,926 arrays), and A3's gates file is
  byte-identical. The route hub waits 66.0 µs a GDN layer for its heads, against 70.8. Two whole-model runs that were meant to test
  the row-only SiLU ran a stale generated block (NOTES 25b, BUILDER-NOTES lesson 19); the fix (`e4ec85dc6c`) is bit-equal in the
  block probe at 1 and 2 cores a head, and its 51-token runs are under way. Lanes 2 (five-row MTP) and 4 (stage 3's hub blocks)
  started at 03:27Z, off-chip.
- 2026-12-19 02:22Z: **THE BEST BUILD HOLDS AT 8K AND THROUGH A3: 10.505 MS A STEP AT 8K** (`--fuse --fuse-gdn --fuse-gdn-hold
  reads`, 262,144 allocated), against 10.778 ms with only the QSA layers fused and **29.33 ms for the eager body (2.79x)**. All 1,926
  arrays of the 8K comparison bit-equal to the earlier 8K build, 480 of 480 launches consistent; A3's `gates-hybrid.json`
  byte-identical to the two earlier builds' (24c). The GDN heads still hold each GDN layer's route for 70.8 µs at 8K. Next: the GDN
  head split, built off-chip (25a), now on the chips: its phase probe, then bit-equality at X = 1, 2, 4.
- 2026-12-19 01:05Z: **EVERY LAYER ONE LAUNCH, 10.215 MS A STEP AT 51 TOKENS** (`--fuse --fuse-gdn --fuse-gdn-hold reads`; 10.628
  with nothing fused, 10.486 with the QSA layers fused), all five arrays bit-equal, 612 of 612 QSA launches consistent (24b). The GDN
  step's state reads no longer queue behind the route's weights: the route's fixed weights start when the twelve heads' reads are done.
  Two GDN layers as one launch (24c) are bit-equal too but no faster (10.445 and 10.222 ms with the two holds), so they stay behind a
  switch. Not yet run at 8K or through A3 in this form. New: `BUILDER-NOTES.md`, the running notes for a reusable fused-kernel builder
  (block interface cards, budgets, lessons, and the plan for the remaining work on and off the chips). Production server down; chips idle.
- 2026-12-18 23:00Z: **A QSA LAYER'S ATTENTION AND ITS ROUTE AS ONE LAUNCH, WRITTEN AS DEEPSEEK B1 BLOCKS: BIT-EQUAL TO TWO LAUNCHES,
  A3 BYTE-IDENTICAL; 10.49 MS A STEP AGAINST 10.63 AT 51 TOKENS, 10.78 AGAINST 10.81 AT 8K** (section 24, `persistent/b1/README.md`).
  At 8K the attention's own phases end 17 µs later beside the route's weight stream, which takes back most of the boundary's gain.
  Stage 3 step 1, a GDN layer's step and its route as one launch (24b), is bit-equal too, so every layer is now one launch, but 10.80 ms:
  the GDN step slows beside the route's stream. Next: hold that stream until the hub's first GO.
- 2026-12-18 21:05Z: **A3 ON QSA STAGE 2 PASSES IN THIS HARNESS: THE JSON RECORD EXACT, 9 OF 12 PINS MET AGAINST THE EAGER BODY'S 8 AT
  THE SAME 262,144 ALLOCATION** (section 23). The one record earlier than both the pin and the eager body is chat, a 0.625-logit tie at
  its second token that the cut build (section 14) already had. The eager body's streams at 262,144 equal its streams at 32,768 on all
  twelve records. Next: the attention and route launches as one launch, written as DeepSeek B1 blocks (section 24).
- 2026-12-18 20:40Z: **QSA STAGE 2 AT 8K: THE DECODE STEP WITH EVERY QSA LAYER'S ATTENTION AS ONE LAUNCH TAKES 10.81 MS AGAINST THE
  EAGER BODY'S 29.33 MS (2.71x), BOTH AT PRODUCTION'S 262,144 ALLOCATION** (section 23). At 51 tokens it is 10.63 ms against 28.53 ms
  (2.68x). The eager 26.65 ms in the entries below is at the harness's default 32,768 allocation, not production's, so the earlier ratios
  understate the gain. At 8K: 480 of 480 launches consistent piece by piece against float64; top-1 equals the eager body's on 39 of 40
  teacher-forced tokens, KL mean 4.7e-3 (the hybrid with today's QSA attention: 7.3e-3). Next: A3 on this build.
- 2026-12-18 17:40Z: **ONE QSA LAYER'S WHOLE ATTENTION AS ONE LAUNCH ON THE FOUR CHIPS: 124 µs AT THE LIVE 8K BLOCK COUNT, 164 µs AT 65,536
  BLOCKS; TODAY 815 µs ON PRODUCTION'S BODY** (section 22, the joined launch). From the layer input to the attention output, on inputs
  captured at 8,192 tokens: all six cases pass; the output is 1.3e-2 to 1.9e-2 from float64 where today's is 3.0e-2 to 4.0e-2. GDN step 1
  is done: whole step 13.68 ms against the eager body's 26.65 ms (section 15).
- 2026-12-18 16:55Z: THE 8K RUN, MEASUREMENT B ON REAL SCORES, AND THE FIRST PIECES OF QSA STAGE 1 (sections 17, 19, 22). On inputs
  captured at 8,192 tokens: gather, attention product, sums and gate 23.8 µs (today 269 µs of kernel time) and 1.7e-3 from float64
  (today 2e-2); index scoring 2.3 µs at 2,048 blocks and 11.7 µs at 65,536; selection 29.8 µs for 2,048 scores and 59.5 µs for a chip's
  quarter of 65,536. Each piece standalone; not yet one program. Production's 262,144 allocation costs about 290 µs a QSA layer.
- 2026-12-18 15:55Z: A3 WITH THE CUT, GDN BUILD STEP 1 (INPUT HALF), MEASUREMENT A, AND A CORRECTION TO THE QSA NOTE (sections 14, 15, 17, 18, 19).
  The cut path equals the pinned greedy records on 9 of 12 prompts (today's harness path on 7). A launch that also runs the next GDN
  layer's projection passes on four layers (115.7 µs against 92.4 without). The morning profile's QSA costs are for the 262,144-token
  allocation, not for 8K of context: past 2,050 tokens today scores and ranks every allocated block. The K/V gather is 5 to 8 µs.
- 2026-12-18 15:25Z: QSA DESIGN NOTE WRITTEN (section 16), from code and the morning profile only. At 8K, 82% of today's QSA time is in
  three programs bound by their own algorithms (selection 315 µs, sparse attention 268, scoring 80); 7.5% is DRAM-bound. Today's GDN
  step kernel and today's sparse attention kernel do not fit one core together, so GDN heads and QSA attention need disjoint cores.
- 2026-12-18 15:05Z: M5 STARTED, FIRST PIECE ON THE CHIPS (section 15): 8-bit weights run in the streamers' matmul and ring, at HiFi2
  too; block input 4.1e-3 to 5.5e-3 from float64 against 3e-3 with BF16. The build order for GDN is written down; nothing else of it is
  built.
- 2026-12-18 14:55Z: CUT AT ATTENTION WORKS (section 14). One launch now also runs the next layer's attention GR read: 92.5 µs a launch
  against today's 294 to 298 µs for the same work (3.2x; 147.5 µs before). Layers 2-5 with real attention: 204 of 204 launches consistent,
  153 tail reads within 4.5e-3 of today's read. **Whole step: 15.30 ms a token against today's 26.64 ms in the same window (1.74x).**
- 2026-12-18 05:20Z: M3 and M4 written up (section 12); box idle until 14:43Z (a CPU job had the host's memory). The whole 48-layer step with program B in every layer takes 17.33 ms a
  token against today's 26.65 ms in the same window (1.54x), at a 51-token context. Logits: top-1 equals today's on 49 of 51 tokens and
  the oracle's on 40 of 51 (today's path: 40 of 51). Greedy replay of the twelve A3 records: the json record matches on both paths; the
  hybrid parts from the CPU record where today's path does on 9 of 12. The cut-at-attention change is written but not compiled or run.
  No chip work until main says the box is free (a CPU job has the host's memory). The M5 GDN design note is section 13.
- 2026-12-18 01:40Z: M2 REACHED (section 11): layers 2-5 with real GDN and QSA attention, 51 tokens in order. Program B (the one-pair kernels,
  one launch a layer) is right on all 408 launches and a little closer to the oracle than today's path on every layer. The benchmark's
  two-pair scope takes 147.6 µs a launch against today's 294 to 298 µs (2.00x); as first built it took 185.8 µs. A launch costs about 41 µs
  beyond the kernels' own 51 µs. (The 150.5 µs first reported for the merged-range build came from a wrong build; see section 11.)
- 2026-12-18 00:55Z: NEW GOAL (the owner, via main): the full 48-layer decode at one row a step with real attention, measured. Five-row tuning is
  parked at 36404bc552's numbers. Design in section 10 (M1). Milestones M2 (layers 2-5), M3 (48 layers, logits, ms a token), M4 (gates).
- 2026-12-18 00:34Z: ONE MULTICAST A PHASE FOR ALL ROWS (8r): FIVE ROWS 131.3 µs (one pair) AND 163.2 µs (both), 2.46x and 2.30x today's
  5-row path. It bought 29.2 and 37.6 µs. 7,200 checksummed steps consistent, top-10 237 of 240, one row 49.98 and 63.52 µs. Five rows are
  still 32 µs above the 131 µs greedy break-even. Stopped here as main asked; chips idle, server down by instruction.
- 2026-12-18 00:18Z: five rows 160.5 µs (one pair) and 200.8 µs (both), 2.01x and 1.87x today's 5-row path (8q). The cause of the
  slow step was the hubs' multicasts contending: in strict turn order the step is 50 µs shorter. On that base the second fabric channel is
  worth 3 to 5 µs (kept), the fast gate sigmoid under 1 µs (not kept), a quarter-size GR exchange at most 2.7 to 6.7 µs (probe; not built).
  One row unchanged: 49.98 and 63.50 µs. Chips idle, server down by instruction.
- 2026-12-17 23:45Z: second fabric channel on the contended step: correct, but slower (8p): 216.5 and 274.7 µs against 202.9 and 256.6.
- 2026-12-17 23:37Z: MULTI-ROW AFTER ONE ROUND OF TUNING (8o): 5 rows in 203 µs (one pair) and 257 µs (both), against today's measured 322 and 375:
  1.59x and 1.46x. Correct on every checked step. Report updated. Chips idle, server down (the owner's instruction via main: no restore).
- 2026-12-17 23:31Z: MULTI-ROW RAN, AS BUILT (8n): correct at 2, 3 and 5 rows, but 5 rows take 273 µs with both pairs (219 with one), against
  today's measured 375 (322): only 1.4x (1.5x). The exchanges take about 120 µs of the step. The owner keeps the chips on this work and the server
  down (via main, 23:26Z); no restore is pending. Next: cut the exchange payloads.
- 2026-12-17 22:25Z: MULTI-ROW WINDOW READY (8m): `windows/bench-rows.fish`. Off-chip only since the benchmark. The chips are idle
  and production is still down: main's restore is waiting for the owner's permission. Do not touch the chips until main says so.
- 2026-12-17 22:05Z: SIDE-BY-SIDE BENCHMARK DONE (8l). Today, traced: 232 µs with one GR pair, 294 µs with both. Persistent in the same window:
  50.0 and 63.5 µs, as in the gate runs. Layers 2-5 in sequence: 63.6 µs a layer, all correct. The server was stopped at 21:54:52Z (the owner
  and main both approved) and is STILL DOWN; main restores it. Chips idle. The multi-row kernels were not run.
- 2026-12-17 22:00Z: The owner gave permission to stop the server for this work. The stop command was refused by Claude Code's permission
  check, so it was NOT run and production is still up; the owner has to stop it or allow it. Several rows per step: designed (8k), kernels next.
- 2026-12-17 21:45Z: Production is UP: restored at 20:38Z with restore-verify.fish (ALL PASS), not by me. The owner asked to benchmark and
  keep building. Built off-chip and compiled only (8j): a chain of real layers, and a traced timing of today's path. The benchmark
  needs the chips, so it waits for the owner's OK to stop production again.
- 2026-12-17 20:40Z: GATE PASSED IN BOTH SCOPES on one commit (b6543381bd): 50.0 µs with one GR pair, 63.5 µs with both
  (worst p99 50.9 and 64.6), layers 2, 12 and 47, 50 rows each, 30,000 checksummed steps, 0 inconsistent (8i). Report updated.
  Chips idle, production still down, READY TO RESTORE: `fish ~/flash-next-persistent/windows/restore-verify.fish`.
- 2026-12-17 20:21Z: BOTH GR PAIRS, OPTIMISED: 63.45 µs (p99 64.16) on layer 2, rows 50/17, 200 of 200 steps consistent (8h).
  Full evidence runs (both scopes, three layers, 50 rows) are next, on one commit.
- 2026-12-17 20:17Z: BOTH GR PAIRS, AS BUILT: 75.73 µs (p99 76.51), correct on every step. That misses 70 µs by 5.7 µs (8h).
  Next, per main: optimise the hub and re-measure with the gate runs' evidence. Production stays down.
- 2026-12-17 20:12Z: GATE PASSED for one MoE layer plus its own GR pair: 57.4-57.6 µs (worst p99 58.8) on layers 2, 12 and
  47, 50 real rows each; accuracy better than today's chain on the same rows (8g). With both GR pairs the projection is
  about 76 µs, over the gate and not measured. KL not measured. Report: `spike-report.md`. Chips idle, production still
  down, READY TO RESTORE: `fish ~/flash-next-persistent/windows/restore-verify.fish`.
- 2026-12-17 19:59Z: v2 OF THE FUNCTIONAL LAYER: 61.3 µs a step on layer 2, correct on every step (8f). That is under the
  70 µs gate on two rows of one layer. Next: more rows, layers 12 and 47, and today's chain on the same rows.
- 2026-12-17 19:53Z: THE FUNCTIONAL LAYER RUNS AND IS CORRECT: 72.9 µs a step on layer 2 (8f). First version, so it
  misses the 70 µs gate by 2.9 µs. The time is in the hub's elementwise math, not in DRAM. Next: cut the hub math.
- 2026-12-17 19:32Z: W3 AND THE DATA-MOVEMENT SKELETON ARE DONE (8d), commit 78ba230f51. Quarter-experts cost the same
  as whole experts at equal bytes. A step with a layer's 12.93 MB and three exchanges takes 35 µs. The skeleton leaves
  out the norm, gates, top-k, gathers and multicasts, so this is NOT the gate result. Next: the functional layer.
- 2026-12-17 19:27Z: W1 and W2 ARE DONE; the chips are idle and production is still down. Checkpoint 9269f1ecb8 (WIP:
  the new kernels in it have not been compiled).
  - Streaming: 460 GB/s DRAM-only. At LoFi the matvec keeps up with it: 5.9 µs + 5.36 µs per whole expert.
  - Exchange: 2.2 µs (64 B) to 3.0 µs (6.2 KB) across the four chips. Issuing GO takes 4.1 µs, worth cutting.
  - Both design-input identities hold on real layer-2 weights (8c). The design changes to hidden-unit expert slices and
    a row-split router.
  - No full layer has run yet, so there is no gate verdict.
- 2026-12-17 19:08:20Z: production stopped by `windows/stop-prod.fish`; snapshot in `prod-snapshot/`.
- 2026-12-17 19:08Z: OFF-CHIP DONE, commit 5805bf0229 on perf/persistent-decode (local only, push URL disabled). 13/13
  off-chip tests pass, and the 38-config W1 sweep compiles on the mock cluster with 0 errors.

- 2026-12-17 18:58Z: The workspace and a separate build are done. Research a-c and e is done; design d is drafted below.
  Kernels and harness: in progress. Production is still serving.
- Scope change (the owner, via main): the chips are released to the spike. I may stop `qwen38-server-256k` and keep it
  down through all on-chip work, after a one-line message to main and a snapshot. I must NOT restore it myself; the
  final report gives the restore command instead.

## 1. Workspace (on the QuietBox, user ttuser)

| What | Where |
|---|---|
| Notes / report | `~/flash-next-persistent/NOTES.md`, `spike-report.md` (at the gate) |
| Separate checkout | `~/flash-next-persistent/flash-next`: `git clone --no-hardlinks /data/flash-next`, local branch `perf/persistent-decode` from e4b2ab5fb9; push URL set to `no-push://disabled` (the submodules too); submodule URLs point at `/data/flash-next/.git/modules/*` |
| Build | `flash-next/build_persistent` (symlink `flash-next/build`, so `ttnn/ttnn/_ttnn.so`'s RUNPATH `$ORIGIN/../../build/lib` resolves to it). Configure options copied from `/data/flash-next/build_Release/CMakeCache.txt`, except `CMAKE_EXPORT_COMPILE_COMMANDS=OFF` to keep unity builds. Script `~/flash-next-persistent/build.fish`, log `logs/build.log`. The first full build took 11 min at nice 19, -j12, and production's MainPID was unchanged (228351). |
| Offline deps | `flash-next/.cpmcache` and `flash-next/runtime/sfpi` are copies of production's. CPM keys hash a PATCHES file's absolute path, so 8 packages asked for new keys; `build.fish` links each new key to the copied (already patched) dir. The Tracy wasm sub-build has its own cache, `build_persistent/profiler/build_wasm/.cpm-cache`, seeded from production's the same way. |
| No-device wrapper | `~/flash-next-persistent/bin/nodev CMD...`: `sudo unshare --mount --net`, with an empty tmpfs over `/dev/tenstorrent`, `/dev/hugepages` and `/dev/hugepages-1G`, then `setpriv` back to ttuser. It refuses to run if `/dev/tenstorrent/0` is still visible. Proven: the check reports device_hidden and no_net. Unprivileged bwrap fails here because `kernel.apparmor_restrict_unprivileged_userns=1`. |
| JIT cache | `TT_METAL_CACHE=~/flash-next-persistent/jit-cache`. Production's is `~/.cache/tt-metal-cache` plus `/data/qwen38-cache/jit-cache`; neither may be written. |
| Python | Production interpreter `/data/flash-next/python_env/bin/python` (read-only). `ttnn-custom.pth` puts `/data/flash-next{,/ttnn,/tools}` on `sys.path`, so use `PYTHONPATH=$R:$R/ttnn:$R/tools` with `TT_METAL_HOME=$R`. PYTHONPATH precedes site-packages, and the editable finder is a `meta_path` append, so the clone's ttnn wins. Always check `ttnn.__file__`. |

## 2. Hardware facts (measured or read, not assumed)

- **Chips.** 2 x p300c = 4 Blackhole chips, each its own PCIe device (bus 01..04, `/tmp/tt-smi.json`). The mesh is a
  1x4 *line* (`tools/qb2_p300_1x4_line_mesh_graph_descriptor.textproto`). The physical order in the cache paths is
  1-0-3-2.
- **Workers.** 110 per chip: `AVAILABLE WORKER CORE COUNT` = 110 in the 17:10Z device report, so the
  compute-with-storage grid is 11x10. AICLK was 800 MHz at idle in the tt-smi snapshot; it runs at 1350 under load.
- **L1.** 1536 KB per Tensix (`tt_metal/hw/inc/internal/tt-1xx/blackhole/dev_mem_map.h:33`).
  - System region to `MEM_MAP_END` = 40,960 B (evaluated from dev_mem_map.h:111-181). It holds the mailbox, firmware,
    NoC counters, fabric connection lock, routing table, fabric connections and packet-header pool.
  - Then the kernel-config ring buffer, 69 KB (`tt_metal/llrt/hal/tt-1xx/blackhole/bh_hal_tensix.cpp:43`).
  - DEFAULT_UNRESERVED, where the allocator starts, is 111,616 B (109 KB). That leaves **1,427 KB free per worker
    core**, less `l1_small_size` and the trace region at mesh open; open the spike's mesh with both at 0.
- **Code size limit.** BH kernels execute in place from L1 (CONTIGUOUS_XIP, bh_hal_tensix.cpp:83-100), and
  `MEM_*_KERNEL_SIZE` is 1497 KB (dev_mem_map.h:79-86). The binding limit is therefore the **69 KB kernel-config
  buffer**. It must hold all five RISC binaries of a core, plus RTAs, CB configs and semaphores. Firmware is fixed
  (BRISC 8.5 KB, the others 2.5 KB) and lives outside it. Each RISC has 8 KB local data memory (DM) or 4 KB (TRISC),
  for stack and globals (dev_mem_map.h:43-45).
- **RISC ISA.** rv32im with zmmul/zaamo/zba/zbb, and no scalar F. Only TRISC2 (pack) gets zve32f vector FP
  (bh_hal.cpp:243-265). So float work on the data-movement RISCs is soft-float; integer-compare tricks are fine
  (fp32 order via a sign-magnitude flip).
- **DRAM.** 8 banks per chip, 512 GB/s peak. The repo measured a reader-only bench at **509 GB/s per chip**
  (63.65 GB/s per bank) with a second reader in the primary's row on its +x side. The served two-reader pattern
  reached 371 (46.4 per bank) (`docs/NUMERICS.md:444-473`). moe_compute's ring core is paced by the weight stream
  at about 285 GB/s, and the die stops at about 340 GB/s with two readers per bank (`NUMERICS.md:367-373`).
- **Fabric.** The in-program line gathers in gr_fold measured 3.8 µs (stats, 4 tiles) and 7.0 µs (partials,
  12 fp32 tiles) per leg, including the barrier round (`NUMERICS.md:513-517`).

## 3. tt-metal APIs that the spike uses (this tree)

- **Host <-> L1 while a program runs.**
  - `ttnn.cluster.write_to_core(device_id, x, y, addr, bytes)` and `read_from_core(...)` use the WC TLB window with
    relaxed ordering. `write_to_core_immediate` uses the UC window with strict ordering
    (`ttnn/cpp/ttnn-nanobind/cluster.cpp:93-170`, backed by `tt::tt_metal::internal::noc_write/noc_read` ->
    `Cluster::write_core/read_core`). Coordinates are TRANSLATED NoC coords. All four chips are MMIO (PCIe-attached),
    so every access is a direct PCIe TLB access. Latency class: about 1 µs per posted write, about 1-2 µs per read
    round trip, plus Python call overhead.
  - These paths bypass the command queue, so they work under fast dispatch while the persistent program runs.
  - C++ equivalents are `WriteToDeviceL1` / `ReadFromDeviceL1` (`tt_metal/impl/host_api/tt_metal.cpp`). The read path
    first does `l1_barrier`, which is too slow for polling.
  - Reserve the mailbox as an L1 buffer: allocate an L1 sharded tensor (one page per core) or use a CB/semaphore
    address. Pass its address as a runtime arg, and give the host the core's translated (x, y).
- **Program launch.**
  - The pattern is `ttnn.generic_op(io_tensors, MeshProgramDescriptor)` (`ttnn/fused/program.py:206-274`,
    `gr_fold/__init__.py:193-296`).
  - A persistent kernel is an ordinary kernel that loops until the host writes EXIT. The host then calls
    `ttnn.synchronize_device`.
  - A hung kernel blocks the CQ; recovery is kill plus board reset (`tools/reset_if_needed.py`, `reset_retry.sh`).
- **Fabric from custom kernels.**
  - Host side: `ttnn.setup_fabric_connection(src_node, dst_node, link, program_descriptor, core)` returns the RTAs
    and adds 2 semaphores (ends) or 4 (middles) to the descriptor (`gr_fold/__init__.py:276-290`).
  - Mesh nodes come from `gr_fold.line(mesh)`. Global semaphores, the same L1 address on every chip, come from
    `gr_fold.line_semaphores(mesh)`.
  - Kernel side (`gr_fold/kernels/transport_phase.h`):
    - `WorkerToFabricEdmSender::build_from_args<TENSIX>(arg_idx)`, then `open()` and `close()`.
    - `PacketHeaderPool::allocate_header()`.
    - `fabric_multicast_noc_fused_unicast_with_atomic_inc(&conn, hdr, src, bytes, {dst_noc, sem_noc, 1, true}, 1, range)`
      and `fabric_multicast_noc_unicast_atomic_inc(...)` (`tt_metal/fabric/hw/inc/linear/api.h:960-1473`).
  - Rule: **one open sender per link per direction per program** (worker sender channel 0). gr_fold puts BRISC
    forward on NOC_1 and NCRISC backward on NOC_0. 1D linear line. Max payload comes from
    `ttnn.get_tt_fabric_max_payload_size_bytes()`.
- **NoC reads with transaction ids.** `noc_async_read_set_trid`, `noc_async_read_one_packet_with_state_with_trid`
  and `noc_async_read_barrier_with_trid(trid)` (`tt_metal/hw/inc/api/dataflow/dataflow_api.h:2359-2430`). These
  are what read-ahead needs: wait for one strip and not the others.
- **Compute.**
  - `compute_kernel_hw_startup`, `matmul_block_init` / `matmul_block` (`moe_dense/kernels/down_compute.cpp`).
  - `silu_tile`, `sigmoid_tile`, `rsqrt_tile`, `mul_tiles`, `mul_tiles_bcast_cols`, `copy_tile`, `pack_tile`.
  - The `DataflowBuffer` object API wraps the CB calls.

## 4. Today's path for one MoE + MLP-GR layer, 1-row decode (per chip, rank r)

Math is in `reference.py:44-84` (GR) and `tt/moe.py:280-380` (MoE). Weight shapes and dtypes are from the cache
filenames under `/data/qwen38-cache/caches/c262144-tt-quietbox-2/components/*/{gr,moe-small}/.../layer-NN/` and
`caches/bf4-experts/*/backbone/layer-NN/`.

| Step | Program(s) today | Data | Weights per chip | Crosses chips |
|---|---|---|---|---|
| GR stats + u + down/inject | `gr_recip_last` (stats -> u = bf16(x*gamma/4) multicast -> 6x2 workers matmul 80 K-tiles x 12 N per branch stream -> recip = rsqrt(mean+eps) -> scale and sum) | residual [4 branch x 640] bf16 | `down_inject_w384` bf16 [2560,384] = 1.97 MB | stats all-gather (4 tiles) and partials all-gather (12 fp32 tiles), both in-program on the fabric |
| low-rank + gate | `gr_read/low_rank_gate`: silu(down/4) -> up matmul -> sigmoid -> gate x normalized -> branch mean | 320 -> 2560 | `up_k384` bf16 [384,2560] = 1.97 MB | - |
| hidden all-gather | ttnn `AllGather` | 640 -> 2560 bf16 | - | yes |
| router | ttnn `Matmul` (DRAM-sharded) + fp32 drain | 2560 -> 512 | `router_replicated` bf16 [2560,512] = 2.62 MB (replicated) | - |
| shared gate/up/scalar | ttnn `Matmul` | 2560 -> 352 (160+160+1) | `shared_gate_up_scalar` bf8b [2560,352] = 0.96 MB | - |
| moe_dense | top-k(10) + softmax renorm, shared silu*up and down [160 -> 2560], dispatch untilize | | `shared_down` bf8b [160,2560] = 0.44 MB | - |
| MoECompute | `ttnn.experimental.moe_compute`, rings2, local output path | 2560 -> 1280 -> 640 -> 2560 per local expert | bfp4_b: W0W1 [2560,1280] 1.84 MB + W2 [640,2560] 0.92 MB = **2.76 MB per expert**; 128 experts per chip | - |
| moe_post | weighted reduce of owned slots + shared x sigmoid(scalar) + add | [10,2560] -> 2560 | - | - |
| MoE reduce-scatter | `ReduceScatterMinimalAsync` | 2560 -> 640 | - | yes |
| GR write | `gr_write`: residual_b += inj_b x out | 640 x 4 | - | - |

**Today's cost per layer** (plain step, chip 0, from `~/flash-next-profile/run-20261217T171043Z`, mean µs per call):

| Program | µs |
|---|---:|
| gr_recip_last | 33.3 |
| gr_read/low_rank_gate | 22.0 |
| gr_write | 6.4 |
| router | 13.1 |
| shared linear | 10.7 |
| moe_dense | 38.0 |
| MoECompute | 47.1 |
| moe_post | 8.0 |
| RS-minimal-async | 28.1 |
| AllGather | 9.9 |

That is **216.6 µs of kernel time per MoE + one GR**, plus its share of the gaps.

The brief's "about 290 µs" is (MoE 7.48 + all HC/norm 6.31 ms) / 48. It counts both GR read/write pairs of a layer
(the attention block's too). The spike implements the MoE plus *its* GR, so the honest baseline is about 222 µs;
both baselines are reported.

**Bytes per chip per layer.**
- Fixed: GR 3.93 MB + router 2.62 MB + shared 1.40 MB = 7.95 MB.
- Routed: 2.76 MB x (local experts among the top-10).
- Under uniform routing, E[max over chips of local count] = 4.18. The distribution of the max is 3: 21 %, 4: 48 %,
  5: 23 %, 6: 6.2 %, 7+: 1.3 % (simulation, 200k draws).
- So the worst chip moves 7.95 + 11.5 = **19.5 MB per layer** on average.

## 5. tt-lab's matvec read-ahead (read only; `/home/ttuser/src/tt-lab/src`)

- **Firmware.** Persistent BRISC firmware on every tile drives the Tensix coprocessor directly (MVMUL), with no
  TRISC kernels. There are 64 tiles per chip: 8 "shard" tiles, each with 7 helpers on its row (`README.md`,
  `tt_backend.cpp:110-155`).
- **Bank layout.** Each shard tile owns one DRAM channel, and shard tiles sit on distinct rows so that bulk DRAM
  responses travel on separate NoC rows (`default_tensix_shards`, with the static_assert at `tt_backend.cpp:133-152`).
  Each tensor is striped: one contiguous region per shard in that shard's channel (`WeightTensor::stripe_channel/offset`, `:400-420`).
- **Strips.** A strip is one output block's (32 rows') full-K weight, contiguous in DRAM. It is read with bulk NoC
  reads of at most 16 KB (`TT_NOC_MAX_BULK_BYTES`, `constants.h:214`; `mvmul_read_strip`, `brisc.cpp:626-635`).
- **Triple buffering.** There are 3 staging buffers. Two strip reads are outstanding under NoC transaction ids 0/1
  while the third buffer is being computed (`mvmul_blocks_dram`, `brisc.cpp:695-770`).
- **Read-ahead into the next op.** Once a matvec has issued its own last strip, each freed buffer is filled with
  the *next* matvec's first strips under ids 2/3 (`NextStrips`/`StripsAhead`). The next matvec then waits on those
  ids for its first two strips and on 0/1 afterwards. `mvmul_bf16_read_ahead` (`:773-782`) also issues the next
  op's first strips while the tile waits on something that does not use DRAM (norm gathers, attention output
  gather). A bias read rides with id 2.
- **Prefill strip chains.** A strip is forwarded tile to tile, so a shard's helpers reuse one DRAM read
  (`brisc.cpp:1077-1100`).
- **What transfers to the spike.**
  1. Lay each weight out bank-striped and strip-contiguous, with each streamer core reading one bank, near it.
  2. Use 3 staging buffers, 2 in flight, transaction ids per buffer.
  3. Prefetch the next phase's first strips whenever the core waits on a non-DRAM event (an exchange or the
     router), and keep weights that do not depend on the data (GR, router, shared) streaming during the latency
     chain.
  4. tt-lab exchanges activations chip to chip over PCIe peer-to-peer; we use the ethernet fabric as asked.

## 6. Design (draft 1; 8c replaces whole experts per chip and the replicated router)

### 6.1 One step of the layer, per chip

The critical path is in bold.

1. **The step starts.** CTRL polls the host mailbox, or free-runs N steps, then multicasts GO to all role cores
   (a monotonic counter: step s means value s+1, with no resets).
2. **NORM (4 cores, one per branch).** sumsq_b over the local 640 (fp32), and u_b = bf16(x_b * g_b), where g folds
   gamma*(1+w)/4 as production does. u_b goes to the GRD streamers by multicast.
3. **GRD (48 streamers = 4 branches x 12 N-tiles).** P_b,n = u_b · W_down[b-rows, n], 20 K-tiles each. The weights
   were already resident from read-ahead.
4. **X12, one exchange instead of today's two.** Every chip all-gathers the 4 per-branch partial rows (4 x 384 fp32)
   plus the 4 sumsq values, about 6.2 KB, in one line multicast. Each chip then forms
   Psum_b = Σ_chips P_b and recip_b = rsqrt(Σ sumsq_b / 2560 + eps), and down|inject = Σ_b recip_b Psum_b.
   This is valid because recip_b is global; it is COMPONENT-class re-association, like gr_recip_last.
5. **LOWRANK (1 core).** silu(down/4) on 320 values, and inj = 2 sigmoid(inject/4). The result is multicast.
6. **GRU (40 streamers).** z = lowrank · W_up[:, local 2560], 12 K-tiles x 2 N-tiles each.
7. **GATE (4 cores).** block_in = Σ_b sigmoid(z_b) * u_b * recip_b, over the local 640. The mean is folded in g.
8. **X3.** All-gather block_in, 640 -> 2560 bf16, multicast to all MoE streamers.
9. **Router and shared.** RTR (16 streamers) computes logits = h · W_router (2560 x 512, prefetched). At the same
   time SHG (11) computes [g|u|s] and SHD (16) computes the shared down. Both are prefetched and independent of
   routing.
10. **TOPK (1 core).** Integer-compare top-10 over the 512 fp32 logits, then exp/normalize the 10 on SFPU.
    scores = exp(l_i) / Σ_top exp(l_j), which equals today's softmax -> top-k -> renorm. The list of local experts
    and scores goes by multicast to the EXP streamers.
11. **EXP (the rest of the grid, about 60 streamers).** For each local expert: gu = h · W01_e (80 K x 40 N tiles),
    then h_e = silu(g)*u (640), then y_e = h_e · W2_e (20 K x 80 N).
    - W01 and W2 strips both start streaming the moment the expert list lands; W2 does not depend on h_e.
    - Work is split by N-tile columns, so every streamer reads contiguous strips from one bank.
    - acc += score_e * y_e.
12. **COMBINE.** local = acc + sigmoid(s) * shared_down.
13. **X4 (reduce-scatter as unicasts).** Each chip sends peer p its 640-slice of `local` (fp32, 2.5 KB, three
    packets), and sums the four slices it owns.
14. **WRITE (4 cores).** residual_b += inj_b * out; the new residual stays resident in L1. DONE goes to CTRL, which
    writes the done word (step + 1) and timestamps.

Exchanges per step drop from 5 today to 3 (X12, X3, X4). Each is one line multicast or unicast, with per-parity
slots and monotonic semaphores (`fabric_*_with_atomic_inc`). There is no barrier round: a chip can run at most one
exchange ahead, because finishing an exchange needs every peer's payload, so the parity double buffer suffices.

### 6.2 Mailbox protocol

The CTRL core's L1 holds one 64-byte block.

| Word | Written by | Meaning |
|---|---|---|
| 0 `cmd` | host | 0 = idle, 1 = step, 2 = run N, 3 = exit |
| 1 `seq` | host | incremented per command |
| 2 `n_steps` | host | step count for cmd 2 |
| 3 `ack` | device | = seq when done |
| 4 `steps_done` | device | |
| 8..15 | device | device wall-clock timestamps of the last step: GO, X12 done, X3 done, routing done, experts done, X4 done, DONE |

- The host writes `n_steps` and `cmd`, then `seq` last, with `write_to_core_immediate` (strict). It polls `ack`
  with `read_from_core`.
- CTRL keeps a 2 KB per-step timing ring in L1 (start/end wall clock for up to 256 steps), which the host reads at
  the end. **µs per layer comes from the device clock, not the host loop.**

### 6.3 Strip layout and the host-side re-layout

- Every weight matrix is split by N-tile column groups into one contiguous strip per (streamer core, job). A strip
  holds K tiles in k order for that core's N tiles: [k0 n0, k0 n1, ..., k1 n0, ...], so the compute can
  `matmul_block` along K with the activation tile k.
- Strips for streamer c live in DRAM bank bank(c), chosen as the bank nearest c, round-robin, so that every bank
  carries an equal byte share. Allocation: one DRAM buffer per (weight, bank), via sharded-by-bank buffers.
- Tiles are byte-identical to production's packing (bfp4_b 576 B, bf8b 1088 B, bf16 2048 B per tile). The re-layout
  only moves whole tiles, and a test checks it bitwise against production's cache tensors.
- Experts: each local expert's strips are laid out the same way, `expert_base[e] + strip_offset(c)`, so the
  streamer computes the address from the expert id.

### 6.4 Core roles and the L1 budget (per chip; 110 workers)

| Role | Cores | L1 per core |
|---|---:|---|
| CTRL + collective (fabric) | 1 | mailbox 64 B, timing ring 2 KB, exchange slots 2 x (4 x 6.2 KB) = 50 KB |
| NORM / GATE / WRITE (the same 4 cores) | 4 | resident residual 20 tiles x 64 B rows, g, u, out: < 40 KB |
| LOWRANK + TOPK | 1 | logits 2 KB, scores |
| GRD | 48 (shared with EXP) | 20 bf16 tiles = 40 KB resident |
| GRU | 40 (shared with EXP) | 24 bf16 tiles = 48 KB |
| RTR | 16 (shared with EXP) | 80 x 2 bf16 tiles = 320 KB, or streamed |
| SHG / SHD | 11 + 16 | 80 bf8b tiles = 85 KB / 5 x 5 = 27 KB |
| EXP | about 100 | staging 3 x 16 KB strips + expert accumulators; worst chip 7 experts x (3200 + 1600 tiles) x 576 B / 100 cores = 194 KB |

Everything fits in the 1,427 KB free per core with a wide margin. Code: one reader, one compute and one writer
kernel per role family, and each family must stay under 69 KB in total; see 6.6 for the measured sizes.

### 6.5 µs budget from rooflines (worst chip, uniform routing)

| Phase | Bound | µs |
|---|---|---:|
| GO + NORM | latency | 1.5 |
| GRD matvec (weights resident or ahead) | FPU: 80 tiles over 48 cores | 0.5 |
| X12 exchange | fabric, 3 hops, about 6 KB | 3.0 |
| LOWRANK | SFPU, 12 tiles | 0.8 |
| GRU matvec | 0.5 |
| GATE | 0.8 |
| X3 exchange | 2.5 |
| Router (weights in L1) + TOPK | FPU + scalar | 1.5 + 2.0 |
| Experts | DRAM: 4.18 x 2.76 MB at 450 GB/s | 25.6 |
| COMBINE + X4 + WRITE + DONE | 1 + 3 + 0.8 + 0.5 | 5.3 |
| **Critical path** | | **about 44** |

The fixed 7.95 MB must stream during the latency chain before the experts: 17.7 µs at 450 GB/s, against a chain of
about 14 µs. So DRAM is the binding resource, and the floor is 19.5 MB / 450 GB/s = **43 µs** (38 µs at 509 GB/s).

**Verdict:** 70 µs is reachable on paper with about 25 µs of margin. It is dominated by streaming the worst chip's
routed experts (about 60 %) and the fixed weights (about 40 %, which hides under the exchange latency only if
prefetched).

Risks to the margin:
- Achieved streaming bandwidth: today's ring reaches only about 285 GB/s. At 285 GB/s the floor is 68 µs.
- Routing imbalance in real text above uniform: a 6-expert chip adds about 11 µs.
- Fabric hops slower than 1 µs.

## 7. Numerics bounds today (what the spike must match)

- **Component gate**, as used to admit `gr_recip_last` (COMPONENT class, `ttnn/fused/registry.py:21-26`, table in
  `docs/NUMERICS.md:508-540`):
  - Compared against the tt/ oracle (`Qwen38GatedResidual.read_tp4`, `tt/gr.py:209-240`) on captured residual rows,
    layers 2/12/47 x rows 1/5/32.
  - Block-input `rms_rel` must be at most 1.10 x the composed chain's + 1e-3. The chain is at about 0.0036-0.0045.
  - Also |bias| (at most 1.9e-4 recorded), ULP p99 (8-16) and the injection's rms_rel.
- **Model level** (`tools/ci/pins.json`, all status `todo`, i.e. warn only):
  - A1 corpus KL mean ceiling 0.0543 (+10 %) for chunked-32k, and top-1 at least 0.9518 - 0.01.
  - A3 acceptance: the json record 96/96, and divergence indices not earlier than the pinned baselines
    (`docs/TESTING.md:16-30`).
- **Spike checks.**
  1. A per-layer component gate against the tt/ oracle (GR read with `read_tp4`, plus `Qwen38MoE.expert_parallel_forward`
     with BF4-dequantized experts) on the same input rows. The pass rule is the 1.10x + 1e-3 rule, against today's
     ttnn chain run on the same rows in the same window.
  2. PCC of the layer output against the chain and the oracle.
  3. Routing identity: the top-10 sets and orders must equal the chain's; any flip is reported.
  - **KL cannot be measured at single-layer scope.** The closest honest check is to integrate the layer into the
    48-layer decode and rerun A3 and A1. That is outside the spike, and is listed as the first follow-up if the gate
    passes.

## 8. On-chip windows (plan)

The window scripts are in `~/flash-next-persistent/windows/`.

| Window | What runs | Expected time |
|---|---|---|
| W1 | Primitives and the full layer | about 30 min |
| W2 | Reruns and fixes | as needed |

W1 covers, in order:
1. mailbox round-trip latency;
2. persistent bfp4 strip-stream matvec bandwidth at 1..8 experts;
3. X12/X3/X4 exchange latency;
4. the full layer: correctness against the chain and the oracle on captured rows, then 200 free-run steps for
   µs per layer.

Production stays down from W1 until the owner's restore.

## 8a. Off-chip results (2026-12-17)

**Code** (`models/demos/blackhole/qwen38_flash_next/persistent/`):

| File | Role |
|---|---|
| `kernels/ctrl.cpp` | BRISC + NCRISC |
| `kernels/stream_reader.cpp` | NCRISC |
| `kernels/stream_compute.cpp` | TRISCs |
| `kernels/stream_writer.cpp` | BRISC |
| `kernels/idle.cpp` | |
| `kernels/pd_common.h` | monotonic waits, wall clock |
| `bench.py` | harness and sweeps |
| `bfp.py` | numpy bfp4 decoder and tensorbin blob reader |
| `layout.py` | units, deal, bank re-layout, placement |
| `reference_np.py` | expert reference, reassembly, GR/MoE oracle equations |
| `test_persistent.py` | off-chip tests |
| `windows/*.fish` | copies of `~/flash-next-persistent/windows` |

**Off-chip compile.** Run `nodev` with `TT_METAL_MOCK_CLUSTER_DESC_PATH=$R/tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_qb_4x4/bh_qb_4x4_cluster_desc/bh_qb_4x4_cluster_desc_rank_0.yaml`.
- The mock opens a 1x4 mesh with FABRIC_1D ("Compiling fabric on mock devices"), builds every kernel through the real
  JIT, and enqueues nothing.
- `bench.py` uses a stub NoC map under the mock (the probe program cannot run there).
- Note: `sudo -E` drops PYTHONPATH, which made the first test run import production's ttnn. It only imported it: no
  file under /data/flash-next was written (checked with find -newer), and the tree stayed clean. `nodev` now passes
  `NODEV_PYTHONPATH` through, and `bench.require_clone_ttnn()` refuses any ttnn outside TT_METAL_HOME.

**Code sizes** (`riscv-tt-elf-size`, largest variant):

| Kernel | RISC | .text |
|---|---|---:|
| ctrl | BRISC | 3,912 B |
| ctrl | NCRISC | 2,952 B |
| stream_reader | NCRISC | 1,928 B |
| stream_compute | TRISC0 / 1 / 2 | 1,384 / 1,640 / 1,276 B |
| stream_writer | BRISC | 1,164 B |
| idle | BRISC | 272 B |

A streamer core holds about 7.4 KB of code and CTRL about 6.9 KB, against the 69 KB kernel-config buffer, so there is
room for the real roles (norm / top-k / combine add maybe 2-6 KB each).

**Tests.** 13 pass (`test_persistent.py`):
- the bfp4 decoder equals `ttnn.to_torch` value for value on layer 2's experts 0-1 (W01 and W2), with quantisation
  rms_rel in (0.01, 0.2);
- requantising decoded tiles is lossless;
- placement for R = 1/2/6/10/12;
- layout round-trip for (E, R, CH) = (1, 2, 1), (3, 6, 1), (4, 10, 2), (8, 12, 1);
- reference vs fp64 and the unit reassembly;
- bf16 rounding.

## 8b. On-chip results (2026-12-17, layer 2 weights, all 4 chips, device wall clock 1350 MHz)

Times are medians over the warm steps of a free-running program, worst chip. `stream` = GO to the last DONE, so it
includes the 4.1 µs it took CTRL to issue GO in W1 and W2. E = whole experts streamed per chip, R = reader cores per DRAM bank.
Tabulate any run with `python3 ~/flash-next-persistent/summarize.py <run dir>`.

| Run | Path under `~/flash-next-persistent/` | Configs | rc |
|---|---|---:|---:|
| smoke | `runs/smoke-20261217T190827Z` | 3 | 0 |
| W1 | `runs/w1-20261217T190911Z` | 38 | 0 |
| W2 | `runs/w2-20261217T191137Z` | 54 | 0 |

**INVALID: the six `dram-e*` results of W1.** They read 4.35 µs whatever the bytes (an apparent 2,500-5,000 GB/s, far
above the DRAM's limit). Cause: in the NO_MATH arm the pack thread pushed its output tiles without waiting for the
unpack thread, so DONE fired before the bytes arrived. W2 replaced the arm with a writer that drains the weight CB
itself (`DRAIN_W`). Quote only W2's DRAM numbers.

**W1, HiFi4, dealt layout** (reader placement R > 2 differs from W2's, see below):

| R | E=1 | E=2 | E=4 | E=6 | E=8 |
|---:|---:|---:|---:|---:|---:|
| 2 | 20.21 | 35.24 | 65.31 | 95.38 | 125.45 |
| 4 | 13.84 | 21.45 | 36.50 | 51.51 | 66.56 |
| 6 | 12.51 | 19.67 | 33.91 | 48.20 | 62.49 |
| 10 | 12.16 | 19.34 | 33.24 | 47.04 | 61.67 |

- R=10 fits 5.1 + 7.07 µs per expert (391 GB/s marginal). This confirms main's reading. R=2 is compute-bound.
- Chunks of 40 tiles are slower than 20 (E=4: 36.0 against 33.9 at R=6, 37.6 against 33.2 at R=10).

**W2, DRAM only, E=8 (22.1 MB a chip):** R=1 349 GB/s, R=2 460, R=3 457, R=4 458, R=5 455, R=6 459, R=8 441, R=10 427.
- Placement matters: picking readers on the +x side of the primary gives these numbers. The "away from the edge" rule
  gives 400 (R=2) and 364 (R=6).

**W2, LoFi with fp32 dest, +x placement** (µs):

| R | E=1 | E=2 | E=4 | E=5 | E=6 | E=8 |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 11.29 | 16.40 | 27.21 | 32.83 | 39.19 | 48.80 |
| 6 | 11.02 | 16.39 | 27.29 | 32.55 | 37.97 | 49.29 |
| 8 | 11.14 | 16.35 | 27.16 | 32.93 | 38.98 | 50.67 |
| 10 | 11.06 | 16.05 | 28.17 | 33.83 | 40.11 | 52.24 |

- E=8, R=4 takes 48.80 µs against 48.32 for DRAM only, so it is bandwidth-bound. Fit: 5.9 + 5.36 µs per expert (516
  GB/s marginal).
- E=4 at other fidelities: HiFi2 27.71 (R=6), HiFi4 29.46 (R=6).
- Fixed bf16 weights, 7.99 MB: 21.6 µs DRAM only and 21.9 µs with LoFi math at R=2; 25-26 µs at R=4 to 10.

**Numerics of the streamed matvec** (rms_rel against the numpy fp32 reference on the same bfp4 weights):

| Config | vs CPU | vs `ttnn.matmul`, same config |
|---|---:|---:|
| HiFi4, fp32 dest | 1.8e-4 (gate/up), 3.2e-4 (down) | 5.2e-8 |
| HiFi2, fp32 dest | 4.2e-3 | identical (0.0) |
| LoFi, fp32 dest | 4.2e-3 | identical (0.0) |
| LoFi, bf16 dest | 1.0e-2 | 3.1e-2 |

- Production's `moe_compute` runs LoFi with bf16 dest (`moe_compute_program_factory.cpp:1584`). LoFi with fp32 dest is
  closer to the CPU reference than LoFi with bf16 dest is, at the same speed. This compares fidelity settings, not
  production's kernel: `moe_compute` itself has not been run against this reference.
- OPEN: at bf16 dest the persistent kernel and `ttnn.matmul` differ by 3.1e-2, more than the persistent kernel differs
  from the CPU. Accumulation order is the likely cause; not checked. The design uses fp32 dest.

**Exchange, GO and mailbox:**

| Payload | Exchange on the critical path (period minus the 4.14 µs floor) |
|---:|---:|
| 64 B | 2.2 µs |
| 1,280 B | 2.2 µs |
| 2,560 B | 2.3 µs |
| 6,208 B (X12) | 3.0 µs (3.1 µs on top of a streaming step) |

- All payload slots were checked on every chip.
- Issuing GO: 4.13 µs, for 21 multicasts (one per row run, because NoC x jumps from 7 to 10 and CTRL splits its own
  row). CORRECTION: this is CTRL's issue time, not a GO-to-DONE round trip. In the arms without streaming, the writers
  raise DONE without waiting for GO. The exchange costs are unaffected: they are timed from DONE to the last arrival.
  W3 sends GO as two column-run rectangles with loopback, which cut it to 0.5 µs or less.
- Host round trip through the mailbox, all 4 chips: 9.0 to 9.2 µs per step.

## 8c. Design input from main: verdicts

Checked off-chip by `persistent/check_identities.py` on layer 2; output `~/flash-next-persistent/identities-layer2.json`;
17/17 tests pass.

| Claim | Verdict | Evidence |
|---|---|---|
| Slicing each expert by hidden unit (160 of 640 per chip) is exact | HOLDS | 4 real experts: max relative difference 1.0e-15 in fp64; rms_rel 4.7e-8 in fp32 with bf16 h. A slice's bfp4 bytes equal the same tiles of the whole matrix. |
| Splitting the router by input rows keeps the top-10 | HOLDS on the inputs tried | 4,096 rows, 0 set changes and 0 order changes. 10 rows had a 10th-to-11th gap under 1e-4; the smallest was 5.0e-6. |
| E[max local experts] = 4.18 under uniform routing | HOLDS | Simulated 4.182. The real router gives 4.14 on token embeddings and 4.19 on Gaussian rows. |

- **Limit of the router check:** the inputs are proxies (2,048 token embeddings at unit RMS, 2,048 Gaussian rows), not
  captured MoE inputs, and the sums are numpy fp32, not the device's. Recheck on real block inputs on the device.
- **Consequences adopted:** each chip streams a constant 10 quarter-experts (6.9 MB) instead of up to 4.18 whole ones
  on average (11.6 MB). Router bytes drop from 2.62 to 0.66 MB a chip; X3 grows by 2 KB.
- **Layout constraint found:** a core's share of every expert must be equal, or the load depends on the routing. A
  quarter-expert is 1,200 tiles, so this needs 40 streamers (30 tiles each) or 80 (15 tiles each): R = 5 or 10.
- **Fixed weights** stream from DRAM inside the timed step and never stay in L1.
- **Baselines**, always quoted together: about 222 µs for MoE plus its own GR, about 290 µs counting both GR pairs.

## 8d. W3 and the data-movement skeleton (2026-12-17 19:29-19:30Z)

| Run | Path | Configs | rc |
|---|---|---:|---:|
| W3 | `runs/w3-20261217T192906Z` | 44 | 0 |
| skeleton | `runs/skeleton-20261217T192952Z` | 4 | 0 |

**Quarter-experts against whole experts at equal bytes.** Expert-major layout: each expert at its own address, with
equal chunk sizes. GO to last DONE in µs, LoFi with fp32 dest; DRAM-only in brackets.

| MB a chip | Quarters, R=5 | Whole, R=5 | Quarters, R=10 | Whole, R=10 |
|---:|---:|---:|---:|---:|
| 2.76 (Q4 / E1) | 8.68 (7.94) | 8.87 (7.97) | 7.12 (6.59) | 7.35 (6.65) |
| 5.53 (Q8 / E2) | 14.08 (13.36) | 14.25 (13.36) | 13.33 (12.90) | 13.45 (12.90) |
| 8.29 (Q12 / E3) | 19.46 (18.74) | 19.62 (18.75) | 19.45 (18.90) | 19.61 (18.99) |
| 11.06 (Q16 / E4) | 24.89 (24.14) | 25.02 (24.14) | 25.40 (24.86) | 25.51 (24.93) |
| **6.91 (Q10)** | **16.77 (16.04)** | | **16.39 (15.83)** | |

- **Verdict: shorter strips do not hurt.** Quarters are within 0.25 µs of whole experts everywhere, and slightly faster.
- Q10 at R=5 with half the chunk (15 tiles, 6 slots): 15.57 µs. HiFi2 at R=5: 16.95 µs.
- Accuracy is as in W2 (rms_rel 4.2e-3), and the output is identical to `ttnn.matmul` at the same config.

**Skeleton.** Three phases a step: A = 960 bf16 tiles, then X12 (6,208 B); B = 1,968 bf16 tiles, then X3 (3,328 B);
C = 10 quarter-experts, then X4 (2,560 B). All 12.93 MB stream from DRAM every step. 200 steps, worst chip, µs.

| Config | Period |
|---|---:|
| R=10, read-ahead | 34.75 |
| R=5, read-ahead | 35.54 |
| R=10, no read-ahead | 42.22 |
| R=5, no read-ahead | 45.55 |

- Read-ahead of the fixed weights saves 7 to 10 µs.
- **What it is not:** activations are preloaded and constant, so nothing flows from one phase to the next. There is no
  norm, gate, top-k, combine, residual write, gather or multicast of results.
- The fixed phases use random bf16 weights at LoFi (rms_rel 2.6e-2). The functional layer needs a higher fidelity there.

## 8e. Functional layer design (draft 2, being built as `layer.py` + `kernels/fl_*`)

Per chip: 1 hub core (the old CTRL) and 40 streamers (5 per DRAM bank). The other cores idle.

- **Hub.** BRISC runs the mailbox, the multicasts, the forward fabric half, top-k and timestamps. NCRISC runs the
  backward fabric half. The TRISCs do all small-vector math on dense 32x32 slabs: one branch's 640 values per tile.
- **Streamers.** Matvecs only, on 1x32 tiles, so a vector is contiguous in L1 and needs no layout conversion.
  - The reader streams this core's fixed strip (bf16) continuously into a ring that holds one step's share, so it reads
    ahead into the next step. It reads the selected experts' strips (bfp4) once the ids arrive.
  - The writer sends each 128-byte output tile straight to its place in the hub's L1.
- **RISC cores have no hardware float** (`-mcpu=tt-bh` is rv32im, no F), so float math stays on the SFPU/FPU.

| # | Streamer phase | Input (multicast by the hub) | Weights | Then on the hub |
|---|---|---|---|---|
| 1 | GRD | u_b = x_b (1+w_b)/4, bf16 | down+inject, 44 units of 20 | X12: partials per branch + sumsq; recip; silu; 2 sigmoid |
| 2 | GRU | low rank, 320 | up, 80 units of 10 | gate: sum_b sigmoid(z_b) u_b recip_b |
| 3 | RTR | own 640 of block_in | router rows + shared scalar gate, 17 units of 20 | X3: block_in slice + 512 partial logits; top-10 |
| 4 | SHG | full block_in | shared gate and up, 40 units of 20 | |
| 5 | W01 | the 10 expert ids | 10 quarter-experts, 20 tiles a core each | h' = score x silu(g) x u, for 10 experts and the shared one |
| 6, 7 | W2, SHD | h' in two slabs | 10 tiles a core per expert, plus shared down | X4: partial outputs; out; residual write |

Deviations from production to state in the report: shared expert weights in bf16 rather than its served format; scores
folded into h before W2; rsqrt applied after the down projection (as `gr_recip_last` does); fp32 partials throughout.

## 8f. Functional layer on the chips

**What runs:** GR read, gate, router, top-10, shared expert, 10 routed experts, combine and GR write, on real layer-2
weights. All 512 experts are in DRAM and the chips choose the ten. 13.52 MB a chip stream from DRAM in every step
(6.59 fixed bf16, 0.02 gamma, 6.91 experts).

**Inputs:** real residual rows from `persistent/capture.py` (the tt/ CPU oracle on a 51-token prompt; layers 2, 12 and 47
saved in `~/flash-next-persistent/captures/`). Two rows alternate between even and odd steps.

**Check:** the last output for each row against a float64 evaluation on the same weights (bf16 fixed, bfp4 experts), and a
checksum of every step's output.

| Version | Run | Period, worst chip | Every step consistent | Top-10 |
|---|---|---:|---|---|
| v1 | `runs/layer-time-20261217T195218Z`, check in `runs/layer-check-20261217T195201Z` | 72.94 µs (p99 73.52) | yes, 200 of 200 | matches, both rows |

| v2 | the last `runs/layer-time-*` and `runs/layer-check-*` before 19:59Z | **61.29 µs** (p99 61.94) | yes, 200 of 200 | matches, both rows |

v2 changes the hub's math only: single SFPU passes over the values that exist, FPU sums of the four partials (except the
router logits, summed exactly), and an unrolled top-10 scan. Block input rms_rel 3.0e-3 and 3.3e-3; residual update 7.0e-3
and 8.8e-3. Segments: low rank 2.7, gate 5.2, logits 2.4, **top-10 scan 10.3**, gate|up 12.3 (W01 stream), h' 4.0, y 4.4.

INVALID: the v2 attempt at 19:55Z (`top10 False`, 60.9 µs): the gate accumulated into a dest tile it took to be zero.

v1 accuracy (rms_rel against float64): block input 2.9e-3 and 3.3e-3 (rows 50, 17); residual update 7.0e-3 and 1.0e-2;
new residual 1.9e-3 and 2.3e-3 (pcc 0.999998).

v1 segments, µs: u 1.5, GRD 2.5, X12 3.0, **low rank 8.4**, z 2.2, **gate 8.1**, router 2.0, X3 3.8, **top-10 12.1**, scores 8.3 and
gate|up 4.1 (both overlap the W01 stream), **h' 7.3**, y 3.3, X4 3.9, write 2.5.

**INVALID: earlier functional runs** (`layer-first-*`, `layer-parity-*`, `layer-dbg-*`). Two bugs, both mine:
1. The GO scratch word was not 16-byte aligned, so GO 2 never arrived (hang; found with the watcher).
2. A core that emits 17 tiles a step pushed two tiles across the end of its 8-page output ring, so on some steps the hub
   got stale tiles. The input was the same every step then, so stale data from the step before looked right. Only the
   1-step and 199-step runs showed it. Hence the alternating rows and the per-step checksums.

## 8g. Gate runs (2026-12-17 19:58-20:10Z, commit 60cef53293's kernels)

| What | Runs | Result |
|---|---|---|
| Timing, 25 row pairs x 200 steps a layer | `layer-wide-time-L{2,12,47}-*` | median 57.60 / 57.35 / 57.40 µs; worst p99 58.83 |
| Checksums, 25 pairs x 40 steps a layer | `layer-wide-check-L{2,12,47}-*` | 3,000 steps, 0 inconsistent; outputs identical to the timing runs on 300 of 300 arrays |
| Host clock, 3 x 250 steps | `layer-hostclock-*` | device 57.98-58.00 µs, host 58.3-59.9 |
| Today's chain, same rows | `chain-l2-*`, `chain-l12-47-*` | see `spike-report.md`; tool `tmp/cmp2.py` |
| Today's chain, bf16 shared expert | `chain-bf16shared-*` | errors unchanged to two digits, so the shared format is not the cause |

- Component rule (1.10 x chain + 1e-3) on block input, residual update and new residual: 0 of 150 rows over.
- Top-10 set equal to float64: persistent 50 / 50 / 49 of 50, chain 43 / 45 / 41. Same order: 49 / 48 / 45 and 23 / 23 / 30.
- v3 (the timed version) changed only the top-10 scan against v2: keyed and unrolled, 10.3 -> 7.0 µs.
- Projection with both GR pairs: u 1.5 + GRD 2.5 + X12 3.0-4.4 + low rank 2.7 + z 2.1 + gate 5.2 + write 0.9 = 18-19 µs on
  top of 57.5, so about 76 µs.
- Code sizes: hub 14.5 (BRISC) + 3.1 (NCRISC) + 8.5 + 8.4 + 5.5 (TRISCs) = 40.1 KB; streamer 3.1 + 3.5 + 3.5 + 4.0 + 1.9 = 16.0 KB.
- The chain needs a private expert cache: `chain-cache/` (8 GB, layers 2, 12 and 47 copied from production's cache, which was only
  read). It can be deleted.
- Board resets by the watchdog: 2 (19:44Z hang, 19:46Z watcher abort).
- Production check at 20:08Z: no new file under `/data/flash-next`, its `.git` or `~/.cache/tt-metal-cache`; under
  `/data/qwen38-cache` only production's own run directory changed, at its shutdown.

## 8h. Both gated-residual pairs in one step

**Why:** the owner's gate says "about 290 µs now", and 290 counts both GR pairs. Main asked for a measurement of that scope.

**Step (`layer.py --pairs 2`):** attention GR read -> the captured attention output of the same row -> GR write -> MLP GR read ->
MoE -> GR write. The second pair has its own weights, streamed every step: 16.98 MB a chip instead of 13.52.
- **Stand-in:** the real attention output that the tt/ CPU oracle computed for that row (`captures-attn/`, every row has one).
  It already sits in the hub's L1, so the step includes no attention work or wait.
- The attention GR's block input is computed, checked and left in the hub's L1. A real attention block would also need it
  gathered or sent on; that cost belongs to attention and is not in the step.
- One more exchange: four a step.

| Version | Run | Period, layer 2, rows 50/17 | Steps consistent | Top-10 |
|---|---|---:|---|---|
| as built | `layer-p2-first-time-*`, `layer-p2-first-check-*` | **75.73 µs** (p99 76.51) | 200 of 200 | matches, both rows |
| read-ahead depth 1 only | `layer-p2-depth-*` (the last) | 74.20 µs | not checked | |
| optimised | `layer-p2-opt1-time-*`, `layer-p2-opt1-check-*` | **63.45 µs** (p99 64.16) | 200 of 200 | matches, both rows |
| one pair, as-built kernels | `layer-p1-regress-*` | 57.95 µs (p99 58.58) | | outputs as in the gate runs |

As-built accuracy (rms_rel against float64): attention block input 2.9e-3 and 2.8e-3; residual between the pairs 1.9e-3 and
1.3e-3; MLP block input 4.1e-3 and 3.7e-3; new residual 2.8e-3 and 2.4e-3.

Segments, µs: attention pair 1.5 + 2.5 + 4.3 + 2.5 + 2.1 + 4.7; write and second u 2.4; MLP pair 2.5 + 3.8 + 2.5 + 2.1 + 5.2; router 2.0; X3 2.4;
logits 2.4; top-10 7.0; gate|up 12.4; h' 3.9; y 4.4; X4 4.4; write 0.7.

**What the optimised version changes** (segments in µs, as built -> optimised):
- The gate's sigmoid runs on the streamers, on their own output tiles; the hub only multiplies and sums (4.7 -> 0.9 and 5.2 -> 1.5).
- The top-10 scan is split over the hub's five RISCs and merged (7.0 -> 4.7).
- The streamers no longer wait for a write barrier before raising DONE. The tiles and the increment use the same NoC,
  virtual channel and destination, so they arrive in order. The per-step checksums would show a late tile.
- h' uses the library's bf16-accurate sigmoid (3.9 -> 3.4); its result is packed to bf16 anyway.
- Fixed-weight read-ahead keeps one chunk in flight instead of two. That alone saved 1.5 µs; why was not investigated.
- A depth sweep did not move the gate|up segment (12.3-12.9 µs): its 4.6 MB arrive at about the DRAM's measured rate.

## 8i. Evidence runs for both scopes (2026-12-17 20:21-20:37Z, commit b6543381bd)

`windows/evidence.fish` ran, for each scope and layer, 25 row pairs x 200 steps twice: with per-step checksums and for timing; then
today's chain with both pairs on the same rows. `persistent/analysis/evidence.py` prints the full table; `spike-report.md` has the
main numbers.

| Scope | L2 | L12 | L47 | Worst p99 | Steps inconsistent | Top-10 set = float64 (chain) | Rule violations |
|---|---:|---:|---:|---:|---|---|---|
| one pair | 50.03 | 49.84 | 49.94 | 50.90 | 0 of 15,000 | 148 (129) of 150 | 0 |
| both pairs | 63.55 | 63.32 | 63.41 | 64.59 | 0 of 15,000 | 149 (132) of 150 | 0 |

- Top-10 misses, all on layer 12: one pair rows 6 and 19 (10th-to-11th gaps 5.8e-4 and 8.4e-4), both pairs row 22 (2.0e-3). With one pair
  the earlier kernels missed on layer 47 row 40 instead: which near-tie flips depends on the block input's last bits.
- The residual between the pairs is the one quantity that is not better than the chain's everywhere: 26 of 150 rows equal or worse,
  at most 1.43 x the chain's error.
- **Correction to 8g's code sizes:** they came from the largest build, which was a watcher build. Clean builds now: hub 15.3 + 4.1 + 13.8 +
  11.3 + 9.7 = 54.2 KB with both pairs, 14.8 + 4.1 + 13.3 + 11.0 + 9.1 = 52.3 KB with one; streamer 0.9 + 1.6 + 4.0 + 5.7 + 2.3 = 14.5 KB.
- Production check at about 20:37Z: no file changed under `/data/flash-next`, `~/.cache/tt-metal-cache` or `/data/qwen38-cache` (its own stopped
  run directory aside). Four directories under `/data/flash-next/.git` have new timestamps, from the lock file of my own `git status`.
- Board resets in all: 2, both during the first bring-up.

## 8j. Benchmark window, as prepared (results in 8l)

`windows/bench-all.fish` (production must be down) runs:
1. The persistent layer in both scopes on layers 2, 12 and 47, as a reference for part 3 in the same window.
2. **A chain of real layers:** `layer.py --layers 2,3,4,5 --pairs 2`. Each step uses the next layer's own weights and reads the residual the
   step before it wrote, so the read-ahead crosses layers. The reference is the same chain in float64. The attention outputs are
   still captured ones.
3. **Today's path, timed:** `chain.py --time 200` captures the same ops as one trace and launches it 200 times back to back, in both
   scopes. This would replace the 222 and 290 µs sums with a measurement.

Status: 25 off-chip tests pass and the chain kernels compile on the mock. The timing mode could not be dry-run there: the expert cache
is keyed to the real chips. New captures for layers 3, 4 and 5 are in `captures-attn/`.

## 8k. Several rows per step (design, 2026-12-17)

**Target:** one step of the two-pair layer for up to 5 rows, what an MTP-4 verify pass decodes at once.

### What it has to beat

From the device profile `~/flash-next-profile/run-20261217T171043Z` (chip 0, summed kernel time; tool `persistent/analysis/today_rows.py`):

| Scope, µs per layer | Plain step, 1 row | Greedy MTP-4 verify pass, 5 rows |
|---|---:|---:|
| MoE | 157 | 207 |
| One GR pair (read + write) | 62 | 61 |
| **MoE + one pair** | **219** | **268** |
| **MoE + both pairs** | **281** | **329** |

- **Calls covered:** per pass, 49 MoE calls and 98 GR pairs, all in the `verify_first` trace: the 48 backbone layers and one MTP layer. The
  MoE programs carry 5 rows. The GR programs always run a 32-row tile, which is why they cost the same for 1 row and 5.
- **Not covered:** the MTP drafts' own layers, attention, commit, and gaps between programs. Small GR copies and slices (2.4 µs a layer)
  are left out.
- So today pays about 17% more for 5 rows than for 1. The lead at 1 row (4.6x) will shrink.

### How many experts 5 rows need

Distinct experts among consecutive captured rows (layers 2, 3, 4, 5, 12 and 47; tool `persistent/analysis/unions.py`):

| Rows | Windows | Mean | p90 | Max |
|---:|---:|---:|---:|---:|
| 1 | 306 | 10.0 | 10 | 10 |
| 2 | 300 | 17.0 | 20 | 20 |
| 3 | 294 | 23.3 | 28 | 30 |
| 5 | 282 | **34.2** | 41 | 46 |

At 5 rows, 70% of the experts read serve one row and 30% serve two or more.

### Design

| Part | Choice | Why |
|---|---|---|
| Hub math | **one hub core per row**, running today's hub compute kernel unchanged | a single hub would need 5x the math and more than its code space; per row, nothing grows |
| Fabric | one more core for all exchanges, sending each row's payload straight to that row's hub on the other chips | a link has one sender channel per direction, so the hubs cannot each send |
| Fixed weights | read once; one matmul call applies all rows to a loaded weight tile (`rt_dim` = rows, `kt_dim` = the stride between rows) | supported by the stock LLK for 1x32 tiles |
| Experts | hub 0 merges the rows' top-10 into a union and multicasts one word per expert: its id and, for each row, its place in that row's ten | each expert is read once; a streamer applies it only to the rows that chose it, and sends the result to that row's hub |
| W2 | its tiles stay in L1 until used; the 2 x rows output columns accumulate in dest, at most 8 at a time | dest holds 8 fp32 tiles: 5 rows take two passes over the same tiles, without reading DRAM again |
| One-row step | keeps its own kernels | it cannot regress; the multi-row kernels are separate files (`mr_*`) |

- **Exchange payload at 5 rows:** X12 28.5 KB (twice), X3 17.3 KB, X4 51.2 KB. Each link has two channels and one is used; a second
  fabric core could halve the transfer time.
- **L1 on a streamer at 5 rows:** fixed ring 266 KB, W01 ring 230 KB, W2 288 KB, activations 113 KB. The hubs' region (about 400 KB)
  counts too, because L1 tensors are allocated at the same address on every core. The mock build checks that it fits.
- **Code:** no second hub core per row is needed. The fabric code leaves the hubs, and hub 0 gains the merge.
- **Cores:** 40 streamers + 5 hubs + 1 fabric = 46 of 110.

### Prediction (not measured; tool `persistent/analysis/predict.py`)

| Rows | Both pairs, µs a step | µs a row | One pair, µs a step |
|---:|---:|---:|---:|
| 1 | 63.4 (measured) | 63.4 | 50.0 (measured) |
| 2 | about 84 | 42 | about 69 |
| 3 | 99 - 102 | 33 - 34 | 82 - 86 |
| 5 | **126 - 139** | 25 - 28 | 106 - 120 |

- Against today at 5 rows: **about 2.4 to 2.6x with both pairs, 2.2 to 2.5x with one.** Today at 2 and 3 rows was not profiled.
- The expert streams are the largest growth: 34 quarter-experts instead of 10, at 1.04 µs each for W01 and 0.52 for W2, both measured.
- The range comes from a guess: 40 to 60 cycles for one weight tile and one row on a streamer. At 60 the experts are limited by math, not
  DRAM. Exchange growth assumes 8 GB/s, read off the one-row payload sizes. Merging the top-10s is guessed at 2 µs.

### Risks

1. Several hubs multicast to the same rectangle at once. The default multicast reserves its path, so this should be safe; untested here.
2. A step waits for its slowest row at every phase.
3. If the math guess is wrong, 5 rows move towards the upper end or past it. HiFi3 should give the same experts' product (bfp4 weights have
   no low mantissa bits) for a quarter less math; not tested.

## 8l. Side-by-side benchmark (2026-12-17 21:54-22:04Z)

Persistent parts ran on commit b1ae41aaf7 (`windows/bench-all.fish`). Today's timing needed two changes to `chain.py` only, committed afterwards.
Tables and reading: `spike-report.md`.

| Part | Run | Result |
|---|---|---|
| Persistent, one pair, L2 / L12 / L47 | `layer-side-p1-*` | 49.99 / 50.00 / 49.84 µs |
| Persistent, both pairs | `layer-side-p2-*` | 63.50 / 63.48 / 63.33 µs |
| Layers 2-5 in sequence, checksums | `layer-seq-check-*` | 408 steps, 0 inconsistent; every top-10 set right |
| Layers 2-5 in sequence, timing | `layer-seq-time-*` | 63.54 / 63.61 / 63.72 µs a layer, worst p99 64.59 |
| Today, traced, one pair | `chain-today-time-20261217T220409Z` | 231.8 / 231.5 / 232.0 µs, 10 rows each |
| Today, traced, both pairs | same run | 294.5 / 294.0 / 293.7 µs |

- **The old baselines hold:** 222 and 290 µs were 4% and 1% low. They summed kernel time on one chip and one prompt; the new figures are wall time
  per launch and include the gaps between programs.
- **Failed first:** today's timing. The test harness builds the MoE with its streamed policy, which syncs the device between stages, and a trace capture
  does not allow that. The process hung with the capture open, so I stopped it and the script reset the boards (22:02:44Z). Fix: the served
  model's policy (`RESIDENT_ASYNC`) during timing, and an immediate exit if a capture fails.
- `chain-today-time-20261217T215836Z` is that failed run, with no data. `...T220341Z` is a first pass on row 17 only: valid, but replaced
  by the ten-row run, because today's time depends on how a row's experts spread over the chips.
- Board resets in all since the spike began: 3 by the watchdog, plus one in each restore.

## 8m. Multi-row window, prepared (2026-12-17, off-chip only)

**Script:** `windows/bench-rows.fish`, on its own (nothing shared with `bench-all.fish`). Each part runs through `rows.fish` or `chain.fish` with
a hard time limit and the watchdog; a failed part does not stop later ones; no part starts after 20 minutes. `DRY=1` prints the plan.

| # | Part | Limit |
|---|---|---:|
| 1 | First contact: 2 rows, 2 steps, checksums. If it hangs or is wrong: `--serial-mc`, `--row-calls`, then both | 90 s each |
| 2 | Correctness: 2, 3 and 5 rows on layer 2, both pairs, 1, 2 and 200 steps with checksums | 180 s |
| 3 | Both scopes on layers 2, 12 and 47: 2, 3 and 5 rows, 200 steps with checksums, then 200 for timing | 180 s each |
| 4 | 5 rows with one matmul call a row, to see what the single call is worth | 120 s |
| 5 | Today's 5-row form, traced, on the same 5-row windows | 420 s |

- **Windows:** for each layer and row count, the consecutive rows that share the most experts against those that share the fewest, and two
  typical ones. On layer 2 that includes 2 rows and 3 rows that share none (unions 20 and 30) and 5 rows that share 45 of 50.
- **Pass rule for a launch** (`rows.py measure`): every checksum consistent, the chips agree, block input rms_rel under 1e-2, at most 2 rows
  with a different top-10 set, and new residual under 1e-2 on the rows whose set is right. Wrong results exit 4, hangs 3.
- **References** for all 306 rows were computed ahead (`windows/precompute.fish`, `captures-attn/refs-p*-layer*.npz`), and one process covers 2, 3
  and 5 rows on one copy of the weights, so the window should take 6 to 8 minutes.
- **Expected downtime if production were up:** 8 to 10 minutes with the restore; worst case about 27 minutes (20 minutes of parts, the last
  part's limit).

**Today's 5-row path** (`chain.py --time-five`): the MTP-4 verify layer's steps from `ttnn/mtp_v2.py` without attention: GR on the 32-row tile, the
MoE through a 5-row instance built as there, the slice before it and the pad after. Served policy, program cache on, exit on a failed capture.
- It could NOT be dry-run. On the mock cluster the session crashes inside stock ops (slice, all-gather) and fused programs alike, with one or two
  command queues and with or without the program cache; the persistent programs run there. Re-keying the expert cache for the mock did work.
  The attempt is removed. So part 5 runs last and nothing depends on it.

**Fallbacks compiled and tested off-chip:**
- `--serial-mc`: the hubs multicast one after another, each waiting for the previous one's acknowledgements.
- `--row-calls`: one matmul call a row instead of one call for all rows (the `rt_dim` form with 1x32 tiles has not run on hardware).

**Review of concurrent multicasts from the hubs** (risk 1 of 8k):
- Read in `dataflow_api.h` and `noc_nonblocking_api.h`: every multicast used, loopback ones too, sets `NOC_CMD_PATH_RESERVE`, is not linked and is
  not posted. The tree's two documented hang conditions do not apply: a linked transaction pending on a command buffer (`sanitize.h:415`), and
  posted multicasts (a Wormhole note).
- A hub's data and its GO word leave on the same NoC and virtual channel (VC 4), so they arrive in order. Rows have separate GO words, and only
  hub 0 writes the union.
- **Not established:** whether two reserved multicasts from different cores into the same rectangle can block each other. Nothing in the tree says,
  and production has no such case (its multicasts come from one core, or go to disjoint rectangles, or use different NoCs). That is why part 1 is
  small and has the serial fallback.

**Mock cluster:** `mock/qb2_11x10.yaml` is the 4-chip description with two core columns masked, which gives the real 11x10 grid, and `bench.py` uses
the real chips' NoC map on it. All persistent variants compile there. 49 off-chip tests pass.

## 8n. Multi-row, as built (2026-12-17 23:26-23:30Z, commit a33dede8c4)

`windows/bench-rows.fish`, all parts passed in 185 s; log `logs/bench-rows.log`; summary tool `persistent/analysis/rows_summary.py`. Runs:
`rows-first-*`, `rows-check-*`, `rows-p{1,2}-L{2,12,47}-20261217T2327*..2329*`, `rows-rowcalls-*`, `chain-today-five-*`, `layer-one-row-p{1,2}-*`.

**It works as designed:** no fallback was needed. Concurrent multicasts from up to five hubs did not hang in about 16,000 steps, and one
matmul call for all rows (`rt_dim`) gives right results.

| Scope | Rows | µs a step, median over layers 2, 12, 47 | µs a row | Today, 5 rows, measured | Faster by |
|---|---:|---:|---:|---:|---:|
| One pair | 2 | 84.1 | 42.1 | | |
| One pair | 3 | 130.0 | 43.3 | | |
| One pair | 5 | **219.4** | 43.9 | 322.5 (294 - 346) | 1.47x |
| Both pairs | 2 | 105.5 | 52.8 | | |
| Both pairs | 3 | 160.9 | 53.6 | | |
| Both pairs | 5 | **272.9** | 54.6 | 374.6 (348 - 398) | 1.37x |

- **Correctness:** 7,200 checksummed steps in the scope runs and 1,218 in the correctness part, 0 inconsistent. Top-10 set equal to float64 on
  237 of 240 timed rows (three near-ties on layer 12). (My first write-up of this run said 12,000, 2,430 and 357 of 360; those counts were wrong,
  and so is the 357 of 360 in commit 50a01359f8's message.) Block input rms_rel at most 4.3e-3; new residual median 1.7e-3 to 2.5e-3. Windows with no
  shared expert (2 rows / 20 experts, 3 / 30) and with up to 46 of 50 distinct all pass.
- **Today's 5-row path** (traced, same windows, 4 per layer and scope): output equals the untraced run on 24 of 24. Its new residual is 6e-3 to
  1.3e-2 from float64 (median), ours 1.7e-3 to 2.5e-3. The profile's sums (268 and 329 µs) were 17% and 12% below these wall times.
- **One row did not regress:** 49.97 and 63.51 µs.
- **The prediction was wrong by 2x** (126-139 µs predicted for 5 rows and both pairs). Time does not depend on the union (29 or 45 experts: the same).

**Where 5 rows and both pairs spend 273 µs** (layer 2, worst hub, µs): X12 21.5 and 24.8; X3 17.6; X4 52.4; gate|up 57.7; the two gate matvecs 13.3 each;
logits 16.5; h' 12.0; second u 8.3; the rest 15.
- **The exchanges take about 116 µs.** I assumed 8 GB/s from the one-row payloads. Under load a link carries about 3.5 GB/s, and an all-gather
  on a line puts three chips' payloads on the last link: 154 KB for X4 at 5 rows.
- One matmul call a row instead of one for all rows makes no difference (276 against 273 µs): the streamers' math is not the limit.
- The hubs' multicasts do queue behind each other: the logits segment, which starts with four multicasts a hub, grows from 2.4 to 16.5 µs.

**Plan:** (1) X4 as unicast slices: a chip needs only its own 640 of each row's partial, which cuts the busiest link from 154 to 51 KB;
(2) the four block-input multicasts a hub as one; (3) the second fabric channel for half the rows.

## 8o. Multi-row after one round of tuning (2026-12-17 23:33-23:36Z, commit a3eb26214f)

Whole `bench-rows.fish` window again, all parts passed in 182 s. Summaries: `logs/rows-opt1-summary.txt` and `logs/rows-asbuilt-summary.txt`; the
as-built run directories were renamed `runs/asbuilt-*`. Tables: `spike-report.md`, "Several rows per step".

| Scope | 2 rows | 3 rows | 5 rows | Today, 5 rows | Faster by | As built, 5 rows |
|---|---:|---:|---:|---:|---:|---:|
| One pair | 79.0 | 119.4 | 202.9 | 322.4 | 1.59x | 219.4 |
| Both pairs | 100.1 | 150.6 | 256.6 | 374.9 | 1.46x | 272.9 |

**Changes:** X4 as unicast slices (a chip gets only its own 640 of each other chip's partial, one packet each); the four chips' X3 payloads go to
the streamers in one multicast, with h read at the payloads' stride.

**Correction to 8n:** I blamed the fabric for all 52 µs of the X4 segment. That segment also holds the streamers' W2 pass, which is most of it:
with the fabric load cut to a third the segment stayed at 50 to 52 µs. The gain came from the multicast change (logits 16.5 -> 1 to 6 µs) and
the smaller hold-ups it removed.

**Segments at 5 rows, both pairs, layer 47, slowest hub (µs):** X12 28.1 and 29.4; X3 20.4; gate matvecs 14.7 and 14.8; gate|up 46.0; X4 with W2
52.4; top-10 and merge 18.0; h' 4.6; the rest about 32.

**Candidates, not tried:**
1. The second fabric channel: `gr_fold.line(mesh).links` reports 2 between neighbours. A second fabric core for half the rows should halve X12
   and X3 (about 78 -> 40 µs).
2. A smaller X12: sum the four branches before the exchange. That needs the norm statistics first (one more small exchange a GR read) and a
   variant of the hub compute kernel.
3. The gate's sigmoid on the streamers: five rows cost about 12 µs more per GR read than one row.
4. W2 in one pass: 5 rows need 10 accumulators and dest holds 8.

## 8p. Second fabric channel (2026-12-17 23:40-23:43Z, commit before this one)

`bench-rows.fish` with two fabric cores, rows alternating between them, each on its own channel of the links. All parts passed in 185 s (18 of
18 scope launches right). Summary `logs/rows-fab2-summary.txt`, log `logs/bench-rows-fab2.log`.

| Scope | 2 rows | 3 rows | 5 rows | One channel, 5 rows |
|---|---:|---:|---:|---:|
| One pair | 83.4 | 122.5 | 216.5 | 202.9 |
| Both pairs | 106.4 | 154.2 | 274.7 | 256.6 |

- **It does not help.** X12 went from 28 to 26 µs and X3 from 20.4 to 19.5, while u, low rank, logits, gate|up and h' all grew by 3 to 10 µs.
- So the links' throughput does not set the exchange segments, as 8n and 8o claimed. Those segments also contain the streamers' matvecs and their
  writes of every row's tiles, and the hubs' waits. The fabric core now stamps each exchange, to split the segment before anything else changes.
- One row: 49.97 and 63.51 µs.

**Residual outliers** (`persistent/analysis/outliers.py`, on the one-channel runs): the only rows whose new residual is more than 2.6e-3 from
float64 are the top-10 near-tie rows: layer 12 row 19 with one pair (2.9e-2; 10th-to-11th gap 8.4e-4) and layer 12 row 22 with both pairs
(3.2e-2; gap 2.0e-3). Their block input is right (2.5e-3 and 2.8e-3): the chips pick the eleventh expert for the tenth. Today's 5-row path gives
3.1e-2 and 3.5e-2 on the same two rows.

**Superseded by 8q:** the second channel looked slower because the hubs' contending multicasts hid everything else. On the strict-turn-order
step it is 3 to 5 µs faster, with the second fabric core placed after the hubs.

## 8q. The three changes, and what was really slow (2026-12-17 23:46Z - 2026-12-18 00:18Z)

**Finding: the hubs' multicasts contended.** Every phase, each of the five hubs multicasts its row's input and its GO word to the streamers'
rectangles (path-reserved multicasts). Issued at the same time they held each other up, and held up the fabric deliveries and the streamers'
writes too. `SERIAL_MC` (built as a fallback: hub r multicasts when hub r-1's are acknowledged) is 50 µs a step faster at five rows and both
pairs, with a p99 of 204 instead of 300 µs. It is now the default; `--concurrent-mc` gives the old form.

**Final window** (`bench-rows.fish`, commit 2c80bb60a8, 00:14-00:18Z; all parts passed in 186 s, 18 of 18 scope launches right; summary
`logs/rows-final-summary.txt`, log `logs/bench-rows-final.log`; runs `rows-p{1,2}-L{2,12,47}-20261218T0015*..0017*`):

| Scope | 2 rows | 3 rows | 5 rows | Today, 5 rows | Faster by | 5 rows before (8o) |
|---|---:|---:|---:|---:|---:|---:|
| One pair | 76.6 | 105.1 | 160.5 | 322.3 (294-346) | 2.01x | 202.9 |
| Both pairs | 96.2 | 131.3 | 200.8 | 374.7 (348-398) | 1.87x | 256.6 |

- 7,200 checksummed steps in the scope runs, 0 inconsistent. Top-10 set = float64 on 118 of 120 rows (one pair) and 119 of 120 (both).
- Block input within 4.3e-3; residual median 1.7e-3 to 2.5e-3 by layer. Worst p99 at 5 rows: 163.9 and 204.0 µs.
- One row in the same window: 49.98 and 63.50 µs. No one-row kernel or `layer.py` code changed in this round.
- The window with strict turn order alone (commit c9b19412a4, 00:03-00:06Z, `logs/rows-serial-summary.txt`): 76.8 / 106.7 / 164.4 and
  97.5 / 133.9 / 206.0 µs; all parts passed.

**Each change, five rows, median of the three layers' medians** (4 windows a layer, 200 steps; launches interleaved by `variants.fish`):

| Change | One pair | Both pairs | Kept | Note |
|---|---:|---:|---|---|
| Base: hubs in strict turn order, one channel | 163.6 | 205.5 | | `logs/variants-serial-summary.txt` |
| Hubs multicast without turns (as in 8o) | 204.1 | 258.2 | no | worst p99 255 and 309 µs, against 168 and 209 |
| Second fabric channel | 160.1 | 200.5 | **yes** | exchanges arrive 2 to 3 µs sooner each; top-10 unchanged |
| Fast gate sigmoid (bf16-accurate exp, one Newton step) | 163.1 | 204.7 | no | within noise; one more near-tie miss (58 of 60 against 59) |
| Quarter-size GR exchange, TIMING PROBE | 160.9 | 198.9 | not built | results wrong by design; an upper bound for summing the branches first |

- The same three changes on the contended step (23:57-00:01Z, `logs/variants-contended-summary.txt`): base 204.2 / 256.7, fast sigmoid
  203.4 / 257.1, probe 204.6 / 260.8; the second channel 216.5 / 274.7 (8p). Nothing showed, because the contention paced the step.
- The probe sends bytes 4224.. of each row's X12 payload (one packet a row instead of two). Summing the branches before the exchange would
  also need a small exchange of the norm statistics and one more hop through the hub, so its real gain is below the probe's.
- A second fabric core placed before the hubs (which moves every hub one core out) cost 8 µs on the contended step; it now sits after them.

**Where 200 µs go** (5 rows, both pairs, layer 47, chip 0's first hub, µs): experts with the final exchange 87 (gate|up 44.6, h' 11.3, X4
30.9); the two GR exchanges 20.6 and 19.7 and the block-input exchange 14.0; the two gate matvecs 12.4 each; top-10 and merge 16.9; the rest
16.8.
- Exchange split on chip 0 (µs: the streamers' shares / sends / arrival): X12 7.9 / 1.5 / 5.8 and 5.0; X3 4.2 / 1.0 / 3.3; X4 20.4 / 1.7 / 3.6.
- **Hubs still take turns:** the last hub reaches each multicast 6.3 to 7.2 µs after the first, 40 µs a step over the six multicast phases
  (`last hub after first` in each run's log). The streamers start a phase when the last row's input is there.

**Residual outliers** (`persistent/analysis/outliers.py`): unchanged from 8p. Layer 12 row 19 (one pair, 2.9e-2) and layer 12 row 22 (both
pairs, 3.2e-2) are the only rows above 2.6e-3. Both are top-10 near-ties: the chips take expert 247 for 98, and 0 for 121. On row 19 the
bf16 CPU oracle takes 247 too. Today's 5-row path has 3.1e-2 and 3.5e-2 on the same two rows (its timing files do not keep the ids).

**Candidates, not tried:**
1. One multicast a phase for all rows (the hubs hand their row's input to one core): up to 40 µs.
2. Summing the GR branches before the exchange: under 3 to 7 µs.
3. W2 in one pass (5 rows need 10 accumulators; dest holds 8).

## 8r. One multicast a phase for all rows (2026-12-18 00:28-00:34Z, commit 36404bc552)

**Change.** A caster core a chip (`mr_caster.cpp`, BRISC only, the next idle core after the hubs and the second fabric core).
- The act region now has one part a phase with the rows side by side (`rows.act_layout`): u 8192 B a row, low rank 640, block_in 1280, h 5120
  (the four chips' slices, no longer the whole X3 payloads), h' in two parts of 2048. The streamers take a stride a phase (`STR_*`).
- Each hub writes its row's share into the caster's copy of that part (the same addresses as on the streamers; the range is free on every
  non-streamer core) and raises a counter there. When every row's share is in, the caster multicasts the part once to the two rectangles,
  then the rows' five GO words in one multicast.
- Consecutive events use counters 0 and 1 in turn, because a hub may hand in slab 1 of h' before another has handed in slab 0.
- `--no-caster` keeps the hubs multicasting in strict turn on the same layout. Checked at 00:36Z on layer 47, 5 rows, both pairs
  (`rows-turns-*`): right with checksums, 208 and 212 µs a step. That is about 9 µs slower than 2c80bb60a8's 200.6 µs, because h now goes
  as four multicasts a hub. To get 2c80bb60a8's behavior exactly, check that commit out.

**Order of work:** 49 off-chip tests and all variants compiled; first contact at 2 rows passed; then `check` at 2, 3 and 5 rows with checksums
(steps 1, 2 and 200, two windows each): 18 of 18 right, no inconsistent step; then the window.

**Window** (`bench-rows.fish`, 00:31-00:34Z; all parts passed in 181 s; `logs/rows-caster-summary.txt`, `logs/bench-rows-caster.log`; runs
`rows-p{1,2}-L{2,12,47}-20261218T003*`, `chain-today-five-20261218T0033*`):

| Scope | 2 rows | 3 rows | 5 rows | Today, 5 rows | Faster by | 5 rows before (8q) |
|---|---:|---:|---:|---:|---:|---:|
| One pair | 68.5 | 89.9 | 131.3 | 322.3 (294-346) | 2.46x | 160.5 |
| Both pairs | 85.9 | 113.1 | 163.2 | 375.0 (348-398) | 2.30x | 200.8 |

- Medians over all 12 windows of a scope. As the median of the three layers' medians: 131.45 and 163.31 µs, today 317.8 and 373.2 µs.
- 7,200 checksummed steps, 0 inconsistent; 18 of 18 scope launches right. Top-10 set = float64 on 118 of 120 (one pair) and 119 of 120 (both),
  the same rows as before. Block input within 4.3e-3; residual median 1.7e-3 to 2.5e-3 by layer.
- Worst p99 at 5 rows: 136.5 and 168.3 µs. One row: 49.98 and 63.52 µs. One matmul call a row: 165 and 170 µs (no gain, as before).
- **The gathering is inside the step.** Chip 0, both pairs, layer 47 (µs): the caster's own time an event is u 2.8, low rank 0.8, block_in 0.9,
  h 2.0, union 0.6, h' 1.0 and 1.3, 13.0 a step; waiting for the last row's share after the first hub's is 1.7 and 0.4 (u), 3.1 and 3.1 (low
  rank, because the rows' X12 payloads land one after another), 0.2 (block_in).

**Above the DRAM floor** (5 rows, both pairs, layer 47, chip 0's first hub; 35 or 36 experts a window). The floor counts every byte a step
reads at 450 GB/s a chip: fixed weights 4,900 tiles = 10.04 MB (22.3 µs) and 0.691 MB a quarter-expert (1.54 µs each).

| Part | Measured | DRAM alone | Above |
|---|---:|---:|---:|
| The two gated-residual reads (u, GRD, X12, low rank, GRU, gate) | 63.8 | 15.3 | 48.5 |
| Experts: W01, h', W2 with the shared down, final exchange | 82.4 | 56.3 | 26.1 |
| Block-input exchange with the router matvec | 9.3 | 1.5 | 7.8 |
| Top-10, union (the shared gate matvec runs alongside) | 7.5 | 3.6 | 3.9 |
| Residual write | 0.8 | 0 | 0.8 |
| **Step** | **163.8** | **76.8** | **87.0** |

- One row for comparison: 63.5 µs measured, 37.7 µs DRAM alone, 25.8 above. A gated-residual read costs 13.5 µs at one row and 32 at five.
- Inside one gated-residual read (µs): hub math before 2.0; u cast 2.8; the streamers' GRD about 7.7; X12 sends 1.5 and arrival 5.6; low
  rank 2.0; hand-in wait 3.1 and cast 0.8; the streamers' GRU about 5.8; gate 0.9.
- The break-even of 131 µs is 54 µs above the floor, so 33 of the 87 would have to go.

**Not done:** u still travels as four 2048-byte slabs with 1280 used each (compacting it like h would save about 0.8 µs a read).

## 10. Full decode at one row a step: design (M1, 2026-12-18, off-chip)

**Route chosen: today's attention stays; the persistent kernels run as one launched program a layer inside today's step.**
- Today's layer body is PLE, attention GR read, attention (GDN or QSA), then `_route_through_gr_and_moe` (attention GR write, MLP GR read,
  MoE, MLP GR write). Both decode bodies (`forward_decode`, and the traced `forward_decode_generic` the server runs) call that one method.
- **Program B** replaces `_route_through_gr_and_moe`: the one-pair step (the 50.0 µs scope) with the attention pair's write in front of it,
  launched once a layer with `n_steps = 1`. It reads today's tensors itself (attention output, the injection of today's GR read) and writes
  the new residual tensor. No separate bridge program is needed: the trace orders the launches, so the host is not in the loop.
- Today's attention GR read stays in the as-built version. Replacing it with a second launched program (A) is a later step, worth it only if
  a launch costs less than about 50 µs.
- The residual also stays in the hub's L1 between layers; the tensor copy is written because today's GR read needs it. Layers 0 and 1
  (embedding, PLE) and the final mixer take and give real tensors, so the hub reads the tensor there.

**Why not a program that stays loaded, with a bridge:** main's suggestion cannot work with today's attention unchanged.
- A core runs one program at a time, and today's attention, GR read, embedding and mixer run DRAM-sharded matmuls on the DRAM banks' reader
  cores (`placement.reserved_cores`, `decode_matmul.mesh_dram_bank_worker_signatures`), which are 8 of my 40 streamers. Ordinary ttnn ops in
  them (adds, permutes, reshapes) take cores from (0,0) upwards. The persistent program holds 41 to 43 cores for as long as it is loaded.
- tt-metal can run programs side by side only on disjoint sub-devices; today's placement code assumes the whole grid.
- Porting attention instead (GDN is 3,897 lines of Python and QSA 8,171) is weeks, not the fastest honest route.

**What this route gives up:** it is not persistent. Each launch pays the dispatcher for the kernels' binaries (they are relayed to the cores
on every launch: `kernel_bins_cmds` in `tt_metal/impl/program/dispatch.cpp`), and nothing is read ahead across layers. I do not know the
launch cost for 40 streamers and a hub; today's ops cost a few µs each with far smaller kernels. **It is the first thing M2 measures.**

**State between launches.** Circular buffers do not survive a launch, so everything kept lives in the `region` and `act` L1 tensors:
the residual, and all counters. The kernels count monotonically (GO words, arrival counters, ranking marks), so the hub zeroes them and
multicasts GO = 0 as the last thing in a launch; a stale value would let the next launch run ahead.

**DRAM a chip (32 GB).** The quarter-expert layout is 354 MB a layer, 17.0 GB for 48 layers, plus 0.32 GB of fixed strips. Production's
compact expert layout is 69 GB on disk for 4 chips, 17.3 GB a chip. Both do not fit together.
- The persistent-path process builds production's layers with `expert_residency="streamed"` (as the test harness does), so production's
  experts are never resident, and loads the quarter-expert layout instead (about 10 s a layer, 8 minutes).
- Today's path runs in its own process with its experts resident, in the same window.
- **Context without prefill:** prefill needs production's experts. The test teacher-forces the prompt through the decode step, one row at
  a time, on each path. That builds the GDN state and the QSA cache the same way on both.

**Hub code.** Program B's hub is the one-pair hub (40.1 KB of the 69 KB limit) plus the write call and the tensor reads: about 43 KB. No
second hub core.

**What is compared at each milestone.**
- M2 (layers 2 to 5, real GDN and QSA, 51 tokens in order so the attention state is real): each layer's output residual on the hybrid path
  against today's path on the same inputs and against the oracle's captures; chips agree; the hub's checksum of each step against the tensor
  read back. Time: the four layers as a trace, hybrid and today's, in the same window. As-built first.
- M3 (48 layers): logits of every teacher-forced token against today's path and the oracle (top-1, KL, PCC of the final hidden state);
  ms a token over 100+ traced steps, hybrid and today's, same window; time by layer type from the layers' share of the trace.
- M4: A3 acceptance and A1 KL as far as they run without prefill; otherwise the closest subset, named as such.
- Throughout: the one-row persistent step (50.0 and 63.5 µs) must not regress; its kernels get new build modes, not new behavior.

## 11. M2: a few real layers with real attention (2026-12-18 01:26-01:40Z)

**Program B** (`oneshot.py`, the `ONESHOT` build of `fl_hub_dm.cpp` and `fl_hub_compute.cpp`; the streamers' kernels are unchanged).
- The hub reads today's tensors itself: the attention output (20 tiles), the injection (4 values) and, at a boundary, the residual (80
  tiles). Only row 0 of a tile is data, 32 bytes at 0 and 32 at 512. It writes the new residual to one fixed tensor the same way and keeps
  a copy in L1, so between two layers it reads nothing but the attention output and the injection.
- **Found: a NoC read from DRAM lands only where the destination has the source's low six address bits.** The second half-rows, read to an
  address 32 past a 64-byte boundary, never arrived (they read as zero; the first halves were right). They now go to a staging area and
  BRISC copies them. Writes to DRAM from such addresses do arrive.
- Everything a launch counts with is zeroed before it returns (GO by multicast, the ranking marks, NCRISC's two words, the arrival counters).
- **Self test** (`oneshot-self4-*`, program B alone, captured inputs, layers 2 to 5 chained, rows 50 and 17, twice): 16 of 16 right. New
  residual 2.0e-3 to 2.7e-3 from float64, top-10 set right on 16, the tensor equals the hubs' copy, checksums match, chips agree, and the
  second pass repeats the first exactly.

**Real attention** (`hybrid.py`; `oneshot-m2a-*`, repeated in `oneshot-m2time-*`). Today's layers 2 to 5 are built from the checkpoint by the
test harness; the 51 prompt tokens run in order, so the GDN state and the QSA cache are real. Layer 2's inputs are the oracle's; each
layer's 51 outputs feed the next. Then the same with program B in place of `_route_through_gr_and_moe`.

| Layer | Type | Today against the oracle (rms median / max) | Hybrid against the oracle | Hybrid against today, same inputs | Launches consistent | Top-10 set = today's |
|---|---|---|---|---|---:|---:|
| 2 | GDN | 3.1e-2 / 7.3e-2 | 2.7e-2 / 7.0e-2 | 1.4e-2 / 4.5e-2 | 102 of 102 | 44 of 51 |
| 3 | QSA | 4.7e-2 / 1.6e-1 | 4.1e-2 / 1.5e-1 | 1.2e-2 / 8.1e-2 | 102 of 102 | 41 of 51 |
| 4 | GDN | 6.1e-2 / 2.1e-1 | 5.6e-2 / 1.9e-1 | 1.3e-2 / 7.2e-2 | 102 of 102 | 44 of 51 |
| 5 | GDN | 7.2e-2 / 2.1e-1 | 6.4e-2 / 2.0e-1 | 1.2e-2 / 5.9e-2 | 102 of 102 | 45 of 51 |

- "Consistent": the residual tensor read back equals the hubs' copy, every chip's checksum word matches, and the chips agree on the experts.
- Both paths are far from the oracle here (3e-2 to 7e-2, against 2e-3 for the MoE and GR part alone with a captured attention output). The
  difference is today's attention on the chips; the hybrid is a little closer than today's path on every layer.
- The oracle is the tt/ CPU model on the whole prompt at once (`oracle_full.py`, 33 s for 48 layers; `captures-full/oracle.npz`).

**Time** (the benchmark's two-pair scope: today's attention GR read, then the route with a captured attention output; a trace launched 200
times, three times over, rows 50 and 17; today's and the hybrid in the same process):

| | Today | Hybrid, residual read from its tensor | Hybrid, residual kept in L1 | Faster by |
|---|---:|---:|---:|---:|
| As built (`oneshot-m2time-*`, layers 2 to 5) | 292 to 299 µs | 196.5 to 197.2 µs | 185.8 to 186.0 µs | 1.58x |
| One core range a row instead of a core (`oneshot-m2fix2-*`, layers 2 and 3) | 294 to 298 µs | 158.7 to 158.8 µs | 147.5 to 147.7 µs | 2.00x |

- Traced output equals untraced on every case where they are comparable.
- **Launch cost.** The hub's own stamps give 51 µs for program B's step. Today's attention GR read is about 55 µs by the morning profile, so
  a launch of program B costs about 41 µs on top of its step (about 80 µs as built). `bench.crs` made one core range a core, and the
  dispatcher relays every kernel binary once per range on every launch; one range a row of streamers (9 instead of 40) took 35 µs off.
- Reading the residual from its tensor (160 pieces) costs 11 to 14 µs; between layers it is not needed.
- Not timed here: whole layers with their attention. That comes with M3's traced step.
- **CORRECTION (02:20Z): the first merged-range build was wrong, and I had timed it without checking it.** `oneshot-m2merge-*` (150.5 µs)
  and the first full hybrid run (`full-hybrid1-*`, 17.37 ms a step) computed garbage: 42 of 80 output tiles of the MoE were about 1e33.
  A buffer's configuration is written per core range, and a merged row held streamers with two sizes of the fixed-weight ring, so the 21
  cores with an extra unit got the smaller ring and their last unit read wrapped tiles. Found on layer 0 of the full run; layers 2 and 6
  alone failed the same way. Fix: one ring size for every streamer. The table's second row is the corrected build, checked first
  (`oneshot-m2fix0-*`, `oneshot-m2fix2-*`: 12 of 12 and 204 of 204 launches consistent, the same errors as the as-built run to three
  digits). Rule kept from now on: no timing of a build that has not passed its check.

## 12. M3 and M4: the whole decode step (2026-12-18 01:47-02:46Z)

**What ran.** `full.py` builds today's 48-layer model with today's builder (`build_target`) and runs one row a step.
- `--path today`: its experts resident. `--path hybrid`: built with `expert_residency="streamed"` and never asking for its experts; the
  quarter-expert layout of all 48 layers loaded instead (465 s), and program B in place of every layer's `_route_through_gr_and_moe`.
  Each path is its own process: both expert layouts do not fit in DRAM together.
- Today's attention GR read, GDN, QSA, embedding, PLE, final mixer and LM head are unchanged in both.
- **Context:** no prefill. The captured 51-token prompt is teacher-forced through the decode step, so the context is 0 to 50 tokens for the
  logits and 51 for the timed step. QSA's cost grows with context; the morning profile was at 8K.
- Layer 1's PLE and the final mixer free the residual they are given, so layers 0 and 47 hand on a copy of the fixed residual tensor.
- **The step:** `prepare_decode_inputs` + `forward_decode(..., _prepared_inputs=...)`, the form the model offers for trace replay. It is
  run once (to compile that position's programs: today's QSA is not the same programs at every position), rolled back with today's
  snapshot and restore, captured as a trace, and launched 120 times back to back, three times. The trace's first launch gives exactly the
  untraced step's logits on both paths.
- **Two things in the clone that are not mine:** (1) the eager `forward_decode` without prepared inputs recurses for ever at layer 1
  (`ple_layer_fused` hands a step without a prepared row to `_apply_ple`, which calls it again), so every token goes through the prepared
  form; (2) a trace captured at a position whose QSA programs were never run fails with `!is_capturing_trace` (one board reset, 01:45Z).

**Time** (ms a step, host clock over 120 launches; today `full-today3-*` and `full-today4-*`, hybrid `full-hybrid2-*` and `full-hybrid3-*`):

| | Today | Hybrid | Faster by |
|---|---:|---:|---:|
| Whole step, 48 layers, context 51 | 26.65 (26.64, 26.65, 26.65) | 17.33 (17.33, 17.33, 17.33) | 1.54x |
| One GDN layer alone (layers 4 and 44) | 442.9 and 442.5 µs | 295.9 and 295.7 µs | 1.50x |
| One QSA layer alone (layers 3 and 47) | 684.7 and 660.3 µs | 490.3 and 489.5 µs | 1.37x |

- A layer alone is its attention GR read, its attention and the route, as one trace launched 200 times at position 52. The hybrid's
  layer reads the residual the launch before wrote, as between two layers of the model.
- **By layer type, today:** 36 GDN layers 15.9 ms, 12 QSA layers 8.1 ms, everything else (embedding, PLE, final mixer, LM head) 2.6 ms.
  **Hybrid:** 10.6 ms, 5.9 ms and 0.8 ms.
- **The parts do not add up the same way on both paths.** The step saves 9.32 ms, 194 µs a layer; the layers alone save 147 µs (GDN) and
  171 to 194 µs (QSA), 7.5 ms in all. So today's layers cost about 38 µs more inside the step than alone, and the hybrid's do not. I have
  not found out why; a profile of today's step would show it.
- Inside a layer, the GR and MoE part is 294 µs today and 147 µs on the hybrid (section 11), so today's attention costs about 149 µs
  (GDN) and 370 to 390 µs (QSA) at this context.

**GDN and QSA by program.** Not measured at this context: it needs the device profiler in this harness, which is chip work. The morning
profile (served path, 8K-token prompt, chip 0 kernel time, `~/flash-next-profile/latest/analysis/plain-8k-programs-chip0.csv`) gives:

| GDN, 148 µs a layer | µs | QSA, 815 µs a layer at 8K | µs |
|---|---:|---|---:|
| `gdn_step` (conv, recurrence, norm, gate) | 71.8 | top-k over large indices | 279.6 |
| qkvzab projection (matmul) | 34.4 | sparse SDPA | 251.6 |
| output projection (matmul) | 15.2 | indexer score | 71.4 |
| output reduce-scatter | 15.2 | merged projection (matmul) | 45.6 |
| hidden all-gather | 10.0 | main tail | 28.4 |
| sharded to interleaved | 1.5 | reshape, slice, score merge, selection row | 43.5 |
| | | output matmul, reduce-scatter, widen | 36.4 |
| | | index tail, post attention | 32.2 |
| | | two all-gathers | 24.6 |

- GDN does not depend on the context: 149 µs measured here against 148 µs there.
- QSA is 370 to 390 µs here against 815 µs at 8K, so about 430 µs of the three large programs is context. Which of them, I cannot say
  from these runs.

**Logits and hidden state** (51 teacher-forced tokens; `analysis/full_compare.py` on `full-today3-*/today.npz` and
`full-hybrid2-*/hybrid.npz`; the oracle is the tt/ CPU model with BF16 experts, the chips use 4-bit experts on both paths):

| | Today against the oracle | Hybrid against the oracle | Hybrid against today |
|---|---:|---:|---:|
| Top-1 equal | 40 of 51 | 40 of 51 | 49 of 51 |
| KL, mean / median / max (nats) | 0.192 / 0.078 / 2.32 | 0.191 / 0.083 / 1.76 | 0.040 / 0.024 / 0.18 |
| Final hidden state, PCC median / min | 0.9781 / 0.608 | 0.9775 / 0.610 | 0.9921 / 0.937 |
| Layer-47 residual, rms median | 0.261 | 0.226 | 0.147 |

- KL is KL(reference || path) of the next-token distributions over the 248,320-token vocabulary.
- Every layer's output residual was saved for every token. Against the oracle the rms error is 0.03 at layer 0 and 0.23 to 0.32 from
  layer 6 on, on both paths; the hybrid is closer than today's path on 44 of 48 layers.
- The first hybrid run (`full-hybrid1-*`) was the wrong merged-range build (section 11) and is not used.

**M4: the repo's gates, as far as they run here.**
- **A3 (startup acceptance replay), a subset.** The gate replays twelve shipped CPU greedy records through the server and pins the first
  index where the device's greedy stream leaves the CPU's. Here the prompt cannot be prefilled (prefill needs today's experts), so it is
  teacher-forced through the decode step and the model then generates greedily with today's own greedy resolve
  (`full-gates-today-*`, `full-gates-hybrid-*`; `gates-{today,hybrid}.json` keep the streams).

| Record | Prompt tokens | Today, this harness | Hybrid | Pin (served, chunked prefill) |
|---|---:|---:|---:|---:|
| chat | 177 | 8 | 1 | 56 |
| code | 46 | 32 | 32 | none |
| fact | 46 | 15 | 15 | 15 |
| json | 85 | none | none | none |
| list | 47 | 41 | 41 | 56 |
| math | 99 | 61 | 61 | 56 |
| multilingual | 43 | 9 | 9 | 9 |
| prose | 58 | 13 | 13 | 13 |
| refactor | 434 | 24 | 24 | 24 |
| sky | 37 | 19 | 19 | 19 |
| story | 44 | 6 | 2 | 6 |
| summary | 221 | 1 | 61 | 75 |

  - **json matches on every token on both paths** (the gate's hard requirement, 96 of 96).
  - The hybrid's index equals today's on 9 of 12 records, is earlier on 2 (chat, story) and later on 1 (summary).
  - Today's path in this harness equals the pin on 7 of 12. It is not the pinned configuration: no prefill, the eager one-row step, the
    test harness's defaults. So the pins are a guide here, not a pass or fail.
  - Not covered: the prefill itself, the generic traced step the server runs, MTP, sampling, the runner's probes (echo, completions, TTFT).
- **A1 (corpus agreement against the HF reference): not run.** It scores 36 teacher-forced items against a stored HF reference with the
  repo's scorer; the nearest numbers here are the top-1 and KL above on one 51-token prompt.

**Not done: the cut-at-attention change** (main's design input 1: program B(l) also runs layer l+1's attention GR read and writes that
layer's attention input, so today's read is needed only for layers 0 and 1).
- Written: two tail phases in `fl_compute.cpp`, a fourth exchange and the block and injection hand-over in `fl_hub_dm.cpp`, the read in
  `fl_hub_compute.cpp`, and the plan, weights, program arguments and read hook in `oneshot.py`.
- **Not compiled, not run.** Kept as `persistent/wip/tail-read.patch` against commit 1feb2299bd's sources, not applied to the tree.
- Expected: today's read is about 55 µs a layer and the tail read about 15 µs, over 46 layers: about 1.8 ms a token. An estimate.

**Box state at 05:20Z.** Nothing of mine on the device or in memory; `qwen38-server-256k` inactive; snapshots untouched. `chain-cache/` is
144 GB on disk (all 48 layers' experts copied from production's cache, which was only read).

## 13. M5 design: GDN inside the loaded program (2026-12-18, read from code only; nothing built or run)

Sources: `tt/gdn.py` and `reference.py` (the oracle's math), `ttnn/gdn.py` and `ttnn/fused/gdn_step/` (today's chips), the morning profile.

**What one GDN decode step computes** (16 query/key heads, 48 value heads, head width 128, convolution kernel 4; x is the attention
block input, 2560 wide):
1. **Projection.** `qkvzab = W x`: q and k (16 x 128 each), v (48 x 128), z (48 x 128), a and b (48 each).
2. **Convolution.** q, k and v pass a causal depthwise FIR over the last 4 tokens (the three before live in a ring), then SiLU.
3. **Per value head h** (its q and k come from head h // 3): q and k are L2-normalised and q is scaled by 128^-0.5;
   `beta = sigmoid(b)`, `decay = exp(-exp(A_log) softplus(a + dt_bias))`.
4. **Recurrence** on the head's 128 x 128 FP32 state S: `S <- decay S`; `r = k^T S`; `delta = beta (v - r)`; `S <- S + k (x) delta`;
   `o = q^T S`. Equivalently, with the old state: two matvecs `k^T S` and `q^T S`, then
   `delta = beta (v - decay k^T S)`, `o = decay q^T S + (q . k) delta`, and the update `S <- decay S + k (x) delta`.
5. **Output.** `o` is RMS-normalised over its 128 values, times the norm weight, times `sigmoid(z)`; the 48 x 128 result goes through
   `W_out` (2560 x 6144) to the attention output.

**Split over the four chips** (today's, kept): a chip owns 4 query/key heads and their 12 value heads. Per chip the projection is
4,120 rows x 2,560 (q 512, k 512, v 1,536, z 1,536, a 12, b 12) and the output projection 2,560 x 1,536.
- **What crosses chips: two things.** The attention input is gathered so every chip has all 2,560 values (as the MoE's block input is
  today), and the four chips' partial outputs are summed, each chip keeping its 640 (as the MoE's output is). Everything per head is local.

**Weights streamed per step, a chip** (dense, so all of it is read every step):

| | Weight tiles | BF8 (today's default, 1,088 B a tile) | BF16 |
|---|---:|---:|---:|
| qkvzab projection, 80 K-tiles x 129 N-tiles | 10,320 | 11.2 MB | 21.1 MB |
| Output projection, 48 x 80 | 3,840 | 4.2 MB | 7.9 MB |
| **GDN** | **14,160** | **15.4 MB** | **29.0 MB** |
| MoE with both GR pairs, for comparison | 4,900 + experts | 17.0 MB | |

- Main's 16.2 MB a chip from the cache sizes is this in BF8 plus the small tensors. Today's default for the dense attention weights is BF8
  with HiFi2 matmuls (`decode_matmul.DENSE_DTYPE_NAMES`), so the persistent GDN should take BF8 too: half the bytes of BF16.
- Not checked: QSA's 28.3 MB. Its design note comes after GDN is measured.

**State.**
- **Recurrent state: 786 KB a chip a layer in FP32** (12 heads x 16 tiles x 4 KB), as today. 36 GDN layers are 28.3 MB a chip. It does
  **not** fit resident in L1: one head a core is 65.5 KB a layer, 2.4 MB for 36 layers, against 1.5 MB of L1. So it lives in DRAM as today,
  one head's 16 tiles read at the start of the head's work and written back after the update. Its address is known a layer ahead, so the
  read can be issued early.
- **Convolution ring:** 4 slots of the chip's q, k and v pre-activations, 5 KB a slot in BF16, 20 KB a layer, 0.74 MB for 36 layers. Per
  head core it is 3 KB a layer (the head's q, k and v), 110 KB for 36 layers: resident in the head core's L1. The ring position is a
  counter per layer; today's traces are bound to the position mod 4 instead.

**Cores, next to the MoE roles** (a chip has 110; the MoE program uses 41):
- **The 40 streamers** take both projections. That is 354 more weight tiles a streamer a step; today's fixed strip is 110 to 170.
- **12 head cores**, one per value head, as `gdn_step` has today: convolution, norms, gates, the recurrence, RMS norm and gate. The
  streamers write the projection's output tiles straight to the head cores (the writer needs a destination per output; today it has one).
- **The hub** sequences the phases and owns the two exchanges. Its code is 54 KB of the 69 KB limit with both GR pairs, so the attention
  sequencing most likely needs **a second hub core** (BRISC and NCRISC for the phases and exchanges; its TRISCs are free for the sums).
  The alternative is to split the existing hub's kernels by layer type, which costs a launch; not wanted.
- The 12 heads' gated outputs must reach all 40 streamers. Twelve cores multicasting at once is what cost the five-row step 50 µs
  (8q), so the heads write to the hub and **one core multicasts** (8r).

**A GDN layer as phases of the loaded program:**

| # | Phase | Where | Exists |
|---|---|---|---|
| 1 | Attention GR read | hub, streamers, X12 | yes (the two-pair step) |
| 2 | Gather the block input, multicast it | hub, exchange | as X3's block part |
| 3 | qkvzab projection | streamers -> head cores | new: 129 output tiles, BF8 weights |
| 4 | Convolution, norms, gates, recurrence, RMS norm, gate | 12 head cores, state from and to DRAM | new |
| 5 | Gated outputs to the hub, one multicast | head cores, hub | new |
| 6 | Output projection | streamers -> hub | new: 80 output tiles |
| 7 | Sum the four chips' outputs | hub, exchange | as X4 |
| 8 | Attention GR write, MLP GR read, MoE, GR write | | yes |

Read-ahead runs across the whole layer and into the next, as the fixed weights do today: the strip is one sequence per streamer.

**Budget** (µs a layer; estimates, and two of my estimates in this spike were wrong):

| | DRAM alone at 450 GB/s | Estimate | Today |
|---|---:|---:|---:|
| GDN attention (phases 2 to 7), BF8 | 34 (15.4 MB) plus 3.5 for the state both ways | 95 to 120 | 149 |
| GR pairs and MoE | 37.7 | 63.5 (measured) | 294 |
| **A GDN layer** | **about 75** | **160 to 185** | **443** (296 with program B) |

- The projections are bound by DRAM and by the streamers' multiplies: at the rate the one-row step reaches today (17 MB in 63.5 µs,
  not all of it DRAM-bound) 15.4 MB more is about 55 µs.
- The recurrence is serial after the projection: today's fused program takes 72 µs of kernel time a layer with its reads and writes.
  With the state read early and the two matvecs and the update on 16 tiles, 25 to 35 µs.
- If GDN layers reach 170 µs and QSA stays as on the hybrid (490 µs): 36 x 170 + 12 x 490 + 0.8 ms = 12.8 ms a token at a 51-token
  context, against 17.3 ms (program B) and 26.7 ms (today).

**What has to be settled when building** (each can stop it):
1. BF8 weights in the streamers' matmul at HiFi2 (BFP4 and BF16 run there today).
2. The head core's code size: today's `gdn_step` compute kernel is 637 lines for one head.
3. L1 on a streamer: the fixed ring would hold up to 0.35 MB of BF16 and 0.39 MB of BF8 beside the 0.17 MB expert ring. It fits
   1.5 MB, but the two formats need two rings, or one ring shorter than a step with the kernels' alignment rule reworked.
4. The rounding points: today's fused step follows the oracle (FP32 convolution sum to BF16, SiLU to BF16, the L2 norm's BF16 chain,
   beta in BF16, the state in FP32). The check is today's GDN and the oracle on the 51-token sequence with the state carried over.
5. Snapshot and restore of the state (MTP verify, speculative steps) are not in this design; one row a step, committed every step.
6. QSA layers keep today's programs, so a QSA layer still means leaving the loaded program: every fourth layer is a QSA layer. Until QSA
   is ported, the loaded program must stop and restart around them (a launch, about 41 µs plus the kernels' reload), or GDN runs of three
   layers are launched as one program.

## 14. The launch cut at attention (2026-12-18 14:48-14:55Z, commit 58da2210d7)

`wip/tail-read.patch` applied (main's design input 1). A launch for layer l now runs the attention pair's write, the MLP pair's read, the
MoE, the MLP pair's write and then **layer l+1's attention GR read** on the residual it just wrote: the two-pair step, rotated.
- Streamers: two tail phases after the step's own (`TAIL` in `fl_compute.cpp`), their weights at the end of the layer's strip.
- Hub: a fourth exchange in the second X12 region; the block input goes to one fixed attention-input tensor (row 0 of 20 tiles), the
  injection stays in L1 as FP32 for the next launch's write (`TAIL_READ`).
- The next layer's `attention_gr.read` is replaced by a function that hands back that tensor. Today's read is still used where a tensor
  changes hands in between: layer 0 (after the embedding) and layer 1 (after the PLE), so launches 1 to 46 carry a tail.
- Two program variants (with and without the tail); both and the one-row builds compile on the mock.

**Checks, before any timing:**
- **Program alone** (`oneshot-selftail1-*`, captured inputs, layers 2 to 5 chained, rows 50 and 17, twice): 16 of 16 right. The next layer's
  attention block is 2.4e-3 to 2.7e-3 from float64 on the residual just written; the write that uses the kept injection 1.0e-3 to 2.4e-3;
  new residual 2.1e-3 to 3.2e-3; tensor = hubs' copy, checksums, chips agree; the second pass repeats the first.
- **Real attention** (`oneshot-m2tail-20261218T145051Z`, layers 2 to 5, 51 tokens, token by token): 204 of 204 launches consistent.
  - The 153 tail reads against today's read of the same residual: block rms median 3.5e-3, max 4.5e-3; injection within 1.8e-3.
  - Residual against the oracle, rms median, today / hybrid: 3.1e-2 / 2.7e-2, 4.7e-2 / 4.1e-2, 6.1e-2 / 5.5e-2, 7.2e-2 / 6.3e-2.
  - Top-10 set equal to today's on 44, 41, 37 and 38 of 51 tokens (44, 41, 44, 45 without the tail read: the attention input now differs
    from today's by the 3.5e-3 above).

**Time** (a trace launched 200 times, three times over, rows 50 and 17, same run):

| Layer | Today: attention GR read + route | One launch with the next layer's read | Faster by |
|---|---:|---:|---:|
| 2 | 294.0 µs | 92.4 µs | 3.18x |
| 3 | 298.2 µs | 92.5 µs | 3.22x |
| 4 | 298.6 µs | 92.5 µs | 3.23x |
| 5 (the chain's last: no tail, today's read) | 292.4 µs | 147.5 µs | 1.98x |

- The same work on both sides: one attention-pair read, its write, the MLP pair and the MoE. The persistent two-pair step is 63.5 µs, so a
  launch costs about 29 µs here.
- The hybrid's launch reads the residual and the injection the launch before left, so its output changes from launch to launch and is not
  compared with an untraced run; the checks above are the correctness evidence.

**The whole step with the cut** (14:52-15:02Z; today `full-today5-20261218T145234Z`, hybrid `full-hybridtail1-20261218T145321Z`; launches 1 to
46 carry a tail read, layers 0 and 1 keep today's read):

| | Today | Hybrid, cut at attention | Faster by | Hybrid before the cut (section 12) |
|---|---:|---:|---:|---:|
| Whole step, 48 layers, context 51 | 26.643 ms (26.642, 26.643, 26.651) | 15.295 ms (15.295, 15.295, 15.296) | 1.74x | 17.33 ms |
| One GDN layer alone (layers 4 and 44) | 442.8 and 442.5 µs | 241.3 and 241.3 µs | 1.83x | 295.8 µs |
| One QSA layer alone (layers 3 and 47) | 685.0 and 660.5 µs | 436.0 and 422.5 µs | 1.57x | 490 µs |

- The trace's first launch gives exactly the untraced step's logits on both paths.
- By layer type, hybrid: 36 GDN layers 8.7 ms, 12 QSA layers 5.2 ms, the rest 1.5 ms (today 15.9, 8.1 and 2.6 ms).
- **Logits** (`full_compare.py` on the two runs above): top-1 equals the oracle's on 40 of 51 tokens (today's path: 40) and today's on 47 of
  51; KL to the oracle mean 0.175 (today 0.192), KL from today's 0.039; final hidden state PCC median 0.9758 against the oracle (today
  0.9781) and 0.9917 against today's; the residual is closer to the oracle than today's on 47 of 48 layers.
- The A3 replay was not repeated with the cut.

**A3 replay with the cut** (2026-12-18 15:09-15:31Z; `full-gates-today2-20261218T150901Z`, `full-gates-hybridtail-20261218T151659Z`). First
token at which the path leaves the greedy record, the prompt teacher-forced:

| Prompt | Today, this harness | Cut path | Pin (today's prefill) |
|---|---:|---:|---:|
| chat | 8 | 1 | 56 |
| code | 32 | none | none |
| fact | 15 | 15 | 15 |
| json | none | none | none |
| list | 41 | 41 | 56 |
| math | 61 | 56 | 56 |
| multilingual | 9 | 9 | 9 |
| prose | 13 | 13 | 13 |
| refactor | 24 | 24 | 24 |
| sky | 19 | 19 | 19 |
| story | 6 | 6 | 6 |
| summary | 1 | 27 | 75 |

- The cut path equals the pin on 9 of 12 (today's harness path on 7 of 12) and equals today's on 8 of 12. Its misses against the pin:
  chat, list, summary. json matches on both paths.
- Today's rerun gave the same twelve numbers as its first run (section 12).

## 15. M5, first piece and build order (2026-12-18 15:03-15:05Z)

**8-bit fixed weights on the streamers** (item 1 of section 13's list; `oneshot.py --fixed bf8 --fidelity ...`, program B alone on
captured inputs, layers 2 and 3, rows 50 and 17; all launches right, top-10 set right on every one):

| Fixed weights, matmul fidelity | Run | New residual, rms from float64 | Block input | GRD / gate / router / W01 / W2 segments, µs |
|---|---|---|---|---|
| BF16, HiFi4 (as built) | `oneshot-self4-*` | 2.0e-3 to 2.5e-3 | 2.8e-3 to 3.3e-3 | 2.29 / 2.28 / 1.72 / 12.2 / 4.35 |
| BF8, HiFi4 | `oneshot-probe-bf8-HiFi4-*` | 2.2e-3 to 3.3e-3 | 4.2e-3 to 5.0e-3 | 2.38 / 2.33 / 1.75 / 12.2 / 4.35 |
| BF8, HiFi2 | `oneshot-probe-bf8-HiFi2-*` | 2.6e-3 to 4.7e-3 | 4.1e-3 to 5.5e-3 | 1.77 / 2.04 / 1.40 / 11.8 / 3.39 |
| BF16, HiFi2 | `oneshot-probe-bf16-HiFi2-*` | 2.5e-3 to 3.2e-3 | 3.0e-3 to 3.8e-3 | 1.73 / 2.02 / 1.42 / 11.9 / 3.37 |

- BF8 tiles (1,088 bytes) work in the ring and the matmul without kernel changes: the reader takes the tile size from the buffer.
- HiFi2 shortens the streamers' phases by about 2.5 µs a step in all. The defaults stay BF16 and HiFi4: the gate's evidence is on them.

**Where GDN's time can come from** (today's GDN attention is 149 µs a layer here: recurrence 72, projections 50, collectives 25):
- The projections are bound by DRAM on both paths: 15.4 MB of BF8 is 34 µs at DRAM's peak rate, and today's fused matmuls take 50 µs.
- So moving only the projections and the collectives into the launch gains little (about 10 µs a layer by my estimate). The gain is in the
  recurrence (72 µs of kernel time today, with nine buffer round trips a head), the collectives (25 µs for two small exchanges) and the
  launches themselves (29 µs each), which only a GDN layer inside the program removes. Estimate for all of it: about 3 ms a token of 15.3.

**Build order, each step checked on the 51-token sequence against today's GDN and the oracle before it is timed:**
1. **Projections and exchanges in the launch.** A second ring for the BF8 strip (10,320 + 3,840 tiles a chip), two phases on the streamers
   (qkvzab with 80 K-tiles a unit, output with 48), two exchanges (gather the block input; sum the outputs). Today's `gdn_step` runs between
   two launches, on the projection tensor the launch wrote and the gated tensor it leaves. Hooks: `Qwen38TTNNGDN._all_gather_hidden`,
   `_project` and `_out_project` (its `forward_decode` is five calls).
2. **The recurrence in the launch.** Twelve head cores. First with today's `gdn_step` compute kernel unchanged behind a new reader and
   writer (its inputs are 125 tiles a head an item; the state's 16 FP32 tiles from DRAM and back), so the rounding is today's. Then a leaner
   kernel if the time is there to take.
3. **Loaded across consecutive GDN layers** (0 to 2, or 4 to 6): the strip, the state addresses and the ring positions per layer; no launch
   between them.
4. QSA design note; no QSA build before GDN is measured.

Steps 1 and 2 are each several hundred lines of kernel and harness and several chip cycles. Not started.

**Build step 1, the input half** (2026-12-18 15:33-15:38Z, commit 30e51a770a and the hooks after it). The launch before a GDN layer
gathers the block input over the chips (the X3 slots again), sends all 2,560 values to the streamers, and their third tail phase is the
fused qkvzab projection: 130 output tiles a chip, 80 K-tiles each, dealt round the 40 streamers, written by the streamers' writers
straight into today's projection tensor (BF16 row 0 of each tile). Today's `_all_gather_hidden` and `_project` are not run.

| Check | Run | Result |
|---|---|---|
| Program alone, float64 reference, BF8 weights | `oneshot-selfproj-bf8-20261218T153315Z` | 16 of 16 PASS; projection rms 4.2e-3 to 4.5e-3 |
| The same with BF16 weights | `oneshot-selfproj-bf16-20261218T153432Z` | did not build: the weight ring ends 260 KB past the L1 buffers |
| Layers 2-5, real attention, 51 tokens | `oneshot-m2proj-20261218T153648Z` | all PASS, 204 of 204 launches consistent |

- 102 projections against today's projection of the same input: rms median 3.97e-3, max 4.42e-3.
- Residual against the oracle, today / this build: 3.14e-2 / 2.68e-2, 4.68e-2 / 4.16e-2, 6.08e-2 / 5.53e-2, 7.24e-2 / 6.30e-2. Top-10 equal
  to today's on 43, 42, 36, 37 of 51. Tail reads against today's read: block rms median 4.6e-3, max 1.09e-2 (BF8; 4.5e-3 max with BF16).
- **Time:** a launch followed by a QSA layer 92.4 µs (as before); a launch that carries the next GDN layer's projection 115.7 µs. The
  projection costs 23.3 µs inside the launch; today's all-gather and projection matmul are 44.4 µs of kernel time in the profile, before
  their two launch gaps. Today's read plus route in the same run: 294 to 298 µs.
- **Whole model:** the first run did not start (`full-hybridproj1-20261218T154021Z`), and neither did the first layers 2-5 run with the
  output half (`oneshot-m2out-20261218T164706Z`). **The cause is not the weight ring, as I first wrote:** the program that does not fit
  is today's own attention GR read (`gr_read_fused`, its buffers end at 912 KB on core 6,0), against L1 that this harness's kept
  tensors take from every core (L1 allocation is in lockstep). Today's read has about 6 KB spare beside the harness; the kept gathered
  input took 20 KB and the output projection's partial rows 16 KB. Both are given back: the partial rows lie in the gate|up area of the
  hub's region, which is free until later in the step, and the gathered input is not kept when the launch runs the output projection.
  The ring wraps all the same (`F_RING`: 300 BF8 or 150 BF16 tiles, the streamers take ten tiles at a time), which is what lets BF16
  weights back in.
- **The output half** (the output projection and its exchange at the start of the layer's own launch, on today's gated tensor). It
  gathers the 1,536 gated values of every chip (the X3 slots, before the router uses them) rather than summing partial outputs after, so
  the exchange is 3 KB a chip and the sum of four partial rows is in FP32 on the hub. Units are 50 tiles (48 and two of zeros), two a
  streamer first in its strip.
  - Program alone (`oneshot-selfout-bf8-20261218T160624Z`, layers 2-5, tail, projection and output projection together, random gated
    values): **16 of 16 launches consistent** (tensor = hub, checksums, chips agree); output projection within 8.1e-3 to 8.8e-3 of float64
    (BF8 weights); the wrapping ring works. One launch is over the self test's residual bound (1.20e-2 against 1e-2) and two have another
    top-10 set: the gated values are random, so the attention output they give is not a real one and the BF8 error of the projection goes
    straight into the residual. The check against today's output projection on real gated tensors is the layers 2-5 run.
  - The self test's step is 84.7 µs with it against 80.0 without (hub stamps).
  - **Layers 2-5 with real attention, both halves** (`oneshot-m2out-20261218T165520Z`, BF8 weights): all PASS, 204 of 204 launches
    consistent. Residual against the oracle, today's eager body / this build: 3.14e-2 / 2.67e-2, 4.68e-2 / 4.08e-2, 6.08e-2 / 5.55e-2,
    7.24e-2 / 6.31e-2. Top-10 equal to today's on 44, 42, 37, 38 of 51. 102 input projections against today's: rms median 3.97e-3.
  - **The direct check of the output projection took three tries.** The first read the partial rows after the launch (it printed 4.4):
    they lie in the gate|up area now, which the step overwrites. The second went through the residual after the attention pair's
    write (`oneshot-m2out2-20261218T171837Z`, rms median 0.19): the BF16 rounding of the residual is as large as the attention's
    contribution, so it resolves nothing. The third is direct: a checked build sums its four partial slabs in soft float on the hub's
    BRISC and keeps them for the host. **`oneshot-m2out3-20261218T172117Z`: 153 output projections against today's of the same gated
    tensor, rms median 5.96e-3, max 7.22e-3.** The residuals above were the same in all three runs.
  - **Time, a launch:** GDN layer followed by a QSA layer (output projection, tail read) 103.5 µs; QSA layer followed by a GDN layer
    (tail read, next projection) 113.6 µs; GDN followed by GDN (all three) **123.6 µs**. Today's attention GR read plus route alone:
    294 to 298 µs. So the output projection costs 11 µs in the launch and the input projection 21 to 23 µs; with both, a GDN layer is
    this launch plus today's `gdn_step` (72 µs of kernel time) and nothing else.

**GDN build step 1 is done; GDN is left here** (decided by main: QSA attention first). The whole step with both halves, eager body,
32,768 allocated, 51 tokens, BF8 fixed weights (`full-hybridout3-20261218T170920Z` against `full-today7-20261218T164751Z`, same window):

| | Eager body | Cut at attention (section 14) | With GDN's projections in the launch |
|---|---:|---:|---:|
| Whole step | 26.648 ms | 15.295 ms | **13.678 ms** (1.95x) |
| GDN layer alone | 442.5 µs | 241.3 µs | 198.2 and 200.5 µs |
| QSA layer alone | 684.5 and 660.8 µs | 436.0 and 422.5 µs | 458.0 and 424.0 µs (layer 3's launch carries layer 4's projection) |

- Top token equal to the oracle's on 39 of 51 (eager body 40), to the eager body's on 46 of 51. KL to the oracle mean 0.172 (eager body
  0.192), from the eager body 0.044. Final hidden state PCC median 0.9799 against the oracle (eager body 0.9781). Closer to the oracle
  than the eager body on 47 of 48 layers. The trace's first launch equals the untraced step.
- A GDN layer is now one launch (123.6 µs for a GDN layer followed by a GDN layer) plus today's `gdn_step`; today's all-gather,
  projection matmul, output matmul and reduce-scatter are not run for layers 2 to 46 (layers 0 and 1 keep today's gather and projection).
- A3 was not rerun on this build.
- **What it took in the whole model:** today's remaining programs have about 6 KB of L1 spare beside this harness, on every core.
  The kept projection tensor has to be allocated on its own (today's `_project` leaves it below its temporaries), the gathered input is
  not kept, and the output projection's partial rows share the gate|up area. `full.py` now runs one step with the hooks in place and the
  launch left out before it loads the weights, so a misfit shows in seconds (`full-hybridout2-*` was that check done wrongly: it ran
  today's MoE, which the hybrid process cannot hold).
- Not done for GDN: the recurrence on the head cores (step 2) and keeping the program loaded across GDN layers (step 3).

## 17. Context and allocation (2026-12-18)

**Production's QSA cost is set by the allocated context, not by the position; this harness runs a different body.**
- Production's position-generic body (`forward_decode_generic`: "same op sequence for every position") scores every ALLOCATED block
  (`indexer_score_dsa` over the whole compressed index), adds a mask for the blocks not yet complete, and ranks all of them
  (`topk_large_indices` on `[1,1,1,allocated_blocks]`, BF16), at every position from the first token.
- The morning profile ran with `allocated_context` 262,144 (its `prod-*.health.json`), so its 280 µs top-k ranks 65,536 scores and its
  indexer reads 16.8 MB of block keys, at any position. Section 16's "at 8K" column for today is a 256K-allocation cost.
- **This harness runs today's eager body** (`forward_decode` with prepared inputs), which scores only the complete blocks (`kv_len`) and
  ranks them with a valid length. Its QSA layer therefore grows with the position (685 µs at 51 tokens, 731 at 600) and is a different
  program sequence from the profile's. The route and GDN are the same programs on both bodies.
- **I first reported a step at 2,050 tokens. That was wrong:** the natural-order row for "all blocks fit the budget" is behind
  `QSA_INDEXER_REGIME_SPLIT`, which is False (ttnn/qsa.py line 224) and set nowhere but in tests.
- This harness builds with 32,768 allocated by default. `full.py --allocated-context 262144` builds with production's allocation (its own
  cache label `c262144-vllm` in `chain-cache/`).

**Reaching a long context.** The harness has only the serial route (one decode step a token, 0.2 s each untraced): the chunked prefill
belongs to the position-generic body, which the hooks are not on. 8,192 tokens is 27 minutes of chip time a path.
- **The eager body fails past 512 complete blocks** (`full-ctx2k-today-20261218T155213Z`, at about 2,055 tokens: `TT_FATAL
  input_tensor_b.is_allocated` in `_materialize_selection`). Its per-token mask rows are in a cache of eight (`SHARED_ROW_CACHE`) shared by
  the twelve QSA layers and never refreshed on use; once the keep row's key stops changing it is evicted between being handed back and
  being used. Production does not run this body. `full.py` sets the cache size very large in its own process; no production file changed.
- **So a whole-step time at 8K in this harness is the eager body's,** not production's. Section 21 lists what a comparison with
  production's body needs.

**Eager body, 32,768 allocated** (the step as a trace; a layer alone as its own trace):

| Context | Run | Whole step | GDN layer alone | QSA layer alone |
|---|---|---:|---:|---:|
| 51 tokens | `full-today6-20261218T153931Z` | 26.647 ms | 442.5 µs | 684.4 and 660.9 µs |
| 600 tokens | `full-ctxprobe-20261218T153054Z` | 26.794 ms | 441.6 µs | 731.5 µs |
| 2,304 tokens | `full-ctx2k-today-c32768-20261218T160746Z` | 27.060 ms | 441.3 µs | 899.2 and 898.8 µs |

**Today's two ops alone at 8,192 allocated block scores** (the same run; each as a trace of 200 launches back to back on the first QSA
layer's own tensors, so the time is one launch with its dispatch, not the profiler's kernel time):

| Op | As the eager body calls it at 2,304 tokens | As production's body calls it (everything allocated) |
|---|---:|---:|
| `indexer_score_dsa` | 17.1 µs (608 of 8,192 block-key rows) | 21.2 µs (8,192 rows) |
| `topk_large_indices` | 12.2 µs (valid length 576) | 34.2 µs (8,192 scores, masked) |

- **At 65,536 (262,144 allocated; `full-ctx8k-today-20261218T161540Z`):** `indexer_score_dsa` 37.3 µs as the eager body calls it (2,080 of
  65,536 rows) and **59.4 µs over the whole cache**; `topk_large_indices` 17.1 µs with a valid length of 2,048 and **286.2 µs over all
  65,536 scores**. The morning profile's kernel times for production's forms are 71 and 280 µs.
- **So the 262,144 allocation costs production about 290 µs in every QSA layer** against a 32,768 allocation (286 against 34 µs for the
  top-k, 59 against 21 µs for the indexer): 3.5 ms a token, at any context.

**The eager body at 8,192 tokens, 262,144 allocated** (`full-ctx8k-today-20261218T161540Z`): whole step 29.193 ms; GDN layer alone 451.7 µs;
QSA layers alone 1,083.0 and 1,091.5 µs. Not production's body.

**The capture for a standalone QSA test** (`full.py --qsa-capture 3,47`): for layers 3 and 47 at the last three context positions,
the layer input, index query, raw index key, query, gate, key, value, the scores given to today's top-k, its block ids, the sparse index
row, the attention output before the gate (`sparse_sdpa`), after it, and after the output projection; the RoPE rows; and each layer's
cache rows and block keys. In the run's `qsa-capture.npz`.
- **`qsa_ref.py` reproduces every piece in float64 from the device's inputs to that piece** (2,304 tokens, both layers, three positions):
  scores within 4.5e-3 to 6.5e-3, today's attention product within 1.6e-2 to 2.2e-2, the gate 2.4e-3 to 2.6e-3, the output projection
  1.3e-2 to 1.9e-2, the projections 5.4e-3 to 1.1e-2.
- A cache row is **V then K** (256 values each), and the row a step appends is exactly its own value and key.
- The attention scores `q . k / 16` span -6.8 to 25.2, so `exp` needs no maximum subtracted on these inputs.
- Tie rule on the device's own scores at 2,304 tokens (576 blocks, 512 taken): the lowest-index rule differs from today's top-k in 0 to 2
  blocks, all of them ties at the 512th score, and the layer's attention output moves by 1.6e-4 to 1.5e-3 rms.

## 18. QSA measurement A: the K/V gather (2026-12-18 15:48-15:50Z, `gather-a1-20261218T154850Z`)

`gather.py`, `kernels/gather_probe.cpp`: scattered reads from a 268 MB buffer a chip (33.5 MB a DRAM bank, one QSA layer's K/V cache at
256K), one reader a core, each core from its own bank (the single core from the banks in turn). Time from the first core's first read to
the last core's last landing, on the chip's wall clock; medians over 6 launches and 4 chips. Every core's last read was compared with the
bytes it asked for: right in all 18 cases.

| Pattern | Cores | 1 in flight | 4 in flight | 7 in flight |
|---|---:|---:|---:|---:|
| 512 reads of 4,096 B (a block's four rows as one read) | 1 | 237.8 µs | 66.5 | 62.4 |
| | 8 | 25.5 | 7.7 | 7.6 |
| | 40 | 6.1 | 5.3 | 5.3 |
| 2,048 reads of 1,024 B (one row a read) | 1 | 866.4 | 260.2 | 257.7 |
| | 8 | 89.3 | 28.2 | 28.2 |
| | 40 | 18.7 | 6.5 | 6.3 |

- **The gather is 5 to 8 µs** with eight or more cores and four reads in flight, at DRAM's rate (270 to 400 GB/s for 2.1 MB): what
  section 16 took as the floor. Scattering costs nothing measurable against a sequential read of the same bytes.
- Row-at-a-time needs the 40 cores to get there (6.3 µs); with 8 cores it is 28 µs. So either the cache keeps a block's four rows together
  (one 4 KB read) or the gather runs on all the streamers.
- A read costs about 0.46 µs of latency on one core alone; in flight they overlap (122 ns a read at 7 deep).
- This removes the gather from the uncertain parts of section 16's estimate: of its "25 to 40 µs" for gather and attention, the gather is
  6 to 8 and the rest is the attention product, which is not measured.

## 19. QSA measurement B: the selection alone (2026-12-18, `select.py`, `kernels/sel_*.cpp`)

**What was built:** an exact radix select of the K best of N block scores held on P scan cores, one chip, coordinated by one hub core.
- A score's BF16 bits map to a 16-bit integer in the same order. Four rounds of a 16-bin histogram fix the 16 bits of the K-th largest key
  from the top nibble down: the hub multicasts the nibbles fixed so far, each scan core counts its scores that carry them into 16 bins and
  writes its 32 bytes of counts to the hub, the hub sums them and picks the bin holding the K-th.
- A last pass emits every block above that key and, of the blocks equal to it, the first in core order (a quota a core, from the hub).
  Cores hold ascending slices, so **ties at the threshold go to the lowest block numbers.**
- One RISC a core scans; the cross-chip step (summing four chips' 32 bytes of counts a round) is not in it.

**As built, synthetic scores** (`select-syn-20261218T155036Z`; hub wall clock, medians over 8 launches and 4 chips; every set equal to the
host's rule, and to `torch.topk` except among ties at the threshold key):

| Scores, K = 512 | Scan cores | Total | Rounds | Emit |
|---:|---:|---:|---|---:|
| 512 | 40 | 26.6 µs | 6.2, 6.1, 6.1, 6.1 | 2.1 |
| 2,048 | 40 | 29.7 | 6.8, 6.8, 6.8, 6.5 | 2.8 |
| 2,048 | 8 | 31.3 | 6.6, 6.7, 6.6, 5.4 | 5.9 |
| 2,048 | 1 | 175.9 | 36.5, 37.5, 36.9, 27.3 | 37.9 |
| 16,384 | 40 | 56.2 | 13.0, 11.7, 11.7, 10.9 | 8.9 |
| 16,384 | 8 | 163.1 | 37.3, 31.0, 31.0, 27.3 | 36.5 |
| 65,536 | 40 | 147.0 | 33.9, 28.9, 28.8, 25.5 | 29.9 |
| 65,536, all equal | 40 | 166.3 | 34.0, 33.9, 33.9, 33.9 | 30.5 |

- A round costs 6.1 µs before any scanning (multicast, 40 small writes, the hub's 640 additions) and about 17 ns a score a core.
- One wrong flag in this run is the harness's, not the kernel's: with 100 scores and K = 512 the hub reports 412 places unfilled, which
  the check counted as an error. Fixed in the check; the case is rerun with the real scores.
**Real scores** (`select-real8k-20261218T164401Z`; the block scores today's eager body gave its top-k at 8,192 tokens, 2,048 complete
blocks, each of the 12 QSA layers; 21 cases, every set equal to the host's rule):

| Scores, K = 512 | Scan cores | Total | Rounds | Emit |
|---|---:|---:|---|---:|
| 2,048 (a layer's own; 12 layers) | 40 | 29.7 to 29.9 µs | 6.8, 6.9, 6.8, 6.6 | 2.7 |
| 2,048 (layer 3) | 8 | 31.5 | 6.6, 6.7, 6.6, 5.9 | 5.7 |
| 2,048 (layer 3) | 1 | 175.6 | 36.4, 36.5, 36.3, 29.6 | 36.8 |
| 8,192 (the 12 layers' scores end to end) | 40 | 42.7 | 9.5, 9.5, 9.4, 9.0 | 5.4 |
| 16,384, a chip's quarter at 262,144 tokens | 40 | 59.5 | 12.9, 13.0, 12.7, 12.0 | 8.9 |
| 65,536 real (the same, repeated) | 40 | 156.1 | 33.9, 33.9, 31.6, 26.7 | 29.9 |
| **65,536 as production ranks layer 3: 2,048 real, the rest masked** | 40 | **159.1** | 33.9, 33.6, 33.5, 27.9 | 30.2 |
| 100 (fewer than K: all taken) | 40 | 26.0 | 6.1, 6.0, 6.0, 6.0 | 1.9 |

- **Against today's op on the same 65,536 scores: 159 µs on one chip's 40 cores against 286 µs** (a launch; 280 µs kernel time in the
  profile). In the design a chip ranks a quarter (59.5 µs) and the counts cross the chips each round.
- **Ties are common in BF16 scores:** 8 to 37 blocks share the 512th score in each layer. The set differs from today's top-k in 0 to 4
  blocks a layer and from `torch.topk` in 0 to 8, every one of them a tie at the 512th score. Today's own set differs from `torch.topk`
  in 0 to 7 (`qsa_ref.py --ties`, `full-ctx8k-today-*/qsa-ref.log`).
- **What the tie rule does to the output** (float64 on the captured query, gate and cache rows; today's blocks against the lowest-index
  rule): the layer's attention output moves by 0 to 2.4e-3 rms in five of the six captured cases and by 8.7e-3 in one (layer 47, position
  8189). Today's attention product itself is 1.7e-2 to 2.9e-2 from float64 on the same inputs.
- Not built: the cross-chip step (the four chips' counts summed each round), and the scan on the cores that computed the scores.

## 22. QSA stage 1, pieces on the chips (2026-12-18 16:46Z on; inputs: `full-ctx8k-today-20261218T161540Z/qsa-capture.npz`)

Each piece runs standalone on the captured tensors of layers 3 and 47 at positions 8189, 8190 and 8191, all four chips. Times are device
wall clock, medians over 4 launches and 4 chips.

**a. Gather, attention product, sums and gate** (`qattn.py`, `kernels/qa_*.cpp`; `qattn-a2-20261218T165202Z`, with the hub
`qattn-hub1-20261218T165237Z`). Given today's query, gate and selected blocks:
- The selected blocks go to the five streamers of their DRAM bank (block b is in bank b mod 8): 12 to 15 blocks a core, two groups of 32 rows.
- A core reads its blocks (one 4 KB run each), **tilizes each group in hardware** (16 tiles: V 0..7, K 8..15; a cache row is V then K),
  and for each head runs **8 matmuls of the query row with the K tiles transposed** (a one-row left operand; the query is divided by 16
  beforehand). A partial last group adds a mask tile's column 0 (-100 on rows that are not selected tokens). Then `exp` on the SFPU, 8
  matmuls of the e row with the V tiles summed over the core's groups, and one with a tile of ones for `sum e`.
- The hub adds the 40 cores' partial sums on the FPU (two fp32 slabs a core), divides by `sum e` (two Newton steps on the SFPU's
  reciprocal estimate) and multiplies by `sigmoid(gate)`.

| | This build | Today (same inputs) |
|---|---:|---:|
| `sum p V` against float64 | 1.9e-4 to 3.4e-4 | 1.7e-2 to 2.9e-2 |
| Gated attention against float64 | 1.66e-3 to 1.70e-3 | 1.85e-2 to 2.8e-2 |
| Time | **23.8 µs** (every core's rows at the hub at 20.2; the hub's sums, division and gate 3.7) | 252 + 17 µs of kernel time (sparse SDPA, post attention) |

- No maximum is subtracted before the `exp`: the scores `q . k / 16` are between -7.8 and 22.3 on these inputs.
- The cores' own scores and e rows were checked separately first (`qattn-dbg{1,2,3}*`): scores within 3.4e-4, e within 2.0e-3.
- **Two harness faults found on the way:** a cached program keeps the runtime-argument count of its first launch, so a second case with
  a longer block list was wrong (now a fixed count); and the first run gave infinities because the left operand's format was not set
  before the second matmul (`reconfig_data_format(T_CB, E_CB)` now).

**c. Index scoring** (`qscore.py`, `kernels/qs_*.cpp`; `qscore-c2-20261218T165416Z`). A chip scores a quarter of the block-key tile rows
(tile row r on chip r mod 4) with all four heads' queries: a tile row is four key tiles read from DRAM, 16 transposed matmuls, relu and
the sum over the heads on the SFPU, one row of 32 scores out, rounded to BF16 by the writer.

| Blocks | Tile rows a chip (a core) | Scores against float64 | Time |
|---:|---|---:|---:|
| 2,048 (the capture) | 16 (1) | 1.6e-3 to 1.7e-3 | **2.3 µs** |
| 65,536 (the captured keys repeated) | 512 (13) | the same | **11.7 µs** |

- Today's scores are 4.7e-3 to 6.3e-3 from float64 and equal these bit for bit on 615 to 889 of 2,048 blocks, so the 512 best differ
  from today's selection in 3 to 8 blocks: more than the tie rule alone moves (section 19), because the scores themselves differ in
  their last bits.
- Today's op takes 59 µs (a launch) over 65,536 block-key rows.

**b. Selection:** section 19 (29.8 µs for 2,048 scores on one chip; 59.5 µs for a chip's quarter of 65,536). Not yet run on the scores
where the scoring left them, nor across chips.

**a, b and c as ONE program on the four chips** (`qcore.py`, `kernels/qc_*.cpp` with `qa_hub_compute.cpp`; first run
`qcore-k1-20261218T170702Z`, layer 3, position 8191). Given today's index query, query and gate:
1. every chip scores a quarter of the block-key tile rows; a scoring core's BRISC rounds the scores to BF16 in its own array;
2. four rounds fix the 16 bits of the 512th key: each core counts its scores into 16 bins and writes them to its hub; the hub sums them;
   **the four hubs exchange their sums over the fabric** (64 bytes a chip) and all pick the same bin;
3. the emit: a core keeps the blocks above the key and its quota of the blocks equal to it (the chips in rank order, then the cores, then
   the scan) and writes their numbers to the hub; the hubs exchange their lists (1,088 bytes a chip);
4. every block goes to a streamer of its DRAM bank (the bank's five streamers in turn); the cores gather, tilize, and run the attention
   product; the hub sums, divides and gates.

- **PASS on the first run:** the four chips keep the same 512 blocks; the set equals the rule applied to the device's own scores (511
  above the key, 24 equal, 1 taken); scores 1.69e-3 from float64; gated attention 1.73e-3 from float64 with these blocks. Against today:
  6 blocks not in today's top-k (the scores differ in their last bits, section c), gated attention 2.27e-2, which is today's own distance
  from float64 (2.26e-2).
- **92.4 µs as first built** (min 87.1, max 103.6): scores in at 1.7; rounds 13.0, 8.7, 8.7, 8.5; the cores' lists in 2.5; lists
  exchanged 4.5; the hub's table of blocks a core 19.6; partial sums in 21.3; sums, division, gate 3.7.
- The table was the hub's BRISC placing 512 blocks one by one (19.6 µs). It is gone: the hub multicasts the four lists and every core
  picks its own blocks from them (1.4 µs for the hub, about 5 µs more on the cores).
- **All six captured cases pass** (`qcore-k2-20261218T171750Z`): scores 1.6e-3 to 1.7e-3 and gated attention 1.6e-3 to 1.7e-3 from
  float64 (today's gated attention: 1.9e-2 to 2.8e-2); 3 to 9 blocks not in today's top-k.

| Blocks | Run | Total | Scores in | Rounds | Lists in, exchanged, out | Partial sums in | Hub sums, division, gate |
|---:|---|---:|---:|---|---|---:|---:|
| 2,048 (live; layer 3, position 8191) | `qcore-k2-*` | **78.3 µs** (six cases: 76.8 to 82.4) | 1.7 | 12.4, 8.7, 8.6, 8.5 | 2.4, 4.5, 1.4 | 26.7 | 3.6 |
| 16,384 (captured blocks repeated) | `qcore-k2big-20261218T171818Z` | **87.0 µs** | 4.3 | 12.8, 10.1, 10.0, 9.4 | 3.8, 4.6, 1.4 | 27.1 | 3.7 |
| 65,536 (262,144 tokens) | `qcore-k2big-*` | **118.0 µs** | 11.1 | 18.0, 15.3, 15.2, 13.0 | 8.7, 4.6, 1.4 | 26.9 | 3.6 |

- Today on production's body, the same work (index scoring, selection, sparse SDPA, post attention): 663 µs of kernel time.
- A round is about 4 µs on the chip and 4.5 µs for the exchange. Not tuned: only the cores that hold scores need to answer (16 of 40
  at 8K); the first round is 2 to 7 µs longer than the others and varies; a core that is given more than 32 blocks drops the rest.

**With the output projection** (piece d; `qcore-o1-20261218T172836Z`, then `qcore-o2-20261218T173930Z` with the block keys read
before the weight strip): the hubs exchange the gated values (3,072 bytes a chip), every core gets all four chips' values, two
units a streamer (an output tile and a source chip each, 50 BF8 weight tiles) give partial rows, the hub sums the four source chips'
slabs. Attention output 1.2e-2 from float64 (today's: 3.3e-2 to 3.5e-2). **89.7 µs** at 2,048 blocks, **130.1 µs** at 65,536; the
output projection is 11.2 µs of it (exchange and multicast 5.0, units and rows 5.3, sum 0.9).

**The joined launch: one QSA layer's whole attention, layer input to attention output, as one program** (`qlayer.py`; the `qc_*`
kernels built with `FRONT`). In order, with the time of each phase at the live block count (layer 3, position 8191,
`qlayer-j2-20261218T173811Z`; device wall clock, medians over 4 launches and 4 chips):

| Phase | µs | What runs |
|---|---:|---|
| Layer input exchanged, projections, rows at the hub | 21.1 | 640 values a chip over the fabric; 120 output tiles a chip (index query, raw index key, key, value, six queries, six gates), three units of 80 BF8 weight tiles a streamer |
| Norms, rotations, exchanges, appends | 12.8 | on the hub: sum of squares of eight vectors (FPU square, scalar reduce), rsqrt, `(x A + x_swapped B) r` on the SFPU; index queries exchanged; this token's cache row written to DRAM (16.3 on a token that completes a block: the block key too) |
| Index scoring | 3.6 | a quarter of the block-key tile rows a chip |
| Selection, four rounds | 9.2, 9.2, 9.0, 9.0 | the cores' counts, the hubs' sums exchanged |
| Lists in, exchanged, out | 2.4, 4.7, 1.4 | the kept blocks of each chip to all chips and cores |
| Gather, attention product, partial sums in | 26.6 | each core picks its blocks, reads them, tilizes, scores, exp, products |
| Hub sums, division, gate | 3.8 | |
| Gated values exchanged, output projection, sum | 4.9, 5.3, 0.9 | |
| **Total** | **124.0** | six cases: 122.9 to 125.9 (min 119.0, max 142.8) |

| Blocks | Run | Total | Checks |
|---:|---|---:|---|
| 2,047 and 2,048 (the capture; layers 3 and 47, positions 8189, 8190, 8191) | `qlayer-j2-*` | **122.9 to 125.9 µs** | 6 of 6 PASS |
| 2,048 with the block-key append (layers 3 and 47, position 8191) | `qlayer-j2key-20261218T173841Z` | 127.1 and 128.2 | PASS; block key 3.4e-3 and 2.8e-3 from float64 |
| 16,384 (positions 8191 and 8189) | `qlayer-j2big-20261218T173853Z` | **134.9 and 134.3** | PASS |
| 65,536 (position 8191) | `qlayer-j2big-*` | **164.0** | PASS |
| 65,535 with two tail rows (position 8189) | `qlayer-j2tail-20261218T174012Z` | **161.9** | PASS |

- **Each piece against float64 on the device's own inputs to it** (six cases): projections 6.2e-3 to 7.1e-3 (BF8 weights), index
  query 2.6e-3 to 2.9e-3, query 2.7e-3 to 2.9e-3, appended cache row 2.3e-3 to 2.8e-3, scores 1.6e-3 to 1.7e-3, gated attention
  1.6e-3 to 1.7e-3, output projection 1.2e-2 to 1.7e-2. The four chips keep the same 512 blocks, and they are the device's rule
  applied to its own scores, in every case.
- **End to end:** the attention output is 1.3e-2 to 1.9e-2 from float64 all the way from the layer input; 2.6e-2 to 3.9e-2 from
  today's output for the same input; today's output is 3.0e-2 to 4.0e-2 from float64. 3 to 9 of the 512 blocks are not in today's
  top-k and 2 to 7 not in float64's (scores differ in their last bits; ties).
- **Against today:** 815 µs on production's body (the profile, 262,144 allocated, any position); about 790 µs on the eager body at
  8,192 tokens (its QSA layer alone is 1,083 and 1,092 µs, of which the attention GR read and route are 294 to 298).
- **Larger contexts are the captured blocks repeated in front of the captured context** (keys and cache rows, each copy rotated by 37
  blocks). The pieces are checked the same way and pass. The end-to-end figure against float64 is not meaningful there: every block
  has 32 exact copies, so one distinct block more or less at the threshold moves 32 selected blocks.
- **One case failed as first run, by the test's fault:** 65,536 complete blocks plus a tail block. Block numbers are 16 bits, and a
  full 262,144-token context has no tail block; at 65,535 blocks with the tail it passes.
- **Given, not computed in the launch:** the RoPE rows of the position, as the hub's slabs A and B for each rotated vector (today they
  are table lookups on the device). **Not exercised:** more than one token in a row (the raw-key ring across tokens, the cache growing),
  the first raw key of a completing block (the capture does not hold it; a stand-in is used and float64 takes the same), a core
  that is given more than 32 blocks (the rest are dropped; the gated check would show it).
- **Where the 124 µs can still come down** (not tried): the first phase is DRAM-bound projections (9,600 BF8 tiles a chip) plus one
  exchange; the rounds are 4 µs on the chip and 4.5 µs of exchange each; the gather and product phase includes about 5 µs of each
  core scanning the four lists.

**Sum of the measured pieces and estimates for the rest** (not a measurement of one program):

| Part | 2,048 blocks | 65,536 blocks | Status |
|---|---:|---:|---|
| Projections (9,600 weight tiles a chip) | about 25 | about 25 | estimate from the GDN projection phase (23 µs for 10,400) |
| Norms, rotations, appends on the hub | about 10 | about 10 | estimate |
| Index scoring | 2.3 | 11.7 | measured |
| Selection | 27 | 60 | measured on one chip; plus four small exchanges, about 15 |
| Gather, product, sums, gate | 23.8 | 23.8 | measured |
| Output projection and its exchange | about 12 | about 12 | estimate from the GDN output phase (5 µs in the step) and one exchange |
| Other exchanges (block input, index queries) | about 10 | about 10 | estimate |
| **Total** | **about 125** | **about 170** | today on production's body: 815 |

## 23. QSA stage 2: the attention launch inside the decode step (2026-12-18 17:48Z on)

Ordered by main after stage 1: a second hub core, the RoPE rows on the device, the whole-step harness with every QSA layer's attention
replaced by the launch at 262,144 allocated, then the checks (51 consecutive tokens; 8K context) before any timing.

### What was built (`persistent/qstep.py`; `kernels/qc_*.cpp` with the defines `FRONT` and `STEP`)

- **The second hub core takes no L1.** L1 is allocated in lockstep on every core, so the 565 KB range of the route hub's region tensor
  (`OneShot.hub_t`, on core (5,9)) is free on every other core. The QSA launch's hub is the idle core next to it, (5,8); its region
  (552,960 bytes) and the streamers' 32 KB region lie in that same address range on their own cores. No tensor is allocated for them, and
  the fit check of today's remaining programs passes unchanged. The route launch never writes that range on other cores (its multicasts
  go to its activation tensor's range).
- **Multicasts leave both hub cores out.** The streamers' region now shares its address with both hubs' regions, so this launch's
  multicast rectangles are split around the two hub cores: 4 rectangles instead of 2 (about 0.3 us a multicast).
- **RoPE rows: table lookup, as today.** The hub reads the position's cos and sin rows (128 bytes each) from a table built with
  production's own `Qwen38TTNNRoPETable.build` (BF16 `[1,1,allocated,64]`, row p in bank p mod 8), and the rows of the block's first
  position for a token that completes a block. They are widened to fp32 on the hub's data-movement core. The rows read on the device equal
  `mrope.rope_row` exactly (checked on every launch). Computing them was rejected: fp32 loses the angle at large positions, and the
  table already exists in production.
- **Norm weights per layer: one fp32 tile in DRAM**, read each launch while the projection runs (A: `(1 + w)` scaled, for the index query,
  the key, the query and the block key; B: the same swapped with the rotation's signs). The hub's rotation is
  `(x A cos + x_swapped B sin) r` on the first 64 values and `x A r` on the rest. Stage 1 poked position-dependent slabs from the host.
- **Per-layer state in the hub's region: the open block's raw index keys**, one tile a QSA layer (12 x 4 KB). The streamers write the
  raw key's rows straight into the layer's tile; the block's mean is taken from it on the token that completes the block.
- **Today's tensors, read and written in place.** Input: the `[1,1,1,640]` block tensor the launch before wrote (40 reads of 32 bytes).
  The K|V row goes into today's ROW_MAJOR `packed_kv_cache` (row p: bank p mod 8, offset (p div 8) x 1,024). The block key goes into
  today's TILE `compressed_index_cache` on every chip (the tensor is replicated; the four chips' keys agree bitwise). A selected block is
  four reads of 1,024 bytes from four banks; a key tile row is four reads of 2,048. The output is written as a `[1,1,1,640]` tensor a
  chip, which the route launch reads as it reads today's attention output.
- **Kept blocks go to the cores in turn** (the k-th kept block to core k mod 40), since a block's rows are in four banks anyway. No core
  gets more than 13 blocks and the tail, so stage 1's limit of 32 blocks a core can no longer be reached.
- **A block that is not complete is never kept.** With fewer than 512 complete blocks stage 1's emit would have kept padding entries of
  the last key tile row; found by reading the code before the short-context run.
- **Today's state object** keeps its tensors; the hook advances its counters as today's code would. The raw-tail tensor is not kept
  (the raw keys are in the hub's region), so the module's own state check is skipped while the launch is on. The launch takes over only
  at a block boundary.

### Attention and the route are two launches, for now

They are not joined yet. Nothing found forbids it, but it is a build of its own: a streamer runs one kernel a RISC, so a shared launch
needs the route launch's three streamer kernels and this launch's three merged into one program (two sets of buffers on each streamer,
both rings in L1 at once, the compute kernel re-initialised between the two halves), and the two hubs synchronised. Sizes to check
before trying: the streamers' code (17 KB for the route today, this launch's to be measured, limit 69 KB) and the two rings (326 KB and
261 KB beside the other buffers, under 912 KB). Timed as two.

### Standalone, on the captured 8K context (`qstep-s1-20261218T181517Z`)

Layers 3 and 47, positions 8189, 8190, 8191 as consecutive tokens (the last completes block 2047; the block's first raw key is a
stand-in, the capture does not hold it). 6 of 6 pass. Pieces against float64 on the device's own inputs: projections 6.2e-3 to 7.1e-3,
index query 2.6e-3 to 2.9e-3, query 2.7e-3 to 2.9e-3, cache row 2.3e-3 to 2.8e-3, block key 2.7e-3 (the four chips' copies equal), scores
1.6e-3 to 1.7e-3, gated 1.6e-3 to 1.7e-3, output projection 1.2e-2 to 1.7e-2 (exact weights; see below); the output tensor against the
hub's fp32 1.6e-3 to 1.8e-3 (bf16 rounding). Against today's output 2.6e-2 to 3.85e-2; 3 to 9 kept blocks not in today's.

**133.0 to 137.3 us** (stage 1: 122.9 to 128.2). Phases at position 8189, stage 2 / stage 1: input exchanged and projection rows in 26.5 /
21.1 (the input is 40 DRAM reads now); norms, rotations, exchanges, appends 10.4 / 12.8 (fewer tile loads); scores in 3.4 / 3.6; rounds
10.0, 9.4, 9.3, 9.2 / 9.2, 9.2, 9.0, 9.0; lists 2.7, 4.6, 2.3 / 2.4, 4.7, 1.4; partial sums in 26.7 / 26.6; gated out 3.8 / 3.8; gated
exchanged 6.9 / 4.9; projection rows in 5.4 / 5.3; output out 2.0 / 0.9 (the DRAM write). As built, not tuned.

### In the decode step, 51 consecutive tokens, 262,144 allocated (`full-qsa51c-20261218T184115Z`)

`full.py --path hybrid --tail --proj --outproj --fixed bf8 --qsa --qsa-check --observe --allocated-context 262144`: every QSA layer's
attention is the launch from position 0; the route, the tail reads and the GDN projection halves are the launches of sections 14 and 15.
Two failed starts before it: `full-qsa51-20261218T182153Z` (the launch's output tensor took the cache's pair-grouped topology from
`generic_op`, and the residual took it from there: the model's own check stopped the step at layer 3; the output's topology is now
restored after every launch) and `full-qsa51b-20261218T183104Z` (ran to the end, 335 of 612 launches over my 3e-2 bound on the output
projection against EXACT weights; not timed).

- **Every launch checked, before the timing: 612 of 612 consistent.** Each piece against float64 on the device's own inputs to it, worst
  of 612: index query 3.3e-3, query 3.0e-3, cache row 3.2e-3, block key 3.6e-3 (153 completions; the chips' copies equal every time),
  scores 2.9e-3, gated 1.9e-3, output projection 3.9e-3 and projections 4.1e-4 with the weights as the device holds them, the
  output tensor against the hub's fp32 1.9e-3. The four chips agree on every selection, the set is the kernels' rule on the device's
  scores every time, no launch keeps a block outside float64's selection (at most 12 blocks exist), the table rows equal the host's.
- **The BF8 `out` weight costs more than I had seen.** Against float64 with EXACT weights the output projection is off by 2.8e-2 at the
  median and 1.14e-1 at worst (layer 43, position 40); the six projections by 2.7e-3 at the median, 8.6e-3 at worst. The same launches
  are within 3.9e-3 when the reference uses the weights as held (BF8: sixteen consecutive outputs of one input share an exponent).
  The tiles hold the same values in the same groups of sixteen as today's `out` weight tensor, so today's is expected to carry the
  same error; not measured on today's.
- **Against the oracle and the eager body, as for M3** (`compare_runs.py`, eager body `full-today262-20261218T185052Z`, whose logits
  equal the 32,768 run's bit for bit): residual against the oracle smaller than the eager body's on 48 of 48 layers (last layer 0.332
  against 0.376); top-1 the oracle's on 39 of 51 (eager 40), the eager body's on 49 of 51; KL oracle to this build 0.137 (eager 0.192;
  the build before, `full-hybridout3`, 0.172); KL eager to this build 0.051; hidden PCC median 0.9803 (eager 0.9781).
- The trace's first launch equals the untraced step bit for bit.

| 51 tokens, 262,144 allocated, same window | eager body | this build |
|---|---|---|
| whole step | 28.534 ms | **10.628 ms** |
| QSA layer alone (layer 3 / 47) | 841.9 / 818.5 us | 242.7 / 206.9 us |
| GDN layer alone (layer 4 / 44) | 442.0 / 442.2 us | 199.9 / 200.2 us |

The build before (today's QSA attention, 32,768 allocated): 13.678 ms, QSA layer 458.0 / 424.0 us. The eager body at 32,768: 26.648 ms,
QSA layer 684.5 / 660.8: the allocation alone costs the eager body 157 us a QSA layer at 51 tokens. A QSA layer here is two launches:
the attention (122.8 us by its own stamps at the median of the 612; 126.1 on a token that completes a block, 122.5 otherwise) and the
route (113.6 us before a GDN layer, as in section 15). The timed position, 51, completes a block.

### At 8K of context, 262,144 allocated (`full-qsa8k-20261218T185158Z`; eager body `full-today8k-20261218T192616Z`)

`full.py --path hybrid --tail --proj --outproj --fixed bf8 --qsa --qsa-check --allocated-context 262144 --corpus-item
long-moby-dick-32704 --context 8192 --qsa-compare 40`; the eager body is `--path today` with the same allocation and corpus arguments.
The first 8,192 tokens of the corpus item are teacher-forced through the decode step with today's QSA attention (the launch takes over
at a block boundary, after them), then 40 more. For those 40, `--qsa-compare` runs two branches from the same state: today's QSA
attention first, rolled back through today's snapshot, then the launch. The route and the GDN halves are the launches in both
branches, so that comparison isolates the QSA attention.

- **Every launch checked, before the timing: 480 of 480 consistent.** Worst of 480 against float64 on the device's own inputs: index
  query 3.4e-3, query 3.1e-3, cache row 3.3e-3, block key 3.5e-3, scores 1.8e-3, gated 1.9e-3, output projection 1.9e-3 and
  projections 4.3e-4 with the weights as the device holds them (5.3e-2 and 4.8e-3 against EXACT weights: the BF8 `out` weight, as at 51
  tokens); the output tensor against the hub's fp32 2.1e-3. The four chips agree on every selection, and the set is the kernels' rule
  on the device's scores every time.
- **At 8K the selection is real:** 2,048 to 2,058 complete blocks, 512 kept on every launch. On 441 of 480 launches the kept set holds
  1 to 9 blocks (median 2; 1,335 in all) that float64's top 512 does not. On every launch that count is no larger than the number of
  scores equal in BF16 to the 512th (4 to 36, median 16), which points to ties and last-bit differences at the threshold, not a wrong
  rule.
- **Against today's QSA attention from the same state** (40 tokens, 10 blocks completed): top-1 equal on 39 of 40 (token 29: 15333
  against 198, where today's two highest logits are 0.375 apart); logits rms difference median 4.1e-2, max 1.16e-1; KL mean 4.0e-3,
  max 1.46e-1. The selected sets differ on 480 of 480 launches, by 9 of 512 blocks at the median and 71 at most (4,723 in all); the kept
  counts are equal on every launch. The attention outputs differ by 8.5e-2 at the median and 6.0e-1 at worst. The difference follows
  the blocks that differ (correlation 0.71), and only 2 of 480 launches exceed 0.3. The worst, layer 27 at position 8224, keeps a set 71
  blocks from today's, while the launch's own set there is 4 blocks from float64's (with 11 scores tied at the threshold): at that
  launch it is today's selection that departs from float64's.
- **Against the eager body at the same 8,232-token context** (its own prefill, today's code throughout; `today-more.npz` against
  `qsa-compare.npz`, same 40 ids): top-1 equal on 39 of 40, KL mean 4.7e-3, max 9.3e-2, logits rms difference median 7.5e-2. The
  hybrid with today's QSA attention is further from the eager body than the launch is: top-1 40 of 40, but KL mean 7.3e-3, max
  2.1e-1. There is no oracle at 8K.
- The trace's first launch equals the untraced step bit for bit, on both paths.

| 262,144 allocated, same window | eager body | this build | ratio |
|---|---|---|---|
| whole step, context 51 | 28.534 ms | **10.628 ms** | 2.68x |
| whole step, context 8,232 | 29.334 ms | **10.808 ms** | 2.71x |
| QSA layer alone at 8,233 (layer 3 / 47) | 1084.2 / 1083.3 us | 260.5 / 224.2 us | 4.2x / 4.8x |
| GDN layer alone at 8,233 (layer 4 / 44) | 442.4 / 437.2 us | 200.0 / 200.4 us | 2.2x |

From 51 to 8,232 tokens the eager body's step grows by 0.80 ms (a QSA layer by 240 to 265 us); this build's grows by 0.18 ms (a QSA
layer by 18 us). The checked launch's median rises from 122.8 to 149.9 us (untraced, with the checks' read-backs; not the timed figure).

**Correction to the comparisons above this section:** the eager body's 26.65 ms (sections 12, 14 and 15, and the status lines before
20:40Z) was measured at the harness's default 32,768 allocation, as section 17's table says. Production allocates 262,144, where the eager body takes 28.534 ms at
51 tokens and 29.334 ms at 8,232. The like-for-like ratios for this build are 2.68x and 2.71x.

### A3 on this build (`full-gates-qsa-20261218T204029Z`; eager body `full-gates-today262-20261218T205537Z`)

`full.py --path hybrid --tail --proj --outproj --fixed bf8 --qsa --allocated-context 262144 --gates`, then `--path today
--allocated-context 262144 --gates`, run one after the other by `tmp/a3-stage2.fish` (20:40-21:04Z). As before, the prompt is
teacher-forced through the decode step (no prefill on this path), then the model generates greedily; the number is the first index
where the stream leaves the shipped CPU record.

**The bar, set before the results were read:** the json record exact; at least as many pins met as the eager body meets at the same
allocation; and every record that leaves the CPU stream earlier than both its pin and the eager body explained before going on.
Section 7's rule (every index no earlier than its pin) cannot be the bar here: the eager body misses it on four records in this
harness, because the harness teacher-forces the prompt where the pins were taken with chunked prefill.

| Record | Pin (served, chunked prefill) | Eager body, 262,144 | Eager body, 32,768 (`full-gates-today2-*`) | Cut build (section 14) | This build |
|---|---:|---:|---:|---:|---:|
| chat | 56 | 8 | 8 | 1 | 1 |
| code | none | 32 | 32 | none | none |
| fact | 15 | 15 | 15 | 15 | 15 |
| json | none | none | none | none | none |
| list | 56 | 41 | 41 | 41 | 41 |
| math | 56 | 61 | 61 | 56 | 56 |
| multilingual | 9 | 9 | 9 | 9 | 9 |
| prose | 13 | 13 | 13 | 13 | 13 |
| refactor | 24 | 24 | 24 | 24 | 24 |
| sky | 19 | 19 | 19 | 19 | 19 |
| story | 6 | 6 | 6 | 6 | 41 |
| summary | 75 | 1 | 1 | 27 | 27 |
| **pins met** | | **8** | 8 | 9 | **9** |

- The json record matches on every token on all five paths.
- The eager body's generated streams at 262,144 equal those at 32,768 token for token on all twelve records: at these lengths (the
  longest pinned record is 434 + 97 tokens) the allocation does not change the eager body's numbers, as section 23 found at 51 tokens.
- **chat** is the only record that leaves the CPU stream earlier than both its pin and the eager body. At its second token the CPU
  record's own two highest logits are 21.625 (token 369) and 21.0 (token 725), 0.625 apart; this build and the cut build take 725, the
  eager body 369, and the streams agree again on the next two tokens. The cut build, which has no QSA launch, already did this, so it
  comes from the route launch's numerics, not from stage 2.
- **story** moved from 6 to 41, later than its pin. Nothing else changed from the cut build.
- **A3 passes in this harness.**


## 24. The attention and route launches as one launch, in the DeepSeek B1 block format (2026-12-18 21:10Z on)

**What was asked.** A QSA layer's attention launch (section 23) and the layer's route launch as one launch, then stage 3 (one program
kept loaded across the 48 layers). Every kernel from here on is written as a block in tt-metal's DeepSeek B1 format
(`models/demos/deepseek_v3_b1/unified_kernels`), apart from Flash-Next's own schedule, so that a fused-kernel builder can later be
lifted out by moving files rather than rewriting them. The architecture is written up in `persistent/b1/README.md`.

**What was built** (commit `96c0e874a4`):

| Layer | Files | What it is |
|---|---|---|
| Blocks | `b1/unified_kernels/route_streamer.hpp`, `qsa_streamer.hpp`, `handoff.hpp`, `block_common.hpp` | The two streamer kernels as B1 blocks: `RouteStreamer` (a line-for-line port of `fl_reader/fl_writer/fl_compute`, their defines as CT args) and `QsaStreamer` (of `qc_stream_r/qc_stream_w/qc_compute`, FRONT+STEP). `Handoff` signals one core from another inside a launch. `Args` and `Ring` let blocks share a kernel's runtime arguments and a weight ring. |
| Fused op | `b1/fused_ops/attention_route/op.py`, `kernels/attention_route_streamer_kernel.cpp` | One unified kernel on the 40 streamers runs the QSA block, then the route block. `ids()`, `check()`, `program()`; the op knows nothing of layers. |
| Builder | `b1/builder.py` | The runtime-argument header (each block's first index), the wrapper round B1's `UnifiedKernelDescriptor`, an id allocator. |
| Schedule | `persistent/attention_route.py` | `QsaStep.launch` records its arguments (`defer`); the layer's route launch runs both; checks run after (`after`). |
| Hooks | `qstep.py`, `oneshot.py` (`pieces()` + `program()`), `qc_hub_dm.cpp`, `fl_hub_dm.cpp` (define-gated `QC_SEM0`, `HANDOFF_*`, `INPUT_SEM`), `full.py --fuse` | The two-launch path is the same programs as before. |

How the launch is put together:
- **One shared weight ring.** Both blocks' buffers on their own need about 1,049 KB a streamer; 816 KB is free beside today's L1 tensors
  (L1 probe: allocator base 111,616, lowest L1 buffer 947,456). With one 300-tile BF8 ring for both blocks' fixed weights they take
  789 KB, 46 KB spare. The route block finds the ring where the QSA block left it (`Ring::at`: start = `fifo_limit - fifo_size`,
  first chunk = (write pointer - start) / chunk), so its weights start to stream in behind the attention's.
- **Two hubs, two links.** The QSA hub and the route hub keep their own kernels on their own cores. The QSA hub's DONE counters move to
  semaphores 7 and 8 (the route's are 0 to 6). After the attention output's writes are acknowledged, the QSA hub's BRISC raises
  semaphore 9 on the route hub, which waits for it before reading the output (through DRAM, as between the two launches). The route
  hub's fabric connections are on link 0, the QSA hub's on link 1.
- **One compute configuration** for the streamers: HiFi4, fp32 DST, full sync (the QSA compute keeps up to eight fp32 tiles in DST).
  The route's numbers do not change with it (below).
- **Topology.** `generic_op` derives its output's topology from all its inputs, the QSA cache's pair grouping among them; the schedule
  keeps the residual's own.
- **Code size**, the fused streamer kernel: NCRISC 4.4 KB, BRISC 4.5 KB, TRISC 11.6 / 14.4 / 7.1 KB (42 KB of the 69 KB kernel-config
  buffer; the two-launch kernels were 1.8 + 1.2 + 7.1 KB and 2.4 + 3.6 + 6.6 / 9.0 / 4.9 KB).

**Checks, 51 tokens teacher-forced, 262,144 allocated, BF8 fixed weights** (`--path hybrid --tail --proj --outproj --fixed bf8 --qsa
--qsa-check --observe`):

| Run | What | Result |
|---|---|---|
| `full-qsa51d-20261218T214021Z` | The two-launch path after the `pieces()` split | logits, final hidden, all 48 layers' residuals for every token **bit-equal** to `full-qsa51c` (section 23); 10.628 ms a step, as before |
| `full-fuse51-20261218T213039Z` | `--fuse` | the same five arrays **bit-equal** to `full-qsa51c`; 612 of 612 QSA launches consistent, every numeric check identical; the traced step bit-equal too |

| | Two launches (`full-qsa51d`) | One launch (`full-fuse51`) |
|---|---:|---:|
| Whole step | 10.628 ms | **10.486 ms** (-142 µs, 11.8 µs a QSA layer) |
| Layer 3 (QSA) alone | 242.8 µs | 226.0 µs |
| Layer 47 (QSA) alone | 207.0 µs | 191.3 µs |
| GDN layers 4, 44 alone | 200.0, 200.3 µs | 199.9, 200.3 µs |
| The QSA phases' own end stamp, median | 122.8 µs | 130.9 µs |

- The attention's own phases end about 8 µs later inside the fused launch: the route's weights now stream in beside the attention's last
  phases (the QSA reader finishes before its compute, and the route reader follows on the same RISC). The step still gains 11.8 µs a
  QSA layer.
- **At 8K** (`full-fuse8k-20261218T214959Z` against `full-qsa8k-20261218T185158Z`, same command, `--corpus-item long-moby-dick-32704
  --context 8192 --qsa-compare 40`): all 1,926 arrays of the 40-token comparison **bit-equal** (both runs' logits, attention outputs
  and selected blocks, today's and the launch's); 480 of 480 launches consistent. **10.778 ms a step against 10.808 ms (-30 µs, 2.5 µs
  a QSA layer)**; layer 3 alone 253.1 against 260.5 µs, layer 47 214.6 against 224.2 µs. The attention's own end stamp, median over
  the 480 launches: **167.2 µs inside the fused launch against 149.9 µs** (stamps 137 / 157 / 178 / 199 against 129 / 143 / 157 /
  173). At 8K the attention reads more (scores over 2,048 blocks, 512 gathered rows), and the route's weights streaming in beside it
  cost it 17 µs, against 8 µs at 51 tokens. Not tried yet: start the route's stream only when the attention reaches its output
  projection (the streamer's QSA GO word at GO_OUT), so the two meet only in the phase that streams weights itself. This is
  `--fuse-hold` (24b).
- **A3 on the fused build** (`full-gates-fuse-20261218T222225Z`, `--fuse --gates` on the same command at 262,144): its
  `gates-hybrid.json` is **byte-identical** to the two-launch build's (`full-gates-qsa-20261218T204029Z`, section 23): the same
  greedy streams on all twelve records, 9 of 12 pins met against the eager body's 8.

**Not yet blocks** (needed before stage 3): the hub kernels (`qc_hub_*`, `fl_hub_*`, define-gated hooks only), the GDN step (a block
from 24b on), and the original streamer kernels, which stay for the two-launch path and GDN layers (each streamer exists twice until
those are retired).

### 24a. Stage 3: what one program across the layers needs (design, from code and the measurements above)

Today a token is 48 route launches (12 of them carrying their QSA layer's attention), 36 `gdn_step` programs between them, and today's
embedding, PLE, the reads of layers 0 and 1 and the final mixer. Each removed launch boundary was worth 11.8 µs here (above). One
program across the layers needs, in this order:

1. **Every layer as one launch** (24b): a GDN layer's step on twelve head cores inside its route launch, the route hub waiting for
   twelve handoffs. Removes 36 boundaries a token; the step runs on idle cores, so nothing else has to move.
2. **The hubs as blocks.** `fl_hub_*` and `qc_hub_*` are still kernels of their own with define-gated hooks. Their binaries per core:
   route hub BRISC 16.0 to 20.6 KB (18 variants), NCRISC 4.2 KB, TRISC 13.9 to 14.6 + 11.7 to 12.1 + 9.6 KB, so 58 to 61 KB of the
   69 KB kernel-config buffer for one variant; the QSA hub 46 KB on its own core. A program that stays loaded runs every variant, so
   the variants (`TAIL_READ`, `GDN_PROJ`, `GDN_OUT`, `PRE`, `TAIL`, layer 47's QSA) become runtime branches. That is the first thing
   that can stop it: if the route hub's variants together do not fit, its work splits over two cores.
3. **A layer table.** Every launch's runtime arguments (weight and tensor addresses, strip lengths, the QSA cache rows, the GDN state)
   differ by layer. They go into a table in DRAM, one page a layer, which each core reads into L1 a layer ahead; `pd_blocks::Args`
   then reads from that page instead of the runtime-argument area. The blocks' code does not change for this; only `Args` does.
4. **Counters that run across layers.** Every block resets its GO and DONE counters at the end of a launch. In a loaded program they
   count on (layer n waits for n times the per-layer count), so no core waits on another to reset.
5. **The weight streams across layer boundaries.** Each streamer's strip becomes one sequence for all layers, so layer n+1's weights
   stream in behind layer n's (the ring already wraps and is shared between blocks).

Out of scope of stage 3: the position-generic body (section 21). The traced step stays bound to one position, as every timing so far.

### 24b. Stage 3, step 1: a GDN layer's step and its route as one launch (2026-12-18 22:25Z on)

**Built:**
- **`b1/unified_kernels/gdn_head.hpp`** (`pd_blocks::GdnHead`): today's `gdn_step` kernels (reader 286 lines, writer 83, compute 637)
  as one B1 block, **generated** by `b1/tools/gen_gdn_head.py` from `ttnn/fused/gdn_step/kernels/` so that it cannot drift from them:
  the code verbatim without its DEBUG_TAPS taps, every buffer at `CT::cb0` plus its index, the head group's two semaphores at
  `CT::sem0`, runtime arguments through `Args`. A multiset comparison of the code lines against the originals shows only those changes.
- **`b1/fused_ops/gdn_route`**: the head kernel (GdnHead, then one `Handoff::Signal` to the route hub on BRISC), the streamer kernel
  (the RouteStreamer block alone), and `op.py` (`ids`, `check`, `head_part`, `program`). Semaphores are numbered as attention_route's
  (route 0 to 6, 7 and 8 reserved, handoff 9, the heads' two from 10) so that both ops can share one program later.
- **`persistent/gdn_route.py`**: `gdn_pieces` (gdn_step's one-row program as parts, on cores of our choosing) and `GdnRoute`: each GDN
  layer's `_step` records its arguments and returns the gated tensor it allocated as gdn_step does; the layer's route launch runs both.
  The twelve head cores are one rectangle of idle cores, (0, 4) to (3, 6), so the dispatcher sends their binaries once.
- `fl_hub_dm.cpp`: `INPUT_COUNT` (default 1), and the handoff wait before a GDN layer's gated read too. `OneShot.pieces(input_count=)`.
  `full.py --fuse-gdn`. `b1/builder.py`: `compute_config` (exact fp32 unpacking for chosen buffers), `rectangle`, `core_set`.

**The block alone** (`tmp/gdn_probe.py`: today's `gdn_step.run` and the GdnHead kernel on the same random inputs, separate copies of
the state and the newest ring slot, four chips): the updated fp32 state, the newest slot and the gated output **bit-equal on 4 of 4
chips**.

**Every layer as one launch, 51 tokens** (`full-fusegdn51-20261218T223822Z`, `--fuse --fuse-gdn` on the 51-token command above):
logits, final hidden, all 48 layers' residuals and the traced step **bit-equal** to `full-qsa51c`; 612 of 612 QSA launches consistent;
48 launches a token (1,488 by token 30). **But slower:**

| | GDN step, then route (`full-fuse51`) | One launch (`full-fusegdn51`) |
|---|---:|---:|
| Whole step | 10.486 ms | 10.796 ms (+310 µs, 8.6 µs a GDN layer) |
| GDN layers 4, 44 alone | 199.9, 200.3 µs | 214.0, 214.6 µs |
| QSA layers 3, 47 alone | 226.0, 191.3 µs | 226.1, 191.2 µs |

Why, as far as known: in one launch the route's streamers start their fixed weights at once, about 320 KB a streamer (the 300-tile ring)
and 12.8 MB a chip, beside the GDN step. The step reads and writes 768 KB of fp32 state a chip and is on the critical path (the route
hub waits for all twelve heads before its output projection), so it now queues behind the streamers' reads on the same banks; as two
launches it had DRAM to itself.

**Held** (`full-fusegdnhold51-20261218T232855Z`, `--fuse-gdn-hold`: the route's fixed weights start only at the hub's first GO,
the output projection, once all twelve heads are in): the five arrays and the traced step **bit-equal** to `full-qsa51c`, 612 of 612;
**10.470 ms a step** (against 10.486 with only the QSA layers fused, 10.796 unheld); GDN layers alone 203.6 and 204.2 µs (199.9 and
200.3 as two launches). The contention was the cause; what is left of the boundary is small. The route hub's own step in that GDN
launch is 107 µs (stamps: 19 µs to the output projection's partial rows, 81 µs to the MLP GR write, 26 µs of tail: the next layer's
GR read and projection), so about 96 µs of the 204 µs go to the GDN step (72 µs of kernel time as its own program, section 15), the
dispatch and the handoff.

**attention_route's `--fuse-hold`** (the route's stream starts only when the attention reaches its output projection):

| Run | Context | Whole step | Layer 3, 47 alone | The attention's own end stamp, median |
|---|---|---:|---:|---:|
| Two launches (`full-qsa51d`, `full-qsa8k`) | 51 / 8K | 10.628 / 10.808 ms | 242.8, 207.0 / 260.5, 224.2 µs | 122.8 / 149.9 µs |
| One launch (`full-fuse51`, `full-fuse8k`) | 51 / 8K | 10.486 / 10.778 ms | 226.0, 191.3 / 253.1, 214.6 µs | 130.9 / 167.2 µs |
| One launch, held (`full-fusehold51-20261218T224729Z`, `full-fusehold8k-20261218T225626Z`) | 51 / 8K | **10.486 / 10.666 ms** | 226.0, 191.1 / **244.1, 208.9 µs** | – / 159.7 µs |

Both held runs are bit-equal: the five arrays at 51 tokens to `full-qsa51c`, all 1,926 arrays of the 8K comparison to
`full-qsa8k`, 480 of 480 launches consistent. At 8K the held launch is 142 µs a step faster than two launches (the unheld one 30 µs);
the attention still ends 10 µs later than in a launch of its own.

**Inputs read before the handoff wait, and two more stamps** (`tmp/patch_hub_early.py`, kept). Under `INPUT_SEM` the route hub
now reads the injection, the residual and the first gamma pages before it waits for the heads, and stamps its own start (word 31)
and the heads' arrival (word 30), so the GDN step's time inside the launch can be read off the hub:

| Run (`--fuse --fuse-gdn`, 51 tokens) | Whole step | GDN layers 4, 44 alone | Hub start to the last handoff | Then to the step's start | Hub's step |
|---|---:|---:|---:|---:|---:|
| Unheld (`full-gdnearly51-20261218T233820Z`) | 10.764 ms | 213.6, 214.2 µs | 87.9, 88.8 µs | 3.0 µs | 100.0 µs |
| Held, `--fuse-gdn-hold` (`full-gdnholdearly51-20261218T234739Z`) | **10.436 ms** | **203.3, 203.7 µs** | **70.7, 70.8 µs** | 3.0 µs | 107.5 µs |

Both are **bit-equal** to `full-qsa51c` in all five arrays and the traced step, 612 of 612 QSA launches consistent. The held one is
the fastest build so far (10.486 ms with only the QSA layers fused, 10.628 ms with nothing fused). What the stamps say:

- **Held, the GDN step runs at its own speed inside the launch**: 70.7 µs from the hub's start to the twelfth handoff, against 72 µs
  of kernel time as a program of its own. Unheld it takes 88 µs, 17 µs lost to the route's weights on the same banks.
- **The hold costs the route 7.5 µs** (107.5 against 100.0 µs of hub step): its fixed weights start streaming only at the output
  projection, so the first phases wait for the ring to fill. The `reads` hold (built, next) starts them as soon as every head's
  reader is done with DRAM, which is before the heads compute and write.
- **About 22 µs of a GDN launch is outside both** (203.3 − 70.7 − 3.0 − 107.5): the dispatch, the kernels' start and their end.
  Section 24a's stage 3 removes that, and the next step here (two GDN layers as one launch) removes it for 11 of the 36 GDN layers.

**The `reads` hold** (`full-gdnreads51-20261219T000933Z`, `--fuse-gdn-hold reads`: each head's NCRISC signals the hub's
`reads` semaphore when its last DRAM read is done; after twelve the hub sets the streamers' `prefetch` semaphore, and their fixed
weights stream from then on, beside the heads' compute and writes):

| Run (`--fuse --fuse-gdn`, 51 tokens) | Whole step | GDN layers 4, 44 alone | Hub start to the last handoff | Hub's step |
|---|---:|---:|---:|---:|
| GDN step, then route (`full-fuse51`) | 10.486 ms | 199.9, 200.3 µs | – | – |
| Unheld (`full-gdnearly51`) | 10.764 ms | 213.6, 214.2 µs | 87.9 µs | 100.0 µs |
| `go` hold (`full-gdnholdearly51`) | 10.436 ms | 203.3, 203.7 µs | 70.7 µs | 107.5 µs |
| **`reads` hold** (`full-gdnreads51`) | **10.215 ms** | **196.1, 196.5 µs** | **70.8 µs** | **100.0 µs** |

**Bit-equal** to `full-qsa51c` in all five arrays and the traced step, 612 of 612. Both costs are gone: the GDN step runs at its own
speed (70.8 µs) and the route's step is as short as unheld (100.0 µs), because the weights stream while the heads compute. A GDN
layer is now 3.8 µs faster than as two launches, and the whole step 271 µs faster than with only the QSA layers fused (36 GDN
layers at 7.5 µs). The stamps place the release (word 29) 24.0 µs after the hub's start (chip 0, layer 4), so the heads' DRAM
reads take a third of their 70.8 µs, and the weights have the other 47 µs, the heads' compute and state write, to stream.

### 24c. Stage 3, step 2: two GDN layers as one launch (2026-12-19 00:00Z on)

**What.** A GDN layer followed by a GDN layer has the plan (tail, proj, out): its launch ends with the next layer's GR read and
fused projection. Two such layers in a row, (4, 5), (8, 9), ..., (44, 45), have the same plan, so one launch can run both as two
steps: 11 launches fewer a token (37 instead of 48), and the second layer's GDN step no longer waits for a launch of its own.

**How** (`--fuse-gdn-pairs`, in the B1 layout of section 24; nothing changes without the switch):

- *Heads* (`gdn_route_head_kernel.cpp`, `steps`, `head_stride`): the `GdnHead` block once a step, each on its own runtime
  arguments (`gdn_route.run_pieces`); from step 1 on, NCRISC waits for the `proj` semaphore (id 14). The block now pops what a run
  sets up once (the norm weights and the reduce scalers; `gen_gdn_head.py`), so it can run again. Checked alone first:
  `tmp/gdn_probe2.py`, two layers' random inputs, both steps' state, newest slot and gated output **bit-equal** to `gdn_step` on
  4 of 4 chips.
- *Streamers* (`RouteStreamer`): two steps with both layers' weight addresses; GO values a step 11 apart (`stride`: the step's 7,
  the output projection's 1, the tail's 3); the holds apply per step; the projection's writes acknowledged before their DONE
  count (`tensor_ack`), since the next step's heads read the projection in the same launch.
- *Hubs* (`RUN_STEPS` in `fl_hub_dm.cpp` and `fl_hub_compute.cpp`, `tmp/patch_hub_run.py`): one block of ONESHOT arguments a step;
  step 1 waits for 24 handoffs and reads its own gated tensor; counters monotonic over the steps; the tail's X12 slots and the
  projection's X3 slots by step parity; the next gamma read after the tail; once DONE 5 is in, the hub sets `proj` to s + 1 on
  every core.
- *Schedule* (`GdnRoute(pairs=True)`): the first layer's launch is held and runs with the second's. Its route hook would free the
  gated tensor the held launch reads, so `OneShot.protect` keeps it until then. The first step also writes its residual to an
  `early` tensor, which `--observe` reads for that layer. Layers timed alone run alone (`pairing` off).

**Two failures before it ran:**

1. *The define `RUN` breaks tt-metal's fabric header* (`fabric_common.h` has `RouterCommand::RUN`). Renamed `RUN_STEPS`.
2. *A hang in the first pair launch.* `tt-triage` (`tools/tt-triage.py --run=dump_callstacks`, on the live hang) showed the hub's
   packer waiting for a free page of `CB_INJ` in step 1's tail read, BRISC waiting for that read's block, and every streamer waiting
   for the tail's GO. `CB_INJ` has two consumers: the compute pops the pair read's injection and BRISC the tail read's. The
   unpacker acknowledges by writing its own running count (`llk_pop_tiles`), so BRISC's acknowledgment in step 0 was overwritten by
   the compute's in step 1 and the page never came free. A launch of one step never meets it (BRISC's pop is the last use). With
   `RUN_STEPS` the compute pops the tail's page too, at the next step's start, after BRISC has copied it. No other hub buffer
   has two consumers or two producers.

**First result** (`full-gdnpairs51-20261219T003506Z`, `--fuse --fuse-gdn --fuse-gdn-hold --fuse-gdn-pairs`, 51 tokens): the five
arrays, all 48 layers' residuals included (the pairs' first layers through `early`), and the traced step **bit-equal** to
`full-qsa51c`; 612 of 612; **37 launches a token** (1,147 by token 30). **No faster: 10.445 ms a step**, against 10.436 ms for the
same build without pairs (`full-gdnholdearly51`). The likely reading, not yet measured: inside a traced step the boundary between
two back-to-back launches costs about what the pair's own synchronization adds (the acknowledged projection writes and the hub's
release of the next step's heads), so the 22 µs that a GDN launch spends outside the GDN step and the hub's step when timed alone
is mostly not paid between the launches of a trace. Stamps from a pair timed alone would settle it.

**With the `reads` hold** (`full-gdnpairsreads51-20261219T004409Z`): bit-equal in the same way, 612 of 612; **10.222 ms**, against
10.215 ms for `reads` without pairs. So pairing does not pay with either hold. It stays behind its switch, off by default: it is
the first launch that carries two layers (per-step arguments, counters over steps, step-parity slots, a hub-to-heads release), which
is the multi-layer machinery stage 3 needs, and its hang is the first lesson in `BUILDER-NOTES.md`. For the speed of the
step, what matters is the serial path inside a GDN layer (the heads' 70.8 µs, then the route), not the number of launches.

**Best build so far: `--fuse --fuse-gdn --fuse-gdn-hold reads`, 10.215 ms a step at 51 tokens** (10.628 ms with nothing fused,
10.486 ms with the QSA layers fused). Not yet run at 8K or through A3 in this form.

**The best build at 8K** (`full-gdnreads8k-20261219T013251Z`, `--fuse --fuse-gdn --fuse-gdn-hold reads` on the 8K command of 24:
`--qsa --qsa-check --allocated-context 262144 --corpus-item long-moby-dick-32704 --context 8192 --qsa-compare 40`):
- **All 1,926 arrays of the 40-token comparison bit-equal** to `full-fuse8k-20261218T214959Z` (the QSA layers fused, the GDN layers
  in two launches), so the GDN layers' one launch changes nothing at 8K either. 480 of 480 launches consistent; the trace's first
  launch equals the untraced step (top-1 286 and 286, logits identical).
- **10.505 ms a step** (10.505, 10.507, 10.504 over 120 traced launches at 8,232 tokens), against 10.778 ms for `full-fuse8k` (-273
  µs) and 10.808 ms for the two-launch QSA build (`full-qsa8k`). The eager body at the same allocation and context takes 29.33 ms
  (section 23): **2.79x**.
- Layers alone at position 8,233: GDN layer 4 196.1 µs (200.0 in `full-fuse8k`), layer 44 196.7 µs (200.4); the QSA layers as before
  (layer 3 252.8 µs, layer 47 214.1 µs). The route hub of a GDN layer waits **70.8 µs** for its heads at 8K too (71.0 µs on layer
  44), as at 51 tokens: the GDN step does not depend on the context, so the head split's gain should carry over unchanged.

**A3 on the best build** (`full-gates-gdnreads-20261219T020527Z`, `--fuse --fuse-gdn --fuse-gdn-hold reads --gates` at 262,144):
its `gates-hybrid.json` is **byte-identical** to the QSA-fused build's (`full-gates-fuse-20261218T222225Z`) and to the two-launch
build's (`full-gates-qsa-20261218T204029Z`): the same greedy streams on all twelve records, so the same 9 of 12 pins met against the
eager body's 8.

So the best build, every layer one launch, is bit-equal to the earlier builds at 51 tokens and at 8K, and identical through A3.

## 25. The GDN head split (design, 2026-12-19 01:50Z; approved as the next chip work)

**Why.** In the best build, a GDN layer's route hub waits 70.8 µs for its twelve head cores (one value head a core) before its own
step can start (24b), in each of the 36 GDN layers: about 2.55 ms of the 10.215 ms step, all of it on the critical path.

**The split.** Each value head runs on X cores (X = 2 or 4), each owning 4/X of the head's four 32-wide value columns.
- **The arithmetic is unchanged column by column** (`ttnn/fused/gdn_step/kernels/compute.cpp`, `recurrence()`): state tile i·4 + j
  (i a key tile, j a value tile) enters `v_read_j = Σ_i k_i S'_ij`, `S_new_ij = S'_ij + k_iᵀ δ_j` and `o_j = Σ_i q_i S_new_ij`, each
  summed over i = 0..3 in DST slot j. A core that owns column j does the same operations in the same order, so its state column and
  `o_j` are **bit-equal** to today's.
- **Only the gated RMSNorm spans the head** (`gated_norm()`: `mean(o²)` over the four o tiles). The X cores of a head all-gather
  their o tiles into `CB_OBF`, and every core runs today's `gated_norm` on all four, then writes only its own gated tile(s). That keeps
  the norm bit-equal too, at the cost of one small multicast (one bf16 tile a core).
- **Shared tiles** (the projection's q/k/v/z/a/b, the three ring slots, the taps, the constants, the norm weight) are identical for
  the X cores of a head. gdn_step's lanes form already reads them once on a group's first core and multicasts them into the others'
  buffers, with a ready/valid handshake on the group's two semaphores (`reader.cpp` lines 10-19, 116-278). The split reuses that
  machinery with the group being a head's X cores instead of B lanes.
- **Per core**: 16/X state tiles read and written instead of 16 (64/X KB fp32), the recurrence over 4/X columns, the conv and the
  q/k norms duplicated (12 conv tiles, as today, in the first form).
- **Synchronization**: the o gather needs one semaphore more (the arrivals), the last free id (15). Its count runs over steps. A step
  needs no "ready" for it: a step s ≥ 1 starts only after the hub's `proj` release, which follows every head's gated write of step
  s - 1, which follows that core's `gated_norm` popping `CB_OBF` (to be checked in the code before relying on it).
- **The hub**: `INPUT_COUNT` becomes 12X handoffs and the reads hold 12X signals; nothing else changes.
- **Cores**: 12X head cores in twelve rectangles of X, from the idle cores a GDN launch leaves beside the 40 streamers and the two
  hubs (69 on the mock's geometry, 68 once the QSA hub's core is set aside).

**What it might buy (estimate, not measured).** Of the 70.8 µs, the heads' DRAM reads end about 24 µs after the hub's start
(24b, word 29); the rest is compute and the writes. With X = 4 the state reads shrink four-fold per core and the recurrence does a
quarter of the tiles; the conv, the q/k norms and the gated norm stay. If the remaining 70.8 µs were all state-proportional, the
saving would be about 53 µs a layer (1.9 ms a step); it will be less. **The first chip measurement settles it**: the head kernel's
phase times, from stamps written at each phase boundary, on today's form, in a two-minute probe (`gdn_probe`-style, no model load).

**Order.**
1. Phase stamps in the head (a debug define), one probe: where the 70.8 µs goes. If the recurrence and state reads are not most of it,
   the split is re-planned before any further code.
2. The split in gdn_step's kernels behind a compile-time X (X = 1 the same binary as today), the placement in `gdn_step.run`, the
   generator's rerun for `GdnHead`; mock builds; the probe at X = 1, 2, 4 against today's gdn_step, bit-equal expected.
3. `gdn_route` with X: the head part, the hub's counts, the reads hold; the 51-token run against `full-qsa51c` (bit-equal expected),
   then 8K, then A3.

### 25a. Built off-chip (2026-12-19 02:00Z, worktree `wt/headsplit`, branch `offchip/headsplit`; nothing run on the chips yet)

What was built differs from the design above in three places, each noted.
- **gdn_step's kernels** take a compile-time `GDN_SPLIT` (1, 2 or 4; absent means 1). Every state-sized loop and buffer runs over
  `NJ = 4 / X` columns; a core's state tile ids are `(lane·12 + head)·16 + (t / NJ)·4 + part·NJ + t mod NJ`, so core `part` of a head
  holds key tiles 0..3 of value columns `part·NJ .. part·NJ + NJ - 1`. At X = 1 every constant equals today's, and the three kernels
  build to the same code sizes as today's chip build (compute 11,992 / 19,832 / 16,616 bytes on TRISC0/1/2, reader 6,956, writer
  1,512). Bit-equality at X = 1 is the chip probe's first check.
- **The o gather (changed from the design).** The o tiles do not go through `CB_OBF`. The compute pushes its NJ o tiles into a new
  `CB_OOWN` (29). The writer multicasts them, loopback included, into slot `part·NJ` of a new `CB_OG` (30) on every core of the
  head, waits for its write barrier, raises each member's gather semaphore, then waits for X arrivals and pushes `CB_OG`'s four tiles.
  `gated_norm` reads `CB_OG` instead of `CB_OBF`, so every core runs today's norm on the same four tiles, and each writes only its own
  gated tile(s). `CB_OG` sits at the same address on every core of the head, since all cores share one CB layout.
- **The gather semaphore** is id 2 in standalone gdn_step and id 15 (`ids().gather`, the last free id) in gdn_route. It is reset after
  each step. A launch with the split runs one GDN layer (no pairs), and semaphores start at 0 in each launch, so no "ready" is needed.
- **Placement.** `gdn_step.placement(1, mesh, split)` uses `head_groups(X, …)`; the first core of a group is the sender, which reads
  the shared tiles, multicasts them and writes the newest ring slot. In gdn_route, `head_groups(geo, X, avoid)` picks the rectangles
  from the idle cores only (changed from the design). On the mock's geometry the greedy fill finds twelve rectangles of 2 but not of 4,
  because the NoC's gap between logical columns 6 and 7 splits the grid. An exact search over the 47 candidate rectangles then finds
  twelve 4-core rectangles (2×2, 4×1 and 1×4) among the 68 idle cores.
- **The hub** is unchanged: `input_count=len(self.cores)` already counts the head cores, so both its handoff wait and its reads hold
  wait for 12X.
- **`full.py --fuse-gdn-split X`** (1, 2 or 4) passes X to `GdnRoute`; it refuses `--fuse-gdn-pairs` with X > 1.
- **Mock builds (rc 0):** standalone gdn_step at X = 1, 2, 4 (12, 24, 48 cores; 12 core ranges with the split), and the GdnHead block
  in gdn_route's head kernel at X = 2 and 4 (`tmp/gdn_probe3.py` on the mock). The head kernel's code: X = 2, 49,360 bytes of compute,
  2,280 of writer and 6,968 of reader (about 58.6 KB); X = 4, 47,404 + 2,296 + 6,976 (about 56.7 KB). Today's fused head kernel is
  55.2 to 57.8 KB, and the kernel-config buffer is 69 KB. The unit tests pass in the worktree (49).
- **The L1 the split frees:** the three state-sized buffers (7, 20, 21) and the new-state allocation (24/25) shrink from 16 fp32
  tiles (64 KB each, 256 KB together) to 16 / X. That frees 128 KB a head core at X = 2 and 192 KB at X = 4. The gather adds
  `CB_OOWN` (NJ bf16 tiles: 4 KB at X = 2, 2 KB at X = 4) and `CB_OG` (four bf16 tiles, 8 KB).

**Chip work queued for when the chips are free** (`tmp/gdn_split_probe.fish`, about ten minutes, no model load):
1. `tmp/gdn_phases.py` on today's tree, then on the worktree at X = 1, 2 and 4: the head's phase times from the `FUSED_ZONE` markers
   and the device profiler, 8 steps each, same seed. Then the saved state, newest slot and gated output of today and X = 1 are compared
   bit for bit, and X = 2 and X = 4 against X = 1.
2. `tmp/gdn_probe3.py 2 4`: the GdnHead block with the split in gdn_route's head kernel against today's gdn_step, on four chips.
3. If both pass: the 51-token run with `--fuse-gdn --fuse-gdn-hold reads --fuse-gdn-split X` against `full-qsa51c`, then 8K and A3.

### 25b. On the chips: bit-equal at every X, and where a head's 71 µs goes (2026-12-19 02:24Z)

**Bit-equality** (`runs/gdnsplit-20261219T022402Z`, `tmp/gdn_split_probe.fish`; standalone gdn_step, 8 steps on one seed, four
chips): the state, the newest ring slot and the gated output after the 8 steps are **bit-equal** between today's tree and the
worktree at X = 1, and between X = 1 and X = 2 and X = 4. The GdnHead block in gdn_route's head kernel (`tmp/gdn_probe3.py`) is
**bit-equal to today's gdn_step at X = 2 and X = 4** on 4 of 4 chips, with today's step moving the state by up to 0.62 and writing
values up to 2.5 (so the comparison is not of two steps that did nothing). At X = 4 the chips' geometry gave groups such as
(5, 0)..(5, 3), one column.

**The phases** (the `FUSED_ZONE` markers, device profiler at 1,350 MHz, medians over 8 runs x 12X cores x 4 chips; standalone, so
the heads have DRAM to themselves):

| Phase (math RISC, TRISC1) | Today | X = 1 | X = 2 | X = 4 |
|---|---|---|---|---|
| conv + SiLU (12 tiles) | 30.6 µs | 30.7 | 31.3 | 31.3 |
| q and k l2 norms | 7.7 | 7.7 | 7.7 | 7.7 |
| gates (decay, beta) | 6.2 | 6.2 | 6.2 | 6.2 |
| recurrence | 15.7 | 15.7 | 9.2 | 5.9 |
| gated norm (with the o gather at X > 1) | 10.7 | 10.7 | 11.4 | 11.9 |
| **an item on the writer, start to last write** | **71.5** | **71.5** | **66.3** | **63.3** |
| the reader's item (NCRISC) | 19.8 | 20.1 | 20.7 | 21.8 |

- The math RISC's phases add up to the writer's item (70.9 against 71.5 µs today), so **a head is compute-bound**, with the reads
  (20 µs) under the conv. The route hub's 70.8 µs wait in the whole model is this 71 µs.
- **The split saves 5.2 µs at X = 2 and 8.2 µs at X = 4**, all of it in the recurrence, less a little in the gather. That is far from
  the design's "up to about 53 µs" (section 25), which assumed the time followed the state. Across 36 GDN layers, X = 4 is worth at
  most 0.3 ms a step, if the standalone saving carries into the fused launch (the 51-token runs measure that).
- **The conv and SiLU are 43 % of a head**, and every core of a head repeats them in full under the split. The q/k norms, the gates
  and the gated norm are another 35 %. All four work on one-row tensors (a token's q, k, v, z, a, b) stored as 32x32 tiles: they
  compute 32 rows and use row 0.

**Re-plan (design, not built).** Two ways to shorten a head, both keeping row 0's arithmetic as today's:
1. **Row-only SFPU.** `VectorMode::R` with one SFPU iteration a face computes rows 0 and 1 of faces 0 and 1 only, with today's
   instruction sequence for every element of row 0 (`ckernel_sfpu_silu.h`: a per-lane loop). Rows 2..31 keep their input (zero
   padding today), and every later phase reduces within a row or masks the other rows (`delta_b`'s mask before the outer product).
   First for the conv's SiLU; an experiment behind `GDN_ROW_SFPU` (the environment `QWEN38_GDN_ROW_SFPU=1`), built off-chip, its
   probe `tmp/gdn_rowsfpu.fish` (X = 1 and 4 against today's saved outputs, bit-equal expected).
2. **Divide the conv among a head's X cores.** Each core convolves 12 / X of the q/k/v tiles and the cores all-gather the results
   (the same gather as the o tiles), instead of each core doing all twelve. Worth up to about 23 µs at X = 4 if the conv stays
   compute-bound; it needs the q and k tiles on every core before the norms.

**In the whole model at 51 tokens** (`tmp/fuse-j.fish`; the best build plus `--fuse-gdn-split X`; each against `full-qsa51c`):

| X | Run | Arrays | Step | Layer 4 alone | Hub: handoffs after its start | Hub's own step |
|---|---|---|---|---|---|---|
| 1 | `full-gdnreads51-20261219T000933Z` | bit-equal | 10.215 ms | 196.1 µs | 70.8 µs | 100.0 µs |
| 2 | `full-split251-20261219T023457Z` | **bit-equal** (five arrays, 51 of 51; 612 of 612) | **10.159 ms** | 200.2 µs | **66.2 µs** | 99.9 µs |
| 4 | `full-split451-20261219T022537Z` | **bit-equal** (the same) | 10.530 ms | 212.7 µs | 70.8 µs | 101.7 µs |

- **X = 2 is the new best: 10.159 ms, 56 µs a step faster.** Its heads hand off 4.6 µs sooner, close to the standalone 5.2 µs.
- **X = 4 is slower by 315 µs.** Its heads save nothing in the launch (70.8 µs, against 63.3 standalone) and the launch grows by
  about 15 µs outside the hub's window. A likely cause, not measured: dispatch. The head cores form 12 core ranges at X = 2 and 4
  (one 4 x 3 rectangle at X = 1), and every range receives the head kernel's binary (about 57 KB) at each launch, about 630 KB more
  a launch. At X = 2 the same cost shows in a layer timed alone (+4 µs) but is mostly hidden inside the step's trace. Why X = 4's
  heads gain nothing inside the launch is not known; it needs the profiler inside the fused launch.

**Row-only SiLU, first try** (`runs/gdnrow-20261219T024444Z`, one SFPU iteration a face): the conv drops from 30.6 to 20.9 µs and an
item from 71.5 to 61.7 µs at X = 1 (56.0 at X = 4), but **not bit-equal**: the state and the gated output differ in almost every
element (the newest ring slot, written before the SiLU, is equal). Rows 1 to 31 are zero padding in both, so one iteration does not
cover all of row 0 in fp32-dest mode. Next: 2, 4 and 8 iterations a face (8 is faces 0 and 1 whole), bit-equality decides.

**Row-only SiLU, iterations** (`runs/gdnrow-20261219T024557Z`, X = 1, each against today's saved outputs of the same seed):

| SFPU iterations a face (faces 0 and 1) | conv + SiLU (math RISC) | an item (writer) | 8 steps, four chips |
|---|---|---|---|
| today: the whole tile (4 faces x 8) | 30.6 µs | 71.5 µs | the reference |
| 1 | 20.9 | 61.7 | different |
| **2** | **21.2** | **61.9** | **bit-equal** (state, newest slot, gated) |
| 4 | 21.3 | 62.0 | bit-equal |
| 8 (faces 0 and 1 whole) | 23.0 | 63.7 | bit-equal |

- **Two iterations a face are the least that is bit-equal**: in fp32-dest mode one SFPU iteration does not reach all of row 0. This
  saves **9.6 µs a head with no extra cores**, against 5.2 µs for X = 2 and 8.2 µs for X = 4. Committed as `634413370d`, behind
  `full.py --fuse-gdn-row-sfpu 2` (0, today's whole tile, is the default).
- **The conv now waits for its inputs.** With two iterations the conv's time spreads with the reader's (16.5 to 26.6 µs, the reader's
  item 13.3 to 22.7 µs), where before it was a steady 30.6 µs. The unpacker's conv takes 12.9 µs after a 2.2 µs wait. The reads are
  96 bf16 tiles a head (192 KB: the head's 12 projection tiles, 36 ring-slot tiles, 48 tap tiles), of which only row 0 is used.
- **Next lever, design only: row-only reads.** Read only row 0 of each input tile (32 bytes of face 0 and 32 of face 1, 64 of
  2,048) into buffers zeroed once at the kernel's start, so the other rows stay zero, as the padding is today. That would make the
  reads about 32 times smaller. Keeping the zero rows matters: a NaN pattern left in a row of k would pass through the masked outer
  product (NaN x 0). The 51-token runs with the row-only SiLU (queue `persist-fuse-k`) come first.

**The first whole-model runs "with the row-only SiLU" did not have it** (`full-row2split151-20261219T024747Z`,
`full-row2split251-20261219T025717Z`). `634413370d` changed gdn_step's `compute.cpp`, but gdn_route's head kernel runs the generated
block `b1/unified_kernels/gdn_head.hpp`, which was not regenerated. The define reached a block without the code, so both runs used
the whole-tile SiLU. Found at 03:07Z, before any conclusion was acted on beyond a queued test, which was stopped before it started.
What the two runs do show: X = 1 and X = 2 are bit-equal and repeat their earlier times (10.215 and 10.160 ms; handoffs 70.7 and
66.0 µs), so the times are reproducible to 1 µs. A hypothesis drawn from them (the heads' state writes competing with the route's
weight stream) has no basis and is withdrawn.

The fix (`28dbdc1307` on `offchip/headsplit`): the block regenerated, with the helper rewritten so the generator reads it whole (a
`}  // namespace ckernel` had cut its section short), and a unit test that regenerates the block and requires it to equal the
committed file. The fused head kernel then builds with the row-only SiLU at X = 1 and X = 2 on the mock. The X = 2 runs at 8K and
through A3 that were queued with the flag (`persist-fuse-k`) therefore run the X = 2 split alone, which is what they record.

The hub's stamp words, which located the heads' time in those runs (layer 4, chip 0, µs from the hub's own start; word 29 is the
reads hold's release, word 30 the last handoff; `tmp/hubwords.py`):

| Run | Heads' reads done (release) | Release to the last handoff | Last handoff |
|---|---|---|---|
| best build (`full-gdnreads51`) | 24.0 | 46.8 | 70.8 |
| head split X = 2 | 26.6 | 39.6 | 66.2 |
| head split X = 4 | 26.2 | 44.6 | 70.8 |

**The X = 2 split at 8K and through A3** (queue `persist-fuse-k`; the flag `--fuse-gdn-row-sfpu 2` was given but reached a stale
block, so these are the X = 2 split alone):
- 8K (`full-row2split28k-20261219T030633Z`): **10.450 ms a step** (10.449, 10.452, 10.450), against 10.505 ms one core a head;
  **bit-equal on all 1,926 arrays** to `full-fuse8k`; QSA launches consistent, 480 of 480. Layer 4 alone 200.4 µs, handoffs 66.0 µs.
  The run overlapped lanes 2 and 4's first mock builds (from 03:27Z) on the host CPU. Its gap to the 51-token run (+0.291 ms) equals
  the one-core build's (+0.290 ms), so the overlap did not move the time measurably.
- A3 (`full-gates-row2split2-20261219T034013Z`): **`gates-hybrid.json` byte-identical** to the earlier builds'.

The block probe with the fix (`e4ec85dc6c`, `tmp/fuse-m.out`): 55 tests pass; the fused head block with the row-only SiLU against
today's `gdn_step` (whole-tile SiLU), at X = 1 and X = 2, is **bit-equal on 4 of 4 chips** in state, newest conv input and output.

**The row-only SiLU in the whole model, for real** (queue `persist-fuse-m`, with `e4ec85dc6c`; `--fuse-gdn-row-sfpu 2`):
- X = 1 (`full-rowsilu151-20261219T035611Z`): **9.915 ms a step** (9.915, 9.915, 9.915), against 10.215 ms without it, **bit-equal**
  to `full-qsa51c` in all five arrays, 51 of 51, QSA launches 612 of 612. Layer 4 alone 187.1 µs (196.0); handoffs **60.9 µs** (70.7).
  The hub's stamps (layer 4, chip 0): the reads release at 23.5 µs and the last handoff 37.4 µs later, against 24.0 and 46.8. So
  the 9.6 µs the SiLU saves standalone reaches the launch almost whole, and the step gains 0.300 ms over the 36 GDN layers
  (8.3 µs a layer). The run overlapped lanes 2 and 4's mock builds on the host CPU; a repeat without them is queued.

- X = 2 (`full-rowsilu251-20261219T040548Z`): **9.907 ms a step** (9.907, 9.907, 9.908), **bit-equal** in all five arrays, 51 of
  51, QSA launches 612 of 612. Layer 4 alone 193.1 µs, handoffs **58.7 µs** (66.0 without the SiLU); the reads release at 26.3 µs and
  the last handoff 32.4 µs later. With the SiLU, the second core a head saves only 2.2 µs of the hub's wait (4.6 µs without it), and
  a layer launched alone costs 6 µs more at X = 2 (193.1 against 187.1 µs, the extra core ranges), so in the trace the two are within
  8 µs a step. Repeats of both without lane builds on the CPU decide which goes to 8K and A3 (queue `persist-fuse-n`).

**Repeats and the best setting at 8K and through A3** (queue `persist-fuse-n`, no lane builds on the CPU):
- Repeats at 51 tokens: X = 1 **9.914 ms** (`full-rowsilu1r51-20261219T041510Z`), X = 2 **9.907 ms** (`full-rowsilu2r51-20261219T042412Z`),
  both bit-equal in all five arrays and 51 of 51. The first runs (9.915 and 9.907 ms) were not skewed by the lanes' builds. X = 2
  goes on, by 7 µs a step.
- 8K (`full-rowsilu28k-20261219T043315Z`): **10.197 ms a step** (10.197, 10.199, 10.197), against 10.450 ms without the SiLU and
  29.33 ms for the eager body (**2.88x**); **bit-equal on all 1,926 arrays** to `full-fuse8k`; QSA launches 480 of 480. Layer 4 alone
  193.3 µs, handoffs 58.2 µs. The gap to 51 tokens is +0.290 ms, as before.
- A3 (`full-gates-rowsilu2-20261219T050634Z`): **`gates-hybrid.json` byte-identical** to the earlier builds'.

<!-- 25: further results follow here -->


## 26. Milestone: the GDN heads (executive architectural summary, 2026-12-19)

**What was built.** The GDN layers' heads were the largest wait left inside a layer's launch: the route hub waited 70.8 µs a GDN
layer for its twelve heads, in 36 of the 48 layers. Three changes shortened that wait, and four off-chip lanes prepared the next stages:
1. **The head split** (`f4da695096`): each head can run on 2 or 4 cores, each core keeping a slice of the state's value columns, with
   a multicast all-gather of the output so every core runs today's gated norm on the whole head. Bit-equal at every split.
2. **The row-only SiLU** (`634413370d`, `e4ec85dc6c`): the conv's SiLU on the tile's first rows only, since the step's inputs are
   one-row tensors in 32x32 tiles. Bit-equal at 2 SFPU iterations a face; 9.6 µs a head.
3. **A test that a generated block is current** (`e4ec85dc6c`): the fused launch runs a block generated from `gdn_step`'s kernels.
   The first whole-model runs of the SiLU ran a stale block, which this test now catches (BUILDER-NOTES lesson 19).
4. **Off-chip, four lanes as subagents** (merged as new files only, none deployed): the LM head as blocks (lane 1), the serving
   adapter and its design (lane 3), five-row MTP's GDN blocks, rollback and projection (lane 2), and stage 3's hub blocks, layer
   table, id registry and cross-layer weight plan (lane 4). BUILDER-NOTES section 9.5 has each one's findings.

**Results** (262,144 allocated; every row bit-equal to the one above it, A3's gates byte-identical):

| Build | 51 tokens | 8K | Hub's wait for the heads |
|---|---|---|---|
| eager body (today's model code) | | 29.33 ms | |
| every layer one launch (24b, the morning's best) | 10.215 ms | 10.505 ms | 70.8 µs |
| + heads split over 2 cores | 10.159 ms | 10.450 ms | 66.0 µs |
| + row-only SiLU (**best build**) | **9.907 ms** | **10.197 ms** | 58.7 µs |

At 8K the best build is 2.88 times faster than the eager body. The 51-token times repeat to 1 µs (two runs each).

**How it plugs into Flash-Next and tt-metal.**
- **Flash-Next's model code is unchanged.** `ttnn/layer.py` calls the GDN step and the route as before; `GdnRoute` (the schedule)
  captures both and runs them as one `gdn_route` launch, as in 24b. The new behavior is chosen by two harness flags,
  `--fuse-gdn-split X` and `--fuse-gdn-row-sfpu 2`.
- **`gdn_step`, Flash-Next's own fused GDN kernel, is the single source of the head's code.** It gained two compile-time defines,
  `GDN_SPLIT` and `GDN_ROW_SFPU`, both off by default. With both off it compiles to today's code (the same sizes) and is bit-equal
  on the chips, so the standalone `gdn_step` path is unaffected. `b1/tools/gen_gdn_head.py` turns it into the `GdnHead` block, and a
  unit test requires the committed block to be the generator's current output.
- **The fused op `gdn_route`** places 12X head cores in rectangles of idle cores (`head_groups`: greedy, then an exact search over the
  candidate rectangles, because the NoC's gap between columns 6 and 7 splits the grid), adds the gather semaphore (id 15, the last
  free one), and makes the route hub wait for 12X handoffs. Blocks, op and schedule keep their layering (`b1/README.md`).
- **tt-metal**: only public interfaces, as before: `ttnn.generic_op` with a `MeshProgramDescriptor`, B1's `UnifiedKernelDescriptor`,
  and the compute API's `SFPU_UNARY_CALL` with `VectorMode::R` for the row-only SiLU. Production's server runs its own checkout
  (`/data/flash-next`) and was not touched; the 256K server stayed down throughout.

**Reusable for a fused-kernel builder, and what is Flash-Next's own.** Reusable: the generator method with its currency test; the
group placement by exact rectangle search; the group all-gather by loopback multicast and a semaphore; row-limited SFPU work for
one-row decode tensors in tile layout; the per-core semaphore registry (lane 4). Flash-Next's own: that a GDN head's value columns
are independent until the norm, the choice of 2 cores a head, and the DRAM hold (`reads`).

**What did not work, and what is not known.**
- **4 cores a head was slower** (10.530 ms at 51 tokens): the heads got faster standalone, but the step did not. The likely cause is
  the dispatcher sending each extra core range its binary (BUILDER-NOTES lesson 18); not measured.
- **With the SiLU, a second core a head saves only 2.2 µs of the wait**, and a layer launched alone costs 6 µs more at 2 cores. The
  two settings are within 8 µs a step (9.914 and 9.907 ms, each repeated).
- **The hub still waits about 59 µs for the heads in each GDN layer**, about 2.1 ms a step in total (the streamers stream weights
  during part of it). The heads' DRAM reads finish 26 µs into that wait; how much of the rest is compute and how much is the state's
  write-back is not measured inside the launch.
- The traced step is still bound to one position (section 21); the serving lane's design covers that, not yet built.

**Next.**
1. **Row-only reads**: read only the first row of each input tile into buffers zeroed once (design in 25b), aimed at the 26 µs.
2. **Stage 3**, in `b1/STAGE3.md`'s order: the hub blocks' chip probe (bit-equal expected), then the layer table, then one loaded
   program on 2, 4 and 48 layers.
3. **The LM head's chip probe** (lane 1) in a chip slot: about 2.6 ms of the step is outside the layers.
4. **MTP**: lane 2 projects (estimates) that 2 or 3 rows a step would beat one row by about 1.2x per token and that 5 rows only break
   even greedy; production's acceptance at each draft position is the first thing to measure before choosing.


## 27. Toward the optimum (2026-12-19 06:00Z on)

**The goal** (the owner, 2026-12-19 05:59Z): keep working on the kernel until the step is at 99 % of the theoretically optimal speed.
**The working definition**, until lane 5's count replaces the estimates: the theoretical optimum is the DRAM floor, every byte one step
must read or write on the busiest chip at the chips' bandwidth. Two figures will be reported every time: the step against that floor,
and against the practical optimum, the larger of the floor and the serial chain DRAM time cannot hide (the router before the
experts, the cross-chip exchanges, the GDN recurrence, QSA's selection). **99 % of the DRAM floor is very likely out of reach here:**
streaming with compute measured about 460 GB/s of the 512 GB/s peak (section 6, W2), which alone caps a step near 90 % of a floor
taken at peak, and the serial chain per layer is longer than its DRAM time (below). The plan is to measure both floors exactly,
then close the largest gaps, bit-equal throughout.

**Where a GDN layer's time goes today** (layer 4, chip 0, hub stamps of the best build at 51 tokens; µs):

| Phase | µs | Bound by |
|---|---:|---|
| Heads (the GDN step), before the route starts | 58.7 | serial: reads 26, then compute and write-back |
| Output projection ("u out") | 13.0 | 4.2 MB of BF8 a chip: 9 µs at 460 GB/s |
| GR chain: GRD gather, X12, low rank, z gather, block_in | 12.1 | latency, exchanges |
| Router partials, X3, logits, top-k ids | 10.8 | latency |
| Experts: gate/up, h', down | 20.0 | routed experts' DRAM after routing |
| X4, residual write | 5.3 | latency |
| Next layer's GR read (tail X12) | 11.4 | latency, exchange |
| Next layer's fused qkvzab projection | 27.3 | about 11 MB of BF8 a chip: 24 µs at 460 GB/s |
| Launch gap | about 3 | dispatch |

Estimate, not yet measured: a GDN layer reads about 25 MB a chip, about 50 µs at 460 GB/s, spread over 162 µs, so DRAM is busy
about a third of the layer. The time is a serial chain: projection, heads, output projection, routing, experts, next projection.
The levers that follow from it, largest first by this table:
1. **The heads' 58.7 µs.** Their inputs come from the previous launch's projection through DRAM and their state from DRAM, all
   after the launch starts. Inputs pushed into the heads' L1 by the projection's writers, and the state read before it is needed
   (in a loaded program, during the layer before), would leave the compute (about 30 µs).
2. **The next projection's 27.3 µs**, DRAM-bound at the end of the chain. Its weights could stream into the streamers' L1 while the
   heads compute, when DRAM is idle; it then becomes a multiply on resident weights. Limited by the ring (300 BF8 tiles a streamer).
3. **Stage 3's loaded program**: no launch gaps (48 a step), and weights streaming across layer boundaries.

**Stage 3, step 1: the hub blocks on the chips** (`b1/probes/hub_probe.fish`, lane 4's probe, first run):
- At the 24b build (`runs/hubprobe-base-20261219T052435Z`): both the per-variant blocks and the all-variant blocks **bit-equal** to
  today's hub kernels in ids, logits, hidden, final and all 48 layers' residuals over 12 tokens; 432 GDN and 144 QSA launches swapped.
- At the best build, 2 cores a head with the row-only SiLU (`runs/hubprobe-best-20261219T055002Z`): the same, **bit-equal**.
- The probe does not time. A timed run with the all-variant blocks (queue `persist-hubtime`, after the 48-layer timing
  `persist-time48`) gives the runtime branches' cost.

**The hub blocks timed** (`runs/hubtime-all-20261219T062500Z`: the best build at 51 tokens with every launch's hubs replaced by the
all-variant blocks, `hub_probe.py run all ... --time 120`): **9.889 ms a step** (9.890, 9.889, 9.889), against 9.907 ms with
today's hub kernels (three runs), **bit-equal** in all five arrays and 51 of 51; 1,912 GDN and 640 QSA launches swapped. The
runtime branches cost nothing; the 18 µs gained is likely the blocks' running counters (no resets), not measured apart. Layer 4
alone 193.0 µs (193.2), layer 3 224.2 (225.5). So the hub blocks can become the ops' default (stage 3, step 2).

**The 48-layer timing failed at layer 0**, which has no oracle input to be timed alone (`full.py:793`, `layer-1`); the step itself
repeated at 9.907 ms, bit-equal (`runs/full-time48-20261219T061546Z`). Requeued for layers 1 to 47 (`persist-time47`).

**The floors, counted** (lane 5, `persistent/roofline.py` and `ROOFLINE.md`, commit `9a97494fab` on `offchip/roofline`, 19 CPU
tests pass, rechecked by lane 0; every figure marked counted from code and shapes, measured, or estimated):
- **Bytes a step, chip 0 (the busiest, by 0.19 µs):** 1,638.9 MB at 51 tokens, 1,666.8 MB at 8,232. The largest parts: the next
  layers' GDN projections 384.7 MB, routed experts 331.8, GR pairs with router and shared expert 252.2, QSA weights 177.6, the LM
  head 169.1, GDN output projections 156.7, GDN state 56.6, the conv ring 52.2 (50.7 MB of it padding rows and q/k read three times).
- **The DRAM floor:** **3.20 ms** at 512 GB/s (3.26 at 8,232), 3.22 ms at 509, **3.56 ms at 460 GB/s** (the best streaming measured
  with compute), the defensible target. Today's 9.907 ms is **32.3 %** of the 512 GB/s floor and **36.0 %** of the 460 GB/s floor.
- **The practical optimum as built** (each launch at the larger of its DRAM time and its serial chain, estimated): **4.51 ms** (4.62 at
  8,232); every launch class is serial-bound by 20 to 31 µs. Today is **45.5 %** of it. With one loaded program streaming the next
  weights during the chain: 4.15 ms. With matvecs about 5.5 times cheaper (HiFi2 over 110 cores) the chain falls under the stream
  and the optimum is the DRAM floor.
- **Gaps, µs a step at 51 tokens:** GDN heads 1,571 (58.6 µs a launch against an estimated 15); outside the launches 933 (1,369
  derived against 436 estimated; the LM head streams 332 µs at bandwidth); QSA attention 895 (108.5 µs a launch against 33.9); launch
  boundaries 566 (48 x 11.8); GDN router and top-10 225; GDN output projection 216; GR read to X12 199; experts 142; next projection
  108; handoff 91. The first four are 73 % of the total.
- **Found on the way:** `oneshot.proj_plan` deals the 130 projection tiles `n % 40` (`oneshot.py:190`), so DRAM banks 0 and 1 carry
  2,730 and 2,710 tiles a launch against 2,310 (5.4 µs a projection launch when DRAM-bound); dealing them bank by bank costs nothing
  in arithmetic (each output tile stays on one streamer).
- **99 %:** of the DRAM floor at 512 GB/s it is not reachable here (507 GB/s sustained with compute would be needed; 460 is the best
  measured), and the serial chain as built is 129 % of that floor on its own. The working target is the 460 GB/s floor, 3.56 ms,
  2.8 times faster than today: it needs one program, cheaper matvecs and the attention side at its floors together.

**The heads' reads in flight at once** (`973714edd9`, on the main branch; `runs/headreads-20261219T*`): every conv group's reads
issued at item start, each group under its own NoC transaction id (1 to 12), the small tiles and the state under 13; the conv waits
only for its own group. Standalone at X = 2 (8 runs, 768 zones): the reader's item 20.59 to 15.45 µs, the conv 22.74 to 21.30 µs on
the math RISC; bit-equal (state, newest, gated) at X = 1 and 2, and the block probe passes. In the whole model at 51 tokens
(`runs/full-ahead251-20261219T064454Z`): **9.901 ms** (9.901, 9.902, 9.901) against 9.907, bit-equal in all five arrays and 51 of 51;
the hub's wait on the heads 59.4 µs (58.7 before). So the conv was **compute-bound**, not read-bound: the reads were not the
heads' limit, and 25b's "read-bound" reading of the conv's spread was wrong.

**The packed conv** (`0b45c87200` on `offchip/packconv`, 419 CPU tests, compiles on the mock; queued on the chips). The conv's
compute was twelve 32-row tiles with one real row, each through four multiplies, a pack, a copy, the SiLU and a pack: about 1.75 µs a
tile, most of it fixed cost a tile. With `GDN_PACKED` (one row), the reader packs the item's conv inputs into eight tiles, row 2t of
each holding row 0 of that input's tile t (64 B reads of rows 0-1 from faces 0 and 1, so DRAM alignment holds; the odd rows carry
the inputs' row 1 and are never used), the compute runs the conv and SiLU once on one tile, and the writer copies row 2t into row 0
of the q/k/v tile t, whose other rows it zeroes once a launch from the core's zero region. Why it is bitwise on row 0, checked in the
LLK (`llk_math_eltwise_binary.h`): `mul_tiles_bcast_rows` and `mul_tiles` program the same ELWMUL loop (accumulating into DST, the
same fidelity phases), differing only in the instruction's source-B broadcast field; with the tap packed, row 2t of source B is the
row the broadcast would have used. The bf16 pack and the SiLU are per element. Expected: the conv from about 21 µs to 2 to 3, plus
the writer's copy (192 words) and the wait for all 192 reads (about 4 µs of issue). Side effects: the projection, slot and tap
buffers drop from 96 tiles to 8 (176 KB of L1 a head core), and a group's multicast from 96 tiles to 8. Also found: a
generator that counts braces in raw text broke on a `}` in both branches of an `#ifdef` (BUILDER-NOTES lesson 22).

**The 47-layer timing** failed again, at layer 1: `ple_layer_fused` hands a step without a prepared row back to the class's
`_apply_ple`, which calls the hook again (RecursionError; full.py already noted it for the eager form). Fixed in `a320710214` (the
fallback unbinds the hook for its call); requeued after the packed conv.

**Deploy 1 on the main branch** (`95b6c43a5a` cherry-picked onto R after the read-ahead; `runs/full-deploy151-20261219T065553Z`):
the hub blocks as a switch of both fused ops (`--hub-blocks`: `program(hub_blocks=True)`; stage3_hubs's builders now wrappers, so
one program builder an op) and the projection's 130 tiles dealt bank by bank. **9.886 ms** a step (9.885, 9.886, 9.886), bit-equal
in all five arrays and 51 of 51; 400 CPU tests. Layer 4 alone 193.2 µs, layer 3 224.5, the hub's wait on the GDN heads 58.3 µs. The
best build is now `... --fuse-gdn-row-sfpu 2 --hub-blocks --allocated-context 262144` (8K and A3 not yet rerun on it).

**A question for the matvecs** (probe queued, `tmp/fidelity_probe.py`): every streamer matmul runs at HiFi4 (`oneshot.py:215`,
and the fused attention kernel insists on it). HiFi4's two extra passes multiply the low mantissa bits of one operand; if a bf8 or
bfp4 weight has none there, HiFi2 (or LoFi) gives the same bits at half (or a quarter of) the passes. The probe multiplies a bf16
activation by bf8, bfp4 and bf16 weights at LoFi, HiFi2, HiFi3 and HiFi4 with ttnn.matmul (the streamers' operand order:
activation in0, weights in1) and compares the outputs bit for bit. If HiFi2 is bitwise for bf8 and bfp4, the GDN routes (and the
QSA routes, if bf16 x bf16 also is) can drop to it; lane 5 puts the matvecs at most of the serial chain.

**The packed conv on the chips** (`runs/packconv-20261219T070523Z`, gdn_step standalone, the phase timer, eight runs; today's tree
unpacked against the worktree packed, the row-only SiLU in both): state, newest and gated **bit-equal** at X = 1 and 2, and the block
against today's gdn_step bit-equal at X = 1 and 2 (`GDNPROBE3 PASS`). Cherry-picked onto the main branch (`43e1400c80` with the
roofline fix `b2204b55c0`); 419 CPU tests.

| X = 2, median µs | Today | Packed |
|---|---:|---:|
| Reader item | 15.40 | 12.68 |
| Unpacker: wait for the conv inputs / the conv | 6.69 / 9.37 | 9.05 / **0.93** |
| Math RISC: the conv (its wait included) | 21.22 | 16.29 |
| Math RISC: l2 norms | 7.73 | 9.88 |
| Writer item (the head's whole step) | 56.62 | **52.21** |

The conv's own work fell from 9.4 µs to 0.9 µs on the unpacker, so the conv now waits on its inputs: the reader's set-up (4.9 µs:
the norm weights' read and barrier, then 2,048 one-at-a-time stores of the reduce scalers) comes before any of the item's reads.
The l2 norms gained 2.2 µs because they now include the writer's copy of the packed rows into the twelve q, k, v tiles. Net, the
head's step is 4.4 µs shorter at X = 2. Next (committed in `wt/setup`, queued): the set-up off the conv's path.

**The packed conv in the whole step** (`full-packed51-20261219T070708Z`, the best build with `--hub-blocks --fuse-gdn-packed`):
**9.692 ms a step** (9.693, 9.692, 9.692), against 9.886; bit-equal in all five arrays and 51 of 51. Layer 4 alone 187.6 µs (from
193.2), its heads' handoffs at 53.4 µs (from 58.3).

**The fidelity probe** (`tmp/fidelity_probe.py`, 07:16Z; ttnn.matmul of a bf16 activation [32 x 2560] by [2560 x 512] weights, fp32
DST and output, each fidelity against HiFi4 bit for bit, every row random and one row):

| Weights | LoFi | HiFi2 | HiFi3 |
|---|---|---|---|
| bf8 | different (max 0.22) | different (0.042) | different (8.3e-4; 65,496 of 65,536 elements) |
| **bfp4** | different (0.041) | different (0.041) | **bit-equal** (all 65,536, both activations) |
| bf16 | different (0.25) | different (0.042) | different (9.0e-4) |

A bfp4 mantissa leaves the fourth fidelity phase's product zero, so the experts' matmuls (bfp4 weights, most of a streamer's
compute) can run at HiFi3 with HiFi4's bits. Nothing else can drop below HiFi4 bit for bit: the fixed weights are bf8. Committed
in `wt/hifi3` (`68324bd7cf`, `--expert-fidelity HiFi3`, off by default), queued: a whole-step run against `full-qsa51c` decides it.
The roofline's HiFi2 rows (section 5) are not reachable bit for bit.

**The row-only SFPU steps on the chips** (`runs/rowops-*`, gdn_step standalone, today's tree unpacked against the worktree packed
with the row ops): state, newest and gated **bit-equal** at X = 1 and 2, `GDNPROBE3 PASS`, 419 tests; on the main branch as
`737451ce6b`.

| X = 2, median µs (math RISC) | Today | Packed | Packed + row ops |
|---|---:|---:|---:|
| Conv (its wait included) | 21.25 | 16.29 | 16.20 |
| l2 norms | 7.73 | 9.88 | 6.96 |
| Gates | 6.23 | 6.26 | 5.14 |
| Recurrence | 9.18 | 9.05 | 8.93 |
| Gated norm | 11.23 | 11.46 | **5.36** |
| Writer item (the head's step) | 56.63 | 52.21 | **41.91** |

The 51-token run with `--fuse-gdn-row-ops` is in the queue now.

**Queued behind it, each bitwise by construction and checked the same way (phases, block probe, whole step):**
- `wt/setup` `5497e99d8d`: the reader's set-up off the conv's path. `fill_words` stores eight words an iteration; the norm weights
  are read with the first item's small tiles; the reduce scalers are filled after the conv inputs are pushed, and the compute waits
  for them before the l2 norms instead of at its start.
- `wt/batch` `255d3605a5`: the norms four tiles to a DST acquire (the l2 norms' squares, broadcasts and fp32 copies; the gated
  norm's squares, both broadcasts, sigmoids and, two to an acquire, its products). Fifteen DST round trips a norm become six.
- `wt/hifi3` `68324bd7cf`: above.

**Results of the queue** (each against `full-qsa51c`: hidden, final, every layer's residual, ids and logits **bit-equal**, 51 of 51):

| Run | What it adds | ms a step | Layer 4 alone (µs) | Layer 3 alone (µs) |
|---|---|---:|---:|---:|
| `full-rowops51-20261219T071923Z` | the row-only SFPU steps | 9.316 | 177.0 | 224.4 |
| `full-setup51-20261219T073208Z` | the reader's set-up off the conv's path (`8af8bc6f23`) | 9.141 | 172.1 | 224.5 |
| `full-batch51-20261219T074503Z` | the norms four tiles to a DST acquire (`9c4119478e`) | 9.146 | 172.3 | 224.5 |
| `full-hifi351-20261219T075559Z` | the experts at HiFi3 (`--expert-fidelity HiFi3`) | 9.107 | 171.2 | 224.1 |
| `full-taps51-20261219T080818Z` | the conv taps packed at load (`--fuse-gdn-packed-taps`, `9b91749f0d`) | **8.973** | 167.5 | 223.7 |
| `full-allkept51-20261219T083943Z` | QSA's selection rounds skipped when every block is kept (`5324b7a399`) | **8.549** | 167.5 | 188.5 |
| `full-gates51-20261219T085236Z` | the heads' gates before the conv (`10a86d77e1`) | **8.532** | 167.1 | 188.4 |

- **The set-up change** (phases, X = 2): the writer's item 41.93 to 37.11 µs, the conv 16.23 to 11.17 µs on the math RISC, the
  set-up zone (4.91 µs) gone; X = 1 likewise (47.80 to 42.95). On the main branch as `8af8bc6f23`.
- **The norms batched** changed nothing measurable in the step (9.146 against 9.141): fewer DST round trips, but the norms were not
  what the heads waited on. It stays (bitwise, on the main branch as `9c4119478e`).
- **HiFi3 for the experts** saves 39 µs a step bit for bit (the fourth fidelity phase multiplies a bfp4 mantissa's zero bits).

**The gap at 9.146 ms** (`roofline.py gap` on `full-batch51`, µs a step, measured minus floor): outside the launches 968 (1,404
against 436, today's LM head most of it); the QSA attention 889 (108 µs a launch against 34); the GDN heads 869 (39 µs a launch
against 15); launch boundaries 566 (48 x 11.8); then the GDN experts 190, router and top-10 160, the GR reads 153 and 151, the
next projection 135, the output projection 102, the handoff 93. Section 24c's pairs showed that inside a traced step a removed
boundary buys little, so the 566 is not all recoverable by stage 3 alone; its gain is the weights streaming across layers.

**The LM head op against today's head** (`tmp/lm_probe.out`, lane 1's op, 12 launches, PASS): today's head 785 to 822 µs host a call;
the op 557 to 606 µs host, its hub stamps at DONE after about 360 µs. Its logits are **not** bit-equal to today's (16 to 32 % of the
values equal, max |difference| 0.125 to 0.25), because it sums K = 0..79 in one fp32 order while today's sums in DRAM-sharded
blocks of two at HiFi2. Against float64 it is **closer** than today's head (relative rms 3.4e-3 to 5.3e-3, against 8.4e-3 to
1.05e-2), and on row 0 it picks the token float64 picks (20438) where today's head picks 220. Token and candidate rows match the
reference, and the chips agree. Adopting it is a decision for the owner (the accuracy gates instead of bit-equality); the whole-step
run with `--lm-head logits` is in the queue (`persist-lmheadq`).

**The QSA attention without the selection's rounds when every block is kept** (`5e1b95c387` on `offchip/allkept`, queued as
`persist-allkeptq`). At 8K the four rounds cost 37.9 µs of a launch (section 23: 10.0, 9.4, 9.3, 9.2), each about 4 µs on the chip
and 4.5 µs of exchange. When the scored slots, 32 a key tile row over ceil(complete / 32) rows with the padding, are at most K = 512,
the rounds always end at key 0 with every slot kept. The hub now checks that from the step's position (`qc_all_kept`): it multicasts
key 0 with unlimited quotas and raises GO straight to the emit, NCRISC passes over the rounds' four exchanges by the same rule on
every chip, and a streamer that meets GO at the emit at a round's start leaves its rounds. The emit keeps every complete block in
each core's order, the rounds' lists, so the step is bitwise today's. It applies up to 2,047 tokens; longer contexts run the rounds.
Expected: about 36 µs a QSA launch, 0.4 ms a step at 51 tokens; nothing at 8K. `qstep.all_kept` is the host's copy, tested against
`select.host_select` on positions both sides of the limit. Built on the mock (both hubs, today's kernel and the block; today's
streamer in qstep).

**The GDN heads' gates before the conv** (`51c7755101` on `offchip/gates`, queued as `persist-gatesq`). The math RISC waits about
8.6 µs for the conv's inputs, then runs the conv, the l2 norms, the gates (5.1 µs), the recurrence and the gated norm in turn. The
gates need only the a/b tiles and the head's dt_bias / neg_exp_A tiles, which the reader read last with the state. With
`GDN_GATES_FIRST` every core reads those four tiles first under their own transaction id and pushes them as soon as they land, and
the compute runs the gates before it waits for the conv's inputs. The sender's multicast leaves them out (a receiver's copy is its
own, already edited). Bitwise by construction; expected up to 5 µs a GDN layer, about 0.18 ms a step. Built on the mock (X = 1
standalone, X = 1 and 2 in gdn_route's head kernel); 420 CPU tests.

**The packed taps on the chips** (`persist-tapsq`): the phases and the block probe bit-equal at X = 1 and 2; on the main branch as
`9b91749f0d`; the whole step 9.107 to **8.973 ms** (8.979, 8.973, 8.972), all five outputs bit-equal, 51 of 51. Layer 4 alone 171.2 to
167.5 µs. The hub still waits 3.1 µs between the heads' handoffs and its step's start on a GDN layer (1.2 µs on a QSA layer).

**The GDN heads write their gated rows into the route hub's slot** (`5cd3a103e1` on `offchip/outhub`, on top of the gates; queued as
`persist-outhubq`). Those 3.1 µs are the hub reading row 0 of the 48 gated tiles from DRAM, 96 reads of 32 bytes, into its X3 slot
after the handoffs. With `GDN_OUT_HUB` the heads' writer also writes the two half rows of each gated tile it owns straight into the
hub's X3 slot for its chip (the hub's NoC x, y and the slot address are the writer's runtime words 2 to 4), before the tile's DRAM
write. The handoff signal already waits for every write the writer issued, so when the hub's count is in, the slot is full; the hub
skips its reads when the step's gated-tensor argument is 0, which `OneShot.pieces(attn_in_l1=True)` sets for a one-step GDN launch.
The bytes are the ones the hub read before, and the DRAM write stays. Expected about 3 µs a GDN layer, 0.1 ms a step. Checked
off-chip: 420 CPU tests; the head block with `QWEN38_GDN_OUT_HUB=1` builds at X = 1 and 2 and every hub variant builds (mock).
On the chips the queue first runs the block probe, which now also checks, on every chip, that exactly one slot of an L1 buffer on
the hub core holds the gated row bit for bit and the rest is untouched; then the whole step.

**Why the heads wait 8.5 µs for the conv's inputs** (estimate, being measured): the sender core's reader issues about 100 reads an
item before the conv can start: 4 packed tap tiles and, for each of 12 input tiles, rows 0 and 1 of faces 0 and 1 of the projection
and the three older ring slots (96 reads of 64 bytes). At an estimated 40 to 75 ns to issue one read on one RISC (the bank's address
from the accessor, then the NoC command buffer's registers), that is 4 to 7 µs of issue before DRAM's own latency. If the zones
(`persist-rzonesq`, measurement only, `wt/rzones`) confirm it, two levers follow: keep the conv ring packed (each older slot one
2 KB tile a head instead of 24 reads; the newest-slot write one tile instead of 24), or split the reads between NCRISC and the
idle BRISC on the other NoC.

**The LM head op in the whole step** (`persist-lmheadq`, `runs/full-lmhead51-20261219T082845Z`, `--lm-head logits` on the taps build):
**8.783 ms a step** against 8.973, 190 µs less. Hidden, final and every layer's residual bit-equal (the head is last); the logits are
not (max |difference| 0.25), and the top-1 token agrees with today's head on 49 of 51 rows. On the two rows where they disagree
(`tmp/head_f64.py`: float64 logits from the run's own hidden rows and the checkpoint's `lm_head.weight`), **the op picks float64's
token and today's head does not**: row 0, float64 20438 (margin 0.177 over 220), today 220, the op 20438; row 16, float64 7397 (margin
0.094 over 855), today 855, the op 7397. Relative rms against float64 on rows 0, 10, 16, 25, 50: today 1.02e-2 to 1.31e-2, the op
7.4e-3 to 1.20e-2. Adopting it stays the owner's decision (it ends bit-equality of the logits with today's model).

**QSA's all-kept path** (`persist-allkeptq`, `runs/full-allkept51-20261219T083943Z`, `5324b7a399`; the taps build's flags): **8.549 ms
a step** (8.550, 8.549, 8.548) against 8.973, 424 µs less; all five arrays **bit-equal** and 51 of 51; 612 of 612 QSA launches
consistent, none with a block outside float64's selection. The QSA launch's median in the checks 92.3 µs (125.7 before). Layer 3 alone
188.5 µs (223.7), layer 47 154.1 (189.5): the hub's wait for the attention fell from 109 to 73.4 µs. When the scored slots are at most the 512
the selection keeps (up to 2,047 tokens, 512 complete blocks of four), the four radix rounds can only keep every slot, so the hub
skips them and the emit keeps every complete block in each core's order, the rounds' own lists. Longer contexts run the rounds as
before, so they gain nothing from this.

**The gates first** (`persist-gatesq`, `runs/gatesq-20261219T*` and `runs/full-gates51-20261219T085236Z`, `10a86d77e1`): standalone
at X = 2 the writer's item fell from 36.6 to 33.5 µs (the math RISC's wait for the conv's inputs from 7.9 to 4.9 µs, the gates' 5.4 µs
moved into it), the outputs bit-equal at X = 1 and 2, and the block probe PASS. In the whole step: **8.532 ms** (8.549 before), all five
arrays **bit-equal**, 51 of 51; the hub's wait for the heads 34.0 µs (34.4). The standalone gain mostly did not carry: inside the
fused launch the conv's inputs are mostly in L1 before the compute starts (the heads' reads are done 9.7 µs after the hub's start,
during the heads' own set-up), so the gates had little wait to fill. Levers that remove work from the heads' compute, rather than
move it, should carry over in full.

**Two levers on the heads' l2 norms, built off-chip and queued** (6.8 µs of an item on the math RISC at X = 2, both norms):
- *Paired* (`72ae408d8d` on `offchip/normpair`, `--fuse-gdn-norms-paired`, `persist-pairq`): each of the six norm steps (squares, row
  sum, + eps, rsqrt, product, copy to fp32) runs for q and k before the next, so the three compute threads drain between dependent
  steps 6 times an item instead of 12. Same operations on every tile in the same order: bitwise by construction.
- *Roundings in DST* (`b73b7d84c7` on `offchip/normrne`, on the paired norms, `--fuse-gdn-norms-rne`, `persist-rneq`): today's norm
  rounds to bf16 between steps by a pack to a bf16 buffer and an unpack. The SFPU rounds rows 0 to 3 in DST to nearest even instead
  (`float32_to_bf16_rne`, the packer's own rounding with stochastic rounding off), so the row sum, eps and rsqrt are one step and the
  product is packed straight to fp32: 3 dependent steps instead of 6. Bitwise only if the packer rounds to nearest even here; the
  block probe decides.
Both compile on the mock at X = 1 and 2 with every other head switch, and 420 CPU tests pass on each lane.

**The launch ring** (`persist-tail2q`, measurement lane `wt/tail2` `8cd4c1a427`, never for the main branch; `runs/full-tail51-
20261219T090254Z`, 8.550 ms, bit-equal): chip 0's route hub records each launch's start and end (BRISC, its ONESHOT path's end) in a
ring of 64. Over one step (µs, the pattern repeats every four layers):

| After layer | Its window | Gap to the next launch | The next launch |
|---|---|---|---|
| 4k (GDN, tail + projection) | 139 | **1.7** | layer 4k+1, the **same program** |
| 4k+1 (GDN, tail + projection) | 137.5 | 17.8 | layer 4k+2, GDN without the projection: another program |
| 4k+2 (GDN, tail) | 118 | 15.9 | layer 4k+3, QSA: another program |
| 4k+3 (QSA, tail + projection) | 168.5 | 17.9 | layer 4k+4, GDN: another program |
| 47 (QSA, last) | 135 | 801 | outside: the mixer, the LM head, the next token's embedding, layer 0's reads and projection |
| 0 (GDN, no tail) | 111 | 417 | outside: PLE, layer 1's reads and projection |

A boundary costs 1.7 µs when the same program is launched again and 16 to 18 µs when it changes. The reason is in tt-metal's trace
allocator (`impl/dispatch/simple_trace_allocator.cpp`): a program's kernel binaries stay in the workers' kernel-config ring (70,656
bytes on Tensix) keyed by program id, and a launch whose binaries are still resident sends none (`send_binary = false`). A route
program's largest per-core binary is about 64 KB (the route hub), so only one program is ever resident, and every change of program
resets the ring, waits for the previous launch to finish and sends the new binaries. The 47 in-step boundaries are 11 x 1.7 + 12 x
17.8 + 12 x 15.9 + 12 x 17.9 = about 640 µs; with one program for every layer launch they would be about 47 x 1.7 = 80 µs.
**About 560 µs a step, bitwise by construction.** This corrects BUILDER-NOTES lesson 6: pairing two GDN layers into one launch saved
nothing because it removed a boundary that was already a same-program one (4k and 4k+1).

The step's outside work: 801 + 417 = 1,218 µs measured against 436 practical (the gap report's 1,418 was derived with the 566 µs
boundary estimate). Each of today's ops there is its own program, so each pays a program change too.

**The tail's stamps** (layer 4, µs after the step's start, which is 38 µs after the hub's start): MoE done (X4) 59.0, residual
written 59.9, its DRAM writes acknowledged 65.2, the tail's GR sums in 67.1, X12 72.1, low rank 74.0, block_in 77.7, block_in in DRAM
79.1, exchanged 81.6, projection GO 83.9, projection written 98.4. The 5.2 µs between "residual written" and "acknowledged" are the
hub's BRISC writing row 0 of the residual's 80 tiles to DRAM (160 writes of 32 B) and a full write barrier. Nothing later in the
launch reads that tensor (the next launch reads the hub's own L1 copy; the host, the PLE and the mixer read the DRAM copy only after
layers 0 and 47 and when observing), so the writes could be skipped on the other 45 layers, or at least not waited for: up to
about 200 µs a step. Not built yet.

**The reader's zones** (`persist-rzonesq`, `runs/rzonesq-20261219T092504Z`, X = 2, the gates-first build, medians): the reader issues
its reads for 4.00 µs (`r_issue`) of a 10.3 µs item; on the math RISC the gates 9.34 µs (they wait for their inputs first), the conv
1.94, the norms 6.75, the recurrence 9.38, the gated norm 6.49; the writer's item 32.6 µs. Lesson 28's count-the-issues hypothesis
holds: the issue time is the reads' count, not their bytes.

**The gated rows rerun**: `outhub51` stopped at its first GDN layer with "the writer's args name a chip's hub slot":
`gdn_route/op.py`'s program() called `head_part` once before its per-chip loop without writer args, which out_hub refuses. The block
probe had passed (bit-equal at X = 1 and 2, and on every chip exactly the right slot written) because it passes a chip's writer
itself. Fixed on the main branch (`50c600fcb0`, 421 tests); `persist-outhubq2` reruns the 51 tokens.

**The four head levers as one stack.** The stateful reads, the paired norms, their roundings in DST and the merged recurrence were
each built on the lane before it, and the queues cherry-picked them one at a time onto a main branch that lacked the earlier lanes:
the paired norms then conflicted with the gated rows' commit in the shared plumbing, and the two after it had nothing to build on.
The stateful reads' own phase run failed in the device profiler ("source location hashes are colliding": the 16-bit hash of a zone's
name, file and line collided for that worktree's path), not in the kernel. All four now sit on the main branch's head as
`offchip/stack` (`0315dc2f26`, `6b97f9fff8`, `1340564b79`, `f8ccff0b3e`; they apply cleanly in that order, the generated block equals
the generator's output, 421 tests pass, the block probe builds on the mock at X = 1 and 2 with every switch). `persist-stackq` probes
them on the chips with every switch, keeps the largest set that is bit-equal, and runs the 51 tokens with it.

**The gated rows in the whole step** (`persist-outhubq2`, `runs/full-outhub51-*`, `50c600fcb0`): **8.432 ms a step**, all five arrays
**bit-equal**, 51 of 51 (8.532 before). Layers alone: 4 at 164.3 µs, 3 at 188.4, 44 at 164.6, 47 at 154.2.

**The head-levers stack on the chips** (`persist-stackq`, `runs/stackq-20261219T094047Z`). The block probe at X = 1 and 2:
- every set with the paired norms is **not** bit-equal: with the fast reads, the state differs by up to 0.43 and the output by
  1.6 (a real bug in `6b97f9fff8`, not yet found); with their roundings in DST, by 9.9e-4 and 3.9e-3;
- the fast reads with the merged recurrence are bit-equal (state, newest and output on 4 of 4 chips at X = 1 and 2; the gated
  rows in the right hub slot), so those two were kept.
The phases at X = 2 barely moved: the reader's item 10.40 to 10.29 µs, the recurrence on the math RISC 9.38 µs in both. So the
merged recurrence did not shorten its zone, and neither lever is expected to change the step by much.

**The stack's 51-token run failed twice before it ran**:
- *The fast reads refused the decode step's projection*: they took every conv input's DRAM bank offsets from the projection,
  which the decode step keeps in L1 (the probe had put it in DRAM). Fixed in `744368807a`: the projection is read through its
  own accessor and the bank offsets come from the first older slot. The probe with the projection in L1 (`gdn_probe4.py`,
  `PROBE_PROJ_L1=1`) is bit-equal at X = 1 and 2 on all four chips.
- *Stage A's refactor broke the route hub's arguments*: `OneShot.pieces` named each streamer's unit counts `counts`, the name of
  the hub's DONE counts built before the loop, so every rank's hub got a streamer's counts. With `--fuse-gdn-out-hub` an
  assertion caught it at the first GDN launch; without it the hub would have waited on the wrong counts. Stage A's CPU test
  decoded the streamers' arguments but not the hub's. Fixed in `847a795e7c`, with a test that `pieces` assigns the name once.
  Stage A's own run (`persist-onegdnq`) was already loading with the bug and fails the same way.

**The 47-layer timing failed a third time** (`persist-time47c`), at layer 1: the per-layer harness hands the launch a residual tensor
that has been freed. The step itself repeated at **8.434 ms**. Earlier attempts failed at layer 0 (no oracle input), on layer 1's
PLE token, and on a recursion in the eager PLE path. Timing layers 4, 3, 44 and 47 works and covers every launch kind, so the
all-layer timing is dropped.

**Stage B: every layer's launch as one program** (`edcc7bd883`, on the main branch; `--one-program`; BUILDER-NOTES 3.13). A QSA and a
GDN layer's launch become one program, `b1/fused_ops/layer_route`: one streamer kernel that runs `QsaStreamer` only on a QSA layer,
head and QSA hub kernels that return at once on the other kind, and the route hub with every variant built in. `RouteStreamer`
gets an `rt_variant` mode, whose phase choices come from runtime words. `OneShot.pieces(uniform="all")` lays out every kind's
arguments one way, and `op.Union` pads each core's arguments to one count. Every launch's program is fingerprinted the way the
program cache hashes it; the run reports how many distinct programs the layers built (one is the aim, more than four is refused).
432 CPU tests pass; the kernels build on the mock. Expected: about 560 µs a step against today's launches, about 370 µs more than
stage A.

**The tail layers leave the residual's DRAM copy alone** (`9d459e5e9b`, on the main branch; `--skip-rout`). The route hub already
skips the residual's DRAM write when its address argument is 0. With the switch, a one-step launch with a tail step (layers 1 to
46) passes 0, so the hub no longer writes 160 rows of 32 B and waits for them on the critical path. The decode still writes every
layer's residual while observing; the timed step never writes for layers 1 to 46. Expected: up to about 5 µs a launch, about
0.2 ms a step. Its 51-token run goes without `--observe`, so four arrays are compared (no per-layer residuals).

**A one-step device profile** (`wt/stepprof2`, measurement only; `full.py --profile-step`, `persistent/stepprof.py`). After the timed
step it runs one untraced step under a ttnn graph capture (for the op names) and one replay of its trace, reading the device
profiler after each part. Then it lists every program chip 0 ran, in time order: cores, start, duration and the gap before it.
This splits the work outside the launches (801 + 417 µs a step against 436 practical) op by op.

**The head-levers stack in the whole step** (`persist-stackcq`, `runs/full-stack51c-20261219T102359Z`, the fast reads with the
projection in L1 and the merged recurrence, on the fixed branch): **8.336 ms a step** (8.337, 8.336, 8.336) against 8.432, all five
arrays **bit-equal**, 51 of 51. Layers alone: 4 at 161.5 µs (164.3 before), 3 at 188.4, 44 at 161.9, 47 at 154.1; the hub's wait for
the GDN heads' handoffs 31.6 µs (about 34 before). So the two levers that barely moved the standalone phases still took 2.7 µs off
each GDN layer in the whole step (96 µs a step). The program cache holds 172 programs after the timed step.

**Stage B on the chips** (`persist-oneprogq`, `runs/full-oneprog51-20261219T103458Z`, `--one-program` on the stack's flags):
**7.784 ms a step** (7.787, 7.783, 7.784) against 8.336, all five arrays **bit-equal**, 51 of 51. `layer_route` built **one**
distinct program over all 2,544 launches, so every boundary is now the 1.7 µs same-program kind; the 552 µs gain matches the
estimate (about 560). The layers timed alone got slower (4: 170.1 µs against 161.5; 3: 200.0 against 188.4; 44: 167.2 against
161.9; 47: 167.4 against 154.1), and at 36 x 8 + 12 x 12 µs that would cost about 430 µs a step, which the step does not show: the
alone timings repeat one layer, so they do not overlap a launch's dispatch with the previous launch the way the step does. Read
the step's own time, not the sum of the layers alone. The QSA hub's phases (chip 0, the median of the 12 QSA launches at position
50, µs): input exchanged and projection rows in 20.9; norms, rotations, exchanges, appends 10.5; scores in 2.8; the four rounds
0.1; lists in 2.2, exchanged 1.0, out 2.3; partial sums in 12.2; gated out 3.7; gated exchanged and out 8.6; projection rows in
5.4; attention output out 2.1. Total 73.8, the handoff wait the layer timing shows (73.5).

**The paired norms' bug, found.** The paired l2 norms reserved 2 HT pages of CB_SQ and CB_UNIT and 2 pages of CB_STAT at once
(`split_cbs` doubled the first two). Those buffers are shared: the gated norm takes HT pages of CB_SQ (as CB_NRMW) and CB_UNIT
(CB_NRM) an item, and `gate_scalars` one page of CB_STAT. From a core's second item on, a reservation therefore started mid-buffer,
and the packer and unpacker address a reservation's tiles from its first page without wrapping: k's products ran past CB_UNIT's
end into CB_QROW's pages, and q's copy into CB_QROW then overwrote them. That is the 0.43 state error. The roundings-in-DST variant
overran CB_SQ and CB_STAT the same way, but into pages nothing live held, which is why it showed only rounding-size differences
(9.9e-4): those are its own question (whether the packer rounds to nearest even). Fixed in `663436517b` (`offchip/normfix`):
every reservation, wait and pop in both variants is one norm's HT tiles or one statistic's page, the sizes every other user of
these buffers takes. Same operations in the same order. 432 tests pass; the block probe builds on the mock at X = 1 and 2 for both.
`persist-normfixq` probes both on the chips after `persist-split4q` and runs the 51 tokens with whichever passes.

**The residual skip on the chips** (`persist-routskipq`, `runs/full-routskip51-20261219T104557Z`, `--skip-rout` on stage B's
flags, without `--observe`): **7.559 ms a step** (7.559, 7.559, 7.559) against 7.784, bit-equal in final, hidden, ids and logits
(the per-layer residuals are not recorded without `--observe`), 51 of 51. 225 µs a step, about the 200 estimated. In the hub
stamps the tail's X12 phase fell from 12.4 to 7.8 µs a GDN layer: the residual's DRAM write was on that phase's path. That is
42.3 % of the 512 GB/s DRAM floor and 59.7 % of the practical optimum as built.

**Where a GDN layer's time goes now** (layer 4, chip 0, hub stamps of the 7.559 build; µs): heads 31.5 (their reads done at 9.5);
u out 14.3; the MLP GR read 10.7 (GRD 2.4, X12 1.9, low rank 2.6, z 2.3, block out 1.5); router 12.3 (router in 1.8, X3 3.6,
logits 2.4, ids out 4.5); experts 19.4 (gate and up 12.1, h' 3.4, y 3.9); X4 and residual 3.9; the tail's X12 7.8; the rest of the
tail read and the next projection 25.9. 125.8 µs from the hub's start. The fixed-weight plan (`fplan.py` on `offchip/fidmeas`): a
streamer holds 105 tiles of GR, router and shared-expert weights, 240 or 320 of the next projection (the busiest ten streamers have
4 of its 130 units of 80 tiles) and about 100 of the output projection, against a 300-tile ring that streams ahead as the compute
frees it. So the projection is mostly in L1 when its activation arrives, and its 25.9 µs is the rest of the tail read (about 6 µs)
plus 16.0 µs of HiFi4 compute on the busiest streamer (ROOFLINE.md row 9), not DRAM. The route's phases sit near their HiFi4
compute floors; the bit-equal lever left in them is **more cores per matvec** (each output tile still one core's whole product, so
the arithmetic is unchanged): 80 streamers instead of 40 would halve the matvec compute in u out, the GR reads, the router, the
experts and the projection, an estimated 20 µs a GDN layer and 15 a QSA layer, about 0.9 ms a step. A GDN launch uses 65 of the
110 cores (40 streamers, 24 head cores, the hub), so 80 streamers fit beside the heads at X = 2. Lower fidelity would do the
same without new cores but changes the bits (HiFi4 is exact for bf16 x bf8 products; HiFi3 drops a nonzero partial product).

**The step's programs, profiled** (`persist-stepprofq`, measurement lane `wt/stepprof2` `8a2d83fa1c`, the 7.559 build's flags
under `TT_METAL_DEVICE_PROFILER=1`; `runs/full-stepprof51-20261219T105529Z`). The per-part copies came out empty because the
profiler writes its log only when the device closes; the whole log (1.2 GB) parsed in 7 s with `tmp/profparse.py`, which groups
chip 0's firmware zones by (run id, trace id, replay counter) and lists the last trace's replay. One traced step is **120
programs, 7,541 µs** from the first start to the last end, matched in order to the untraced step's 119 device operations (ttnn
graph capture, `devops.txt`):

| Programs | What | µs |
|---|---|---:|
| 0-5 | the embedding's clone; layer 0's GDN pieces (18 and 24 cores), all-gather, a 110-core matmul, sharded-to-interleaved | 128.6 |
| 6 | layer 0's route launch | 112.8 |
| 7-25 | **the PLE** at layer 1's input: clone, permute, tilize (1 core, 25.5), all-gather (34.8), matmuls on 80 and 20 cores (62.6, 36.1), then 13 one- and two-core programs | **273** |
| 26-31 | layer 1's GDN pieces, as for layer 0 | 139 |
| 32-78 | **the 47 fused launches, layers 1 to 47** (66 cores each), 131.9 µs on average | 6,197 |
| 79-102 | the final mixer and norm: about 23 small programs | 111 |
| 103-119 | **the LM head**: interleaved-to-sharded, eight 110-core matmuls of about 66 µs, each with a sharded-to-interleaved, and a 110-core concat (23.8) | **577** |

So 1,344 µs a step (17.8 %) is outside the fused launches. The LM head streams 169 MB a chip at about 293 GB/s (330 µs at 512).
The PLE reads layer 0's output (`ttnn/layer.py:837-880`: its delta is added to the residual before layer 1's GR read), so it is on
the serial path; fused into one program it would be its matmul's DRAM time plus a few exchanges. Layers 0 and 1 cost 128.6 +
112.8 and 139 + 144.7 µs against about 127 for a fused GDN layer, because the PLE keeps layer 1 out of the chain (layer 0's launch
cannot compute layer 1's projection without the PLE's delta). Ranked, the bitwise levers outside the launches: the PLE as one
program (about 190 µs), layers 0 and 1 in the chain once the PLE is (about 260), the LM head at bandwidth with today's arithmetic
(about 200; the lane-1 op is not bit-equal), the final mixer as one program (about 80).

**The LoFi timing run** (`persist-fidmeasq`, `wt/fidmeas` `62f869e0d2`, measurement only; the 7.559 build's flags with every
fixed-weight matmul of every launch kind at LoFi, `runs/full-fidlofi51-20261219T112642Z`): **7.328 ms a step** against 7.559, 231 µs
less for a quarter of the fixed weights' compute. Layer 4 (layer 44) phases against the HiFi4 build, µs: u out 12.2 (14.4) against
14.3; GRD in 2.0 against 2.4; router in 1.5 to 1.6 against 1.8; the next projection 23.3 (22.6) against 25.9; the rest within 0.5.
**So the route's matvecs are not at their HiFi4 compute floors, and the case for 80 streamers made above does not hold:** the
projection phase, which had 16 µs of HiFi4 compute on its busiest streamer, lost 3 µs. Its 23 to 26 µs is close to one bank's time for
the whole projection (130 units x 80 tiles x 1,088 bytes over 8 banks, 1.41 MB a bank, 22 µs at 64 GB/s), so the projection's weights
mostly arrive during its phase, though a 300-tile ring ahead of 205 to 245 tiles of route weights should hold most of them by then.
Why it does not is the next question. Suspects: the stream's own rate (one 10-tile chunk in flight a streamer, `--f-depth 1`, and
one while the experts stream, `f_depth_w`), and `--fuse-gdn-hold reads`, which starts the fixed weights only once the heads are in.
Queued: `persist-fdepthq`, the 7.477 build at `--f-depth` 2 and 3 (read scheduling only, so the bits stay).

**The paired norms, fixed, on the chips** (`persist-normfixq`): the block probe passed at X = 1 and 2 for the paired norms (state,
newest and gated bit-equal, `GDNPROBE3 PASS`) and failed for the roundings in DST (`--fuse-gdn-norms-rne`, a rounding question, left
off). Cherry-picked onto the main branch as `cb5327ae02` (432 tests), then the 51 tokens with the 7.559 build's flags and
`--fuse-gdn-norms-paired` (`runs/full-normfix51-20261219T111642Z`): **7.477 ms a step** (7.477, 7.477, 7.476), all five arrays
bit-equal to `full-qsa51c`, 51 of 51. Layer 4 alone 159.4 µs (from 161.6), its heads' handoffs at 29.9 µs (from 31.5); 82 µs a step
in all, about 2.3 µs on each of the 36 GDN layers.

**Why today's LM head and the op differ, and the replay** (`wt/lmblock`, `ef65d1f5aa`, queued as `persist-lmblockq`): today's
chunk matmuls are DRAM-sharded with `in0_block_w` 2 (80 K tiles over 40 activation storage cores), fp32 DST and no packer L1
accumulation. `bmm_large_block_zm_fused_bias_activation` then packs each K block's sums to an fp32 partials buffer and, at the next
block, copies them back into DST with `copy_block`; the DRAM-sharded factory does not mark that buffer `UnpackToDestFp32` (the
1D-mcast factory does), so each reload passes through srcA's format, 39 times an output tile. The op's streamer summed the 80 K
rows straight through in DST: closer to float64, as measured, and up to one bf16 step from today's logits. With `block_w` the
streamer replays the blocks: two K rows into DST, the group's four sums packed to an FP32 1x32 buffer, copied back through srcA,
and on; the last block packs BF16 as before. `LmHead(blocks="today")`, the default, reads `in0_block_w` from today's chunk program
configs (`full.py --lm-head-blocks`). Mock builds pass (8.6 KB a streamer core), 433 CPU tests. Two things the chips decide: whether
a 1x32 activation tile gives the 32x32 tile's row 0 bit for bit, and whether the 39 reloads an output tile keep the compute under
DRAM's pace.

**The head split at 4 in the whole step** (`persist-split4q`, `runs/full-split451-20261219T110528Z`, the 7.559 build's flags with
`--fuse-gdn-split 4`): **7.621 ms**, bit-equal in all five arrays, 51 of 51, so **not adopted** (7.559 at 2 cores a head). The
heads' handoff moved from 31.5 to 30.1 µs on layer 4, and the output projection's phase rose from 14.3 to 15.3 µs (its gather now
reads 48 cores' rows; on layer 44, chip 0, 32.8). The recurrence is not where the heads' time is.

**A head's item as a timeline** (`tmp/headtl.py` on `runs/stackq-20261219T094047Z/stack2`, gdn_step standalone at X = 2 with the
fast reads and the merged recurrence; medians of 768 items, µs from the writer's item start): the reader's item -1.2 to 9.1; the
gates 0 to 7.9 on the math RISC, most of it waiting for the conv's inputs; the conv 7.9 to 9.9; the l2 norms 9.9 to 16.7; the
recurrence 16.7 to 26.1; the gated norm 26.1 to 32.0; the item ends at 32.5. One dependent chain: the inputs' arrival (about 8),
then 2 + 6.8 + 9.4 + 5.9 µs of compute made of steps on one to four tiles, each paying a pack, an L1 write and an unpack. The levers
on it, all bitwise by construction: fewer round trips in the norms (the paired norms, fixed and queued; their roundings in DST if
the packer rounds to nearest even), the gated norm's sigmoid of z computed while the math RISC waits for the conv's inputs (it
depends only on z), and the conv's inputs arriving sooner (the state and the conv slots read ahead during the previous launch,
whose head cores are idle through its route).

**The queue at 10:21Z**: `persist-stackcq` (the stack's 51 tokens on the fixed branch), then `persist-oneprogq` (stage B),
`persist-routskipq` (the residual skip, after stage B), `persist-stepprofq` (the profile).

**Two lanes failed before their first token, both fixed and requeued (11:45Z to 11:56Z).** `persist-lmblockq` stopped at the LM
head's install: "Statically allocated circular buffers in program 330 clash with L1 buffers" (an L1 buffer at 887,872 against the
one-program route's circular buffers ending at 900,608). The op allocated an activation region, top-k lists and exchange slots of its
own, 34 KB in all, and L1 tensors are allocated in lockstep on every core, so they landed where the route's buffers already reach. The
fix (`wt/lmblock` `f8c1219619`, rebased onto `cb5327ae02`): `Regions` takes OneShot's activation region (the same size and GO word;
both hubs reset GO to 0 at the end of their launch, and each launch rewrites every activation it reads) and allocates the lists,
stamps and exchange slots only in the top-k modes. `persist-plerowq` stopped at its first upload: `ReplicateTensorToMesh` gives a
`(4,)` distribution and the mesh contract wants `(1, 4)`. `ShardTensor2dMesh` with both dims replicated gives `(1, 4)` (a mock-cluster
probe; `wt/plerow` `beaf6c6300`). Both reruns are queued (`persist-lmblock2q`, `persist-plerow2q`), with 433 CPU tests each.

**The repository's fused final mixer.** `ttnn/fused/final_mixer` already replaces the mixer's 21 programs with 3 programs and 2
collectives, registered BITWISE, but it is opt-in (`QWEN38_FUSED=final_mixer`), not in `DEFAULT_ON`; `docs/NUMERICS.md` lists it as
opt-in without a reason. The step profile's mixer region is 23 programs and 119 µs. `persist-fmixq` runs the 7.477 build with it,
checked bit for bit.

**More fixed-weight reads in flight do not help** (`persist-fdepthq`, the 7.477 build with `--f-depth 2`,
`runs/full-fdepth251-20261219T115545Z`): **7.487 ms**, bit-equal in the four arrays, 51 of 51; layer 4's projection phase 26.5 µs
(26.2 at depth 1), layer 44's 26.3. So the projection's stream is not latency-bound at one read in flight; in its phase it runs at
about a bank's bandwidth (1.41 MB a bank in 22 µs), and the question stays why its weights are not in the ring before its GO. The
streamers' stamps (`persist-fstampq`, measurement only) answer it.
At depth 3 (`runs/full-fdepth351-20261219T120503Z`): **7.505 ms**, bit-equal, the output projection's phase up from 14.1 to
15.6 µs and the next projection's unchanged (26.1). Depth 1 stays.

**The LM head's K-block replay, on the chips** (`persist-lmblock2q`, `wt/lmblock` `f8c1219619`, the 7.477 build's flags with
`--lm-head logits --lm-head-blocks today`, `runs/full-lmblock251-20261219T121435Z`): it ran to the end, **7.300 ms a step** (177 µs
less), with the final hidden state, the hidden and the ids bit-equal, **but the logits not**: 6.33 million of 12.66 million elements
differ, some infinite, top-1 0 of 51. The pattern (`tmp/lmdiff.py`, `tmp/lmdiff2.py`) is exact: **values 0 to 15 of every logits tile
are bit-equal to today's on every chip and row, values 16 to 31 are wrong** (small, about the size of the last K block's sum alone,
and sometimes huge). So the replay of today's K blocks is right, and the second face of the 1x32 partials tile is lost on its way
back. The cause is in the datacopy: the unpacker puts a 1x32 tile's two faces in adjacent srcA rows, while the A-to-DST copy moves
16-row faces (`llk_math_eltwise_unary_datacopy.h`: `MOV_8_ROWS`, 16 rows a face), so face 1 is read from stale srcA rows.
**The fix** (`wt/lmblock` `e5fb4f8e55`): no partials buffer at all. Today's reload packs the fp32 sums and copies them back through
srcA, which holds TF32 (e8m10), so what it takes from the sums is their low 13 mantissa bits. The block now clears those bits in DST
between K blocks with the SFPU, in place (row 0 of faces 0 and 1, `lm_tf32_iters`), and the next block accumulates on top: one
acquire a group, no pack and no unpack. Mock build of both modes passes, 433 tests; queued as `persist-lmblock3q`. Whether srcA
truncates or rounds is the open question the run answers (truncation is the expectation; a round-to-nearest variant is one line).

**The repository's fused final mixer does not apply to this build** (`persist-fmixq`): it stopped at "QWEN38_FUSED=final_mixer
streams BF16 mixer weights through BF16 circular buffers; these final mixer weights are DataType.BFLOAT8_B". Our `--fixed bf8`
keeps the mixer's weights in bf8, so the fused mixer would need a bf8 path. Left for later; the mixer region is 119 µs.

**The PLE row uploaded whole, on the chips** (`persist-plerow2q`, `wt/plerow` `beaf6c6300`, the 7.477 build with
`--ple-full-row`, `runs/full-plerow251-20261219T122455Z`): **7.437 ms a step** (40 µs less), **all five arrays bit-equal**, the 48
layers' residuals included, 51 of 51; the trace's first launch equal to the untraced step. Cherry-picked onto the main branch
(`f5d36ae678`, `486e28c97b`); `--ple-full-row` joins the best flags.

**The PLE's key and value projections as one launch** (`wt/pleproj` `f623c0a149`, `--ple-proj` with `--ple-full-row`; built
off-chip, queued as `persist-pleprojq` after the LM head rerun). The PLE body's two linears are about 99 µs of programs (the key's
13.1 MB a chip on 80 cores, the value's 3.3 MB on 20). They become one launch of the lm_head op on the route's forty streamers:
- the lm_head streamer block gains a several-outputs writer (`multi_out`): each group names its output tensor and its real tiles,
  rows only;
- `op.parts(outputs=...)`: one output a chunk (the key's 80 tiles a chip at 10 a bank, the value's 20 at 3 a bank, one-tile
  groups, busiest bank 1,040 tiles or 2.13 MB, about 37 µs at a bank's share of 460 GB/s);
- `persistent/ple_proj.py`: DRAM width-sharded copies of both weights made once at install, persistent zeroed outputs sharded on
  dim 3, OneShot's activation region; `QWEN38_PLE_PROJ_CHECK=3` compares the first three calls with today's linears, chip by chip.
The arithmetic is each output tile one core's straight fp32 sum over K at HiFi4. Today's matmuls run `ttnn.linear`'s 1D-multicast
factory, whose fp32 partials are unpacked straight to DST (`UnpackToDestFp32`), so their K blocks sum as one pass does and the
bits should be today's. Expected saving about 55 µs. It is also the first block of the PLE as one program.

**The PLE gate in one DST pass, on the chips** (`persist-plegateq`, `wt/plegate` `8465252779`, on the 7.477 build without
`--ple-full-row`, `runs/full-plegate51-20261219T124445Z`): **7.480 ms a step** against 7.477, all five arrays **bit-equal**, 51 of 51.
No gain, so **not adopted**. The gate's single-core program (53.8 µs in the step's profile) does not spend its time in the products and
their fold; its reads or its other steps are where to look if the PLE comes back.

**The stamp run had no timings.** `persist-fstampq` passed `--time-layers` without `--time`, and full.py times layers only inside its
`--time` branch, so `hybrid.json` has no `layers_timed` and the viewer printed nothing. Requeued as `persist-fstamp2q` with `--time 20`.

**The next projection's GO before the block's DRAM copy** (`wt/blklate` `e088b8ae5e`, queued as `persist-blklateq`). In a GDN
launch's tail the hub wrote the block input's DRAM copy (40 writes), waited for the injection page, stored it and waited for every write
before it exchanged the block and raised the projection's GO. Nothing in the projection reads those copies, so the exchange, the
multicast and the GO now come first and the copies are written while the streamers compute. Data movement only. Mock builds of every
route hub variant pass (all variants 65,680 B on the hub); 433 tests pass. Expected about 1.4 µs a GDN launch, 50 µs a step.

**The fused final mixer on BF8 weights** (`wt/fmixbf8` `a026b81652`, queued as `persist-fmixbf8q` with `QWEN38_FUSED=final_mixer`).
The fused mixer (three programs and two collectives against today's 21 programs) refused BF8 weights. Each weight buffer now takes
the weight's own format, and the two matmul kernels are built at the fidelity today's linear runs on that format (HiFi2 for BF8, from
`dense_math_fidelity_name`). Nothing else in those kernels depends on fidelity: the SFPU ops take none, and the branch sum's ELWADD is
built at LoFi by `add_init` whatever the kernel's fidelity (the LLK refuses more for anything but ELWMUL). Expected about 60 to 80 µs.

**The LM head as one launch, on the chips** (`persist-lmblock3q`, `wt/lmblock` `e5fb4f8e55`, `--lm-head logits` with
`--lm-head-blocks today`, on the 7.477 build without `--ple-full-row`, `runs/full-lmblock351-20261219T125453Z`): **7.290 ms a step**,
187 µs less than its base. **All five arrays are bit-equal**, the logits (51 x 248,320) included, top-1 equal on 51 of 51, and the
trace's first launch matches the untraced step. The in-place TF32 cut in DST fixed values 16 to 31 of each logits tile: the reload of
today's fp32 partials now goes through DST and never through srcA's 1x32 datacopy, which lost face 1. Today's head was 577 µs of
programs in the step's profile; this one launch on the route's forty streamers replays today's K blocks, so its sums are today's.
Cherry-picked onto the main branch (`cca43fc165`, `8413986bcb`, `c01e95299f`; one help-text conflict in `full.py` beside
`--ple-full-row`); 434 off-chip tests pass. `--lm-head logits` joins the best flags (`--lm-head-blocks today` is the default).

**The PLE's projections as one launch, on the chips** (`persist-pleprojq`, `wt/pleproj` `f623c0a149`, `--ple-proj` with
`--ple-full-row`, `runs/full-pleproj51-20261219T130423Z`): **7.423 ms a step**, 14 µs less than 7.437. `QWEN38_PLE_PROJ_CHECK=3`
compared the first three calls with today's linears, chip by chip: every key and value value is bit-equal (2,560 and 640 a chip).
All five arrays are bit-equal, 51 of 51. The saving is a quarter of the 55 µs expected; the launch's own time has not been profiled
yet, and the weights' 16.4 MB a chip at a bank's share of 460 GB/s (about 37 µs on the busiest bank) bound it from below.
Cherry-picked onto the main branch (`815dfc0b6e`); `--ple-proj` joins the best flags.

**The block's DRAM copy after the next projection's GO, on the chips** (`persist-blklateq`, `wt/blklate` `e088b8ae5e`,
`runs/full-blklate51-20261219T131514Z`): **7.393 ms a step**, 44 µs less than 7.437, all five arrays bit-equal, 51 of 51. About
1.0 µs a GDN launch against the 1.4 expected. Cherry-picked onto the main branch (`d7e4dcb829`).

**Lead launches for layers 0 and 1** (`wt/lead2` on the main branch `815dfc0b6e` with the reorder, queued as `persist-leadq` after
`persist-bestq`, which runs the same lane without the flag). Every other layer's attention GR read and GDN projection run in the
tail of the launch before; layers 0 and 1 have none (the embedding and the PLE come first), so today's eager read, all-gather,
projection matmul and copy run there, about 130 µs each in the step's profile. A lead launch is the route launch's tail alone:
- RouteHub gains the step flag `F_LEAD` (64; `F_ALL` is now 127). Through `gen_hubs.py` only (`fl_hub_dm.cpp` is unchanged), a
  lead step skips the step's own phases, the residual write and the `CB_XO` pop; its tail runs as a tail step's on the residual it
  read into L1 (`XIN`), which stays there for the layer's own launch. NCRISC sends two exchanges (the tail's X12, the projection's
  X3) and ranks nothing. TRISC waits once, runs `gr_read` on `XIN` and leaves the injection page for the drain.
- RouteStreamer: bit 1 of rt_variant's output-projection word skips the experts and the shared down; an ids phase of 0 skips the
  expert weight stream.
- Host: `lead_plan()` is `proj_plan()` without phases 0 to 4, `LeadWeights` puts the layer's own attention pair in the tail's
  place, `OneShot.load_lead` uploads them (13 MB a layer a chip), `pieces(lead=True)` builds the launch (DONE counts of phases 5
  and 6, `LEAD_TAIL`, reader words 0 and 0, compute word 2), and `Union.program(lead=True)` assembles it on layer_route's program
  with the heads and the QSA hub idle. `persistent/lead.py` (the schedule) hooks the two layers' read, gather and projection.
- The union takes the heads' shape from its first GDN launch, so layer 0's read in the first (untraced) step is today's; from then
  on both layers lead. Both reads give today's bits.
- The one-program hub grows by 244 B to 65,924 B (the kernel-config ring holds 70,656 B). 443 off-chip tests pass, including a
  decode of the lead's streamer arguments against a projection launch's tail units, GO values and writer outputs.
Expected 120 to 170 µs.

**The fused final mixer on BF8 weights, on the chips** (`persist-fmixbf8q`, `wt/fmixbf8` `a026b81652`, `QWEN38_FUSED=final_mixer`
on the 7.437 build, `runs/full-fmixbf851-20261219T133453Z`): **7.406 ms a step**, 31 µs less, all five arrays bit-equal, 51 of 51.
Cherry-picked onto the main branch (`0f0fc4fd34`); `QWEN38_FUSED=final_mixer` joins the best build's environment. The mixer's region was
119 µs of the step's profile, so most of it is still there: three programs and two collectives.

**The streamers' stamps** (`persist-fstamp2q`, measurement lane `wt/fstamp` `7c74f437ed`, 5 tokens, `runs/full-fstamp52-20261219T132600Z`,
`tmp/fstamp52-view.txt`; layer 4 on chip 0, µs from the hub's step start, which is 30.6 µs after the launch's):
- *The fixed weights' stream*: first read issued at -20.7 (the reads hold released), then a ten-tile chunk lands every 0.85 µs on every
  streamer until 18.7: 12.8 GB/s a streamer, 512 GB/s a chip, so **DRAM is saturated for those 39 µs**. Then the ring is full (300
  tiles) and a chunk is issued as the compute frees one: at 22.2, 23.4, 33.6, 34.7, 55.7, 63.2, 63.9, 71.5, 72.2, 80.3, 81.0 on the
  ten busiest streamers (55 chunks), whose last chunk lands at 81.5. The other thirty (45 and 47 chunks) have everything by 34.5.
- *The phases on a streamer* (GO seen to DONE raised): output projection 6.5 to 10.7; the MLP pair's GRD 14.6 to 16.2; GRU 21.6 to
  22.5; router 25.5 to 26.2; shared gate 33.0 to 33.8; the experts' weights land 38.9 to 51.5 (20 slices, 0.63 µs each: 548 GB/s a
  chip, **DRAM-bound**) and their compute ends at 55.2, the shared down at 55.6; the tail's GRD 62.6 to 63.4, GRU 70.9 to 71.8; **the
  next projection 79.8 to 93.4**.
- *So the projection's phase is not DRAM*: on a streamer with four of its 130 output tiles, 320 K tiles take 13.6 µs with all but
  the last two chunks resident: **42 ns a K tile**, the same rate as the output projection's 100 tiles in 4.2 µs. A K tile is one
  BF8 tile unpacked and one matmul call on a one-row activation; the earlier LoFi run moved this phase by 3 µs because the math
  passes are a small part of those 42 ns. The fixed-weight depth runs and the ring question are closed: the ring is long enough.
- *The launch as a chain* (about 125 µs): the heads 31; the hub's serial steps between the streamers' phases about 46 (3.9, 5.4,
  10.5 with the router, 3.8 to the ids, 7 after the experts, 7.5, 8); the experts 18; the next projection 13.6; the output
  projection 4.2; the other streamer phases about 5.

**Helper cores** (`wt/helpers` `2b4ec4ff44` on the lead lane; `--helpers N`; queued as `persist-helpq`, alone and then with the lead
launches). A launch uses 66 of a chip's 110 cores, and an output tile of a projection is one core's whole sum over K, so the two
projection phases shrink only with more cores, each taking fewer tiles. With `--helpers 40`, 40 of the 44 idle cores run the
streamers' kernel for projection units alone:
- *Plans*: helper h takes the second of streamer h's two output-projection units; the fused projection's 130 tiles are dealt round
  the streamers, then round the helpers. No core has more than two of them (four before) or more than one output-projection unit
  (two before). A streamer's strip falls from up to 550 tiles to 340, a helper's is 130 or 210.
- *Weights*: `fixed_banks` places each core's strip in its own DRAM bank (helper h reads bank h % 8); a bank's bytes stay level.
- *Kernel*: none new for the compute and the writer. A helper's arguments are a lead launch's (the lead bit: no experts, no shared
  down; ids phase 0: no expert stream) inside an ordinary launch, so its units wait for the launch's own GO values. The reader gets
  one hold: bit 1 of rt_variant's hold word holds the fixed weights until the route's first GO, which a helper uses in a QSA
  layer's launch (it runs no attention, and the attention keeps DRAM to itself as it does from the streamers). In a GDN launch a
  helper takes the reads hold like a streamer.
- *The hub* is unchanged: its DONE counts are the plan's (80 cores raise each projection's counter), its multicasts already reach
  every core, and the activation region is an L1 tensor, reserved at one address on every core.
- *The union*: a helper has no QSA arguments and its layer-kind word is always 0; its ring buffer is its own descriptor.
- Each output tile is one core's whole multiply at the same fidelity in the same order, so the bits are today's. Expected: the next
  projection 13.6 to about 6.8 µs on 36 launches and the output projection 4.2 to about 2.1 on 36, **about 320 µs a step**, less
  what 40 more cores cost a launch's dispatch. 460 off-chip tests pass (the helper plans hold the same units as today's, each
  once; a helper's arguments decode to its units at the right GO values; each strip lies in its bank); the union's streamer kernel
  builds on the mock.

**The best build stacked** (`persist-bestq`, `wt/lead2` `9112d54877` without `--lead-tail`: the LM head as one launch, the PLE row
whole, the PLE projections as one launch, the block-copy reorder; `runs/full-best51-20261219T134540Z`): **7.193 ms a step** (7.193,
7.192, 7.193), all five arrays bit-equal including the logits, 51 of 51; `layer_route` one program over 2,544 launches. That is
**44.5 %** of the 512 GB/s DRAM floor (3.20 ms), **49.5 %** of the 460 GB/s floor (3.56 ms) and **62.7 %** of the practical optimum
as built (4.51 ms). Layers alone: 4 at 158.1 µs, 3 at 193.2, 44 at 158.4, 47 at 165.4. Not yet in it: the final mixer on BF8 (31 µs
measured apart), the lead launches and the helper cores.

**The hub's stamps on all four chips** (the same run, `hybrid.json` `layers_timed[].hub.words_us`; each chip from its own word 0):
- *The time between two stamps on one chip is the same on every chip* wherever no exchange lies between them (low rank 2.5, z in
  2.3, block out 1.5, router in 1.8, logits 2.4, ids 4.5, gate|up 12.0, h' 3.4, y 3.9, residual 1.0), to 0.1 µs.
- *An exchange is not*: X12 takes 1.8, 2.2, 3.5, 4.0 µs on chips 0 to 3; the next one, X3, 3.8, 3.4, 2.1, 1.4; X4 3.0, 2.8, 4.2, 4.5;
  the tail's X12 (with the hub's work before it) 7.6, 7.9, 6.5, 6.5. From a common start an exchange ends about 1.2 µs later on chips
  2 and 3 than on chips 0 and 1 (about 3.4 against 2.2 µs); in the next one chips 0 and 1 wait for the late pair's packets, and all
  four are level again. So **two exchanges cost the chain about 5.6 µs, 2.8 each**, of which 0.6 is that lag. Chips 0 and 1 end
  together and chips 2 and 3 end together although their farthest senders are 3 and 2 hops away, so hops are not what the time
  follows; all three are one packet (the model's fabric packets carry 8,192 B) except X4's two.
- A GDN launch has six exchanges and a QSA launch's two hubs about ten: about 340 a step, about 0.95 ms. The lag alone is about
  0.2 ms. `persist-xstampq` (measurement lane `wt/xstamp` `f3051c6b2f`) stamps each exchange on every chip: both RISCs' send calls,
  and the first, last-but-one and last arrival, with the chip's rank, to say whether the lag is a sender (the forward sends are
  BRISC's, the backward ones NCRISC's) or the path.
- The QB2's four chips are a ring (two on-card links, two cables) and the mesh uses three of its links as a line. A ring topology
  would cut the farthest pair from 3 hops to 2, but with hops not setting the time it is not the first thing to try.

**The lead launches on the chips: faster, not bit-equal, not adopted** (`persist-leadq`, `wt/lead2` `9112d54877` with `--lead-tail`,
`runs/full-lead51-20261219T135610Z`): **7.087 ms a step**, 106 µs less than the same lane without the flag (7.193); 105 lead launches
and one read that was today's (layer 0's in the first step), one program over 2,649 launches. But the final hidden state, the hidden
and the logits **differ** from `full-qsa51c` (97.6 % of the hidden's elements, max |difference| 33.5; logits 4.4), top-1 equal on 50
of 51. So a lead launch does not leave what today's read leaves. Reading the hub's three RISCs, the streamer's lead paths, the plans,
the weights and the hooks against a tail step's found no difference; `persist-leadchkq` (diagnostic lane `wt/leadchk` `853d917eff`,
`QWEN38_LEAD_CHECK=3`, 3 tokens untraced) runs today's read, gather and projection of the same residual before each lead launch and
compares the block input, the injection and the projection chip by chip, and the residual in the hub's L1 with the tensor.

**Helper cores on the chips** (`persist-helpq`, `wt/helpers` `2b4ec4ff44`, `--helpers 40` on `persist-bestq`'s flags, no lead launches;
`runs/full-help51-20261219T140601Z`): **6.949 ms a step** (6.928, 6.966, 6.949) against 7.193, **244 µs less, all five arrays
bit-equal**, 51 of 51; one program over 2,544 launches. In the hub's stamps (layer 4, chip 0) the output projection's wait fell from
14.7 to 13.3 µs and the tail's X12 to the projection's DONE from 24.7 to 18.2 µs: 7.9 µs a GDN launch, which over 36 GDN launches
and the 11 QSA launches with a projection would be about 355 µs. The step gained about 110 µs less than that, about 2.3 µs a
launch. *(Corrected 17:30Z: that gap was put down to the dispatcher writing 40 more cores' runtime arguments, which was an
inference and is not measured; see "The helpers' gap, re-read" below.)* The three trace timings also spread more (38 µs) than
before (1 µs). Cherry-picked onto the main branch (`e5a0b1e50e`, after the lead commit `be4dbe7588`, flag off;
`wt/stack2` is that code and passes the 460 tests). Open: 25 helpers keep the fused projection at two tiles a core with 15 fewer
cores to dispatch, and lose the output projection's share; not yet measured.

**Why the lead launches are not bit-equal** (`persist-leadchkq`, `wt/leadchk` `853d917eff`, 3 tokens untraced,
`runs/full-leadchk3-20261219T141636Z`; before each lead launch, today's read, gather and projection of the same residual, compared
chip by chip, 20 comparisons):
- *The residual reaches the hub right*: 0 of 2,560 values in the hub's L1 differ from the tensor, and the slabs' tails are zero.
- *The block input differs in the low bits*: 166 to 208 of a chip's 640 values on layer 0 and 361 to 462 on layer 1, by at most
  4.7e-2 on values up to 6 (BF16 steps). The projection follows (2,220 to 2,883 of 4,160 values, at most 0.125 on values up to 33).
- *The injection differs by more than its store*: for example `3cd78c48` (the lead's FP32) against today's `3cd90000`, two BF16
  steps apart, so storing the top half (`wt/lead3` `6786706656`) would not make it today's. That lane is not merged.
So the hub's gated-residual read (FP32 inside, one rounding at each output) and today's read (the chain's BF16 rounding points) are
two implementations of one quantity that agree to tolerance, which is how the tail read was checked when it was introduced
(section 14). The reference has had the tail's arithmetic for layers 2 to 47 and today's read for layers 0 and 1 ever since; a lead
launch moves those two layers onto the tail's arithmetic. It is as valid numerically as any tail read and it is not the reference's
bits. **The lead launches stay off** (the commit is on the main branch behind `--lead-tail`); they are worth 106 µs a step if
speedups are judged by the accuracy gates, which is the owner's open decision. A bit-equal form would keep today's read and replace
only the gather, the projection matmul and the copy by a projection-only launch at today's linear's fidelity (HiFi2 on BF8, where
the streamers run HiFi4): not built.

**The exchanges, stamped on every chip** (`persist-xstampq`, measurement lane `wt/xstamp` `f3051c6b2f`, 5 tokens,
`runs/full-xstamp5-*`, `tmp/xstamp-view.txt`; chip c is rank c). For each exchange: both RISCs' send calls and the first,
last-but-one and last arrival, in µs from the send's start. The clearest case is the QSA layer's first exchange (the MLP pair's
X12, one 5.7 KB packet a chip), which all four chips start within 0.07 µs of each other:

| Rank | BRISC send (forward) | NCRISC send (backward) | Arrivals 1, 2, 3 |
|---|---:|---:|---|
| 0 | 0.25 | none | 0.88, 1.32, 2.38 |
| 1 | 0.26 | 0.21 | 0.90, 2.14, 2.37 |
| 2 | 0.24 | 0.21 | 2.15, 2.26, 3.39 |
| 3 | none | 0.21 | 0.69, 2.08, 3.29 |

- *The sends are not the cost*: 0.2 to 0.26 µs a RISC (0.5 for X4's two packets), and NCRISC starts 0.04 µs after BRISC.
- *Some neighbours' packets take 0.7 to 0.9 µs and others over 2*: rank 3 has rank 2's forward packet at 0.69, rank 0 rank 1's
  backward one at 0.88, rank 1 rank 2's at 0.90 and rank 0 rank 2's (two hops) at 1.32; but rank 1 waits until 2.14 for rank 0's
  forward packet, one hop away, and rank 2 has nothing before 2.15 from either neighbour. Then a further hop adds as little as
  0.1 to 0.4 µs (rank 3's backward packet is at rank 2 by about 2.2 and at rank 0, three hops on, at 2.38) or as much as 1.2
  (rank 0's forward packet: 2.14, 3.39, 3.29).
- *Reading*: with one link a hub, the router at each end of a chip-to-chip connection sends one direction's packets and receives
  the other's, and takes them one after the other; a packet that arrives while its router is sending waits about 1.3 µs.
- X4 (10.2 KB, two packets): all in after 3.25, 3.03, 3.94, 3.69 µs. So the time is mostly fixed, not the bytes.
- The model's fabric packets already carry 8,192 B (`contracts.FABRIC_MAX_PACKET_PAYLOAD_BYTES`), so X12 and X3 are one packet.

**Split links** (`wt/split` `ad441ca07b` on the main branch's code, `--split-links`; queued as `persist-splitq`). Each
chip-to-chip connection has two fabric links. The route hub uses link 0 and the attention hub link 1, each for both directions,
and the two hubs never exchange at the same time, so during either hub's exchanges half the routers idle. With the switch, a
hub's backward sender takes the other hub's link: the route hub forward on 0 and backward on 1, the attention hub forward on 1
and backward on 0. A router then carries one direction of one hub's exchanges (it sends, or it receives and passes on), and each
(link, direction) sender channel still has one owner, which the fabric requires. It is the link index given to
`ttnn.setup_fabric_connection` for the backward connection in `layer_route`'s `Union.program`, nothing else: no kernel change,
data movement only. If the reading above is right an exchange loses about 1 µs of about 3; a step has about 340.

**The PLE gate on the four branch rows** (`wt/plerows` `e534e214df` on the main branch's code, `--ple-gate-rows`; queued as
`persist-plerowsq`). The gate's one-core program is 53.8 µs in the step's profile. It multiplies 80 pairs of FP32 tiles, folds the
80 products with 79 adds, and multiplies 20 value tiles by the coefficient: 179 SFPU calls over whole 32-row tiles of which rows 0
to 3 (the four branches) hold values, about 0.2 µs each. With `gate_compute.cpp`'s compile-time argument `ROWS` = 2 (0, today's
calls, is the default and that branch is unchanged) the products and the fold run in one DST pass, in the order
`compute_kernel_lib::reduce`'s SFPU path takes (tile 0 seeds, an add a later tile, then `sfpu_reduce`'s row sum; that pass alone was
bit-equal on the chips as `wt/plegate` and saved nothing, which is what pointed at the SFPU calls), with two SFPU iterations on
faces 0 and 1 (`VectorMode::R`, the GDN heads' row-only form), and the gated products the same way. Rows 0 to 3 get today's
instructions on today's operands; the rows past them keep the first operand's zero padding, where today's product and sum of
padding are zero too. Expected about 30 µs. Both variants build on the mock; 470 off-chip tests pass (the repository's PLE static
test pins both branches).

**A lever set aside by its data: the routed experts read ahead.** DRAM is idle for about 19 µs before the router's ids, and the
experts' weights then take 12.6 µs of DRAM at full bandwidth. Reading them ahead needs them guessed: over the six captured layers
the previous token's ten experts of the same layer hit 3.0 of 10 on average (2.2 to 4.3), the last two tokens' 17 candidates 3.7 and
the last three's 23 candidates 4.3. Not built.

**The best build stacked again** (`persist-best2q`, `wt/stack2` = the main branch's code, `persist-bestq`'s flags with
`--helpers 40` under `QWEN38_FUSED=final_mixer`; `runs/full-best251-20261219T143545Z`): **6.884 ms a step** (6.884, 6.926, 6.883),
all five arrays bit-equal, 51 of 51; one program over 2,544 launches; 153 programs in the cache (167 without the fused mixer).
65 µs less than the helpers alone (6.949), against the mixer's 31 µs measured apart; the timings of a run with helpers spread by
about 40 µs, so the difference is within that.

**Split links on the chips** (`persist-splitq`, `wt/split` `ad441ca07b`, `persist-best2q`'s flags with `--split-links`;
`runs/full-split51-20261219T144631Z`): **6.873 ms a step** (6.873, 6.917, 6.871) against 6.884 (6.884, 6.926, 6.883), all five
arrays bit-equal, 51 of 51. 11 µs, each of the three timings about 10 µs under its counterpart. The exchanges' times a chip did
not move (X12 on ranks 0 to 3: 1.8, 2.1, 3.5, 3.8 µs before and 1.8, 2.1, 3.5, 3.8 after), so **the reading was wrong: a
router shared by two directions is not what delays a packet.** The switch stays in its lane; it is harmless and joins the best
flags only if the final stack repeats the 11 µs.

**What the stamps do fit** (the QSA layer's X12 again): every arrival is the sum of its links' times if each link has a fast
direction (about 0.44 µs a hop after a 0.25 µs send) and a slow one (about 1.3 µs more): link 0-1 slow forward, link 1-2 slow
forward, link 2-3 slow backward. Ranks 0 and 1 need at most one slow crossing (all in after 2.4 µs), ranks 2 and 3 two (3.3 to
3.4). A 3.5 KB exchange and a 10.2 KB one differ by about 0.1 µs a KB, so the penalty is a fixed time, not the bytes.

**tt-metal's fabric router stalls itself when idle** (read from `tt_metal/fabric`, this tree). On Blackhole a router runs on two
eriscs: erisc 0 serves the sender channels and erisc 1 the receiver channels (`erisc_datamover_builder.cpp`,
`configure_risc_settings`). In this mode the mesh builder sets `firmware_context_switch_interval` to 32 with
`WAIT_FOR_IDLE` ("updates at a fixed interval for link stability and link status updates",
`compute_mesh_router_builder.cpp:466`): when erisc 0's loop has done nothing for more than 32 passes it runs
`run_coordinated_context_switch_to_base_firmware`, which first makes erisc 1 stop and wait, then enters base firmware, then
releases erisc 1 (`fabric_erisc_router.cpp:1437-1516, 2622-2640`). A pass is 32 routing steps, so an idle router leaves every
few µs after its last packet, and a packet that arrives meanwhile waits for it to come back. An exchange follows the one before
by 7 to 12 µs on a fixed schedule, which is why the same link directions lose every time. `TT_METAL_DISABLE_MULTI_AERISC=1`
(`rtoptions.cpp`: "fallback to single ERISC mode") gives one erisc a router with `enable_context_switch` false, so a router never
leaves while it routes; `TT_METAL_DISABLE_FABRIC_TWO_ERISC` alone does not (the single erisc still switches).
`persist-aeriscq` runs `persist-best2q`'s lane, flags and environment with the first variable, in a JIT cache of its own. It is
an environment setting, bitwise by nature. **What it gives up is base firmware's link upkeep while a program routes, so adopting
it for serving is a decision for the owner**; the interval is a constant in tt-metal's source and raising it (rare switches instead
of none) would need tt-metal rebuilt.

**The PLE gate on the four branch rows, on the chips** (`persist-plerowsq`, `wt/plerows` `e534e214df`, `persist-best2q`'s flags
with `--ple-gate-rows`; `runs/full-plerows51-20261219T145701Z`): **6.865 ms a step** (6.909, 6.864, 6.865) against 6.884, **19 µs
less, all five arrays bit-equal**, 51 of 51. Less than the 30 expected from the SFPU calls' count; the gate's own zone times come
with the zoned profile. Adopted: `wt/stack3` (`6e41a7e7dd`) holds it with the split links on the main branch's code, 471 tests.

**The fabric routers on one erisc, without idle context switches** (`persist-aeriscq`, `persist-best2q`'s lane, flags and
environment with `TT_METAL_DISABLE_MULTI_AERISC=1`; `runs/full-aerisc51-20261219T150738Z`): **7.017 ms a step** (7.060, 7.017,
7.015) against 6.884, **133 µs slower**, bit-equal in all five arrays. Every exchange got a little longer (the QSA layer's X12 on
ranks 0 to 3: 2.0, 2.3, 3.7, 4.2 µs against 2.0, 2.1, 3.5, 3.8; X4 3.5, 3.3, 5.4, 5.8 against 2.8, 2.8, 4.6, 4.5), and **ranks 2 and
3 are behind ranks 0 and 1 exactly as before**. So the idle context switches are not what makes one direction of a link slow
either, and one erisc doing both the sending and the receiving costs more than two. **Not adopted**; the default two-erisc mode
stays, and no decision about link upkeep is needed.

**Where that leaves the exchanges.** Measured and stable: an exchange of one packet a chip ends about 2.0 to 2.4 µs after its
sends on ranks 0 and 1 and 3.3 to 3.8 µs on ranks 2 and 3; every arrival fits "0.44 µs a hop, plus about 1.3 µs on one direction
of each link (0 to 1, 1 to 2, 3 to 2)"; bytes change it by about 0.1 µs a KB. Ruled out on the chips: a router shared by two
directions (split links, 11 µs), the routers' idle context switches (single erisc, slower), more than one packet (the model's
packets hold 8,192 B). Not tested: whether a link passes its two directions' packets one at a time (each link carries four
crossings an exchange: at about 0.5 µs each that alone is 2 µs), and a ring over the QB2's fourth link. About 340 exchanges a step
at about 2.8 µs each is 0.95 ms; nothing bitwise is left to try on it from the kernels' side.

**The final stack** (`persist-best3q`, `wt/stack3` `6e41a7e7dd`, `persist-best2q`'s flags with `--split-links` and
`--ple-gate-rows`; `runs/full-best351-20261219T151803Z`): **6.854 ms a step** (6.900, 6.854, 6.853), all five arrays bit-equal, 51
of 51; one program over 2,544 launches. 30 µs under 6.884, the sum of the two levers measured apart (11 and 19). Both are on the
main branch (`b9a85d956b`, `ec0de8b79f`).

**The best build's step, profiled with the fused kernels' zones** (`persist-prof5q`, measurement lane `wt/prof5` = `wt/stack3` + the
step profiler, `persist-best3q`'s flags under `QWEN38_FUSED_ZONES=1`; `runs/full-prof5-z1-20261219T152833Z`,
`tmp/prof5-programs.txt`, `tmp/prof5-zones.txt`; the timed step 6.872 ms with the zones compiled in). One traced step is **84
programs** (120 before the LM head, the PLE launches and the fused mixer), 6,844.5 µs from the first start to the last end on chip 0:

| Programs | What | µs |
|---|---|---:|
| 0-5 | the embedding's clone; layer 0's eager read (18 and 24 cores), all-gather, the 110-core projection matmul, the copy | 124 |
| (gap) | the launch's binaries sent again after the 110-core matmul | 15 |
| 6 | layer 0's launch (106 cores) | 110 |
| 7-23 | **the PLE**: clone, permute, the projections' launch (47, after a 20 µs gap), then stats 5.2, gather 13.1, normalize 9.8, the same for the query, two gathers 19.7 and 10.5, **the gate 37.1** (53.8 before its rows), stats, gather, normalize, the conv 15.8 | 225 |
| 24-28 | layer 1's eager read, all-gather, projection matmul, copy | 106 |
| (gap) | the launch's binaries sent again | 33 |
| 29-75 | **the 47 launches, layers 1 to 47**: 123.2 µs on average (kernel 104 before a QSA layer, 117 otherwise, 154 a QSA layer's) | 5,789 |
| 76-82 | the final mixer: three fused programs and three gathers | 72 |
| 83 | **the LM head** (41 cores) | 372 |

So 5.90 ms is in the launches and 0.95 ms outside them. The zones in the gate (one core): the products and their fold 26.9 µs
on the math RISC for 80 tile pairs, 0.34 µs a pair (two whole-tile copies into DST, the two SFPU set-ups repeated a pair, the
two row-only calls); the scalar chain 3.8; the gated products 7.8; the reader's reads 4.5 and its value rows 10.1. Each of the
PLE's group norms is 1.2 to 2.4 (statistics), 2.6 (unit), 4.0 (gamma) on its core, so its three programs of 5.2 + 13.1 + 9.8 µs
are mostly the gather and the programs' own starts.

What it says about the levers outside the launches, all bitwise:
- *The PLE's five gathers* are 70 µs as programs of their own; inside one program (the transport the fused GR read already uses,
  `gr_fold`) they would be a few µs each: about 55 µs, and one program instead of thirteen.
- *The eager reads of layers 0 and 1*: of each one's 106 to 124 µs, the all-gather, the 110-core matmul and the copy are about 80,
  and that matmul is what evicts the launch's binaries (48 µs of gaps a step). A projection-only launch on the launch's own
  program, on today's read's block input and at today's linear's fidelity (HiFi2 on BF8), would be bit-equal where the lead
  launch is not: about 100 µs a step. Not built.
- *The gate*: hoisting the two SFPU set-ups and the copy's out of the pair loop is about 8 µs more.

**The heads' norm roundings in DST, toward zero** (`wt/normtrunc` `dc99e68c66` on `wt/stack3`'s code; `--fuse-gdn-norms-trunc`;
queued as `persist-truncq` after A3: the block probe first, the 51 tokens only if it passes). The paired l2 norms with their bf16
roundings done in DST (`GDN_NORMS_RNE`, three dependent steps instead of six) failed the block probe by one bf16 step in the state
(`persist-normfixq`). That is the signature of rounding to nearest even where the packer keeps the fp32 value's top half, as the
streamers' writer does for the projection row. `GDN_NORMS_TRUNC` takes the same three steps with the low 16 bits cleared instead.
If the probe passes, the l2 norms (6.8 µs of a head's 29) lose about half. Builds on the mock at X = 1 and 2; 471 tests pass.

**The first 8K run of the best build refused to start its launches** (`persist-best8kq`, `wt/stack3`,
`runs/full-best8k-20261219T1538*`): `OneShot.pieces` raised "helper cores run in layer_route's layout only" at layer 3 of the first
token. At 8K the first 8,192 tokens go through the decode step with today's QSA attention (the QSA launch takes over after them),
and a QSA layer's route then launches alone through OneShot's own program, the one path that is not `layer_route`'s; a
`--qsa-compare` branch takes it too. The 51-token runs never do. The helpers' units exist only in `layer_route`'s layout (their
kernel takes the lead bit and its holds from runtime words), and the guard written with them stopped the run before anything was
computed. **The fix** (`wt/ronly` `c62818d6d6`, on `wt/stack3`): `Union.program(route_only=True)` builds that launch as the layers'
program, with the streamers' route block alone (helpers included), the heads and both attention parts idle and the route hub
reading the attention's output from its tensor, as OneShot's own launch reads it; `AttentionRoute`'s hook takes it whenever no
attention is pending. The program stays one in that phase as well. 471 tests pass; `persist-best8k2q` reruns 8K on it.
(BUILDER-NOTES lesson 48.)

**A3 on the best build** (`persist-gates2q`, `wt/stack3` `6e41a7e7dd`, the best flags with `--gates`,
`runs/full-gates2-20261219T1548*`): **`gates-hybrid.json` byte-identical** to `full-gates-rowsilu2-20261219T050634Z`'s, the last A3
run (section 25), which was itself byte-identical to the builds before it. The gates' prompts go through the fused launches from
their first token, so this run did not take the route-only path.

**The norms' roundings toward zero, on the chips** (`persist-truncq`, `runs/truncq-20261219T1610*`): the block probe **fails** at
X = 1 and 2: the state differs on 4 of 4 chips by up to 2.3e-3 and the output by 3.4e-2 (the newest conv row is bit-equal, as it
does not pass the norms). The round to nearest even failed by 9.9e-4 and 3.9e-3 (`persist-normfixq`). Truncation being the worse
of the two says the packer's fp32-to-bf16 conversion is a round to nearest; what the nearest-even variant can then get wrong is
only a tie, and a tie is not rare in these steps (a square of a bf16 value has at most 16 significant bits, so the 16 bits a
bf16 drops are often exactly a half). `GDN_NORMS_HALF` (`wt/normtrunc` `8ad9b4a131`, `--fuse-gdn-norms-half`) adds half a bf16
step to the magnitude and keeps the top half, a tie away from zero; `persist-halfq` probes it after the 8K rerun and runs the 51
tokens only if the probe passes. (The unpacker is different: an fp32 value read into srcA is cut to TF32 by truncation, which
the LM head's replay relies on, bit-equal.)

**8K on the best build** (`persist-best8k2q`, `wt/ronly` `c62818d6d6` = `wt/stack3` with the route-only launch, the best flags with
`--corpus-item long-moby-dick-32704 --context 8192 --qsa-compare 40`; `runs/full-best8k2-20261219T1610*`): **7.577 ms a step**
(7.575, 7.577, 7.577) at a context of 8,232 tokens, against 10.197 at the last milestone and 29.33 for the eager body (**3.87x**);
**all 1,926 arrays of the comparison bit-equal** to `full-rowsilu28k`'s; QSA launches consistent 480 of 480; today's QSA attention
against the launch from the same state, top-1 equal on 39 of 40 as before. The 8,192-token prefix ran its QSA layers' routes as
route-only launches on the layers' program. Layers alone: 4 at 157.1 µs, 3 at 257.0, 44 at 157.6, 47 at 232.0; the hub's wait for
a QSA layer's attention 135.9 µs (74 at 51 tokens). The QSA hub's phases at 8K (chip 0, µs): the input and the projection rows
20.9; norms, rotations, exchanges, appends 14.2; scores 3.5; **the four rounds 7.6, 10.2, 8.0, 9.6**; the lists 2.6, 4.3, 2.3;
**the partial sums 33.1** (12.2 at 51 tokens); the gate 3.8; its exchange 7.0; the output projection's rows 5.4; the output 2.1.
The prefix ran at 363 ms a token untraced against 177 in the last 8K run: the host builds each launch's program in Python, now for
106 cores (the run took 59 of its 65 minutes; later 8K scripts need a longer limit).

**The norms' roundings in DST, a tie away from zero: the block probe passes** (`persist-halfq`, `wt/normtrunc` `8ad9b4a131`,
`GDN_NORMS_HALF`): state, newest and output bit-equal on 4 of 4 chips at X = 1 and 2. So **the packer's fp32-to-bf16 conversion is
a round to nearest with a tie away from zero** (half a bf16 step added to the magnitude, the top half kept); the round to nearest
even differed only on ties, which these steps have (squares of bf16 values), and truncation everywhere. The 51 tokens with
`--fuse-gdn-norms-half` are running.

**The norms' roundings in DST, a tie away from zero, in the whole step** (`persist-halfq`, `wt/normtrunc` `8ad9b4a131`, the best
flags with `--fuse-gdn-norms-half`; `runs/full-half51-20261219T171127Z`): **6.841 ms a step** (6.841, 6.883, 6.840) against 6.854
(6.900, 6.854, 6.853), all five arrays bit-equal, 51 of 51. 13 µs: the hub's wait for the heads fell from 29.5 to 29.2 µs on layer
4 (0.3 to 0.7 µs on the four chips), not the 3 µs that halving the norms' six dependent steps suggested, so the SFPU rounding
costs about what the pack and unpack did, or the norms' round trips overlap the other RISCs' work. Both variants are on the main
branch behind their flags (`a1be885f99`, `9434620dfe`; the generated head block is current). Not yet at 8K or through A3, so the
milestone's flags stay the best flags. What the three probes leave is the packer's rule (BUILDER-NOTES lesson 49).

**The helpers' gap, re-read** (17:30Z; no new run). The 355 µs expectation counted every launch with a projection as gaining
layer 4's 7.9 µs. The layers timed alone in the two runs (`full-best51`, no helpers, and `full-help51`) say otherwise: layer 4
158.1 to 157.5 µs and layer 44 158.4 to 157.9, layer 3 (QSA) 193.2 to 194.1, **layer 47 165.4 to 173.1**. A layer alone is not
the launch inside the step (it carries the host's round trip, and the next launch is not waiting behind it), so these do not size
the step's gain, but they show two things the 2.3 µs figure hid: a QSA launch alone does not gain from the helpers, and the last
layer alone is 7.7 µs slower with them (it has no next projection, so its helpers hold their output-projection weights until the
route's first GO and then read them, where a streamer had read them ahead). If the QSA launches gain nothing in the step either,
the 36 GDN launches' 284 µs leave 40 µs unexplained, under 1 µs a launch. So **the dispatch cost of a core is not known** (the
"57 ns a core a launch" in lesson 45 is an upper bound from this one difference), and the last layer's launch is a candidate for
about 8 µs. Settling it needs the step's profile without helpers beside `prof5`'s.

**The head's first 8 µs in finer zones** (`persist-hzonesq`, measurement lane `wt/hzones`, `runs/hzonesq-20261219T173*`,
gdn_step standalone at X = 2 with the best build's head options and the tie-away norms; `tmp/headtl2.py` splits the cores by role;
medians of 384 items a role, µs from the writer's item start). The earlier timeline mixed a head's two cores; apart, the
**sender** is the later one and the head's chain runs through it:

| | sender | receiver |
|---|---:|---:|
| the gates' four reads issued | -0.95 to -0.69 | -0.94 to -0.68 |
| the gates' tiles pushed to the compute | **2.5** (after the whole issue loop, -0.66 to 2.41) | **0.6** (after its own barrier) |
| the gates' sigmoid and beta steps | 2.6 to 3.2 | 0.7 to 1.3 |
| **the decay gate** (add, softplus, product, exp, whole tile) | 3.1 to **7.67** (4.6) | 1.2 to 5.73 (4.6) |
| the conv's inputs: landed / pushed | 4.86 / 5.3 (2.3 µs after the last read went out) | 5.38 (the multicast's count) |
| the conv | 7.76 to 9.70 | 5.82 to 8.17 |
| the l2 norms (paired, roundings in DST) | 9.73 to 14.35 (4.6) | 8.20 to 12.86 |
| the recurrence | 14.38 to 21.73 (7.4) | 12.89 to 20.22 |
| the gated norm | 21.76 to 27.32 (5.6) | 20.25 to 27.83 (it waits for the sender's half) |

What that says:
- **The decay gate is 4.6 µs for one scalar.** Its inputs are a broadcast from element [0][0] and two whole tiles of the head's
  constants, so all 1,024 elements of the result are one value, and the softplus and the exp (the two heaviest SFPU kernels in the
  head) run 32 iterations each to make it. The state's product needs the whole tile; the four steps do not.
- **The sender's gates start 1.9 µs after the receiver's** because their tiles are pushed after the issue loop, though they were
  the first reads out. So the sender's conv starts at 7.76, the receiver's at 5.82, and the head ends when the sender does.
- **The conv's inputs land 2.3 µs after the last of them is issued**, and no sooner than before the stateful reads (which
  shortened the issue loop from 4.0 to 3.1 µs). A receiver issues 32 KB of state reads at -0.65 µs, ahead of every sender's
  64-byte conv reads in the DRAM banks' queues: 384 KB a chip. That is a hypothesis for the 2.3 µs; the `state_late` switch tests it.
- The reduce scalers' fill (2 tiles of words, each launch) takes 2.2 µs of the reader's time after the conv's push (6.1 to 8.3);
  the norms need them at 9.7 today, so it is not on the path yet, and would be once the conv starts sooner.

**Built on that** (`wt/headearly`, `7311dcbb7c`, behind `--fuse-gdn-early PARTS`; off by default; 471 tests; `tmp/early_mock.py`
builds each part and all three at X = 1 and 2):
- `gate_rows` (`GDN_GATE_ROWS`, compute): the decay gate's add, softplus, product and exp on rows 0 to 3 of faces 0 and 1, as the
  other row-only steps, then the first SFPU vector (rows 0 and 1 of face 0) stored over the tile's other 31
  (`gdn_spread_vectors`, one load and 31 stores under `VectorMode::RC_custom`).
- `gates_early` (`GDN_GATES_EARLY`, reader): the sender polls the gates' transaction id at the top of each conv group in its
  issue loop and pushes the gates as soon as they are in; it pushes its own conv inputs before the multicast to the receiver;
  both roles fill the scalers in pieces of 64 words inside the wait for the conv's inputs.
- `state_late` (`GDN_STATE_LATE`, reader): a receiver issues its state reads after the conv's inputs are in.
`persist-earlyq` probes each part and all three against today's gdn_step (X = 1 and 2), takes the timelines, and runs the 51
tokens for all three and for the first two.

**The head's early start on the chips** (`persist-earlyq`, `runs/earlyq-20261219T173*` and `runs/full-early51-*`):
- *Block probe* (`tmp/gdn_probe5.py`, the projection in L1, X = 1 and 2, against today's gdn_step): `gate_rows`, `gates_early`,
  `state_late` and all three together each **PASS**: state, newest and output bit-equal on 4 of 4 chips.
- *Timelines* (gdn_step standalone at X = 2, the coarse zones, `tmp/headtl3.py`; the head's two cores apart; µs):

  | | gates end | conv ends | recurrence ends | the item ends |
  |---|---:|---:|---:|---:|
  | before (`persist-hzonesq`, with the finer zones' overhead) | 7.67 / 5.73 | 9.70 / 8.17 | 21.73 / 20.22 | 27.8 / 28.3 |
  | `gate_rows` | 2.25 | 7.25 / 7.53 | 18.98 / 19.26 | 25.0 |
  | `gates_early` | 5.21 | 7.73 / 8.97 | 19.38 / 20.60 | 25.2 / 26.7 |
  | `state_late` | 5.36 | 7.87 / 9.29 | 19.54 / 20.95 | 26.9 / 26.6 |
  | all three | 1.92 | 6.20 / 5.45 | 17.99 / 17.11 | **23.6 / 23.4** |

  With all three the gates are done at 1.9 µs and the conv waits for its inputs (they land on the sender at about 3.5 µs and reach
  the receiver 0.7 µs later): the conv's reads are the head's first bound now, 72 reads of 64 B for the three older ring slots among them.
- *The 51 tokens* with the best flags, `--fuse-gdn-norms-half` and `--fuse-gdn-early gate_rows,gates_early,state_late`:
  **6.639 ms a step** (6.638, 6.682, 6.639), **all five arrays bit-equal** to `full-qsa51c`, 51 of 51; one program over 2,544
  launches. The hub's wait for the heads **23.5 µs** (29.2), layer 4 alone 151.1 µs (156.8). 202 µs a step, 5.6 µs on each of the
  36 GDN launches.
- *The same without `state_late`*: 6.689 ms (6.690, 6.688, 6.689), bit-equal, 51 of 51; the heads' handoff 24.2 to 25.4 µs. So the
  late state reads are 50 µs a step by themselves: a receiver's 32 KB of state reads, issued before any sender's conv read, sat
  ahead of those 64-byte reads in the DRAM banks' queues. (This run's head kernels were compiled after the lane gained the
  `norm_own` source, which is inert without its define; its outputs are bit-equal to the reference either way.)

**The gated norm on a core's own tiles** (`persist-early2q`, `wt/headearly` `be8968e8a5`, part `norm_own` of
`--fuse-gdn-early`; `GDN_NORM_OWN`). With the head split, each core ran the gated norm's last four steps (the scale by the
statistic, the norm weight, the sigmoid of z, the gate) on all four o tiles and its writer sent two; the statistic needs all
four, the rest do not. Block probe at X = 1 and 2, alone and with the other three parts: **PASS**. Timeline with all four
parts: the item ends at 23.0 / 22.9 µs (23.6 / 23.4 with three). The 51 tokens with all four: **6.628 ms a step** (6.628,
6.626, 6.628), all five arrays bit-equal, 51 of 51; 11 µs a step, less than the 0.5 µs a launch the timeline showed, because
the hub waits for the later of a head's two cores and the two gained unequally.

**The older ring slots from mirrors, built** (`wt/mirror`, `8c88a27230`, on `wt/headearly`; `GDN_SLOT_MIRRORS`,
`--fuse-gdn-slot-mirrors`; 471 tests; `tmp/gdn_probe_mirror.py` builds on the mock at X = 1 and 2). With the early start the
conv's inputs are the head's first bound: they land at about 3.5 µs, and 72 of the sender's reads are 64-byte rows of the three
older ring slots (24 a slot, two rows of each of a head's twelve tiles, which sit in different DRAM banks, so no read can cover
two). A mirror of a slot is one packed tile a value head, written whole by the sender from CB_P when the slot is the newest; the
slot's own 24 writes stay, since the slot is the model's state. An older slot whose mirror is current is read as that tile
(one read), the others as before, by a three-bit mask in the reader's runtime arguments, so one program serves every case.
*What makes a mirror current*: `GdnRoute._ring` keeps the four mirrors with each GDN state and marks one current only when a
fused launch wrote it; a reset, a lane reset or a restore of the state (wrapped on the instance) and any second call of
`conv_window` between two fused steps (every other path that writes a slot takes the window first) clear all four, and the
launches rewrite them within three tokens. A writer that reaches a slot tensor any other way must call
`GdnRoute.invalidate_ring(state)`: that is the contract serving has to keep (prefill and rollback go through the wrapped
methods or the window). Expected about 1.4 µs a launch (50 µs a step): the conv would start when the gates end, at about 2 µs.
`persist-mirrorq` runs a five-step probe (each side its own ring; masks 0, 4, 6, 7, 7; state, newest slot and output compared
after every step) at X = 1 and 2, then the 51 tokens.

**The slot mirrors on the chips** (`persist-mirrorq`, `wt/mirror` `8c88a27230`; `runs/mirrorq-20261219T181*`,
`runs/full-mirror51-20261219T181556Z`). The five-step block probe (`tmp/gdn_probe_mirror.py`, the projection in L1, the four
early-start parts on; masks 0, 4, 6, 7, 7) **passes at X = 1 and 2**: state, newest slot and output bit-equal after every step on
4 of 4 chips. The 51 tokens with `--fuse-gdn-slot-mirrors`: **6.634 ms a step** (6.679, 6.633, 6.634), all five arrays bit-equal,
51 of 51, against 6.628 without; the hub's wait for the heads 23.3 to 23.4 µs against 23.5 to 23.7. So the mirrors are correct
and worth nothing: the 1.4 µs a launch expected from the standalone timeline is not there. **Not adopted**; the lane stays
(off by default, not merged). What this says: inside the step the head's chain does not start when the conv's inputs land.
The standalone run reads the projection from DRAM and has no hub, no hold and no handoff; the earlier whole-step profile
(`prof5`) has no head zones at all (its `fz_gs_` zones are one token of the stock one-core op: the unified head kernel is built
without the zones define). `wt/hstep` (`b8f71dee4e`, measurement only: `wt/headearly`, the step profiler, the zones define on
`layer_route`'s head kernel, finer zones in the reader, the gates and the writer) is queued as `persist-hstepq` to time the
head by role in the real step before anything else is built on it.

**Semaphore slots** (the owner's question, 18:25Z; read from the code and from `b1/registry.py`, no run). tt-metal's limit is 16
slots **a core** (`NUM_SEMAPHORES`, checked per core in `validate_semaphore_id`); an id may be used again on other cores.
Today's one-program build names all 16 ids once for the whole program (`layer_route/op.py` `ids`): 0 to 6 the route's DONE
counters, 7 and 8 the attention's, 9 the handoff, 10 and 11 a head's READY and VALID, 12 reads, 13 prefetch, 14 `proj`, 15 the
head split's gather. What a core really uses:

| core class | declared | used | which |
|---|---:|---:|---|
| route hub | 12 | 10 | 0 to 6, 9, 12, 13 |
| head cores (24) | 12 | 3 | 10, 11, 15 |
| QSA hub | 9 | 2 | 7, 8 |
| streamers (40), helpers (40) | 10 | 1 | 13 |

- The DONE counters (0 to 8) are declared on the whole grid (`oneshot.py`, `qstep.py`: `full`) and waited on only by their hub;
  a streamer raises them with a remote increment, which needs no slot of its own. Declared on the hubs alone they free 9 slots
  on 104 cores.
- Id 14 (`proj`, the hub's count of projections written, for the next step's heads) is declared and multicast only in a launch
  of several steps (`steps > 1`), so today it is free on every core.
- `registry.stage3` (the whole stage-3 program with the LM head, checked on the CPU: no problems) needs 11 slots on the route
  hub, 5 on a head core, 3 on the QSA hub and 2 elsewhere. Stage 3's two new signals have slots and hub code already: `proj`,
  and `qsa.input` (the route hub's tail tells the QSA hub its input is written, `F_SIGNAL`).
- The constraint that does bite is a multicast's reach: a multicast semaphore write (prefetch, `proj`) lands on every core of its
  rectangle, so its id must be unused on all of them (`lint.reach`).
So no semaphore needs freeing for stage 3, and a spare one buys no time by itself (a semaphore is a polled L1 word, as a GO is).
What stage 3 buys at the launch boundaries, from `prof5`'s 84 programs: the next launch's kernels start a median 0.5 µs after
the previous launch's last end (21.6 µs over 46 boundaries), and a GDN launch's kernel window is 116.3 µs against 114.5 between
the hub's own first and last stamps, so about 2.3 µs a launch, **about 110 µs a step**; what the heads could read ahead across a
boundary (their state, taps and slots during the previous tail) is on top of that and is not measured.

**The head stack validated** (`persist-valq2`, `wt/headearly` `be8968e8a5`, the best flags with `--fuse-gdn-norms-half
--fuse-gdn-early gate_rows,gates_early,state_late,norm_own`; `runs/full-gates3-20261219T182623Z`, `runs/full-best8k3-*`):
- **A3**: `gates-hybrid.json` byte-identical to `full-gates-rowsilu2`'s.
- **8K**: **7.349 ms a step** (7.346, 7.349, 7.349) at a context of 8,232 tokens, against 7.577 at the milestone and 29.33 for the
  eager body (**3.99x**); **all 1,926 arrays bit-equal** to `full-rowsilu28k`'s; QSA launches consistent 480 of 480. Layers
  alone: 4 at 151.0 µs, 3 at 256.9, 44 at 151.4, 47 at 232.0; the hub's wait for a GDN layer's heads 23.6 µs.
So the validated best is 6.628 ms at 51 tokens (48.3 % of the DRAM floor's 3.201 ms) and 7.349 ms at 8,232 (44.3 % of 3.2555).

**MTP: measured acceptance, and the projection on today's step** (`mtp5.FIGURES_NOW`, `ACCEPTANCE`, `project_measured`; main
branch `edeb47b15f`; 161 tests). The lane's projection fitted one constant acceptance to one prompt (2.06 tokens a five-row
pass). The QuietBox report's eval run (2026-12-15, `/data/q38-validate/evals-20261215/raw/*.jsonl`) recorded the drafts kept by
every pass of 314 requests served with MTP-4, 18,296 passes. A round of R rows makes the same first R - 1 drafts, so it yields
1 + E[min(a, R - 1)] tokens from the same histogram, exactly:

| workload | passes | tokens a round at R = 2 / 3 / 4 / 5 |
|---|---:|---|
| tool calls (BFCL), greedy | 4,625 | 1.92 / 2.81 / 3.65 / 4.45 |
| JSON schema, greedy | 136 | 1.84 / 2.68 / 3.49 / 4.25 |
| SPEED-Bench code completion, greedy | 9,464 | 1.86 / 2.60 / 3.23 / 3.76 |
| decode at context (essay text), greedy | 3,421 | 1.70 / 2.16 / 2.44 / 2.62 |
| decode at context, sampled | 650 | 1.62 / 2.01 / 2.22 / 2.36 |

With today's step (6.628 ms; a GDN launch 108 µs, a QSA launch 150, the LM head 372) the lane's round model gives 9.48 / 12.36 /
15.15 / 17.92 ms at 2 / 3 / 4 / 5 rows (its R-row increments are still the 8r harness's and production's, not today's blocks'),
so against one row: tool calls 1.34x / 1.51x / 1.60x / 1.64x, JSON 1.29x to 1.57x, code completion 1.30x / 1.39x / 1.41x /
1.39x, essay text 1.19x / 1.16x / 1.07x / 0.97x greedy and 1.13x / 1.08x / 0.97x / 0.87x sampled. So the lane's conclusion
("five rows probably do not win") held only for its one prose prompt: **multi-row decode is worth 1.3x to 1.6x on structured and
typical output, and three or four rows are the robust choice**; the server's per-request draft length can pick fewer for prose.
`persist-mtpq` (`wt/mtp2` `5a15fead82`: the main branch with the lane's `gdn_route_rows.patch` applied, one conflict in
`head_part` resolved keeping today's writer override; both probes build on the mock) runs the lane's two chip probes at last
and times production's rows scan at 2, 3 and 5 rows.

**The head inside the real step, by role** (`persist-hstepq`, `wt/hstep` `b8f71dee4e`, measurement only; one untraced step and
one trace replay under the profiler with the head's zones, the validated flags; `runs/full-hstep-20261219T194900Z`,
`head-zones.csv`, `tmp/headtl2.py`; 6.662 ms a step with the zones on; medians of about 6,000 items a role, µs from the
writer's item start):

| | sender | receiver |
|---|---:|---:|
| the gates done | 2.03 | 1.94 |
| the issue loop | -0.64 to 2.29 | (waits for the multicast until 2.95) |
| the conv's inputs landed | 2.40 (0.06 µs after the loop) | 2.95 |
| the conv | 1.95 to 4.66 | 1.97 to 5.17 |
| the l2 norms | 4.69 to 9.37 | 5.20 to 9.78 |
| the recurrence | 9.40 to 16.39 | 9.81 to 16.79 |
| the writer's gather done (the o tiles on both cores) | 17.17 | 17.19 |
| the gated norm | 16.41 to 20.61 | 16.82 to 20.57 |
| **the writer's state writes and their barrier** | **17.15 to 21.95** | **17.20 to 21.68** |
| the writer's gated rows to the hub | 21.97 to 22.49 | 21.70 to 22.23 |

- **Why the mirrors gave nothing**: in the step the conv's reads land 0.06 µs after the issue loop ends (standalone: 2.3 µs
  before the late state reads, 1.1 after). The step's hold keeps every other reader off the DRAM while the heads read, and the
  projection is in the hub's L1. The standalone timeline's bound was the standalone run's own.
- **A lever the step shows and the standalone run hid: the gated rows wait for the state's write barrier.** The gated norm is done
  at 20.6 µs, but the writer is still inside the state's DRAM writes and their acknowledgment (4.8 µs for 32 KB a core, 768 KB a
  chip) until 21.7 to 21.95, and only then sends the gated rows to the hub. Nothing the hub does needs the state. Issuing the
  state writes under their own transaction id, sending the gated rows as soon as they are ready with a barrier on theirs, and
  leaving the state's barrier to the kernel's end would hand off 1.1 to 1.4 µs sooner: **about 45 µs a step, bit-equal by
  construction** (no value changes). Not built: the validated stack is being released as it is.
- The receiver runs 0.4 to 0.5 µs behind the sender from the conv to the recurrence (its inputs come by the multicast), and the
  gather waits for it; reading its own conv inputs instead would close that, at twice the small reads.

**The MTP lane's probes on the chips** (`persist-mtpq`, `wt/mtp2` `5a15fead82`, on the main branch as `3e0e90ba27`;
`runs/mtpq-20261219T195*`):
- `gdn_rows_probe` at R = 2, 3 and 5, split 4 (48 head cores, 450 to 480 KiB of buffers a core): the GdnRowsHead block in
  gdn_route's head kernel is **bit-equal to production's `gdn_rows_scan.run`** on every chip (prefix states and gated rows);
  every prefix slot r is the state after r + 1 sequential `gdn_step` calls and every gated row the sequential step's, bit for
  bit; rows R..31 of the output are exact zeros. **PASS** at all three.
- `gdn_rollback_probe` (a pass, GdnCommit, a second pass, against `gdn_step` one row at a time): at R = 5 keeping 0, 2 and 4
  drafts and at R = 3 keeping 0, 1 and 2, the committed state, the three history rows and every row of the second pass are
  bit-equal. **PASS**.
- `gdn_rows_phases` (production's rows scan standalone at split 4 under the profiler; `tmp/rows_span.py`, a core's k-th pass
  from its reader's first zone to its writer's last): the slowest core a pass **75.4 / 80.5 / 90.6 µs at 2 / 3 / 5 rows**, the
  median core 69.5 / 74.6 / 85.0; 5.1 µs a further row, one recurrence (`fz_gsc_c_recurrence` 5.1 µs a row). The lane had
  estimated 108 µs at five rows. Its zones: the conv 29.8 µs, the reader's gates 19 to 22, the gated norm 12.9, the l2 norms
  7.7, the gates 6.2: the rows scan has none of the one-row head's changes, which takes 23.5 µs for all of that and a row.
- **The projection with those head times** (`mtp5.FIGURES_NOW`): a round 10.59 / 12.89 / 15.10 / 17.30 ms at 2 / 3 / 4 / 5 rows;
  tool calls 1.20x / 1.44x / 1.60x / 1.70x, JSON 1.15x to 1.63x, code completion 1.16x / 1.34x / 1.42x / 1.44x, essay text
  1.06x / 1.11x / 1.07x / 1.00x, sampled 1.01x / 1.03x / 0.97x / 0.91x. With the rows head given the one-row head's changes
  (`FIGURES_HEAD_TUNED`, an estimate of 23.5 + 5.1 (R - 1) µs): 8.90 / 11.21 / 13.42 / 15.62 ms, tool calls 1.43x to 1.89x, code
  completion 1.39x to 1.59x, essay text 1.26x / 1.27x / 1.21x / 1.11x.
- What a multi-row step still needs is `b1/MTP5.md` section 11: the route and the QSA attention with a rows parameter (the two
  large pieces), the LM head, the embedding and the final mixer at R rows, the draft layer, and the round's device loop.

**The release, as prepared** (20:10Z; nothing pushed). `tmp/make_release.sh` builds `release/persistent-decode` in `wt/release`:
the served line's head (`quietbox2` on the fork, `64e66f3053`) plus the working branch's change as three commits (the fused
ops' switches; the persistent decode's code; the documents), applied as the exact diff from the spike's base. The served line
has changed only its README, two documents, the server tools, two device-free tests and the eval harness since that base, and
the harness is identical in both, so the change applies without a conflict. Checks on that tree: every file of the working
branch's change is in it byte for byte; nothing it adds holds the owner's name, in a file, an author or a message; 492
device-free tests pass (the 473 and the served line's own two files). `wt/rc` is the same commit for the chip check.

**The release's benchmarks** (`persist-benchq`, `wt/headearly` `be8968e8a5`; `runs/bench-20261219T200053Z`; the first release's
report format where the kernel path can be measured, `docs/releases/2026-12-19-persistent-decode.md`):
- **Board power** (hwmon at 1 Hz, `tools/evals/power.py`; `tmp/power_windows.py`): with no process on the chips 56.4 W over
  the four dies (16.0 / 12.6 / 14.2 / 13.6); with the 51-token step replayed for two minutes (`--time 6000`: **6.627 ms a step**
  over three timings of 6,000 launches: 6.627, 6.627, 6.626), the last 100 s: **184.1 W mean, 191 W max** (48.4 / 43.7 / 45.8 /
  46.1). So 1.22 J of chip energy a decode step; the served line's batch-1 decode drew 190.4 W at 47.2 tokens a second, 4.0 J a
  token. Its idle figure (142.1 W) is with the server holding the chips, so the two idle rows are not the same state.
- **The step at a context of 2,088 tokens** (`--context 2048 --qsa-compare 40`): **7.342 ms** (7.341, 7.342, 7.343); QSA launches
  consistent 480 of 480; layers alone 4 at 151.1 µs, 3 at 257.4, 44 at 150.9, 47 at 232.5. So the step is the same at 2,088 and at
  8,232 tokens (7.349): the QSA attention's cost has stopped growing by 2K.
- The step at 32,640 tokens is the second half of `persist-rcq` (about 3.4 h, most of it the host building the context).

**The release-candidate check** (`persist-rcq`, `wt/rc` `35fd3955f1`: the served line's head with the persistent decode on
top, the rows patch included; `runs/full-rc-ctx51-20261219T203501Z`): the 51 tokens with the validated flags are **bit-equal to
`full-qsa51c` in all five arrays, 51 of 51, at 6.627 ms a step** (6.628, 6.627, 6.626); one program over 2,544 launches. So
the release's tree computes what the validated lane computes.

**The served path's TTFT and decode speed, measured again** (the owner's request of 20:55Z; `persist-ttftq`,
`/data/q38-validate/evals-20261219`, `tools/evals/decode_ctx.py` as on 12-15; `qwen38-server-256k` started at 21:05:18Z and
ready 81 s later; 34 requests, no error, `requests_served` 0 to 34, so no other client). TTFT p50 and decode tokens a second
p50, greedy: 1k 1.56 s / 49.2; 2k 3.01 s / 47.2; 8k 6.67 s / 44.5; 16k 11.23 s / 51.9; 32k 20.57 s / 48.6; 64k 39.20 s / 46.8;
128k 76.84 s / 47.2; 256k 151.59 s / 47.3. Sampled (T = 1.0): 2k 3.03 s / 43.8; 32k 20.59 s / 39.1. Slab-aligned prompts: 8k
4.75 s / 46.7; 32k 18.69 s / 49.7; 128k 75.08 s / 46.2. MTP tokens a pass 2.28 to 2.77. Every figure is within a few percent of
the 12-15 run's (`tmp/ttft_summary.py` prints the two side by side). This is the existing served path: the persistent kernel
is not in the server. It is the baseline the fused-kernel server has to be read against: decode 44 to 52 tokens a second with
MTP-4, and a first token in 1.5 ms a prompt token at 1k falling to 0.58 ms at 256k (chunked prefill).

**A1: the QSA launch's position on the device** (`wt/pos`, `35ce3be304`, on the published commit; SERVING.md 5.1, K1 to K3).
What the launch's runtime arguments held that changes inside a residue class: the position (the hub's first front argument),
the count of complete blocks (the hub's tail-block word; a streamer writer's argument 5), and each streamer's key tile rows
(a count and up to 16 rows, on all three of its RISCs). The change:
- *The hub* (`kernels/qc_hub_dm.cpp`, so the `QsaHub` block through `gen_hubs.py`): when its tail-block word is
  `QC_POS_DEVICE` (0xFFFFFFFF), the first front argument is the DRAM address of the device position scalar (UINT32, a
  replicated `[1,1,1,1]` tensor: bank 0). BRISC issues that 4-byte read with the layer input's 40 reads, under the same barrier,
  so it adds no wait; the value lands at `QH_POS` (16), where NCRISC reads it for its all-kept rule. BRISC derives the tail
  block and sends the count of complete blocks, `(P + 1) >> 2`, to the streamers' `QC_COMPLETE` (64) with a GO-style multicast
  before the projection's GO.
- *A streamer* (`QsaStreamer`): bit 31 of its "tile rows here" word (`QC_ROWS_DERIVED`; the low byte is the chip's rank, and
  for the compute RISC bits 8 up are the core's index) says the rows are derived after GO_SCORE: `r = rank + 4 (core + 40 k)`
  while `r` is below the tile rows that hold the complete blocks (`qc_rows`; `serving/position.streamer_rows` is the CPU form
  and equals `qstep.plan_rows`). The compute RISC does not take `qc_common.h`, so the block repeats the two constants and the
  count's formula for it.
- *The choice is made at run time, by argument values*, not by a define: the program, its binaries and its argument counts are
  the same in both forms, so one loaded program can be checked against itself.
- *The host* (`qstep.py`): `position_source = "device"` and `position_tensor`; the standalone QSA launch refuses it (its
  streamer kernels are not the block). Under `QWEN38_QSA_POS=device` the harness keeps a scalar of its own and writes the
  position into it before a token's first QSA launch; in the server it is production's `state.position.scalar`, which the
  decode body advances itself.
- What stays in the arguments depends on the position modulo 4: the tail rows, `completing`, the open block's ring slot and the
  projection rows' places (and the GDN ring's slot addresses). Four traces a residue class, as production has.
- The generator's rule for NCRISC's all-kept test now reads the step's own position and tail-block words (`step_args`), and
  two new rules map the flag and the tail words to a step's block (`qa[Q_TAIL]`).
Off-chip: 473 tests; `union_stream_mock.py` builds the streamer kernel's three RISCs; `mock_hubs.fish` builds the hubs (the
QSA hub block 47,416 B with the handoff). `persist-posq` (the production server stopped at 21:31Z): the 51 tokens against
`full-qsa51c`, then a 2,048-token context with 40 compared tokens against the benchmark's 2K run.

**A1 on the chips** (`persist-posq`). *First run* (21:31Z, `35ce3be304`, `runs/full-pos-ctx51-20261219T213148Z`): stopped at
the first QSA layer of position 3 by the checker (the device kept no block, so the reference had no rows). Cause: the hub read
the 4-byte position scalar into its region at offset 16; on Blackhole a DRAM read needs its L1 destination at the source's offset
within 64 bytes, and the scalar's page is at offset 0, so the value landed elsewhere and BRISC read a stale word. *Fix*
(`e3e090239d`): the slot is `QH_POS` = 448, 64-byte aligned, between the stamps (256 to 363) and the histogram exchange (512).
*Second run* (23:28Z, `runs/full-pos-ctx51-20261219T232840Z`, `QWEN38_QSA_POS=device`, the validated flags): **all five arrays
bit-equal to `full-qsa51c`, 51 of 51; QSA launches consistent 612 of 612; 6.640 ms a step** (6.643, 6.640, 6.640; 6.628 with
the position in the arguments: 12 µs a step, the read and the count's multicast on 12 QSA launches); layer 3 alone 194.9 µs
(194.2). One program over 2,544 launches, so the runtime choice cost no second program. The 2,048-token check follows.

**A1 at 2,088 tokens** (`runs/full-pos-ctx2048-20261219T233757Z`, `QWEN38_QSA_POS=device`, the validated flags): the 40 compared
tokens' **1,926 arrays bit-equal** to the benchmark's 2K run with the position in the arguments (`runs/bench-20261219T200053Z/
ctx2048`); QSA launches consistent 480 of 480; **7.358 ms a step** (7.358, 7.354, 7.362) against 7.342; layer 3 alone 260.0 µs
(257.4). At 2,088 tokens the complete blocks fill 17 key tile rows, so the derived rows cover all four chips, several cores and
a 128-position row boundary within the compared tokens. A1's last gate in SERVING.md, one trace replayed at several positions of
its residue class, needs the position to advance on the device inside the step, which is the server's (A2), not the harness's:
the harness writes its scalar from the host before each token. Both commits are on `wt/next`.

**The server lane's harness refactor on the chips** (`persist-srvchkq`, `wt/srvchk` = `offchip/srv2` at `912d8c1119` with the
device position; `runs/full-srvchk-ctx51-20261220T002144Z`): full.py now builds and installs the launches through
`serving/install.py`. With the validated flags and `QWEN38_QSA_POS=device`: **all five arrays bit-equal to `full-qsa51c`, 51 of
51; 612 of 612 QSA launches; 6.640 ms a step** (6.640, 6.640, 6.639), as with `wt/pos`. 580 device-free tests pass on that tree.

**A2: the fused-kernel server's first start** (2026-12-20 00:54Z). The server lane (`offchip/srv2`, seven commits; 630
device-free tests) was cherry-picked onto `wt/next` as the branch `serve/next` in the main checkout (the launcher admits only
a checkout whose `_ttnn.so` is its own; outside the model directory `serve/next` and the old working branch differ only in the
top-level README, so the build is the same). Its cache root `~/flash-next-persistent/serve-cache` got copies of production's
converted 32K weights and BF4 expert cache (49 and 130 GB, 79 s; read only on production's side); the streamed build still
converted its components on the first start (1,149 cache files). `run_test_server.sh` started production's server with
`--persistent-decode` on 127.0.0.1:8012, 32,768 allocated, `QWEN38_FUSED=final_mixer`, no sampling. Timeline: the model and
the launches' weights (48 layers at about 10.5 s each), then the warm pass and the eight traces (capture 1.36 s), **READY at
01:04:42Z**. DRAM after the captures: 21.2 GB of 34.2 GB allocated. The first request (19 prompt tokens through the decode
step, 22 generated, greedy): "The vast ocean stretches endlessly toward the horizon, its rhythmic waves whispering ancient
secrets to the shore." TTFT 0.131 s, the prompt at 6.0 ms a token, **decode 137.3 tokens a second**. So the launches run inside
production's split HEAD/TAIL traces, the QSA launch takes its position from the device scalar in the replays, and the
residue-class traces replay at positions 19 to 41: the first chip-facing risks on the lane's list held. The server was a child of
`tmp/srvq.fish` and ended with it; `tmp/srv8012.sh` now starts it in its own tmux session after `reset_if_needed.py`.

**The fused-kernel server's TTFT and decode sweep** (`persist-ttft2q`, the test server restarted at 01:14Z and READY at 01:23Z;
`tools/evals/decode_ctx.py` as for the served path, greedy only since the test build has no sampling, 3 requests a size;
`/data/q38-validate/evals-20261220-persistent`; 16 requests, no error, `requests_served` 0 to 16):

| prompt tokens | TTFT p50 (min-max) | decode tok/s p50 (min-max) | served path 12-19, `--mtp 4`: TTFT, tok/s |
|---:|---|---|---|
| 1,021 | 6.99 s (6.98-7.01) | 142.8 (142.5-142.8) | 1.56 s, 49.2 |
| 2,044 | 14.16 s (14.15-14.16) | 131.7 (131.7-132.1) | 3.01 s, 47.2 |
| 8,189 | 60.41 s (60.38-60.45) | 131.4 (131.4-131.7) | 6.67 s (4.75 aligned), 44.5 |
| 16,381 | 122.22 s (122.22-122.31) | 131.1 (131.0-131.3) | 11.23 s, 51.9 |
| 30,716 | 231.04 s (231.02-231.16) | 130.4 (130.2-130.7) | (32k: 20.57 s, 48.6) |

- **Decode**: 130 to 143 tokens a second, flat from 2K to 30K, against 44 to 52 for the served path with MTP-4: **2.6 to 2.9
  times**, without drafts. 1 / 131 = 7.63 ms a token through the server, against the step's 7.35 ms at 8K in the harness: the
  server's own per-token work (the token row, the PLE row, the greedy readback) is about 0.3 ms.
- **TTFT**: the prompt is teacher-forced through the decode step, 7.52 ms a prompt token at 30K (6.8 at 1K), so the first token
  is 4.5 times slower at 1K and 11 times at 16K than the served path's chunked prefill (0.68 to 0.69 ms a token). The chunked
  prefill uses production's resident expert layout, which does not fit beside the launches' quarter layout (SERVING.md 3.5):
  that, not the decode, is now what a client would feel first.
- **Power** (hwmon, 1 Hz): idle with the test server up 142.4 W (the served path's 142.1); decoding a 2K prompt 185.0 W mean,
  194 W max, at 131.9 tokens a second: **1.40 J a token**, against 190.4 W and 47.2 tokens a second, 4.0 J, for the served path.

<!-- 27: further results follow here -->
## 28. Milestone: toward the optimum (executive architectural summary, 2026-12-19)

**The goal and the result.** The goal set at 05:59Z was a step at 99 % of the theoretically optimal speed. The decode step went
from 9.907 ms (section 26's milestone) to **6.854 ms at 51 tokens** and **7.577 ms at 8K**, every adopted change bit-equal to
`full-qsa51c` in the hidden state, the final hidden state, the ids and the logits. That is **46.7 % of the DRAM floor** (3.20 ms
at 512 GB/s), 51.9 % of the floor at the 460 GB/s measured with compute, and **65.8 % of the practical optimum** of this design
(4.51 ms: each launch at the larger of its DRAM time and its serial chain). **The 99 % was not reached and cannot be reached
bit-equally on this design**: a launch is a chain of phases across four chips in which DRAM is busy under half the time, and the
chain itself, not DRAM, sets the step. What follows says what was built, how it sits in Flash-Next and tt-metal, where the
time is now, and what would have to change to go further.

**What was built since the last milestone**, in the order it was adopted (each bit-equal on the chips; ms a step at 51 tokens):

| Step | What | ms |
|---|---|---:|
| | section 26's best build | 9.907 |
| 1 | **The GDN heads' compute**: the conv packed into one tile, the other SFPU steps on row 0, the reader's set-up off the conv's path, the taps packed at load, the gates before the conv, the gated rows written straight into the route hub, stateful reads, the merged recurrence, the paired l2 norms | 8.336 |
| 2 | **The experts at HiFi3** (a bfp4 weight leaves the fourth fidelity pass a zero) and **QSA's selection rounds skipped** when every block is kept (up to 2,047 tokens) | (in 1) |
| 3 | **One program for every layer's launch** (`layer_route`): the binaries stay in the workers' kernel-config ring, so a launch boundary costs 1.7 µs instead of 16 to 18 | 7.784 |
| 4 | **The tail layers leave the residual's DRAM copy alone** | 7.559 |
| 5 | The paired norms' fix, **the PLE's row uploaded whole** | 7.437 |
| 6 | **The LM head as one launch** that replays today's K blocks (bit-equal logits), **the PLE's two projections as one launch**, the block's DRAM copy after the next projection's GO | 7.193 |
| 7 | **Helper cores**: 40 idle cores take one or two output tiles of each projection | 6.949 |
| 8 | **The fused final mixer on BF8 weights** | 6.884 |
| 9 | **The PLE gate on its four branch rows**, the hubs' backward exchanges on the second fabric link | **6.854** |

At 8K the same build is 7.577 ms (10.197 at the last milestone). The 0.72 ms between 51 tokens and 8K is the QSA attention: 136 µs a
QSA layer at 8K against 74, because the selection's four rounds run (35 µs) and the attention reads 512 blocks (33 µs against 12).

**How it plugs into Flash-Next and tt-metal.**
- **Flash-Next's model code is unchanged.** `ttnn/layer.py` and the modules call what they called; the schedules in
  `persistent/` (`gdn_route.py`, `attention_route.py`, `layer_route.py`, `lm_head.py`, `ple_proj.py`, `ple_row.py`, `lead.py`)
  hook those calls and run them as launches. Every behavior is a flag of the harness `persistent/full.py`, off by default; the
  best build's flags are in section 0. Production's server runs its own checkout and was not touched; the 256K server stayed
  down and nothing was pushed.
- **Three layers, kept apart** (`b1/README.md`): *blocks* in tt-metal's DeepSeek B1 unified-kernel format
  (`b1/unified_kernels/`: `RouteStreamer`, `RouteHub`, `QsaStreamer`, `QsaHub`, `GdnHead`, `LmHeadStreamer`, `LmHeadHub`,
  `Handoff`), which know nothing of Flash-Next's layer order; *fused ops* (`b1/fused_ops/`: `layer_route`, `gdn_route`,
  `attention_route`, `lm_head`), which place blocks on cores and give them buffers, semaphores and arguments; and *schedules*,
  which are Flash-Next's. `RouteHub`, `QsaHub` and `GdnHead` are generated from the kernels that were proven first
  (`b1/tools/gen_hubs.py`, `gen_gdn_head.py`), and a test requires each committed block to be its generator's output.
- **One program for the 48 layers.** `layer_route`'s `Union` builds every layer's launch as the same program: a streamer kernel
  that runs the QSA block only on a QSA layer, head and QSA-hub kernels that return at once on the other kind, and a route hub
  with every variant as a runtime flag. Runtime arguments are padded to one count a core, and each launch's program is
  fingerprinted the way tt-metal's cache hashes it (one program over 2,544 launches in every run above).
- **Helper cores** reuse the streamer block: a helper is a core whose every phase is empty except the two projections', inside
  an ordinary launch. The plans deal each projection's output tiles over 80 cores instead of 40; each tile is still one core's
  whole sum over K, which is why the bits hold. The hub is unchanged (its DONE counts come from the plan and its multicasts
  already reach every core).
- **Flash-Next's own fused kernels changed in two places, both behind switches that default to today's code**: the fused PLE
  gate takes a compile-time row count (`ple.GATE_ROW_SFPU`), and the fused final mixer takes BF8 weights at today's linear's
  fidelity (`QWEN38_FUSED=final_mixer`).
- **tt-metal**: public interfaces only: `ttnn.generic_op` with a `MeshProgramDescriptor`, B1's `UnifiedKernelDescriptor`,
  `ttnn.setup_fabric_connection`, global semaphores, and the compute API's `SFPU_UNARY_CALL` / `SFPU_BINARY_CALL` with
  `VectorMode::R`. No tt-metal source was changed. What was learned of it is in BUILDER-NOTES (the kernel-config ring and
  program changes, lesson 30; the dispatcher writing each core's arguments before every launch, lesson 45).

**Validation.** At 51 tokens every adopted build is bit-equal to `full-qsa51c` in all five arrays, 51 of 51 tokens.
At 8K (8,232 tokens; `persist-best8k2q`) the step is 7.577 ms, 3.87 times the eager body's 29.33 ms, **bit-equal on all 1,926 arrays** of the
`--qsa-compare` record to the last 8K run (`full-rowsilu28k`), with 480 of 480 QSA launches consistent. A3 on the best build: `gates-hybrid.json` byte-identical to the last A3 run's (`full-gates-rowsilu2`). The 8K run needed one more change, found by its first attempt: during the 8,192-token prefix a QSA layer's route launches alone, and that
launch is now built as the layers' program too (`3daa07f090`); A3 and the 51 tokens do not take that path. Off-chip, 471 tests pass on
the main branch's code.

**Where a step's time is now** (the best build; µs a launch from the hub's stamps and the streamers' stamps):

| Part of a GDN launch (about 118 µs, 36 a step) | µs | Bound by |
|---|---:|---|
| The GDN heads | 29 | one dependent compute chain a head: gates, conv, l2 norms, recurrence, gated norm |
| Six cross-chip exchanges | about 17 | the fabric: 2.0 to 3.8 µs each whatever the size up to a packet |
| The hub's own math between phases | about 25 | DST round trips of a few tiles each |
| The routed experts | 18 | DRAM at full bandwidth, after the router's ids |
| The two projections | about 10 | output tiles a core (two, with the helpers) |
| The streamers' other phases, GO and DONE latencies | about 15 | NoC latency |

A QSA launch is about 155 µs (12 a step): the attention 74, its route 77. The step's profile (84 programs) puts 5.90 ms in
the 48 launches and 0.95 ms outside them: the LM head 0.37 (169 MB a chip, at 89 % of DRAM's bandwidth), the PLE 0.23, the eager
reads of layers 0 and 1 0.22 with 0.05 of program-change gaps, the final mixer 0.07.

**What did not work, and what is not known.**
- **Lead launches for layers 0 and 1** (106 µs faster, measured) are not bit-equal and stay off: the hub's gated-residual read
  and today's read agree to tolerance, not to the bit (BUILDER-NOTES lesson 44).
- **The cross-chip exchanges** cost about 0.95 ms a step. Per-chip stamps show one direction of each link about 1.3 µs slow. Two
  explanations were each tested with one run and were wrong: a router shared by two directions (split links: 11 µs) and the
  routers' idle context switches (tt-metal's single-erisc mode: 133 µs slower). The cause is not known.
- **Reading the routed experts ahead** was not built: the previous token's experts of a layer hit 3 of 10.
- **Four cores a head**, deeper weight-read queues and the single-erisc fabric were each measured slower or equal.
- **An untraced token costs the host twice what it did** (363 ms against 177 in the 8K prefix): every launch's program is built
  in Python, now for 106 cores. The traced step, which is what serving replays, is unaffected.
- **The traced step is still bound to one position** (section 21); serving needs the position-generic step.

**What would move it further.**
1. *Bit-equal, each about 1 to 3 % for days of work*: the heads' norm roundings done in DST (the packer's rule is now known: to
   nearest, a tie away from zero; its 51-token run is in progress), the PLE's remaining programs as one with its gathers inside
   (about 55 to 75 µs), a GDN head's work split across its two cores (about 170 µs), the QSA projection run in the launch before
   (about 70 to 100 µs), and at long context the QSA selection in three rounds instead of four (about 85 µs at 8K). Together about
   6.3 to 6.5 ms at 51 tokens.
2. *By the accuracy gates instead of bit-equality* (the owner's open decision): the lead launches (106 µs, measured) and lower
   fidelity for the fixed weights' matmuls (231 µs at LoFi, measured as a timing run; HiFi2 not measured).
3. *By design*: the step is a serial chain because every phase's result crosses four chips before the next phase starts.
   Fewer exchanges a layer (a different split of the hidden dimension over the chips) or several rows a step (MTP: the same
   chain carries more tokens) change the floor itself; neither is a kernel change.


## 29. The fused-kernel server and its MTP build: plan (2026-12-19)

**What was asked.** A server that decodes with the persistent path, so that time to first token and tokens a second can be
measured through an endpoint, and then a build of it that verifies draft rows (MTP).

**Where it starts from.** `SERVING.md` is the integration design (written from the code, nothing run), with its skeleton and
device-free tests in `serving/` and two patches in `serving/proposals/`. `b1/MTP5.md` is the multi-row design; its two GDN
blocks are bit-equal on the chips. `b1/STAGE3.md` is the one-launch-a-token design, which this plan does not need.

**Track A: the server on one row.** The route is `SERVING.md`'s: production's own server process and loops, with the
persistent launches inside production's eight traces (four residue classes, HEAD and TAIL each), so that no session code
changes. Three things stand between today's harness and that:

| Step | What | Where | Gate |
|---|---|---|---|
| A1 | **The QSA launch reads the position from the device** (`SERVING.md` 5.1, K1 to K3): the hub reads the position scalar at the launch's start and derives the cache row, the block index, the RoPE rows and the count of complete blocks; it sends that count to the streamers, which derive their key rows in closed form (`serving/position.py`). Values that depend on the position modulo 4 stay runtime arguments | `qsa_hub`, `qsa_streamer`, `qstep.py` | bit-equal to the runtime-argument build at 51 consecutive tokens and across a 128-position row boundary; one trace replayed at several positions of its residue class |
| A2 | **The test build of the server** (`SERVING.md` 5.2, S1 to S7): construction without the resident experts, the install hook before the warm pass, layer 0's output into the launch's residual, the mode limits (no MTP, teacher-forced prefill, no slabs, no snapshot cache), the watchdog and bounded close | `tools/` of the model, `serving/` | READY on its own port and cache root; one streamed completion; TTFT and tokens a second recorded by `tools/evals/decode_ctx.py` |
| A3 | The gates through that build: the acceptance replay, then the corpus | | beside a same-window run of the existing server in the same mode |

What the first measurement will show, before any work on prefill: decode near the step's own rate (136 to 151 a second),
and a time to first token of about one decode step a prompt token, because the chunked prefill needs the resident expert
layout that does not fit beside the persistent one. Prefill on the persistent path is its own piece after A2.

**Track B: the MTP build.** `b1/MTP5.md` section 11 lists the pieces. In order of dependence: the GDN heads at R rows in the
layer's launch (block done); the route at R rows (the largest piece: `RouteStreamer` and the route hub with a rows parameter);
the QSA attention at R rows; the LM head, the embedding and the final mixer at R rows; the draft layer from existing blocks;
the rollback after each pass (block done); the round's loop inside production's MTP chain (its verify, draft and commit
traces). Track B needs A1 (its launches take the position from the device too) and is weeks of work, not days.

**How the work is organized.** New work sits on the published commit, so that every later push is a fast-forward: the
integration lane is `wt/next` (branch `offchip/next` from `published/persistent-decode`), and feature lanes branch from it.
The old working branch stays local and is not built on. Off-chip lanes that do not need the hubs run in parallel; the hub and
streamer work, which needs chip iterations, stays on the main lane.

**Order.** A1 first (everything else replays through it), with A2's reading and patches in a parallel off-chip lane; then
A2 on the chips; then B's rows in the route.


## 20. QSA build order (2026-12-18; decided by main: QSA attention before the GDN recurrence)

**Why QSA first.** Production's position-generic body pays about 815 µs in every QSA layer's attention at every position (9.8 ms of its
32.6 ms one-row step at 262,144 allocated). Measured here: the gather is 5 to 8 µs (section 18) and the selection 56 µs a chip for a
quarter of 65,536 scores, as built (section 19). GDN's remaining gain is about 3 ms by estimate.

**Stage 1: one QSA layer's attention as one loaded program, standalone, on inputs captured from a real 8K context** (`full.py
--qsa-capture`, layers 3 and 47, three positions: section 17). Each piece is checked on the captured tensors of today's eager body and
against float64 before the next is built, the least known first:

| Piece | Cores | Checked against (captured) |
|---|---|---|
| a. Attention product: gather the selected rows, `Q K^T / 16`, exp, `sum e V` and `sum e`; the hub divides | 40 streamers, hub | `sdpa` (today's output before the gate), given today's `query` and `sparse_indices` |
| b. Selection in place: section 19's rounds on the scores where they were computed, a quarter of the blocks a chip, the counts summed over the chips each round | streamers' DM RISCs, hub | `block_ids` for the same `scores`; ties counted |
| c. Index scoring: block-key tiles from DRAM times the four heads' queries, relu, sum over heads | 40 streamers | `scores`, given today's `index_query` |
| d. Gate and output projection: `sigmoid(gate)` on the hub; the projection as the GDN launch's output phase (gather 1,536 values, 80 units, FP32 sum) | hub, streamers | `gated`, `output` |
| e. Projections (index q and k, query and gate, key, value: 120 output tiles a chip, as the GDN projection phase), RMS norms, rotations, the K|V row and block-key appends | streamers, hub | `index_query`, `raw_key`, `query`, `gate`, `key`, `value`, and the cache rows after the step |
| f. The whole attention as one launch; timed at the live block count and with 65,536 blocks (a quarter a chip) | | today's `output` |

**Choices made for stage 1, each to be confirmed by its check:**
- **Rows stay BF16.** K|V rows are today's 1,024 bytes a token (K 256 values, then V 256). In DRAM a block's four rows are one 4 KB run
  in one bank (block b in bank b mod 8), so a selected block is one read (section 18: 7.7 µs for 512 of them on 8 cores).
- **The attention product runs on the streamers, 32 selected rows at a time.** A core tilizes its gathered rows in hardware (16 tiles: 8 of K,
  8 of V), then per head: 8 matmuls of the head's query row with the K tiles transposed give 32 scores; exp on the SFPU; 8 matmuls of
  that row with the V tiles accumulate `sum e V` over the core's groups; one more with a tile of ones gives `sum e`. A core sends 9 rows a head.
  The hub sums the cores' partials and divides. By count: 65 groups a chip, about 100 matmuls and 16 tilized tiles a group.
- **No maximum is subtracted before the exp** unless the captured scores need it: `|q . k| / 16` is bounded by the norm weights. The check
  on the captured data decides; the fallback is one extra round (cores report a maximum, the hub multicasts it).
- **Block keys stay `[blocks, 128]` tiles**, a row a block, and the scoring matmul transposes the tile. If the transposed matmul does not work
  with a one-row left operand, the keys are stored transposed instead (an append then rewrites four tiles every fourth token).
- **Selection only ranks complete blocks**, so its cost follows the context instead of the allocation; the 65,536-block case is timed
  as the worst case.
- **Tie rule:** lowest block number among equal scores at the threshold (section 19). Today's sort network and `torch.topk` choose
  differently among the same ties; the count and the effect on the output are reported with piece b.

**After stage 1:** stage 2 joins it to the launch chain (the QSA layer's route launch carries the attention of the next QSA layer or runs
beside it; core sets and code size per core decided there, section 16); stage 3 keeps it loaded across layers.

**What can stop it, and the fallbacks:**
- Hardware tilize from an L1 landing buffer followed by a transposed matmul with a one-row operand is not something this spike has run.
  Fallback for K: no tilize, each gathered K row as the one-row operand against the transposed query tiles (five times the matmuls).
  There is no such fallback for V; if V cannot be tilized on the core, the cache would have to hold V as tiles, eight times the bytes.
- Code size: the streamers' compute kernel is 14.2 KB today; tilize, transposed matmul and exp add to it. The limit is 69 KB a core.

## 21. Before any measured claim against production's whole step: the hooks on the position-generic body (not built)

Every whole-step number so far is against today's **eager body with 32,768 allocated** (`forward_decode` with prepared inputs). Production
runs `forward_decode_generic` (one op sequence for every position, the position on the device) with 262,144 allocated. To measure there:
1. **State.** The generic body uses `Qwen38TTNNTextModelGenericState` and per-layer generic states (fixed addresses, the K|V staging tile,
   the raw-key ring, a compressed index with one extra tile). The launch's residual, block and projection tensors must be allocated
   inside that state's lifetime and survive its traces.
2. **Layer hooks.** `_route_through_gr_and_moe` is shared, but the layer's generic entry (`forward_chunk_generic` and the one-row generic
   body in `ttnn/layer.py`) calls attention and the GR reads through different methods; the tail read's hook (`attention_gr.read`) and
   the GDN hooks (`_all_gather_hidden`, `_project`, `_out_project`) need their generic twins (the fused `gdn_step` chain site, the fused
   QSA programs' inputs).
3. **Traces.** Production replays captured traces keyed by position residue and regime; the hooks must be in place when those traces
   are captured, and the launch must be legal inside them (it is inside the eager trace: sections 12 and 14).
4. **Prefill.** The chunked prefill (`forward_prefill_chunk_generic`, `finish_prefill`) builds the state in 32-row chunks with today's
   resident experts; the hybrid process holds no resident experts (their DRAM is the launch's expert banks), so prefill needs either
   today's experts loaded for the prefill and released, or a chunk form of the launch.
5. **The comparison.** Production's step as a trace in the same window, at the same allocation and position, with per-layer times.
Until then the labels are: "eager body, 32,768 allocated" for every harness "today"; production's body is the profile's (32.6 ms a
one-row step, QSA attention 815 µs, GDN attention 148 µs, route 294 µs a layer).

## 16. QSA design note (2026-12-18, read from code and the morning profile; nothing built or run)

> **Correction (16:03Z, section 17):** the profile ran with 262,144 tokens allocated, and production's position-generic body scores and
> ranks every allocated block at every position. Read "8K" below, where it is today's cost, as "any position at the 256K allocation": the
> top-k ranks 65,536 scores, the indexer reads 16.8 MB of block keys, and neither grows with the position. The first version of this
> correction said the cost stepped up at 2,050 tokens; that branch is behind `QSA_INDEXER_REGIME_SPLIT`, which is off.


Sources: `tt/qsa.py`, `reference.py::qsa_selected_token_mask`, `ttnn/qsa.py`, `ttnn/builder.py::Qwen38ResidentContext`, the profile
`~/flash-next-profile/run-20261217T171043Z/analysis/plain-8k-programs-chip0.csv`, kernel sizes from this spike's own JIT cache.

**What one QSA decode step computes** (24 query heads of 256, 2 key/value heads, 4 index heads of 128; a chip owns 6 query heads, their
one K/V head and one index head):
1. Projections of the 2,560-wide input: the index query and the raw index key (128 each), query and gate (6 x 512), key and value (256
   each). Then RMS norms and a partial rotation of q and k.
2. Appends: the token's K|V row to the cache, its raw index key to a 4-row ring; every fourth token the ring's mean, normed and rotated,
   becomes one **block key**.
3. **Index scoring:** every complete block of 4 tokens gets `sum over the 4 index heads of relu(q_h . key) / sqrt(128)`.
4. **Selection:** the 512 best blocks (budget 2,048 tokens), plus the 0 to 3 newest tokens that do not fill a block yet.
5. **Sparse attention:** softmax of `q . k / 16` over the selected tokens only, times their values; then the sigmoid gate and the output
   projection (2,560 x 1,536 a chip), summed over the chips.

**Work and bytes a chip, one QSA layer, one step** (BF16 rows as today):

| | 51 tokens | 8K | 32K | 256K |
|---|---:|---:|---:|---:|
| Dense projections, 13,440 weight tiles | 27.5 MB BF16, 14.6 MB BF8 | same | same | same |
| Complete blocks | 12 | 2,048 | 8,192 | 65,536 |
| Index scoring: block keys read (256 B each) | 3 KB | 0.52 MB | 2.1 MB | 16.8 MB |
| Selection: scores to rank | 12 (no choice) | 2,048 | 8,192 | 65,536 |
| Score exchange today (FP32, a chip's share) | 48 B | 8 KB | 33 KB | 262 KB |
| K/V rows gathered (1,024 B each: K 256, V 256 values) | 51 rows, 52 KB | 2,051 rows, 2.1 MB | 2.1 MB | 2.1 MB |
| Attention product, multiply-adds for 6 heads, both matmuls | 0.16 M | 6.3 M | 6.3 M | 6.3 M |
| Appends | 1.3 KB, plus 256 B every fourth token | same | same | same |
| The layer's K/V cache in DRAM | 52 KB | 8.4 MB | 33.5 MB | 268 MB |

- The gathered rows come in 512 runs of 4 consecutive rows (4 KB a run), scattered over the layer's cache.
- DRAM alone at its peak rate: the dense weights 32 µs (BF8) or 61 µs (BF16); the block keys 1 µs at 8K, 5 µs at 32K, 37 µs at 256K; the
  K/V rows 5 µs. So even at 256K the floor of a QSA layer's attention is about 75 µs with BF8 weights.

**Today's attention part, split with the profile** (8K, chip 0 kernel time, 815 µs a layer; at 51 tokens the same part measures 330 to
343 µs on the cut path, so about 470 µs of it is context):

| Group at 8K | µs | Share | Bound by |
|---|---:|---:|---|
| Selection: top-k over large indices 280, reshape 22, selection row 8, slice 5 | 315 | 39% | its own algorithm: ranking 2,048 scores takes 280 µs |
| Sparse attention: sparse SDPA 252, post attention 17 | 268 | 33% | its own kernel: 2.1 MB read and 6.3 M multiply-adds; DRAM alone is 5 µs |
| Index scoring: indexer score 71, score merge 9 | 80 | 10% | its own kernel at 8K (0.5 MB read); DRAM matters from 256K |
| Dense projections: merged matmul 46, output matmul 16 | 61 | 7.5% | **DRAM** (27.5 MB in 61 µs is DRAM's peak rate, so these weights are BF16 today) |
| Collectives: two all-gathers 25, reduce-scatter 18, widen 3 | 46 | 5.6% | **exchange and launch** |
| Tails: main tail 28, index tail 15 (norms, rotation, appends) | 44 | 5.4% | **launch**, mostly |

- So at 8K only 7.5% of QSA is DRAM-bound and 11% is exchange- or launch-bound. 82% sits in three programs whose time is their own.
- The profile gives no DRAM bytes for those three (they are tt-metal operations, not the model's fused programs), so their reads are
  from the arithmetic above, not measured.
- At 51 tokens the fixed groups (projections, collectives, tails) are about 150 µs, which leaves about 190 µs for the three large programs
  with almost no data: their floor today.

**Where the caches live and in what format.** As today, in DRAM, per layer and chip:
- the packed K/V cache, BF16 ROW_MAJOR `[context, 512]`: one 1,024-byte row a token (K then V), so a block's four rows are one 4 KB read;
- the block keys, BF16 TILE `[blocks + 32, 128]`: 32 blocks to a tile row of four tiles.
- **BF16 rows are kept.** Nothing below depends on an 8-bit row. A smaller row would halve the gather's bytes, which are not the bound.

**How it could run inside the loaded program** (a design, not built):

| Part | Where | How |
|---|---|---|
| Dense projections | the 40 streamers | as GDN's: units of 80 K-tiles; BF8 if accuracy allows, else BF16 at twice the bytes |
| Index scoring | the 40 streamers | the block keys stream like weights: a key tile (32 blocks x 32) times the four heads' queries as four columns gives 32 blocks' scores for all heads in 4 multiplies |
| Selection | scoring cores, then the hub | **local, then a small merge:** each chip scores a quarter of the blocks with all four heads (the queries are 256 B a chip to exchange), keeps at most 512, and only thresholds cross chips: three rounds of a 256-entry histogram, then the chosen block numbers (2 KB in all) |
| K/V gather and attention | 8 to 12 attention cores (or the streamers) | each core reads its share of the 512 runs and computes scores, `exp(s - max)`, and partial `sum e` and `sum e V`; the hub sums the partials. The maximum needs one small round inside the chip |
| Gate, output projection, sum over chips | hub, streamers, exchange | as GDN's |
| Appends | hub | one row write a token; the block key every fourth token |

- Local selection replaces today's gather of every score: at 256K a chip would read 4.2 MB of block keys instead of 16.8 MB and exchange
  about 3 KB instead of 262 KB. The merge never sees more than 2,048 candidates, at any context.

**Core roles and code size** (the limit is 69 KB of kernel code a core, all five processors together):

| Kernel set | Size a core | Note |
|---|---:|---|
| Hub, two GR pairs (this spike) | 54 KB | 15 KB left |
| Streamer (this spike) | 17 KB | 52 KB left: room for the scoring and projection phases |
| Today's sparse SDPA (reader, three compute, writer) | 35.4 KB | measured from the JIT cache |
| Today's indexer score | 13.2 KB | measured |
| Today's `gdn_step` | about 55 KB | **not verified:** the largest unnamed compute kernel in the cache is 48.4 KB and I take it to be this one |

- **GDN head cores cannot also carry QSA's attention with today's kernels:** 55 + 35 KB is over the limit. So the two need **disjoint core
  sets**, unless the GDN head kernel is rewritten much smaller. Disjoint sets fit: MoE 41 cores, GDN heads 12, QSA attention 8 to 12, a
  second hub 1, of 110 a chip.
- The hub has 15 KB left for two more kinds of layer. QSA's sequencing (five or six small exchanges, the merge, the appends) will not fit
  beside GDN's in that; a **second hub core** carries attention for both kinds.
- The streamers have room: scoring is a matmul with a relu and a row sum.

**Estimate for one QSA layer's attention in the loaded program** (µs; today 343 at 51 tokens, 815 at 8K):

| Part | 8K | 256K | Confidence |
|---|---:|---:|---|
| Dense projections | 35 to 60 | same | medium: DRAM-bound, BF8 or BF16 |
| Index scoring | 5 | 15 to 40 | medium |
| Selection, local with a merge | 30 to 45 | 35 to 50 | **low**: three exchange rounds and passes over the scores, none measured |
| K/V gather and attention | 25 to 40 | same | **low**: the latency of 512 scattered 4 KB reads is not known |
| Tails, gate, appends | 10 | same | medium |
| Exchanges | 25 | same | medium: six small ones at 3 to 4 µs |
| **Total** | **130 to 220** | **150 to 250** | within a factor of two, no better |

- Against today's 815 µs at 8K that is 4 to 6 times faster, and it would grow little with context where today's grows by 470 µs from 51
  tokens to 8K. Two of my estimates in this spike were wrong, and this one has more unmeasured parts than either.

**The one cheapest chip measurement:** the K/V gather. Time 512 scattered 4 KB reads from a 268 MB DRAM buffer, issued from 1, 8 and 40
cores, with the wall-clock stamps the kernels already use. It is one small reader kernel and one run, and it settles the part that sits on
the critical path at every context above 2K tokens and that I can least derive. The selection's passes can be estimated from the top-10
scan already measured (about 14 ns an element a processor).

## 9. Next steps

See `spike-report.md`. Stopped after 8q as main asked: chips idle, `qwen38-server-256k` down by the owner's instruction, snapshots untouched.
