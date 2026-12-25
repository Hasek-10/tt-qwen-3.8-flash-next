# Serving persistent decode

For 256K text and image serving use the [December 25 launch settings and HTTP benchmarks](../docs/releases/2026-12-25-persistent-256k.md). The sections below describe the earlier test build.

The [December 23 update](../docs/releases/2026-12-23-persistent-schedule.md) adds an opt-in
`qb2-low-latency` server preset and experimental verification at 2, 3 and 5 rows.
The earlier measurements below use the original presets.

This document describes how production's chat server (`tools/qwen38_chat_server.py`) decodes through the persistent
launches of this directory: what the server's persistent mode is, where each piece of it lives, how to start the test
build, and what it has shown on the chips.

**State.** The test build runs on the chips. It starts in about ten minutes, most of them spent loading the launches'
weights, passes production's start-up acceptance replay, and serves greedy text requests at 130 to 143 tokens a second at
every context up to 30K tokens, with 32,768 tokens allocated. With `--prefill-mode chunked` the prompt goes through
production's chunk bodies, with the routed experts computed on the launches' weight banks (section 5). Section 8 gives the
measured results and lists what has not run yet.

**The QSA launch's position.** The mode needs the QSA launch to read its position from the device
(`QsaStep.position_source = "device"`, section 6). A checkout whose `persistent/qstep.py` builds a `QsaStep` without a
`position_source` attribute cannot do that, and there the install stops with `NotImplementedError` before any hook is
installed or any weight loads. The test build starts only in a checkout that has the device-position launch.

**References** name a file and a function or class, never a line. Paths are relative to
`models/demos/blackhole/qwen38_flash_next/`.

## 0. Summary

Six facts about production's server decide how the launches sit in it:

1. **Every decode loop drives the chain through the same three calls**: `execute_head(residue)`, `refresh_ple_row`
   and `execute_tail(residue)` of `Qwen38TracedChain` (`tools/qwen38_chat_session.py`). The greedy loop
   (`Qwen38ChatSession._generate`), the host sampler and the device sampler (`tools/qwen38_sampling_step.py`) and the
   teacher-forced prefill (`_forced_step`) all use them. They replay 8 traces: 4 residue classes of the position
   modulo 4, times HEAD and TAIL. The launches are inside those traces when they are captured, so no loop changes.
2. **The position lives on the device.** It is a UINT32 scalar `P` (`Qwen38TTNNDevicePosition` in `ttnn/contracts.py`)
   that TAIL reads at its start and advances as its last op. A trace replays at every position of its residue class,
   so nothing a trace holds may depend on the position beyond its residue. The QSA launch therefore reads `P` itself.
3. **Production's construction requires today's resident experts**, and the launches bring their own quarter-expert
   layout, which does not fit in DRAM beside them (`NOTES.md` section 21, item 4). The mode builds today's model without
   the resident pairs (section 2). Everything that runs today's MoE on them is unavailable in the mode (section 5).
4. **Once the warm pass ends, no new program may compile.** The chain turns program-cache misses off after its warm
   pass and checks after the captures that the cache did not grow and that nothing was allocated. The launches are
   therefore installed before the warm pass, by the chain's install hook (section 3.2).
5. **Most decode state is shared as it is.** The launches read and write production's own K|V cache, compressed
   index, GDN recurrent state and GDN conv ring (`NOTES.md` section 23). One piece is kept apart: the open block's raw
   index keys live in the QSA hub's L1. Section 4 says what follows from that.
6. **A device failure ends the process, and production notices a hang late.** A failure inside a request poisons the
   session and the server exits with status 1; a hang is seen only after `--stall-seconds` (300 by default), and the
   exit then closes a mesh that may never close. The mode adds a step watchdog, an honest `/health` and a bounded
   close (section 7).

**What the mode is, in one paragraph.** `--persistent-decode` builds today's model with the builder's streamed expert
residency, installs the launches of `serving/install.py` on production's position-generic decode body through the
chain's install hook, and lets production's own warm pass, miss guard, 8 captures and decode loops run over them. It is
one request at a time. The default teacher-forced configuration is text only. Chunked prefill supports the opt-in vision tower.

## 1. How production runs a request

### 1.1 Start-up

- **The unit.** `qwen38-server-256k` starts `tools/run_qwen38_chat_server.sh --profile qb2 --host 127.0.0.1 --port 8002
  --allocated-context 262144 --mtp 4 --prefill-slab 2048 --snapshot-cache-gb 64`. Before it, `tools/reset_if_needed.py`
  resets the boards unless the newest run record says the last run stopped cleanly.
- **Main.** `main` in `tools/qwen38_chat_server.py` claims the port, opens the 1x4 mesh (`open_partition_b_mesh`),
  builds the chain (`construct_chain`), runs the optional acceptance replay and agreement records, writes the READY
  marker and serves. With `--serve-device-socket` it serves the lane scheduler on a Unix socket instead of HTTP (the
  device daemon of the two-process server, lanes only).
- **The chain** (`Qwen38TracedChain.open`) starts up in this order:
  1. `builder.build_target()`, then `require_expert_residency`.
  2. The MTP admission and build, with `--mtp`.
  3. `model.allocate_generic_state`, which also builds the resident RoPE table and the QSA position constants.
  4. **The install hook**, `install_hook(builder, built_target, state)`, when the caller gave one (section 3.2).
  5. The chunk, long-chunk and slab states, the MTP states, the snapshot buffers, the persistent token row and
     `prepare_generic_decode_inputs`.
  6. **The warm pass**, eager: four positions, each gated on the device position, on the resident PLE row against the
     host oracle and on the device's greedy resolve. Then `warm_hook`.
  7. The MTP warm rounds, the chunk and slab warm passes, and a snapshot round trip.
  8. `reset_and_seed`, then **the miss guard**: `set_program_cache_misses_allowed(False)`.
  9. The 8 decode captures (`model.capture_decode_generic`), then the chunk, slab and MTP captures.
  10. The program-cache count is checked unchanged, and `verify_traces_before_replay` checks with the allocation
      tracker that no buffer allocated since the first capture is still alive.

  The traces hold every address, so nothing on the serving path may allocate after this.

### 1.2 One request

`Qwen38ChatSession.complete` handles one request. It refuses a poisoned session, picks a reuse plan (the multi-snapshot
cache, the committed prefix, the prompt-end snapshot, or a reset), prefills all prompt tokens but the last, forces the
last one as the first decode replay, and generates. The 1-row loops run under `loop_guard`, which forbids every host
transfer but the PLE row write and the token-row read, and forbids `synchronize_device`. At the end it checks the
device position against the committed length; any exception poisons the session.

### 1.3 The position-generic decode step

- **HEAD** (`Qwen38TTNNTextModel.forward_decode_generic_head`, `ttnn/model.py`) is the device-token embedding and
  layer 0. It reads no position and no host-written input, so the greedy loop enqueues HEAD(t+1) before the host has
  the token.
- **TAIL** (`forward_decode_generic_tail`) derives the RoPE rows and the QSA position inputs from the device position
  (`model._position_derive` when the fused `position_derive` program is bound, the composed chain otherwise), runs
  layers 1-47 (layer 1 adds the PLE row the host wrote behind HEAD), the final mixer, the LM head and the caller's
  epilogue, and advances the position as its last op.
- **A layer** (`Qwen38TTNNDecoderLayer.forward_decode_generic`, `ttnn/layer.py`) runs the PLE, the attention GR read,
  the attention (GDN through `forward_decode`, the method the eager body calls too; QSA through
  `forward_decode_generic`), and `_route_through_gr_and_moe`, which both bodies share.
- **HEAD to TAIL.** Layer 0's output residual crosses the two traces as one tensor that must meet
  `GENERIC_HEAD_HANDOFF` (BF16 tiles in DRAM, `[1, 4, 1, 640]` a chip). Each HEAD capture allocates it and the capture
  keeps it for the traces' life.

### 1.4 The device state between steps (per chip)

| State | Tensor and layout | Written |
|---|---|---|
| Position | UINT32 `[1,1,1,1]` scalar, a ones row, a block-start mask row, the rotary shift `S` | TAIL's last op; the host only through `reset` |
| K\|V cache, per QSA layer | `packed_kv_cache` BF16 ROW_MAJOR `[A, 512]`, pair-grouped; a row is V then K | production: staging row `P % 32`, then the 32-row staging tile at row `P & ~31`; the launch: row `P` directly |
| K\|V staging | `kv_staging` BF16 TILE `[32, 512]` | production only; the launch does not read it |
| Compressed index | `compressed_index_cache` BF16 TILE `[A/4 + 32, 128]`, replicated | row `P // 4`; final once the block completes |
| Raw index-key ring | production: `raw_key_ring` BF16 TILE `[32, 128]`; the launch: a tile a QSA layer in its hub's L1 | slot `P % 4` |
| GDN recurrent, per GDN layer | FP32 `[1, 12, 128, 128]` | in place, on both paths |
| GDN conv ring | 4 BF16 `[1, 1, 1, 2560]` slots and a host-side `conv_phase` | slot `phase`, on both paths |
| PLE conv ring (layer 1) | 4 slots | today's PLE ops |

Production's prompt-end snapshot (`model.allocate_generic_snapshot`) copies the GDN recurrent state and conv slots,
the QSA staging tile and raw-key ring, and the PLE slots, but not the caches; a restore sets every conv phase to
`P % 4`.

## 2. Construction without the resident experts

The builder (`Qwen38TTNNBuilder`, `ttnn/builder.py`) has two expert residencies. "resident" loads every routed expert
pair onto the devices. "streamed" builds the same model with a single-slot streamer that the persistent decode never
calls, because the route launch replaces `_route_through_gr_and_moe`. The harness has always built the streamed model.
The mode makes production's construction ask for it, in these places:

| Place | In the mode |
|---|---|
| `prepare_live_decode_diagnostic`, `Qwen38PreparedLiveDecodeDiagnostic` (`tools/live_decode_diagnostic.py`) | `expert_residency="streamed"`; a CPU-staged BF4 corpus is refused, because its compatibility record and its resident owner are the resident builds' |
| `runtime_admission.prepare_cpu` | prepares the streamed build when `args.persistent_decode` is set |
| `construct_chain` (`tools/qwen38_chat_session.py`) | refuses a preparation and a mode that disagree |
| `require_expert_residency`, called by `Qwen38TracedChain.open` | a persistent chain needs the streamed build with no pair loaded; every other chain still needs all 48 resident |
| `Qwen38TracedChain.close` | a persistent chain has no resident experts to close |

The builder still verifies that the BF4 expert cache is complete (`require_complete_backbone_bf4`), whatever the
residency, and `construct_live_decode_diagnostic` converts the layers an empty cache lacks. The mode never reads the
experts, so a filled cache costs only its verification.

These still assume resident experts and are not used by the mode: `Qwen38BF4ConsumerCompatibility` and the corpus
branch of `construct_live_decode_diagnostic`; `construct_live_ordinary_session`, `decode_live_one_token` and
`close_live_ordinary_owner` (the ordinary session); and the MTP and lane admissions, which budget against the
resident build.

## 3. Where the launches sit inside the server

### 3.1 The hooks on the generic body

`serving/install.py` builds the launches and installs them; `install(model, state, preset="best",
qsa_position="device", body="generic")` is what the mode calls. `Options` holds every switch under `full.py`'s flag
names, and `PRESETS["best"]` is the validated build of `README.md`. The harness calls the same function with
`body="eager"`, so the server decodes with the objects the harness validated.

| Hook | Replaces | On the generic body |
|---|---|---|
| `OneShot.install` | `layer._route_through_gr_and_moe` | the same hook: both bodies call it |
| `OneShot.install_read` | `attention_gr.read` | the same hook |
| `install_project`, `install_out` | GDN `_all_gather_hidden`, `_project`, `_out_project` | the same hooks: generic GDN is `forward_decode` |
| `GdnRoute.install` | `gdn._step` and the route launch | the same hook |
| `install.install_generic_qsa` | `attention.forward_decode_generic` | the generic twin of `QsaStep.install`: it takes the generic state, hands back the launch's output tensor, and gives the launch the position's residue class |
| `install.bind_tail_inputs` | `model._position_derive` | TAIL derives no RoPE rows and no QSA position tensors once every QSA layer is the launch; it hands the layers `TailRope` (empty) and `TailPosition(residue)` |
| `OneShot.keep_tensors` | `_deallocate_unique` and friends | the same patch: the fixed launch tensors outlive the traces |
| `ple_row.FullRow`, `ple_proj.PleProj` | the PLE's upload, tilize, gather and projections | the same hooks; the chain writes each token's row in the upload's form (section 3.3) |
| `lm_head.LmHead` | `model.model_io.lm_head` | the same stand-in; the epilogue's candidates and resolve run on its logits row |

Three things are specific to the generic body:

- **The residue class.** The host of a generic step knows the position only modulo 4: it is the GDN ring phase the
  capture for a residue binds. `install.tail_residue` reads it from the TAIL's GDN layers, which have not run yet when
  TAIL starts, and refuses a state whose TAIL layers disagree.
- **The HEAD/TAIL handoff.** Layer 0's route hook hands on a copy of the launches' residual tensor (`clone_out`), as
  in the harness. That copy is HEAD's output. `install.require_head_handoff` checks the residual tensor against
  `GENERIC_HEAD_HANDOFF` at install time. On the mock cluster the real tensor meets the contract and its `ttnn.clone`
  keeps the contract and the hidden-sharded topology.
- **Every warm pass runs all 48 layers.** A launch ends with the next layer's attention GR read and, before a GDN
  layer, its projection. Production's later warm passes run a subset of the layers; a skipped layer would hand the
  layer after it an input computed for another, so a persistent chain warms every layer at every position.

### 3.2 When they are installed

`Qwen38TracedChain.open` calls `install_hook(builder, built_target, state)` after the target build and the generic
state's allocation, and before every other state, the prepared decode inputs, the warm pass, the miss guard and the
captures. The mode's hook is `PersistentDecodeMode.install_hook` (`serving/server_mode.py`). The place is fixed from
both sides:

- **After the generic state**, because the QSA launch reads the state's position scalar and `layer_route` builds its
  templates from the launch's parts at install time. The generic state is DRAM only, so the launches' L1 (the hub
  region on every core) is still the first L1 taken after the build.
- **Before the prepared inputs**, because the PLE row is uploaded through the PLE module's methods, which the full-row
  upload replaces; **before the warm pass**, so that it compiles the launches' programs while misses are allowed; and
  **before the captures**, so that the traces record the launches.

Inside the hook the order is the harness's: the L1 tensors, the hooks, a probe step, the weights, the fused launches,
the remaining options. The probe step (`server_mode.probe_generic_step`) is one step of the generic body with the
launches left out and today's QSA attention in place. It builds every program that stays today's beside the launches'
L1, so a program that does not fit fails about a minute after the build instead of after the weights have loaded.
`QWEN38_PERSISTENT_PROBE=0` skips it.

### 3.3 What differs from the harness

| | Harness (`full.py`) | Server in the mode |
|---|---|---|
| Body | eager `forward_decode` | generic HEAD and TAIL, 8 traces replayed at every position of a residue class |
| Position | a host integer, given to the QSA launch as runtime arguments | on the device; the QSA launch reads the scalar |
| State | `model.allocate_state()`, allocated after the install | the generic state at fixed addresses, allocated before the install |
| RoPE table | built for the launch | the model's resident table, built with the generic state |
| PLE row | a new device tensor a token | one device tensor, rewritten in place: `Qwen38TracedChain.ple_host_row` gives the host tensor in the installed upload's form (`install.full_ple_host_row`: a replicated tile, 163,840 bytes a chip a token, against production's 1,280) |
| Prefill | none: every prompt token through the decode step | the same: production's teacher-forced mode |
| Checks | `--qsa-check` reads the device after every launch | none in the loop: the loop guard forbids the reads, and `install` refuses a checker on the generic body |
| Mesh | the harness's device parameters, two command queues | `open_partition_b_mesh`: the profile's route order, one command queue |
| A hang | `oneshot.guarded` exits 3 for a board reset | the step watchdog, section 7 |

## 4. Shared state, and the one piece kept apart

`serving/state_map.py` holds the index maps and numpy models of both write rules, and `serving/test_state_map.py`
checks them, partly against production's and the launches' own functions.

**What is the same.** The K|V cache is one tensor with one layout: production leaves rows `0 .. P - 1` complete and
the launch writes row `P` directly. The compressed index is one tensor; blocks below `P // 4` are final on both paths.
The GDN recurrent state and conv ring are the same tensors, and the phase stays `P % 4` on both paths. The PLE's state
is today's. A persistent chain therefore resets with production's own `reset_and_seed`.

**What is kept apart.** The QSA launch keeps the open block's raw index keys in its hub's L1, one tile a QSA layer,
and production's snapshot does not hold it. Two rules follow, and both are the same rule the harness uses when the
launch takes over a prefilled context (a multiple of four):

- **A reset needs nothing.** At a block boundary no key is open: the four slots are all written before the block's key
  is taken.
- **The prompt-end snapshot is restored only at a block boundary.** `PersistentDecodeMode.restorable` allows a restore
  where the snapshot's position is a multiple of 4; elsewhere `Qwen38ChatSession.reusable_prefix` resets and the
  prompt is prefilled again. Continuing the committed prefix is never a restore: the launch's state is live.

**What a mixed process would need.** Handing the state to production's body, or taking it over inside a block, needs
the K|V staging tile rebuilt from the cache and the ring copied between the two layouts
(`state_map.handoff_plan`: at most 49,152 bytes a chip toward the launches, and at most 761,856 plus 147,456 back). The
mode does neither: it runs no production decode body. `serving/adapter.py` models the mixed lifecycle on the CPU.

## 5. The mode's limits

A persistent chain holds no resident experts, so nothing that runs today's MoE on them can be served.
`server_mode.apply_mode_limits` holds the server's command line to that before any other check reads the flags, and the
launcher does the same.

| What | In the mode | Why |
|---|---|---|
| `--mtp` | refused | the launches decode one row a step; the MTP layer and its verify rows run today's MoE |
| The chunked prefill | on with `--prefill-mode chunked`; without it every prompt token goes through the decode step (`--prefill-mode teacher_forced`, the launcher's default in the mode) | the chunk bodies run production's code, and their routed experts run on the launches' quarter-expert banks (`expert_rows`, `serving/prefill.py`); the chunked part ends on a QSA block boundary, and the prompt's last tokens go through the decode step |
| `--prefill-slab`, `--prefill-tail-slabs` | refused | a slab is one MoE call over many 128-row chunks, and `expert_rows` takes one chunk's rows |
| `--snapshot-cache-gb`, `--snapshot-cache-reserve-gb` | refused | its snapshots sit on the slab boundaries, and they do not hold the QSA launch's open-block keys |
| `--lanes` and its options, `--serve-device-socket` | refused | the lanes are the MTP lane chain; the device daemon serves the lanes |
| Vision | set `QWEN38_PERSISTENT_VISION=1` with chunked prefill | the tower is admitted against live free DRAM before trace capture |
| `--bf4-corpus` | refused | a CPU-staged corpus is bound for the resident builds |

What is asked for by name is refused, all at once and each with its reason, because a start that silently dropped
`--mtp` would be measured as if it had it. What is only the server's default is turned off and logged. Sampling stays
available through the host sampler over the candidate row. The fused device sampler would allocate a 31,040-byte history buffer in the decode workspace.

**The chunked prefill on the banks.** Production's chunked prefill computes the routed experts on the resident expert
layout, which does not fit in DRAM beside the launches' quarter-expert banks. In the mode, every backbone layer's expert
streamer yields that layer's banks, and `expert_rows` computes a chunk's routed experts on them: core c of a chip takes the
experts e with e mod C = c, groups each expert's rows by 32, and writes each row's output to production's local-combine
buffer, after which production's weighted reduce runs as it does today. One launch a layer uses 110 cores a chip and 296,032
bytes of L1 a core; on layer 3's real banks it matches a float64 reference to PCC 0.999997 on all four chips. The chunk
bodies need the L1 that the QSA hub's region holds between decode steps, so `HubRoom` frees that region around every eager
chunk body and chunk capture, allocates it again at the same address, and restores its contents (`serving/prefill.py`).

A prefill through the decode step costs a step a token, about 6.8 ms a token at 1K and 7.5 ms at 30K. Section 8 compares the
two forms with the served path.

## 6. The QSA launch's position

`serving/position.py` derives everything a step at `P` needs, and `test_position.py` shows which of the QSA launch's
values change inside a residue class.

| Value | Within a residue class | With the position on the device |
|---|---|---|
| `tail_rows`, `completing`, the ring slot, `places` | fixed | runtime arguments, from the residue |
| `position` (RoPE rows, cache row, block index) | varies | the hub reads the scalar at the launch's start |
| `complete` (the blocks to score) | varies | the hub derives it and sends it to the streamers |
| key tile rows a streamer scores | varies every 128 positions | each streamer derives its rows from the count |

`install` sets `QsaStep.position_source = "device"` and `QsaStep.position_tensor = state.position.scalar` right after
the step is built. The generic twin then gives the launch the residue class as its position argument. GDN needs
nothing: its slot addresses depend on `P % 4` alone, which is what production's residue traces already bind. The route
launch does not depend on the position.

`qsa_position="args"` remains the harness's: the host rebuilds the launch's arguments for every token, and a captured
trace holds one position. `install` refuses it on the generic body.

## 7. Hangs: the watchdog, `/health` and the bounded close

**What a hang looks like.** A launch spans a whole layer. A hang is a core waiting on a semaphore or a fabric credit
that never arrives; the command queue stalls behind it and the next blocking device call never returns. The hubs' L1
and the counters are left mid-update, so the request cannot resume even on a freed device.

**The policy** is `lifecycle.decide`. For a hang: answer the request with 500, mark the server unhealthy, exit with
status 1 after closing the mesh with a bound of 30 s, and let the supervisor's reset be a recorded one. For a device
error or a state mismatch: production's poison rule, with production's own close. A request error changes no state.

**In the server**, behind the mode only:

- **The step watchdog.** `PersistentDecodeMode.start_watchdog` wraps the chain's per-step primitives
  (`lifecycle.WATCHED_CHAIN_CALLS`: every call a request's device loop makes on the chain) so that each call is one
  watched unit (`lifecycle.DeviceWaitWatch`), and starts a monitor thread (`lifecycle.HangMonitor`). The deadline is 50
  times the longest healthy unit, at least 2 s and at most `--stall-seconds`. The longest unit is the 16 steps between
  two event waits of the forced prefill, at 10.2 ms a step: 8.2 s. The watchdog starts before READY and watches served
  requests. The existing stall watchdog stays; it cannot be this short, because `--stall-seconds` must exceed the
  socket timeout.
- **On a hang** the monitor thread records the evidence in the run's report and log (the call, the committed
  position, the request, the watchdog's counters), answers the client from its own thread (the request's device thread
  never returns to do it), and sets the server's `fatal`, which ends `serve_forever` at its next poll.
- **`/health`** answers 503 `unhealthy` with the reason once `fatal` is set or the session is poisoned, and carries the
  mode's record and the watchdog's counters (`_health_overlay`). Without the mode the document is what it was.
- **The bounded close.** After a hang, `main` closes the mesh through `lifecycle.bounded_call` with the policy's
  bound. If the close does not return, the fabric is left alone, the run's records are written, and the process leaves
  with status 1 without the interpreter's teardown.

**Not watched:** the chain's open (the build, the install, the warm pass, the captures), the start-up acceptance
replay, and the sampling loops' own row reads. A hang there is seen by the stall watchdog once serving has started, or
not at all during start-up: the phase markers in the run directory say how far the start came.

## 8. What has run on the chips, and what has not

**What a start does.** The test build starts in about ten minutes. Most of that time loads the launches' weights, about
10.5 s for each of the 48 layers. Then the warm pass runs and the eight decode traces are captured in 1.36 s. After the
captures, 21.2 GB of a chip's 34.2 GB of DRAM is allocated. These risks held on the first start:

- The launches run inside production's split HEAD and TAIL trace captures, and the allocation tracker's check after the
  captures passes.
- The QSA launch takes its position from the device scalar in every replay, so one trace decodes right at every position
  of its residue class. On the harness this launch is bit-equal to the runtime-argument build at 51 tokens and at 2,088.
- The generic body's remaining programs fit in L1 beside the hub's region, and no program misses the cache after the warm
  pass.
- The mesh opens as the server opens it, with one command queue and the profile's route order.

**The start-up acceptance replay** (`--acceptance`, with `--prefill-mode chunked`). The server replays the twelve shipped
greedy records before it reports READY. The gate passes: the `json` record matches all 96 tokens, and every prompt's first
token equals the CPU reference's. Ten of the twelve first divergences equal the harness's, which fed its prompts through a
different prefill. The `document` record, 2,228 prompt tokens, is skipped on a server without `--prefill-slab`.

**Time to the first token and decode speed** (`tools/evals/decode_ctx.py`, greedy, three requests a size, 32,768 tokens
allocated; the served path is production's unit at 262,144 with `--mtp 4`):

| Prompt tokens | TTFT, chunked prefill | TTFT, prefill through the decode step | Decode, tokens a second | Served path: TTFT, tokens a second |
|---:|---:|---:|---:|---|
| 1,021 | 1.41 s | 6.99 s | 142.8 | 1.56 s, 49.2 |
| 2,044 | 2.66 s | 14.16 s | 131.7 | 3.01 s, 47.2 |
| 8,189 | 10.30 s | 60.41 s | 131.4 | 6.67 s, 44.5 |
| 16,381 | 20.60 s | 122.22 s | 131.1 | 11.23 s, 51.9 |
| 30,716 | 38.62 s | 231.04 s | 130.4 | 20.57 s at 32K, 48.6 |

- **Decode** runs at 130 to 143 tokens a second, flat from 2K to 30K, which is 2.6 to 2.9 times the served path with MTP-4. A
  token takes 7.63 ms through the server against the harness's 7.35 ms step at 8K: the server's own work a token (the token
  row, the PLE row's host write and the greedy readback) is about 0.3 ms.
- **The first token** comes sooner than on the served path up to 2K prompt tokens and 1.5 to 1.9 times later from 8K on,
  about 1.26 ms a prompt token. The served path uses slabs there: one MoE call over many 128-row chunks reads each expert's
  weights once for the slab. `expert_rows` at slab rows is the next step for the prefill.
- **Power** (hwmon, 1 Hz): 142.4 W idle with the test server up, the same as the served path's 142.1 W. Decoding a 2K prompt
  draws 185.0 W on average and 194 W at most at 131.9 tokens a second, which is 1.40 J a token against the served path's
  4.0 J (190.4 W at 47.2 tokens a second).
- **Requests in sequence.** The replay's twelve prompts and the sweep's sixteen requests each ran in one process, with no
  error.

**What has not run yet**, most risky first:

1. **262,144 tokens allocated.** The test build has run at 32,768. Production's allocation also changes the QSA launch's
   cache addresses and the DRAM left for the chunk bodies.
2. **A1 through the test build** (`--with-sampling`, `--agreement-reference`): the 36-item corpus's top-1 and first
   divergence against the HF reference.
3. **The watchdog's deadline and the close after a hang.** Whether 8.2 s ever trips on a healthy step, and whether
   `close_mesh_device` returns on a wedged device.
4. **A restore at a block boundary** (section 4). The snapshot cache is refused in the mode, so this has run only as the
   device-free tests' model of it.
5. **Prompts longer than 2,048 tokens through a slab**, which needs `expert_rows` at slab rows.

## 9. Starting the test build, and its gates

The launch script is `serving/run_test_server.sh`. It starts production's server through production's launcher with
`--persistent-decode`, on `127.0.0.1:8012`, with 32,768 tokens of allocated context, without sampling, and with its own
cache root, `~/flash-next-persistent/serve-cache`. It sets `QWEN38_FUSED=final_mixer`, the validated build's switch.
It refuses to start while the unit `qwen38-server-256k` or `qwen38-server` is active, or while any process holds a
Tenstorrent device. It resets no board and starts or stops no unit.

```
cd ~/flash-next-persistent/flash-next
models/demos/blackhole/qwen38_flash_next/persistent/serving/run_test_server.sh
```

- Run it from the checkout that holds the build: the launcher admits only a ttnn built in its own checkout.
- `--dry-run` runs the checks and prints the launcher command without starting it.
- `QWEN38_TEST_BF4_CACHE=DIR` links an existing BF4 expert cache into the cache root. Without it the first start
  converts the 49 expert layers on the chips before the model builds.
- Launcher options pass through: `--prefill-mode chunked` runs the prompt through the chunk bodies on the launches' banks
  (section 5), `--acceptance` replays the shipped greedy records before READY, `--serve-seconds N` stops the server after N
  seconds, and `--with-sampling` keeps the launcher's sampling. The measured runs of section 8 used
  `--prefill-mode chunked --acceptance`.
- The run directory is under `serve-cache/runs/`. Its `phase-markers.jsonl` says how far a start came, `READY` carries
  the mode's record, and `result.json` says how the run ended.

The gates, in order, and where each stands. Section 8 has the measurements.

| Stage | What | Gate | Result |
|---|---|---|---|
| 1 | the device-position launch on the harness | bit-equal to the runtime-argument build at 51 consecutive tokens and around position 8,192; one trace replayed across a 128-position row boundary | passed: bit-equal at 51 tokens and at 2,088; the server's replays decode right at every position |
| 2 | the test build's first start | the probe step passes; the warm pass's gates, the miss guard and the trace check pass; READY; `/health`; one streamed completion; time to first token and tokens a second recorded | passed: READY in about ten minutes; TTFT and tokens a second in section 8 |
| 3 | A3 through the test build | the 12 pinned greedy prompts' first divergence, compared with a production run in teacher-forced mode at the same allocation in the same window | passed: the `json` record 96 of 96; ten of twelve first divergences equal the harness's |
| 4 | A1 through the test build (`--with-sampling`, `--agreement-reference`) | the 36-item corpus's top-1 and first divergence against the HF reference, beside a production run in forced mode | not run |
| 5 | 262,144 allocated, long prompts | A3 again, and the step time at 8K and 32K positions | the step time to 30K at 32,768 allocated; 262,144 not run |
| 6 | a prefill for the launches, then snapshots and MTP | its own design: a chunk form of the persistent MoE, or a prefill MoE on the quarter-expert layout; the raw-key ring in DRAM, so that snapshots hold it | the chunked prefill runs on the banks; slabs and snapshots not built; MTP designed in `b1/MTP5.md` |

## 10. The package (`persistent/serving/`)

| File | What |
|---|---|
| `install.py` | `Options`, `PRESETS`, `install`: the launches built and installed on the eager or the generic body; the generic QSA twin, the TAIL inputs, the handoff check, the full-row host tensor |
| `server_mode.py` | `PersistentDecodeMode`: the chain's install hook, the probe step, the PLE row's form, the snapshot rule, the mode's limits, the watchdog's start, `/health`'s record |
| `lifecycle.py` | phases and transitions, `StepWatchdog`, `decide` (the failure policy); for a server process `DeviceWaitWatch`, `watch_chain`, `HangMonitor`, `bounded_call` |
| `prefill.py` | the chunked prefill on the launches' banks: `Banks` and `BankSource` (each layer's banks from its expert streamer), the routed experts through `expert_rows`, `HubRoom` (the hub's region freed around a chunk body), `forced_tail` (the prompt tokens left to the decode step), the L1 map logged at install |
| `position.py` | step arguments from `P`, the rows plan in closed form, the hub ring places, the takeover rule |
| `state_map.py` | the K\|V row location, both write rules, the staging rebuild, the ring images both ways, `handoff_plan` with byte counts |
| `adapter.py` | a CPU model of a server that mixes production's body and the launches (prepare, handover, step, hand back, recover); the mode does not use it |
| `run_test_server.sh` | the test build's launch script |
| `_source.py` | loads one function from a source file without importing its module |
| `test_*.py` | device-free tests; no module of the package imports ttnn when it is imported |

The tests run with
`bin/offchip LANE py -m pytest -q -p no:cacheprovider models/demos/blackhole/qwen38_flash_next/persistent/serving`.
`test_install.py` compares `install` with the wiring `full.py` held inline, call for call, on 24 command lines.
