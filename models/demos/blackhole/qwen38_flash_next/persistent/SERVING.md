# Serving the persistent decode path: integration design (lane 3, off-chip)

2026-12-19. Written from the code only: no server was started and nothing ran on the chips. The adapter skeleton and its
CPU tests are in `persistent/serving/`.

**How to read the references.** Production paths are relative to
`/data/flash-next/models/demos/blackhole/qwen38_flash_next/`; production is at e4b2ab5fb9, and this checkout holds the
same files at the same lines (`tools/qwen38_chat_server.py` and `tools/qwen38_chat_session.py` were compared byte for
byte). Paths that start with `persistent/` are the spike's, at 08660ef3a7. `NOTES.md` and `BUILDER-NOTES.md` are the
spike's notes. The tt-metal C++ paths are relative to the repository root. "The unit" means `qwen38-server-256k`, read
with `systemctl cat`.

## 0. Summary

These six facts about today's server decide the design:

1. **Every decode loop drives the chain through the same three calls.** These are `execute_head(residue)`,
   `refresh_ple_row` and `execute_tail(residue)`. The greedy loop (`tools/qwen38_chat_session.py:1294-1306`), the host
   sampler (`tools/qwen38_sampling_step.py:899-906`), the device sampler (`tools/qwen38_sampling_step.py:999-1014`)
   and the teacher-forced prefill (`tools/qwen38_chat_session.py:1138-1152`) all use them. They replay 8 traces: 4
   residue classes times HEAD and TAIL (`tools/qwen38_chat_session.py:2604-2612`). If the persistent launches are
   inside those traces when they are captured, no session code changes.
2. **The position lives on the device.** It is a UINT32 scalar `P` that TAIL reads at its start and advances as its
   last op (`ttnn/contracts.py:552-575`, `ttnn/model.py:2534-2545` and `2574`). A trace replays at every position of
   its residue class. The persistent QSA launch takes `P` as a runtime argument (`persistent/qstep.py:283-286, 309,
   324, 336`), and a trace bakes runtime arguments in. Eight of its values change inside a residue class (section 5),
   so the launch cannot be replayed from production's traces as built.
3. **The server's construction requires today's resident experts.** It checks this in three places
   (`tools/live_decode_diagnostic.py:358-361` and `573`, `tools/qwen38_chat_session.py:2998-3002`). The persistent
   launches use the quarter-expert layout instead, and the two layouts do not fit in one process (NOTES.md section 21,
   item 4). The chunked prefill uses the resident experts, so a hybrid process has no chunked prefill.
4. **Once the warm pass ends, no new program may compile.** The chain turns program-cache misses off after the warm
   pass (`tools/qwen38_chat_session.py:3621-3624`). After capture it checks that the cache count is unchanged and
   that nothing was allocated (`tools/qwen38_chat_session.py:3926-3932`). The persistent launches therefore have to be
   installed before the warm pass. The existing `warm_hook` runs after it (`tools/qwen38_chat_session.py:3354-3357`),
   which is too late. Changing a runtime argument's value does not cause a miss: `generic_op` hashes how many runtime
   arguments there are, not their values
   (`ttnn/cpp/ttnn/operations/generic/device/generic_op_device_operation.cpp:53-68`).
5. **Most decode state is shared as is.** The persistent launches already read and write production's own K|V cache,
   compressed index, GDN recurrent state and GDN conv ring (NOTES.md section 23; `persistent/gdn_route.py:161`).
   Production keeps two pieces in places the launches do not: the K|V staging tile and the raw index-key ring. The
   launch keeps the open block's raw keys in the QSA hub's L1. Section 3 gives the handoff and its cost: at most 48 KB
   a chip toward the persistent path, and at most 0.9 MB a chip back.
6. **A device failure ends the process, and a hang is caught late and may not end it.** A failure inside a request
   poisons the session and exits the server with status 1 (`tools/qwen38_chat_session.py:2055-2058`,
   `tools/qwen38_chat_server.py:1405-1414` and `890-894`). systemd then restarts it, and `reset_if_needed.py` resets
   the boards. A hang is detected only after `--stall-seconds`, which defaults to 300 (`run_qwen38_chat_server.sh:78`,
   `tools/qwen38_chat_server.py:1236-1259`). The exit path then calls `close_mesh_device` even when the device may be
   wedged (`tools/qwen38_chat_server.py:3626-3631`). Meanwhile `/health` keeps answering 200 "ready"
   (`tools/qwen38_chat_server.py:1028-1033`).

**The proposal in one paragraph.** Start with a test build of the server that changes as little as possible:

- no MTP, no chunked prefill, and no snapshot cache;
- a teacher-forced prefill through the persistent step itself;
- the persistent hooks installed before the warm pass, through a new `install_hook` (`proposals/0001`).

That build needs one kernel change first: the QSA launch must read `P` from the device position scalar instead of a
runtime argument (section 5). Then today's 8 traces capture the persistent launches, and every loop in the session runs
unchanged. A3 and then A1 through that build are the gates. Production's chunked prefill, MTP and snapshots come later,
behind their own blockers (section 6).

## 1. How production runs a request today

### 1.1 Start-up

- **The unit.** ExecStart is `run_qwen38_chat_server.sh --profile qb2 --host 127.0.0.1 --port 8002
  --allocated-context 262144 --mtp 4 --prefill-slab 2048 --snapshot-cache-gb 64`, with `Restart=on-failure`,
  `RestartSec=30`, `TimeoutStartSec=900` and `TimeoutStopSec=180`. Its first `ExecStartPre` runs `reset_if_needed.py`.
  That script resets the boards with `tt-smi -r`, which takes about 43 s, unless the newest run record says it stopped
  cleanly (`tools/reset_if_needed.py:1-20`).
- **Main.** `main` (`tools/qwen38_chat_server.py:2797`) claims the port, opens the 1x4 mesh, and builds the chain with
  `construct_chain` (`tools/qwen38_chat_server.py:3244`). It then runs the optional acceptance replay and agreement
  records, writes the READY marker (`tools/qwen38_chat_server.py:3569`), and calls `serve_forever` (`:3573`).
- **The chain** (`Qwen38TracedChain.open`, `tools/qwen38_chat_session.py:2862`) starts up in this order:
  1. `build_target` (`:2993`) and the resident-expert check (`:2998-3002`).
  2. The MTP admission and MTP build, when `--mtp` is set (`:3008-3047`).
  3. `allocate_generic_state` (`:3049`), then the chunk, long-chunk and slab states, the MTP states, the snapshot and
     the persistent token row, and `prepare_generic_decode_inputs` (`:3216`).
  4. **The warm pass**, eager:
     - position 0 runs all 48 layers, and positions 1-3 run a layer subset (`ttnn/model.py:2465-2467`);
     - each position is gated on the device position, on the resident PLE row against the host oracle, and on the
       greedy resolve (`tools/qwen38_chat_session.py:3255-3300`);
     - then `warm_hook` runs (`:3354-3357`).
  5. The MTP warm rounds, the chunk and slab warm passes with both hand-off forms, and a snapshot round trip.
  6. `reset_and_seed`.
  7. **The miss guard**: `set_program_cache_misses_allowed(False)` (`:3621-3624`).
  8. The 8 decode captures (`capture_decode_generic`, `:3678`), then the chunk, slab and MTP captures.
  9. The program-cache count is checked unchanged (`:3926`), and `verify_traces_before_replay` checks with an
     allocation tracker that nothing was allocated (`:3932`).

  The traces bake in every address, so nothing on the serving path may allocate after this.

### 1.2 One request

`Qwen38ChatSession.complete` (`tools/qwen38_chat_session.py:1776`) handles one request:

- It refuses a poisoned session (`:1852-1853`).
- It picks a reuse plan: the multi-snapshot cache, the committed prefix, or a reset (`:1870-1876`).
- It prefills all prompt tokens but the last, then teacher-forces the last token as the first decode replay
  (`:1932-1935`). The prefill is chunked when enough rows remain after the alignment steps (`_prefill_chunked`,
  `:1191-1250`); otherwise every token is a forced 1-row step (`_forced_step`, `:1138-1152`).
- It generates:
  - greedy requests with `_generate` (`:1252-1312`);
  - on an `--mtp` server, greedy chunked requests with `_generate_mtp` (`:1321`);
  - sampled requests with `generate_sampled` or `generate_sampled_on_device` (`tools/qwen38_sampling_step.py:831`
    and `917`).

  The 1-row loops run under `loop_guard` (`tools/qwen38_chat_session.py:2643-2648`). It forbids every host transfer
  except the PLE row write and the token-row read, and it forbids `synchronize_device`
  (`tools/resident_decode.py:30-53`, `118-156`).
- It checks the device position against the committed length (`tools/qwen38_chat_session.py:2049-2054`). On any
  exception it sets `poisoned` (`:2055-2058`).

### 1.3 The position-generic decode step

- **HEAD** (`ttnn/model.py:2474-2504`) is the device-token embedding and layer 0. It reads no position and no
  host-written input, so `_generate` enqueues HEAD(t+1) before the host has the token (`:1294-1298`).
- **TAIL** (`ttnn/model.py:2506-2580`) works in this order:
  1. It derives the RoPE rows from the device position (table rows `P - S` and `(P & ~3) - S`).
  2. It derives the QSA position inputs with exact UINT32 ops (`derive_qsa_position_inputs`, `ttnn/qsa.py:979-1050`).
     These are the K|V staging and ring one-hots, the block index, the indexer mask, and the expanded-row fill.
  3. It runs layers 1-47; layer 1 adds the PLE row that the host wrote behind HEAD (`refresh_ple_row`,
     `tools/qwen38_chat_session.py:2614-2621`).
  4. It runs the final mixer, the LM head and the epilogue: the greedy resolve into the token row, or the sampling
     extension's candidate row.
  5. It calls `state.position.advance()` (`ttnn/model.py:2574`).
- **A layer** (`ttnn/layer.py:940-1023`) runs PLE, the attention GR read, then attention: GDN through
  `forward_decode`, the same method as the eager body (`:997-1003`), or QSA through `forward_decode_generic`
  (`:1006-1015`). Then comes `_route_through_gr_and_moe`, which both bodies share (`:882-938`).
- **MTP and verify.** With `--mtp`, TAIL also keeps the layer-47 residual for the MTP layer's row
  (`retain_mtp_inputs`, `ttnn/model.py:2506-2530`, `2564-2573`). The pass loop runs verify traces over 5 rows at any `P`; their
  cache writes are rebuilt each pass, and only the raw-key history is committed (`ttnn/qsa.py:6547-6567`).
- **Sampling.** The candidate row and the on-device sampler are epilogues captured after the LM head
  (`capture_epilogue`, `tools/qwen38_sampling_step.py:317`; the device sampler in `ttnn/device_sampler.py`). They do not
  touch the layers, so the persistent path leaves them as they are.

### 1.4 The device state between steps (per chip)

| State | Tensor and layout | Where it is written |
|---|---|---|
| Position | UINT32 `[1,1,1,1]` scalar, a ones row, a block-start mask row, the rotary shift `S` (`ttnn/contracts.py:552-600`) | TAIL's last op; the host only through `reset` (`:616`) |
| K\|V cache, per QSA layer | `packed_kv_cache` BF16 ROW_MAJOR `[A, 512]`, pair-grouped; a row is V then K (`ttnn/qsa.py:3787-3814`, `5279`) | staging row `P % 32`, then the whole 32-row staging tile written at row `P & ~31` (`ttnn/qsa.py:5272-5309`) |
| K\|V staging | `kv_staging` BF16 TILE `[32, 512]` | as above; the reset zeroes it (`ttnn/qsa.py:3821-3835`) |
| Compressed index | `compressed_index_cache` BF16 TILE `[A/4 + 32, 128]`, replicated; the extra tile is never written | row `P // 4` on every token, from the ring's mean; it is finite garbage until the block completes (`ttnn/qsa.py:4845-4895`) |
| Raw index-key ring | `raw_key_ring` BF16 TILE `[32, 128]`; rows 4-31 stay exactly zero, so the scaled sum is the block mean | row `P % 4` (`ttnn/qsa.py:4853-4858`) |
| GDN recurrent, per GDN layer | FP32 `[1, 12, 128, 128]`: 786 KB, or 28.3 MB a chip over 36 layers | in place (`ttnn/gdn.py:611-700`) |
| GDN conv ring | 4 BF16 `[1, 1, 1, 2560]` slots and a host-side `conv_phase` | the token lands in slot `phase`; the FIR reads `(phase + 1 + i) % 4` (`ttnn/gdn.py:712-718`) |
| PLE conv ring (layer 1) | 4 slots | today's PLE ops |

- **Snapshots** copy the GDN recurrent state and conv slots, the QSA staging tile and ring, and the PLE slots, but not
  the caches (`ttnn/model.py:2276-2294`). A restore sets every conv phase to `P % 4` (`ttnn/model.py:2366`).
- **After a chunked prefill**, `finish_prefill` sets `P`, fills the staging tile from the last chunk's kept slab, and
  sets the ring to `ring_select @ kept_raw`: the open block's keys in rows `0 .. P % 4 - 1` and zero everywhere else
  (`ttnn/model.py:3285-3330`, `ttnn/qsa.py:6505-6545`, `1843-1854`).

### 1.5 Errors, hangs and probes

- **A device exception** in a request poisons the session (`tools/qwen38_chat_session.py:2055-2058`). The handler sets
  `server.fatal` (`tools/qwen38_chat_server.py:1405-1414`), `serve_forever` raises it within 0.5 s (`:890-894`), and
  `main` exits 1 (`:3659`). The boundary is "uncertain", so `chain.close` and the program-cache disable are skipped,
  but `close_mesh_device` still runs (`:3600-3631`).
- **A hang.** A heartbeat thread per request sets `fatal` when the request has made no progress for `--stall-seconds`
  (`tools/qwen38_chat_server.py:1236-1259`). That value must exceed `--socket-timeout-seconds` (`:2831-2834`). Handler
  threads are daemon threads (`:670`).
- **Probes.**
  - `/health` answers 200 with the status "ready" or "stopping", the busy flag, the queue and the limits
    (`tools/qwen38_chat_server.py:1028-1070`). It does not reflect `fatal` or `poisoned`.
  - `/v1/models` is at `:1013`.
  - `/v1/chat/completions` is the only POST (`:1104-1106`).
  - Start-up gates: the acceptance replay (`replay_acceptance`, `:1925`, with `--require-json-96`) and the agreement
    records (`record_agreement`, `:2030`).
  - TTFT, prefill and decode timings are reported per completion (`tools/qwen38_chat_session.py:2081-2082`).

## 2. Where the persistent path attaches inside the server process

### 2.1 The hooks, and what each needs on the generic body

| Hook in the spike | Replaces | Called by the generic body? | Change needed |
|---|---|---|---|
| `OneShot.install` (`persistent/oneshot.py:427-455`) | `layer._route_through_gr_and_moe` | yes, shared by both bodies (`ttnn/layer.py:882`) | none known |
| `OneShot.install_read` (`:457-478`) | `attention_gr.read` | yes (`ttnn/layer.py:993`) | none known |
| `install_project` and `install_out` (`:501-551`) | GDN `_all_gather_hidden`, `_project`, `_out_project` | yes: generic GDN is `forward_decode` (`ttnn/layer.py:997-1003`, `ttnn/gdn.py:2197-2208`) | none known |
| `GdnRoute.install` (`persistent/gdn_route.py:111-136`) | `gdn._step` and the route launch | yes | pairs must not straddle layers 0 and 1, the HEAD/TAIL boundary (section 7) |
| `QsaStep.install` (`persistent/qstep.py:387-429`) | `attention.forward_decode` (eager) | **no**: the generic body calls `forward_decode_generic` (`ttnn/layer.py:1006-1015`), an instance attribute bound to the fused variant at construction (`ttnn/qsa.py:3520`) | a generic twin that replaces `forward_decode_generic`, takes the generic state, and does not advance host counters, because the generic state has none |
| `OneShot.keep_tensors` (`:553-591`) | `_deallocate_unique` and friends | yes | the fixed launch tensors must outlive the traces (NOTES.md section 21, item 1) |

### 2.2 When they are installed

The hooks must be in place before the warm pass, so that the warm pass compiles the persistent programs before the miss
guard closes. They also come before `allocate_generic_state`, so that `OneShot(defer=True)` takes its 565 KB L1 range on
every core before anything else is sized. In the harness this is the order of `persistent/full.py:438-530`: L1 first,
then a probe step with the hooks in place and the launches left out, then `load()`.

The proposed `install_hook(builder, built_target)` runs in `Qwen38TracedChain.open` right before
`allocate_generic_state`, and `construct_chain` passes it through (`proposals/0001-chain-install-hook.patch`, about 20
lines). The adapter's `prepare()` is that hook (`serving/adapter.py`, `ChipBackend.install` documents the steps).

### 2.3 What the harness does that the server must do differently

| | Harness (`persistent/full.py`) | Server |
|---|---|---|
| Body | eager `forward_decode` with `_prepared_inputs` (`:203-218`, `:339-381`) | generic HEAD/TAIL traces (`ttnn/model.py:2474-2580`) |
| State | `model.allocate_state()`, host counters (`:349`) | the generic state at fixed addresses, position on the device |
| Position | a host int, baked into one trace captured at one position (`traced_step`, `:229-264`) | 8 traces replayed at every position of a residue class |
| Prefill | none: every prompt token is teacher-forced through the decode step (`gates`, `:339-381`) | chunked prefill on today's resident experts, or forced 1-row steps (`--prefill-mode teacher_forced`) |
| Sampling | greedy only (`resolve_greedy`, `:360-372`) | greedy resolve, host sampler or device sampler, all after the LM head |
| Checks | `--qsa-check` reads the device after every launch | none in the loop: the loop guard forbids the reads (`tools/resident_decode.py:30-53`) |
| A hang | `guarded` exits 3 "for a board reset" (`persistent/oneshot.py:680-705`); a failed capture exits 3 (`full.py:262-264`) | `fatal`, exit 1, a recorded reset by the supervisor (section 4) |

## 3. The state handoff

`serving/state_map.py` holds the index maps and numpy models of both write rules, and `serving/test_state_map.py`
checks them, partly against production's and the spike's own functions, which the tests load from their source files.

### 3.1 What is the same

- **K|V cache.** It is the same tensor and the same physical layout: row `p` is page `p` in bank `p mod 8` at offset
  `(p div 8) x 1,024` (NOTES.md section 23). Production leaves rows `0 .. P - 1` complete after a forced step and
  after a chunked prefill (whole slabs). The persistent launch writes row `P` directly. Toward the persistent path,
  nothing is converted (`test_to_persistent_needs_no_cache_conversion`).
- **Compressed index.** It is the same tensor. Blocks below `P // 4` are final on both paths, and both paths rewrite or
  ignore the open block's row. Nothing is converted in either direction.
- **GDN recurrent state and conv ring.** These are the same tensors: `GdnRoute` takes `state.recurrent` and
  production's own `conv_window()` (`persistent/gdn_route.py:161`), and production advances `conv_phase` after the
  step (`ttnn/gdn.py:2206`). The phase stays `P % 4` on both paths. Nothing is converted.
- **PLE.** Today's ops run on both paths.

### 3.2 What must be converted

| Direction | State | Work | Bytes a chip (12 QSA layers) |
|---|---|---|---|
| to persistent | raw-key ring | only when `P % 4 != 0`: the open block's `P % 4` raw keys, from `raw_key_ring` rows into the hub's ring tile (fp32 slots at `s x 512`, the swapped first 64 values at `2048 + s x 256`; `persistent/qstep.py:136-138`) | 0 at a block boundary; 49,152 otherwise |
| to persistent | K\|V staging | none: the launch does not read it | 0 |
| to production | K\|V staging | rebuild rows `0 .. P % 32 - 1` from cache rows `P & ~31 .. P - 1`, which is one fixed-shape device copy a layer | up to 761,856 at `P % 32 = 31` |
| to production | raw-key ring | the hub's `P % 4` keys rounded to bf16 into rows `0 .. P % 4 - 1`, with every other row zeroed (rows 4-31 must be zero for production's mean) | 147,456 |

The tests show both hazards:

- Without the staging rebuild, production's next 32-row write puts stale rows over cache rows `P & ~31 .. P - 1`
  (`test_to_production_needs_the_staging_rebuilt`, and `test_hand_back_without_the_staging_rebuild_corrupts_the_cache`
  end to end).
- With the rebuild, a mixed run equals an all-production run: production prefill, a mid-block handover, persistent
  steps, a hand back mid-staging, then production steps (`test_production_prefill_handover_hand_back_matches_production`).

### 3.3 The cost

The byte counts above are exact. The time is not measured: the work is 12 small device copies, or 12 host writes into L1
on each of 4 chips, so it is bound by dispatch rather than bandwidth. I would expect well under a millisecond for the
device copies. That is an estimate, and a host L1 write has a cost of its own (section 3.4).

### 3.4 Proposal: keep the raw-key ring in DRAM

As built, the launch keeps the open block's raw keys in the hub's L1 (NOTES.md section 23). That has three costs:

- the handover needs host writes into L1, which go around the command queue, so the queue must be idle first, and the
  loop guard forbids that synchronize (`tools/resident_decode.py:30-53`);
- production's snapshots do not capture that L1 (`ttnn/model.py:2276-2294`), so a snapshot restore followed by
  persistent steps would use a stale ring;
- the keys are fp32 where production rounds them to bf16, so the two paths' block keys differ by up to bf16 rounding,
  2^-9 relative (`test_fp32_hub_keys_differ_from_bf16_ring_by_bf16_rounding`).

If the launch instead wrote its raw key into `raw_key_ring` row `P % 4` (256 bytes a token a layer) and read the four
rows on the completing token (1 KB), the ring handoff would vanish in both directions, snapshots would cover it, and the
numerics would match production's. The cost is one small DRAM write and, every fourth token, a 1 KB read in each QSA
launch; it is not measured. `AdapterConfig(ring_in_dram=True)` models this (`test_ring_in_dram_needs_no_ring_handover`).

### 3.5 The weights, which are not state but block the prefill

The launches stream the quarter-expert layout (17.0 GB a chip), while production's resident experts take 17.3 GB a chip,
and the two do not fit together (NOTES.md section 21, item 4). Production's chunked prefill runs today's MoE on the
resident experts, so a hybrid process can prefill only through the decode step. These are the options, none built:

- **(a)** A chunk form of the persistent MoE. The five-row work of lane 2 is a start, but prefill needs 32-row,
  128-row and 2,048-row forms.
- **(b)** A prefill MoE that reads the quarter-expert layout: every chip computes its quarter of every selected
  expert, then a reduce.
- **(c)** Load today's experts for the prefill, release them, then load the quarter layout. That costs about 17 GB a
  chip from host for each request, and it invalidates every trace that addresses the released tensors. It is usable
  for a one-off gate, not for serving.

The staged plan avoids the question: the test build prefills teacher-forced through the persistent step.

### 3.6 A hand back needs production's traces too

Handing back to production's body, for a fallback or an MTP pass, needs production's own decode traces in the same
process. Those traces capture production's QSA and MoE programs, and today's MoE needs the resident experts. So a
hybrid process cannot hand back to a traced production body either. The hand back is designed and tested here so that
the state rules are written down, but the staged plan does not use it.

## 4. Hangs without a silent board reset

### 4.1 Today

- **A device exception** leads to poison, then `fatal`, then exit 1, then a systemd restart after 30 s. On that
  restart `reset_if_needed.py` sees an unclean run record and resets the boards (about 43 s). The reset is recorded,
  because the run's `result.json` says `fail`.
- **A hang** is found only after `--stall-seconds`, 300 s by default. The exit then calls `close_mesh_device` on a
  device that may be wedged (`tools/qwen38_chat_server.py:3626-3631`). If that call never returns, the process never
  exits and systemd never restarts it. Whether it returns is knowable only on the chips; the spike saw a mesh close
  hang after a failed capture (`persistent/full.py:232-233`).
- `/health` says "ready" until the process is gone.

### 4.2 What a persistent hang looks like

In stage 2, every layer is one launch, about 0.2 ms; in stage 3, one launch spans the whole step, about 10 ms. A hang is
a core waiting on a semaphore or a fabric credit that never arrives: a missed handoff count, a counter left mid-layer, a
fabric sender stuck. The command queue stalls behind it, and the host's `event_synchronize` never returns. The hubs'
L1 regions and the counters are left mid-update, so even a freed device could not resume the request: the decode state
is lost with it. I know of no in-process way to stop a running kernel short of a device reset. That is not verified.

### 4.3 The policy (`serving/lifecycle.py`)

1. **A step watchdog** on its own thread beside the device thread (`StepWatchdog`). Its deadline is 50 times the
   unit's expected time, at least 2 s and at most `--stall-seconds`: 2 s for a 10 ms step. The existing heartbeat
   cannot do this, because `--stall-seconds` must exceed the socket timeout.
2. **On a hang** (`decide(HANG)`):
   - answer the request with 500 and the reason;
   - set `fatal` and mark the server unhealthy, so `/health` answers 503 with the reason;
   - write the evidence: the launch, the layer, the position and the last done counters;
   - close the mesh on a thread with a 30 s timeout, then exit 1 even if the close has not returned.

   The supervisor's reset then happens and is recorded. `proposals/0002-server-health-and-bounded-close.patch` does the
   `/health` and bounded-close parts in today's server, about 50 lines. It helps today's server too.
3. **A device error or a state mismatch** follows production's poison rule: unhealthy, exit 1, no bounded close.
4. **A request error**, or a handover refused before anything was written, changes no state, and the server stays
   ready (`decide`, `test_request_error_and_refused_handover_recover`).
5. **Never `os._exit(3)` in service.** A developer switch could keep the process alive while unhealthy, so the hub
   regions can be read, but it would be off in the unit.

**Options weighed.**

- A watchdog alone detects a hang but cannot recover.
- A timeout that fails the request but keeps serving is unsafe, because the state is lost.
- Failing the request, marking the server unhealthy and exiting for a recorded reset is the only option that both
  recovers and leaves a record, so it is the recommendation.
- In stage 3 the loaded program never ends by design, so completion becomes a counter the host polls with the same
  deadline, which is cheaper than an event.

## 5. A position-generic persistent step (NOTES.md section 21)

`serving/position.py` derives everything a step at `P` needs, and `test_which_launch_values_a_residue_trace_cannot_bake`
shows which of the QSA launch's runtime values change inside a residue class. Values that depend on `P % 4` alone can
stay runtime arguments of a per-residue trace. The others must come from the device:

| Value | Where in the launch | Within a residue class |
|---|---|---|
| `tail_rows`, `completing`, the ring slot and `places` (`row_places`) | hub runtime arguments, hub compute argument, streamer writer (`qstep.py:284-285, 324, 331-337`) | fixed: they can stay |
| `position` (RoPE rows, cache row, block index) | `front_args[0]` (`qstep.py:309`) | **varies** |
| `complete` and `complete if tail_rows else 0` | hub and streamer writer (`qstep.py:283, 325, 336`) | **varies** |
| key tile rows, the rows list and its count | streamer reader, compute and writer (`qstep.py:286, 318-319, 325-330`) | **varies** every 128 positions |
| K\|V bank and offset | derived from `position` on the hub | **varies** |
| RoPE rows `P - S` and `(P & ~3) - S` | the hub's table reads | **varies**; `S` is nonzero only for images |

### 5.1 Kernel-side work (lane 0 or lane 4; not built)

- **K1.** The QSA hub's data-movement kernel reads `P` and `S` from the device position's DRAM pages at the start of
  the launch (`state.position.scalar` and `.shift`, `ttnn/contracts.py:552-575`; the addresses are fixed for the
  chain's life). It derives the cache row address, the block index, the RoPE rows and `complete` itself.
- **K2.** The hub sends `complete` to the streamers with the input it already multicasts. Each streamer derives its
  rows in closed form: `r = chip + 4 x (streamer + 40 k)` while `r < ceil(complete / 32)`
  (`position.streamer_rows`, which the tests check equal to `qstep.plan_rows`). The compute kernels get the count from
  an L1 word, which is the same mechanism as stage 3's `Args` from an L1 page (BUILDER-NOTES.md section 9).
- **K3.** `places`, `completing` and `tail_rows` can stay per-residue runtime arguments, so 4 HEAD and 4 TAIL traces
  suffice, as today.
- **K4.** GDN needs nothing: its slot addresses depend on `P % 4` alone, which is what production's residue traces
  already do. A stage-3 loaded program would select from 4 addresses in its layer table.
- **K5.** The route launch does not depend on the position.
- **K6.** In stage 3 the host writes `P` with the step count into the mailbox, and no trace is involved.
- **Limit.** The rows plan's `MAX_ROWS = 16` covers positions up to 327,682 (`position.max_supported_position`); at
  262,144 allocated the most rows a streamer scores is 13.

### 5.2 Server-side work (off-chip first, except where noted)

- **S1. Construction without resident experts.** This means the builder's `expert_residency="streamed"` as `full.py`
  uses it (`persistent/full.py:35-58`, `ttnn/builder.py:779-807`), removing the three resident checks for this mode
  (`tools/live_decode_diagnostic.py:358-361`, `573`; `tools/qwen38_chat_session.py:2998-3002`), and loading the
  quarter layout in the install hook. Not written: `live_decode_diagnostic.py` needs a reading I have not done.
- **S2. The install hook** (`proposals/0001`).
- **S3. The generic QSA twin** (section 2.1), and skipping `derive_qsa_position_inputs` and the RoPE lookup in TAIL
  when every QSA layer is persistent (`ttnn/model.py:2534-2545`), which saves a few dozen small ops a step.
- **S4. HEAD/TAIL.** Layer 0's output becomes `OneShot.residual`, and it must pass `GENERIC_HEAD_HANDOFF`
  (`ttnn/model.py:978`, `2428-2440`) and be retained by the capture (`release_head=False`).
- **S5. Mode limits for the test build:** no `--mtp`, `chunked_prefill=False`, `--prefill-mode teacher_forced`, no
  `--prefill-slab`, no `--snapshot-cache-gb`, no vision, no lanes. Image prompts are refused in the forced mode anyway
  (`tools/qwen38_chat_session.py:1840-1843`).
- **S6. The watchdog, health and bounded close** (section 4; `proposals/0002`; `serving/lifecycle.py`).
- **S7. The adapter's position mirror and lifecycle** (`serving/adapter.py`). It checks the device position after each
  request, as the session already does.

## 6. Staged plan

Chip times are my estimates, not measurements. Every stage after 0 needs lane 0's chips, and the 256K production server
stays down throughout: the test builds run on another port with their own cache root and their own run records.

| Stage | What | Gate | Chip time (estimate) | Off-chip first |
|---|---|---|---|---|
| 0 | this design, `serving/`, the two patches | CPU tests pass | none | done |
| 1 | K1-K3: the QSA launch reads `P` from the device | bit-equal to the runtime-argument build at 51 consecutive tokens and at 8K positions 8189-8191 (the existing runs, `qstep-s1-*`, `full-qsa51c-*`); one trace replayed across a 128-position row boundary | 2-3 h, builds included | the kernel arithmetic's CPU reference (`position.py`), mock builds for code size (69 KB a core) |
| 2 | the test build of the server: S1-S7, 32,768 allocated, teacher-forced prefill | READY: warm pass gates, miss guard and trace check pass; `/health`; one streamed chat completion; TTFT and tokens a second recorded | 1-2.5 h: 3-5 starts of 15-30 min each, mostly cold JIT and the weight load; the load time is unknown | S1-S7 as code, reviewed by lane 0 |
| 3 | A3 through the test build | the 12 pinned greedy prompts' first divergence, compared with a **same-window** production run in teacher-forced mode at the same allocation, not with the pins. The pins in `tools/ci/baselines/A3-forced-32k-divergence_index.json` are proposals from 2026-09-06 on p150x4. | 30-45 min: about 2,377 decode steps a server, under 1.5 min of device time at 10-33 ms, plus two starts | the replay driver against the HTTP API |
| 4 | A1 through the test build | the 36-item corpus (47,741 tokens, the longest 32,704) top-1 and first divergence against the HF reference, beside a same-window production run in forced mode | 1-1.5 h: about 8-12 min persistent if 10-15 ms a token holds at 32K (unknown), about 26 min production at 32.6 ms | none |
| 5 | 262,144 allocated, long prompts | A3 again at 256K, plus timing at 8K and 32K positions | 1 h | none |
| 6 | production's prefill or a chunk form (section 3.5), then snapshots (section 3.4) and MTP | its own design | many hours, not estimated | the ring-in-DRAM change and its tests |

**MTP can wait.** The morning profile measured 26.3 ms a token for greedy MTP-4 and 32.0 ms sampled, against 32.6 ms
for a plain step (`~/flash-next-profile/summary.md`). The persistent step is 10.2 ms at 51 tokens (NOTES.md section 0).
If that holds at long context, the 1-row persistent loop beats production's MTP by about 2.5 times without drafting,
and the server can run without `--mtp`. Whether it holds at 8K and beyond is not measured.

## 7. Risks, open questions, and what I could not determine

**Knowable only on the chips:**

1. **The L1 fit.** Does the generic body's remaining programs' L1 fit beside the 565 KB hub region and its 22 KB of
   activations? In the eager body, the attention GR read had about 6 KB to spare. The generic body runs other fused
   programs: `gr_recip_last`, `position_derive`, `ple`, `final_mixer`, `greedy_tail` and `sampler_tail`, whose L1 use
   I did not measure.
2. **Persistent launches inside production's generic traces.** They are legal inside the eager trace (NOTES.md
   sections 12 and 14), but not tried inside these.
3. **Untraced dispatch cost.** An untraced persistent step builds every launch's `MeshProgramDescriptor` in Python on
   every call (`persistent/qstep.py:350-370`) and hits the program cache. I do not know the host time per launch, so
   an untraced stage 2 without K1-K3 may or may not be fast enough. That is why stage 1 comes first.
4. **Mesh close on a wedged device.** Whether `close_mesh_device` returns, and whether a hang inside a persistent
   launch can be cleared without `tt-smi -r`.
5. **Step time at long context.** The 10.215 ms step has not run at 8K or through A3 in this form (NOTES.md section
   0).
6. **The weight-load time** of the quarter layout at server start.

**Design risks:**

7. **Raw keys in fp32 against bf16.** The hub keeps fp32 raw keys and production keeps bf16, so A3 and A1 decide
   whether the difference matters. The ring-in-DRAM change (section 3.4) removes it.
8. **The HEAD/TAIL boundary.** `GdnRoute` pairs, which are off in the best build, must not hold layer 0's launch into
   layer 1. The hold check raises if they do (`persistent/gdn_route.py:121-122`), so the failure is loud.
9. **The warm pass's layer subset.** It runs layers 0, 1, 2, 3 and 47 at positions 1-3 (`ttnn/model.py:2465-2467`).
   The holds assume consecutive layers, and layers 3 to 47 are not consecutive. This is fine with pairs off; with pairs
   on, it needs checking.
10. **Prefill speed.** A teacher-forced prefill is about 10 ms a token: 82 s for an 8K prompt and 5.5 min for 32K.
    That is acceptable for gates but not for serving long prompts (section 3.5).

**Not determined (I did not read far enough):**

- how `construct_live_decode_diagnostic` would build without resident experts;
- whether the sampling extension's capture adds programs that depend on the residue;
- the exact byte layout of the device position scalar's DRAM page for K1. It is a `[1,1,1,1]` UINT32 ROW_MAJOR
  replicated tensor, and the alignment needs checking.

**An operational finding.** The repository's `pytest.ini` adds `--junitxml=generated/test_reports/most_recent_tests.xml`,
and `generated` in this worktree is a symlink into the main clone. A plain `bin/offchip serving py -m pytest` therefore
writes into `$PD/flash-next/generated/`. Pass `--junitxml=<lane scratch>/junit.xml`.

## 8. The adapter skeleton (`persistent/serving/`)

| File | What |
|---|---|
| `position.py` | step arguments from `P` (production's derivation and the spike's), the rows plan in closed form, the hub ring places, the takeover rule, the position mirror |
| `state_map.py` | the K\|V row location, both K\|V write rules, the staging rebuild, the chunk hand-off forms, the ring select, the hub ring image both ways, block means, conv slots, sizes, `handoff_plan` with byte counts |
| `lifecycle.py` | phases and allowed transitions, `StepWatchdog`, `decide` (the failure policy), `/health` |
| `adapter.py` | `PersistentDecodeAdapter` (prepare, begin, prefill, handover, step, hand back, finish, recover, health), `SimulatedBackend` (numpy), and `ChipBackend`, where every method raises `ChipRequired` and names the code it would call |
| `_source.py` | loads one function from a spike or production source file without importing its module, which would import ttnn |
| `test_*.py` | 148 CPU tests; nothing imports ttnn (checked in a subprocess) |
| `proposals/0001-chain-install-hook.patch` | `install_hook` in `Qwen38TracedChain.open` and `construct_chain` |
| `proposals/0002-server-health-and-bounded-close.patch` | `/health` answers 503 "unhealthy" with the reason once `fatal` or `poisoned` is set; when the boundary is uncertain the mesh closes on a thread with a 30 s timeout, and the process exits 1 even if it does not return |

Run the tests with
`bin/offchip serving py -m pytest -q models/demos/blackhole/qwen38_flash_next/persistent/serving/ -p no:cacheprovider --junitxml=$PD/wt/serving-tmp/junit.xml`.
