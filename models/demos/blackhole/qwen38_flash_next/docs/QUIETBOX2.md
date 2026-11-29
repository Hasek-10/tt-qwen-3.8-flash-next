# Qwen3.8-Flash-Next for agents on one QuietBox 2

This branch serves Qwen3.8-Flash-Next to six agents at once from one Tenstorrent QuietBox 2 (two p300c cards, four
Blackhole dies). With all six lanes decoding, real agent requests ran at a median 35.9 tokens/s each (68,071
requests, 2026-10-20 to 10-29). It has served a 20-role agent company since 2026-10-19.

It is [sjettTT/tt-qwen-3.8-flash-next](https://github.com/sjettTT/tt-qwen-3.8-flash-next) (Apache-2.0) at
`3c8d37d305` (2026-10-06), plus three changes for multi-agent serving and upstream's prefill work of 2026-10-10
to 10-15. Everything in the model's [README](../README.md) still applies: the build, the checkpoint, the caches and
the server's own documents ([SERVER.md](SERVER.md), [PREFILL.md](PREFILL.md), [NUMERICS.md](NUMERICS.md)).

## Branches

| Branch | Built on | Adds | Run on the QuietBox 2 |
|---|---|---|---|
| `perf/lanes-upstream-oct15` (serve this one) | `perf/lanes-resume` | upstream's 14 commits of Oct 10-15 | 2026-10-31: startup acceptance 96/96 |
| `perf/lanes-resume` | `perf/lanes-prefix-reuse` | conversation checkpoints | served 2026-10-19 to 10-31 |
| `perf/lanes-prefix-reuse` | `qb2-serve` | shared-prefix reuse on the lanes | 2026-10-13 |
| `qb2-serve` | `3c8d37d305` | the launcher passes `--lanes` to the server | 2026-10-13 |
| `perf/flash-next-qb2-v2` | `qb2-serve` | verify up to 16 rows (`--mtp` to 15), host drafting per request; its `docs/PERF-QB2.md` | 2026-10-13, single stream |
| `perf/qb2-v2-upstream-oct15` | `perf/flash-next-qb2-v2` | the same 14 upstream commits | not yet |
| `perf/flash-next-qb2` | upstream of 2026-09-22 | the first version of the wider verify and host drafting; `perf/flash-next-qb2-v2` supersedes it | - |

## What changed from the fork point

### Three commits for multi-agent serving

| Commit | What it does |
|---|---|
| `94f71eec69` | The launcher passes `--lanes B` and `--lanes-stall-budget` to the server, which has served lanes since 2026-09-28 but could only be started by hand with them. `--lanes` implies greedy decode; B outside 2..8, lanes without `--mtp`, and a stall budget without lanes are refused before the server starts. |
| `cd9f47955d` | `--lanes-prefix-reuse`: an admission whose prompt shares more than 128 ids with the last admitted one prefills the shared ids once, keeps a snapshot at the last 32-row boundary below them, and later admissions restore it. Agents that share a system prompt and tools pay for it once. Pinned at every start: the json record fresh, captured and restored must match token for token and 96/96 against the CPU. |
| `eaff88b62f` | `--lanes-conversations N` (1..64): a request with tools or a past assistant turn saves its prompt's state into one of N host checkpoints, so the conversation's next turn resumes it and prefills only the new ids (least recently used replaced). The admission's import now stays on the device. `usage.prompt_tokens_details.cached_tokens` reports the ids a request did not prefill. Pinned at every start like the prefix reuse. |

### Fourteen upstream commits, 2026-10-10 to 10-15

Cherry-picked with `-x`, authors kept. They make `--prefill-slab` prefill faster and open the fabric with 8192 B
packets. The conflicts were imports and parameter lists only: the server keeps `CHUNK_ROWS` for the prefix reuse,
and the session keeps `ngram_draft` and `mtp_draft_source` beside upstream's `tail_slab_rows`.

| Here | Upstream | Change |
|---|---|---|
| `9d1b7068df` | `c8455d81f4` | one program-config rule for every prefill-slab linear |
| `b4b04987e0` | `c55c5df2d9` | GR slab read as tile walks, row gamma and gate activation |
| `610d751272` | `762ab3863e` | tail slab forms for the prefill remainder after the full slabs |
| `502d8949f7` | `def8b63d4f` | slab forms of 512 rows and fewer; tail slab forms are powers of two |
| `d92197f0e5` | `c9ebfe5e83` | the tail slab forms documented in PREFILL.md |
| `2491e72fa0` | `70e16f9718` | `--prefill-slab` takes powers of two only |
| `0200e21ff2` | `bb212392d8` | the slab policy import pin reads the imports |
| `91e9659ffb` | `301be0a905` | every slab entry point refuses non-power-of-two rows alike |
| `ecc9ef9076` | `5e8af6377b` | the model's fabric opens with 8192 B packets |
| `c13c7ec02b` | `e3aca67e1d` | `gr_partial_rs_ag` on by default |
| `4a5f655cfb` | `5a1e99d421` | GR slab read front as two fused programs, on by default |
| `15c9674b33` | `2e778e9fbc` | GR slab write as one fused program (off) |
| `3dad607270` | `4b00553cf3` | `gr_partial_rs_ag`'s measured prompt time on the 8192 B packets |
| `987c366eb6` | `79472f411f` | GR slab write as one fused program, on by default |

Only model files and JIT kernels changed, so a tt-metal built for the fork point serves this branch without a
rebuild. Left out: upstream's experimental expert-rows path in `moe_compute` (`fecc347ce5`, `b314b3dedb`), which
changes C++ ops and needs a rebuild. Upstream main also carried a rare decode race on that path, fixed then only on
upstream's `q4p/mcr` branch (`c95dacd58e`); none of it is in this branch.

## Benchmarks

One QuietBox 2, `--mtp 4`, greedy, every server started with `--acceptance --require-json-96`.

**Lanes, the same code prompt sent at once** (2026-10-13, `qb2-serve`):

| Lanes | Requests at once | Total tok/s | Per request |
|---|---|---|---|
| 4 | 1 | 79 | 79 (every pass computes all four lanes) |
| 4 | 4 | 195 | 56 to 85 |
| 6 | 6 | 226 | 43 to 75 |

The single stream measured 111.6 tok/s on the same code prompt (2026-10-13). The `perf/flash-next-qb2-v2`
branch reached 276.2 tok/s on a 400-token rename edit with host drafting at `--mtp 15`; its `docs/PERF-QB2.md` has
the rest.

**Real agent traffic** (`perf/lanes-resume`, 64k, `--lanes 6`, from the server's request log, 2026-10-20 to 10-29):

| Lanes decoding at the request's midpoint | Requests | Decode tok/s per request (median) |
|---|---|---|
| 6 | 15,546 | 35.9 |
| 4 to 5 | 24,353 | 33.3 |
| 1 to 3 | 28,172 | 43.7 |

A long first prompt (20k to 45k tokens) freezes the other lanes while it is admitted: the time a request spent frozen
had a median of 2.2 s and a 90th percentile of 18.5 s (2026-10-30 to 10-31).

## Run it

1. **Build and download** as the model's [README](../README.md) says in sections 1 to 3 (clone, submodules,
   `build_metal.sh`, `create_venv.sh`, the 360 GB checkpoint), cloning this repository and checking out
   `perf/lanes-upstream-oct15`.
2. **Start the server:**

   ```bash
   models/demos/blackhole/qwen38_flash_next/tools/run_qwen38_chat_server.sh \
       --profile qb2 --host 127.0.0.1 --port 8000 --allocated-context 65536 \
       --mtp 4 --lanes 6 --prefill-slab 2048 --lanes-prefix-reuse --lanes-conversations 20 \
       --checkpoint /data/Qwen3.8-Flash-Next --cache-root /data/qwen38-cache
   ```

   | Flag | Why |
   |---|---|
   | `--allocated-context 65536` | a 64k window per lane; six lanes fit to about 82k each, 128k only at three lanes or fewer |
   | `--mtp 4 --lanes 6` | six greedy requests decode together, four tokens drafted per pass |
   | `--prefill-slab 2048` | long prompts prefill in 2,048-row slabs |
   | `--lanes-prefix-reuse` | the shared system prompt and tools are read once |
   | `--lanes-conversations 20` | one checkpoint per agent: 0.2 GB of host memory each plus 0.2 GB per 4k tokens held, up to 68 GB at 64k |
   | no `--acceptance` | the start skips the reference replays, 38 s of a warm start; *Startup acceptance* below says when to add `--acceptance --require-json-96` |

3. **Wait for ready.** The log prints `"event": "ready"` about 23 s after a warm start (39 s from a cold
   page cache, 61 s with `--acceptance`). The first start at a new window
   builds that window's caches under `--cache-root` (about 10 GB, once). Then `curl -s 127.0.0.1:8000/health` and
   `curl -s 127.0.0.1:8000/v1/models`; the second reports the window clients should use.
4. **Run it as a service** so a crash restarts it from a clean device:

   ```ini
   [Unit]
   Description=Qwen3.8-Flash-Next chat server (6 lanes, 64k)
   After=network-online.target
   StartLimitIntervalSec=0

   [Service]
   User=ttuser
   WorkingDirectory=/data/flash-next
   ExecStartPre=-/usr/bin/python3 -I /data/flash-next/models/demos/blackhole/qwen38_flash_next/tools/reset_if_needed.py \
       --cache-root /data/qwen38-cache --smi /home/ttuser/.tenstorrent-venv/bin/tt-smi
   ExecStart=/data/flash-next/models/demos/blackhole/qwen38_flash_next/tools/run_qwen38_chat_server.sh --profile qb2 --host 127.0.0.1 --port 8000 --allocated-context 65536 --mtp 4 --lanes 6 --prefill-slab 2048 --lanes-prefix-reuse --lanes-conversations 20 --checkpoint /data/Qwen3.8-Flash-Next --cache-root /data/qwen38-cache
   Restart=on-failure
   RestartSec=30
   TimeoutStopSec=180
   LimitMEMLOCK=infinity

   [Install]
   WantedBy=multi-user.target
   ```

   `reset_if_needed.py` resets the boards only when the last run did not stop cleanly: no STOPPED record (a kill),
   a `fail` status, an error or a cleanup error in `result.json`. A reset costs about 43 s, of which about 38 s is
   Ethernet link retraining (`tt-smi -r --eth_train_skip` only moves that wait into the next start's topology
   discovery), and a start straight after a clean SIGTERM stop reaches READY as fast as one after a reset (92.2 s
   against 91.2 s, 2026-11-29). A device left dirty by something that writes no run record fails its first start at
   device init; `Restart=on-failure` then starts again, and that start resets. `--mode always` restores a reset
   before every start.
   The server drains the request in flight on SIGTERM, then closes the mesh. tt-metal pins host memory, so the
   service needs `LimitMEMLOCK=infinity`. The server has no authentication: keep it on loopback or a private bridge.
   **Opt-in: the two-process form.** The device daemon keeps the mesh, the resident weights, the traces and the
   lane scheduler, and serves them on a Unix socket instead of the port. The HTTP front end (API, chat template,
   tokenizer) is a separate process that opens no device, so a change to the front end restarts in seconds while
   the daemon keeps serving. A change to the model or device code still restarts the daemon at the full start
   (`tools/qwen38_device_link.py` says what crosses the socket). In place of the unit above:

   ```ini
   # /etc/systemd/system/qwen38-device.service
   [Unit]
   Description=Qwen3.8-Flash-Next device daemon (6 lanes, 64k)
   After=network-online.target
   StartLimitIntervalSec=0

   [Service]
   User=ttuser
   WorkingDirectory=/data/flash-next
   RuntimeDirectory=qwen38
   RuntimeDirectoryPreserve=restart
   ExecStartPre=-/usr/bin/python3 -I /data/flash-next/models/demos/blackhole/qwen38_flash_next/tools/reset_if_needed.py \
       --cache-root /data/qwen38-cache --smi /home/ttuser/.tenstorrent-venv/bin/tt-smi
   ExecStart=/data/flash-next/models/demos/blackhole/qwen38_flash_next/tools/run_qwen38_chat_server.sh --profile qb2 --allocated-context 65536 --mtp 4 --lanes 6 --prefill-slab 2048 --lanes-prefix-reuse --lanes-conversations 20 --checkpoint /data/Qwen3.8-Flash-Next --cache-root /data/qwen38-cache --acceptance --require-json-96 --device-socket /run/qwen38/device.sock
   Restart=on-failure
   RestartSec=30
   TimeoutStopSec=180
   LimitMEMLOCK=infinity

   [Install]
   WantedBy=multi-user.target
   ```

   ```ini
   # /etc/systemd/system/qwen38-frontend.service
   [Unit]
   Description=Qwen3.8-Flash-Next HTTP front end
   After=qwen38-device.service
   Wants=qwen38-device.service
   StartLimitIntervalSec=0

   [Service]
   User=ttuser
   WorkingDirectory=/data/flash-next
   ExecStart=/data/flash-next/models/demos/blackhole/qwen38_flash_next/tools/run_qwen38_chat_frontend.sh --device-socket /run/qwen38/device.sock --checkpoint /data/Qwen3.8-Flash-Next --cache-root /data/qwen38-cache --host 127.0.0.1 --port 8000
   Restart=always
   RestartSec=1
   TimeoutStopSec=60

   [Install]
   WantedBy=multi-user.target
   ```

   `systemctl restart qwen38-frontend` restarts the API alone, in seconds. Requests in flight end with finish
   `shutdown`, as on a stop of the one-process server. The front end waits up to 15 minutes for the daemon's socket
   (`--connect-timeout-seconds`), so it can start first. A daemon that fails tells the front end, which exits and is
   restarted, then waits for the daemon to be ready again. The stall watchdog (`--stall-seconds`) runs in the
   daemon, since it owns the device. The daemon's runs keep their `q38-chat-server-*` names, which
   `reset_if_needed.py` reads, and the front end's runs are `q38-chat-frontend-*`. `/health` and the replies are
   the same in both forms; only the lanes server (`--lanes`) splits.
5. **Measure it under agent traffic:** `python3 models/demos/blackhole/qwen38_flash_next/tools/bench_agents.py
   --url http://127.0.0.1:8000 --levels 6 --turns 6` runs six agents for six turns each, every turn the whole
   conversation with a tool defined. Pause any other client first: its six agents take all six lanes.

## Startup options

### Startup acceptance (off by default)

`--acceptance --require-json-96` replays the shipped CPU greedy records before READY: the twelve study records and
the slab record through the single stream (24.4 s), the same records through the lane scheduler against that replay
(10.1 s), then the prefix-reuse and conversation pins on the `json` record (1.8 s and 1.7 s). The server refuses to
serve unless `json` matches the CPU 96/96 and every pin holds. That is 38 s of a 61 s warm start, so the commands
above leave it off: a warm start reaches READY in 23.5 s (four starts, 23.35 to 23.60 s, against three with it at
61.37 to 61.53 s; a cold page cache 38.7 s; 2026-11-29). The replies are the same either way: 11 text requests
(sequential and six at once) and 16 image requests answered identically with and without it, the program cache
held 1,744 entries after them both ways, and the first request after READY was not slower (0.54 s against 0.59 s).

Without it a start still refuses on the checks that replay no prompt: a cache that fails its verification, a
program-cache miss after the captures (forbidden from then on), and lane DRAM growth over the admission's estimate.
What it no longer catches before READY is a numerical regression, a change in the code, tt-metal, the firmware or a
cache that moves the greedy stream. Start once with `--acceptance --require-json-96` after any such change; READY's
`acceptance_gate_pass` is then `true` (without the replay it is `null`). `tools/load_timing/time_warm_start.fish`
follows the commands above; `Q38_ACCEPTANCE=1` adds the replay.

### Verification between starts

The BF4 expert cache (64.6 GiB) and the model I/O cache (1.9 GB) are SHA-256 verified against their manifests. A
start now hashes only what is not covered by `verification-ledger.json`, the ledger beside each cache's manifest:
an artifact is trusted without hashing when it is the file its last full hash read (same device, inode, size,
modification and status-change time) and that hash is less than 24 hours old. Anything else is hashed, and a hash
rewrites the artifact's entry, so each cache is hashed in full at most about once a day. A corrupt private copy, a
replaced file, a write, a `chmod` or a new hard link moves one of those fields, so the artifact is hashed, and a bad
artifact fails the start before READY with the established error. What trust cannot see is a byte that changes
without any metadata moving, such as a device-level bit flip; the trust window bounds that. READY's `verification`
record reports the mode and how many artifacts were trusted or hashed. `QWEN38_VERIFY_MODE=full` hashes everything
on every start; `QWEN38_VERIFY_TRUST_HOURS` sets the window.

### glibc malloc tunables

`run_qwen38_chat_server.sh` exports `GLIBC_TUNABLES=glibc.malloc.tcache_count=1024:glibc.malloc.trim_threshold=4294967296:glibc.malloc.mmap_threshold=33554432:glibc.malloc.top_pad=67108864`
unless `GLIBC_TUNABLES` is already set: a larger per-thread allocation cache, and freed memory kept rather than
trimmed and unmapped. A warm start reaches READY about 1.3 s sooner from its first phase marker (two starts each
way, alternating, 2026-11-29); the cost is that the process keeps the memory it frees. The launcher prints the value
it runs with. `QWEN38_MALLOC_TUNABLES=0` runs with glibc's defaults.

### Retrying at once after a skipped reset (opt-in)

A start straight after a clean stop skips the board reset. Twice in about 20 such starts (2026-11-29) device 1's
power state could not be set at the mesh open (`Setting power state failed on device 1`, then
`NOC0 is hung on PCIe device ID 1`): the start fails, systemd waits `RestartSec=30`, and the next start resets. With
these unit lines the launcher runs the server under `tools/reset_retry.sh`, which resets and starts once more at
once, so such a start costs the 43 s reset rather than the reset plus 30 s:

```ini
Environment=QWEN38_LAUNCHER_RESET_RETRY=1
Environment=QWEN38_RESET_SMI=/home/ttuser/.tenstorrent-venv/bin/tt-smi
KillMode=mixed
ExecStartPre=-/usr/bin/python3 -I /data/flash-next/models/demos/blackhole/qwen38_flash_next/tools/reset_if_needed.py \
    --cache-root /data/qwen38-cache --smi /home/ttuser/.tenstorrent-venv/bin/tt-smi \
    --decision-file /data/qwen38-cache/runs/.reset-decision
```

The retry happens only when the helper's decision for this start was `skip` (written in the last 10 minutes), the
server exited non-zero, its run directory has no READY, and no stop was asked for; the second start gets a new run
directory. `KillMode=mixed` sends systemd's SIGTERM to the wrapper alone, which forwards it once. Without
`QWEN38_LAUNCHER_RESET_RETRY` the launcher execs the server as before (the timing harness relies on that).

### Tokenizer check

The server refuses a transformers release that rewrites the tokenizer backend: the loaded backend must serialize
exactly as `tokenizer.json` parsed by `tokenizers` does. That reference parse is kept between starts as a digest under
`QWEN38_TOKENIZER_CACHE_DIR` (default `~/.cache/qwen38`), keyed by the file's SHA-256 and the `tokenizers` build;
a start whose backend matches it skips the parse (about 0.33 s), and anything else parses and compares as before.

## Known issues on the QuietBox 2

- **A start right after `tt-smi -r` can fail at the mesh open** with `MMIO per-op timeout: 4B load took 220641 us`:
  a chip that answered at driver start stopped answering two seconds later. The start 30 s later worked
  (2026-10-30). `Restart=on-failure` with `RestartSec=30` covers it.
- **Each die links at PCIe Gen4 x4**, against the x8 it supports, most likely the board's 16 CPU lanes split four
  ways rather than a fault. `sudo lspci -d 1e52: -vv | grep -E 'LnkCap|LnkSta'` shows both.
- **Harmless warnings:** tt-metal does not know the board (`Unknown motherboard 'B850M-C' ... falling back to
  bus_id as tray_id`), and the launcher still prints that the qb2 profile is untested; upstream verified it on
  2026-09-19 and this branch has served on it since 2026-10-13.
- **The lanes are greedy only.** A request with sampling fields is refused.
- **Long first prompts stall the other lanes** while they are admitted (above). Agents whose conversations stay
  checkpointed avoid most of it: keep `--lanes-conversations` at least the number of agents.
