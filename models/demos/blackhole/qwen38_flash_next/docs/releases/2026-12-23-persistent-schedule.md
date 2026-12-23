# Persistent scheduling and multi-row verification

December 23, 2026 · Qwen3.8 Flash-Next · QuietBox 2 with four Blackhole chips

## Running the 256K image and text server

Use the same checkpoint, built runtime and four-chip environment as the
[server guide](../../persistent/SERVING.md). From the repository root, set
`CHECKPOINT` to the model directory and `CACHE_ROOT` to a writable cache directory.
Use an idle machine. The process takes all four devices.

```bash
export QWEN38_FUSED=final_mixer
export QWEN38_PERSISTENT_VISION=1
export QWEN38_PERSISTENT_PRESET=qb2-low-latency
models/demos/blackhole/qwen38_flash_next/tools/run_qwen38_chat_server.sh \
    --profile qb2 --host 127.0.0.1 --port 8012 --allocated-context 262144 \
    --persistent-decode --prefill-mode chunked \
    --checkpoint "$CHECKPOINT" --cache-root "$CACHE_ROOT"
```

The launcher uses the checkout's Python by default. Pass `--python` when using
a separate environment. The TTNN extension must belong to the checkout.
Set `PERSIST_WEIGHT_CACHE` to a writable directory to reuse converted weights on
subsequent starts. Check `/health` and `/v1/models` before sending chat requests.
Unset `QWEN38_PERSISTENT_PRESET` to restore the original `best` preset.

The server handles one request at a time. The 262,144-token allocation leaves
262,080 usable tokens after 64 tokens of context headroom. Check that
`/health` reports `vision.resident` and that `/v1/models` reports the context
length. With vision explicitly requested, a tower admission failure stops
startup. Unset `QWEN38_PERSISTENT_VISION` for text only. Sampling uses the
host over the candidate row. The device sampler would allocate 31,040 bytes
of history in the decode workspace and is refused. The server does not combine
persistent decode with MTP, slab prefill, slab snapshots or lanes.

### Image handoff

Chunked prefill splices image features into the prompt. The vision tower is
admitted using live symmetric DRAM space with a reserve for traces. At warmup
and during each image forward it borrows the chunk workspace. Saving the open
QSA rings before the loan and restoring them after the hub reset preserves
an interrupted text block. The hub must return to the address held by the traces.

The unified QSA hub reads the replicated rotary shift S alongside position P.
Its scratch word is consumed before the rotation weights overwrite it. The
rotary lookup uses P−S and (P rounded down to a multiple of four)−S. Cache
writes, attention selection and ring indexing still use P. A text reset sets S
back to zero. All 14 non-vision mock variants retained their binary fingerprints.

On four chips the tower admitted all eight patch buckets from 512 through
65,536. Separate red and blue image requests returned the expected colors.
The server read two images in order, retrieved a word from the start of a
33,641-token prompt and then correctly read the images in reverse order.
Greedy, sampled and streamed text requests passed in the same process.

## Single-row device timing

The preset keeps BF8 fixed weights, full logits, 40 helpers and the lead launches.
It packs projection and GDN messages, reduces QSA multicast traffic, schedules
the next reads earlier and shares convolution history. Independent transaction
IDs allow local work to proceed while recurrent state writes complete.

| Position | Previous step | New step | Saved |
|---|---:|---:|---:|
| 51 | 5.556 ms | 5.495 ms | 61 µs |
| 8,232 | 6.164350 ms | 6.114184 ms | 50.166 µs |

The short figure was repeated four times across two runs. The 8,232-position
comparison matched 1,926 arrays and 480 QSA checks. A separate 137-position
walk crossed the short QSA selection boundary. These device timings exclude
sampling, prefill, first capture and HTTP. The context allocation is 262,144
tokens. The measurements do not establish throughput at maximum context.

## Experimental multi-token prediction

The launch drafter occupies layer 48 and a separate QSA ring. The grouped
verifier consumes the previous token and R−1 drafts. The device selects the
accepted prefix, updates recurrent state and commits convolution slots from
the padded QKV tensor. With five rows the first and fifth writes share a slot.
The latest accepted write wins. The five-row activation buffer lives only
during grouped verification with the normal restore path.

| Rows | Verify trace | Checked logits | Rounds with rejected drafts | Commit before replay | Commit with replay |
|---|---:|---:|---:|---:|---:|
| 2 | 9.518 ms | 96 | 9 of 52 | 10.25 ms | 4.14 ms |
| 3 | 10.811 ms | 98 | 12 of 38 | 10.56 ms | 4.27 ms |
| 5 | 14.000 ms | 98 | 16 of 28 | 11.28 ms | 4.21 ms |

The trace medians use 30 replays per sample at position 22. Each width passed
53 full and 53 partial-commit comparisons. The integrated runs start at
position 51 with 96 requested tokens. A final accepted group can run past that
length. All outputs and committed logits matched the greedy walk. The commit
columns are host phase means over 48, 34 and 24 warm rounds respectively,
with four cold phase captures excluded at each width.

In `persistent.rounds mtp`, use `--draft launch` with `PERSIST_MTP_LAUNCH=1`,
`--room --outer both --outer-fused both --rectangles --launch-qkv --skip-rout
--restore-last --qsa-three-rects-rows --moving-verify --device-reset --accept device
--commit-n device --gdn-n device --conv-n device --time-rounds`. Add
`--trace-gdn-commit` for the replay column. Each phase checks buffer addresses
and reuses the same device accept scalar. Drafting and alignment still require
host work. Complete warm rounds averaged 110.69, 180.31 and 293.51 ms in the
instrumented harness. The serving preset stays single-row.

## Near-limit and streaming checks

With 262,144 positions allocated, one local HTTP request used 261,558 prompt
tokens including a blue image. The model returned both the word placed at the
beginning of the prompt and the image color in 375.54 seconds. The server
reported 374.976 seconds of prefill across 2,043 long chunks, two smaller
chunks and one forced token. This is a single retrieval check and does not
measure general accuracy at long context.

The following 44-token text request streamed 512 tokens. The client measured
219 ms to first content and 3.084 seconds between first and last content,
or 165.7 tokens/s using the remaining 511 tokens. Both requests used greedy
decoding on loopback. The persistent suite plus host sampler, fused metadata
and vision splice tests passed 1,591 checks on the mock and host paths.
