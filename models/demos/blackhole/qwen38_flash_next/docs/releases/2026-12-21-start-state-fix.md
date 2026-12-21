# Persistent decode start-state fix on the QuietBox 2: report, 2026-12-21

This release fixes a bug in the [2026-12-19 preview](2026-12-19-persistent-decode.md) that produced wrong output without any
error, and it changes nothing else. It follows that report's section order; a section that this change does not affect gives
the last measured value.

## The bug

The route sends each step's routed row, together with a phase counter, to every core of its multicast rectangles, and the
helper and streamer cores wait for the counter to reach their phase before they read the row. The host wrote zeros into those
128 bytes only on the 40 streamer cores. On the other 70 cores they held whatever the previous program on the board had left
there. A large enough leftover value let a helper start before the row had arrived, so the run was wrong from the first token,
while every per-launch check still passed.

`OneShot` now writes the 128 bytes as zeros on all 110 cores of every chip before the first launch
(`persistent/oneshot.py`, `act_start`), and `persistent/serving/test_start_state.py` fails if any core is left out.

**Who is affected:** anyone who ran the 2026-12-19 preview after another program had used the same board without a reset in
between. Resetting the board before a run also avoids the bug.

## Run record

- **Build**: the 2026-12-19 release (`c73cce371f`) with the fix commit `f310c2cf55`, run with the command under "Running it" in
  `persistent/README.md` and the 262,144-token context allocation.
- **Hardware**: QuietBox 2 (2x p300c, four Blackhole dies; firmware bundle 19.17.1, tt-kmd 2.12.0).
- **Starting memory**: before each run, every Tensix core's L1 from `0x1b400` to `0x180000` was filled with one 32-bit word, so
  that anything a launch reads without having written it holds garbage.

## Choices and deviations

- The fill was done with a local build of tt-lab's `bh-reset` that writes an address range. It is a test tool and is not part
  of this release.
- The comparison reference is the 2026-12-19 release's own 51-token run, so "bit-equal" means equal to what that release
  produced from a clean board.

## 1. Decode step against context length

At 51 tokens the fixed build's step is 6.628 ms (three means of 120 replays: 6.627, 6.628, 6.628), against 6.628 ms for the
2026-12-19 release. Longer contexts were not re-measured; the last values are 7.342 ms at 2,088 tokens and 7.349 ms at 8,232.

## 2. Correctness

| build | L1 filled with | 51 teacher-forced tokens against the 2026-12-19 release's run | QSA launch checks |
|---|---|---|---|
| 2026-12-19 release, unfixed | `0x3f000000` | wrong from token 0; top-1 equal on 34 of 51 | 612 of 612 consistent |
| this release | `0x3f000000` | bit-equal on every array; top-1 equal on 51 of 51 | 612 of 612 consistent |
| this release | `0xa5a5a5a5` | bit-equal on every array; top-1 equal on 51 of 51 | 612 of 612 consistent |

The first row shows that the per-launch checks do not catch this bug: each launch is checked against the inputs it actually
received, and those were already wrong.

Device-free tests: 489 pass and 2 are skipped (the persistent decode's tests and the two fused-op static tests).

## 3. Board power

Not re-measured. The last value is 184.1 W for the four dies while replaying the step.

## 4. Where a step's time goes

Unchanged: the fix is a host write made once, before the first launch.

## 5. Multi-row decode

Not re-measured.

## 6. What needs a server

As in the 2026-12-19 report: the persistent path is not served yet.

## 7. Raw records

On the box, under the work directory's `runs/`: `relcheck-20261221T153947Z/` (the three runs, their logs and comparisons) and
the reference `full-rc-ctx51-20261219T203501Z/`.
