# Releases

This fork carries more than one piece of work on Qwen3.8-Flash-Next for the QuietBox 2, and they are at different stages. This
page says how they are organized, so that a reader can tell what is served, what is a preview, and which numbers belong to which.

## How releases are organized

- **A line is a branch that stays runnable.** `quietbox2` is the served model and the repository's default branch. A line for
  work that is not served yet is named for the work (`perf/persistent-decode`) and is built on top of `quietbox2`, so it can
  join the served line later without a rewrite.
- **A release is an annotated tag on a line**, named `qb2-<what>-<date>`, with a GitHub release that states in three or four
  lines what it is and what was measured. A release that is not served is marked as a pre-release.
- **Every release has one benchmark report** under `docs/releases/`, named for its date and subject. A report records what was
  run, on which commit and hardware, where the raw records are, and the results, in the same section order each time so that
  two releases can be read side by side. A section that a release cannot measure says so and gives the last measured value.
- **Topic branches** (`perf/*`, `fix/*`) hold work on its way to a line. They are not releases, and nothing depends on them.

## Pending changes

[Persistent scheduling and multi-row verification](releases/2026-12-23-persistent-schedule.md)
adds a low-latency text server preset and results for experimental multi-token prediction.

## The releases

| Release | Tag | Line | What it is | Benchmarks |
|---|---|---|---|---|
| Six agents on one QuietBox 2 | `qb2-lanes-2026-11-02` | `quietbox2` (cut from `perf/lanes-upstream-oct15`) | The model served to six requests at once: batched lanes, shared-prefix reuse, per-conversation checkpoints. | [QUIETBOX2.md](QUIETBOX2.md) |
| Persistent decode preview | `qb2-persistent-decode-2026-12-19` | `perf/persistent-decode` | A decode path in which every layer is one launch of a program that stays loaded: 6.6 ms a decode step against 28.5 ms. A measured prototype; the server does not use it yet. | [releases/2026-12-19-persistent-decode.md](releases/2026-12-19-persistent-decode.md) |
| Persistent decode start-state fix | `qb2-persistent-decode-fix-2026-12-21` | `perf/persistent-decode` | The 2026-12-19 preview with a fix for wrong output, with no error, when the chips held data from an earlier program. Use this in place of the preview. | [releases/2026-12-21-start-state-fix.md](releases/2026-12-21-start-state-fix.md) |

The served line also carries the 256K-context server and the model-card benchmarks of 2026-12-15 in its
[README](../README.md); they are not tagged.

## Cutting a release

1. Bring the line to the state to release, and run the checks its report names. For the served line that is the eval harness in
   `tools/evals/`; for the persistent decode it is the bit-for-bit comparison, the accuracy gates and the step timings.
2. Write the report in `docs/releases/` from the raw records, and add the release's row to the table above.
3. Tag the commit (`git tag -a qb2-<what>-<date>`), push the line and the tag, and publish the GitHub release with the
   headline numbers and a link to the report.
