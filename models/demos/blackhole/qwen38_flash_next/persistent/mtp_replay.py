# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Acceptance of the MTP drafts without the two models in one process (b1/ROWS_PROGRAM.md 5.15).

The target's greedy decode is deterministic, so what a round keeps does not need the persistent build and the MTP layer at once.  The
one-row greedy decode (``rounds.py greedy``) saves, beside the tokens, the target's layer-47 residual row at every position it ran
(``Greedy.finals``).  A drafter-only process (the configuration of ``mtp_smoke.py``: the embedding, the LM head and the MTP components,
no persistent build) then walks the true sequence once: it aligns the MTP layer over the prompt and, at every position p, proposes the
drafts d_1 .. d_k of a round that starts there (``DraftTable``), then aligns over the true row at p.  A host pass (``replay``) plays the
rounds at any R from the table and the true tokens.

**The equivalence this relies on**, against the in-loop engine (``rounds.RoundEngine`` with ``mtp_drafts.MtpDrafter``):

  1. A round that starts at p keeps the rows whose input tokens are the one-row decode's: its committed rows are bit-equal to the
     one-row steps (every key, section 5.12/5.13), so the tokens (d_1 .. d_a, g_a) it emits are the decode's tokens at p + 1 .. p + a + 1
     and the residual of row i is the decode's residual at p + i (``Row.final`` is bit-equal between the verify rows and the one-row step).
  2. The drafter's alignment after the round is the MTP layer over those rows in order: (token at p + i + 1, residual at p + i, position
     p + i), i = 0 .. a.  The same rows, in the same order and one at a time, are what the table's walk runs (one row a position), so the
     layer's cache and state are the same whatever the rounds' grouping was.
  3. The extension rows write the cache past the committed position and the state is checkpointed before them and restored after
     (the QSA module appends only and rolls back by its length metadata; a stale row past the position is never read and the next
     alignment overwrites it by position).  So after a rejection the drafter's cache that is read is the committed rows' alone, the same
     as in the table's walk, where the extension rows of every position are run and rolled back too.
  4. Drafts are greedy and a draft d_j depends only on the layer's state at p and the drafts before it: a round of fewer rows makes the
     same first drafts (``DraftTable.drafts[p][:R - 1]``).
  5. Acceptance is ``mtp5.accept_greedy``: d_j is kept while it equals the target's argmax of row j - 1, which for rows whose inputs are
     the kept ones is the decode's token.  ``replay`` compares the table's drafts with the decode's tokens, which is that.

``test_mtp_replay.py`` checks the equivalence on the toy backend with a drafter whose cache keeps stale rows past a rollback: the engine's
rounds (positions, drafts, kept counts, emitted tokens), with and without one-row steps between them, equal ``replay``'s.

    mtp_replay.py table --greedy DIR/greedy.npz --out DIR [--check-prefill]      # the drafter-only process (the chips)
    mtp_replay.py replay --greedy DIR/greedy.npz --table DIR/table.npz            # the host pass
"""

from __future__ import annotations

import argparse
import sys
import time
import types
from pathlib import Path

import numpy as np

from models.demos.blackhole.qwen38_flash_next.persistent import mtp5, rounds

K_MAX = 4  # drafts a round at five rows
# Fused verification at 51 tokens and the current short-context single-row reference.
VERIFY_MS = rounds.FUSED_VERIFY_MS
ONE_ROW_MS = rounds.ONE_ROW_US / 1000.0


class DraftTable:
    """The drafts of a round that starts at each position of the true sequence: ``drafts[p]`` = [d_1 .. d_k]; and the drafter's counts."""

    def __init__(self, prompt_len: int, drafts: dict[int, list[int]], stats: dict | None = None):
        self.prompt_len, self.drafts, self.stats = prompt_len, drafts, stats or {}

    def save(self, path: Path) -> None:
        pos = sorted(self.drafts)
        np.savez(path, prompt_len=np.array(self.prompt_len), positions=np.array(pos), drafts=np.array([self.drafts[p] for p in pos]),
                 stat_keys=np.array(list(self.stats), dtype="U64"), stat_values=np.array(list(self.stats.values()), dtype=float))

    @classmethod
    def load(cls, path: Path) -> "DraftTable":
        d = np.load(path)
        stats = {str(k): float(v) for k, v in zip(d["stat_keys"], d["stat_values"])}
        return cls(int(d["prompt_len"]), {int(p): [int(t) for t in row] for p, row in zip(d["positions"], d["drafts"])}, stats)


def build_table(drafter, greedy: rounds.Greedy, k: int = K_MAX, log=print) -> DraftTable:
    """Walk the true sequence once with ``drafter`` (an ``MtpDrafter`` over a layer): align over the prompt, then at each position p from the
    prompt's end propose k drafts and align over the true row at p."""

    n, S = len(greedy.prompt), greedy.tokens
    finals = greedy.finals
    if finals is None or any(p not in finals for p in range(n + len(S) - 1)):
        raise ValueError("the greedy decode saved no target residuals for every position it ran (rounds.py greedy saves them)")
    drafter.start(greedy.prompt, [finals[t] for t in range(n)], S[0])
    drafts: dict[int, list[int]] = {}
    t0 = time.time()
    for m in range(1, len(S)):  # a round that starts after m emitted tokens: L = S[m - 1] at p = n + m - 1
        p = n + m - 1
        drafts[p] = drafter.propose(S[:m], k)
        record = rounds.RoundRecord("one", p, S[m - 1], [], [S[m]], 0, [S[m]])
        drafter.observe(record, [types.SimpleNamespace(final=finals[p])])
    log(f"mtp_replay: drafts d_1 .. d_{k} at {len(drafts)} positions in {time.time() - t0:.0f} s")
    return DraftTable(n, drafts, {key: float(v) for key, v in drafter.stats.items()})


def replay(table: DraftTable, greedy: rounds.Greedy, rows: int, new: int) -> rounds.Result:
    """The rounds of ``rows`` rows from the table and the true tokens, as the engine plays them: the round after m emitted tokens starts at
    p = n + m - 1 with drafts ``table.drafts[p][:rows - 1]``, and the target's argmax of row i is the decode's token S[m + i]."""

    n, S = table.prompt_len, greedy.tokens
    if not 2 <= rows <= K_MAX + 1:
        raise ValueError(f"{rows} rows: 2 to {K_MAX + 1}")
    if new + rows > len(S):
        raise ValueError(f"{new} new tokens and {rows} rows need {new + rows} of the decode's tokens, it has {len(S)}")
    m, out = 1, []
    while m < new:
        p = n + m - 1
        drafts = table.drafts[p][: rows - 1]
        argmaxes = [S[m + i] for i in range(rows)]
        accepted, nxt = mtp5.accept_greedy(drafts, argmaxes)
        record = rounds.RoundRecord("group", p, S[m - 1], drafts, argmaxes, accepted, drafts[:accepted] + [nxt])
        if record.emitted != S[m : m + accepted + 1]:
            raise RuntimeError(f"the round at {p} emitted {record.emitted}, the decode's {S[m : m + accepted + 1]}")
        out.append(record)
        m += accepted + 1
    return rounds.Result(S[:m], out, 0)


def hit_rates(table: DraftTable, greedy: rounds.Greedy, new: int) -> list[tuple[int, int]]:
    """For each draft index j = 1 .. k: (right, tried) over the positions a round could start at (the first ``new`` tokens), a draft being
    right when it equals the decode's token it stands for, whatever the drafts before it were."""

    n, S = table.prompt_len, greedy.tokens
    k = len(next(iter(table.drafts.values())))
    out = []
    for j in range(1, k + 1):
        tried = right = 0
        for m in range(1, new):
            p = n + m - 1
            if m + j - 1 < len(S) and p in table.drafts:
                tried += 1
                right += int(table.drafts[p][j - 1] == S[m + j - 1])
        out.append((right, tried))
    return out


def stats_lines(table: DraftTable, greedy: rounds.Greedy, new: int, rows_list=(2, 3, 5)) -> list[str]:
    lines = []
    s = table.stats
    if s.get("prefill_checked"):
        lines.append(f"mtp_replay: the MTP layer's prediction equals the prompt's next token on {int(s['prefill_right'])} of "
                     f"{int(s['prefill_checked'])} prompt rows ({100 * s['prefill_right'] / s['prefill_checked']:.0f}%)")
    hits = hit_rates(table, greedy, new)
    lines.append("mtp_replay: draft j equals the decode's token it stands for (whatever came before): "
                 + ", ".join(f"d_{j + 1} {r}/{t} ({100 * r / max(t, 1):.0f}%)" for j, (r, t) in enumerate(hits)))
    for rows in rows_list:
        if new + rows > len(greedy.tokens):
            continue
        res = replay(table, greedy, rows, new)
        tpr = res.tokens_per_round()
        line = (f"mtp_replay: R={rows}: {len(res.emitted)} tokens in {len(res.rounds)} rounds, drafts kept per round (0 to {rows - 1}) "
                f"{res.histogram(rows)}, tokens a round {tpr:.2f}")
        if rows in VERIFY_MS:
            line += (f"; the outer80 fused verify pass alone is {VERIFY_MS[rows]} ms against {tpr * ONE_ROW_MS:.1f} ms for {tpr:.2f} one-row steps "
                     f"(break-even for verify plus drafting plus commit)")
        lines.append(line)
    for key, label in (("prefill", "prompt alignment"), ("align", "alignment"), ("extension", "extension")):
        if s.get(key + "_rows"):
            lines.append(f"mtp_replay: {label}: {int(s[key + '_rows'])} rows, {1000 * s[key + '_s'] / s[key + '_rows']:.1f} ms a row (host-driven, eager)")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("table", help="the drafter-only process: the drafts at every position of the true sequence (the chips)")
    r = sub.add_parser("replay", help="the rounds from a saved table, on the host")
    for p in (t, r):
        p.add_argument("--greedy", default="", help="rounds.py greedy's npz (tokens and target residuals)")
        p.add_argument("--new", type=int, default=0, help="tokens to replay (default: all the decode has, less five)")
    t.add_argument("--resident-mtp", action="store_true", help="load only the draft layer's BF4 pair once")
    t.add_argument("--draft-head", choices=("full", "candidates", "fused"), default="full")
    t.add_argument("--profile-host", action="store_true", help="save host call profile for table generation")
    t.add_argument("--profile-extension", action="store_true", help="fence and time the first extension of each proposal")
    t.add_argument("--greedy-batch", nargs="+", default=[], metavar="NPZ",
                   help="several greedy files in one process (instead of --greedy): each one's table to OUT/<its directory's name>/")
    t.add_argument("--out", required=True)
    t.add_argument("--check-prefill", action="store_true", help="the LM head on every prompt row: how many next tokens the layer gets right")
    t.add_argument("--context", type=int, default=262144)
    r.add_argument("--table", required=True)
    a = ap.parse_args(argv)
    batch = [Path(f) for f in getattr(a, "greedy_batch", [])]
    if not a.greedy and not batch:
        ap.error("--greedy or --greedy-batch")
    greedy = rounds.Greedy.load(Path(a.greedy) if a.greedy else batch[0])
    new = a.new or len(greedy.tokens) - 5
    if a.mode == "replay":
        for line in stats_lines(DraftTable.load(Path(a.table)), greedy, new):
            print(line, flush=True)
        return 0
    from models.demos.blackhole.qwen38_flash_next.persistent import bench, mtp_drafts, mtp_smoke
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    bench.require_clone_ttnn()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mesh = osh.open_mesh()
    try:
        t0 = time.time()
        h, _builder, model, components = mtp_smoke.build(mesh, out, a.context)
        print(f"mtp_replay: the MTP components built in {time.time() - t0:.0f} s", flush=True)
        if a.draft_head == "fused":
            from models.demos.blackhole.qwen38_flash_next.persistent import lm_head

            lm_head.LmHead(model, mode="both").install()
        timer = None
        if a.profile_extension:
            import ttnn

            timer = mtp_drafts.ExtensionTimer(lambda: ttnn.synchronize_device(mesh))
        make = lambda: mtp_drafts.MtpDrafter(mtp_drafts.ChipMtp(model, components, h, timer=timer, candidates=a.draft_head != "full"), K_MAX + 1, check_prefill=a.check_prefill)  # noqa: E731
        from contextlib import nullcontext

        if batch:
            with mtp_drafts.resident_experts(components.decoder_layer) if a.resident_mtp else nullcontext():
                for path in batch:
                    t1 = time.time()
                    g = rounds.Greedy.load(path)
                    drafter = make()
                    try:
                        table = build_table(drafter, g)
                    finally:
                        drafter.close()
                    name = path.parent.name
                    (out / name).mkdir(parents=True, exist_ok=True)
                    table.save(out / name / "table.npz")
                    for line in stats_lines(table, g, a.new or len(g.tokens) - 5):
                        print(f"[{name}] {line}", flush=True)
                    print(f"mtp_replay: batch {name}: table in {time.time() - t1:.0f} s", flush=True)
            print("mtp_replay: PASS", flush=True)
            return 0
        drafter = make()

        with mtp_drafts.resident_experts(components.decoder_layer) if a.resident_mtp else nullcontext():
            try:
                if a.profile_host:
                    import cProfile

                    with cProfile.Profile() as profiler:
                        table = build_table(drafter, greedy)
                    profiler.dump_stats(str(out / "draft.prof"))
                else:
                    table = build_table(drafter, greedy)
            finally:
                drafter.close()
        table.save(out / "table.npz")
        if timer:
            for line in timer.report():
                print(line, flush=True)
        for line in stats_lines(table, greedy, new):
            print(line, flush=True)
        print("mtp_replay: PASS", flush=True)
        return 0
    finally:
        osh.close_mesh(mesh)


if __name__ == "__main__":
    sys.exit(main())
