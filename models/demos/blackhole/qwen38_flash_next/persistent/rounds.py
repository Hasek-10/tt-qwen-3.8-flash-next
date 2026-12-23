# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The round engine: verify, accept, commit and emit, over the rows program (b1/ROWS_PROGRAM.md 5.13).

A round at position p with the last token L (the one token the committed state has not consumed) and R - 1 drafts d_1 .. d_{R-1}:

  1. the verify pass runs the rows [L, d_1, .., d_{R-1}] at positions p .. p + R - 1 (``Backend.group``) and gives each row's
     logits; row i's argmax g_i is the target's token after row i's input;
  2. acceptance (``mtp5.accept_greedy``, production's decide_greedy): d_i is kept while it equals g_{i-1}; a drafts are kept and the
     round's next token is g_a (the bonus token when a = R - 1);
  3. the commit keeps the first a + 1 rows (``Backend.commit``, section 5.12) and the state moves on to position p + a + 1;
  4. the round emits d_1 .. d_a and then g_a, the last of which is the next round's L.

The emitted tokens are the one-row greedy decode's, whatever the drafts are, because row i of the verify pass equals the one-row
step on the same token at the same position bit for bit and the commit keeps only rows whose input tokens the one-row decode
would have fed.  ``Greedy`` is that one-row decode (``one_row_greedy``), kept with a hash of each position's logits, and the
engine checks every round against it: the emitted tokens, and the logits of every committed row.

The drafts come from a ``Drafter``.  ``Oracle`` (stage 6.2) reads them from the one-row decode's own future tokens and corrupts them
by a schedule, so every number of accepted drafts and every position of a rejection is exercised without any MTP weights;
``mtp_drafts.py`` (stage 6.3) makes them from the MTP layer.  A ``mix`` interleaves one-row steps on P_1 (``o``) with the rounds
(``g``), which is the switch P_R -> P_1 -> P_R the design needs wherever a round of one row is cheaper (adaptive R) and at the end
of a request.

Everything here runs on a ``rows_full.Backend``; ``main`` builds the chips' (``rows_full.ChipBackend.served``) and the tests a toy.

    rounds.py greedy --reference REF.npz --new 104 --out DIR
    rounds.py oracle --rows 3 --greedy DIR/greedy.npz --new 96 --corrupt 4,0,2,1x,3,r --mix g,g,o --out DIR
    rounds.py mtp --rows 5 --greedy DIR/greedy.npz --new 96 --out DIR [--check-prefill]
"""

from __future__ import annotations

import argparse
import dataclasses
from contextlib import ExitStack
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from models.demos.blackhole.qwen38_flash_next.persistent import mtp5
from models.demos.blackhole.qwen38_flash_next.persistent import rows_full as rf

GREEDY_FILE = "greedy.npz"


def argmax_token(logits) -> int:
    """The target's greedy token: the first index of the largest logit (numpy's argmax over the float32 row, as the one-row decode
    takes it)."""

    return int(np.argmax(np.asarray(logits, np.float32)))


def logits_hash(logits) -> str:
    return hashlib.sha256(np.ascontiguousarray(logits, np.float32).tobytes()).hexdigest()[:24]


# ---------------------------------------------------------------------------------------------------------------- the one-row decode
@dataclasses.dataclass
class Greedy:
    """The one-row greedy decode of ``prompt``: ``tokens[j]`` is the j-th generated token (the argmax after the prompt, then after
    each generated token in turn), ``hashes[p]`` the hash of the logits the one-row step at position p gave, for p from the
    prompt's last position on, and ``finals[p]`` the target's layer-47 residual row of the step at p, for every p the decode ran:
    the roots the MTP layer takes (``mtp_replay.py``)."""

    prompt: list[int]
    tokens: list[int]
    hashes: dict[int, str]
    finals: dict[int, np.ndarray] | None = None  # position -> the target's layer-47 residual row there (Row.final), every position the decode ran

    def save(self, path: Path) -> None:
        pos = sorted(self.hashes)
        extra = {}
        if self.finals:
            fpos = sorted(self.finals)
            extra = dict(final_positions=np.array(fpos), finals=np.stack([np.asarray(self.finals[p], np.float32) for p in fpos]))
        np.savez(path, prompt=np.array(self.prompt), tokens=np.array(self.tokens), positions=np.array(pos),
                 hashes=np.array([self.hashes[p] for p in pos]), **extra)

    @classmethod
    def load(cls, path: Path) -> "Greedy":
        d = np.load(path)
        finals = {int(p): row for p, row in zip(d["final_positions"], d["finals"])} if "finals" in d.files else None
        return cls([int(t) for t in d["prompt"]], [int(t) for t in d["tokens"]], {int(p): str(h) for p, h in zip(d["positions"], d["hashes"])}, finals)


def one_row_greedy(backend: rf.Backend, prompt: Sequence[int], new: int, log=print) -> Greedy:
    """The prompt as one-row steps, then ``new`` generated tokens, each fed back (every step on P_1)."""

    if new < 1 or not prompt:
        raise ValueError("a prompt and at least one new token")
    hashes: dict[int, str] = {}
    finals: dict[int, np.ndarray] = {}
    row = None
    for t, token in enumerate(prompt):
        row = backend.step(int(token), t, False)
        if row.final is not None:
            finals[t] = np.array(row.final, np.float32)
        if t == len(prompt) - 1:
            hashes[t] = logits_hash(row.logits)
    tokens = [argmax_token(row.logits)]
    for j in range(new - 1):
        position = len(prompt) + j
        row = backend.step(tokens[-1], position, False)
        if row.final is not None:
            finals[position] = np.array(row.final, np.float32)
        hashes[position] = logits_hash(row.logits)
        tokens.append(argmax_token(row.logits))
    log(f"rounds: one-row greedy decode of {len(prompt)} prompt tokens and {new} new ones")
    return Greedy([int(t) for t in prompt], tokens, hashes, finals or None)


# ---------------------------------------------------------------------------------------------------------------- the drafts
class Drafter:
    """What proposes a round's drafts: ``propose(emitted, k)`` -> k tokens d_1 .. d_k, given every token emitted so far (the
    last is the round's L); ``observe(record, rows)`` is told each finished round.  ``needs_p1``: the drafter runs programs that
    need the one-row program's L1 (the MTP layer beside the served build, ``draft_room.py``), so the engine switches back to P_1
    after every verify pass and before the drafter's hooks."""

    needs_p1 = False

    def propose(self, emitted: list[int], k: int) -> list[int]:
        raise NotImplementedError

    def start(self, prompt: Sequence[int], finals: Sequence, first: int) -> None:
        """The prompt has been run as one-row steps: ``finals`` are the target's layer-47 residual rows (host copies, one a prompt
        position) and ``first`` the target's token after the prompt."""

    def observe(self, record: "RoundRecord", rows) -> None:
        """A finished round and its verify rows (the one-row step's row for a round of one row)."""

    def close(self) -> None:
        """The run is over: free what the drafter holds."""


def parse_corruption(spec: str) -> list[tuple[str, int | None]]:
    """``--corrupt``: comma-separated entries, each one round's pattern, cycled over the rounds that have drafts:

      N    N drafts are kept and draft N + 1 is wrong, the drafts after it right (N from 0; N at or above the number of drafts keeps
           them all);
      Nx   N drafts kept, draft N + 1 and every one after it wrong;
      r    a random number of drafts kept, each draft after it wrong with probability 1/2 (seeded: ``Oracle.seed``).
    """

    out: list[tuple[str, int | None]] = []
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        if part == "r":
            out.append(("r", None))
        elif part.isdigit():
            out.append(("one", int(part)))
        elif part.endswith("x") and part[:-1].isdigit():
            out.append(("rest", int(part[:-1])))
        else:
            raise ValueError(f"corruption entry {part!r}: N, Nx or r")
    if not out:
        raise ValueError("an empty corruption schedule")
    return out


class Oracle(Drafter):
    """Drafts from the one-row decode's own future tokens, wrong where the schedule says: after the m tokens emitted so far the
    target's next tokens are ``greedy.tokens[m ..]``, so the right draft d_j is ``greedy.tokens[m + j - 1]``.  A wrong draft is another
    token of ``pool`` (the prompt's own tokens: valid ids) than the right one."""

    def __init__(self, greedy: Greedy, corruption: list[tuple[str, int | None]], pool: Sequence[int] | None = None, seed: int = 0):
        self.greedy, self.corruption, self.pool = greedy, corruption, [int(t) for t in (pool or greedy.prompt)]
        self.rng, self.rounds, self.seed = np.random.default_rng(seed), 0, seed

    def wrong(self, right: int, salt: int) -> int:
        k = salt * 7 + 3
        token = self.pool[k % len(self.pool)]
        while token == right:
            k += 1
            token = self.pool[k % len(self.pool)]
        return token

    def right(self, m: int, j: int) -> int | None:
        """The right d_j after m emitted tokens (None past the end of the one-row decode's tokens)."""

        i = m + j - 1
        return self.greedy.tokens[i] if i < len(self.greedy.tokens) else None

    def propose(self, emitted: list[int], k: int) -> list[int]:
        kind, n = self.corruption[self.rounds % len(self.corruption)]
        self.rounds += 1
        m = len(emitted)
        if kind == "r":
            kept = int(self.rng.integers(0, k + 1))
            flips = self.rng.integers(0, 2, size=k)
        drafts = []
        for j in range(1, k + 1):
            right = self.right(m, j)
            if kind == "one":
                bad = j == n + 1
            elif kind == "rest":
                bad = j > n
            else:
                bad = j == kept + 1 or (j > kept + 1 and bool(flips[j - 1]))
            drafts.append(self.wrong(0 if right is None else right, m * 5 + j) if bad or right is None else right)
        return drafts


# ---------------------------------------------------------------------------------------------------------------- the engine
@dataclasses.dataclass
class RoundRecord:
    kind: str  # "group" or "one"
    position: int  # the round's first position
    last: int  # L
    drafts: list[int]
    argmaxes: list[int]  # g_0 .. g_{R-1} (one entry for a one-row step)
    accepted: int
    emitted: list[int]
    seconds: float = 0.0  # the whole round
    draft_s: float = 0.0  # the drafter's proposal (its extension rows)
    verify_s: float = 0.0  # the verify pass and its commit
    observe_s: float = 0.0  # the drafter's alignment after the round
    phases: dict = dataclasses.field(default_factory=dict)  # --time-rounds: seconds a phase, each ended by a wait for the chips (TIME_PHASES)
    trace_hit: bool | None = None


class Mismatch(RuntimeError):
    """A round whose output is not the one-row decode's."""


@dataclasses.dataclass
class Result:
    emitted: list[int]
    rounds: list[RoundRecord]
    checked_logits: int

    def histogram(self, rows: int) -> list[int]:
        h = [0] * rows
        for r in self.rounds:
            if r.kind == "group":
                h[r.accepted] += 1
        return h

    def tokens_per_round(self) -> float:
        g = [r for r in self.rounds if r.kind == "group"]
        return sum(len(r.emitted) for r in g) / len(g) if g else 0.0

    def milliseconds(self) -> dict[str, float]:
        """The mean a verify round (groups only) spent in the verify pass and its commit, in drafting and in alignment."""

        g = [r for r in self.rounds if r.kind == "group"]
        if not g:
            return {}
        return {k: 1000 * sum(getattr(r, k + "_s") for r in g) / len(g) for k in ("verify", "draft", "observe")}


def stop_drafting(cost_steps: float, rows: int, remaining: int, groups: int, produced: int) -> bool:
    """Permanent fallback for a fixed-R request. Cost includes drafting, verify, transitions and commit in P_1 steps."""
    if cost_steps == 0:
        return False
    if not 0 < cost_steps < float("inf"):
        raise ValueError("round cost must be finite and positive or zero to disable")
    return min(rows, remaining) <= cost_steps or (groups >= 8 and produced <= groups * cost_steps)


class RoundEngine:
    """The loop over a ``Backend`` (the module's doc): ``run`` prefills the prompt as one-row steps on P_1, then rounds until
    ``new`` tokens are out.  ``mix`` is the cycle of round kinds, ``g`` a verify pass of ``rows`` rows and ``o`` a one-row step; a
    mix without ``g``, or ``rows`` = 1, is the one-row decode itself."""

    def __init__(self, backend: rf.Backend, rows: int, drafter: Drafter, greedy: Greedy, mix: Sequence[str] = ("g",), log: Callable = print,
                 check_logits: bool = True, accept=None, device_n: bool = False,
                 device_gdn: bool = False, timed: bool = False, device_conv: bool = False):
        if not 1 <= rows <= 5:
            raise ValueError(f"{rows} rows: 1 to 5")
        if not mix or any(m not in ("g", "o") for m in mix):
            raise ValueError(f"mix {mix!r}: g (a round) and o (a one-row step)")
        self.backend, self.rows, self.drafter, self.greedy, self.mix, self.log, self.check_logits = backend, rows, drafter, greedy, list(mix), log, check_logits
        self.on_rows = False
        # stage D4, S3: ``round_accept.DeviceAccept`` (or None).  Every round's accept is then also decided on the device, from the drafts
        # and the verify rows' tokens as device rows, and must be the host's: a difference stops the run (Mismatch).
        self.accept, self.accept_rounds = accept, 0
        # stage D4, S4: the commit is handed the device accept's n scalar (``Backend.commit(.., n_tensor=)``): the QSA layers' commits read
        # it on the device.  The rows after a commit are checked against the one-row step as always, so a wrong n shows in the next round.
        if device_n and accept is None:
            raise ValueError("a commit with the device's n needs the device accept")
        self.device_n, self.device_commits = device_n, 0
        # ... and the device accept's count scalar: each GDN layer's state is taken from its prefix slot on the device (production's pick program)
        if device_gdn and accept is None:
            raise ValueError("GDN states by the device's count need the device accept")
        self.device_gdn = device_gdn
        if device_conv and accept is None:
            raise ValueError("conv slots by the device's count need the device accept")
        self.device_gdn = device_gdn or device_conv  # the commit is handed the count scalar: the states are picked by it too
        self.device_conv = device_conv  # ... and each GDN layer's conv slots are written from the pass's rows 0 .. a by a program on that scalar
        # --time-rounds: every phase of a group round ends with a wait for the chips (Backend.sync, when the backend has one), and its
        # host wall time goes into the record's ``phases``.  The waits are extra: a timed run's whole seconds are not an untimed run's.
        self.timed = timed

    def _mark(self, phases: dict, name: str, since: float) -> float:
        """With --time-rounds: wait for the chips, add the time since ``since`` to ``phases[name]`` -> now."""

        if not self.timed:
            return since
        sync = getattr(self.backend, "sync", None)
        if sync is not None:
            sync()
        now = time.time()
        phases[name] = phases.get(name, 0.0) + (now - since)
        return now

    def _device_accept(self, position: int, drafts: list[int], argmaxes: list[int], accepted: int, nxt: int) -> None:
        got = self.accept.round(drafts, argmaxes)
        want = (accepted + 1, nxt, drafts[:accepted] + [nxt])
        if tuple(got) != want:
            raise Mismatch(f"round at position {position}: the device accept gave n {got[0]}, next {got[1]}, emitted {got[2]}; the host's "
                           f"accept_greedy n {want[0]}, next {want[1]}, emitted {want[2]} (drafts {drafts}, argmaxes {argmaxes})")
        self.accept_rounds += 1

    def _verify_logits(self, position: int, row) -> None:
        want = self.greedy.hashes.get(position)
        if want is not None and logits_hash(row.logits) != want:
            raise Mismatch(f"the logits of the row at position {position} are not the one-row step's")

    def _check(self, emitted: list[int], start: int, record: RoundRecord) -> None:
        want = self.greedy.tokens[start : len(emitted)]
        if emitted[start:] != want:
            raise Mismatch(f"round at position {record.position}: emitted {emitted[start:]}, the one-row decode's {want} "
                           f"(drafts {record.drafts}, argmaxes {record.argmaxes}, accepted {record.accepted})")

    def run(self, new: int, *, cost_steps: float = 0, handoff: str = "off") -> Result:
        """Optionally leave the room open between alignment and the immediately following proposal."""
        if handoff not in ("off", "shared", "direct"):
            raise ValueError(f"unknown handoff: {handoff}")
        if handoff != "off" and not self.drafter.needs_p1:
            raise ValueError("draft handoff needs the MTP room")
        with ExitStack() as session:
            return self._run(new, cost_steps, handoff, session)

    def _run(self, new, cost_steps, handoff, session):
        prompt = self.greedy.prompt
        if new + self.rows > len(self.greedy.tokens):
            raise ValueError(f"{new} new tokens and {self.rows} rows need {new + self.rows} of the one-row decode's tokens, it has {len(self.greedy.tokens)}")
        row, finals = None, []
        for t, token in enumerate(prompt):
            row = self.backend.step(int(token), t, False)
            finals.append(None if row.final is None else np.array(row.final, np.float32))
        self._verify_logits(len(prompt) - 1, row)
        emitted = [argmax_token(row.logits)]
        if emitted != self.greedy.tokens[:1]:
            raise Mismatch(f"the first token {emitted}, the one-row decode's {self.greedy.tokens[:1]}")
        groups = produced = 0
        stopped = stop_drafting(cost_steps, self.rows, new - 1, groups, produced)
        if not stopped:
            self.drafter.start(prompt, finals, emitted[0])
        position, records, checked, turn = len(prompt), [], 1, 0
        while len(emitted) < new:
            kind = "o" if stopped else self.mix[turn % len(self.mix)]
            turn += 1
            t0, start, last = time.time(), len(emitted), emitted[-1]
            if kind == "o" or self.rows == 1:
                if self.on_rows:
                    self.backend.restore()
                    self.on_rows = False
                row = self.backend.step(last, position, False)
                if self.check_logits:
                    self._verify_logits(position, row)
                    checked += 1
                nxt = argmax_token(row.logits)
                record = RoundRecord("one", position, last, [], [nxt], 0, [nxt], verify_s=time.time() - t0)
                emitted.append(nxt)
                position += 1
                t1 = time.time()
                stopped = stopped or stop_drafting(cost_steps, self.rows, new - len(emitted), groups, produced)
                if not stopped:
                    self.drafter.observe(record, [row])
                record.observe_s, record.seconds = time.time() - t1, time.time() - t0
            else:
                ph: dict = {}
                drafts = [int(d) for d in self.drafter.propose(emitted, self.rows - 1)]
                tp = self._mark(ph, "drafts", t0)
                # The previous observation and this proposal share one loan of L1.
                session.close()
                t1 = time.time()
                outs = self.backend.group([last, *drafts], position, False)
                tp = self._mark(ph, "verify", tp)
                if self.timed:  # the switch into P_R, when this group paid it, is its own phase
                    enter = float(getattr(self.backend, "enter_seconds", lambda: 0.0)())
                    ph["switch_in"], ph["verify"] = enter, max(0.0, ph["verify"] - enter)
                argmaxes = [argmax_token(o.logits) for o in outs]
                accepted, nxt = mtp5.accept_greedy(drafts, argmaxes)
                if self.accept is not None:  # before the commit, as the round on the device will run it
                    self._device_accept(position, drafts, argmaxes, accepted, nxt)
                tp = self._mark(ph, "accept", tp)
                if self.check_logits:
                    for i in range(accepted + 1):
                        self._verify_logits(position + i, outs[i])
                        checked += 1
                tp = self._mark(ph, "check", tp)
                if self.device_conv:
                    self.backend.commit(position, accepted + 1, n_tensor=self.accept.n if self.device_n else None, accepted=self.accept.accepted, conv=True)
                    self.device_commits += int(self.device_n)
                elif self.device_n or self.device_gdn:
                    self.backend.commit(position, accepted + 1, n_tensor=self.accept.n if self.device_n else None,
                                        accepted=self.accept.accepted if self.device_gdn else None)
                    self.device_commits += int(self.device_n)
                else:
                    self.backend.commit(position, accepted + 1)
                self.on_rows = True
                tp = self._mark(ph, "commit", tp)
                t2 = time.time()
                record = RoundRecord("group", position, last, drafts, argmaxes, accepted, drafts[:accepted] + [nxt], draft_s=t1 - t0, verify_s=t2 - t1,
                                     phases=ph)
                if self.timed:
                    moving = getattr(getattr(self.backend, "rows", None), "moving", None)
                    record.trace_hit = getattr(moving, "last_hit", None)
                emitted += record.emitted
                position += accepted + 1
                groups += 1
                produced += len(record.emitted)
                stopped = stopped or stop_drafting(cost_steps, self.rows, new - len(emitted), groups, produced)
                continuing = not stopped and len(emitted) < new and self.mix[turn % len(self.mix)] == "g"
                if continuing and handoff == "direct":
                    session.enter_context(self.backend.room.grouped(self.backend.rows))
                elif self.drafter.needs_p1:
                    tp = time.time()
                    self.backend.restore()
                    self.on_rows = False
                    tp = self._mark(ph, "switch_out", tp)
                    if continuing and handoff == "shared":
                        session.enter_context(self.backend.room.freed())
                if not stopped:
                    tp = time.time()
                    self.drafter.observe(record, outs)
                    self._mark(ph, "align", tp)
                record.observe_s, record.seconds = time.time() - t2, time.time() - t0
            records.append(record)
            self._check(emitted, start, record)
            self.log(f"rounds: {record.kind} at {record.position}: L {record.last}, drafts {record.drafts}, argmaxes {record.argmaxes}, "
                     f"accepted {record.accepted}, emitted {record.emitted} ({len(emitted)} of {new})")
        return Result(emitted, records, checked)


def load_prompt(a) -> list[int]:
    """The prompt's token ids: ``--prompt-ids`` (a JSON list or a .npy) or the first ``--prompt-tokens`` of ``--reference``'s ids."""

    if a.prompt_ids:
        path = Path(a.prompt_ids)
        ids = np.load(path).tolist() if path.suffix == ".npy" else json.loads(path.read_text())
        if isinstance(ids, dict):
            ids = ids["ids"]
    elif a.reference:
        ids = np.load(a.reference)["ids"][: a.prompt_tokens].tolist()
    else:
        raise SystemExit("rounds: --reference or --prompt-ids")
    return [int(v) for v in ids]


def parse_mix(spec: str) -> list[str]:
    mix = [p.strip() for p in spec.split(",") if p.strip()]
    if not mix or any(m not in ("g", "o") for m in mix):
        raise ValueError(f"mix {spec!r}: g (a round) and o (a one-row step), comma-separated")
    return mix


def summary(result: Result, rows: int) -> list[str]:
    g = [r for r in result.rounds if r.kind == "group"]
    lines = [f"rounds: {len(result.emitted)} tokens in {len(g)} rounds of {rows} rows and {len(result.rounds) - len(g)} one-row steps; "
             f"drafts kept per round (0 to {rows - 1}): {result.histogram(rows)}; tokens a round {result.tokens_per_round():.2f}; "
             f"{result.checked_logits} committed rows' logits equal the one-row step's"]
    ms = result.milliseconds()
    if ms:
        lines.append(f"rounds: a round took {ms['verify']:.1f} ms in the verify pass and its commit, {ms['draft']:.1f} ms proposing drafts "
                     f"and {ms['observe']:.1f} ms aligning the drafter (host time, untraced)")
    return lines


# ---- --time-rounds: where a round's time goes
TIME_PHASES = ("drafts", "switch_in", "verify", "accept", "commit", "switch_out", "align")  # "check" (the host's logits hashes) is not a round's work
ONE_ROW_US = 5495.0  # final137 and repeat137, short-context one-row trace
FUSED_VERIFY_MS = {2: 9.518, 3: 10.812, 5: 13.976}  # outer80, 51 tokens, both fused
# Figures measured as TRACES in earlier chip runs, for the projected line (each with its source):
TRACED_VERIFY_MS = {2: 10.9, 3: 12.2, 5: 15.4}  # the verify pass alone (mtp_replay.VERIFY_MS)
TRACED_DRAFT_ROW_US = 801.4  # a draft row of a round's chain: embed, mtp_fuse, the launch, the mixer, the top-k head (d4 run, KT part=draft_round3)
TRACED_ALIGN_ROW_US = 394.4  # a row without mixer and head: embed 7.7 + fuse 113.0 + layer 273.7 (d3b run, KT part=draft_row)
TRACED_HEAD_US = 473.4  # the final mixer 74.1 and the head 399.3 on the alignment's last row (d3b run)


def time_lines(result: Result, rows: int, skip: int = 2, fed: str = "", *, fused=False) -> list[str]:
    """``KT part=round_time``: the mean host wall time of each phase of a group round, over the rounds after the first ``skip`` for eager runs, measured between waits for the chips, using only cache hits for moving verification. The
    verify pass reads each row's logits and two residual rows back, the drafter reads each token, the alignment's roots and the accept's
    tokens are uploaded.  So these are the host-driven round's times, not the device's.  ``KT part=round_time_projected``: the same round
    with the verify pass, the draft rows and the alignment rows at the figures they have as traces, and the phases that have no traced
    figure yet (accept, commit, the two switches) left at their untraced times: an upper bound of the round once those three are traced."""

    g = [r for r in result.rounds if r.kind == "group" and r.phases]
    if not g:
        return ["rounds: D4 TIME no timed group rounds (--time-rounds)"]
    moving = any(r.trace_hit is not None for r in g)
    warm = [r for r in g if r.trace_hit] if moving else (g[skip:] if len(g) > skip + 2 else g)
    if not warm:
        return ["rounds: D4 TIME no moving trace hits"]
    mode = "moving_host" if moving else "untraced_host"
    sample = "moving trace hits" if moving else "untraced rounds"
    captures = [r for r in g if r.trace_hit is False]
    mean = {p: 1000.0 * sum(r.phases.get(p, 0.0) for r in warm) / len(warm) for p in TIME_PHASES}
    total = sum(mean.values())
    totals = sorted(1000.0 * sum(r.phases.get(p, 0.0) for p in TIME_PHASES) for r in warm)
    tokens = sum(len(r.emitted) for r in warm) / len(warm)
    kept = sum(r.accepted for r in warm) / len(warm)
    one = 1e6 / ONE_ROW_US
    tps = 1000.0 * tokens / total if total > 0 else 0.0
    lines = [f"rounds: D4 TIME a round of {rows} rows, host-driven, mean of {len(warm)} {sample} (ms): "
             + ", ".join(f"{p} {mean[p]:.1f}" for p in TIME_PHASES) + f"; total {total:.1f} (median {totals[len(totals) // 2]:.1f}); {tokens:.2f} tokens a "
             f"round: {tps:.1f} tokens a second against the one-row decode's {one:.1f} (traced, {ONE_ROW_US:.0f} us a row)",
             f"KT part=round_time rows={rows} rounds={len(g)} warm={len(warm)} " + " ".join(f"{p}_ms={mean[p]:.2f}" for p in TIME_PHASES)
             + f" total_ms={total:.2f} median_total_ms={totals[len(totals) // 2]:.2f} tokens_round={tokens:.2f} kept_round={kept:.2f} tok_s={tps:.1f} "
             f"one_row_tok_s={one:.1f} ratio={tps / one:.3f} mode={mode} (each phase between two waits for the chips; host-driven: "
             "the host drives the round; drafts: the proposal's R-2 extension rows, each token read back; switch_in / switch_out: "
             "the programs' switch P_1 -> P_R and back; verify: the rows program's pass with the final mixer and LM head a row and each row's logits, "
             "hidden and final rows READ BACK; accept: the device accept with its token rows UPLOADED and three rows read back; commit: the QSA, GDN "
             f"and PLE commits; align: the kept rows through the MTP layer, each root UPLOADED from the verify row the host read{fed})"]
    if moving:
        lines.append(f"KT part=round_capture rows={rows} captures={len(captures)} hits={len(warm)} "
                     f"capture_verify_ms={1000 * sum(r.phases['verify'] for r in captures):.2f}")
    else:
        lines[1] += " UNTRACED"
    verify = FUSED_VERIFY_MS if fused else TRACED_VERIFY_MS
    if rows in verify:
        proj = {"verify": verify[rows], "drafts": (rows - 2) * TRACED_DRAFT_ROW_US / 1000.0,
                "align": ((kept + 1) * TRACED_ALIGN_ROW_US + TRACED_HEAD_US) / 1000.0}
        rest = {p: mean[p] for p in ("accept", "commit", "switch_in", "switch_out")}
        ptotal = sum(proj.values()) + sum(rest.values())
        traced_only = sum(proj.values())
        ptps = 1000.0 * tokens / ptotal if ptotal > 0 else 0.0
        lines.append(f"KT part=round_time_projected rows={rows} verify_ms={proj['verify']:.2f} drafts_ms={proj['drafts']:.2f} align_ms={proj['align']:.2f} "
                     + " ".join(f"{p}_untraced_ms={rest[p]:.2f}" for p in rest) + f" traced_part_ms={traced_only:.2f} total_ms={ptotal:.2f} "
                     f"tokens_round={tokens:.2f} tok_s={ptps:.1f} tok_s_traced_part_only={1000.0 * tokens / traced_only:.1f} one_row_tok_s={one:.1f} "
                     f"ratio={ptps / one:.3f} reference={'outer80' if fused else 'legacy'} budget_left_ms={tokens * ONE_ROW_US / 1000 - traced_only:.3f} (NOT measured as a round: arithmetic on earlier TRACED figures: the verify pass {proj['verify']} ms; "
                     f"{rows - 2} extension rows at {TRACED_DRAFT_ROW_US} us; the alignment's {kept + 1:.2f} rows at {TRACED_ALIGN_ROW_US} us and one mixer "
                     f"and head {TRACED_HEAD_US} us; accept, commit and the two switches at this run's UNTRACED times, which is why total_ms is an upper "
                     "bound; tok_s_traced_part_only is the round if those four cost nothing)")
    return lines


def launch_lines(result: Result, rows: int, greedy: Greedy, new: int, table_path: str, fed: dict, kit_text: str) -> list[str]:
    """Stage D4 S5's lines of a finished ``mtp --draft launch`` run: the MTP layer's launch drafted for the rows program in one process and the
    emitted tokens were the one-row decode's (a run that reaches here).  With ``table_path`` (the eager drafter's table of this decode): its
    replay's tokens a round at the same rows, the figure the launch's drafts should come near."""

    g = [r for r in result.rounds if r.kind == "group"]
    kept = sum(r.accepted for r in g)
    ref = ""
    if table_path:
        from models.demos.blackhole.qwen38_flash_next.persistent import mtp_replay

        try:
            want = mtp_replay.replay(mtp_replay.DraftTable.load(Path(table_path)), greedy, rows, min(new, len(greedy.tokens) - rows))
            ref = f"{want.tokens_per_round():.2f}"
        except Exception as e:  # noqa: BLE001
            ref = f"unknown ({type(e).__name__})"
    ok = bool(g) and kept > 0
    return [f"rounds: D4 S5 GATE {'PASS' if ok else 'FAIL'} the MTP launch and the rows program in one process: {len(g)} rounds of {rows} rows drafted by "
            f"the launch, {kept} drafts kept (per round 0 to {rows - 1}: {result.histogram(rows)}), tokens a round {result.tokens_per_round():.2f}"
            + (f" (the eager table's replay: {ref})" if ref else "") + f"; the {len(result.emitted)} emitted tokens are the one-row greedy decode's and "
            f"{result.checked_logits} committed rows' logits equal the one-row step's; extension rows fed the device token row: {fed.get('device', 0)}"
            + ("" if ok else " (no draft was kept: the drafter's rows are not the MTP layer's)"),
            f"KT part=d4_launch_rounds rows={rows} rounds={len(g)} kept={kept} tokens={len(result.emitted)} tokens_round={result.tokens_per_round():.2f}"
            + (f" ref_tokens_round={ref}" if ref and not ref.startswith("unknown") else "") + f" committed_rows_equal={result.checked_logits} "
            f"fed_device={fed.get('device', 0)} gate={'pass' if ok else 'fail'}"]


def gate_lines(result: Result, rows: int, engine) -> list[str]:
    """Stage D4's GATE lines of a finished run (a run that reaches them emitted the one-row decode's tokens: a difference raises before).

      wrong drafts   rounds whose drafts held a wrong one (the oracle's corruption schedule, or the MTP layer's misses): the emitted tokens
                     are the one-row decode's all the same, and every committed row's logits are the one-row step's;
      S3             the device accept equal to the host's on every round (``--accept device``)."""

    g = [r for r in result.rounds if r.kind == "group"]
    wrong = sum(1 for r in g if r.accepted < len(r.drafts))
    lines = []
    if g:
        ok = wrong > 0
        lines.append(f"rounds: D4 GATE {'PASS' if ok else 'FAIL'} wrong drafts: {wrong} of {len(g)} rounds of {rows} rows were fed a wrong draft "
                     f"(kept 0 to {rows - 1}: {result.histogram(rows)}); the {len(result.emitted)} emitted tokens are the one-row greedy decode's and "
                     f"{result.checked_logits} committed rows' logits equal the one-row step's" + ("" if ok else " (no round had a wrong draft: the gate did not test them)"))
    if getattr(engine, "accept", None) is not None:
        n = engine.accept_rounds
        ok = bool(g) and n == len(g)
        lines.append(f"rounds: D4 S3 GATE {'PASS' if ok else 'FAIL'} device accept: on {n} of {len(g)} rounds the device's n, next token and emitted "
                     "row equal the host's accept_greedy (the drafts and the verify rows' tokens uploaded as token rows, one program a round)")
        ok4 = True
        if getattr(engine, "device_n", False):
            ok4 = bool(g) and engine.device_commits == len(g)
            lines.append(f"rounds: D4 S4 GATE {'PASS' if ok4 else 'FAIL'} commit with the device's n, QSA layers: on {engine.device_commits} of {len(g)} "
                         f"rounds QsaRowsCommit read n from the device accept's scalar (no host write of n), and the rows after every commit are the "
                         f"one-row step's ({result.checked_logits} checked)")
        pick = ""
        if getattr(engine, "device_gdn", False):
            counts = getattr(engine.backend, "pick_counts", lambda: None)() or {"layers": 0, "sliced": 0, "failed": "no group ran"}
            okp = counts["layers"] > 0 and counts["sliced"] == 0 and not counts["failed"]
            ok4 = ok4 and okp
            lines.append(f"rounds: D4 S4 GATE {'PASS' if okp else 'FAIL'} GDN states by the device's count: {counts['layers']} layer commits took the state "
                         f"from the prefix slot the device accept's scalar names (production's pick program), {counts['sliced']} by the host's slice"
                         + (f"; the pick was refused: {counts['failed']}" if counts["failed"] else "")
                         + ("" if getattr(engine, "device_conv", False) else ".  NOT yet by the device's count: the conv slots, the PLE's rollback, the counters"))
            pick = f" gdn_picked={counts['layers']} gdn_sliced={counts['sliced']}"
        if getattr(engine, "device_conv", False):
            counts = getattr(engine.backend, "conv_counts", lambda: None)() or {"layers": 0, "host": 0, "failed": "no group ran"}
            okc = counts["layers"] > 0 and counts["host"] == 0 and not counts["failed"]
            ok4 = ok4 and okc
            lines.append(f"rounds: D4 S4 GATE {'PASS' if okc else 'FAIL'} conv slots by the device's count: {counts['layers']} layer commits wrote the "
                         f"slots from the pass's rows 0 .. a with a read from the device accept's scalar (conv_commit), {counts['host']} by the host's slices"
                         + (f"; the program was refused: {counts['failed']}" if counts["failed"] else "")
                         + ".  NOT yet by the device's count: the PLE's rollback, the counters")
            pick += f" conv_device={counts['layers']} conv_host={counts['host']}"
        lines.append(f"KT part=d4_accept rows={rows} rounds_checked={n}/{len(g)} wrong_rounds={wrong} tokens={len(result.emitted)} "
                     f"committed_rows_equal={result.checked_logits} device_n_commits={getattr(engine, 'device_commits', 0)}/{len(g)}{pick} "
                     f"gate={'pass' if ok and ok4 and wrong > 0 else 'fail'}")
    return lines


# ---------------------------------------------------------------------------------------------------------------- the chips' entry
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    g = sub.add_parser("greedy", help="the one-row greedy decode of a prompt (every step on P_1)")
    o = sub.add_parser("oracle", help="the round engine on oracle drafts with a corruption schedule")
    m = sub.add_parser("mtp", help="the round engine on the MTP layer's drafts")
    for p in (g, o, m):
        p.add_argument("--reference", help="full.py's npz: its ids are the prompt")
        p.add_argument("--prompt-ids", help="a JSON list of token ids, or a .npy: the prompt (instead of --reference)")
        p.add_argument("--prompt-batch", nargs="+", default=[], metavar="FILE",
                       help="greedy mode: several --prompt-ids files in one process, the state reset between them (statistics: "
                            "from the second prompt on the first step is not a new process's first step); each to OUT/<stem>/")
        p.add_argument("--prompt-tokens", type=int, default=51)
        p.add_argument("--new", type=int, required=True, help="tokens to generate")
        p.add_argument("--out", required=True)
        p.add_argument("--timeout", type=float, default=300.0)
    for p in (o, m):
        p.add_argument("--rows", type=int, required=True)
        p.add_argument("--greedy", required=True, help="the greedy mode's npz")
        p.add_argument("--round-cost-steps", type=float, default=0,
                       help="all-in group cost divided by one-row cost. Stop at break-even or worse over all groups (minimum 8) or a short tail (0 off)")
        p.add_argument("--mix", default="g", help="round kinds, cycled: g a round of R rows, o a one-row step on P_1")
        p.add_argument("--ple-rollback", default="window", choices=("window", "snap"))
    o.add_argument("--corrupt", default="4,0,2,1x,3,r", help="the corruption schedule (parse_corruption)")
    o.add_argument("--seed", type=int, default=0)
    for p in (o, m):
        p.add_argument("--accept", choices=("host", "device"), default="host",
                       help="device: every round's accept is also decided on the device (round_accept.DeviceAccept: the drafts and the verify "
                            "rows' tokens as device rows, one program) and must equal the host's; D4 S3 GATE lines")
        p.add_argument("--time-rounds", action="store_true",
                       help="time every phase of a round between waits for the chips: KT part=round_time (untraced, host-driven) and "
                            "KT part=round_time_projected (the traced figures of the parts that have them)")
        p.add_argument("--commit-n", choices=("host", "device"), default="host",
                       help="device (needs --accept device): the QSA layers' commits read n from the device accept's scalar, no host write of n; "
                            "the GDN slots, the PLE and the counters still follow the host's n (D4 S4, first half)")
        p.add_argument("--conv-n", choices=("host", "device"), default="host",
                       help="device (needs --accept device; it takes --gdn-n device with it): each GDN layer's conv slots are written from the "
                            "pass's q|k|v rows 0 .. a by one program on the device accept's count scalar, in place of the host's slices (D4 S4)")
        p.add_argument("--gdn-n", choices=("host", "device"), default="host",
                       help="device (needs --accept device): each GDN layer's recurrent state is taken from its prefix slot by production's pick "
                            "program on the device accept's count scalar, in place of the host's slice at n - 1 (D4 S4)")
    m.add_argument("--handoff", choices=("off", "shared", "direct"), default="off",
                   help="share L1 across adjacent draft hooks, optionally resume grouped verification directly")
    m.add_argument("--resident-mtp", action="store_true", help="retain only the draft layer's BF4 experts")
    m.add_argument("--draft-head", choices=("full", "candidates"), default="full")
    m.add_argument("--draft", choices=("eager", "launch"), default="eager",
                   help="launch (stage D4 S5; PERSIST_MTP_LAUNCH=1): the drafter is the MTP layer's launch and the device row of mtp_row.Kit "
                        "(embed, mtp_fuse, the launch, the final mixer, the top-k head), in the same process as the rows program; eager: today's "
                        "eager MTP layer in the draft room")
    m.add_argument("--kit-head", choices=("topk", "eager"), default="topk", help="--draft launch: the draft row's head (mtp_row.Kit)")
    m.add_argument("--kit-embed", choices=("fused", "eager"), default="fused", help="--draft launch: the draft row's embedding (mtp_row.Kit)")
    m.add_argument("--kit-fuse", choices=("eager", "once"), default="eager", help="--draft launch: mtp_fuse's form (mtp_row.Kit)")
    m.add_argument("--table", default="", help="the eager drafter's table of this decode: its replay's tokens a round beside the run's (D4 S5 line)")
    m.add_argument("--check-prefill", action="store_true", help="run the LM head on every prompt row and count the next tokens it gets right")
    for p in (o, m):
        p.add_argument("--device-reset", action="store_true", help="initialize the grouped reset image on the chips")
        p.add_argument("--packed-switch", action="store_true", help="pack the fixed reset constants in the hub upload")
        p.add_argument("--trace-gdn-commit", action="store_true", help="replay GDN state picks and convolution commits by ring slot")
        p.add_argument("--moving-verify", action="store_true", help="trace layers by position phase with --outer both")
        p.add_argument("--rectangles", action="store_true", help="use the faster multicast layout for one-row launches")
        p.add_argument("--one-program", action="store_true", help="every launch of a verify pass one program (rows_full.py)")
        p.add_argument("--launch-qkv", action="store_true", help="the GDN launches write the rows' q|k|v themselves (rows_full.py)")
        p.add_argument("--skip-rout", action="store_true", help="no DRAM copy of the rows' residuals in the moving traces (rows_full.py)")
        p.add_argument("--restore-last", action="store_true", help="P_1's restore in a pass's last launch alone (rows_full.py)")
        p.add_argument("--qsa-three-rects-rows", action="store_true", help="hub 2's three multicast rectangles at R rows (rows_full.py)")
        p.add_argument("--head-split", type=int, default=4, choices=(2, 4), help="the cores a value head at R rows (rows_full.py)")
        p.add_argument("--outer", choices=("none", "final", "ple", "both"), default="none",
                       help="batch mixer and LM head, PLE, or both in the verify pass")
        p.add_argument("--outer-fused", choices=("none", "ple", "final", "both"), default="none",
                       help="with --outer: those grouped pieces as P_1's fused programs at R rows (rows_full.py)")
        p.add_argument("--room-reserve", type=int, default=0, help="with --room: OneShot's hub_reserve in bytes (default draft_room.RESERVE)")
        p.add_argument("--room-spare", type=int, default=0, help="with --room: OneShot's hub_spare in bytes (default draft_room.SPARE)")
        p.add_argument("--room", action="store_true",
                       help="the served build in the server's L1 order (the hub range the lowest L1 buffer), and with the MTP drafter the hub "
                            "range freed around each of its hooks (draft_room.py)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == "greedy" and a.prompt_batch:
        import argparse as _ap
        import time as _time

        prompts = [(Path(f).stem, load_prompt(_ap.Namespace(prompt_ids=f, reference=None))) for f in a.prompt_batch]
        backend = rf.ChipBackend.served(out, prompts[0][1][0])
        try:
            for k, (name, ids) in enumerate(prompts):
                t0 = _time.time()
                if k:
                    backend.state = backend.model.reset_state(backend.state)
                greedy = one_row_greedy(backend, ids, a.new)
                (out / name).mkdir(parents=True, exist_ok=True)
                greedy.save(out / name / GREEDY_FILE)
                print(f"rounds: batch {name}: {len(ids)} prompt tokens and {a.new} new in {_time.time() - t0:.0f} s; greedy tokens {greedy.tokens}", flush=True)
        finally:
            backend.close()
        return 0
    if a.mode == "greedy":
        ids = load_prompt(a)
        backend = rf.ChipBackend.served(out, ids[0])
        try:
            greedy = one_row_greedy(backend, ids, a.new)
        finally:
            backend.close()
        greedy.save(out / GREEDY_FILE)
        print(f"rounds: greedy tokens {greedy.tokens}", flush=True)
        return 0
    try:
        corruption = parse_corruption(a.corrupt) if a.mode == "oracle" else None
        handoff = getattr(a, "handoff", "off")
        if handoff != "off" and not a.room:
            ap.error("--handoff requires --room")
        if handoff == "direct" and not ((a.packed_switch or a.device_reset) and a.moving_verify):
            ap.error("direct handoff requires --packed-switch --moving-verify")
        if a.trace_gdn_commit and not (a.moving_verify and a.launch_qkv and a.accept == a.conv_n == "device"):
            ap.error("--trace-gdn-commit requires --moving-verify --launch-qkv --accept device --conv-n device")
        if a.moving_verify and (a.outer != "both" or a.rows not in (2, 3, 5)):
            ap.error("--moving-verify needs --outer both and 2, 3 or 5 rows")
        if a.outer_fused != "none":
            from models.demos.blackhole.qwen38_flash_next.persistent import rows_outer

            rows_outer.check_fused(a.outer, a.outer_fused, a.rows)
            # With the launch drafter the normal restore frees RowsAct with the group's
            # temporaries before KIT uses L1. RowsAct.allocate checks its address on re-entry.
            if a.room and a.rows > 4 and (getattr(a, "draft", None) != "launch" or handoff != "off"):
                raise ValueError("five fused rows in --room require --draft launch and --handoff off")
        mix = parse_mix(a.mix)
        stop_drafting(a.round_cost_steps, a.rows, a.new, 0, 0)
    except ValueError as e:
        ap.error(str(e))
    greedy = Greedy.load(Path(a.greedy))
    backend = rf.ChipBackend.served(out, greedy.prompt[0], mtp=a.mode == "mtp", room=a.room,
                                   reserve_bytes=a.room_reserve, spare_bytes=a.room_spare, rectangles=a.rectangles)
    backend.outer = a.outer
    backend.outer_fused = a.outer_fused
    backend.device_reset = a.device_reset
    backend.packed_switch = a.packed_switch or a.device_reset
    backend.trace_gdn_commit = a.trace_gdn_commit
    backend.moving_verify = a.moving_verify
    backend.one_program, backend.launch_qkv = a.one_program, a.launch_qkv
    backend.rows_switches = dict(skip_rout=a.skip_rout, restore_last=a.restore_last, qsa_three_rects=a.qsa_three_rects_rows,
                                 head_split=a.head_split)
    backend.timeout, backend.ple_rollback = a.timeout, a.ple_rollback
    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served

    drafter = None
    try:
        if a.mode == "oracle":
            drafter = Oracle(greedy, corruption, seed=a.seed)
        else:
            from models.demos.blackhole.qwen38_flash_next.persistent import mtp_drafts

        if a.mode == "mtp" and a.draft == "launch":
            from models.demos.blackhole.qwen38_flash_next.persistent import mtp_launch as ml, mtp_row as mr, qstep

            if qstep.N_QSA != 13:
                sys.exit("rounds: --draft launch needs PERSIST_MTP_LAUNCH=1 before the process starts (the QSA region has a thirteenth ring only then)")
            say = lambda *args, **kw: print(*args, **{**kw, "flush": True})  # noqa: E731
            q = ml.install(backend)
            say(f"rounds: D4 S5 the MTP layer's launch installed as layer {ml.MTP_LAYER}, ring slot {q}; the rows program runs in the same process")
            # No QsaStep.reset here: it would zero the backbone's rings, and the target decodes in this process.  The launch's constants are
            # written again before every MTP launch (mtp_launch.refresh, backend.mtp_refresh's default), as in stage D1.
            kit = mr.Kit(backend, head=a.kit_head, fuse_form=a.kit_fuse, embed=a.kit_embed, log=say)
            backend.mtp_hang_dump = kit.hang_lines
            say(kit.describe().replace("mtp_row: D3 KIT", "rounds: D4 S5 KIT"))
            ops = mr.DeviceMtp(kit, lambda what: ml.guard(backend, f"rounds: {what}", dump=kit.hang_lines), needs_p1=True)
            drafter = mtp_drafts.MtpDrafter(ops, a.rows, check_prefill=a.check_prefill)
        elif a.mode == "mtp":
            drafter = mtp_drafts.MtpDrafter(mtp_drafts.ChipMtp(backend.model, backend.mtp_components, backend.harness, room=backend.room, candidates=a.draft_head == "candidates"), a.rows,
                                            check_prefill=a.check_prefill)
        accept = None
        if getattr(a, "accept", "host") == "device" and a.rows >= 2:
            from models.demos.blackhole.qwen38_flash_next.persistent import round_accept

            accept = round_accept.DeviceAccept(backend.mesh, backend.model.model_io.embedding, a.rows)
        engine = RoundEngine(backend, a.rows, drafter, greedy, mix, accept=accept, device_n=accept is not None and getattr(a, "commit_n", "host") == "device",
                             device_gdn=accept is not None and getattr(a, "gdn_n", "host") == "device", timed=bool(getattr(a, "time_rounds", False)),
                             device_conv=accept is not None and getattr(a, "conv_n", "host") == "device")
        from contextlib import nullcontext

        keep = a.mode == "mtp" and a.resident_mtp and not stop_drafting(a.round_cost_steps, a.rows, a.new - 1, 0, 0)
        with mtp_drafts.resident_experts(backend.mtp_components.decoder_layer) if keep else nullcontext():
            result = engine.run(a.new, cost_steps=a.round_cost_steps, handoff=handoff)
    except Mismatch as e:
        print(f"rounds: DIFFERENT: {e}", file=sys.stderr, flush=True)
        return 4
    except rows_served.DoesNotFit as e:
        print(f"rounds: {e}", file=sys.stderr, flush=True)
        return 7
    finally:
        try:
            # A failed verifier may still own the all-core hub. The draft allocator requires P_1.
            if drafter is not None and not (a.moving_verify and backend.rows is not None and backend.rows.inside):
                drafter.close()
            if locals().get("accept") is not None:
                accept.close()
            if locals().get("kit") is not None:
                kit.close()
        finally:
            backend.close()
    for line in summary(result, a.rows) + (drafter.report() if a.mode == "mtp" else []) + gate_lines(result, a.rows, engine):
        print(line, flush=True)
    if getattr(a, "time_rounds", False):
        fused = (a.outer == a.outer_fused == "both" and a.launch_qkv and a.skip_rout and a.restore_last and a.qsa_three_rects_rows)
        for line in time_lines(result, a.rows, fused=fused):
            print(line, flush=True)
    if a.mode == "mtp" and a.draft == "launch":
        for line in launch_lines(result, a.rows, greedy, a.new, a.table, ops.fed, kit.describe()):
            print(line, flush=True)
    (out / "rounds.json").write_text(json.dumps({"emitted": result.emitted, "rounds": [dataclasses.asdict(r) for r in result.rounds]}))
    print(f"rounds: emitted tokens BIT-EQUAL to the one-row greedy decode ({len(result.emitted)} tokens)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
