# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""MTP verify-and-commit for R-row persistent decode (the MTP-4 round is R = 5: the last token plus four drafts), on the CPU.

Nothing here opens a device or imports ttnn.  It holds what the persistent path must do between two verify passes, written so a
test can hold it against production (ttnn/mtp_v2.py, ttnn/speculative_sampling.py, ttnn/fused/gdn_rows_scan):

  * acceptance: ``accept_greedy`` (production's decide_greedy / accept_rows) and ``accept_point_mass`` (production's
    speculative_sampling.accept_point_mass: drafts are greedy, so the draft distribution is a point mass), with the uniform draws
    consumed in production's order;
  * bookkeeping: ``commit`` -- the next position, which KV rows stay valid, the GDN prefix-state slot and the conv-history window
    to keep, the tokens emitted;
  * a numpy reference of one GDN layer over R rows in the kernel's tile form (``gdn_rows_tile``: the whole 32-row tile through the
    conv and norms, the gates of every row at once, the per-row recurrence with one-hot row masks) against R sequential one-row
    steps (``gdn_rows_sequential``), and the rollback (``commit_state`` / ``commit_history``);
  * ``project``: the per-token time of R-row decode against one row, every input a ``Figure`` marked measured or estimated.

See b1/MTP5.md for the design these support."""

from __future__ import annotations

import dataclasses
from typing import Callable, Sequence

import numpy as np

HISTORY_ROWS = 3  # the conv's FIR inputs before row 0
HEADS, KEY_HEADS, HEAD_DIM = 12, 4, 128  # per device (the 1 x 4 mesh splits the heads)
QKV_WIDTH, VALUE_WIDTH, PROJECTION_WIDTH = 2560, 1536, 4160
Q_COL, K_COL, V_COL, Z_COL, A_COL, B_COL = 0, 512, 1024, 2560, 4096, 4128  # the projection's column groups (tile ids x 32)
EPS = 1e-6


# ---------------------------------------------------------------------------------------------------------------- acceptance


def accept_greedy(drafts: Sequence[int], argmaxes: Sequence[int]) -> tuple[int, int]:
    """Greedy verify (production's decide_greedy, mtp_v2.py:1851, and the device's accept_rows, mtp_v2.py:296): ``drafts`` [d_1 .. d_k],
    ``argmaxes`` [g_0 .. g_k] (g_i the argmax of verify row i, whose input is row i's token).  Draft d_i is accepted while it equals
    g_{i-1}; -> (a, the next token g_a): a drafts kept, then the target's own token (the bonus when a = k)."""

    drafts, argmaxes = [int(d) for d in drafts], [int(g) for g in argmaxes]
    if len(argmaxes) != len(drafts) + 1:
        raise ValueError(f"{len(drafts)} drafts need {len(drafts) + 1} verify rows, got {len(argmaxes)}")
    accepted = 0
    while accepted < len(drafts) and argmaxes[accepted] == drafts[accepted]:
        accepted += 1
    return accepted, argmaxes[accepted]


def inverse_cdf(probabilities: np.ndarray, uniform: float) -> int:
    """Production's _inverse_cdf (sampling.py:539): the first kept position whose cumulative probability exceeds ``uniform``, the last
    positive one if none (cumsum and the comparison in the distribution's dtype)."""

    p = np.asarray(probabilities)
    cumulative = np.cumsum(p, dtype=p.dtype)
    index = int(np.searchsorted(cumulative, p.dtype.type(uniform), side="right"))
    return min(index, int(np.nonzero(p > 0)[0].max()))


@dataclasses.dataclass(frozen=True)
class RowDistribution:
    """One verify row's post-processed distribution (production's Qwen38RowDistribution): the kept tokens and their probabilities."""

    tokens: np.ndarray  # int64 [n]
    probabilities: np.ndarray  # floating [n], summing to 1

    def probability(self, token: int) -> float:
        hits = np.nonzero(self.tokens == int(token))[0]
        return 0.0 if hits.size == 0 else float(self.probabilities[hits[0]])

    def without(self, token: int) -> "RowDistribution":
        """Conditioned on ``token`` not drawn: norm(max(0, p - delta(token)))."""

        remaining = self.probabilities * (self.tokens != int(token)).astype(self.probabilities.dtype)
        total = remaining.sum(dtype=remaining.dtype)
        if not total > 0:
            raise ValueError(f"no probability mass remains without token {token}")
        return RowDistribution(self.tokens, remaining / total)

    def draw(self, uniform: float) -> int:
        return int(self.tokens[inverse_cdf(self.probabilities, uniform)])


@dataclasses.dataclass(frozen=True)
class Acceptance:
    accepted: int  # a: drafts kept
    token: int  # the token after them (the resampled token on a rejection, the bonus otherwise)
    probabilities: tuple[float, ...]  # p_j(d_{j+1}) of the rows examined
    draws: int  # uniforms consumed: a + 2 on a rejection, k + 1 when every draft is kept
    rejected: bool


def accept_point_mass(distribution: Callable[[int], RowDistribution], drafts: Sequence[int], uniform: Callable[[], float]) -> Acceptance:
    """Sampled verify with greedy drafts (production's accept_point_mass, speculative_sampling.py:51): for row j, accept d_{j+1} when
    u_j < p_j(d_{j+1}); on the first rejection draw from p_j without d_{j+1} with the next uniform; when all k are accepted draw the
    bonus from p_k.  ``distribution(j)`` is asked row by row (a row past the rejection is never built).  The draws come from the
    request's one generator in the order u_0, u_1, .., then v -- the order a device sampler must reproduce to stay seed-compatible."""

    drafts = [int(d) for d in drafts]
    if not drafts:
        raise ValueError("a pass proposes at least one draft")
    probabilities = []
    for row, draft in enumerate(drafts):
        target = distribution(row)
        probability = target.probability(draft)
        probabilities.append(probability)
        if float(uniform()) < probability:
            continue
        return Acceptance(row, target.without(draft).draw(float(uniform())), tuple(probabilities), row + 2, True)
    return Acceptance(len(drafts), distribution(len(drafts)).draw(float(uniform())), tuple(probabilities), len(drafts) + 1, False)


# ---------------------------------------------------------------------------------------------------------------- bookkeeping


@dataclasses.dataclass(frozen=True)
class Commit:
    """What one verify pass of ``rows`` rows at positions P .. P+rows-1 keeps when a drafts are accepted."""

    next_position: int  # the next pass's row 0: P + a + 1 (production: P <- P + a + 1 on the device)
    kept: range  # positions whose KV rows (QSA, MTP layer) and GDN steps stand: P .. P + a
    stale: range  # positions written by this pass and rejected: P + a + 1 .. P + rows - 1 (rewritten by the next pass, masked until then)
    gdn_slot: int  # the GDN prefix-state slot that becomes the state: a (slot s = the state after s + 1 rows)
    conv_window: tuple[int, int]  # window rows [a + 1, a + 4) become the conv history (window = [history rows 0..2 | the pass's rows])
    emitted: tuple[int, ...]  # tokens out: d_1 .. d_a, then the pass's token
    next_tokens: tuple[int, ...]  # the next pass's row 0 token (= the last emitted)


def commit(position: int, rows: int, drafts: Sequence[int], accepted: int, token: int) -> Commit:
    if not 0 <= accepted <= rows - 1 or len(drafts) != rows - 1:
        raise ValueError(f"{rows} rows carry {rows - 1} drafts and accept 0..{rows - 1}, got {len(drafts)} drafts, a = {accepted}")
    emitted = tuple(int(d) for d in drafts[:accepted]) + (int(token),)
    return Commit(position + accepted + 1, range(position, position + accepted + 1), range(position + accepted + 1, position + rows),
                  accepted, (accepted + 1, accepted + 1 + HISTORY_ROWS), emitted, (int(token),))


def commit_state(prefix: np.ndarray, accepted: int) -> np.ndarray:
    """The committed GDN state: prefix slot a (prefix [rows, heads, 128, 128])."""

    return prefix[accepted].copy()


def commit_history(history: np.ndarray, rows_qkv: np.ndarray, accepted: int) -> np.ndarray:
    """The committed conv history (GdnCommit's conv items): window rows a+1 .. a+3, window = [history rows 0..2 | the pass's q|k|v rows]."""

    window = np.concatenate([history[:HISTORY_ROWS], rows_qkv], axis=0)
    return window[accepted + 1 : accepted + 1 + HISTORY_ROWS].copy()


# ---------------------------------------------------------------------------------------------------------------- GDN reference


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def _l2(x):
    return x / np.sqrt((x * x).sum(axis=-1, keepdims=True) + EPS)


def gdn_step_ref(proj_row, older, taps, dt_bias, neg_exp_a, norm, state):
    """One token through one GDN layer (gdn_step.reference_step's arithmetic in fp32 numpy, without the bf16 rounding points):
    ``proj_row`` [4160], ``older`` [3, 2560] (oldest first), ``taps`` [4, 2560], ``state`` [12, 128, 128].  -> (state', gated [1536])."""

    f = np.float32
    conv = (older * taps[:3]).sum(axis=0, dtype=f) + proj_row[:QKV_WIDTH] * taps[3]
    qkv = conv * _sigmoid(conv)
    new_state, gated = np.empty_like(state), np.empty(VALUE_WIDTH, dtype=f)
    for h in range(HEADS):
        kh = h // (HEADS // KEY_HEADS)
        q = _l2(qkv[Q_COL + kh * HEAD_DIM : Q_COL + (kh + 1) * HEAD_DIM])
        k = _l2(qkv[K_COL + kh * HEAD_DIM : K_COL + (kh + 1) * HEAD_DIM])
        v = qkv[V_COL + h * HEAD_DIM : V_COL + (h + 1) * HEAD_DIM]
        beta = _sigmoid(proj_row[B_COL + h])
        decay = np.exp(neg_exp_a[h] * _softplus(proj_row[A_COL + h] + dt_bias[h]))
        s = state[h] * decay
        delta = (v - k @ s) * beta
        s = s + np.outer(k, delta)
        o = (q @ s) * f(HEAD_DIM**-0.5)
        z = proj_row[Z_COL + h * HEAD_DIM : Z_COL + (h + 1) * HEAD_DIM]
        gated[h * HEAD_DIM : (h + 1) * HEAD_DIM] = norm * o / np.sqrt((o * o).mean() + EPS) * _sigmoid(z)
        new_state[h] = s
    return new_state.astype(f), gated.astype(f)


def gdn_rows_sequential(proj, history, taps, dt_bias, neg_exp_a, norm, state, rows: int):
    """The claim GdnRowsHead (and production's gdn_rows_scan) must meet: ``rows`` sequential one-row steps, the conv ring from the
    history.  -> (prefix [rows, 12, 128, 128]: slot a = the state after a + 1 rows, gated [rows, 1536])."""

    window = np.concatenate([history[:HISTORY_ROWS], proj[:, :QKV_WIDTH]], axis=0)
    prefix, gated, s = [], [], state
    for r in range(rows):
        s, g = gdn_step_ref(proj[r], window[r : r + HISTORY_ROWS], taps, dt_bias, neg_exp_a, norm, s)
        prefix.append(s)
        gated.append(g)
    return np.stack(prefix), np.stack(gated)


def gdn_rows_tile(proj, history, taps, dt_bias, neg_exp_a, norm, state, rows: int):
    """The same in the kernel's tile form (gdn_rows_scan compute.cpp): the 32-row tile through the conv (three shifted window slots)
    and both l2 norms at once, the gates of every row at once, then per row r on whole 32-row tiles: S' = S * decay_r;
    v_read = K S'; delta_b = ((V - v_read) * M_r) * beta_r; S = S' + K^T delta_b; o = (Q S) / sqrt(128), row r kept.  M_r is the
    one-hot row mask: the outer product's contraction over the tile's rows sees row r only, which is what makes the rows sequential.
    Rows past ``rows`` are padding (finite, masked).  ``proj`` [32, 4160]."""

    f = np.float32
    window = np.concatenate([history[:HISTORY_ROWS], proj[:, :QKV_WIDTH]], axis=0)  # 35 rows
    slots = [window[i : i + 32] for i in range(HISTORY_ROWS)]
    conv = sum(slots[i] * taps[i] for i in range(HISTORY_ROWS)) + proj[:, :QKV_WIDTH] * taps[3]
    qkv = conv * _sigmoid(conv)
    beta_all = _sigmoid(proj[:, B_COL : B_COL + HEADS])  # [32, 12]: element (row, head)
    decay_all = np.exp(neg_exp_a * _softplus(proj[:, A_COL : A_COL + HEADS] + dt_bias))
    prefix = np.empty((rows, HEADS, HEAD_DIM, HEAD_DIM), dtype=f)
    gated = np.empty((rows, VALUE_WIDTH), dtype=f)
    for h in range(HEADS):
        kh = h // (HEADS // KEY_HEADS)
        q = _l2(qkv[:, Q_COL + kh * HEAD_DIM : Q_COL + (kh + 1) * HEAD_DIM])  # [32, 128]
        k = _l2(qkv[:, K_COL + kh * HEAD_DIM : K_COL + (kh + 1) * HEAD_DIM])
        v = qkv[:, V_COL + h * HEAD_DIM : V_COL + (h + 1) * HEAD_DIM]
        s, o_rows = state[h], np.zeros((32, HEAD_DIM), dtype=f)
        for r in range(rows):
            mask = np.zeros((32, 1), dtype=f)
            mask[r] = 1.0
            s = s * decay_all[r, h]
            delta_b = ((v - k @ s) * mask) * beta_all[r, h]
            s = s + k.T @ delta_b
            o_rows[r] = ((q @ s) * f(HEAD_DIM**-0.5))[r]
            prefix[r, h] = s
        z = proj[:rows, Z_COL + h * HEAD_DIM : Z_COL + (h + 1) * HEAD_DIM]
        o = o_rows[:rows]
        gated[:, h * HEAD_DIM : (h + 1) * HEAD_DIM] = norm * o / np.sqrt((o * o).mean(axis=-1, keepdims=True) + EPS) * _sigmoid(z)
    return prefix, gated


# ---------------------------------------------------------------------------------------------------------------- projection


@dataclasses.dataclass(frozen=True)
class Figure:
    value: float
    unit: str
    kind: str  # "measured" or "estimated"
    source: str


M, E = "measured", "estimated"
FIGURES = {
    "step_1row": Figure(10.159, "ms", M, "NOTES.md 0/25b: best persistent step, 51 tokens, head split X=2"),
    "gdn_layers": Figure(36, "layers", M, "model"),
    "qsa_layers": Figure(12, "layers", M, "model"),
    "gdn_layer_1row": Figure(198.0, "us", M, "spike-report: a GDN layer alone 196-200 us"),
    "qsa_layer_1row": Figure(217.0, "us", M, "spike-report: a QSA layer 191-244 us (midpoint)"),
    "moe_gr_1row": Figure(63.5, "us", M, "NOTES.md 8r: MoE + MLP-GR, one row, both pairs"),
    "moe_gr_2row": Figure(85.9, "us", M, "NOTES.md 8r (caster window 2026-12-18): MoE + MLP-GR, two rows, both pairs"),
    "moe_gr_3row": Figure(113.1, "us", M, "NOTES.md 8r: three rows, both pairs"),
    "moe_gr_4row": Figure(138.2, "us", E, "not measured: midway between three and five rows"),
    "moe_gr_5row": Figure(163.2, "us", M, "NOTES.md 8r: five rows, both pairs (standalone harness: R hubs, fabric cores, caster)"),
    "gdn_head_wait_1row": Figure(66.2, "us", M, "NOTES.md 25b: the route hub's wait for the heads, X=2"),
    "gdn_head_wait_5row": Figure(108.0, "us", E, "production gdn_rows_scan at R=5, split 4: 113 us a call (one die, traced) less ~5 us"),
    "pretail_growth_5row": Figure(9.0, "us", E, "a GDN layer's output and next-layer projections at 5 rows: weight-bound, +~25% of ~36 us"),
    "qsa_attention_factor_5row": Figure(1.5, "x", E, "production QSA block 9.78 -> 15.48 ms (x1.58) from 1 to 5 rows, profile 2026-12-17"),
    "lm_head_1row": Figure(371.0, "us", E, "lane 1's LM head estimate"),
    "lm_head_factor_5row": Figure(1.2, "x", E, "weight-bound: 5 rows of logits read the vocabulary weights once"),
    "draft_fusion": Figure(30.0, "us", E, "MTP input fusion (two zc RMSNorms, two fc projections, an add) and the embedding"),
    "commit": Figure(0.2, "ms", E, "GdnCommit for 36 layers: about 74 MB of DRAM reads and writes a device at 350-400 GB/s"),
    "tokens_per_pass_greedy_5row": Figure(2.06, "tokens", M, "production profile 2026-12-17, one prompt"),
    "tokens_per_pass_sampled_5row": Figure(1.88, "tokens", M, "production profile 2026-12-17, one prompt"),
}


def expected_tokens(rows: int, alpha: float) -> float:
    """Tokens a pass of ``rows`` rows yields when each draft is accepted with probability ``alpha`` given its predecessors were:
    1 + alpha + .. + alpha^(rows-1).  A constant alpha is an estimate; a falling acceptance profile favors fewer rows."""

    return sum(alpha**i for i in range(rows))


def alpha_from(tokens_per_pass: float, rows: int) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if expected_tokens(rows, mid) < tokens_per_pass else (lo, mid)
    return (lo + hi) / 2


def project(rows: int, mode: str = "greedy", fig: dict | None = None) -> dict:
    """The per-token time of an R-row persistent round against today's one-row step (ms).  MoE + MLP-GR takes the 8r harness's
    time at R rows; the other five-row increments are interpolated linearly between one and five rows (an estimate).  The round: verify (36 GDN + 12 QSA layers at R rows, the LM head at R rows),
    drafting (the MTP layer over the R verify rows -- the alignment pass, d_1 -- then R - 2 one-row MTP steps, each with an LM head),
    and the commit.  The sampled mode's host round trip is not counted (production's split sampled path idles 4.57 ms on it)."""

    fig = fig or FIGURES
    v = {k: f.value for k, f in fig.items()}
    t = (rows - 1) / 4
    step1 = v["step_1row"]
    other = step1 - (v["gdn_layers"] * v["gdn_layer_1row"] + v["qsa_layers"] * v["qsa_layer_1row"] + v["lm_head_1row"]) / 1000
    moe = v[f"moe_gr_{rows}row"] - v["moe_gr_1row"]
    # the heads at R rows: the figure for R rows where one is given (measured), else a line between one and five rows
    head_r = v.get(f"gdn_head_wait_{rows}row", v["gdn_head_wait_1row"] + (v["gdn_head_wait_5row"] - v["gdn_head_wait_1row"]) * t)
    gdn_r = v["gdn_layer_1row"] + (head_r - v["gdn_head_wait_1row"]) + moe + v["pretail_growth_5row"] * t
    attention_1row = v["qsa_layer_1row"] - v["moe_gr_1row"]
    qsa_r = v["qsa_layer_1row"] + attention_1row * (v["qsa_attention_factor_5row"] - 1) * t + moe
    lm_r = v["lm_head_1row"] * (1 + (v["lm_head_factor_5row"] - 1) * t)
    verify = (v["gdn_layers"] * gdn_r + v["qsa_layers"] * qsa_r + lm_r) / 1000 + other
    if rows == 1:
        return {"rows": 1, "verify": step1, "drafting": 0.0, "commit": 0.0, "round": step1, "tokens": 1.0, "per_token": step1, "speedup": 1.0}
    align = (qsa_r + v["lm_head_1row"] + v["draft_fusion"]) / 1000
    draft_step = (v["qsa_layer_1row"] + v["lm_head_1row"] + v["draft_fusion"]) / 1000
    drafting = align + (rows - 2) * draft_step
    round_ms = verify + drafting + v["commit"]
    alpha = alpha_from(v[f"tokens_per_pass_{mode}_5row"], 5)
    tokens = expected_tokens(rows, alpha)
    return {"rows": rows, "verify": verify, "drafting": drafting, "commit": v["commit"], "round": round_ms, "alpha": alpha, "tokens": tokens,
            "per_token": round_ms / tokens, "speedup": step1 / (round_ms / tokens), "break_even_round": tokens * step1}


# Today's inputs (2026-12-19): the one-row step and its layers as the best build measures them, the LM head as profiled.  The
# R-row increments keep FIGURES' values until they are measured on today's blocks (gdn_head_wait_Rrow: persist-mtpq).
FIGURES_NOW = {
    **FIGURES,
    "step_1row": Figure(6.628, "ms", M, "NOTES.md 0, 2026-12-19: the best step at 51 tokens (the head's early start), bit-equal"),
    "gdn_layer_1row": Figure(108.0, "us", M, "NOTES.md 27: a GDN launch in the step, the heads 23.5 us and the hub's step 84.5"),
    "qsa_layer_1row": Figure(150.0, "us", M, "NOTES.md 27/28: a QSA launch in the step, the attention 74 us and its route 77"),
    "gdn_head_wait_1row": Figure(23.5, "us", M, "NOTES.md 27: the route hub's wait for the heads, X = 2, the early start"),
    "lm_head_1row": Figure(372.0, "us", M, "NOTES.md 28: the LM head in the step's profile (prof5)"),
    # GdnRowsHead as it is: production's gdn_rows_scan standalone at split 4 under the profiler, the slowest core a pass
    # (persist-mtpq, 2026-12-19; 5.1 us a further row, the recurrence).  The block is bit-equal to it (gdn_rows_probe).
    "gdn_head_wait_2row": Figure(75.4, "us", M, "NOTES.md 27, persist-mtpq: gdn_rows_scan at two rows, the slowest core a pass"),
    "gdn_head_wait_3row": Figure(80.5, "us", M, "NOTES.md 27, persist-mtpq: three rows"),
    "gdn_head_wait_4row": Figure(85.5, "us", E, "not measured: midway between three and five rows"),
    "gdn_head_wait_5row": Figure(90.6, "us", M, "NOTES.md 27, persist-mtpq: five rows"),
}

# The same with the rows head given the one-row head's changes (the packed conv, the row-only steps, the early start): the
# one-row head's 23.5 us and one recurrence (5.1 us, measured) a further row.  An estimate; nothing is built.
FIGURES_HEAD_TUNED = {
    **FIGURES_NOW,
    **{f"gdn_head_wait_{r}row": Figure(23.5 + 5.1 * (r - 1), "us", E, "the one-row head's 23.5 us and 5.1 us a further row") for r in range(2, 6)},
}

# Accepted drafts a pass, production MTP-4 (k = 4), as the server counted them: index a = passes that kept exactly a drafts.
# /data/q38-validate/evals-20261215/raw/*.jsonl (the QuietBox report's eval run, 2026-12-15): 314 requests, 18,296 passes.
ACCEPTANCE = {
    "tool calls (bfcl), greedy": (362, 166, 200, 208, 3689),
    "JSON schema, greedy": (22, 0, 3, 8, 103),
    "speed bench, greedy": (1324, 1161, 1027, 933, 5019),
    "decode at context, greedy": (1040, 810, 587, 374, 610),
    "decode at context, sampled": (247, 150, 117, 41, 95),
}


def tokens_from_histogram(histogram: Sequence[int], rows: int) -> float:
    """Tokens a round of ``rows`` rows yields, from a histogram of drafts kept by k-draft passes: 1 + E[min(a, rows - 1)].
    Exact for rows - 1 <= k: the drafts are produced in order, each from its predecessors, so a round of fewer rows makes the
    same first drafts and keeps the same prefix of them."""

    if not 1 <= rows <= len(histogram):
        raise ValueError(f"rows must be 1..{len(histogram)} for a histogram of {len(histogram) - 1}-draft passes")
    total = sum(histogram)
    return 1.0 + sum(min(a, rows - 1) * c for a, c in enumerate(histogram)) / total


def project_measured(rows: int, workload: str, fig: dict | None = None) -> dict:
    """``project``'s round at ``rows`` rows on ``fig`` (default today's inputs), with the tokens a round taken from the measured
    acceptance of ``workload`` (ACCEPTANCE) instead of a fitted constant probability."""

    fig = fig or FIGURES_NOW
    p = dict(project(rows, "greedy", fig))
    step1 = fig["step_1row"].value
    tokens = tokens_from_histogram(ACCEPTANCE[workload], rows)
    p.update(tokens=tokens, per_token=p["round"] / tokens, speedup=step1 / (p["round"] / tokens), break_even_round=tokens * step1)
    p.pop("alpha", None)
    return p


def table_measured(fig: dict | None = None) -> str:
    lines = ["| Workload | " + " | ".join(f"R = {r}: tokens, ms a token, vs one row" for r in range(2, 6)) + " |", "|---|" + "---|" * 4]
    for workload in ACCEPTANCE:
        cells = []
        for rows in range(2, 6):
            p = project_measured(rows, workload, fig)
            cells.append(f"{p['tokens']:.2f}, {p['per_token']:.2f}, {p['speedup']:.2f}x")
        lines.append(f"| {workload} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table(mode: str = "greedy", fig: dict | None = None) -> str:
    lines = [f"| R | verify ms | drafting ms | commit ms | round ms | tokens a round | ms a token | vs one row ({mode}) |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for rows in range(1, 6):
        p = project(rows, mode, fig)
        lines.append(f"| {rows} | {p['verify']:.2f} | {p['drafting']:.2f} | {p['commit']:.2f} | {p['round']:.2f} | {p['tokens']:.2f} | "
                     f"{p['per_token']:.2f} | {p['speedup']:.2f}x |")
    return "\n".join(lines)


if __name__ == "__main__":
    for mode in ("greedy", "sampled"):
        print(table(mode))
        print()
    print("today's inputs, measured acceptance (rounds in ms: " + ", ".join(f"R = {r}: {project(r, 'greedy', FIGURES_NOW)['round']:.2f}" for r in range(1, 6)) + ")")
    print(table_measured())
    print("the rows head with the one-row head's changes, an estimate (rounds in ms: "
          + ", ".join(f"R = {r}: {project(r, 'greedy', FIGURES_HEAD_TUNED)['round']:.2f}" for r in range(1, 6)) + ")")
    print(table_measured(FIGURES_HEAD_TUNED))
