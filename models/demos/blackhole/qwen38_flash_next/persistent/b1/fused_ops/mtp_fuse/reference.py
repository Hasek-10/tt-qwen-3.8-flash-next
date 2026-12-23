# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""mtp_fuse's host model: the draft row's input fusion in the eager input mixer's order (``ttnn/mtp.py`` ``Qwen38TTNNMTPInput.__call__``,
wt/draft98-tmp/DRAFT-LAUNCH.md section 3), in numpy.

    fusion(h, e) = fc_hidden(norm_10240(h)) a branch + fc_embedding(norm_2560(e)) broadcast over the four branches

The order kept from the eager mixer, because each step's rounding is visible in the output's bits:

  * a norm's statistic is a sum of squares a chip (the chip's 640 columns: of the embedding, or of all four branches of the residual), fp32;
    the four chips' sums are added, divided by the full width (2,560 or 10,240), eps added, and every element is multiplied by the reciprocal
    root and by the scale (1 + w, held in fp32); the normalized row is cut to BF16;
  * a projection is the BF16 normalized row (all 2,560 inputs) times the BF16 weight, summed in fp32, cut to BF16 (640 outputs a chip);
  * the sum of the two projections is cut to BF16.

What this model cannot reproduce is the device's order inside one fp32 sum (the norm's reduction over tiles, the matmul's products) and the
SFPU's reciprocal root, so its bits are the target's only up to that: ``mtp_launch d2`` prints how many elements of the eager mixer's output it reproduces bit for bit.
``exact=True`` is the same arithmetic in float64 with no intermediate cut (the bound on what the cuts cost)."""

from __future__ import annotations

import numpy as np

BRANCHES, HIDDEN, CHIPS = 4, 2560, 4
LOCAL = HIDDEN // CHIPS
EPS = 1.0e-6
NAMES = ("embedding_norm_scale", "hidden_norm_scale", "fc_embedding", "fc_hidden")


def bf16(x) -> np.ndarray:
    """float32 values cut to BF16, round to nearest even (the packer's)."""

    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32).reshape(np.shape(x))


def weights(embedding_norm_scale, hidden_norm_scale, fc_embedding, fc_hidden) -> dict:
    """The four resident tensors as the eager mixer holds them: the scales are 1 + w (fp32), the matrices [in, out] (the checkpoint's transposed)."""

    w = {"embedding_norm_scale": np.asarray(embedding_norm_scale, np.float32).reshape(HIDDEN),
         "hidden_norm_scale": np.asarray(hidden_norm_scale, np.float32).reshape(BRANCHES, HIDDEN),
         "fc_embedding": np.asarray(fc_embedding, np.float32).reshape(HIDDEN, HIDDEN),
         "fc_hidden": np.asarray(fc_hidden, np.float32).reshape(HIDDEN, HIDDEN)}
    return w


def chip_sums(x, dtype=np.float32) -> np.ndarray:
    """The sum of squares a chip: ``x`` is [..., 2560] (hidden-sharded on the last axis); every leading axis is the chip's too."""

    x = np.asarray(x, dtype).reshape(-1, CHIPS, LOCAL)
    return (x * x).sum(axis=(0, 2), dtype=dtype)


SCALERS = ("chain", "exact")


def bf16_truncated(x) -> np.float32:
    """A float32 cut to BF16 by dropping its low 16 bits (how the eager norm's reduce writes its 1/N scaler tile: 1/2560 becomes 0x39CC = 1/2569.6,
    ``ttnn/fused/gr_read`` ``avg_scaler``)."""

    u = np.array([x], np.float32).view(np.uint32) & np.uint32(0xFFFF0000)
    return u.view(np.float32)[0]


def normalize(x, scale, exact: bool = False, scaler: str = "chain") -> np.ndarray:
    """RMS norm over all of ``x`` (the embedding's 2,560 or the residual's 10,240 values) with the scale 1 + w, cut to BF16.  ``scaler``: "chain" takes
    the mean with the eager post-norm's truncated BF16 1/N (0.39 % under 1/N for both widths, so every normalized value is 0.2 % larger than the
    formula's); "exact" divides by N.  ``exact`` (float64) always divides by N."""

    if scaler not in SCALERS:
        raise ValueError(f"scaler is one of {SCALERS}, got {scaler!r}")
    t = np.float64 if exact else np.float32
    x, scale = np.asarray(x, t), np.asarray(scale, t)
    if x.shape != scale.shape or x.shape[-1] != HIDDEN:
        raise ValueError(f"a row of shape {x.shape} with a scale of shape {scale.shape}: both [..., {HIDDEN}]")
    total = chip_sums(x, t).sum(dtype=t)
    mean = total / t(x.size) if exact or scaler == "exact" else total * bf16_truncated(1.0 / x.size)
    y = x * (t(1.0) / np.sqrt(mean + t(EPS), dtype=t)) * scale
    return y if exact else bf16(y)


def project(row, matrix, exact: bool = False, cut: bool = True) -> np.ndarray:
    """[..., 2560] rows times the [in, out] matrix, summed in fp32, cut to BF16 (``cut=False``: left in fp32)."""

    t = np.float64 if exact else np.float32
    y = np.asarray(row, t) @ np.asarray(matrix, t)
    return y if exact or not cut else bf16(y)


CUTS = ("eager", "op")


def fuse(embedding, residual, w: dict, exact: bool = False, scaler: str = "chain", cuts: str = "eager") -> np.ndarray:
    """One row: ``embedding`` [2560] (the token's embedding row, BF16 values), ``residual`` [4, 2560] branch-major (the target's layer-47 residual, or
    the previous draft row's) -> the MTP layer's input [4, 2560] (BF16 values; float64 with ``exact``).

    ``cuts``: "eager", the eager mixer's three cuts (each projection to BF16, then their sum); "op", the device op's one cut (``op.Fuse``: the two
    projections accumulate in one fp32 sum a branch, cut to BF16 once)."""

    if cuts not in CUTS:
        raise ValueError(f"cuts is one of {CUTS}, got {cuts!r}")
    e, h = np.asarray(embedding, np.float32).reshape(HIDDEN), np.asarray(residual, np.float32).reshape(BRANCHES, HIDDEN)
    pe = project(normalize(e, w["embedding_norm_scale"], exact, scaler), w["fc_embedding"], exact, cut=cuts == "eager")
    ph = project(normalize(h, w["hidden_norm_scale"], exact, scaler), w["fc_hidden"], exact, cut=cuts == "eager")
    y = ph + pe[None, :]
    return y if exact else bf16(y.astype(np.float32))


def fuse_rows(embeddings, residuals, w: dict, exact: bool = False, scaler: str = "chain") -> np.ndarray:
    """R rows: [R, 2560] and [R, 4, 2560] -> [R, 4, 2560].  A row depends on its own inputs alone (the norms are a row's)."""

    e, h = np.asarray(embeddings, np.float32).reshape(-1, HIDDEN), np.asarray(residuals, np.float32).reshape(-1, BRANCHES, HIDDEN)
    if len(e) != len(h):
        raise ValueError(f"{len(e)} embedding rows for {len(h)} residual rows")
    return np.stack([fuse(a, b, w, exact, scaler) for a, b in zip(e, h)])


def bit_equal(a, b) -> tuple[int, int]:
    """(elements with the same BF16 bits, elements)."""

    a, b = np.ascontiguousarray(a, np.float32).reshape(-1), np.ascontiguousarray(b, np.float32).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"{a.shape} against {b.shape}")
    return int((a.view(np.uint32) == b.view(np.uint32)).sum()), int(a.size)
