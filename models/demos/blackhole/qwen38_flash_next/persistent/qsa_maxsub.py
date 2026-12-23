# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The order of operations of the draft layer's attention with the per-head maximum subtracted (PD_QSA_MAXSUB), on the host.

The decode's streamers take ``exp`` of the raw scores with no maximum subtracted, which is exact for the backbone's layers (their scores stay below about 35) and
overflows on the MTP layer (its scores run 160 to 767).  The draft launch's order, which the kernels follow:

  1. each streamer scores its rows (the same matmuls) and packs the raw scores; its writer RISC takes the maximum over its rows a head and sends the six
     values to the hub;
  2. the hub takes the maximum over the streamers a head, M (a chip's heads attend on that chip alone: no cross-chip exchange), and puts -M, M rounded up to
     bfloat16, in six one-row tiles of the streamers' query region, which one GO word releases;
  3. each streamer scores again, adds -M to every score with one more matmul against its ones tile (the mask's own device: a row [-M, 0, ...] times a row of
     ones), takes ``exp`` and goes on as today: ``sum e V`` and ``sum e`` are partials of one common shift, so the hub's sums and its division are unchanged.

``attention`` is that order on the host (float32 as the device's destination registers hold them).  Any shift common to numerator and denominator leaves the
softmax as it is, so the rounding of M up to bfloat16 changes nothing but the exponent's range: scores minus M are at most zero, at least M's distance below.
"""

from __future__ import annotations

import numpy as np


def bf16(x) -> np.ndarray:
    a = np.ascontiguousarray(np.asarray(x, np.float32))
    return (a.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)


def bf16_up(x) -> np.ndarray:
    """The smallest bfloat16 that is at least ``x`` (the hub rounds the shift up, so that no exponent is above zero).  Truncating to bfloat16 moves a negative
    value up already; a positive one that lost bits steps up one unit in the last place."""

    a = np.ascontiguousarray(np.asarray(x, np.float32))
    low = bf16(a)
    step = (low.view(np.uint32) + np.uint32(0x10000)).view(np.float32)
    return np.where(low >= a, low, step).astype(np.float32)


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, streamers: list, maxsub: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """q [heads, 256] (the scaled query, as the device holds it), k and v [rows, 256], ``streamers``: the row indexes each streamer holds.
    -> (the attention output [heads, 256], the exponents the device's ``exp`` takes [heads, rows])."""

    s = (q.astype(np.float32) @ k.astype(np.float32).T).astype(np.float32)
    if maxsub:
        local = [s[:, rows].max(1) for rows in streamers if len(rows)]
        shift = bf16_up(np.max(local, axis=0))[:, None]
    else:
        shift = np.zeros((s.shape[0], 1), np.float32)
    x = (s - shift).astype(np.float32)
    with np.errstate(over="ignore"):
        e = np.exp(x).astype(np.float32)
    num = np.zeros((q.shape[0], v.shape[1]), np.float32)
    den = np.zeros((q.shape[0], 1), np.float32)
    for rows in streamers:
        if len(rows):
            num += e[:, rows] @ v[rows]
            den += e[:, rows].sum(1, keepdims=True)
    return num / den, x
