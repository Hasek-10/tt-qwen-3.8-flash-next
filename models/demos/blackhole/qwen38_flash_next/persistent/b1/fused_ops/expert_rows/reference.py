# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""What expert_rows computes, in torch: the bank layout read back into one expert's quarter weights, and the chip's share of an
expert's output for a block of rows (layer.expert_banks is the layout's writer)."""

from __future__ import annotations

import torch

STRIPS, PER_BANK, EXPERTS, SHARE, W01_PER = 40, 5, 512, 30, 20
TILE = 32


def strip_tiles(bank_rows: torch.Tensor, j: int, e: int) -> torch.Tensor:
    """``bank_rows``: a chip's banks read back as [32, 40 x 512 x 30 x 32] (the tensor's one tile row).  -> strip j's 30 tiles of
    expert e, [30, 32, 32]."""

    first = (j * EXPERTS + e) * SHARE
    return bank_rows[:, first * TILE:(first + SHARE) * TILE].reshape(TILE, SHARE, TILE).permute(1, 0, 2)


def quarter_weights(bank_rows: torch.Tensor, e: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Expert e's quarter on this chip: W01 [2560, 320] (gate columns 0..159, up 160..319) and W2 [160, 2560], K x N."""

    w01 = torch.empty(80 * TILE, 10 * TILE, dtype=bank_rows.dtype)
    w2 = torch.empty(5 * TILE, 80 * TILE, dtype=bank_rows.dtype)
    for j in range(STRIPS):
        tiles = strip_tiles(bank_rows, j, e)
        n, kc = j // 4, j % 4
        for t in range(W01_PER):
            k = 20 * kc + t
            w01[k * TILE:(k + 1) * TILE, n * TILE:(n + 1) * TILE] = tiles[t]
        for half in range(2):
            ct = 2 * j + half
            for kt in range(5):
                w2[kt * TILE:(kt + 1) * TILE, ct * TILE:(ct + 1) * TILE] = tiles[W01_PER + 5 * half + kt]
    return w01, w2


def share(x: torch.Tensor, w01: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """The chip's share of the expert's output for rows ``x`` [n, 2560], in float64."""

    h = x.double() @ w01.double()
    act = torch.nn.functional.silu(h[:, :160]) * h[:, 160:]
    return act @ w2.double()
