# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""bfp4_b tiles in numpy, independent of ttnn: the decoder the CPU reference uses, and the reader of a tensorbin's
raw tile blob (``ttnn.dump_tensor``), so the bytes that go to the device are checked, not re-derived.

Tile format (tt_metal/impl/data_format/bfloat4.cpp:84-285): 64 exponent bytes, one per face row (face-major: byte
f * 16 + r for face f = (row // 16) * 2 + col // 16), then 512 data bytes, face-major, 8 bytes per face row, column
2q in the low nibble of byte q and 2q + 1 in the high one.  A nibble is sign (bit 3) and magnitude m (bits 0..2);
value = (-1)^sign x m / 4 x 2^(e - 127), flushed to zero when m's normalising shift (0..2) exceeds e."""

from __future__ import annotations

import numpy as np

TILE = 32
BFP4_TILE_BYTES = 576


def decode_bfp4_tiles(raw) -> np.ndarray:
    """raw bfp4_b tiles (576 B each, bytes or uint8 array) -> float32 (n, 32, 32)."""

    b = np.frombuffer(raw, dtype=np.uint8) if not isinstance(raw, np.ndarray) else raw.view(np.uint8).reshape(-1)
    if b.size % BFP4_TILE_BYTES:
        raise ValueError(f"{b.size} bytes is not a whole number of bfp4 tiles")
    b = b.reshape(-1, BFP4_TILE_BYTES)
    n = b.shape[0]
    e = b[:, :64].astype(np.int32).reshape(n, 4, 16, 1)
    data = b[:, 64:].reshape(n, 4, 16, 8)
    nib = np.stack([data & 0x0F, data >> 4], axis=-1).reshape(n, 4, 16, 16)
    sign = (nib >> 3) & 1
    m = (nib & 7).astype(np.int32)
    shift = np.where(m >= 4, 0, np.where(m >= 2, 1, 2))
    val = np.ldexp(m.astype(np.float64), e - 129)
    val = np.where((m != 0) & (shift > e), 0.0, val)
    val = np.where(sign == 1, -val, val).astype(np.float32)
    return val.reshape(n, 2, 2, 16, 16).transpose(0, 1, 3, 2, 4).reshape(n, TILE, TILE)


def untile(tiles: np.ndarray, rows_t: int, cols_t: int) -> np.ndarray:
    """(rows_t * cols_t, 32, 32) row-major tile order -> (rows_t * 32, cols_t * 32)."""

    return tiles.reshape(rows_t, cols_t, TILE, TILE).transpose(0, 2, 1, 3).reshape(rows_t * TILE, cols_t * TILE)


def tensorbin_tile_blob(path: str, n_tiles: int, tile_bytes: int = BFP4_TILE_BYTES) -> bytes:
    """The last n_tiles x tile_bytes bytes of a single-device host tensorbin: its tile blob (the header is first)."""

    with open(path, "rb") as f:
        blob = f.read()
    size = n_tiles * tile_bytes
    if len(blob) < size:
        raise ValueError(f"{path}: {len(blob)} bytes, fewer than {size} for {n_tiles} tiles")
    return blob[len(blob) - size :]
