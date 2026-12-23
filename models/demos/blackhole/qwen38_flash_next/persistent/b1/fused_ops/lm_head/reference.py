# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""What the lm_head op computes, in numpy, and the plan it runs: no ttnn, no device.

The LM head of a TP-4 line: chip ``d`` owns the vocabulary ids ``[d * LOCAL_VOCAB, (d + 1) * LOCAL_VOCAB)`` and holds their weight
columns as today's model does, in chunk tensors (``LM_HEAD_CHUNK_COLUMNS``) that are DRAM width-sharded over the eight banks.  A
bank shard of a chunk is ``K_TILES`` rows of ``bank_tiles`` tiles, row-major, the last bank padded with zero columns.

  * ``plan``: the split of every bank's columns into groups of ``group`` tiles (one NoC read a K row), dealt to the bank's
    ``readers`` streamer cores in contiguous runs, so every core's output pages rise.
  * ``streamer_reads``: the byte offsets a core's reader issues, in order (the kernel's address arithmetic).
  * ``logits_reference``: the chip's logits row, float64.  ``streamer_logits``: the same through the plan (each core's groups,
    fp32 accumulation over K in order), assembled into the row: equal to the full matvec up to fp32 rounding.
  * ``core_topk``: a core's top-k list exactly as its BRISC keeps it (stable insertion, greedy_tail's order: the bf16 value
    descending, -0.0 = +0.0, then the id ascending).  ``merge``: the hub's merge of sorted lists.  ``shard_topk``: the shard's
    list from its cores'.  ``full_topk``: the same order by a sort, the specification the two must meet.
  * ``token_row`` and ``candidate_row``: today's output formats (the TOKEN_ROW and the sampling candidate row).
  * ``decode_bf8_tiles`` and ``read_chunk_tensorbin``: today's cached bf8 chunk weights on the host, for an exact CPU reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TILE = 32
HIDDEN = 2560
K_TILES = HIDDEN // TILE  # 80
RING = 4
VOCAB = 248320
LOCAL_VOCAB = VOCAB // RING  # 62080
PAGES = LOCAL_VOCAB // TILE  # 1940: the logits row's tiles a chip
BANKS = 8
READERS = 5
TOPK = 32  # SAMPLING_CANDIDATES_PER_DEVICE
CHUNK_COLUMNS = (8192,) * 5 + (7040,) * 3  # embedding.LM_HEAD_CHUNK_COLUMNS
BF8_TILE_BYTES = 1088
BF16_TILE_BYTES = 2048
NO_ID = 0xFFFFFFFF


# ------------------------------------------------------------------------------------------------------------------- the plan


def bank_tiles(columns: int, banks: int = BANKS, workers: int = 1) -> int:
    """decode_matmul.bank_tiles: a chunk's tiles a bank, padded to whole tiles a reader."""

    return -(-columns // (TILE * banks * workers)) * workers


@dataclass(frozen=True)
class Chunk:
    tiles: int  # real column tiles
    bank_tiles: int  # the bank shard's width in tiles (padding included)
    first_page: int  # its first tile in the chip's logits row

    def real(self, bank: int) -> int:
        """Real column tiles in ``bank``'s shard."""

        return max(0, min(self.bank_tiles, self.tiles - bank * self.bank_tiles))


@dataclass(frozen=True)
class Group:
    chunk: int
    bank: int
    n0: int  # first column of the group in the bank shard, in tiles
    page: int  # its first output page (a tile of the logits row)
    real: int  # real tiles of the group (the rest is the shard's padding)


@dataclass(frozen=True)
class Plan:
    chunks: tuple
    group: int
    banks: int
    readers: int
    k_tiles: int
    work: tuple  # work[bank][reader] = tuple of Group, rising pages
    pages: int

    def cores(self):
        """(bank, reader, groups) for every streamer core, in the order of ``geometry.cores_by_bank``."""

        for b in range(self.banks):
            for r in range(self.readers):
                yield b, r, self.work[b][r]

    def reads(self, b: int, r: int) -> int:
        return len(self.work[b][r]) * self.k_tiles

    def bank_bytes(self, b: int, tile_bytes: int = BF8_TILE_BYTES) -> int:
        return sum(self.reads(b, r) for r in range(self.readers)) * self.group * tile_bytes


def chunks_of(columns=CHUNK_COLUMNS, shard_tiles=None, banks: int = BANKS, workers: int = 1) -> tuple:
    """The chunks of a chip's vocabulary; ``shard_tiles``: each chunk tensor's bank width in tiles (read from the tensors on
    device; by default today's formula)."""

    out, page = [], 0
    for c, n in enumerate(columns):
        if n % TILE:
            raise ValueError(f"chunk {c}: {n} columns is not whole tiles")
        bt = shard_tiles[c] if shard_tiles is not None else bank_tiles(n, banks, workers)
        if bt * banks * TILE < n:
            raise ValueError(f"chunk {c}: {banks} shards of {bt} tiles do not hold {n} columns")
        out.append(Chunk(n // TILE, bt, page))
        page += n // TILE
    return tuple(out)


def choose_group(chunks, largest: int = 4) -> int:
    """The largest group (<= ``largest``) that divides every chunk's shard width, so no group straddles two chunks."""

    for g in range(largest, 0, -1):
        if all(c.bank_tiles % g == 0 for c in chunks):
            return g
    return 1


def split(n: int, parts: int) -> list[int]:
    """``n`` items over ``parts``, as even as possible, the larger shares first."""

    return [n // parts + (1 if i < n % parts else 0) for i in range(parts)]


def plan(chunks=None, banks: int = BANKS, readers: int = READERS, group: int | None = None, k_tiles: int = K_TILES) -> Plan:
    chunks = tuple(chunks) if chunks is not None else chunks_of(banks=banks)
    g = group or choose_group(chunks)
    if any(c.bank_tiles % g for c in chunks):
        raise ValueError(f"group {g} does not divide every chunk's shard width {[c.bank_tiles for c in chunks]}")
    work = []
    for b in range(banks):
        groups = []
        for ci, c in enumerate(chunks):
            for n0 in range(0, c.real(b), g):  # a group wholly in the padding is never read
                groups.append(Group(ci, b, n0, c.first_page + b * c.bank_tiles + n0, min(g, c.real(b) - n0)))
        runs, at = [], 0
        for n in split(len(groups), readers):
            runs.append(tuple(groups[at : at + n]))
            at += n
        work.append(tuple(runs))
    pages = sum(c.tiles for c in chunks)
    return Plan(chunks, g, banks, readers, k_tiles, tuple(work), pages)


def streamer_reads(p: Plan, b: int, r: int, tile_bytes: int = BF8_TILE_BYTES) -> list[tuple[int, int]]:
    """(chunk, byte offset in the bank shard) of each read core (b, r) issues, in order: K row kt of a group is the
    ``group`` contiguous tiles at ``(kt * bank_tiles + n0) * tile_bytes``."""

    out = []
    for grp in p.work[b][r]:
        nc = p.chunks[grp.chunk].bank_tiles
        for kt in range(p.k_tiles):
            out.append((grp.chunk, (kt * nc + grp.n0) * tile_bytes))
    return out


def bank_shards(weight: np.ndarray, chunk: Chunk, banks: int = BANKS) -> np.ndarray:
    """A chunk's [K, columns] weight as the banks hold it: (banks, K_TILES * bank_tiles, 32, 32), each shard's tiles
    row-major over (K rows, bank columns), the last shard's missing columns zero."""

    k = weight.shape[0]
    padded = np.zeros((k, banks * chunk.bank_tiles * TILE), dtype=weight.dtype)
    padded[:, : weight.shape[1]] = weight
    kt = k // TILE
    tiles = padded.reshape(kt, TILE, banks, chunk.bank_tiles, TILE).transpose(2, 0, 3, 1, 4)
    return tiles.reshape(banks, kt * chunk.bank_tiles, TILE, TILE)


# ------------------------------------------------------------------------------------------------------------------- numbers


def bf16_bits(x) -> np.ndarray:
    """float32 -> bf16 bit patterns (uint16), round to nearest even, as torch does."""

    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    rounded = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    nan = np.isnan(np.asarray(x, dtype=np.float32))
    return np.where(nan, 0x7FC0, rounded).astype(np.uint16)


def bf16_value(bits) -> np.ndarray:
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)


def bf16(x) -> np.ndarray:
    return bf16_value(bf16_bits(x))


def key16(bits) -> np.ndarray:
    """bf16 bits -> unsigned order keys (greedy_tail's canonical and key_of): -0.0 and +0.0 tie."""

    b = np.asarray(bits, dtype=np.uint32)
    b = np.where(b & 0x7FFF, b, 0)
    return np.where(b & 0x8000, (~b) & 0xFFFF, b | 0x8000).astype(np.uint32)


def logits_reference(hidden, weight) -> np.ndarray:
    """A chip's logits row in float64: ``hidden`` [K] (the bf16 activation), ``weight`` [K, local vocab]."""

    return np.asarray(hidden, dtype=np.float64) @ np.asarray(weight, dtype=np.float64)


def streamer_logits(p: Plan, hidden, weights) -> dict:
    """Each core's output tiles through the plan: {(bank, reader): [(page, 32 fp32 values)]}, fp32 accumulation over the K
    rows in order.  ``weights``: the chunks' [K, columns] arrays."""

    h = np.asarray(hidden, dtype=np.float32).reshape(p.k_tiles, TILE)
    shards = [bank_shards(np.asarray(w, dtype=np.float32), c, p.banks) for w, c in zip(weights, p.chunks)]
    out = {}
    for b, r, groups in p.cores():
        rows = []
        for grp in groups:
            nc = p.chunks[grp.chunk].bank_tiles
            acc = np.zeros((p.group, TILE), dtype=np.float32)
            for kt in range(p.k_tiles):
                tiles = shards[grp.chunk][b, kt * nc + grp.n0 : kt * nc + grp.n0 + p.group]
                acc += (h[kt][None, None, :] @ tiles)[:, 0, :].astype(np.float32)
            for o in range(p.group):
                if grp.page + o < p.pages:
                    rows.append((grp.page + o, acc[o]))
        out[(b, r)] = rows
    return out


def assemble(p: Plan, rows: dict) -> np.ndarray:
    """The logits row from the cores' tiles; raises unless every page is written once."""

    out = np.full(p.pages * TILE, np.nan, dtype=np.float32)
    seen = np.zeros(p.pages, dtype=np.int32)
    for core_rows in rows.values():
        for page, values in core_rows:
            out[page * TILE : (page + 1) * TILE] = values
            seen[page] += 1
    if not np.all(seen == 1):
        raise AssertionError(f"pages written {np.unique(seen, return_counts=True)}")
    return out


# ------------------------------------------------------------------------------------------------------------------- top-k


def core_topk(bits, ids, k: int = TOPK) -> tuple[np.ndarray, np.ndarray]:
    """A core's list as its BRISC keeps it: ``bits`` bf16 patterns in the core's order, ``ids`` rising.  -> (values as
    fp32 bit patterns (bits << 16), ids), length k, unfilled entries (0, NO_ID)."""

    bits = np.asarray(bits, dtype=np.uint16).reshape(-1)
    ids = np.asarray(ids, dtype=np.uint64).reshape(-1)
    if np.any(np.diff(ids.astype(np.int64)) <= 0):
        raise ValueError("a core's ids must rise")
    keys = key16(bits)
    ck, cb, ci = [], [], []
    for key, b, i in zip(keys.tolist(), bits.tolist(), ids.tolist()):
        if len(ck) == k and key <= ck[-1]:
            continue
        j = len(ck) if len(ck) < k else k - 1
        if len(ck) < k:
            ck.append(0), cb.append(0), ci.append(0)
        while j > 0 and ck[j - 1] < key:
            ck[j], cb[j], ci[j] = ck[j - 1], cb[j - 1], ci[j - 1]
            j -= 1
        ck[j], cb[j], ci[j] = key, b, i
    vals = np.zeros(k, dtype=np.uint32)
    out_ids = np.full(k, NO_ID, dtype=np.uint64)
    vals[: len(cb)] = np.asarray(cb, dtype=np.uint32) << 16
    out_ids[: len(ci)] = ci
    return vals, out_ids


def key32(bits) -> np.ndarray:
    """fp32 bit patterns -> unsigned order keys (LmHeadHub::key32): -0.0 and +0.0 tie."""

    b = np.asarray(bits, dtype=np.uint64) & np.uint64(0xFFFFFFFF)
    b = np.where(b & np.uint64(0x7FFFFFFF), b, np.uint64(0))
    return np.where(b & np.uint64(0x80000000), (~b) & np.uint64(0xFFFFFFFF), b | np.uint64(0x80000000)).astype(np.uint64)


def merge(lists, k: int = TOPK, id_add: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The hub's merge of sorted lists [(values, ids)]: the best head (largest key, then lowest id) k times."""

    at = [0] * len(lists)
    vals = np.zeros(k, dtype=np.uint32)
    ids = np.full(k, NO_ID, dtype=np.uint64)
    for i in range(k):
        best, bk, bid = None, 0, 0
        for j, (v, d) in enumerate(lists):
            if at[j] >= len(d) or int(d[at[j]]) == NO_ID:
                continue
            key, idj = int(key32(v[at[j]])), int(d[at[j]])
            if best is None or key > bk or (key == bk and idj < bid):
                best, bk, bid = j, key, idj
        if best is None:
            continue
        vals[i] = lists[best][0][at[best]]
        ids[i] = bid + id_add
        at[best] += 1
    return vals, ids


def full_topk(bits, ids, k: int = TOPK) -> tuple[np.ndarray, np.ndarray]:
    """The specification: the k best (bf16 bits, id) pairs by sort, key descending then id ascending."""

    bits = np.asarray(bits, dtype=np.uint16).reshape(-1)
    ids = np.asarray(ids, dtype=np.uint64).reshape(-1)
    order = np.lexsort((ids, -key16(bits).astype(np.int64)))[:k]
    vals = np.zeros(k, dtype=np.uint32)
    out = np.full(k, NO_ID, dtype=np.uint64)
    vals[: len(order)] = bits[order].astype(np.uint32) << 16
    out[: len(order)] = ids[order]
    return vals, out


def shard_topk(p: Plan, logits_bits, rank: int, k: int = TOPK) -> tuple[np.ndarray, np.ndarray]:
    """A chip's list: each core's list over its own pages (in order), merged by the hub, global ids."""

    logits_bits = np.asarray(logits_bits, dtype=np.uint16).reshape(-1)
    lists = []
    for _, _, groups in p.cores():
        pages = [grp.page + o for grp in groups for o in range(p.group) if grp.page + o < p.pages]
        ids = np.concatenate([np.arange(pg * TILE, (pg + 1) * TILE) for pg in pages]) if pages else np.zeros(0, np.int64)
        lists.append(core_topk(logits_bits[ids], ids, k))
    return merge(lists, k, id_add=rank * p.pages * TILE)


def token_of(shards) -> int:
    """The greedy token from the shards' lists (rank order): the best head, lowest id among equal values."""

    best = merge([(v[:1], i[:1]) for v, i in shards], 1)
    return int(best[1][0])


def token_row(token: int) -> np.ndarray:
    """TOKEN_ROW's logical row: fp32 [32], lane 0 the token id."""

    row = np.zeros(TILE, dtype=np.float32)
    row[0] = np.float32(token)
    return row


def candidate_row(shards) -> np.ndarray:
    """The sampling candidate row: fp32 [RING * 2 * k], shard d's values then its ids (as fp32), in rank order."""

    parts = []
    for v, i in shards:
        parts.append(np.asarray(v, dtype=np.uint32).view(np.float32))
        parts.append(np.where(i == NO_ID, 0, i).astype(np.float32))
    return np.concatenate(parts)


def lm_head_reference(p: Plan, logits_by_chip, k: int = TOPK) -> dict:
    """Variant 2's outputs from each chip's bf16 logits row: the shards' lists, the token, the two rows."""

    shards = [shard_topk(p, bf16_bits(np.asarray(l, dtype=np.float32)), d, k) for d, l in enumerate(logits_by_chip)]
    token = token_of(shards)
    return {"shards": shards, "token": token, "token_row": token_row(token), "candidate_row": candidate_row(shards)}


# ------------------------------------------------------------------------------------------------------------------- today's weights


def decode_bf8_tiles(raw) -> np.ndarray:
    """raw bfloat8_b tiles (1088 B each: 64 shared exponents, one a face row of 16, then 1024 sign-magnitude bytes) ->
    float32 (n, 32, 32).  A value is (-1)^s m 2^(e - 133), m the 7-bit magnitude (the leading one explicit)."""

    b = np.frombuffer(raw, dtype=np.uint8) if not isinstance(raw, np.ndarray) else raw.view(np.uint8).reshape(-1)
    if b.size % BF8_TILE_BYTES:
        raise ValueError(f"{b.size} bytes is not a whole number of bf8 tiles")
    b = b.reshape(-1, BF8_TILE_BYTES)
    n = b.shape[0]
    e = b[:, :64].astype(np.int32).reshape(n, 4, 16, 1)
    data = b[:, 64:].reshape(n, 4, 16, 16)
    sign = data >> 7
    m = (data & 0x7F).astype(np.float64)
    val = np.ldexp(m, e - 133)
    val = np.where(sign == 1, -val, val).astype(np.float32)
    return val.reshape(n, 2, 2, 16, 16).transpose(0, 1, 3, 2, 4).reshape(n, TILE, TILE)


def read_chunk_tensorbin(path, columns: int, devices: int = RING, k: int = HIDDEN) -> np.ndarray:
    """A cached chunk tensorbin (``lm-head-chunk-dram-sharded-bf8b-*``: the host tensor, every device's [k, columns] tiles
    after a header) -> float32 (devices, k, columns)."""

    kt, nt = k // TILE, columns // TILE
    size = devices * kt * nt * BF8_TILE_BYTES
    with open(path, "rb") as f:
        f.seek(0, 2)
        total = f.tell()
        if total < size:
            raise ValueError(f"{path}: {total} bytes, fewer than {size}")
        f.seek(total - size)
        blob = f.read(size)
    tiles = decode_bf8_tiles(blob).reshape(devices, kt, nt, TILE, TILE)
    return tiles.transpose(0, 1, 3, 2, 4).reshape(devices, k, columns)


# ------------------------------------------------------------------------------------------------------------------- the rows form
# The op at R rows (op.parts(rows=R), unified_kernels/lm_head_rows.hpp): what the hub's image, the streamers' tiles and the
# writers' bytes are, so the layout the three RISCs agree on is checked off the chips.

ROWS_MAX = 8
BF16_ROW_BYTES = 32  # a face row: 16 bf16 values
BF16_FACE_BYTES = 512  # a 16 x 16 bf16 face: a page's face 1 starts here


def tile_rows(rows: int) -> int:
    """The rows of the activation and output tiles that hold ``rows`` rows: 1 (the one-row op), 2, 4 or 8."""

    if not 1 <= rows <= ROWS_MAX:
        raise ValueError(f"{rows} rows: 1 to {ROWS_MAX}")
    return next(t for t in (1, 2, 4, 8) if rows <= t)


def tf32_iterations(tr: int) -> int:
    """SFPU iterations a face of the TF32 cut between K blocks: one covers two rows; the one-row launch runs two."""

    return 2 if tr <= 4 else tr // 2


def tiny_tile(rows_bits, tr: int) -> bytes:
    """A TR x 32 bf16 tile's bytes from its rows' bit patterns ([rows <= TR, 32] uint16): face 0's TR rows of 16 values, then
    face 1's; the rows past the given ones are zero."""

    rows_bits = np.asarray(rows_bits, dtype=np.uint16)
    tile = np.zeros((2, tr, 16), dtype=np.uint16)
    tile[0, : rows_bits.shape[0]] = rows_bits[:, :16]
    tile[1, : rows_bits.shape[0]] = rows_bits[:, 16:]
    return tile.tobytes()


def tiny_rows(tile: bytes, tr: int) -> np.ndarray:
    """A TR x 32 bf16 tile's rows ([TR, 32] uint16) from its bytes."""

    faces = np.frombuffer(tile, dtype=np.uint16).reshape(2, tr, 16)
    return np.concatenate([faces[0], faces[1]], axis=1)


def page_bytes(rows_bits) -> bytes:
    """A 32 x 32 bf16 tile page (2,048 bytes) whose first rows hold ``rows_bits`` ([rows, 32] uint16), the rest zero: four
    16 x 16 faces, face 0 (rows 0-15, columns 0-15) at 0 and face 1 (columns 16-31) at 512."""

    rows_bits = np.asarray(rows_bits, dtype=np.uint16)
    page = np.zeros((4, 16, 16), dtype=np.uint16)
    page[0, : rows_bits.shape[0]] = rows_bits[:, :16]
    page[1, : rows_bits.shape[0]] = rows_bits[:, 16:]
    return page.tobytes()


def page_rows(page: bytes, rows: int) -> np.ndarray:
    faces = np.frombuffer(page, dtype=np.uint16).reshape(4, 16, 16)
    return np.concatenate([faces[0, :rows], faces[1, :rows]], axis=1)


def rows_image(hidden_pages, rows: int) -> bytes:
    """The rows hub's image from the gathered hidden rows' pages (``hidden_pages``: K_TILES pages of 2,048 bytes): for each
    page, 32 TR bytes from offset 0 and 32 TR from 512 (the page's face-0 and face-1 rows 0 to TR - 1), then the rows from
    ``rows`` on cleared."""

    tr = tile_rows(rows)
    face = BF16_ROW_BYTES * tr
    out = bytearray()
    for page in hidden_pages:
        tile = bytearray(page[:face] + page[BF16_FACE_BYTES : BF16_FACE_BYTES + face])
        for f in range(2):
            tile[f * face + BF16_ROW_BYTES * rows : (f + 1) * face] = bytes(BF16_ROW_BYTES * (tr - rows))
        out += tile
    return bytes(out)


def image_rows(image: bytes, rows: int, k_tiles: int = K_TILES) -> np.ndarray:
    """The activation rows a streamer's unpacker reads from the image: [TR, 32 k_tiles] uint16."""

    tr = tile_rows(rows)
    size = 2 * BF16_ROW_BYTES * tr
    return np.concatenate([tiny_rows(image[p * size : (p + 1) * size], tr) for p in range(k_tiles)], axis=1)


def page_mode_writes(tile: bytes, tr: int, page: int) -> list[tuple[int, int, bytes]]:
    """The rows writer's two NoC writes of one output tile in page mode: (page, offset in the page, bytes)."""

    face = BF16_ROW_BYTES * tr
    return [(page, 0, tile[:face]), (page, BF16_FACE_BYTES, tile[face : 2 * face])]


def lane_mode_writes(tile: bytes, tr: int, rows: int, first: int, o: int, stride: int) -> list[tuple[int, int, bytes]]:
    """The rows writer's NoC writes of one output tile in lane mode: row r to row 0 of page ``first + o + r * stride``, as the
    one-row writer's two 64-byte grains (the row's 16 values of a face, then 32 zero bytes)."""

    face = BF16_ROW_BYTES * tr
    out = []
    for r in range(rows):
        page = first + o + r * stride
        for f in range(2):
            row = tile[f * face + BF16_ROW_BYTES * r : f * face + BF16_ROW_BYTES * (r + 1)]
            out.append((page, f * BF16_FACE_BYTES, row + bytes(BF16_ROW_BYTES)))
    return out


def apply_writes(pages: dict, writes) -> None:
    """NoC writes into ``pages`` ({page: bytearray(2048)}); a write must be whole 64-byte grains at a 64-byte offset."""

    for page, offset, data in writes:
        if offset % 64 or len(data) % 64 or not data:
            raise AssertionError(f"a write of {len(data)} bytes at offset {offset} is not whole 64-byte grains")
        pages.setdefault(page, bytearray(BF16_TILE_BYTES))[offset : offset + len(data)] = data
