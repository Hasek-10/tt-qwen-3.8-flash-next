# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The device-token embedding as one program (``serving/install.py`` ``embed_fused``).

Today the generic HEAD turns the persistent token row into layer 0's residual with a chain of ordinary programs
(``ttnn/model.py`` ``_embed_residual_from_device_token``): subtract, clamp, typecast, untilize, embedding, an all-reduce
over the four chips, mesh_partition and repeat_interleave, 9 to 11 programs a token.  The table is sharded by vocabulary
(each chip holds a quarter of the tokens at all 2,560 columns), so the owner's row has to cross the chips.

Here every chip also holds the table sharded by hidden column: for every token its own 640 columns, BF16 ROW_MAJOR
``[248320, 640]``, 318 MB a chip, the same bytes as its vocabulary shard.  The embedding is then a local row copy: one
core a chip reads lane 0 of the token row, reads that row of its table and writes it as row 0 of the residual's 80 tiles
(``kernels/embed_row.cpp``).  One program, no collective.

Bit-equality with the chain.  The chain's result is the owner's row plus three exact zero rows, summed in BF16.  For a
normal BF16 value and for +0.0 that sum is the value itself.  It is not a copy for -0.0 (-0.0 + 0.0 is +0.0), and the
chips' adder is not known here for denormals and exponent-255 values, so ``inadmissible`` counts those and ``install``
refuses a table that holds one.  The checkpoint's table holds none (2026-12-23: 635,699,200 values, 3,865 of them +0.0,
exponents 89 to 124).  An id outside ``[0, VOCAB)`` gives zeros in both (the chain's sentinel rows).  The token row holds
integer-valued ids; ``token_id_of_bits`` is the kernel's reading of one, and a non-integer value is outside both
contracts (the chain would round it in its typecast, the kernel cuts it off).

The rows of the residual's tiles below row 0 are not written (the chain leaves other lanes' rows there; layer 0 reads
row 0: ``b1/unified_kernels/route_hub.hpp`` reads 32 bytes at tile offsets 0 and 512, today's read takes one row).

The table is built from the device's own sentinel-padded vocabulary shards (read back once at install), so it holds the
bytes the chain gathers from, and the sentinel rows are checked to be +0.0.  ``check`` runs both on the chips for a list of tokens and compares the residuals' bytes
(``QWEN38_EMBED_FUSED_CHECK``); a difference stops the start.

Nothing here imports ttnn or torch when the module is imported.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Callable, Sequence

import numpy as np

VOCAB = 248_320
TP = 4
HIDDEN = 2560
LOCAL_HIDDEN = HIDDEN // TP  # 640
LOCAL_VOCAB = VOCAB // TP  # 62,080
BRANCHES = 4
TILE = 32
TILES = LOCAL_HIDDEN // TILE  # 20: the tiles of one branch's row
RESIDUAL_SHAPE = (1, BRANCHES, 1, LOCAL_HIDDEN)
TABLE_SHAPE = (VOCAB, LOCAL_HIDDEN)

KERNEL = "models/demos/blackhole/qwen38_flash_next/persistent/kernels/embed_row.cpp"
CB_STAGE = 0
GRAIN = 64  # the DRAM read grain; also one tile's share of a table row (32 BF16)
HALF = 32  # row 0 of one face of a BF16 tile (16 values)
FACE1 = 512  # the byte offset of face 1 in a BF16 tile
TILE_BYTES = 2048
ROW_BYTES = TILES * GRAIN  # 1,280: one table row, one page
# the kernel's stage (embed_row.cpp STAGE_*): the token row's first grain, the table row, the second halves
STAGE_TOKEN, STAGE_ROW, STAGE_HALF = 0, GRAIN, GRAIN + ROW_BYTES
STAGE_BYTES = 4096

CHECK_ENV = "QWEN38_EMBED_FUSED_CHECK"


# ------------------------------------------------------------------------------------------------ host reference
def token_id_of_bits(bits: int, vocab: int = VOCAB) -> int:
    """The kernel's reading of lane 0 (an fp32's bits): the token id, or ``vocab`` for a value that embeds to zeros.

    +-0.0 is token 0; a negative value, 2^24 or more, an infinity or a NaN is outside the vocabulary; otherwise the
    integer part.  For every integer-valued fp32 in [-2^24, 2^24] this is the chain's localize, clamp and typecast: a
    token in range reaches its owner's row, anything else every chip's zero sentinel row."""

    bits &= 0xFFFFFFFF
    token = vocab
    if (bits << 1) & 0xFFFFFFFF == 0:
        token = 0
    elif bits >> 31 == 0:
        exponent = bits >> 23
        if exponent < 127:
            token = 0
        elif exponent < 127 + 24:
            token = ((bits & 0x7FFFFF) | 0x800000) >> (23 - (exponent - 127))
    return token if token < vocab else vocab


def fp32_bits(value: float) -> int:
    return int(np.float32(value).view(np.uint32))


def inadmissible(table_bits: np.ndarray) -> dict:
    """Counts of the BF16 values (uint16 bits) for which the chain's sum of one row and three zero rows may not be a
    copy: -0.0, denormals (exponent 0, mantissa not 0) and exponent 255 (infinities and NaNs)."""

    bits = np.asarray(table_bits, dtype=np.uint16)
    exponent = (bits >> 7) & 0xFF
    return {
        "negative_zero": int(np.count_nonzero(bits == 0x8000)),
        "denormal": int(np.count_nonzero((exponent == 0) & ((bits & 0x7F) != 0))),
        "exponent_255": int(np.count_nonzero(exponent == 255)),
    }


def _bf16_sum(rows: Sequence[np.ndarray]) -> np.ndarray:
    """IEEE sum of BF16 rows (uint16 bits) in order, each partial sum rounded to BF16 (nearest, ties to even)."""

    def to_float(bits):
        return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)

    def to_bits(values):
        raw = np.asarray(values, dtype=np.float32).view(np.uint32).astype(np.uint64)
        rounded = (raw + 0x7FFF + ((raw >> 16) & 1)) >> 16
        return rounded.astype(np.uint16)

    total = np.asarray(rows[0], dtype=np.uint16)
    for row in rows[1:]:
        total = to_bits(to_float(total) + to_float(row))
    return total


def chain_reference(table_bits: np.ndarray, value: float, *, tp: int = TP, branches: int = BRANCHES) -> np.ndarray:
    """Today's chain on the host, step by step, for the fp32 ``value`` in lane 0: -> uint16 ``[tp, branches, hidden/tp]``.

    ``table_bits``: the whole table as BF16 bits ``[vocab, hidden]``; chip c holds rows ``[c local, (c + 1) local)``
    between two zero sentinel rows.  Per chip: the fp32 subtract of ``c local - 1``, the clamp to ``[0, local + 1]``,
    the typecast to an integer, the row lookup; then the sum of the four partials in the chips' order (IEEE, BF16), the
    partition into the chips' columns and the repeat over the branches."""

    table_bits = np.asarray(table_bits, dtype=np.uint16)
    vocab, hidden = table_bits.shape
    local = vocab // tp
    partials = []
    for chip in range(tp):
        shifted = np.float32(value) - np.float32(chip * local - 1)
        localized = np.float32(min(max(shifted, np.float32(0.0)), np.float32(local + 1)))
        index = int(localized)  # integer-valued for an integer-valued id
        row = np.zeros(hidden, np.uint16) if index in (0, local + 1) else table_bits[chip * local + index - 1]
        partials.append(row)
    reduced = _bf16_sum(partials)
    return np.stack([np.repeat(part[None, :], branches, axis=0) for part in np.split(reduced, tp)])


def fused_reference(table_bits: np.ndarray, value: float, *, tp: int = TP, branches: int = BRANCHES) -> np.ndarray:
    """The one program on the host: the kernel's id, a copy of each chip's columns of that row (zeros for an id outside
    the vocabulary), in every branch.  Same shape as ``chain_reference``."""

    table_bits = np.asarray(table_bits, dtype=np.uint16)
    vocab, hidden = table_bits.shape
    token = token_id_of_bits(fp32_bits(value), vocab)
    row = np.zeros(hidden, np.uint16) if token >= vocab else table_bits[token]
    return np.stack([np.repeat(part[None, :], branches, axis=0) for part in np.split(row, tp)])


def kernel_writes(row: bytes, *, branches: int = BRANCHES, tiles: int = TILES) -> tuple[bytes, list[tuple[int, int, int, int]]]:
    """The kernel's stage and its DRAM writes for one table row (``tiles * 64`` bytes): -> (the stage's bytes after the
    half copy, [(stage offset, page, page offset, bytes)]) as ``embed_row.cpp`` issues them."""

    if len(row) != tiles * GRAIN:
        raise ValueError(f"a table row is {tiles * GRAIN} bytes, got {len(row)}")
    stage = bytearray(STAGE_BYTES)
    stage[STAGE_ROW : STAGE_ROW + len(row)] = row
    for t in range(tiles):
        stage[STAGE_HALF + GRAIN * t : STAGE_HALF + GRAIN * t + HALF] = stage[STAGE_ROW + GRAIN * t + HALF : STAGE_ROW + GRAIN * (t + 1)]
    writes = []
    for b in range(branches):
        for t in range(tiles):
            page = b * tiles + t
            writes.append((STAGE_ROW + GRAIN * t, page, 0, HALF))
            writes.append((STAGE_HALF + GRAIN * t, page, FACE1, HALF))
    return bytes(stage), writes


def check_tokens(table_bits: np.ndarray | None = None, extra: int = 0, vocab: int = VOCAB, tp: int = TP) -> list[int]:
    """The tokens ``check`` compares: the first, second, middle and last id of each chip's vocabulary range (so both
    sides of every shard boundary), -1 (the zero row), up to four tokens whose rows hold a +0.0 (``table_bits``), and
    ``extra`` more spread evenly over the vocabulary."""

    local = vocab // tp
    tokens = [-1]
    for chip in range(tp):
        tokens += [chip * local, chip * local + 1, chip * local + local // 2, (chip + 1) * local - 1]
    if table_bits is not None:
        tokens += [int(t) for t in np.flatnonzero((np.asarray(table_bits) == 0).any(axis=1))[:4]]
    if extra > 0:
        tokens += [int(t) for t in np.linspace(0, vocab - 1, num=extra, dtype=np.int64)]
    return list(dict.fromkeys(tokens))


# ------------------------------------------------------------------------------------------------ the device side
def host_table(embedding) -> Any:
    """The whole table as a host BF16 tensor ``[VOCAB, 2560]``, read back from the tables the chain looks up: each
    chip's vocabulary shard between its two zero sentinel rows (``embedding.sentinel_weight``, ``[62082, 2560]``; chip c
    holds tokens ``[c LOCAL_VOCAB, (c + 1) LOCAL_VOCAB)``: the chain's localize constants)."""

    import torch

    import ttnn

    ranges = tuple(tuple(int(v) for v in pair) for pair in getattr(embedding.weights, "vocab_ranges", ()))
    expected = tuple((chip * LOCAL_VOCAB, (chip + 1) * LOCAL_VOCAB) for chip in range(TP))
    if ranges and ranges != expected:
        raise RuntimeError(f"embed_row: the chips' vocabulary ranges are {ranges}, expected {expected}")
    parts = [ttnn.to_torch(local) for local in ttnn.get_device_tensors(embedding.sentinel_weight)]
    if len(parts) != TP or any(tuple(p.shape) != (LOCAL_VOCAB + 2, HIDDEN) or p.dtype != torch.bfloat16 for p in parts):
        raise RuntimeError(
            f"embed_row: expected {TP} BF16 sentinel-padded vocabulary shards of {(LOCAL_VOCAB + 2, HIDDEN)}, got "
            f"{[(tuple(p.shape), str(p.dtype)) for p in parts]}"
        )
    mock = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))  # the mock cluster's readback is not the table
    for chip, part in enumerate(parts):
        if not mock and (part[0].view(torch.int16).any() or part[-1].view(torch.int16).any()):
            raise RuntimeError(f"embed_row: chip {chip}'s sentinel rows are not +0.0: the chain's zero rows are not zeros")
    return torch.cat([part[1:-1] for part in parts], dim=0).contiguous()


def table_bits_of(host) -> np.ndarray:
    """A host BF16 tensor's bits as uint16 (a view)."""

    import torch

    return host.view(torch.int16).numpy().view(np.uint16)


def upload_table(mesh, host) -> Any:
    """``host`` (BF16 ``[VOCAB, 2560]``) as the hidden-sharded table: BF16 ROW_MAJOR ``[VOCAB, 640]`` a chip in DRAM,
    chip c its columns ``[640 c, 640 c + 640)``; a row is one 1,280-byte page."""

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE

    table = ttnn.from_torch(
        host,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 1)),
    )
    if tuple(table.shape) != TABLE_SHAPE or table.dtype != ttnn.bfloat16 or table.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise RuntimeError(f"embed_row: the hidden-sharded table must be BF16 ROW_MAJOR {TABLE_SHAPE}, got {table}")
    return table


def embed_row(token_row, table, *, vocab: int = VOCAB):
    """The one program: ``token_row`` (fp32 TILE ``[1,1,1,32]``, replicated) and ``table`` (``upload_table``) -> the
    residual, BF16 TILE ``[1,4,1,640]`` in DRAM, hidden-sharded on dim 3, allocated here as the chain's is by its last
    op.  One core a chip, the same program on every chip (each reads its own table)."""

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    if tuple(token_row.shape) != (1, 1, 1, TILE) or token_row.dtype != ttnn.float32 or token_row.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"embed_row takes the fp32 TILE token row [1,1,1,{TILE}], got {token_row}")
    if (
        tuple(table.shape)[1:] != (LOCAL_HIDDEN,)
        or int(table.shape[0]) < vocab
        or table.dtype != ttnn.bfloat16
        or table.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(f"embed_row takes a BF16 ROW_MAJOR table [{vocab}, {LOCAL_HIDDEN}], got {table}")
    mesh = token_row.device()
    out = fp.allocate(RESIDUAL_SHAPE, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    core = ttnn.CoreCoord(0, 0)
    one = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    tensors = [token_row, table, out]
    kernel = fp.reader_kernel(
        KERNEL,
        one,
        [a for t in tensors for a in fp.accessor_args(t)],
        [(core, [t.buffer_address() for t in tensors])],
        named={"cb_stage": CB_STAGE, "vocab": vocab, "branches": BRANCHES, "tiles": TILES},
    )
    fp.run_program(
        tensors, fp.program_descriptor([kernel], cbs=[fp.cb_descriptor(CB_STAGE, ttnn.bfloat16, STAGE_BYTES, 1, one)])
    )
    # generic_op imputes its output's topology from all its inputs; the residual is hidden-sharded on dim 3
    fp.stamp_topology(out, token_row, 3)
    return out


def _say(line: str) -> None:
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


class EmbedRow:
    """``install`` builds the hidden-sharded table and replaces ``model._embed_residual_from_device_token`` by the one
    program; ``uninstall`` restores the chain and frees the table.  ``check``: None reads ``QWEN38_EMBED_FUSED_CHECK``
    (unset or 0: no check; 1: ``check_tokens``; N > 1: N more tokens spread over the vocabulary)."""

    def __init__(self, model, check: int | None = None, log: Callable[[str], None] | None = None):
        self.model = model
        self.check_count = int(os.environ.get(CHECK_ENV, "0") or "0") if check is None else int(check)
        self.log = (lambda message: None) if log is None else log
        self.table = None
        self.chain = None
        self.installed = False

    def install(self):
        if self.installed:
            raise RuntimeError("embed_row is already installed")
        model = self.model
        embedding = model.model_io.embedding
        mesh = embedding.mesh_device
        host = host_table(embedding)
        mock = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))  # the mock cluster's readback is not the table
        bits = table_bits_of(host)
        counts = {} if mock else inadmissible(bits)
        if any(counts.values()):
            raise RuntimeError(
                f"embed_fused refused: the embedding table holds values whose sum with zero rows may not be a copy "
                f"({counts}); the chain stays"
            )
        self.table = upload_table(mesh, host)
        self.chain = model.__dict__.get("_embed_residual_from_device_token")
        chain = model._embed_residual_from_device_token
        table = self.table

        def embed(token_row):
            embedding._require_healthy()
            embedding.validate_token_row(token_row)
            residual = embed_row(token_row, table)
            model._validate_residual(residual, label="device-token four-branch residual (one program)")
            return residual

        if self.check_count and not mock:
            self.check(chain, embed, mesh, bits, check_tokens(bits, extra=self.check_count if self.check_count > 1 else 0))
        model._embed_residual_from_device_token = embed
        self.installed = True
        self.log(f"embed_row: the table hidden-sharded ({VOCAB} rows of {LOCAL_HIDDEN} a chip), admissible {counts or 'not scanned (mock)'}")
        return self

    def uninstall(self):
        import ttnn

        if not self.installed:
            return
        if self.chain is None:
            self.model.__dict__.pop("_embed_residual_from_device_token", None)
        else:
            self.model._embed_residual_from_device_token = self.chain
        if self.table is not None:
            ttnn.deallocate(self.table)
        self.table, self.chain, self.installed = None, None, False

    def check(self, chain, fused, mesh, bits: np.ndarray, tokens: Sequence[int]) -> None:
        """Both forms on the chips for every token of ``tokens``: the residuals read back from every chip and compared
        as bytes, with each other and with the host's copy of the table; their shape, padded shape, type, layout and
        memory compared too (and both through the model's residual check).  One ``EMBEDCHECK token`` line a token that differs, then ``EMBEDCHECK eq=yes|no ...`` to
        stderr.  Raises when anything differs: a start with a different embedding must not serve."""

        import torch

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import replicate_tensor_2d_mesh_mapper

        def describe(tensor):
            return (tuple(tensor.shape), tuple(getattr(tensor, "padded_shape", tensor.shape)), str(tensor.dtype),
                    str(tensor.layout), str(tensor.memory_config()))

        def placed(tensor):
            # how the topology is written down; both residuals have passed the model's own hidden-sharded check, which
            # admits more than one spelling, so a difference here is reported and does not fail the check
            topology = tensor.tensor_topology()
            return (str(topology.distribution_shape()), tuple(type(p).__name__ for p in topology.placements()))

        def read(tensor):
            return [ttnn.to_torch(local).contiguous().view(torch.int16).numpy().view(np.uint16).reshape(BRANCHES, LOCAL_HIDDEN)
                    for local in ttnn.get_device_tensors(tensor)]

        differing, formats, host_differing, topologies = [], set(), [], set()
        for token in tokens:
            host_row = torch.zeros((1, 1, 1, TILE), dtype=torch.float32)
            host_row[..., 0] = float(token)
            row = ttnn.from_torch(host_row, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                                  memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh))
            theirs = chain(row)
            self.model._validate_residual(theirs, label="device-token four-branch residual (chain, embed check)")
            mine = fused(row)
            ttnn.synchronize_device(mesh)
            a, b = read(theirs), read(mine)
            expected = fused_reference(bits, float(token))
            if describe(theirs) != describe(mine):
                formats.add((describe(theirs), describe(mine)))
            if placed(theirs) != placed(mine):
                topologies.add((placed(theirs), placed(mine)))
            bad = [chip for chip in range(TP) if not np.array_equal(a[chip], b[chip])]
            bad_host = [chip for chip in range(TP) if not np.array_equal(b[chip], expected[chip])]
            if bad:
                chip = bad[0]
                where = np.argwhere(a[chip] != b[chip])[0]
                differing.append(token)
                _say(f"EMBEDCHECK token {token} eq no: chips {bad}; chip {chip} branch {int(where[0])} column {int(where[1])}: "
                     f"chain 0x{int(a[chip][tuple(where)]):04x} fused 0x{int(b[chip][tuple(where)]):04x} "
                     f"({int(np.count_nonzero(a[chip] != b[chip]))} values differ on that chip)")
            if bad_host:
                host_differing.append(token)
                _say(f"EMBEDCHECK token {token} host no: the one program's residual differs from the host's table row on chips {bad_host}")
            ttnn.deallocate(theirs)
            ttnn.deallocate(mine)
            ttnn.deallocate(row)
        for theirs, mine in sorted(formats):
            _say(f"EMBEDCHECK format: chain {theirs} fused {mine}")
        for theirs, mine in sorted(topologies):
            _say(f"EMBEDCHECK topology written differently (both pass the hidden-sharded check): chain {theirs} fused {mine}")
        ok = not differing and not formats and not host_differing
        _say(f"EMBEDCHECK eq={'yes' if not differing else 'no'} host={'yes' if not host_differing else 'no'} "
             f"format={'same' if not formats else 'DIFFERENT'} n={len(tokens)} differing={len(differing)} "
             f"tokens {min(tokens)}..{max(tokens)}")
        if not ok:
            raise RuntimeError(
                f"embed_fused: the one program's residual is not the chain's (tokens {differing[:8]}, against the host "
                f"{host_differing[:8]}, formats {len(formats)}); see the EMBEDCHECK lines"
            )


def main(argv=None) -> int:
    """Off-chip compile check: the program built and enqueued on the mock cluster (nothing runs there), with a small
    table.  ``bin/offchip LANE py -m models.demos.blackhole.qwen38_flash_next.persistent.embed_row``."""

    import torch

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.persistent import bench
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, replicate_tensor_2d_mesh_mapper

    if not bench.MOCK:
        print("embed_row: the build check is for the mock cluster (bin/offchip); on the chips use QWEN38_EMBED_FUSED_CHECK")
        return 2
    rows = 64
    mesh = bench.open_mesh()
    try:
        token_row = ttnn.from_torch(torch.zeros((1, 1, 1, TILE), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                    device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh))
        table = ttnn.from_torch(torch.zeros((rows, HIDDEN), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 1)))
        out = embed_row(token_row, table, vocab=rows)
        ttnn.synchronize_device(mesh)
        topology = out.tensor_topology()
        print(f"EMBEDBUILD ok: residual {tuple(out.shape)} padded {tuple(out.padded_shape)} {out.dtype} {out.layout}, table "
              f"{tuple(table.shape)} page {ROW_BYTES} B, placements {[type(p).__name__ for p in topology.placements()]}")
    finally:
        bench.close_mesh(mesh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
