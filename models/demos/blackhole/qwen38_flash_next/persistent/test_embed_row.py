# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Off-chip tests of the one-program device-token embedding (embed_row.py, kernels/embed_row.cpp): no device.

  bin/offchip LANE py -m pytest -q models/demos/blackhole/qwen38_flash_next/persistent/test_embed_row.py -p no:cacheprovider

- the kernel's reading of lane 0 (integer shifts on the fp32's bits) is ``int()`` for every id of the vocabulary and the
  zero row for everything outside it;
- on a table without -0.0, denormals and exponent-255 values, today's chain on the host (localize, clamp, typecast,
  sentinel lookup a chip, BF16 sum of the four partials, partition, repeat) and the one program's copy give the same
  bytes for every token, both sides of every shard boundary included;
- a -0.0 in the table makes them differ, and the scan that guards the install counts it (and denormals, infinities, NaNs);
- the kernel's stage and writes, replayed on bytes, put the row in row 0 of the residual's 80 tiles in today's tile
  layout, touch nothing else, and keep every NoC transfer's two ends at a multiple of 64 bytes inside the stage;
- the kernel source holds the constants this module computes from;
- install replaces the model's embedding by the one program and uninstall restores it; a table that is not admissible is
  refused; the check raises on a differing byte and prints the lines a runner reads;
- with the checkpoint present: its table is admissible (skipped without it)."""

from __future__ import annotations

import json
import os
import re
import struct
import types
from pathlib import Path

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import embed_row as er
from models.demos.blackhole.qwen38_flash_next.ttnn import contracts  # before any test puts a stand-in ttnn in sys.modules

HERE = Path(__file__).resolve().parent
CHECKPOINT = Path(os.environ.get("QWEN38_CHECKPOINT", "/data/Qwen3.8-Flash-Next"))


def table(vocab=64, hidden=128, seed=0, zeros=8):
    """A random admissible BF16 table as bits: normal values of both signs over a wide exponent range, some +0.0."""

    rng = np.random.default_rng(seed)
    sign = rng.integers(0, 2, (vocab, hidden), dtype=np.uint16) << 15
    exponent = rng.integers(1, 255, (vocab, hidden), dtype=np.uint16) << 7
    bits = sign | exponent | rng.integers(0, 128, (vocab, hidden), dtype=np.uint16)
    bits[rng.integers(0, vocab, zeros), rng.integers(0, hidden, zeros)] = 0
    assert not any(er.inadmissible(bits).values())
    return bits


def test_the_kernels_token_id_is_int_for_every_id_and_the_zero_row_outside():
    ids = np.arange(0, er.VOCAB + 4096, dtype=np.int64)
    bits = ids.astype(np.float32).view(np.uint32)
    assert np.array_equal(ids.astype(np.float32).astype(np.int64), ids)  # every id is an exact fp32
    got = np.array([er.token_id_of_bits(int(b)) for b in bits[:: 1]], dtype=np.int64)
    assert np.array_equal(got[: er.VOCAB], ids[: er.VOCAB])
    assert set(got[er.VOCAB :]) == {er.VOCAB}
    for value in (-1.0, -2.0, -248320.0, float(2**24), float(2**31), float("inf"), float("-inf"), float("nan"), -0.5):
        assert er.token_id_of_bits(er.fp32_bits(value)) == er.VOCAB, value
    assert er.token_id_of_bits(er.fp32_bits(0.0)) == 0 and er.token_id_of_bits(er.fp32_bits(-0.0)) == 0
    assert er.token_id_of_bits(0xFFFFFFFF) == er.VOCAB and er.token_id_of_bits(0x7F800000) == er.VOCAB
    # a small vocabulary: the first id outside it is already the zero row
    assert [er.token_id_of_bits(er.fp32_bits(v), 64) for v in (0, 1, 63, 64, 65)] == [0, 1, 63, 64, 64]


def test_the_copy_is_the_chains_sum_for_every_token_of_an_admissible_table():
    bits = table()
    vocab = bits.shape[0]
    for token in [-3, -1, *range(vocab), vocab, vocab + 1, 10 * vocab]:
        chain, fused = er.chain_reference(bits, float(token)), er.fused_reference(bits, float(token))
        assert chain.shape == fused.shape == (er.TP, er.BRANCHES, bits.shape[1] // er.TP) and chain.dtype == fused.dtype == np.uint16
        assert np.array_equal(chain, fused), token
        if 0 <= token < vocab:
            assert np.array_equal(np.concatenate([fused[c, 0] for c in range(er.TP)]), bits[token])
            assert all(np.array_equal(fused[:, b], fused[:, 0]) for b in range(er.BRANCHES))
        else:
            assert not fused.any()


def test_the_real_shard_boundaries_reach_the_owners_row():
    """At the real sizes the chain's localize is exact in fp32 on both sides of every boundary: a sparse table of the real
    height (each row its own id in two columns) through both references."""

    bits = np.zeros((er.VOCAB, 8), np.uint16)
    ids = np.arange(er.VOCAB, dtype=np.uint32)
    bits[:, 0], bits[:, 5] = 0x3F80 | (ids & 0x7F), 0x4000 | ((ids >> 7) & 0x7F) | ((ids >> 14) << 8 & 0x0F00)
    tokens = er.check_tokens(bits)
    for chip in range(er.TP):
        for token in (chip * er.LOCAL_VOCAB, (chip + 1) * er.LOCAL_VOCAB - 1):
            assert token in tokens
    assert -1 in tokens and len(tokens) == len(set(tokens))
    for token in [*tokens, er.VOCAB, er.VOCAB - 1]:
        assert np.array_equal(er.chain_reference(bits, float(token)), er.fused_reference(bits, float(token))), token
    assert len(er.check_tokens(None, extra=100)) >= 100 and max(er.check_tokens(None, extra=100)) == er.VOCAB - 1


@pytest.mark.parametrize("value,name", [(0x8000, "negative_zero"), (0x0001, "denormal"), (0x807F, "denormal"), (0x7F80, "exponent_255"),
                                        (0xFFC1, "exponent_255")])
def test_the_scan_counts_what_a_copy_may_not_reproduce(value, name):
    bits = table()
    assert er.inadmissible(bits) == {"negative_zero": 0, "denormal": 0, "exponent_255": 0}
    bits[5, 7] = value
    counts = er.inadmissible(bits)
    assert counts[name] == 1 and sum(counts.values()) == 1


def test_a_negative_zero_is_why_the_scan_exists():
    bits = table()
    bits[5, 7] = 0x8000
    chain, fused = er.chain_reference(bits, 5.0), er.fused_reference(bits, 5.0)
    differ = np.argwhere(chain != fused)
    assert len(differ) == er.BRANCHES  # the one value, in every branch: +0.0 from the sum, -0.0 from the copy
    assert set(chain[chain != fused]) == {0x0000} and set(fused[chain != fused]) == {0x8000}


def tile_row0(tile: bytes) -> np.ndarray:
    """Row 0 of a BF16 tile from its bytes, by the tile layout (four 16 x 16 faces: rows 0-15 x columns 0-15, rows 0-15 x
    columns 16-31, rows 16-31 x columns 0-15, rows 16-31 x columns 16-31)."""

    faces = np.frombuffer(tile, dtype=np.uint16).reshape(4, 16, 16)
    whole = np.block([[faces[0], faces[1]], [faces[2], faces[3]]])
    return whole[0]


def test_the_kernels_writes_put_the_row_in_row_0_of_the_80_tiles_and_nothing_else():
    rng = np.random.default_rng(3)
    row = rng.integers(0, 1 << 16, er.LOCAL_HIDDEN, dtype=np.uint16)
    stage, writes = er.kernel_writes(row.tobytes())
    assert len(writes) == 2 * er.BRANCHES * er.TILES
    out = bytearray(b"\xaa" * (er.BRANCHES * er.TILES * er.TILE_BYTES))
    written = np.zeros(len(out), bool)
    for source, page, offset, size in writes:
        assert source % 64 == 0 and offset % 64 == 0 and size == er.HALF  # both ends of the transfer on a 64-byte boundary
        assert er.STAGE_ROW <= source and source + size <= er.STAGE_BYTES
        assert 0 <= page < er.BRANCHES * er.TILES and offset in (0, er.FACE1)
        at = page * er.TILE_BYTES + offset
        assert not written[at : at + size].any()
        out[at : at + size] = stage[source : source + size]
        written[at : at + size] = True
    for branch in range(er.BRANCHES):
        tiles = [bytes(out[(branch * er.TILES + t) * er.TILE_BYTES : (branch * er.TILES + t + 1) * er.TILE_BYTES]) for t in range(er.TILES)]
        assert np.array_equal(np.concatenate([tile_row0(tile) for tile in tiles]), row)
    assert int(written.sum()) == er.BRANCHES * er.LOCAL_HIDDEN * 2 and set(bytes(out[i] for i in np.flatnonzero(~written)[:4096])) == {0xAA}
    # the stage: the token grain, the row and the half slots do not overlap and fit the CB
    assert er.STAGE_TOKEN + er.GRAIN <= er.STAGE_ROW and er.STAGE_ROW + er.ROW_BYTES <= er.STAGE_HALF
    assert er.STAGE_HALF + er.TILES * er.GRAIN <= er.STAGE_BYTES
    with pytest.raises(ValueError):
        er.kernel_writes(b"\0" * 100)


def test_the_kernel_source_holds_this_modules_constants():
    source = (HERE / "kernels" / "embed_row.cpp").read_text()
    assert er.KERNEL.endswith("persistent/kernels/embed_row.cpp")
    for text in ("constexpr uint32_t GRAIN = 64;", "constexpr uint32_t HALF = 32;", "constexpr uint32_t FACE1 = 512;",
                 "constexpr uint32_t ROW_BYTES = TILES * GRAIN;", "STAGE_TOKEN = 0, STAGE_ROW = GRAIN, STAGE_HALF = STAGE_ROW + ROW_BYTES;",
                 "{.offset_bytes = STAGE_ROW + GRAIN * t}, {.page_id = page, .offset_bytes = 0}",
                 "{.offset_bytes = STAGE_HALF + GRAIN * t}, {.page_id = page, .offset_bytes = FACE1}",
                 "const uint32_t page = b * TILES + t;", "half[(GRAIN / 4) * t + w] = row[(GRAIN / 4) * t + HALF / 4 + w];"):
        assert text in source, text
    assert set(re.findall(r'get_named_compile_time_arg_val\("(\w+)"\)', source)) == {"cb_stage", "vocab", "branches", "tiles"}
    assert (er.GRAIN, er.HALF, er.FACE1, er.ROW_BYTES, er.TILES, er.BRANCHES) == (64, 32, 512, 1280, 20, 4)
    assert (er.STAGE_TOKEN, er.STAGE_ROW, er.STAGE_HALF) == (0, 64, 1344)
    # no compute kernel, no semaphore, no L1-to-L1 write: one data-movement kernel that reads and writes DRAM tensors
    code = "\n".join(line.split("//", 1)[0] for line in source.splitlines())
    assert "semaphore" not in code and "get_noc_addr(" not in code and "llk" not in code.lower() and "noc_async_write(" not in code


def test_the_modules_sizes_are_the_models():
    from models.demos.blackhole.qwen38_flash_next.ttnn import embedding as em
    from models.demos.blackhole.qwen38_flash_next.ttnn import model as mm

    assert (er.VOCAB, er.HIDDEN, er.LOCAL_HIDDEN, er.LOCAL_VOCAB, er.TP) == (em.VOCAB_SIZE, em.HIDDEN_SIZE, em.LOCAL_HIDDEN_SIZE,
                                                                             em.LOCAL_VOCAB_SIZE, em.TP_SIZE)
    assert er.RESIDUAL_SHAPE == tuple(mm.RESIDUAL_LOCAL_SHAPE) and er.BRANCHES == mm.RESIDUAL_BRANCHES
    assert (1, 1, 1, er.TILE) == tuple(em.TOKEN_ROW_SHAPE)


class World:
    """A model whose embedding chain, table and program are stand-ins that record what they are asked."""

    def __init__(self, monkeypatch, bits, *, fused_bug=False, env=None):
        self.calls, self.said = [], []
        self.bits = bits
        w = self
        embedding = types.SimpleNamespace(mesh_device="mesh", _require_healthy=lambda: w.calls.append("healthy"),
                                          validate_token_row=lambda row: w.calls.append(("validate", row)))
        self.model = types.SimpleNamespace(model_io=types.SimpleNamespace(embedding=embedding),
                                           _validate_residual=lambda residual, label: w.calls.append(("residual", residual, label)))
        self.model._embed_residual_from_device_token = lambda row: ("chain", row)
        self.chain = self.model._embed_residual_from_device_token
        monkeypatch.setattr(er, "host_table", lambda emb: "host")
        monkeypatch.setattr(er, "table_bits_of", lambda host: bits)
        monkeypatch.setattr(er, "upload_table", lambda mesh, host: w.calls.append(("upload", mesh, host)) or "table")
        monkeypatch.setattr(er, "embed_row", lambda row, table_: ("fused", row, table_))
        monkeypatch.setattr(er, "_say", self.said.append)
        monkeypatch.delenv("TT_METAL_MOCK_CLUSTER_DESC_PATH", raising=False)
        monkeypatch.delenv(er.CHECK_ENV, raising=False)
        for name, value in (env or {}).items():
            monkeypatch.setenv(name, value)


def test_install_replaces_the_chain_and_uninstall_restores_it(monkeypatch):
    world = World(monkeypatch, table())
    logs = []
    row = er.EmbedRow(world.model, log=logs.append)
    assert row.check_count == 0
    assert row.install() is row and row.installed and row.table == "table"
    assert ("upload", "mesh", "host") in world.calls and len(logs) == 1
    world.calls.clear()
    assert world.model._embed_residual_from_device_token("token-row") == ("fused", "token-row", "table")
    assert world.calls == ["healthy", ("validate", "token-row"),
                           ("residual", ("fused", "token-row", "table"), "device-token four-branch residual (one program)")]
    with pytest.raises(RuntimeError, match="already installed"):
        row.install()
    monkeypatch.setitem(__import__("sys").modules, "ttnn", types.SimpleNamespace(deallocate=lambda tensor: world.calls.append(("free", tensor))))
    row.uninstall()
    assert world.model._embed_residual_from_device_token is world.chain and ("free", "table") in world.calls and not row.installed
    row.uninstall()  # twice is nothing


def test_install_refuses_a_table_a_copy_may_not_reproduce(monkeypatch):
    bits = table()
    bits[3, 3] = 0x8000
    world = World(monkeypatch, bits)
    with pytest.raises(RuntimeError, match="embed_fused refused.*negative_zero.: 1"):
        er.EmbedRow(world.model).install()
    assert world.model._embed_residual_from_device_token is world.chain and not any(c[0] == "upload" for c in world.calls if isinstance(c, tuple))


def test_the_check_runs_before_the_chain_is_replaced_when_the_environment_asks(monkeypatch):
    world = World(monkeypatch, table(), env={er.CHECK_ENV: "1"})
    seen = []
    row = er.EmbedRow(world.model)
    monkeypatch.setattr(row, "check", lambda chain, fused, mesh, bits, tokens: seen.append((chain, mesh, list(tokens),
                                                                                           world.model._embed_residual_from_device_token)))
    row.install()
    (chain, mesh, tokens, installed_then), = seen
    assert chain is world.chain and installed_then is world.chain and mesh == "mesh" and tokens == er.check_tokens(world.bits)
    world2 = World(monkeypatch, table(), env={er.CHECK_ENV: "50"})
    row2 = er.EmbedRow(world2.model)
    monkeypatch.setattr(row2, "check", lambda chain, fused, mesh, bits, tokens: seen.append(list(tokens)))
    row2.install()
    assert seen[-1] == er.check_tokens(world2.bits, extra=50)
    # the mock cluster reads no table back: no scan, no check
    world3 = World(monkeypatch, np.full((64, 128), 0x8000, np.uint16), env={er.CHECK_ENV: "1", "TT_METAL_MOCK_CLUSTER_DESC_PATH": "x"})
    row3 = er.EmbedRow(world3.model)
    monkeypatch.setattr(row3, "check", lambda *a: seen.append("mock"))
    row3.install()
    assert seen[-1] != "mock" and row3.installed


def fake_devices(monkeypatch, bits, fused_wrong_token=None, chain_spelling=(1, 4)):
    """ttnn and torch stand-ins for ``EmbedRow.check``: a token row is its value, the chain and the one program return
    the host references as device tensors of four chips."""

    import torch

    calls = []

    class Tensor:
        def __init__(self, chips, shape=(1, 4, 1, 32), spelling=(1, 4)):
            self.chips, self.shape, self.padded_shape, self.dtype, self.layout = chips, shape, (1, 4, 32, 32), "bf16", "TILE"
            self.spelling = spelling

        def memory_config(self):
            return "DRAM"

        def tensor_topology(self):
            # the chain's and the one program's may be written differently: reported, not a failure
            return types.SimpleNamespace(distribution_shape=lambda: self.spelling, placements=lambda: [object(), object()])

    def from_torch(host, **kwargs):
        return float(host[0, 0, 0, 0])

    fake = types.SimpleNamespace(
        float32="fp32", TILE_LAYOUT="TILE", DRAM_MEMORY_CONFIG="DRAM", from_torch=from_torch,
        synchronize_device=lambda mesh: calls.append("sync"), deallocate=lambda t: calls.append("free"),
        get_device_tensors=lambda t: t.chips,
        to_torch=lambda chip: torch.from_numpy(chip.astype(np.int16).reshape(1, er.BRANCHES, 1, -1)).view(torch.bfloat16))
    monkeypatch.setitem(__import__("sys").modules, "ttnn", fake)
    monkeypatch.setattr(contracts, "replicate_tensor_2d_mesh_mapper", lambda mesh: "replicate")
    monkeypatch.setattr(er, "LOCAL_HIDDEN", bits.shape[1] // er.TP)

    def chain(value):
        return Tensor(list(er.chain_reference(bits, value)), spelling=chain_spelling)

    def fused(value):
        chips = list(er.fused_reference(bits, value).copy())
        if fused_wrong_token is not None and value == fused_wrong_token:
            chips[2][1, 5] ^= 0x0001
        return Tensor(chips)

    return chain, fused, calls


def test_the_check_prints_eq_yes_for_equal_bytes(monkeypatch):
    bits = table()
    said = []
    monkeypatch.setattr(er, "_say", said.append)
    chain, fused, calls = fake_devices(monkeypatch, bits)
    tokens = er.check_tokens(bits, vocab=bits.shape[0])
    validated = []
    model = types.SimpleNamespace(_validate_residual=lambda tensor, label: validated.append(label))
    er.EmbedRow(model, check=0).check(chain, fused, "mesh", bits, tokens)
    assert len(validated) == len(tokens) and "chain" in validated[0]
    assert said == [f"EMBEDCHECK eq=yes host=yes format=same n={len(tokens)} differing=0 tokens -1..{bits.shape[0] - 1}"]
    assert calls.count("free") == 3 * len(tokens) and calls.count("sync") == len(tokens)


def test_the_check_names_the_first_differing_value_and_raises(monkeypatch):
    bits = table()
    said = []
    monkeypatch.setattr(er, "_say", said.append)
    chain, fused, _ = fake_devices(monkeypatch, bits, fused_wrong_token=17.0)
    tokens = list(dict.fromkeys(er.check_tokens(bits, vocab=bits.shape[0]) + [17]))
    with pytest.raises(RuntimeError, match="not the chain's"):
        er.EmbedRow(types.SimpleNamespace(_validate_residual=lambda tensor, label: None), check=0).check(chain, fused, "mesh", bits, tokens)
    assert said[0].startswith("EMBEDCHECK token 17 eq no: chips [2]; chip 2 branch 1 column 5: chain 0x")
    assert said[1].startswith("EMBEDCHECK token 17 host no")
    assert said[-1].startswith("EMBEDCHECK eq=no host=no format=same n=") and " differing=1 " in said[-1]


def test_the_checkpoints_table_is_admissible():
    index = CHECKPOINT / "model.safetensors.index.json"
    if not index.is_file():
        pytest.skip(f"no checkpoint at {CHECKPOINT}")
    name = "model.language_model.embed_tokens.weight"
    path = CHECKPOINT / json.loads(index.read_text())["weight_map"][name]
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(size))[name]
        assert meta["dtype"] == "BF16" and tuple(meta["shape"]) == (er.VOCAB, er.HIDDEN)
        begin, end = meta["data_offsets"]
        bits = np.memmap(path, dtype=np.uint16, mode="r", offset=8 + size + begin, shape=(er.VOCAB, er.HIDDEN))
        assert er.inadmissible(bits) == {"negative_zero": 0, "denormal": 0, "exponent_255": 0}
        # both forms on the real rows the chip check takes (its zero-holding rows included)
        for token in er.check_tokens(bits):
            assert np.array_equal(er.chain_reference(bits, float(token)), er.fused_reference(bits, float(token))), token


def test_a_topology_written_differently_is_reported_and_does_not_fail(monkeypatch):
    bits = table()
    said = []
    monkeypatch.setattr(er, "_say", said.append)
    chain, fused, _ = fake_devices(monkeypatch, bits, chain_spelling=(4,))
    er.EmbedRow(types.SimpleNamespace(_validate_residual=lambda tensor, label: None), check=0).check(chain, fused, "mesh", bits, [0, 1])
    assert said[0].startswith("EMBEDCHECK topology written differently") and said[1].startswith("EMBEDCHECK eq=yes host=yes format=same n=2 ")
