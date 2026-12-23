# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Off-chip tests of the PLE's folded gathers (``ttnn/fused/ple`` ``FOLD_STATS``, ``full.py --ple-fold-stats``): no device.

- the folded stats program keeps ``stats``' reader and compute arguments and hands each tile to a transport core's slot;
- the pages the program fills on every chip (a chip's own writer and its peers' transports) are the pages
  ``ttnn.all_gather(dim=3)`` of the stats tensor fills, each once, with the same tile: the gathered tensor is bit-equal;
- the switch: off, the group norms run ``stats`` and ``ttnn.all_gather`` as before; on, ``stats_gather`` and no all-gather;
- the same three for the paired normalize program with its gather inside (``FOLD_NORMS``, ``--ple-fold-norms``), and its
  writer kernel's argument layout."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import ple_row
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold as gf
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_read as gr
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple

RING = ple.TP_SIZE
NOC = {(x, y): (x + 1, y + 2) for x in range(11) for y in range(10)}


def tensor(addr, width, dtype=ple.BF16):
    return SimpleNamespace(shape=(1, 1, ple.BRANCHES, width), dtype=dtype, layout=ple.ttnn.TILE_LAYOUT, device=lambda: None,
                           buffer_address=lambda: addr)


class Capture:
    """The program builders' calls, without a mesh: what each kernel was given and the transport's specification."""

    def __init__(self, monkeypatch, line_links=2):
        fp = ple.fp
        self.readers, self.writers, self.computes, self.cbs, self.programs = [], [], [], [], []
        monkeypatch.setattr(fp, "allocate", lambda shape, *args: tensor(0x100, shape[-1]))
        monkeypatch.setattr(fp, "cb_descriptor", lambda index, dtype, page, pages, cores: self.cbs.append((index, page, pages, cores)))
        for name in ("program_descriptor", "program_meta", "semaphore_descriptor"):
            monkeypatch.setattr(fp, name, lambda *args, **kw: None)
        monkeypatch.setattr(fp, "compute_kernel", lambda source, cores, args, **kw: self.computes.append((source, list(args), kw)))
        monkeypatch.setattr(fp, "run_program", lambda io, *args, **kw: io[-1])
        monkeypatch.setattr(fp, "stamp_topology", lambda t, reference, shard_dim=None: t)
        monkeypatch.setattr(fp, "accessor_args", lambda t: [])
        monkeypatch.setattr(fp, "reader_kernel", lambda source, cores, compile_args, runtime, **kw: self.readers.append((source, list(compile_args), runtime)))
        monkeypatch.setattr(fp, "writer_kernel", lambda source, cores, compile_args, runtime, **kw: self.writers.append((source, list(compile_args), runtime)))
        monkeypatch.setattr(gr, "noc_map", lambda mesh: NOC)
        monkeypatch.setattr(gf, "line", lambda mesh: SimpleNamespace(links=line_links))

        def mesh_program(mesh, transports, *, semaphores, cbs, kernels=lambda rank: [], links=1):
            start = len(self.writers)
            per_rank = []
            for rank in range(RING):
                kernels(rank)
                per_rank.append(self.writers[start:][-1])
                start = len(self.writers)
            self.programs.append(SimpleNamespace(transports=list(transports), links=links, writers=per_rank))

        monkeypatch.setattr(gf, "transport_mesh_program", mesh_program)


def gathered_by_the_program(program, local, tiles, slots_of):
    """Every chip's gathered pages as the folded program fills them. ``local[rank][t]``: chip ``rank``'s tile t (any value);
    ``slots_of(writer runtime of a core)`` -> [(transport NoC (x, y), slot, own page, tile index)] for that producer core.
    -> {chip: {page: [values written]}}."""

    (spec,) = program.transports
    links = program.links
    pages = {chip: {} for chip in range(RING)}
    for rank in range(RING):
        scratch = {}  # (transport core index, slot) -> the tile a producer handed over
        transport_noc = [NOC[(c.x, c.y)] for c in spec.cores[:links]]
        _, _, runtime = program.writers[rank]
        for core_index, (core, args) in enumerate(runtime):
            for where, slot, own_page, t in slots_of(core_index, args):
                assert (transport_noc.index(where), slot) not in scratch, "two producers in one scratch slot"
                scratch[(transport_noc.index(where), slot)] = local[rank][t]
                pages[rank].setdefault(own_page, []).append(local[rank][t])
        for link in range(links):  # transport_phase.h: core `link` carries the tiles link, link + links, ...; scratch slot j
            mine = list(range(link, tiles, links))
            assert sorted(s for (l, s) in scratch if l == link) == list(range(len(mine))), "the transport waits for every one of its tiles"
            for j, t in enumerate(mine):
                page = t * spec.page_strides[0] + rank * spec.page_strides[1]
                for peer in range(RING):
                    if peer != rank:
                        pages[peer].setdefault(page, []).append(scratch[(link, j)])
    return pages


def all_gather(local, tiles):
    """``ttnn.all_gather(dim=3, cluster_axis=1)`` of a tensor ``tiles`` tiles wide: chip r's tiles at columns r * tiles + t."""

    return {rank * tiles + t: local[rank][t] for rank in range(RING) for t in range(tiles)}


def mcast_slots(core_index, args):
    """gr_read's mcast_writer.cpp runtime arguments: 0 slot, 1-4 the NoC rectangle, 5-7 tiles tensor (address, first, stride)."""

    assert args[1:3] == args[3:5] and args[5] == 0x100 and args[7] == 1
    return [((args[1], args[2]), args[0], args[6], core_index)]


@pytest.mark.parametrize("count, links", [(1, None), (2, None), (2, 1), (1, 1)])
def test_folded_stats_fill_the_all_gathers_pages(monkeypatch, count, links):
    c = Capture(monkeypatch)
    k, q = tensor(1, 640), tensor(2, 640) if count == 2 else None
    out = ple.stats_gather(k, query=q, links=links)
    assert out.shape[-1] == count * ple.STATS_TILES * 32
    (program,) = c.programs
    assert program.links == (min(count, 2) if links is None else links)
    (spec,) = program.transports
    assert (spec.source, spec.phase, spec.tiles, spec.scratch_cb) == (gf.SOURCE_PRODUCERS, "stats", count, ple.FOLD_STATS_SCRATCH_CB)
    assert spec.out is out and spec.semaphore_ids == (gf.SEM_GO, gf.SEM_SCRATCH, gf.SEM_DONE)
    # the writer: gr_read's multicast writer from the stats tile's CB into the scratch CB, one tile, the tile to DRAM, the scratch semaphore
    for source, compile_args, _ in program.writers:
        assert source == gr.MCAST_WRITER and compile_args[:6] == [16, ple.FOLD_STATS_SCRATCH_CB, 1, 1, gr.NONE_CB, gf.SEM_SCRATCH]
    rng = np.random.default_rng(5)
    local = rng.integers(1, 1 << 30, size=(RING, count))
    pages = gathered_by_the_program(program, local, count, mcast_slots)
    want = all_gather(local, count)
    for chip in range(RING):
        assert {p: v for p, v in pages[chip].items()} == {p: [v] for p, v in want.items()}, f"chip {chip}"


@pytest.mark.parametrize("count", [1, 2])
def test_folded_stats_keep_todays_reader_and_compute(monkeypatch, count):
    c = Capture(monkeypatch)
    k, q = tensor(1, 640), tensor(2, 640) if count == 2 else None
    ple.stats(k, query=q)
    today_reader, today_compute, today_cbs = c.readers.pop(), c.computes.pop(), list(c.cbs)
    c.writers.clear(), c.cbs.clear()
    ple.stats_gather(k, query=q)
    assert len(c.readers) == 1 and len(c.computes) == 1
    assert (c.readers[0][0], c.readers[0][1]) == today_reader[:2] and c.computes[0] == today_compute
    assert [(core.x, core.y, args) for core, args in c.readers[0][2]] == [(core.x, core.y, args) for core, args in today_reader[2]]
    assert [cb[:3] for cb in c.cbs[:4]] == [cb[:3] for cb in today_cbs] and c.cbs[4][:3] == (ple.FOLD_STATS_SCRATCH_CB, ple.TILE_BF16, count)


def test_a_transport_core_is_not_a_stats_core():
    spare = {(core.x, core.y) for core in gf.TRANSPORT["stats"]}
    assert not spare & {(core.x, core.y) for core in ple._norm_cores(2)[0]}


def fake_module():
    return SimpleNamespace(mesh_contract=SimpleNamespace(validate_tensor=lambda *a, **k: None), _validate_residual=lambda *a, **k: None,
                           weights=SimpleNamespace(norm_key="wk", norm_query="wq"))


class Calls:
    def __init__(self, monkeypatch):
        self.names = []
        topo = SimpleNamespace(tensor_topology=lambda: None, update_tensor_topology=lambda t: None)

        def record(name):
            def call(*args, **kw):
                self.names.append(name)
                return SimpleNamespace(**vars(topo))
            return call

        for name in ("stats", "stats_gather", "normalize", "normalize_gather", "gate"):
            monkeypatch.setattr(ple, name, record(name))
        monkeypatch.setattr(ple.ttnn, "all_gather", record("all_gather"))
        monkeypatch.setattr(ple.ttnn, "deallocate", lambda t: None)
        self.x = SimpleNamespace(**vars(topo))


@pytest.mark.parametrize("fold, want", [(False, ["stats", "all_gather", "normalize"]), (True, ["stats_gather", "normalize"])])
def test_the_switch_in_the_group_norm(monkeypatch, fold, want):
    assert ple.FOLD_STATS is False  # off unless the wiring turns it on
    calls = Calls(monkeypatch)
    monkeypatch.setattr(ple, "FOLD_STATS", fold)
    ple._group_norm(fake_module(), calls.x, "weight")
    assert calls.names == want


@pytest.mark.parametrize("stats, norms, want", [
    (False, False, ["stats", "all_gather", "normalize", "all_gather", "gate"]),
    (True, False, ["stats_gather", "normalize", "all_gather", "gate"]),
    (False, True, ["stats", "all_gather", "normalize_gather", "gate"]),
    (True, True, ["stats_gather", "normalize_gather", "gate"]),
])
def test_the_switches_in_the_paired_norms(monkeypatch, stats, norms, want):
    assert ple.FOLD_NORMS is False
    calls = Calls(monkeypatch)
    monkeypatch.setattr(ple, "FOLD_STATS", stats)
    monkeypatch.setattr(ple, "FOLD_NORMS", norms)
    ple_row._paired_gate(fake_module(), calls.x, calls.x, calls.x)
    assert calls.names == want


# ------------------------------------------------------------------------------------------------ the paired normalize
def norm_operands():
    return (tensor(1, 640), tensor(5, 256), tensor(3, 640, ple.FP32)), {"query": tensor(2, 640), "query_weight": tensor(4, 640, ple.FP32)}


def fold_writer_slots(core_index, args):
    """norm_fold_writer.cpp's runtime arguments: 0 first slot, 1 slot stride, 2-3 NoC x y, 4 address, 5 first page, 6 page stride."""

    slot_first, slot_stride, x, y, address, page_first, page_stride = args
    assert address == 0x100
    return [((x, y), slot_first + t * slot_stride, page_first + t * page_stride, core_index + 2 * t) for t in range(ple.LOCAL_TILES)]


@pytest.mark.parametrize("links", [None, 2, 1])
def test_folded_norms_fill_the_all_gathers_pages(monkeypatch, links):
    c = Capture(monkeypatch)
    args, kw = norm_operands()
    out = ple.normalize_gather(*args, **kw, links=links)
    assert out.shape[-1] == 2 * ple.HIDDEN  # what gate's paired form expects
    (program,) = c.programs
    assert program.links == (links or 2)
    (spec,) = program.transports
    tiles = 2 * ple.LOCAL_TILES
    assert (spec.source, spec.phase, spec.tiles, spec.scratch_cb) == (gf.SOURCE_PRODUCERS, "partials", tiles, ple.FOLD_NORMS_SCRATCH_CB)
    assert spec.out is out and spec.page_strides == (1, tiles)
    for source, compile_args, _ in program.writers:
        assert source == ple.NORM_FOLD_WRITER
        assert compile_args == [16, ple.FOLD_NORMS_SCRATCH_CB, ple.LOCAL_TILES, ple.NORM_BATCH, gf.SEM_SCRATCH]
    scratch = [cb for cb in c.cbs if cb[0] == ple.FOLD_NORMS_SCRATCH_CB]
    assert [cb[1:3] for cb in scratch] == [(ple.TILE_BF16, tiles // program.links)]  # a transport core's share of the tiles
    rng = np.random.default_rng(7)
    local = rng.integers(1, 1 << 30, size=(RING, tiles))
    pages = gathered_by_the_program(program, local, tiles, fold_writer_slots)
    # today: normalize writes input i's tile t to the local page i + 2 t (its writer's first and stride), then all_gather(dim=3)
    want = all_gather(local, tiles)
    for chip in range(RING):
        assert pages[chip] == {p: [v] for p, v in want.items()}, f"chip {chip}"


def test_folded_norms_keep_todays_reader_and_compute(monkeypatch):
    c = Capture(monkeypatch)
    args, kw = norm_operands()
    ple.normalize(*args, **kw)
    today_reader, today_compute, today_cbs, today_writer = c.readers.pop(), c.computes.pop(), list(c.cbs), c.writers.pop()
    c.cbs.clear()
    ple.normalize_gather(*args, **kw)
    assert len(c.readers) == 1 and len(c.computes) == 1
    assert (c.readers[0][0], c.readers[0][1]) == today_reader[:2] and c.computes[0] == today_compute
    assert [(core.x, core.y, a) for core, a in c.readers[0][2]] == [(core.x, core.y, a) for core, a in today_reader[2]]
    assert [cb[:3] for cb in c.cbs[:-1]] == [cb[:3] for cb in today_cbs]
    # today's writer: core i's 20 tiles in batches of four to the local pages i, i + 2, ...: the fold keeps core, count, batch and stride
    for (core, (_, tiles, first, stride, batch)), (fold_core, fold_args) in zip(today_writer[2], c.programs[0].writers[0][2]):
        assert (core.x, core.y) == (fold_core.x, fold_core.y)
        assert (tiles, batch, stride, first) == (ple.LOCAL_TILES, ple.NORM_BATCH, fold_args[6], fold_args[5])  # chip 0: the same pages


def test_the_fold_writer_kernel_reads_the_arguments_python_sends():
    source = (ple.fp.REPO_ROOT / ple.NORM_FOLD_WRITER).read_text()
    for index, name in enumerate(("slot_first", "slot_stride", "x", "y")):
        assert f"const uint32_t {name} = get_arg_val<uint32_t>({index});" in source
    assert "TensorAccessor(out_args, get_arg_val<uint32_t>(4));" in source
    assert "page_first = get_arg_val<uint32_t>(5);" in source and "page_stride = get_arg_val<uint32_t>(6);" in source
    for index, name in enumerate(("SRC_CB", "SCRATCH_CB", "TILES", "BATCH", "SEM_SCRATCH")):
        assert f"constexpr uint32_t {name} = get_compile_time_arg_val({index});" in source
    assert "constexpr uint32_t ACCESSOR_BASE = 5;" in source
    # the handover's order: the tile lands in the scratch slot (write barrier) before the transport's count steps
    body = source[source.index("src.wait_front(BATCH);"):]
    assert body.index("noc.async_write_barrier();") < body.index("scratch_ready.up(noc, x, y, BATCH);") < body.index("src.pop_front(BATCH);")
    assert ".addr = scratch_addr + (slot_first + (done + t) * slot_stride) * tile_bytes" in source
    assert "{.page_id = page_first + (done + t) * page_stride}" in source
    # the transport counts tiles, one step a tile (transport_phase.h)
    assert "scratch_ready.wait_min(MY_TILES);" in (ple.fp.REPO_ROOT / gf.TRANSPORT_KERNEL).with_name("transport_phase.h").read_text()
