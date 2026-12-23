# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Off-chip tests of the outer pieces of a verify pass on P_1's fused programs (``--outer-fused``): the LM head op's rows form,
the fused PLE at R rows (``ple_rows.py``), the fused final mixer at R rows and the hooks (``rows_outer.py``).  No device:

  bin/offchip outer80 py -m pytest -q models/demos/blackhole/qwen38_flash_next/persistent/test_outer_fused.py -p no:cacheprovider

- the LM head at R rows: the hub's image, the streamers' tiles and the writers' bytes agree, every write is whole 64-byte
  grains, and each row's logits are the one-row reference's, bit for bit, in page mode and in lane mode (the PLE's key and value);
- the PLE at R rows: each row's conv reads the rows the one-row step would hold, the commit of any n rows leaves the state of n
  one-row steps (also after partial accepts back to back), the programs' per-core arguments at one row are P_1's own, each
  core reads and writes its own row's pages, the gate's pairs are in P_1's order, and the bookkeeping refuses what is out of
  order;
- the final mixer at R rows: the programs in P_1's order, a fold core a row;
- the switch: off by default, refused without the grouped piece, and the timer's pieces go through the fused forms."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import ple_rows, rows_outer
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import reference as ref

HERE = Path(__file__).resolve().parent
BLOCKS = HERE / "b1" / "unified_kernels"
OP_DIR = HERE / "b1" / "fused_ops" / "lm_head"
FUSED = HERE.parent / "ttnn" / "fused"
ROWS = (2, 3, 4, 5)


# ------------------------------------------------------------------------------------------------------- the LM head at R rows


@pytest.mark.parametrize("rows, tr", [(1, 1), (2, 2), (3, 4), (4, 4), (5, 8), (8, 8)])
def test_tile_rows(rows, tr):
    assert ref.tile_rows(rows) == tr
    assert 2 * ref.tf32_iterations(tr) >= tr  # an SFPU iteration covers two rows: the TF32 cut reaches every row
    if tr <= 4:
        assert ref.tf32_iterations(tr) == 2  # the one-row launch's own count


@pytest.mark.parametrize("rows", [0, 9])
def test_tile_rows_refuses(rows):
    with pytest.raises(ValueError):
        ref.tile_rows(rows)


def bits(rng, shape):
    return ref.bf16_bits(rng.standard_normal(shape).astype(np.float32))


@pytest.mark.parametrize("rows", ROWS)
def test_the_image_holds_each_row_where_the_unpacker_reads_it(rows):
    """The hub copies rows 0 to TR - 1 of every page's two faces; the streamer's TR-row tile kt then holds row r's K values
    32 kt .. 32 kt + 31 in its row r, and the rows past R are zero whatever the pages' padding rows held."""

    rng = np.random.default_rng(rows)
    kt = 6
    hidden = bits(rng, (rows, kt * ref.TILE))
    junk = bits(rng, (16, kt * ref.TILE))  # the tensor's padding rows may hold anything
    junk[:rows] = hidden
    pages = [ref.page_bytes(junk[:, ref.TILE * p : ref.TILE * (p + 1)]) for p in range(kt)]
    image = ref.rows_image(pages, rows)
    tr = ref.tile_rows(rows)
    assert len(image) == 64 * tr * kt
    seen = ref.image_rows(image, rows, kt)
    np.testing.assert_array_equal(seen[:rows], hidden)
    assert not seen[rows:].any()


def streamer_tiles(p, hidden_rows, weights):
    """Each core's output tiles at R rows: ref.streamer_logits a row (the rows share the weight tiles; a row's sum is its own),
    as TR-row tiles of bf16 bits in the core's order.  -> {(bank, reader): [(page, [R, 32] uint16)]}."""

    per_row = [ref.streamer_logits(p, ref.bf16_value(h), weights) for h in hidden_rows]
    out = {}
    for core in per_row[0]:
        tiles = []
        for i, (page, _) in enumerate(per_row[0][core]):
            assert all(rows[core][i][0] == page for rows in per_row)
            tiles.append((page, np.stack([ref.bf16_bits(rows[core][i][1]) for rows in per_row])))
        out[core] = tiles
    return out


@pytest.mark.parametrize("rows", ROWS)
def test_page_mode_writes_each_rows_logits_the_one_row_way(rows):
    rng = np.random.default_rng(10 + rows)
    kt, tr = 4, ref.tile_rows(rows)
    p = ref.plan(ref.chunks_of(), k_tiles=kt)
    weights = [ref.bf16(rng.standard_normal((kt * ref.TILE, n)).astype(np.float32) * 0.05) for n in ref.CHUNK_COLUMNS]
    hidden = bits(rng, (rows, kt * ref.TILE))
    image = ref.rows_image([ref.page_bytes(hidden[:, ref.TILE * t : ref.TILE * (t + 1)]) for t in range(kt)], rows)
    act = ref.image_rows(image, rows, kt)[:rows]  # what the streamers multiply
    pages = {}
    for core, tiles in streamer_tiles(p, act, weights).items():
        for page, tile_rows in tiles:
            ref.apply_writes(pages, ref.page_mode_writes(ref.tiny_tile(tile_rows, tr), tr, page))
    assert sorted(pages) == list(range(p.pages))
    for r in range(rows):
        got = np.concatenate([ref.page_rows(bytes(pages[q]), rows)[r] for q in range(p.pages)])
        want = ref.bf16_bits(ref.assemble(p, ref.streamer_logits(p, ref.bf16_value(hidden[r]), weights)))  # the one-row launch
        np.testing.assert_array_equal(got, want)
    for q in range(p.pages):  # nothing lands outside rows 0 to TR - 1 of the two faces
        faces = np.frombuffer(bytes(pages[q]), dtype=np.uint16).reshape(4, 16, 16)
        assert not faces[:2, tr:].any() and not faces[2:].any()


@pytest.mark.parametrize("rows", ROWS)
def test_lane_mode_writes_each_rows_key_and_value_into_its_lane(rows):
    """The PLE's projections: chunk 0 the key (80 tiles a chip), chunk 1 the value (20); row r's tile t of an output lands in
    row 0 of page r * tiles + t, the one-row writer's bytes, so lane r is the one-row launch's output."""

    rng = np.random.default_rng(20 + rows)
    kt, tr = 4, ref.tile_rows(rows)
    key, value = 2560, 640
    p = ref.plan(ref.chunks_of((key, value), [10, 3]), k_tiles=kt)
    weights = [ref.bf16(rng.standard_normal((kt * ref.TILE, n)).astype(np.float32) * 0.05) for n in (key, value)]
    hidden = bits(rng, (rows, kt * ref.TILE))
    outs = ({}, {})
    for (b, r), tiles in streamer_tiles(p, hidden, weights).items():
        by_page = dict(tiles)
        for g in p.work[b][r]:
            chunk = p.chunks[g.chunk]
            first = g.page - chunk.first_page  # op.parts' word: the group's first page in its output
            for o in range(g.real):
                ref.apply_writes(outs[g.chunk], ref.lane_mode_writes(ref.tiny_tile(by_page[g.page + o], tr), tr, rows, first, o, chunk.tiles))
    for c, n in enumerate((key, value)):
        tiles = n // ref.TILE
        assert sorted(outs[c]) == list(range(rows * tiles))
        one = [ref.streamer_logits(p, ref.bf16_value(h), weights) for h in hidden]
        for r in range(rows):
            got = np.concatenate([ref.page_rows(bytes(outs[c][r * tiles + t]), 2) for t in range(tiles)], axis=1)
            want = ref.bf16_bits(ref.assemble(p, one[r]))[p.chunks[c].first_page * ref.TILE :][:n]
            np.testing.assert_array_equal(got[0], want)
            assert not got[1].any()  # the grain's second row is written as zeros, as the one-row writer writes it


def test_the_rows_kernels_agree_with_the_op():
    block = (BLOCKS / "lm_head_rows.hpp").read_text()
    one = (BLOCKS / "lm_head_streamer.hpp").read_text()
    op_src = (OP_DIR / "op.py").read_text()
    streamer = (OP_DIR / "kernels" / "lm_head_rows_streamer_kernel.cpp").read_text()
    hub = (OP_DIR / "kernels" / "lm_head_rows_hub_kernel.cpp").read_text()
    slots = int(re.search(r"STAGE_SLOTS = (\d+)", block).group(1))
    lane = int(re.search(r"LANE_SLOT_BYTES = (\d+)", block).group(1))
    assert f"ROWS_STAGE_SLOTS, LANE_SLOT_BYTES = {slots}, {lane}" in op_src
    assert "stage_bytes = ROWS_STAGE_SLOTS * (LANE_SLOT_BYTES if multi else 64 * tr)" in op_src
    assert "FACE = 32 * CT::tile_rows, SLOT = 2 * FACE" in block  # a page-mode slot is a whole tile: 64 TR bytes
    # the writer's words: page mode as the one-row writer's, lane mode three words a group
    assert "const uint32_t n_pages = a[5];" in block and "const uint32_t first = a[6 + g];" in block
    assert "a[6 + 3 * g]" in block and "a[7 + 3 * g]" in block and "a[8 + 3 * g]" in block
    assert "first = word & 0xFFFFu, real = word >> 16" in block
    assert "(g.page - plan.chunks[g.chunk].first_page) | g.real << 16,\n" in op_src and "plan.chunks[g.chunk].tiles)]" in op_src
    # the compute is the one-row compute with the TF32 cut over TR rows; the reader is the one-row reader itself
    assert "lm_tf32_iters<CT::tf32_iterations>, o, VectorMode::R" in block
    assert "tile_rows_ <= 4 ? 2 : int(tile_rows_ / 2)" in block
    one_compute = one[one.index("static void impl(const Args& a) {\n            constexpr uint32_t G = CT::group, KT = CT::k_tiles;\n            constexpr uint32_t F_CB") :]
    rows_compute = block[block.index("static void impl(const Args& a) {\n            constexpr uint32_t G = CT::group, KT = CT::k_tiles;\n            constexpr uint32_t F_CB") :]
    strip = lambda s: [l.strip() for l in s[: s.index("UNPACK((get_local_cb_interface(ACT_CB).fifo_rd_ptr = saved));")].splitlines()  # noqa: E731
                       if l.strip() and not l.strip().startswith("//")]
    a, b = strip(one_compute), strip(rows_compute)
    lead = a.index("if constexpr (CT::lead != 0) {")
    a = a[:lead] + a[lead + 4 :]  # the one-row compute's lead pages (a shared ring): not in the rows form
    assert [l.replace("lm_tf32_iters<2>", "lm_tf32_iters<CT::tf32_iterations>") for l in a] == b
    assert "blk::LmHeadStreamer::ReaderCTArgs<" in streamer and "blk::LmHeadStreamer::Op<CT, true> lm_head;" in streamer
    for name in ("lm_tile_rows", "lm_rows", "lm_lanes"):
        assert f'CTA("{name}")' in streamer and f'"{name}"' in op_src
    for name in ("lm_img_cb", "lm_stage_cb", "lm_k_tiles", "lm_go_off", "lm_done_sem", "lm_streamers", "lm_tile_rows", "lm_rows"):
        assert f'CTA("{name}")' in hub and f'"{name}"' in op_src
    # the hub: LmHeadHub's argument places, the image multicast in the one-row hub's size, GO past the image
    assert int(re.search(r"RECT0 = (\d+)", block).group(1)) == 12 and "stamps = a[10]" in block and "a[11]" in block
    assert "PIECE = 64 * KT" in block and "mc(a, img + off, act + off, PIECE);" in block
    assert "go_off >= 64 * tile_rows * k_tiles" in block
    # the one-row kernels are not touched
    assert "lm_tile_rows" not in one and "tile_rows" not in (OP_DIR / "kernels" / "lm_head_streamer_kernel.cpp").read_text()


def test_the_rows_activation_region(monkeypatch):
    pytest.importorskip("ttnn")
    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import lm_head
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import op

    made = []

    def sharded_l1(mesh, cores, n_bytes):
        made.append((cores, n_bytes))
        return NS(buffer_address=lambda: 500_000)

    monkeypatch.setattr(fl, "sharded_l1", sharded_l1)
    act = lm_head.RowsAct("mesh", NS(streamers=["s0", "s1"]), NS(buffer_address=lambda: 900_000))
    assert [op.image_bytes(r) for r in (2, 3, 4, 5)] == [10_240, 20_480, 20_480, 40_960]
    for rows in (2, 3, 4):  # below OneShot's ids slot and GO word: its region, nothing allocated
        act.reserve(rows)
        assert act.fits(rows) and act.region(rows) == (act.act_t, 900_000, fl.ACT["ACT_GO"])
        assert op.image_bytes(rows) <= fl.ACT["ACT_IDS"] < fl.ACT["ACT_GO"]
    assert not made and not act.fits(5)
    with pytest.raises(RuntimeError, match="reserve"):
        act.region(5)
    assert act.allocate() is None  # nothing asked for
    act.reserve(5)
    act.reserve(5)
    assert not made  # reserve asks; the switch to P_R allocates
    with pytest.raises(RuntimeError, match="not allocated"):
        act.region(5)
    own = act.allocate()
    assert made == [(["s0", "s1"], 40_960 + 64)]  # the image and a GO word after it, on the streamers
    assert act.region(5) == (own, 500_000, 40_960)
    assert act.region(3)[0] is act.act_t
    # the switch to P_1 frees it (P_1's one-row launches need its 41,024 bytes of L1), the next switch to P_R brings it back
    freed = []
    monkeypatch.setattr(lm_head.ttnn, "deallocate", lambda t: freed.append(t))
    act.release(deallocate=False)  # the rig freed it
    assert not freed and act.own is None
    with pytest.raises(RuntimeError, match="not allocated"):
        act.region(5)
    again = act.allocate()
    assert len(made) == 2 and act.region(5) == (again, 500_000, 40_960)
    act.release()
    assert freed == [again] and act.own is None
    monkeypatch.setattr(fl, "sharded_l1", lambda mesh, cores, n_bytes: NS(buffer_address=lambda: 400_000))
    with pytest.raises(RuntimeError, match="came back at 400000, not 500000"):  # the traces of a pass hold the address
        act.allocate()
    with pytest.raises(RuntimeError, match="after it was allocated"):
        lm = lm_head.RowsAct("mesh", NS(streamers=["s0"]), None)
        lm.own_rows, lm.address = 2, 1
        lm.reserve(5)


def test_the_rows_program_frees_the_region_at_the_switch_to_p1():
    """The R = 5 failure on the chips: with the region live, a one-row GDN route launch in the tail had its buffers end 320 bytes
    above the lowest L1 tensor.  ServedRows.enter hands the region to the rig as one of its L1 tensors; leave drops it."""

    import inspect

    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served

    enter, leave = inspect.getsource(rows_served.ServedRows.enter), inspect.getsource(rows_served.ServedRows.leave)
    assert 'extra.append(("rows_act", self.rows_act.allocate))' in enter and enter.index('"rows_act"') < enter.index("self.rig.enter(extra)")
    assert leave.index("self.rig.leave()") < leave.index("self.rows_act.release(deallocate=False)")
    assert "*rig.extra.values()" in inspect.getsource(rows_served._release_group)  # the rig frees what enter allocated
    calls = []
    act = NS(own_rows=5, allocate=lambda: calls.append("allocate") or "region", release=lambda deallocate=True: calls.append(("release", deallocate)))
    rig = NS(enter=lambda extra: calls.append(("rig.enter", [(n, a()) for n, a in extra])), leave=lambda: calls.append("rig.leave"), extra={})
    rows = NS(rows_act=act, ple_rows=None, rig=rig, pending=None, moving=None, a=NS(proj_copy=False), ttnn=None, osh=None, src=NS(mesh=None, position=3),
              _torch=lambda: None, gdn_layers=[], qsa_layers=[], held=lambda: {}, proj_in=None)
    rows_served.ServedRows.enter(rows)
    rows_served.ServedRows.leave(rows)
    assert calls == ["allocate", ("rig.enter", [("rows_act", "region")]), "rig.leave", ("release", False)]
    calls.clear()
    act.own_rows = 0  # up to four rows: OneShot's region, nothing of its own
    rows_served.ServedRows.enter(rows)
    assert calls == [("rig.enter", [])]


def test_the_fused_head_takes_rows_only_when_enabled(monkeypatch):
    pytest.importorskip("ttnn")
    from models.demos.blackhole.qwen38_flash_next.persistent import lm_head

    calls = []
    today = lambda hidden: calls.append(("today", hidden.shape[2])) or "today's"  # noqa: E731
    today.mesh_device = None
    head = lm_head.FusedLmHead(today, "logits", NS(streamers=[]), NS(act_t=NS(buffer_address=lambda: 1)))
    monkeypatch.setattr(lm_head.FusedLmHead, "_call_rows", lambda self, hidden, rows: calls.append(("rows", rows)) or "rows'")
    assert head(NS(shape=(1, 1, 3, 640))) == "today's"  # off by default: more than one row is today's head, as before
    with pytest.raises(ValueError):
        head.enable_rows(9)
    with pytest.raises(ValueError):
        head.enable_rows(1)
    head.enable_rows(3)
    assert head(NS(shape=(1, 1, 3, 640))) == "rows'" and head(NS(shape=(1, 1, 2, 640))) == "rows'"
    assert head(NS(shape=(1, 1, 4, 640))) == "today's"  # more rows than were enabled
    head.disable_rows()
    assert head(NS(shape=(1, 1, 3, 640))) == "today's"
    assert calls == [("today", 3), ("rows", 3), ("rows", 2), ("today", 4), ("today", 3)]
    both = lm_head.FusedLmHead.__new__(lm_head.FusedLmHead)
    both._mode, both._rows_act, both._rows_max = "both", None, 0
    with pytest.raises(ValueError, match="logits"):
        both.enable_rows(3)


# ----------------------------------------------------------------------------------------------------------- the PLE at R rows


class OneRowPle:
    """The one-row PLE in floats: a row's normalized row depends on the row alone; its conv reads state rows 0, 3 and 6 and
    the normalized row; then the nine rows move one place and the normalized row enters (fused/ple.conv, shift)."""

    def __init__(self, rng):
        self.conv = [rng.standard_normal(8).astype(np.float32) for _ in range(ple_rows.CONV_ROWS)]
        self.context = (7, 8)

    @staticmethod
    def normalized(residual, token):
        return np.tanh(residual * np.float32(1.25) + np.float32(token)).astype(np.float32)

    @staticmethod
    def out(c0, c3, c6, n, residual):
        return (residual + np.sin(((c0 * np.float32(0.5) + c3) * np.float32(0.25) + c6) * np.float32(2.0) + n)).astype(np.float32)

    def step(self, residual, token):
        n = self.normalized(residual, token)
        y = self.out(self.conv[0], self.conv[3], self.conv[6], n, residual)
        self.conv = self.conv[1:] + [n]
        self.context = (self.context[1], token)
        return y


def rows_pass(state: OneRowPle, residuals, tokens):
    """The rows form on the same floats: every row's normalized row first, then each conv from the window."""

    new = [OneRowPle.normalized(x, t) for x, t in zip(residuals, tokens)]
    outs = [OneRowPle.out(*[ple_rows.window(state.conv, new, i) for i in ple_rows.conv_taps(r)], residuals[r]) for r in range(len(residuals))]
    contexts, c = [state.context], state.context
    for t in tokens:
        c = (c[1], t)
        contexts.append(c)
    return outs, new, contexts


def rows_commit(state: OneRowPle, new, contexts, n):
    state.conv = [ple_rows.window(state.conv, new, i) for i in ple_rows.commit_sources(n)]
    state.context = contexts[n]


@pytest.mark.parametrize("rows", ROWS)
def test_each_row_reads_the_one_row_history_and_any_commit_is_n_one_row_steps(rows):
    for n in range(1, rows + 1):
        rng = np.random.default_rng(100 * rows + n)
        one, grouped = OneRowPle(rng), OneRowPle(np.random.default_rng(100 * rows + n))
        residuals = [rng.standard_normal(8).astype(np.float32) for _ in range(rows)]
        tokens = [int(v) for v in rng.integers(0, 1000, rows)]
        outs, new, contexts = rows_pass(grouped, residuals, tokens)
        before = [c.copy() for c in grouped.conv]
        assert all(np.array_equal(a, b) for a, b in zip(grouped.conv, before))  # the pass wrote no state
        want = [one.step(x, t) for x, t in zip(residuals[:n], tokens[:n])]
        for r in range(n):
            assert outs[r].tobytes() == want[r].tobytes()
        rows_commit(grouped, new, contexts, n)
        assert [c.tobytes() for c in grouped.conv] == [c.tobytes() for c in one.conv] and grouped.context == one.context


def test_back_to_back_passes_with_partial_accepts_follow_the_one_row_run():
    rng = np.random.default_rng(3)
    one, grouped = OneRowPle(np.random.default_rng(4)), OneRowPle(np.random.default_rng(4))
    for rows, n in ((5, 2), (3, 3), (5, 1), (2, 1), (4, 4), (5, 5), (3, 1)):
        residuals = [rng.standard_normal(8).astype(np.float32) for _ in range(rows)]
        tokens = [int(v) for v in rng.integers(0, 1000, rows)]
        outs, new, contexts = rows_pass(grouped, residuals, tokens)
        want = [one.step(x, t) for x, t in zip(residuals[:n], tokens[:n])]
        assert [o.tobytes() for o in outs[:n]] == [w.tobytes() for w in want]
        rows_commit(grouped, new, contexts, n)
        assert [c.tobytes() for c in grouped.conv] == [c.tobytes() for c in one.conv] and grouped.context == one.context


def test_the_window():
    old, new = list("abcdefghi"), list("VWXYZ")
    assert [ple_rows.window(old, new, i) for i in ple_rows.conv_taps(0)] == ["a", "d", "g", "V"]  # P_1's conv[0], conv[3], conv[6], normalized
    assert [ple_rows.window(old, new, i) for i in ple_rows.conv_taps(4)] == ["e", "h", "W", "Z"]
    assert [ple_rows.window(old, new, i) for i in ple_rows.commit_sources(5)] == list("fghiVWXYZ")
    assert [ple_rows.window(old, new, i) for i in ple_rows.commit_sources(1)] == list("bcdefghiV")
    with pytest.raises(ValueError):
        ple_rows.window(old[:8], new, 0)


@pytest.mark.parametrize("rows", ROWS)
def test_the_gate_reads_each_rows_pairs_in_p1s_order(rows):
    """Row u's gate core reads key tile g at first + 2 g and query tile g at first + 1 + 2 g; those are the pages the gather of
    the local pairs puts row u's rank-major key and query tiles at, and for row 0 they are P_1's own pages (0, 2, .. and 1, 3, ..)."""

    seen = set()
    for u in range(rows):
        keys, queries = ple_rows.gate_pages(u)
        want_k = [ple_rows.gathered_pair_page(u, d, t, 0) for d in range(ple_rows.RANKS) for t in range(ple_rows.LOCAL_TILES)]
        want_q = [ple_rows.gathered_pair_page(u, d, t, 1) for d in range(ple_rows.RANKS) for t in range(ple_rows.LOCAL_TILES)]
        assert keys == want_k and queries == want_q
        assert not seen & set(keys + queries)
        seen |= set(keys + queries)
        assert ple_rows.gate_first(u)[1] == ple_rows.LOCAL_TILES * u
    assert seen == set(range(2 * ple_rows.GLOBAL_TILES * rows))
    assert ple_rows.gate_pages(0) == (list(range(0, 160, 2)), list(range(1, 160, 2)))
    # the rows reader is P_1's reader but for where the pairs start: the same text once P_1's paired reads are put back
    kernels = FUSED / "ple" / "kernels"
    body = lambda text: text[text.index("// Compile-time args:") :]  # noqa: E731
    mine, theirs = body((kernels / "gate_rows_reader.cpp").read_text()), body((kernels / "gate_reader.cpp").read_text())
    rows_reads = ("        read_tiles(noc, key, key_dfb, Wt, BF16_TILE, first_kq, 2);  // the row's K/Q pairs: key tile g at first + 2 g\n"
                  "        read_tiles(noc, query, query_dfb, Wt, BF16_TILE, first_kq + 1, 2);  // query tile g at first + 1 + 2 g\n")
    p1_reads = ("#ifdef PLE_PAIRED\n        read_tiles(noc, key, key_dfb, Wt, BF16_TILE, 0, 2);\n        read_tiles(noc, query, query_dfb, Wt, BF16_TILE, 1, 2);\n"
                "#else\n        read_tiles(noc, key, key_dfb, Wt, BF16_TILE, first_kq);\n        read_tiles(noc, query, query_dfb, Wt, BF16_TILE, first_kq);\n#endif\n")
    assert rows_reads in mine and p1_reads in theirs and mine.replace(rows_reads, p1_reads) == theirs


class Fake:
    """A tensor for the program builders: an address, a shape and the layout the accessor reads."""

    count = 0

    def __init__(self, shape, kind="bf16"):
        Fake.count += 1
        self.addr, self.shape, self.kind, self.live = 1000 * Fake.count, tuple(shape), kind, True

    def buffer_address(self):
        return self.addr

    def device(self):
        return "mesh"


@pytest.fixture
def builders(monkeypatch):
    """ple_rows' program builders (and fused/ple's one-row ones) without a mesh: every kernel's per-core runtime arguments."""

    pytest.importorskip("ttnn")
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple as fple

    fp = fple.fp
    seen = NS(readers=[], writers=[], computes=[], programs=[])
    monkeypatch.setattr(fp, "allocate", lambda shape, *args: Fake(shape))
    for name in ("cb_descriptor", "program_descriptor", "program_meta"):
        monkeypatch.setattr(fp, name, lambda *args, **kw: None)
    monkeypatch.setattr(fp, "compute_kernel", lambda source, cores, args, *a, **kw: seen.computes.append((Path(str(source)).name, list(args), kw.get("defines", ()))))
    monkeypatch.setattr(fp, "run_program", lambda io, *args, **kw: seen.programs.append(list(io)) or io[-1])
    monkeypatch.setattr(fp, "accessor_args", lambda t: [t.kind, len(t.shape)])
    monkeypatch.setattr(fp, "kernel_source", lambda name, file: f"{name}/{file}")
    monkeypatch.setattr(fp, "tensor_bytes", lambda t: 0)
    monkeypatch.setattr(fple.ttnn, "deallocate", lambda t: None)

    def kernel(store):
        def make(source, cores, compile_args, runtime, defines=(), named=()):
            store.append(NS(source=Path(str(source)).name, compile=list(compile_args), runtime=[(c, list(a)) for c, a in runtime], defines=list(defines)))

        return make

    monkeypatch.setattr(fp, "reader_kernel", kernel(seen.readers))
    monkeypatch.setattr(fp, "writer_kernel", kernel(seen.writers))
    grid = NS(x=11, y=10)

    def split_work(units, mesh, cores=None):
        assert units <= grid.x * grid.y
        return [fp.CoreWork(NS(x=i // grid.y, y=i % grid.y), i, 1) for i in range(units)]

    monkeypatch.setattr(fp, "split_work", split_work)
    monkeypatch.setattr(fp, "core_rectangle", lambda work, mesh=None: "cores")
    monkeypatch.setattr(fple, "_norm_cores", lambda count: ([f"core{i}" for i in range(count)], "cores"))
    monkeypatch.setattr(fple, "constants", lambda mesh: (Fake((1, 1, 32, 32), "fp32"), Fake((1, 1, 32, 32))))
    monkeypatch.setattr(fple, "_expect", lambda *a, **kw: None)
    monkeypatch.setattr(ple_rows, "STATE_SHIFT", None)
    seen.fple, seen.fp = fple, fp
    return seen


def test_at_one_row_the_norm_programs_are_p1s_paired_programs(builders):
    """R = 1 through the rows builders gives the per-core arguments fused/ple's paired stats and normalize give P_1."""

    fple = builders.fple
    key, query = Fake((1, 1, 4, 640)), Fake((1, 1, 4, 640))
    wk, wq = Fake((1, 1, 4, 640), "fp32"), Fake((1, 1, 4, 640), "fp32")
    fple.stats(key, query=query)
    stats = Fake((1, 1, 4, 256))
    out = fple.normalize(key, stats, wk, query=query, query_weight=wq)
    p1_readers, p1_writers = builders.readers[:], builders.writers[:]
    del builders.readers[:], builders.writers[:]
    ple_rows.stats_program([(key, 0), (query, 0)])
    mine = Fake((1, 1, 4, 1280))
    mine.addr = out.addr
    ple_rows.normalize_program([(key, 0, wk), (query, 0, wq)], stats, [(mine, *ple_rows.pair_out_stream(0, kq)) for kq in (0, 1)])
    for theirs, ours in zip(p1_readers, builders.readers, strict=True):
        assert (theirs.source, theirs.compile, theirs.runtime) == (ours.source, ours.compile, ours.runtime)
    assert [(w.source, w.runtime[0][1][1:]) for w in p1_writers] == [(w.source, w.runtime[0][1][1:]) for w in builders.writers]
    assert p1_writers[1].runtime == builders.writers[1].runtime and p1_writers[1].compile == builders.writers[1].compile
    assert [c[:2] for c in builders.computes[:2]] == [c[:2] for c in builders.computes[2:]]  # the same compute kernels and arguments


@pytest.mark.parametrize("rows", ROWS)
def test_the_norm_programs_give_each_core_its_rows_pages(builders, rows):
    key, query = Fake((1, rows, 4, 640)), Fake((1, rows, 4, 640))
    wk, wq = Fake((1, 1, 4, 640), "fp32"), Fake((1, 1, 4, 640), "fp32")
    pairs = [(t, ple_rows.LOCAL_TILES * u, w) for u in range(rows) for t, w in ((key, wk), (query, wq))]
    ple_rows.stats_program([(t, first) for t, first, _ in pairs])
    stats, both = Fake((1, 1, 4, 2 * rows * 128)), Fake((1, rows, 4, 1280))
    ple_rows.normalize_program(pairs, stats, [(both, *ple_rows.pair_out_stream(u, kq)) for u in range(rows) for kq in (0, 1)])
    count = 2 * rows
    reader, writer = builders.readers[0], builders.writers[0]
    assert len(reader.runtime) == count
    for i, ((_, args), (_, wargs)) in enumerate(zip(reader.runtime, writer.runtime)):
        u, kq = divmod(i, 2)
        assert args[:7] == [(key, query)[kq].addr, 1, 20, 20 * u, 1, 0, 4]  # the row's twenty tiles of the key or the query
        assert wargs[1:] == [1, i, 1, 1]  # its stats tile
    reader, writer = builders.readers[1], builders.writers[1]
    pages = []
    for i, ((_, args), (_, wargs)) in enumerate(zip(reader.runtime, writer.runtime)):
        u, kq = divmod(i, 2)
        assert args[:7] == [stats.addr, 1, 4, i, count, 0, 4]  # the four ranks' stats tiles of this input: rank d's at d * count + i
        assert args[7:14] == [(key, query)[kq].addr, 1, 20, 20 * u, 1, 0, 4] and args[14] == (wk, wq)[kq].addr
        assert wargs == [both.addr, 20, 40 * u + kq, 2, 4]
        pages += [wargs[2] + wargs[3] * t for t in range(20)]
    assert sorted(pages) == list(range(40 * rows))  # every tile of the local pairs written once


@pytest.mark.parametrize("rows", ROWS)
def test_the_gate_program_is_p1s_kernel_a_row(builders, rows):
    fple = builders.fple
    fple.GATE_ROW_SFPU, fple.HOIST_GATE = 2, True
    try:
        pairs, value = Fake((1, rows, 4, 5120)), Fake((1, rows, 1, 640))
        outs = [Fake((1, 1, 4, 640)) for _ in range(rows)]
        ple_rows.gate_program(pairs, value, outs)
        mine_r, mine_w, mine_c = builders.readers[-1], builders.writers[-1], builders.computes[-1]
        fple.gate(Fake((1, 1, 4, 5120)), None, Fake((1, 1, 1, 640)))  # P_1's paired gate
        p1_r, p1_w, p1_c = builders.readers[-1], builders.writers[-1], builders.computes[-1]
    finally:
        fple.GATE_ROW_SFPU, fple.HOIST_GATE = 0, False
    assert mine_c == p1_c and mine_c[1][3] == 2 and ("PLE_HOIST", "1") in mine_c[2]  # the compute kernel, its row SFPU and hoist switches
    assert (mine_r.source, p1_r.source) == ("gate_rows_reader.cpp", "gate_reader.cpp") and mine_r.compile == p1_r.compile and mine_r.compile[:2] == [80, 20]
    assert mine_r.defines == [] and p1_r.defines == [("PLE_PAIRED", "1")]
    assert mine_w.source == p1_w.source and mine_w.compile[:2] == p1_w.compile[:2] == [20, 0]
    for u, ((_, args), (_, wargs)) in enumerate(zip(mine_r.runtime, mine_w.runtime, strict=True)):
        assert args[:3] == [pairs.addr, pairs.addr, value.addr] and args[5:] == [160 * u, 20 * u]
        assert wargs == [outs[u].addr] * 3 + [0]  # the row's own gated tensor, from its first tile, as P_1's
    assert p1_r.runtime[0][1][5:] == [0, 0] and p1_w.runtime[0][1][3] == 0


@pytest.mark.parametrize("rows", ROWS)
def test_the_conv_program_is_p1s_kernels_on_the_window(builders, rows):
    fple = builders.fple
    state = [Fake((1, 1, 4, 640)) for _ in range(9)]
    normalized = [Fake((1, 1, 4, 640)) for _ in range(rows)]
    gated = [Fake((1, 1, 4, 640)) for _ in range(rows)]
    taps = [Fake((1, 1, 4, 640)) for _ in range(4)]
    residuals = [Fake((1, 4, 1, 640)) for _ in range(rows)]
    injected = [Fake((1, 4, 1, 640)) for _ in range(rows)]
    ple_rows.conv_program(state, normalized, taps, gated, residuals, injected)
    reader, writer, compute = builders.readers[-1], builders.writers[-1], builders.computes[-1]
    assert len(reader.runtime) == 20 * rows and reader.compile[:3] == [1, 0, 1]  # a tile a core, no shift, the layer's add
    w = state + normalized
    for i, ((_, args), (_, wargs)) in enumerate(zip(reader.runtime, writer.runtime, strict=True)):
        r, t = divmod(i, 20)
        assert args[:4] == [w[r].addr, w[r + 3].addr, w[r + 6].addr, normalized[r].addr]
        assert args[4:8] == [x.addr for x in taps] and args[8] == gated[r].addr and args[15] == residuals[r].addr
        assert args[16:] == [t, t]
        assert wargs[1:] == [t, injected[r].addr]
    assert builders.programs[-1][-1] is injected[-1]  # the launch's last tensor is one of its own outputs, not a state row
    # P_1's conv with the layer's add: the same kernels and compile-time arguments but the shift, and row 0's addresses
    fple.conv(state, normalized[0], taps, gated[0], shift=True, inject_residual=residuals[0])
    p1_r, p1_w, p1_c = builders.readers[-1], builders.writers[-1], builders.computes[-1]
    assert (p1_r.source, p1_w.source, p1_c[0]) == (reader.source, writer.source, compute[0])
    assert p1_r.compile[:3] == [1, 1, 1] and p1_r.compile[3:] == reader.compile[3:] and p1_w.compile == writer.compile and p1_c[1] == compute[1]
    for t in range(20):
        assert p1_r.runtime[t][1][:9] == reader.runtime[t][1][:9] and p1_r.runtime[t][1][15:] == reader.runtime[t][1][15:]
        assert p1_w.runtime[t][1][1] == writer.runtime[t][1][1]


def test_the_conv_program_refuses_what_it_cannot_place(builders):
    state = [Fake((1, 1, 4, 640)) for _ in range(9)]
    make = lambda n, shape=(1, 1, 4, 640): [Fake(shape) for _ in range(n)]  # noqa: E731
    with pytest.raises(ValueError, match="nine state rows"):
        ple_rows.conv_program(state[:8], make(2), make(4), make(2), make(2), make(2))
    odd = make(2)
    odd[1].kind = "other layout"
    with pytest.raises(RuntimeError, match="one accessor"):
        ple_rows.conv_program(state, odd, make(4), make(2), make(2), make(2))
    with pytest.raises(AssertionError):  # six rows: 120 cores, more than the grid
        ple_rows.conv_program(state, make(6), make(4), make(6), make(6), make(6))


@pytest.mark.parametrize("rows", ROWS)
def test_the_shift_program_reads_the_window_from_n(builders, rows):
    state = [Fake((1, 1, 4, 640)) for _ in range(9)]
    normalized = [Fake((1, 1, 4, 640)) for _ in range(rows)]
    for n in range(1, rows + 1):
        ple_rows.shift_program(state, [ple_rows.window(state, normalized, i) for i in ple_rows.commit_sources(n)])
        reader = builders.readers[-1]
        assert reader.source == "state_shift.cpp" and reader.compile[0] == 1 and len(reader.runtime) == 20
        w = state + normalized
        for t, (_, args) in enumerate(reader.runtime):
            assert args == [x.addr for x in w[n : n + 9]] + [x.addr for x in state] + [t]
    kernel = (FUSED / "ple" / "kernels" / "state_shift.cpp").read_text()
    assert kernel.index("noc.async_read_barrier();") < kernel.index("noc.async_write(")  # every source read before any state row is written
    assert "get_arg_val<uint32_t>(ROWS + j)" in kernel and "get_arg_val<uint32_t>(2 * ROWS)" in kernel


class ListState:
    """The served PLE state for the bookkeeping tests: nine "tensors" (lists of one value) and the host context."""

    def __init__(self):
        self.conv = tuple([v] for v in range(9))
        self.token_context = None
        self.validated = 0

    def validate(self):
        self.validated += 1


class Cell(list):
    def tensor_topology(self):
        return "topology"

    def update_tensor_topology(self, topology):
        assert topology == "topology"


@pytest.fixture
def fused_ple(monkeypatch):
    """FusedPleRows on lists: the device pass gives row r the value 100 + its token, the state shift copies as the kernel does
    (every source read, then every row written)."""

    pytest.importorskip("ttnn")
    import torch

    import ttnn

    freed = []
    monkeypatch.setattr(ttnn, "deallocate", lambda t: freed.append(t))
    state = ListState()
    state.conv = tuple(Cell([v]) for v in range(9))

    def shift(state_rows, sources):
        values = [s[0] for s in sources]
        for row, v in zip(state_rows, values):
            row[0] = v

    monkeypatch.setattr(ple_rows, "shift_program", shift)

    def lookup(host, context):
        return torch.zeros(1, 1, 2560, dtype=torch.bfloat16), torch.tensor([[0 if context is None else int(context[0, 1]), int(host[0, 0])]])

    def make(rows):
        ple = ple_rows.FusedPleRows(NS(mesh_device="mesh", host_embedding=NS(lookup=lookup)), lambda: state, rows, project=None,
                                    host_token=lambda token: torch.tensor([[int(token)]]))

        def prepare(tokens):
            contexts, c = [state.token_context], state.token_context
            for t in tokens:
                _, c = lookup(torch.tensor([[int(t)]]), c)
                contexts.append(c)
            return NS(embedding=Cell(["embedding"]), contexts=contexts, tokens=tuple(tokens))

        def body(residuals, prepared):
            ple.passes += 1
            return [Cell([("injected", t)]) for t in prepared.tokens], [Cell([100 + t]) for t in prepared.tokens]

        ple.prepare, ple.body = prepare, body
        return ple

    return NS(make=make, state=state, freed=freed)


def one_row_run(tokens):
    conv, context = list(range(9)), None
    for t in tokens:
        conv = conv[1:] + [100 + t]
        context = (0 if context is None else context[1], t)
    return conv, context


def test_the_bookkeeping_commits_any_n_and_keeps_the_state_until_then(fused_ple):
    accepted = []
    for rows, n, tokens in ((5, 2, [1, 2, 3, 4, 5]), (3, 3, [6, 7, 8]), (5, 1, [9, 10, 11, 12, 13]), (2, 2, [14, 15])):
        ple = fused_ple.make(rows)
        before = [c[0] for c in fused_ple.state.conv]
        residuals = [Cell([r]) for r in range(rows)]
        out = ple.inject(residuals, tokens)
        assert [o[0] for o in out] == [("injected", t) for t in tokens]
        assert [c[0] for c in fused_ple.state.conv] == before, "the pass moved the state"
        assert all(any(f is x for f in fused_ple.freed) for x in residuals)  # consumed, as rows_outer.PleRows consumes them
        again = ple.replay([Cell([0])] * rows)  # the timer's replay: the same rows, the pending group as it was
        assert [o[0] for o in again] == [o[0] for o in out] and ple.pending is not None and ple.prepared.tokens == tuple(tokens)
        ple.commit(n)
        accepted += tokens[:n]
        conv, context = one_row_run(accepted)
        assert [c[0] for c in fused_ple.state.conv] == conv
        assert tuple(int(v) for v in fused_ple.state.token_context[0]) == context
        assert ple.pending is None and (ple.passes, ple.commits) == (2, 1)
        assert any(f == ["embedding"] for f in fused_ple.freed)


def test_the_bookkeeping_refuses_what_is_out_of_order(fused_ple):
    with pytest.raises(ValueError, match="2 to 5"):
        fused_ple.make(6)
    with pytest.raises(ValueError, match="2 to 5"):
        fused_ple.make(1)
    ple = fused_ple.make(3)
    with pytest.raises(RuntimeError, match="no pending"):
        ple.commit(1)
    with pytest.raises(RuntimeError, match="no pending"):
        ple.replay([Cell([0])] * 3)
    ple.leave()  # nothing pending: a switch to P_1 is free
    kept = [Cell([r]) for r in range(3)]
    ple.inject(kept, [1, 2, 3], keep=True)
    assert not any(any(f is x for f in fused_ple.freed) for x in kept)  # keep: the moving verify's rows stay
    with pytest.raises(RuntimeError, match="not committed"):
        ple.inject([Cell([0])] * 3, [4, 5, 6])
    with pytest.raises(RuntimeError, match="pending"):
        ple.leave()
    for n in (0, 4):
        with pytest.raises(ValueError, match="1 to 3"):
            ple.commit(n)
    ple.commit(3)
    ple.enter()


def test_prepare_chains_the_contexts_as_the_one_row_lookups_do(monkeypatch):
    pytest.importorskip("ttnn")
    import torch

    import ttnn

    uploads = []
    monkeypatch.setattr(ttnn, "from_torch", lambda host, **kw: uploads.append((host, kw)) or "tensor")
    monkeypatch.setattr(ttnn, "ShardTensor2dMesh", lambda mesh, mesh_shape, dims: ("mapper", dims))
    seen = []

    def lookup(host, context):
        seen.append((int(host[0, 0]), None if context is None else tuple(int(v) for v in context[0])))
        row = torch.full((1, 1, 2560), float(int(host[0, 0])), dtype=torch.bfloat16)
        return row, torch.tensor([[0 if context is None else int(context[0, 1]), int(host[0, 0])]])

    state = NS(token_context=torch.tensor([[40, 41]]), validate=lambda: None)
    module = NS(mesh_device="mesh", host_embedding=NS(lookup=lookup), mesh_contract=NS(validate_tensor=lambda t, placement: None))
    ple = ple_rows.FusedPleRows(module, lambda: state, 3, project=None, host_token=lambda token: torch.tensor([[int(token) + 16]]))
    prepared = ple.prepare([5, 6, 7])
    assert seen == [(21, (40, 41)), (22, (41, 21)), (23, (21, 22))]  # each row's lookup from the context after the rows before
    assert [tuple(int(v) for v in c[0]) for c in prepared.contexts] == [(40, 41), (41, 21), (21, 22), (22, 23)]
    host, kw = uploads[0]
    assert tuple(host.shape) == (1, 1, 3, 2560) and [float(host[0, 0, r, 0]) for r in range(3)] == [21.0, 22.0, 23.0]
    assert kw["layout"] == ttnn.TILE_LAYOUT and kw["dtype"] == ttnn.bfloat16 and kw["mesh_mapper"] == ("mapper", (None, None))  # replicated
    assert tuple(int(v) for v in state.token_context[0]) == (40, 41)  # the state's context moves at the commit
    with pytest.raises(ValueError, match="not 3"):
        ple.prepare([5, 6])


# ---------------------------------------------------------------------------------------------------- the final mixer at R rows


@pytest.mark.parametrize("rows", ROWS)
def test_the_low_rank_fold_is_one_core_a_row(builders, monkeypatch, rows):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import final_mixer as fm

    monkeypatch.setattr(fm, "zero_tile", lambda mesh: Fake((1, 1, 32, 32), "fp32"))
    partials = Fake((4, 1, rows, 320), "fp32")
    partials.dtype, partials.layout = fm.FP32, __import__("ttnn").TILE_LAYOUT
    outs = rows_outer.low_rank_rows(partials, rows)
    reader, writer, compute = builders.readers[-1], builders.writers[-1], builders.computes[-1]
    assert reader.source == "lowrank_rows_reader.cpp" and reader.compile[:3] == [10, 4, 10] and compute[1] == [10]
    assert [args[0] for _, args in reader.runtime] == [partials.addr] * rows
    assert [args[2:] for _, args in reader.runtime] == [[0, r] for r in range(rows)]  # all ten column tiles, the core's own row
    assert [args for _, args in writer.runtime] == [[o.addr] for o in outs] and len({o.addr for o in outs}) == rows
    one = Fake((4, 1, 1, 320), "fp32")
    one.dtype, one.layout = fm.FP32, partials.layout
    fm.low_rank(one)  # P_1's split fold
    p1_r, p1_w, p1_c = builders.readers[-1], builders.writers[-1], builders.computes[-1]
    assert (p1_w.source, p1_c[:2]) == (writer.source, compute[:2]) and p1_r.compile[:3] == reader.compile[:3]
    assert p1_r.source == "lowrank_reduce_reader.cpp" and p1_r.runtime[0][1][2:] == [0]
    # the rows reader is P_1's reader but for the row it reads: the same text once the row's lines are put back
    kernels = FUSED / "final_mixer" / "kernels"
    body = lambda text: text[text.index("#include <cstdint>") :]  # noqa: E731
    mine, theirs = body((kernels / "lowrank_rows_reader.cpp").read_text()), body((kernels / "lowrank_reduce_reader.cpp").read_text())
    row_line = "    const uint32_t src_row = get_arg_val<uint32_t>(3) * ROW_BYTES;  // the row's 16 fp32 values in a face of the partials' page\n"
    assert row_line in mine and mine.count("src_row}") == 2
    assert mine.replace(row_line, "").replace(".offset_bytes = src_row}", ".offset_bytes = 0}").replace("FACE_BYTES + src_row}", "FACE_BYTES}") == theirs
    assert "src_row" not in theirs and "get_arg_val<uint32_t>(3)" not in theirs  # P_1's kernel is as it was


def test_the_low_rank_fold_refuses_other_shapes(builders):
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import final_mixer as fm

    bad = Fake((4, 1, 3, 320), "fp32")
    bad.dtype, bad.layout = fm.FP32, ttnn.TILE_LAYOUT
    with pytest.raises(ValueError, match="gathered partials"):
        rows_outer.low_rank_rows(bad, 2)


def test_the_mixer_at_r_rows_runs_p1s_programs_in_order(monkeypatch):
    pytest.importorskip("ttnn")
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import final_mixer as fm
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_read as gr

    events, freed = [], []

    class Tn:
        def __init__(self, name, shape):
            self.name, self.shape, self.dtype = name, shape, fm.BF16

        def device(self):
            return "mesh"

        def tensor_topology(self):
            return "topology"

        def update_tensor_topology(self, topology):
            pass

    def op(name, shape):
        def call(*args, **kw):
            events.append((name, tuple(getattr(a, "name", None) for a in args if isinstance(a, Tn)), kw.get("dim")))
            return Tn(name, shape)

        return call

    R = 3
    monkeypatch.setattr(gr, "stats", op("stats", (1, 4, R, 32)))
    monkeypatch.setattr(gr, "_topology", lambda module, tensor, dim: None)
    monkeypatch.setattr(gr, "noc_map", lambda mesh: {})
    monkeypatch.setattr(ttnn, "all_gather", lambda t, dim, **kw: events.append(("gather", (t.name,), dim)) or Tn(f"gathered {t.name}", None))
    monkeypatch.setattr(fm, "module_norm_scale_rows", lambda module: Tn("scale", None))
    monkeypatch.setattr(fm, "normalize_down", lambda *a: events.append(("normalize_down", tuple(x.name for x in a), None)) or (Tn("normalized", None), Tn("partial", None)))
    monkeypatch.setattr(rows_outer, "low_rank_rows", lambda partials, rows: events.append(("fold", (partials.name,), rows)) or [Tn(f"low{r}", None) for r in range(rows)])
    monkeypatch.setattr(ttnn, "concat", lambda ts, dim, **kw: events.append(("concat", tuple(t.name for t in ts), dim)) or Tn("low", None))
    monkeypatch.setattr(fm, "gate", op("gate", (1, 1, R, 640)))
    monkeypatch.setattr(ttnn, "deallocate", lambda t: freed.append(t.name))
    module = NS(mesh_contract=NS(validate_tensor=lambda *a, **kw: None, mark_local_partial=lambda *a, **kw: events.append(("partial marked", kw["expected_shape"], None))),
                weights=NS(down=Tn("down", None), up=Tn("up", None), replicated_anchor=Tn("anchor", None)))
    block = rows_outer.mixer_rows_fused(module, Tn("rows", (1, 4, R, 640)))
    assert block.name == "gate"
    assert events == [("stats", ("rows",), None), ("gather", ("stats",), 3),
                      ("normalize_down", ("rows", "gathered stats", "scale", "down"), None), ("partial marked", (1, 1, R, 320), None),
                      ("gather", ("partial",), 0), ("fold", ("gathered partial",), R), ("concat", ("low0", "low1", "low2"), 2),
                      ("gate", ("low", "normalized", "up"), None)]  # final_mixer_fused's order, the fold a row and the split gate
    assert sorted(freed) == sorted(["stats", "gathered stats", "partial", "low0", "low1", "low2", "low", "gathered partial", "normalized"])
    with pytest.raises(ValueError, match="final mixer rows"):
        rows_outer.mixer_rows_fused(module, Tn("rows", (1, 4, R, 320)))


# ------------------------------------------------------------------------------------------------------------------- the switch


def test_the_switch_needs_the_grouped_piece():
    for outer in ("none", "ple", "final", "both"):
        rows_outer.check_fused(outer, "none")
    rows_outer.check_fused("ple", "ple", 3)
    rows_outer.check_fused("both", "ple", 3)
    rows_outer.check_fused("final", "final", 5)
    rows_outer.check_fused("both", "both", 2)
    for outer, fused in (("none", "ple"), ("final", "ple"), ("none", "final"), ("ple", "final"), ("ple", "both"), ("final", "both"), ("none", "both")):
        with pytest.raises(ValueError, match="needs --outer"):
            rows_outer.check_fused(outer, fused, 3)
    with pytest.raises(ValueError, match="one of"):
        rows_outer.check_fused("both", "all", 3)
    for rows in (1, 6):
        with pytest.raises(ValueError, match="2 to 5 rows"):
            rows_outer.check_fused("both", "both", rows)


def test_the_clis_take_the_switch_and_refuse_it_without_the_grouped_piece(tmp_path, capsys):
    from models.demos.blackhole.qwen38_flash_next.persistent import rounds
    from models.demos.blackhole.qwen38_flash_next.persistent import rows_full as rf

    ref_npz = tmp_path / "ref.npz"
    np.savez(ref_npz, ids=np.arange(12))
    base = ["--rows", "3", "--tokens", "12", "--out", str(tmp_path), "--reference", str(ref_npz)]
    for argv in (["--outer-fused", "both"], ["--outer", "final", "--outer-fused", "ple"], ["--outer", "ple", "--outer-fused", "both"]):
        with pytest.raises(SystemExit):
            rf.main([*base, *argv])
        assert "needs --outer" in capsys.readouterr().err
    src = (HERE / "rows_full.py").read_text()
    assert 'ap.add_argument("--outer-fused", choices=("none", "ple", "final", "both"), default="none"' in src
    assert 'src.outer_fused = getattr(self, "outer_fused", "none")' in src and "backend.outer_fused = a.outer_fused" in src
    rounds_src = (HERE / "rounds.py").read_text()
    assert 'p.add_argument("--outer-fused", choices=("none", "ple", "final", "both"), default="none"' in rounds_src
    assert "backend.outer_fused = a.outer_fused" in rounds_src and "rows_outer.check_fused(a.outer, a.outer_fused, a.rows)" in rounds_src
    assert rounds is not None


def test_the_backend_hands_the_switch_to_the_rows_program(monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.persistent import rows_full as rf
    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served

    seen = []

    class Rows:
        def __init__(self, src, a, layers):
            seen.append((src.outer, src.outer_fused))

        def group(self, tokens, position, observe):
            return []

    monkeypatch.setattr(rows_served, "ServedSource", lambda backend: NS())
    monkeypatch.setattr(rows_served, "ServedRows", Rows)
    backend = rf.ChipBackend(model=object(), state=NS(position=5))
    backend.group([1, 2], 5, True)
    backend = rf.ChipBackend(model=object(), state=NS(position=5))
    backend.outer, backend.outer_fused = "both", "final"
    backend.group([1, 2], 5, True)
    assert seen == [("none", "none"), ("both", "final")]  # off by default


def test_the_rows_program_fuses_only_on_the_switch(monkeypatch):
    import inspect

    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served

    init = inspect.getsource(rows_served.ServedRows.__init__)
    assert 'fused = getattr(src, "outer_fused", "none")' in init
    assert 'rows_outer.PleRows(src, self.R) if outer in ("ple", "both") and fused not in ("ple", "both") else None' in init
    assert 'if fused != "none":\n            rows_outer.fuse(self, src, outer, fused)' in init and "self.mixer_rows = None" in init
    made = []
    monkeypatch.setattr(rows_outer, "FinalRowsFused", lambda src, R: made.append(("final", R)) or NS(mixer="mixer", rows_act="act"))
    monkeypatch.setattr(ple_rows, "served", lambda src, R, rows_act: made.append(("ple", R, rows_act)) or "fused ple")
    rows = NS(R=3, ple_rows=None, final_rows=rows_outer.final_rows, mixer_rows=None)
    rows_outer.fuse(rows, "src", "both", "both")
    assert made == [("final", 3), ("ple", 3, "act")]  # one activation region for the head's and the PLE's rows launches
    assert rows.ple_rows == "fused ple" and rows.mixer_rows == "mixer" and rows.outer_fused == "both" and rows.rows_act == "act"
    rows = NS(R=3, ple_rows="production's", final_rows=rows_outer.final_rows, mixer_rows=None)
    rows_outer.fuse(rows, "src", "both", "final")
    assert rows.ple_rows == "production's" and rows.mixer_rows == "mixer"
    rows = NS(R=3, ple_rows=None, final_rows=rows_outer.final_rows, mixer_rows=None)
    rows_outer.fuse(rows, "src", "ple", "ple")
    assert rows.final_rows is rows_outer.final_rows and rows.mixer_rows is None and made[-1] == ("ple", 3, None)
    with pytest.raises(ValueError):
        rows_outer.fuse(rows, "src", "final", "ple")


def test_the_fused_final_needs_p1s_fused_head_and_mixer():
    head = NS(enable_rows=lambda rows, rows_act: "act")
    with pytest.raises(RuntimeError, match="--lm-head logits"):
        rows_outer.FinalRowsFused(NS(_model=NS(model_io=NS(lm_head=NS()), final_mixer=NS(_fused_forward=1))), 3)
    with pytest.raises(RuntimeError, match="final_mixer"):
        rows_outer.FinalRowsFused(NS(_model=NS(model_io=NS(lm_head=head), final_mixer=NS(_fused_forward=None))), 3)
    final = rows_outer.FinalRowsFused(NS(_model=NS(model_io=NS(lm_head=head), final_mixer=NS(_fused_forward=1))), 3)
    assert final.rows_act == "act" and final.rows == 3
    with pytest.raises(ValueError, match="not 3"):
        final(NS(_model=None, _h=None), [1, 2])


def test_the_fused_ple_needs_p1s_projection(monkeypatch):
    pytest.importorskip("ttnn")
    from models.demos.blackhole.qwen38_flash_next.persistent import ple_row

    monkeypatch.setattr(ple_row, "PROJECT", None)
    with pytest.raises(RuntimeError, match="--ple-full-row --ple-proj"):
        ple_rows.served(NS(_model=NS(layers=[None, NS(ple=object())])), 3)


@pytest.mark.parametrize("R", [2, 5])
def test_the_timer_goes_through_the_fused_pieces(monkeypatch, R):
    """rows_time.parts' ``ple`` and ``final`` pieces (and verify's body) call the fused forms when they are in: the PLE's
    replay of the pending group and the mixer hook; without them, production's calls as before (test_rows_time.py)."""

    import inspect

    from models.demos.blackhole.qwen38_flash_next.persistent import rows_time
    from models.demos.blackhole.qwen38_flash_next.persistent import test_rows_time as trt

    monkeypatch.setattr(rows_outer, "pack", lambda ts: trt.T(("packed", all(t.value[-1] for t in ts))))
    toy = trt.Toy(R)
    calls = {"replay": 0, "mixer": 0}

    def replay(residuals):
        calls["replay"] += 1
        toy.cost += trt.COST["ple"] / 2
        exact = all(t.value[-1] for t in residuals)
        toy.events.append(("ple", None, exact, None))
        return [trt.T(("ple row", exact)) for _ in residuals]

    def mixer(packed):
        calls["mixer"] += 1
        toy.cost += trt.COST["final"] / 3
        toy.events.append(("final", None, packed.value[1], None))
        return trt.T(("hidden", packed.value[1]))

    toy.ple_rows = NS(replay=replay, prepared="prepared")  # no module: production's inject_rows must not be called
    toy.mixer_rows = mixer
    us = trt.run(toy)
    assert us["ple"] == trt.COST["ple"] / 2 and us["final"] == trt.COST["final"] / 3
    assert calls["replay"] >= 4 and calls["mixer"] >= 3  # eagerly once, then each trace's untraced run, capture and replays
    body = inspect.getsource(rows_time.verify)
    assert 'if l == 1 and hasattr(ple, "replay")' in body and 'mixer = getattr(rows, "mixer_rows", None)' in body
