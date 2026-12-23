# SPDX-License-Identifier: Apache-2.0
"""The rows program's two switches against the program changes of a verify pass (rows_served.probe_args): ``launch_qkv`` (the GDN
launch's head cores write the rows' q|k|v, GDN_HR_QKV_OUT) and ``merged`` (every launch one program).  Their host logic on
stand-ins, and the kernel's text; the launches themselves are built on the mock by ``rows_served --one-program --launch-qkv``.
No device: bin/offchip rows78 py -m pytest -q .../persistent/test_rows_merge.py"""

import re
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import rows_full as rf
from models.demos.blackhole.qwen38_flash_next.persistent import rows_served as rs
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import head_rows

KERNEL = Path(head_rows.__file__).resolve().parents[2] / "unified_kernels" / "gdn_head_rows.hpp"
DEFINE = "GDN_HR_QKV_OUT"


def without(text: str, name: str) -> str:
    """``text`` as the preprocessor keeps it with ``name`` undefined: every ``#if defined(name)`` block dropped (the blocks have
    no #else), other conditionals kept."""

    out, depth, skip = [], 0, None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#if"):
            depth += 1
            if skip is None and re.fullmatch(rf"#if defined\({name}\)", s):
                skip = depth
                continue
        if skip is not None:
            if s.startswith("#endif"):
                if depth == skip:
                    skip = None
                depth -= 1
            assert not (depth == skip and s.startswith(("#else", "#elif"))), "a block with an #else"
            continue
        if s.startswith("#endif"):
            depth -= 1
        out.append(line)
    assert depth == 0 and skip is None
    return "\n".join(out)


def test_the_kernel_without_the_define_does_not_know_the_qkv_tensor():
    text = KERNEL.read_text()
    off = without(text, DEFINE)
    assert "qkv_addr" not in off and "qkv.get_noc_addr" not in off and DEFINE not in off  # the default build's code is what it was
    assert "qkv_addr" in text and len(text.splitlines()) - len(off.splitlines()) == 27
    assert text.count(f"#if defined({DEFINE})") == 3  # the argument, the accessor, the writes


def test_the_kernel_writes_the_rows_it_read_through_the_slots_layout():
    text = KERNEL.read_text()
    # the reads of the projection's rows into the window, and the writes of the same bytes out of it: one address expression
    window = "win_l1 + block_offset(t) + s * FACE_BYTES + HISTORY_ROWS * HALF_ROW"
    assert f"noc_async_read(p.get_noc_addr(ids[t], s * FACE_BYTES),\n{' ' * 39}{window}, ROWS * HALF_ROW);" in text
    assert f"noc_async_write({window},\n{' ' * 40}qkv.get_noc_addr(ids[t], s * FACE_BYTES), QKV_OUT_BYTES);" in text
    # whole 64-byte DRAM grains, as the kernel's DRAM reads are: 64, 128 and 192 bytes at 2, 3 and 5 rows (rows 0 .. R - 1, and
    # with an odd R one more row of the window, which the commit never reads)
    assert "constexpr uint32_t QKV_OUT_BYTES = (ROWS * HALF_ROW + 63) / 64 * 64;" in text
    assert [(r * 32 + 63) // 64 * 64 for r in (2, 3, 5)] == [64, 128, 192]
    assert "const auto qkv = TensorAccessor(hist_args, qkv_addr);" in text
    assert "for (uint32_t t = (head % 3 == 0 ? 0 : 2 * HT); t < QKV_TILES; ++t) {" in text
    # after the window's reads are in and the window has gone to the compute and the group; before the item's last barrier
    body = text[text.index("// The sender: the taps' packed tiles"):]
    at = body.index(f"#if defined({DEFINE})")
    assert body.index("noc_async_read_barrier_with_trid(TRID_WIN);") < body.index("cb_push_back(CB_WIN, WIN_PAGES);") < at
    assert body.index("mcast_count(1);") < at < body.index("noc_async_write_barrier();")
    # the argument follows the group's words, before the items'; not with the reader's prefix writes, which count the args
    assert "const uint32_t role = args[arg++];\n#if defined(GDN_HR_QKV_OUT)" in text
    assert "#if !defined(GDN_HR_RING) || defined(GDN_HR_READER_WRITES)\n#error" in text
    assert "K_TILE0 = 16, V_TILE0 = 32, Z_TILE0 = 80" in text and "HT = 4, QKV_TILES = 12" in text


def test_the_senders_write_every_qkv_tile_once():
    tiles = [t for head in range(12) for t in head_rows.qkv_writes(head)]
    assert sorted(tiles) == list(range(80))  # 16 q, 16 k and 48 v tiles of 32 columns: the 2,560 q|k|v columns a chip
    assert head_rows.qkv_writes(0) == [0, 1, 2, 3, 16, 17, 18, 19, 32, 33, 34, 35]
    assert head_rows.qkv_writes(4) == [48, 49, 50, 51] and head_rows.qkv_writes(3)[:8] == [4, 5, 6, 7, 20, 21, 22, 23]


def test_the_define_is_the_switchs_alone():
    assert all(n != DEFINE for n, _ in head_rows.defines(5, 4, fused=True, lean_gates=True, sender_gates=True, ring=True))
    assert (DEFINE, "1") in head_rows.defines(5, 4, ring=True, qkv=True)
    assert head_rows.QKV_OUT is None
    with head_rows.qkv_out("tensor"):
        assert head_rows.QKV_OUT == "tensor"
        with pytest.raises(RuntimeError):
            with head_rows.qkv_out(None):
                assert head_rows.QKV_OUT is None
                raise RuntimeError("a build that fails")
        assert head_rows.QKV_OUT == "tensor"
    assert head_rows.QKV_OUT is None


def test_probe_args_carry_the_switches_off_by_default():
    a = rs.probe_args(3, 60.0)
    assert (a.merged, a.launch_qkv) == (False, False) and a.one_program is False  # the pair probe's own option stays off
    a = rs.probe_args(3, 60.0, merged=True, launch_qkv=True)
    assert (a.merged, a.launch_qkv) == (True, True)


def rows_with(**a):
    rows = object.__new__(rs.ServedRows)
    rows.pick = {"layers": 0, "sliced": 0, "failed": ""}
    rows.convc = {"layers": 0, "host": 0, "failed": ""}
    rows.a, rows.qsa_layers, rows.R = NS(**a), [3, 7], 2
    rows.one_gdn, rows.one_qsa, rows.merged_launches = None, None, 0
    rows.replay_buffers, rows.trace_warm, rows.qkv_out = None, False, {}
    return rows


def test_merged_needs_the_switch_and_a_qsa_layer():
    assert not rows_with().merged and not rows_with(merged=False).merged and rows_with(merged=True).merged
    rows = rows_with(merged=True)
    rows.qsa_layers = []  # --layers 3: every launch is the GDN program already
    assert not rows.merged
    assert rows_with(launch_qkv=True).launch_qkv and not rows_with().launch_qkv


def test_a_launch_merges_with_the_other_kind_in_one_order():
    rows = rows_with(merged=True)
    calls = []

    def merge_all(meshes, names):
        calls.append((list(meshes), names))
        return [f"merged {m}" for m in meshes], [([f"chip {c} {m}" for m in meshes], {}) for c in range(4)]

    rows.rone = NS(merge_all=merge_all, KINDS=("GDN", "QSA"))
    with pytest.raises(RuntimeError, match="built first"):
        rows._merge("gdn 0", "GDN", "layer 0")
    rows.one_gdn, rows.one_qsa = "gdn 0", "qsa 3"
    assert rows._merge("gdn 5", "GDN", "layer 5") == ("merged gdn 5", [f"chip {c} gdn 5" for c in range(4)])
    assert rows._merge("lead 1", "GDN", "layer 1's lead")[0] == "merged lead 1"  # a lead launch is the GDN program
    assert rows._merge("qsa 7", "QSA", "layer 7") == ("merged qsa 7", [f"chip {c} qsa 7" for c in range(4)])
    # the GDN kind first in every merge: tt-metal's hash takes the kernels' order
    assert calls == [(["gdn 5", "qsa 3"], ("GDN", "QSA")), (["lead 1", "qsa 3"], ("GDN", "QSA")), (["gdn 0", "qsa 7"], ("GDN", "QSA"))]
    assert rows.merged_launches == 3


def test_the_qsa_template_is_built_on_the_gdn_launch_and_not_run():
    rows = rows_with(merged=True)
    seen = []
    rows.spare_rows, rows.cache = "spare", {3: ("cache 3", "keys 3"), 7: ("cache 7", "keys 7")}
    rows.pp = NS(RowOf=lambda t, r: (t, r), share_hub=lambda rig, side, a: seen.append(("hub", side)))
    rows.rig = NS(qsa_launch=lambda l, build, P, routes, rep: (seen.append(("build", l, P, routes, rows.rig.cache, rows.rig.keys)) or "qsa", ["ts"]),
                  route_layout=lambda p1: seen.append(("layout", p1)))
    rows.a.qsa_build = "kept"
    assert rows._qsa_template("side 0", ["rout 0", "rout 1"], 22) == "qsa"
    assert seen == [("hub", "side 0"), ("build", 3, 22, [(None, None, "rout 0", ("spare", 0)), (None, None, "rout 1", ("spare", 1))], "cache 3", "keys 3"),
                    ("layout", False)]


def test_a_layers_qkv_tensor_is_kept_and_a_replay_may_name_its_own():
    rows = rows_with(launch_qkv=True)
    made = []
    rows._zeros = lambda shape: made.append(shape) or f"tensor {len(made)}"
    rows.pp = NS(QKV=2560)
    assert rows._qkv_dest(4) == "tensor 1" and rows._qkv_dest(4) == "tensor 1" and rows._qkv_dest(5) == "tensor 2"
    assert made == [(1, 1, 32, 10240)] * 2  # 2,560 columns a chip, the 32 rows of a tile
    rows.replay_buffers = ("rows", "prefix", "gated")  # verify's and the moving traces': the layers' kept tensors
    assert rows._qkv_dest(4) == "tensor 1"
    rows.replay_buffers = ({25: "rows"}, {25: "prefix"}, "gated", {25: "own"})  # rows_time.parts' single layer
    assert rows._qkv_dest(25) == "own" and rows._qkv_dest(4) == "tensor 1"
    rows.replay_buffers = ({27: "rows"}, {27: None}, "gated", {27: None})
    with pytest.raises(RuntimeError, match="not inside a replay"):
        rows._qkv_dest(9)  # nothing is allocated inside a capture
    rows.trace_warm = True
    assert rows._qkv_dest(9) == "tensor 3"


@pytest.mark.parametrize("launch_qkv", [False, True])
def test_the_commit_frees_a_copy_and_keeps_a_layers_tensor(monkeypatch, launch_qkv):
    rows = rows_with(launch_qkv=launch_qkv)
    freed, copies = [], []
    rows.ttnn = NS(DRAM_MEMORY_CONFIG="dram", TILE_LAYOUT="tile", deallocate=freed.append,
                   slice=lambda t, lo, hi, memory_config: NS(layout="tile", of=(t, tuple(lo), tuple(hi))))
    monkeypatch.setattr(rs, "copy_into", lambda source, target, label: copies.append((source.of, target)))
    rows.gs, rows.pp = NS(HEADS=12, HEAD_DIM=128), NS(QKV=2560)
    rows.gdn_layers, rows.qsa_layers, rows.n, rows.moving, rows.ple_rows = [0], [], 1, None, None
    rows.recurrent, rows.conv = {0: "state"}, {0: ["slot 0", "slot 1", "slot 2", "slot 3"]}
    rows.rig = NS(rows=NS(write_n=lambda n: None))
    rows.held, rows.topologies = (lambda: {}), {}
    rows.qkv_out = {0: "kept"} if launch_qkv else {}
    rows.pending, rows.position = (21, {0: ("prefix", "kept" if launch_qkv else "copy")}), 21
    rows.commit(21, 2)
    assert rows.pick["sliced"] == rows.convc["host"] == 1
    source = "kept" if launch_qkv else "copy"
    assert copies[0] == (("prefix", (1, 0, 0, 0), (2, 12, 128, 128)), "state")
    # rows 0 and 1 of the q|k|v tensor into the conv slots of positions 21 and 22
    assert copies[1:] == [((source, (0, 0, 0, 0), (1, 1, 1, 2560)), "slot 1"), ((source, (0, 0, 1, 0), (1, 1, 2, 2560)), "slot 2")]
    assert freed == (["prefix"] if launch_qkv else ["prefix", "copy"])
    assert rows.pending is None and rows.position == 23


def test_the_moving_traces_keep_the_layers_tensors():
    import inspect

    from models.demos.blackhole.qwen38_flash_next.persistent import moving_verify

    src = inspect.getsource(moving_verify.MovingVerify._segment)
    assert 'if not getattr(r, "launch_qkv", False):' in src and src.index("launch_qkv") < src.index("tt.deallocate(qkv)")


def test_the_gdn_launch_takes_the_tensor_and_runs_no_slice():
    import inspect

    src = inspect.getsource(rs.ServedRows._gdn)
    assert src.index("with self.head_rows.qkv_out(dest):") < src.index("side.rows_launch(")
    assert src.count("with self.head_rows.qkv_out(dest):") == 2  # the lead launch runs the same head binary, idle
    assert "if dest is not None:" in src and src.index("qkv = dest") < src.index("pp.qkv_rows(rig.one.proj, R)")
    assert 'self._merge(prog, "GDN"' in src and 'self._merge(lprog, "GDN"' in src
    assert 'self._merge(prog, "QSA"' in inspect.getsource(rs.ServedRows._qsa)


def test_the_harnesses_hand_the_switches_down(monkeypatch, tmp_path):
    seen = []

    class Rows:
        def __init__(self, src, a, layers):
            seen.append((a.merged, a.launch_qkv))

        def group(self, tokens, position, observe):
            return []

    monkeypatch.setattr(rs, "ServedSource", lambda backend: NS())
    monkeypatch.setattr(rs, "ServedRows", Rows)
    backend = rf.ChipBackend(model=object(), state=NS(position=5))
    backend.group([1, 2], 5, True)
    backend = rf.ChipBackend(model=object(), state=NS(position=5))
    backend.one_program, backend.launch_qkv = True, True
    backend.group([1, 2], 5, True)
    backend = rf.ChipBackend(model=object(), state=NS(position=5))
    backend.launch_qkv = True
    backend.group([1, 2], 5, True)
    assert seen == [(False, False), (True, True), (False, True)]
    import inspect

    from models.demos.blackhole.qwen38_flash_next.persistent import rounds

    for function in (rf.configure, rounds.main):  # rows_full's main hands its switches down in configure (resident_rows.py calls it too)
        src = inspect.getsource(function)
        assert "backend.one_program, backend.launch_qkv = a.one_program, a.launch_qkv" in src
    assert "configure(backend, a, part_layers)" in inspect.getsource(rf.main)
    assert '"--one-program", action="store_true"' in inspect.getsource(rf.parser) and '"--launch-qkv", action="store_true"' in inspect.getsource(rf.parser)


# ---- the switches against a launch's own excess (probe_args' skip_rout, restore_last, qsa_three_rects, head_split, head_stamps)
def test_probe_args_carry_the_excess_switches_off_by_default():
    a = rs.probe_args(3, 60.0)
    assert (a.skip_rout, a.restore_last, a.qsa_three_rects, a.head_split, a.head_stamps) == (False, False, False, 4, False)
    assert (a.rows, a.one_hub, a.build, a.merged) == (3, True, "kept", False)  # the pair probe's options are all there
    a = rs.probe_args(5, 60.0, merged=True, skip_rout=True, restore_last=True, qsa_three_rects=True, head_split=2, head_stamps=True)
    assert (a.skip_rout, a.restore_last, a.qsa_three_rects, a.head_split, a.head_stamps, a.merged) == (True, True, True, 2, True, True)
    with pytest.raises(ValueError, match="2 or 4"):
        rs.probe_args(3, 60.0, head_split=3)


def test_a_layer_skips_its_residual_copy_only_with_a_tail_and_only_unobserved():
    rows = rows_with(skip_rout=True)
    rows.moving, rows.replay_skip_rout = None, False
    assert not any(rows._skips_rout(l) for l in range(48))  # the eager, observed pass writes every residual
    rows.replay_buffers = ("rows", "prefix", "gated")
    assert not any(rows._skips_rout(l) for l in range(48))  # a replay that compares every layer (the switch's timer asks)
    rows.replay_skip_rout = True
    assert [l for l in range(48) if not rows._skips_rout(l)] == [0, 47]  # the PLE's and the final mixer's inputs stay
    rows.replay_skip_rout, rows.moving = False, object()
    assert [l for l in range(48) if not rows._skips_rout(l)] == [0, 47]  # the moving traces are never observed
    rows = rows_with()
    rows.moving, rows.replay_skip_rout, rows.replay_buffers = object(), True, ("rows", "prefix", "gated")
    assert not any(rows._skips_rout(l) for l in range(48))  # without the switch


def small_launch(hub_flags=1):
    """A chip's launch with a route hub on two cores (hub 0 at (2, 2): one rectangle, then a step's words) and a union streamer."""

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import union as runion
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as hop
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    crs = lambda *cores: ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])  # noqa: E731
    step = list(range(100, 100 + hop.STEP_ARGS))
    step[hop.A_FLAGS] = hub_flags
    hub = [0] * 12 + [1] + [0] * 6 + step  # word 12: one rectangle; the step's words follow its six
    kernels = [fp.writer_kernel(str(hop.ROUTE_KERNEL), crs((2, 2)), [], [(ttnn.CoreCoord(2, 2), hub)]),
               fp.writer_kernel(str(hop.ROUTE_KERNEL), crs((3, 2)), [], [(ttnn.CoreCoord(3, 2), hub)]),
               fp.writer_kernel(str(runion.KERNEL), crs((5, 5)), [], [(ttnn.CoreCoord(5, 5), [4, 0, 982656, 7])])]
    mesh = ttnn.MeshProgramDescriptor()
    mesh[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, 0))] = fp.program_descriptor(kernels, cbs=[], semaphores=[])
    return mesh, hop, runion


def test_the_restore_runs_in_the_last_launch_alone():
    import ttnn
    from pathlib import Path as P

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import one

    mesh, hop, runion = small_launch()
    at = 13 + 6 + hop.A_FLAGS

    def words(m):
        (_, pd), = list(m)
        ks = {(P(str(pd.kernels[i].kernel_source)).name, one.cores(pd.kernels[i].core_ranges)[0]): pd.kernels[i] for i in range(len(pd.kernels))}
        return (one.args(ks[(one.ROUTE_HUB, (2, 2))], (2, 2))[at], one.args(ks[(one.ROUTE_HUB, (3, 2))], (3, 2))[at],
                one.args(ks[(runion.KERNEL.name, (5, 5))], (5, 5)), pd)

    assert words(mesh)[:3] == (1, 1, [4, 0, 982656, 7])
    last, changed = one.restore_at(mesh, True, (2, 2), runion.KERNEL.name, runion.RESTORE_FLAG, hop.A_FLAGS)
    assert words(last)[:3] == (1 | 128, 1, [4, 0, 982656, 7]) and changed == (1, 0)  # hub 0 alone is told; the streamers restore
    other, changed = one.restore_at(mesh, False, (2, 2), runion.KERNEL.name, runion.RESTORE_FLAG, hop.A_FLAGS)
    assert words(other)[:3] == (1, 1, [4, 0, 0, 7]) and changed == (0, 1)  # nobody restores
    assert words(mesh)[:3] == (1, 1, [4, 0, 982656, 7])  # the launch as built is not changed
    # runtime words alone: one program
    assert len({ttnn.compute_program_descriptor_hash(words(m)[3]) for m in (mesh, last, other)}) == 1
    with pytest.raises(RuntimeError, match="hub 0"):
        one.restore_at(mesh, True, (9, 9), runion.KERNEL.name, runion.RESTORE_FLAG, hop.A_FLAGS)


def test_the_hubs_build_with_the_restore_flag_only_with_the_switch(monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import union as runion

    reduce = route_reduce.parse("x4,w2,h1,one,join,link")
    assert runion.RESTORE_LAST is False and "ROUTE_RESTORE_LAST" not in dict(runion.p1_hub_defines((5, 10), reduce))
    monkeypatch.setattr(runion, "RESTORE_LAST", True)
    assert dict(runion.p1_hub_defines((5, 10), reduce))["ROUTE_RESTORE_LAST"] == "1"
    text = (KERNEL.parent / "route_hub.hpp").read_text()
    off = without_ifdef(text, "ROUTE_RESTORE_LAST")
    assert "rh_flags & 128u" not in off and off.count("                if (rh_row == 0) {\n                    const uint32_t t0 = static_cast<uint32_t>(pd_clock());") == 1
    assert "if (rh_row == 0 && (rh_flags & 128u) != 0) {" in text and runion.RESTORE_FLAG == 128
    assert "F_LEAD = 64, F_ALL = 127" in text  # bit 7 is no step flag of the hub's


def without_ifdef(text: str, name: str) -> str:
    """``text`` with ``#ifdef name ... #else ... #endif`` resolved for ``name`` undefined (the #else part kept)."""

    out, state = [], None
    for line in text.splitlines():
        s = line.strip()
        if state is None and s == f"#ifdef {name}":
            state = "if"
        elif state == "if" and s == "#else":
            state = "else"
        elif state in ("if", "else") and s == "#endif":
            state = None
        elif state != "if":
            out.append(line)
    assert state is None
    return "\n".join(out)


def test_restore_last_is_applied_to_every_launch_and_needs_the_restore():
    rows = rows_with(restore_last=True)
    calls = []
    rows.n, rows.restored = 48, [0, 0]
    rows.rig = NS(pl=NS(hubs=[(5, 9), (4, 9)]))
    rows.hop = NS(A_FLAGS=9)
    rows.rpq = NS(runion=NS(KERNEL=Path("rows_union_streamer_kernel.cpp"), RESTORE_FLAG=128))
    rows.rone = NS(restore_at=lambda prog, last, hub0, streamer, flag, at: (calls.append((prog, last, hub0, streamer, flag, at)) or (f"{prog}'", (1, 0))))
    assert rows._restore("layer 46", 46) == "layer 46'" and rows._restore("layer 47", 47) == "layer 47'"
    assert rows._restore("lead 1", 1, lead=True) == "lead 1'"
    assert [c[:2] for c in calls] == [("layer 46", False), ("layer 47", True), ("lead 1", False)]
    assert calls[0][2:] == ((5, 9), "rows_union_streamer_kernel.cpp", 128, 9) and rows.restored == [1, 2]
    rows.n = 4  # --layers 4: the pass's last launch is layer 3's
    assert rows._restore("layer 3", 3) == "layer 3'" and calls[-1][1] is True
    off = rows_with()
    assert off._restore("layer 47", 47) == "layer 47"


def test_the_timers_compare_the_layers_a_replay_writes():
    from models.demos.blackhole.qwen38_flash_next.persistent import rows_time

    assert rows_time.written_layers(NS(n=48, a=NS())) == list(range(48))
    assert rows_time.written_layers(NS(n=48, a=NS(skip_rout=True))) == [0, 47]
    assert rows_time.written_layers(NS(n=48)) == list(range(48))


def test_head_lines_read_every_cores_stamps():
    import numpy as np

    from models.demos.blackhole.qwen38_flash_next.persistent import rows_time

    R, cores = 2, 3
    pages = np.zeros((cores, head_rows.STAMP_RISCS, head_rows.STAMP_WORDS), np.int64)
    for k in range(cores):  # 1,000 MHz: a reader starts 2 + k us after hub 0 (at 50,000 cycles) and its hubs are signalled 30 us on
        t0 = 50_000 + 1000 * (2 + k)
        pages[k, 0, 0], pages[k, 0, 2], pages[k, 1, head_rows.STAMP_END] = t0, t0 + 9_000, t0 + 30_000
        pages[k, 4, 0], pages[k, 4, 1], pages[k, 4, 2] = t0 + 1_000, t0 + 5_000, t0 + 12_000
    hub = np.zeros(32, np.int64)
    hub[31] = 50_000
    rows = NS(R=R, head_rows=head_rows, head_stamps_t="stamps",
              ttnn=NS(get_device_tensors=lambda t: ["chip 0", "chip 1"], to_torch=lambda s: pages.astype(np.int32).reshape(1, 1, cores, -1)),
              rig=NS(base=1000, geo=NS(device_ids=[4, 5], noc={(5, 9): (1, 1)}), pl=NS(hubs=[(5, 9)])),
              rpq=NS(REBASED={"STAMP_OFF": 64}, words=lambda rig, d, noc, addr, n: hub))
    lines = rows_time.head_lines(rows, 25, [1000.0, 1000.0])
    assert lines[0].startswith("PARTS78 heads rows=2 layer=25 us after hub 0's start")
    assert "reader start 3.0 (4.0), hubs signalled 33.0 (34.0); 6 cores stamped" in lines[0]
    assert "reader conv inputs in 9.0 (9.0)" in lines[1] and "writer hubs signalled 30.0 (30.0)" in lines[1]
    assert "gates 4.0 (4.0), conv 7.0 (7.0)" in lines[2] and "head 30.0 (30.0)" in lines[2]


def test_the_harness_hands_the_excess_switches_down(monkeypatch):
    seen = []

    class Rows:
        def __init__(self, src, a, layers):
            seen.append((a.merged, a.skip_rout, a.restore_last, a.qsa_three_rects, a.head_split, a.head_stamps))

        def group(self, tokens, position, observe):
            return []

    monkeypatch.setattr(rs, "ServedSource", lambda backend: NS())
    monkeypatch.setattr(rs, "ServedRows", Rows)
    backend = rf.ChipBackend(model=object(), state=NS(position=5))
    backend.group([1, 2], 5, True)
    backend = rf.ChipBackend(model=object(), state=NS(position=5))
    backend.one_program = True
    backend.rows_switches = dict(skip_rout=True, restore_last=True, qsa_three_rects=True, head_split=2, head_stamps=True)
    backend.group([1, 2], 5, True)
    assert seen == [(False, False, False, False, 4, False), (True, True, True, True, 2, True)]
    import inspect

    from models.demos.blackhole.qwen38_flash_next.persistent import rounds

    for function in (rf.configure, rounds.main):
        src = inspect.getsource(function)
        assert "backend.rows_switches = dict(skip_rout=a.skip_rout, restore_last=a.restore_last, qsa_three_rects=a.qsa_three_rects_rows" in src
