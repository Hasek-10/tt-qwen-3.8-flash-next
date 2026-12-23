"""Stage 3's off-chip pieces (lane 4): the hub blocks' generator, the hub ops' argument conversion, the id registry and its lints,
the layer table, the cross-layer weight plan.  No device: run under bin/offchip (ttnn is imported, never opened)."""

from __future__ import annotations

import importlib.util
import json
import random
import re
import shutil
import subprocess
import sys
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
KERNELS = HERE / "kernels"
GEN = HERE / "b1/tools/gen_hubs.py"
BLOCKS = HERE / "b1/unified_kernels"
HUB_SOURCES = ("fl_hub_dm.cpp", "fl_hub_compute.cpp", "qc_hub_dm.cpp", "qc_hub_compute.cpp")


def load_gen():
    spec = importlib.util.spec_from_file_location("gen_hubs", GEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ the generator


def test_hub_blocks_are_generated_from_hub_kernels(tmp_path):
    """route_hub.hpp and qsa_hub.hpp must be gen_hubs.py's output for today's hub kernels (BUILDER-NOTES lesson 19)."""

    subprocess.run([sys.executable, str(GEN), str(KERNELS), str(tmp_path)], check=True, capture_output=True)
    for name in ("route_hub.hpp", "qsa_hub.hpp"):
        assert (tmp_path / name).read_text() == (BLOCKS / name).read_text(), f"rerun b1/tools/gen_hubs.py ({name})"


def _kernels_copy(tmp_path):
    d = tmp_path / "kernels"
    d.mkdir()
    for name in HUB_SOURCES:
        shutil.copy(KERNELS / name, d / name)
    return d


@pytest.mark.parametrize("edit, message", [
    (lambda s: s.replace("void kernel_main() {", "#ifdef NEW_VARIANT\nconstexpr int nv = 1;\n#endif\nvoid kernel_main() {"), "unknown symbol NEW_VARIANT"),
    (lambda s: s[: s.rindex("#endif\n")] + s[s.rindex("#endif\n") + len("#endif\n"):], "unterminated conditional"),
    (lambda s: s.replace("pd_wait_ge(done[2], cores[2] * (s + 1));", "pd_wait_ge(done[2], cores[2] * (s + 2));"), "expected 1 occurrence"),
    (lambda s: s.replace('#include "fl_rank.h"', '#include "fl_rank.h"\n#include "something_new.h"'), "does not know"),
    (lambda s: s.replace("#ifdef GDN_OUT\n        exchange(PAIRS, s);", "#if defined(GDN_OUT) && defined(COMPILE_FOR_BRISC)\n        exchange(PAIRS, s);"),
     "mixes kept and variant"),
])
def test_hub_generator_refuses_what_it_cannot_parse(tmp_path, edit, message):
    gen = load_gen()
    d = _kernels_copy(tmp_path)
    src = d / "fl_hub_dm.cpp"
    edited = edit(src.read_text())
    assert edited != src.read_text(), "the test's edit did not apply: update it to today's source"
    src.write_text(edited)
    with pytest.raises(gen.GenError, match=message):
        gen.route_hub(d)


def test_hub_blocks_carry_no_variant_conditional():
    for name, symbols in (("route_hub.hpp", ("TAIL_READ", "GDN_PROJ", "GDN_OUT", "INPUT_SEM", "READS_SEM", "RUN_STEPS", "ONESHOT", "LAYERS")),
                          ("qsa_hub.hpp", ("HANDOFF_SEM", "QC_SEM0"))):
        text = (BLOCKS / name).read_text()
        for line in text.splitlines():
            if re.match(r"\s*#\s*(if|elif)", line) and "#error" not in line:
                guard = "defined(TAIL_READ) || defined(GDN_PROJ)" in line or "!defined(FRONT) || !defined(STEP)" in line
                if not guard:
                    assert not any(re.search(rf"\b{s}\b", line) for s in symbols), f"{name}: {line}"


def test_hub_block_constants_match_the_op():
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op

    rh = (BLOCKS / "route_hub.hpp").read_text()
    for name in ("F_OUT", "F_TAIL", "F_PROJ", "F_INPUT", "F_READS", "F_SIGNAL", "F_LEAD", "F_ALL", "STEP_ARGS", "A_FLAGS", "A_INPUT", "A_READS", "A_CORES", "A_OUT_CORES"):
        m = re.search(rf"\b{name} = (\d+)", rh)
        assert m and int(m.group(1)) == getattr(op, name), name
    qh = (BLOCKS / "qsa_hub.hpp").read_text()
    for name in ("Q_HANDOFF", "Q_WAIT", "QSTEP_ARGS", "Q_TAIL", "Q_FLAGS"):
        m = re.search(rf"\b{name} = (\d+)", qh)
        assert m and int(m.group(1)) == getattr(op, name), name


# ------------------------------------------------------------------------------------------------ the route hub's arguments

VARIANTS = {  # name: (pre, tail, proj, input count, reads, steps)
    "L0": (1, 0, 0, 24, 1, 1), "L1": (1, 1, 1, 24, 1, 1), "L2": (1, 1, 0, 24, 1, 1), "L3": (0, 1, 1, 1, 0, 1), "L47": (0, 0, 0, 1, 0, 1),
    "pair": (1, 1, 1, 24, 1, 2),
}


def todays_hub(pre, tail, proj, count, reads, steps, n_rects=2):
    """A route hub's defines and runtime args in today's layout (OneShot.pieces), with recognizable values."""

    defines = [("PAIRS", "1"), ("ONESHOT", "1"), ("LAYERS", str(steps)), ("CB_VF", "0"), ("XOUT_OFF", "1234")]
    defines += [("TAIL_READ", "1")] * tail + [("GDN_PROJ", "1")] * proj + [("GDN_OUT", "1")] * pre
    defines += [("INPUT_SEM", "9"), ("INPUT_COUNT", str(count))] + [("READS_SEM", "12"), ("PREFETCH_SEM", "13")] * reads
    if steps > 1:
        defines += [("RUN_STEPS", "1"), ("PROJ_SEM", "14")]
    head = [steps, 2, 0x10000, 0x20000, 0x30000, 0x30010, 0, 101, 102, 103, 40, 40, n_rects] + list(range(1000, 1000 + 6 * n_rects))
    words = []
    for s in range(steps):
        w = [500 + s, 600 + s, 700 + s, 800 + s, 900 + s]
        w += [950 + s] * tail + [1, 77] * proj + [88] * pre
        words += w
    return defines, head + words


@pytest.mark.parametrize("name", list(VARIANTS))
def test_route_steps_convert_todays_layout(name):
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op

    pre, tail, proj, count, reads, steps = VARIANTS[name]
    defines, rt = todays_hub(pre, tail, proj, count, reads, steps)
    st = op.route_steps(rt, dict(defines), steps, signal=(0,) if tail else ())
    assert len(st) == steps
    for s, w in enumerate(st):
        assert len(w) == op.STEP_ARGS
        assert w[:5] == [500 + s, 600 + s, 700 + s, 800 + s, 900 + s]
        assert w[5] == (950 + s if tail else 0)
        assert w[6:8] == ([1, 77] if proj else [0, 0])
        assert w[op.A_OUT_CORES] == (88 if pre else 0)
        f = w[op.A_FLAGS]
        assert bool(f & op.F_OUT) == bool(pre) and bool(f & op.F_TAIL) == bool(tail) and bool(f & op.F_PROJ) == bool(proj)
        assert bool(f & op.F_READS) == bool(reads) and f & op.F_INPUT
        assert bool(f & op.F_SIGNAL) == (bool(tail) and s == 0)
        assert w[op.A_INPUT] == count and w[op.A_READS] == (count if reads else 0)
        assert w[op.A_CORES:op.A_CORES + 5] == [101, 102, 103, 40, 40]


def test_route_hub_masks_and_defines():
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op

    defines, rt = todays_hub(1, 1, 1, 24, 1, 2)
    r = types.SimpleNamespace(ranks=[types.SimpleNamespace(hub_rt=rt)], hub_ct=[7, 8, 9, 10], steps=2, stride=11)
    h = op.route_hub(r, defines)
    assert h.has == h.on == op.F_OUT | op.F_TAIL | op.F_PROJ | op.F_INPUT | op.F_READS
    assert not {k for k, _ in h.defines} & op.TAKEN and ("PAIRS", "1") in h.defines and ("XOUT_OFF", "1234") in h.defines
    assert h.named["brisc"]["rh_go_stride"] == 11 and h.named["brisc"]["rh_proj_sem"] == 14 and h.named["brisc"]["rh_input_sem"] == 9
    assert h.ranks[0].trisc_rt == [2, 0x10000, 2, h.flags[0], h.flags[1]]
    n_rects = rt[12]
    assert h.ranks[0].dm_rt[: 13 + 6 * n_rects] == rt[: 13 + 6 * n_rects] and len(h.ranks[0].dm_rt) == 13 + 6 * n_rects + 2 * op.STEP_ARGS
    assert h.positional["brisc"] == [7, 8, 9, 10]  # gamma's and the gated tensor's accessor args (a GDN launch)
    h_all = op.route_hub(r, defines, has=op.F_ALL & ~op.F_SIGNAL, on=0)
    assert h_all.has == 95 and h_all.on == 0  # every variant but the QSA signal, the lead step's included
    with pytest.raises(ValueError):
        op.route_hub(r, defines, has=op.F_OUT)  # a build without a variant a step runs
    d2, rt2 = todays_hub(0, 0, 0, 1, 0, 1)
    r2 = types.SimpleNamespace(ranks=[types.SimpleNamespace(hub_rt=rt2)], hub_ct=[7, 8], steps=1, stride=0)
    assert op.route_hub(r2, d2).positional["ncrisc"] == [7, 8, 7, 8]  # no gated tensor: gamma's accessor args twice
    with pytest.raises(ValueError):
        op.route_steps(rt2[:-1], dict(d2), 1)  # not today's layout


def test_route_hub_rows():
    """rows > 1 (the MTP verify pass): the rows are a compile-time argument of the hub's data-movement RISCs, 1 by default, and
    every row-mode change in the generated block is a constexpr branch on it (so a one-row build is today's code)."""
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op

    defines, rt = todays_hub(1, 1, 1, 24, 1, 1)
    r = types.SimpleNamespace(ranks=[types.SimpleNamespace(hub_rt=rt)], hub_ct=[7, 8, 9, 10], steps=1, stride=0)
    assert op.route_hub(r, defines).named["brisc"]["rh_rows"] == 1
    h = op.route_hub(r, defines, rows=5)
    assert h.named["brisc"]["rh_rows"] == h.named["ncrisc"]["rh_rows"] == 5 and "rh_rows" not in h.named["trisc"]
    kernel = (op.ROUTE_KERNEL).read_text()
    assert 'CTA("rh_rows")' in kernel
    rh = (BLOCKS / "route_hub.hpp").read_text()
    for call in ("rows_handoff(base, x, src", "rows_handoff(base, x, 0, 0, 0)", "rows_args(static_cast", "mr_merge("):
        at = rh.index(call)
        assert "CT::rows" in rh[rh.rfind("if constexpr", 0, at):at], f"{call} outside a rows branch"
    assert rh.count("line.open<RING>") == rh.count("line.close()") == 1


# ------------------------------------------------------------------------------------------------ stage S2's switch (b1/REDUCE.md)


def test_route_reduce_switch():
    """Stage S2 is ROUTE_REDUCE's: without the define RR_ON is false and the reader's argument macro is empty, every use of the
    switch in the route's blocks is a constexpr branch on it (or behind the define), the hub's ids branch keeps today's text
    for the switch off, and the helper's bits, ready word and named args are the header's (a mock build of every existing
    kernel with the switch off gave each RISC the base's binary)."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce as rr

    hdr = (BLOCKS / "route_reduce.hpp").read_text()
    bits = {k: int(v) for k, v in re.findall(r"constexpr uint32_t (RR_\w+) = (\d+);", hdr)}
    assert bits == {"RR_UNION": rr.UNION, "RR_X4": rr.X4, "RR_W2": rr.W2, "RR_TURN": rr.TURN, "RR_H1": rr.H1, "RR_READY": rr.READY,
                    "RR_ONE": rr.ONE, "RR_ONE_CB": rr.ONE_CB, "RR_GROUP": rr.GROUP, "RR_JOIN": rr.JOIN, "RR_LINK": rr.LINK,
                    "RR_TWO": rr.TWO}
    assert "constexpr uint32_t RR_ALL = RR_UNION | RR_X4 | RR_W2 | RR_TURN | RR_H1;" in hdr and rr.ALL == 31 and rr.BITS == 1023
    assert "static_assert((RR & RR_GROUP) == 0 || (RR & RR_ONE) != 0" in hdr
    assert "static_assert((RR & (RR_JOIN | RR_LINK)) == 0 || (RR & RR_ONE) != 0" in hdr and "static_assert((RR & RR_LINK) == 0 || (RR & RR_GROUP) == 0" in hdr
    assert "static_assert((RR & ~(RR_ALL | RR_ONE | RR_GROUP | RR_JOIN | RR_LINK | RR_TWO)) == 0" in hdr
    assert "static_assert((RR & RR_TURN) == 0 || (RR & RR_ONE) == 0" in hdr
    assert "static_assert((RR & RR_TWO) == 0 || (RR & (RR_ONE | RR_LINK)) == (RR_ONE | RR_LINK)" in hdr
    assert rr.ONE_CB == 1 + max(fl.HUB_CBS[k][0] for k in fl.HUB_CBS)  # after the hub's buffers
    assert "#define RR_ON(bit) false" in _rows_view(hdr, False, "ROUTE_REDUCE")
    assert (rr.ACT_BYTES, rr.ACT_IDS, rr.ACT_GO) == (fl.ACT_BYTES, fl.ACT["ACT_IDS"], fl.ACT["ACT_GO"])
    assert 4 + 4 * 50 <= rr.READY <= 256 - 4  # after the union's count and fifty words, inside its 256 bytes
    for name in ("route_streamer.hpp", "route_fabric.hpp", "route_hub.hpp"):
        lines = _code(BLOCKS / name).splitlines()
        assert any("RR_ON(" in line for line in lines), name
        for at, line in enumerate(lines):
            if "RR_ON(" in line:  # a constexpr condition, a static check, or the W2 bit's constexpr flag
                assert "if constexpr (" in line or "static_assert(" in line or "constexpr bool W2E = RR_ON(RR_W2);" in line, f"{name} line {at + 1}"
            elif "route_reduce::" in line or "ids_in(" in line:  # only inside the switch's branches
                guard = next(lines[j] for j in range(at, -1, -1) if "if constexpr (" in lines[j] or lines[j].startswith("#ifdef ROUTE_REDUCE"))
                assert "RR_ON(" in guard or guard.startswith("#ifdef ROUTE_REDUCE"), f"{name} line {at + 1} outside the switch"
    rs = (BLOCKS / "route_streamer.hpp").read_text()
    off, on = _rows_view(rs, False, "ROUTE_REDUCE"), _rows_view(rs, True, "ROUTE_REDUCE")
    assert "#define RS_REDUCE_READER_ARGS\n" in off + "\n" and "ids_in(" not in off
    assert re.findall(r'get_named_compile_time_arg_val\("(\w+)"\)', on.split("#define RS_REDUCE_READER_ARGS")[1].split("\n")[0]) == list(rr.named(2)["ncrisc"])
    assert re.search(r"uint32_t w_slots_ = 0,\s*uint32_t rr_row_bytes_ = 0, uint32_t rr_ids_from_go_ = 0>", rs)
    src = _code(HERE / "b1/probes/kernels/route_rows_kernel.cpp")
    assert src.count('CTA("w_slots") RS_REDUCE_READER_ARGS>') == 1
    rh = (BLOCKS / "route_hub.hpp").read_text()
    assert rh.count("if constexpr (CT::rows > 1 && !RR_ON(RR_UNION)) {") == 1 and rh.count('#include "route_reduce.hpp"') == 1
    assert "pd_store(base + RH_DESC + 12, bytes == X4_BYTES ? X4_BYTES / 4 : 0);" in rh


def test_route_reduce_args(monkeypatch):
    """The helper: masks by name or number, the define for a mask of the bits only (ONE is outside ALL and not with TURN; GROUP,
    JOIN and LINK only with ONE, LINK not with GROUP, and TWO only with ONE and LINK), the
    reader's args for rows > 1 only (a row's stride, and a row's ten 64 bytes before its GO word, mod 2^32), and adding them
    copies the args; TURN's three hub args (the next row's hub, the rows), ONE's (every row's hub) and its staging buffer (two
    slots a row after row 0, on every hub, and with TWO one page more), and H1's region bytes, each only with its bit; TWO's
    split of the rows (two_from)."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce as rr

    assert [rr.parse(v) for v in ("", "0", "all", "union", "x4,w2", "UNION, W2", "5", "turn,h1", "x4,w2,turn,h1", "x4,w2,h1,one", "32")] == [
        0, 0, 31, 1, 6, 5, 5, 24, 30, 54, 32]
    assert rr.describe(0) == "off" and rr.describe(7) == "union+x4+w2" and rr.describe(31) == "union+x4+w2+turn+h1"
    assert rr.describe(54) == "x4+w2+h1+one" and rr.parse("x4,w2,h1,one,group") == 118 and rr.describe(118) == "x4+w2+h1+one+group"
    assert rr.parse("x4,w2,h1,one,join") == 182 and rr.describe(182) == "x4+w2+h1+one+join"
    assert rr.parse("x4,w2,h1,one,join,link") == 438 and rr.describe(438) == "x4+w2+h1+one+join+link" and rr.parse("one,group,join") == 224
    assert rr.parse("x4,w2,h1,one,join,link,two") == 950 and rr.describe(950) == "x4+w2+h1+one+join+link+two"
    assert rr.parse("one,link,two") == 800
    for bad in ("128", "256", "512", "1024", "union,attention", "turn,one", "all,one", "group", "x4,w2,turn,h1,group", "join",
                "x4,w2,h1,link", "one,group,link", "two", "one,two", "x4,w2,h1,one,join,two", "one,group,two", "link,two"):
        with pytest.raises(ValueError):
            rr.parse(bad)
    assert rr.define(7) == ("ROUTE_REDUCE", "7") and rr.define(31) == ("ROUTE_REDUCE", "31") and rr.define(54) == ("ROUTE_REDUCE", "54")
    assert rr.define(118) == ("ROUTE_REDUCE", "118") and rr.one_bytes(118, 5) == rr.one_bytes(rr.ONE, 5)
    assert rr.define(438) == ("ROUTE_REDUCE", "438") and rr.one_bytes(438, 5) == rr.one_bytes(rr.ONE, 5) and rr.hub_bytes(438) == rr.H1_BYTES
    assert rr.define(950) == ("ROUTE_REDUCE", "950") and rr.one_bytes(950, 1) == 0
    assert rr.one_bytes(950, 5) == rr.one_bytes(rr.ONE, 5) + rr.ONE_PAGE
    assert [rr.two_from(n) for n in (2, 3, 4, 5)] == [1, 2, 2, 3]
    for bad in (0, 40, 64, 94, 128, 256, 352, 512, 544, 1024):
        with pytest.raises(ValueError):
            rr.define(bad)
    nocs = [(5, 11), (6, 2), (7, 2)]
    assert [rr.turn_args(rr.TURN | rr.W2, r, nocs) for r in range(3)] == [[6, 2, 3], [7, 2, 3], [5, 11, 3]]
    assert rr.turn_args(rr.ALL & ~rr.TURN, 0, nocs) == [] and rr.hub_bytes(rr.H1) == rr.H1_BYTES == 5120 and rr.hub_bytes(rr.ALL & ~rr.H1) == 0
    assert [rr.turn_args(rr.ONE | rr.H1, r, nocs) for r in range(3)] == [[5, 11, 6, 2, 7, 2]] * 3 and rr.hub_bytes(rr.ONE) == 0
    assert [rr.one_bytes(rr.ONE, n) for n in (1, 2, 3, 5)] == [0, 24576, 49152, 98304] and rr.one_bytes(rr.ALL, 5) == 0
    assert rr.ONE_SLOT == 4 * 3072 and rr.one_bytes(rr.ONE, 5) % rr.ONE_PAGE == 0
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    monkeypatch.setattr(fp, "cb_descriptor", lambda *a: a)
    assert rr.hub_cbs(rr.ONE | rr.H1, 5, "hubs") == [(18, ttnn.bfloat16, 2048, 48, "hubs")]
    assert rr.hub_cbs(rr.ALL, 5, "hubs") == [] and rr.hub_cbs(rr.ONE, 1, "hubs") == []
    assert rr.hub_cbs(950, 5, "hubs") == [(18, ttnn.bfloat16, 2048, 49, "hubs")] and rr.hub_cbs(950, 2, "hubs")[0][3] == 13
    with pytest.raises(ValueError):
        rr.named(1)
    n = rr.named(5)["ncrisc"]
    assert n["rr_row_bytes"] == rr.ACT_BYTES and (rr.ACT_GO + n["rr_ids_from_go"]) % 2**32 == rr.ACT_IDS
    base = {"ncrisc": {"rows": 3}, "trisc": {"rows": 3}}
    out = rr.add_named(base, 3)
    assert base == {"ncrisc": {"rows": 3}, "trisc": {"rows": 3}} and out["ncrisc"] == {"rows": 3, **rr.named(3)["ncrisc"]}


@pytest.mark.parametrize("payload", [4096, 8192])
def test_route_reduce_x4_slices(payload):
    """RR_X4: on each chip the fabric core's two RISCs send every other chip exactly its own quarter of the row's X4 partial
    (the quarter the hub sums, route_hub.hpp's rank * 2560), each in one packet, whose increment is the whole payload's packets:
    each hub's arrival count for an X4 is the one-row hub's ((RING - 1) x packets)."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

    rh = (BLOCKS / "route_hub.hpp").read_text()
    assert "fpu_sum4(base + X4_OFF + par * 4 * X4_STRIDE + rank * 2560, X4_STRIDE, 0);" in rh
    ring, x4 = 4, fl.SIZES["X4_BYTES"]
    slice_ = x4 // 4
    assert slice_ == 2560 and slice_ <= payload
    packets = -(-x4 // payload)
    fab = _code(BLOCKS / "route_fabric.hpp")
    assert "(rank + hops) * slice" in fab and "(rank - hops) * slice" in fab and "packets, true}" in fab
    got = {c: [] for c in range(ring)}
    for rank in range(ring):
        for fwd in (True, False):
            span = ring - 1 - rank if fwd else rank  # LineSender: BRISC forward to the ranks above, NCRISC backward to those below
            for hops in range(1, span + 1):
                peer = rank + hops if fwd else rank - hops
                off = peer * slice_
                got[peer].append((rank, off, slice_, packets))
    for c in range(ring):
        assert sorted(r for r, *_ in got[c]) == [r for r in range(ring) if r != c]
        assert all(off == c * slice_ for _, off, _, _ in got[c])  # each chip gets its own quarter of every other chip's partial
        assert sum(p for *_, p in got[c]) == (ring - 1) * packets


@pytest.mark.parametrize("rows", [2, 3, 5])
def test_route_reduce_w2_order(rows):
    """RR_W2: the compute's columns are rows-major and the writer sends the down projection's outputs in that order (each row's
    two outputs together, its DONE after its last), the same (output, row) pairs as today's columns; the passes of eight
    columns run whole rows before the last row's columns (each column still sums its ten places in order, then the shared
    down)."""

    out2 = 2
    cols = out2 * rows
    today = [(c // rows, c % rows) for c in range(cols)]
    new = [(c % out2, c // out2) for c in range(cols)]
    writer = [(o, r) for r in range(rows) for o in range(out2)]
    assert new == writer and sorted(new) == sorted(today)
    passes = [new[c0 : c0 + 8] for c0 in range(0, cols, 8)]
    assert [sorted({r for _, r in p}) for p in passes] == ([list(range(4)), [4]] if rows == 5 else [list(range(rows))])
    rs = _code(BLOCKS / "route_streamer.hpp")
    assert rs.count("o = W2E ? c % OUT2 : c / R, r = W2E ? c / OUT2 : c % R") == 2
    assert "cb_wait_front(V_CB, (e + 1) * W2_TILES);" in rs


def _turn_events(rh: str) -> list:
    """The BRISC part of RouteHub's run, as the multicast calls in text order: ("mc" | "go" | "solo", the call)."""

    body = rh[rh.index("static FORCE_INLINE void run(Args args) {"):]
    body = body[: body.index("#elif defined(COMPILE_FOR_TRISC)")]
    out = []
    for m in re.finditer(r"\b(mc|mc_go)\(([^;]*)\);", body):
        kind = "go" if m.group(1) == "mc_go" else "mc"
        out.append(("solo" if m.group(2).endswith(", false") else kind, m.group(0)))
    return out


def test_route_reduce_turns_in_the_hub():
    """RR_TURN: an event is a phase's multicasts with their GO.  mc() takes the turn and mc_go() passes it, each only in a
    constexpr branch on the bit; every GO to the streamers' rows (go_addr) closes an event that one or more multicasts opened, and
    the semaphore GOs (the prefetch, the projection) and the launch's last GO open none, so they pass nothing; the union, hub 0's
    alone, is the only call without a turn; turn_args reads the three args after the row's six, and the hub clears its count at
    its end."""

    rh = (BLOCKS / "route_hub.hpp").read_text()
    code = _code(BLOCKS / "route_hub.hpp")
    assert "if constexpr (RR_ON(RR_TURN)) {" in code and code.count("turn_take();") == 1 and code.count("turn_pass();") == 1
    take, give = code.index("turn_take();"), code.index("turn_pass();")
    assert code.rfind("FORCE_INLINE void mc(", 0, take) > code.rfind("FORCE_INLINE void mc_go(", 0, take)  # take: inside mc()
    assert code.rfind("FORCE_INLINE void mc_go(", 0, give) > code.rfind("FORCE_INLINE void mc(", 0, give)  # pass: inside mc_go()
    assert "turn_args(static_cast<uint32_t>(arg_idx) + 6, base);" in code and "pd_store(base + RH_TURN, 0);" in code
    open_ = False
    events = solo = 0
    for kind, call in _turn_events(code):
        if kind == "solo":
            solo += 1
            assert "RH_UOUT" in call or "g0 + PH - 2, false" in call
        elif kind == "mc":
            open_ = True
        else:
            if "go_addr" in call and "go_addr, 0)" not in call:
                assert open_, f"{call}: a GO no multicast opened"
                events += 1
            else:
                assert not open_, f"{call}: a semaphore GO inside an event"
            open_ = False
    assert solo == 2 and events >= 9 and not open_
    # hub r waits for k passes at its k-th event, so the passes of row r - 1 never run ahead of the takes of row r by more than
    # the events in flight; the protocol, modelled: no two hubs multicast at once, and every pass has come by the last take
    rng = random.Random(7)
    for rows in (2, 3, 5):
        ready = [[rng.uniform(0, 3) + 10 * k for k in range(8)] for _ in range(rows)]
        count = [0] * rows
        spans = []
        for k in range(8):
            end_prev = None
            for r in range(rows):
                start = ready[r][k] if r == 0 else max(ready[r][k], end_prev)
                assert r == 0 or count[r] >= k + 1
                end_prev = start + 1.0
                spans.append((start, end_prev))
                if r + 1 < rows:
                    count[r + 1] += 1
        assert all(c == 8 for c in count[1:])
        spans.sort()
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


ONE_EVENTS = [  # RouteHub's events (_turn_events): each GO's value and its multicasts' (bytes, in a loop over the RING chips)
    ("G * s + 1", [("6144", False), ("6144", False), ("3072", True)]), ("g0 + 2 * p + 1", [("8192", False)]), ("g0 + 2 * p + 2", [("640", False)]),
    ("g0 + PH - 4", [("1280", False)]), ("g0 + PH - 3", [("RING * 1280", False), ("1280", True)]), ("g0 + PH - 2", [("64", False)]),
    ("g0 + PH - 1", [("2048", False)]), ("g0 + PH", [("2048", False)]), ("g0 + PH + 1", [("8192", False)]),
    ("g0 + PH + 2", [("640", False)]), # The packed one-row projection and multi-row H1 each send one contiguous vector.
    ("g0 + PH + 3", [("RING * 1280", False), ("RING * 1280", False), ("1280", True)])]


def _one_events(code: str) -> list:
    """RouteHub's events as ONE_EVENTS lists them, from the BRISC part of its run."""

    body = code[code.index("static FORCE_INLINE void run(Args args) {"):]
    body = body[: body.index("#elif defined(COMPILE_FOR_TRISC)")]
    out, cur = [], []
    for m in re.finditer(r"\b(mc|mc_go)\(([^;]*)\);", body):
        args = m.group(2)
        if args.endswith(", false"):
            continue
        if m.group(1) == "mc":
            line = body.rfind("\n", 0, m.start())
            cur.append((args.split(", ")[-1], "for (uint32_t c = 0; c < RING; ++c)" in body[body.rfind("\n", 0, line - 1):line]))
        else:
            if cur:
                out.append((args.split(", ")[-1], cur))
            cur = []
    return out


def test_route_reduce_one_in_the_hub():
    """RR_ONE: hub 0 multicasts every row's events.  mc() hands hub r's bytes to its slot on hub 0 (one_mc), mc_go() raises
    hub r's count there instead of its GO (one_signal) and on hub 0 then multicasts the other rows' parts (one_rows), each only
    in a constexpr branch on the bit; one_rows' own calls take no turn (no recursion).  Every event fits a slot (ONE_EVENTS: the
    largest, PRE's, is four 3072-byte parts; h's two calls are H1's and the four chips' alternatives), the words sit in the row
    scratch's free words, a row's activation region is layer.ACT_BYTES, and the hubs' arguments and buffer come from the helper.
    The protocol, modelled: hub r writes a slot only once hub 0 has multicast its event before last, hub 0 multicasts every
    row's event k after that row's count and before any row's event k + 1, and nothing waits on a later event (no deadlock)."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce as rr

    code = _code(BLOCKS / "route_hub.hpp")
    mc, go = code.index("FORCE_INLINE void mc("), code.index("FORCE_INLINE void mc_go(")
    for call, inside in (("if (turn && one_mc(src, dst, bytes)) {", mc), ("if (turn && one_signal()) {", go),
                         ("one_rows(scratch, go_addr, value);", go)):
        at = code.index(call)
        assert code.count(call) == 1 and at > inside and "RR_ON(RR_ONE)" in code[code.rfind("if constexpr", 0, at):at], call
    assert code.index("if (turn && one_signal()) {") < code.index("noc_async_writes_flushed();", go)  # before hub r's GO
    assert code.index("one_rows(scratch, go_addr, value);") > code.index("noc_semaphore_set_multicast", go)  # after hub 0's own
    rows_fn = code[code.index("static void __attribute__((noinline)) one_rows("):]
    rows_fn = rows_fn[: rows_fn.index("\n}\n")]
    assert "mc(src, rh_one.dst[i] + shift, rh_one.bytes[i], false);" in rows_fn and "mc_go(scratch, go_addr + shift, value, false);" in rows_fn
    assert "pd_wait_ge(rh_one.base + RH_ONE_CNT + 4 * (r - 1), rh_one.events);" in rows_fn
    assert rows_fn.index("mc_go(") < rows_fn.index("noc_semaphore_inc(rh_one.hub[r] | static_cast<uint64_t>(rh_one.base + RH_ONE_FREE), 1);")
    assert "pd_wait_ge(rh_one.base + RH_ONE_FREE, rh_one.events - 2);" in code and "(2 * (row - 1) + (event & 1)) * ONE_SLOT" in code
    assert "one_args(static_cast<uint32_t>(arg_idx) + 6, base, CT::rows);" in code and "one_end();" in code
    assert "constexpr uint32_t RH_ONE_CNT = RH_ROWS + 36, RH_ONE_FREE = RH_ROWS + 52;" in code
    assert ("constexpr uint32_t RH_ROWS = STAGE_OFF + 100 * 64, RH_DESC = RH_ROWS, RH_IDS = RH_ROWS + 16, RH_TURN = RH_ROWS + 32, "
            "RH_UIN = RH_ROWS + 64;") in code and "RH_UOUT = RH_UIN + 64 * MR_MAX_ROWS" in code
    assert "constexpr uint32_t RH_ACT_BYTES = ACT_GO + 64;" in code and fl.ACT["ACT_GO"] + 64 == fl.ACT_BYTES
    assert f"constexpr uint32_t ONE_SLOT = {rr.ONE_SLOT}, ONE_PIECES = 4;" in code
    assert 32 + 4 <= 36 and 36 + 4 * (5 - 1) <= 52 and 52 + 4 <= 64  # RH_TURN's word, the counts, the free count, RH_UIN
    assert _one_events(code) == ONE_EVENTS
    ring = 4
    assert 2 * 6144 == ring * 3072 <= rr.ONE_SLOT
    for _, calls in ONE_EVENTS:  # every call alone (h's two are alternatives) fits a slot in at most ONE_PIECES pieces
        for size, looped in calls:
            n = ring if looped else 1
            assert n <= 4 and n * eval(size, {"RING": ring}) <= rr.ONE_SLOT
    for name in ("route_rows_probe.py", "route_rows_hubs.py"):
        assert "route_reduce.hub_cbs(reduce, R, hub_set)" in (HERE / "b1/probes" / name).read_text()
    rng = random.Random(11)
    for rows in (2, 3, 5):
        K = 9
        issued = {}  # (row, event) -> when hub 0 has multicast it (its GO flushed, the slot read)
        for k in range(K):
            ready = [issued.get((r, k - 1), 0.0) + rng.uniform(0.5, 4.0) for r in range(rows)]  # the row's DONE wait, the hub's work
            ready[0] = max(ready[0], issued.get((rows - 1, k - 1), 0.0))  # hub 0 ran every row's event k - 1 first
            written = {}
            for r in range(1, rows):
                start = max(ready[r], issued.get((r, k - 2), 0.0))  # FREE >= events - 2: the slot's last event is out
                assert k < 2 or issued[(r, k - 2)] <= start
                written[r] = start + 0.5  # flushed, then the count
            t = ready[0] + 1.0
            issued[(0, k)] = t
            for r in range(1, rows):
                t = max(t, written[r]) + 1.0
                issued[(r, k)] = t
            assert all(issued[(r, k)] > issued.get((rows - 1, k - 1), 0.0) for r in range(rows))
        assert len(issued) == rows * K


def test_route_reduce_group_in_the_hub():
    """RR_GROUP (with RR_ONE): one_rows hands the event to one_group behind the bit.  A pass takes every row whose count has
    reached the event, multicasts those rows' bytes without a turn, flushes once, then sends their GOs from the scratch word as
    it stands (no store: hub 0's own GO left the event's value there) and their free counts.  So each GO is programmed after the
    bytes it guards have left, on the other command buffer, and a slot is freed only after its bytes have left.  Hub 0's own GO
    of an open event skips mc_go's last flush; every store to the scratch word still follows mc_go's first."""

    code = _code(BLOCKS / "route_hub.hpp")
    rows_fn = code[code.index("static void __attribute__((noinline)) one_rows("):]
    rows_fn = rows_fn[: rows_fn.index("\n}\n")]
    at = rows_fn.index("one_group(scratch, go_addr);")
    assert "RR_ON(RR_GROUP)" in rows_fn[rows_fn.rfind("if constexpr", 0, at):at] and rows_fn.index("rh_one.open = false;") < at
    group = code[code.index("static void __attribute__((noinline)) one_group("):]
    group = group[: group.index("\n}\n")]
    order = [group.index(s) for s in ("static_cast<int32_t>(count - rh_one.events) >= 0", "mc(src, rh_one.dst[i] + shift, rh_one.bytes[i], false);",
                                       "noc_async_writes_flushed();", "one_go(scratch, go_addr + r * RH_ACT_BYTES);",
                                       "noc_semaphore_inc(rh_one.hub[r] | static_cast<uint64_t>(rh_one.base + RH_ONE_FREE), 1);",
                                       "left &= ~ready;")]
    assert order == sorted(order) and group.count("noc_async_writes_flushed();") == 1
    assert "pd_store" not in group and "mc_go(" not in group
    go = code[code.index("FORCE_INLINE void one_go("):]
    go = go[: go.index("\n}\n")]
    assert "noc_semaphore_set_multicast(scratch, to, get_arg_val<uint32_t>(a + 4));" in go and "flushed" not in go and "pd_store" not in go
    own = code[code.index("FORCE_INLINE void mc_go("):]
    own = own[: own.index("\n}\n")]
    skip = own.index("if (!(turn && rh_one.open && rh_row == 0 && rh_one.rows > 1)) {")
    assert own.index("pd_store(scratch, value);") < own.rindex("noc_semaphore_set_multicast(scratch") < skip
    assert "RR_ON(RR_GROUP)" in own[own.rfind("if constexpr", 0, skip):skip] and skip < own.index("one_rows(scratch, go_addr, value);")
    assert own[skip:].index("noc_async_writes_flushed();") < own[skip:].index("} else {") < own[skip:].index("one_rows(")
    assert own.index("noc_async_writes_flushed();") < own.index("pd_store(scratch, value);")  # the bytes leave before the GO


def test_route_reduce_join_and_link_in_the_hub():
    """RR_JOIN and RR_LINK (with RR_ONE; b1/REDUCE.md 22).  JOIN: hub 0's one_mc joins a piece to the one before, behind the bit,
    when its destination continues it; hub r writes an event's pieces side by side in its slot, so a joined piece is contiguous
    at both ends, and PRE's four parts become one 12,288-byte piece (one packet).  LINK: one_rows hands a row to one_link behind
    the bit; for each rectangle the row's bytes go linked, then a flush, then the GO from the scratch word, unlinked and with no
    store; after the last rectangle a flush; then one_rows raises the row's free count."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce as rr

    code = _code(BLOCKS / "route_hub.hpp")
    one_mc = code[code.index("static bool __attribute__((noinline)) one_mc("):]
    one_mc = one_mc[: one_mc.index("\n}\n")]
    at = one_mc.index("rh_one.bytes[rh_one.n - 1] += bytes;")
    assert "RR_ON(RR_JOIN)" in one_mc[one_mc.rfind("if constexpr", 0, at):at]
    assert "if (rh_one.n != 0 && rh_one.dst[rh_one.n - 1] + rh_one.bytes[rh_one.n - 1] == dst) {" in one_mc
    assert one_mc.index("if (rh_row == 0) {") < at < one_mc.index("rh_one.dst[rh_one.n] = dst;") and "rh_one.off += bytes;" in one_mc

    def record(pieces, join):  # hub 0's record of an event's pieces (destination, bytes), as one_mc keeps it
        out = []
        for d, b in pieces:
            if join and out and out[-1][0] + out[-1][1] == d:
                out[-1] = (out[-1][0], out[-1][1] + b)
            else:
                out.append((d, b))
        return out

    pre = [(c * 3072, 3072) for c in range(4)]
    assert record(pre, True) == [(0, rr.ONE_SLOT)] and record(pre, False) == pre and rr.ONE_SLOT <= 16384
    assert record([(12288 + c * 1280, 1280) for c in range(4)], True) == [(12288, 5120)]
    assert record([(0, 64), (128, 64)], True) == [(0, 64), (128, 64)]
    rows_fn = code[code.index("static void __attribute__((noinline)) one_rows("):]
    rows_fn = rows_fn[: rows_fn.index("\n}\n")]
    at = rows_fn.index("one_link(scratch, go_addr + shift, src, shift);")
    assert "RR_ON(RR_LINK)" in rows_fn[rows_fn.rfind("if constexpr", 0, at):at]
    assert at < rows_fn.index("} else {") < rows_fn.index("mc_go(scratch, go_addr + shift, value, false);")
    assert rows_fn.index("mc_go(scratch, go_addr + shift, value, false);") < rows_fn.index("noc_semaphore_inc(rh_one.hub[r]")
    link = code[code.index("static void __attribute__((noinline)) one_link("):]
    link = link[: link.index("\n}\n")]
    order = [link.index(s) for s in ("for (uint32_t k = 0; k < n_rects; ++k) {",
                                     "noc_async_write_multicast_loopback_src(src, to, rh_one.bytes[i], dests, true);",
                                     "noc_async_write_multicast(src, to, rh_one.bytes[i], dests, true);",
                                     "noc_async_writes_flushed();",
                                     "noc_semaphore_set_multicast_loopback_src(scratch, to, dests);",
                                     "noc_semaphore_set_multicast(scratch, to, dests);")]
    assert order == sorted(order) and link.count("noc_async_writes_flushed();") == 2 and "pd_store" not in link
    assert link.rindex("noc_async_writes_flushed();") > link.rindex("noc_semaphore_set_multicast(scratch, to, dests);")
    assert "linked" not in link and link.count(", true);") == 2  # the bytes alone go linked; the GO ends the chain


def test_route_reduce_two_in_the_hub():
    """RR_TWO (with RR_ONE and RR_LINK; b1/REDUCE.md 26): hub 0's NCRISC sends rows two_from(R) .. R - 1's parts on NoC 0.
    The code: at an event's GO, behind the bit and before hub 0's own flush and GO, the BRISC posts the event (two_signal, one
    call a GO site: hub r >= 1's one_signal, else on hub 0 two_post: it waits until the NCRISC has served the event before
    last, writes the descriptor of the event's parity, then the posted count); one_rows' BRISC rows end at two_from(R) only with the bit; the NCRISC's serve (two_serve) copies the GO value to its
    own scratch word, then for each of its rows waits for the row's count, sends the bytes linked, a flush, the GO, and after
    the last rectangle a flush and the row's free count, then its served count, with the arguments' NoC-1 corners swapped to
    NoC 0's; its waits for its own words serve the posted events (two_wait reads the word first), it serves until the BRISC's
    stop after its last exchange, then its barriers and its exit (two_finish); the BRISC stops it before one_end.  The words
    sit in the row scratch's free words and the descriptors in the staging buffer's extra page.  The protocol, modelled over
    random interleavings: every row gets every event's GO once, in order, after its hub wrote the event's slot, and always
    from the same RISC; the NCRISC never reads a descriptor the BRISC has overwritten; nothing waits forever; and a wait of
    the NCRISC's returns only after it served every event the BRISC posted before it raised the word.  Without the BRISC's
    wait for the served count, the model finds an overwritten descriptor."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce as rr
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    code = _code(BLOCKS / "route_hub.hpp")

    def fn(sig):
        out = code[code.index(sig):]
        return out[: out.index("\n}\n")]

    go = fn("FORCE_INLINE void mc_go(uint32_t scratch")
    at = go.index("if (turn && two_signal(go_addr, value)) {")  # one call a GO site with the bit, one_signal's without it
    assert go.count("two_signal(") == 1 and go[go.rfind("if constexpr", 0, at):at].startswith("if constexpr (RR_ON(RR_TWO)) {")
    assert go.index("} else if constexpr (RR_ON(RR_ONE)) {", at) < go.index("if (turn && one_signal()) {", at)
    assert at < go.index("noc_async_writes_flushed();") < go.index("pd_store(scratch, value);")  # before hub 0's own GO
    sig = fn("static bool __attribute__((noinline)) two_signal(")
    o = [sig.index(x) for x in ("if (one_signal()) {", "return true;", "if (rh_one.open && rh_row == 0 && rh_one.rows > 1) {",
                                "two_post(go_addr, value);", "return false;")]
    assert o == sorted(o) and code.count("two_post(go_addr, value);") == 1
    post = fn("static void __attribute__((noinline)) two_post(")
    o = [post.index(x) for x in ("if (e > 2) {", "pd_wait_ge(rh_one.base + RH_TWO_DONE, e - 2);", "pd_store(d, rh_one.n);",
                                 "pd_store(d + 4, value);", "pd_store(d + 8, go_addr);",
                                 "pd_store(d + 12 + 4 * ONE_PIECES + 4 * i, rh_one.bytes[i]);", "pd_store(rh_one.base + RH_TWO_POST, e);")]
    assert o == sorted(o) and "TWO_DESC_BYTES * (e & 1)" in post
    end = fn("FORCE_INLINE uint32_t one_rows_end()")
    assert "if constexpr (RR_ON(RR_TWO)) {" in end and "return two_from(rh_one.rows);" in end
    assert end.rstrip().endswith("return rh_one.rows;")
    assert "for (uint32_t r = 1; r < one_rows_end(); ++r) {" in fn("static void __attribute__((noinline)) one_rows(")
    serve = fn("static void __attribute__((noinline)) two_serve(")
    o = [serve.index(x) for x in ("pd_store(scratch, pd_load(d + 4));",
                                  "for (uint32_t r = two_from(rh_one.rows); r < rh_one.rows; ++r) {",
                                  "pd_wait_ge(rh_one.base + RH_ONE_CNT + 4 * (r - 1), e);", "uint32_t src = one_slot(r, e);",
                                  "noc_async_write_multicast(src, to, bytes[i], dests, true);", "noc_async_writes_flushed();",
                                  "noc_semaphore_set_multicast(scratch, to, dests);",
                                  "noc_semaphore_inc(rh_one.hub[r] | static_cast<uint64_t>(rh_one.base + RH_ONE_FREE), 1);",
                                  "pd_store(rh_one.base + RH_TWO_DONE, e);")]
    assert o == sorted(o) and serve.count("noc_async_writes_flushed();") == 2 and serve.count(", true);") == 2
    assert serve.rindex("noc_async_writes_flushed();") > serve.rindex("noc_semaphore_set_multicast(scratch, to, dests);")
    assert "x0 = get_arg_val<uint32_t>(a + 2), y0 = get_arg_val<uint32_t>(a + 3), x1 = get_arg_val<uint32_t>(a);" in serve
    assert "y1 = get_arg_val<uint32_t>(a + 1), dests = get_arg_val<uint32_t>(a + 4);" in serve
    a = fp.multicast_corners(1, 2, 13, 11, noc=fp.WRITER_NOC)  # the arguments' order; the NCRISC swaps it to NoC 0's
    assert (a[2], a[3], a[0], a[1]) == fp.multicast_corners(1, 2, 13, 11, noc=fp.READER_NOC) and fp.READER_NOC == 0
    wait = fn("static void __attribute__((noinline)) two_wait(")
    assert wait.index("pd_load(addr)") < wait.index("pd_load(rh_one.base + RH_TWO_POST)") < wait.index("two_serve(rh_two.served + 1);")
    fin = fn("static void __attribute__((noinline)) two_finish(")
    o = [fin.index(x) for x in ("noc_async_write_barrier();", "noc_async_atomic_barrier();",
                                "pd_store(rh_one.base + RH_TWO_DONE, TWO_EXIT);")]
    assert o == sorted(o)
    stop = fn("static void __attribute__((noinline)) two_stop(")
    o = [stop.index(x) for x in ("pd_store(rh_one.base + RH_TWO_POST, rh_one.events | TWO_STOP);", "!= TWO_EXIT",
                                 "pd_store(rh_one.base + RH_TWO_POST, 0);", "pd_store(rh_one.base + RH_TWO_DONE, 0);")]
    assert o == sorted(o) and "if (rh_row != 0 || rh_one.rows < 2) {" in stop
    at = code.index("two_stop();")
    assert code.count("two_stop();") == 1 and "RR_ON(RR_TWO)" in code[code.rfind("if constexpr", 0, at):at]
    assert code.index("one_end();") > at
    for call, old in (("two_args(args.base + 13, args[12]);", None), ("two_wait(base + 32, s + 1);", "pd_wait_ge(base + 32, s + 1);"),
                      ("two_wait(nc_flag, x + 1);", "pd_wait_ge(nc_flag, x + 1);"), ("two_finish();", None)):
        at = code.index(call)
        guard = code[code.rfind("if constexpr", 0, at):at]
        assert code.count(call) == 1 and guard.startswith("if constexpr (CT::rows > 1 && RR_ON(RR_TWO)) {"), call
        if old:  # the switch off: today's wait, in the else branch
            assert code[at:].split("} else {", 1)[1].lstrip().startswith(old), call
    o = [code.index(x) for x in ("two_args(args.base + 13, args[12]);", "two_wait(base + 32, s + 1);", "two_wait(nc_flag, x + 1);",
                                 "two_finish();")]
    assert o == sorted(o)  # the NCRISC's rectangles, its waits in the steps' loop, then the launch's last events
    assert "constexpr uint32_t RH_TWO_POST = RH_ROWS + 56, RH_TWO_DONE = RH_ROWS + 60;" in code and 52 + 4 <= 56 and 60 + 4 <= 64
    assert "constexpr uint32_t TWO_DESC = 64, TWO_DESC_BYTES = 64;" in code and 64 + 2 * 64 <= rr.ONE_PAGE and 12 + 8 * 4 <= 64
    assert "return rh_one.stage + 2 * (rh_one.rows - 1) * ONE_SLOT;" in fn("FORCE_INLINE uint32_t two_box()")
    assert "return rows - rows / 2;" in fn("FORCE_INLINE uint32_t two_from(uint32_t rows)")
    probe = _load_probe("gdn_rows_launch_probe")
    cli = probe.Form("rows", 4, fused=True, lean_gates=True, sender_gates=True)
    got = probe.parse_builds("tile+x4+w2+h1+one+join+link+rect,tile+x4+w2+h1+one+join+link+two+rect", cli, 5)
    assert [(m, o) for _, _, _, m, o in got] == [(438, probe.Opts(rect=True)), (950, probe.Opts(rect=True))]
    for bad in ("tile+x4+w2+h1+one+two", "tile+x4+w2+h1+one+group+two"):
        with pytest.raises(ValueError):
            probe.parse_builds(f"tile+x4+w2+h1+one,{bad}", cli, 5)

    def run(rows, events, rng, guard=True, coupled=False, slow=1.0):
        """One random interleaving of hub 0's BRISC and NCRISC and hubs 1 .. R - 1 -> every row's GOs (event, sender) in
        order; None if every RISC still running waits (a hang).  A hub's event e needs its row's GO of event e - 1 (with
        coupled, every row's), the BRISC raises a word of the NCRISC's after each of its events, and the NCRISC waits for four
        of them, then serves until the stop.  The last hub runs ``slow`` times as often as the others."""
        k = rr.two_from(rows)
        st = {"post": 0, "stop": False, "done": 0, "exit": False, "served": 0, "word": 0}
        cnt, free, slot, desc, raised = [0] * rows, [0] * rows, {}, {}, {}
        got = [[] for _ in range(rows)]

        def before(r, e):
            return all(len(g) >= e - 1 for g in got) if coupled else len(got[r]) >= e - 1

        def hub(r):
            for e in range(1, events + 1):
                yield lambda: before(r, e) and (e <= 2 or free[r] >= e - 2)
                slot[(r, e & 1)] = e  # then the flush and the count
                yield lambda: True
                cnt[r] += 1

        def brisc():
            for e in range(1, events + 1):
                yield lambda: before(0, e)
                if guard and e > 2:
                    yield lambda: st["done"] >= e - 2
                desc[e & 1] = e
                st["post"] = e
                got[0].append((e, "b"))  # hub 0's own GO
                for r in range(1, k):
                    yield lambda: cnt[r] >= e
                    assert slot[(r, e & 1)] == e
                    got[r].append((e, "b"))
                    free[r] += 1
                raised[e] = st["post"]
                st["word"] = e
            st["stop"] = True
            yield lambda: st["exit"]
            st["post"] = st["done"] = 0

        def serve(e):
            assert desc[e & 1] == e, "an overwritten descriptor"
            for r in range(k, rows):
                yield lambda: cnt[r] >= e
                assert slot[(r, e & 1)] == e
                got[r].append((e, "n"))
                free[r] += 1
            st["served"] = st["done"] = e

        def ncrisc():
            for w in sorted(rng.sample(range(1, events + 1), 4)):
                while True:
                    ready = st["word"] >= w
                    yield lambda: True  # the word, then the posted count
                    if st["post"] != st["served"]:
                        yield from serve(st["served"] + 1)
                    elif ready:
                        break
                    else:
                        yield lambda: st["word"] >= w or st["post"] != st["served"]
                assert st["served"] >= raised[w]  # every event posted before the word was raised
                yield lambda: True  # its own work (rank_part)
            while True:
                posted, stop = st["post"], st["stop"]  # one word
                if posted != st["served"]:
                    yield from serve(st["served"] + 1)
                elif stop:
                    break
                else:
                    yield lambda: st["post"] != st["served"] or st["stop"]
            st["exit"] = True

        procs = [brisc(), ncrisc()] + [hub(r) for r in range(1, rows)]
        waits, live = [lambda: True] * len(procs), list(range(len(procs)))
        while live:
            ready = [i for i in live if waits[i]()]
            if not ready:
                return None
            i = rng.choices(ready, [slow if i == len(procs) - 1 else 1.0 for i in ready])[0]
            try:
                waits[i] = next(procs[i])
            except StopIteration:
                live.remove(i)
        assert st["post"] == st["done"] == 0
        return got

    rng = random.Random(26)
    for rows in (2, 3, 5):
        want = [[(e, "b" if r < rr.two_from(rows) else "n") for e in range(1, 11)] for r in range(rows)]
        for _ in range(100):
            assert run(rows, 10, rng) == want
            assert run(rows, 10, rng, coupled=True) == want
            assert run(rows, 10, rng, slow=0.05) == want
    faults = 0
    for _ in range(20):
        try:
            run(5, 10, rng, guard=False, slow=0.05)
        except AssertionError as e:
            faults += str(e).startswith("an overwritten descriptor")  # pytest adds the comparison after it
    assert faults > 0



def _ring_builds():
    spec = importlib.util.spec_from_file_location("ring_builds", HERE / "b1/probes/ring_builds.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_config_ring_counts_as_tt_metal(tmp_path):
    """b1/config_ring.py's count of a program's kernel-config ring, as tt-metal's finalize_program_offsets lays it out: each
    part the largest any kernel group needs (the runtime arguments a kernel the most any of its group's cores has, every part
    aligned to 16), so two groups' largest parts add up; the semaphores 16 bytes an id to the highest, the buffers 16 bytes a
    local index to the highest; a binary's loadable bytes are its ELF's PT_LOAD contents.  The five-row program of the kept build
    with two and the finer stamps, from its mock binaries (30,088 + 4,044 + 15,388 + 12,276 + 9,660 bytes) and its mock count's
    other parts (runtime arguments 432, semaphores to id 15, buffers to index 31), is 72,688 bytes: the chips refused it at
    72,672 (b1/REDUCE.md 26)."""

    import struct

    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import config_ring as cr

    hub = frozenset({(5, 9), (6, 0)})
    st = frozenset({(0, 0), (1, 0)})
    ks = [cr.Kernel("hub.ncrisc", hub, {(5, 9): 54, (6, 0): 50}, 0, (4044,)), cr.Kernel("hub.brisc", hub, {(5, 9): 54}, 0, (30088,)),
          cr.Kernel("hub.trisc", hub, {}, 0, (15388, 12276, 9660)), cr.Kernel("st.brisc", st, {(0, 0): 200}, 3, (5000,))]
    r = cr.ring(ks, [0, 9, 15], [0, 31])
    assert cr.groups(ks) == {(0, 1, 2): hub, (3,): st}
    assert (r["args"], r["args_by"]) == (800, ("st.brisc",))  # the streamers' 200 words, not the hubs' 108
    assert (r["code"], r["code_by"]) == (71488, ("hub.ncrisc", "hub.brisc", "hub.trisc"))  # each binary aligned to 16
    assert (r["common"], r["sems"], r["cbs"]) == (16, 256, 512)
    assert r["total"] == 800 + 16 + 256 + 512 + 71488
    ks[3] = cr.Kernel("st.brisc", st, {(0, 0): 20}, 0, (5000,))
    assert cr.ring(ks, [0, 9, 15], [0, 31])["total"] == 432 + 256 + 512 + 71488 == 72688
    assert cr.RING_BYTES == 70656 and "DOES NOT FIT, 2032 B over" in cr.line(cr.ring(ks, [0, 9, 15], [0, 31]))
    # an ELF's loadable bytes: two PT_LOAD segments (10 bytes, word-rounded to 12, and 8) and a note
    ph = [(1, 0, 0, 0, 10), (4, 0, 0, 0, 100), (1, 0, 0, 0, 8)]
    elf = bytearray(52 + 32 * len(ph))
    elf[:6] = b"\x7fELF\x01\x01"
    struct.pack_into("<I", elf, 28, 52)
    struct.pack_into("<HH", elf, 42, 32, len(ph))
    for k, p in enumerate(ph):
        struct.pack_into("<IIIII", elf, 52 + 32 * k, *p)
    path = tmp_path / "x.elf"
    path.write_bytes(bytes(elf))
    assert cr.packed_bytes(str(path)) == 20


def test_route_hub_builds_fit_at_five_rows():
    """Every route hub build gdn_rows_launch_probe can make at five rows fits the 70,656-byte kernel-config buffer, or the probe
    refuses it (b1/REDUCE.md 26).  The table is b1/probes/ring_builds.py's mock builds (ring5.json): the ROUTE_REDUCE bits the
    route hub reads, in every combination route_reduce.parse takes, with and without the finer stamps and the rebased layout,
    each with the kept build's other switches; and the head forms and the rows program's options at the largest of them.  The
    route hub is every build's largest kernel group, by code and by runtime arguments, so another head form or option changes
    the ring by its own kernels' parts at most, which the forms' builds bound.  The probe refuses fine with two (their hub is
    over the buffer), and so does gdn_rows/op.py's ``program``.  The table is for the route hub's sources as they stand (their
    md5 sums): a change to them needs ring_builds.py run again."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import config_ring as cr
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce as rr
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop

    rb = _ring_builds()
    table = json.loads((HERE / "b1/probes/ring5.json").read_text())
    assert table["rows"] == rb.ROWS == 5
    assert table["sources"] == rb.sources(), "the route hub's sources changed since ring5.json: run b1/probes/ring_builds.py again"
    # the table's builds are every combination of what reaches the route hub's code
    hub = _code(BLOCKS / "route_hub.hpp") + _code(BLOCKS / "route_reduce.hpp")
    read = set(re.findall(r"RR_ON\(RR_([A-Z0-9]+)", hub))
    assert read == {"UNION", "X4", "TURN", "H1", "ONE", "GROUP", "JOIN", "LINK", "TWO"} and "W2" not in read
    issuers = set()
    for m in range(rr.BITS + 1):
        try:
            rr.parse(str(m))
        except ValueError:
            continue
        issuers.add(m & (rr.TURN | rr.ONE | rr.GROUP | rr.JOIN | rr.LINK | rr.TWO))
    assert issuers == {rr.parse(i.replace("+", ",")) if i else 0 for i in rb.ISSUERS}
    probe = _load_probe("gdn_rows_launch_probe")
    form = probe.form_of("rows", 4, {"fused": True, "lean_gates": True, "sender_gates": True, "ring": True})
    builds = rb.hub_builds()
    assert len(builds) == 320 and sum(1 for _, fine, two in builds if fine and two) == 32
    rings = table["rings"]
    base = {at: rings[f"{rb.BASE}+{at}"] for at in rb.FORMS_AT}
    worst = {at: max(rings[f"{f}+{at}"]["total"] - base[at]["total"] for f in rb.FORMS) for at in rb.FORMS_AT}
    for name, fine, two in builds:
        if fine and two:
            with pytest.raises(ValueError, match="kernel-config buffer"):
                probe.parse_builds(f"{name},s4", form, 5)
            assert rop.fine_refused(rr.parse(",".join(t for t in name.split("+") if t in rr.NAMES)))
            continue
        probe.parse_builds(f"{name},s4", form, 5)
        r = rings[name]
        assert r["code_by"][0].startswith("route_hub_kernel") and r["args_by"][0].startswith("route_hub_kernel"), name
        assert not r["bounded"] and max(r["chips"]) == r["total"]
        # this hub build with the head form or option that adds the most at the nearest measured hub build
        extra = max(worst[at] for at in rb.FORMS_AT if ("two" in at.split("+")) == two)
        assert r["total"] + max(extra, 0) <= cr.RING_BYTES, (name, r["total"], extra)
    for at in rb.FORMS_AT:
        for f in rb.FORMS:
            r = rings[f"{f}+{at}"]
            assert r["code"] == base[at]["code"] and r["code_by"] == base[at]["code_by"], f  # the route hub's code is the same
            assert r["total"] <= cr.RING_BYTES, f
    assert max(r["total"] for r in rings.values()) <= cr.RING_BYTES
    assert not rop.fine_refused(rr.parse("x4,w2,h1,one,join,link")) and rop.fine_refused(rr.parse("x4,w2,h1,one,join,link,two"))


def test_gdn_rows_one_rect():
    """program(one_rect=True) (b1/REDUCE.md 22): the route hubs' one multicast rectangle is the bounding rectangle of geo.rects'
    column runs, with their cores and the loopback flag set.  The runs must span the same rows, share no column and leave
    between them only Blackhole's columns without Tensix cores (8 and 9).  A row hub's args get the one rectangle in the writer
    NoC's corner order, the loopback flag for a hub inside it, and every arg after the rectangles unchanged; program wires it
    only at rows > 1; and the probe's rect token, flag and label reach program and the multicast line."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    rects = [(1, 2, 7, 11, 70, 0), (10, 2, 13, 11, 40, 1)]
    assert rop.one_rect(rects) == (1, 2, 13, 11, 110, 1) and rop.one_rect(rects[:1]) == (1, 2, 7, 11, 70, 1)
    assert rop.hub_rects(rects) == rects and rop.hub_rects(rects, True) == [(1, 2, 13, 11, 110, 1)]
    for bad in ([(1, 2, 7, 11, 70, 0), (10, 3, 13, 11, 36, 1)],  # other rows
                [(1, 2, 4, 11, 40, 0), (10, 2, 13, 11, 40, 1)],  # columns 5 to 9 between them
                [(1, 2, 7, 11, 70, 0), (7, 2, 13, 11, 70, 1)],  # a shared column
                [(1, 2, 7, 11, 69, 0), (10, 2, 13, 11, 40, 1)]):  # cores that are not columns times rows
        with pytest.raises(RuntimeError):
            rop.one_rect(bad)
    with pytest.raises(ValueError):
        rop.one_rect([])
    corners = [v for x0, y0, x1, y1, d, lp in rects for v in (*fp.multicast_corners(x0, y0, x1, y1, noc=fp.WRITER_NOC), d, lp)]
    dm = list(range(12)) + [2, *corners, 500, 501, 502]
    assert rop.one_rect_args(dm, rects, (12, 5)) == list(range(12)) + [1, *fp.multicast_corners(1, 2, 13, 11, noc=fp.WRITER_NOC), 110, 1,
                                                                        500, 501, 502]
    assert rop.one_rect_args(dm, rects, (15, 5))[18] == 0  # a hub outside it: no loopback
    for args, rs in ((dm, rects[:1]), (dm[:17] + [41] + dm[18:], rects)):
        with pytest.raises(RuntimeError):
            rop.one_rect_args(args, rs, (12, 5))
    src = (HERE / "b1/fused_ops/gdn_rows/op.py").read_text()
    assert "                if one_rect:  # one multicast rectangle over the same cores\n                    dm = one_rect_args(dm, geo.rects, hub_nocs[k])\n" in src
    assert "or rebase or one_rect):" in src
    probe = _load_probe("gdn_rows_launch_probe")
    cli = probe.Form("rows", 4, fused=True, lean_gates=True, sender_gates=True)
    got = probe.parse_builds("tile+x4+w2+h1+one,tile+x4+w2+h1+one+join+link+rect", cli, 5)
    assert [(m, o) for _, _, _, m, o in got] == [(54, probe.Opts()), (438, probe.Opts(rect=True))]
    assert probe.Opts(rect=True).label() == "one multicast rectangle"
    for bad in ("tile+x4+join", "tile+one+group+link"):
        with pytest.raises(ValueError):
            probe.parse_builds(bad, cli, 5)
    psrc = (HERE / "b1/probes/gdn_rows_launch_probe.py").read_text()
    assert "one_rect=opts.rect" in psrc and "rect=a.one_rect" in psrc and "rop.hub_rects(pr.geo.rects, opts_b.rect)" in psrc


def test_one_row_one_rect():
    """OneShot.one_rect (b1/REDUCE.md 23): the one-row route hub's one multicast rectangle, bench.one_rect of geo.rects (the
    rectangle gdn_rows/op.py gives the rows' hubs).  pieces puts the hub's rectangles from hub_rects into its args, with their
    count at arg 12 and every later offset from it; install sets it from the option of the same name, which full.py's --one-rect
    gives and the preset takes; a row hub's args refuse it; both probes take --one-row-rect."""

    import inspect

    from models.demos.blackhole.qwen38_flash_next.persistent import bench, full
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop
    from models.demos.blackhole.qwen38_flash_next.persistent.serving import install
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    rects = [(1, 2, 7, 11, 70, 0), (10, 2, 13, 11, 40, 1)]
    assert rop.one_rect is bench.one_rect and rop.GAP_COLUMNS == bench.GAP_COLUMNS == (8, 9)
    fake = types.SimpleNamespace(geo=types.SimpleNamespace(rects=rects), one_rect=False)
    assert osh.OneShot.hub_rects(fake) == rects
    fake.one_rect = True
    assert osh.OneShot.hub_rects(fake) == [(1, 2, 13, 11, 110, 1)]
    src = inspect.getsource(osh.OneShot)
    assert "        self.one_rect = False\n" in src
    pieces = inspect.getsource(osh.OneShot.pieces)
    assert "hub_rects = self.hub_rects()" in pieces and "for x0, y0, x1, y1, dests, loop in hub_rects:" in pieces
    assert "len(geo.rects)" not in pieces and pieces.count("len(hub_rects)") == 3
    assert install.Options().one_rect is False and install.PRESETS["best"].one_rect is False  # the preset is the lead build
    on = full.parser().parse_args(["--path", "hybrid", "--out", "x", "--one-rect"])
    assert install.Options.from_args(on).one_rect is True
    assert install.Options.from_args(full.parser().parse_args(["--path", "hybrid", "--out", "x"])).one_rect is False
    assert "        one.one_rect = o.one_rect" in inspect.getsource(install.install)
    corners = [v for x0, y0, x1, y1, d, lp in osh.OneShot.hub_rects(fake)
               for v in (*fp.multicast_corners(x0, y0, x1, y1, noc=fp.WRITER_NOC), d, lp)]
    with pytest.raises(RuntimeError, match="OneShot.one_rect"):
        rop.row_hub_args(list(range(12)) + [1, *corners] + [0] * 20, [0] * 8, 1, act=0, gated=0, rects=rects, hub_noc=(6, 11),
                         fab_noc=(5, 11), hub0_noc=(6, 11), union=0)
    probe = _load_probe("gdn_rows_launch_probe")
    assert "rect" in inspect.signature(probe.Probe.one_row).parameters
    for name, needle in (("gdn_rows_launch_probe", "self.one.one_rect = rect"), ("route_rows_probe", "pr.one.one_rect = rect")):
        psrc = (HERE / "b1/probes" / f"{name}.py").read_text()
        assert '"--one-row-rect"' in psrc and needle in psrc and '("1 row rect", "1 row")' in psrc


def test_route_rows_fabric_words():
    """route_rows.hpp's fabric core words start at RF_BASE, above the one-row QSA launch's broadcast region (qc_common.h
    QC_REGION), which that launch writes on the fabric core between the row launches.  Every R-row hub region holds the slots'
    end, and both probes zero RF_BASE .. RF_SLOTS on the fabric core once when they build their rig."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop

    rf = rop.fabric_words()
    assert rf == {"RF_MAX_ROWS": 5, "RF_BASE": 32768, "RF_COUNT": 32832, "RF_DONE": 32864, "RF_DESC": 32896, "RF_SLOTS": 33792,
                  "RF_SLOT_BYTES": 10240, "RF_END": 136192}
    qc = re.search(r"constexpr uint32_t QC_REGION = (\d+);", (HERE / "kernels/qc_common.h").read_text())
    assert rf["RF_BASE"] >= int(qc.group(1)) and rf["RF_DESC"] + 16 * 2 * rf["RF_MAX_ROWS"] <= rf["RF_SLOTS"]
    for rows in range(2, 6):
        assert rop.regions(rows)[0] >= rf["RF_END"] and rop.regions(rows, 0, True)[0] >= rf["RF_END"]
    for name in ("gdn_rows_launch_probe", "route_rows_probe"):
        src = (HERE / "b1/probes" / f"{name}.py").read_text()
        assert "rf = rop.fabric_words()" in src and 'one.hub + rf["RF_BASE"], bytes(rf["RF_SLOTS"] - rf["RF_BASE"]))' in src


def test_route_hub_fine():
    """ROUTE_HUB_FINE (b1/REDUCE.md 19): every finer stamp sits in an #ifdef of its own, so a build without the define keeps its
    code; the marks come in the step's order; the event counts sit around one_rows' wait, multicasts and GO and in mc, mc_go and
    one_signal; the words fit the stamp region and the probe's read; op.py adds the define only to a fine build, and refuses it
    with two; and the probe's lines read a synthetic view."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce as rr
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop

    text = (BLOCKS / "route_hub.hpp").read_text()
    blocks = re.findall(r"#ifdef ROUTE_HUB_FINE\n(.*?)#endif\n", text, re.S)
    assert len(blocks) >= 15 and not any("#if" in b for b in blocks)
    rest = re.sub(r"#ifdef ROUTE_HUB_FINE\n.*?#endif\n", "", text, flags=re.S)
    assert "fine_" not in rest and "rh_fine" not in rest
    body = text[text.index("fine_start(base + STAMP_OFF + 128 * n_steps);"):]
    at = [body.index(f"fine_mark({k});") for k in range(7)]
    assert at == sorted(at) and body.index("for (uint32_t s = 0; s < n_steps; ++s) {") < at[0]
    assert body.index("exchange(GATED_X, s);  // every chip's gated values") < at[0] < body.index("pd_wait_ge(get_semaphore(CT::done_sem0 + 6)") < at[2]
    assert at[3] < body.index("mark();  // u out") < at[4] and at[6] < body.index("exchange(PAIRS + 2, s);") < body.index("mark();  // tail X12")
    rows_fn = text[text.index("static void __attribute__((noinline)) one_rows("):]
    rows_fn = rows_fn[: rows_fn.index("\n}\n")]
    o = [rows_fn.index(s) for s in ("fine_add(rh_one.events, 1, rh_fine_t);", "pd_wait_ge(rh_one.base + RH_ONE_CNT", "fine_add(rh_one.events, 2, t);",
                                     "mc(src, rh_one.dst[i] + shift", "fine_add(rh_one.events, 3, t);", "mc_go(scratch, go_addr + shift, value, false);",
                                     "fine_add(rh_one.events, 4, t);")]
    assert o == sorted(o) and rows_fn.index("if (!rh_one.open) {") < o[0]
    sig = text[text.index("static bool __attribute__((noinline)) one_signal() {"):]
    sig = sig[: sig.index("\n}\n")]
    assert sig.index("noc_semaphore_inc(") < sig.index("fine_add(rh_one.events, 1, rh_fine_t);") < sig.index("return true;")
    mc = text[text.index("FORCE_INLINE void mc(uint32_t src"):]
    assert mc.index("rh_fine_t = fine_clock();") < mc.index("one_mc(src, dst, bytes)")
    go = text[text.index("FORCE_INLINE void mc_go(uint32_t scratch"):]
    assert go.index("fine_add(rh_one.events, 0, rh_fine_t);") < go.index("one_signal()")
    m = re.search(r"constexpr uint32_t FINE_EVENTS = (\d+), FINE_WORDS = 8 \+ 5 \* FINE_EVENTS;", text)
    assert m and int(m.group(1)) == probe_fine_events()
    probe = _load_probe("gdn_rows_launch_probe")
    assert probe.FINE_WORDS == 8 + 5 * probe.FINE_EVENTS and len(probe.FINE_MARKS) == 7
    assert 4 * fl.STAMP_WORDS + 4 * probe.FINE_WORDS <= 4 * fl.STAMP_WORDS * fl.MAX_STEPS  # a one-step launch's words, then these
    assert rop.FINE_DEFINE == ("ROUTE_HUB_FINE", "1")
    assert "        return d + [FINE_DEFINE] if fine else d\n" in (HERE / "b1/fused_ops/gdn_rows/op.py").read_text()
    parts = probe.event_parts(rr.parse("x4,w2,h1,one"), 4)
    assert [(n, sum(b)) for n, b in parts] == [("PRE", 12288), ("u", 8192), ("low rank", 640), ("block", 1280), ("h", 5120), ("h' 1", 2048),
                                               ("h' 2", 2048), ("tail u", 8192), ("tail low rank", 640), ("tail h", 5120)]
    assert len(probe.event_parts(rr.parse("union,x4,w2,h1,one"), 4)) == 11 <= probe.FINE_EVENTS
    assert probe.event_parts(rr.parse("x4,w2,one"), 4)[4] == ("h", [1280] * 4)
    issue = np.zeros((2, probe.FINE_EVENTS, 5))
    issue[0, 0] = [0.5, 0.25, 1.0, 2.0, 0.5]
    issue[1, 0, :2] = [0.4, 0.2]
    view = {"marks": [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], [1.5, 2.5, float("nan"), 4.5, 5.5, 6.5, 7.5]], "issue": issue.tolist()}
    rects = [(1, 2, 3, 4, 40, 0), (5, 6, 7, 8, 12, 1)]
    lines = probe.fine_lines("P alt b", [view, view], rr.parse("x4,w2,h1,one"), 4, rects)
    assert lines[0] == ("P alt b fine stamps (chip 0, us from hub 0's start, median; rows 0..1): gated values exchanged 1.0 1.5; PRE's GO "
                        "2.0 2.5; partial rows in 3.0 nan; u ready 4.0 4.5; tail u ready 5.0 5.5; tail u's GO 6.0 6.5; GR gathered 7.0 7.5")
    assert lines[1] == "P alt b hub multicasts: 2 rectangles of 40, 12 cores; a part is one packet a rectangle (a NoC burst holds 16384 bytes)"
    assert "issue (chip 0" in lines[2] and "PRE [4 x 3072 B] own 0.50 + 0.25, waits 1.00, rows 2.00 + 0.50 (a row 2.00 + 0.50); u [1 x 8192 B]" in lines[2]
    assert lines[3].startswith("P alt b rows' hand-over (chip 0") and ": PRE 0.40 + 0.20; u 0.00 + 0.00" in lines[3]
    assert len(probe.fine_lines("P", [view], rr.parse("x4,w2,turn,h1"), 4, rects)) == 1
    assert rop.fine_refused(rr.parse("x4,w2,h1,one,join,link,two")) and not rop.fine_refused(rr.parse("x4,w2,h1,one,join,link"))


def probe_fine_events() -> int:
    return _load_probe("gdn_rows_launch_probe").FINE_EVENTS


def test_route_reduce_h1_layout():
    """RR_H1: the hub copies the first 1280 bytes of each chip's X3 slot side by side at RH_HCAT (after the rows scratch: the
    probes' region is route_reduce.hub_bytes longer), then multicasts them once to ACT_H, where the four multicasts put them
    today: the streamers' h bytes are the same, and they end before the h' area."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce as rr

    code = _code(BLOCKS / "route_hub.hpp")
    assert "constexpr uint32_t RH_HCAT = RH_ROWS + RH_ROWS_BYTES, RH_HCAT_BYTES = 4 * 1280;" in code
    assert "noc_async_write(x3 + c * X3_STRIDE, self | static_cast<uint64_t>(base + RH_HCAT + c * 1280), 1280);" in code
    assert code.count("mc(base + RH_HCAT, act + ACT_H, RING * 1280);") == 2 and code.count("h_cat(") == 3
    for at in [m.start() for m in re.finditer(r"h_cat\(x3", code)]:
        assert "RR_ON(RR_H1)" in code[code.rfind("if constexpr", 0, at):at]
    ring, x3_stride = 4, fl.SIZES["X3_STRIDE"]
    today = {fl.ACT["ACT_H"] + c * 1280 + i: (c * x3_stride + i) for c in range(ring) for i in range(1280)}
    cat = {c * 1280 + i: (c * x3_stride + i) for c in range(ring) for i in range(1280)}  # RH_HCAT byte -> X3 byte
    h1 = {fl.ACT["ACT_H"] + j: cat[j] for j in range(ring * 1280)}
    assert h1 == today and fl.ACT["ACT_H"] + ring * 1280 <= fl.ACT["ACT_HP"]
    rows_bytes = 64 + 64 * 5 + 256
    for name in ("route_rows_probe.py", "route_rows_hubs.py"):
        src = (HERE / "b1/probes" / name).read_text()
        assert f"RH_ROWS_BYTES = 64 + 64 * 5 + 256" in src and "hub_bytes(" in src and "turn_args(" in src
    assert rows_bytes % 64 == 0 and rr.H1_BYTES == 4 * 1280


def test_route_rows_probe_builds():
    """--builds: a comma list of builds, each its switches joined by '+' (off, tile, and stage S2's names or a mask), in the
    order given and each once; without it --reduce's build without and with the rows in one tile."""

    probe = _load_probe("route_rows_probe")
    rr = probe.route_reduce
    got = probe.parse_builds("off,tile,tile+w2,tile+x4+w2+turn+h1,turn+h1,tile+all", False, 0)
    assert got == [("off", False, 0), ("tile", True, 0), ("tile+w2", True, rr.W2), ("tile+x4+w2+turn+h1", True, 30), ("turn+h1", False, 24),
                   ("tile+all", True, rr.ALL)]
    assert probe.parse_builds("", True, 6) == [("off", False, 6), ("on", True, 6)]
    assert probe.parse_builds("tile+one,tile+one+group", False, 0) == [("tile+one", True, rr.ONE), ("tile+one+group", True, rr.ONE | rr.GROUP)]
    for bad in ("off", "off,off", "off,tile+bogus", "off,tile+group", "off,turn+one"):
        with pytest.raises(ValueError):
            probe.parse_builds(bad, False, 0)


# ------------------------------------------------------------------------------------------------ a GDN layer's launch at R rows


ROWS_DEFINES = ("GDN_ROWS", "GDN_HEAD_ROWS")


def _rows_view(text: str, defined, name: str = "") -> str:
    """``text`` as the preprocessor keeps it with the rows defines ``defined`` (a set of ROWS_DEFINES' names; True is GDN_ROWS alone,
    False none): the conditionals on them resolved (#if, #ifdef, #ifndef, #elif, #else, #endif), the others kept.  With ``name``
    the one define resolved is that one instead, and ``defined`` is whether it is."""

    names = (name,) if name else ROWS_DEFINES
    if isinstance(defined, bool):
        defined = ({name} if name else {"GDN_ROWS"}) if defined else set()

    def tested(s):  # (the define a conditional tests, whether it is negated), or (None, False) for another define
        m = re.match(r"#\s*if(n?)def\s+(\w+)", s)
        if m:
            return (m.group(2), m.group(1) == "n") if m.group(2) in names else (None, False)
        found = re.findall(r"defined\((\w+)\)", s)
        return (found[0], False) if found and found[0] in names else (None, False)

    out, stack = [], []  # per open conditional: [mine, keep the lines now, a branch taken]
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#if"):
            got, negated = tested(s)
            hit = (got in defined) != negated
            stack.append([got is not None, hit if got else True, hit])
            if got:
                continue
        elif s.startswith("#elif") and stack and stack[-1][0]:
            got, _ = tested(s)
            if got is None:
                raise ValueError(f"an #elif on another define in a rows conditional: {s}")
            hit = not stack[-1][2] and got in defined
            stack[-1][1], stack[-1][2] = hit, stack[-1][2] or hit
            continue
        elif s.startswith("#else") and stack and stack[-1][0]:
            stack[-1][1], stack[-1][2] = not stack[-1][2], True
            continue
        elif s.startswith("#endif") and stack:
            if stack.pop()[0]:
                continue
        if all(keep for _, keep, _ in stack):
            out.append(line)
    return "\n".join(out)


def test_gdn_rows_head_kernel():
    """layer_route's head kernel runs GdnRowsHead only with the define GDN_ROWS (the MTP verify rows, stage R4); without it the
    kernel is the one-row kernel, GdnHead and one handoff to its hub (a mock build of both sources gave the same instructions on
    every RISC)."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop

    src = "\n".join(re.sub(r"//.*", "", line) for line in rop.HEAD_KERNEL.read_text().splitlines())  # the code, not the comments
    one, rows = _rows_view(src, False), _rows_view(src, True)
    assert "GdnRowsHead" not in one and "gdn_rows_head.hpp" not in one and "GDN_ROWS" not in one
    assert '"../../../unified_kernels/gdn_head.hpp"' in one and 'CTA("gdn_gsem")' in one and 'done({CTA("hub_x"), CTA("hub_y")})' in one
    assert "GdnRowsHead" in rows and "gdn_head.hpp" not in rows and 'CTA("gdn_gsem")' not in rows
    # BRISC raises every row's hub once (their NoC x y after the launch word), the block's args after them
    assert "for (uint32_t r = 0; r < GDN_ROWS; ++r)" in rows and "head(blk::Args{1 + 2 * GDN_ROWS})" in rows
    assert 'WriterCTArgs<CTA("gdn_cb0"), CTA("gdn_sem0")>' in rows
    assert "GdnHeadRows" not in rows and "GDN_HEAD_ROWS" not in rows and "GdnHeadRows" not in one


def test_gdn_head_rows_kernel():
    """With the define GDN_HEAD_ROWS the head kernel runs GdnHeadRows: the served head's block over the rows, the same hub
    signals as GdnRowsHead (every row's hub after the block's barriered writes, the reads signal to hub 0), the gather semaphore
    on BRISC, no TRISC positional args."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop

    src = "\n".join(re.sub(r"//.*", "", line) for line in rop.HEAD_KERNEL.read_text().splitlines())
    view = _rows_view(src, {"GDN_HEAD_ROWS"})
    assert '"../../../unified_kernels/gdn_head_rows.hpp"' in view and "GdnRowsHead" not in view and "GDN_ROWS" not in view
    assert "gdn_rows_head.hpp" not in view and '"../../../unified_kernels/gdn_head.hpp"' not in view
    assert 'WriterCTArgs<CTA("gdn_cb0"), CTA("gdn_gsem")>' in view and 'ReaderCTArgs<CTA("gdn_cb0"), CTA("gdn_sem0")>' in view
    assert "for (uint32_t r = 0; r < GDN_HEAD_ROWS; ++r)" in view and "head(blk::Args{1 + 2 * GDN_HEAD_ROWS})" in view
    assert view.count("reads({CTA(\"hub_x\"), CTA(\"hub_y\")})") == 1
    # both rows defines: GdnHeadRows wins (the switch is head="rows")
    assert _rows_view(src, {"GDN_HEAD_ROWS", "GDN_ROWS"}) == view
    # the variants' calls: NCRISC's prefix writes after its reads signal, BRISC's stamps after the hubs' signals
    sig = view.index("done({get_arg_val<uint32_t>(1 + 2 * r), get_arg_val<uint32_t>(2 + 2 * r)});")
    assert "#if defined(GDN_HR_STAMPS)\n    head.dump_stamps();" in view and view.index("head.dump_stamps();") > sig
    reads = view.index("reads({CTA(\"hub_x\"), CTA(\"hub_y\")})")
    assert "#if defined(GDN_HR_READER_WRITES)\n    head.prefix_writes(blk::Args{1});" in view
    assert view.index("head.prefix_writes(blk::Args{1});") > reads


def _head_rows():
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import head_rows

    return head_rows


def test_gdn_head_rows_layout():
    """The conv window at R rows (gdn_head_rows.hpp's STRIDE, BH, BLOCKS, NP): a block of R + 3 rows in a face's 16 rows, so a row
    of a block seen up to three rows down stays in its block; the twelve q/k/v tiles in NP tiles; the block offsets distinct.  The
    block's sizes are the header's formulas."""

    hr = _head_rows()
    text = (BLOCKS / "gdn_head_rows.hpp").read_text()
    assert "constexpr uint32_t STRIDE = ROWS + HISTORY_ROWS, BH = FACE_ROWS / STRIDE, BLOCKS = 2 * BH;" in text
    assert "return (t / BLOCKS) * BF16_TILE + ((t % BLOCKS) / BH) * 2 * FACE_BYTES + ((t % BLOCKS) % BH) * STRIDE * HALF_ROW;" in text
    assert "WIN_PAGES = NP * (BF16_TILE / WIN_PAGE) + 4;" in text
    want = {2: (5, 3, 2), 3: (6, 2, 3), 4: (7, 2, 3), 5: (8, 2, 3), 6: (9, 1, 6), 7: (10, 1, 6), 8: (11, 1, 6)}
    for rows, (stride, bh, n_p) in want.items():
        lay = hr.layout(rows)
        assert (lay.stride, lay.bh, lay.np, lay.win_pages) == (stride, bh, n_p, 64 * n_p + 4)
        starts = [hr.block_row(rows, t) for t in range(12)]
        assert len(set(starts)) == 12 and all(p < n_p for p, _ in starts)
        for _, row0 in starts:  # every block (rows row0 .. row0 + R + 2) inside one 16-row face
            assert row0 // 16 == (row0 + rows + 2) // 16
    for bad in (1, 9):
        with pytest.raises(ValueError, match="2 to 8 rows"):
            hr.layout(bad)


@pytest.mark.parametrize("rows", [2, 3, 4, 5, 6, 8])
def test_gdn_head_rows_conv_window(rows):
    """The rows' conv through the window equals the one-row conv at each step: row r of q/k/v tile t is sum_i window[r + i] * tap_i
    over history rows 0..2 then projection rows 0..R-1, in tap order, from what the reader places (the tiles' face order), the
    views i rows down, the packed taps and the writer's copy of each block's rows (head_rows.emulate_conv).  A view never reads
    a byte nothing wrote into a row that is kept."""

    import torch

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs

    hr = _head_rows()
    rng = np.random.default_rng(rows)
    bf = lambda a: torch.as_tensor(a, dtype=torch.float32).bfloat16().float().numpy().astype(np.float64)
    history, proj = bf(rng.standard_normal((3, 2560))), bf(rng.standard_normal((rows, 2560)))
    taps = [bf(rng.standard_normal(2560)) for _ in range(4)]
    window = np.concatenate([history, proj])
    for head in (0, 5, 11):
        got = hr.emulate_conv(history, proj, taps, rows, head)
        assert not np.isnan(got).any()
        for t, col in enumerate(gs.qkv_tile_ids(head)):
            for r in range(rows):
                want = np.zeros(32)
                for i in range(4):
                    want = want + window[r + i, col * 32 : (col + 1) * 32] * taps[i][col * 32 : (col + 1) * 32]
                assert np.array_equal(got[r, t], want), (head, t, r)


def test_gdn_head_rows_taps():
    """The rows' packed taps: tile 4 NP head + 4 p + i holds tap i of q/k/v tile t on the R rows of t's block in window tile p,
    zeros on every other row (the conv's rows outside the blocks are never kept, but stay finite)."""

    import torch

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs

    hr = _head_rows()
    rows = 3
    lay = hr.layout(rows)
    taps = [torch.arange(2560, dtype=torch.float32).bfloat16() + 3000 * i for i in range(4)]
    packed = hr.pack_taps(taps, rows).float()
    assert tuple(packed.shape) == (32, 4 * lay.np * 12 * 32)
    for head in (0, 7):
        used = torch.zeros(32, 4 * lay.np * 32, dtype=torch.bool)
        for t, col in enumerate(gs.qkv_tile_ids(head)):
            p, row0 = hr.block_row(rows, t)
            for i in range(4):
                c = (4 * lay.np * head + 4 * p + i) * 32
                block = packed[row0 : row0 + rows, c : c + 32]
                assert torch.equal(block, taps[i].float()[col * 32 : (col + 1) * 32].expand(rows, 32))
                used[row0 : row0 + rows, c - 4 * lay.np * head * 32 : c - 4 * lay.np * head * 32 + 32] = True
        mine = packed[:, 4 * lay.np * head * 32 : 4 * lay.np * (head + 1) * 32]
        assert not mine[~used].any()


@pytest.mark.parametrize("rows", [2, 3, 5, 8])
def test_gdn_head_rows_fits(rows):
    """GdnHeadRows' buffers at two and four cores a head fit beside the route's lockstep L1 grown by the rows' regions, as the
    other core kinds' do (816 KB left for buffers beside today's L1 tensors); its own table's sizes."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop

    hr = _head_rows()
    budget = 816 * 1024
    hub, act = rop.regions(rows)
    extra = (hub - osh.HUB_BYTES) + (act - fl.ACT_BYTES)
    want = {2: (453760, 351360), 3: (480384, 377984), 5: (509056, 406656), 8: (588928, 486528)}[rows]
    for split, size in zip((2, 4), want):
        assert hr.l1(rows, split) == size and rop.buffers(rows, head="rows", split=split)["head"] == size
        assert size + extra <= budget
    with pytest.raises(ValueError, match="cores"):
        hr.defines(rows, 3)


def test_gdn_head_rows_defines():
    """GdnHeadRows' compute takes the served head's compute variants; the row-only SFPU steps cover every row (two iterations to
    four rows, as served, four to eight)."""

    hr = _head_rows()
    for rows in range(2, 9):
        d = dict(hr.defines(rows, 2))
        assert d["GDN_HEAD_ROWS"] == str(rows) and d["GDN_SPLIT"] == "2" and 2 * int(d["GDN_ROW_SFPU"]) >= rows
        assert d["GDN_ROW_SFPU"] == ("2" if rows <= 4 else "4")
        for name in ("INP_FLOAT32", "GDN_ROW_OPS", "GDN_GATE_ROWS", "GDN_NORMS_PAIRED", "GDN_NORMS_RNE", "GDN_NORMS_HALF", "GDN_NORM_OWN"):
            assert d[name] == "1", name
        assert "GDN_ROWS" not in d
    assert set(hr.FP32_COPY_CBS) >= {5, 7, 18, 19, 21, 22, 28}


def test_gdn_head_rows_variants():
    """GdnHeadRows' variants: each its define and nothing else; the fused carry's new state shares CB_OUTS's allocation (CB_SNEW
    leaves the table), CB_SDECC holds two states and conv out takes the carried state's index, so its L1 is the default's and its
    buffers run 0 to 30 (the default's 0 to 31); the stamps add their 1,280 bytes to CB_HIST; the depth scales the shared
    allocation and the o rows' buffer; the default build's table and size are unchanged."""

    hr = _head_rows()
    base = dict(hr.defines(5, 2))
    assert not any(k.startswith("GDN_HR_") for k in base)
    for kw, name in (({"fused": True}, "GDN_HR_FUSED_CARRY"), ({"reader": True}, "GDN_HR_READER_WRITES"), ({"stamps": True}, "GDN_HR_STAMPS"),
                     ({"lean_gates": True}, "GDN_HR_LEAN_GATES"), ({"sender_gates": True}, "GDN_HR_SENDER_GATES")):
        assert dict(hr.defines(5, 2, **kw)) == {**base, name: "1"}
    for rows in (2, 3, 5, 8):
        for split in hr.SPLITS:
            st = 16 // split
            table = {k: (page, n) for k, _, page, n in hr.cb_table(rows, split)}
            fused = {k: (page, n) for k, _, page, n in hr.cb_table(rows, split, fused=True)}
            assert hr.CB_SNEW in table and hr.CB_SNEW not in fused and fused[21] == (4096, 2 * st) and table[21] == (4096, st)
            assert hr.conv_out(True) == hr.CB_SCARRY and hr.conv_out(False) == 31 and fused[hr.CB_SCARRY] == table[31]
            assert {(31 if k == hr.CB_SCARRY else k): v for k, v in fused.items() if k != 21} == {k: v for k, v in table.items() if k not in (21, hr.CB_SNEW)}
            assert sorted([*fused, hr.CB_SNEW, hr.CB_OUTS]) == list(range(31)) and sorted([*table, hr.CB_SCARRY, hr.CB_OUTS]) == list(range(32))
            assert hr.CB_SCARRY not in hr.fp32_copy_cbs(True) and hr.fp32_copy_cbs(False) == hr.FP32_COPY_CBS
            assert hr.l1(rows, split, fused=True) == hr.l1(rows, split)
            stamped = {k: (page, n) for k, _, page, n in hr.cb_table(rows, split, stamps=True)}
            assert stamped[hr.CB_HIST] == (128, 24 + 10) and hr.STAMP_PAGES * 128 == 1280
            assert hr.l1(rows, split, stamps=True) == hr.l1(rows, split) + 1280
            assert hr.shared_bytes(split, rows) == rows * st * 4096 and hr.shared_bytes(split) == 2 * st * 4096
            assert hr.l1(rows, split, depth=rows) == hr.l1(rows, split) + (rows - 2) * (st * 4096 + st // 4 * 2048)
            deep = {k: n for k, _, _, n in hr.cb_table(rows, split, depth=rows)}
            assert deep[29] == rows * st // 4 and {k: n for k, n in deep.items() if k != 29} == {k: n for k, (_, n) in table.items() if k != 29}
    with pytest.raises(ValueError, match="two new states"):
        hr.shared_bytes(2, 1)


def test_gdn_head_rows_stamp_words():
    """The study build's stamp words: head_rows.stamp_names' table is gdn_head_rows.hpp's S_* constants (the RISCs' slots, the
    words, the per-row strides), CB_HIST's staging ends where the stamps begin, and the math thread stamps nothing."""

    hr = _head_rows()
    text = (BLOCKS / "gdn_head_rows.hpp").read_text()
    consts = {m.group(1): int(m.group(2)) for m in re.finditer(r"\b(S_[RWC]_[A-Z0-9_]+) = (\d+)", text)}
    names = hr.stamp_names(8)
    by_name = {v: k for k, v in names.items()}
    expect = {"S_R_GATES": "reader gates pushed", "S_R_INPUTS": "reader conv inputs in", "S_R_WINDOW": "reader window pushed",
              "S_R_SCALERS": "reader scalers filled", "S_R_SMALL": "reader small tiles in", "S_R_ITEM": "reader item pushed",
              "S_R_PREFIX0": "reader prefix 0 flushed", "S_R_OUTS0": "reader state 0 in", "S_W_CONV": "writer conv out",
              "S_W_QKV": "writer q/k/v pushed", "S_W_GATHER": "writer gathered", "S_W_OUTG": "writer gated norm out",
              "S_W_GATED": "writer gated rows written", "S_W_OROW0": "writer o row 0", "S_W_OUTS0": "writer state 0 in",
              "S_W_PREFIX0": "writer prefix 0 flushed", "S_C_GATES": "pack gates", "S_C_CONV": "pack conv", "S_C_NORMS": "pack norms",
              "S_C_ROWS": "pack rows", "S_C_GATED": "pack gated norm", "S_C_ROW0": "pack row 0 decayed"}
    assert set(consts) == set(expect)
    for const, name in expect.items():
        slot = {"R": 0, "W": 1, "C": 4}[const[2]]
        assert by_name[name] == (slot, consts[const]), const
    assert names[(4, 16 + 4 * 7 + 3)] == "pack row 7 read-out" and names[(2, 17)] == "unpack row 0 delta"
    assert names[(1, 24 + 7)] == "writer prefix 7 flushed" and all(w < hr.STAMP_WORDS for _, w in names)
    assert "STAMP_WORDS = 64, STAMP_RISCS = 5" in text and "STAMP_OFFSET = HIST_BYTES, STAMP_END = 63" in text
    assert "constexpr uint32_t HIST_BYTES = 2 * QKV_TILES * HIST_PIECE;" in text
    assert not any(slot == 3 for slot, _ in names) and "if (s == 1 || s == 3)" in text


def test_gdn_head_rows_stamp_phases():
    """stamp_phases: µs from the core's reader start (wrapping the 32-bit clock), the pack thread's phases as differences of its
    consecutive stamps, unwritten words left out, and the head's time to the hubs' signals."""

    hr = _head_rows()
    rows, mhz = 2, 1000.0
    w = np.zeros((5, 64), np.int64)
    t0 = (1 << 32) - 500  # the clock wraps inside the launch
    stamp = lambda slot, word, us: w.__setitem__((slot, word), (t0 + int(us * mhz)) % (1 << 32) | 1)
    stamp(0, 0, 0.0)
    for word, us in ((0, 0.5), (1, 2.0), (2, 4.5), (3, 9.0), (4, 30.0), (5, 34.0), (63, 34.5)):
        stamp(4, word, us)
    for r in range(rows):
        for k, us in enumerate((1.0, 2.0, 5.0, 6.0)):
            stamp(4, 16 + 4 * r + k, 9.0 + 10.5 * r + us)
    stamp(1, 63, 36.0)
    got = hr.stamp_phases(w, rows, mhz)
    assert abs(got["at"]["reader start"] - 0.001) < 1e-2 and abs(got["at"]["writer hubs signalled"] - 36.0) < 1e-2
    assert "reader end" not in got["at"] and "unpack start" not in got["at"]
    want = {"gates": 1.5, "conv": 2.5, "norms": 4.5, "row 0 decay": 1.0, "row 0 delta": 1.0, "row 0 outer": 3.0, "row 0 read-out": 1.0,
            "row 1 decay": 5.5, "row 1 delta": 1.0, "row 1 outer": 3.0, "row 1 read-out": 1.0, "gated norm": 34.0 - 25.5, "head": 36.0}
    assert set(got["phases"]) == set(want)
    for k, v in want.items():
        assert abs(got["phases"][k] - v) < 1e-2, k


def test_gdn_head_rows_fused_carry():
    """GDN_HR_FUSED_CARRY's row: every operation recurrence_row makes, with the decay of row r + 1 made from the new state in DST
    by the same SFPU multiply (S x decay, the state first), CB_OUTS pushed with CB_SNEW (one allocation), CB_SDECC two deep, and
    no CB_SCARRY; the default row keeps its carried copy.  The decay's pack goes to both decayed buffers as the pass's does."""

    text = (BLOCKS / "gdn_head_rows.hpp").read_text()
    fused = text[text.index("static ALWI void recurrence_row_fused"):text.index("static ALWI void rows_done_fused")]
    plain = text[text.index("static ALWI void recurrence_row("):text.index("static ALWI void rows_done()")]
    assert "CB_SCARRY" not in fused and "CB_SCARRY" in plain
    assert "mul_binary_tile(0, 3, 2);" in fused and "mul_binary_tile(1, 3, 3);" in fused and "copy_tile(CB_DECAY, r + 1, 3);" in fused
    assert "mul_binary_tile(k, 3, k);" in plain and "copy_tile(CB_DECAY, r, 3);" in plain
    for op in ("matmul_tiles(CB_KROW, CB_SDEC, i, i * NJ + j1 + c, c);", "sub_binary_tile(C + c, c, C + c);", "copy_tile(CB_MASK, r, 0);",
               "copy_tile(CB_BETA, r, 0);", "matmul_tiles(CB_QROW, CB_SNEW, i, i * NJ + j, j);", "GDN_SCALE(j);"):
        assert op in fused and op in plain, op
    # the outer product: the decayed copy, then k^T delta accumulated onto it, per state tile t = i NJ + j
    assert "copy_tile(CB_SDECC, t, 0);" in fused and "matmul_tiles(CB_KCOL, CB_DELTAB, t / NJ, t % NJ, 0);" in fused
    assert fused.index("copy_tile(CB_SDECC, t, 0);") < fused.index("matmul_tiles(CB_KCOL, CB_DELTAB, t / NJ, t % NJ, 0);")
    assert fused.index("matmul_tiles(CB_KCOL, CB_DELTAB, (t + 1) / NJ") < fused.index("mul_binary_tile(0, 3, 2);")
    assert fused.index("pack_tile(2, CB_SDEC);") < fused.index("pack_tile(2, CB_SDECC);")
    push = fused.index("cb_push_back(CB_SNEW, ST);")
    assert fused.index("cb_push_back(CB_OUTS, ST);") > push and fused.count("cb_push_back(CB_OUTS, ST);") == 1
    assert "#if defined(GDN_HR_FUSED_CARRY)\n                        K::recurrence_row_fused(r, j0);" in text


def test_gdn_head_rows_lean_gates():
    """GDN_HR_LEAN_GATES' five SFPU steps are the served row-only steps (gdn_head.hpp) with GATE_SFPU (2, the served one-row
    head's GDN_ROW_SFPU) iterations and VectorMode::None (face 0, the first call VectorMode::R makes) and nothing else changed;
    gates_rows routes the five through them in the served order, the served helpers when the switch is off.  The sender's early
    push waits for the gates' reads alone, after the history's issue and before the window's."""

    served_text = (BLOCKS / "gdn_head.hpp").read_text()
    text = (BLOCKS / "gdn_head_rows.hpp").read_text()

    def body(src, name):
        start = src.index(f"static ALWI void {name}(")
        return " ".join(src[src.index("{", start) + 1:src.index("\n    }", start)].split())

    for served, lean in (("gdn_sigmoid_row", "gate_sigmoid"), ("gdn_add_row", "gate_add"), ("gdn_softplus_row", "gate_softplus"),
                         ("gdn_mul_row", "gate_mul"), ("gdn_exp_row", "gate_exp")):
        want = body(served_text, served).replace("GDN_ROW_SFPU", "GATE_SFPU").replace("VectorMode::R", "VectorMode::None")
        assert body(text, lean) == want, lean
        assert want.count("GATE_SFPU") == 1 and want.count("VectorMode::None") == 1
    assert "static constexpr int GATE_SFPU = 2;" in text and "#define GDN_HR_GATE(served, lean) Base::served" in text
    gates = text[text.index("static ALWI void gates_rows()"):text.index("#undef GDN_HR_GATE")]
    order = ["GDN_HR_GATE(gdn_sigmoid_row, gate_sigmoid)(0);", "GDN_HR_GATE(gdn_add_row, gate_add)(0, 1, 0);",
             "GDN_HR_GATE(gdn_softplus_row, gate_softplus)(0);", "GDN_HR_GATE(gdn_mul_row, gate_mul)(0, 1, 0);",
             "GDN_HR_GATE(gdn_exp_row, gate_exp)(0);", "Base::gdn_spread_tile(0);"]
    assert [gates.index(op) for op in order] == sorted(gates.index(op) for op in order)
    assert all(gates.count(op) == 1 for op in order) and "Base::gdn_sigmoid_row" not in gates
    early = text.index("#if defined(GDN_HR_SENDER_GATES)")
    block = text[early:text.index("#endif", early)]
    assert "noc_async_read_barrier_with_trid(TRID_GATES);" in block and "push_gates();" in block
    assert text.rindex("noc_async_read_set_trid(TRID_HIST);", 0, early) < early < text.index("noc_async_read_set_trid(TRID_WIN);", early)


def test_gdn_rows_hub_args():
    """Row r's hub arguments are its one-row hub's with its activation region, the loopback of the rectangle holding it, row r of
    the gated tile (+ 32 r), the reads hold on hub 0 alone, and the row's words in place of the fabric connection's; nothing else
    changes.  The streamers' rows-only arguments are off at one row."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as hop

    rects = [(1, 2, 7, 11, 70, 1), (10, 2, 13, 11, 40, 0)]
    head = [1, 2, 0x10000, 0x20000, 0x30000, 0x30010, 0, 101, 102, 103, 40, 40, len(rects)] + [v for rc in rects for v in rc]
    flags = hop.F_OUT | hop.F_TAIL | hop.F_INPUT | hop.F_READS
    step = [500, 0x40000, 700, 800, 900, 950, 0, 0, 88, flags, 48, 48, 101, 102, 103, 40, 40]
    dm, trisc = head + step, [1, 0x10000, 2, flags]
    xa = 13 + 6 * len(rects)
    for r, hub in enumerate([(5, 11), (11, 2), (12, 2), (2, 2), (13, 2)]):
        d, t = rop.row_hub_args(dm, trisc, r, act=0x50000, gated=0x40000, rects=rects, hub_noc=hub, fab_noc=(9, 2), hub0_noc=(5, 11),
                                union=0x60000)
        assert d[3] == 0x50000 + r * fl.ACT_BYTES and d[xa + 1] == 0x40000 + 32 * r
        assert [d[13 + 6 * k + 5] for k in range(2)] == [int(1 <= hub[0] <= 7), int(10 <= hub[0] <= 13)]
        reads = r == 0
        assert bool(d[xa + hop.A_FLAGS] & hop.F_READS) == reads and (d[xa + hop.A_READS] == 48) == reads and bool(t[3] & hop.F_READS) == reads
        assert d[xa + hop.A_FLAGS] & ~hop.F_READS == flags & ~hop.F_READS and d[xa + hop.A_INPUT] == 48
        assert d[len(dm):] == [r, 9, 2, 5, 11, 0x60000]
        assert {k for k in range(len(dm)) if d[k] != dm[k]} <= {3, 13 + 5, 13 + 11, xa + 1, xa + hop.A_FLAGS, xa + hop.A_READS}
    with pytest.raises(ValueError, match="rows 0 to 15"):
        rop.row_hub_args(dm, trisc, 16, act=0, gated=0x40000, rects=rects, hub_noc=(5, 11), fab_noc=(9, 2), hub0_noc=(5, 11), union=0)
    r = types.SimpleNamespace(reader_ct=[0, 1, 64, 10, 1, 3, 1, 7, 6], compute_ct=[0, 1, 2, 3, fl.ACT["ACT_GO"], 288, 1], writer_ct=[3, 0, 7, 8],
                              ring=300, w_fidelity=3)
    i = rop.ids()
    one = rop.streamer_named(r, 1, i)
    assert one["ncrisc"]["go_from_ids"] == 64 and one["ncrisc"]["f_hold_sem"] == i.prefetch + 1 and one["brisc"]["rows"] == 1
    assert [one["ncrisc"][k] for k in ("v_cb", "maxu", "w_slots")] == [0, 0, 0] and [one["trisc"][k] for k in ("row_tiles", "v_cb", "maxu")] == [0, 0, 0]
    five = rop.streamer_named(r, 5, i)
    assert five["ncrisc"]["maxu"] == five["trisc"]["maxu"] == 50 and (five["ncrisc"]["go_from_ids"] + 5 * fl.ACT_BYTES) % 2**32 == fl.ACT["ACT_GO"]


@pytest.mark.parametrize("rows", [2, 3, 5])
def test_gdn_rows_launch_fits(rows):
    """Each core kind's buffers at R rows fit beside the route's lockstep L1 grown by the rows' regions (BUILDER-NOTES 2: 816 KB left
    for buffers beside today's L1 tensors), with GdnRowsHead at four cores a head; at one core a head it would not fit."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_scan as grs
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    budget = 816 * 1024
    hub, act = rop.regions(rows)
    extra = (hub - osh.HUB_BYTES) + (act - fl.ACT_BYTES)
    assert extra == rop.RH_ROWS_BYTES + (rows - 1) * fl.ACT_BYTES + rop.UNION_BYTES
    b = rop.buffers(rows)
    assert b["head"] == {2: 460800, 3: 471040, 5: 491520}[rows] and b["streamer"] == {2: 512000, 3: 569600, 5: 684800}[rows]
    for kind in ("streamer", "head", "hub"):
        assert b[kind] + extra <= budget, kind
    whole = sum(n * fp.TILE_BYTES[d] for _, d, n in grs.cb_table(rows, grs.HT)) + 2 * grs.HT * grs.HT * fp.TILE_BYTES[grs.FP32]
    assert whole + extra > budget


def test_gdn_rows_placement():
    """The rows' cores: 48 head cores in twelve 4-core groups, a hub a row (CTRL first) and the fabric core, all distinct and apart
    from the streamers and the QSA hub's core; one row keeps the served head split (24 cores) and CTRL."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import registry as R
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop

    plain = R.plain_geometry()
    nx = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13]  # the NoC's x of each column (Blackhole's gap after the seventh)
    geo = types.SimpleNamespace(grid=plain["grid"], ctrl=plain["ctrl"], streamers=plain["streamers"], idle=plain["idle"],
                                noc={(x, y): (nx[x], y + 2) for x in range(11) for y in range(10)})
    for rows, split in ((1, None), (2, None), (3, None), (5, None), (2, 2), (5, 2), (8, 2), (5, 4)):
        p = rop.placement(geo, rows, avoid=[plain["qsa"]], split=split)
        size = split or (2 if rows == 1 else 4)
        assert len(p.heads) == 12 * size and len(p.groups) == 12 and {len(g) for g in p.groups} == {size} and p.split == size
        assert p.hubs[0] == plain["ctrl"] and len(p.hubs) == rows and (p.fab is None) == (rows == 1)
        cores = p.heads + p.hubs + ([p.fab] if p.fab else [])
        assert len(set(cores)) == len(cores) and not set(cores) & ({*plain["streamers"], plain["qsa"]} - {plain["ctrl"]})
        assert not set(p.idle) & set(cores)


@pytest.mark.parametrize("rows", [2, 3, 5])
def test_gdn_rows_route_switches(rows):
    """The R4 launch takes the route's switches at R rows (gdn_rows/op.py ``program``'s tile8 and reduce): its streamer kernel puts
    the reader's ROUTE_REDUCE args after w_slots (an empty macro without the define: a mock build of every existing launch with
    the switches off gave each RISC the base's binary), the defines reach all three kernels of the route and the hubs get the
    turn args; H1 makes the hub region H1_BYTES longer and the rows in one tile the streamers' buffers row_tile.BYTES larger,
    and with both every core kind still fits (test_gdn_rows_launch_fits's budget); neither is a one-row mode."""

    import inspect

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce as rr
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import row_tile
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop

    assert _code(rop.STREAMER_KERNEL).count('CTA("w_slots") RS_REDUCE_READER_ARGS>') == 1
    src = inspect.getsource(rop.program)
    assert "([row_tile.DEFINE] if tile8 else []) + rr" in src and "list(hs[0].defines) + rr" in src and "defines=rr)" in src
    assert "dm += route_reduce.turn_args(reduce, k, hub_nocs)" in src and "hub_cbs += route_reduce.hub_cbs(reduce, rows, hub_set)" in src
    assert "row_tile.add_named(named, rows, tile_ids)" in src and "route_reduce.add_named(named, rows)" in src
    assert "row_tile.cbs(st, tile_ids)" in src
    base = rop.regions(rows)
    for mask in (0, rr.X4 | rr.W2 | rr.TURN, rr.H1, rr.ALL):
        assert rop.regions(rows, mask) == (base[0] + (rr.H1_BYTES if mask & rr.H1 else 0), base[1])
    hub, act = rop.regions(rows, rr.ALL)
    extra = (hub - osh.HUB_BYTES) + (act - fl.ACT_BYTES)
    for head, split in (("scan", 4), ("rows", 2), ("rows", 4)):
        off, on = rop.buffers(rows, head=head, split=split), rop.buffers(rows, head=head, split=split, tile8=True)
        assert on == {**off, "streamer": off["streamer"] + row_tile.BYTES}
        for kind in ("streamer", "head", "hub"):
            assert on[kind] + extra <= 816 * 1024, (head, split, kind)
    with pytest.raises(ValueError):
        rop.regions(1, rr.H1)
    with pytest.raises(ValueError):
        rop.buffers(1, tile8=True)


def test_gdn_rows_probe_builds():
    """gdn_rows_launch_probe's --builds: a head form (scan; s2 or s4 with GdnHeadRows' variants) and the route's switches joined by
    '+', in the order given and each once; a build that names no head form has the command line's; the variants need s2 or s4,
    the prefix depth the rows; the step stamps' names after the route's are the tail's."""

    probe = _load_probe("gdn_rows_launch_probe")
    rr, Form, O = probe.route_reduce, probe.Form, probe.Opts()
    lean = {"fused": True, "reader": False, "depth": 2, "lean_gates": True, "sender_gates": True, "ring": False}
    cli = probe.form_of("rows", 4, lean)
    s4 = Form("rows", 4, fused=True, lean_gates=True, sender_gates=True)
    assert cli == s4 and probe.form_of("scan", 2, dict(lean, fused=False, lean_gates=False, sender_gates=False)) == Form("scan", 4)
    got = probe.parse_builds("off, tile+x4+w2+turn+h1,s2+fused+lean+sender+tile+x4+w2+turn+h1,scan,s4+reader+d3+union", cli, 5)
    s2 = Form("rows", 2, fused=True, lean_gates=True, sender_gates=True)
    assert got == [("off", s4, False, 0, O), ("tile+x4+w2+turn+h1", s4, True, 30, O),
                   ("s2+fused+lean+sender+tile+x4+w2+turn+h1", s2, True, 30, O), ("scan", Form("scan", 4), False, 0, O),
                   ("s4+reader+d3+union", Form("rows", 4, reader=True, depth=3), False, rr.UNION, O)]
    assert [f.label() for _, f, _, _, _ in got] == [
        "GdnHeadRows split 4, fused carry, lean gates, sender gates", "GdnHeadRows split 4, fused carry, lean gates, sender gates",
        "GdnHeadRows split 2, fused carry, lean gates, sender gates", "GdnRowsHead", "GdnHeadRows split 4, reader writes, prefix depth 3"]
    assert got[0][1].variant() == lean
    for bad in ("off", "off,off", "off,tile+bogus", "fused,off", "scan+lean,off", "s2+s4,off", "s4+d6,off", "s4+d1,off", "tile+group,off",
                "tile+x4+w2+turn+h1+one,off"):
        with pytest.raises(ValueError):
            probe.parse_builds(bad, cli, 5)
    assert [b[3] for b in probe.parse_builds("tile+x4+w2+h1+one,tile+x4+w2+h1+one+group", cli, 5)] == [54, 118]
    names = probe.step_names(18)
    assert names[0] == "start" and names[15] == "residual" and names[16:] == ["tail X12", "tail block_in out"]
    assert probe.step_names(19)[16:] == ["tail X12", "projection written", "tail block_in out"] and probe.step_names(21)[-1] == "word 20"


def test_gdn_rows_probe_rows_program_tokens():
    """gdn_rows_launch_probe's rows-program options as --builds tokens: ids, links and vhub with any head form (Opts), ring with
    s2 or s4 only (a GdnHeadRows variant, Form.ring), each label naming them."""

    probe = _load_probe("gdn_rows_launch_probe")
    Form, Opts = probe.Form, probe.Opts
    cli = Form("rows", 4, fused=True, lean_gates=True, sender_gates=True)
    got = probe.parse_builds("tile+x4,tile+x4+ids+links+vhub,s4+fused+lean+sender+ring+tile+x4+ids,scan+links", cli, 5)
    ring = Form("rows", 4, fused=True, lean_gates=True, sender_gates=True, ring=True)
    assert [(f, o) for _, f, _, _, o in got] == [(cli, Opts()), (cli, Opts(True, True, True)), (ring, Opts(ids=True)),
                                                 (Form("scan", 4), Opts(links=True))]
    assert got[2][1].label() == "GdnHeadRows split 4, fused carry, lean gates, sender gates, ring history"
    assert got[1][4].label() == "union CB ids, split links, V in the hub range" and Opts().label() == "no rows-program options"
    assert got[2][1].variant()["ring"] and not got[0][1].variant()["ring"]
    for bad in ("ring,off", "scan+ring,off", "off+bogus,off"):
        with pytest.raises(ValueError):
            probe.parse_builds(bad, cli, 5)
    fine = probe.parse_builds("tile+x4+w2+h1+one,tile+x4+w2+h1+one+fine", cli, 5)
    assert [o for _, _, _, _, o in fine] == [Opts(), Opts(fine=True)] and Opts(fine=True).label() == "finer hub stamps"


def _trisc_impls(text: str) -> tuple[str, str]:
    """RouteStreamer's compute ``impl`` (rows = 1) and ``impl_rows`` (rows > 1; empty before it existed) from the header's text."""

    trisc = text[text.index("#elif defined(COMPILE_FOR_TRISC)\n        static FORCE_INLINE void wait_go"):]
    start = trisc.index("        static void impl(const Args& a) {")
    end = trisc.index("\n        }\n", start) + len("\n        }\n")
    rows = trisc.find("        static void impl_rows(const Args& a) {")
    return trisc[start:end], trisc[rows:] if rows >= 0 else ""


def test_route_streamer_one_row_compute_is_served():
    """P_1's identity (b1/REDUCE.md 12): RouteStreamer's compute at rows = 1 is the served source, so the one-row streamer compiles
    to the served binaries.  ``impl`` holds no rows code, the rows mode is ``impl_rows``, which the compute's operator() takes only
    at rows > 1, and no name in the header is STEP (the QSA kernels' define)."""

    rs = (BLOCKS / "route_streamer.hpp").read_text()
    one, rows = _trisc_impls(rs)
    for word in ("ROWS", "RT8", "wait_phase", "unit_rows", "unit8", "experts_rows", "RS_STAMP", "RR_ON"):
        assert word not in one, word
    assert "static_assert(CT::rows > 1" in rows and "experts_rows(" in rows
    code = _code(BLOCKS / "route_streamer.hpp")
    assert re.search(r"#if defined\(COMPILE_FOR_TRISC\)\n\s*if constexpr \(CT::rows > 1\) \{\s*\n\s*impl_rows\(a\);", code)
    assert not re.search(r"\bSTEP\b", code)


def test_route_streamer_one_row_impl_matches_served():
    """Check the original one-row implementation with STEP renamed to GO_STEP."""
    import hashlib

    one, _ = _trisc_impls((BLOCKS / "route_streamer.hpp").read_text())
    assert hashlib.sha256(one.encode()).hexdigest() == "920fe1136bf9ceca595fafd25d5210c7c0255f8a352e9bb59cf9e00d9a37b078"


def test_gdn_rows_route_w_id(monkeypatch):
    """ROUTE_W_ID: at R rows the streamers' W01 ring is at the route's own W id (the parts' reader and compute w_cb, OneShot.pieces'
    ids["W"]), so the rows program's parts at layer_route's ids (W 11) keep it off the QSA block's QI (1); the default parts' W id
    is layer.W_CB, the buffer as before; the route's ACT and OUT are its own; one row keeps the route's buffers."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop

    monkeypatch.setattr(rop, "fp", types.SimpleNamespace(cb_descriptor=lambda k, dtype, page, n, cores: ("cb", k, page, n)))
    for w in (fl.W_CB, 11):
        r = types.SimpleNamespace(reader_ct=[9, w], compute_ct=[9, w], stream_cbs=["W", "ACT", "OUT"])
        got = rop.stream_buffers(r, 3, "st", rop.UNION_V_CB, 30)
        assert got == [("cb", w, 576, 20 * rop.W_SLOTS), "ACT", "OUT", ("cb", rop.UNION_V_CB, 576, 300)]
        assert rop.stream_buffers(r, 1, "st", rop.V_CB, 0) == ["W", "ACT", "OUT"]
    with pytest.raises(RuntimeError):
        rop.stream_buffers(types.SimpleNamespace(reader_ct=[9, 11], compute_ct=[9, 1], stream_cbs=["W", "ACT", "OUT"]), 3, "st", 14, 30)
    assert "fl.W_CB" not in (HERE / "b1/fused_ops/gdn_rows/op.py").read_text()


def test_gdn_rows_rebased_hub_layout():
    """ROUTE_HUB_REBASE (gdn_rows ``hub_layout(True)``, b1/ROWS_PROGRAM.md 2.4): the low part MAILBOX .. IDS_OFF at today's offsets,
    below the broadcast span [374,336, 503,808); the high part from 503,808 in today's order with one layer's slots (ATTN_OFF at
    520,960, two residual slots), then the injection and staging words, the row scratch and h1's buffer ending at 562,944 at
    most, inside the one-row region; off, the layout and the region are today's."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop

    today, moved = rop.hub_layout(), rop.hub_layout(True)
    assert today == osh.HUB and set(moved) == set(today)
    names = list(fl.HUB)
    low, high = names[: names.index("XOUT_OFF")], names[names.index("XOUT_OFF"):] + ["INJA_OFF", "INJB_OFF", "STAGE_OFF"]
    assert all(moved[n] == today[n] for n in low) and moved["OUTP_OFF"] == today["OUTP_OFF"] == fl.HUB["GU_OFF"]
    assert today["XOUT_OFF"] == fl.HUB["IDS_OFF"] + 64 == 367_744 <= 374_336
    assert moved["XOUT_OFF"] == rop.REBASE_HIGH == 503_808 and moved["ATTN_OFF"] == 520_960
    assert [moved[n] for n in high] == sorted(moved[n] for n in high) and all(moved[n] % 64 == 0 for n in high)
    assert (moved["KEPT_OFF"] - moved["XOUT_OFF"]) // 8192 == 2 and moved["TOP_OFF"] - moved["KEPT_OFF"] == 128
    assert moved["STAGE_OFF"] - moved["INJA_OFF"] == today["STAGE_OFF"] - today["INJA_OFF"] == 128
    assert set(rop.rebased_defines()) == set(high)
    for mask in (0, route_reduce.H1, route_reduce.ALL):
        end = rop.rebased_end(mask)
        assert end <= osh.HUB_BYTES and rop.regions(5, mask, rebase=True) == (osh.HUB_BYTES, rop.regions(5, mask)[1])
    assert rop.rebased_end(route_reduce.ALL) - rop.REBASE_HIGH == 59_136  # the rows program's ROUTE_HIGH
    with pytest.raises(ValueError):
        rop.regions(1, rebase=True)
    # the row scratch and h1's buffer follow STAGE_OFF in the hub, so they move with it
    assert "constexpr uint32_t RH_ROWS = STAGE_OFF + 100 * 64" in (BLOCKS / "route_hub.hpp").read_text()
    probe = _load_probe("gdn_rows_launch_probe")
    cli = probe.Form("rows", 4, fused=True, lean_gates=True, sender_gates=True)
    got = probe.parse_builds("tile+x4+ids,tile+x4+ids+rebase", cli, 5)
    assert [b[4] for b in got] == [probe.Opts(ids=True), probe.Opts(ids=True, rebase=True)]
    assert got[1][4].label() == "union CB ids, rebased hub layout"


def test_gdn_rows_union_ids():
    """The rows program's CB ids (union_ids): V on UNION_V_CB and the rows in one tile on row_tile.UNION_IDS, above the QSA
    attention's ids on the same cores (0 to 10) and apart from the route's F, W, ACT and OUT; the defaults stay V_CB and
    row_tile.IDS, and the streamer kernel takes all three ids only as named args (the R4 launch's builds with the option off
    compile to the base's binaries)."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import row_tile
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop

    attention = set(range(11))
    union = {rop.UNION_V_CB, *row_tile.UNION_IDS}
    assert len(union) == 3 and union.isdisjoint(attention | {fl.F_CB, fl.W_CB, fl.ACT_CB, fl.OUT_CB}) and max(union) < 32
    assert (rop.V_CB, row_tile.IDS) == (4, (5, 6)) and (rop.UNION_V_CB, row_tile.UNION_IDS) == (14, (15, 16))
    assert row_tile.named(3) == {"brisc": {"out8_cb": 6}, "trisc": {"act8_cb": 5, "out8_cb": 6}}
    assert row_tile.named(3, row_tile.UNION_IDS) == {"brisc": {"out8_cb": 16}, "trisc": {"act8_cb": 15, "out8_cb": 16}}
    for bad in ((5, 16), (14, 15), (6, 5)):
        with pytest.raises(ValueError):
            row_tile.named(3, bad)
    rs = _code(BLOCKS / "route_streamer.hpp") + _code(rop.STREAMER_KERNEL)
    for name in ("v_cb", "act8_cb", "out8_cb"):
        assert f'get_named_compile_time_arg_val("{name}")' in rs or f'CTA("{name}")' in rs, name
    assert not re.search(r"\bcb_\w+\((4|5|6|14|15|16)\b", rs)
    src = (Path(rop.__file__)).read_text()
    assert "v_cb = UNION_V_CB if union_ids else V_CB" in src and "streamer_named(r, rows, i, hold, v_cb)" in src


def test_gdn_rows_split_links():
    """The fabric core's links (``links``, forward then backward): the R4 launch's default is link 0 both ways; SPLIT_LINKS is
    layer_route's split (the route forward on link 0, backward on link 1); the forward connection takes links[0], the backward
    links[1], and no other pair is taken."""

    import inspect

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop

    assert rop.LINK == 0 and rop.SPLIT_LINKS == (0, 1)
    src = inspect.getsource(rop.program)
    assert "setup_fabric_connection(rk.node, nodes[rank - 1], links[1], seed, conn)" in src
    assert "setup_fabric_connection(rk.node, nodes[rank + 1], links[0], seed, conn)" in src
    assert "links: tuple = (LINK, LINK)" in src and "not in ((LINK, LINK), SPLIT_LINKS)" in src


@pytest.mark.parametrize("rows", [2, 3, 5])
def test_gdn_rows_v_in_hub_range(rows):
    """V in the hub range (v_hub): the streamers' buffers lose v_bytes (fifty BFP4 W2 units a row), the five-row streamer comes to
    the rows program's budget less its QSA buffers, and V fits in the range's first 374,336 bytes (b1/ROWS_PROGRAM.md 2.4) at
    every R up to R_MAX (5); a buffer backed by a tensor takes no L1 for buffers in cb_bytes; v_hub is a rows > 1 mode."""

    from models.demos.blackhole.qwen38_flash_next.persistent import bfp
    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import row_tile
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop

    assert rop.v_bytes(rows) == 10 * fl.N_SEL * rows * bfp.BFP4_TILE_BYTES == 57600 * rows
    assert rop.V_HUB_OFFSET == 0 and rop.v_bytes(5) == 288000 <= 374336  # R_MAX = 5
    for head, split in (("scan", 4), ("rows", 2), ("rows", 4)):
        off = rop.buffers(rows, head=head, split=split, tile8=True)
        on = rop.buffers(rows, head=head, split=split, tile8=True, v_hub=True)
        assert on == {**off, "streamer": off["streamer"] - rop.v_bytes(rows)}
    assert rop.buffers(rows, tile8=True, v_hub=True)["streamer"] == 326400 + 69120 + 1280 + row_tile.BYTES == 405504
    with pytest.raises(ValueError):
        rop.buffers(1, v_hub=True)

    def cb(size, backed):
        rg = types.SimpleNamespace(start=types.SimpleNamespace(x=0, y=0), end=types.SimpleNamespace(x=1, y=0))
        return types.SimpleNamespace(total_size=size, has_buffer=lambda: backed,
                                     core_ranges=types.SimpleNamespace(ranges=lambda: [rg]))

    assert rop.cb_bytes([cb(100, False), cb(rop.v_bytes(rows), True)], (1, 0)) == 100
    assert rop.cb_bytes([cb(100, False)], (2, 0)) == 0


def test_gdn_rows_v_in_hub_refusals():
    """v_in_hub refuses a tensor that is not the hub range over every streamer (no shard spec, a shard grid without one of the
    streamers, another dtype) and an offset that is unaligned or runs V past the range's bytes a core, before it builds a
    buffer (the mock probe's --v-hub builds it from the real tensor and checks the range's address)."""

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.persistent import bench
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop

    n = 565376
    every = bench.crs([(x, y) for y in range(10) for x in range(11)])
    st = bench.crs([(0, 0), (1, 0), (3, 4)])

    def tensor(grid, dtype=ttnn.uint32, spec=True):
        sp = types.SimpleNamespace(grid=grid, shape=(1, n // 4)) if spec else None
        return types.SimpleNamespace(dtype=dtype, memory_config=lambda: types.SimpleNamespace(shard_spec=sp))

    for bad, kw in ((tensor(every, spec=False), {}), (tensor(bench.crs([(0, 0), (1, 0)])), {}), (tensor(every, ttnn.bfloat16), {}),
                    (tensor(every), {"offset": 8}), (tensor(every), {"offset": n - rop.v_bytes(5) + 16})):
        with pytest.raises(ValueError):
            rop.v_in_hub(rop.UNION_V_CB, 5, st, bad, **kw)


def test_hub_range_probe_pattern(monkeypatch):
    """hub_range_probe's chip check on a fake L1: every core's pattern written at the tensor's address and read back through the
    NoC and through the tensor (each chip's shards in any order) passes; a core whose shard is elsewhere, or a shard that holds
    another core's words, fails it."""

    import torch

    probe = _load_probe("hub_range_probe")
    n_bytes, at = 4096, 0x10000
    cores = [(x, y) for y in range(2) for x in range(3)]
    geo = types.SimpleNamespace(grid=(3, 2), noc={c: (c[0] + 1, c[1] + 2) for c in cores}, device_ids=[0, 1])
    order = [cores[i] for i in (4, 0, 5, 2, 1, 3)]  # the shards' cores, in an order of the tensor's own
    l1 = {}
    moved = {"core": None}

    def write_to_core(d, x, y, addr, data):
        l1.setdefault((d, x, y), bytearray(1 << 20))[addr : addr + len(data)] = data

    def read_from_core(d, x, y, addr, n):
        return bytes(l1[(d, x, y)][addr : addr + n])

    def shard_rows(d):
        rows = []
        for core in order:
            base = at + (64 if core == moved["core"] else 0)  # a shard elsewhere on its core
            rows.append(np.frombuffer(bytes(l1[(d, *geo.noc[core])][base : base + n_bytes]), np.uint32).astype(np.int64))
        return torch.from_numpy(np.stack(rows).reshape(1, 1, len(order), n_bytes // 4))

    monkeypatch.setattr(probe.ttnn.cluster, "write_to_core", write_to_core, raising=False)
    monkeypatch.setattr(probe.ttnn.cluster, "read_from_core", read_from_core, raising=False)
    monkeypatch.setattr(probe.ttnn, "get_device_tensors", lambda t: [0, 1])
    monkeypatch.setattr(probe.ttnn, "to_torch", lambda d: shard_rows(d))
    t = types.SimpleNamespace(buffer_address=lambda: at)
    assert probe.check_pattern(None, geo, t, n_bytes) == []
    moved["core"] = cores[5]
    found = probe.check_pattern(None, geo, t, n_bytes)
    assert found and all("chip" in f for f in found) and any("no core's pattern" in f or "differs" in f for f in found)
    moved["core"] = None
    order[1] = order[0]  # one core's shard twice, another's never
    assert any("not every core's once" in f for f in probe.check_pattern(None, geo, t, n_bytes))


def test_gdn_head_rows_ring_history():
    """GDN_HR_RING: GdnHeadRows reads its conv history from the ring's three older slots (two more NCRISC address args after the
    history's, every slot through the first's accessor args), stages three 64-byte pieces a face column (36 pages of CB_HIST,
    1,536 bytes more a head core) and copies each slot's row 0 to window rows 0, 1 and 2: the default's bytes in the default's
    places.  The stamps follow the staging (STAMP_OFFSET = HIST_BYTES, the default's 3,072 without the define) and the reader's
    prefix writes find their args two words later."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import head_rows

    k = _code(BLOCKS / "gdn_head_rows.hpp")
    off, on = _rows_view(k, False, "GDN_HR_RING"), _rows_view(k, True, "GDN_HR_RING")
    assert "hist1_addr" not in off and "HIST_SLOT_PIECE" not in off and "constexpr uint32_t HIST_BYTES = 2 * QKV_TILES * HIST_PIECE;" in off
    assert "STAMP_OFFSET = HIST_BYTES" in k and "ADDR_ARGS = 6;" in off and "ADDR_ARGS = 8;" in on
    assert on.count("noc_async_read(hist") == 3 and "hist1.get_noc_addr(ids[t], s * FACE_BYTES)" in on
    assert "win_l1 + block_offset(t) + s * FACE_BYTES + k * HALF_ROW, HALF_ROW" in on
    assert head_rows.HIST_SLOT_PIECE == 64 and head_rows.hist_pages() == 24 and head_rows.hist_pages(True) == 36
    for rows, split in ((2, 4), (3, 4), (5, 4), (5, 2)):
        assert head_rows.l1(rows, split, ring=True) - head_rows.l1(rows, split) == 1536
        assert ("GDN_HR_RING", "1") in head_rows.defines(rows, split, ring=True)
        assert all(n != "GDN_HR_RING" for n, _ in head_rows.defines(rows, split))


def test_gdn_rows_probe_alternate(monkeypatch, capsys):
    """gdn_rows_launch_probe's --alternate on fake device calls: each launch's view from synthetic hub stamps across the clock's
    wrap (hub 0's wait for the heads and for their reads, its step to its last stamp, the last hub's end, the start on the host's
    clock), every launch checked, each build's medians and the paired differences printed, and a launch that differs fails it.
    With --one-row-rect, row 0 alone with the hub's one rectangle runs beside row 0 alone, the two in turns, and is paired
    against it, with or without R-row builds."""

    probe = _load_probe("gdn_rows_launch_probe")
    mhz, T = 1000.0, (1 << 32) - 5000  # hub 0 starts 5 us before the wall clock wraps
    step = {"1 row": 80, "1 row after idle": 80, "a": 85, "b": 80}  # us
    now = {"build": None}
    hubs = {(5, 11): 0, (6, 2): 1}

    def words_at(dev, noc, addr, n):
        h, s = hubs[noc], step[now["build"]]
        w = np.zeros(n, np.int64)
        if h == 0:
            w[31], w[30], w[29] = T, T + 30000, T + 10000
            w[:18] = T + 30000 + np.arange(18) * (s * 1000 // 17)
            w[17] = T + (30 + s) * 1000
        else:
            w[31], w[30], w[0] = T + 1000, T + 31000, T + 31000
            w[1:17] = T + 31000 + np.arange(1, 17) * 1000
            w[17] = T + (36 + s) * 1000
        return w % (1 << 32)

    call = 10**9

    def timed_launch(pr, prog, tensors, hub_list, timeout, what):
        now["build"] = what.split(",")[0]
        assert hub_list == ([(4, 9)] if now["build"].startswith("1 row") else [(4, 9), (5, 0)])
        return {"pairs": [(call + 5000, T - 2000)] * 2, "call": call, "enqueue_us": 3.0}

    bad = {"on": False}

    def check_rows(routes, prefix, out_rows, zero_state, refs):
        return {"row 0 rout": 0, "row 1 gated": 3 if bad["on"] and now["build"] == "b" else 0, "pad rows": 0}

    monkeypatch.setattr(probe, "words_at", words_at)
    monkeypatch.setattr(probe, "timed_launch", timed_launch)
    monkeypatch.setattr(probe, "check_one", lambda route, out1, state, ref: {"rout": 0, "state": 0})
    monkeypatch.setattr(probe, "check_rows", check_rows)
    monkeypatch.setattr(probe.ttnn, "deallocate", lambda x: None)
    monkeypatch.setattr(probe.bench, "wall_clock_mhz", lambda d, x, y: mhz)
    geo = types.SimpleNamespace(device_ids=[0, 1], noc={(4, 9): (5, 11), (5, 0): (6, 2)}, ctrl_noc=(5, 11))
    rects = []  # each one-row launch's rect, in order

    def one_row(*x, rect=False):
        rects.append(rect)
        return "prog", [], None

    pr = types.SimpleNamespace(rows=2, geo=geo, one=types.SimpleNamespace(hub=0x1000), p1=types.SimpleNamespace(hubs=[(4, 9)]),
                               placement=lambda form: types.SimpleNamespace(hubs=[(4, 9), (5, 0)]), route_inputs=lambda inp, r: (r,) * 4,
                               state=lambda: "state", one_row=one_row, rows_launch=lambda *x, **k: ("prog", [], None))
    ctx = types.SimpleNamespace(inp=None, proj1=[None], ring=[None] * 4, newest=[None], proj_rows=None, history=None, zero_state=None,
                                fresh_one=lambda: "out1", fresh_rows=lambda: ("prefix", "rows"))
    form = probe.Form("rows", 4)
    builds = [("a", form, False, 0, probe.Opts()), ("b", form, True, 30, probe.Opts(ids=True, links=True))]
    a = types.SimpleNamespace(alternate=2, timeout=1.0, one_row_rect=False)
    monkeypatch.setattr(probe.time, "sleep", lambda s: None)
    recs = {}
    assert probe.alternate(pr, a, ctx, [{}, {}], recs, builds)
    out = capsys.readouterr().out
    assert "PROBE alt: 2 rounds, every launch's outputs equal to their references" in out
    assert ("PROBE alt a: chip 0's step median 85.0 us (min 85.0, max 85.0); the last chip's start to the last end 121.0 (min 121.0, "
            "max 121.0); hub 0's wait for the heads, chip 0 30.0, the slowest chip's 30.0; to their reads 10.0; hub 0's start to the last "
            "hub's end, chip 0 121.0") in out
    assert "PROBE alt a segments (chip 0): u out 5.0, GRD in 5.0" in out and "tail X12 5.0, tail block_in out 5.0" in out
    assert "PROBE alt b hubs (chip 0, us from hub 0's start; rows 0..1): start 0.0 1.0; heads' handoffs 30.0 31.0; step start 30.0 31.0; end 110.0 116.0" in out
    assert ("PROBE alt b minus a, paired by round (2): chip 0's step -5.0 us (rounds -5.0 -5.0); last start to last end -5.0 (rounds -5.0 "
            "-5.0); hub 0's wait for the heads (chip 0) +0.0; hub 0's start to the last hub's end (chip 0) -5.0") in out
    assert "PROBE alt 1 row after idle: chip 0's step median 80.0 us" in out
    assert "PROBE alt a hub stamps (chip 0, us from hub 0's start, median; rows 0..1): u out 35.0 32.0; GRD in 40.0 33.0" in out
    assert "PROBE alt a hub segments (chip 0, us, median; rows 0..1): u out 5.0 1.0; GRD in 5.0 1.0" in out
    assert "tail block_in out 5.0 74.0" in out
    assert "PROBE alt b minus a hub segments (chip 0, us, paired by round; rows 0..1): u out -0.3 +0.0" in out
    assert "tail block_in out -0.3 -5.0" in out and "PROBE alt 1 row hub stamps" not in out
    launches = recs["alternate"]["launches"]
    assert [v["build"] for v in launches] == ["1 row", "1 row after idle", "a", "b", "1 row", "1 row after idle", "b", "a"]
    v = launches[2]
    assert v["start"] == [7.0, 7.0] and v["end"] == [128.0, 128.0] and v["wait"] == [30.0, 30.0] and v["step"] == [85.0, 85.0]
    assert recs["alternate"]["builds"][1] == ("b", form._asdict(), True, 30, {"ids": True, "links": True, "vhub": False, "rebase": False, "fine": False, "rect": False})
    assert rects == [False] * 4 and "1 row rect" not in out
    # --one-row-rect: row 0 alone with the hub's one rectangle next to row 0 alone, the two in turns, and paired against it
    a.one_row_rect, step["1 row rect"], recs = True, 78, {}
    rects.clear()
    assert probe.alternate(pr, a, ctx, [{}, {}], recs, builds)
    out = capsys.readouterr().out
    assert [v["build"] for v in recs["alternate"]["launches"]] == ["1 row", "1 row rect", "1 row after idle", "a", "b",
                                                                   "1 row rect", "1 row", "1 row after idle", "b", "a"]
    assert rects == [False, True, False, True, False, False]
    assert "PROBE alt 1 row rect: chip 0's step median 78.0 us" in out and "PROBE alt b minus a, paired by round (2)" in out
    assert "PROBE alt 1 row rect minus 1 row, paired by round (2): chip 0's step -2.0 us (rounds -2.0 -2.0)" in out
    assert probe.alternate(pr, a, ctx, [{}, {}], {}, [])  # with --one-row-rect alone: the one-row launches, no R-row build
    out = capsys.readouterr().out
    assert "PROBE alt 1 row rect minus 1 row, paired by round (2)" in out and "PROBE alt a" not in out
    a.one_row_rect = False
    bad["on"] = True
    assert not probe.alternate(pr, a, ctx, [{}, {}], {}, builds)
    assert "PROBE alt b, round 0: DIFFERS in row 1 gated (3 bits)" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ rows in one tile (b1/ROWTILE.md)

ROW_TILE_CALLS = ("unit8<", "out8(off, word", "RowTile::shape(", "mm_init8(F_CB)", "Gather8::on()", "Gather8::off()")


def _code(path: Path) -> str:
    return "\n".join(re.sub(r"//.*", "", line) for line in path.read_text().splitlines())


def _load_probe(name: str):
    """A chip probe's module, imported for its host helpers (its import puts PYTHONPATH on sys.path: undone after)."""

    path = list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location(name, HERE / "b1/probes" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = path
    return mod


def test_route_streamer_row_tile_switch():
    """Rows in one tile is RS_ROW_TILE's: RouteStreamer's new template arguments come last and default to 0, every call into it
    sits in a constexpr branch on them, and without the define the rows kernels' argument macros are empty (a mock build of the
    rows kernels with the switch off gave every RISC the base's binary); the other streamer kernels never name it."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import row_tile
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop

    rs = _code(BLOCKS / "route_streamer.hpp")
    assert re.search(r"bool tensor_ack_ = false, uint32_t rows_ = 1,\s*uint32_t out8_cb_ = 0>", rs)
    assert re.search(r"uint32_t maxu_ = 0, uint32_t act8_cb_ = 0,\s*uint32_t out8_cb_ = 0>", rs)
    lines = rs.splitlines()
    for at, line in enumerate(lines):
        for call in ROW_TILE_CALLS:
            if call in line and "static" not in line:
                guard = next(lines[j] for j in range(at, -1, -1) if "if constexpr (" in lines[j])
                assert "RT8" in guard or "CT::out8_cb != 0" in guard, f"{call} at line {at + 1} outside the switch's branches"
    off, on = _rows_view(rs, False, "RS_ROW_TILE"), _rows_view(rs, True, "RS_ROW_TILE")
    assert "#define RS_ROW_TILE_WRITER_ARGS\n" in off + "\n" and "#define RS_ROW_TILE_COMPUTE_ARGS\n" in off + "\n"
    assert "get_named_compile_time_arg_val" not in off.split("#define RS_ROW_TILE_WRITER_ARGS")[1].split("namespace")[0]
    names = row_tile.named(5)
    assert re.findall(r'RS_ROW_TILE_WRITER_ARGS , get_named_compile_time_arg_val\("(\w+)"\)', on) == list(names["brisc"])
    compute = re.search(r"#define RS_ROW_TILE_COMPUTE_ARGS (.*)", on).group(1)
    assert re.findall(r'get_named_compile_time_arg_val\("(\w+)"\)', compute) == list(names["trisc"])
    for kernel in (rop.STREAMER_KERNEL, HERE / "b1/probes/kernels/route_rows_kernel.cpp"):
        src = _code(kernel)
        assert 'CTA("rows") RS_ROW_TILE_WRITER_ARGS>' in src and src.count("RS_ROW_TILE_COMPUTE_ARGS>") == 1
        assert src.count("RS_ROW_TILE") == 2
    for other in ("layer_route", "attention_route", "gdn_route"):
        src = (HERE / "b1/fused_ops" / other / "kernels" / f"{other}_streamer_kernel.cpp").read_text()
        assert "RS_ROW_TILE" not in src and "out8" not in src and "act8" not in src


def test_row_tile_args():
    """The switch's named args and buffers: CBs apart from the streamers' five, one 8x32 bf16 page for in0's geometry (the
    gather writes no tile), eight fp32 output pages (a dest acquire's), and a rows > 1 mode only; adding them copies the args."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import row_tile
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop

    assert {row_tile.ACT8_CB, row_tile.OUT8_CB}.isdisjoint({fl.F_CB, fl.W_CB, fl.ACT_CB, fl.OUT_CB, rop.V_CB})
    assert row_tile.ACT8_CB != row_tile.OUT8_CB and row_tile.ACT8_PAGES == 1 and row_tile.OUT_PAGES == 8
    assert row_tile.BYTES == 512 + 8 * 1024 == 8704
    with pytest.raises(ValueError):
        row_tile.named(1)
    base = {"brisc": {"rows": 3}, "trisc": {"rows": 3}, "ncrisc": {"rows": 3}}
    out = row_tile.add_named(base, 3)
    assert base == {"brisc": {"rows": 3}, "trisc": {"rows": 3}, "ncrisc": {"rows": 3}}
    assert out["brisc"] == {"rows": 3, "out8_cb": row_tile.OUT8_CB} and out["ncrisc"] == {"rows": 3}
    assert out["trisc"] == {"rows": 3, "act8_cb": row_tile.ACT8_CB, "out8_cb": row_tile.OUT8_CB}


@pytest.mark.parametrize("rows", [2, 3, 5])
def test_row_tile_fits(rows):
    """The streamers' buffers with the switch on (the mock builds' 520704, 578304 and 693504 bytes) still fit beside the route's
    lockstep L1 grown by the rows' regions (test_gdn_rows_launch_fits's budget)."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import row_tile
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop

    hub, act = rop.regions(rows)
    extra = (hub - osh.HUB_BYTES) + (act - fl.ACT_BYTES)
    streamer = rop.buffers(rows)["streamer"] + row_tile.BYTES
    assert streamer == {2: 520704, 3: 578304, 5: 693504}[rows]
    assert streamer + extra <= 816 * 1024


def _stage_model(region: bytes, rows: int, stride: int, t: int, tile: bytes) -> bytes:
    """The probe's staging (rowtile_probe_kernel.cpp's stage<rows, stride>, into zeroed rows R - 7) on bytes, from row_tile.hpp's
    constants: row r's 1x32 tile t at (r stride + t) 64 into rows 0 .. R - 1 of an 8x32 tile, its values 0-15 at ROW r and 16-31
    at FACE + ROW r."""

    rt = (BLOCKS / "row_tile.hpp").read_text()
    face, row = (int(re.search(rf"\b{k} = (\d+)", rt).group(1)) for k in ("FACE", "ROW"))
    out = bytearray(tile)
    for r in range(rows):
        src = region[(r * stride + t) * 64 : (r * stride + t + 1) * 64]
        out[row * r : row * r + 32] = src[:32]
        out[face + row * r : face + row * r + 32] = src[32:]
    for f in range(2):
        out[f * face + row * rows : f * face + 8 * row] = bytes((8 - rows) * row)
    return bytes(out)


@pytest.mark.parametrize("rows", [2, 3, 5])
def test_row_tile_layouts(rows):
    """The probe's host layouts agree with the kernels' address arithmetic: its 8x32 activation tiles are what its staging makes
    of the rows' 1x32 tiles, and its reading of an 8x32 fp32 output gives each row the two 64-byte halves BRISC sends that row
    (row_tile.hpp's OUT_ROW and OUT_FACE)."""

    import torch

    probe = _load_probe("rowtile_probe")
    rng = np.random.default_rng(rows)
    stride, k8 = 7, 5
    acts = torch.from_numpy(rng.standard_normal((rows, stride * 32)).astype(np.float32)).bfloat16()
    region = probe.bf16_bytes(acts)
    staged = b"".join(_stage_model(region, rows, stride, t, bytes(range(256)) * 2) for t in range(k8))
    assert staged == probe.pre8_tiles(acts, rows, k8)
    rt = (BLOCKS / "row_tile.hpp").read_text()
    out_face, out_row = (int(re.search(rf"\b{k} = (\d+)", rt).group(1)) for k in ("OUT_FACE", "OUT_ROW"))
    page = rng.integers(0, 2**32, 256, dtype=np.uint32).tobytes()
    got = probe.outputs(page, "m1", rows, 0)
    for r in range(rows):
        sent = page[out_row * r : out_row * (r + 1)] + page[out_face + out_row * r : out_face + out_row * (r + 1)]
        assert got[0, r].tobytes() == sent


def _gather_model(region: bytes, rows: int, stride: int, t: int) -> tuple[bytes, dict]:
    """RowTile::Gather<stride>::matmul<rows>'s source B on bytes, and its address counters after it: the header's own sequence of
    UNPACR, SETADCXY and SETADCZW instructions (in order, the loops' counts from their conditions) and its descriptor, stride and
    X end values, run through tt-isa-documentation's UNPACR model for uncompressed bf16 (a run of X end + 1 values from value
    ((Z YDim + Y) XDim) after the base, into source B from byte ch1 Y Ystride + ch1 Z Zstride, 32 bytes a row; Zstride 512, as
    configure_unpack_AB sets it for bf16).  The base is row 0's K tile t, ZEROSRC zeroes the bank first.  Returns source B's
    rows 0-7 and 16-23 as an 8x32 tile (face 0, then face 1)."""

    rt = _code(BLOCKS / "row_tile.hpp")
    assert "ZINC = 2 * STR <= 255 ? 1 : (STR <= 255 ? 2 : 3);" in rt and "YDIM = 2 * STR / ZINC;" in rt
    assert "ADDR = (1 << 6) | ZINC;" in rt  # ch1 Y + 1, ch0 Z + ZINC
    zinc = 1 if 2 * stride <= 255 else (2 if stride <= 255 else 3)
    ydim = 2 * stride // zinc
    assert (2 * stride) % zinc == 0 and 2 <= ydim <= 255
    xdim = int(re.search(r"TileDescriptor_ADDR32, 0, 0xffff0000>\((\d+)u << 16\)", rt).group(1))
    assert re.search(r"TileDescriptor_ADDR32 \+ 1, 0, 0xff>\(YDIM\)", rt)
    ystride = int(re.search(r"Ystride_RMW>\((\d+)\)", rt).group(1))
    run = int(re.search(r"TTI_SETADCXX\(p_setadc::UNP_B, (\d+), 0\)", rt).group(1)) + 1
    body = rt[rt.index("void matmul(uint32_t act"):]
    body = body[: body.index("TT_MOP(")]
    assert body.count("UNP_ZEROSRC") == 1
    ch0, ch1 = {"Y": 0, "Z": 0}, {"Y": 0, "Z": 0}
    srcb = bytearray(64 * 32)
    base = 64 * t
    count = 1
    for line in body.splitlines():
        if line.strip().startswith("for ("):
            count = {"r < R;": rows, "r + 1 < R;": rows - 1}[re.search(r"(r < R;|r \+ 1 < R;)", line).group(1)]
            continue
        if "TTI_UNPACR(SrcB, ADDR," in line:
            for _ in range(count):
                first = ((ch0["Z"] * ydim + ch0["Y"]) * xdim) * 2
                out = ch1["Y"] * ystride + ch1["Z"] * 512
                assert out % 32 == 0 and first % 32 == 0 and run == 16
                srcb[out : out + 2 * run] = region[base + first : base + first + 2 * run]
                ch1["Y"], ch0["Z"] = ch1["Y"] + 1, ch0["Z"] + zinc
        elif "TTI_SETADCXY(p_setadc::UNP_B," in line:
            y1, _x1, y0, _x0, mask = (int(v, 0) for v in re.search(r"UNP_B, ([^)]*)\)", line).group(1).split(","))
            if mask & 2:
                ch0["Y"] = y0
            if mask & 8:
                ch1["Y"] = y1
            assert not mask & 5  # the X counters (the run) stay
        elif "TTI_SETADCZW(p_setadc::UNP_B," in line:
            _w1, z1, _w0, z0, mask = (int(v, 0) for v in re.search(r"UNP_B, ([^)]*)\)", line).group(1).split(","))
            if mask & 1:
                ch0["Z"] = z0
            if mask & 4:
                ch1["Z"] = z1
        count = 1
    return bytes(srcb[: 8 * 32] + srcb[16 * 32 : 24 * 32]), {"ch0": ch0, "ch1": ch1}


@pytest.mark.parametrize("rows", [2, 3, 5, 8])
def test_row_tile_gather(rows):
    """The unpacker's gather (row_tile.hpp's RowTile::Gather) builds, on source B, the 8x32 tile the probe's mode 1 lays out on
    the host: every row's K tile at the streamers' row pitch (STR = 354, ZINC 3 and YDim 236), and at pitches that take the
    other Z steps; its address counters end where the LLK's unpacks expect them (0), and the descriptor's YDim goes back to 1."""

    import torch

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

    probe = _load_probe("rowtile_probe")
    rng = np.random.default_rng(rows)
    for stride in (fl.ACT_BYTES // 64, 100, 200, 381):
        acts = torch.from_numpy(rng.standard_normal((rows, stride * 32)).astype(np.float32)).bfloat16()
        region = probe.bf16_bytes(acts)
        want = probe.pre8_tiles(acts, rows, stride)
        for t in (0, 1, stride // 2, stride - 1):
            got, counters = _gather_model(region, rows, stride, t)
            assert got == want[512 * t : 512 * (t + 1)], (stride, t)
            assert counters == {"ch0": {"Y": 0, "Z": 0}, "ch1": {"Y": 0, "Z": 0}}
    rt = _code(BLOCKS / "row_tile.hpp")
    off = rt[rt.index("void off()") :]
    assert "TileDescriptor_ADDR32 + 1, 0, 0xff>(1)" in off[: off.index("}")]


# ------------------------------------------------------------------------------------------------ the registry


def _ids():
    return types.SimpleNamespace(route_sem0=0, handoff=9, gdn_sem0=10, reads=12, prefetch=13, proj=14, gather=15, attention_sem0=7)


def test_registry_ids_match_the_ops():
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.attention_route import op as aop
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_route import op as gop

    g, a, mine = gop.ids(), aop.ids(), _ids()
    for k in ("route_sem0", "handoff", "gdn_sem0", "reads", "prefetch", "proj", "gather"):
        assert getattr(g, k) == getattr(mine, k), k
    assert a.attention_sem0 == mine.attention_sem0 and a.handoff == mine.handoff and a.route_sem0 == mine.route_sem0


def test_registry_on_todays_programs():
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import registry as R

    geo = R.plain_geometry()
    # today's one-step route hub lets BRISC pop the tail's injection page and the compute pop the pair's: two acknowledgers of
    # CB_INJ (lesson 1), safe only while a launch runs one step; RUN_STEPS (and the block) leave it to the compute alone
    for reg in (R.today_gdn_route(geo, _ids()), R.today_attention_route(geo, _ids())):
        problems = [p for p in reg.check() if not p.warn]
        assert [p.kind for p in problems] == ["lint.producer"] and "route.hub.10" in problems[0].text
    assert [p for p in R.today_gdn_route(geo, _ids(), steps=2).check() if not p.warn] == []


def test_registry_assigns_stage3_ids():
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import registry as R

    geo = R.plain_geometry()
    reg = R.stage3(geo)
    assert [p for p in reg.check() if not p.warn] == []
    ids = reg.ids()
    assert max(ids.values()) < R.SEM_IDS
    # the gather on the head cores and the LM head's DONE on its own core may share an id: nothing reaches across
    gather, lm = reg.sems["gather"], reg.sems["lm.done"]
    assert not (gather.cores & lm.cores)
    # the ids multicast over the grid are free everywhere else
    for name in ("prefetch", "proj"):
        s = reg.sems[name]
        assert all(o.id != s.id for o in reg.sems.values() if o is not s)
    per_core = Counter()
    for s in reg.sems.values():
        for c in s.cores | s.reach:
            per_core[c] += 1
    assert max(per_core.values()) <= 11  # at most 11 of the 16 ids on any core (the route hub: DONE 0..6, handoff, reads, prefetch, proj)


def test_registry_lints():
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import registry as R

    geo = R.plain_geometry()
    heads, every = geo["heads"], geo["every"]
    # lesson 9 / section 2: the LM head's DONE (15) on a head core of the split (gather 15)
    reg = R.Registry()
    reg.sem("gather", heads, fixed=15)
    reg.sem("lm.done", heads[:1], fixed=15)
    assert any(p.kind == "lint.reach" for p in reg.check())
    # a multicast over the grid onto a core where the id is another semaphore's
    reg = R.Registry()
    reg.sem("gdn0", heads, fixed=10)
    reg.sem("prefetch", [geo["ctrl"]], reach=every, fixed=10)
    assert any(p.kind == "lint.reach" for p in reg.check())
    # the registry's own assignment avoids it
    reg = R.Registry()
    a = reg.sem("gdn0", heads)
    b = reg.sem("prefetch", [geo["ctrl"]], reach=every)
    assert a != b and not reg.check()
    # lesson 3: RUN; lesson 4: a signal without acknowledged writes; lesson 7: two sizes in one kernel's range; budgets
    reg = R.Registry()
    reg.kernel("k", heads[:4], {"brisc": 1000}, blocks=("A", "B"), defines={"RUN": ("1", "A")}, prefixes={"A": "A_", "B": "B_"})
    reg.sem("s", heads[:1])
    reg.signal("s", "A", heads[:1], acked=False)
    reg.buf("f", heads[:2], 2048, 300, producer="ncrisc", acknowledger="trisc", fixed=0)
    reg.buf("f2", heads[2:4], 2048, 150, producer="ncrisc", acknowledger="trisc", fixed=0)
    reg.buf("inj", heads[:1], 4096, 1, producer="trisc", acknowledger=("trisc", "brisc"), drained=False)
    reg.kernel("big", [geo["ctrl"]], {"brisc": 40000, "trisc0": 31000})
    reg.l1_tensor("hub", 1500 * 1024)
    reg.sender(0, "k", 0, 1)
    reg.sender(0, "big", 0, 1)
    kinds = {p.kind for p in reg.check() if not p.warn}
    assert kinds == {"lint.define", "lint.signal", "lint.size", "lint.producer", "lint.drain", "budget.code", "budget.l1", "budget.fabric"}


# ------------------------------------------------------------------------------------------------ the layer table


def _random_launches(rng, layers=6):
    cores = [(x, y) for x in range(3) for y in range(2)]
    out = []
    for _ in range(layers):
        launch = {}
        for risc in ("ncrisc", "brisc", "trisc"):
            launch[risc] = [(c, [rng.randrange(1 << 32) for _ in range(rng.randrange(0, 40))]) for c in cores if rng.random() < 0.8]
        out.append(launch)
    return out


def test_layer_table_round_trip():
    from models.demos.blackhole.qwen38_flash_next.persistent import layer_table as lt

    rng = random.Random(7)
    launches = _random_launches(rng)
    table, lay = lt.pack(launches)
    assert table.dtype == np.uint32 and table.shape == (len(launches), lay.page_words)
    assert all(off % lt.ALIGN_WORDS == 0 and cap % lt.ALIGN_WORDS == 0 for off, cap in lay.sections.values())
    assert lt.same(lt.unpack(table, lay), launches)
    blob = table.tobytes()  # what goes to DRAM, page after page
    back = np.frombuffer(blob, np.uint32).reshape(table.shape)
    assert lt.same(lt.unpack(back, lay), launches)
    k = next(iter(lay.sections))
    assert lay.address(0x1000, 2, *k) == 0x1000 + 2 * lay.page_bytes + 4 * lay.sections[k][0]
    big = [dict(launches[0])]
    big[0]["brisc"] = [((0, 0), list(range(500)))]
    with pytest.raises(ValueError):
        lt.pack(big, lay=lt.Layout(lay.sections, lay.page_words, 1))


def test_layer_table_of_48_route_hub_steps():
    """The route hub's 48 layers of step arguments (the block's form, from today's per-variant layouts) in one table."""

    from models.demos.blackhole.qwen38_flash_next.persistent import cross_layer_plan as cl
    from models.demos.blackhole.qwen38_flash_next.persistent import layer_table as lt
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op

    hub = (5, 9)
    launches = []
    for l, (tail, proj, pre) in enumerate(cl.best_kinds()):
        defines, rt = todays_hub(int(pre), int(tail), int(proj), 24 if pre else 1, int(pre), 1)
        step = op.route_steps(rt, dict(defines), 1, signal=(0,) if tail and not cl.is_gdn(l + 1) else ())[0]
        launches.append({"ncrisc": [(hub, step)], "brisc": [(hub, step)], "trisc": [(hub, [step[op.A_FLAGS]])]})
    table, lay = lt.pack(launches)
    assert lay.page_words == 2 * 32 + 16  # 17 + 1 words in 32 for each data-movement RISC, 2 in 16 for the compute
    back = lt.unpack(table, lay)
    assert lt.same(back, launches)
    flags = [b["trisc"][0][1][0] for b in back]
    assert sum(1 for f in flags if f & op.F_SIGNAL) == 12  # layers 2, 6, ..., 46 hand the QSA layer after them its input
    assert all(bool(f & op.F_OUT) == cl.is_gdn(l) for l, f in enumerate(flags))


# ------------------------------------------------------------------------------------------------ the cross-layer weight plan


def test_cross_layer_plan_streams_every_tile_once():
    from models.demos.blackhole.qwen38_flash_next.persistent import cross_layer_plan as cl
    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

    kinds = cl.best_kinds()
    strips, banks, starts = cl.plan(kinds)
    seen = cl.coverage(strips, kinds)
    assert set(seen.values()) == {1}, "a weight tile streamed twice"
    # per owner layer and matrix, the tiles streamed fill whole (expert, column, k) rectangles
    by = {}
    for (who, mat, e, n, k) in seen:
        by.setdefault((who, mat, e), set()).add((n, k))
    for key, cells in by.items():
        ns, ks = {n for n, _ in cells}, {k for _, k in cells}
        assert len(cells) == len(ns) * len(ks), f"{key}: not a whole matrix block"
    mats = lambda l: {m for (w, m, _e) in by if w == l}
    for l in range(cl.LAYERS):
        assert {"grd0", "gru0", "rtr", "shg", "shd"} <= mats(l), l  # every layer's MLP pair, router and shared expert
        assert ("out" in mats(l)) == cl.is_gdn(l)  # a GDN layer's output projection
        assert ({"grd1", "gru1"} <= mats(l)) == (l >= 2)  # the attention pair, read by the launch before (layers 0, 1: today's code)
        assert ("prj" in mats(l)) == (cl.is_gdn(l) and l >= 2)  # the fused projection, by the launch before
    # one strip a streamer, launch after launch, units in the compute's order, whole ten-tile chunks
    for j, s in enumerate(strips):
        assert [u[0] for u in s.units] == sorted(u[0] for u in s.units)
        assert all(u[3] % 10 == 0 for u in s.units) and s.tiles == sum(u[2].tiles for u in s.units)
    assert banks == [sum(strips[i].tiles for i in range(b * fl.R, (b + 1) * fl.R)) for b in range(fl.BANKS)]
    offs = cl.bank_offsets(strips, 1088)
    for b in range(fl.BANKS):
        mine = sorted(o for o in offs if o[0] == b)
        assert all(mine[i][1] + mine[i][2] == mine[i + 1][1] for i in range(len(mine) - 1))


# ------------------------------------------------------------------------------------------------ the chip probe's comparison


def test_hub_probe_compare(tmp_path, capsys):
    sys.path.insert(0, str(HERE / "b1/probes"))
    try:
        import hub_probe
    finally:
        sys.path.pop(0)
    rng = np.random.default_rng(3)
    layers = rng.standard_normal((3, 48, 2560)).astype(np.float32)
    arrays = {"ids": np.arange(3), "logits": rng.standard_normal((3, 10)).astype(np.float32), "hidden": layers[:, -1], "final": layers[:, -1] * 2,
              "layers": layers}
    for name in ("a", "b", "c"):
        (tmp_path / name).mkdir()
    np.savez(tmp_path / "a/hybrid.npz", **arrays)
    np.savez(tmp_path / "b/hybrid.npz", **arrays)
    bad = dict(arrays, layers=layers.copy())
    bad["layers"][1, 7, 5] = np.nextafter(bad["layers"][1, 7, 5], np.float32(np.inf))  # one ulp
    np.savez(tmp_path / "c/hybrid.npz", **bad)
    (tmp_path / "b/hub_probe.json").write_text('{"mode": "blocks", "gdn": 36, "attention": 12, "gdn_variants": {}, "attention_variants": {}}')
    assert hub_probe.compare(tmp_path / "a", tmp_path / "b")
    assert not hub_probe.compare(tmp_path / "a", tmp_path / "c")
    assert "first at token 1, layer 7" in capsys.readouterr().out


def test_gdn_rows_probe_stamps_report(tmp_path, capsys):
    """gdn_rows_launch_probe's --stamps report on synthetic stamps: the medians, the pack thread's phases, the head cores on hub
    0's clock across the clock's wrap, the slowest launch, the records and the raw stamps saved."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import gdn_rows_launch_probe as probe

    rows, mhz, n_l, n_c, n_h = 2, 1000.0, 3, 2, 4
    raw = np.zeros((n_l, n_c, n_h, 5, 64), np.int64)
    hub = np.full((n_l, n_c), (1 << 32) - 3000, np.int64)  # the hub starts 3 us before the clock wraps
    for li in range(n_l):
        for ci in range(n_c):
            for hi in range(n_h):
                t0 = hub[li, ci] + 2000 + 100 * hi  # the core's reader start, 2 + 0.1 h us after the hub's
                put = lambda slot, word, us: raw[li, ci, hi].__setitem__((slot, word), (t0 + int(us * mhz)) % (1 << 32) | 1)
                put(0, 0, 0.0)
                for word, us in ((0, 0.5), (1, 2.0), (2, 4.0), (3, 8.0), (5, 30.0)):
                    put(4, word, us)
                for r in range(rows):
                    for k, us in enumerate((1.0, 2.0, 5.0, 6.0)):
                        put(4, 16 + 4 * r + k, 8.0 + 10.0 * r + us + (li == 2 and ci == 1) * 3.0 * r)
                put(1, 63, 32.0)
    waits = np.array([[30.0, 30.5], [30.2, 30.1], [30.4, 36.0]])
    recs = {}
    probe.report_stamps(raw, hub, waits, rows, mhz, recs, str(tmp_path))
    out = capsys.readouterr().out
    assert "3 launches x 2 chips x 4 head cores" in out and "writer hubs signalled 32.00 (32.00)" in out
    assert "row 0 decay 1.00 (1.00), row 0 delta 1.00 (1.00), row 0 outer 3.00 (3.00), row 0 read-out 1.00 (1.00)" in out
    assert "reader start median 2.15, latest 2.30" in out and "their hubs' signals median 34.15, latest 34.30" in out
    assert "the slowest launch (2, chip 1, hub 0's wait 36.00 us)" in out and "row 1 decay 8.00 (5.00)" in out and "gated norm 3.00 (6.00)" in out
    st = recs["stamps"]
    assert st["worst"] == {"launch": 2, "chip": 1, "core": 3} and st["phase_names"][0] == "gates"
    assert np.array_equal(np.load(tmp_path / "stamps.npy"), raw) and np.array_equal(np.load(tmp_path / "stamps_hub_starts.npy"), hub)


def test_all_kept_skips_only_what_the_rounds_keep():
    """qstep.all_kept (the kernels' qc_all_kept) holds only where the rounds keep every scored slot, padding included, so the
    fast path's lists (every complete block) are the rounds' lists; and it stops at 2,048 tokens (512 blocks of 4)."""

    import numpy as np

    from models.demos.blackhole.qwen38_flash_next.persistent import qstep
    from models.demos.blackhole.qwen38_flash_next.persistent.select import host_select

    k = 512
    rng = np.random.default_rng(5)
    assert qstep.all_kept(0, k) and qstep.all_kept(2046, k) and qstep.all_kept(2047, k)
    assert not qstep.all_kept(2051, k)  # 513 complete blocks: 17 tile rows
    for position in (0, 2, 3, 50, 51, 127, 1000, 2043, 2047, 2051, 2100, 4095):
        complete = (position + 1) // 4
        slots = -(-complete // 32) * 32
        bits = np.full(slots, 0xC2C8, np.uint16)  # a block that is not complete scores -100
        raw = rng.choice([-300.0, -100.0, -2.0, 0.0, 0.5, 0.5, 3.25, 7.0], size=complete) + rng.normal(0, 1e-3, complete)
        if complete:
            bits[:complete] = (np.asarray(raw, np.float32).view(np.uint32) >> 16).astype(np.uint16)
        kept = host_select(bits, k)["set"]
        if qstep.all_kept(position, k):
            assert len(kept) == slots, position  # every slot, so the emit keeps every complete block
        else:
            assert len(kept) == k and slots > k, position


# ------------------------------------------------------------------------------------------------ qsa_rows (stage S4)


def test_qsa_rows_layout_matches_the_header():
    """qsa_rows.hpp's region numbers are op.py's (the kernels and the host agree on every offset), and the parts aliased in PART fit."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    s, h = qr.header_layout()
    assert s.pop("R_MAX") == h.pop("R_MAX") == qr.R_MAX
    assert s == qr.S
    assert h == qr.H
    assert qr.header_union() == qr.U
    assert qr.H["PRE_END"] <= qr.H["PART"] + 40 * 8192 and qr.H["OUT"] + qr.R_MAX * 4096 <= qr.H["PART"] + 40 * 8192
    assert qr.H["WIN0"] >= qr.H["PART"] + 40 * 8192 and qr.H["TMP"] == qr.H["WIN0"] + qr.R_MAX * qr.H["WIN"]


def test_qsa_rows_places_stay_in_their_rows():
    """Every projection output tile of every row lands in that row's front window or its RAW slot, and no two land on the same
    bytes; row r's window holds the one-row launch's slot layout (qstep.row_places) moved by r windows."""

    from models.demos.blackhole.qwen38_flash_next.persistent import qstep
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    for q in (0, 5, 11):
        seen = set()
        for r in range(qr.R_MAX):
            win = (qr.H["WIN0"] + r * qr.H["WIN"], qr.H["WIN0"] + (r + 1) * qr.H["WIN"])
            raw = (qr.H["RAW"] + (q * qr.R_MAX + r) * qr.RAW_ROW, qr.H["RAW"] + (q * qr.R_MAX + r + 1) * qr.RAW_ROW)
            for n in range(120):
                first, second, stride = qr.rows_places(n, q)
                for at in (first, second):
                    if not at:
                        continue
                    at += r * stride
                    lo, hi = raw if 4 <= n < 8 else win
                    assert lo <= at and at + 128 <= hi, (q, r, n)
                    assert at not in seen, (q, r, n)
                    seen.add(at)
                if not 4 <= n < 8:
                    one = qstep.row_places(n, 0, q)[0]
                    assert first - qr.H["WIN0"] == one - qstep.QH["SLOT"]
                    assert qr.window(r) + one == first + r * stride


def test_qsa_rows_padding_keeps_each_rows_lists():
    """The launch at R rows scores the key tile rows of its last row's complete blocks once for every row, and a row marks a block
    not complete at its own position -100, as the one-row launch marks its padding: the rule (select.host_select) keeps the same
    blocks for the row either way.  A row whose blocks all fit in K takes every complete block (qc_all_kept), as the one-row does."""

    from models.demos.blackhole.qwen38_flash_next.persistent import qstep
    from models.demos.blackhole.qwen38_flash_next.persistent.select import host_select

    k, rng = 512, np.random.default_rng(11)
    for P in (2040, 2045, 2046, 2047, 2048, 2049, 2050, 2051, 2120, 4093, 8188, 8189, 8190, 8191):
        for R in (2, 3, 5):
            complete_max = (P + R) // 4
            scores = rng.choice([0.0, 0.25, 0.25, 1.5, 3.0], size=complete_max) + np.where(rng.random(complete_max) < 0.5, 0.0, rng.random(complete_max))
            bits = (np.asarray(scores, np.float32).view(np.uint32) >> 16).astype(np.uint16)
            for r in range(R):
                p = P + r
                complete = (p + 1) // 4
                if qstep.all_kept(p, k):
                    continue
                one = np.full(-(-complete // 32) * 32, 0xC2C8, np.uint16)
                one[:complete] = bits[:complete]
                rows = np.full(-(-complete_max // 32) * 32, 0xC2C8, np.uint16)
                rows[:complete] = bits[:complete]
                want, got = host_select(one, k)["set"], host_select(rows, k)["set"]
                assert np.array_equal(want[want < complete], got[got < complete]), (P, R, r)
                assert len(want) == k and want.max() < complete


def test_qsa_rows_commit_is_the_sequential_ring():
    """The ring after n accepted rows: the commit (rows 0 .. n - 1 into slot (P + r) mod 4, in order) is what n one-row launches
    leave; writing every row of the launch instead would leave a rejected row's key in a slot the open block still needs."""

    for P in range(8, 16):
        for R in range(1, 6):
            start = {s: ("old", s) for s in range(4)}
            for n in range(1, R + 1):
                sequential = dict(start)
                for p in range(P, P + n):
                    sequential[p % 4] = ("raw", p)
                committed = dict(start)
                for r in range(n):
                    committed[(P + r) % 4] = ("raw", P + r)
                assert committed == sequential
                every = dict(start)
                for r in range(R):
                    every[(P + r) % 4] = ("raw", P + r)
                if n == R:
                    assert every == committed
    # P = 4 B + 1 with five rows and one accepted: rows 4 B + 4 and 4 B + 5 would overwrite slots 0 and 1, which block B's mean
    # (at 4 B + 3, in the next pass) reads
    every = {s: ("old", s) for s in range(4)}
    for p in range(9, 14):
        every[p % 4] = ("raw", p)
    assert every[0] == ("raw", 12) and every[1] == ("raw", 13)


def test_qsa_rows_kernels_are_new_files_only():
    """The rows' blocks and kernels are their own: no existing kernel or op includes them, so a build without rows is unchanged."""

    rows_names = ("qsa_rows.hpp", "qsa_rows_hub.hpp", "QsaRows")
    own = {"qsa_rows.hpp", "qsa_rows_hub.hpp"}
    # The rows-only union has three entry points outside fused_ops/qsa_rows.
    # Keep scanning all shared and one-row kernels, including layer_route.
    rows_dir = HERE / "b1/fused_ops/rows_program/kernels"
    rows_entries = {rows_dir / f"rows_{name}_kernel.cpp" for name in ("agg", "qsa_hub", "union_streamer")}
    for path in list((HERE / "b1").rglob("*.hpp")) + list((HERE / "b1").rglob("*.cpp")) + list(KERNELS.rglob("*")):
        if not path.is_file() or path.name in own or "qsa_rows" in path.parts or path in rows_entries:
            continue
        # A layout comment can describe the QsaRowsCommit scalar without including any row code.
        text = re.sub(r"//.*", "", path.read_text(errors="replace"))
        assert not any(n in text for n in rows_names), path


def test_qsa_rows_cbs_start_each_row_at_their_bases():
    """front() and the streamers' attention read pages by index from a CB's read pointer and pack runs of pages, neither of which
    wraps at the CB's end; the one-row launch runs each once, from the bases.  At R rows, the pages a row leaves unused are pushed
    and popped empty (qsa_rows.hpp, skip_pages), so every row starts at the bases: the page counts the kernels assume are the
    one-row pieces' (qstep.pieces), and the model below never starts a row off a base."""

    from models.demos.blackhole.qwen38_flash_next.persistent import qcore
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    pages = qr.header_pages()
    assert pages["GROUPS"] == qcore.GROUPS
    src = (HERE / "qstep.py").read_text()
    for name, n in (("X2", pages["FRONT_PAGES"]), ("SS", pages["FRONT_PAGES"]), ("RC", pages["FRONT_PAGES"]), ("O1", pages["O1_PAGES"])):
        assert re.search(rf"\(H_{name}, [fb], {n}\)", src), name
    assert 'fp.cb_descriptor(ids["T"], ttnn.bfloat16, 2048, 16 * G, st)' in src and 'fl.tiny_cb(ids["E"], ttnn.float32, 128, 6 * G, st)' in src
    hub = (BLOCKS / "qsa_rows_hub.hpp").read_text()
    assert "cb_wait_front(O1_CB, O1_PAGES)" in hub and "cb_pop_front(O1_CB, O1_PAGES)" in hub
    assert all(f"skip_pages({cb}, FRONT_PAGES - used)" in hub for cb in ("X2_CB", "SS_CB", "RC_CB"))
    for p_mod4 in range(4):
        for R in range(1, qr.R_MAX + 1):
            at = {"X2": 0, "O1": 0}
            for r in range(R):
                assert at == {"X2": 0, "O1": 0}, (p_mod4, R, r)
                completing = (p_mod4 + r) % 4 == 3
                at["X2"] = (at["X2"] + 8 + completing + (pages["FRONT_PAGES"] - 8 - completing)) % pages["FRONT_PAGES"]
                at["O1"] = (at["O1"] + 2 + completing + (pages["O1_PAGES"] - 2 - completing)) % pages["O1_PAGES"]
    for groups in [(1, 3), (2, 2, 4), (4, 1, 0, 3, 2), (3, 3, 3, 3, 3)]:
        t = 0
        for g in groups:
            assert t == 0
            t = (t + 16 * g + (16 * (pages["GROUPS"] - g) if g else 0)) % (16 * pages["GROUPS"])


def test_qsa_rows_probe_explains_a_difference(monkeypatch):
    """The chip probe's report on a differing row: the cache row by part and its matches, the output by chip, and the front
    window piece by piece."""

    from models.demos.blackhole.qwen38_flash_next.persistent import qstep

    monkeypatch.setenv("QWEN38_QSA_POS", "device")  # the probe sets it on import; the fixture puts it back
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("qsa_rows_probe", HERE / "b1/probes/qsa_rows_probe.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    rng = np.random.default_rng(3)
    want = probe.bf16_bits(rng.standard_normal((4, 512)).astype(np.float32))
    other = want ^ np.uint16(1)  # every value one bit off
    got = want.copy()
    got[:, 256:] = other[:, 256:]
    d = probe.kv_detail(got, want, {"ref row 0": other, "start": np.zeros_like(want)})
    assert d["V"] == 0 and d["K_rotated"] == 4 * 64 and d["K_rest"] == 4 * 192 and d["K_equals"] == ["ref row 0"] and d["equals"] == []
    assert d["by_tile"][0][:8] == [0] * 8 and d["by_tile"][0][8:] == [32] * 8
    o = probe.f32_bits(rng.standard_normal(2560))
    g = o.copy()
    g[640:1280] = 0
    d = probe.out_detail(g, o, {"ref row 1": o})
    assert d["by_chip"] == [0, 640, 0, 0] and d["zero"] == 640 and d["equals"] == []
    win = qstep.QH["TMP"] - qstep.QH["SLOT"]
    a = rng.integers(0, 1 << 32, win // 4, dtype=np.uint32)
    b = a.copy()
    b[(qstep.QH["SLOT"] - qstep.QH["SLOT"] + qstep.S_V * 4096) // 4 + 7] ^= 1
    diff = probe.window_diff([b.tobytes()] * 4, [a.tobytes()] * 4)
    assert diff["v_raw"] == 4 and sum(diff.values()) == 4


def test_qsa_rows_deep_rings_are_the_sequential_ring():
    """Deep: row r's scratch ring (the previous row's, or the launch's ring for row 0, with row r's raw key in slot (P + r) mod 4)
    is the ring a sequential decode has at row r's block mean, for every P mod 4 and R; the R rings fit HIST's bytes, which the
    rounds use only after every front."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    assert qr.H["SCR_ROWS"] == qr.H["HIST"] and qr.H["SCR_ROWS"] + qr.R_MAX * 4096 <= qr.H["IDS"]
    for P in range(8, 12):
        for R in range(1, qr.R_MAX + 1):
            start = np.arange(1024, dtype=np.uint32)  # a ring tile as words: 512 bytes a slot, then 256 bytes a slot from 2,048
            raw = [np.full(192, 100_000 * (r + 1), np.uint32) + np.arange(192, dtype=np.uint32) for r in range(R)]
            ring = start.copy()
            rings = []
            for r in range(R):
                built = (rings[-1] if r else start).copy()
                slot = (P + r) % 4
                built[slot * 128:(slot + 1) * 128] = raw[r][:128]
                built[512 + slot * 64:512 + (slot + 1) * 64] = raw[r][128:]
                rings.append(built)
                ring[slot * 128:(slot + 1) * 128] = raw[r][:128]  # the one-row launch: its raw key into the layer's ring
                ring[512 + slot * 64:512 + (slot + 1) * 64] = raw[r][128:]
                assert np.array_equal(built, ring)


def test_qsa_rows_stamps_split_and_deep_fit():
    """The hub's stamp slots fit below the position word and a core's trace ends the streamers' region, every slot its own;
    PART_B's CB index is free on the hub and set B's semaphore is not a DONE counter; PART_B is PART's 40 slots; the deep OUT CB
    holds a row's 60 partial-sum pages and a batch fits the CB."""

    from models.demos.blackhole.qwen38_flash_next.persistent import qcore
    from models.demos.blackhole.qwen38_flash_next.persistent import qstep
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    T, C, R, rounds = qr.STAMP, qr.TRACE, qr.R_MAX, qr.ROUNDS
    hub = [T[k] for k in ("START", "IN", "XIN", "PREP", "PROJ", "XQ", "SCORES", "EMIT", "MERGE", "XI", "LISTS", "XG", "OUTP", "OUT", "END")]
    hub += [T[k] + r for k in ("FRONT", "PART", "GATE") for r in range(R)] + [T[k] + i for k in ("HIST", "SUMS", "XH", "ROUND") for i in range(rounds)]
    position = int(re.search(r"QH_POS = (\d+);", (KERNELS / "qc_common.h").read_text()).group(1))
    assert len(set(hub)) == len(hub) and max(hub) < T["WORDS"] and qcore.QH["STAMP"] + 4 * T["WORDS"] <= position
    core = [C[k] for k in ("TN_PROJ", "TN_KEYS", "TN_STRIP", "TN_ATTN", "TB_PROJ", "TB_SCORES", "TB_EMIT", "TB_ATTN", "TB_OUTS", "TT_PROJ", "TT_SCORES",
                           "TT_ATTN", "TT_OUTS")]
    core += [C[k] + r for k in ("TN_GATHER", "TB_PFREE", "TB_SENT", "TT_TILIZE", "TT_EXP", "TT_PRODUCT") for r in range(R)]
    core += [C["TB_HIST"] + i for i in range(rounds)]
    assert len(set(core)) == len(core) and max(core) < C["WORDS"] and qr.S["TRACE"] + 4 * C["WORDS"] <= min(qr.S["PARAM"], 1024)
    assert qstep.H_O3 < qr.PB_CB < 32 and qr.DONE_B_SEM not in (0, 1) and 2 * qr.CORES * 4096 == qr.CORES * 8192
    assert qr.DEEP_OUT_PAGES >= 60 and 1 <= qr.DEEP_BATCH <= 16
    words = {k: int(v) for k, v in re.findall(r"constexpr uint32_t (S_GO|S_POS|S_PFREE|S_PFREE_B|S_PB|S_PA|S_HIST) = (\d+);", (BLOCKS / "qsa_rows.hpp").read_text())}
    assert words["S_PFREE"] + 4 <= words["S_PFREE_B"] and words["S_PFREE_B"] + 4 <= words["S_PB"] and words["S_PB"] + 4 <= words["S_PA"]
    assert words["S_PA"] + 4 <= words["S_HIST"]
    # the hub sets these words with a NoC write from its scratch word, which keeps the low four address bits: a word that is not
    # 16-byte aligned would land on the aligned word before it
    scratch = int(re.search(r"QH_SCRATCH = (\d+);", (KERNELS / "qc_common.h").read_text()).group(1))
    assert scratch % 16 == 0 and all(words[k] % 16 == 0 for k in ("S_GO", "S_POS", "S_PFREE", "S_PFREE_B", "S_PB", "S_PA"))


def test_qsa_rows_union_layout_fits():
    """The rows program's layout (union; ROWS_PROGRAM.md 2.4): the hub's region below the broadcast span and its rings at the one-row
    hub's offset, inside the hub range; S and an aggregator's arrays from the span's base inside the range; S's control words and
    stamps in its first kilobyte, which the route's activation rows at the span's top never cover; PART a buffer at an index the
    hub's CBs leave free; every projection tile of every row in the row's union window or its raw keys, at the one-row slots."""

    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent import qstep
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    U, S, H, A = qr.U, qr.S, qr.H, qr.A
    assert qr.header_union() == U
    assert U["RANGE"] == osh.HUB_BYTES == 565376 and U["RING"] == qstep.QH["RING"] == 503808 and U["SPAN"] == 374336
    assert U["LOW_END"] <= U["SPAN"] and U["SPAN"] + S["REGION"] <= U["RING"] and U["RING"] + qr.N_LAYERS * 4096 <= U["RANGE"]
    assert U["SPAN"] + A["END"] <= U["RANGE"] and H["XG"] + qr.R_MAX * qr.ACT_ROW <= U["RAW"] and U["RAW"] + qr.R_MAX * qr.RAW_ROW <= U["WIN0"]
    assert all(S[k] + 4 <= 1024 for k in ("GO", "POS", "PFREE", "PFREE_B", "PB", "PA", "FLAG")) and S["TRACE"] + 4 * 64 <= 1024
    assert U["RING"] - (qr.R_MAX * 22656 + 256) >= U["SPAN"] + 1024  # the activation rows (22,656 bytes a row and 256) at the span's top
    assert qr.PA_CB not in range(qstep.H_O3 + 1) and qr.PA_CB != qr.PB_CB and qr.PA_CB < 32 and qr.PART_BYTES == qr.CORES * 8192
    assert qr.R_MAX * qr.RAW_ROW <= qr.RAW_PAGE and qr.H_COMMIT == H["COMMIT"] and H["COMMIT"] % 64 == 0
    for q in (0, 11):
        seen = set()
        for r in range(qr.R_MAX):
            win = (U["WIN0"] + r * H["WIN"], U["WIN0"] + (r + 1) * H["WIN"])
            raw = (U["RAW"] + r * qr.RAW_ROW, U["RAW"] + (r + 1) * qr.RAW_ROW)
            for n in range(120):
                first, second, stride = qr.rows_places(n, q, union=True)
                for at in (first, second):
                    if not at:
                        continue
                    at += r * stride
                    lo, hi = raw if 4 <= n < 8 else win
                    assert lo <= at and at + 128 <= hi, (q, r, n)
                    assert at not in seen, (q, r, n)
                    seen.add(at)
                if not 4 <= n < 8:
                    assert qr.window(r, True) + qstep.row_places(n, 0, q)[0] == first + r * stride


def test_qsa_rows_hub_hands_off_after_the_zeros():
    """The hub resets S's control words and zeroes the words it is given before the first row's handoff, raises a route hub's
    semaphore through Handoff::Signal (after a write barrier), and with union sends PART's address before GO_PROJ and copies the
    raw keys to DRAM once the projections are in; its argument block is op.py's; the commit reads P and n before it writes."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    hub = (BLOCKS / "qsa_rows_hub.hpp").read_text()
    assert hub.index("mc_go(scratch, go, 0);") < hub.index("mc_go(scratch, qa[A_ZERO0 + z], 0);") < hub.index("Handoff::Signal<")
    assert hub.index("mc_go(scratch, sreg + S_PA, part);") < hub.index("mc_go(scratch, go, QC_GO_PROJ);")
    assert hub.index("mark(T_PROJ);") < hub.index("qa[A_RAW]") < hub.index("mark(T_FRONT + r);")
    assert hub.index("if (attn) {") < hub.index("get_noc_addr(hx, hy, attn + 64 * t)") < hub.index("Handoff::Signal<")
    assert int(re.search(r"ZERO_MAX = (\d+)", hub).group(1)) == qr.ZERO_MAX
    assert int(re.search(r"A_HUBS = (\d+)", hub).group(1)) == 15 and 11 + 1 + 3 + 2 * qr.R_MAX + 1 + qr.ZERO_MAX == 34
    commit = (BLOCKS / "qsa_rows.hpp").read_text()
    c = commit[commit.index("struct QsaRowsCommit") :]
    assert c.index("n = pd_load(base + H_COMMIT + 64);") < c.index("noc_async_write(raw,") and "U_RING" in c[: c.index("};")]


def test_qsa_rows_cuts_are_switches():
    """The cuts (qr_cuts on the hub's RISCs) are compile-time bits that default to 0, and with 0 the hub runs the code it ran
    before: the old output (a flushed multicast a word, Handoff::Signal a row), the old input (a read a row and half, the BRISC's
    repack).  CUT_OUT: the zeros from one scratch word back to back, a row in one 1,280-byte write when STAGE is 0, the
    semaphores' acknowledgements once after the last row.  CUT_IN: a read a tile face of R x 32 bytes, then local NoC writes of 32
    bytes into the row's place.  CUT_FTRACE: the compute stamps each row's front at H_CTRACE (the unpacker the start, past the
    row's token; the packer the end), which the BRISC zeroes.  The hub's word never carries CUT_ROWTILE."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    assert (qr.CUT_OUT, qr.CUT_IN, qr.CUT_FTRACE, qr.CUT_ROWTILE, qr.CUT_PREP, qr.CUT_HEADS, qr.CUT_KEYS, qr.CUT_ATOMIC, qr.CUT_STAGE,
            qr.CUT_KEYED, qr.CUT_CANDS, qr.CUT_PHASED, qr.CUT_TTRACE, qr.CUT_SERIAL) == (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
    assert qr.HUB_CUTS == 2199 | 4096 | 8192 and qr.STREAM_CUTS == 1984 and qr.H_COMMIT + 68 <= qr.H_CTRACE and qr.H_CTRACE + 4 * qr.C_WORDS <= qr.H["XG"]
    assert qr.STAMP["ZEROS"] == 37 and qr.STAMP["ROW0"] == 38 and qr.C_PREP == 2 * qr.R_MAX and qr.C_PREP + 2 <= qr.C_WORDS
    assert qr.CUTS == 16383 and qr.C_SECOND == qr.C_PREP + 2 and qr.C_SECOND + 4 <= qr.C_WORDS
    hub = (BLOCKS / "qsa_rows_hub.hpp").read_text()
    kernel = (HERE / "b1/fused_ops/qsa_rows/kernels/qsa_rows_hub_kernel.cpp").read_text()
    assert "uint32_t handoff_sem_, uint32_t cuts_ = 0>" in hub and "uint32_t union_, uint32_t cuts_ = 0>" in hub
    assert kernel.count('CTA("qr_cuts")') == 2
    # the output: CUT_OUT's branch first, then the code as it was
    out = hub[hub.index("mark(T_OUTP);") : hub.index("mark(T_OUT);")]
    cut, old = out.index("if constexpr ((CT::cuts & CUT_OUT) != 0) {"), out.index("mc_go(scratch, sreg + S_PFREE, 0);")
    assert cut < out.index("pd_store(scratch, 0);") < out.index("zero(go);") < out.index("mark(T_ZEROS);") < old
    assert "mc_go" not in out[cut:old] and "noc_async_writes_flushed" in out[cut : out.index("pd_store(scratch, 0);")]
    assert out.index("noc_async_write(o3, get_noc_addr(hx, hy, attn), 1280);") < out.index("noc_semaphore_inc(") < out.index("Handoff::Signal<")
    assert "noc_async_atomic_barrier();" in hub[hub.index("mark(T_OUT);") - 200 : hub.index("mark(T_OUT);")]
    # the input: CUT_IN's reads and writes, and the old repack kept for 0
    assert "noc_async_read(tile, base + TMP + 512 * t, R * 32);" in hub and "noc_async_read(tile + 512, base + TMP + 512 * t + 256, R * 32);" in hub
    assert "noc_async_write(base + TMP + 512 * t + 32 * r, self | static_cast<uint64_t>(to + 64 * t), 32);" in hub
    assert "to[8 * h + w] = from[16 * h + w];" in hub
    assert 20 * 512 <= qr.R_MAX * 3072 and qr.R_MAX * 32 <= 256  # the staged faces fit the landing area
    # (the row loop as it was, now the branch without CUT_PHASED: the loop header closest before front()'s call)
    compute = hub[hub.rindex("for (uint32_t r = 0; r < R; ++r) {\n                    cb_wait_front(TOK, 1);", 0, hub.index("front(base + WIN0 - SLOTS + r * WIN")) :]
    start = compute.index("UNPACK((*reinterpret_cast<volatile uint32_t*>(base + H_CTRACE + 8 * r) = ckernel::reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L)));")
    assert compute.index("cb_pop_front(TOK, 1);") < start < compute.index("front(base + WIN0 - SLOTS + r * WIN") < compute.index(
        "trace_stamp(base + H_CTRACE + 8 * r + 4);")
    receiver = (BLOCKS / "qsa_rows.hpp").read_text()
    receiver = receiver[receiver.index("struct QsaRowsReceiver") :]
    assert "form == 2" not in receiver and "form == 1" in receiver and "pd_store(receipt + 12" in receiver and "noc_async_read" not in receiver
    # CUT_PREP: the tables a word a load and the further rows' scaler tiles copied from row 0's, the old loops kept for 0
    prep = hub[hub.index("mark(T_XIN);") : hub.index("mark(T_PREP);")]
    assert prep.index("pd_store(base + H_CTRACE + 4 * C_PREP,") < prep.index("if constexpr ((CT::cuts & CUT_PREP) != 0) {") < prep.index(
        "pd_store(base + H_CTRACE + 4 * (C_PREP + 1),") < prep.index("noc_async_write(base + RINGS + q * 4096")
    assert "cs[2 * i] = w << 16;" in prep and "cs[2 * i + 1] = w & 0xFFFF0000u;" in prep and "cs[i] = static_cast<uint32_t>(rows[i]) << 16;" in prep
    cut = prep[prep.index("if constexpr ((CT::cuts & CUT_PREP) != 0) {") : prep.index("continue;")]
    assert cut.index("if (r) {") < cut.index("noc_async_write(base + WIN0 - QS_SLOT + QS_ONES, self | static_cast<uint64_t>(base + WIN0 - QS_SLOT + r * WIN "
                                             "+ QS_ONES), 4096);") < cut.index("ones[w] = w < 512 && (w & 127) < 8 ? 0x3F803F80u : 0u;")
    # the code for 0 follows the cut's block as it was: the u16 loop, then the row's own scaler tile
    old = prep[prep.index("continue;") :]
    assert old.index("cs[i] = static_cast<uint32_t>(rows[i]) << 16;") < old.index("ones[w] = w < 512 && (w & 127) < 8 ? 0x3F803F80u : 0u;")
    # a word's two bf16 values to fp32 as the u16 loop does them (little-endian: value 2 i is the low half)
    vals = np.arange(256, dtype=np.uint16) * np.uint16(251) + np.uint16(7)
    words = vals.view(np.uint32)
    pairs = np.stack([words << np.uint32(16), words & np.uint32(0xFFFF0000)], 1).reshape(-1)
    assert np.array_equal(pairs, vals.astype(np.uint32) << np.uint32(16))


def test_qsa_rows_handoff_needs_attn():
    """A handoff without an ATTN address (a route hub reading row r from the output tensor) is refused before anything is
    built, as is a stand-in at L1 address 0: the rows program always gives ATTN, and a stand-in landing a row at 0 writes over its
    own firmware's mailboxes (the round-6 hang)."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    rows = qr.RowsAttention.__new__(qr.RowsAttention)
    rows._check = lambda rows_, position: None
    for handoff, cuts, what in ((qr.Handoff(hubs=[(1, 2)] * 2, attn=0, stage=0), qr.CUT_OUT, "no ATTN address"),
                                (qr.Handoff(hubs=[(1, 2)] * 2, attn=4096, stage=0), 0, "needs cuts & CUT_OUT"),
                                (qr.Handoff(hubs=[(1, 2)] * 2, attn=4096, stage=8), 0, "16-byte aligned")):
        with pytest.raises(ValueError, match=what):
            rows.program(0, 2, 100, None, None, None, None, union=True, handoff=handoff, cuts=cuts)
    with pytest.raises(ValueError, match="cuts 0x4000"):
        rows.program(0, 2, 100, None, None, None, object(), cuts=16384)
    for cuts, deep, agg, what in ((256, True, False, "CUT_HEADS"), (32 | 256, False, False, "deep"), (512, True, False, "CUT_KEYS"),
                                  (64 | 1024, False, False, "deep"), (1024, True, False, "CUT_KEYS"), (2048, False, False, "deep")):
        with pytest.raises(ValueError, match=what):
            rows.program(0, 2, 100, None, None, None, object(), deep=deep, agg=agg, cuts=cuts)
    qr.check_cuts(qr.CUTS, True, True)
    with pytest.raises(ValueError, match="CUT_ATOMIC"):
        rows.program(0, 2, 100, None, None, None, object(), cuts=128)
    with pytest.raises(ValueError, match="never 0"):
        qr.RowsAttention.receiver_kernel([(1, 1)], 4096, 9, 0, 0)


def test_qsa_rows_row_tile_is_a_switch():
    """CUT_ROWTILE (b1/ROWTILE.md applied to the QSA rows): without the define QR_ROW_TILE the streamer kernel instantiates
    QsaRowsStreamer as before (the CT args' new parameters default to 0, every new branch behind them); with it, the projections and
    the output projection run each weight tile once against the gathered 8x32 tile at the rows' stride (STR_IN, then STR_G),
    switch source B and the packer to the 8x32 tiles before and back to QI and OUT after, and the writer sends a unit's R rows from
    one 8x32 page, row r as face 0's and face 1's row r.  The host: the CBs at ROW_TILE_IDS with row_tile.py's formats and pages,
    the named args on set A alone, the hub's word without the bit, and nothing at R = 1."""

    from models.demos.blackhole.qwen38_flash_next.persistent import qstep
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import row_tile
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    hpp = (BLOCKS / "qsa_rows.hpp").read_text()
    kernel = (HERE / "b1/fused_ops/qsa_rows/kernels/qsa_rows_streamer_kernel.cpp").read_text()
    assert '#include "row_tile.hpp"' in hpp
    assert "uint32_t agg_, uint32_t agg_sem_, uint32_t union_, uint32_t out8_cb_ = 0, uint32_t ao8_cb_ = 0, uint32_t scuts_ = 0>" in hpp
    assert "uint32_t act8_cb_ = 0, uint32_t out8_cb_ = 0, uint32_t hu_cb_ = 0, uint32_t e8_cb_ = 0, uint32_t ao8_cb_ = 0>" in hpp
    # the kernel: the macros are empty without the define, and close each CT args' list
    off = kernel[kernel.index("#else") : kernel.index("#endif")]
    assert "#define QR_ROW_TILE_WRITER_ARGS\n" in off and "#define QR_ROW_TILE_COMPUTE_ARGS\n" in off
    assert 'CTA("qr_union")\n                                                  QR_ROW_TILE_WRITER_ARGS QR_HEADS_WRITER_ARGS QR_SCUTS_WRITER_ARGS>;' in kernel
    assert 'CTA("qr_split") QR_ROW_TILE_COMPUTE_ARGS QR_HEADS_COMPUTE_ARGS>;' in kernel
    assert '#define QR_ROW_TILE_COMPUTE_ARGS , CTA("qr_act8_cb"), CTA("qr_out8_cb")' in kernel
    # the compute: each phase's switch on before its units and off after, at its own stride
    comp = hpp[hpp.index("// ---- the projections\n") :]
    proj, outp = comp[: comp.index("// ---- the index scoring")], comp[comp.index("// ---- the output projection's units") :]
    for text, stride in ((proj, "STR_IN"), (outp, "STR_G")):
        on, unit, off = (text.index(f"rt8_on<{stride}>();"), text.index(f"unit8<{stride}>(base + S_ACT, word & 0xFFFF, word >> 16);"),
                         text.index(f"rt8_off<{stride}>();"))
        assert on < unit < off and text.index("if constexpr (RT8) {") < on
        assert f"unit_rows<{stride}>(word & 0xFFFF, word >> 16);" in text and f"matmul_block_init(ACT_CB, F_CB, 0, 1, R, {stride});" in text
    unit8 = hpp[hpp.index("static __attribute__((noinline)) void unit8(") :]
    unit8 = unit8[: unit8.index("static FORCE_INLINE void pack_to")]
    assert "RowTile::Gather<STR>::template matmul<CT::rows>(act + (a0 + k0 + k) * 64, CT::f_cb, k)" in unit8
    assert "matmul_block_math_dynamic_throttle(CT::act8_cb, CT::f_cb, 0, 0, 1, 1)" in unit8 and "pack_tile(0, CT::out8_cb);" in unit8
    on = hpp[hpp.index("static FORCE_INLINE void rt8_on() {") : hpp.index("static FORCE_INLINE void rt8_off() {")]
    assert on.index("RowTile::shape(CT::act8_cb, CT::out8_cb);") < on.index("matmul_block_init(CT::act8_cb, CT::f_cb, 0, 1, 1, 1);") < on.index(
        "RowTile::Gather<STR>::on()")
    off = hpp[hpp.index("static FORCE_INLINE void rt8_off() {") :][:300]
    assert off.index("RowTile::Gather<STR>::off()") < off.index("RowTile::shape(CT::qi_cb, CT::out_cb);")
    # the writer: a unit's rows from one 8x32 page, row r's halves at face 0's and face 1's row r, to where its 1x32 tile went
    assert hpp.count("cb_wait_front(CT::out8_cb, 1);") == 2 and hpp.count("cb_pop_front(CT::out8_cb, 1);") == 2
    assert "noc_async_write(lo, at, 64);" in hpp and "noc_async_write(hi, at + 64, 64);" in hpp and "noc_async_write(lo, again, 64);" in hpp
    assert "noc_async_write(page + RowTile::OUT_FACE + r * RowTile::OUT_ROW, at + 64, 64);" in hpp
    assert (qr.S["ACT"] % 16, qr.STR_IN * 2 <= 255, qr.STR_G <= 255) == (0, True, True)  # the gather's alignment and Z steps (ZINC 1 and 2)
    # the host: the CBs, the named args and the hub's word
    assert set(qr.ROW_TILE_IDS).isdisjoint(range(11)) and qr.ROW_TILE_IDS == (15, 16)
    assert (row_tile.ACT8_PAGE, row_tile.OUT8_PAGE) == (512, 1024)
    src = (HERE / "b1/fused_ops/qsa_rows/op.py").read_text()
    assert "rt8 = bool(cuts & CUT_ROWTILE) and rows > 1" in src and "hub_cuts = cuts & HUB_CUTS" in src
    named = src[src.index("defines_s = p.front") : src.index("hub_cuts = cuts & HUB_CUTS")]
    assert src.index("named_b = {risc:") < src.index("defines_s = p.front")  # set B's args come first, without the switch
    assert 'named_s["brisc"]["qr_out8_cb"] = ROW_TILE_IDS[1]' in named and 'defines_s = list(p.front) + [("QR_ROW_TILE", "1")]' in named
    assert '"qr_cuts": hub_cuts}' in src and src.count('"qr_cuts": cuts') == 0
    assert qstep.ACT_CB == 10  # the streamers' last attention CB, below ROW_TILE_IDS


def test_qsa_rows_heads_in_one_tile():
    """CUT_HEADS: without the define QR_HEADS every CT args' list is the one before (its macros empty, the new parameters defaulted
    to 0, the attention's one-row code first in its branch); with it, a row's scores multiply each K tile once against the six
    heads' query tiles gathered at the queries' stride (head h's tile k at 8 h + k), add the mask from the unit rows HU_ROW apart,
    take the exponentials of the one tile, and the product and the row sums take the 8x32 exponentials as in0, in the one-row
    launch's order (k, then the mask; g, then c); the writer sends row h of page c to the one-row launch's page 8 h + c, and row h
    of the sums page to 48 + 2 h and 49 + 2 h.  The host: three CBs above every id the rows program gives the streamers, the
    named args and the define on both sets, the hub's word without the bit."""

    from models.demos.blackhole.qwen38_flash_next.persistent import qcore
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    hpp = (BLOCKS / "qsa_rows.hpp").read_text()
    kernel = (HERE / "b1/fused_ops/qsa_rows/kernels/qsa_rows_streamer_kernel.cpp").read_text()
    # the kernel: without QR_HEADS the macros are empty; with it and without the row tile, the row tile's two slots are 0
    assert "#define QR_HEADS_READER_ARGS\n" in kernel and "#define QR_HEADS_WRITER_ARGS\n" in kernel and "#define QR_HEADS_COMPUTE_ARGS\n" in kernel
    other = kernel[kernel.index("#elif defined(QR_HEADS)") : kernel.index("#else")]
    assert "#define QR_ROW_TILE_WRITER_ARGS , 0\n" in other and "#define QR_ROW_TILE_COMPUTE_ARGS , 0, 0\n" in other
    assert 'CTA("qr_split") QR_HEADS_READER_ARGS>;' in kernel
    assert "uint32_t hu_cb_ = 0>" in hpp and (qr.A_HEADS, qr.A_CHUNKS, qr.HU_ROW) == (6, 8, 512)
    # the attention loop: the cut's branch right after the tilize, the one-row code after it unchanged
    loop = hpp[hpp.index("// ---- the attention, a row of this set at a time, on the blocks") :]
    loop = loop[: loop.index("// ---- the output projection's units at R rows")]
    branch = loop.index("if constexpr (CT::hu_cb != 0) {")
    assert loop.index('trace_stamp(trace + 4 * (TT_TILIZE + row));') < branch < loop.index("pack_to(E_CB);")
    assert loop[branch:].index("heads8(base, row, groups, partial, trace);") < loop[branch:].index("continue;") < loop[branch:].index("pack_to(E_CB);")
    one = loop[loop.index("pack_to(E_CB);") :]
    for line in ("matmul_block(Q_CB, T_CB, h * KT + k, g * GT + KT + k, h, 1, 1, 1, 1);", "matmul_block(Q_CB, MASK_CB, HEADS * KT, 0, h, 1, 1, 1, 1);",
                 "matmul_block(E_CB, T_CB, g * HEADS + h, g * GT + c, c, 0, 1, 1, 1);", "matmul_block(E_CB, ONES_CB, g * HEADS + h, 0, h, 0, 1, 1, 1);"):
        assert line in one
    # heads8: the scores gathered (k, then the mask), one exponential tile, the product and sums from the 8x32 tile (g, then c)
    h8 = hpp[hpp.index("static __attribute__((noinline)) void heads8(") :]
    h8 = h8[: h8.index("// RT args: 0 the rows word")]
    order = ["pack_to(E_CB);", "reconfig_data_format(T_CB, Q_CB);", "RowTile::shape(HU, E8);", "matmul_block_init(HU, T_CB, 1, 1, 1, 1);",
             "RowTile::Gather<KT>::on()", "RowTile::Gather<KT>::template matmul<A_HEADS>(q + 64 * k, T_CB, g * GT + KT + k)",
             "matmul_block_math_dynamic_throttle(HU, T_CB, 0, 1, 1, 1)", "RowTile::Gather<KT>::template matmul<A_HEADS>(unit, MASK_CB, 0)",
             "matmul_block_math_dynamic_throttle(HU, MASK_CB, 0, 1, 1, 1)", "exp_tile<false, false, InputClamping::ClampToNegative, 4>(0, VectorMode::R);",
             "pack_tile(0, E8);", "trace_stamp(trace + 4 * (TT_EXP + row));", "RowTile::Gather<KT>::off()", "reconfig_data_format(T_CB, E8);",
             "RowTile::shape(E8, AO8);", "matmul_block_init(E8, T_CB, 0, 1, 1, 1);", "matmul_block(E8, T_CB, g, g * GT + c, c, 0, 1, 1, 1);",
             "pack_tile(c, AO8);", "reconfig_data_format(ONES_CB, E8);", "matmul_block_init(E8, ONES_CB, 0, 1, 1, 1);",
             "matmul_block(E8, ONES_CB, g, 0, 0, 0, 1, 1, 1);", "pack_tile(0, AO8);", "trace_stamp(trace + 4 * (TT_PRODUCT + row));",
             "cb_pop_front(E8, groups);", "skip_pages(E8, GROUPS - groups);", "RowTile::shape(CT::qi_cb, CT::out_cb);"]
    at = [h8.index(s) for s in order]
    assert at == sorted(at), [s for s, a, b in zip(order, at, at[1:]) if a > b]
    assert h8.index("for (uint32_t k = 0; k < KT; ++k) {") < h8.index("if (partial && g + 1 == groups) {")  # k first, then the mask
    assert h8.index("for (uint32_t g = 0; g < groups; ++g) {\n                for (uint32_t c = 0; c < KT; ++c) {") > 0  # g outer, c inner
    assert "pack_to(" not in h8.replace("pack_to(E_CB);", "")  # the packer keeps E's hardware configuration
    # the exponentials: the one-row launch's two row-mode iterations reach its row 0; the heads' rows 0 .. 5 need four (two dest
    # rows an iteration, and with the even and odd columns' layout rows 4 .. 7 come with the third and fourth)
    assert "exp_tile<false, false, InputClamping::ClampToNegative, 2>(h, VectorMode::R);" in one
    # the queries' stride is the unit rows': head h's tile k at q + 64 (8 h + k), the gather's row h 64 x 8 bytes on
    assert qr.HU_ROW == 64 * qr.A_CHUNKS and qr.S["Q_ROW"] % 16 == 0 and qr.S["Q"] % 16 == 0 and 2 * qr.A_CHUNKS <= 255
    # the reader: a unit row a head (bf16 1.0, then zeros), HU_ROW apart
    rd = hpp[hpp.index("if constexpr (CT::hu_cb != 0) {") :][:700]
    assert "pd_store(hu + h * HU_ROW + 4 * w, w == 0 ? 0x3F80u : 0u);" in rd and "for (uint32_t w = 0; w < 16; ++w)" in rd
    # the writer: page c's row h to 8 h + c; the sums' row h twice, to 48 + 2 h and 49 + 2 h (the one-row launch's at = i x 128)
    wr = hpp[hpp.index("if constexpr (CT::ao8_cb != 0) {") :]
    wr = wr[: wr.index("for (uint32_t i = 0; i < 60;) {")]
    for s in ("const uint32_t first = c < A_CHUNKS ? A_CHUNKS * h + c : A_HEADS * A_CHUNKS + 2 * h;",
              "for (uint32_t i = first; i <= first + (c < A_CHUNKS ? 0u : 1u); ++i) {", "get_noc_addr(hx, hy, slot + i * 128)",
              "noc_async_write(lo, at, 64);", "noc_async_write(hi, at + 64, 64);", "noc_semaphore_inc(done1, 1);", "continue;"):
        assert s in wr
    pages = []
    for c in range(qr.A_CHUNKS + 1):
        for h in range(qr.A_HEADS):
            first = qr.A_CHUNKS * h + c if c < qr.A_CHUNKS else qr.A_HEADS * qr.A_CHUNKS + 2 * h
            pages += list(range(first, first + (1 if c < qr.A_CHUNKS else 2)))
    assert sorted(pages) == list(range(60))
    # the one-row writer's places: page i at i x 128 (its four cases are one)
    for i in range(60):
        hd = i // 8 if i < 48 else (i - 48) // 2
        at = 4096 + (16 + (i - 48)) * 128 if i >= 48 else (i * 128 if hd < 4 else 4096 + (i - 32) * 128)
        assert at == i * 128
    # the host
    src = (HERE / "b1/fused_ops/qsa_rows/op.py").read_text()
    assert qr.HEADS_IDS == (17, 18, 19) and set(qr.HEADS_IDS).isdisjoint(set(range(17)))
    assert qr.AO8_PAGES == 18 and qcore.GROUPS == 4
    named = src[src.index("defines_b = p.front") : src.index("hub_cuts = cuts & HUB_CUTS")]
    assert "for named in (named_s, named_b):" in named and 'defines_b = list(p.front) + [("QR_HEADS", "1")]' in named
    assert "builder.compute_config(**STREAM_CONFIG), defines_b))" in src and "cbs += heads_cbs(sb)" in src
    assert qr.CUT_HEADS & qr.CUTS and not qr.CUT_HEADS & qr.HUB_CUTS


def test_qsa_rows_selection_cuts():
    """CUT_KEYS and CUT_ATOMIC: the rounds' counts and the emit's list are integers, the same whichever way they are read or
    summed.  CUT_KEYS reads two keys a load in the one-key loops' order and stores the counts two a word (the bytes of the
    half-word stores); CUT_ATOMIC adds each nonzero pair to the aggregator's word of the round, which the aggregator zeroed and
    reported before the hub starts the first round.  Without the bits every binary is the one before (the macros empty, the
    branches behind constexpr tests and the define)."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    hpp = (BLOCKS / "qsa_rows.hpp").read_text()
    hub = (BLOCKS / "qsa_rows_hub.hpp").read_text()
    kernel = (HERE / "b1/fused_ops/qsa_rows/kernels/qsa_rows_streamer_kernel.cpp").read_text()
    assert "uint32_t ao8_cb_ = 0, uint32_t scuts_ = 0>" in hpp and "#define QR_SCUTS_WRITER_ARGS\n" in kernel
    assert 'QR_ROW_TILE_WRITER_ARGS QR_HEADS_WRITER_ARGS QR_SCUTS_WRITER_ARGS>;' in kernel
    # the one-key loops stay as they were behind the constexpr tests
    rounds = hpp[hpp.index("// ---- the selection's rounds: R histograms a round, one write") :]
    rounds = rounds[: rounds.index("// ---- the attention, a row of this set at a time")]
    assert rounds.index("if constexpr ((CT::scuts & (CUT_KEYS | CUT_ATOMIC)) != 0) {") < rounds.index("const uint32_t k = qc_key(keys[i]);")
    assert rounds.index("if constexpr ((CT::scuts & CUT_KEYS) != 0) {") < rounds.index("const uint32_t k = qc_key(keys[32 * t + i]);")
    assert "if constexpr (CT::agg && (CT::scuts & CUT_ATOMIC) == 0) {" in rounds
    # the two-key loops: low half first (the lower address), the counts' words in the half-word stores' bytes
    hist = hpp[hpp.index("static FORCE_INLINE void hist_rows(") :]
    hist = hist[: hist.index("// CUT_KEYS: a row's emit")]
    assert hist.index("key_of<SC>(w & 0xFFFFu)") < hist.index("key_of<SC>(w >> 16)") and hist.index("++h[(k0 >> shift) & 15];") < hist.index(
        "++h[(k1 >> shift) & 15];")
    assert "const uint32_t pair = h[2 * w] | (h[2 * w + 1] << 16);" in hist
    assert "noc_semaphore_inc(agg_at(row, base + A_HIST + round * 32 + 4 * w), pair);" in hist and "if (pair) {" in hist
    emit = hpp[hpp.index("static FORCE_INLINE uint32_t emit_row(") :]
    emit = emit[: emit.index("// RT args: 0 region")]
    assert "for (uint32_t e = 0; e < 2; ++e) {" in emit and "const uint32_t b = first + i + e, k = key_of<SC>(e ? w >> 16 : w & 0xFFFFu);" in emit
    for s in ("if (b >= complete) {", "} else if (k > tau) {", "} else if (k == tau && quota) {", "--quota;"):
        assert s in emit
    # the model of both loops against the one-key loops, on keys with ties and incomplete blocks
    import random

    rng = random.Random(7)

    def key(bits):
        return (bits ^ ((0xFFFF if bits & 0x8000 else 0) | 0x8000)) & 0xFFFF

    for _ in range(50):
        rows_n, complete = rng.randint(1, 3), rng.randint(0, 200)
        keys = [rng.choice([0x3F80, 0xBF80, 0x4000, rng.getrandbits(16)]) for _ in range(32 * rows_n)]
        shift, prefix = 12 - 4 * rng.randint(0, 3), 0
        prefix = key(keys[0]) >> (shift + 4)
        one = [0] * 16
        for k in map(key, keys):
            if k >> (shift + 4) == prefix:
                one[(k >> shift) & 15] += 1
        two = [0] * 16
        words = [keys[2 * i] | keys[2 * i + 1] << 16 for i in range(len(keys) // 2)]
        for w in words:
            for k in (key(w & 0xFFFF), key(w >> 16)):
                if k >> (shift + 4) == prefix:
                    two[(k >> shift) & 15] += 1
        assert one == two
        tau, quota, step = key(rng.choice(keys)), rng.randint(0, 3), 32 * 4 * qr.CORES
        lists = []
        for pairs in (False, True):
            ids, q = [], quota
            for t in range(rows_n):
                for i in range(32):
                    b, k = 32 * rng.randint(0, 0) + t * step + i, key(keys[32 * t + i])
                    if b >= complete:
                        pass
                    elif k > tau:
                        ids.append(b)
                    elif k == tau and q:
                        ids.append(b)
                        q -= 1
            lists.append(ids)
        assert lists[0] == lists[1]
    # CUT_ATOMIC: the aggregator zeroes its words and raises the hub before the hub's first round; the hub waits for it
    agg = hpp[hpp.index("struct QsaRowsAgg {") :]
    agg = agg[: agg.index("struct QsaRowsCommit {")]
    z = agg.index("#ifdef QR_AGG_ATOMIC")
    assert agg.index("pd_store(base + A_HIST + 4 * w, 0);", z) < agg.index("noc_semaphore_inc(hub_sem, 1);", z) < agg.index(
        "pd_wait_ge(base + S_GO, St::GB + 1);")
    assert "tot2[w] = pd_load(base + A_HIST + round * 32 + 4 * w);" in agg
    rd = hub[hub.index("const bool every_kept = kept[R - 1];") :]
    assert rd.index("if constexpr (CT::agg && (CT::cuts & CUT_ATOMIC) != 0) {") < rd.index("pd_wait_ge(aggs, agg_need += R);") < rd.index(
        "mc_go(scratch, go, QC_GB + round + 1);")
    # the host: the streamers' word and define, the aggregators' define, the hub's bit
    src = (HERE / "b1/fused_ops/qsa_rows/op.py").read_text()
    assert 'named_s["brisc"]["qr_scuts"] = cuts & STREAM_CUTS' in src and '("QR_SCUTS", "1")' in src
    assert '[("QR_AGG_ATOMIC", "1")] if cuts & CUT_ATOMIC else ()' in src
    assert qr.CUT_ATOMIC & qr.HUB_CUTS and not qr.CUT_KEYS & qr.HUB_CUTS


def test_qsa_rows_phased_fronts():
    """CUT_PHASED (2048, the hub's word, with deep): the hub's front() in two halves.  front_a (the block mean, the index query and
    the block key) runs a row at a time as the rows' tokens come, then front_b (the cache row and the six query rows) for every
    row, while the selection runs.  Each vector goes through front()'s operations: the halves' mean, rotation and copy calls are
    front()'s with the vector's own scale, their loads are front()'s, the eps follows the vector's count of values, and each
    square, reduction and rsqrt is a tile of the vector's own.  The pages: a row's first half is two pages of O1 (the index query,
    then the block key or an empty page) and its second half one page of O1 and two of Q, in CBs of 3 R and 2 R pages where no
    run wraps.  Before a half's first scalar() the math and pack threads wait for their own Tensix instructions to be in and
    done (pushes_in: the mailbox read would otherwise hold back the pack thread's push of RC's pages, which the unpacker waits
    for before it writes the mailbox).  The BRISC sends the second halves between the selection's steps, and the rest after the
    lists exchange, where a write barrier lands every row before GO_ATTN (test_qsa_rows_phased_schedule walks the schedule)."""

    import re

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    one = (BLOCKS / "qsa_hub.hpp").read_text()
    hub = (BLOCKS / "qsa_rows_hub.hpp").read_text()
    front = one[one.index("static void __attribute__((noinline)) front(") : one.index("}  // namespace qsa_hub_compute")]
    assert "#ifdef STEP" not in front and "#else" not in front  # the one-row hub's front() is the rows hub's path, whole
    half_a = hub[hub.index("front_a(uint32_t base") : hub.index("front_b(uint32_t base")]
    half_b = hub[hub.index("front_b(uint32_t base") : hub.index("}  // namespace qsa_rows_front")]
    sfpu = lambda s: [l.strip() for l in s.splitlines() if "rotate_cs<" in l or "qa::copy<" in l or "mean_ring<" in l]
    loads = lambda s: [l.strip() for l in s.splitlines() if "load_f(" in l and "ss_base" not in l]
    # front()'s scales: r[0] the index query, r[1] K, r[2 + h] head h, r[8] the block key; front_b's r[i] is front()'s r[i + 1]
    as_front = lambda l: l.replace("r_iq", "r[0]").replace("r_bk", "r[8]")
    shift = lambda l: re.sub(r"r\[(\d)\]", lambda m: f"r[{int(m.group(1)) + 1}]", l)
    assert sorted([as_front(l) for l in sfpu(half_a)] + [shift(l) for l in sfpu(half_b)]) == sorted(sfpu(front))
    assert len(sfpu(front)) == 12 and sorted(loads(half_a) + loads(half_b)) == sorted(loads(front))
    assert "mean_eps<0x3C000000>" in half_a and "0x3B800000" not in half_a and "mean_eps<0x3B800000>" in half_b and "0x3C000000" not in half_b
    for half in (half_a, half_b):
        assert half.count("calculate_rsqrt<false, 2, true, false, false>") == 1 and half.count("reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(X2_CB, VB, i, 0, 0)") == 1
    assert "slots + (i == 0 ? S_K : S_Q + i - 1) * 4096" in half_b and "mul_tiles(VG, VH, 0, 0, i)" in half_b
    assert "i == 0 ? slots + S_IQ * 4096 : m_base" in half_a and half_a.count("emit(0, O1_CB)") == 2 and "emit(0, Q_CB, 2)" in half_b
    # the math and pack threads' pushes are in before their first mailbox read of a half; the one-row front() is as it was
    pushes = hub[hub.index("static FORCE_INLINE void pushes_in() {") :]
    pushes = pushes[: pushes.index("}\n")]
    assert "MATH((ckernel::tensix_sync()));" in pushes and "PACK((ckernel::tensix_sync()));" in pushes and "UNPACK" not in pushes
    for half in (half_a, half_b):
        assert half.count("pushes_in();") == 1
        assert half.index("emit(0, RC_CB, n);") < half.index("cb_wait_front(RC_CB, n);") < half.index("pushes_in();") < half.index("scalar(RC_CB")
    assert "pushes_in" not in one and "tensix_sync" not in front
    # the compute: every row's first half, then every row's second half; each half leaves X2, SS and RC at their bases
    compute = hub[hub.index("if constexpr ((CT::cuts & CUT_PHASED) != 0) {\n                static_assert(CT::deep"):]
    compute = compute[: compute.index("} else {")]
    assert compute.index("front_a<TT>(") < compute.index("front_b<TT>(") and compute.count("FRONT_PAGES - used") == 3 and compute.count("FRONT_PAGES - 7") == 3
    assert "const uint32_t used = 1 + completing;" in compute and "if (!completing) {\n                        cb_reserve_back(O1_CB, 1);" in compute
    # the BRISC: a row's first half two pages (the block key at o1 + 2048), the second halves a page of O1 and two of Q each
    brisc = hub[hub.index("// CUT_PHASED: a row's first half, its index query"):]
    brisc = brisc[: brisc.index("} else {")]
    assert "cb_wait_front(O1_CB, 2);" in brisc and "o1 + 2048 + 64 * t" in brisc and "cb_pop_front(O1_CB, 2);" in brisc and "A_CACHE" not in brisc
    drain = hub[hub.index("static FORCE_INLINE void drain("):]
    drain = drain[: drain.index("static FORCE_INLINE void run(")]
    assert "cb_pop_front(O1_CB, 1);" in drain and "cb_pop_front(Q_CB, 2);" in drain and "sreg + S_Q + drained * S_Q_ROW, 3072" in drain
    assert hub.count("drain(false, drained, qa, position, sreg, base);") == 3 and hub.count("drain(true, drained, qa, position, sreg, base);") == 2
    assert drain.index("noc_async_writes_flushed();") < drain.index("cb_pop_front(O1_CB, 1);") and "noc_async_write_barrier" not in drain
    final = hub[hub.index("mark(T_MERGE);") : hub.index("mc_go(scratch, go, QC_GO_ATTN);")]
    assert final.index("exchange();\n            mark(T_XI);") < final.index("drain(true, drained") < final.index(
        "noc_async_write_barrier();  // the cache rows in DRAM before GO_ATTN") < final.index("mc(in_part(H_XI), sreg + S_LISTS")
    op = (HERE / "b1/fused_ops/qsa_rows/op.py").read_text()
    assert "{qstep.H_O1: 3 * rows, qstep.H_Q: 2 * rows} if cuts & CUT_PHASED" in op
    # the pages: the compute's pushes in order, the DM's runs from the read pointer, in CBs of 3 R (O1) and 2 R (Q) pages
    for R in range(1, qr.R_MAX + 1):
        for p0 in range(4):
            o1 = [page for r in range(R) for page in (("iq", r), ("bk" if (p0 + r) % 4 == 3 else "empty", r))] + [("cache", r) for r in range(R)]
            assert len(o1) == 3 * R
            at = 0
            for r in range(R):  # the first halves: two pages from the read pointer, the run whole
                assert at % (3 * R) + 2 <= 3 * R and o1[at] == ("iq", r) and o1[at + 1][1] == r
                at += 2
            for r in range(R):  # the second halves: a page of O1 (and two of Q from 2 r)
                assert at % (3 * R) + 1 <= 3 * R and o1[at] == ("cache", r) and (2 * r) % (2 * R) + 2 <= 2 * R
                at += 1
    with pytest.raises(ValueError, match="deep"):
        qr.check_cuts(qr.CUT_PHASED, deep=False, agg=True)
    qr.check_cuts(qr.CUTS, deep=True, agg=True)


def test_qsa_rows_phased_schedule():
    """CUT_PHASED's sends against every schedule the selection can give them.  The BRISC's steps from the index queries'
    exchange to GO_ATTN come from the kernel's source in order: its exchanges, its non-blocking drains (after GO_SCORE, after
    each round's GO and after GO_EMIT) and, after the lists exchange, its blocking drain and a write barrier before the lists
    go out with GO_ATTN; with CUT_SERIAL a blocking drain and a barrier come first, before the index queries' exchange.  The
    rounds' steps run four times, or not at all when the last row keeps every block (qc_all_kept, monotone in the position, so
    every row then does).  The compute pushes each row's two first-half pages, then each row's cache row (O1) and two query
    tiles (Q), never waiting for the BRISC (its CBs of 3 R and 2 R pages hold every page).  For every R, every row's residue,
    keep-all, selecting and mixed rows (some keep every block, others select), tiny positions, and every order in which the
    compute's pushes can fall between the drains: each row is sent once and in order from the pages the compute wrote it into
    (a send's writes leave the hub before its pages are popped), no run of pages wraps, each pointer ends at its base, and a
    barrier after the last send comes before GO_ATTN, whether the rounds ran or not; with CUT_SERIAL every row is out, and its
    writes landed, before the first exchange."""

    import itertools

    from models.demos.blackhole.qwen38_flash_next.persistent import qcore, qstep
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    hub = (BLOCKS / "qsa_rows_hub.hpp").read_text()
    body = hub[hub.index("uint32_t drained = 0;") : hub.index("mc_go(scratch, go, QC_GO_ATTN);")]
    first_exchange = body.index("exchange();  // the R rows' index queries")
    serial = body[body.index("if constexpr ((CT::cuts & CUT_SERIAL) != 0) {") : first_exchange]
    assert serial.index("drain(true, drained, qa, position, sreg, base);") < serial.index("noc_async_write_barrier();")
    body = body[first_exchange:]
    rounds_at, rounds_end = body.index("if (every_kept) {"), body.index("// ---- each row's quotas")
    assert "const bool every_kept = kept[R - 1];" in hub and "kept[r] = qc_all_kept(position + r, k_need);" in hub
    tokens = {"exchange();": "exchange", "drain(false,": "drain", "drain(true,": "final"}
    found = sorted((m.start(), name) for text, name in tokens.items() for m in re.finditer(re.escape(text), body))
    steps = [(name, rounds_at < at < rounds_end) for at, name in found]
    assert steps == [("exchange", False), ("drain", False), ("drain", True), ("exchange", True), ("drain", False), ("exchange", False),
                     ("final", False)], steps
    tail = body[body.index("drain(true,"):]
    assert tail.index("noc_async_write_barrier();") < tail.index("mc(in_part(H_XI), sreg + S_LISTS")  # the rows land before GO_ATTN
    drain = hub[hub.index("static FORCE_INLINE void drain("):]
    drain = drain[: drain.index("static FORCE_INLINE void run(")]
    assert "while (drained < R && (block || (cb_pages_available_at_front(O1_CB, 1) && cb_pages_available_at_front(Q_CB, 2))))" in drain
    assert drain.index("noc_async_writes_flushed();") < drain.index("cb_pop_front(O1_CB, 1);") < drain.index("cb_pop_front(Q_CB, 2);")

    rounds = int(re.search(r"constexpr uint32_t QC_ROUNDS = (\d+);", (HERE / "kernels/qc_common.h").read_text()).group(1))
    assert rounds == 4

    def brisc(every_kept, serial):
        """The BRISC's steps in order: with CUT_SERIAL the blocking drain first; the rounds' (one contiguous run in the source)
        four times, or none."""
        first = next(i for i, (_, r) in enumerate(steps) if r)
        block = [n for n, r in steps if r]
        tail = [n for n, _ in steps[:first]] + ([] if every_kept else block * rounds) + [n for n, r in steps[first + len(block):]]
        return (["final"] if serial else []) + tail

    def run(R, p0, plan, every_kept, serial):
        """plan[i]: the compute's pushes done (of 2 R: row r's O1 page at 2 r, its Q tiles at 2 r + 1) at the i-th non-blocking
        drain; a blocking one waits for all of them and is followed by a write barrier."""
        o1 = [page for r in range(R) for page in (("iq", r), ("bk" if (p0 + r) % 4 == 3 else "empty", r))] + [("cache", r) for r in range(R)]
        q = [("q", r) for r in range(R) for _ in range(2)]
        cap_o1, cap_q = 3 * R, 2 * R
        assert len(o1) == cap_o1 and len(q) == cap_q  # the compute never waits: its CBs hold every page it pushes
        rd = 2 * R  # the first halves: two pages a row, popped before the index queries' exchange
        qrd = drained = 0
        events, k = [], 0
        for name in brisc(every_kept, serial):
            if name == "exchange":
                events.append("exchange")
                continue
            done = 2 * R if name == "final" else plan[k]
            k += name == "drain"
            while drained < R:
                o1_in = 2 * R + sum(1 for r in range(R) if 2 * r < done) - rd
                q_in = 2 * sum(1 for r in range(R) if 2 * r + 1 < done) - qrd
                if not (o1_in >= 1 and q_in >= 2):
                    assert name != "final", "the blocking drain waits for pages the compute has pushed"
                    break
                assert rd % cap_o1 + 1 <= cap_o1 and qrd % cap_q + 2 <= cap_q  # no run wraps
                assert o1[rd] == ("cache", drained) and q[qrd : qrd + 2] == [("q", drained)] * 2
                events.append(("send", drained))
                rd, qrd, drained = rd + 1, qrd + 2, drained + 1
            if name == "final":
                events.append("barrier")
        assert k == len(plan)
        assert [e[1] for e in events if isinstance(e, tuple)] == list(range(R)) and rd == cap_o1 and qrd == cap_q
        last_send = max(i for i, e in enumerate(events) if isinstance(e, tuple))
        assert "barrier" in events[last_send:]  # every row's writes land before GO_ATTN
        if serial:
            assert last_send < events.index("barrier") < events.index("exchange")
        return events

    K = qcore.K
    boundary = max(p for p in range(4 * K) if qstep.all_kept(p, K))
    positions = sorted({*range(8), *range(boundary - qr.R_MAX - 1, boundary + 3), *(c - 4 + r for c in (2048, 8192) for r in range(4))})
    seen = {"keep-all": 0, "mixed": 0, "select": 0}
    for R in range(1, qr.R_MAX + 1):
        for P in positions:
            kept = [qstep.all_kept(P + r, K) for r in range(R)]
            assert kept == sorted(kept, reverse=True)  # the rows that keep every block come first: the last row's decides for all
            every_kept = kept[-1]
            seen["keep-all" if every_kept else "mixed" if any(kept) else "select"] += 1
            n = brisc(every_kept, False).count("drain")
            assert n == (2 if every_kept else 6)
            for plan in itertools.combinations_with_replacement(range(2 * R + 1), n):  # every monotone order of the pushes
                run(R, P, list(plan), every_kept, False)
            run(R, P, [2 * R] * n, every_kept, True)
    assert all(seen.values()), seen


def test_qsa_rows_thread_trace_and_serial():
    """CUT_TTRACE (4096) and CUT_SERIAL (8192), the hub's bits for finding what stops CUT_PHASED's halves.  CUT_TTRACE: each of
    the compute's three threads writes its last point (the half, the row and a WP_* point) into its own word at H_TTRACE, which
    the BRISC zeroes with the front stamps; every point of both halves is passed by all three threads in the same order (the
    points sit outside the thread macros), so the three words show where each one stopped.  Without the bit the points are no
    code.  CUT_SERIAL: the BRISC's blocking drain and a write barrier before the index queries' exchange.  Both need CUT_PHASED,
    and CUT_TTRACE the front stamps."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    hub = (BLOCKS / "qsa_rows_hub.hpp").read_text()
    where = hub[hub.index("struct Where {") : hub.index("template <bool TT = false>\nstatic void __attribute__((noinline)) front_a(")]
    assert where.index("if constexpr (TT) {") < where.index("UNPACK((reinterpret_cast<volatile uint32_t*>(at)[0] = row | point));") < where.index(
        "MATH((reinterpret_cast<volatile uint32_t*>(at)[1] = row | point));") < where.index("PACK((reinterpret_cast<volatile uint32_t*>(at)[2] = row | point));")
    half_a = hub[hub.index("front_a(uint32_t base") : hub.index("front_b(uint32_t base")]
    half_b = hub[hub.index("front_b(uint32_t base") : hub.index("}  // namespace qsa_rows_front")]
    points = lambda text: re.findall(r"W::passed\(qsa_rows::WP_(\w+)(?: \+ (\w+))?\)", text)
    assert [p for p, _ in points(half_a)] == ["MEAN", "SQUARES", "SQ_IN", "SUMS", "SUMS_IN", "SCALES", "SC_IN", "SCALAR", "SCALAR", "O1", "KEY", "END"]
    assert [p for p, _ in points(half_b)] == ["SQUARES", "SQ_IN", "SUMS", "SUMS_IN", "SCALES", "SC_IN", "SCALAR", "O1", "Q", "END"]
    for half in (half_a, half_b):  # a point never sits inside one thread's macro
        for line in half.splitlines():
            assert "W::passed" not in line or not re.search(r"\b(UNPACK|MATH|PACK)\(", line), line
    # a point follows each wait of its half: the CB waits, the scalars and the emits
    assert "cb_wait_front(X2_CB, n);\n    W::passed(qsa_rows::WP_SQ_IN);" in half_b and "cb_wait_front(SS_CB, n);\n    W::passed(qsa_rows::WP_SUMS_IN);" in half_b
    assert "r[i] = scalar(RC_CB, i);\n        W::passed(qsa_rows::WP_SCALAR + i);" in half_b and "emit(0, Q_CB, 2);\n    tile_regs_release();\n    W::passed(qsa_rows::WP_Q);" in half_b
    compute = hub[hub.index("constexpr bool TT = (CT::cuts & CUT_TTRACE) != 0;") : hub.index("// ---- a row at a time: the norms and rotations on the row's window, the block mean")]
    assert compute.index("W::at = base + H_TTRACE;") < compute.index("W::row = 4096 + (r << 8);") < compute.index("front_a<TT>(") < compute.index(
        "W::passed(WP_SKIP);") < compute.index("W::passed(WP_EMPTY);") < compute.index("W::row = 8192 + (r << 8);") < compute.index("front_b<TT>(")
    zero = hub[hub.index("if constexpr ((CT::cuts & CUT_FTRACE) != 0) {\n                for (uint32_t w = 0; w < C_WORDS; ++w) {"):]
    zero = zero[: zero.index("const uint32_t done0")]
    assert "for (uint32_t w = 0; w < C_THREADS; ++w) {\n                        pd_store(base + H_TTRACE + 4 * w, 0);" in zero
    assert qr.H_TTRACE == qr.H_CTRACE + 4 * qr.C_WORDS and qr.H_TTRACE + 4 * qr.C_THREADS <= qr.H["XG"] and qr.C_THREADS >= 3
    # the points: distinct, each in a byte, the scalars' run below O1 (front_b reads seven); a word's text
    assert len(set(qr.WHERE.values())) == len(qr.WHERE) and max(qr.WHERE.values()) < 256 and qr.WHERE["SCALAR"] + 7 <= qr.WHERE["O1"]
    assert qr.where(0) == "-" and qr.where(8192 + (3 << 8) + qr.WHERE["SCALAR"] + 4) == "second half row 3 past SCALAR 4"
    assert qr.where(4096 + qr.WHERE["SC_IN"]) == "first half row 0 past SC_IN"
    # CUT_SERIAL: before the index queries' exchange (test_qsa_rows_phased_schedule walks it)
    assert hub.index("if constexpr ((CT::cuts & CUT_SERIAL) != 0) {") < hub.index("exchange();  // the R rows' index queries")
    for cuts, what in ((qr.CUT_TTRACE | qr.CUT_FTRACE, "CUT_PHASED"), (qr.CUT_SERIAL, "CUT_PHASED"), (qr.CUT_TTRACE | qr.CUT_PHASED, "CUT_FTRACE")):
        with pytest.raises(ValueError, match=what):
            qr.check_cuts(cuts, deep=True, agg=True)
    qr.check_cuts(qr.CUT_PHASED | qr.CUT_FTRACE | qr.CUT_TTRACE | qr.CUT_SERIAL, deep=True, agg=False)
    assert qr.CUT_TTRACE & qr.HUB_CUTS and qr.CUT_SERIAL & qr.HUB_CUTS and not (qr.CUT_TTRACE | qr.CUT_SERIAL) & qr.STREAM_CUTS


def test_qsa_rows_stage_keyed_and_candidates():
    """CUT_STAGE, CUT_KEYED and CUT_CANDS, the streamers' word: the stage puts a row's heads pages where the one-row launch's
    pages go (page i at i x 128) before PFREE, and sends the 7,680 bytes in one write after it; the stored keys are qc_key of the
    one-row launch's stored scores; the candidate lists give each round the counts of the full scan.  Without the bits every
    binary is the one before."""

    import random

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    hpp = (BLOCKS / "qsa_rows.hpp").read_text()
    assert (qr.CUT_STAGE | qr.CUT_KEYED | qr.CUT_CANDS) & qr.STREAM_CUTS and not (qr.CUT_STAGE | qr.CUT_KEYED | qr.CUT_CANDS) & qr.HUB_CUTS
    # the stage: before the PFREE wait, the slot's 60 pages; after it, one write; the one-row path after both
    loop = hpp[hpp.index("const uint32_t groups = flag & 0xFF;") :]
    loop = loop[: loop.index("for (uint32_t i = 0; i < 60;) {")]
    assert loop.index("stage_row(limit - size);") < loop.index("pd_wait_ge(pfree, k);") < loop.index(
        "noc_async_write(limit - size, get_noc_addr(hx, hy, slot), STAGE_BYTES);") < loop.index("noc_semaphore_inc(done1, 1);")
    stage = hpp[hpp.index("static FORCE_INLINE void stage_row(uint32_t stage) {") :]
    stage = stage[: stage.index("// RT args: 0 region")]
    assert "get_noc_addr(my_x[noc_index], my_y[noc_index], stage + i * 128)" in stage
    assert stage.index("noc_async_writes_flushed();") < stage.index("cb_pop_front(CT::ao8_cb, 1);") < stage.index("noc_async_write_barrier();")
    assert qr.header_constants(("STAGE_BYTES", "CAND_ROW"))["STAGE_BYTES"] == 60 * 128 <= qr.DEEP_OUT_PAGES * 128
    assert qr.R_MAX * qr.header_constants(("CAND_ROW",))["CAND_ROW"] <= qr.DEEP_OUT_PAGES * 128
    # the stored keys: qc_key of the stored score, so the rounds' and the emit's keys are the one-key loops'
    def key(bits):
        return (bits ^ ((0xFFFF if bits & 0x8000 else 0) | 0x8000)) & 0xFFFF

    assert "scores[32 * t + i] = static_cast<uint16_t>(qc_key(first + i < complete ? (in[i] + 0x8000u) >> 16 : 0xC2C8u));" in hpp
    assert "return stored;  // CUT_KEYED" in hpp and hpp.count("key_of<SC>(") >= 6
    for bits in (0, 0x7F80, 0x8000, 0xC2C8, 0x3F80, 0xFFFF, 0xBF80):
        assert key(bits) <= 0xFFFF and (key(bits) >> 12) <= 15
    # the candidate lists: each round's counts as the full scan's, on keys with ties and the hub's prefixes (each the one before
    # with a nibble, or 0 throughout for a row that keeps every block)
    rng = random.Random(11)
    for _ in range(200):
        n = 32 * rng.randint(1, 4)
        keys = [key(rng.choice([0x3F80, 0xBF80, 0x4000, 0xC2C8, rng.getrandbits(16)])) for _ in range(n)]
        kept = rng.random() < 0.2
        prefixes, prefix = [], 0
        for r in range(4):
            prefixes.append(0 if kept else prefix)
            pick = keys[rng.randrange(n)]
            prefix = (prefix << 4) | ((pick >> (12 - 4 * r)) & 15)
        lst = None
        for r in range(4):
            shift, pfx = 12 - 4 * r, prefixes[r]
            full = [0] * 16
            for k in keys:
                if k >> (shift + 4) == pfx:
                    full[(k >> shift) & 15] += 1
            got = [0] * 16
            if r == 0:
                for k in keys:
                    got[k >> 12] += 1
            elif r == 1:
                lst = []
                for k in keys:
                    if k >> (shift + 4) == pfx:
                        got[(k >> shift) & 15] += 1
                        lst.append(k)
            else:
                new = []
                for k in lst:
                    if k >> (shift + 4) == pfx:
                        got[(k >> shift) & 15] += 1
                        new.append(k)
                if r == 2:
                    lst = new
            assert got == full, (r, kept)
    cands = hpp[hpp.index("static FORCE_INLINE void hist_cands(") :]
    cands = cands[: cands.index("template <uint32_t SC, typename AggAt>")]
    assert "++h[key_of<SC>(w & 0xFFFFu) >> 12];" in cands and "out[m++] = static_cast<uint16_t>(k0);" in cands
    assert "for (uint32_t e = 0; e < 2 && i + e < m; ++e) {" in cands and "out[kept++] = static_cast<uint16_t>(k);" in cands
    assert "lists + row * CAND_ROW" in hpp


def test_qsa_rows_set_b_cores_are_idle():
    """Set B: 40 cores inside the multicast rectangles (every core but the two hub cores), none a streamer, in row order."""

    from models.demos.blackhole.qwen38_flash_next.persistent import bench
    from models.demos.blackhole.qwen38_flash_next.persistent import qstep
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    grid = (11, 10)
    nm = bench.mock_noc_map(grid)
    ctrl, hub2 = (5, 9), (5, 8)
    streamers = [(x, y) for y in range(grid[1]) for x in (0, 1, 9, 10)]
    geo = qstep.geometry(bench.Geometry(grid, ctrl, nm[ctrl], [], streamers, [], [], nm, [0], []), hub2)
    b = qr.set_b_cores(geo)
    assert len(b) == len(set(b)) == qr.CORES and not set(b) & (set(streamers) | {ctrl, hub2})
    assert b == sorted(b, key=lambda c: (c[1], c[0]))
    agg = qr.agg_cores(geo)
    assert len(agg) == len(set(agg)) == qr.R_MAX and not set(agg) & (set(b) | set(streamers) | {ctrl, hub2})
    assert qr.idle_cores(geo)[: qr.CORES + qr.R_MAX] == b + agg


def test_qsa_three_rects():
    """QsaStep.three_rects (b1/QSA_ROWS.md 3): merged_rects makes one of every two of the QSA hub's rectangles that span the same
    NoC rows and are apart only by the NoC columns without Tensix cores, so the four (logical columns 0 to 4, column 5 rows 0 to
    7, column 6, columns 7 to 10) become three over the same 108 cores, both hub cores still out.  It refuses a rectangle whose
    count is not its Tensix columns times its rows.  pieces writes hub_rects into the hub's arguments (count, then six words a
    rectangle), the R-row launch takes them from there, and both hubs read the count at run time, so the binaries do not change;
    install sets it from --qsa-three-rects (off by default), and the probe's --rects runs either or both."""

    import inspect
    import types

    from models.demos.blackhole.qwen38_flash_next.persistent import bench, full
    from models.demos.blackhole.qwen38_flash_next.persistent import qstep
    from models.demos.blackhole.qwen38_flash_next.persistent.serving import install

    grid = (11, 10)
    nm = bench.mock_noc_map(grid)
    ctrl, hub2 = (5, 9), (5, 8)
    streamers = [(x, y) for y in range(grid[1]) for x in (0, 1, 9, 10)]
    geo = qstep.geometry(bench.Geometry(grid, ctrl, nm[ctrl], [], streamers, [], [], nm, [0], []), hub2)
    assert geo.rects == [(1, 2, 5, 11, 50, 0), (6, 2, 6, 9, 8, 0), (7, 2, 7, 11, 10, 0), (10, 2, 13, 11, 40, 0)]
    three = qstep.merged_rects(geo.rects)
    assert three == [(1, 2, 5, 11, 50, 0), (6, 2, 6, 9, 8, 0), (7, 2, 13, 11, 50, 0)]
    assert qstep.merged_rects(three) == three and qstep.GAP_COLUMNS == (8, 9)

    def cores(rects):
        return {c for c, (x, y) in nm.items() if any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1, _, _ in rects)}

    assert cores(three) == cores(geo.rects) == set(nm) - {ctrl, hub2} and sum(r[4] for r in three) == 108
    for bad in ([(1, 2, 5, 11, 49, 0)], [(10, 2, 7, 11, 10, 0)]):  # a count that is not columns times rows; corners out of order
        with pytest.raises(RuntimeError):
            qstep.merged_rects(bad)
    assert qstep.merged_rects([(7, 2, 7, 11, 10, 0), (10, 3, 13, 11, 36, 0)]) == [(7, 2, 7, 11, 10, 0), (10, 3, 13, 11, 36, 0)]  # other rows
    fake = types.SimpleNamespace(geo=geo, three_rects=False)
    assert qstep.QsaStep.hub_rects(fake) == geo.rects
    fake.three_rects = True
    assert qstep.QsaStep.hub_rects(fake) == three
    assert "        self.three_rects = False\n" in inspect.getsource(qstep.QsaStep.__init__)
    pieces = inspect.getsource(qstep.QsaStep.pieces)
    assert "        hub_rects = self.hub_rects()\n" in pieces and "for x0, y0, x1, y1, dests, loop in hub_rects:" in pieces
    assert "len(hub_rects), *rects, *front_args]" in pieces and "geo.rects" not in pieces
    op = (HERE / "b1/fused_ops/qsa_rows/op.py").read_text()
    assert "n_rects = rk.hub_rt[9]\n" in op and "rects = rk.hub_rt[10 : 10 + 6 * n_rects]\n" in op
    hub = (HERE / "b1/unified_kernels/qsa_rows_hub.hpp").read_text()
    assert "n_rects = rects;\n" in hub and "RECT0 = args.base + 8;\n" in hub
    one = (HERE / "b1/unified_kernels/qsa_hub.hpp").read_text()
    assert one.count("for (uint32_t r = 0; r < n_rects; ++r) {") == 2 and "n_rects = args[9];" in one
    dm = (HERE / "kernels/qc_hub_dm.cpp").read_text()
    assert "    n_rects = get_arg_val<uint32_t>(9);\n" in dm and dm.count("for (uint32_t r = 0; r < n_rects; ++r) {") == 2
    assert install.Options().qsa_three_rects is False and "step.three_rects = o.qsa_three_rects" in inspect.getsource(install.install)
    must = ["--path", "hybrid", "--out", "unused"]
    assert full.parser().parse_args([*must, "--qsa-three-rects"]).qsa_three_rects and not full.parser().parse_args(must).qsa_three_rects
    probe = _load_probe("qsa_rows_probe")
    assert probe.RECTS == {4: "", 3: ", three rectangles"}
    for bad in ("5", "4,4", ""):
        with pytest.raises(SystemExit):
            probe.main(["--rects", bad])
    rig = types.SimpleNamespace(step=types.SimpleNamespace(three_rects=False))
    probe.Rig.set_rects(rig, 3)
    assert rig.step.three_rects is True
    probe.Rig.set_rects(rig, 4)
    assert rig.step.three_rects is False
    src = inspect.getsource(probe.run_case)
    assert src.index("rig.set_rects(4)\n    rig.load(case)") < src.index("refs.append(") < src.index("if 3 in a.rects:")
    assert "for nr in a.rects:\n            rig.set_rects(nr)" in src and "minus_rects4_us" in src


def test_qsa_rows_aggregator_layout_fits():
    """An aggregator's arrays: a round's 40 cores' counts (32 bytes each) for four rounds, 40 lists, the sums (two words a 16-bit
    count pair) and the merged list, in that order above the streamers' region and below the hub's; its semaphore is neither a
    DONE counter nor set B's, and a streamer's RT args carry R_MAX aggregators after its places."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    A, S = qr.A, qr.S
    assert A["HIST"] == S["REGION"] and A["IDS"] == A["HIST"] + qr.ROUNDS * qr.CORES * 32 and A["SUM"] == A["IDS"] + qr.CORES * qr.LIST
    assert A["LIST"] == A["SUM"] + 64 and A["END"] == A["LIST"] + qr.LIST and A["END"] <= qr.H["REGION"]
    assert all(v % 64 == 0 for v in A.values()) and qr.AGG_SEM not in (0, 1, qr.DONE_B_SEM)
    # a NoC write keeps the low four address bits: every source and destination of the aggregators' writes is 16-byte aligned
    assert all(v % 16 == 0 for v in (S["HIST"], S["IDS"], qr.H["XH"], qr.H["XI"], qr.LIST))


def test_qsa_rows_probe_breakdown(monkeypatch, capsys):
    """The probe's breakdown: a phase in us from the chip's hub start, the slowest and the fastest core of a core phase, a row's
    core phases from the set that ran the row, the segments; and its print."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    monkeypatch.setenv("QWEN38_QSA_POS", "device")
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("qsa_rows_probe", HERE / "b1/probes/qsa_rows_probe.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    T, C, R = qr.STAMP, qr.TRACE, 5
    hub = 1000 + 100 * np.arange(T["WORDS"], dtype=np.uint32)
    sets = {"A": np.zeros((1, 40, C["WORDS"]), np.uint32), "B": np.zeros((1, 40, C["WORDS"]), np.uint32)}
    for j in range(40):
        sets["A"][0, j] = 1000 + 10 * np.arange(C["WORDS"]) + j
        sets["B"][0, j] = 5000 + np.arange(C["WORDS"]) + 2 * j
    geo = types.SimpleNamespace(streamers=["A"] * 40)
    rows = types.SimpleNamespace(stamps=lambda: [hub], trace=lambda cores: sets[cores[0]])
    monkeypatch.setattr(probe.qr, "set_b_cores", lambda g: ["B"] * 40)
    monkeypatch.setattr(probe.qr, "agg_cores", lambda g: ["A"] * qr.R_MAX)
    rig = types.SimpleNamespace(rows=rows, step=types.SimpleNamespace(geo=geo))
    b = probe.breakdown(rig, R, 2, 1.0, True)
    c = b["chips"][0]
    assert c["hub"]["PROJ"] == 100 * T["PROJ"] and c["hub"]["FRONT"] == [100 * (T["FRONT"] + r) for r in range(R)]
    assert c["cores"]["TN_GATHER"][0] == [10 * (C["TN_GATHER"]) + 39, 39, 10 * C["TN_GATHER"]]
    assert c["cores"]["TN_GATHER"][1] == [4000 + C["TN_GATHER"] + 1 + 78, 39, 4000 + C["TN_GATHER"] + 1]
    s = c["segments"]
    assert s["fronts"] == 100 * (T["FRONT"] + R - 1 - T["PROJ"]) and s["attention_first_row"] == 100 * (T["GATE"] - T["LISTS"])
    assert s["total"] == 100 * T["END"] and len(s["rounds"]) == qr.ROUNDS
    assert s["rounds"][1] == {"cores": 100 * (T["HIST"] + 1 - T["ROUND"]), "sums": 100 * (T["SUMS"] - T["HIST"]), "exchange": 100 * (T["XH"] - T["SUMS"]),
                              "decide": 100 * (T["ROUND"] - T["XH"])}
    assert s["lists"]["merge"] == 100 * (T["MERGE"] - T["EMIT"]) and s["lists"]["multicast"] == 100 * (T["LISTS"] - T["XI"])
    probe.print_breakdown("P 8188 R 5", (2, True, False, False, False, 0), b, R)
    text = capsys.readouterr().out
    assert "row 1 (set B)" in text and "segments:" in text and "selection: rounds 0:" in text and "aggregators (slowest" in text
    assert c["cores"]["AGG_LIST"] == [10 * C["TB_EMIT"] + 39, 39, 10 * C["TB_EMIT"]]
    assert probe.parse_forms("1:0,2:1,1:0:1,1:0:0:1,1:0:0:0:1,1:0:1:1:1:7") == [
        (1, False, False, False, False, 0), (2, True, False, False, False, 0), (1, False, True, False, False, 0), (1, False, False, True, False, 0),
        (1, False, False, False, True, 0), (1, False, True, True, True, 7)]
    assert probe.form_key(probe.BASE_FORM) == "" and probe.form_key((1, False, True, False, False, 0)) == "_split1_deep0_agg1_xg0_union0"
    assert probe.form_key((1, False, True, True, True, 3)) == "_split1_deep0_agg1_xg1_union1_cuts3"
    assert probe.parse_forms("1:0:1:1:1:255") == [(1, False, True, True, True, 255)]
    assert probe.parse_forms("1:1:1:1:1:2047") == [(1, True, True, True, True, 2047)]
    assert probe.parse_forms("1:1:1:1:1:4095") == [(1, True, True, True, True, 4095)]
    for bad in ("1:0:0:0:0:2048", "1:1:1:1:1:4096"):  # CUT_PHASED without deep; a bit past the word
        with pytest.raises(SystemExit):
            probe.parse_forms(bad)
    for bad in ("1:0:0:0:0:128", "1:1:0:0:0:256", "1:0:0:0:0:288", "1:1:0:0:0:512", "1:0:0:0:0:1088"):
        with pytest.raises(SystemExit):
            probe.parse_forms(bad)


def test_qsa_rows_probe_selection_diagnostics(monkeypatch):
    """When a row's kept blocks differ, the probe says where (the counts, the first index, the blocks missing and extra) and how
    its selection on the hubs differs from the base form's (the first round whose prefix or need differs, each chip's first
    core whose quota differs, the aggregator's counts summed over cores and chips); and the rows' union of kept blocks."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    monkeypatch.setenv("QWEN38_QSA_POS", "device")
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("qsa_rows_probe", HERE / "b1/probes/qsa_rows_probe.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    d = probe.list_detail(np.array([1, 2, 4, 5]), np.array([1, 2, 3, 4, 5, 6]))
    assert d == {"count": 4, "ref_count": 6, "first": 2, "missing": 2, "missing_first": [3, 6], "extra": 0, "extra_first": []}
    assert probe.list_detail(np.array([1, 2]), np.array([1, 2, 3]))["first"] == 2

    def chip(key, rounds, quotas):
        return [{"key": key, "rounds": rounds, "quotas": quotas}]

    zeros = [0] * qr.CORES
    base = [chip(0x1234, [[1, 9], [0x12, 4], [0x123, 2], [0x1234, 1]], [1] + zeros[1:])] * 4
    me = [chip(0x1234, [[1, 9], [0x12, 4], [0x123, 2], [0x1234, 1]], zeros)] * 4
    counts = np.zeros((4, qr.ROUNDS, qr.CORES, 16), np.uint16)
    counts[:, 0, :, 3] = 2
    sd = probe.selection_detail(me, base, 0, counts)
    assert sd["first_round_differing"] is None and sd["quotas_first_differing"] == [0] * 4 and sd["quota_sums"] == [0] * 4
    assert sd["chips_agree"] and sd["agg_sums"][0][3] == 4 * qr.CORES * 2 and sum(sd["agg_sums"][1]) == 0
    u = probe.union_stats([np.array([1, 2, 3]), np.array([2, 3, 4]), np.array([3, 4, 5])])
    assert u == {"kept": [3, 3, 3], "union": 5, "read": 9, "overlap_prev": [2, 2]}


def test_qsa_rows_hub_keeps_the_last_rounds_counts():
    """The hub's quotas split each row's blocks equal to its key over the cores by the last round's counts of each core (H_HIST),
    so the streamers write those to the hub in every form, the aggregators' included; and a row's parameters keep room for the
    decisions a round (PARAM_ROUNDS) after the 40 quotas."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr

    hub = (BLOCKS / "qsa_rows_hub.hpp").read_text()
    assert "in_part(H_HIST) + (((QC_ROUNDS - 1) * CORES + j) * R_MAX + r) * 32" in hub  # the quotas read the last round's counts
    text = (BLOCKS / "qsa_rows.hpp").read_text()
    write = text.index("in_part(H_HIST) + (round * CORES + j) * R_MAX * 32")
    guard = text.rfind("if (", 0, write)
    assert text[guard : text.index("{", guard)].strip() == "if (!CT::agg || round == ROUNDS - 1)"
    assert 16 + 2 * qr.CORES <= qr.PARAM_ROUNDS and qr.PARAM_ROUNDS + 4 * qr.ROUNDS <= qr.PARAM_ROW


def test_qsa_streamer_rectangle_coverage():
    from models.demos.blackhole.qwen38_flash_next.persistent import bench, qstep

    grid = (11, 10)
    nm = bench.mock_noc_map(grid)
    ctrl, hub2 = (5, 9), (5, 8)
    active = [(x, y) for y in range(10) for x in (0, 1, 9, 10)]
    geo = qstep.geometry(bench.Geometry(grid, ctrl, nm[ctrl], [], active, [], [], nm, [0], []), hub2)
    assert qstep.streamer_rects(geo) == [(1, 2, 2, 11, 20, 0), (12, 2, 13, 11, 20, 0)]
    active.extend([(5, 1), (6, 5)])
    rects = qstep.streamer_rects(geo)
    assert len(rects) == 3
    seen = set()
    for x0, y0, x1, y1, count, loop in rects:
        covered = {c for c, (x, y) in nm.items() if x0 <= x <= x1 and y0 <= y <= y1}
        assert len(covered) == count and not loop and not seen.intersection(covered)
        seen.update(covered)
    assert set(active) <= seen and not {ctrl, hub2}.intersection(seen)
    active.append(ctrl)
    with pytest.raises(ValueError):
        qstep.streamer_rects(geo)


def test_packed_qsa_inputs_match_rank_slabs():
    """Packed NoC commands cover exactly the original rank-ordered bytes at both ends."""
    import re

    source = load_gen().qsa_hub(KERNELS)
    assert source == (BLOCKS / "qsa_hub.hpp").read_text()
    for region, slab in (("QH_XIN", 1280), ("QH_XG", 3072)):
        packets = re.findall(rf"mc\(base \+ {region} \+ (\d+), sreg \+ QC_ACT \+ (\d+), (\d+)\);", source)
        cursor = 0
        for src, dst, size in packets:
            assert int(src) == int(dst) == cursor
            assert 0 < int(size) <= 8192
            cursor += int(size)
        assert cursor == 4 * slab


def test_tail_projection_routes_all_fp32_tiles():
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot, qstep

    plan = oneshot.launch_plan(True, 2, True, helpers=40)
    region = dict.fromkeys(("X120", "X121", "X3", "X4", "Z", "GU", "OUTP"), 0)
    pages = []
    for j, strip in enumerate(plan):
        units, _, writes = oneshot.core_lists(plan, j, True, 2, True, region)
        local = [u.n for u in units[-1]]
        assert 1 <= len(local) <= 2
        pages.extend(local)
        for i, (n, (offset, word)) in enumerate(zip(local, writes[-len(local):])):
            assert word & 0xc0000000 == 0x40000000
            assert word & 15 == (6 if i == len(local) - 1 else 0)
            second = word & 0x3ffffff0
            for q in range(12):
                for slot in range(4):
                    first, swap = qstep.row_places(n, slot, q)
                    if 4 <= n < 8:
                        ring = qstep.QH["RING"] + q * 4096
                        assert first == ring + slot * 512 + offset - qstep.QH["XIN"]
                        assert swap == (ring + 2048 + slot * 256 + second - qstep.QH["XIN"] - 512 if second else 0)
                    else:
                        assert (offset, second) == (first, swap)
    assert sorted(pages) == list(range(120))


def test_projection_kind_tracks_program_set():
    from types import SimpleNamespace
    from models.demos.blackhole.qwen38_flash_next.persistent import rows_served as rs

    one = SimpleNamespace(**dict.fromkeys(rs.PLANNED), t={2: {"kind": (True, 2, True), "f": "single"}}, lead_t={})
    single = rs.ProgramSet.of(one)
    grouped = rs.ProgramSet({}, {2: "multi"}, {}, {2: rs.KINDS[2]})
    for _ in range(2):
        grouped.put(one)
        assert one.t[2] == {"kind": (True, False, True), "f": "multi"}
        single.put(one)
        assert one.t[2] == {"kind": (True, 2, True), "f": "single"}


def test_qsa_packed_histogram_bound_and_bin_order():
    """The one-row hub adds 16-bit pairs before unpacking for the fabric."""
    from models.demos.blackhole.qwen38_flash_next.persistent import qcore

    cores = int(re.search(r"QH_CORES = (\d+);", (KERNELS / "qc_common.h").read_text()).group(1))
    per_core = 32 * qcore.MAX_ROWS
    assert cores * per_core < 1 << 16
    assert f"QH_CORES * {qcore.MAX_ROWS}u * 32u < 65536u" in (KERNELS / "qc_hub_dm.cpp").read_text()
    rng = np.random.default_rng(92)
    cases = [np.zeros((cores, 16), dtype=np.uint32)]
    for hot in range(16):
        counts = np.zeros_like(cases[0])
        counts[:, hot] = per_core
        cases.append(counts)
    cases.extend(rng.multinomial(per_core, np.full(16, 1 / 16), size=cores).astype(np.uint32) for _ in range(32))
    for counts in cases:
        packed = counts[:, ::2] | (counts[:, 1::2] << 16)
        sums = packed.sum(axis=0, dtype=np.uint32)
        bins = np.stack((sums & 0xffff, sums >> 16), axis=1).ravel()
        np.testing.assert_array_equal(bins, counts.sum(axis=0))
