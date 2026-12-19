"""Stage 3's off-chip pieces (lane 4): the hub blocks' generator, the hub ops' argument conversion, the id registry and its lints,
the layer table, the cross-layer weight plan.  No device: run under bin/offchip (ttnn is imported, never opened)."""

from __future__ import annotations

import importlib.util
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
