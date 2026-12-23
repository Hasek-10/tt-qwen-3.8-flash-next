# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The one-row hub switches (--hub-tail-early, --hub-no-keep, --qsa-out-relay, --edge-stamps) and --time-phases, off the chips:
what each define changes in the two hub blocks and that a build without them keeps its code, the arguments of the fused
launch, the harness's loop over the layers timed alone, and the mock builds' table."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
BLOCKS, KERNELS = HERE / "b1/unified_kernels", HERE / "kernels"
ONE81 = ("PD_TAIL_EARLY", "PD_NO_KEEP", "PD_QSA_OUT_RELAY", "PD_EDGE_STAMPS", "PD_CHAIN_LOG")  # the last: wt/chain101's --chain-log
NS = types.SimpleNamespace


def gen_hubs():
    spec = importlib.util.spec_from_file_location("gen_hubs_one81", HERE / "b1/tools/gen_hubs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def preprocess(text: str, defined=()) -> str:
    """``text`` with the conditional groups on the one-row switches' defines evaluated; every other line as it is."""

    out, stack = [], []  # [ours, active]
    for line in text.split("\n"):
        s = line.strip()
        m = re.match(r"#\s*(ifdef|ifndef)\s+(\w+)", s)
        if m and m.group(2) in ONE81:
            stack.append([True, (m.group(2) in defined) == (m.group(1) == "ifdef")])
            continue
        if re.match(r"#\s*if", s):
            stack.append([False, True])
        elif s.startswith("#else") and stack[-1][0]:
            stack[-1][1] = not stack[-1][1]
            continue
        elif s.startswith("#endif") and stack.pop()[0]:
            continue
        if all(active for ours, active in stack if ours):
            out.append(line)
    assert not stack
    return "\n".join(out)


def code(text: str) -> list[str]:
    """The code lines, without comments, blank lines and indentation."""

    lines = (re.sub(r"\s*//.*", "", line).strip() for line in text.split("\n"))
    return [line for line in lines if line]


def folded(lines: list[str], value: int) -> list[str]:
    """PD_ATTN_IN_PLACE as the compiler folds it."""

    out = []
    for line in lines:
        if line.startswith("#define PD_ATTN_IN_PLACE"):
            assert line.endswith(str(value))
            continue
        if value == 0:
            line = line.replace("(CT::rows == 1 && !PD_ATTN_IN_PLACE)", "CT::rows == 1").replace("(CT::rows > 1 || PD_ATTN_IN_PLACE)", "CT::rows > 1")
        out.append(line)
    return out


def test_a_build_without_the_switches_keeps_its_code(tmp_path):
    """With none of the four defines, both hub blocks are the generator's output without the switches' steps: every build but
    the ones that ask for a switch compiles the code it compiled before."""

    g = gen_hubs()
    g._one81_route = g._one81_qsa = lambda body: body
    for name, make in (("route_hub.hpp", g.route_hub), ("qsa_hub.hpp", g.qsa_hub)):
        before = folded(code(preprocess(make(KERNELS))), 0)
        now = folded(code(preprocess((BLOCKS / name).read_text())), 0)
        assert now == before, name
        assert not any(d in line for line in now for d in ONE81) and not any("PD_ATTN_IN_PLACE" in line for line in now)


def brisc_step(text: str) -> list[str]:
    lines = code(text)
    return lines[lines.index("mark();"):]  # the step's first mark (its start) on


def test_tail_early_moves_the_tails_token_before_the_copies():
    text = (BLOCKS / "route_hub.hpp").read_text()
    off, on = brisc_step(preprocess(text)), brisc_step(preprocess(text, {"PD_TAIL_EARLY"}))
    written = "cb_wait_front(CB_XO, 4);"
    tail = "const uint32_t x12 = base + X[PAIRS + 2].off + (s & 1) * 4 * X12_STRIDE;"
    # without: the token is the tail's, after the residual's copies
    assert off[off.index(tail) + 1] == "token();" and off[off.index(written) + 2].startswith("{")
    # with: a step's token follows the packed residual at once, under the tail's own conditions; a lead step's stays in the tail
    at = on.index(written)
    assert on[at + 1 : at + 5] == ["mark();", "if (RH_ON(F_TAIL) && xs[5]) {", "token();", "}"]
    assert on[on.index(tail) + 1 : on.index(tail) + 4] == ["if (RH_ON(F_LEAD)) {", "token();", "}"]
    copies = [i for i, line in enumerate(on) if "base + XIN_OFF), 8192);" in line or "base + XOUT_OFF + keep * 8192), 8192);" in line]
    assert len(copies) == 2 and all(i > at + 3 for i in copies)
    assert len(on) == len(off) + 5 and on.count("token();") == off.count("token();") + 1
    # the compute side is the same: it waits for one token before the tail's read of the residual it packed itself
    compute = code(text)
    read = next(i for i, line in enumerate(compute) if line.startswith("gr_read(xo_base, base + GAMMA_OFF + 16384, base + X12_OFF + (2 + par)"))
    assert compute[read - 1] == "await();" and compute[read - 2] == "if (cur_tail) {"


def test_no_keep_drops_the_hosts_copies_alone():
    text = (BLOCKS / "route_hub.hpp").read_text()
    off, on = code(preprocess(text)), code(preprocess(text, {"PD_NO_KEEP"}))
    gone = [line for line in off if line not in on]
    assert len(off) - len(on) == 9  # the block: its braces, the slot, two copies, the ids' loop of three lines, the barrier
    assert any("XOUT_OFF + keep * 8192" in line for line in gone) and any("XMID_OFF" in line for line in gone) and any("KEPT_OFF + keep * 64" in line for line in gone)
    assert not any("KEPT_OFF + keep" in line or "XMID_OFF" in line for line in on)
    assert sum("self | static_cast<uint64_t>(base + XIN_OFF), 8192);" in line for line in on) == 1  # the next launch's residual stays


def test_qsa_out_relay_hands_the_row_over_and_writes_todays_tensor_after():
    qsa = (BLOCKS / "qsa_hub.hpp").read_text()
    off, on = code(preprocess(qsa)), code(preprocess(qsa, {"PD_QSA_OUT_RELAY"}))
    relay = "noc_async_write(get_read_ptr(O3_CB), get_noc_addr(CT::handoff_x, CT::handoff_y, base + PD_QSA_OUT_RELAY), 1280);"
    signal = "pd_blocks::Handoff::Signal<pd_blocks::Handoff::CTArgs<CT::handoff_sem>, true>{}({CT::handoff_x, CT::handoff_y});"
    tile = "noc_async_write(o3 + 64 * t, tile, 32);"
    assert relay not in off and off.index(tile) < off.index(signal)
    assert on.index(relay) < on.index(signal) < on.index(tile)
    assert on[on.index(relay) + 1 : on.index(relay) + 5] == ["noc_async_write_barrier();", "mark();", "stamp[24] = prefix;", "mc_go(scratch, go, 0);"]
    assert on[on.index(relay) - 1] == "cb_wait_front(O3_CB, 1);"
    # the same writes of today's tensor, the buffers popped once each after them
    for line in (tile, "noc_async_write(o3 + 64 * t + 32, tile + 512, 32);", "cb_pop_front(O3_CB, 1);", "cb_pop_front(O2_CB, 1);", signal, "mc_go(scratch, go, 0);"):
        assert on.count(line) == off.count(line), line
    assert on.index("cb_pop_front(O2_CB, 1);", on.index(relay)) > on.index(tile)
    # the route hub: an attention-output address of 1 reads no tensor and copies no second halves, at one row too
    route = (BLOCKS / "route_hub.hpp").read_text()
    lines = code(preprocess(route, {"PD_QSA_OUT_RELAY"}))
    assert "#define PD_ATTN_IN_PLACE 1" in lines and "#define PD_ATTN_IN_PLACE 0" in code(preprocess(route))
    assert "} else if ((CT::rows == 1 && !PD_ATTN_IN_PLACE) || args[xa + 1] > 1) {" in lines
    assert "if (!RH_ON(F_OUT) && !((CT::rows > 1 || PD_ATTN_IN_PLACE) && xs[1] == 1)) {" in lines


def test_the_packed_row_is_the_slab_the_route_hub_builds_from_todays_tensor():
    """The bytes: today the QSA hub writes its row's 64 bytes a tile t as 32 to the tile's first row at 0 and 32 at 512; the
    route hub reads those to ATTN + 64 t and to STAGE + 64 t and copies the second to ATTN + 64 t + 32.  So the slab is the
    row's 1,280 bytes in order, which --qsa-out-relay writes there in one piece."""

    row = bytes(range(256)) * 5
    tiles = {t: bytearray(1024) for t in range(20)}
    for t in range(20):  # qsa_hub.hpp: noc_async_write(o3 + 64 * t, tile, 32); noc_async_write(o3 + 64 * t + 32, tile + 512, 32)
        tiles[t][0:32] = row[64 * t : 64 * t + 32]
        tiles[t][512:544] = row[64 * t + 32 : 64 * t + 64]
    attn, stage = bytearray(1280), bytearray(1280)
    for t in range(20):  # route_hub.hpp: the reads, then half(STAGE + 64 t, ATTN + 64 t + 32)
        attn[64 * t : 64 * t + 32] = tiles[t][0:32]
        stage[64 * t : 64 * t + 32] = tiles[t][512:544]
    for t in range(20):
        attn[64 * t + 32 : 64 * t + 64] = stage[64 * t : 64 * t + 32]
    assert bytes(attn) == row
    route = (BLOCKS / "route_hub.hpp").read_text()
    for line in ("noc_async_read(attn_t.get_noc_addr(t, 0), base + ATTN_OFF + 64 * t, 32);", "noc_async_read(attn_t.get_noc_addr(t, 512), base + STAGE_OFF + 64 * t, 32);",
                 "half(base + STAGE_OFF + 64 * t, base + ATTN_OFF + 64 * t + 32);", "load_b(base + ATTN_OFF, 0);"):
        assert line in route, line


def test_attn_in_place_sets_the_steps_attention_address_alone():
    from models.demos.blackhole.qwen38_flash_next.persistent import attention_route

    def rank(n_rects):
        return NS(hub_rt=[1, 0, 0x5000, 0x6000, 1, 2, 0, 40, 40, 40, 40, 40, n_rects, *range(100, 100 + 6 * n_rects), 0x7000, 0x8000, 0, 0, 0, 0x9000])

    for n_rects in (1, 2):
        r = NS(ranks=[rank(n_rects), rank(n_rects)])
        before = [list(rk.hub_rt) for rk in r.ranks]
        attention_route.attn_in_place(r)
        for was, rk in zip(before, r.ranks):
            at = 13 + 6 * n_rects + 1
            assert was[at] == 0x8000 and rk.hub_rt[at] == 1 and rk.hub_rt[:at] == was[:at] and rk.hub_rt[at + 1:] == was[at + 1:]
        with pytest.raises(RuntimeError, match="not a tensor"):
            attention_route.attn_in_place(r)  # already in place


def test_hub_defines_are_the_switches_that_are_on():
    from models.demos.blackhole.qwen38_flash_next.persistent.serving import install

    assert install.hub_defines(install.Options(), 4096) == [] and install.hub_switches(install.Options()) == []
    assert install.hub_defines(install.PRESETS["best"], 4096) == []
    o = install.Options(hub_tail_early=True, hub_no_keep=True, qsa_out_relay=True, edge_stamps=True)
    assert install.hub_defines(o, 4096) == [("PD_TAIL_EARLY", "1"), ("PD_NO_KEEP", "1"), ("PD_QSA_OUT_RELAY", "4096"), ("PD_EDGE_STAMPS", "1")]
    assert {d for _, _, d in install.HUB_SWITCHES} | {"PD_CHAIN_LOG"} == set(ONE81)
    assert install.hub_switches(install.Options(qsa_out_relay=True)) == ["--qsa-out-relay"]
    for name, flag, _ in install.HUB_SWITCHES:
        assert flag == "--" + name.replace("_", "-")


def test_the_unions_hubs_take_the_extra_defines_and_the_streamers_do_not():
    source = (HERE / "b1/fused_ops/layer_route/op.py").read_text()
    assert "h.defines = [*h.defines, *self.relay, *self.hub_extra]" in source
    assert "self.q.config, [*self.q.defines, *self.relay, *self.hub_extra, *self.qsa_defines])" in source
    assert "stream_config, [*self.relay, *self.qsa_defines])" in source and source.count("hub_extra") == 3


def model_of(kinds):
    from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNLayerType as T

    return NS(layers=[NS(layer_type=T.QSA if k == "q" else T.GDN) for k in kinds])


def test_time_phases_picks_and_refusals():
    pytest.importorskip("ttnn")
    from models.demos.blackhole.qwen38_flash_next.persistent import full
    from models.demos.blackhole.qwen38_flash_next.persistent import timeline as tl

    parse = lambda *more: full.parser().parse_args(["--path", "hybrid", "--out", "x", *more])
    model = model_of("gggq" * 3)
    assert full.phase_layers(parse(), model) == {}
    assert full.phase_layers(parse("--time-phases", "auto"), model) == {4: tl.KINDS[0], 6: tl.KINDS[1], 7: tl.KINDS[2]}
    assert full.phase_layers(parse("--time-phases", "7,5"), model) == {7: tl.KINDS[2], 5: tl.KINDS[0]}
    assert not parse().edge_stamps and parse().time_phases == ""
    for argv in (["--path", "hybrid", "--out", "x", "--time-phases", "auto"], ["--path", "today", "--out", "x", "--time", "5", "--time-phases", "auto"]):
        with pytest.raises(SystemExit, match="--time-phases"):
            full.main(argv)


def test_layers_alone_times_each_layer_once_and_prints_the_phase_tables(monkeypatch):
    pytest.importorskip("ttnn")
    from models.demos.blackhole.qwen38_flash_next.persistent import full
    from models.demos.blackhole.qwen38_flash_next.persistent import timeline as tl

    calls, installed, said = [], [], []

    def traced_layer(mesh, h, model, state, index, x, n, one, extra_keep=(), token=0):
        calls.append((index, x, n, token, sorted(extra_keep)))
        return {"layer": index, "type": "kind", "us_per_launch": [100.0 + index, 101.0 + index, 300.0]}

    monkeypatch.setattr(full, "traced_layer", traced_layer)
    monkeypatch.setattr(full, "hub_line", lambda one, r: "; hub chip 0")
    monkeypatch.setattr(tl, "collect", lambda one, step, layer, kind, us, edge=False: {"kind": kind, "layer": layer, "us": us, "edge": edge})
    monkeypatch.setattr(tl, "table", lambda rec: f"TABLE {rec['layer']} {rec['us']} {rec['edge']}")
    step, gdn = NS(out=object()), NS(pairing=True)
    built = NS(one=NS(install=lambda layer, index: installed.append(index)), step=step, gdn_route=gdn)
    a = full.parser().parse_args(["--path", "hybrid", "--out", "x", "--time", "5", "--time-layers", "4,2", "--time-phases", "auto", "--edge-stamps"])
    out = full.layers_alone("mesh", "h", model_of("gggq" * 3), NS(position=52), built, a, 7, lambda index: f"x{index}", said.append)
    assert [c[0] for c in calls] == installed == [4, 2, 6, 7] and gdn.pairing is False
    assert all(c[1:] == (f"x{c[0]}", 200, 7, [id(step.out)]) for c in calls)
    assert [r["layer"] for r in out] == [4, 2, 6, 7] and ["timeline" in r for r in out] == [True, False, True, True]
    assert all(r["timeline"]["edge"] is True for r in out if "timeline" in r)
    assert said == ["== hybrid: layer 4 (kind) alone: 105.0 us a launch at position 52; hub chip 0", "TABLE 4 105.0 True",
                    "== hybrid: layer 2 (kind) alone: 103.0 us a launch at position 52; hub chip 0",
                    "== hybrid: layer 6 (kind) alone: 107.0 us a launch at position 52; hub chip 0", "TABLE 6 107.0 True",
                    "== hybrid: layer 7 (kind) alone: 108.0 us a launch at position 52; hub chip 0", "TABLE 7 108.0 True"]
    # --time-layers alone: no table, and today's path (no launches) still times its layers
    said.clear()
    a = full.parser().parse_args(["--path", "today", "--out", "x", "--time", "5", "--time-layers", "6"])
    out = full.layers_alone("mesh", "h", model_of("gggq" * 3), NS(position=52), NS(one=None, step=None, gdn_route=None), a, 7, lambda index: "x", said.append)
    assert len(said) == 1 and "timeline" not in out[0] and calls[-1] == (6, "x", 200, 7, [])
    a = full.parser().parse_args(["--path", "today", "--out", "x", "--time", "5", "--time-phases", "auto"])
    with pytest.raises(SystemExit, match="--path hybrid"):
        full.layers_alone("mesh", "h", model_of("gggq" * 3), NS(position=52), NS(one=None, step=None, gdn_route=None), a, 7, lambda index: "x", said.append)


def test_a_variant_session_takes_time_phases_from_its_base():
    pytest.importorskip("ttnn")
    from models.demos.blackhole.qwen38_flash_next.persistent import full, variants
    from models.demos.blackhole.qwen38_flash_next.persistent.serving import install
    import dataclasses

    fields = {f.name for f in dataclasses.fields(install.Options)}
    base_argv = ["--path", "hybrid", "--out", "x", "--time", "120", "--time-phases", "auto"]
    base = full.parser().parse_args(base_argv)
    same = variants.parse_variant(full.parser(), base_argv, ["--hub-tail-early", "--qsa-out-relay", "--hub-no-keep", "--edge-stamps"])
    assert variants.new_process_reasons(base, same, fields) == [] and same.time_phases == "auto"
    other = variants.parse_variant(full.parser(), base_argv, ["--time-phases", "4"])
    assert variants.new_process_reasons(base, other, fields) == ["--time-phases ('auto' -> '4')"]
    assert "full.layers_alone(" in (HERE / "variants.py").read_text()


def test_the_mock_builds_of_the_hubs_fit_and_are_these_sources():
    """b1/probes/one_row_hubs.py's table (one_row_hubs.json, built on the mock): for the blocks as they stand, the three speed
    switches together and all four make the route hub, the program's largest core, no larger than the build that runs today, and
    every build leaves the ring's other parts more than 4 KB."""

    table = json.loads((HERE / "b1/probes/one_row_hubs.json").read_text())
    md5 = lambda name: hashlib.md5((BLOCKS / name).read_bytes()).hexdigest()
    assert table["sources"] == {name: md5(name) for name in ("route_hub.hpp", "qsa_hub.hpp")}, "the hub blocks changed: run b1/probes/one_row_hubs.py again"
    builds = table["builds"]
    assert list(builds)[:7] == ["BASE", "hub_tail_early", "hub_no_keep", "qsa_out_relay", "edge_stamps", "the three speed switches", "all four"]
    base = builds["BASE"]["route hub"]["code"]
    for name, rec in builds.items():
        for hub in ("route hub", "QSA hub"):
            assert len(rec[hub]["riscs"]) == 5 and rec[hub]["code"] == sum((n + 15) // 16 * 16 for n in rec[hub]["riscs"].values())
        assert rec["QSA hub"]["code"] < rec["route hub"]["code"] <= table["ring_bytes"] - 4096, name
    assert builds["the three speed switches"]["route hub"]["code"] <= base and builds["all four"]["route hub"]["code"] <= base
    assert builds["hub_no_keep"]["route hub"]["code"] < base
    assert builds["hub_tail_early"]["route hub"]["code"] - base <= 256 and builds["qsa_out_relay"]["route hub"]["code"] - base <= 64
