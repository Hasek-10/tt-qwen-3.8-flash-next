# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""--chain-log (PD_CHAIN_LOG, chain_log.py) off the chips: the kernel's block compiled for the host and run over made-up launches,
the host's arithmetic on its words, the option's wiring, and the mock builds' sizes."""

from __future__ import annotations

import importlib.util
import json
import random
import re
import shutil
import subprocess
import types
from pathlib import Path

import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import chain_log as chain

HERE = Path(__file__).resolve().parent
ROUTE_HUB = HERE / "b1/unified_kernels/route_hub.hpp"
NS = types.SimpleNamespace
WRAP = 1 << 32
F_OUT, F_LEAD = 1, 64
MHZ = 1350.0


def gen_hubs():
    spec = importlib.util.spec_from_file_location("gen_hubs_chain101", HERE / "b1/tools/gen_hubs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def kernel_block() -> list[str]:
    """The exit block of PD_CHAIN_LOG in route_hub.hpp: from its opening brace to its closing one."""

    lines = ROUTE_HUB.read_text().split("\n")
    at = next(i for i, line in enumerate(lines) if "reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + PD_CHAIN_LOG);" in line) - 1
    pad = lines[at][: len(lines[at]) - len(lines[at].lstrip())]
    assert lines[at].strip() == "{" and lines[at - 1] == "#if defined(COMPILE_FOR_BRISC)" and lines[at - 2] == "#ifdef PD_CHAIN_LOG"
    end = next(i for i in range(at + 1, len(lines)) if lines[i] == pad + "}")
    assert lines[end + 1 : end + 3] == ["#endif", "#endif"]
    return lines[at : end + 1]


def launch(words: list[int], t_in: int, t_out: int, flags: int) -> None:
    """The block in Python (``test_the_kernels_block_is_this_model`` holds it to the kernel's text, compiled)."""

    out = (t_out | 1) % WRAP
    inside, before, per, pos = (out - t_in) % WRAP, words[6], words[10], words[11]
    own = pos < per and pos < 56
    if before:
        gap = (t_in - before) % WRAP
        words[2] = (words[2] + gap) % WRAP
        if gap > words[3]:
            words[3], words[9] = gap, words[0]
        if own:
            words[16 + pos] = (words[16 + pos] + gap) % WRAP
    words[0] += 1
    words[1] = (words[1] + inside) % WRAP
    if flags & F_OUT:
        words[4], words[7] = (words[4] + inside) % WRAP, words[7] + 1
    elif not flags & F_LEAD:
        words[5], words[8] = (words[5] + inside) % WRAP, words[8] + 1
    if own:
        words[72 + pos] = (words[72 + pos] + inside) % WRAP
    words[11] = pos + 1 if pos + 1 < per else 0
    words[6] = out


def test_the_words_are_the_generators_and_the_hosts():
    g = gen_hubs()
    w = g.CHAIN_WORDS
    assert (w["launches"], w["inside"], w["gaps"], w["largest gap"], w["GDN inside"], w["QSA inside"], w["previous exit"], w["GDN launches"], w["QSA launches"],
            w["launch of the largest gap"], w["launches a step"], w["position in the step"]) == (
        chain.W_LAUNCHES, chain.W_INSIDE, chain.W_GAPS, chain.W_LARGEST, chain.W_GDN, chain.W_QSA, chain.W_EXIT, chain.W_GDN_N, chain.W_QSA_N, chain.W_LARGEST_AT,
        chain.W_PER, chain.W_POS)
    assert (w["gap by position"], w["inside by position"], g.CHAIN_POSITIONS) == (chain.W_GAP_AT, chain.W_INSIDE_AT, chain.POSITIONS)
    assert chain.W_GAP_AT + chain.POSITIONS == chain.W_INSIDE_AT and chain.W_INSIDE_AT + chain.POSITIONS == chain.WORDS
    # every word the block touches is inside the area, and it writes through its own pointer alone
    block = "\n".join(kernel_block())
    indices = {int(m) for m in re.findall(r"chain\[(\d+)", block)}
    assert indices == {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 72}
    assert "pd_store" not in block and "noc_" not in block and block.count("pd_clock()") == 1


def test_the_area_is_the_stamp_areas_last_four_steps_and_no_reader_takes_it():
    pytest.importorskip("ttnn")
    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent import timeline as tl

    stamps = osh.HUB["STAMP_OFF"]
    after = min(v for v in osh.HUB.values() if v > stamps)
    assert chain.area() == stamps + 128 * (fl.MAX_STEPS - 4) and chain.area() + 4 * chain.WORDS == after == stamps + 128 * fl.MAX_STEPS
    # the readers of a launch's stamps (hub_line, timeline.py, hub_view) read step 0's 32 words; a launch of the one program has
    # one step, and the fine stamps and P_1's restore stamps (other builds') start after a launch's last step
    assert 4 * tl.ROUTE_WORDS == 4 * fl.STAMP_WORDS == 128 and chain.area() - stamps >= 128 * 200
    text = ROUTE_HUB.read_text()
    assert text.count("#ifdef PD_CHAIN_LOG") == 2 and text.count("PD_CHAIN_LOG);") == 1
    # the host writes the hub's L1 in two places, at install (oneshot.py), and chain.zero
    source = (HERE / "oneshot.py").read_text()
    assert re.findall(r"self\.poke\(d, HUB\[\"(\w+)\"\]", source) == ["ONES_OFF", "MASK_OFF"]
    assert not [p.name for p in HERE.glob("*.py") if p.name not in ("chain_log.py", "oneshot.py", "test_chain101.py") and re.search(r"\bone\.poke\(|\.one\.poke\(", p.read_text())]


def test_the_kernels_block_is_this_model(tmp_path):
    """The block of route_hub.hpp, compiled for the host as it stands, against ``launch`` on random launches whose clock wraps."""

    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("no host g++")
    block = "\n".join(kernel_block())
    source = f"""
#include <cstdint>
#include <cstdio>
#define tt_l1_ptr
#define PD_CHAIN_LOG 0
#define RH_ON(f) ((flags & (f)) != 0)
constexpr uint32_t F_OUT = {F_OUT}, F_LEAD = {F_LEAD};
static uint32_t words[{chain.WORDS}];
static uint32_t now;
static uint64_t pd_clock() {{ return 0x700000000ull | now; }}
int main() {{
    const uintptr_t base = reinterpret_cast<uintptr_t>(words);
    unsigned per, t_in, t_out, flags;
    if (scanf("%u", &per) != 1) return 1;
    words[10] = per;
    while (scanf("%u %u %u", &t_in, &t_out, &flags) == 3) {{
        const uint32_t pd_chain_in = t_in;
        now = t_out;
{block}
    }}
    for (unsigned k = 0; k < {chain.WORDS}; ++k) printf("%u\\n", words[k]);
    return 0;
}}
"""
    (tmp_path / "block.cpp").write_text(source)
    subprocess.run([gxx, "-std=c++17", "-O1", "-Wall", "-Werror", "-o", str(tmp_path / "block"), str(tmp_path / "block.cpp")], check=True, capture_output=True, text=True)
    rng = random.Random(101)
    for per in (0, 5, 50, 56, 57):
        t, lines, words = WRAP - 3_000_000, [str(per)], [0] * chain.WORDS
        words[10] = per
        for k in range(3 * max(per, 7) + 2):
            t_in = (t + rng.randrange(20_000, 900_000)) % WRAP
            t = (t_in + rng.randrange(100_000, 200_000)) % WRAP
            flags = rng.choice([F_OUT | 2 | 8 | 16, 2 | 8, F_LEAD | 2, F_OUT | 4])
            lines.append(f"{t_in} {t} {flags}")
            launch(words, t_in, t, flags)
        run = subprocess.run([str(tmp_path / "block")], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True)
        assert [int(v) for v in run.stdout.split()] == words, per
        assert words[0] == len(lines) - 1 and words[1] > 0 and words[2] > 0


class Hubs:
    """Four chips' route hub words and a step's launches as the kernel logs them: (us inside, flags, us of gap before)."""

    def __init__(self, step, skew=(0.0, 0.3, -0.2, 0.1), between=40.0, start=WRAP - 2_000_000, logging=True):
        self.geo = NS(device_ids=[0, 1, 2, 3], ctrl_noc=(1, 2))
        self.step, self.skew, self.between, self.logging = step, skew, between, logging
        self.words = [[7] * chain.WORDS for _ in self.geo.device_ids]  # not zero: zero() must clear them
        self.t = [float(start)] * 4
        self.pokes, self.replays = [], []

    def poke(self, dev, off, data: bytes):
        assert off == chain.area() and len(data) == 4 * chain.WORDS
        self.words[dev] = [int.from_bytes(data[4 * k : 4 * k + 4], "little") for k in range(chain.WORDS)]
        self.pokes.append((dev, self.words[dev][chain.W_PER]))

    def peek(self, dev, off, n, dtype):
        import numpy as np

        assert off == chain.area() and n == 4 * chain.WORDS and dtype is np.uint32
        return np.array(self.words[dev], dtype=np.uint32)

    def replay(self, k: int) -> float:
        self.replays.append(k)
        for _ in range(k):
            for p, (inside, flags, gap) in enumerate(self.step):
                for c in range(4):
                    t_in = self.t[c] + round(((self.between if p == 0 else gap) + self.skew[c]) * MHZ)
                    self.t[c] = t_in + round(inside * MHZ)
                    if self.logging:
                        launch(self.words[c], int(t_in) % WRAP, int(self.t[c]) % WRAP, flags)
        return k * (sum(i for i, _, _ in self.step) + sum(g for _, _, g in self.step[1:]) + self.between)


GDN, QSA, LEAD = F_OUT | 2 | 8 | 16, 2 | 8, F_LEAD | 2
STEP = [(30.0, LEAD, 0.0), (100.0, GDN, 210.0), (101.0, GDN, 6.0), (99.0, GDN, 6.5), (123.0, QSA, 7.0), (28.0, LEAD, 5.0), (100.5, GDN, 6.0), (122.0, QSA, 380.0)]


def test_measure_counts_a_step_then_adds_up_n_replays():
    pytest.importorskip("ttnn")
    hubs = Hubs(STEP)
    rec = chain.measure(hubs, hubs.replay, 20, mhz_of=lambda d: MHZ)
    assert hubs.replays == [1, 20] and hubs.pokes == [(d, 0) for d in range(4)] + [(d, 8) for d in range(4)]
    assert (rec["replays"], rec["launches_a_step"], rec["by_position"]) == (20, 8, True)
    inside, gaps = sum(i for i, _, _ in STEP), sum(g for _, _, g in STEP[1:]) + 40.0
    assert rec["us_per_step"] == pytest.approx(inside + gaps)
    for c, s in enumerate(chain.summary(rec)):
        skew = hubs.skew[c]
        assert s["launches_a_step"] == 8 and s["inside_us"] == pytest.approx(inside, abs=0.01)
        assert s["gaps_us"] == pytest.approx(gaps + 8 * skew, abs=0.02) and s["sum_us"] == pytest.approx(rec["us_per_step"] + 8 * skew, abs=0.03)
        assert s["largest_gap_us"] == pytest.approx(380.0 + skew, abs=0.01) and s["largest_gap_before"] == 7
        assert s["gdn"] == pytest.approx({"launches": 4, "us": 400.5, "us_each": 100.125}, abs=0.01)
        assert s["qsa"] == pytest.approx({"launches": 2, "us": 245.0, "us_each": 122.5}, abs=0.01)
        assert s["lead"] == pytest.approx({"launches": 2, "us": 58.0, "us_each": 29.0}, abs=0.01)
        assert [p["inside_us"] for p in s["positions"]] == pytest.approx([i for i, _, _ in STEP], abs=0.01)
        assert [p["gap_us"] for p in s["positions"]] == pytest.approx([40.0 + skew] + [g + skew for _, _, g in STEP[1:]], abs=0.01)
    text = chain.lines(rec)
    assert text[0].startswith("== chain: 20 replays of the traced step, 1364.0 us a step by the host; 8 route hub launches a step")
    assert text[1].startswith("   chain chip 0: 8.00 launches a step; inside 703.5 us; gaps 660.5 us; inside + gaps 1364.0 us (host 1364.0, +0.0); largest gap 380.0 us "
                              "before position 7; GDN 4 launches 400.5 us (100.1 each); QSA 2 launches 245.0 us (122.5 each); lead 2 launches 58.0 us (29.0 each)")
    assert text[5].startswith("   chain chip 0: the largest gaps by position (us): before 7: 380.0, before 1: 210.0, before 0: 40.0")
    table = [line for line in text if line.startswith("   chain | ")]
    assert len(table) == 1 + 8 and table[8].split()[2:] == ["7", "380.0", "380.3", "379.8", "380.1", "122.0", "122.0", "122.0", "122.0"]
    assert all(line.startswith(("== chain", "   chain")) for line in text)


def test_measure_refuses_what_it_cannot_add_up():
    pytest.importorskip("ttnn")
    hubs = Hubs(STEP, logging=False)  # a build without PD_CHAIN_LOG: the words stay as the host zeroed them
    with pytest.raises(RuntimeError, match="not PD_CHAIN_LOG"):
        chain.measure(hubs, hubs.replay, 20, mhz_of=lambda d: MHZ)
    for n in (0, 1, chain.MAX_REPLAYS + 1):
        with pytest.raises(SystemExit, match="replays"):
            chain.measure(Hubs(STEP), None, n, mhz_of=lambda d: MHZ)
    # the sums' room: 400 replays of a 7 ms step at the fastest clock seen (1,350 MHz) are under 32 bits
    assert chain.MAX_REPLAYS * 7000 * 1350 < WRAP
    # a step of more launches than have a word: the totals alone
    long = [(10.0, GDN, 5.0)] * 60
    hubs = Hubs(long)
    rec = chain.measure(hubs, hubs.replay, 3, mhz_of=lambda d: MHZ)
    assert rec["by_position"] is False and hubs.pokes[4:] == [(d, 0) for d in range(4)]
    s = chain.summary(rec)[0]
    assert s["positions"] is None and s["inside_us"] == pytest.approx(600.0, abs=0.1) and s["launches_a_step"] == 60  # an exit is made odd: a tick a launch at most
    assert any("no words by position" in line for line in chain.lines(rec))


def test_the_option_adds_its_define_and_needs_the_one_program():
    pytest.importorskip("ttnn")
    from models.demos.blackhole.qwen38_flash_next.persistent import full
    from models.demos.blackhole.qwen38_flash_next.persistent.serving import install

    assert install.Options().chain_log == 0 and install.PRESETS["best"].chain_log == 0
    assert install.hub_defines(install.Options(), 4096, 999) == [] and install.hub_switches(install.Options()) == []
    o = install.Options(hub_tail_early=True, qsa_out_relay=True, chain_log=100)
    assert install.hub_defines(o, 4096, chain.area()) == [("PD_TAIL_EARLY", "1"), ("PD_QSA_OUT_RELAY", "4096"), ("PD_CHAIN_LOG", str(chain.area()))]
    assert install.hub_switches(o) == ["--hub-tail-early", "--qsa-out-relay", "--chain-log"]
    parse = lambda *more: full.parser().parse_args(["--path", "hybrid", "--out", "x", *more])
    assert parse().chain_log == 0 and parse("--chain-log", "100").chain_log == 100
    assert install.Options.from_args(parse("--chain-log", "100")).chain_log == 100
    for argv in (["--path", "hybrid", "--out", "x", "--chain-log", "100"], ["--path", "today", "--out", "x", "--time", "5", "--chain-log", "100"],
                 ["--path", "hybrid", "--out", "x", "--time", "5", "--chain-log", "1"], ["--path", "hybrid", "--out", "x", "--time", "5", "--chain-log", "401"]):
        with pytest.raises(SystemExit, match="--chain-log"):
            full.main(argv)


def test_the_harness_hands_traced_step_the_log(monkeypatch):
    pytest.importorskip("ttnn")
    from models.demos.blackhole.qwen38_flash_next.persistent import full

    parse = lambda *more: full.parser().parse_args(["--path", "hybrid", "--out", "x", "--time", "5", *more])
    assert full.chain_log(parse(), NS(one=None), {}, None) == {}
    with pytest.raises(SystemExit, match="--one-program"):
        full.chain_log(parse("--chain-log", "50"), NS(one=None), {}, None)
    seen, said, rec = [], [], {}
    monkeypatch.setattr(chain, "measure", lambda one, replay, n: seen.append((one, replay, n)) or {"n": n})
    monkeypatch.setattr(chain, "lines", lambda record: [f"line {record['n']}", "more"])
    kw = full.chain_log(parse("--chain-log", "50"), NS(one="the one"), rec, said.append)
    assert list(kw) == ["with_trace"]
    kw["with_trace"]("replay")
    assert seen == [("the one", "replay", 50)] and rec == {"chain": {"n": 50}} and said == ["line 50", "more"]
    # the log's own refusal is a line and a record, not an exception inside the capture (which exits 3, a hang's code)
    def refuse(one, replay, n):
        raise RuntimeError("the route hubs counted [0, 0, 0, 0] launches")

    monkeypatch.setattr(chain, "measure", refuse)
    said.clear()
    kw["with_trace"]("replay")
    assert rec == {"chain": {"error": "the route hubs counted [0, 0, 0, 0] launches"}} and said == ["== chain: not measured: the route hubs counted [0, 0, 0, 0] launches"]
    # traced_step calls it with the trace still captured, and both harness paths and the variant session pass it
    source = (HERE / "full.py").read_text()
    assert source.count("**chain_log(a, built, rec, ") == 2  # no keyword without the option: the step is called as before
    assert 'full.chain_log(args, built, chain_rec, ' in (HERE / "variants.py").read_text()


def test_a_variant_may_turn_the_log_on():
    pytest.importorskip("ttnn")
    import dataclasses

    from models.demos.blackhole.qwen38_flash_next.persistent import full, variants
    from models.demos.blackhole.qwen38_flash_next.persistent.serving import install

    fields = {f.name for f in dataclasses.fields(install.Options)}
    base_argv = ["--path", "hybrid", "--out", "x", "--time", "120"]
    base = full.parser().parse_args(base_argv)
    v = variants.parse_variant(full.parser(), base_argv, ["--hub-tail-early", "--qsa-out-relay", "--chain-log", "100"])
    assert v.chain_log == 100 and variants.new_process_reasons(base, v, fields) == []


def test_the_mock_builds_with_the_log_fit_and_change_the_route_hubs_brisc_alone():
    table = json.loads((HERE / "b1/probes/one_row_hubs.json").read_text())
    builds, ring = table["builds"], table["ring_bytes"]
    assert ring == 70656 and list(builds)[-7:] == ["accepted", "early_gu", "pack_tail", "pack_gdn", "local_list", "chain_log", "accepted with chain_log"]
    for without, with_log in (("BASE", "chain_log"), ("accepted", "accepted with chain_log")):
        a, b = builds[without], builds[with_log]
        assert a["QSA hub"] == b["QSA hub"]  # the QSA hub takes the define and reads it nowhere
        differs = {risc for risc in a["route hub"]["md5"] if a["route hub"]["md5"][risc] != b["route hub"]["md5"][risc]}
        assert differs == {"brisc"}
        assert 0 < b["route hub"]["code"] - a["route hub"]["code"] <= 512
        assert b["route hub"]["code"] <= ring - 4096
    assert builds["accepted with chain_log"]["route hub"]["code"] < builds["BASE"]["route hub"]["code"]


class Step:
    """A model and the ttnn calls ``full.traced_step`` makes, with four route hubs that log the trace's launches (``Hubs``)."""

    def __init__(self, monkeypatch, hubs):
        from models.demos.blackhole.qwen38_flash_next.persistent import full

        self.hubs, self.calls, self.exits = hubs, [], []
        self.geo, self.poke, self.peek = hubs.geo, hubs.poke, hubs.peek  # the OneShot of the build
        for name in ("synchronize_device", "begin_trace_capture", "end_trace_capture", "release_trace"):
            monkeypatch.setattr(full.ttnn, name, lambda *a, _name=name, **k: self.calls.append(_name) or "trace")
        monkeypatch.setattr(full.ttnn, "execute_trace", lambda mesh, trace, cq_id, blocking: self.calls.append("execute") or hubs.replay(1))
        monkeypatch.setattr(full.ttnn, "get_device_tensors", lambda t: [t])
        monkeypatch.setattr(full.ttnn, "to_torch", lambda t: __import__("torch").tensor([0.0, 2.0, 1.0]))
        monkeypatch.setattr(full.os, "_exit", lambda code: self.exits.append(code) or (_ for _ in ()).throw(AssertionError(f"exit {code}")))

        class State:  # not callable, as the model's state is not
            pass

        self.model = NS(prepare_decode_inputs=lambda token, state: NS(input_token_id=token), snapshot_state=lambda state: "snapshot",
                        forward_decode=lambda token, state, **kw: NS(state=State(), logits="logits", release_tensors=lambda: None),
                        restore_state=lambda after, snapshot: State(), model_io=NS(lm_head=NS(gather_full_logits=lambda logits: logits)))


def test_the_real_traced_step_runs_the_log_before_it_releases_the_trace(monkeypatch):
    """full.traced_step itself, on a model and ttnn calls made up here, with --chain-log's keywords as the harness passes them:
    the timed batches, the log's 1 + N replays on the trace still captured, the release, and the record."""

    pytest.importorskip("ttnn")
    from models.demos.blackhole.qwen38_flash_next.persistent import full

    step = Step(monkeypatch, Hubs(STEP))
    monkeypatch.setattr(chain, "measure", lambda one, replay, n, _real=chain.measure: _real(one, replay, n, mhz_of=lambda d: MHZ))
    a = full.parser().parse_args(["--path", "hybrid", "--out", "x", "--time", "5", "--chain-log", "20"])
    rec, said = {}, []
    runs, state, untraced, first = full.traced_step("mesh", step.model, "state", 11, 5, 3, **full.chain_log(a, NS(one=step), rec, said.append))
    assert len(runs) == 3 and step.exits == [] and untraced.tolist() == first.tolist() == [0.0, 2.0, 1.0]
    assert step.calls.count("execute") == 1 + 3 * 5 + 1 + 20 and step.calls[-1] == "release_trace" and step.calls.count("release_trace") == 1
    assert rec["chain"]["replays"] == 20 and rec["chain"]["launches_a_step"] == 8 and len(rec["chain"]["chips"]) == 4
    assert said[0].startswith("== chain: 20 replays of the traced step") and said[1].startswith("   chain chip 0: 8.00 launches a step; inside 703.5 us")
    # without the option: the call the harness made before, and no replay after the batches
    step = Step(monkeypatch, Hubs(STEP))
    b = full.parser().parse_args(["--path", "hybrid", "--out", "x", "--time", "5"])
    full.traced_step("mesh", step.model, "state", 11, 5, 3, **full.chain_log(b, NS(one=step), {}, said.append))
    assert step.calls.count("execute") == 1 + 3 * 5 and step.exits == []


def test_an_exception_in_the_log_is_the_variants_failure_and_not_a_hangs_exit(monkeypatch):
    """A Python exception in --chain-log's step is raised after the trace is released: no exit 3 (a hang's code, on which the
    runners reset the board); a variant session records the variant as failed (exit 4) and goes on."""

    pytest.importorskip("ttnn")
    from models.demos.blackhole.qwen38_flash_next.persistent import full, variants

    step = Step(monkeypatch, Hubs(STEP))

    def broken(replay):
        replay(2)
        raise TypeError("'State' object is not callable")

    with pytest.raises(TypeError, match="not callable"):
        full.traced_step("mesh", step.model, "state", 11, 5, 3, with_trace=broken)
    assert step.exits == [] and step.calls[-1] == "release_trace"
    # a failure of the capture itself is still exit 3
    step = Step(monkeypatch, Hubs(STEP))
    monkeypatch.setattr(full.ttnn, "end_trace_capture", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("capture")))
    with pytest.raises(AssertionError, match="exit 3"):
        full.traced_step("mesh", step.model, "state", 11, 5, 3)
    assert step.exits == [3]
    # the session's code for a variant whose run raised
    assert variants.exit_code([{"name": "chain", "status": "failed", "why": "TypeError"}]) == 4
    source = (HERE / "variants.py").read_text()
    assert "except Exception as error:  # noqa: BLE001 - a variant's failure is its result" in source
