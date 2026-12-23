# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``full.py --chain-log N``: a real traced step split into the time inside its layer_route launches and the gaps between them.

A layer timed alone (``--time-layers``, ``timeline.py``) says what one launch costs when it is launched back to back with
itself.  Inside a step the launches follow one another, and between some of them other programs run (the PLE, the final
mixer, the LM head).  With ``--chain-log`` the route hub is built with PD_CHAIN_LOG (b1/tools/gen_hubs.py ``_chain``): its
BRISC, which every launch of the one program runs on every chip, adds up in 128 words of its own L1

    word 0        the launches since the host zeroed the words
    word 1        the sum of (the kernel's exit - its entry), clock ticks
    word 2        the sum of (this entry - the launch before's exit)
    word 3, 9     the largest such gap, and the launch (word 0's count) it came before
    word 4, 7     the GDN launches' part of word 1, and their count
    word 5, 8     the QSA launches' part, and their count (a lead launch is in neither)
    word 6        the last exit (0: no launch yet)
    word 10, 11   the launches of a step (the host writes it), and this launch's position in its step
    word 16 + p   the sum of the gaps before position p (p < 56)
    word 72 + p   the sum of the residencies at position p

The words are the stamp words of steps 252 to 255 of the hub's stamp area (``layer.HUB["STAMP_OFF"]``, 32 words a step of a
launch): a launch of the one program has one step, its stamps are words 0 to 31, and ``hub_line`` and ``timeline.py`` read
those alone.  Nothing zeroes them between launches: the kernel writes a launch's own steps' words, and the host writes the
hub's ones and mask at install and nothing after.

``measure`` zeroes the words on every chip, replays the traced step once to count its launches, zeroes them again with that
count in word 10, replays the step N times back to back and reads them.  "Inside" is the route hub BRISC's residency: from
its first instruction (before its fabric connection opens) to the end of its last barrier.  A "gap" is everything from there
to the hub's next entry: the dispatch of the next launch, and whatever programs run between the two.  The gap before
position 0 is the one between two steps of the replay: the end of one step (after its last layer) and the start of the next
(before its first).  The N replays have N L - 1 gaps; the one not counted is taken as the mean of position 0's.

A sum is 32 bits of clock ticks: N is at most ``MAX_REPLAYS`` (about 8.1 million ticks a 6 ms step).
"""

from __future__ import annotations

WORDS = 128
W_LAUNCHES, W_INSIDE, W_GAPS, W_LARGEST, W_GDN, W_QSA, W_EXIT, W_GDN_N, W_QSA_N, W_LARGEST_AT, W_PER, W_POS = range(12)
W_GAP_AT, W_INSIDE_AT, POSITIONS = 16, 72, 56
MAX_REPLAYS = 400
FLAG = "--chain-log"


def area() -> int:
    """The log's words from the hubs' base: the last four steps' stamp words (PD_CHAIN_LOG's value)."""

    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    assert 4 * WORDS == 4 * 128 and fl.STAMP_WORDS == 32
    return int(osh.HUB["STAMP_OFF"] + 4 * fl.STAMP_WORDS * (fl.MAX_STEPS - WORDS // fl.STAMP_WORDS))


def zero(one, per: int = 0) -> None:
    """Zero the words on every chip's route hub; ``per``: the launches of a step (word 10), 0 for no words by position."""

    import numpy as np

    words = np.zeros(WORDS, dtype=np.uint32)
    words[W_PER] = per
    for d in one.geo.device_ids:
        one.poke(d, area(), words.tobytes())


def read(one) -> list[list[int]]:
    import numpy as np

    return [[int(v) for v in one.peek(d, area(), 4 * WORDS, np.uint32)] for d in one.geo.device_ids]


def measure(one, replay, n: int, mhz_of=None) -> dict:
    """``replay(k)``: the traced step k times back to back, the device synchronised before and after -> the microseconds it
    took.  -> the record (``summary`` and ``lines`` read it).  ``mhz_of(device)``: the chip's clock (the device's by default)."""

    if not 2 <= n <= MAX_REPLAYS:
        raise SystemExit(f"{FLAG} {n}: 2 to {MAX_REPLAYS} replays (a sum is 32 bits of clock ticks)")
    if mhz_of is None:
        from models.demos.blackhole.qwen38_flash_next.persistent import bench

        mhz_of = lambda d: float(bench.wall_clock_mhz(d, *one.geo.ctrl_noc))
    zero(one)
    replay(1)
    counts = [w[W_LAUNCHES] for w in read(one)]
    if min(counts) == 0 or len(set(counts)) != 1:
        raise RuntimeError(f"{FLAG}: the route hubs counted {counts} launches in one replay of the step (0: the hubs are not PD_CHAIN_LOG's build)")
    per = counts[0]
    zero(one, per if per <= POSITIONS else 0)
    us = float(replay(n))
    words = read(one)
    return {"replays": int(n), "us_per_step": us / n, "launches_a_step": int(per), "by_position": per <= POSITIONS,
            "chips": [{"mhz": float(mhz_of(d)), "words": w} for d, w in zip(one.geo.device_ids, words)]}


def summary(record: dict) -> list[dict]:
    """A chip a dict, microseconds a step: inside the launches, in the gaps, their sum against the host's step, the largest gap
    and the position it came before, the GDN, QSA and lead launches' parts, and by position the mean gap and residency."""

    n, per, out = record["replays"], record["launches_a_step"], []
    for chip in record["chips"]:
        w, us = chip["words"], lambda ticks: ticks / chip["mhz"]
        launches = w[W_LAUNCHES]
        by = record["by_position"] and launches == n * per
        gaps = us(w[W_GAPS])
        if by and n > 1:
            gaps += us(w[W_GAP_AT]) / (n - 1)  # the one gap between steps the N replays do not have
        lead_n = launches - w[W_GDN_N] - w[W_QSA_N]
        lead = us(w[W_INSIDE] - w[W_GDN] - w[W_QSA])
        s = {"launches_a_step": launches / n, "inside_us": us(w[W_INSIDE]) / n, "gaps_us": gaps / n, "host_us": record["us_per_step"],
             "largest_gap_us": us(w[W_LARGEST]), "largest_gap_before": int(w[W_LARGEST_AT] % per) if per else None,
             "gdn": {"launches": w[W_GDN_N] / n, "us": us(w[W_GDN]) / n, "us_each": us(w[W_GDN]) / w[W_GDN_N] if w[W_GDN_N] else None},
             "qsa": {"launches": w[W_QSA_N] / n, "us": us(w[W_QSA]) / n, "us_each": us(w[W_QSA]) / w[W_QSA_N] if w[W_QSA_N] else None},
             "lead": {"launches": lead_n / n, "us": lead / n, "us_each": lead / lead_n if lead_n else None},
             "positions": None}
        s["sum_us"] = s["inside_us"] + s["gaps_us"]
        if by:
            s["positions"] = [{"gap_us": us(w[W_GAP_AT + p]) / (n - 1 if p == 0 else n), "inside_us": us(w[W_INSIDE_AT + p]) / n} for p in range(per)]
        out.append(s)
    return out


def lines(record: dict, top: int = 8) -> list[str]:
    """The record as text: a heading, a line a chip, chip 0's largest gaps by position, and a table by position."""

    chips = summary(record)
    each = lambda part: "" if part["us_each"] is None else f" ({part['us_each']:.1f} each)"
    out = [f"== chain: {record['replays']} replays of the traced step, {record['us_per_step']:.1f} us a step by the host; "
           f"{record['launches_a_step']} route hub launches a step; inside: the route hub BRISC's entry to its exit; a gap: an exit to the next entry"]
    for c, s in enumerate(chips):
        before = "" if s["largest_gap_before"] is None else f" before position {s['largest_gap_before']}"
        out.append(f"   chain chip {c}: {s['launches_a_step']:.2f} launches a step; inside {s['inside_us']:.1f} us; gaps {s['gaps_us']:.1f} us; "
                   f"inside + gaps {s['sum_us']:.1f} us (host {s['host_us']:.1f}, {s['sum_us'] - s['host_us']:+.1f}); largest gap {s['largest_gap_us']:.1f} us{before}; "
                   f"GDN {s['gdn']['launches']:.0f} launches {s['gdn']['us']:.1f} us{each(s['gdn'])}; QSA {s['qsa']['launches']:.0f} launches {s['qsa']['us']:.1f} us"
                   f"{each(s['qsa'])}; lead {s['lead']['launches']:.0f} launches {s['lead']['us']:.1f} us{each(s['lead'])}")
    if chips and chips[0]["positions"] is not None and all(s["positions"] is not None for s in chips):
        pos = chips[0]["positions"]
        order = sorted(range(len(pos)), key=lambda p: -pos[p]["gap_us"])[:top]
        floor = sorted(p["gap_us"] for p in pos)[len(pos) // 2]
        out.append(f"   chain chip 0: the largest gaps by position (us): " + ", ".join(f"before {p}: {pos[p]['gap_us']:.1f}" for p in order)
                   + f"; the median gap {floor:.1f} us; {len(pos)} x the median {len(pos) * floor:.1f} us a step")
        out.append("   chain | position   the gap before it, a chip (us)          inside, a chip (us)")
        for p in range(len(pos)):
            out.append(f"   chain | {p:>8}   " + " ".join(f"{s['positions'][p]['gap_us']:>8.1f}" for s in chips) + "   "
                       + " ".join(f"{s['positions'][p]['inside_us']:>8.1f}" for s in chips))
    elif chips:
        out.append(f"   chain: no words by position ({record['launches_a_step']} launches a step; {POSITIONS} have a word, and every replay must run the same launches)")
    return out
