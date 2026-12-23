# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P_R's streamers on a launch that gdn_rows builds (stage S5.1, b1/ROWS_PROGRAM.md 5.1): the union streamer kernel, its
buffers and its arguments, so that a GDN layer's launch at R rows runs on the streamers as the rows program runs it.

In the rows program every launch's streamers run one kernel (kernels/rows_union_streamer_kernel.cpp): the QSA rows block, then
the route at R rows.  A GDN layer's launch is gdn_rows' (``gdn_rows.program``) with three differences on the streamers, and
``gdn_launch`` makes them while gdn_rows builds its program:

  * the kernel is the union's, with the QSA rows block's named CT args (``qsa_named``) beside the route's and its defines
    (FRONT, STEP); the runtime args are [the route's first word, the layer kind (0: the QSA block idle), the QSA block's
    (``qsa_words`` zeros), the route's];
  * the buffers are the union's: the QSA block's (``qsa_stream_cbs``: K 0, QI 1, OUT 2, IN 3, T 4, Q 5, E 6, ONES 7, MASK 8,
    ACT 10, with the shared fixed-weight ring F at 9) beside the route's at layer_route's ids (W 11, ACT 12, OUT 13), V at 14 and
    the rows in one tile at 15 and 16 (gdn_rows' ``union_ids``);
  * the route's parts are built at those ids (``ROUTE_IDS``, OneShot.pieces' ``ids``).

gdn_rows builds the W buffer at the route's own W id (gdn_rows.stream_buffers), so the parts' ids carry it.  The QSA block's
semaphores (7 and 8 on the streamers) are not added: the block is idle in a GDN launch.  ``qsa_words`` pads the QSA block's
runtime words with zeros: P_R passes QSA_RT_WORDS (qsa_launch.qsa_caps), so that a GDN launch's words line up with a QSA
launch's; S5.1's probe passes none.

The QSA lane's kept form adds two streamer switches (qsa_rows' CUT_HEADS and the streamers' cuts word), which a GDN launch takes
too so that both kinds run one binary: with ``heads`` the define QR_HEADS, the named args qr_hu_cb, qr_e8_cb and qr_ao8_cb and
the buffers 17 to 19 (qsa_rows.HEADS_IDS); with ``scuts`` (the word, cuts & qsa_rows.STREAM_CUTS) the define QR_SCUTS and qr_scuts.

P_1's restore (b1/ROWS_PROGRAM.md 3.3): every launch of P_R can leave the words P_1 reads before it writes them as P_1 expects.
On the streamers the union kernel's BRISC writes the one-row QSA region's GO word, zeros, ones tile and unit row after the route
(``P1_DEFINES``, the runtime word ``restore``: the hub range's base, on the streamers alone); on the route hubs ROUTE_P1_RESTORE
(``p1_hub_defines``, with RR_ONE) has hub 0 zero CTRL's rankers' done words of today's layout and write hub 2's scaler tile.

``check_streamer_cbs`` checks a built launch's streamer buffers (gdn_rows' ``report``) against the union's ids and sizes."""

from __future__ import annotations

import contextlib
import re
from pathlib import Path

import ttnn

from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
from models.demos.blackhole.qwen38_flash_next.persistent import qstep
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder, route_reduce, row_tile
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.layer_route import op as lop
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as hop
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KERNEL = Path(__file__).resolve().parent / "kernels" / "rows_union_streamer_kernel.cpp"
STEM = KERNEL.stem
QSA_DEFINES = [("FRONT", "1"), ("STEP", "1")]  # QsaStep.pieces' front: the QSA rows block's configuration
QSA_ROW_TILE = ("QR_ROW_TILE", "1")  # qsa_rows' CUT_ROWTILE on the streamers: the QSA block's rows in one tile
QSA_HEADS = ("QR_HEADS", "1")  # qsa_rows' CUT_HEADS: the heads in one tile
QSA_SCUTS = ("QR_SCUTS", "1")  # the streamers' cuts word (qsa_rows' STREAM_CUTS)
_QC = (Path(qstep.__file__).parent / "kernels" / "qc_common.h").read_text()
QC_ZERO, QC_STAMP = (int(re.search(rf"constexpr uint32_t {n} = (\d+);", _QC).group(1)) for n in ("QC_ZERO", "QC_STAMP"))
# P_1's restore on the streamers: the one-row QSA streamer region's zeros, ones tile and unit row (after the 48 query rows), and
# its stamp words, whose words 14 and 15 take the restore's start and end
P1_DEFINES = [("P1_QC_ZERO", str(QC_ZERO)), ("P1_QC_ONES", str(qstep.QC["ONES"])), ("P1_QC_UNIT", str(qstep.QC["Q"] + 48 * 64)),
              ("P1_QC_STAMP", str(QC_STAMP))]
P1_STREAMER_STAMPS = QC_STAMP + 4 * 14  # a streamer's restore stamps (start, end), from the hub range's base
P1_HUB_STAMP_SKIP = 4 * (8 + 5 * 12)  # route_hub.hpp P1_STAMP_SKIP: hub 0's restore stamps follow the step and fine stamps' words


def p1_hub_stamps(stamp_off: int, n_steps: int = 1) -> int:
    """Hub 0's restore stamps (start, end), from the hub range's base: after its ``n_steps`` step stamps and the fine stamps."""

    return stamp_off + 128 * n_steps + P1_HUB_STAMP_SKIP
IDS = lop.ids()  # layer_route's: the attention's buffers 0 to 10 (F 9 shared), the route's 11 to 13, the semaphores
ROUTE_IDS = dict(IDS.route)  # {"F": 9, "W": 11, "ACT": 12, "OUT": 13}
QSA_GROUPS = 4  # qcore.GROUPS: the IN, T and E buffers' depth (qstep.pieces)
AGG_SEM = 15  # plan.AGG_SEM: the aggregators' semaphore in P_R, a GDN id a QSA launch does not use


def qsa_defines(*, row_tile_: bool = False, heads: bool = False, scuts: int = 0) -> list:
    """The QSA block's defines on the streamers, in qsa_rows' order (RowsAttention.program's defines_s)."""

    return QSA_DEFINES + ([QSA_ROW_TILE] if row_tile_ else []) + ([QSA_HEADS] if heads else []) + ([QSA_SCUTS] if scuts else [])


RESTORE_LAST = False  # rows_served's restore_last: the route hubs take ROUTE_RESTORE_LAST (hub 0 restores when told to)
RESTORE_FLAG = 128  # route_hub.hpp: the step flags' bit that tells hub 0 to restore, with ROUTE_RESTORE_LAST


def p1_hub_defines(hub2_noc, reduce: int) -> list:
    """ROUTE_P1_RESTORE's defines on the route hubs (route_hub.hpp): today's TOP_OFF on CTRL, the one-row QSA hub's scaler tile
    and its nine slots (offset and bytes) and hub 2's NoC x, y.  Hub 0 sends every row's multicasts only with RR_ONE, so the
    restore needs it."""

    if not reduce & route_reduce.ONE:
        raise ValueError("P_1's restore at P_R's end: hub 0 must send the activation rows' multicasts (ROUTE_REDUCE one)")
    x, y = (int(v) for v in hub2_noc)
    return [("ROUTE_P1_RESTORE", "1"), ("P1_TOP_OFF", str(osh.HUB["TOP_OFF"])), ("P1_QH_ONES", str(qstep.QH["ONES"])),
            ("P1_QS_SLOT", str(qstep.QH["SLOT"])), ("P1_QS_SLOT_BYTES", str(qstep.QH["SS"] - qstep.QH["SLOT"])), ("P1_HUB2_X", str(x)),
            ("P1_HUB2_Y", str(y))] + ([("ROUTE_RESTORE_LAST", "1")] if RESTORE_LAST else [])


def union_ids(heads: bool = False) -> dict:
    """Every buffer id on a P_R streamer: {name: id}; with ``heads`` CUT_HEADS's three."""

    out = {f"attention.{k}": v for k, v in IDS.attention.items() if k != "F"}
    out.update({"F": ROUTE_IDS["F"], "route.W": ROUTE_IDS["W"], "route.ACT": ROUTE_IDS["ACT"], "route.OUT": ROUTE_IDS["OUT"],
                "V": rop.UNION_V_CB, "row tile ACT8": row_tile.UNION_IDS[0], "row tile OUT8": row_tile.UNION_IDS[1]})
    if heads:
        out.update({f"attention.heads.{k}": v for k, v in zip(("HU", "E8", "AO8"), qr.HEADS_IDS)})
    if len(set(out.values())) != len(out):
        raise RuntimeError(f"the union's buffer ids collide: {out}")
    return out


def qsa_named(rows: int, *, deep: bool = False, split: int = 1, agg: bool = False, row_tile_: bool = False, heads: bool = False,
              scuts: int = 0) -> dict:
    """The QSA rows block's named CT args in the union (qsa_rows' RowsAttention.program, named_s, with union=True): layer_route's
    attention ids and its done semaphores (7 and 8), the shared ring, the aggregators' semaphore (plan.AGG_SEM); with
    ``row_tile_`` (CUT_ROWTILE, R > 1) the row-tile buffers, the route's (row_tile.UNION_IDS); with ``heads`` CUT_HEADS's
    buffers (qsa_rows.HEADS_IDS); with ``scuts`` the streamers' cuts word."""

    a = IDS.attention
    sets = {"qr_rows": rows, "qr_set": 0, "qr_split": split}
    out = {"ncrisc": {"qr_k_cb": a["K"], "qr_in_cb": a["IN"], "f_cb": a["F"], "f_ring": IDS.ring, **sets},
           "brisc": {"qr_out_cb": a["OUT"], "qr_done_sem0": IDS.attention_sem0, "qr_done_sem1": IDS.attention_sem0 + 1,
                     "qr_batch": 8 if deep else 1, "qr_agg": int(agg), "qr_agg_sem": AGG_SEM, "qr_union": 1, **sets},
           "trisc": {**{f"qr_{k.lower()}_cb": a[k] for k in ("K", "QI", "OUT", "IN", "T", "Q", "E", "ONES", "MASK", "ACT")}, "f_cb": a["F"], **sets}}
    if row_tile_ and rows > 1:
        act8, out8 = row_tile.UNION_IDS
        out["brisc"]["qr_out8_cb"] = out8
        out["trisc"].update(qr_act8_cb=act8, qr_out8_cb=out8)
    if heads:
        hu, e8, ao8 = qr.HEADS_IDS
        out["ncrisc"]["qr_hu_cb"] = hu
        out["brisc"]["qr_ao8_cb"] = ao8
        out["trisc"].update(qr_hu_cb=hu, qr_e8_cb=e8, qr_ao8_cb=ao8)
    if scuts:
        if scuts & ~qr.STREAM_CUTS:
            raise ValueError(f"the streamers' cuts word {scuts:#x} has bits beyond qsa_rows.STREAM_CUTS")
        out["brisc"]["qr_scuts"] = scuts
    return out


def qsa_stream_cbs(cores: ttnn.CoreRangeSet, *, deep: bool = False, heads: bool = False) -> list:
    """The QSA block's buffers on the streamers (qstep.pieces' stream_cbs and act_cb at layer_route's ids; the OUT buffer as
    qsa_rows sets it: 16 pages, 64 with ``deep``; with ``heads`` CUT_HEADS's three); the fixed-weight ring F is the route's."""

    a, G = IDS.attention, QSA_GROUPS
    if G != qstep.qcore.GROUPS:
        raise RuntimeError(f"the QSA block's groups are {qstep.qcore.GROUPS}, not {G}")
    return [fp.cb_descriptor(a["K"], ttnn.bfloat16, 2048, 8, cores), fl.tiny_cb(a["QI"], ttnn.bfloat16, 64, 4, cores),
            fl.tiny_cb(a["OUT"], ttnn.float32, 128, 64 if deep else 16, cores), fp.cb_descriptor(a["IN"], ttnn.bfloat16, 2048, 16 * G, cores),
            fp.cb_descriptor(a["T"], ttnn.bfloat16, 2048, 16 * G, cores), fl.tiny_cb(a["Q"], ttnn.bfloat16, 64, 4, cores),
            fl.tiny_cb(a["E"], ttnn.float32, 128, 6 * G, cores), fp.cb_descriptor(a["ONES"], ttnn.bfloat16, 2048, 1, cores),
            fp.cb_descriptor(a["MASK"], ttnn.bfloat16, 2048, 1, cores), fl.tiny_cb(a["ACT"], ttnn.bfloat16, 64, 4, cores)] + (
        qr.heads_cbs(cores) if heads else [])


QSA_STREAM_BYTES = 288_512  # qsa_stream_cbs' total without deep (plan.QSA_STREAM)
DEEP_BYTES = (64 - 16) * 128  # deep: the OUT buffer's 64 pages of 128 bytes, not 16
HEADS_BYTES = 25_600  # CUT_HEADS's three buffers a streamer (QSA_ROWS.md)


def qsa_stream_bytes(*, deep: bool = False, heads: bool = False) -> int:
    return QSA_STREAM_BYTES + (DEEP_BYTES if deep else 0) + (HEADS_BYTES if heads else 0)


def union_rt(rt: dict, qsa_words: int | dict = 0, restore: int = 0, restore_cores=()) -> dict:
    """The route's runtime args (RISC -> [(core, args)]) as the union's on a GDN or lead launch: [3 + n, 0, P_1's restore, n zeros,
    args], n ``qsa_words``: one count, or P_R's QSA_RT_WORDS as qsa_launch.qsa_caps gives them ({risc: {(x, y): count}}); the
    restore word is ``restore`` (the hub range's base) on ``restore_cores`` (the streamers), else 0."""

    def n(risc, c):
        return qsa_words[risc].get((c.x, c.y), 0) if isinstance(qsa_words, dict) else qsa_words

    mine = {tuple(c) for c in restore_cores}
    return {risc: [(c, [3 + n(risc, c), 0, restore if (c.x, c.y) in mine else 0, *([0] * n(risc, c)), *[int(v) for v in args]]) for c, args in rows]
            for risc, rows in rt.items()}


def union_named(route: dict, rows: int, **qsa) -> dict:
    """The union's named CT args: the route's (gdn_rows.streamer_named with its switches) and the QSA block's, which must agree
    on the names they share (the ring's buffer and size)."""

    q = qsa_named(rows, **qsa)
    out = {}
    for risc in ("ncrisc", "brisc", "trisc"):
        r = route.get(risc, {})
        clash = sorted(k for k in q[risc] if k in r and q[risc][k] != r[k])
        if clash:
            raise RuntimeError(f"the union's {risc} named args disagree: " + ", ".join(f"{k} route {r[k]} QSA {q[risc][k]}" for k in clash))
        out[risc] = {**q[risc], **r}
    return out


class _Module:
    """A module with some names replaced (gdn_rows' view of it while ``gdn_launch`` is open)."""

    def __init__(self, module, **names):
        self._module = module
        self.__dict__.update(names)

    def __getattr__(self, name):
        return getattr(self._module, name)


@contextlib.contextmanager
def gdn_launch(rows: int, *, qsa_words: int | dict = 0, deep: bool = False, agg: bool = False, qsa_row_tile: bool = False,
               heads: bool = False, scuts: int = 0, p1: tuple | None = None):
    """While open, gdn_rows.program builds its streamers as P_R's (the module's doc): the union kernel and arguments, the QSA
    block's buffers beside the route's (with the rows in one tile: row_tile.cbs is where gdn_rows adds the streamers' extra
    buffers).  ``deep``, ``agg``, ``qsa_row_tile``, ``heads`` and ``scuts`` are the QSA launch's switches (its named args, defines
    and buffers), so that the two launches run one binary.  ``p1``: P_1's restore at the launch's end, (the hub range's base,
    the streamers, hub 2's NoC x y, the route's ROUTE_REDUCE mask), which the route hubs' defines carry too.  Yields a dict of
    what it replaced; on leaving it checks that gdn_rows built one union streamer kernel a chip, added the QSA buffers once and,
    with ``p1``, built the route hubs with the restore."""

    qdefines = qsa_defines(row_tile_=qsa_row_tile and rows > 1, heads=heads, scuts=scuts)
    restore, restore_cores, hub_defines = 0, (), []
    if p1 is not None:
        restore, restore_cores, hub2_noc, reduce = p1
        hub_defines = p1_hub_defines(hub2_noc, reduce)

    seen = {"streamers": 0, "qsa_cbs": 0, "route_hubs": 0}

    def unified_kernel(kernel, cores, rt, named, positional=None, config=None, defines=()):
        if hub_defines and Path(kernel) == Path(hop.ROUTE_KERNEL):
            seen["route_hubs"] += 1
            return builder.unified_kernel(kernel, cores, rt, named, positional, config, list(defines) + hub_defines)
        if Path(kernel) != rop.STREAMER_KERNEL:
            return builder.unified_kernel(kernel, cores, rt, named, positional, config, defines)
        seen["streamers"] += 1
        return builder.unified_kernel(KERNEL, cores, union_rt(rt, qsa_words, restore, restore_cores),
                                      union_named(named, rows, deep=deep, agg=agg, row_tile_=qsa_row_tile, heads=heads, scuts=scuts),
                                      positional, config, list(defines) + qdefines + P1_DEFINES)

    def cbs(cores, ids=row_tile.IDS):
        if tuple(ids) != tuple(row_tile.UNION_IDS):
            raise RuntimeError("P_R's streamers take the union's CB ids (gdn_rows.program union_ids=True)")
        seen["qsa_cbs"] += 1
        return row_tile.cbs(cores, ids) + qsa_stream_cbs(cores, deep=deep, heads=heads)

    saved = (rop.builder, rop.row_tile)
    rop.builder = _Module(builder, unified_kernel=unified_kernel)
    rop.row_tile = _Module(row_tile, cbs=cbs)
    try:
        yield seen
    finally:
        rop.builder, rop.row_tile = saved
    if seen["streamers"] == 0 or seen["qsa_cbs"] != 1 or (hub_defines and seen["route_hubs"] == 0):
        raise RuntimeError(f"gdn_rows did not build P_R's streamers as expected ({seen}): the union's hooks no longer match gdn_rows.program "
                           "(it must build the streamer kernel through builder.unified_kernel and the rows in one tile's buffers through row_tile.cbs)")


def streamer_cbs(cbs, core) -> dict:
    """{buffer id: bytes} on ``core`` (x, y) from a program's buffers; a buffer backed by a tensor counts 0 bytes."""

    x, y = core
    out = {}
    for c in cbs:
        if any(r.start.x <= x <= r.end.x and r.start.y <= y <= r.end.y for r in c.core_ranges.ranges()):
            for f in c.format_descriptors:
                out[int(f.buffer_index)] = 0 if c.has_buffer() else int(c.total_size)
    return out


def check_streamer_cbs(cbs, core, *, rows: int, v_hub: bool, deep: bool = False, heads: bool = False) -> list[str]:
    """What is wrong with a built launch's buffers on streamer ``core`` against the union's (an empty list when nothing is)."""

    got = streamer_cbs(cbs, core)
    want = union_ids(heads)
    bad = []
    if set(got) != set(want.values()):
        bad.append(f"buffer ids {sorted(got)}, the union's are {sorted(want.values())}")
    w = got.get(ROUTE_IDS["W"])
    if w != 20 * rop.W_SLOTS * 576:
        bad.append(f"the route's W buffer (id {ROUTE_IDS['W']}) is {w} B, not the rows' {20 * rop.W_SLOTS * 576}")
    if v_hub and got.get(rop.UNION_V_CB, -1) != 0:
        bad.append("V is not backed by the hub-range tensor")
    qsa = sum(got.get(v, 0) for k, v in want.items() if k.startswith("attention."))
    if qsa != qsa_stream_bytes(deep=deep, heads=heads):
        bad.append(f"the QSA block's buffers are {qsa} B, not {qsa_stream_bytes(deep=deep, heads=heads)}")
    return bad
