"""Rows in one tile (b1/ROWTILE.md): the streamers' compile-time switch and its buffers.

At rows > 1 RouteStreamer's fixed units can multiply each weight tile once against one 8x32 tile that holds every row's K tile,
which the unpacker gathers from the rows' 1x32 tiles (unified_kernels/row_tile.hpp's RowTile::Gather), instead of once a row
(matmul rt_dim = R).  The switch is the define RS_ROW_TILE on the streamer kernel, which then takes the named CT args below and
two more CBs; without it a build is today's, argument for argument.  The experts keep their 1x32 tiles.

The two CBs' ids are 5 and 6 by default (``IDS``: beside the route's F, W, ACT, OUT and V, 0 to 4).  A program that also runs
the QSA attention on the streamers takes ``UNION_IDS`` (15 and 16), above the attention's ids (0 to 10) and the W2 units' 14
(gdn_rows/op.py's UNION_V_CB); ``named`` and ``cbs`` take either pair.
"""

from __future__ import annotations

import ttnn

ACT8_CB, OUT8_CB = 5, 6  # beside the streamers' F, W, ACT, OUT and V (0-4)
IDS = (ACT8_CB, OUT8_CB)
UNION_IDS = (15, 16)  # with the QSA attention's ids (0 to 10) on the same cores: above them and above V's 14
ACT8_PAGES = 1  # act8_cb: in0's 8x32 geometry for the matmul init; the gather writes no tile to it
OUT_PAGES = 8  # out8_cb: a dest acquire's outputs (eight fp32 tiles in full sync)
ACT8_PAGE, OUT8_PAGE = 512, 1024  # 8x32 bf16, 8x32 fp32
DEFINE = ("RS_ROW_TILE", "1")
BYTES = ACT8_PAGES * ACT8_PAGE + OUT_PAGES * OUT8_PAGE  # a streamer's L1 for the switch


def _ids(ids) -> tuple:
    ids = tuple(ids)
    if ids not in (IDS, UNION_IDS):
        raise ValueError(f"the rows in one tile's CB ids are {IDS} or {UNION_IDS}, not {ids}")
    return ids


def named(rows: int, ids=IDS) -> dict:
    """The named CT args the switch adds (RISC -> {name: value}); rows > 1 only.  ``ids``: (act8_cb, out8_cb), IDS or UNION_IDS."""

    if rows < 2:
        raise ValueError("rows in one tile is a rows > 1 mode")
    act8, out8 = _ids(ids)
    return {"brisc": {"out8_cb": out8}, "trisc": {"act8_cb": act8, "out8_cb": out8}}


def add_named(named_args: dict, rows: int, ids=IDS) -> dict:
    """``named_args`` (RISC -> {name: value}) with the switch's args added (a new dict)."""

    out = {risc: dict(v) for risc, v in named_args.items()}
    for risc, extra in named(rows, ids).items():
        out.setdefault(risc, {}).update(extra)
    return out


def cbs(cores: ttnn.CoreRangeSet, ids=IDS) -> list:
    """act8_cb (ACT8_PAGES 8x32 bf16 tiles) and out8_cb (OUT_PAGES 8x32 fp32 tiles) on the streamers ``cores``, at ``ids``."""

    def cb(index, dtype, page, pages):
        return ttnn.CBDescriptor(total_size=pages * page, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page, tile=ttnn.TileDescriptor(ttnn.Tile([8, 32])))])

    act8, out8 = _ids(ids)
    return [cb(act8, ttnn.bfloat16, ACT8_PAGE, ACT8_PAGES), cb(out8, ttnn.float32, OUT8_PAGE, OUT_PAGES)]
