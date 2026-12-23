# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""rows_program/lead_launch.py without a device: a lead row's hub arguments, the idle heads, and the builder's switches put
back when it is done."""

from __future__ import annotations

import pytest
import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import lead_launch as rlead
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import one
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as hop
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

RECTS = [(1, 2, 3, 9, 21, 0), (5, 2, 7, 9, 21, 0)]


def hub_dm(flags: int) -> tuple[list, list, int]:
    xa = 13 + 6 * len(RECTS)
    dm = [0] * (xa + hop.STEP_ARGS)
    dm[3], dm[12] = 1000, len(RECTS)
    for k, r in enumerate(RECTS):
        dm[13 + 6 * k : 19 + 6 * k] = list(r)
    dm[xa + hop.A_FLAGS], dm[xa + hop.A_READS] = flags, 24
    return dm, [1, 0, 0, flags], xa


def test_a_lead_row_takes_its_region_and_holds_no_reads():
    flags = hop.F_LEAD | hop.F_TAIL | hop.F_PROJ | hop.F_READS
    dm, trisc, xa = hub_dm(flags)
    out, tr = rlead.row_hub_args(dm, trisc, 2, act=5000, gated=0, rects=RECTS, hub_noc=(6, 3), fab_noc=(8, 8), hub0_noc=(1, 1), union=7000)
    assert out[3] == 5000 + 2 * rop.fl.ACT_BYTES
    assert (out[13 + 5], out[19 + 5]) == (0, 1)  # the loopback of the rectangle that holds the hub's column
    assert out[xa + hop.A_FLAGS] == flags & ~hop.F_READS and out[xa + hop.A_READS] == 0 and tr[3] == flags & ~hop.F_READS
    assert out[-6:] == [2, 8, 8, 1, 1, 7000]
    assert dm[xa + hop.A_FLAGS] == flags and trisc[3] == flags  # the inputs as they were


def test_a_row_with_the_output_projection_is_not_a_lead_row():
    dm, trisc, _ = hub_dm(hop.F_LEAD | hop.F_OUT)
    with pytest.raises(RuntimeError, match="LEAD_TAIL"):
        rlead.row_hub_args(dm, trisc, 0, act=0, gated=0, rects=RECTS, hub_noc=(1, 3), fab_noc=(8, 8), hub0_noc=(1, 1), union=0)


def crs(x, y) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y))])


def mesh_of(kernels) -> ttnn.MeshProgramDescriptor:
    m = ttnn.MeshProgramDescriptor()
    m[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, 0))] = fp.program_descriptor(kernels)
    return m


def test_the_heads_run_idle_and_keep_their_counts():
    heads = [fp.writer_kernel(str(rop.HEAD_KERNEL), crs(1, c), [], [(ttnn.CoreCoord(1, c), [1, 2, 3 + c])]) for c in range(3)]
    hub = fp.writer_kernel(str(hop.ROUTE_KERNEL), crs(4, 4), [], [(ttnn.CoreCoord(4, 4), [9, 9])])
    m = mesh_of([*heads, hub])
    (_, pd), = list(rlead.idle_heads(m))
    assert [one.args(pd.kernels[c], (1, c)) for c in range(3)] == [[0, 0, 0]] * 3
    assert one.args(pd.kernels[3], (4, 4)) == [9, 9]
    (_, before), = list(m)
    assert one.args(before.kernels[0], (1, 0)) == [1, 2, 3]
    with pytest.raises(RuntimeError, match="heads"):
        rlead.idle_heads(mesh_of([hub]))


def test_the_builders_switches_are_put_back():
    plain = (rop.hub_blocks, rop.gop.check, rop._streamer_rt, rop.row_hub_args)
    with pytest.raises(ValueError):
        with rlead.hub_as(object()):
            assert rop.hub_blocks is not plain[0] and rop.row_hub_args is not plain[3]
            raise ValueError("inside")
    assert (rop.hub_blocks, rop.gop.check, rop._streamer_rt, rop.row_hub_args) == plain
