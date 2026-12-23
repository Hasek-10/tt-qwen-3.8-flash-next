# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""rows_program/one.py on small programs (descriptors only, no device): the two kinds merged into one program that tt-metal
caches once, each kind's arguments kept, the other kind's kernels idle, and the refusals."""

from __future__ import annotations

from pathlib import Path

import pytest
import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import lead_launch as rlead
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import one
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as hop
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

HEAD, HUB2, SHARED = (1, 1), (3, 3), (2, 2)


def crs(*cores) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])


def writer(source, core, values, named=()):
    return fp.writer_kernel(str(source), crs(core), [], [(ttnn.CoreCoord(*core), list(values))], named=named)


def cb(index, core, pages=2):
    return fp.cb_descriptor(index, ttnn.bfloat16, 2048, pages, crs(core))


def programs(*, q_extra=(), q_cbs=(), q_sems=()):
    g = fp.program_descriptor([writer(rop.HEAD_KERNEL, HEAD, [1, 5, 6]), writer(hop.ROUTE_KERNEL, SHARED, [7, 8], named=[("rh_rows", 2)])],
                              cbs=[cb(0, HEAD), cb(1, SHARED)], semaphores=[fp.semaphore_descriptor(9, crs(SHARED)), fp.semaphore_descriptor(15, crs(HEAD))])
    q = fp.program_descriptor([writer(hop.ROUTE_KERNEL, SHARED, [9, 9, 9], named=[("rh_rows", 2)]), writer(qr.ROWS_HUB, HUB2, [4, 4]), *q_extra],
                              cbs=[cb(1, SHARED), cb(0, HUB2, 4), *q_cbs],
                              semaphores=[fp.semaphore_descriptor(9, crs(HUB2)), fp.semaphore_descriptor(15, crs(HUB2)), *q_sems])
    return g, q


def kernel(pd, source, core):
    ks = [pd.kernels[i] for i in range(len(pd.kernels)) if Path(str(pd.kernels[i].kernel_source)).name == Path(str(source)).name
          and core in one.cores(pd.kernels[i].core_ranges)]
    assert len(ks) == 1
    return ks[0]


def test_both_kinds_are_one_cached_program_with_their_own_arguments():
    g, q = programs()
    G, Q, summary = one.merge_chip(g, q)
    one.check(G, Q)  # one hash and every core's argument counts
    assert ttnn.compute_program_descriptor_hash(G) == ttnn.compute_program_descriptor_hash(Q)
    # the shared route hub: each kind's own words, padded to the larger count; ROUTE_LEAN_STAMPS in both
    assert one.args(kernel(G, hop.ROUTE_KERNEL, SHARED), SHARED) == [7, 8, 0]
    assert one.args(kernel(Q, hop.ROUTE_KERNEL, SHARED), SHARED) == [9, 9, 9]
    assert one.LEAN in [tuple(d) for d in kernel(G, hop.ROUTE_KERNEL, SHARED).defines]
    # the heads idle in the QSA launch; hub 2 wrapped, 1 in the QSA launch and idle in the GDN launch
    assert one.args(kernel(G, rop.HEAD_KERNEL, HEAD), HEAD) == [1, 5, 6]
    assert one.args(kernel(Q, rop.HEAD_KERNEL, HEAD), HEAD) == [0, 0, 0]
    assert one.args(kernel(Q, one.QSA_HUB_KERNEL, HUB2), HUB2) == [1, 4, 4]
    assert one.args(kernel(G, one.QSA_HUB_KERNEL, HUB2), HUB2) == [0, 0, 0]
    assert summary["wrapped"] == ["qsa_rows_hub_kernel.cpp:brisc"]
    # the buffers: both kinds', the shared one once; the semaphores: one descriptor an id and initial value
    assert summary["buffers"] == 3 and summary["shared buffers"] == 1
    ids = {int(s.id): set(one.cores(s.core_ranges)) for s in G.semaphores}
    assert ids == {9: {SHARED, HUB2}, 15: {HEAD, HUB2}}
    # the inputs are left as they were
    assert one.args(kernel(g, hop.ROUTE_KERNEL, SHARED), SHARED) == [7, 8]
    assert Path(str(kernel(q, qr.ROWS_HUB, HUB2).kernel_source)).name == Path(qr.ROWS_HUB).name


def test_three_kinds_are_one_program():
    """P_R's lead launch as a third kind: its heads idle (zeros it was built with), its route hub's own words."""

    g, q = programs()
    lead = fp.program_descriptor([writer(rop.HEAD_KERNEL, HEAD, [0, 0, 0]), writer(hop.ROUTE_KERNEL, SHARED, [5], named=[("rh_rows", 2)])],
                                 cbs=[cb(0, HEAD), cb(1, SHARED)], semaphores=[fp.semaphore_descriptor(9, crs(SHARED))])
    (G, Q, L), summary = one.merge_chips([g, q, lead], ("GDN", "QSA", "LEAD"))
    one.check(G, Q, L)
    assert one.args(kernel(L, hop.ROUTE_KERNEL, SHARED), SHARED) == [5, 0, 0]
    assert one.args(kernel(G, hop.ROUTE_KERNEL, SHARED), SHARED) == [7, 8, 0]
    assert one.args(kernel(L, rop.HEAD_KERNEL, HEAD), HEAD) == [0, 0, 0]
    assert one.args(kernel(L, one.QSA_HUB_KERNEL, HUB2), HUB2) == [0, 0, 0]
    assert summary["idle"] == {"GDN": ["rows_qsa_hub_kernel.cpp:brisc"], "QSA": [f"{rlead.HEAD}:brisc"], "LEAD": ["rows_qsa_hub_kernel.cpp:brisc"]}
    assert summary["buffers"] == 3 and summary["shared buffers"] == 2
    with pytest.raises(RuntimeError, match="hash differently"):
        one.check(G, fp.program_descriptor([writer(hop.ROUTE_KERNEL, SHARED, [1])]))


def test_without_lean_stamps_the_route_hub_keeps_its_defines():
    g, q = programs()
    G, Q, _ = one.merge_chip(g, q, lean_stamps=False)
    one.check(G, Q)
    assert one.LEAN not in [tuple(d) for d in kernel(G, hop.ROUTE_KERNEL, SHARED).defines]


def test_a_kernel_of_one_kind_without_an_idle_word_is_refused():
    g, q = programs(q_extra=[writer(qr.ROWS_STREAMER, (4, 4), [3])])
    with pytest.raises(RuntimeError, match="no idle word"):
        one.merge_chip(g, q)


def test_two_builds_of_a_shared_kernel_are_refused():
    g, _ = programs()
    q = fp.program_descriptor([writer(hop.ROUTE_KERNEL, SHARED, [9], named=[("rh_rows", 3)])], cbs=[cb(1, SHARED)])
    with pytest.raises(RuntimeError, match="one binary"):
        one.merge_chip(g, q)


def test_a_buffer_index_the_kinds_give_two_buffers_on_one_core_is_refused():
    g, q = programs(q_cbs=[cb(0, HEAD, 8)])
    with pytest.raises(RuntimeError, match="buffer 0"):
        one.merge_chip(g, q)


def test_a_semaphore_with_two_initial_values_on_one_core_is_refused():
    g, q = programs(q_sems=[fp.semaphore_descriptor(9, crs(SHARED), 1)])
    with pytest.raises(RuntimeError, match="semaphore 9"):
        one.merge_chip(g, q)


def test_core_set_takes_runs_of_x_in_a_row():
    s = one.core_set([(1, 1), (2, 1), (3, 1), (5, 1), (1, 2)])
    assert sorted(one.cores(s)) == [(1, 1), (1, 2), (2, 1), (3, 1), (5, 1)]
    assert len(s.ranges()) == 3
