# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""L1 room for the MTP layer's programs beside the served build (b1/ROWS_PROGRAM.md 5.16).

The persistent path allocates its L1 tensors in lockstep on every core, top-down, and a program's circular buffers must end below the
lowest of them.  The MTP layer's programs (the input mixer's norms, the QSA decode, the GRs, the MoE) have circular buffers that end
above 1,102,848 bytes of a core (the input mixer's first norm: "static dataflow buffer region ends at 1102848", measured on the
chips) and the served build's lowest L1 tensor lies at 947,456 (the projection tensor; hub range 982,656 to 1,548,032, activation tensor
960,000 to 982,656, global semaphores and the projection below it).  ``serving/prefill.py``'s ``HubRoom`` solves the same problem for the
production chunk bodies (circular buffers to 1,115,136): it frees the hub range, which is 565,376 bytes of the 600,000 the launches hold,
and allocates it again at the same address; that works only when the hub range is the lowest L1 tensor, which the server's install makes
so (``hub_reserve``: the activation tensor, the semaphores and the projection are allocated above it).  The harness's install does not,
so the room needs its install's order (``ChipBackend.served(room=True)``) and then does what HubRoom does, plus what HubRoom could leave
to its chunk-aligned case:

  * the hub range's contents on the route hub's core (CTRL: the constants OneShot wrote once, ONES and MASK, the route hub's words) are
    read to the host before the range is freed and written back into the tensor allocated again;
  * on the QSA hub's core (hub 2) and the streamers the range holds the one-row QSA launch's state; ``QsaStep.reset`` writes its zeros and
    constants again (which is what P_1 needs: ``plan.p1_words``), and the layers' rings, which hold the open block's raw keys (the part of
    the state ``reset`` zeroes and a block boundary does not make empty between decode rounds), are read before and written after;
  * what lies above the hub range stays allocated and is not touched by the MTP programs: the activation tensor (ids and GO slots), the global
    semaphores (the route's, the attention route's, the QSA step's, the GDN route's) and the projection tensor.

The room is for the one-row program P_1 (the hub range is CTRL's tensor): the engine switches back to P_1 before the drafter's hooks
(``Drafter.needs_p1``), which is ``ServedRows.leave``, so the all-core hub range of P_R is never read to the host.

``DraftRoom`` is the control flow over an ``ops`` adapter (``TtnnRoomOps`` on the chips and the mock, a fake in ``test_draft_room.py``)."""

from __future__ import annotations

import contextlib
from typing import Any, Callable

from models.demos.blackhole.qwen38_flash_next.persistent.serving import prefill


# The server's install order (serving/prefill.py HUB_RESERVE: the activation tensor 22,656, eleven semaphores, the projection 4,096 and the
# install's 7,744-byte temporary: the 35,200 bytes between the harness's lowest L1 buffer, 947,456, and its hub range, 982,656) and the
# server's spare hole above every launch tensor (``prefill.HUB_SPARE``, 4,096 bytes: 64 semaphores) for the global semaphores the MTP
# layer's programs make on their first run and keep (64 bytes each; the chunk bodies made eight, the programs the mock runs two).  The spare
# is allocated before the hub range, so a larger one moves the hub range, the lowest L1 buffer, down by as much: the server's 4,096 keeps
# the layout every program of the persistent path is known to fit beside.  ``--room-reserve`` and ``--room-spare`` change them when the layout
# check or the hub range's return names another size.
RESERVE = prefill.HUB_RESERVE
SPARE = prefill.HUB_SPARE


class DraftRoom:
    """The hub range freed around the drafter's hooks: ``freed()``.  ``ops`` has

        address() / size                the hub range's address and bytes
        l1_map()                        the live L1 buffers, (address, bytes) lowest first
        save()                          the hub range's contents on the host (the device idle first)
        free()                          the range freed
        alloc(saved)                    the range allocated again at its address, with ``saved`` written
        reset()                         the QSA launch's state on its cores (zeros and constants)
        read_rings() / write_rings(r)   the layers' rings on the QSA hub's core
    """

    def __init__(self, ops, log: Callable[[str], None] | None = None):
        self.ops, self.log = ops, log
        self.address, self.size = ops.address(), ops.size
        self.released, self.frees, self.mapped = False, 0, False

    def layout(self) -> str | None:
        """None if the hub range is the lowest live L1 buffer and the next starts where it ends (freed alone it joins the free space below
        and allocated again it lands at its address); otherwise why not."""

        return prefill.hub_layout(self.ops.l1_map(), self.address, self.size)

    def lowest_above(self) -> int | None:
        """The lowest live L1 buffer above the hub range (freed, the circular buffers of a program must end below it)."""

        above = [a for a, _ in self.ops.l1_map() if isinstance(a, int) and a >= self.address + self.size]
        return min(above) if above else None

    @contextlib.contextmanager
    def freed(self):
        """Around the drafter's hook: the range freed, then allocated again at its address with its contents, the QSA launch's state
        reset and its rings written back.  Nested calls pass through."""

        if self.released:
            yield
            return
        why = self.layout()
        if why is not None:
            raise RuntimeError(f"the hub range cannot be freed alone for the MTP layer: {why}")
        saved = self.ops.save()
        rings = self.ops.read_rings()
        self.ops.free()
        self.released = True
        if not self.mapped and self.log is not None:
            self.mapped = True
            self.log(f"draft room: the hub range at {self.address} (+{self.size}) freed for the MTP layer; the lowest L1 buffer above it is at "
                     f"{self.lowest_above()}")
        try:
            yield
        except BaseException:
            self.released = False
            try:
                self._restore(saved, rings)
            except Exception as restore:  # noqa: BLE001 - reported; the body's error is the one to raise
                if self.log is not None:
                    self.log(f"draft room: the hub range not restored after a failed hook: {restore}")
            raise
        self.released = False
        self._restore(saved, rings)

    @contextlib.contextmanager
    def grouped(self, rows):
        """Loan grouped L1 only at a committed boundary. PLE history and the model remain in grouped mode."""
        if self.released or not rows.inside or rows.pending is not None:
            raise RuntimeError("grouped handoff requires an idle room and a committed group")
        rig = rows.rig
        rings = rig.pause_group()
        self.released = True
        try:
            yield
        finally:
            self.released = False
            rig.resume_group(rings)
            rows.proj_in = rig.extra.get("proj_in")
            self.frees += 1

    def _restore(self, saved: Any, rings: Any) -> None:
        self.ops.alloc(saved)
        self.ops.reset()
        self.ops.write_rings(rings)
        self.frees += 1


class TtnnRoomOps:
    """The adapter over OneShot (``one``: ``hub_t``, ``geo``) and the QSA step (``step``: ``reset``, the rings' layout) on a mesh."""

    def __init__(self, one, step, mesh):
        from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

        self.one, self.step, self.mesh, self.size = one, step, mesh, osh.HUB_BYTES
        self._address = int(one.hub_t.buffer_address())  # the hub range's address: the decode's launches hold it

    def address(self) -> int:
        return self._address

    def l1_map(self) -> list:
        return prefill.l1_map(self.mesh)

    def save(self):
        import ttnn

        ttnn.synchronize_device(self.mesh)
        return ttnn.from_device(self.one.hub_t)

    def free(self) -> None:
        import ttnn

        ttnn.deallocate(self.one.hub_t)

    def alloc(self, saved) -> None:
        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

        hub = fl.sharded_l1(self.mesh, [self.one.geo.ctrl], self.size)
        address = int(hub.buffer_address())
        if address != self._address:
            raise RuntimeError(f"the hub range came back at {address}, not {self._address}: something the MTP layer's programs left in "
                               f"L1 lies in its place.  {prefill.l1_map_text(self.mesh)}")
        ttnn.copy_host_to_device_tensor(saved, hub)
        self.one.hub_t = hub

    def reset(self) -> None:
        import ttnn

        ttnn.synchronize_device(self.mesh)
        if self.step is not None:
            self.step.reset()

    def _mock(self) -> bool:
        from models.demos.blackhole.qwen38_flash_next.persistent import bench

        return bool(bench.MOCK)

    def read_rings(self):
        if self.step is None or self._mock():
            return None
        from models.demos.blackhole.qwen38_flash_next.persistent import qstep

        st = self.step
        return [[qstep.read(d, st.geo.ctrl_noc, st.base + qstep.QH["RING"] + q * 4096, 4096) for d in st.geo.device_ids] for q in range(len(st.layers))]

    def write_rings(self, rings) -> None:
        if rings is None:
            return
        from models.demos.blackhole.qwen38_flash_next.persistent import qstep

        st = self.step
        for q, per_chip in enumerate(rings):
            for d, data in zip(st.geo.device_ids, per_chip):
                qstep.write(d, st.geo.ctrl_noc, st.base + qstep.QH["RING"] + q * 4096, data)
