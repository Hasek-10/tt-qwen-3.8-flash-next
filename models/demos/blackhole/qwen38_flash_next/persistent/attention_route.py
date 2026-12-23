# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Flash-Next's schedule for the fused attention_route launch (``b1/fused_ops/attention_route``): a QSA layer's attention runs
in the same launch as the layer's route, instead of in a launch of its own before it.

Today's layer code calls the attention, then the route.  With this installed, the QSA launch (``qstep.QsaStep``) only records
its arguments when the attention is called (``defer``), and the route launch of the same layer (``oneshot.OneShot.launch``)
becomes the fused launch.  A GDN layer's route is the route launch as before.  Checks that read the attention's results run
after the fused launch (``after``).

The op takes the two launches' ``pieces``; this module decides which layer runs it, when, and on which tensors."""

from __future__ import annotations

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.attention_route import op


def attn_in_place(r) -> None:
    """``--qsa-out-relay``: in the route's parts ``r`` (``OneShot.pieces``) every rank's hub takes its step's attention output
    where the QSA hub of the launch wrote it (the hub's attention slab): the step's attention-output address (the word after
    the step's gamma address, route_hub.hpp's step word 1) is 1, and the hub reads no tensor."""

    for rk in r.ranks:
        at = 13 + 6 * rk.hub_rt[12] + 1  # after the header and the rectangles: the step's gamma address, then this word
        if rk.hub_rt[at] <= 1:
            raise RuntimeError("the route hub's attention-output address is not a tensor's")
        rk.hub_rt[at] = 1


class AttentionRoute:
    def __init__(self, one, step, *, hold: bool = False, hubs: dict | None = None):
        self.one, self.step, self.ids, self.hold = one, step, op.ids(), hold
        self.hubs = dict(hubs or {})  # op.program's hub_blocks, has and on (empty: today's hub kernels)
        self.pending, self.checks, self.launches = None, [], 0
        self.union = None  # layer_route.LayerRoute's Union: every layer's launch one program (b1/fused_ops/layer_route)
        self.out_relay = False  # --qsa-out-relay (the union's hubs are built with PD_QSA_OUT_RELAY): attn_in_place
        self._route_launch = None

    # ---- called by QsaStep
    def defer(self, q: int, position: int, cache, keys, block):
        if self.pending is not None:
            raise RuntimeError("an attention is already waiting for its route")
        self.pending = (q, position, cache, keys, block)

    def after(self, fn):
        self.checks.append(fn)

    # ---- the hooks
    def install(self):
        if self._route_launch is not None:
            raise RuntimeError("attention_route is already installed")
        self.step.deferred = self
        original = self._route_launch = self.one.launch

        def launch(layer, attention_hidden, injection, rin=None):
            if self.pending is None:  # a GDN layer, or today's attention on a comparison branch
                if self.union is not None and self.union.heads is not None and self.union.h is not None:
                    return self.route_only(layer, attention_hidden, injection, rin)
                return original(layer, attention_hidden, injection, rin)
            return self.launch(layer, attention_hidden, injection, rin)

        self.one.launch = launch

    def uninstall(self):
        self.step.deferred = None
        self.one.launch, self._route_launch = self._route_launch, None

    # ---- a route alone, on layer_route's program
    def route_only(self, layer: int, attention_hidden, injection, rin):
        """The layer's route launch when its attention ran as today's programs (a comparison branch, or the tokens before the
        launches take over): OneShot's own launch, built as layer_route's program (``Union.program(route_only=True)``), so that
        the program stays the layers' one and the helper cores, which run only there, take their units."""

        one, i = self.one, self.union.i
        r = one.pieces(layer, attention_hidden, injection, rin, one.residual, ids=i.route, force_ring=True, uniform="all",
                       early_gu=getattr(self.union, "early_gu", False))
        program = self.union.program(r, route_only=True)
        t = one.t[layer]
        topology = one.residual.tensor_topology()
        ttnn.generic_op([t["f"], t["gamma"], t["w"], one.hub_t, one.act_t, attention_hidden, one.residual if injection is None else injection,
                         one.residual if rin is None else rin, one.block, one.proj, one.residual], program)
        one.residual.update_tensor_topology(topology)  # the op imputes its output's topology from all its inputs
        one.launches += 1
        self.route_only_launches = getattr(self, "route_only_launches", 0) + 1
        return one.residual

    # ---- the fused launch
    def launch(self, layer: int, attention_hidden, injection, rin):
        (q, position, cache, keys, block), self.pending = self.pending, None
        one, step, i = self.one, self.step, self.ids
        if attention_hidden is not step.out:
            raise RuntimeError("the route's input is not the attention's output tensor")
        a = step.pieces(q, position, cache, keys, block, ids=i.attention, sem0=i.attention_sem0, ring=i.ring, handoff=(i.handoff, *one.geo.ctrl_noc))
        r = one.pieces(layer, attention_hidden, injection, rin, one.residual, ids=i.route, force_ring=True, input_sem=i.handoff,
                       **({"uniform": "all", "early_gu": getattr(self.union, "early_gu", False)} if self.union else {}))
        if self.out_relay:
            if not self.union:
                raise RuntimeError("--qsa-out-relay is the one program's (the hubs' PD_QSA_OUT_RELAY)")
            attn_in_place(r)
        program = self.union.program(r, a=a) if self.union else op.program(a, r, i, hold=self.hold, **self.hubs)
        t = one.t[layer]
        route_io = [t["f"], t["gamma"], t["w"], one.hub_t, one.act_t, attention_hidden, one.residual if injection is None else injection,
                    one.residual if rin is None else rin, one.block, *([one.proj] if t["kind"][1] or self.union else [])]
        topology = one.residual.tensor_topology()
        ttnn.generic_op(route_io + a.tensors + [one.residual], program)
        # the op imputes its output's topology from all its inputs, the QSA cache's pair grouping among them (section 23's first
        # failed start): the residual keeps the one the route launches give it
        one.residual.update_tensor_topology(topology)
        one.launches += 1
        step.launches += 1
        self.launches += 1
        checks, self.checks = self.checks, []
        for fn in checks:
            fn()
        return one.residual
