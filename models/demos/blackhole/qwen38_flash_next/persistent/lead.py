# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Flash-Next's schedule for the lead launches (``full.py --lead-tail``).

Every layer's attention GR read and, before a GDN layer, its fused qkvzab projection run in the tail of the launch before it
(``--tail``, ``--proj``), except for layers 0 and 1: the embedding comes before layer 0 and the PLE between layers 0 and 1, so
the launch before them has nothing to read.  Without lead launches those two reads are eager programs (gr_fold's read, an all-gather, the
projection's matmul, a sharded-to-interleaved copy), about 130 us each in the step's profile.

A lead launch is the route launch's tail alone: RouteHub's F_LEAD step reads the residual into the hub's L1, runs the tail's GR
read on it and multicasts the block input for the projection; RouteStreamer's lead bit skips the experts and the shared down,
and an ids phase of 0 skips their weight stream.  The block input goes to ``OneShot.block``, the injection stays in the hub's L1
and the projection row goes to ``OneShot.proj``, exactly as a tail step leaves them, so the layer's own launch is unchanged: it
takes its residual and injection from the hub's L1 and its projection from ``OneShot.proj``.

It runs on layer_route's one program (``Union.program(lead=True)``), so the launch after it keeps the binaries loaded.  The
union learns the GDN heads' shape from its first GDN launch; a lead before any GDN launch (layer 0's, in the first step) runs
today's read and projection instead.  The tail read is the read every later layer already takes; its low bits differ
from the eager read's (the eager read rounds to BF16 at the chain's points, the hub's read keeps FP32 inside and rounds once at
each output), so a step with lead launches is not bit-equal to one without them.  They are on in the server's preset
(``serving.install.PRESETS["best"]``): the acceptance replay meets the same pins with them and writes the JSON record exactly.

The B1 blocks (route_hub.hpp, route_streamer.hpp) and the op (b1/fused_ops/layer_route) do not know which layers lead: this
module picks them, loads their weights (``OneShot.load_lead``) and installs the hooks."""

from __future__ import annotations

import types

import numpy as np

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent import bench
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh


def lead_layers(n_layers: int, tail: set, gdn: set) -> list[int]:
    """The layers that lead: a GDN layer whose launch before runs no tail (layer 0, and layer 1 after the PLE)."""

    return [l for l in range(n_layers) if l - 1 not in tail and l in gdn]


class LeadTail:
    def __init__(self, one, union, layers: dict):
        """``one``: the OneShot; ``union``: layer_route's ``Union``; ``layers``: index -> today's decoder layer (a GDN layer)."""

        if one.proj is None:
            raise ValueError("a lead launch writes the projection tensor (--proj)")
        self.one, self.union, self.layers = one, union, dict(layers)
        self.ran = {}  # index -> True when this step's read of that layer was the lead launch (its projection is in one.proj)
        self.launches = self.fallbacks = 0
        self._originals = {}

    def load(self):
        self.one.load_lead(sorted(self.layers))
        return self

    def install(self):
        for index, layer in self.layers.items():
            self._install(index, layer)
        return self

    def uninstall(self):
        for index, (layer, read, gather, project) in self._originals.items():
            layer.attention_gr.read = read
            layer.attention._all_gather_hidden, layer.attention._project = gather, project
        self._originals = {}

    def ready(self) -> bool:
        """The union has the GDN heads' and the route hub's shape (a GDN launch ran)."""

        return self.union.heads is not None and self.union.h is not None

    def launch(self, index: int, residual):
        one, union = self.one, self.union
        r = one.pieces(index, one.block, None, residual, None, lead=True, uniform="all", ids=union.i.route, force_ring=True)
        program = union.program(r, lead=True)
        t = one.lead_t[index]
        topology = one.residual.tensor_topology()
        ttnn.generic_op([t["f"], t["gamma"], t["w"], one.hub_t, one.act_t, residual, one.block, one.proj, one.residual], program)
        one.residual.update_tensor_topology(topology)  # the op imputes its output's topology from all its inputs
        one.launches += 1
        self.launches += 1

    def _install(self, index, layer):
        one, lead = self.one, self
        read0 = layer.attention_gr.read
        gdn = layer.attention
        gather0, project0 = gdn._all_gather_hidden, gdn._project
        self._originals[index] = (layer, read0, gather0, project0)

        def read(residual, checks=None):
            if not lead.ready():
                lead.ran[index] = False
                lead.fallbacks += 1
                return read0(residual) if checks is None else read0(residual, checks)
            lead.ran[index] = True
            lead.launch(index, residual)
            if one.read_checks is not None:  # untraced runs: today's read of the same residual, beside the lead's
                block, state = read0(residual)
                ttnn.synchronize_device(one.mesh)
                mine, todays = osh.download_sharded(one.block), osh.download_sharded(block)
                inj = ttnn.to_torch(ttnn.get_device_tensors(state.injection)[0]).float().reshape(-1)[:4].numpy()
                kept = one.peek(one.geo.device_ids[0], osh.HUB["INJA_OFF"], 16)
                one.read_checks.append({"lead": index, "block": bench.compare(mine, todays), "injection_max_abs": float(np.abs(kept - inj).max()),
                                        "injection_max": float(np.abs(inj).max())})
                ttnn.deallocate(block)
                ttnn.deallocate(state.injection)
            if residual is not one.residual:
                # today's route frees the residual it is handed unless it is the kept one; the lead's layer hands on the kept one
                # (its residual is in the hub's L1), so the one it was given is freed here
                ttnn.deallocate(residual)
            return one.block, types.SimpleNamespace(residual=one.residual, injection=None)

        def gather(hidden_sharded):
            if not lead.ran.get(index):
                return gather0(hidden_sharded)
            if one.read_checks is not None:
                full = gather0(hidden_sharded)
                todays = project0(full)
                ttnn.synchronize_device(one.mesh)
                flat = lambda t: np.concatenate([ttnn.to_torch(x).float().reshape(-1).numpy() for x in ttnn.get_device_tensors(t)])
                one.read_checks.append({"lead": index, "projection": bench.compare(flat(one.proj), flat(todays))})
                ttnn.deallocate(todays)
                if one.full_hidden is None:
                    return full  # today's output projection (run for the check) reads its placement and frees it
                ttnn.deallocate(full)
            return one.full_hidden  # None when the launch runs the output projection too: nothing reads it

        def project(full_hidden):
            return one.proj if lead.ran.get(index) else project0(full_hidden)

        layer.attention_gr.read = read
        gdn._all_gather_hidden = gather
        gdn._project = project
