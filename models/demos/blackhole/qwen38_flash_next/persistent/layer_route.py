# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Flash-Next's schedule for the layer_route op (``b1/fused_ops/layer_route``): every decoder layer's launch as one program, so
that the kernels' binaries stay in the workers' kernel-config ring from one layer to the next (NOTES 27, the launch ring).

The two fused launches stay as they are scheduled today (gdn_route.GdnRoute for a GDN layer, attention_route.AttentionRoute
for a QSA layer): this module only has both build their route's parts in the layout every kind shares and hand them to one
``Union`` instead of their own ops.  The QSA side's template is built here, before the first launch, from every QSA layer's parts
(only their buffers, compile-time arguments and argument counts are used); the GDN side's comes from the first GDN launch."""

from __future__ import annotations

import contextlib

from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.layer_route import op


class LayerRoute:
    def __init__(self, one, step, gdn, attention, split_links: bool = False):
        """``gdn``: the installed gdn_route.GdnRoute; ``attention``: the installed attention_route.AttentionRoute."""

        if gdn.pairing or gdn.first:
            raise ValueError("layer_route runs one layer a launch (no gdn_route pairs)")
        if not gdn.hubs.get("hub_blocks") or not attention.hubs.get("hub_blocks"):
            raise ValueError("layer_route runs the hubs' blocks (--hub-blocks)")
        self.one, self.step, self.gdn, self.attention = one, step, gdn, attention
        self.split_links = split_links
        self.union = None
        self.union_maxsub, self.templates = None, None  # the draft layer's program (draft_union), built the first time it is used

    def install(self):
        one, step = self.one, self.step
        i = op.ids()
        templates = []
        for q in range(len(step.layers)):
            for position in (64, 65, 66, 67):  # the argument counts of every position class (the rows' ring slot moves with it)
                templates.append(step.pieces(q, position, one.block, one.block, one.block, ids=i.attention, sem0=i.attention_sem0, ring=i.ring,
                                             handoff=(i.handoff, *one.geo.ctrl_noc)))
        self.templates = templates
        self.union = op.Union(templates, hold=self.gdn.hold, attention_hold=self.attention.hold, out_hub=self.gdn.out_hub,
                              split_links=self.split_links)
        self.gdn.union = self.attention.union = self.union
        return self

    def uninstall(self):
        self.gdn.union = self.attention.union = None

    MAXSUB = (("PD_QSA_MAXSUB", "1"),)

    def draft_union(self):
        """The draft layer's program: the same templates, ids and (copied) relay as the backbone's ``Union``, the QSA side's kernels built with PD_QSA_MAXSUB (the
        attention subtracts each head's maximum score: qsa_maxsub.py), the GDN heads and the route hub taken from the backbone's.  A program of its own: the
        backbone's binaries are not touched."""

        if self.union_maxsub is None:
            u = self.union
            self.union_maxsub = op.Union(self.templates, hold=self.gdn.hold, attention_hold=self.attention.hold, out_hub=self.gdn.out_hub,
                                         split_links=self.split_links, qsa_defines=self.MAXSUB, donor=u)
            self.union_maxsub.relay = list(u.relay)
        return self.union_maxsub

    @contextlib.contextmanager
    def draft(self):
        """Launches inside this block take the draft layer's program."""

        saved = (self.gdn.union, self.attention.union)
        self.gdn.union = self.attention.union = self.draft_union()
        try:
            yield
        finally:
            self.gdn.union, self.attention.union = saved
