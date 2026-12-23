# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Flash-Next's schedule for the fused gdn_route launch (``b1/fused_ops/gdn_route``): a GDN layer's step (today's ``gdn_step``
program) runs in the same launch as the layer's route, instead of in a program of its own before it.

Today's GDN layer calls its step between the projection and the output projection (``ttnn/gdn.py`` ``forward_decode``); with the
harness's hooks the projection is the launch before's and the output projection is the route launch's.  With this installed the
step only records its arguments (``defer``) and hands back the gated tensor it will write, and the layer's route launch
(``oneshot.OneShot.launch``) becomes the fused launch.  QSA layers are left as they are (attention_route, or their own launch).

``gdn_pieces`` describes gdn_step's one-row program on head cores of our choosing, as parts for the op; the op does the rest.

``pairs``: two GDN layers that are each followed by a GDN layer ((4, 5), (8, 9), ..., (44, 45)) run as one launch of two steps.
The first layer's launch is held back (it hands back the residual tensor, written later), and the second layer's launch runs
both; nothing reads the residual between them, since the next layer's GR read and projection run in the launch before.  The
first step also writes its residual to ``early``, for a caller that observes every layer (``observe_late``)."""

from __future__ import annotations

import types

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_route import op
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp


def head_cores(geo, avoid=()) -> list[tuple[int, int]]:
    """Twelve idle cores in one rectangle (one kernel group), none of them in ``avoid`` (another block's cores)."""

    return builder.rectangle([c for c in geo.idle if c not in set(map(tuple, avoid))], gs.HEADS)


def head_groups(geo, split: int, avoid=()) -> list[list[tuple[int, int]]]:
    """The head split's cores: twelve groups of ``split`` idle cores (none in ``avoid``), each one NoC rectangle; group h is
    value head h, its first core the sender (gdn_step.head_groups on the idle cells only)."""

    allowed = set(map(tuple, geo.idle)) - set(map(tuple, avoid))
    gx, gy = geo.grid
    xs = [geo.noc[(x, 0)][0] for x in range(gx)]
    ys = [geo.noc[(0, y)][1] for y in range(gy)]

    def accepts(x0, x1, y0, y1):
        cells = all((x, y) in allowed for x in range(x0, x1 + 1) for y in range(y0, y1 + 1))
        return cells and xs[x0 : x1 + 1] == list(range(xs[x0], xs[x0] + x1 - x0 + 1)) and ys[y0 : y1 + 1] == list(
            range(ys[y0], ys[y0] + y1 - y0 + 1))

    try:
        return gs.head_groups(split, gx, gy, accepts)
    except RuntimeError:
        pass
    # the greedy fill can miss: across the NoC's gap (logical columns 6 and 7 on this grid) no rectangle may span, and
    # twelve 4-core rectangles fit the idle cells only when packed with care.  An exact search over the candidate rectangles,
    # each group's cores in gdn_step.head_groups' order (column by column).
    shapes = [(split, 1)] + [(r, split // r) for r in range(split - 1, 0, -1) if split % r == 0]
    cands = []
    for r, c in shapes:
        for x in range(gx - c + 1):
            for y in range(gy - r + 1):
                if accepts(x, x + c - 1, y, y + r - 1):
                    cands.append([(x + dx, y + dy) for dx in range(c) for dy in range(r)])
    chosen = []

    def search(used, start):
        if len(chosen) == gs.HEADS:
            return True
        for k in range(start, len(cands)):
            if not used.intersection(cands[k]):
                chosen.append(cands[k])
                if search(used.union(cands[k]), k + 1):
                    return True
                chosen.pop()
        return False

    if not search(frozenset(), 0):
        raise RuntimeError(f"no twelve rectangles of {split} idle cores for the head split")
    return sorted(chosen)


def gdn_pieces(projected, older, newest, taps, constants, norm, recurrent, out, cores, i, *, split: int = 1, groups=None,
               noc=None, row_sfpu: int = 0, packed: bool = False, row_ops: bool = False,
               packed_taps: bool = False, gates_first: bool = False, out_hub: bool = False, fast_reads: bool = False,
               norms_paired: bool = False, norms_rne: bool = False, rec_merged: bool = False) -> types.SimpleNamespace:
    """gdn_step.run's program at one row, as the op's parts: value head h on ``cores[h]``, buffers from ``i.gdn_cb0`` and the two
    semaphores from ``i.gdn_sem0``.  The runtime and compile-time args are gdn_step's, so the GdnHead block computes what
    gdn_step computes on the same tensors.  ``split`` = X > 1: value head h on ``groups[h]`` (X cores, ``head_groups``; ``noc`` the
    NoC map), as gdn_step.run(split=X) places it; ``cores`` is then the groups' cores in order."""

    rows = fp.rows_of(projected)
    if rows != 1:
        raise ValueError(f"gdn_pieces runs one row a step (got {rows}); the MTP verify rows are gdn_rows_pieces")
    if fp.tile_width_of(projected) != gs.PROJECTION_WIDTH:
        raise ValueError(f"gdn_step projection width must be {gs.PROJECTION_WIDTH}, got {projected.shape[-1]}")
    if tuple(recurrent.shape) != (rows, gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM) or recurrent.dtype != gs.FP32:
        raise ValueError(f"gdn_step state must be [1, {gs.HEADS}, {gs.HEAD_DIM}, {gs.HEAD_DIM}] fp32, got {recurrent.shape} {recurrent.dtype}")
    if len(older) != 3 or len(taps) != 4 or len(cores) != gs.HEADS * split:
        raise ValueError(f"gdn_route takes three older ring slots, four taps and {gs.HEADS * split} head cores")
    if packed_taps and not packed:
        raise ValueError("the pre-packed taps need the packed conv")
    tap_args = (gs.packed_taps_tensor(taps), *taps[1:]) if packed_taps else tuple(taps)  # the reader reads only the first when packed
    if norms_rne and not (norms_paired and row_ops):
        raise ValueError("the norms' roundings in DST need the paired norms and the row-only steps")
    if fast_reads:
        if not packed:
            raise ValueError("the fast reads need the packed conv")
        gs.fast_reads_check([*older, *([] if packed_taps else taps)])
    reader_ct = [rows]
    for tensor in (projected, *older, *tap_args, constants, norm, recurrent, newest):
        reader_ct.extend(fp.accessor_args(tensor))
    addrs = [projected.buffer_address(), *(t.buffer_address() for t in older), *(t.buffer_address() for t in tap_args), constants.buffer_address(),
             norm.buffer_address(), recurrent.buffer_address(), newest.buffer_address()]
    writer_ct = [rows, *fp.accessor_args(recurrent), *fp.accessor_args(out)]
    if split == 1:
        coords = [ttnn.CoreCoord(x, y) for x, y in cores]
        # gdn_step at one row: one item a core (lane 0, the core's head, it writes the newest ring slot), no head groups
        reader = [(c, [*addrs, 1, *[0] * 8, 0, h, 1]) for h, c in enumerate(coords)]
        writer = [(c, [recurrent.buffer_address(), out.buffer_address(), *[0] * (3 * out_hub), 1, 0, h]) for h, c in enumerate(coords)]
        compute = [(c, [1]) for c in coords]
        core_set = builder.core_set(cores)
    else:
        work, core_set = gs.split_placement(groups, noc)
        if [(w[0].x, w[0].y) for w in work] != [tuple(c) for c in cores]:
            raise ValueError("gdn_route's head cores are not the head groups' cores in order")
        coords = [w[0] for w in work]
        reader = [(c, [*addrs, 1, *group, *(v for item in items for v in item)]) for c, items, group, _ in work]
        writer = [(c, [recurrent.buffer_address(), out.buffer_address(), *[0] * (3 * out_hub), 1, *gs.split_args(split, items, gather)[0]])
                  for c, items, _, gather in work]
        compute = [(c, [1, *gs.split_args(split, items, gather)[1]]) for c, items, _, gather in work]
    cb0 = i.gdn_cb0
    cbs = [fp.cb_descriptor(cb0 + index, dtype, fp.TILE_BYTES[dtype], pages, core_set) for index, dtype, pages in gs.split_cbs(split, packed, norms_paired)]
    cbs.append(ttnn.CBDescriptor(  # the new state: read back by the compute (SNEW) and drained by the writer (OUTS), one allocation
        total_size=gs.STATE_TILES // split * fp.TILE_BYTES[gs.FP32], core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb0 + gs.CB_SNEW, data_format=gs.FP32, page_size=fp.TILE_BYTES[gs.FP32]),
                            ttnn.CBFormatDescriptor(buffer_index=cb0 + gs.CB_OUTS, data_format=gs.FP32, page_size=fp.TILE_BYTES[gs.FP32])]))
    config = builder.compute_config(ttnn.MathFidelity.HiFi4, fp32_dest=True, unpack_fp32=[cb0 + c for c in gs.FP32_COPY_CBS])
    return types.SimpleNamespace(cores=coords, core_set=core_set, reader=reader, writer=writer, compute=compute, reader_ct=reader_ct,
                                 writer_ct=writer_ct, cbs=cbs, compute_config=config, cb0=cb0, sem0=i.gdn_sem0, split=split,
                                 defines=gs.with_early([("INP_FLOAT32", "1")] + ([("GDN_SPLIT", str(split))] if split > 1 else [])
                                 + gs.row_sfpu_defines(row_sfpu) + gs.packed_defines(packed) + gs.row_ops_defines(row_ops, row_sfpu)
                                 + gs.packed_taps_defines(packed_taps) + gs.gates_first_defines(gates_first) + gs.out_hub_defines(out_hub)
                                 + gs.fast_reads_defines(fast_reads) + gs.norms_paired_defines(norms_paired) + gs.norms_rne_defines(norms_rne)
                                 + gs.rec_merged_defines(rec_merged)),
                                 out_hub=out_hub,  # writer args 2-4 are placeholders: the hub's NoC x, y and slot, filled per chip (op.program)
                                 tensors=[projected, *older, *taps, *tap_args[:1] * bool(packed_taps), constants, norm, recurrent, newest, out])


def gdn_rows_pieces(projected, history, taps, constants, norm, recurrent, prefix, out, cores, i, *, split: int = 4, groups=None,
                    noc=None) -> types.SimpleNamespace:
    """gdn_rows_scan.run's program as the op's parts (the GdnRowsHead block, define GDN_ROWS): the MTP verify rows of one GDN
    layer, R = ``prefix.shape[0]`` sequential rows of ``projected``, prefix slot a = the state after a + 1 rows, ``recurrent`` read
    only (the commit is GdnCommit's).  ``split`` 1: value head h on ``cores[h]`` (a whole head an item, 4 state column tiles);
    4: head h's column block vb on ``groups[h][vb]`` (``head_groups``), the four exchanging their o rows through L1 on semaphore
    ``i.gdn_sem0`` (``noc`` the NoC map).  ``cores``: the items' cores in order.  The returned ``split`` stays 1, so head_part
    adds no gather semaphore; ``rows_split`` is the column split."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_scan as grs

    rows = int(prefix.shape[0])
    if not 2 <= rows <= grs.MAX_ROWS:
        raise ValueError(f"gdn_rows_pieces runs 2..{grs.MAX_ROWS} rows (got {rows}); one row is gdn_pieces")
    if split not in (1, 4):
        raise ValueError(f"gdn_rows_scan splits a head 1 or 4 ways, got {split}")
    if fp.tile_width_of(projected) != gs.PROJECTION_WIDTH:
        raise ValueError(f"gdn_step projection width must be {gs.PROJECTION_WIDTH}, got {projected.shape[-1]}")
    if tuple(recurrent.shape) != (1, gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM) or recurrent.dtype != gs.FP32:
        raise ValueError(f"the state must be [1, {gs.HEADS}, {gs.HEAD_DIM}, {gs.HEAD_DIM}] fp32, got {recurrent.shape} {recurrent.dtype}")
    if tuple(prefix.shape) != (rows, gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM) or prefix.dtype != gs.FP32:
        raise ValueError(f"the prefix states must be [rows, {gs.HEADS}, {gs.HEAD_DIM}, {gs.HEAD_DIM}] fp32, got {prefix.shape}")
    if len(taps) != 4 or len(cores) != gs.HEADS * split:
        raise ValueError(f"gdn_rows_pieces takes four taps and {gs.HEADS * split} head cores")
    vbt = grs.HT // split
    if split == 1:
        placed = [((h, 0), tuple(cores[h])) for h in range(gs.HEADS)]
    else:
        if groups is None or noc is None or [tuple(c) for grp in groups for c in grp] != [tuple(c) for c in cores]:
            raise ValueError("gdn_rows_pieces at split 4 takes the head groups (cores in their order) and the NoC map")
        placed = [((h, vb), tuple(groups[h][vb])) for h in range(gs.HEADS) for vb in range(split)]
    core_of = dict(placed)
    reader_ct = [rows, vbt]
    for tensor in (projected, history, *taps, constants, norm, recurrent):
        reader_ct.extend(fp.accessor_args(tensor))
    addrs = [projected.buffer_address(), history.buffer_address(), *(t.buffer_address() for t in taps), constants.buffer_address(),
             norm.buffer_address(), recurrent.buffer_address()]
    writer_ct = [rows, vbt, *fp.accessor_args(prefix), *fp.accessor_args(out)]
    coords = [ttnn.CoreCoord(x, y) for _, (x, y) in placed]
    reader = [(c, [*addrs, 1, h, vb]) for c, ((h, vb), _) in zip(coords, placed)]
    writer = []
    for c, ((h, vb), _) in zip(coords, placed):
        peers = [v for other in range(split) if other != vb for v in noc[core_of[(h, other)]]] if split > 1 else []
        writer.append((c, [prefix.buffer_address(), out.buffer_address(), 1, h, vb, *peers]))
    compute = [(c, [1]) for c in coords]
    core_set = builder.core_set([xy for _, xy in placed])
    cb0 = i.gdn_cb0
    cbs = [fp.cb_descriptor(cb0 + index, dtype, fp.TILE_BYTES[dtype], pages, core_set) for index, dtype, pages in grs.cb_table(rows, vbt)]
    cbs.append(ttnn.CBDescriptor(  # the carried state (compute, SNEWC) and the prefix state to the writer (OUTS): one allocation
        total_size=2 * grs.HT * vbt * fp.TILE_BYTES[gs.FP32], core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb0 + grs.CB_SNEWC, data_format=gs.FP32, page_size=fp.TILE_BYTES[gs.FP32]),
                            ttnn.CBFormatDescriptor(buffer_index=cb0 + grs.CB_OUTS, data_format=gs.FP32, page_size=fp.TILE_BYTES[gs.FP32])]))
    config = builder.compute_config(ttnn.MathFidelity.HiFi4, fp32_dest=True, unpack_fp32=[cb0 + c for c in grs.FP32_COPY_CBS])
    return types.SimpleNamespace(cores=coords, core_set=core_set, reader=reader, writer=writer, compute=compute, reader_ct=reader_ct,
                                 writer_ct=writer_ct, compute_ct=[rows, vbt], cbs=cbs, compute_config=config, cb0=cb0, sem0=i.gdn_sem0,
                                 split=1, rows_split=split, rows=rows, defines=[("INP_FLOAT32", "1"), ("GDN_ROWS", str(rows))],
                                 tensors=[projected, history, *taps, constants, norm, recurrent, prefix, out])


def run_pieces(parts) -> types.SimpleNamespace:
    """Several layers' ``gdn_pieces`` as one block of steps: the same cores, buffers and compile-time args, each RISC's runtime
    args one block a step (``strides``)."""

    first = parts[0]
    for g in parts[1:]:
        if g.reader_ct != first.reader_ct or g.writer_ct != first.writer_ct or [c for c, _ in g.reader] != [c for c, _ in first.reader]:
            raise RuntimeError("the layers of one gdn_route launch differ in their compile-time args or cores")
    merged = {}
    strides = {}
    for risc in ("reader", "writer", "compute"):
        lists = [getattr(g, risc) for g in parts]
        lengths = {len(args) for rows in lists for _, args in rows}
        if len(lengths) != 1:
            raise RuntimeError(f"the GDN step's {risc} args differ in length from core to core")
        strides[{"reader": "ncrisc", "writer": "brisc", "compute": "trisc"}[risc]] = lengths.pop()
        merged[risc] = [(c, [v for rows in lists for v in rows[k][1]]) for k, (c, _) in enumerate(lists[0])]
    return types.SimpleNamespace(**{**vars(first), **merged, "steps": len(parts), "strides": strides,
                                    "tensors": [t for g in parts for t in g.tensors]})


class GdnRoute:
    """``layers``: layer index -> its GDN module (``model.layers[l].attention``), the GDN layers whose route launch carries their
    output projection.  ``avoid``: cores another block of the same launches uses (the QSA hub's).  ``pairs``: run the pairs of
    layers that can share a launch as one (``first``: the pairs' first layers; ``pairing`` turns it off and on).  ``split`` = X > 1:
    each value head on X cores (the head split, NOTES.md section 25); not with ``pairs``."""

    def __init__(self, one, layers: dict, avoid=(), *, hold: str = "", pairs: bool = False, split: int = 1, row_sfpu: int = 0,
                 hubs: dict | None = None, packed: bool = False, row_ops: bool = False, packed_taps: bool = False,
                 gates_first: bool = False, out_hub: bool = False, fast_reads: bool = False, norms_paired: bool = False,
                 norms_rne: bool = False, rec_merged: bool = False, uniform: bool = False):
        self.one, self.layers, self.ids, self.hold, self.split = one, dict(layers), op.ids(), hold, split
        self.hubs = dict(hubs or {})  # op.program's hub_blocks, has and on (empty: today's hub kernels)
        self.row_sfpu = row_sfpu  # the heads' row-only SiLU: SFPU iterations a face, 0 for today's (NOTES 25b)
        self.packed = packed  # the heads' packed conv (NOTES 27)
        self.row_ops = row_ops  # the heads' row-only SFPU steps (NOTES 27)
        self.packed_taps = packed_taps  # the heads' taps pre-packed at load (NOTES 27)
        self.gates_first = gates_first  # the heads' gates before the conv (NOTES 27)
        self.out_hub = out_hub  # the heads' gated rows straight into the route hub's X3 slot (NOTES 27)
        self.uniform = uniform  # every GDN layer's launch one program (OneShot.pieces uniform; NOTES 27, the launch ring)
        self.union = None  # layer_route.LayerRoute's Union: every layer's launch one program (b1/fused_ops/layer_route)
        if uniform and pairs:
            raise ValueError("uniform: one GDN layer a launch (no pairs)")
        self.fast_reads = fast_reads  # the heads' conv reads issued statefully (NOTES 27)
        self.norms_paired = norms_paired  # the heads' two l2 norms interleaved step by step (NOTES 27)
        self.norms_rne = norms_rne  # and their bf16 roundings done in DST (NOTES 27)
        self.rec_merged = rec_merged  # the recurrence with fewer DST round trips (NOTES 27)
        if norms_rne and not (norms_paired and row_ops):
            raise ValueError("the norms' roundings in DST need the paired norms and the row-only steps")
        if fast_reads and not packed:
            raise ValueError("the fast reads need the packed conv")
        if out_hub and pairs:
            raise ValueError("the gated rows go to the hub's step-0 slot: one GDN layer a launch (no pairs)")
        if split > 1 and pairs:
            raise ValueError("the head split runs one GDN layer a launch (no pairs)")
        self.groups = head_groups(one.geo, split, avoid) if split > 1 else None
        self.cores = [c for grp in self.groups for c in grp] if split > 1 else head_cores(one.geo, avoid)
        self.pending, self.held, self.launches, self._installed = None, None, 0, None
        self.first, self.early, self.pairing = set(), None, pairs
        if pairs:
            full = (True, True, True)  # the next layer's GR read and projection, and its own output projection
            for index in sorted(self.layers):
                if (index - 1 not in self.first and index + 1 in self.layers and one.t[index]["kind"] == full and one.t[index]["tail"]
                        and one.t[index + 1]["kind"] == full and one.t[index + 1]["tail"]):
                    self.first.add(index)

    def install(self):
        if self._installed is not None:
            raise RuntimeError("gdn_route is already installed")
        one, route_launch = self.one, self.one.launch
        steps = {}
        for index, gdn in self.layers.items():
            steps[index] = gdn.__dict__.get("_step")
            gdn._step = self._deferring(index, gdn)

        def launch(layer, attention_hidden, injection, rin=None):
            if self.held is not None and self.held[0] + 1 != layer:
                raise RuntimeError(f"layer {self.held[0]}'s launch is held for layer {self.held[0] + 1}'s (now layer {layer}'s)")
            if self.pending is None or self.pending[0] != layer:
                if self.pending is not None:
                    raise RuntimeError(f"layer {self.pending[0]}'s GDN step is still waiting for its route (now layer {layer}'s)")
                return route_launch(layer, attention_hidden, injection, rin)
            if self.pairing and layer in self.first and injection is None and rin is None:
                self.held, self.pending = (layer, self.pending[1], attention_hidden), None  # runs with the next layer's
                one.protect.add(id(attention_hidden))  # the route hook frees its input after this returns: not this one yet
                return one.residual
            return self.launch(layer, attention_hidden, injection, rin)

        if self.first and self.early is None:
            self.early = ttnn.clone(one.residual, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        one.launch = launch
        self._installed = (route_launch, steps)

    def uninstall(self):
        if self.held is not None:
            raise RuntimeError(f"layer {self.held[0]}'s launch is still held")
        route_launch, steps = self._installed
        self.one.launch = route_launch
        for index, gdn in self.layers.items():
            if steps[index] is None:
                gdn.__dict__.pop("_step", None)
            else:
                gdn._step = steps[index]
        self._installed = None

    def _deferring(self, index, gdn):
        """In place of gdn_step at the chain site (``gdn._step(gdn, projected, window, state)``): the gated tensor is allocated
        as gdn_step allocates it, and written by the fused launch."""

        def step(module, projected, window, state):
            if not gs.admits(module, projected, window, state):
                raise RuntimeError(f"layer {index}: gdn_step does not admit this call, so gdn_route cannot run it")
            if self.pending is not None:
                raise RuntimeError("a GDN step is already waiting for its route")
            rows = fp.rows_of(projected)
            out = fp.allocate((1, 1, rows, gs.VALUE_WIDTH), gs.BF16, ttnn.TILE_LAYOUT, module.mesh_device, module.out_proj_act_memory_config)
            self.pending = (index, (projected, list(window[:3]), window[3], module.weights.conv_taps, gs._constants(module), module.weights.norm,
                                    state.recurrent, out))
            return out

        return step

    def observe_late(self, index: int) -> bool:
        """For a caller that reads every layer's residual after its launch: True if layer ``index``'s launch is held (its
        residual is ``early`` once the next layer's launch has run)."""

        return self.held is not None and self.held[0] == index

    def launch(self, layer: int, gated, injection, rin):
        (index, args), self.pending = self.pending, None
        one, i = self.one, self.ids
        if gated is not args[-1]:
            raise RuntimeError("the route's input is not the gated tensor the GDN step allocated")
        steps = [(index, args, gated)]
        if self.held is not None:
            if injection is not None or rin is not None:
                raise RuntimeError(f"layer {layer} of a pair takes its residual from the hubs' L1 (got an injection or a residual)")
            held, self.held = self.held, None
            if held[2] is not held[1][-1]:
                raise RuntimeError("the held route's input is not the gated tensor its GDN step allocated")
            steps.insert(0, held)
        sp = {"split": self.split, "groups": self.groups, "noc": one.geo.noc, "row_sfpu": self.row_sfpu, "packed": self.packed,
              "row_ops": self.row_ops, "packed_taps": self.packed_taps, "gates_first": self.gates_first, "out_hub": self.out_hub,
              "fast_reads": self.fast_reads, "norms_paired": self.norms_paired, "norms_rne": self.norms_rne,
              "rec_merged": self.rec_merged}
        g = run_pieces([gdn_pieces(*a, self.cores, i, **sp) for _, a, _ in steps]) if len(steps) > 1 else gdn_pieces(*args, self.cores, i, **sp)
        start, (_, _, first_gated) = steps[0][0], steps[0]
        r = one.pieces(start, first_gated, injection if len(steps) == 1 else None, rin if len(steps) == 1 else None,
                       self.early if len(steps) > 1 else one.residual, input_sem=i.handoff, input_count=len(self.cores),
                       then=[(l, gt) for l, _, gt in steps[1:]],
                       attn_in_l1=self.out_hub, **({"uniform": "all", "ids": self.union.i.route, "force_ring": True,
                           "early_gu": getattr(self.union, "early_gu", False)} if self.union else {"uniform": self.uniform}))
        program = self.union.program(r, g=g) if self.union else op.program(g, r, i, hold=self.hold, **self.hubs)
        route_io = []
        for l, _, gt in steps:
            t = one.t[l]
            route_io += [t["f"], t["gamma"], t["w"], gt]
        route_io += [one.hub_t, one.act_t, one.residual if injection is None else injection, one.residual if rin is None else rin, one.block,
                     *([one.proj] if one.t[layer]["kind"][1] or self.uniform or self.union else []), *([self.early] if len(steps) > 1 else [])]
        topology = one.residual.tensor_topology()
        ttnn.generic_op(route_io + g.tensors + [one.residual], program)
        one.residual.update_tensor_topology(topology)  # the op imputes its output's topology from all its inputs
        if len(steps) > 1:  # the held layer's gated tensor, which its own route hook left
            one.protect.discard(id(steps[0][2]))
            ttnn.deallocate(steps[0][2])
        for _, a, _ in steps:
            projected = a[0]
            if one.proj is None or projected is not one.proj:  # gdn_step frees its projection; the launch-written one is kept
                ttnn.deallocate(projected)
        one.launches += 1
        self.launches += 1
        return one.residual
