"""P_R's lead launch at R rows (b1/ROWS_PROGRAM.md 5.9): the route's tail alone on R rows, for a GDN layer whose launch before
runs no tail (layers 0 and 1, after the embedding and the PLE; persistent/lead.py is the one-row form).

Each route hub r reads row r's residual into its L1, runs the tail's GR read on it and gathers the layer's GDN projection.  The
block input goes to row r of the block tensor, the injection stays in hub r's L1 and the projection row goes to row r of
OneShot.proj, as a tail step at R rows leaves them.  So the layer's own launch at R rows takes its residual and injection from
hub r's L1 (OneShot.pieces with neither tensor) and its projection from OneShot.proj.

The launch is gdn_rows' launch at R rows (with rows_program/union.py's streamers) on the route parts of
``OneShot.pieces(lead=True)``, one a row: the hubs' LEAD_TAIL step, the streamers' lead bit and an ids phase of 0 (no expert
stream).  Three things make it a launch of P_R's one program (rows_program/one.py's ``merge_all``):

  * the route hubs take the GDN launch's compile-time arguments (``hub_as``), as P_R's QSA launch does: a lead step's own
    defines lack GDN_OUT, which would change the hubs' tensor accessors;
  * the head cores run idle (``idle_heads``): word 0 of layer_route_head_kernel.cpp is 0 and the words after it are zeros;
  * the streamer, hub and fabric kernels are built as the GDN launch's are (``merge_all`` refuses a kernel built two ways).

The launch's tensors are the lead weights (``OneShot.load_lead``: the layer's attention pair and fused projection in a strip of
``lead_plan``), the hub range, the activation region, OneShot.proj, then each row's residual and block row."""

from __future__ import annotations

import contextlib
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import one as rone

HEAD = Path(rop.HEAD_KERNEL).name
NO_EXPERTS = 0x8000  # the streamer writer's index of the ten experts' outputs in a lead launch: past every output (and + 10)


def row_hub_args(dm: list[int], trisc: list[int], row: int, *, act: int, gated: int, rects, hub_noc, fab_noc, hub0_noc, union: int):
    """gdn_rows' row hub arguments (``row_hub_args``) for a lead step (LEAD_TAIL): row ``row``'s activation region, the
    multicast's loopback for the rectangle holding it and the row's arguments (row, the fabric core's NoC x y, hub 0's, the
    union) in place of the fabric connection's.  A lead step reads no gated tile (``gated`` is unused), and no row holds the
    streamers for the heads' reads: gdn_rows' hub defines give every step the reads hold's flag, which in a lead launch would
    wait for heads that are idle, so it is cleared on every row (as gdn_rows clears it on rows 1 .. R - 1)."""

    hop, fl = rop.hop, rop.fl
    dm, trisc = list(dm), list(trisc)
    n_rects = dm[12]
    if n_rects != len(rects):
        raise RuntimeError("the hub's arguments are not today's rectangles")
    xa = 13 + 6 * n_rects
    if len(dm) != xa + hop.STEP_ARGS:
        raise RuntimeError("one step a launch")
    flags = dm[xa + hop.A_FLAGS]
    if not flags & hop.F_LEAD or flags & hop.F_OUT:
        raise RuntimeError(f"a lead row's hub runs a LEAD_TAIL step, without the output projection (flags {flags:#x})")
    dm[xa + hop.A_FLAGS] = flags & ~hop.F_READS
    dm[xa + hop.A_READS] = 0
    trisc[3] &= ~hop.F_READS
    dm[3] = act + row * fl.ACT_BYTES  # row r's activation region (its GO word too)
    for k, (x0, _y0, x1, _y1, dests, _loop) in enumerate(rects):
        if dm[13 + 6 * k + 4] != dests:
            raise RuntimeError("the hub's arguments are not today's rectangles")
        dm[13 + 6 * k + 5] = int(x0 <= hub_noc[0] <= x1)
    return dm + [row, *fab_noc, *hub0_noc, union], trisc


def streamer_rt(r, rank: int, rows: int, union: int, hubs, noc) -> dict:
    """gdn_rows' streamer runtime args at R rows (``_streamer_rt``) for a lead launch, which has no experts' outputs: the
    writer's index of the ten experts' outputs is NO_EXPERTS, which no output reaches (route_streamer.hpp's run_rows)."""

    rk = r.ranks[rank]
    reader = []
    for c, args in rk.reader:
        a = [int(v) for v in args]
        a[4] = union
        reader.append((c, a))
    writer = []
    for c, args in rk.writer:
        a = [int(v) for v in args]
        writer.append((c, a[:5] + [union, NO_EXPERTS] + [v for hub in hubs[1:] for v in noc[tuple(hub)]] + a[5:]))
    return {"ncrisc": reader, "brisc": writer, "trisc": [(c, [int(v) for v in a]) for c, a in rk.compute]}


@contextlib.contextmanager
def hub_as(hub):
    """While open, gdn_rows builds a lead launch: the route hub blocks it builds (``gdn_rows.hub_blocks``, one a row) take
    ``hub``'s compile-time arguments (its named and positional arguments and its configuration), each row keeping its own runtime
    arguments (the kept defines must already be ``hub``'s); and its check of each route part against the heads
    (gdn_route.check: an output projection first, the wait for the heads) passes over the lead's parts (``parts``), which have
    neither, and its streamer and row hub arguments for them are ``streamer_rt``'s (no experts' outputs) and ``row_hub_args``'s
    (no gated tile, no reads hold).  gdn_rows' own checks of the
    rows, the hubs and the cores still hold."""

    plain = rop.hub_blocks
    plain_check = rop.gop.check
    plain_rt = rop._streamer_rt
    plain_rha = rop.row_hub_args

    def rha(dm, trisc, row, **kw):
        lead = dm[13 + 6 * dm[12] + rop.hop.A_FLAGS] & rop.hop.F_LEAD
        return (row_hub_args if lead else plain_rha)(dm, trisc, row, **kw)

    def rt(r, rank, rows, union, hubs, noc):
        return streamer_rt(r, rank, rows, union, hubs, noc) if getattr(r, "lead_part", False) else plain_rt(r, rank, rows, union, hubs, noc)

    def check(g, r, i):
        if not getattr(r, "lead_part", False):
            plain_check(g, r, i)

    def as_hub(parts, defines, rows):
        hs = plain(parts, defines, rows)
        for h in hs:
            if list(h.defines) != list(hub.defines):
                raise RuntimeError("the lead launch's route hub defines are not the GDN launch's: "
                                   f"{sorted(set(map(tuple, h.defines)) ^ set(map(tuple, hub.defines)))}")
            h.named, h.positional, h.config = hub.named, hub.positional, hub.config
        return hs

    rop.hub_blocks, rop.gop.check, rop._streamer_rt, rop.row_hub_args = as_hub, check, rt, rha
    try:
        yield
    finally:
        rop.hub_blocks, rop.gop.check, rop._streamer_rt, rop.row_hub_args = plain, plain_check, plain_rt, plain_rha


def parts(one, layer: int, rins: list, blocks: list, ids=None) -> list:
    """The lead launch's route parts, one a row: row r reads its residual from ``rins[r]`` and writes its block to ``blocks[r]``
    (a tensor or a row of one, with ``buffer_address``)."""

    if one.proj is None or layer not in one.lead_t:
        raise RuntimeError(f"layer {layer}: a lead launch needs OneShot.proj and the layer's lead weights (OneShot.load_lead)")
    out = []
    for rin, block in zip(rins, blocks, strict=True):
        one.block = block
        p = one.pieces(layer, block, None, rin, None, lead=True, uniform="all", force_ring=True, ids=ids)
        p.lead_part = True  # hub_as's check passes over it
        out.append(p)
    return out


def idle_heads(mesh: ttnn.MeshProgramDescriptor) -> ttnn.MeshProgramDescriptor:
    """``mesh`` with every head core's runtime arguments zeros (layer_route_head_kernel.cpp returns on word 0 = 0), each core's
    count kept; the head kernels must be there, one a RISC."""

    out = ttnn.MeshProgramDescriptor()
    for r, pd in list(mesh):
        p = rone.own(pd)
        n = 0
        for i in range(len(p.kernels)):
            kd = p.kernels[i]
            if Path(str(kd.kernel_source)).name == HEAD:
                for c in rone.cores(kd.core_ranges):
                    rone.set_args(kd, c, [0] * len(rone.args(kd, c)))
                n += 1
        if n != 3:
            raise RuntimeError(f"the lead launch's heads: {n} kernels, not one a RISC")
        out[r] = p
    return out


def tensors(one, layer: int, ts: list) -> list:
    """The lead launch's tensors: the lead weights, the hub range, the activation region and OneShot.proj, then ``ts``."""

    t = one.lead_t[layer]
    return [t["f"], t["gamma"], t["w"], one.hub_t, one.act_t, one.proj, *ts]
