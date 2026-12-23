# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""mtp_fuse (stage D2, wt/draft98-tmp/D2.md and D2B.md): the draft row's input fusion on the device.  Two forms are here.

``Fuse`` (the second half of this file) is the fused op: the two norms, the two projections and the broadcast sum as ONE program a chip, for one
row.  Five norm cores run the eager post-norm's LLK sequence with fp32 statistics (``kernels/mtp_norm_compute.cpp`` between gr_read's reader and
gr_fold's two-phase writer); the hub (``unified_kernels/mtp_fuse_hub.hpp``) exchanges their statistics tiles and their normalized rows along the
fabric line and feeds the forty streamers the five activation rows; a streamer (lm_head's reader and writer around
``unified_kernels/mtp_fuse_streamer.hpp``) sums fc_embedding's product of the embedding row and fc_hidden's product of each branch's row in one fp32
DST tile a branch.  ``Fuse.launch(..., norm_only=True)`` is the norms alone (no row exchange, no streamers).  Not built: the R-row form.

``FuseProj`` (the first half, kept for ``mtp_launch d2 --proj``) is the projection half alone: the draft row's two 2560 -> 640 (a chip) projections,
``fc_embedding`` and ``fc_hidden``, as ONE launch of the lm_head op's kernels with its several-outputs writer (``b1/fused_ops/lm_head``, the form
``persistent/ple_proj.py`` runs in the served build for the PLE's key and value).  No kernel of its own: the streamers and the hub are lm_head's.

A launch takes one normalized row (BF16 TILE [1, 1, 1, 2560], replicated) and writes both weights' products of it, each BF16 [1, 1, 1, 640] a chip
(hidden-sharded as the eager mixer's projections are): 20 output tiles a weight, each one streamer's whole product, the 80 K tiles summed straight
through in fp32 DST at the fidelity of the weight's format, packed to BF16.  A draft row needs five rows projected (the embedding's by
``fc_embedding``, the four branches' by ``fc_hidden``), so the whole fusion is not one launch of this form: the norms, the four-row activation and
the sum are the part of mtp_fuse that is not built (D2.md).  What this form answers on the chips (``mtp_launch d2``): whether lm_head's streamers
give the eager ``ttnn.linear``'s bits on these weights, and what a launch of the two projections costs.

The weights are DRAM width-sharded copies of the eager mixer's resident ``fc_embedding`` and ``fc_hidden`` (read back and uploaded once, in the
chips' column order; 2 x 3.3 MB a chip at BF16 beside the mixer's own).  The activation region is OneShot's (``act_t``), free between launches."""

from __future__ import annotations

import sys

IN, OUT = 2560, 640  # a chip: all 2,560 inputs, its 640 outputs
NAMES = ("fc_embedding", "fc_hidden")
# One tile a read, as the PLE's launch has it (its value weight is this shape: 3 tiles a bank, bank 6 holds 2, bank 7 none).  Two weights of 3 tiles a
# bank would otherwise be read in groups of 3, with a padded group on bank 6: a form no chip run has exercised with several outputs.
GROUP = 1


class FuseProj:
    def __init__(self, mesh, geo, act_t, fc_embedding, fc_hidden, copy=None, row=None):
        """``fc_embedding``, ``fc_hidden``: the mixer's resident weights ([1, 1, 2560, 640] a chip, sharded on dim 3).  ``copy`` and ``row``:
        ``ple_proj.sharded_copy`` and ``ple_proj.zero_row`` (a build on the mock hands tensors without data)."""

        if copy is None or row is None:
            from models.demos.blackhole.qwen38_flash_next.persistent import ple_proj

            copy, row = copy or ple_proj.sharded_copy, row or ple_proj.zero_row
        if act_t is None:
            raise RuntimeError("mtp_fuse's projections need a route launch's activation region (OneShot.act_t)")
        self.mesh, self.geo, self.act_t = mesh, geo, act_t
        self.weights = [copy(fc_embedding, mesh, IN, OUT), copy(fc_hidden, mesh, IN, OUT)]
        self.outputs = [row(mesh, OUT), row(mesh, OUT)]
        self.launches = 0

    def parts(self, normalized_row):
        from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
        from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import op

        return op.parts(self.mesh, self.geo, self.weights, normalized_row, mode="logits", outputs=self.outputs,
                        act=int(self.act_t.buffer_address()), go_off=fl.ACT["ACT_GO"], columns=(OUT, OUT), group=GROUP)

    def launch(self, normalized_row):
        """One launch: -> (the row's ``fc_embedding`` product, its ``fc_hidden`` product), the persistent output rows (rewritten every launch)."""

        import ttnn

        from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import op

        p = self.parts(normalized_row)
        ttnn.generic_op(p.tensors + [self.act_t], op.program(p))
        self.launches += 1
        return self.outputs[0], self.outputs[1]

    def close(self):
        import ttnn

        for t in self.weights + self.outputs:
            ttnn.deallocate(t)
        self.weights, self.outputs = [], []


def plan(bank_tiles: int = 3, k_tiles: int | None = None):
    """The lm_head plan of the two projections: two chunks of 20 output tiles a chip, ``bank_tiles`` a bank (3: today's one-reader layout at N = 640)."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import reference as ref

    return ref.plan(ref.chunks_of((OUT, OUT), [bank_tiles, bank_tiles]), group=GROUP, k_tiles=ref.K_TILES if k_tiles is None else k_tiles)


def build_mock() -> int:
    """The launch built on the mock cluster (nothing runs): the plan, the check, the program.  bin/offchip LANE py -m ...b1.fused_ops.mtp_fuse.op"""

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.persistent import bench
    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import op
    from models.demos.blackhole.qwen38_flash_next.ttnn import decode_matmul as dm
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    if not bench.MOCK:
        sys.exit("mtp_fuse.op builds on the mock cluster only (TT_METAL_MOCK_CLUSTER_DESC_PATH)")
    mesh = bench.open_mesh()
    try:
        geo = bench.geometry(mesh, fl.R)
        act_t = fl.sharded_l1(mesh, geo.streamers, fl.ACT_BYTES)
        ok = True
        for dtype in (ttnn.bfloat16, ttnn.bfloat8_b):
            weight = lambda t, m, k, n: fp.allocate([1, 1, k, n], dtype, ttnn.TILE_LAYOUT, m, dm.dram_sharded_weight_memory_config(m, k, n))  # noqa: E731
            f = FuseProj(mesh, geo, act_t, None, None, copy=weight, row=lambda m, n: fp.allocate([1, 1, 1, n], ttnn.bfloat16, ttnn.TILE_LAYOUT, m))
            hidden = fp.allocate([1, 1, 1, IN], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
            p = f.parts(hidden)
            used = op.check(p)
            try:
                f.launch(hidden)
                print(f"FUSEBUILD {dtype}: compiled; group {p.plan.group}, {p.plan.pages} output tiles a chip, shard widths {[op.shard_tiles(t) for t in f.weights]} tiles, "
                      f"groups a core {min(len(g) for *_, g in p.plan.cores())}..{max(len(g) for *_, g in p.plan.cores())}, streamer buffers {used['streamer']} B, "
                      f"hub buffers {used['hub']} B, fidelity {p.compute_config.math_fidelity}", flush=True)
            except Exception as e:  # noqa: BLE001
                ok = False
                print(f"FUSEBUILD {dtype}: FAILED {type(e).__name__}: {str(e)[:1500]}", flush=True)
        print(f"FUSEBUILD {'PASS' if ok else 'FAIL'}", flush=True)
        return 0 if ok else 1
    finally:
        bench.close_mesh(mesh)


if __name__ == "__main__":
    sys.exit(build_mock())


# ------------------------------------------------------------------------------------------------ the fused op (the norms, the two projections, the sum)

ROWS, BRANCHES, RING = 5, 4, 4  # activation rows (the embedding, the four branches), chips of the line
LOCAL_TILES, K_TILES = OUT // 32, IN // 32  # 20 tiles a chip a row, 80 K tiles
NORM_BLK = 4  # the eager post-norm's multiply block (find_max_divisor(Wt, 4))
EPS = 1.0e-6
NOTES_BYTES = 512  # the hub's notes: stamps and wait words (128 bytes), the two cross-chip counts
XS_STATS, XS_ROWS = 256, 320
STAMPS = ("start", "statistics in", "statistics sent", "peers' statistics in", "gates raised", "normalized rows in", "second round sent", "peers in",
          "streamers fed", "done")
WAITS = ("the norm cores' statistics tiles", "the peers' statistics tiles", "the norm cores' normalized rows", "the peers' rows (or counts)",
         "the streamers' DONE")
KDIR = __import__("pathlib").Path(__file__).resolve().parent / "kernels"
NORM_KERNEL, FUSE_HUB_KERNEL, FUSE_STREAMER_KERNEL = KDIR / "mtp_norm_compute.cpp", KDIR / "mtp_fuse_hub_kernel.cpp", KDIR / "mtp_fuse_streamer_kernel.cpp"
# Buffer indices.  The norm cores': 0 to 7 and 16 are the compute kernel's own (gr_read's norm), 20 to 22 its statistics phase's.  The rest are apart
# from them on every core, because three are shared: the two landing buffers (norm cores and hub: the norm cores' writer takes the address from its own
# copy) and the activation (every core of the program: the hub multicasts it to that address on the whole grid).
CB = {"x": 0, "stats": 1, "scaler": 2, "eps": 3, "gamma": 4, "var": 5, "recip": 6, "unit": 7, "out": 16, "sscaler": 20, "x2": 21, "sout": 22,
      "land_stats": 23, "land_norm": 8, "img": 24, "act": 25, "f": 26, "s_out": 27, "s_stage": 28}
SEM = {"done": 0, "stats": 1, "rows": 2, "nc": 3, "gate": 4, "hold": 5}
F_RING, F_DEPTH = 64, 7
L1_BUDGET = 816 * 1024  # as lm_head's: free for buffers on a core beside today's L1 tensors
OUT_PAGES = 8  # the streamers' output buffer, 1x32 tiles (four are packed while DST is held)
# The sum's rounding.  "once": the two projections accumulate in one fp32 sum a branch, cut to BF16 once (rms_rel 0.003 from the eager mixer).
# "eager": the eager mixer's three cuts: the streamers cut each projection to BF16 on its own (the projected embedding into ``projected``, a copy a
# branch, as the mixer's ttnn.repeat leaves it; the branches' projections into ``output``) and ``Fuse.sum`` adds the two with the mixer's ttnn.add.
FORMS = ("once", "eager")


def fuse_plan(bank_tiles: int = 3, banks: int = 8, readers: int = 5, tiles: int = LOCAL_TILES) -> list:
    """work[bank][reader] = (the core's output column tile, its column in the bank shard) or None: one output tile a core, the bank's real tiles on
    its first readers (a 640-wide weight at 3 tiles a bank: banks 0 to 5 three cores each, bank 6 two, bank 7 none)."""

    if bank_tiles * banks < tiles:
        raise ValueError(f"{banks} shards of {bank_tiles} tiles do not hold {tiles} column tiles")
    work = []
    for b in range(banks):
        real = max(0, min(bank_tiles, tiles - b * bank_tiles))
        if real > readers:
            raise ValueError(f"bank {b} holds {real} column tiles, more than its {readers} streamers")
        work.append([(b * bank_tiles + r, r) if r < real else None for r in range(readers)])
    return work


def streamer_args(plan, weights: tuple, output: int, width: int, hub_noc: tuple, projected: int | None = None) -> list:
    """The streamers' runtime arguments, [(bank, reader, NCRISC args, TRISC args, BRISC args)] in ``plan``'s order.  ``weights``: the buffer addresses
    of fc_embedding and fc_hidden; ``output``: the output tensor's; ``width``: a bank shard's tiles.

    NCRISC (LmHeadStreamer's reader): groups, bank, then two words a group: for each output tile fc_embedding's column tile, then fc_hidden's (the
    order MtpFuseStreamer's compute takes them in).  TRISC: the core's output tiles.  BRISC (LmHeadStreamer's several-outputs writer, one tile a
    group): groups (one a branch of each output tile, in the compute's packing order), a word unused, the hub's NoC x and y, two words unused, then two
    words a group: the output's address and its page (branch b's tile n is page 20 b + n) | 1 << 16 (one real tile).  With ``projected`` (the
    "eager" form: that tensor's address) an output tile is eight groups, in the compute's packing order: the projected embedding's four copies into
    ``projected``, then the four branches' projections into ``output``, at the same pages."""

    outs = [output] if projected is None else [projected, output]
    rows = []
    for b, bank in enumerate(plan):
        for r, work in enumerate(bank):
            mine = [work] if work is not None else []
            reader = [2 * len(mine), b, *[w for _, n0 in mine for a in weights for w in (a, n0 | width << 16)]]
            writer = [len(outs) * BRANCHES * len(mine), 0, *hub_noc, 0, 0,
                      *[w for n, _ in mine for o in outs for br in range(BRANCHES) for w in (o, (br * LOCAL_TILES + n) | 1 << 16)]]
            rows.append((b, r, reader, [len(mine)], writer))
    return rows


def norm_cores(geo, n: int = ROWS) -> list:
    """``n`` idle cores for the norms (neither a streamer nor the hub), a rectangle when one is free."""

    idle = [tuple(c) for c in geo.idle]
    if len(idle) < n:
        raise RuntimeError(f"{len(idle)} idle cores, the norms need {n}")
    try:
        from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder

        return builder.rectangle(idle, n)
    except RuntimeError:
        return idle[:n]


def bits(value: float) -> int:
    import struct

    return struct.unpack("<I", struct.pack("<f", value))[0]


def fuse_parts(mesh, geo, weights, scales, embedding, residual, gathered, normalized, output, *, notes: int, norm_only: bool = False, link: int = 0,
               eps: float = EPS, projected=None):
    """The op's parts (what ``fuse_program`` builds).  ``weights``: (fc_embedding, fc_hidden), DRAM width-sharded [1, 1, 2560, 640] a chip;
    ``scales``: (the embedding's, the residual's) norm scales 1 + w, FP32 TILE [1, 1, 1, 640] and [1, 4, 1, 640] a chip (one row a tile: the multiply
    broadcasts row 0); ``embedding``: BF16 TILE [1, 1, 1, 640] a chip; ``residual``: BF16 TILE [1, 4, 1, 640] a chip (branch-major); ``gathered``: FP32
    TILE [1, 5, 1, 128] (the statistics tiles: page 4 r + rank); ``normalized``: (BF16 [1, 1, 1, 640], BF16 [1, 4, 1, 640]), the norms' rows as the
    eager ``_normalize`` returns them; ``output``: BF16 TILE [1, 4, 1, 640] a chip, zeroed at allocation (the op writes rows 0 and 1 of each tile).
    ``notes``: NOTES_BYTES of hub L1 that outlive the launch, zero when made, the same address on every chip.  ``norm_only``: the norms alone.
    ``projected``: None (the "once" form), or a tensor like ``output``: the "eager" form (``FORMS``), where ``output`` takes the branches'
    projections alone and ``projected`` the projected embedding, a copy a branch."""

    import types

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.persistent import bench
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import op as lm
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    ncores = norm_cores(geo)
    hub_core = tuple(geo.ctrl)
    streamers = [] if norm_only else [tuple(c) for cores in geo.cores_by_bank for c in cores]
    f_dtype = weights[0].dtype
    widths = [lm.shard_tiles(t) for t in weights]
    plan = fuse_plan(widths[0], len(geo.cores_by_bank), len(geo.cores_by_bank[0]))
    hub_noc = tuple(geo.ctrl_noc)
    reader, compute, writer = [], [], []
    if not norm_only:
        for b, r, rd, cp, wr in streamer_args(plan, tuple(int(t.buffer_address()) for t in weights), int(output.buffer_address()), widths[0], hub_noc,
                                              None if projected is None else int(projected.buffer_address())):
            c = ttnn.CoreCoord(*geo.cores_by_bank[b][r])
            reader.append((c, rd))
            compute.append((c, cp))
            writer.append((c, wr))
    rects = []
    for x0, y0, x1, y1, dests, loop in geo.rects:
        rects += [*fp.multicast_corners(x0, y0, x1, y1, noc=fp.WRITER_NOC), dests, loop]
    # The kernels' core sets may be merged ranges; the buffers' and semaphores' are one range a core: tt-metal places a buffer at the highest end
    # among the buffers on EXACTLY its ranges (program.cpp allocate_circular_buffers), so a buffer on a merged range and one on a core of that range
    # are only kept apart when every buffer of the program names its cores the same way (``buffer_layout`` replays the placement).
    st_k, hub_k = builder.core_set(streamers) if streamers else None, builder.core_set([hub_core])
    st, hub, norm = bench.crs(streamers) if streamers else None, bench.crs([hub_core]), bench.crs(ncores)
    norm_hub = bench.crs(ncores + [hub_core])
    everyone = bench.crs(ncores + [hub_core] + streamers)
    cb_cores = []  # (buffer index, bytes, cores), in the descriptors' order

    def cb(desc, cores):
        cb_cores.append((next(k for k, v in CB.items() if v == index_of[id(desc)]), int(desc.total_size), [tuple(c) for c in cores]))
        return desc

    index_of = {}

    def full(index, dtype, page, pages, cores):
        d = fp.cb_descriptor(index, dtype, page, pages, cores)
        index_of[id(d)] = index
        return d

    def tiny(index, pages, cores):
        d = lm.tiny_cb(index, b16, 64, pages, cores)
        index_of[id(d)] = index
        return d

    f32, b16, T32, T16 = ttnn.float32, ttnn.bfloat16, fp.TILE_BYTES[ttnn.float32], fp.TILE_BYTES[ttnn.bfloat16]
    S = BRANCHES * RING  # the widest reduce: the residual's sixteen statistics tiles
    here = ncores + [hub_core]
    N = lambda index, dtype, page, pages: cb(full(index, dtype, page, pages, norm), ncores)  # noqa: E731
    act_cbs, hub_cbs, stream_cbs = [], [], []
    if not norm_only:  # first: the lowest address, the same on every core of the program
        act_cbs = [cb(tiny(CB["act"], ROWS * K_TILES, everyone), here + streamers)]
    norm_cbs = [N(CB["x"], b16, T16, LOCAL_TILES), N(CB["stats"], f32, T32, S), N(CB["scaler"], b16, T16, 1), N(CB["eps"], b16, T16, 1),
                N(CB["gamma"], f32, T32, LOCAL_TILES), N(CB["var"], f32, T32, 1), N(CB["recip"], f32, T32, 1), N(CB["unit"], f32, T32, LOCAL_TILES),
                N(CB["out"], b16, T16, LOCAL_TILES), N(CB["sscaler"], f32, T32, 1), N(CB["x2"], f32, T32, LOCAL_TILES), N(CB["sout"], f32, T32, 1)]
    shared_cbs = [cb(full(CB["land_stats"], f32, T32, ROWS, norm_hub), here), cb(full(CB["land_norm"], b16, T16, ROWS * LOCAL_TILES, norm_hub), here)]
    if not norm_only:
        hub_cbs = [cb(full(CB["img"], b16, ROWS * K_TILES * 64, 1, hub), [hub_core])]
        stream_cbs = [cb(full(CB["f"], f_dtype, fp.TILE_BYTES[f_dtype], F_RING, st), streamers), cb(tiny(CB["s_out"], OUT_PAGES, st), streamers),
                      cb(full(CB["s_stage"], b16, 8 * 128, 1, st), streamers)]
    gathered_addr = int(gathered.buffer_address())
    hub_named = {
        "ncrisc": {"mf_stats_cb": CB["land_stats"], "mf_img_cb": CB["img"], "mf_rows": ROWS, "mf_local_tiles": LOCAL_TILES, "mf_ring": RING,
                   "mf_streamers": len(streamers), "mf_nc_sem": SEM["nc"]},
        "brisc": {"mf_stats_cb": CB["land_stats"], "mf_norm_cb": CB["land_norm"], "mf_img_cb": CB["img"], "mf_act_cb": CB["act"], "mf_rows": ROWS,
                  "mf_local_tiles": LOCAL_TILES, "mf_ring": RING, "mf_streamers": len(streamers), "mf_stats_sem": SEM["stats"], "mf_rows_sem": SEM["rows"],
                  "mf_nc_sem": SEM["nc"], "mf_gate_sem": SEM["gate"], "mf_hold_sem": SEM["hold"], "mf_done_sem": SEM["done"]},
        "trisc": {},
    }
    xy = lambda core: geo.noc[tuple(core)][0] | geo.noc[tuple(core)][1] << 16  # noqa: E731
    ranks = []
    for rank, (coordinate, node) in enumerate(gr_fold.line(mesh).ranks()):
        hub_writer = [rank, notes, notes + XS_STATS, notes + XS_ROWS, gathered_addr, len(geo.rects), *rects, *[xy(c) for c in ncores],
                      *[xy(c) for c in streamers]]
        ranks.append(types.SimpleNamespace(coordinate=coordinate, node=node, hub_writer=hub_writer,
                                           hub_reader=[rank, notes + XS_STATS, notes + XS_ROWS, gathered_addr]))
    named = {
        "ncrisc": {"f_cb": CB["f"], "mf_k_tiles": K_TILES, "f_ring": F_RING, "mf_f_depth": F_DEPTH, "mf_hold_sem": SEM["hold"] + 1},
        "brisc": {"mf_out_cb": CB["s_out"], "mf_stage_cb": CB["s_stage"], "mf_done_sem": SEM["done"]},
        "trisc": {"f_cb": CB["f"], "mf_act_cb": CB["act"], "mf_out_cb": CB["s_out"], "mf_k_tiles": K_TILES, "mf_branches": BRANCHES,
                  "mf_eager": 0 if projected is None else 1},
    }
    # Every id is declared on the hub too (it only takes the others' addresses): the fabric connections' own semaphores on the hub then come after
    # all of them, on every build, and never share an id with a semaphore this program raises anywhere.
    sems = [fp.semaphore_descriptor(SEM["done"], hub), fp.semaphore_descriptor(SEM["stats"], hub), fp.semaphore_descriptor(SEM["rows"], hub),
            fp.semaphore_descriptor(SEM["nc"], hub), fp.semaphore_descriptor(SEM["gate"], norm_hub),
            fp.semaphore_descriptor(SEM["hold"], bench.crs([hub_core] + streamers))]
    # the norm groups: (cores, each core's row r, its first tile in the group's tensors, the input, the scale, the normalized output, the group's
    # first statistics page, its statistics tiles, the width it divides by)
    groups = [types.SimpleNamespace(cores=ncores[:1], rows=[0], x=embedding, gamma=scales[0], out=normalized[0], first=0, s=RING, n=OUT * RING),
              types.SimpleNamespace(cores=ncores[1:], rows=[1 + b for b in range(BRANCHES)], x=residual, gamma=scales[1], out=normalized[1], first=RING,
                                    s=BRANCHES * RING, n=BRANCHES * OUT * RING)]
    tensors = [embedding, residual, scales[0], scales[1], gathered, normalized[0], normalized[1]] + ([] if norm_only else [*weights, output] + ([] if projected is None else [projected]))
    return types.SimpleNamespace(
        mesh=mesh, geo=geo, norm_only=norm_only, ncores=ncores, hub_core=ttnn.CoreCoord(*hub_core), hub_noc=hub_noc, streamers=streamers, plan=plan,
        widths=widths, reader=reader, compute=compute, writer=writer, st=st_k, hub=hub_k, groups=groups, ranks=ranks, named=named,
        cb_cores=cb_cores, hub_named=hub_named, positional={"brisc": fp.accessor_args(output) if not norm_only else []},
        hub_positional={"brisc": fp.accessor_args(gathered), "ncrisc": fp.accessor_args(gathered)},
        compute_config=builder.compute_config(lm.FIDELITY[f_dtype], fp32_dest=True), cbs=act_cbs + norm_cbs + shared_cbs + hub_cbs + stream_cbs,
        sems=sems, link=link, notes=notes, eps=eps, tensors=tensors, weights=list(weights), scales=list(scales), embedding=embedding, residual=residual, gathered=gathered,
        normalized=list(normalized), output=output, projected=None if norm_only else projected, f_dtype=f_dtype)


def buffer_layout(buffers, align: int = 64) -> tuple[list, dict]:
    """tt-metal's placement of a program's buffers, replayed for buffers whose core ranges are one core each (``allocate_circular_buffers``: in the
    descriptors' order, a buffer goes to the highest end among the buffers already on its cores, rounded up to the allocator's 64 bytes, at ONE
    address for all its cores).  ``buffers``: [(bytes, cores)] -> ([each buffer's offset from the buffer region's base], {core: its end})."""

    end, offsets = {}, []
    for size, cores in buffers:
        at = -(-max((end.get(c, 0) for c in cores), default=0) // align) * align
        offsets.append(at)
        for c in cores:
            end[c] = at + size
    return offsets, end


def fuse_l1_bytes(p) -> dict:
    """Each core kind's buffer bytes (the end of its last buffer, from the buffer region's base) and where the shared buffers are."""

    offsets, end = buffer_layout([(size, cores) for _, size, cores in p.cb_cores])
    hub = (p.hub_core.x, p.hub_core.y)
    at = {name: o for (name, _, _), o in zip(p.cb_cores, offsets)}
    return {"norm": max(end[tuple(c)] for c in p.ncores), "hub": end[hub], "streamer": max((end[c] for c in p.streamers), default=0),
            "act_at": at.get("act", -1), "land_stats_at": at["land_stats"], "land_norm_at": at["land_norm"]}


def _expect(t, shape, dtype, label):
    import ttnn

    got = tuple(int(v) for v in t.shape)
    if got != tuple(shape) or t.dtype != dtype or t.layout != ttnn.TILE_LAYOUT:
        raise RuntimeError(f"{label} is {got} {t.dtype} {t.layout}, expected {dtype} TILE {list(shape)}")
    mc = t.memory_config()
    if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise RuntimeError(f"{label} must be interleaved (the kernels read and write it a page at a time), got {mc}")


def fuse_check(p) -> dict:
    import ttnn

    _expect(p.embedding, (1, 1, 1, OUT), ttnn.bfloat16, "the embedding")
    _expect(p.residual, (1, BRANCHES, 1, OUT), ttnn.bfloat16, "the residual")
    _expect(p.scales[0], (1, 1, 1, OUT), ttnn.float32, "the embedding's norm scale")
    _expect(p.scales[1], (1, BRANCHES, 1, OUT), ttnn.float32, "the residual's norm scale")
    _expect(p.gathered, (1, ROWS, 1, 32 * RING), ttnn.float32, "the gathered statistics")
    _expect(p.normalized[0], (1, 1, 1, OUT), ttnn.bfloat16, "the normalized embedding")
    _expect(p.normalized[1], (1, BRANCHES, 1, OUT), ttnn.bfloat16, "the normalized residual")
    cores = [tuple(c) for c in p.ncores] + [(p.hub_core.x, p.hub_core.y)] + list(p.streamers)
    if len(set(cores)) != len(cores):
        raise RuntimeError("a core has two roles (norm core, hub, streamer)")
    if len(p.ncores) != ROWS:
        raise RuntimeError(f"{len(p.ncores)} norm cores for {ROWS} rows")
    if p.notes % 64 or not p.notes:
        raise RuntimeError("the notes region must be an L1 address, 64-byte aligned")
    if not p.norm_only:
        for t, label in ((p.output, "the output"), (p.projected, "the projected embedding's rows")):
            if t is None:
                continue
            _expect(t, (1, BRANCHES, 1, OUT), ttnn.bfloat16, label)
            if t.memory_config().buffer_type != ttnn.BufferType.DRAM:
                raise RuntimeError(f"{label} must be in DRAM (the streamers' writer reads its accessor that way)")
        groups = {len(wr) for _, wr in p.writer}
        want = BRANCHES * (1 if p.projected is None else 2)
        if groups - {6, 6 + 2 * want} or any(wr[0] not in (0, want) for _, wr in p.writer):
            raise RuntimeError(f"a streamer's writer has {sorted(groups)} argument words: {want} groups an output tile, or none")
        if p.widths[0] != p.widths[1] or p.weights[0].dtype != p.weights[1].dtype:
            raise RuntimeError(f"the two weights must be sharded alike: {p.widths} tiles a bank, {[t.dtype for t in p.weights]}")
        for name, t in zip(NAMES, p.weights):
            shape = tuple(int(v) for v in t.shape)
            spec = t.memory_config().shard_spec
            if shape != (1, 1, IN, OUT) or t.layout != ttnn.TILE_LAYOUT or int(spec.shape[0]) != IN or spec.orientation != ttnn.ShardOrientation.ROW_MAJOR:
                raise RuntimeError(f"{name} is {shape} {t.layout} {spec}, expected TILE [1, 1, {IN}, {OUT}] with the {IN} rows of its columns a bank, row-major")
        tiles = sorted(w[0] for bank in p.plan for w in bank if w is not None)
        if tiles != list(range(LOCAL_TILES)):
            raise RuntimeError(f"the plan's output tiles are {tiles}")
        if F_RING < F_DEPTH + 1:
            raise RuntimeError("the ring holds more chunks than are in flight")
    for name, size, _ in p.cb_cores:
        # a NoC write between L1 addresses keeps the source's offset within 64 bytes: every buffer is whole 64-byte grains from a 64-byte boundary
        if size % 64:
            raise RuntimeError(f"buffer {name} is {size} bytes: every buffer must be whole 64-byte grains")
    used = fuse_l1_bytes(p)
    for kind in ("norm", "hub", "streamer"):
        if used[kind] > L1_BUDGET:
            raise RuntimeError(f"the {kind} buffers take {used[kind]} bytes, more than the {L1_BUDGET} free")
    if not p.norm_only and used["act_at"] != 0:
        raise RuntimeError(f"the activation buffer is at offset {used['act_at']}, not the first buffer of every core")
    return used


def norm_kernels(p, rank: int) -> list:
    """The norm cores' three kernels a group: gr_read's reader (the input, the scale, the input again, then the gathered statistics once the gate
    counts 2), the norm compute, gr_fold's two-phase writer (A: the statistics tile into the hub's landing buffer and the chip's own gathered page,
    then the core's own gate count; B: the normalized tiles into the hub's landing buffer and the normalized tensor)."""

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold, gr_read
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    out, geo, LT = [], p.geo, LOCAL_TILES
    hx, hy = p.hub_noc
    for g in p.groups:
        cores = builder.core_set(g.cores)
        runtime = [(ttnn.CoreCoord(*core), ([gr_read._stream(g.x, 1, LT, b * LT, 1, 0, NORM_BLK), gr_read._stream(g.gamma, 1, LT, b * LT, 1, 0, NORM_BLK),
                                             gr_read._stream(g.x, 1, LT, b * LT, 1, 0, NORM_BLK), gr_read._stream(p.gathered, 1, g.s, g.first, 1, 0, g.s)],
                                            [bits(1.0), bits(1.0 / g.n), bits(p.eps)])) for b, core in enumerate(g.cores)]
        reader = gr_read._reader(cores, [(g.x, CB["x"]), (g.gamma, CB["gamma"]), (g.x, CB["x"]), (p.gathered, CB["stats"])],
                                 [(gr_read.CONST_SCALER, CB["sscaler"]), (gr_read.CONST_SCALER, CB["scaler"]), (gr_read.CONST_COL_SCALAR, CB["eps"])],
                                 runtime, gate=(3, SEM["gate"], 2))
        compute = fp.compute_kernel(str(NORM_KERNEL), cores, [LT, g.s, NORM_BLK, CB["out"], CB["sscaler"], CB["x2"], CB["sout"]], fp32_dest=True)
        rt = []
        for b, (core, r) in enumerate(zip(g.cores, g.rows)):
            phase_a = [r, hx, hy, hx, hy, int(p.gathered.buffer_address()), r * RING + rank, 1, 0, 0, 0, 1, 1]
            phase_b = [r * LT, hx, hy, hx, hy, int(g.out.buffer_address()), b * LT, 1, 0, 0, 0, 1, 1]
            rt.append((ttnn.CoreCoord(*core), phase_a + phase_b + list(geo.noc[tuple(core)])))
        accessors = fp.accessor_args(p.gathered) * 2 + fp.accessor_args(g.out) * 2
        writer = fp.writer_kernel(gr_fold.MCAST_WRITER2, cores,
                                  [CB["sout"], CB["land_stats"], 1, 1, gr_read.NONE_CB, SEM["stats"], CB["out"], CB["land_norm"], LT, 1, gr_read.NONE_CB,
                                   SEM["rows"], SEM["gate"]] + accessors, rt)
        out += [reader, compute, writer]
    return out


def fuse_kernels(p, rank: int, rk, fwd=(), bwd=()) -> list:
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder

    ks = norm_kernels(p, rank)
    if not p.norm_only:
        ks += builder.unified_kernel(FUSE_STREAMER_KERNEL, p.st, {"ncrisc": p.reader, "brisc": p.writer, "trisc": p.compute}, p.named, p.positional,
                                     p.compute_config)
    rt = {"ncrisc": [(p.hub_core, rk.hub_reader + list(bwd))], "brisc": [(p.hub_core, rk.hub_writer + list(fwd))], "trisc": [(p.hub_core, [])]}
    return ks + builder.unified_kernel(FUSE_HUB_KERNEL, p.hub, rt, p.hub_named, p.hub_positional)


def fuse_program(p):
    """The launch: one program a chip; the hub's two fabric connections on link ``p.link`` (backward, then forward, as lm_head takes them)."""

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    fuse_check(p)
    out = ttnn.MeshProgramDescriptor()
    nodes = [rk.node for rk in p.ranks]
    for rank, rk in enumerate(p.ranks):
        seed = fp.program_descriptor(fuse_kernels(p, rank, rk), cbs=p.cbs, semaphores=p.sems)
        bwd = ttnn.setup_fabric_connection(rk.node, nodes[rank - 1], p.link, seed, p.hub_core) if rank > 0 else []
        fwd = ttnn.setup_fabric_connection(rk.node, nodes[rank + 1], p.link, seed, p.hub_core) if rank + 1 < len(nodes) else []
        out[ttnn.MeshCoordinateRange(rk.coordinate, rk.coordinate)] = ttnn.ProgramDescriptor(
            kernels=fuse_kernels(p, rank, rk, fwd, bwd), semaphores=list(seed.semaphores), cbs=list(p.cbs))
    return out


def notes_lines(read, devices, ctrl_noc, notes: int, mhz=None) -> list[str]:
    """Where a launch of the op stands or stopped, from the hub's notes (``read(device, noc, address, nbytes) -> bytes``): a chip, the last stamp
    written, each wait's count (wanted, last seen), and the two cross-chip counts.  The HANG lines of a launch that did not finish."""

    import numpy as np

    out = []
    for c, d in enumerate(devices):
        w = np.frombuffer(read(d, ctrl_noc, notes, 128), np.uint32)
        xs = [int(np.frombuffer(read(d, ctrl_noc, notes + off, 4), np.uint32)[0]) for off in (XS_STATS, XS_ROWS)]
        last = 0
        while last + 1 < len(STAMPS) and w[last + 1] != 0 and ((int(w[last + 1]) - int(w[last]) + (1 << 31)) % (1 << 32)) - (1 << 31) >= 0:
            last += 1
        waits = []
        for k, name in enumerate(WAITS):
            want, seen = int(w[16 + 2 * k]), int(w[17 + 2 * k])
            if seen & 0x80000000:
                waits.append(f"{name} {seen & 0x7FFFFFFF}/{want}")
        us = f", {((int(w[last]) - int(w[0])) % (1 << 32)) / mhz[c]:.1f} us after the start" if mhz else ""
        out.append(f"HANG mtp_fuse hub chip {c}: last stamp {last} ({STAMPS[last]}{us}); counts seen/wanted: {'; '.join(waits) if waits else 'none'}; "
                   f"cross-chip counts now: statistics {xs[0]}, rows {xs[1]}")
    return out


class Fuse:
    """The op with its resident tensors: the two weights' DRAM width-sharded copies, the two norm scales as one-row FP32 tiles, the gathered
    statistics, the normalized rows, the output, and the hub's notes (L1).  ``launch`` runs it on an embedding row and a residual row."""

    def __init__(self, mesh, geo, weights, scales, *, eps: float = EPS, row=None, notes_t=None, form: str = "once"):
        """``weights``: (fc_embedding, fc_hidden) DRAM width-sharded; ``scales``: FP32 TILE [1, 1, 1, 640] and [1, 4, 1, 640] a chip.  ``row(mesh,
        shape, dtype)``: a zeroed DRAM tensor of ``shape`` a chip (default: uploaded zeros, sharded on dim 3).  ``form``: ``FORMS``; with "eager" a
        launch leaves the two projections in ``output`` and ``projected``, and ``sum()`` gives the fused row."""

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

        if form not in FORMS:
            raise ValueError(f"form is one of {FORMS}, got {form!r}")
        row = row or zeros
        self.mesh, self.geo, self.weights, self.scales, self.eps, self.form = mesh, geo, list(weights), list(scales), eps, form
        self.gathered = row(mesh, (1, ROWS, 1, 32 * RING), ttnn.float32)
        self.normalized = [row(mesh, (1, 1, 1, OUT), ttnn.bfloat16), row(mesh, (1, BRANCHES, 1, OUT), ttnn.bfloat16)]
        self.output = row(mesh, (1, BRANCHES, 1, OUT), ttnn.bfloat16)
        self.projected = row(mesh, (1, BRANCHES, 1, OUT), ttnn.bfloat16) if form == "eager" else None
        self.notes_t = notes_t if notes_t is not None else fl.sharded_l1(mesh, [geo.ctrl], NOTES_BYTES)
        self.notes = int(self.notes_t.buffer_address())
        self.launches = 0

    def parts(self, embedding, residual, norm_only: bool = False):
        return fuse_parts(self.mesh, self.geo, self.weights, self.scales, embedding, residual, self.gathered, self.normalized, self.output,
                          notes=self.notes, norm_only=norm_only, eps=self.eps, projected=self.projected)

    def descriptor(self, embedding, residual, norm_only: bool = False):
        """(the launch's tensors, its program descriptor): ``ttnn.generic_op(*descriptor)`` is one launch."""

        p = self.parts(embedding, residual, norm_only)
        return p.tensors + [self.notes_t], fuse_program(p)

    def launch(self, embedding, residual, norm_only: bool = False):
        """One launch -> (the normalized embedding, the normalized residual, the fused output): persistent tensors, rewritten every launch (the
        output only without ``norm_only``)."""

        import ttnn

        ttnn.generic_op(*self.descriptor(embedding, residual, norm_only))
        self.launches += 1
        return self.normalized[0], self.normalized[1], self.output

    def sum(self):
        """After a launch -> (the fused row, whether the caller owns it).  "once": the resident ``output`` itself (not the caller's).  "eager": the
        eager mixer's last op on the two projections the launch left, ``ttnn.add(projected hidden, broadcast projected embedding)`` into DRAM: a
        new tensor a call, the caller's to free.  (The mixer's ttnn.repeat is not needed: the streamers wrote the copies.)"""

        import ttnn

        if self.form != "eager":
            return self.output, False
        return ttnn.add(self.output, self.projected, memory_config=ttnn.DRAM_MEMORY_CONFIG), True

    def hang_lines(self, mhz=None) -> list[str]:
        import ttnn

        read = lambda d, noc, address, n: ttnn.cluster.read_from_core(d, *noc, address, n)  # noqa: E731
        return notes_lines(read, self.geo.device_ids, self.geo.ctrl_noc, self.notes, mhz)

    def close(self):
        import ttnn

        for t in self.weights + self.scales + [self.gathered, self.output, self.notes_t] + self.normalized + ([self.projected] if self.projected is not None else []):
            ttnn.deallocate(t)
        self.weights, self.scales, self.normalized, self.projected = [], [], [], None


def zeros(mesh, shape, dtype):
    """A zeroed DRAM TILE tensor of ``shape`` a chip, sharded on dim 3 (the placement of the mixer's rows)."""

    import torch

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn import ple as pm

    host = torch.zeros(*shape[:3], shape[3] * pm.TP_SIZE, dtype=torch.float32)
    return ttnn.from_torch(host, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=pm.MESH_SHAPE, dims=(None, 3)))


def scale_rows(mesh, embedding_norm_scale, hidden_norm_scale):
    """The two norm scales (host arrays as ``reference.weights`` holds them: [2560] and [4, 2560], 1 + w in fp32) as the op's FP32 one-row tiles:
    [1, 1, 1, 640] and [1, 4, 1, 640] a chip, sharded on dim 3.  (The mixer keeps the residual's as [1, 1, 4, 640], four rows of one tile row, and
    reshapes it every call.)"""

    import numpy as np
    import torch

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn import ple as pm

    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=pm.MESH_SHAPE, dims=(None, 3))
    up = lambda a, shape: ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(a, np.float32).reshape(shape)), dtype=ttnn.float32,  # noqa: E731
                                          layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper)
    return [up(embedding_norm_scale, (1, 1, 1, IN)), up(hidden_norm_scale, (1, BRANCHES, 1, IN))]


def build_fuse_mock() -> int:
    """The fused op built on the mock cluster (nothing runs): the norms alone and the whole op, at BF16 and BF8 weights.
    bin/offchip LANE py -c 'from ...b1.fused_ops.mtp_fuse import op; raise SystemExit(op.build_fuse_mock())'"""

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.persistent import bench
    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
    from models.demos.blackhole.qwen38_flash_next.ttnn import decode_matmul as dm
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    if not bench.MOCK:
        sys.exit("mtp_fuse.op builds on the mock cluster only (TT_METAL_MOCK_CLUSTER_DESC_PATH)")
    mesh = bench.open_mesh()
    try:
        geo = bench.geometry(mesh, fl.R)
        alloc = lambda m, shape, dtype: fp.allocate(list(shape), dtype, ttnn.TILE_LAYOUT, m)  # noqa: E731
        ok = True
        for dtype in (ttnn.bfloat16, ttnn.bfloat8_b):
            weights = [fp.allocate([1, 1, IN, OUT], dtype, ttnn.TILE_LAYOUT, mesh, dm.dram_sharded_weight_memory_config(mesh, IN, OUT)) for _ in NAMES]
            scales = [alloc(mesh, (1, 1, 1, OUT), ttnn.float32), alloc(mesh, (1, BRANCHES, 1, OUT), ttnn.float32)]
            e, h = alloc(mesh, (1, 1, 1, OUT), ttnn.bfloat16), alloc(mesh, (1, BRANCHES, 1, OUT), ttnn.bfloat16)
            for form, norm_only in (("once", True), ("once", False), ("eager", False)):
                name = f"{dtype} {'the norms alone' if norm_only else 'the whole op, form ' + form}"
                try:
                    f = Fuse(mesh, geo, weights, scales, row=alloc, form=form)
                    p = f.parts(e, h, norm_only)
                    used = fuse_check(p)
                    f.launch(e, h, norm_only)
                    if not norm_only:
                        f.sum()  # the eager form's ttnn.add (a new tensor; the mock's are never freed)
                    print(f"FUSEOPBUILD {name}: compiled; norm cores {p.ncores}, hub {tuple(geo.ctrl)}, {len(p.streamers)} streamers "
                          f"({sum(w is not None for bank in p.plan for w in bank)} with an output tile), buffers a core {used}, notes at {f.notes}", flush=True)
                except Exception as e2:  # noqa: BLE001
                    ok = False
                    print(f"FUSEOPBUILD {name}: FAILED {type(e2).__name__}: {str(e2)[:3000]}", flush=True)
        print(f"FUSEOPBUILD {'PASS' if ok else 'FAIL'}", flush=True)
        return 0 if ok else 1
    finally:
        bench.close_mesh(mesh)
