# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""lm_head, a fused op in the DeepSeek B1 format: the LM head of a 1 x 4 tensor-parallel line as one launch a chip, reading
today's resident weight chunks in place.

Streamer cores (five a DRAM bank, forty a chip): one unified kernel, ``kernels/lm_head_streamer_kernel.cpp``, the LmHeadStreamer
block (``unified_kernels/lm_head_streamer.hpp``).  Core (bank b, reader r) owns a contiguous run of the bank's column groups
(``reference.plan``), streams them from bank b only, multiplies them by the activation and writes its logits tiles and/or keeps
its top-k list.  Hub core (one a chip): ``kernels/lm_head_hub_kernel.cpp``, the LmHeadHub block (``unified_kernels/lm_head_hub.hpp``):
it reads the gathered hidden state, multicasts it and GO, counts the streamers' DONE and, in the top-k modes, merges the lists,
exchanges the shard lists over the fabric line and writes the token row and the candidate row.

Modes: ``logits`` (variant 1: the logits row in today's layout, nothing else), ``topk`` (variant 2: the token row and the
candidate row only), ``both``.

Rows (``parts(rows=R)``, R from 2 to 8, mode ``logits``): R activation rows in one launch, the weight read once
(``kernels/lm_head_rows_*_kernel.cpp``, ``unified_kernels/lm_head_rows.hpp``).  The activation and output tiles hold the rows
(a tile of 2, 4 or 8 rows), so each row's sum is the one-row launch's.  The one-row launch (``rows=1``) is unchanged.

The op knows nothing of Flash-Next's schedule: ``parts`` takes the tensors and L1 regions and returns what ``program`` builds;
``persistent/lm_head.py`` decides when it runs and where its regions live.  ``reference.py`` is what it computes, in numpy."""

from __future__ import annotations

import types
from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import reference as ref
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_fold
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = Path(__file__).resolve().parent / "kernels"
STREAMER_KERNEL, HUB_KERNEL = KDIR / "lm_head_streamer_kernel.cpp", KDIR / "lm_head_hub_kernel.cpp"
ROWS_STREAMER_KERNEL, ROWS_HUB_KERNEL = KDIR / "lm_head_rows_streamer_kernel.cpp", KDIR / "lm_head_rows_hub_kernel.cpp"
MODES = ("logits", "topk", "both")
ROWS_MAX = ref.ROWS_MAX  # 8: the tallest activation tile of fewer than 16 rows (the matmul's partial-face sequence, as one row takes)
ROWS_STAGE_SLOTS, LANE_SLOT_BYTES = 8, 128  # LmHeadRows::STAGE_SLOTS, LANE_SLOT_BYTES
LINKS = {"standalone": 0, "beside_route": 1}  # the route hub sends on link 0, the QSA hub on link 1 (BUILDER-NOTES 2)
FIDELITY = {ttnn.bfloat16: ttnn.MathFidelity.HiFi4, ttnn.bfloat8_b: ttnn.MathFidelity.HiFi2, ttnn.bfloat4_b: ttnn.MathFidelity.LoFi}
CODE_BUDGET = 69 * 1024  # a core's five RISCs together (BUILDER-NOTES 2)
STREAMER_L1_BUDGET = 816 * 1024  # free for buffers on a streamer beside today's L1 tensors (BUILDER-NOTES 2)
F_RING = 64  # the standalone ring: 16 chunks of 4 bf8 tiles (69,632 bytes)
F_DEPTH = 7  # reads in flight a core
HUB_LIST_BYTES = lambda k: 8 * k  # noqa: E731  [values | ids] a list


def ids(first_sem: int = 0) -> types.SimpleNamespace:
    """Buffer indices and semaphore ids.  Standalone the op has its cores to itself, so everything starts at 0; inside a
    persistent program the schedule passes ``first_sem`` from the program's registry (BUILDER-NOTES 2: one id, 15, is left).
    Streamers: f (the ring, the route's index 0 so a launch can share it), act, out, stage.  Hub: hid, img, stage (a core of
    its own, so its indices may repeat the streamers'; kept apart for clarity).  Semaphore: done, on the hub."""

    sem, cb = builder.Ids(16, first_sem), builder.Ids(32)
    return types.SimpleNamespace(f=cb.take("f"), act=cb.take("act"), out=cb.take("out"), stage=cb.take("stage"),
                                 hid=cb.take("hub.hid"), img=cb.take("hub.img"), hub_stage=cb.take("hub.stage"),
                                 done=sem.take("lm.done"))


def shard_tiles(tensor) -> int:
    """A DRAM width-sharded weight's bank shard width, in tiles."""

    mc = tensor.memory_config()
    if mc.memory_layout != ttnn.TensorMemoryLayout.WIDTH_SHARDED or mc.buffer_type != ttnn.BufferType.DRAM:
        raise ValueError(f"an LM-head chunk must be DRAM width-sharded, got {mc}")
    return int(mc.shard_spec.shape[1]) // ref.TILE


def tiny_cb(index, dtype, page_bytes, pages, cores, rows: int = 1):
    return ttnn.CBDescriptor(total_size=pages * page_bytes, core_ranges=cores, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes, tile=ttnn.TileDescriptor(ttnn.Tile([rows, 32])))])


def tile_rows(rows: int) -> int:
    return ref.tile_rows(rows)  # 1 (the one-row op), 2, 4 or 8


def image_bytes(rows: int) -> int:
    """The activation image the hub multicasts: K_TILES tiles of 64 bytes a tile row, from ``act``."""

    return 64 * tile_rows(rows) * ref.K_TILES


def parts(mesh, geo, chunks, hidden, *, mode: str, act: int, go_off: int, lists: int = 0, xchg: int = 0, xsem: int = 0,
          logits=None, token=None, candidates=None, k: int = ref.TOPK, stamps: int = 0, go_value: int = 1, f_ring: int = F_RING,
          f_depth: int = F_DEPTH, fp32_dest: bool = True, hold_sem: int = 0, lead: int = 0, link: int = LINKS["standalone"], i=None,
          columns=ref.CHUNK_COLUMNS, block_w: int = 0, outputs=None, rows: int = 1, group: int | None = None) -> types.SimpleNamespace:
    """The op's parts on ``mesh`` (``bench.geometry``'s ``geo``: its streamers by bank, hub ``geo.ctrl`` and GO rectangles).

    ``chunks``: today's chunk tensors (``Qwen38TTNNModelIOWeights.lm_head_chunks``, [1, 1, 2560, columns[c]] each, DRAM
    width-sharded over the banks); ``hidden``: the gathered hidden state, BF16 TILE [1, 1, 1, 2560] replicated (DRAM or L1
    interleaved).  ``act``: an L1 region at the same address on every core the rectangles cover (lockstep), at least 64 x 80
    bytes from ``act`` and the GO word at ``act + go_off``.  ``lists`` (top-k modes): 40 x 8k bytes of hub L1; ``xchg``: 4 x 8k
    bytes of hub L1 that outlives the launch, the same address on every chip; ``xsem``: a global semaphore's address on the
    hub.  ``logits``: BF16 TILE [1, 1, 1, 62080] a chip (modes logits and both); ``token``: FP32 TILE [1, 1, 1, 32]
    replicated; ``candidates``: FP32 ROW_MAJOR [1, 1, 1, 2 x 4 x k] replicated (top-k modes).

    Sharing a ring (a launch that runs another block on the streamers first): ``f_ring`` its size, ``lead`` the empty pages that
    bring it to a chunk boundary ((-pages the block before pushed) mod the group), ``hold_sem`` 1 + a semaphore that holds this
    block's stream until set.  Standalone: the op's own ring, no lead, no hold.

    ``block_w``: 0 sums the K rows straight through in DST; today's ``in0_block_w`` replays today's DRAM-sharded matmul bit for bit
    (its K blocks, each block's sums cut to srcA's TF32 between blocks, as its reload does; ``LmHead`` passes today's value).

    ``outputs`` (mode ``logits`` only): one output tensor a chunk, BF16 TILE [1, 1, 1, columns[c]] a chip, DRAM interleaved, in
    place of the logits row: chunk c's rows go to outputs[c] (the block's multi_out writer).  Several matvecs of one activation
    in one launch, e.g. the PLE's key and value (``persistent/ple_proj.py``).

    ``rows`` (2 to 8, mode ``logits``, standalone: no lead, no hold): ``hidden`` is BF16 TILE [1, 1, rows, 2560] and the launch
    writes every row.  ``logits``: BF16 TILE [1, 1, rows, 62080] a chip, row r of a page the row's 32 values.  ``outputs``: one
    tensor a chunk, BF16 TILE [1, rows, 1, columns[c]] a chip (lane r = row r, in row 0 of its pages; the rest of each page
    is not written, so the caller keeps it zero).  ``act`` holds ``image_bytes(rows)`` bytes below the GO word.

    ``group``: the tiles a read (default: the largest that divides every chunk's shard width, ``reference.choose_group``)."""

    if mode not in MODES:
        raise ValueError(f"mode is one of {MODES}, got {mode!r}")
    if block_w and (ref.K_TILES % block_w or not fp32_dest):
        raise ValueError(f"today's K blocks: block_w divides {ref.K_TILES} and the sums are fp32, got {block_w} (fp32_dest {fp32_dest})")
    tr = tile_rows(rows)
    if rows > 1 and (mode != "logits" or lead or hold_sem):
        raise ValueError(f"{rows} rows: mode 'logits', standalone (no lead, no hold), got mode {mode!r}, lead {lead}, hold {hold_sem}")
    multi = outputs is not None
    if multi and (mode != "logits" or len(outputs) != len(chunks)):
        raise ValueError(f"several outputs: mode 'logits' and one output a chunk, got mode {mode!r}, {len(outputs)} outputs for {len(chunks)} chunks")
    i = i or ids()
    topk = k if mode in ("topk", "both") else 0
    want_logits = mode in ("logits", "both")
    widths = [shard_tiles(t) for t in chunks]
    plan = ref.plan(ref.chunks_of(columns, widths, banks=len(geo.cores_by_bank)), readers=len(geo.cores_by_bank[0]), group=group)
    f_dtype = chunks[0].dtype
    f_tile = fp.TILE_BYTES[f_dtype]
    addrs = [int(t.buffer_address()) for t in chunks]
    hub_noc = tuple(geo.ctrl_noc)
    reader, compute, writer = [], [], []
    for j, (b, r, groups) in enumerate(plan.cores()):
        c = ttnn.CoreCoord(*geo.cores_by_bank[b][r])
        words = [w for g in groups for w in (addrs[g.chunk], g.n0 | plan.chunks[g.chunk].bank_tiles << 16)]
        reader.append((c, [len(groups), b, *words]))
        compute.append((c, [len(groups), act, go_value]))
        if multi and rows > 1:  # three words a group: its output's address, first | real << 16, the output's pages a lane
            outs = [w for g in groups for w in (int(outputs[g.chunk].buffer_address()), (g.page - plan.chunks[g.chunk].first_page) | g.real << 16,
                                                plan.chunks[g.chunk].tiles)]
            writer.append((c, [len(groups), 0, *hub_noc, 0, plan.pages, *outs]))
        elif multi:  # two words a group: its output's address, its first page there | its real tiles << 16
            outs = [w for g in groups for w in (int(outputs[g.chunk].buffer_address()), (g.page - plan.chunks[g.chunk].first_page) | g.real << 16)]
            writer.append((c, [len(groups), 0, *hub_noc, 0, plan.pages, *outs]))
        else:
            writer.append((c, [len(groups), int(logits.buffer_address()) if want_logits else 0, *hub_noc, lists + j * HUB_LIST_BYTES(k),
                               plan.pages, *[g.page for g in groups]]))
    rects = []
    for x0, y0, x1, y1, dests, loop in geo.rects:
        rects += [*fp.multicast_corners(x0, y0, x1, y1, noc=fp.WRITER_NOC), dests, loop]
    st = builder.core_set([c for cores in geo.cores_by_bank for c in cores])
    hub = builder.core_set([geo.ctrl])
    stage_bytes = 8 * 128 + HUB_LIST_BYTES(topk)
    hub_stage = 192 + ref.RING * HUB_LIST_BYTES(topk)
    if rows > 1:  # LmHeadRows: page mode stages whole tiles, lane mode the one-row writer's two grains a row
        stage_bytes = ROWS_STAGE_SLOTS * (LANE_SLOT_BYTES if multi else 64 * tr)
    stream_cbs = [fp.cb_descriptor(i.f, f_dtype, f_tile, f_ring, st), tiny_cb(i.act, ttnn.bfloat16, 64 * tr, 4, st, tr),
                  tiny_cb(i.out, ttnn.bfloat16, 64 * tr, 2 * plan.group, st, tr), fp.cb_descriptor(i.stage, ttnn.bfloat16, stage_bytes, 1, st)]
    hub_cbs = [fp.cb_descriptor(i.hid, ttnn.bfloat16, 128 * ref.K_TILES, 1, hub), fp.cb_descriptor(i.img, ttnn.bfloat16, 64 * tr * ref.K_TILES, 1, hub),
               fp.cb_descriptor(i.hub_stage, ttnn.bfloat16, hub_stage, 1, hub)]
    if rows > 1:  # the rows hub reads the pages' rows straight into the image: no grain buffer
        hub_cbs = hub_cbs[1:]
    ranks = []
    for rank, (coordinate, node) in enumerate(gr_fold.line(mesh).ranks()):
        hub_writer = [rank, act, go_value, int(hidden.buffer_address()), lists, xchg, xsem,
                      int(token.buffer_address()) if topk else 0, int(candidates.buffer_address()) if topk else 0,
                      rank * plan.pages * ref.TILE, stamps, len(geo.rects), *rects]
        ranks.append(types.SimpleNamespace(coordinate=coordinate, node=node, hub_writer=hub_writer, hub_reader=[rank, xchg, xsem]))
    named = {
        "ncrisc": {"f_cb": i.f, "lm_group": plan.group, "lm_k_tiles": plan.k_tiles, "f_ring": f_ring, "lm_f_depth": f_depth, "lm_hold_sem": hold_sem,
                   "lm_lead": lead},
        "brisc": {"lm_out_cb": i.out, "lm_stage_cb": i.stage, "lm_group": plan.group, "lm_logits": int(want_logits), "lm_topk": topk, "lm_done_sem": i.done,
                  "lm_multi_out": int(multi)},
        "trisc": {"f_cb": i.f, "lm_act_cb": i.act, "lm_out_cb": i.out, "lm_group": plan.group, "lm_k_tiles": plan.k_tiles, "lm_go_off": go_off,
                  "lm_lead": lead, "lm_block_w": block_w},
    }
    hub_named = {
        "ncrisc": {"lm_done_sem": i.done, "lm_streamers": len(writer), "lm_topk": topk, "lm_ring": ref.RING},
        "brisc": {"lm_hid_cb": i.hid, "lm_img_cb": i.img, "lm_stage_cb": i.hub_stage, "lm_k_tiles": ref.K_TILES, "lm_go_off": go_off,
                  "lm_done_sem": i.done, "lm_streamers": len(writer), "lm_topk": topk, "lm_ring": ref.RING},
        "trisc": {},
    }
    if rows > 1:
        named["brisc"] = {"lm_out_cb": i.out, "lm_stage_cb": i.stage, "lm_group": plan.group, "lm_done_sem": i.done, "lm_tile_rows": tr, "lm_rows": rows,
                          "lm_lanes": int(multi)}
        named["trisc"] = {"f_cb": i.f, "lm_act_cb": i.act, "lm_out_cb": i.out, "lm_group": plan.group, "lm_k_tiles": plan.k_tiles, "lm_go_off": go_off,
                          "lm_tile_rows": tr, "lm_block_w": block_w}
        hub_named = {"ncrisc": {}, "trisc": {},
                     "brisc": {"lm_img_cb": i.img, "lm_stage_cb": i.hub_stage, "lm_k_tiles": ref.K_TILES, "lm_go_off": go_off, "lm_done_sem": i.done,
                               "lm_streamers": len(writer), "lm_tile_rows": tr, "lm_rows": rows}}
    outs_t = list(outputs) if multi else ([logits] if want_logits else [])
    tensors = list(chunks) + [hidden] + outs_t + ([token, candidates] if topk else [])
    return types.SimpleNamespace(
        mode=mode, topk=topk, logits=want_logits, plan=plan, i=i, st=st, hub=hub, hub_core=ttnn.CoreCoord(*geo.ctrl), hub_noc=hub_noc,
        reader=reader, compute=compute, writer=writer, ranks=ranks, named=named, hub_named=hub_named,
        positional={"brisc": fp.accessor_args(outs_t[0]) if outs_t else []},
        hub_positional={"brisc": fp.accessor_args(hidden) + (fp.accessor_args(token) + fp.accessor_args(candidates) if topk else [])},
        compute_config=builder.compute_config(FIDELITY[f_dtype], fp32_dest=fp32_dest), cbs=stream_cbs + hub_cbs, stream_cbs=stream_cbs, hub_cbs=hub_cbs,
        sems=[fp.semaphore_descriptor(i.done, hub)], f_ring=f_ring, f_depth=f_depth, f_tile=f_tile, f_dtype=f_dtype, link=link, lead=lead,
        geo=geo, act=act, go_off=go_off, lists=lists, xchg=xchg, xsem=xsem, k=k, tensors=tensors, hidden=hidden, chunks=list(chunks),
        logits_t=logits, token=token, candidates=candidates, stage_bytes=stage_bytes, hub_stage=hub_stage, block_w=block_w,
        outputs=list(outputs) if multi else None, rows=rows, tile_rows=tr)


def l1_bytes(p) -> dict:
    """Each core kind's circular-buffer bytes (what the op adds to a core's L1 beside the L1 tensors it is given)."""

    return {"streamer": sum(cb.total_size for cb in p.stream_cbs), "hub": sum(cb.total_size for cb in p.hub_cbs)}


def check(p):
    plan, geo = p.plan, p.geo
    if len(p.chunks) != len(plan.chunks):
        raise RuntimeError(f"{len(p.chunks)} chunk tensors for a plan of {len(plan.chunks)}")
    for c, (t, ch) in enumerate(zip(p.chunks, plan.chunks)):
        shape = tuple(int(v) for v in t.shape)
        if shape != (1, 1, ref.HIDDEN, ch.tiles * ref.TILE) or t.layout != ttnn.TILE_LAYOUT or t.dtype != p.f_dtype:
            raise RuntimeError(f"chunk {c} is {shape} {t.dtype} {t.layout}, expected [1, 1, {ref.HIDDEN}, {ch.tiles * ref.TILE}] {p.f_dtype} TILE")
        spec = t.memory_config().shard_spec
        if int(spec.shape[0]) != ref.HIDDEN or spec.orientation != ttnn.ShardOrientation.ROW_MAJOR or spec.grid.num_cores() != plan.banks:
            raise RuntimeError(f"chunk {c}: a bank shard must hold the {ref.HIDDEN} rows of its columns, row-major, on {plan.banks} banks")
    rows = getattr(p, "rows", 1)
    if rows > 1:
        if p.topk or p.lead:
            raise RuntimeError(f"{rows} rows: the logits or several outputs, standalone (no top-k, no lead)")
        if image_bytes(rows) > p.go_off:
            raise RuntimeError(f"{rows} rows: the activation image takes {image_bytes(rows)} bytes, and the GO word lies at {p.go_off}")
    if p.outputs is not None:
        for c, (t, ch) in enumerate(zip(p.outputs, plan.chunks)):
            shape = tuple(int(v) for v in t.shape)
            mc = t.memory_config()
            want = (1, 1, 1, ch.tiles * ref.TILE) if rows == 1 else (1, rows, 1, ch.tiles * ref.TILE)
            if shape != want or t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(f"output {c} is {shape} {t.dtype}, expected BF16 TILE {list(want)}")
            if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED or mc.buffer_type != ttnn.BufferType.DRAM:
                raise RuntimeError(f"output {c} must be DRAM interleaved (the writer reads every output through one accessor), got {mc}")
            if fp.accessor_args(t) != fp.accessor_args(p.outputs[0]):
                raise RuntimeError(f"output {c}'s accessor differs from output 0's")
    elif plan.pages * ref.TILE != ref.LOCAL_VOCAB:
        raise RuntimeError(f"the chunks hold {plan.pages * ref.TILE} vocabulary entries a chip, not {ref.LOCAL_VOCAB}")
    if tuple(int(v) for v in p.hidden.shape) != (1, 1, rows, ref.HIDDEN) or p.hidden.dtype != ttnn.bfloat16 or p.hidden.layout != ttnn.TILE_LAYOUT:
        raise RuntimeError(f"the hidden state must be BF16 TILE [1, 1, {rows}, {ref.HIDDEN}], got {tuple(p.hidden.shape)} {p.hidden.dtype}")
    if p.logits and p.outputs is None:
        t = p.logits_t
        if tuple(int(v) for v in t.shape) != (1, 1, rows, ref.LOCAL_VOCAB) or t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError(f"the logits must be BF16 TILE [1, 1, {rows}, {ref.LOCAL_VOCAB}] a chip, got {tuple(t.shape)} {t.dtype}")
    if p.topk:
        if tuple(int(v) for v in p.token.shape) != (1, 1, 1, ref.TILE) or p.token.dtype != ttnn.float32 or p.token.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError("the token row must be FP32 TILE [1, 1, 1, 32]")
        want = (1, 1, 1, 2 * ref.RING * p.k)
        if tuple(int(v) for v in p.candidates.shape) != want or p.candidates.dtype != ttnn.float32 or p.candidates.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"the candidate row must be FP32 ROW_MAJOR {list(want)}")
        if not (p.lists and p.xchg and p.xsem):
            raise RuntimeError("the top-k modes need the lists, the exchange slots and the exchange semaphore")
        fewest = min(sum(g.real for g in groups) for _, _, groups in plan.cores()) * ref.TILE
        if p.k > fewest:
            raise RuntimeError(f"k = {p.k} is more than a core's {fewest} candidates")
    cores = [c for cores in geo.cores_by_bank for c in cores]
    if tuple(geo.ctrl) in set(map(tuple, cores)):
        raise RuntimeError("the hub is also a streamer")
    if len(set(map(tuple, cores))) != len(cores):
        raise RuntimeError("a core streams for two banks")
    if p.f_ring % plan.group or p.f_ring // plan.group < p.f_depth + 1:
        raise RuntimeError(f"the ring ({p.f_ring} tiles) must hold whole groups of {plan.group}, more than the {p.f_depth} in flight")
    if not 0 <= p.lead < plan.group:
        raise RuntimeError(f"a lead of {p.lead} pages: less than a group of {plan.group}")
    if p.go_off % 16 or p.act % 16:
        raise RuntimeError("the activation region and its GO word must be 16-byte aligned")
    used = l1_bytes(p)
    if used["streamer"] > STREAMER_L1_BUDGET:
        raise RuntimeError(f"the streamer buffers take {used['streamer']} bytes, more than the {STREAMER_L1_BUDGET} free")
    return used


def streamer_kernels(p):
    source = STREAMER_KERNEL if getattr(p, "rows", 1) == 1 else ROWS_STREAMER_KERNEL
    return builder.unified_kernel(source, p.st, {"ncrisc": p.reader, "brisc": p.writer, "trisc": p.compute}, p.named, p.positional,
                                  p.compute_config)


def hub_kernels(p, rk, fwd=(), bwd=()):
    rt = {"ncrisc": [(p.hub_core, rk.hub_reader + list(bwd))], "brisc": [(p.hub_core, rk.hub_writer + list(fwd))], "trisc": [(p.hub_core, [])]}
    return builder.unified_kernel(HUB_KERNEL if getattr(p, "rows", 1) == 1 else ROWS_HUB_KERNEL, p.hub, rt, p.hub_named, p.hub_positional)


def program(p) -> ttnn.MeshProgramDescriptor:
    """The launch: one program a chip, the hub's fabric connections (top-k modes) on link ``p.link``."""

    check(p)
    stream = streamer_kernels(p)
    out = ttnn.MeshProgramDescriptor()
    nodes = [rk.node for rk in p.ranks]
    for rank, rk in enumerate(p.ranks):
        fwd, bwd, sems = [], [], list(p.sems)
        if p.topk:  # the connections' own semaphores join the seed's (as the route's programs take them)
            seed = fp.program_descriptor(stream + hub_kernels(p, rk), cbs=p.cbs, semaphores=p.sems)
            bwd = ttnn.setup_fabric_connection(rk.node, nodes[rank - 1], p.link, seed, p.hub_core) if rank > 0 else []
            fwd = ttnn.setup_fabric_connection(rk.node, nodes[rank + 1], p.link, seed, p.hub_core) if rank + 1 < len(nodes) else []
            sems = list(seed.semaphores)
        out[ttnn.MeshCoordinateRange(rk.coordinate, rk.coordinate)] = ttnn.ProgramDescriptor(
            kernels=stream + hub_kernels(p, rk, fwd, bwd), semaphores=sems, cbs=list(p.cbs))
    return out


def run(p):
    """One launch on the mesh (outputs in place)."""

    ttnn.generic_op(p.tensors, program(p))
