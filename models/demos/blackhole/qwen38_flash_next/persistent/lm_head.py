# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Flash-Next's schedule for the fused lm_head op (``b1/fused_ops/lm_head``): today's LM head (``ttnn/embedding.py``
``Qwen38TTNNLMHead.__call__``: an all-gather of the hidden state, a move to width-sharded L1, eight DRAM-sharded linears, eight
moves to DRAM and a concat; then ``greedy_token``'s argmax chain and host resolve) becomes the all-gather and one launch.

A STUB, not yet run on the chips and not wired into ``full.py``.  The flag I would add to ``full.py``:

    ap.add_argument("--lm-head", default="today", choices=("today", "logits", "both"),
                    help="the LM head as one launch (b1/fused_ops/lm_head): 'logits' writes today's logits; 'both' also the "
                         "greedy token and the candidate row, merged across the chips on the hubs")
    ...
    if a.lm_head != "today":
        lm_head.LmHead(model, mode=a.lm_head).install()

``install`` puts a stand-in at ``model.model_io.lm_head``: calling it runs the op and returns today's ``Qwen38ShardedLogits``
(the same tensor layout and topology), and in mode ``both`` its ``greedy_token`` reads the op's token row instead of running
today's argmax chain.  Every other attribute is today's LM head's.  ``uninstall`` puts today's back.

Stage 3 (one persistent program, BUILDER-NOTES 9.2): the terminal mixer runs as the last layer's route tail (the same pattern as
the route's GR read), its hidden state is gathered on the hubs as the GDN projection's input is, and the streamers stream the
vocabulary in the same launch, sharing the route's F ring; then ``act`` is OneShot's activation region, ``lists`` the route hub's
X4 region (free by then), ``xchg`` its TAIL region (unused today), and the fabric is the route hub's own connection on link 0.
This stub keeps the op standalone: regions of its own and the fabric on link 0, which is free while it runs."""

from __future__ import annotations

import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent import bench
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import op
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import reference as ref
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp


class Regions:
    """The op's L1 regions and exchange semaphore, allocated once: the activation region on the streamers (GO at its
    ACT_GO, as OneShot's), the lists and stamps and the exchange slots on the hub, and the global semaphore.

    L1 tensors are allocated in lockstep on every core, and the one-program route's circular buffers leave no room for the
    op's own 34 KB (`persist-lmblockq`, 2026-12-19: a clash at 887,872 against buffers ending at 900,608).  So ``act_t``, when
    given, is OneShot's activation region (the same size and GO word; both hubs reset GO to 0 at the end of their launch, and
    the next launch rewrites every activation it reads), and ``topk=False`` (logits mode) allocates no lists, stamps or
    exchange slots."""

    def __init__(self, mesh, geo, k: int = ref.TOPK, act_t=None, topk: bool = True):
        self.act_t = act_t if act_t is not None else fl.sharded_l1(mesh, geo.streamers, fl.ACT_BYTES)
        self.lists_bytes = len(geo.streamers) * 8 * k
        self.hub_t = fl.sharded_l1(mesh, [geo.ctrl], self.lists_bytes + 64) if topk else None
        self.xchg_t = fl.sharded_l1(mesh, [geo.ctrl], ref.RING * 8 * k) if topk else None
        self.xsem = ttnn.create_global_semaphore(mesh, bench.crs([geo.ctrl]), 0)
        self.act = self.act_t.buffer_address()
        self.hub = self.hub_t.buffer_address() if topk else 0
        self.xchg = self.xchg_t.buffer_address() if topk else 0
        self.stamps = self.hub + self.lists_bytes if topk else 0
        self.tensors = [t for t in (self.act_t, self.hub_t, self.xchg_t) if t is not None]

    def kwargs(self) -> dict:
        return dict(act=self.act, go_off=fl.ACT["ACT_GO"], lists=self.hub, xchg=self.xchg, xsem=int(ttnn.get_global_semaphore_address(self.xsem)),
                    stamps=self.stamps)


class RowsAct:
    """The activation region of the op's rows launches (``op.parts(rows=R)``: the LM head at R rows, the PLE's projections at R
    rows).  The image of R rows is ``op.image_bytes(R)`` bytes.  Up to four rows it lies below the GO word of OneShot's
    activation region (``act_t``; it ends before the region's ids slot, which the install zeroes and nothing of the op writes),
    so the launch takes that region as the one-row launch does.  From five rows it does not fit, and the launches take a region
    of their own: the image and a GO word after it (uploaded from zeros on the streamers, which are the cores that read its GO
    word).  ``reserve`` asks for it and ``allocate`` makes it.  L1 is allocated in lockstep, so it is 41,024 more bytes of L1
    on every core, and P_1's one-row launches do not have that room: on the chips a one-row GDN route launch's buffers ended
    320 bytes above the lowest L1 tensor with the region live.  So the region lives only while P_R is in: rows_served
    allocates it at the switch to P_R with the rig's other L1 tensors and frees it at the switch to P_1 (``release``).  It
    must come back at the same address, which the traces of a pass hold; ``allocate`` raises if it does not."""

    def __init__(self, mesh, geo, act_t):
        self.mesh, self.geo, self.act_t = mesh, geo, act_t
        self.own, self.own_rows, self.address = None, 0, None

    def fits(self, rows: int) -> bool:
        return self.act_t is not None and op.image_bytes(rows) <= fl.ACT["ACT_IDS"]

    def reserve(self, rows: int) -> None:
        """Ask for launches at ``rows`` rows: a region of its own when OneShot's is too small (``allocate`` makes it)."""

        if self.fits(rows) or (self.own_rows and op.image_bytes(rows) <= op.image_bytes(self.own_rows)):
            return
        if self.address is not None:
            raise RuntimeError(f"the rows activation region holds {self.own_rows} rows; {rows} were asked for after it was allocated")
        self.own_rows = rows

    def allocate(self):
        """The region of its own, if ``reserve`` asked for one (else None): a new L1 tensor, not inside a trace.  Whoever calls
        frees it (``release``; rows_served's rig frees it with its own L1 tensors at the switch to P_1)."""

        if not self.own_rows:
            return None
        self.own = fl.sharded_l1(self.mesh, self.geo.streamers, op.image_bytes(self.own_rows) + 64)
        address = int(self.own.buffer_address())
        if self.address is not None and address != self.address:
            raise RuntimeError(f"the rows activation region came back at {address}, not {self.address}: the traces of a pass hold the old address")
        self.address = address
        return self.own

    def release(self, deallocate: bool = True) -> None:
        """The region is gone (``deallocate`` False: its owner freed it), so that P_1's launches have its L1."""

        if self.own is not None and deallocate:
            ttnn.deallocate(self.own)
        self.own = None

    def region(self, rows: int):
        """-> (the L1 tensor the launch lists, the image's address, the GO word's offset from it)."""

        if self.fits(rows):
            return self.act_t, int(self.act_t.buffer_address()), fl.ACT["ACT_GO"]
        if not self.own_rows or op.image_bytes(rows) > op.image_bytes(self.own_rows):
            raise RuntimeError(f"no activation region for {rows} rows (RowsAct.reserve)")
        if self.own is None:
            raise RuntimeError(f"the activation region for {rows} rows is not allocated (RowsAct.allocate, at the switch to P_R)")
        return self.own, int(self.own.buffer_address()), op.image_bytes(self.own_rows)


class FusedLmHead:
    """Stands in for today's ``Qwen38TTNNLMHead`` (``today``): the call runs the op, the rest is today's."""

    def __init__(self, today, mode: str, geo, regions: Regions, block_w: int = 0):
        self._today, self._mode, self._geo, self._regions, self._block_w = today, mode, geo, regions, block_w
        self._rows_act = None  # RowsAct once ``enable_rows`` ran: calls of 2 to ``_rows_max`` rows run the op's rows form
        self._rows_max = 0
        mesh = today.mesh_device
        self._token = fp.allocate([1, 1, 1, ref.TILE], ttnn.float32, ttnn.TILE_LAYOUT, mesh) if mode == "both" else None
        self._candidates = fp.allocate([1, 1, 1, 2 * ref.RING * ref.TOPK], ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh) if mode == "both" else None
        self._last = None  # the logits tensor whose token the token row holds

    def __getattr__(self, name):
        return getattr(self._today, name)

    def __call__(self, hidden_shard):
        from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import TP_AXIS, VOCAB_SIZE, Qwen38ShardedLogits

        today = self._today
        rows = int(hidden_shard.shape[2])
        if 2 <= rows <= self._rows_max:  # opt-in (enable_rows): the verify pass's rows in one launch
            return self._call_rows(hidden_shard, rows)
        if rows != 1:  # the op runs one row (decode); prefill keeps today's head
            return today(hidden_shard)
        # The logits hub reads the gathered row once, before releasing the
        # streamers. Keep these 80 tiles in interleaved L1 until it launches.
        target = ttnn.L1_MEMORY_CONFIG if self._mode == "logits" else ttnn.DRAM_MEMORY_CONFIG
        full_hidden = ttnn.all_gather(hidden_shard, dim=3, cluster_axis=TP_AXIS, memory_config=target)
        logits = fp.allocate([1, 1, 1, ref.LOCAL_VOCAB], ttnn.bfloat16, ttnn.TILE_LAYOUT, today.mesh_device)
        # Five streamers per bank. Four reads each gave the best tested
        # logits throughput on the 1x4 mesh. Leave candidate generation
        # and other users of the shared op at their existing depth.
        depth = 4 if self._mode == "logits" else op.F_DEPTH
        p = op.parts(today.mesh_device, self._geo, today.weights.lm_head_chunks, full_hidden, mode=self._mode, logits=logits,
                     token=self._token, candidates=self._candidates, block_w=self._block_w, f_depth=depth,
                     **self._regions.kwargs())
        ttnn.generic_op(p.tensors + self._regions.tensors, op.program(p))
        ttnn.deallocate(full_hidden)
        today._mark_vocab_shard(logits, rows=1)  # today's topology and contract check
        self._last = logits if self._mode == "both" else None
        return Qwen38ShardedLogits(tensor=logits, vocab_ranges=today.weights.vocab_ranges, global_shape=(1, 1, 1, VOCAB_SIZE))

    def enable_rows(self, rows: int, rows_act: RowsAct | None = None) -> RowsAct:
        """Calls of 2 to ``rows`` hidden rows run the op's rows form (off until this is called; mode ``logits`` only).  The
        rows share one read of the vocabulary; each row's sums are the one-row launch's (the same K blocks)."""

        if self._mode != "logits":
            raise ValueError(f"the LM head at R rows writes the logits alone (mode 'logits'), this one is mode {self._mode!r}")
        if not 2 <= rows <= op.ROWS_MAX:
            raise ValueError(f"the LM head at R rows: 2 to {op.ROWS_MAX} rows, got {rows}")
        if self._rows_act is None:
            self._rows_act = rows_act if rows_act is not None else RowsAct(self._today.mesh_device, self._geo, self._regions.act_t)
        self._rows_act.reserve(rows)
        self._rows_max = max(self._rows_max, rows)
        return self._rows_act

    def disable_rows(self) -> None:
        self._rows_max = 0

    def _call_rows(self, hidden_shard, rows: int):
        from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import TP_AXIS, VOCAB_SIZE, Qwen38ShardedLogits

        today = self._today
        full_hidden = ttnn.all_gather(hidden_shard, dim=3, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        logits = fp.allocate([1, 1, rows, ref.LOCAL_VOCAB], ttnn.bfloat16, ttnn.TILE_LAYOUT, today.mesh_device)
        region, act, go_off = self._rows_act.region(rows)
        p = op.parts(today.mesh_device, self._geo, today.weights.lm_head_chunks, full_hidden, mode="logits", logits=logits,
                     block_w=self._block_w, act=act, go_off=go_off, rows=rows)
        ttnn.generic_op(p.tensors + [region], op.program(p))
        ttnn.deallocate(full_hidden)
        today._mark_vocab_shard(logits, rows=rows)  # today's topology and contract check
        return Qwen38ShardedLogits(tensor=logits, vocab_ranges=today.weights.vocab_ranges, global_shape=(1, 1, rows, VOCAB_SIZE))

    def greedy_token(self, logits) -> torch.Tensor:
        if self._last is None or logits.tensor is not self._last:
            return self._today.greedy_token(logits)
        row = ttnn.to_torch(ttnn.get_device_tensors(self._token)[0]).reshape(-1)
        return torch.tensor([[[int(row[0].item())]]], dtype=torch.int64)

    def candidate_row(self):
        """Mode ``both``: the replicated FP32 [1, 1, 1, 256] row of the last call (today's sampling candidate row's layout)."""

        return self._candidates


def today_block_w(today) -> int:
    """Today's chunk matmuls' K block (``in0_block_w``, one for every chunk), which the op replays to give today's bits."""

    widths = {int(c.in0_block_w) for c in today.chunk_program_configs}
    if len(widths) != 1:
        raise RuntimeError(f"today's LM-head chunks have K blocks {sorted(widths)}, the op replays one")
    return widths.pop()


class LmHead:
    def __init__(self, model, mode: str = "logits", blocks: str = "today", act_t=None):
        """``blocks``: 'today' replays today's K blocks (the logits bit-equal to today's head); 'none' sums K straight through
        in fp32 (closer to float64, not today's bits)."""

        if mode not in ("logits", "both"):
            raise ValueError("the schedule runs the op in mode 'logits' or 'both' (the logits row is part of today's contract)")
        if blocks not in ("today", "none"):
            raise ValueError(f"blocks is 'today' or 'none', got {blocks!r}")
        self.model, self.mode, self.blocks, self.act_t = model, mode, blocks, act_t
        self._installed = None

    def install(self):
        if self._installed is not None:
            raise RuntimeError("lm_head is already installed")
        io = self.model.model_io
        today = io.lm_head
        geo = bench.geometry(today.mesh_device, fl.R)
        block_w = today_block_w(today) if self.blocks == "today" else 0
        regions = Regions(today.mesh_device, geo, act_t=self.act_t, topk=self.mode != "logits")
        io.lm_head = FusedLmHead(today, self.mode, geo, regions, block_w=block_w)
        self._installed = today

    def uninstall(self):
        if self._installed is None:
            return
        self.model.model_io.lm_head = self._installed
        self._installed = None
