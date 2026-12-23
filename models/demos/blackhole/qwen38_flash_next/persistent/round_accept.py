# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The greedy accept of an MTP round on the device (stage D4, S3; wt/draft98-tmp/D4.md).

A round's verify pass gives the target's greedy token of each of its R rows, g_0 .. g_{R-1}; the drafter gave d_1 .. d_{R-1}.  The accept
keeps drafts while d_{i+1} == g_i (``mtp5.accept_greedy``, production's ``decide_greedy``): a drafts are kept, the round emits d_1 .. d_a and
g_a, and the commit keeps a + 1 rows.  Here that decision is one program on one core a chip (``kernels/draft_accept.cpp``), on device rows:

  verify    R token rows (FP32 TILE [1, 1, 1, 32], lane 0 = g_i): what the LM head's top-k launch or today's device argmax chain leaves;
  drafts    one token-rows tile, lanes 0 .. R-2 = d_1 .. d_{R-1} (``gather_lanes``: ``kernels/draft_lanes.cpp``, stage D4 S1);
  n         a UINT32 scalar, a + 1: the form of the rows program's commit scalar (``qsa_rows.op`` ``n_tensor``), so the QSA commits can read it;
  accepted  an FP32 TILE [1, 1, 1, 1] scalar, a: production's accept count, the input of its selectors (``gdn_rows_scan.run_pick``);
  next      a token row, lane 0 = g_a: the next round's last token, in the form the embedding takes;
  emitted   a token-rows tile, lanes 0 .. a = d_1 .. d_a, g_a: the one small row the host reads a round.

``DeviceAccept.round(drafts, argmaxes)`` is the host-fed form the round engine uses today (``rounds.py --accept device``): the host uploads
the drafts and the verify rows' tokens as token rows (the embedding's own ``upload_token_row``), the device gathers the draft row and
decides, and the host reads n, next and emitted back.  ``DeviceAccept.decide(verify_rows, draft_row)`` is the device-fed form: no upload.

Nothing here imports ttnn or torch when the module is imported."""

from __future__ import annotations

import struct

KDIR = "models/demos/blackhole/qwen38_flash_next/persistent/kernels/"
LANES_KERNEL, ACCEPT_KERNEL, CONV_KERNEL = KDIR + "draft_lanes.cpp", KDIR + "draft_accept.cpp", KDIR + "conv_commit.cpp"
CONV_CORES = 40  # the conv commit's cores (its column tiles split over them; production's state pick runs on 48)
CB_STAGE, STAGE_BYTES, LANES_MAX = 0, 4096, 16


def fp32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def host_accept(drafts, argmaxes, lanes: int = LANES_MAX, fill: int = 0) -> tuple[int, int, list[int]]:
    """What ``draft_accept.cpp`` writes, on the host: (n = a + 1, the next token, the emitted row's first ``lanes`` lanes)."""

    drafts, argmaxes = [int(d) for d in drafts], [int(g) for g in argmaxes]
    if len(argmaxes) != len(drafts) + 1 or not 2 <= len(argmaxes) <= LANES_MAX:
        raise ValueError(f"{len(drafts)} drafts and {len(argmaxes)} verify rows: R - 1 and R, R from 2 to {LANES_MAX}")
    a = 0
    while a < len(drafts) and drafts[a] == argmaxes[a]:
        a += 1
    row = drafts[:a] + [argmaxes[a]] + [fill] * (lanes - a - 1)
    return a + 1, argmaxes[a], row


def _one_core():
    import ttnn

    core = ttnn.CoreCoord(0, 0)
    return core, ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])


def gather_lanes(rows, out, fill: float = 0.0) -> None:
    """Lane 0 of each token row of ``rows`` into lanes 0 .. len(rows) - 1 of the token-rows tile ``out``, one program (``draft_lanes.cpp``)."""

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    rows = list(rows)
    if not 1 <= len(rows) <= LANES_MAX:
        raise ValueError(f"{len(rows)} token rows: 1 to {LANES_MAX}")
    core, one = _one_core()
    runtime = [t.buffer_address() for t in rows] + [out.buffer_address(), fp32_bits(fill)]
    kernel = fp.reader_kernel(LANES_KERNEL, one, fp.accessor_args(rows[0]) + fp.accessor_args(out), [(core, runtime)],
                              named={"cb_stage": CB_STAGE, "rows": len(rows)})
    fp.run_program(rows + [out], fp.program_descriptor([kernel], cbs=[fp.cb_descriptor(CB_STAGE, ttnn.bfloat16, STAGE_BYTES, 1, one)]))


def conv_tiles(shape, rows: int, launch_width=None) -> int:
    """One tile high per chip. Only the direct launch reserves a full tile of logical rows."""
    height = rows if launch_width is None else 32
    if (len(shape) != 4 or tuple(shape[:3]) != (1, 1, height) or not 1 <= rows <= 16
            or shape[3] <= 0 or shape[3] % 32 or (launch_width is not None and shape[3] != launch_width)):
        raise ValueError(f"invalid per-chip conv source {shape} for {rows} rows and launch width {launch_width}")
    return shape[3] // 32


def conv_commit(accepted, qkv, slots, *, launch_width=None) -> None:
    """A GDN layer's conv slots by the device's accept count (stage D4 S4; ``kernels/conv_commit.cpp``): for r = 0 .. a, row r of ``qkv``
    (BF16 TILE [1, 1, R, W] or direct launch [1, 1, 32, W] a chip: the verify pass's q|k|v rows) becomes ``slots[r]`` (BF16 TILE [1, 1, 1, W]: the conv slot of token
    position + r; the same tensor may stand for two rows, and the later kept row is then the slot's).  ``accepted``: FP32 TILE
    [1, 1, 1, 1], a.  One data-movement program; the slots keep their addresses, and their topology is put back as it was."""

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    slots = list(slots)
    shape = tuple(int(v) for v in qkv.shape)
    rows = len(slots)
    tiles = conv_tiles(shape, rows, launch_width)
    width = shape[3]
    if tuple(accepted.shape) != (1, 1, 1, 1) or accepted.dtype != ttnn.float32:
        raise ValueError(f"the accept count must be FP32 [1, 1, 1, 1], got {tuple(accepted.shape)} {accepted.dtype}")
    if qkv.dtype != ttnn.bfloat16 or qkv.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"the q|k|v rows must be BF16 TILE, got {shape} {qkv.dtype} {qkv.layout}")
    if qkv.memory_config().buffer_type != ttnn.BufferType.DRAM or qkv.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"the q|k|v rows must be interleaved in DRAM (the kernel reads a tile a page), got {qkv.memory_config()}")
    for s in slots:
        mc = s.memory_config()
        if (tuple(int(v) for v in s.shape) != (1, 1, 1, width) or s.dtype != ttnn.bfloat16 or s.layout != ttnn.TILE_LAYOUT
                or mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED):
            raise ValueError(f"a conv slot must be BF16 TILE [1, 1, 1, {width}] interleaved in DRAM, got {tuple(s.shape)} {s.dtype} {s.layout} {mc}")
        if fp.accessor_args(s) != fp.accessor_args(slots[0]):
            raise ValueError("the conv slots' accessors differ")
    work = fp.split_work(tiles, qkv.device(), cores=min(CONV_CORES, tiles))
    cores = fp.core_rectangle(work, qkv.device())
    cta = [rows, *fp.accessor_args(accepted), *fp.accessor_args(qkv), *fp.accessor_args(slots[0])]
    addrs = [s.buffer_address() for s in slots]
    cbs = [fp.cb_descriptor(0, ttnn.float32, fp.TILE_BYTES[ttnn.float32], 1, cores), fp.cb_descriptor(1, ttnn.bfloat16, fp.TILE_BYTES[ttnn.bfloat16], 1, cores),
           fp.cb_descriptor(2, ttnn.bfloat16, 128 * 16, 1, cores)]
    kernel = fp.reader_kernel(CONV_KERNEL, cores, cta, [(w.core, [accepted.buffer_address(), qkv.buffer_address(), w.start, w.count, *addrs]) for w in work])
    unique = list({id(s): s for s in slots}.values())
    kept = [s.tensor_topology() for s in unique]
    fp.run_program([accepted, qkv, *unique], fp.program_descriptor([kernel], cbs))
    for s, topology in zip(unique, kept):  # generic_op imputes an output's topology from all its inputs
        s.update_tensor_topology(topology)


class DeviceAccept:
    """The accept's resident tensors (the draft row, next, emitted, the n scalar) and its program for rounds of ``rows`` rows.  ``embedding``:
    the served model's (its ``upload_token_row`` makes every token row, with the placement the embedding's contract checks)."""

    def __init__(self, mesh, embedding, rows: int, fill: float = 0.0):
        import torch

        import ttnn

        if not 2 <= rows <= LANES_MAX:
            raise ValueError(f"{rows} rows: 2 to {LANES_MAX}")
        self.mesh, self.embedding, self.rows, self.fill = mesh, embedding, rows, fill
        self.drafts, self.next, self.emitted = (embedding.upload_token_row(0) for _ in range(3))
        self.topology = self.next.tensor_topology()
        self.n = ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        self.n_topology = self.n.tensor_topology()
        self.accepted = ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                                        memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        self.accepted_topology = self.accepted.tensor_topology()
        self.rounds = 0

    def decide(self, verify_rows, draft_row=None) -> None:
        """One program: the R verify token rows and the draft row -> n, next, emitted (rewritten every call)."""

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

        verify_rows = list(verify_rows)
        draft_row = self.drafts if draft_row is None else draft_row
        if len(verify_rows) != self.rows:
            raise ValueError(f"{len(verify_rows)} verify rows, the accept is built for {self.rows}")
        core, one = _one_core()
        runtime = [t.buffer_address() for t in verify_rows] + [draft_row.buffer_address(), self.next.buffer_address(), self.emitted.buffer_address(),
                                                               self.n.buffer_address(), fp32_bits(self.fill), self.accepted.buffer_address()]
        kernel = fp.reader_kernel(ACCEPT_KERNEL, one, fp.accessor_args(self.next) + fp.accessor_args(self.n) + fp.accessor_args(self.accepted), [(core, runtime)],
                                  named={"cb_stage": CB_STAGE, "rows": self.rows})
        fp.run_program(verify_rows + [draft_row, self.next, self.emitted, self.accepted, self.n],
                       fp.program_descriptor([kernel], cbs=[fp.cb_descriptor(CB_STAGE, ttnn.bfloat16, STAGE_BYTES, 1, one)]))
        for t in (self.next, self.emitted):  # generic_op imputes an output's topology from all its inputs
            t.update_tensor_topology(self.topology)
        self.n.update_tensor_topology(self.n_topology)
        self.accepted.update_tensor_topology(self.accepted_topology)
        self.rounds += 1

    def _same(self, values, what: str):
        if any(v != values[0] for v in values):
            raise RuntimeError(f"the chips' {what} differ: {values}")
        return values[0]

    def read_accepted(self) -> float:
        """The accept count's float scalar (a), read back; the chips must agree."""

        import ttnn

        return self._same([float(ttnn.to_torch(t).reshape(-1)[0].item()) for t in ttnn.get_device_tensors(self.accepted)], "accept counts")

    def read(self) -> tuple[int, int, list[int]]:
        """(n, the next token, the emitted row's first n lanes), read back (blocking); the chips must agree."""

        import ttnn

        n = self._same([int(ttnn.to_torch(t).reshape(-1)[0].item()) for t in ttnn.get_device_tensors(self.n)], "n scalars")
        nxt = self._same([int(ttnn.to_torch(t).reshape(-1)[0].item()) for t in ttnn.get_device_tensors(self.next)], "next tokens")
        row = self._same([[int(v) for v in ttnn.to_torch(t).reshape(-1)[:LANES_MAX].tolist()] for t in ttnn.get_device_tensors(self.emitted)], "emitted rows")
        return n, nxt, row[: max(0, min(n, LANES_MAX))]

    def round(self, drafts, argmaxes) -> tuple[int, int, list[int]]:
        """The host-fed round: ``drafts`` [d_1 .. d_{R-1}] and ``argmaxes`` [g_0 .. g_{R-1}] uploaded as token rows, the draft row gathered and
        the accept decided on the device -> ``read()``."""

        import ttnn

        drafts, argmaxes = [int(d) for d in drafts], [int(g) for g in argmaxes]
        if len(argmaxes) != self.rows or len(drafts) != self.rows - 1:
            raise ValueError(f"{len(drafts)} drafts and {len(argmaxes)} verify rows for rounds of {self.rows}")
        up = [self.embedding.upload_token_row(t) for t in drafts + argmaxes]
        try:
            gather_lanes(up[: len(drafts)], self.drafts, self.fill)
            self.drafts.update_tensor_topology(self.topology)
            self.decide(up[len(drafts) :])
            return self.read()
        finally:
            for t in up:
                ttnn.deallocate(t)

    def close(self) -> None:
        import ttnn

        for t in (self.drafts, self.next, self.emitted, self.n, self.accepted):
            ttnn.deallocate(t)
