# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Stage D3 of the MTP draft layer (wt/draft98-tmp/DRAFT-LAUNCH.md section 6, wt/draft98-tmp/D3.md): a draft row end to end on the device,
and an extension chain of draft rows with no host step between them.

A draft row is six pieces, in this order (``Kit.row``):

  embed   the token row on the device -> its embedding.  ``--embed fused`` (the default): one program on a hidden-sharded copy of the table
          (``embed_row.py``, lane serve128's); ``eager``: ``embedding.embed_device_token``, today's chain, which the served decode traces;
  fuse    the input fusion as one program a chip (``b1/fused_ops/mtp_fuse`` ``Fuse``, stage D2).  ``--fuse-form eager`` (the default): the
          program cuts each projection to BF16 and the eager mixer's own ``ttnn.add`` sums them (the mixer's three cuts); ``once``: one cut;
  read    the MTP layer's attention GR read.  NO DEVICE FORM YET: it is today's eager read (``attention_gr.read``), inside the trace.  A lead
          launch for a QSA layer (DRAFT-LAUNCH section 2) is not built;
  launch  the MTP layer as a launch of the draft program (stage D1, ``mtp_launch.install``): the attention and the route in one ``generic_op``;
  mixer   the MTP final mixer (the fused ``final_mixer`` program the served build already runs for the target);
  head    the LM head as one launch in its top-k mode (``b1/fused_ops/lm_head`` mode ``topk``): the hubs merge the shards' lists and write the
          greedy token into a token row on the device (FP32 TILE [1, 1, 1, 32], lane 0 the id: today's TOKEN_ROW, the embedding's input).
          ``head="eager"`` keeps the served logits launch and today's device argmax chain (``greedy_candidates``, ``resolve_greedy_on_device``).

Row k + 1 of a chain embeds row k's token row and fuses it with row k's residual, both device tensors: the host does nothing between rows.

What the host still does, and where: it writes the position scalars BEFORE a trace (one UINT32 scalar a row of the chain; the launch reads its
position from the scalar it is handed, so a chain's rows read three scalars), it uploads the first row's token and root, and it reads the token
rows back AFTER the rows (for the record: the table of drafts).  The hub's and the streamers' constants are NOT written again before a launch
(``mtp_launch.refresh`` is off, ``backend.mtp_refresh = False``): a trace cannot hold a host write, so the row is checked in the form it will be
served in, and ``CONSTANTS`` lines say how many cores had them overwritten.

``python -m ...mtp_row`` (``wt/draft98-tmp/d3.fish``) prints, on the served build with the MTP layer's launch installed:

  * ``KT part=draft_row_<piece>`` and ``KT part=draft_row``: each piece and one whole row as a trace replayed back to back at one position;
  * ``KT part=draft_chain3``: three rows in one trace (the row at P on an uploaded token and root, then two rows on the device token and residual);
  * the walk of the captured decode with device rows, twice: d_1 .. d_4 at every position against the eager drafter's table, the tokens a round
    the replay gives at R = 3 and 5, and whether the two walks are identical (``GATE`` lines, ``KT part=draft_agree``).

The drafts never change the target's output (the verify pass keeps only rows equal to the one-row decode): the gates are the accuracy gates of
DRAFT-LAUNCH section 0, not bit-equality."""

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from pathlib import Path

import numpy as np

from models.demos.blackhole.qwen38_flash_next.persistent import mtp_drafts, mtp_launch as ml, mtp_replay, rounds

PIECES = ("embed", "fuse", "read", "layer", "mixer", "gather", "head")
PIECE_TEXT = {
    "embed": "the token row on the device to its embedding",
    "fuse": "the input fusion, one mtp_fuse launch",
    "read": "the attention GR read ALONE, today's EAGER op (no device form yet); it is also inside the layer piece",
    "layer": "the eager attention GR read, the copy into the block tensor, the MTP layer's launch (attention and route) and the copy of its residual",
    "mixer": "the MTP final mixer (the fused program)",
    "gather": "the all-gather of the hidden row ALONE, an eager op (it is also inside the head piece)",
    "head": "the gather of the hidden row and the LM head launch that leaves the token on the device",
}
HEADS = ("topk", "eager")
HEAD_K = (8, 16, 32)  # the top-k head's list length: 8 k bytes a list, whole 64-byte grains (an L1-to-L1 write keeps the offset within 64)
EMBEDS = ("fused", "eager")  # the token row's embedding: one program on a hidden-sharded table (embed_row.py), or today's chain
FUSE_FORMS = ("once", "eager")
# Stage D4, S1 and S2 (wt/draft98-tmp/D4-PLAN.md, D4.md): the device state a round needs.
POSITIONS = ("host", "device")  # host: one scalar a row of a chain, written before the trace (D3); device: ONE scalar P_m, advanced by a device op a row
RINGS = ("none", "device")  # device: the MTP layer's ring slot saved before a round's extension rows and put back after them, by a program
KDIR = "models/demos/blackhole/qwen38_flash_next/persistent/kernels/"
LANES_KERNEL, RING_KERNEL = KDIR + "draft_lanes.cpp", KDIR + "ring_copy.cpp"
RING_BYTES = 4096  # a ring slot: 2,048 bytes of raw index keys (four rows of 128 fp32) and their swapped copy (qstep.py)
LANES_MAX = 16  # mtp_fuse's sum: one BF16 cut, or the eager mixer's three (b1/fused_ops/mtp_fuse/op.py FORMS)
HEAD_STAMPS = ("start", "the hidden row and GO sent", "every streamer's DONE seen", "this shard's lists merged", "the list sent to the peers",
               "the peers' lists in", "the token and candidate rows written", "end")
HEAD_NEXT = ("its own read of the hidden row and the multicast of it and GO", "the streamers' DONE (40)", "its own merge of the 40 lists",
             "its fabric send of the merged list", "the peers' lists (the exchange semaphore at 3)", "its own write of the token row",
             "its write barrier", "nothing: this launch finished, or it never started (a stall before the head leaves the launch before's stamps)")


def head_hang_lines(read, devices, ctrl_noc, stamps: int, xsem: int = 0) -> list[str]:
    """Where the LM head's hub stands (``lm_head_hub.hpp``'s eight wall-clock stamps, never cleared: the first stamp earlier than the one before it is
    another launch's), from raw L1 reads ``read(device, noc, address, nbytes) -> bytes``; and the exchange semaphore's value now."""

    out = []
    for c, d in enumerate(devices):
        w = np.frombuffer(read(d, ctrl_noc, stamps, 32), np.uint32)
        k = ml._reached(w)
        x = f"; exchange semaphore now {int(np.frombuffer(read(d, ctrl_noc, xsem, 4), np.uint32)[0])}" if xsem else ""
        out.append(f"HANG lm_head hub chip {c}: last stamp {k} ({HEAD_STAMPS[k]}); it waits next for {HEAD_NEXT[k]}{x}")
    return out


def head_span_lines(read, devices, ctrl_noc, stamps: int, mhz: list[float]) -> list[str]:
    """The LM head hub's stamps of the last launch as microseconds from its start, a chip."""

    out = []
    for c, d in enumerate(devices):
        w = np.frombuffer(read(d, ctrl_noc, stamps, 32), np.uint32)
        us = [((int(w[i]) - int(w[0])) % (1 << 32)) / mhz[c] for i in range(8)]
        out.append(f"mtp_row: D3 KERNEL lm_head hub chip {c}: start to end {us[7]:.1f} us (fed {us[1]:.1f}, every DONE {us[2]:.1f}, merged {us[3]:.1f}, "
                   f"sent {us[4]:.1f}, the peers' lists {us[5]:.1f}, token written {us[6]:.1f})")
    return out


def align64(address: int) -> int:
    """The first 64-byte aligned address at or above ``address`` (an L1-to-L1 NoC write lands at the source's offset within 64 bytes)."""

    return (int(address) + 63) & ~63


def chain_fits(position: int, rows: int) -> bool:
    """A chain of ``rows`` rows from ``position`` closes no block of four (a row at position mod 4 = 3 commits its block: a replay of the trace
    would find the ring after the commit, and its output would not repeat)."""

    return position >= 0 and rows >= 1 and position % 4 + rows - 1 < 3


class Kit:
    """The device pieces of a draft row on the served build with the MTP layer's launch installed (``mtp_launch.install``), and their resident
    tensors: mtp_fuse's weights, scales and output, the token rows, the position scalars, the top-k head's lists and exchange slots."""

    def __init__(self, backend, head: str = "topk", tokens: int = 4, log=print, fuse_form: str = "eager", head_k: int = 8,
                 embed: str = "fused", positions: str = "host", ring: str = "none"):
        if positions not in POSITIONS:
            raise ValueError(f"positions is one of {POSITIONS}, got {positions!r}")
        if ring not in RINGS:
            raise ValueError(f"ring is one of {RINGS}, got {ring!r}")
        if head not in HEADS:
            raise ValueError(f"head is one of {HEADS}, got {head!r}")
        if embed not in EMBEDS:
            raise ValueError(f"embed is one of {EMBEDS}, got {embed!r}")
        if head_k not in HEAD_K:
            raise ValueError(f"head_k is one of {HEAD_K}, got {head_k!r}")
        if fuse_form not in FUSE_FORMS:
            raise ValueError(f"fuse_form is one of {FUSE_FORMS}, got {fuse_form!r}")
        if tokens < 2:
            raise ValueError("a chain needs two token rows at least (a row reads one and writes another)")
        import torch

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent import bench, layer as fl, lm_head as lh, ple_proj
        from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import reference as lref
        from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import op as fo
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

        self.backend, self.mesh, self.log = backend, backend.mesh, log
        self.one, self.step = backend.installed.one, backend.installed.step
        self.ops = ml.ProbeMtp(backend, launch=True)  # production's objects: embedding, RoPE, the MTP layer and mixers, the harness's transfers
        self.geo = bench.geometry(self.mesh, fl.R)
        self.closed = False
        # The embedding.  "fused": lane serve128's one-program form (embed_row.py, kernels/embed_row.cpp; on the chips KT part=embed_fused eq=yes):
        # one core a chip reads lane 0 of the token row and copies that row of a hidden-sharded copy of the table (318 MB more DRAM a chip).  Here
        # it writes ONE branch (the kernel's ``branches`` = 1: the mixer takes [1, 1, 1, 640], the chain's result before its repeat) into a
        # resident row that was zeroed when made, so the rows of its tiles below row 0 stay zero.  A table that cannot be built, or that holds a
        # value whose sum with zero rows is not a copy, leaves today's chain in place with one line.
        self.embed_mode, self.table, self.embedded, self.embed_topology, self.embed_note = "eager", None, None, None, ""
        if embed == "fused":
            try:
                self._fused_table()
                self.embed_mode = "fused"
            except Exception as e:  # noqa: BLE001
                self.embed_note = f" (fused was asked for and refused: {type(e).__name__}: {str(e)[:200]})"
                log(f"mtp_row: D3 EMBED the one-program embedding is not used: {type(e).__name__}: {str(e)[:300]}; today's chain stays")
        # the input fusion (stage D2's op): its own copies of the mixer's two weights, the scales as one-row tiles
        mixer = self.ops.input_mixer
        w = ml.mixer_weights(mixer)
        weights = [ple_proj.sharded_copy(getattr(mixer.weights, name), self.mesh, fo.IN, fo.OUT) for name in fo.NAMES]
        self.f = fo.Fuse(self.mesh, self.geo, weights, fo.scale_rows(self.mesh, w["embedding_norm_scale"], w["hidden_norm_scale"]),
                         eps=float(mixer.weights.epsilon), form=fuse_form)
        self.fuse_form = fuse_form
        self.mixed_topology = self.f.output.tensor_topology()
        # the layer's route frees the row it is handed: not the op's resident output ("once"; with "eager" the row is the sum's own new tensor,
        # which the route frees as it freed the eager mixer's, and the resident tensors are never handed to it)
        self.one.protect.add(id(self.f.output))
        # the token rows: today's TOKEN_ROW (the embedding's own upload gives the placement its contract checks)
        self.tokens = [self.ops.embedding.upload_token_row(0) for _ in range(tokens)]
        self.token_topology = self.tokens[0].tensor_topology()
        # one position scalar a row of a chain, as QsaStep's own (the launch reads the scalar it is handed)
        self.pos = [ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)) for _ in range(tokens)]
        # D4 S1: the MTP position scalar P_m and its checkpoint (both as QsaStep's own scalar), and the row the round's drafts are gathered into
        scalar = lambda: ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,  # noqa: E731
                                         device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
        self.positions, self.pm, self.pm_saved = "host", None, None
        if positions == "device":
            if self.step.position_source != "device":
                raise RuntimeError("positions=device needs QWEN38_QSA_POS=device (the launch reads its position from a scalar)")
            self.pm, self.pm_saved, self.positions = scalar(), scalar(), "device"
        self.draft_row = self.ops.embedding.upload_token_row(0)
        # D4 S2: where the MTP layer's ring slot is, and the DRAM row it is saved in
        self.ring_mode, self.ring_t, self.ring_addr, self.ring_core, self.ring_note = "none", None, 0, None, ""
        try:
            from models.demos.blackhole.qwen38_flash_next.persistent import qstep

            q = list(self.step.layers).index(ml.MTP_LAYER)
            self.ring_addr, self.ring_core = int(self.step.base) + int(qstep.QH["RING"]) + q * RING_BYTES, tuple(self.step.hub2)
            if ring == "device":
                if self.ring_addr % 64:
                    raise RuntimeError(f"the ring slot at {self.ring_addr} is not at a 64-byte boundary")
                self.ring_t = ttnn.from_torch(torch.zeros((1, 1, 1, RING_BYTES // 4), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                              device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
                self.ring_mode = "device"
        except Exception as e:  # noqa: BLE001
            self.ring_note = f" (device was asked for and refused: {type(e).__name__}: {str(e)[:200]})"
            log(f"mtp_row: D4 RING the device save and restore is not used: {type(e).__name__}: {str(e)[:300]}")
        self.rope = self.ops.rope.for_position(0)  # today's layer wants cos and sin; the launch reads its own rotation tile and the position scalar
        # the head
        self.io_head = backend.model.model_io.lm_head  # the served stand-in (mode logits), or today's
        self.today = getattr(self.io_head, "_today", self.io_head)
        self.head_mode, self.hub_t, self.xchg_t, self.candidates, self.head_kwargs, self.head_tensors = head, None, None, None, {}, []
        self.stamps = self.xsem = 0
        # The draft token is the greedy argmax: the first entry of the merged lists whatever their length (a core's list and the hub's merges are
        # in greedy_tail's total order), so the lists may be as short as the 64-byte grain allows.  The hub's merge is k picks over 40 lists.
        self.head_k = k = int(head_k)
        if head == "topk":
            regions = getattr(self.io_head, "_regions", None)
            act_t = regions.act_t if regions is not None else getattr(self.one, "act_t", None)
            if act_t is None:
                raise RuntimeError("the top-k head needs an activation region (the served LM head launch's, or OneShot's)")
            xsem = regions.xsem if regions is not None else ttnn.create_global_semaphore(self.mesh, bench.crs([self.geo.ctrl]), 0)
            lists = len(self.geo.streamers) * 8 * k
            self.hub_t = fl.sharded_l1(self.mesh, [self.geo.ctrl], lists + 128)  # the lists, 64 bytes of stamps, 64 spare for the alignment
            self.xchg_t = fl.sharded_l1(self.mesh, [self.geo.ctrl], lref.RING * 8 * k + 64)
            hub, xchg = align64(self.hub_t.buffer_address()), align64(self.xchg_t.buffer_address())
            self.stamps, self.xsem = hub + lists, int(ttnn.get_global_semaphore_address(xsem))
            self.head_kwargs = dict(act=int(act_t.buffer_address()), go_off=fl.ACT["ACT_GO"], lists=hub, xchg=xchg, xsem=self.xsem, stamps=self.stamps)
            self.head_tensors = [act_t, self.hub_t, self.xchg_t]
            self.candidates = fp.allocate([1, 1, 1, 2 * lref.RING * k], ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, self.mesh)
            self.block_w = int(getattr(self.io_head, "_block_w", None) if hasattr(self.io_head, "_block_w") else lh.today_block_w(self.today))

    def describe(self) -> str:
        head = (f"top-k launch: lists at L1 {self.head_kwargs['lists']}, exchange slots at {self.head_kwargs['xchg']}, stamps at {self.stamps}, K blocks "
                f"{self.block_w}, lists of {self.head_k}" if self.head_mode == "topk" else "eager: the served logits launch and today's device argmax chain")
        return (f"mtp_row: D3 KIT hub {tuple(self.geo.ctrl)}; embed {self.embed_mode}{self.embed_note}; mtp_fuse notes at L1 {self.f.notes}, form {self.fuse_form}; head {head}; {len(self.tokens)} token rows, "
                f"{len(self.pos)} position scalars; position source {self.step.position_source}, positions {self.positions}; ring restore {self.ring_mode}{self.ring_note}; the constants refresh before a launch is "
                f"{'ON (host writes: no trace)' if getattr(self.backend, 'mtp_refresh', True) else 'off'}")

    # ---- the host's side: transfers and waits
    def sync(self) -> None:
        import ttnn

        ttnn.synchronize_device(self.mesh)

    def upload_token(self, token: int):
        return self.ops.embedding.upload_token_row(int(token))

    def token_values(self, k: int) -> list[int]:
        """Lane 0 of token row ``k`` on every chip (a blocking read)."""

        import ttnn

        return [int(ttnn.to_torch(t).reshape(-1)[0].item()) for t in ttnn.get_device_tensors(self.tokens[k])]

    def read_token(self, k: int) -> int:
        values = self.token_values(k)
        if len(set(values)) != 1:
            raise RuntimeError(f"the chips' token rows differ: {values}")
        return values[0]

    def bytes_of(self, tensor) -> bytes:
        """Every chip's copy of ``tensor`` as float32 bytes, in the chips' order (a blocking read; bf16 values are exact in float32)."""

        import ttnn

        return b"".join(ttnn.to_torch(t).float().contiguous().numpy().tobytes() for t in ttnn.get_device_tensors(tensor))

    def token_bytes(self, ks) -> bytes:
        return b"".join(self.bytes_of(self.tokens[k]) for k in ks)

    def host(self, tensor) -> np.ndarray:
        return self.ops._host(tensor)

    def release(self, *handles) -> None:
        self.ops.release(*handles)

    def write_positions(self, position: int, rows: int) -> None:
        """Before a trace: scalar j holds ``position + j`` (the host's only write for a chain's positions)."""

        import torch

        import ttnn

        if rows > len(self.pos):
            raise ValueError(f"{rows} rows, {len(self.pos)} position scalars")
        for j in range(rows):
            host = ttnn.from_torch(torch.full((1, 1, 1, 1), position + j, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
            ttnn.copy_host_to_device_tensor(host, self.pos[j])

    # ---- D4 S1: the position on the device
    def pm_write(self, position: int) -> None:
        """The host's one write of P_m (a walk's start, or before a trace): after it the rows advance it on the device."""

        import torch

        import ttnn

        host = ttnn.from_torch(torch.full((1, 1, 1, 1), int(position), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
        ttnn.copy_host_to_device_tensor(host, self.pm)

    def pm_value(self) -> int:
        """P_m read back (a blocking read); the chips must agree."""

        import ttnn

        values = [int(ttnn.to_torch(t).reshape(-1)[0].item()) for t in ttnn.get_device_tensors(self.pm)]
        if len(set(values)) != 1:
            raise RuntimeError(f"the chips' position scalars differ: {values}")
        return values[0]

    def advance(self) -> None:
        """P_m += 1 on the device: production's position advance (``ttnn/contracts.py``: add, then copy into the scalar)."""

        import ttnn

        advanced = ttnn.add(self.pm, 1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.copy(advanced, self.pm)
        ttnn.deallocate(advanced)

    # ---- D4 S2: the ring slot
    def ring_copy(self, restore: bool) -> None:
        """One program on the QSA hub's core a chip: the MTP layer's ring slot into the save row, or back (``kernels/ring_copy.cpp``)."""

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent import bench
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

        core = ttnn.CoreCoord(*self.ring_core)
        kernel = fp.reader_kernel(RING_KERNEL, bench.crs([self.ring_core]), fp.accessor_args(self.ring_t),
                                  [(core, [self.ring_addr, self.ring_t.buffer_address(), int(bool(restore))])], named={"bytes": RING_BYTES})
        fp.run_program([self.draft_row, self.ring_t], fp.program_descriptor([kernel]))  # generic_op wants two tensors; the kernel reads the save row alone

    def ring_bytes(self) -> bytes:
        """The ring slot of every chip as the host reads it (a blocking read; the check's, not the round's)."""

        from models.demos.blackhole.qwen38_flash_next.persistent import qstep

        geo = self.step.geo
        return b"".join(bytes(qstep.read(d, geo.ctrl_noc, self.ring_addr, RING_BYTES)) for d in geo.device_ids)

    def checkpoint(self) -> None:
        """Before a round's extension rows, on the device: P_m and the ring slot kept."""

        import ttnn

        if self.pm is not None:
            ttnn.copy(self.pm, self.pm_saved)
        if self.ring_mode == "device":
            self.ring_copy(False)

    def rollback(self) -> None:
        """After a round's extension rows, on the device: P_m and the ring slot as ``checkpoint`` kept them."""

        import ttnn

        if self.pm is not None:
            ttnn.copy(self.pm_saved, self.pm)
        if self.ring_mode == "device":
            self.ring_copy(True)

    def lanes(self, ks, fill: float = 0.0) -> None:
        """The tokens of token rows ``ks`` (lane 0 of each) into lanes 0 .. len(ks) - 1 of ``draft_row``, one program (``kernels/draft_lanes.cpp``)."""

        import struct

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent import embed_row as er
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

        ks = [int(k) for k in ks]
        if not 1 <= len(ks) <= LANES_MAX:
            raise ValueError(f"{len(ks)} token rows: 1 to {LANES_MAX}")
        rows = [self.tokens[k] for k in ks]
        core = ttnn.CoreCoord(0, 0)
        one = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        runtime = [t.buffer_address() for t in rows] + [self.draft_row.buffer_address(), struct.unpack("<I", struct.pack("<f", fill))[0]]
        kernel = fp.reader_kernel(LANES_KERNEL, one, fp.accessor_args(rows[0]) + fp.accessor_args(self.draft_row), [(core, runtime)],
                                  named={"cb_stage": er.CB_STAGE, "rows": len(ks)})
        fp.run_program(rows + [self.draft_row], fp.program_descriptor([kernel], cbs=[fp.cb_descriptor(er.CB_STAGE, ttnn.bfloat16, er.STAGE_BYTES, 1, one)]))
        self.draft_row.update_tensor_topology(self.token_topology)  # generic_op imputes an output's topology from all its inputs

    def lane_values(self, n: int) -> list[int]:
        """Lanes 0 .. n - 1 of ``draft_row`` (a blocking read); the chips must agree."""

        import ttnn

        chips = [[int(v) for v in ttnn.to_torch(t).reshape(-1)[:n].tolist()] for t in ttnn.get_device_tensors(self.draft_row)]
        if any(c != chips[0] for c in chips):
            raise RuntimeError(f"the chips' draft rows differ: {chips}")
        return chips[0]

    @contextlib.contextmanager
    def at(self, slot: int | None, position: int):
        """The launch made inside reads position scalar ``slot``, which already holds ``position`` (``write_positions``): no host write is queued.
        ``slot`` None: the launch reads P_m (positions = device), which the device holds at ``position``."""

        step = self.step
        if step.position_source != "device":  # the position is a runtime argument: a trace of this row holds this position
            yield
            return
        saved = (step.position_tensor, step._position_written)
        step.position_tensor, step._position_written = (self.pm if slot is None else self.pos[slot]), position
        try:
            yield
        finally:
            step.position_tensor, step._position_written = saved

    def _fused_table(self) -> None:
        """The hidden-sharded table and the resident embedding row of the one-program embedding (``embed_row.EmbedRow.install``'s steps)."""

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent import embed_row as er
        from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import op as fo

        embedding = self.ops.embedding
        host = er.host_table(embedding)
        counts = er.inadmissible(er.table_bits_of(host))
        if any(counts.values()):
            raise RuntimeError(f"the embedding table holds values whose sum with zero rows may not be a copy ({counts})")
        self.table = er.upload_table(self.mesh, host)
        self.embedded = fo.zeros(self.mesh, (1, 1, 1, er.LOCAL_HIDDEN), ttnn.bfloat16)
        self.embed_topology = self.embedded.tensor_topology()

    # ---- the pieces (device work only: each may run inside a trace capture)
    def embed(self, token_row):
        """The token row's embedding, BF16 TILE [1, 1, 1, 640] a chip.  "eager": today's chain, a new tensor.  "fused": one program into the kit's
        resident row (rewritten by every call; ``embedding_done`` leaves it)."""

        if self.embed_mode != "fused":
            return self.ops.embedding.embed_device_token(token_row)
        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent import embed_row as er
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

        embedding = self.ops.embedding
        embedding._require_healthy()
        embedding.validate_token_row(token_row)
        core = ttnn.CoreCoord(0, 0)
        one = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        tensors = [token_row, self.table, self.embedded]
        kernel = fp.reader_kernel(er.KERNEL, one, [a for t in tensors for a in fp.accessor_args(t)], [(core, [t.buffer_address() for t in tensors])],
                                  named={"cb_stage": er.CB_STAGE, "vocab": er.VOCAB, "branches": 1, "tiles": er.TILES})
        fp.run_program(tensors, fp.program_descriptor([kernel], cbs=[fp.cb_descriptor(er.CB_STAGE, ttnn.bfloat16, er.STAGE_BYTES, 1, one)]))
        self.embedded.update_tensor_topology(self.embed_topology)  # generic_op imputes an output's topology from all its inputs
        return self.embedded

    def embedding_done(self, embedding) -> None:
        """Free an embedding ``embed`` returned, unless it is the fused form's resident row."""

        import ttnn

        if embedding is not self.embedded:
            ttnn.deallocate(embedding)

    def _dram(self, tensor):
        """mtp_fuse's reader takes its inputs a page at a time from an interleaved DRAM tensor -> (the tensor to hand it, a copy to free or None)."""

        import ttnn

        mc = tensor.memory_config()
        if mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
            return tensor, None
        moved = ttnn.to_memory_config(tensor, ttnn.DRAM_MEMORY_CONFIG)
        return moved, moved

    def fuse(self, embedding, root):
        """One mtp_fuse launch -> the fused row.  Form "once": the op's resident output (rewritten by every launch; the layer reads it before the
        next row's fusion; never freed by the layer: ``one.protect``).  Form "eager": the launch leaves the two projections, each cut to BF16, and
        the eager mixer's own ``ttnn.add`` sums them into a new DRAM tensor, which the layer's route frees (or the caller, when no layer takes it)."""

        import ttnn

        (e, e_copy), (r, r_copy) = self._dram(embedding), self._dram(root)
        ttnn.generic_op(*self.f.descriptor(e, r, False))
        self.f.launches += 1
        for t in (self.f.output, self.f.projected):
            if t is not None:
                t.update_tensor_topology(self.mixed_topology)  # generic_op imputes an output's topology from all its inputs
        mixed, own = self.f.sum()
        if own:
            mixed.update_tensor_topology(self.mixed_topology)
        for t in (e_copy, r_copy):
            if t is not None:
                ttnn.deallocate(t)
        return mixed

    def read(self, mixed):
        """The eager attention GR read alone (the layer piece runs it itself): its outputs are freed."""

        import ttnn

        block, state = self.ops.layer.attention_gr.read(mixed)
        ttnn.deallocate(block)
        if state.injection is not None:
            ttnn.deallocate(state.injection)

    def layer(self, mixed, state, position: int, retain: bool):
        """The MTP layer at ``position`` on ``mixed`` (not freed when it is ``one.protect``'s) -> (the state after, the residual: a new DRAM tensor)."""

        import ttnn

        result = self.ops.layer.forward_decode(mixed, state, token_id=None, cos=self.rope.cos, sin=self.rope.sin, block_start_cos=self.rope.block_start_cos,
                                               block_start_sin=self.rope.block_start_sin, reuse_qsa_selection=None, retain_input_state=retain,
                                               return_routing=False)
        if result.state.position != position + 1:
            raise RuntimeError(f"the MTP layer advanced to {result.state.position}, not {position + 1}")
        residual = result.residual_sharded
        if residual.memory_config().buffer_type == ttnn.BufferType.L1:
            moved = ttnn.to_memory_config(residual, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(residual)
            residual = moved
        return result.state, residual

    def mix(self, residual):
        return self.ops.final_mixer(residual)

    def gather(self, hidden):
        """The hidden row of every chip on each chip (the top-k head's input; the served LM head launch gathers the same way)."""

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import TP_AXIS

        return ttnn.all_gather(hidden, dim=3, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def head(self, hidden, k: int) -> None:
        """The greedy token of ``hidden`` into token row ``k``, on the device."""

        import ttnn

        token = self.tokens[k]
        if self.head_mode == "topk":
            from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import op as lop

            full = self.gather(hidden)
            p = lop.parts(self.mesh, self.geo, self.today.weights.lm_head_chunks, full, mode="topk", token=token, candidates=self.candidates,
                          block_w=self.block_w, k=self.head_k, **self.head_kwargs)
            ttnn.generic_op(p.tensors + self.head_tensors, lop.program(p))
            ttnn.deallocate(full)
        else:
            logits = self.io_head(hidden)
            candidates = self.today.greedy_candidates(logits)
            row = self.today.resolve_greedy_on_device(candidates, into=token)
            for t in (row, candidates.local_indices, candidates.local_values, logits.tensor):
                ttnn.deallocate(t)
        token.update_tensor_topology(self.token_topology)

    def row(self, token_row, root, state, position: int, retain: bool, k: int, predict: bool = True, after=None):
        """One draft row: the token row and the root (both device tensors, neither freed) -> (the state after, the residual); with ``predict`` the
        greedy token is left in token row ``k``.  ``after(piece)``: called after each piece is queued (the first row's announcements)."""

        import ttnn

        done = after or (lambda piece: None)
        embedding = self.embed(token_row)
        done("embed")
        mixed = self.fuse(embedding, root)
        self.embedding_done(embedding)
        done("fuse")
        if self.positions == "device":  # the launch reads P_m, which stands at this row's position; then P_m moves on, on the device
            with self.at(None, position):
                state, residual = self.layer(mixed, state, position, retain)
            self.advance()
        else:
            state, residual = self.layer(mixed, state, position, retain)
        done("layer")
        if predict:
            hidden = self.mix(residual)
            done("mixer")
            self.head(hidden, k)
            ttnn.deallocate(hidden)
            done("head")
        return state, residual

    # ---- where a stalled row stopped
    def _read(self, d, noc, address, n):
        import ttnn

        return ttnn.cluster.read_from_core(d, *noc, address, n)

    def head_hang_lines(self) -> list[str]:
        if self.head_mode != "topk":
            return ["HANG lm_head: the eager head keeps no notes (the served logits launch and today's argmax chain)"]
        return head_hang_lines(self._read, self.geo.device_ids, self.geo.ctrl_noc, self.stamps, self.xsem)

    def hang_lines(self) -> list[str]:
        """Every launch kind of a row: mtp_fuse's hub notes, the layer launch's hubs and streamers, the head's hub."""

        out = []
        for name, lines in (("mtp_fuse", self.f.hang_lines), ("the MTP layer's launch", lambda: ml.hang_dump(self.backend)), ("lm_head", self.head_hang_lines)):
            try:
                out += lines()
            except BaseException as e:  # noqa: BLE001
                out.append(f"HANG {name}: the read-back failed: {type(e).__name__}: {str(e)[:200]}")
        return out

    def kernel_lines(self) -> list[str]:
        """The hubs' own stamps of the last launches (the device has been waited for): the layer launch (``mtp_launch.kernel_lines``), mtp_fuse, the head."""

        from models.demos.blackhole.qwen38_flash_next.persistent import bench, layer as fl, oneshot as osh, qstep

        geo, out = self.geo, []
        mhz = [bench.wall_clock_mhz(dev, *geo.ctrl_noc) for dev in geo.device_ids]
        qsa = [np.frombuffer(qstep.read(dev, geo.ctrl_noc, self.step.base + 256, 4 * 24), np.uint32) for dev in geo.device_ids]
        route = [np.asarray(self.one.peek(dev, osh.HUB["STAMP_OFF"], 4 * fl.STAMP_WORDS, np.uint32), np.uint32)[:28] for dev in geo.device_ids]
        out += ml.kernel_lines(qsa, route, mhz, list(fl.stamp_names(1)))
        out += [line.replace("HANG ", "mtp_row: D3 KERNEL ", 1) for line in self.f.hang_lines(mhz)]
        if self.head_mode == "topk":
            out += head_span_lines(self._read, geo.device_ids, geo.ctrl_noc, self.stamps, mhz)
        return out

    def close(self) -> None:
        import ttnn

        if self.closed:
            return
        self.closed = True
        self.one.protect.discard(id(self.f.output))
        self.f.close()
        self.rope.deallocate()
        for t in [*self.tokens, *self.pos, self.hub_t, self.xchg_t, self.candidates, self.table, self.embedded, self.pm, self.pm_saved, self.ring_t,
                  self.draft_row]:
            if t is not None:
                ttnn.deallocate(t)


class DeviceMtp:
    """``MtpDrafter``'s ops over the kit: a row is ``Kit.row``.  An extension row whose token is the token the row before left on the device takes
    that device row (``fed`` counts them); every other row's token is uploaded (an alignment row's is the decode's own token).  The host reads each
    predicted token back after the row, for the table; ``records`` are ``mtp_launch.walk``'s."""

    def __init__(self, kit, guard_of=None, needs_p1: bool = False):
        """``needs_p1``: the drafter runs beside the rows program (``rounds.py mtp --draft launch``, stage D4 S5): the engine puts the one-row
        program back before every hook, since the MTP layer's launch is a launch of P_1's program."""

        self.kit, self.base = kit, kit.ops
        self.records, self.kind, self.needs_p1 = [], "prefill", bool(needs_p1)
        self.last = None  # (the token of the last predicting row, the token row that holds it)
        self.fed = {"device": 0, "host": 0}
        self.guard_of = guard_of or (lambda what: (lambda: None))
        # D4 S1 and S2: what the walk checks of the device state (counts of [right, checked]; ``ring_check`` reads the ring slot back three times a round)
        self.device_positions = getattr(kit, "positions", "host") == "device"
        self.ring_check = getattr(kit, "ring_addr", 0) != 0
        self.d4 = {"pm": [0, 0], "lanes": [0, 0], "ring_changed": 0, "ring_restored": [0, 0], "errors": []}
        self.round = []  # the round's drafts so far: (token, the token row that holds it)
        self.ring_kept = None

    def session(self):
        return contextlib.nullcontext()

    def new_state(self):
        self.last = None
        if self.device_positions:
            self.kit.pm_write(0)  # the host's one write of the position for the whole walk
        return self.base.new_state()

    def root(self, final):
        return self.base.root(final)

    def release(self, *handles) -> None:
        self.base.release(*handles)

    def _noted(self, what, call):
        """A device-state step of the check: an error is kept (the first eight) and the walk goes on."""

        try:
            return call()
        except Exception as e:  # noqa: BLE001
            if len(self.d4["errors"]) < 8:
                self.d4["errors"].append(f"{what}: {type(e).__name__}: {str(e)[:200]}")
            return None

    def snapshot(self, state):
        """Before a round's extension rows: the layer's checkpoint (host objects), and on the device P_m and the ring slot (``Kit.checkpoint``)."""

        kit = self.kit
        self.round = [self.last] if self.last is not None else []
        if hasattr(kit, "checkpoint"):
            if self.ring_check:
                self.ring_kept = self._noted("the ring's read before the extension rows", kit.ring_bytes)
            kit.checkpoint()
        return self.base.snapshot(state)

    def restore(self, state, snapshot):
        """After them: the device state back (``Kit.rollback``), the round's drafts gathered into the draft row, and the checks' read-backs."""

        kit = self.kit
        if hasattr(kit, "rollback"):
            off = self.guard_of("the end of a round's extension rows (the rollback and the draft row)")
            try:
                after = self._noted("the ring's read after the extension rows", kit.ring_bytes) if self.ring_check and self.ring_kept is not None else None
                kit.rollback()
                if after is not None:
                    back = self._noted("the ring's read after the rollback", kit.ring_bytes)
                    self.d4["ring_changed"] += int(after != self.ring_kept)
                    self.d4["ring_restored"][1] += 1
                    self.d4["ring_restored"][0] += int(back == self.ring_kept)
                if self.round:
                    got = self._noted("the draft row", lambda: (kit.lanes([k for _, k in self.round]), kit.lane_values(len(self.round)))[1])
                    self.d4["lanes"][1] += 1
                    self.d4["lanes"][0] += int(got == [t for t, _ in self.round])
            finally:
                off()
        return self.base.restore(state, snapshot)

    def close(self, state) -> None:
        self.base.close(state)

    def row(self, token: int, root, state, position: int, retain: bool, predict: bool):
        kit = self.kit
        device = self.kind == "extension" and self.last is not None and int(token) == self.last[0]
        token_row = kit.tokens[self.last[1]] if device else kit.upload_token(int(token))
        k = 0 if self.last is None else (self.last[1] + 1) % len(kit.tokens)  # never the row this row reads
        rec = {"kind": self.kind, "position": position, "token": int(token), "fed": "device" if device else "host"}
        t0 = time.time()
        try:
            state, residual = kit.row(token_row, root, state, position, retain, k, predict)
            off = self.guard_of(f"the draft row at position {position} ({self.kind})")
            try:
                prediction = kit.read_token(k) if predict else None
                if self.kind != "extension":
                    rec["residual"] = kit.host(residual)
                    if self.device_positions:  # the row advanced P_m on the device: it must stand one past this row
                        value = self._noted("the position scalar's read", kit.pm_value)
                        self.d4["pm"][1] += 1
                        self.d4["pm"][0] += int(value == position + 1)
                elif not predict:
                    kit.sync()
            finally:
                off()
        finally:
            if not device:
                kit.release(token_row)
        rec["row_s"] = time.time() - t0
        self.fed[rec["fed"]] += 1
        if predict:
            rec["pred"] = prediction
            self.last = (prediction, k)
            if self.kind == "extension":
                self.round.append(self.last)
        self.records.append(rec)
        return state, residual, prediction


# ---- the lines
def piece_lines(pieces: dict, position: int, head: str, fuse: str = "once", head_k: int | None = None, embed: str = "eager") -> list[str]:
    """``KT part=draft_row_<piece>`` a piece that ran, in the row's order; a piece that failed is one plain line."""

    out = []
    for name in PIECES:
        p = pieces.get(name)
        if p is None:
            continue
        if "error" in p:
            out.append(f"mtp_row: D3 TRACE piece {name} failed: {p['error']}")
            continue
        same = "" if p.get("same") is None else f" eq={'yes' if p['eq'] else 'no'} same={'yes' if p['same'] else 'no'}"  # no kept output: neither
        out.append(f"KT part=draft_row_{name} us={p['us']:.1f}{same} position={position}"
                   + (f" head={head}" + ("" if head_k is None or head != "topk" else f" head_k={head_k}") if name == "head" else "")
                   + (" form=eager" if name in ("read", "gather") else "") + (f" form={embed}" if name == "embed" else "") + (f" form={fuse}" if name == "fuse" else "")
                   + f" ({PIECE_TEXT[name]}; its own trace replayed back to back: batches {p['min']:.1f} .. {p['max']:.1f}"
                   + ("; eq: every replay the bytes of the capture's run; same: the untraced row's)" if same else "; its output is freed inside the trace: no eq)"))
    return out


def row_line(pieces: dict, row: dict, position: int, head: str, fuse: str = "once", embed: str = "eager") -> str:
    """``KT part=draft_row``: the whole row as one trace, with the pieces' figures beside it (``launch_us`` = layer - read)."""

    us = {name: pieces[name]["us"] for name in PIECES if name in pieces and "error" not in pieces[name]}
    fields = "".join(f" {name}_us={us[name]:.1f}" for name in PIECES if name in us)
    if "layer" in us and "read" in us:
        fields += f" launch_us={us['layer'] - us['read']:.1f}"
    if "head" in us and "gather" in us:
        fields += f" head_launch_us={us['head'] - us['gather']:.1f}"
    parts = [us[name] for name in ("embed", "fuse", "layer", "mixer", "head") if name in us]
    if len(parts) == 5:
        fields += f" sum_us={sum(parts):.1f}"
    return (f"KT part=draft_row us={row['us']:.1f} eq={'yes' if row['eq'] else 'no'} same={'yes' if row['same'] else 'no'}{fields} token={row['token']} "
            f"position={position} head={head} read=eager fuse={fuse} embed={embed} (one draft row as ONE trace replayed back to back: embed, fuse, the eager attention GR read, the "
            f"layer launch, the final mixer, the head, the token left on the device; batches {row['min']:.1f} .. {row['max']:.1f}; eq: every replay the "
            "bytes of the capture's run; same: the token and the residual of the untraced row; sum_us: embed + fuse + layer + mixer + head, each "
            "traced alone; launch_us: layer - read, the launch with its two copies; head_launch_us: head - gather)")


def chain_line(chain: dict, position: int, head: str, fuse: str = "once", embed: str = "eager", part: str = "draft_chain", extra: str = "") -> str:
    n = chain["rows"]
    return (f"KT part={part}{n}{extra} us={chain['us']:.1f} eq={'yes' if chain['eq'] else 'no'} same={'yes' if chain['same'] else 'no'} "
            f"row_us={chain['us'] / n:.1f} tokens={','.join(str(t) for t in chain['tokens'])} position={position} head={head} read=eager fuse={fuse} embed={embed} ({n} draft rows "
            f"as ONE trace, positions {position} .. {position + n - 1}: row k + 1 embeds row k's device token and fuses it with row k's device residual, "
            f"no host step between rows; batches {chain['min']:.1f} .. {chain['max']:.1f}; same: the tokens and the last residual of the untraced chain)")


def agree_lines(agree: dict, tok_ref: dict, tok_got: dict, deterministic: bool, fed: dict, items: list, agree_min: float = ml.AGREE_MIN,
                tokens_tol: float = ml.TOKENS_TOL, listing: int = 40, fuse: str | None = None, extra: str = "", before=()) -> tuple[list[str], bool]:
    """The walk's lines: the agreement of each draft index, the GATE lines (d_1, the tokens a round, the two walks), the KT line, the differences."""

    per = agree["per_draft"]
    pct = [100.0 * r / max(t, 1) for r, t in per]
    form = "" if fuse is None else f" (mtp_fuse form {fuse})"
    out = [f"mtp_row: D3 draft agreement with the eager table{form}: " + ", ".join(f"d_{j + 1} {r}/{t} = {pct[j]:.1f}%" for j, (r, t) in enumerate(per))
           + f"; all equal at {agree['joint'][0]}/{agree['joint'][1]} positions; extension rows fed the device token row: {fed['device']} "
           f"(rows fed an uploaded token: {fed['host']}, the alignment and prefill rows)"]
    g = ml.gates(rms=[0.0], agree=agree, tokens_ref=tok_ref, tokens_got=tok_got, deterministic=deterministic, agree_min=agree_min, tokens_tol=tokens_tol)[1:]
    for name, ok, fig in g:
        out.append(f"mtp_row: D3 GATE {'PASS' if ok else 'FAIL'} {name.replace('launch walks', 'device walks')}: {fig}")
    passed = all(ok for _, ok, _ in g)
    out += list(before)  # the ROUNDS lines: what the tokens-a-round gate's figure is a ratio of
    out.append("KT part=draft_agree " + " ".join(f"d{j + 1}={pct[j]:.1f}" for j in range(len(per))) + f" positions={agree['positions']} "
               + " ".join(f"tokens_r{r}={tok_got[r]:.2f}" for r in sorted(tok_got)) + " " + " ".join(f"ref_r{r}={tok_ref[r]:.2f}" for r in sorted(tok_ref))
               + f" same={'yes' if deterministic else 'no'} gate={'pass' if passed else 'fail'} fed_device={fed['device']}" + ("" if fuse is None else f" fuse={fuse}") + extra)
    out.append(f"mtp_row: D3 {len(items)} drafts differ from the eager table's")
    for d in items[:listing]:
        out.append(f"mtp_row: D3 DIFF p {d['position']} d_{d['draft']}: eager {d['eager']} device {d['launch']}")
    if len(items) > listing:
        out.append(f"mtp_row: D3 ... {len(items) - listing} more")
    return out, passed


def fuse_form_line(form: str, mine, eager, position: int) -> str:
    """``KT part=draft_fuse_form``: the device's fused row against the eager input mixer's of the same token and root (host arrays)."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.mtp_fuse import reference as fr

    same, total = fr.bit_equal(mine, eager)
    return (f"KT part=draft_fuse_form form={form} eq={'yes' if same == total else 'no'} bit_equal={same}/{total} rms_rel={ml.rms_rel(mine, eager):.3g} "
            f"position={position} (the fused row of the untraced reference row, mtp_fuse form {form}, against the EAGER input mixer's of the same token "
            "and root, taken inside the draft room before the kit was made; eq: the eager mixer's bits.  The device row's embedding is the device "
            "token row's, the eager one's the host token's: the same chain)")


def embed_form_line(same: bool, differing: int, total: int, position: int) -> str:
    return (f"KT part=draft_embed_form form=fused eq={'yes' if same else 'no'} differing={differing}/{total} position={position} (the one-program "
            "embedding of the reference row's token row against today's chain on the same token row, the chips' bytes; eq: the chain's bits)")


def eager_mixed(backend, greedy, position: int) -> np.ndarray:
    """The eager input mixer's fused row at ``position`` (the token after it, the target's residual there), on the host: the reference of
    ``KT part=draft_fuse_form``.  As ``mtp_launch.ProbeMtp.row`` takes it in stage D1: the mixer inside the draft room, the wait under the watchdog."""

    import ttnn

    ops = ml.ProbeMtp(backend, launch=True)
    embedding, root = ops._embed(int(greedy.prompt[position + 1])), ops.root(greedy.finals[position])
    try:
        with ops._room():
            try:
                mixed = ops.input_mixer(embedding, root)  # its programs compile here on a cold JIT cache: not inside the watched wait
            finally:
                ttnn.deallocate(embedding)
            off = ml.guard(backend, f"mtp_row: the eager input mixer's reference row at position {position} (D3_FUSE_CHECK=0 skips it)")
            try:
                return ops._host(mixed).copy()
            finally:
                off()
                ttnn.deallocate(mixed)
    finally:
        ops.release(root)


# ---- the chips: the traces
def time_row(backend, kit: Kit, greedy, rows: int = 5, repeats: int = 200, batches: int = 10, chain: int = 3, log=print, eager_ref=None) -> list[str]:
    """One draft row and a chain of ``chain`` rows as traces at position ``rows - 1`` (5: position 4, a whole block behind it, the open block
    empty), after ``rows - 1`` untraced prefill rows.  First the rows untraced (the reference: the tokens, the residuals and the pieces' inputs),
    then each piece as a trace of its own on those inputs, then the row, then the chain.  Every wait is under the watchdog with the three launch
    kinds' HANG lines; every first launch is announced.  A trace's capture runs its ops, so a stall inside one stops at its capture."""

    import ttnn

    ops, mesh, one, step = kit.ops, backend.mesh, kit.one, kit.step
    # The pieces, the row and the chain are D3's: one host-written scalar a row.  With positions = device or a ring restore the round's form is
    # one more trace (draft_round): checkpoint, the chain's rows on P_m, rollback, the draft row.
    mode, kit.positions = kit.positions, "host"
    P = rows - 1
    if rows < 1 or P + chain + 1 >= len(greedy.prompt):
        raise ValueError(f"{rows} rows and a chain of {chain}: inside the prompt of {len(greedy.prompt)}")
    if not chain_fits(P, chain):
        raise ValueError(f"a chain of {chain} rows from position {P} closes a block of four: its replay would not repeat (rows = 5, 9, ...)")
    sync = kit.sync
    guard_of = lambda what: ml.guard(backend, f"mtp_row: {what}", dump=kit.hang_lines)  # noqa: E731

    def waited(what):
        off = guard_of(what)
        try:
            sync()
        finally:
            off()

    def announce(piece):
        log(f"mtp_row: D3 FIRST {piece} is queued; waiting at most {float(getattr(backend, 'timeout', 300.0)):.0f} s")
        waited(f"the first row's {piece}")
        log(f"mtp_row: D3 FIRST {piece} came back")

    lines, held, box = [], [], {"state": ops.new_state()}
    token_at = lambda m: int(greedy.prompt[m + 1])  # noqa: E731  (row m takes the token at m + 1)
    try:
        # the prefill rows, untraced: the first with every piece announced (its head too: the kernels compile here)
        for m in range(P):
            t, r = kit.upload_token(token_at(m)), ops.root(greedy.finals[m])
            box["state"], res = kit.row(t, r, box["state"], m, False, 0, predict=m == 0, after=announce if m == 0 else None)
            waited(f"the prefill row at {m}")
            if m == 0:
                log(f"mtp_row: D3 FIRST row at position 0: the device token {kit.token_values(0)} (a chip), the decode's token after it {token_at(1)}")
                bad, total = step.clobbered()
                log(f"mtp_row: D3 CONSTANTS after the first row: {bad} of {total} cores had the launch's constants overwritten (no refresh ran)")
            kit.release(t, r, res)
        # the reference: the chain untraced, the first row piece by piece (its tensors are the pieces' inputs)
        T0, R0 = kit.upload_token(token_at(P)), ops.root(greedy.finals[P])
        held += [T0, R0]
        snap = ops.snapshot(box["state"])
        E0 = kit.embed(T0)
        if E0 is kit.embedded:  # the fused form's resident row: the later rows rewrite it, so the pieces keep a copy (and compare it with the chain's)
            E0 = ttnn.clone(E0, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            E0.update_tensor_topology(kit.embed_topology)
            held.append(E0)
            try:
                chain_e = ops.embedding.embed_device_token(T0)
                waited("the reference row's embedding, both forms")
                a, b = np.frombuffer(kit.bytes_of(E0), np.uint32), np.frombuffer(kit.bytes_of(chain_e), np.uint32)
                ttnn.deallocate(chain_e)
                lines.append(embed_form_line(a.tobytes() == b.tobytes(), int((a != b).sum()) if a.shape == b.shape else max(a.size, b.size), a.size, P))
            except Exception as e:  # noqa: BLE001
                lines.append(f"mtp_row: D3 EMBED the comparison with today's chain failed: {type(e).__name__}: {str(e)[:300]}")
        else:
            held.append(E0)
        mixed0 = kit.fuse(E0, R0)
        M0 = ttnn.clone(mixed0, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # a kept copy of the fused row: the read's and the layer's input in their traces
        M0.update_tensor_topology(kit.mixed_topology)
        one.protect.add(id(M0))
        held.append(M0)
        s, RES0 = kit.layer(mixed0, box["state"], P, True)  # the route frees the "eager" form's row; the "once" form's is the op's resident output
        held.append(RES0)
        H0 = kit.mix(RES0)
        held.append(H0)
        kit.head(H0, 0)
        root = RES0
        for j in range(1, chain):
            s, res = kit.row(kit.tokens[j - 1], root, s, P + j, False, j)
            if root is not RES0:
                kit.release(root)
            root = res
        waited("the untraced chain")
        ref = {"tokens": [kit.read_token(j) for j in range(chain)], "token_bytes": [kit.token_bytes([j]) for j in range(chain)],
               "mixed": kit.bytes_of(M0), "res0": kit.bytes_of(RES0), "hidden": kit.bytes_of(H0), "last": kit.bytes_of(root)}
        if root is not RES0:
            kit.release(root)
        box["state"] = ops.restore(s, snap)
        bad, total = step.clobbered()
        lines.append(f"mtp_row: D3 the untraced chain at positions {P} .. {P + chain - 1}: tokens {ref['tokens']} (row 1 on the prompt's token "
                     f"{token_at(P)} and the target's residual at {P}; the decode's own tokens there: {[token_at(P + 1 + j) for j in range(chain)]}); "
                     f"CONSTANTS {bad} of {total} cores overwritten")
        if eager_ref is not None:
            try:
                lines.append(fuse_form_line(kit.fuse_form, kit.host(M0), eager_ref, P))
            except Exception as e:  # noqa: BLE001
                lines.append(f"mtp_row: D3 FUSE the comparison with the eager mixer failed: {type(e).__name__}: {str(e)[:300]}")

        def traced(name, body, snap_bytes, layer_rows=0, checks=2):
            """``body()`` captured as a trace and replayed under ``timed_repeats`` -> its figures, or {"error": ...}.  ``layer_rows``: the body runs
            that many layer rows from the state in ``box`` (the position scalars are written first, the state is checkpointed and put back after the
            trace is released).  ``body() -> (the state after or None, tensors to free once the replays are read)``."""

            trace, snapshot, after, free, out, capturing = None, None, None, [], None, False
            try:
                if layer_rows:
                    kit.write_positions(P, layer_rows)
                    if kit.pm is not None:
                        kit.pm_write(P)
                    snapshot = ops.snapshot(box["state"])
                    waited(f"the {name} trace's position scalars and checkpoint")
                backend.mtp_unwatched = True
                off = guard_of(f"the capture of the {name} trace (the capture runs its ops)")
                try:
                    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
                    capturing = True
                    after, free = body()
                    ttnn.end_trace_capture(mesh, trace, cq_id=0)
                    capturing = False
                    sync()
                finally:
                    off()
                    backend.mtp_unwatched = False
                d = ml.timed_repeats(lambda: ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False), snap_bytes, sync,
                                     lambda what: guard_of(f"the {name} trace, {what}"), repeats=repeats, batches=batches, warm=5, checks=checks)
                out = {**d, "bytes": snap_bytes()}
            except Exception as e:  # noqa: BLE001
                out = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
                if capturing:  # a capture that fails may leave the queue in capture mode
                    try:
                        ttnn.end_trace_capture(mesh, trace, cq_id=0)
                    except Exception:  # noqa: BLE001
                        pass
            finally:
                backend.mtp_unwatched = False
                if trace is not None:
                    try:
                        ttnn.release_trace(mesh, trace)
                    except Exception:  # noqa: BLE001
                        pass
                for t in free:
                    try:
                        ttnn.deallocate(t)
                    except Exception:  # noqa: BLE001
                        pass
                if snapshot is not None:
                    try:
                        box["state"] = ops.restore(after if after is not None else box["state"], snapshot)
                    except Exception as e:  # noqa: BLE001
                        box["broken"] = f"{type(e).__name__}: {str(e)[:200]}"
            return out

        pieces, kept = {}, {}

        def embed_body():
            kit.embedding_done(kit.embed(T0))
            return None, []

        def fuse_body():
            kept["t"] = kit.fuse(E0, R0)
            return None, ([] if kept["t"] is kit.f.output else [kept["t"]])  # the "eager" form's sum is a new tensor: freed after the replays are read

        def read_body():
            kit.read(M0)
            return None, []

        def layer_body():
            with kit.at(0, P):
                after, res = kit.layer(M0, box["state"], P, True)
            kept["t"] = res
            return after, [res]

        def mixer_body():
            kept["t"] = kit.mix(RES0)
            return None, [kept["t"]]

        def gather_body():
            ttnn.deallocate(kit.gather(H0))
            return None, []

        def head_body():
            kit.head(H0, len(kit.tokens) - 1)
            return None, []

        def row_body():
            with kit.at(0, P):
                after, res = kit.row(T0, R0, box["state"], P, True, 0)
            kept["t"] = res
            return after, [res]

        def chain_body():
            state, root, token = box["state"], R0, T0
            for j in range(chain):
                with kit.at(j, P + j):
                    state, res = kit.row(token, root, state, P + j, j == 0, j)
                if root is not R0:
                    ttnn.deallocate(root)
                root, token = res, kit.tokens[j]
            kept["t"] = root
            return state, [root]

        nothing = lambda: b""  # noqa: E731
        spare = len(kit.tokens) - 1
        plan = (("embed", embed_body, nothing, 0, None),
                ("fuse", fuse_body, lambda: kit.bytes_of(kept["t"]), 0, ref["mixed"]),
                ("read", read_body, nothing, 0, None),
                ("layer", layer_body, lambda: kit.bytes_of(kept["t"]), 1, ref["res0"]),
                ("mixer", mixer_body, lambda: kit.bytes_of(kept["t"]), 0, ref["hidden"]),
                *((("gather", gather_body, nothing, 0, None),) if kit.head_mode == "topk" else ()),  # the eager head gathers inside the served launch
                ("head", head_body, lambda: kit.token_bytes([spare]), 0, ref["token_bytes"][0]))
        for name, body, snap_bytes, layer_rows, want in plan:
            if "broken" in box:
                pieces[name] = {"error": f"not run: the layer's state could not be put back after a trace ({box['broken']})"}
                continue
            log(f"mtp_row: D3 TRACE {name}: capturing")
            p = traced(name, body, snap_bytes, layer_rows)
            if "error" not in p:
                p["same"] = None if want is None else p["bytes"] == want
            pieces[name] = p
            log(f"mtp_row: D3 TRACE {name}: " + (p["error"] if "error" in p else f"{p['us']:.1f} us"))
        lines += piece_lines(pieces, P, kit.head_mode, kit.fuse_form, kit.head_k, kit.embed_mode)
        row = None
        if "broken" not in box:
            log("mtp_row: D3 TRACE row: capturing")
            row = traced("row", row_body, lambda: kit.token_bytes([0]) + kit.bytes_of(kept["t"]), 1)
        if row is None or "error" in row:
            lines.append(f"mtp_row: D3 TRACE the row's trace failed: {box.get('broken') if row is None else row['error']}")
        else:
            row["same"] = row["bytes"] == ref["token_bytes"][0] + ref["res0"]
            row["token"] = kit.read_token(0)
            lines.append(row_line(pieces, row, P, kit.head_mode, kit.fuse_form, kit.embed_mode))
            try:
                lines += kit.kernel_lines()
            except Exception as e:  # noqa: BLE001
                lines.append(f"mtp_row: D3 KERNEL failed: {type(e).__name__}: {str(e)[:300]}")
        ch = None
        if "broken" not in box:
            log(f"mtp_row: D3 TRACE chain of {chain}: capturing")
            ch = traced("chain", chain_body, lambda: kit.token_bytes(range(chain)) + kit.bytes_of(kept["t"]), chain)
        if ch is None or "error" in ch:
            lines.append(f"mtp_row: D3 TRACE the chain's trace failed: {box.get('broken') if ch is None else ch['error']}")
        else:
            ch.update(rows=chain, same=ch["bytes"] == b"".join(ref["token_bytes"]) + ref["last"], tokens=[kit.read_token(j) for j in range(chain)])
            lines.append(chain_line(ch, P, kit.head_mode, kit.fuse_form, kit.embed_mode))
        if (mode == "device" or kit.ring_mode == "device") and "broken" not in box:
            def round_body():
                kit.positions = mode
                try:
                    kit.checkpoint()
                    state, root, token = box["state"], R0, T0
                    for j in range(chain):
                        if mode == "device":
                            state, res = kit.row(token, root, state, P + j, j == 0, j)
                        else:
                            with kit.at(j, P + j):
                                state, res = kit.row(token, root, state, P + j, j == 0, j)
                        if root is not R0:
                            ttnn.deallocate(root)
                        root, token = res, kit.tokens[j]
                    kit.rollback()
                    kit.lanes(list(range(chain)))
                finally:
                    kit.positions = "host"
                kept["t"] = root
                return state, [root]

            # every program of the round once outside a capture (a program that is not in the cache cannot be loaded while capturing)
            if kit.pm is not None:
                kit.pm_write(P)
            kit.checkpoint()
            if kit.pm is not None:
                kit.advance()
            kit.rollback()
            kit.lanes(list(range(chain)))
            waited("the round's device-state programs, first run")
            log(f"mtp_row: D4 TRACE round of {chain}: capturing")
            rd = traced("round", round_body, lambda: kit.token_bytes(range(chain)) + kit.bytes_of(kept["t"]), chain)
            if "error" in rd:
                lines.append(f"mtp_row: D4 TRACE the round's trace failed: {rd['error']}")
            else:
                tokens = [kit.read_token(j) for j in range(chain)]
                try:
                    extra = f" lanes={'yes' if kit.lane_values(chain) == tokens else 'no'}"
                    if kit.pm is not None:
                        extra += f" pm_back={'yes' if kit.pm_value() == P else 'no'}"
                except Exception as e:  # noqa: BLE001
                    extra = " lanes=error"
                    lines.append(f"mtp_row: D4 TRACE the round's read-back failed: {type(e).__name__}: {str(e)[:200]}")
                rd.update(rows=chain, same=rd["bytes"] == b"".join(ref["token_bytes"]) + ref["last"], tokens=tokens)
                lines.append(chain_line(rd, P, kit.head_mode, kit.fuse_form, kit.embed_mode, part="draft_round").replace(
                    " position=", f" positions={mode} ring={kit.ring_mode}{extra} position=", 1)
                    + " (D4: the chain as a round's extension rows: checkpoint of P_m and the ring slot, the rows on the device position, rollback, the "
                      "draft row; lanes: the draft row holds the chain's tokens; pm_back: P_m is the trace's start again)")
        bad, total = step.clobbered()
        lines.append(f"mtp_row: D3 CONSTANTS after the traces: {bad} of {total} cores had the launch's constants overwritten (no refresh ran)")
    finally:
        kit.positions = mode
        for t in held:
            one.protect.discard(id(t))
            try:
                ttnn.deallocate(t)
            except Exception:  # noqa: BLE001
                pass
        try:
            ops.close(box["state"])
        except Exception as e:  # noqa: BLE001
            lines.append(f"mtp_row: D3 TRACE the state's release failed: {type(e).__name__}: {str(e)[:200]}")
    return lines


# ---- the walk's figures (host arithmetic on tables: no device)
def kept_mean(table: mtp_replay.DraftTable, greedy, rows: int) -> float:
    """The drafts a round of ``rows`` rows would keep if it started at a position (d_1 .. d_j right in a row, j <= rows - 1), averaged over
    EVERY position of the table.  ``mtp_replay.replay``'s tokens a round is the same count over the positions its own rounds happen to start at
    (some 34 of 127 at R = 5), so one draft moves every later round's start; this figure has no such path, and 1 + it is the tokens a round of
    a round started at a position drawn evenly."""

    n, S = table.prompt_len, greedy.tokens
    total = 0
    for p, drafts in table.drafts.items():
        m = p - n + 1
        kept = 0
        while kept < rows - 1 and m + kept < len(S) and drafts[kept] == S[m + kept]:
            kept += 1
        total += kept
    return total / max(len(table.drafts), 1)


def round_figures(table: mtp_replay.DraftTable, greedy, new: int, rows_list=(3, 5)) -> dict:
    """{rows: {"tokens": the replay's tokens a round (the gate's figure), "emitted", "rounds", "kept": ``kept_mean``}}."""

    out = {}
    for r in rows_list:
        res = mtp_replay.replay(table, greedy, r, new)
        groups = [x for x in res.rounds if x.kind == "group"]
        out[r] = {"tokens": res.tokens_per_round(), "emitted": sum(len(x.emitted) for x in groups), "rounds": len(groups), "kept": kept_mean(table, greedy, r)}
    return out


def differing(a: mtp_replay.DraftTable, b: mtp_replay.DraftTable, k: int = 4) -> tuple[int, int]:
    """(drafts that differ, positions with a difference) between two tables, over the positions both have."""

    ps = sorted(set(a.drafts) & set(b.drafts))
    return (sum(a.drafts[p][j] != b.drafts[p][j] for p in ps for j in range(k)), sum(a.drafts[p][:k] != b.drafts[p][:k] for p in ps))


def round_lines(got: dict, ref: dict, positions: int) -> tuple[list[str], str]:
    """The ROUNDS lines and the KT fields: how many rounds the gate's figure is a ratio of, and the path-free figure beside it."""

    lines, fields = [], ""
    for r in sorted(got):
        g, e = got[r], ref[r]
        grain = g["emitted"] / max(g["rounds"], 1) - g["emitted"] / (g["rounds"] + 1)
        lines.append(f"mtp_row: D3 ROUNDS R={r}: {g['emitted']} tokens in {g['rounds']} rounds = {g['tokens']:.2f} (the eager table: {e['emitted']} in "
                     f"{e['rounds']} = {e['tokens']:.2f}); one round more or less moves this figure by {grain:.2f}; drafts kept by a round started at "
                     f"each of the {positions} positions: {g['kept']:.3f} on average (the eager table {e['kept']:.3f}), which no earlier round's length changes")
        fields += f" rounds_r{r}={g['rounds']} ref_rounds_r{r}={e['rounds']} kept_r{r}={g['kept']:.3f} ref_kept_r{r}={e['kept']:.3f}"
    return lines, fields


VARIANTS = {"refresh": {"refresh": True}, "head-eager": {"head": "eager"}, "embed-eager": {"embed": "eager"},
            "d1": {"refresh": True, "head": "eager", "embed": "eager"}}
VARIANT_TEXT = {"refresh": "the host writes the launch's constants again before every launch, as stages D1 and D2 did",
                "head-eager": "the served logits launch and today's device argmax chain in place of the top-k head",
                "embed-eager": "today's embedding chain in place of the one-program embedding",
                "d1": "all three: with the eager-form mixer this is stage D1's row but for the device token rows"}


def variant_line(name: str, table, greedy, ref, main, d1, new: int, k: int = 4) -> str:
    """``KT part=draft_agree_variant``: one walk with a piece swapped, against the eager table, the main walk and stage D1's table."""

    agree = ml.agreement(ref, table, k)
    pct = [100.0 * r / max(t, 1) for r, t in agree["per_draft"]]
    fig = round_figures(table, greedy, new)
    dm = differing(table, main, k)
    dd = "" if d1 is None else " differ_d1={}".format(differing(table, d1, k)[0])
    return (f"KT part=draft_agree_variant variant={name} " + " ".join(f"d{j + 1}={pct[j]:.1f}" for j in range(k)) + " "
            + " ".join(f"tokens_r{r}={fig[r]['tokens']:.2f}" for r in sorted(fig)) + " " + " ".join(f"rounds_r{r}={fig[r]['rounds']}" for r in sorted(fig))
            + " " + " ".join(f"kept_r{r}={fig[r]['kept']:.3f}" for r in sorted(fig)) + f" differ_main={dm[0]} differ_main_positions={dm[1]}{dd} "
            f"({VARIANT_TEXT[name]}; one walk; differ_main: drafts that are not the main walk's (0: the swapped piece changes no draft); "
            "differ_d1: drafts that are not stage D1's launch table's)")


def d4_lines(kit, d4: dict, rows_differ: int | None, rows_checked: int, differ_prev: int | None = None) -> tuple[list[str], bool]:
    """Stage D4's S1 and S2 check lines from a walk's counts (``DeviceMtp.d4``) and the walk without extension rows -> (lines, all passed).
    ``rows_differ``: alignment rows whose residual bits differ between the walk and a walk without extension rows (None: not run)."""

    positions, ring = getattr(kit, "positions", "host"), getattr(kit, "ring_mode", "none")
    pm, lanes, restored = d4["pm"], d4["lanes"], d4["ring_restored"]
    lines, ok = [], not d4["errors"]
    for e in d4["errors"]:
        lines.append(f"mtp_row: D4 CHECK failed: {e}")
    if positions == "device":
        good = pm[1] > 0 and pm[0] == pm[1]
        ok = ok and good
        lines.append(f"mtp_row: D4 S1 GATE {'PASS' if good else 'FAIL'} position on the device: after {pm[0]} of {pm[1]} alignment rows the scalar P_m, written "
                     "once by the host and advanced and rolled back by device ops, stands one past the row")
    good = lanes[1] > 0 and lanes[0] == lanes[1]
    ok = ok and good
    lines.append(f"mtp_row: D4 S1 GATE {'PASS' if good else 'FAIL'} drafts in one device row: on {lanes[0]} of {lanes[1]} rounds lanes 0 .. R-2 of the draft row "
                 "are the round's drafts d_1 .. d_{R-1} in order")
    if restored[1]:
        good = restored[0] == restored[1]
        if ring == "device":
            ok = ok and good
        lines.append(f"mtp_row: D4 S2 {'GATE ' + ('PASS' if good else 'FAIL') if ring == 'device' else 'NOTE'} ring slot: the extension rows changed it in "
                     f"{d4['ring_changed']} of {restored[1]} rounds; after the round it is the bytes of before in {restored[0]} of {restored[1]} (ring restore {ring})")
    if rows_differ is not None:
        good = rows_differ == 0
        if ring == "device":
            ok = ok and good
        lines.append(f"mtp_row: D4 S2 {'GATE ' + ('PASS' if good else 'FAIL') if ring == 'device' else 'NOTE'} alignment rows after extension rows against a walk "
                     f"without extension rows: {rows_checked - rows_differ} of {rows_checked} residuals bit-equal (ring restore {ring})")
    lines.append(f"KT part=d4_state positions={positions} ring={ring} pm_right={pm[0]}/{pm[1]} lanes_right={lanes[0]}/{lanes[1]} ring_changed={d4['ring_changed']} "
                 f"ring_restored={restored[0]}/{restored[1]}" + ("" if rows_differ is None else f" align_differ={rows_differ}/{rows_checked}")
                 + ("" if differ_prev is None else f" differ_prev={differ_prev}") + f" errors={len(d4['errors'])} gate={'pass' if ok else 'fail'}")
    return lines, ok


def rows_differing(first, second) -> tuple[int, int]:
    """(alignment rows whose residual bits differ, rows compared) between two walks' records (``mtp_launch.aligned``)."""

    a, b = ml.aligned(first), ml.aligned(second)
    if len(a) != len(b):
        return max(len(a), len(b)), max(len(a), len(b))
    return sum(not np.array_equal(x["residual"], y["residual"]) for x, y in zip(a, b)), len(a)


# ---- the chips: a longer decode and its eager table, made in the same run (the gate's figure over enough rounds)
WALK_FILES = ("greedy_walk.npz", "table_eager_walk.npz")


def long_reference(backend, greedy, tokens: int, cache: Path | None, log=print):
    """A one-row greedy decode of the stored prompt with ``tokens`` generated tokens and the EAGER drafter's table over it, both from this
    process and this build, BEFORE the MTP layer's launch is installed (as ``mtp_launch d1`` takes its eager walk): the two tables of the gate
    then cover the same positions of the same decode.  -> (the decode, the eager table, lines).  ``cache``: a folder; when it holds both files
    for this prompt and length they are loaded and nothing runs on the chips here (the target state stays at position 0), else they are
    written there.  Costs, from earlier runs: the decode about 0.25 s a token (every step reads the logits and two rows back; my estimate from
    a run's whole time), the eager drafter 0.36 to 0.56 s a position (46 to 71 s for 127 in d1)."""

    lines = []
    if cache is not None and all((cache / f).exists() for f in WALK_FILES):
        long, table = rounds.Greedy.load(cache / WALK_FILES[0]), mtp_replay.DraftTable.load(cache / WALK_FILES[1])
        if long.prompt == greedy.prompt and len(long.tokens) == tokens and long.finals and len(table.drafts) == tokens - 1:
            lines.append(f"mtp_row: D3 LONG the decode of {tokens} tokens and its eager table are {cache}'s (made by an earlier run of this runner)")
            return long, table, lines
        lines.append(f"mtp_row: D3 LONG {cache} holds another prompt or length ({len(long.tokens)} tokens, {len(table.drafts)} positions): made again")
    t0 = time.time()
    long = rounds.one_row_greedy(backend, greedy.prompt, tokens, log=log)
    t1 = time.time()
    same = sum(a == b for a, b in zip(long.tokens, greedy.tokens))
    lines.append(f"mtp_row: D3 LONG one-row greedy decode: {tokens} tokens after the {len(greedy.prompt)}-token prompt in {t1 - t0:.0f} s "
                 f"({1000 * (t1 - t0) / (len(greedy.prompt) + tokens - 1):.0f} ms a step); its first {min(len(greedy.tokens), tokens)} tokens equal the stored "
                 f"decode's at {same}")
    eager = ml.ProbeMtp(backend, launch=False)
    drafter = mtp_drafts.MtpDrafter(eager, 5, log=log)
    table, _ = ml.walk(drafter, eager, long, log=log)
    drafter.close()
    lines.append(f"mtp_row: D3 LONG the eager drafter's table: {len(table.drafts)} positions in {time.time() - t1:.0f} s "
                 f"({(time.time() - t1) / max(len(table.drafts), 1):.2f} s a position)")
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        long.save(cache / WALK_FILES[0])
        table.save(cache / WALK_FILES[1])
    return long, table, lines


# ---- the chips: the walk
def one_walk(backend, kit, greedy, k: int, log, guard_of):
    """The captured decode walked once with device rows -> (the adapter with its records, the table, seconds)."""

    kit.step.reset()  # the rings and the QSA launch's state, as a first launch needs them (once a walk, not once a row)
    ops = DeviceMtp(kit, guard_of)
    drafter = mtp_drafts.MtpDrafter(ops, 5, log=log)
    t0 = time.time()
    table, _ = ml.walk(drafter, ops, greedy, k=k, log=log)
    drafter.close()
    return ops, table, time.time() - t0


def variant_walks(backend, kit, greedy, ref, main, names, d1=None, k: int = 4, log=print) -> list[str]:
    """One more walk a name of ``VARIANTS``, each with pieces of the row swapped for their D1 forms, the settings put back after.  A variant that
    throws is one line; the others go on.  They run last: every line of the main walks is printed before the first."""

    guard_of = lambda what: ml.guard(backend, f"mtp_row: {what}", dump=kit.hang_lines)  # noqa: E731
    lines, new = [], len(greedy.tokens) - 5
    for name in names:
        want = VARIANTS[name]
        saved = (getattr(backend, "mtp_refresh", True), kit.head_mode, kit.embed_mode)
        try:
            log(f"mtp_row: D3 VARIANT {name}: walking ({VARIANT_TEXT[name]})")
            backend.mtp_refresh = bool(want.get("refresh", saved[0]))
            kit.head_mode, kit.embed_mode = want.get("head", saved[1]), want.get("embed", saved[2])
            _, table, _ = one_walk(backend, kit, greedy, k, log, guard_of)
            lines.append(variant_line(name, table, greedy, ref, main, d1, new, k))
        except Exception as e:  # noqa: BLE001
            lines.append(f"mtp_row: D3 VARIANT {name} failed: {type(e).__name__}: {str(e)[:300]}")
        finally:
            backend.mtp_refresh, kit.head_mode, kit.embed_mode = saved
    return lines


def walk_check(backend, kit: Kit, greedy, ref: mtp_replay.DraftTable, out: Path | None = None, k: int = 4, agree_min: float = ml.AGREE_MIN,
               log=print, d1=None, variants=(), save_as: str = "table_device.npz", d4: bool = False, prev=None) -> tuple[list[str], bool]:
    """The captured decode walked twice with device rows (``DeviceMtp``; untraced, the host reads each token back for the table and writes the
    position scalar and each alignment row's token and root) -> (the lines, every gate passed).  ``d1``: stage D1's launch table, for the
    count of drafts that differ from it; ``variants``: names of ``VARIANTS``, one more walk each after the gate's lines."""

    step, walks = kit.step, []
    guard_of = lambda what: ml.guard(backend, f"mtp_row: {what}", dump=kit.hang_lines)  # noqa: E731
    lines = []
    for run in (1, 2):
        ops, table, seconds = one_walk(backend, kit, greedy, k, log, guard_of)
        bad, total = step.clobbered()
        s = np.array([r["row_s"] for r in ops.records]) * 1000
        lines.append(f"mtp_row: D3 WALK {run}: {len(ops.records)} rows in {seconds:.0f} s (untraced, host-synchronized: median {float(np.median(s)):.1f} "
                     f"ms a row, not the row's time); CONSTANTS at its end: {bad} of {total} cores overwritten (no refresh ran)")
        walks.append((ops, table))
    (ops1, t1), (ops2, t2) = walks
    deterministic = t1.drafts == t2.drafts and ml.same_bits(ops1, ops2)
    agree = ml.agreement(ref, t1, k)
    new = len(greedy.tokens) - 5
    fig_ref, fig_got = round_figures(ref, greedy, new), round_figures(t1, greedy, new)
    tok_ref, tok_got = {r: fig_ref[r]["tokens"] for r in fig_ref}, {r: fig_got[r]["tokens"] for r in fig_got}
    rounds_text, extra = round_lines(fig_got, fig_ref, agree["positions"])
    if d1 is not None:
        n, at = differing(t1, d1, k)
        extra += f" differ_d1={n}"
        rounds_text.append(f"mtp_row: D3 against stage D1's launch table (the eager mixer and head around the layer's launch): {n} drafts differ, at {at} positions")
    more, passed = agree_lines(agree, tok_ref, tok_got, deterministic, ops1.fed, ml.disagreements(ref, t1, {}, None, k), agree_min=agree_min,
                                fuse=getattr(kit, "fuse_form", None), extra=extra + f" walk_tokens={len(greedy.tokens)}",
                                before=rounds_text)
    if out is not None:
        t1.save(out / save_as)
    lines += more
    if d4:  # stage D4's S1 and S2: the walk's device-state counts, and one walk without extension rows (k = 1: the drafter proposes d_1 alone)
        try:
            ops0, _, _ = one_walk(backend, kit, greedy, 1, log, guard_of)
            differ, checked = rows_differing(ops1, ops0)
        except Exception as e:  # noqa: BLE001
            differ, checked = None, 0
            lines.append(f"mtp_row: D4 the walk without extension rows failed: {type(e).__name__}: {str(e)[:300]}")
        more, ok = d4_lines(kit, ops1.d4, differ, checked, None if prev is None else differing(t1, prev, k)[0])
        lines += more
        passed = passed and ok
    if variants:
        lines += variant_walks(backend, kit, greedy, ref, t1, variants, d1, k, log)
    return lines, passed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--greedy", required=True, help="rounds.py greedy's npz (tokens and target residuals)")
    ap.add_argument("--table", required=True, help="the eager drafter's table (runs/mtpaccept-20261222T013951Z/t_51/table.npz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=5, help="the traces are made at the last of this many rows (5: position 4)")
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--batches", type=int, default=10)
    ap.add_argument("--chain", type=int, default=3, help="the rows of the chain's trace")
    ap.add_argument("--head", choices=HEADS, default="topk", help="topk: the LM head launch's top-k mode; eager: the logits launch and today's device argmax chain")
    ap.add_argument("--embed", choices=EMBEDS, default="fused",
                    help="the token row's embedding: fused, one program on a hidden-sharded copy of the table (embed_row.py); eager, today's chain")
    ap.add_argument("--head-k", type=int, choices=HEAD_K, default=8,
                    help="the top-k head's list length (the draft token is the lists' first entry; 32 is the served sampling length, stage D3's)")
    ap.add_argument("--fuse-form", choices=FUSE_FORMS, default="eager",
                    help="mtp_fuse's sum: eager, the eager mixer's three BF16 cuts (each projection, then ttnn.add of the two); once, one cut of the fp32 sum")
    ap.add_argument("--fuse-check", type=int, default=1, help="0 skips the eager input mixer's reference row (KT part=draft_fuse_form; with --trace 1 only)")
    ap.add_argument("--trace", type=int, default=1, help="0 skips the traces")
    ap.add_argument("--walk", type=int, default=1, help="0 skips the walk of the captured decode")
    ap.add_argument("--refresh", type=int, default=0, help="1: the host writes the launch's constants again before every launch (as d1; a diagnostic, no traces)")
    ap.add_argument("--agree-min", type=float, default=ml.AGREE_MIN)
    ap.add_argument("--walk-tokens", type=int, default=0,
                    help="0: the walk is the stored decode's (--greedy, --table).  N: the walk is a one-row greedy decode of the same prompt with N "
                         "generated tokens, made here with the eager drafter's table over it before the launch is installed (about 1110 for 300 rounds at R=5)")
    ap.add_argument("--walk-cache", default="", help="a folder for the long decode and its eager table: loaded when it holds them, else written")
    ap.add_argument("--positions", choices=POSITIONS, default="host", help="D4 S1: device = one position scalar P_m, advanced and rolled back by device ops")
    ap.add_argument("--ring", choices=RINGS, default="none", help="D4 S2: device = the MTP layer's ring slot saved before a round's extension rows and put back after")
    ap.add_argument("--d4", type=int, default=0, help="1: the walk prints stage D4's S1 and S2 check lines (KT part=d4_state) and walks once more without extension rows")
    ap.add_argument("--table-prev", default="", help="an earlier device table (a d3 run's table_device.npz): differ_prev counts the drafts that differ from it")
    ap.add_argument("--table-d1", default="", help="stage D1's launch table (runs/d1-20261223T024730Z/table_launch.npz): differ_d1 counts the drafts that differ from it")
    ap.add_argument("--variants", default="", help=f"comma-separated, of {', '.join(VARIANTS)}: one more walk each, with that piece in its D1 form "
                                                   "(KT part=draft_agree_variant)")
    ap.add_argument("--timeout", type=float, default=300.0, help="seconds a wait may take before the run stops (the runner gives 20)")
    a = ap.parse_args(argv)
    from models.demos.blackhole.qwen38_flash_next.persistent import qstep, rows_full as rf

    if qstep.N_QSA != 13:
        sys.exit("mtp_row: PERSIST_MTP_LAUNCH=1 must be set before the process starts (the QSA region has a thirteenth ring only then)")
    if a.refresh and a.trace:
        sys.exit("mtp_row: --refresh 1 is the walk's diagnostic: a trace cannot hold the host's writes (--trace 0)")
    variants = [v for v in a.variants.split(",") if v]
    if any(v not in VARIANTS for v in variants):
        sys.exit(f"mtp_row: --variants takes {', '.join(VARIANTS)}, got {a.variants!r}")
    d1 = mtp_replay.DraftTable.load(Path(a.table_d1)) if a.table_d1 else None
    prev = mtp_replay.DraftTable.load(Path(a.table_prev)) if a.table_prev else None
    greedy = rounds.Greedy.load(Path(a.greedy))
    ref = mtp_replay.DraftTable.load(Path(a.table))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    backend = rf.ChipBackend.served(out, greedy.prompt[0], mtp=True, room=True)
    backend.timeout = a.timeout
    rc, kit = 0, None
    try:
        walk_greedy, walk_ref = greedy, ref
        if a.walk and a.walk_tokens:
            if a.walk_tokens < 16:
                sys.exit("mtp_row: --walk-tokens is 0 or at least 16")
            walk_greedy, walk_ref, lines = long_reference(backend, greedy, a.walk_tokens, Path(a.walk_cache) if a.walk_cache else None,
                                                          log=lambda *args, **kw: print(*args, **{**kw, "flush": True}))
            n, at = differing(walk_ref, ref)
            lines.append(f"mtp_row: D3 LONG the eager table against the stored one on the positions both have: {n} drafts differ, at {at} positions "
                         "(0: this run's eager drafter is the stored table's)")
            for line in lines:
                print(line, flush=True)
        q = ml.install(backend)
        print(f"mtp_row: D3 the MTP layer's launch installed as layer {ml.MTP_LAYER}, ring slot {q}", flush=True)
        # one backbone step before the first MTP launch (mtp_launch.prime), at the position the target's state stands at: 0, or the long decode's end
        at = int(backend.state.position)
        if at == 0:
            ml.prime(backend, greedy)
        else:
            backend.step(int(walk_greedy.tokens[-1]), at, False)
        eager_ref = None
        if a.trace and a.fuse_check:  # before the kit's L1 tensors are made: the eager mixer runs inside the draft room, as in stages D1 and D2
            try:
                eager_ref = eager_mixed(backend, greedy, a.rows - 1)
            except Exception as e:  # noqa: BLE001
                print(f"mtp_row: D3 FUSE the eager mixer's reference row failed (no KT part=draft_fuse_form): {type(e).__name__}: {str(e)[:300]}", flush=True)
        backend.installed.step.reset()
        backend.mtp_refresh = bool(a.refresh)
        log = lambda *args, **kw: print(*args, **{**kw, "flush": True})  # noqa: E731
        kit = Kit(backend, head=a.head, tokens=max(4, a.chain + 1), log=log, fuse_form=a.fuse_form, head_k=a.head_k, embed=a.embed,
                  positions=a.positions, ring=a.ring)
        backend.mtp_hang_dump = kit.hang_lines  # the layer launch's own watchdog prints every launch kind's lines
        print(kit.describe(), flush=True)
        if a.trace:
            try:
                for line in time_row(backend, kit, greedy, a.rows, a.repeats, a.batches, a.chain, log=log, eager_ref=eager_ref):
                    print(line, flush=True)
            except Exception as e:  # noqa: BLE001
                rc = 1
                print(f"mtp_row: D3 TRACE failed: {type(e).__name__}: {str(e)[:600]}", flush=True)
        if a.walk:
            try:
                lines, passed = walk_check(backend, kit, walk_greedy, walk_ref, out, agree_min=a.agree_min, log=log, d1=d1, variants=variants,
                                           d4=bool(a.d4), prev=prev)
                for line in lines:
                    print(line, flush=True)
                rc = rc or (0 if passed else 4)
            except Exception as e:  # noqa: BLE001
                rc = 1
                print(f"mtp_row: D3 WALK failed: {type(e).__name__}: {str(e)[:600]}", flush=True)
    finally:
        try:
            if kit is not None:
                kit.close()
        finally:
            backend.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
