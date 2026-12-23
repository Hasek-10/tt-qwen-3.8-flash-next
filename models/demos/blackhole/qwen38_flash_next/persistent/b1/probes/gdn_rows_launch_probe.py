"""Stage R4's chip probe (NOTES 29b): a GDN layer's launch at R rows against the same launch at one row, row by row, bit for bit.

The launch is a GDN layer's as layer_route runs it, from the blocks (b1/fused_ops/gdn_rows): the GDN step on the head cores, the
layer's output projection, its two gated-residual pairs, the router and the experts, and the tail (the next layer's attention
read).  At one row the heads are the served GdnHead (two cores a head, the served variant defines) handing their gated row to
CTRL's hub.  At R rows the heads are GdnRowsHead (four cores a head) on rows 0..R-1 of one projection tile, row r's gated output
goes to hub r (CTRL, then idle cores), and RouteFabric on one more idle core owns the route's fabric channels.  With --head rows
the R-row heads are GdnHeadRows instead (b1/unified_kernels/gdn_head_rows.hpp: the served head's operations over the rows,
--split 2 or 4 cores a head).

The rows are R consecutive captured tokens (captures-attn/layer<L>.npz, --tokens): each row's projection is the token's attention
input times the layer's fused projection (on the host, rounded to bf16), its injection and residual are the captured ones.  The
GDN state and the conv history start at zero (position 0's), so the one-row reference is R one-row launches in sequence from
that state, each on the state and the conv slots the one before left.  --history: the conv history is instead the projections of
the three tokens before the first (the one-row launches' first three ring slots likewise), so every history row is read.

  1. the reference: R one-row launches in sequence; after each, the residual out, the tail's block, the gated row and the state;
  2. the launch at R rows, --repeats times, on fresh zero outputs: row r's residual out, block and gated row against reference
     launch r's, and prefix state slot r against the state after reference launch r, bit for bit; rows R..31 of the gated tile
     must stay zeros and the state the rows read must stay untouched;
  3. sanity checks: each reference launch's residual against float64 (fl.reference on its own gated output, projected on the
     host), gated rows and states against gdn_step's host reference (reported, not gated);
  4. one row again (token 0 from zero state), which must still be reference launch 0.

  5. --time N: then N launches of row 0 alone (the served GdnHead) and N at R rows (the chosen head), each timed by hub 0's
     stamps (CTRL in both): the hub's wait for the heads (its start to the heads' handoffs, words 31 and 30) and to the heads'
     reads (word 29), per chip, with their medians.  With --stamps (GdnHeadRows' study build, GDN_HR_STAMPS) each R-row launch
     also gives every head core's phase stamps (head_rows.stamp_names): their medians over the launches, chips and cores, the
     slowest core's, the pack thread's phase durations, and the slowest launch's against the median; the raw stamps go to
     --out as stamps.npy.

GdnHeadRows' variants (head_rows.pieces, each moves time and never a value, so every check above still holds): --fused-carry
(the next row's decay in this row's outer product), --reader-writes (the prefix states written by NCRISC, off the hubs'
signals), --outs-depth D (the rows the prefix states and the read-out rows may run ahead of their writes), --lean-gates (the
gates' SFPU steps on face 0 alone, the served one-row head's call) and --sender-gates (the group's sender pushes its gates before its
window's reads).

The route's switches at R rows (gdn_rows/op.py ``program``; each moves time and never a value): --row-tile (the streamers put
the rows in one tile, b1/row_tile.py and b1/ROWTILE.md) and --reduce MASK (stage S2's ROUTE_REDUCE, b1/route_reduce.py and
b1/REDUCE.md: all, or a comma list of union, x4, w2, turn, h1, one and group, or the number).  The one-row reference is today's build.

  6. --alternate N --builds LIST: then N rounds in this one process, each a launch of row 0 alone (the served GdnHead), the same
     after 0.2 s idle, then each R-row build of LIST once (the order turns by one each round).  Every launch is checked bit for
     bit as in 2 (the one-row launches against reference launch 0: the residual out, the block, the gated row and the state),
     and timed on every chip by its own clock: hub 0's wait for the heads (its start to their handoffs) and for their reads, its
     step (the handoffs to its last stamp) and the step's segments, and the launch on the host's clock (a clock pair a chip just
     before it) from hub 0's start to the last hub's last stamp; at R rows every hub's step stamps too.  It prints each build's
     medians (at R rows each hub's stamps and segments on chip 0) and each build's paired difference from the first (a round's two
     launches; each hub's segments too).  A build is its switches joined by "+": a head form (scan for
     GdnRowsHead; s2 or s4 for GdnHeadRows at two or four cores a head, with its variants fused, lean, sender, reader and dD for
     --outs-depth D) and the route's (off for none, tile, and stage S2's union, x4, w2, turn, h1, one, group, join, link, all or a
     mask), e.g.
     s4+fused+lean+sender,s4+fused+lean+sender+tile+x4+w2+turn+h1.  A build that names no head form has the command line's.
     --one-row-rect adds a launch of row 0 alone with the route hub's one multicast rectangle (``OneShot.one_rect``, b1/REDUCE.md
     23: its runtime arguments alone) to every round, next to row 0 alone (the two in turns first), checked as row 0 alone and
     paired against it ("1 row rect minus 1 row").  With it --builds may be left out: the rounds are then the one-row launches.
     On the mock it builds that launch after the one-row launches and reports whether any kernel was built again (none should be).

The rows program's options at R rows (gdn_rows/op.py ``program`` and head_rows.pieces; b1/ROWS_PROGRAM.md; each moves a buffer,
a link or a read and never a value): --union-ids (V on CB 14, the rows in one tile's buffers on 15 and 16), --split-links (the
fabric core forward on link 0, backward on link 1), --v-hub (V in the hub range on the streamers: the hub-range tensor sharded
over every core, which the probe first checks has the hubs-only tensor's address) and --ring-history (GdnHeadRows reads the conv
history from the ring's three older slots, the one-row launches' own, not from the history tensor).  --rebase-hub
(ROUTE_HUB_REBASE) gives the route hubs the rows program's region layout (gdn_rows/op.py ``hub_layout``: the high part above the
broadcast span), which the probe's hub region holds whatever the builds.  As build tokens they are ids, links, vhub, ring (with s2
or s4) and rebase.  --fine-stamps (build token fine; ROUTE_HUB_FINE, b1/REDUCE.md 19) adds the route hubs' finer stamps, a
diagnostic build: with --alternate the probe prints every hub's stamps inside u out and tail X12 and, with one, hub 0's issue
time of every event and the other rows' hand-over.  --one-rect (build token rect; b1/REDUCE.md 22) gives the route hubs one
multicast rectangle over the same cores (gdn_rows/op.py ``one_rect``), a change of their runtime arguments alone.  When it
builds its rig, the probe zeroes the fabric core's counts, done word and descriptors (gdn_rows/op.py ``fabric_words``) once.

usage: gdn_rows_launch_probe.py [--tokens 0,1,2,3,4] [--layer 2] [--repeats 2] [--head scan|rows] [--split 2|4] [--history]
                                [--fused-carry] [--reader-writes] [--outs-depth D] [--lean-gates] [--sender-gates] [--stamps]
                                [--row-tile] [--reduce MASK] [--union-ids] [--split-links] [--v-hub] [--ring-history] [--rebase-hub]
                                [--fine-stamps] [--one-rect] [--time N]
                                [--alternate N [--builds LIST] [--one-row-rect]] [--out DIR] [--timeout 60]
Before every launch at R rows it reads the live L1 tensors and prints each core kind's buffers against the room below the
lowest one ("L1 at the launch"); a launch that would not fit is not made (exit 4, nothing launched).  The probe's own L1 is
kept to what the launch at R rows needs: the rows' hub range and activation region at the top of L1, the small tensors below
them, each reference launch's projection row made for it and freed after it, each repeat's outputs freed before the next's.
Exit 0 all equal, 4 a difference, 3 a launch that did not come back (reset the board).  Every launch is named on a line of its
own before it is enqueued ("launch: ..."), so a program tt-metal refuses is the one named last.  On the mock cluster it builds
both programs and allocates their buffers (a CB that would overlap an L1 tensor is refused there too), reports each kernel's
code size and each core kind's L1, then builds and allocates every build of --builds and reports its cores and L1, and runs
nothing.  For every program it builds there it reports the kernel-config ring the program takes on a chip (b1/config_ring.py:
the runtime arguments, semaphores, buffer configuration and binaries that tt-metal places in each core's 70,656-byte
kernel-config buffer, a check the mock skips) and exits 5 if a program is over the buffer.  The finer stamps (fine) and two
together are refused before anything is built: their route hub is over the buffer at 2 to 5 rows (b1/REDUCE.md 26).
The mock opens with the chips' L1_SMALL region (oneshot.L1_SMALL), so its L1 addresses and margins are the chips'.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
import types
import warnings
from pathlib import Path
from typing import NamedTuple

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v]
import numpy as np  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import bench  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import gdn_route  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import qstep  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import config_ring  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import head_rows  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs  # noqa: E402

TAG = "PROBE"
QKV = 2560
# the served one-row head (full.py PRESETS: --fuse-gdn-split 2 --fuse-gdn-row-sfpu 2 --fuse-gdn-packed --fuse-gdn-packed-taps
# --fuse-gdn-gates-first --fuse-gdn-row-ops --fuse-gdn-out-hub --fuse-gdn-fast-reads --fuse-gdn-rec-merged --fuse-gdn-norms-paired
# --fuse-gdn-norms-half --fuse-gdn-early gate_rows,gates_early,state_late,norm_own)
SERVED_HEAD = dict(split=2, row_sfpu=2, packed=True, row_ops=True, packed_taps=True, gates_first=True, out_hub=True, fast_reads=True,
                   norms_paired=True, norms_rne="half", rec_merged=True)
SERVED_EARLY = ("gate_rows", "gates_early", "state_late", "norm_own")
STEMS = ("layer_route_head_kernel", "gdn_rows_streamer_kernel", "route_hub_kernel", "route_fabric_kernel")
ELF_RISCS = ("ncrisc", "brisc", "trisc0", "trisc1", "trisc2")


def bits(a) -> np.ndarray:
    a = a.numpy() if isinstance(a, torch.Tensor) else np.asarray(a)
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)


def rms_rel(got, want) -> float:
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    return float(np.sqrt(np.mean((got - want) ** 2)) / max(np.sqrt(np.mean(want**2)), 1e-30))


class Inputs:
    """The layer's GDN weights and the rows' inputs on the host, per chip: the projections (bf16), the conv taps, dt_bias and
    -exp(A_log), the norm, and the output projection's columns (for the float64 check)."""

    def __init__(self, layer: int, captures: str, toks: list[int], history: bool = False):
        from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
        from models.demos.blackhole.qwen38_flash_next.tt.gdn import Qwen38GDNWeights

        w = Qwen38GDNWeights.from_checkpoint(Qwen38Checkpoint(Path(bench.CHECKPOINT)), layer)
        shards = [w.device_shard(c) for c in range(4)]
        self.caps = np.load(f"{captures}/layer{layer}.npz")
        x = torch.from_numpy(self.caps["attn_block_in"][toks].astype(np.float32)).bfloat16().float()  # [R, 2560]
        before = list(range(toks[0] - 3, toks[0])) if history else []
        xh = torch.from_numpy(self.caps["attn_block_in"][before].astype(np.float32)).bfloat16().float() if history else None
        pad = lambda m: torch.cat([m.float(), torch.zeros(32 - m.shape[0], m.shape[1])])
        self.proj, self.taps, self.dt_bias, self.neg_exp_a, self.out_w, self.hist = [], [], [], [], [], []
        for sh in shards:
            fused = torch.cat([sh.qkv.float(), sh.z.float(), pad(sh.a), pad(sh.b)])  # [4160, 2560], today's qkvzab per chip
            self.proj.append((x @ fused.T).bfloat16())  # [R, 4160]
            # the conv history rows 0..2: the three tokens before the first's q/k/v (--history), else zeros
            self.hist.append((xh @ fused.T).bfloat16()[:, :QKV] if history else torch.zeros(3, QKV, dtype=torch.bfloat16))
            self.taps.append([sh.conv[:, 0, k].bfloat16() for k in range(4)])
            self.dt_bias.append(sh.dt_bias.float())
            self.neg_exp_a.append(-torch.exp(sh.A_log.float()))
            self.out_w.append(sh.out.double())  # [2560, 1536]: this chip's gated values to the hidden
        self.norm = shards[0].norm.bfloat16()
        self.toks = toks

    def host_steps(self):
        """gdn_step's host reference over the rows, per chip, from the zero state and zero conv history: (gated [R, 1536] bf16,
        states after each row [R, 12, 128, 128] fp32) a chip."""

        out = []
        for c in range(4):
            proj = self.proj[c]
            window = [self.hist[c][k : k + 1] for k in range(3)] + [proj[r : r + 1, :QKV] for r in range(len(self.toks))]
            state = torch.zeros(1, gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM)
            gated, states = [], []
            for r in range(len(self.toks)):
                state, g, *_ = gs.reference_step(proj[r : r + 1], window[r : r + 3], self.taps[c], self.dt_bias[c], self.neg_exp_a[c],
                                                 self.norm, state)
                gated.append(g[0])
                states.append(state[0])
            out.append((torch.stack(gated), torch.stack(states)))
        return out

    def attn_out(self, gated: list) -> np.ndarray:
        """The output projection in float64 of one row's gated values (a [1536] array a chip): the attention output [2560]."""

        return sum(self.out_w[c].numpy() @ np.asarray(gated[c], np.float64) for c in range(4))


class Form(NamedTuple):
    """An R-row launch's head form: GdnRowsHead ("scan", four cores a head) or GdnHeadRows ("rows", ``split`` cores a head, with
    head_rows.pieces' variants)."""

    head: str
    split: int
    fused: bool = False
    reader: bool = False
    depth: int = 2
    lean_gates: bool = False
    sender_gates: bool = False
    ring: bool = False

    def variant(self) -> dict:
        return {"fused": self.fused, "reader": self.reader, "depth": self.depth, "lean_gates": self.lean_gates,
                "sender_gates": self.sender_gates, "ring": self.ring}

    def label(self) -> str:
        if self.head != "rows":
            return "GdnRowsHead"
        on = [n for n, v in (("fused carry", self.fused), ("reader writes", self.reader), ("lean gates", self.lean_gates),
                             ("sender gates", self.sender_gates), ("ring history", self.ring)) if v]
        return f"GdnHeadRows split {self.split}" + "".join(f", {n}" for n in on) + (f", prefix depth {self.depth}" if self.depth != 2 else "")


class Opts(NamedTuple):
    """An R-row launch's rows-program options (gdn_rows/op.py ``program``): the union's CB ids, split links, V in the hub range,
    the hubs' rebased layout; the hubs' finer stamps (a diagnostic build); and the hubs' one multicast rectangle."""

    ids: bool = False
    links: bool = False
    vhub: bool = False
    rebase: bool = False
    fine: bool = False
    rect: bool = False

    def label(self) -> str:
        on = [n for n, v in (("union CB ids", self.ids), ("split links", self.links), ("V in the hub range", self.vhub),
                             ("rebased hub layout", self.rebase), ("finer hub stamps", self.fine),
                             ("one multicast rectangle", self.rect)) if v]
        return ", ".join(on) or "no rows-program options"


def form_of(head: str, split: int, variant: dict) -> Form:
    """The command line's head form (--head, --split and GdnHeadRows' variant options, ``variant`` as head_rows.pieces takes them)."""

    return Form("rows", split, **variant) if head == "rows" else Form("scan", rop.ROWS_SPLIT)


class Probe:
    def __init__(self, mesh, layer: int, rows: int, fixed: str, w_fidelity: str, head: str = "scan", split: int = 2, variant=None,
                 stamps: bool = False, tile8: bool = False, reduce: int = 0, hub_reduce: int = 0, opts=None, all_hub: bool = False):
        """``tile8``, ``reduce``, ``opts`` (an Opts): the R-row launch's route switches and rows-program options (gdn_rows/op.py
        ``program``); ``hub_reduce``: the masks of every other build this probe launches, for the hubs' region (rop.regions);
        ``all_hub``: the hub region as the hub-range tensor over every core (rop.hub_range), for V in the hub range, after
        checking that it has the hubs-only tensor's address (``hub_check``)."""

        self.mesh, self.layer, self.rows, self.head, self.split = mesh, layer, rows, head, split
        self.variant = dict(variant or {})  # GdnHeadRows' fused / reader / depth / lean_gates / sender_gates
        self.tile8, self.reduce, self.opts = tile8, reduce, opts or Opts()
        self.older = None  # the conv ring's three older slots, for a ring-history form (main sets them)
        self.form = form_of(head, split, self.variant)
        one = self.one = osh.OneShot(mesh, [layer], {"fixed": fixed, "w_fidelity": w_fidelity}, tail=[layer], out=[layer], defer=True)
        one.load()
        if one.t[layer]["kind"] != (True, False, True):
            raise RuntimeError(f"layer {layer}: a GDN layer's launch with its output projection and the tail read (got kind {one.t[layer]['kind']})")
        geo = self.geo = one.geo
        if bench.MOCK:  # the mock's gr_read.noc_map is all zeros (BUILDER-NOTES lesson 12)
            gs.gr_read.noc_map = lambda _mesh: geo.noc
        self.avoid = [qstep.second_hub(geo)]  # the QSA hub's core in the served launches
        self.p1 = rop.placement(geo, 1, self.avoid)
        self.pr = rop.placement(geo, rows, self.avoid, split=split if head == "rows" else None)
        self.placements = {self.form[:2]: self.pr}
        self.i = rop.ids()
        self.stamps = None  # GDN_HR_STAMPS' tensor: a page of the five RISCs' 64 words a head core, each chip its own
        if stamps:
            words = head_rows.STAMP_RISCS * head_rows.STAMP_WORDS
            self.stamps = ttnn.from_torch(torch.zeros(1, 1, len(self.pr.heads), words, dtype=torch.int32), dtype=ttnn.uint32,
                                          layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                          mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        hub_bytes, act_bytes = rop.regions(rows, reduce | hub_reduce)
        # The rows' hub range and activation region replace OneShot's, at the top of L1 with nothing above them: OneShot's two
        # semaphores go first (new ones are made below), and the projection row's tensor is made after them, so that the small
        # tensors lie below the activation region and not above it (at five rows the union streamer's buffers need that room).
        one.sems = []
        ttnn.deallocate(one.hub_t)
        ttnn.deallocate(one.act_t)
        one.hub_t = fl.sharded_l1(mesh, self.pr.hubs + [self.pr.fab], hub_bytes)
        self.hub_check = None
        if all_hub:  # the same bytes a core over every core: the same lockstep address, or the rows program's layout fails
            hubs_only = one.hub_t.buffer_address()
            ttnn.deallocate(one.hub_t)
            one.hub_t = rop.hub_range(mesh, geo, hub_bytes)
            self.hub_check = (hubs_only, one.hub_t.buffer_address(), geo.grid[0] * geo.grid[1])
            if self.hub_check[0] != self.hub_check[1]:
                raise RuntimeError(f"the hub range over every core is at {self.hub_check[1]:#x}, the hubs-only region at {hubs_only:#x}")
        one.act_t = fl.sharded_l1(mesh, geo.streamers, act_bytes)
        one.hub, one.act = one.hub_t.buffer_address(), one.act_t.buffer_address()
        one.sems = [ttnn.create_global_semaphore(mesh, bench.crs(self.pr.hubs), 0) for _ in range(2)]
        # pieces(uniform="all") takes the projection row's tensor (the writer's accessor in every build; this launch writes none)
        one.proj = ttnn.from_torch(torch.zeros((1, 1, 1, osh.PROJ_WIDTH), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                   device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        self.hub_bytes, self.act_bytes = hub_bytes, act_bytes
        if not bench.MOCK:  # every hub's constants (OneShot writes them into CTRL's region when it starts)
            ones = np.zeros((4, 16, 16), np.float32)
            ones[:, 0] = 1.0
            mask = np.zeros(1024, np.float32)
            mask[:640] = 1.0
            bf = lambda v: torch.from_numpy(np.ascontiguousarray(v)).bfloat16().view(torch.int16).numpy().tobytes()
            for d in geo.device_ids:
                for hub in self.pr.hubs:
                    for off, data in ((osh.HUB["ONES_OFF"], bf(ones)), (osh.HUB["MASK_OFF"], mask.tobytes())):
                        for k in range(0, len(data), 4096):
                            ttnn.cluster.write_to_core(d, *geo.noc[hub], one.hub + off + k, data[k : k + 4096])
            if self.pr.fab is not None:  # the fabric core's counts, done word and descriptors from zero, once: they cross a launch
                rf = rop.fabric_words()
                for d in geo.device_ids:
                    ttnn.cluster.write_to_core(d, *geo.noc[self.pr.fab], one.hub + rf["RF_BASE"], bytes(rf["RF_SLOTS"] - rf["RF_BASE"]))
        self.payload = int(ttnn.get_tt_fabric_max_payload_size_bytes()) // 64 * 64

    # ---- tensors
    def sharded(self, host: torch.Tensor, dtype, mc):
        """Per chip ``host[c]`` (a list of four same-shaped tensors) as one mesh tensor, each chip its own."""

        return ttnn.from_torch(torch.cat(list(host), dim=-1), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=mc,
                               mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=(None, 3)))

    def replicated(self, host: torch.Tensor, dtype, mc=ttnn.DRAM_MEMORY_CONFIG):
        return ttnn.from_torch(host, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=mc,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))

    def gdn_tensors(self, inp: Inputs):
        """The layer's GDN weights on the mesh, as the served model lays them out (ttnn/gdn.py)."""

        bf, f32 = ttnn.bfloat16, ttnn.float32
        self.taps = [self.sharded([inp.taps[c][k].view(1, 1, 1, QKV) for c in range(4)], bf, ttnn.DRAM_MEMORY_CONFIG) for k in range(4)]
        dt = self.sharded([inp.dt_bias[c].view(1, 1, 1, -1) for c in range(4)], f32, ttnn.DRAM_MEMORY_CONFIG)
        na = self.sharded([inp.neg_exp_a[c].view(1, 1, 1, -1) for c in range(4)], f32, ttnn.DRAM_MEMORY_CONFIG)
        self.constants = gs.constant_tiles(self.mesh, dt, na)
        self.norm = self.replicated(inp.norm.view(1, 1, 1, -1), bf)
        self.zero_slots = [self.sharded([torch.zeros(1, 1, 1, QKV)] * 4, bf, ttnn.DRAM_MEMORY_CONFIG) for _ in range(3)]

    def state(self, n: int = 1):
        return self.replicated(torch.zeros(n, gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM), ttnn.float32)

    def route_inputs(self, inp: Inputs, row: int):
        """Row ``row``'s route inputs: the injection and the residual before the attention write (captured), and zero outputs
        (the residual out, the tail's block)."""

        tok = inp.toks[row]
        return (osh.upload_replicated(self.mesh, torch.from_numpy(inp.caps["attn_injection"][tok].copy()).reshape(1, 1, 1, 4)),
                osh.upload_sharded(self.mesh, torch.from_numpy(inp.caps["attn_residual"][tok].copy()).reshape(1, 4, 1, 2560)),
                osh.upload_sharded(self.mesh, torch.zeros((1, 4, 1, 2560))), osh.upload_sharded(self.mesh, torch.zeros((1, 1, 1, 2560))))

    # ---- the two builds
    def parts(self, g, attn, routes, attn_in_l1: bool):
        one, out = self.one, []
        for inj, rin, rout, block in routes:
            one.block = block  # the tail's output: each row its own
            out.append(one.pieces(self.layer, attn, inj, rin, rout, force_ring=True, input_sem=self.i.handoff, input_count=len(g.cores),
                                  attn_in_l1=attn_in_l1, uniform="all"))
        return out

    def one_row(self, projected, older, newest, recurrent, out, route, report=None, rect: bool = False):
        """The one-row launch's program and tensors: the served GdnHead on the one-row placement, CTRL's hub.  ``rect``: the hub
        multicasts to one rectangle (``OneShot.one_rect`` for this launch's parts alone)."""

        p = self.p1
        g = gdn_route.gdn_pieces(projected, older, newest, self.taps, self.constants, self.norm, recurrent, out, p.heads, self.i,
                                 groups=p.groups, noc=self.geo.noc, **SERVED_HEAD)
        self.one.one_rect = rect
        try:
            parts = self.parts(g, out, [route], attn_in_l1=True)
        finally:
            self.one.one_rect = False
        prog = rop.program(g, parts, geo=self.geo, hubs=p.hubs, i=self.i, payload=self.payload, report=report)
        return prog, g.tensors + list(route), g

    def placement(self, form: Form):
        """The rows placement of ``form`` (its head cores); every form's hubs and fabric core are the command line's form's, so
        one hub region and one set of hub constants serve them all."""

        key = form[:2]
        if key not in self.placements:
            p = rop.placement(self.geo, self.rows, self.avoid, split=form.split if form.head == "rows" else None)
            if (p.hubs, p.fab) != (self.pr.hubs, self.pr.fab):
                raise RuntimeError(f"{form.label()}: hubs {p.hubs} and fabric core {p.fab}, not the probe's {self.pr.hubs}, {self.pr.fab}")
            self.placements[key] = p
        return self.placements[key]

    def rows_launch(self, projected, history, recurrent, prefix, out, routes, report=None, form=None, tile8=None, reduce=None, opts=None):
        """The R-row launch's program and tensors: GdnRowsHead (or with --head rows GdnHeadRows) on the rows placement, a hub a
        row, the fabric core.  ``form``, ``tile8``, ``reduce``, ``opts``: another head form (a Form), route switches and
        rows-program options than the command line's (--alternate's builds).  A ring-history form reads the ring's three older
        slots (``older``) instead of ``history``."""

        form = form or self.form
        tile8 = self.tile8 if tile8 is None else tile8
        reduce = self.reduce if reduce is None else reduce
        opts = self.opts if opts is None else opts
        p = self.placement(form)
        if form.head == "rows":
            stamps = self.stamps if form == self.form else None  # the stamps tensor has a page a core of the command line's form
            if form.ring and self.older is None:
                raise RuntimeError("a ring-history form needs the ring's three older slots (Probe.older)")
            g = head_rows.pieces(projected, self.older if form.ring else history, self.taps, self.constants, self.norm, recurrent, prefix, out, p.heads, self.i,
                                 split=form.split, groups=p.groups, noc=self.geo.noc, stamps=stamps, **form.variant())
        else:
            g = gdn_route.gdn_rows_pieces(projected, history, self.taps, self.constants, self.norm, recurrent, prefix, out, p.heads,
                                          self.i, split=rop.ROWS_SPLIT, groups=p.groups, noc=self.geo.noc)
        parts = self.parts(g, out, routes, attn_in_l1=False)
        if opts.vhub and self.hub_check is None:
            raise RuntimeError("V in the hub range needs the hub range over every core (Probe(all_hub=True))")
        prog = rop.program(g, parts, geo=self.geo, hubs=p.hubs, fab=p.fab, i=self.i, payload=self.payload, tile8=tile8, reduce=reduce,
                           union_ids=opts.ids, links=rop.SPLIT_LINKS if opts.links else (rop.LINK, rop.LINK),
                           v_hub=(self.one.hub_t, rop.V_HUB_OFFSET) if opts.vhub else None, rebase=opts.rebase, fine=opts.fine,
                           one_rect=opts.rect, report=report)
        return prog, g.tensors + [x for rt in routes for x in rt], g

    def head_stamps(self) -> np.ndarray:
        """After an R-row launch of the stamps build: [chips, head cores, 5, 64] wall-clock words (int64)."""

        return np.stack([np.asarray(x, dtype=np.int64).reshape(-1, head_rows.STAMP_RISCS, head_rows.STAMP_WORDS) & 0xFFFFFFFF
                         for x in per_chip(self.stamps)])

    def hub_starts(self) -> list[int]:
        """Hub 0's raw start word (stamp word 31) a chip."""

        return [int(self.one.peek(d, osh.HUB["STAMP_OFF"], 4 * fl.STAMP_WORDS, np.uint32)[31]) for d in self.geo.device_ids]

    def launch(self, prog, tensors, timeout: float, what: str):
        print(f"{TAG} launch: {what}", flush=True)  # before the enqueue: a launch tt-metal refuses is named
        t = self.one.t[self.layer]
        base = [t["f"], t["gamma"], t["w"], self.one.hub_t, self.one.act_t, self.one.proj]
        osh.guarded(self.mesh, lambda: ttnn.generic_op(base + list(tensors), prog), timeout, what)


def per_chip(t) -> list[torch.Tensor]:
    return [ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)]


def variant_label(a) -> str:
    on = [n for n, v in (("fused carry", a.fused_carry), ("reader writes", a.reader_writes), ("lean gates", a.lean_gates),
                         ("sender gates", a.sender_gates), ("ring history", a.ring_history), ("stamps", a.stamps)) if v]
    return "".join(f", {n}" for n in on) + (f", prefix depth {a.outs_depth}" if a.outs_depth != 2 else "")


def report_stamps(raw: np.ndarray, hub_starts: np.ndarray, waits: np.ndarray, rows: int, mhz: float, recs: dict, out: str):
    """The stamps build's report: every launch's head cores' stamps ([launches, chips, cores, 5, 64]) as µs from each core's
    reader start; medians over launches, chips and cores, and the slowest core's (a launch and chip's latest) median; the pack
    thread's phases; the head cores' start and end on hub 0's clock (one wall clock a chip); the slowest launch against the
    median."""

    warnings.simplefilter("ignore", RuntimeWarning)  # a word no launch stamped (the other write path's) is an all-NaN median
    n_l, n_c, n_h = raw.shape[:3]
    names = list(head_rows.stamp_names(rows).values())
    at = np.full((n_l, n_c, n_h, len(names)), np.nan)
    phase_names, phases = None, []
    for li in range(n_l):
        per_c = []
        for ci in range(n_c):
            per_h = []
            for hi in range(n_h):
                st = head_rows.stamp_phases(raw[li, ci, hi], rows, mhz)
                for k, nm in enumerate(names):
                    at[li, ci, hi, k] = st["at"].get(nm, np.nan)
                phase_names = phase_names or list(st["phases"])
                per_h.append([st["phases"].get(nm, np.nan) for nm in phase_names])
            per_c.append(per_h)
        phases.append(per_c)
    phases = np.asarray(phases)  # [launches, chips, cores, phases]
    med = np.nanmedian(at.reshape(-1, len(names)), axis=0)
    slow = np.nanmedian(np.nanmax(at, axis=2).reshape(-1, len(names)), axis=0)
    order = np.argsort(np.where(np.isnan(med), np.inf, med), kind="stable")
    print(f"{TAG} stamps, {n_l} launches x {n_c} chips x {n_h} head cores: us from the core's reader start, median (the slowest "
          "core's median): " + ", ".join(f"{names[k]} {med[k]:.2f} ({slow[k]:.2f})" for k in order if not np.isnan(med[k])), flush=True)
    pm = np.nanmedian(phases.reshape(-1, len(phase_names)), axis=0)
    ps = np.nanmedian(np.nanmax(phases, axis=2).reshape(-1, len(phase_names)), axis=0)
    print(f"{TAG} stamps: the pack thread's phases, us, median (the slowest core's median): "
          + ", ".join(f"{n} {m:.2f} ({x:.2f})" for n, m, x in zip(phase_names, pm, ps)), flush=True)
    # on hub 0's clock: each core's reader start and its hubs' signal after the hub's start
    def on_hub(word_slot, word):
        v = raw[..., word_slot, word]  # [launches, chips, cores]
        d = ((v - hub_starts[:, :, None] + (1 << 31)) % (1 << 32)) - (1 << 31)
        return np.where(v != 0, d / mhz, np.nan)
    start, end = on_hub(0, 0), on_hub(1, head_rows.STAMP_END)
    print(f"{TAG} stamps on hub 0's clock (one wall clock a chip), us after the hub's start: the head cores' reader start median "
          f"{np.nanmedian(start):.2f}, latest {np.nanmedian(np.nanmax(start, axis=2)):.2f}; their hubs' signals median "
          f"{np.nanmedian(end):.2f}, latest {np.nanmedian(np.nanmax(end, axis=2)):.2f} (hub 0's wait, the slowest chip's median "
          f"{np.median(waits.max(axis=1)):.2f})", flush=True)
    worst = int(np.argmax(waits.max(axis=1)))
    wc = int(np.argmax(waits[worst]))
    wh = int(np.nanargmax(end[worst, wc])) if not np.all(np.isnan(end[worst, wc])) else 0
    print(f"{TAG} stamps: the slowest launch ({worst}, chip {wc}, hub 0's wait {waits[worst, wc]:.2f} us), its latest core ({wh}) on "
          f"hub 0's clock: reader start {start[worst, wc, wh]:.2f}, signals {end[worst, wc, wh]:.2f}; its phases against the median: "
          + ", ".join(f"{n} {v:.2f} ({m:.2f})" for n, v, m in zip(phase_names, phases[worst, wc, wh], pm)), flush=True)
    recs["stamps"] = {"names": names, "median_us": med.tolist(), "slowest_core_median_us": slow.tolist(), "phase_names": phase_names,
                      "phases_median_us": pm.tolist(), "phases_slowest_core_us": ps.tolist(), "mhz": mhz,
                      "worst": {"launch": worst, "chip": wc, "core": wh}}
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        np.save(Path(out) / "stamps.npy", raw)
        np.save(Path(out) / "stamps_hub_starts.npy", hub_starts)


# ---- --alternate: head forms and route switches in one process, every launch checked bit for bit and timed on every chip ----

SLOW_US = 18.0  # a launch whose slowest chip's step is this much over chip 0's
STEP_WORDS = 28  # hub stamp words 0..27 are a step's own (28 to 31: the projection's, the heads' reads', their handoffs', the start)
HEAD_TOKENS = {"scan": ("scan", rop.ROWS_SPLIT), "s2": ("rows", 2), "split2": ("rows", 2), "s4": ("rows", 4), "split4": ("rows", 4)}
VARIANT_TOKENS = {"fused": "fused", "lean": "lean_gates", "sender": "sender_gates", "reader": "reader", "ring": "ring"}
OPT_TOKENS = {"ids": "ids", "links": "links", "vhub": "vhub", "rebase": "rebase", "fine": "fine", "rect": "rect"}


def parse_builds(text: str, form: Form, rows: int) -> list:
    """--builds: [(name, head form, rows in one tile, ROUTE_REDUCE mask, Opts)] in the order given (the module's doc, step 6).
    A build that names no head form has ``form`` (the command line's); its route switches and options are the ones it names."""

    out = []
    for name in (b.strip() for b in text.split(",") if b.strip()):
        head, variant, tile8, mask, opts = None, {}, False, 0, {}
        for tok in (t.strip().lower() for t in name.split("+")):
            if tok == "off":
                continue
            if tok in ("tile", "row-tile"):
                tile8 = True
            elif tok in HEAD_TOKENS:
                if head is not None:
                    raise ValueError(f"--builds: {name} names two head forms")
                head = HEAD_TOKENS[tok]
            elif tok in VARIANT_TOKENS:
                variant[VARIANT_TOKENS[tok]] = True
            elif tok in OPT_TOKENS:
                opts[OPT_TOKENS[tok]] = True
            elif re.fullmatch(r"d\d+", tok):
                variant["depth"] = int(tok[1:])
            else:
                try:  # a name alone (group needs one, so the build's whole mask is checked below), or a mask
                    mask |= route_reduce.NAMES[tok] if tok in route_reduce.NAMES else route_reduce.parse(tok)
                except ValueError:
                    raise ValueError(f"--builds: {tok!r} in {name} is none of off, tile, {', '.join(HEAD_TOKENS)}, {', '.join(VARIANT_TOKENS)}, "
                                     f"dD, {', '.join(OPT_TOKENS)}, {', '.join(route_reduce.NAMES)} or a mask") from None
        try:
            route_reduce.parse(str(mask))
        except ValueError as e:
            raise ValueError(f"--builds: {name}: {e}") from None
        if variant and (head is None or head[0] != "rows"):
            raise ValueError(f"--builds: {name}: fused, lean, sender, reader, ring and dD are GdnHeadRows' (with s2 or s4)")
        if opts.get("fine") and rop.fine_refused(mask):
            raise ValueError(f"--builds: {name}: {rop.fine_refused(mask)}")
        f = form if head is None else Form(head[0], head[1], **variant)
        if not 2 <= f.depth <= rows:
            raise ValueError(f"--builds: {name}: the prefix depth is 2 to {rows} (the rows)")
        if name in [b[0] for b in out]:
            raise ValueError(f"--builds: {name} twice")
        out.append((name, f, tile8, mask, Opts(**opts)))
    if len(out) < 2:
        raise ValueError("--builds: two builds or more")
    return out


def signed(v) -> int:
    return ((int(v) + (1 << 31)) % (1 << 32)) - (1 << 31)


def words_at(dev: int, noc, addr: int, n: int) -> np.ndarray:
    return np.frombuffer(bytes(ttnn.cluster.read_from_core(dev, *noc, addr, 4 * n)), np.uint32).astype(np.int64)


def step_names(n: int) -> list:
    """The names of a GDN launch's n step stamps (fl_hub_dm.cpp): layer.stamp_names(1)'s, then the tail's."""

    names = fl.stamp_names(1)
    tail = ["tail X12", "tail block_in out"] if n <= len(names) + 2 else ["tail X12", "projection written", "tail block_in out"]
    out = (names + tail)[:n]
    return out + [f"word {k}" for k in range(len(out), n)]


def timed_launch(pr: Probe, prog, tensors, hubs, timeout: float, what: str) -> dict:
    """pr.launch, with the hubs' stamp words cleared first (a launch's last step stamp is then its last word written), each
    chip's clock pair (the host's ns at the read's midpoint, CTRL's wall clock word) taken just before, and the host's clock
    around the enqueue."""

    print(f"{TAG} launch: {what}", flush=True)  # before the enqueue: a launch tt-metal refuses is named
    geo = pr.geo
    zero = bytes(4 * fl.STAMP_WORDS)
    for d in geo.device_ids:
        for h in hubs:
            ttnn.cluster.write_to_core(d, *geo.noc[h], pr.one.hub + osh.HUB["STAMP_OFF"], zero)
    t = pr.one.t[pr.layer]
    base = [t["f"], t["gamma"], t["w"], pr.one.hub_t, pr.one.act_t, pr.one.proj]
    pairs, marks = [], []
    for d in geo.device_ids:
        h0 = time.perf_counter_ns()
        c = int(ttnn.cluster.read_reg(d, *geo.ctrl_noc, bench.WALL_CLOCK_L))
        pairs.append(((h0 + time.perf_counter_ns()) // 2, c))

    def run():
        marks.append(time.perf_counter_ns())
        ttnn.generic_op(base + list(tensors), prog)
        marks.append(time.perf_counter_ns())

    osh.guarded(pr.mesh, run, timeout, what)
    return {"pairs": pairs, "call": marks[0], "enqueue_us": (marks[1] - marks[0]) / 1e3}


def launch_view(pr: Probe, hubs: list, mhz: list, tl: dict) -> dict:
    """After a timed launch, on every chip by its own clock, in µs: hub 0's wait for the heads (its start, stamp word 31, to their
    handoffs, word 30) and for their reads (word 29); its step (word 0, after the handoffs, to its last step stamp) and the step's
    segments; the launch from hub 0's start to the last hub's last stamp; hub 0's start and that end on the host's clock, after
    the enqueue call; every hub's start, handoffs, step start and end from hub 0's start (one wall clock a chip), and every hub's
    step stamps (words 0 to STEP_WORDS - 1) from hub 0's start (NaN: a word the hub did not stamp)."""

    out = {k: [] for k in ("wait", "reads", "step", "launch", "start", "end", "segments", "hubs", "stamps")}

    def last(w) -> int:
        return int(np.nonzero(w[:STEP_WORDS])[0].max(initial=0))

    for c, d in enumerate(pr.geo.device_ids):
        f = mhz[c]
        ws = [words_at(d, pr.geo.noc[h], pr.one.hub + osh.HUB["STAMP_OFF"], fl.STAMP_WORDS) for h in hubs]
        w = ws[0]

        def rel(v, t0=w[31], f=f):
            return signed(v - t0) / f

        n = last(w)
        ends = [rel(x[last(x)]) for x in ws]
        host, word = tl["pairs"][c]
        start = (host + signed(w[31] - word) / f * 1e3 - tl["call"]) / 1e3
        out["wait"].append(rel(w[30]))
        out["reads"].append(rel(w[29]) if w[29] else float("nan"))
        out["step"].append(signed(w[n] - w[0]) / f)
        out["launch"].append(max(ends))
        out["start"].append(start)
        out["end"].append(start + max(ends))
        out["segments"].append([signed(w[k + 1] - w[k]) / f for k in range(n)])
        out["hubs"].append([[rel(x[31]), rel(x[30]), rel(x[0]), rel(x[last(x)])] for x in ws])
        out["stamps"].append([[rel(x[k]) if x[k] else float("nan") for k in range(STEP_WORDS)] for x in ws])
    return out


FINE_MARKS = ["gated values exchanged", "PRE's GO", "partial rows in", "u ready", "tail u ready", "tail u's GO", "GR gathered"]
FINE_EVENTS, FINE_WORDS = 12, 8 + 5 * 12  # route_hub.hpp's ROUTE_HUB_FINE words: 8 for the marks, then 5 an event


def fine_view(pr: Probe, hubs: list, mhz: float) -> dict:
    """ROUTE_HUB_FINE's words on chip 0 after a one-step launch (route_hub.hpp's fine_start: the 32 words after the step's stamp
    words): every hub's marks in us from hub 0's start (NaN: not stamped), and its events' issue parts in us ([hub][event][part]:
    the event's own multicasts, its own GO; on hub 0 the waits for the other rows' counts, their multicasts, their GOs)."""

    d, at = pr.geo.device_ids[0], pr.one.hub + osh.HUB["STAMP_OFF"]
    t0 = words_at(d, pr.geo.noc[hubs[0]], at, fl.STAMP_WORDS)[31]
    marks, issue = [], []
    for h in hubs:
        w = words_at(d, pr.geo.noc[h], at + 4 * fl.STAMP_WORDS, FINE_WORDS)
        marks.append([signed(x - t0) / mhz if x else float("nan") for x in w[: len(FINE_MARKS)]])
        issue.append((w[8:].reshape(FINE_EVENTS, 5) / mhz).tolist())
    return {"marks": marks, "issue": issue}


def event_parts(mask: int, ring: int) -> list:
    """RouteHub's events in order (b1/REDUCE.md 15), each its name and its parts' bytes (a part is one multicast a rectangle)."""

    h = [ring * 1280] if mask & route_reduce.H1 else [1280] * ring
    return ([("PRE", [3072] * ring), ("u", [8192]), ("low rank", [640]), ("block", [1280]), ("h", h)]
            + ([("ids", [64])] if mask & route_reduce.UNION else [])
            + [("h' 1", [2048]), ("h' 2", [2048]), ("tail u", [8192]), ("tail low rank", [640]), ("tail h", h)])


def fine_lines(head: str, fines: list, mask: int, ring: int, rects) -> list:
    """--alternate's lines for a build with the finer stamps: fine_view's medians over the build's launches."""

    def f2(xs):
        return " ".join(f"{x:.1f}" for x in xs)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a mark one hub did not stamp
        M = np.nanmedian([f["marks"] for f in fines], axis=0)  # [hub][mark]
    out = [f"{head} fine stamps (chip 0, us from hub 0's start, median; rows 0..{len(M) - 1}): "
           + "; ".join(f"{nm} {f2(M[:, k])}" for k, nm in enumerate(FINE_MARKS))]
    if not mask & route_reduce.ONE:
        return out
    I = np.median([f["issue"] for f in fines], axis=0)  # [hub][event][part]
    rows = len(I)
    out.append(f"{head} hub multicasts: {len(rects)} rectangles of " + ", ".join(str(r[4]) for r in rects)
               + " cores; a part is one packet a rectangle (a NoC burst holds 16384 bytes)")
    ev, hand = [], []
    for e, (nm, parts) in enumerate(event_parts(mask, ring)):
        own, go, wait, rmc, rgo = I[0][e]
        n = max(rows - 1, 1)
        ev.append(f"{nm} [{len(parts)} x {parts[0]} B] own {own:.2f} + {go:.2f}, waits {wait:.2f}, rows {rmc:.2f} + {rgo:.2f} "
                  f"(a row {rmc / n:.2f} + {rgo / n:.2f})")
        if rows > 1:
            hand.append(f"{nm} {float(np.mean(I[1:, e, 0])):.2f} + {float(np.mean(I[1:, e, 1])):.2f}")
    out.append(f"{head} hub 0's issue (chip 0, us, median; an event: its own multicasts + its GO, the waits for the other rows' "
               "counts, their multicasts + their GOs and free counts, and a row's): " + "; ".join(ev))
    if hand:
        out.append(f"{head} rows' hand-over (chip 0, us, median, the mean of rows 1..{rows - 1}; an event: the unicasts to hub 0 + "
                   "the count): " + "; ".join(hand))
    return out


def hub_segments(stamps, n: int) -> np.ndarray:
    """Every hub's step segments ([hub][segment k: stamp k + 1 less stamp k], k < n) from launch_view's stamps of one chip."""

    s = np.asarray(stamps, dtype=float)[:, : n + 1]
    return s[:, 1:] - s[:, :-1]


def differing(got, want) -> int:
    return int(np.count_nonzero(bits(got) != bits(want)))


def check_one(route, out1, state, ref: dict) -> dict:
    """A one-row launch of token 0 against reference launch 0: {output: its bits that differ}."""

    return {"rout": differing(osh.download_sharded(route[2]), ref["rout"]), "block": differing(osh.download_sharded(route[3]), ref["block"]),
            "gated": differing(np.concatenate([x[0, 0, 0].float().numpy() for x in per_chip(out1)]), np.concatenate([x.numpy() for x in ref["gated"]])),
            "state": differing(np.concatenate([x[0].float().numpy().reshape(-1) for x in per_chip(state)]),
                               np.concatenate([x.numpy().reshape(-1) for x in ref["state"]]))}


def check_rows(routes, prefix, out_rows, zero_state, refs: list) -> dict:
    """An R-row launch against the references, as step 2 checks it: {"row r output": its bits that differ, "pad rows": nonzero
    bits in rows R..31 of the gated tile, "state read": bits the launch changed in the state it read}."""

    gated, states, out = per_chip(out_rows), per_chip(prefix), {}
    R = len(routes)
    for r in range(R):
        for name, got, want in (("rout", osh.download_sharded(routes[r][2]), refs[r]["rout"]),
                                ("block", osh.download_sharded(routes[r][3]), refs[r]["block"]),
                                ("gated", np.concatenate([x[0, 0, r].float().numpy() for x in gated]), np.concatenate([x.numpy() for x in refs[r]["gated"]])),
                                ("state", np.concatenate([x[r].float().numpy().reshape(-1) for x in states]),
                                 np.concatenate([x.numpy().reshape(-1) for x in refs[r]["state"]]))):
            out[f"row {r} {name}"] = differing(got, want)
    out["pad rows"] = int(sum(np.count_nonzero(bits(x[0, 0, R:].float())) for x in gated))
    out["state read"] = int(sum(np.count_nonzero(bits(x.float())) for x in per_chip(zero_state)))
    return out


def alternate(pr: Probe, a, ctx, refs: list, recs: dict, builds: list) -> bool:
    """--alternate (the module's doc, step 6): rounds of row 0 alone (then again after 0.2 s idle; with --one-row-rect also with
    the hub's one rectangle) and each R-row build of ``builds`` (parse_builds) in this process, every launch checked bit for bit
    against the references and timed on every chip.  Prints each build's medians and each build's paired difference from the
    first (and "1 row rect" against "1 row").  ``ctx``: main's inputs and fresh outputs."""

    R, devs = pr.rows, pr.geo.device_ids
    mhz = [bench.wall_clock_mhz(d, *pr.geo.ctrl_noc) for d in devs]
    ok, launches = True, []

    def one(build: str, k: int, spec, rect: bool = False) -> bool:
        if spec is None:  # row 0 alone: the served GdnHead and CTRL's hub (rect: the hub's one multicast rectangle)
            route, out1, state = pr.route_inputs(ctx.inp, 0), ctx.fresh_one(), pr.state()
            prog, ts, _ = pr.one_row(ctx.proj1[0], ctx.ring[0:3], ctx.newest[0], state, out1, route, rect=rect)
            hubs = pr.p1.hubs
        else:
            _, form, tile8, mask, opts = spec
            routes = [pr.route_inputs(ctx.inp, r) for r in range(R)]  # fresh zero outputs, so a row the launch did not write cannot pass
            prefix, out_rows = ctx.fresh_rows()
            prog, ts, _ = pr.rows_launch(ctx.proj_rows, ctx.history, ctx.zero_state, prefix, out_rows, routes, form=form, tile8=tile8,
                                         reduce=mask, opts=opts)
            hubs = pr.placement(form).hubs
        tl = timed_launch(pr, prog, ts, hubs, a.timeout, f"{build}, round {k}")
        v = launch_view(pr, hubs, mhz, tl)
        v["fine"] = fine_view(pr, hubs, mhz[0]) if spec is not None and spec[4].fine else None
        if spec is None:
            diff = check_one(route, out1, state, refs[0])
            made = [*route, out1, state]
        else:
            diff = check_rows(routes, prefix, out_rows, ctx.zero_state, refs)
            made = [x for rt in routes for x in rt] + [prefix, out_rows]
        for x in made:
            ttnn.deallocate(x)
        good = not any(diff.values())
        v.update(build=build, round=k, equal=good, differing={n: x for n, x in diff.items() if x}, enqueue_us=tl["enqueue_us"])
        launches.append(v)
        if not good:
            print(f"{TAG} alt {build}, round {k}: DIFFERS in " + ", ".join(f"{n} ({x} bits)" for n, x in diff.items() if x), flush=True)
        return good

    n = len(builds)
    ones = ["1 row"] + (["1 row rect"] if a.one_row_rect else [])
    for k in range(a.alternate):
        for name in ones if k % 2 == 0 else ones[::-1]:  # with --one-row-rect the two one-row launches in turns first
            ok &= one(name, k, None, rect=name == "1 row rect")
        time.sleep(0.2)
        ok &= one("1 row after idle", k, None)
        for spec in (builds[k % n :] + builds[: k % n]) if n else []:  # each build in a different place each round
            ok &= one(spec[0], k, spec)
    mhz_end = [bench.wall_clock_mhz(d, *pr.geo.ctrl_noc) for d in devs]
    print(f"{TAG} alt: {a.alternate} rounds, every launch's outputs {'equal to' if ok else 'NOT all equal to'} their references (the "
          "residual out, the block, the gated rows and the prefix states; the pad rows zero and the state read untouched); each chip's clock "
          + ", ".join(f"chip {c} {x:.1f} / {y:.1f}" for c, (x, y) in enumerate(zip(mhz, mhz_end))) + " MHz (before / after); builds "
          + "; ".join(f"{name} ({form.label()}, rows in one tile {'on' if t else 'off'}, ROUTE_REDUCE {m} {route_reduce.describe(m)}, "
                      f"{o.label()})" for name, form, t, m, o in builds), flush=True)

    def med(xs):
        return float(np.median(xs)) if len(xs) else float("nan")

    def f1(xs):
        return " ".join(f"{x:.1f}" for x in xs)

    def sync(v):  # the last chip's start to the last end, on the host's clock
        return max(v["end"]) - max(v["start"])

    def latest(xs):  # the slowest chip's, of the chips that stamped it
        return max((x for x in xs if x == x), default=float("nan"))
    by = {b: [v for v in launches if v["build"] == b] for b in [*ones, "1 row after idle"] + [b[0] for b in builds]}
    for b, L in by.items():
        c0 = [v["step"][0] for v in L]
        over = [max(v["step"]) - v["step"][0] for v in L]
        s = [sync(v) for v in L]
        print(f"{TAG} alt {b}: chip 0's step median {med(c0):.1f} us (min {min(c0):.1f}, max {max(c0):.1f}); the last chip's start to the "
              f"last end {med(s):.1f} (min {min(s):.1f}, max {max(s):.1f}); hub 0's wait for the heads, chip 0 {med([v['wait'][0] for v in L]):.1f}, "
              f"the slowest chip's {med([max(v['wait']) for v in L]):.1f}; to their reads {med([latest(v['reads']) for v in L]):.1f}; hub 0's "
              f"start to the last hub's end, chip 0 {med([v['launch'][0] for v in L]):.1f}; the slowest chip's step {med([max(v['step']) for v in L]):.1f}; "
              f"each chip's step {f1(np.median([v['step'] for v in L], axis=0))}; enqueue {med([v['enqueue_us'] for v in L]):.1f} us; slowest "
              f"chip over chip 0, launch by launch: {f1(over)} ({sum(x > SLOW_US for x in over)} over {SLOW_US:.0f})", flush=True)
        nseg = min(len(v["segments"][0]) for v in L)
        seg = np.median([v["segments"][0][:nseg] for v in L], axis=0)
        print(f"{TAG} alt {b} segments (chip 0): " + ", ".join(f"{nm} {x:.1f}" for nm, x in zip(step_names(nseg + 1)[1:], seg)), flush=True)
        H = np.median([v["hubs"][0] for v in L], axis=0)  # [hub][start, handoffs, step start, end]
        print(f"{TAG} alt {b} hubs (chip 0, us from hub 0's start; rows 0..{len(H) - 1}): start {f1(H[:, 0])}; heads' handoffs "
              f"{f1(H[:, 1])}; step start {f1(H[:, 2])}; end {f1(H[:, 3])}", flush=True)
        if len(H) > 1:  # every row's hub, stamp by stamp: when each phase ends on each hub, and each hub's segments
            names = step_names(nseg + 1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # a word one hub did not stamp
                S = np.nanmedian([np.asarray(v["stamps"][0], dtype=float)[:, : nseg + 1] for v in L], axis=0)  # [hub][word]
                D = np.nanmedian([hub_segments(v["stamps"][0], nseg) for v in L], axis=0)  # [hub][segment]
            print(f"{TAG} alt {b} hub stamps (chip 0, us from hub 0's start, median; rows 0..{len(H) - 1}): "
                  + "; ".join(f"{nm} {f1(S[:, k])}" for k, nm in enumerate(names) if k), flush=True)
            print(f"{TAG} alt {b} hub segments (chip 0, us, median; rows 0..{len(H) - 1}): "
                  + "; ".join(f"{nm} {f1(D[:, k])}" for k, nm in enumerate(names[1:])), flush=True)
        fines = [v["fine"] for v in L if v.get("fine")]
        if fines:  # a build with the finer stamps (ROUTE_HUB_FINE)
            mask, opts_b = next((x[3], x[4]) for x in builds if x[0] == b)
            for line in fine_lines(f"{TAG} alt {b}", fines, mask, len(devs), rop.hub_rects(pr.geo.rects, opts_b.rect)):
                print(line, flush=True)
    rounds = sorted({v["round"] for v in launches})
    pick = {(v["build"], v["round"]): v for v in launches}
    pairs = [(x[0], builds[0][0]) for x in builds[1:]] + ([("1 row rect", "1 row")] if a.one_row_rect else [])
    for b, first in pairs:  # each build against the first, and row 0 alone with one rectangle against it without: a round's two launches

        def paired(key, b=b, first=first):
            return [key(pick[(b, k)]) - key(pick[(first, k)]) for k in rounds]

        dc0, ds = paired(lambda v: v["step"][0]), paired(sync)
        nseg = min(len(pick[(x, k)]["segments"][0]) for x in (b, first) for k in rounds)
        dseg = np.median([np.array(pick[(b, k)]["segments"][0][:nseg]) - np.array(pick[(first, k)]["segments"][0][:nseg]) for k in rounds],
                         axis=0)
        print(f"{TAG} alt {b} minus {first}, paired by round ({len(rounds)}): chip 0's step {med(dc0):+.1f} us (rounds "
              f"{' '.join(f'{x:+.1f}' for x in dc0)}); last start to last end {med(ds):+.1f} (rounds {' '.join(f'{x:+.1f}' for x in ds)}); "
              f"hub 0's wait for the heads (chip 0) {med(paired(lambda v: v['wait'][0])):+.1f}; hub 0's start to the last hub's end (chip 0) "
              f"{med(paired(lambda v: v['launch'][0])):+.1f}; the slowest chip's step {med(paired(lambda v: max(v['step']))):+.1f}; chip 0's "
              "segments " + ", ".join(f"{nm} {x:+.1f}" for nm, x in zip(step_names(nseg + 1)[1:], dseg)), flush=True)
        n_hubs = len(pick[(b, rounds[0])]["stamps"][0])
        if n_hubs > 1 and n_hubs == len(pick[(first, rounds[0])]["stamps"][0]):  # every row's hub's segments, a round's two launches
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                dh = np.nanmedian([hub_segments(pick[(b, k)]["stamps"][0], nseg) - hub_segments(pick[(first, k)]["stamps"][0], nseg)
                                   for k in rounds], axis=0)  # [hub][segment]
            print(f"{TAG} alt {b} minus {first} hub segments (chip 0, us, paired by round; rows 0..{n_hubs - 1}): "
                  + "; ".join(f"{nm} " + " ".join(f"{x:+.1f}" for x in dh[:, k]) for k, nm in enumerate(step_names(nseg + 1)[1:])),
                  flush=True)
    recs["alternate"] = {"mhz": mhz, "mhz_end": mhz_end, "builds": [(name, form._asdict(), t, m, o._asdict()) for name, form, t, m, o in builds],
                         "launches": launches}
    return ok


# ---- the mock's report: code sizes and L1
def kernel_dirs() -> dict:
    cache = os.environ.get("TT_METAL_CACHE", "")
    return {stem: {d for d in glob.glob(f"{cache}/tt-metal-cache*/kernels/{stem}/*") if os.path.isdir(d)} for stem in STEMS}


def clear_kernels():
    """Remove this probe's kernels from the lane's JIT cache (the mock only), so that the next build's binaries are its own."""

    for dirs in kernel_dirs().values():
        for d in dirs:
            subprocess.run(["rm", "-rf", d], check=True)


def elf_size(path: str) -> int:
    tool = Path(os.environ["TT_METAL_HOME"]) / "runtime" / "sfpi" / "compiler" / "bin" / "riscv-tt-elf-size"
    text, data, *_ = subprocess.run([str(tool), path], check=True, capture_output=True, text=True).stdout.splitlines()[1].split()
    return int(text) + int(data)


def code_sizes() -> dict:
    """{stem: {risc: bytes, "total": bytes a core}} of the kernels in the cache (one build of each since clear_kernels)."""

    out = {}
    for stem, dirs in kernel_dirs().items():
        sizes = {}
        for d in dirs:
            for risc in ELF_RISCS:
                elf = Path(d) / risc / f"{risc}.elf"
                if elf.is_file():
                    if risc in sizes:
                        raise RuntimeError(f"{stem}: more than one {risc} binary since the cache was cleared")
                    sizes[risc] = elf_size(str(elf))
        if sizes:
            out[stem] = {**{r: sizes[r] for r in ELF_RISCS if r in sizes}, "total": sum(sizes.values())}
    return out


def l1_fit(pr, rep: dict, label: str) -> bool:
    """Before a launch (``rep``: its build report): whether each core kind's buffers end below the lowest live L1 tensor, as the
    launch will find L1 (the chips' and the mock's alike: the mock opens with the chips' l1_small_size).  Prints one line."""

    tensors, lowest, base = l1_tensors(pr.mesh)
    if lowest is None or base is None or "cbs" not in rep:
        print(f"{TAG} L1 at the launch, {label}: not known (lowest tensor {lowest}, allocator base {base})", flush=True)
        return True
    p = pr.pr
    kinds = {"streamer": pr.geo.streamers[0], "head": p.heads[0], "hub": p.hubs[-1], **({"fabric": p.fab} if p.fab else {})}
    used = {k: rop.cb_bytes(rep["cbs"], c) for k, c in kinds.items()}
    room = lowest - base
    print(f"{TAG} L1 at the launch, {label}: the lowest L1 tensor at {lowest}, the allocator base {base} ({room} B for buffers); "
          + ", ".join(f"{k} {v} B ({'fits, ' + str(room - v) + ' B left' if v <= room else 'DOES NOT FIT, ' + str(v - room) + ' B over'})"
                      for k, v in used.items()), flush=True)
    return all(v <= room for v in used.values())


def kernel_key(kd) -> tuple:
    """What tt-metal builds a kernel's binary from (its source, configuration, compile-time arguments and defines): two kernel
    descriptors with one key have one binary."""

    c = kd.config
    fields = ("processor", "noc", "noc_mode", "math_fidelity", "fp32_dest_acc_en", "dst_full_sync_en", "math_approx_mode",
              "bfp8_pack_precise", "unpack_to_dest_mode")

    def field(f):
        try:
            v = getattr(c, f)
            return str(list(v)) if f == "unpack_to_dest_mode" else str(v)
        except (TypeError, AttributeError):  # a value nanobind cannot convert
            return "?"

    return (str(kd.kernel_source), type(c).__name__, *(field(f) for f in fields if hasattr(c, f)), tuple(int(v) for v in kd.compile_time_args),
            tuple(map(tuple, kd.named_compile_time_args)), tuple(map(tuple, kd.defines)))


def kernel_riscs(kd) -> tuple:
    """The RISCs a kernel descriptor's binaries are for (a JIT cache directory's subdirectories)."""

    name = type(kd.config).__name__
    if "Compute" in name:
        return ("trisc0", "trisc1", "trisc2")
    if "Reader" in name:
        return ("ncrisc",)
    if "Writer" in name:
        return ("brisc",)
    return ("brisc",) if str(kd.config.processor).endswith("RISCV_0") else ("ncrisc",)


class Binaries:
    """The mock's binaries of every kernel descriptor launched in this process, for the kernel-config check (b1/config_ring.py).
    tt-metal builds a binary once a process, into a directory of its own in the JIT cache (kernels/STEM/HASH/RISC/), so a kernel
    whose key (``kernel_key``) was launched before has the binaries it had then, and a new one has the directory of its stem and
    RISCs that appeared with its launch.  Where that is not one directory for one new key, every such key gets the largest
    candidate's sizes (an upper bound; ``bounded`` names them)."""

    def __init__(self):
        self.known, self.bounded, self.dirs = {}, set(), self.scan()

    @staticmethod
    def scan() -> dict:
        cache = os.environ.get("TT_METAL_CACHE", "")
        out = {}
        for d in glob.glob(f"{cache}/tt-metal-cache*/kernels/*/*"):
            riscs = tuple(r for r in ELF_RISCS if os.path.isfile(f"{d}/{r}/{r}.elf"))
            if riscs:
                out[d] = (Path(d).parent.name, riscs, tuple(config_ring.packed_bytes(f"{d}/{r}/{r}.elf") for r in riscs))
        return out

    def update(self, programs: list):
        """After a launch of ``programs`` (each chip's ProgramDescriptor): the binaries of its new kernels."""

        now = self.scan()
        new = [v for d, v in now.items() if d not in self.dirs]
        self.dirs = now
        pending = {}
        for pd in programs:
            for kd in pd.kernels:
                key = kernel_key(kd)
                if key not in self.known:
                    pending.setdefault((Path(str(kd.kernel_source)).stem, kernel_riscs(kd)), set()).add(key)
        for (stem, riscs), keys in pending.items():
            fresh = [v[2] for v in new if v[:2] == (stem, riscs)]
            if len(fresh) == 1 and len(keys) == 1:
                self.known[next(iter(keys))] = fresh[0]
                continue
            pool = fresh or [v[2] for v in now.values() if v[:2] == (stem, riscs)]
            if not pool:
                raise RuntimeError(f"no binary of {stem} for {'/'.join(riscs)} in the JIT cache")
            top = max(pool, key=sum)
            for key in keys:
                self.known[key] = top
                self.bounded.add(key)

    def ring(self, pd) -> dict:
        """config_ring.ring of one chip's program, with "bounded": whether a binary in it is an upper bound."""

        kernels, bounded = [], False
        for kd in pd.kernels:
            cores, rta = set(), {}
            for r in kd.core_ranges.ranges():
                for x in range(r.start.x, r.end.x + 1):
                    for y in range(r.start.y, r.end.y + 1):
                        cores.add((x, y))
                        rta[(x, y)] = len(kd.runtime_args[x][y])
            key = kernel_key(kd)
            bounded |= key in self.bounded
            kernels.append(config_ring.Kernel(f"{Path(str(kd.kernel_source)).stem}.{'/'.join(kernel_riscs(kd))}", frozenset(cores), rta,
                                              len(kd.common_runtime_args), self.known[key]))
        sems = [int(sm.id) for sm in pd.semaphores if "WORKER" in str(sm.core_type).upper()]
        if any(len(c.remote_format_descriptors) for c in pd.cbs):
            raise RuntimeError("a remote buffer: config_ring counts local buffers only")
        cbs = [int(f.buffer_index) for c in pd.cbs for f in c.format_descriptors]
        return {**config_ring.ring(kernels, sems, cbs), "bounded": bounded}


def ring_report(binaries: Binaries, label: str, programs: list, store: dict) -> bool:
    """After a mock launch: its kernel-config ring a chip (the largest chip's line); False if a chip's is over the buffer.
    ``store`` gets {label: the largest chip's ring, with "chips": every chip's total} (--ring-out)."""

    binaries.update(programs)
    rings = [binaries.ring(pd) for pd in programs]
    c = max(range(len(rings)), key=lambda k: rings[k]["total"])
    over = [k for k, r in enumerate(rings) if r["total"] > config_ring.RING_BYTES]
    print(f"{TAG} ring, {label}: chip {c} of {len(rings)}, the largest: {config_ring.line(rings[c])}"
          + (" (a binary's size an upper bound)" if rings[c]["bounded"] else "") + "; chips " + ", ".join(str(r["total"]) for r in rings) + " B"
          + (f"; chips {over} DO NOT FIT" if over else ""), flush=True)
    store[label] = {**{k: list(v) if isinstance(v, tuple) else v for k, v in rings[c].items()}, "chips": [r["total"] for r in rings]}
    return not over


def l1_tensors(mesh) -> tuple:
    """The live L1 tensors' bytes a core, the lowest one's address and the allocator's base (the room for buffers lies between)."""

    from models.demos.blackhole.qwen38_flash_next.persistent.serving import prefill

    rows = [(a, n) for a, n in prefill.l1_map(mesh) if isinstance(a, int)]
    try:
        base = int(ttnn._ttnn.device.GetAllocatorBaseAddress(mesh, ttnn.BufferType.L1))
    except Exception:  # noqa: BLE001 - a report only
        base = None
    return sum(n for _, n in rows), (rows[0][0] if rows else None), base


def core_map(geo, p, avoid) -> list[str]:
    """The grid at the rows placement, a line a row of cores: S streamer, H head, 0-4 hub r, F fabric core, Q the QSA hub's core
    (kept free), . idle."""

    mark = {tuple(c): "S" for c in geo.streamers}
    mark.update({tuple(c): "H" for c in p.heads})
    mark.update({tuple(h): str(k) for k, h in enumerate(p.hubs)})
    if p.fab is not None:
        mark[tuple(p.fab)] = "F"
    mark.update({tuple(c): "Q" for c in avoid})
    return [f"{y} " + "".join(mark.get((x, y), ".") for x in range(geo.grid[0])) for y in range(geo.grid[1])]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", "--rows-of", dest="tokens", default="0,1,2,3,4",
                    help="consecutive captured tokens, one a row (2 to 5): the GDN state and conv history start at zero before the first")
    ap.add_argument("--layer", type=int, default=2, help="a GDN layer (its launch: the output projection, the route and the tail)")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--fixed", default="bf8", choices=("bf8", "bf16"))
    ap.add_argument("--expert-fidelity", default="HiFi3", choices=("HiFi3", "HiFi4"))
    ap.add_argument("--early", default=",".join(SERVED_EARLY), help="the one-row head's early start parts (--fuse-gdn-early)")
    ap.add_argument("--head", default="scan", choices=("scan", "rows"),
                    help="the R-row heads: GdnRowsHead (scan, four cores a head) or GdnHeadRows (rows, --split cores a head)")
    ap.add_argument("--split", type=int, default=2, choices=(2, 4), help="with --head rows: cores a value head")
    ap.add_argument("--history", action="store_true", help="the conv history: the three tokens before the first's projections")
    ap.add_argument("--fused-carry", action="store_true", help="with --head rows: the next row's decay in this row's outer product")
    ap.add_argument("--reader-writes", action="store_true", help="with --head rows: NCRISC writes the prefix states, off the hubs' signals")
    ap.add_argument("--outs-depth", type=int, default=2, help="with --head rows: the rows the prefix states and read-out rows may run ahead of their writes (2 to the rows)")
    ap.add_argument("--lean-gates", action="store_true", help="with --head rows: the gates' SFPU steps on face 0 alone")
    ap.add_argument("--sender-gates", action="store_true", help="with --head rows: the group's sender pushes its gates before its window's reads")
    ap.add_argument("--stamps", action="store_true", help="with --head rows: the study build's per-phase stamps (with --time)")
    ap.add_argument("--time", type=int, default=0, help="then this many launches of each build, timed by hub 0's stamps")
    ap.add_argument("--row-tile", action="store_true", help="the R-row build's streamers put the rows in one tile (b1/row_tile.py)")
    ap.add_argument("--reduce", default="", help="the R-row build with stage S2's switch (b1/route_reduce.py): all, a comma list of "
                    "union, x4, w2, turn, h1, one, group, join and link, or the mask")
    ap.add_argument("--union-ids", action="store_true", help="the R-row build's V on CB 14 and the row tile's buffers on 15 and 16")
    ap.add_argument("--split-links", action="store_true", help="the R-row build's fabric core forward on link 0, backward on link 1")
    ap.add_argument("--v-hub", action="store_true", help="the R-row build's V in the hub range (the hub range sharded over every core)")
    ap.add_argument("--ring-history", action="store_true", help="with --head rows: the conv history from the ring's three older slots")
    ap.add_argument("--rebase-hub", action="store_true", help="the R-row build's route hubs in the rows program's layout (gdn_rows hub_layout)")
    ap.add_argument("--fine-stamps", action="store_true", help="the R-row build's route hubs with the finer stamps (ROUTE_HUB_FINE, a "
                    "diagnostic build; b1/REDUCE.md 19)")
    ap.add_argument("--one-rect", action="store_true", help="the R-row build's route hubs multicast to one rectangle over the same "
                    "cores (gdn_rows/op.py one_rect; b1/REDUCE.md 22)")
    ap.add_argument("--alternate", type=int, default=0, help="then N rounds of row 0 alone and each R-row build of --builds, in turn "
                    "in this process, every launch checked and timed on every chip")
    ap.add_argument("--builds", default="", help="with --alternate: the R-row builds, a comma list of switches joined by '+': a head form "
                    "(scan, s2 or s4, and fused, lean, sender, reader, ring, dD), the route's (off, tile, union, x4, w2, turn, h1, one, group, "
                    "join, link, all) and the rows program's (ids, links, vhub, rebase, fine, rect), e.g. s4+fused+lean+sender,s4+fused+lean+sender+tile+x4+w2+turn+h1")
    ap.add_argument("--one-row-rect", action="store_true", help="with --alternate: every round also launches row 0 alone with the route "
                    "hub's one multicast rectangle (OneShot.one_rect; b1/REDUCE.md 23), paired against row 0 alone; on the mock, "
                    "that launch is built after the one-row launches, which must leave every kernel built once")
    ap.add_argument("--captures", default=osh.CAPTURES)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--ring-out", default="", help="the mock: every program's kernel-config ring as JSON, by launch label (b1/probes/ring_builds.py)")
    a = ap.parse_args(argv)
    toks = [int(v) for v in a.tokens.split(",")]
    R = len(toks)
    if not 2 <= R <= 5:
        sys.exit("2 to 5 rows")
    if toks != list(range(toks[0], toks[0] + R)):
        sys.exit("the rows are consecutive tokens (a verify pass's positions)")
    if a.history and toks[0] < 3:
        sys.exit("--history takes the three tokens before the first: start at token 3 or later")
    variant = {"fused": a.fused_carry, "reader": a.reader_writes, "depth": a.outs_depth, "lean_gates": a.lean_gates,
               "sender_gates": a.sender_gates, "ring": a.ring_history}
    if a.head != "rows" and (a.fused_carry or a.reader_writes or a.outs_depth != 2 or a.lean_gates or a.sender_gates or a.stamps
                             or a.ring_history):
        sys.exit("--fused-carry, --reader-writes, --outs-depth, --lean-gates, --sender-gates, --ring-history and --stamps are "
                 "GdnHeadRows' (--head rows)")
    opts = Opts(ids=a.union_ids, links=a.split_links, vhub=a.v_hub, rebase=a.rebase_hub, fine=a.fine_stamps, rect=a.one_rect)
    if not 2 <= a.outs_depth <= R:
        sys.exit(f"--outs-depth 2 to {R} (the rows)")
    if a.builds and not a.alternate:
        sys.exit("--builds goes with --alternate: N rounds over the R-row builds of the list")
    if a.alternate and not (a.builds or a.one_row_rect):
        sys.exit("--alternate takes --builds (the R-row builds of the list), --one-row-rect (row 0 alone with one rectangle) or both")
    if a.one_row_rect and not (a.alternate or bench.MOCK):
        sys.exit("--one-row-rect goes with --alternate (on the mock it builds row 0 alone with one rectangle)")
    if a.alternate and a.stamps:
        sys.exit("--stamps is for --time (its stamps tensor has a page a head core of the command line's head form)")
    try:
        reduce = route_reduce.parse(a.reduce)
        builds = parse_builds(a.builds, form_of(a.head, a.split, variant), R) if a.builds else []
    except ValueError as e:
        sys.exit(str(e))
    if opts.fine and rop.fine_refused(reduce):
        sys.exit(f"--fine-stamps: {rop.fine_refused(reduce)}")
    gs.HEAD_EARLY = tuple(n for n in a.early.split(",") if n)
    if not bench.MOCK:
        bench.require_clone_ttnn()
    mesh = osh.open_mesh()
    ok = True
    try:
        t0 = time.time()
        hub_reduce = 0
        for b in builds:  # one hub region for every build (H1's is longer)
            hub_reduce |= b[3]
        pr = Probe(mesh, a.layer, R, a.fixed, a.expert_fidelity, head=a.head, split=a.split, variant=variant, stamps=a.stamps,
                   tile8=a.row_tile, reduce=reduce, hub_reduce=hub_reduce, opts=opts,
                   all_hub=opts.vhub or any(b[4].vhub for b in builds))
        geo = pr.geo
        print(f"{TAG} layer {a.layer}, tokens {toks}: one row: {len(pr.p1.heads)} head cores, hub {pr.p1.hubs[0]}; {R} rows: {len(pr.pr.heads)} "
              f"head cores ({'GdnHeadRows, split ' + str(a.split) + variant_label(a) if a.head == 'rows' else 'GdnRowsHead'}), hubs {pr.pr.hubs}, "
              f"fabric core {pr.pr.fab}, {len(pr.pr.idle)} idle cores left (QSA hub {pr.avoid[0]} kept free); "
              f"region {pr.one.hub:#x} ({pr.hub_bytes} B), act {pr.one.act:#x} ({pr.act_bytes} B); weights in {time.time() - t0:.0f} s"
              + ("; rows in one tile" if a.row_tile else "") + (f"; ROUTE_REDUCE {reduce} ({route_reduce.describe(reduce)})" if reduce else "")
              + (f"; {opts.label()}" if opts != Opts() else ""), flush=True)
        if pr.hub_check is not None:
            print(f"{TAG} hub range: {pr.hub_bytes} B a core at {pr.hub_check[0]:#x} on the hubs and the fabric core, and at "
                  f"{pr.hub_check[1]:#x} sharded over all {pr.hub_check[2]} cores: the same address", flush=True)
        inp = Inputs(a.layer, a.captures, toks, history=a.history)
        pr.gdn_tensors(inp)
        bf, f32 = ttnn.bfloat16, ttnn.float32
        l1 = ttnn.L1_MEMORY_CONFIG
        def proj_one(r):
            """Row r's projection row in L1, for its one-row launch."""

            return pr.sharded([inp.proj[c][r].view(1, 1, 1, -1) for c in range(4)], bf, l1)

        # Each reference launch's row is made for it and freed after it: the launch at R rows has no use for them, and all R kept
        # took L1 from its buffers at five rows on the chips.  Row 0's is made again for the one-row launches after the row
        # launches (``proj1[0]``).
        class Rows1(dict):
            def __missing__(self, r):
                self[r] = proj_one(r)
                return self[r]

        proj1 = Rows1()

        def one_row_launch(r, ring_, newest_, state_, out_, route_, what, report=None):
            p = proj_one(r)
            prog_, ts_, _ = pr.one_row(p, ring_, newest_, state_, out_, route_, report=report)
            pr.launch(prog_, ts_, a.timeout, what)
            ttnn.deallocate(p)
        tile = []
        for c in range(4):
            t = torch.zeros(1, 1, 32, osh.PROJ_WIDTH, dtype=torch.bfloat16)
            t[0, 0, :R] = inp.proj[c]
            tile.append(t)
        proj_rows = pr.sharded(tile, bf, l1)
        hist_tiles = []
        for c in range(4):  # conv history rows 0..2 (position 0's zeros, or with --history the three tokens before the first)
            t = torch.zeros(1, 1, 32, QKV, dtype=torch.bfloat16)
            t[0, 0, :3] = inp.hist[c]
            hist_tiles.append(t)
        history = pr.sharded(hist_tiles, bf, ttnn.DRAM_MEMORY_CONFIG)

        def fresh_one():
            return pr.replicated(torch.zeros(1, 1, 1, gs.VALUE_WIDTH), bf, l1)

        def fresh_rows():  # the R-row launch's outputs: the prefix states and the gated tile (in L1: hub r reads its row at + 32 r)
            return (pr.state(R), pr.replicated(torch.zeros(1, 1, 32, gs.VALUE_WIDTH), bf, l1))

        newest = [pr.sharded([torch.zeros(1, 1, 1, QKV)] * 4, bf, ttnn.DRAM_MEMORY_CONFIG) for _ in range(R)]
        older = [pr.sharded([inp.hist[c][k].view(1, 1, 1, QKV) for c in range(4)], bf, ttnn.DRAM_MEMORY_CONFIG) for k in range(3)]
        ring = older + newest  # the conv slots: the history's three rows, then each reference launch's own (its newest)
        pr.older = older  # a ring-history form reads these three, the first reference launch's own older slots
        recs = {"tokens": toks, "layer": a.layer, "head": a.head, "split": a.split, "variant": variant, "stamps": a.stamps,
                "row_tile": a.row_tile, "reduce": reduce, "opts": opts._asdict(),
                "hub_check": list(pr.hub_check) if pr.hub_check is not None else None, "hubs": [list(h) for h in pr.pr.hubs], "fabric": list(pr.pr.fab),
                "one_row_heads": [list(c) for c in pr.p1.heads], "rows_heads": [list(c) for c in pr.pr.heads]}

        if bench.MOCK:
            clear_kernels()
            binaries, fits, rings = Binaries(), True, {}
            state = pr.state()
            rep1, rep_r = {}, {}
            for r in range(R):
                one_row_launch(r, ring[r : r + 3], newest[r], state, fresh_one(), pr.route_inputs(inp, r), f"row {r} alone", report=rep1)
                binaries.update(rep1["programs"])
            fits &= ring_report(binaries, "one row", rep1["programs"], rings)
            sizes1 = code_sizes()
            rebuilt = []
            if a.one_row_rect:  # row 0 alone with the hub's one rectangle: its runtime arguments change, no binary may
                before = kernel_dirs()
                route0, out0, state0 = pr.route_inputs(inp, 0), fresh_one(), pr.state()
                prog, ts, _ = pr.one_row(proj1[0], ring[0:3], newest[0], state0, out0, route0, rect=True)
                pr.launch(prog, ts, a.timeout, "row 0 alone, one rectangle")
                after = kernel_dirs()
                rebuilt = sorted(stem for stem in after if after[stem] - before[stem])
                for x in [*route0, out0, state0]:
                    ttnn.deallocate(x)
                again = f"kernels BUILT AGAIN: {', '.join(rebuilt)}" if rebuilt else "no kernel built again (the one-row binaries)"
                print(f"{TAG} mock: row 0 alone with the route hub's one multicast rectangle compiled and allocated; {again}", flush=True)
            clear_kernels()
            prefix, out_rows = fresh_rows()
            prog, ts, _ = pr.rows_launch(proj_rows, history, pr.state(), prefix, out_rows, [pr.route_inputs(inp, r) for r in range(R)],
                                         report=rep_r)
            fits &= l1_fit(pr, rep_r, f"{R} rows")
            pr.launch(prog, ts, a.timeout, f"{R} rows")
            fits &= ring_report(binaries, f"{R} rows", rep_r["programs"], rings)
            sizes_r = code_sizes()
            for stem, sz in sizes_r.items():  # a binary both builds share is built once a process (the JIT's dedup): the one row's
                missing = [k for k in ELF_RISCS if k not in sz and k in sizes1.get(stem, {})]
                if missing:
                    sizes_r[stem] = {**{k: sz.get(k, sizes1[stem].get(k)) for k in ELF_RISCS if k in sz or k in sizes1[stem]},
                                     "total": sz["total"] + sum(sizes1[stem][k] for k in missing), "shared": ",".join(missing)}
            print(f"{TAG} mock: both builds compiled and allocated", flush=True)
            if not fits:
                return 4
            for line in core_map(geo, pr.pr, pr.avoid):
                print(f"{TAG} map, {R} rows: {line}", flush=True)
            for label, sizes in (("one row", sizes1), (f"{R} rows", sizes_r)):
                for stem, s_ in sorted(sizes.items()):
                    print(f"{TAG} code, {label}: {stem} " + ", ".join(f"{k} {v}" for k, v in s_.items() if k in ELF_RISCS)
                          + f"; {s_['total']} B a core" + (f" ({s_['shared']}: the one-row build's binary)" if "shared" in s_ else ""), flush=True)
            tensors, lowest, base = l1_tensors(mesh)
            room = lowest - base if lowest is not None and base is not None else None
            extra = (pr.hub_bytes - osh.HUB_BYTES) + (pr.act_bytes - fl.ACT_BYTES)
            print(f"{TAG} L1 tensors: {tensors} B a core, the lowest at {lowest}, the allocator's base {base}: {room} B for buffers beside "
                  f"this probe's tensors; the rows add {extra} B a core to the route's lockstep regions", flush=True)
            if a.head == "rows":
                lay = head_rows.layout(R)
                print(f"{TAG} GdnHeadRows at {R} rows, split {a.split}: {len(pr.pr.heads)} head cores; window {lay.np} tiles of "
                      f"{lay.blocks} blocks ({lay.stride} rows each); GDN_ROW_SFPU {head_rows.row_sfpu(R)}; cb_table "
                      + ", ".join(f"{k}:{n}x{page}" for k, _, page, n in head_rows.cb_table(R, a.split, fused=a.fused_carry, stamps=a.stamps,
                                                                                           depth=a.outs_depth, ring=a.ring_history))
                      + f", 25+{24 if a.fused_carry else 28}:{head_rows.shared_bytes(a.split, a.outs_depth)} B; "
                      f"{head_rows.l1(R, a.split, fused=a.fused_carry, depth=a.outs_depth, stamps=a.stamps, ring=a.ring_history)} B", flush=True)
            for label, rep, p in (("one row", rep1, pr.p1), (f"{R} rows", rep_r, pr.pr)):
                kinds = {"streamer": geo.streamers[0], "head": p.heads[0], "hub": p.hubs[-1], **({"fabric": p.fab} if p.fab else {})}
                used = {k: rop.cb_bytes(rep["cbs"], c) for k, c in kinds.items()}
                print(f"{TAG} L1 for buffers, {label}: " + ", ".join(f"{k} {v} B ({'fits' if room is None or v <= room else 'DOES NOT FIT'}"
                                                                    f"{'' if room is None else f', {room - v} B left'})" for k, v in used.items()), flush=True)
            for name, form, tile8, mask, bopts in builds:  # --alternate's: each built and allocated (the hub region is every build's)
                rep = {}
                prefix, out_rows = fresh_rows()
                state_b, routes_b = pr.state(), [pr.route_inputs(inp, r) for r in range(R)]
                prog, ts, _ = pr.rows_launch(proj_rows, history, state_b, prefix, out_rows, routes_b, report=rep, form=form, tile8=tile8,
                                             reduce=mask, opts=bopts)
                pr.launch(prog, ts, a.timeout, f"{R} rows, {name}")
                fits &= ring_report(binaries, f"{R} rows, {name}", rep["programs"], rings)
                for x in [state_b, prefix, out_rows, *[t for rt in routes_b for t in rt]]:  # a long list of builds keeps its L1
                    ttnn.deallocate(x)
                p = pr.placement(form)
                used = {k: rop.cb_bytes(rep["cbs"], c) for k, c in (("streamer", geo.streamers[0]), ("head", p.heads[0]), ("hub", p.hubs[-1]))}
                print(f"{TAG} mock build {name}: {form.label()}, rows in one tile {'on' if tile8 else 'off'}, ROUTE_REDUCE {mask} "
                      f"({route_reduce.describe(mask)}), {bopts.label()}; {len(p.heads)} head cores, {len(p.idle)} idle cores left; L1 for buffers "
                      + ", ".join(f"{k} {v} B ({'fits' if room is None or v <= room else 'DOES NOT FIT'}{'' if room is None else f', {room - v} B left'})"
                                  for k, v in used.items()), flush=True)
            if builds:
                print(f"{TAG} mock: the {len(builds)} builds of --builds compiled and allocated", flush=True)
            if a.ring_out:
                Path(a.ring_out).write_text(json.dumps({"rows": R, "rings": rings}, indent=1))
            if not fits:
                print(f"{TAG} mock: a program DOES NOT FIT the kernel-config buffer (the ring lines above)", flush=True)
                return 5
            return 4 if rebuilt else 0

        # 1. the reference: R one-row launches in sequence from the zero state
        host = inp.host_steps()
        ws = fl.Weights(a.layer, 1)
        state = pr.state()
        refs = []
        for r, tok in enumerate(toks):
            t1 = time.time()
            route = pr.route_inputs(inp, r)
            out1 = fresh_one()
            one_row_launch(r, ring[r : r + 3], newest[r], state, out1, route, f"row {r} (token {tok}) alone")
            ref = {"rout": osh.download_sharded(route[2]), "block": osh.download_sharded(route[3]),
                   "gated": [x[0, 0, 0].float() for x in per_chip(out1)], "state": [x[0].float() for x in per_chip(state)],
                   "newest": [x[0, 0, 0].float() for x in per_chip(newest[r])]}
            refs.append(ref)
            tok_caps = inp.caps
            rin = tok_caps["attn_residual"][tok].astype(np.float64).reshape(4, 2560)
            rin = torch.from_numpy(rin).bfloat16().double().numpy()
            inj = torch.from_numpy(tok_caps["attn_injection"][tok].astype(np.float64)).bfloat16().double().numpy().reshape(4)
            mid = rin + inj[:, None] * inp.attn_out([g.numpy() for g in ref["gated"]])[None]
            f64 = fl.reference(ws, mid.reshape(-1))
            c = bench.compare(ref["rout"], f64["residual"])
            good = c["rms_rel"] < 6e-2
            ok &= good
            g_err = max(rms_rel(ref["gated"][k].numpy(), host[k][0][r].float().numpy()) for k in range(4))
            s_err = max(rms_rel(ref["state"][k].numpy(), host[k][1][r].numpy()) for k in range(4))
            slot = all(np.array_equal(bits(ref["newest"][k]), bits(inp.proj[k][r, :QKV].float())) for k in range(4))
            recs[f"ref{r}"] = {"residual_vs_f64": c, "gated_vs_host_rms": g_err, "state_vs_host_rms": s_err, "conv_slot_is_projection": slot}
            print(f"{TAG} row {r} (token {tok}) alone: {time.time() - t1:.1f} s; residual rms against float64 {c['rms_rel']:.2e} "
                  f"{'ok' if good else 'WRONG'}; gated rms against gdn_step's host reference {g_err:.2e}, state {s_err:.2e}; "
                  f"its conv slot {'is' if slot else 'is NOT'} its projection's qkv", flush=True)

        # 2. the launch at R rows
        zero_state = pr.state()
        for rep in range(a.repeats):
            routes = [pr.route_inputs(inp, r) for r in range(R)]  # fresh zero outputs, so a row the launch did not write cannot pass
            prefix, out_rows = fresh_rows()
            t1 = time.time()
            rep_l1 = {}
            prog, ts, _ = pr.rows_launch(proj_rows, history, zero_state, prefix, out_rows, routes, report=rep_l1)
            if not l1_fit(pr, rep_l1, f"{R} rows, repeat {rep}"):
                print(f"{TAG} the launch at {R} rows does not fit beside this probe's L1 tensors; nothing launched", flush=True)
                return 4
            pr.launch(prog, ts, a.timeout, f"{R} rows, repeat {rep}")
            dt = time.time() - t1
            gated = per_chip(out_rows)
            states = per_chip(prefix)
            line = []
            for r in range(R):
                rec = {}
                for name, got, want in (("rout", osh.download_sharded(routes[r][2]), refs[r]["rout"]),
                                        ("block", osh.download_sharded(routes[r][3]), refs[r]["block"]),
                                        ("gated", np.concatenate([x[0, 0, r].float().numpy() for x in gated]),
                                         np.concatenate([x.numpy() for x in refs[r]["gated"]])),
                                        ("state", np.concatenate([x[r].float().numpy().reshape(-1) for x in states]),
                                         np.concatenate([x.numpy().reshape(-1) for x in refs[r]["state"]]))):
                    n_diff = int(np.count_nonzero(bits(got) != bits(want)))
                    rec[name] = {"equal": n_diff == 0, "differing": n_diff, "of": int(np.size(got)), "rms_rel": rms_rel(got, want)}
                    ok &= n_diff == 0
                recs[f"rep{rep}_row{r}"] = rec
                line.append(f"row {r} " + " ".join(f"{k} {'=' if v['equal'] else 'DIFFERS ' + str(v['differing'])}" for k, v in rec.items()))
            pad = all(not bool(bits(x[0, 0, R:].float()).any()) for x in gated)
            kept = all(not bool(bits(x.float()).any()) for x in per_chip(zero_state))
            recs[f"rep{rep}"] = {"seconds": dt, "pad_rows_zero": pad, "state_read_untouched": kept}
            ok &= pad and kept
            print(f"{TAG} {R} rows, repeat {rep}: {dt:.1f} s; " + "; ".join(line)
                  + f"; rows {R}..31 zeros {pad}; the state read untouched {kept}", flush=True)
            del prog, ts, gated, states
            for t in (prefix, out_rows):  # this repeat's outputs, freed before the next repeat's are made (they would lie below them)
                ttnn.deallocate(t)

        # 4. one row again, from the zero state, after the row launches
        route = pr.route_inputs(inp, 0)
        prog, ts, _ = pr.one_row(proj1[0], ring[0:3], newest[0], pr.state(), fresh_one(), route)
        pr.launch(prog, ts, a.timeout, "row 0 alone again")
        again = bool(np.array_equal(bits(osh.download_sharded(route[2])), bits(refs[0]["rout"])))
        recs["row0_again"] = again
        ok &= again
        print(f"{TAG} row 0 alone after the row launches: {'equal' if again else 'DIFFERS'}", flush=True)
        if a.alternate:
            ctx = types.SimpleNamespace(inp=inp, proj1=proj1, ring=ring, newest=newest, proj_rows=proj_rows, history=history,
                                        zero_state=zero_state, fresh_one=fresh_one, fresh_rows=fresh_rows)
            ok &= alternate(pr, a, ctx, refs, recs, builds)
        if a.time:  # hub 0's stamps after each launch: its wait for the heads' handoffs (words 31 -> 30) and reads (31 -> 29)
            def one_build():
                return pr.one_row(proj1[0], ring[0:3], newest[0], pr.state(), fresh_one(), pr.route_inputs(inp, 0))

            def rows_build():
                prefix, out_rows = fresh_rows()
                return pr.rows_launch(proj_rows, history, zero_state, prefix, out_rows, [pr.route_inputs(inp, r) for r in range(R)])

            name = f"GdnHeadRows split {a.split}{variant_label(a)}" if a.head == "rows" else "GdnRowsHead"
            for label, build in (("one row (served GdnHead)", one_build), (f"{R} rows ({name})", rows_build)):
                waits, reads, raw, starts, mhz = [], [], [], [], None
                for k in range(a.time):
                    prog, ts, _ = build()
                    pr.launch(prog, ts, a.timeout, f"time, {label}, launch {k}")
                    hs = osh.hub_stamps(pr.one)
                    words, mhz = hs["words_us"], hs["mhz"]
                    waits.append([round(w[30] - w[31], 2) if None not in (w[30], w[31]) else float("nan") for w in words])
                    reads.append([round(w[29] - w[31], 2) if None not in (w[29], w[31]) else float("nan") for w in words])
                    if pr.stamps is not None and build is rows_build:
                        raw.append(pr.head_stamps())
                        starts.append(pr.hub_starts())
                waits, reads = np.asarray(waits), np.asarray(reads)
                if raw:
                    raw = np.stack(raw)  # [launches, chips, cores, 5, 64]
                    report_stamps(raw, np.asarray(starts, dtype=np.int64), waits, R, mhz, recs, a.out)
                recs[f"time {label}"] = {"wait_us": waits.tolist(), "reads_us": reads.tolist()}
                print(f"{TAG} time {label}, {a.time} launches: hub 0's wait for the heads, median a chip "
                      + " / ".join(f"{v:.1f}" for v in np.median(waits, axis=0)) + f" us (the slowest chip's median "
                      f"{np.median(waits.max(axis=1)):.1f}, min {waits.max(axis=1).min():.1f}, max {waits.max(axis=1).max():.1f}); "
                      f"to the heads' reads {np.median(reads.max(axis=1)):.1f} us", flush=True)
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / "gdn_rows_launch_probe.json").write_text(json.dumps(recs, indent=1, default=float))
        print(f"{TAG} {'PASS' if ok else 'FAIL'}", flush=True)
        return 0 if ok else 4
    finally:
        osh.close_mesh(mesh)


if __name__ == "__main__":
    sys.exit(main())
