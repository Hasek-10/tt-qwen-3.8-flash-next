"""Stage S5.3's chip probe (b1/ROWS_PROGRAM.md 5.7): a GDN/QSA pair (layers 2 and 3) inside the rows program P_R, two groups of R
rows with commit-all between, every row of both layers bit for bit against the same 2 R tokens one row at a time.

The rows are 2 R consecutive captured tokens (--tokens, the first; captures-attn/layer<L>.npz).  Layer 2's inputs are
rows_program_gdn_probe's: each row's projection (the token's attention input times the layer's fused projection, on the host,
rounded to bf16), its injection and its residual captured, the GDN state and the conv history at zero (--history: the three
tokens before the first).  Layer 3's inputs are what layer 2's launch leaves: its layer input is layer 2's tail block, its
residual is layer 2's output residual, and its injection is the captured one.  Its starting state is rows_program_qsa_probe's
case: the K|V cache before P = --context - 4 + --residue, the block keys and the layer's ring, synthetic at the captured 8K
context's scales or, with --capture, the captured 8K cache.

  1. the reference, token by token (k = 0 .. 2 R - 1): layer 2's one-row launch (the served GdnHead on CTRL, P_1's activation
     tensor, the state and the conv slots the token before left), then layer 3's one-row QSA launch at P + k on layer 2's block
     (qsa_rows.one_program), then layer 3's one-row route on CTRL with the residual that layer 2's launch kept in CTRL's L1 (the
     step's residual address 0, as the served chain reads it).  After each token: layer 2's residual out, block, gated row,
     state and conv slot; layer 3's attention output, kept blocks, ring, residual out, block and projection row.  After the
     last: the whole cache and block-key tensor;
  2. P_R's pass, --passes times, from the case's starting state, the GDN state at zero and the conv history, with the host's QSA
     reset (RowsAttention.reset) as the pass's start.  For each group g of R rows (tokens g R .. g R + R - 1 at P + g R ..):
       a. P_R's GDN launch (section 5.6's G1: rows_program_gdn_probe's form with the kept route) on the group's projection
          tile, the state and the ring's three older slots.  Route hub r writes row r's block into row r of the QSA launch's
          input tensor (its block address plus 32 r: rows r of each tile's two top faces) and keeps row r's new residual in its
          region;
       b. P_R's QSA launch at P + g R (rows_program_qsa_probe's build, default kept) on that input, route hub r reading its
          residual from its region (the step's residual address 0);
       c. the checks: every row of both layers against the reference's token g R + r; the gated tile's rows R .. 31 zero, the
          state the GDN launch read untouched, layer 3's ring untouched by both launches;
       d. commit-all, n = R: prefix slot R - 1 to the GDN state and each row's q|k|v (its projection row's first 2,560 columns)
          to its conv ring slot (ttnn.slice, which moves the bits), then QsaRowsCommit with P and n read from the device scalars;
          the state, the slots and the ring against the reference's after token g R + R - 1.
     After the last group: the whole cache and block-key tensor against the reference's.

--one-hub gives P_R's QSA launch the route hub binary of the GDN launch before it (its compile-time arguments: the GDN output
projection's GO stride and the gated tensor's accessor, which a QSA step does not use), as layer_route does for P_1; without
it the QSA launch's hubs are rows_program_qsa_probe's own build.

--one-program makes P_R's two launches one program (rows_program/one.py): both are built before the group's first launch, and
each runs the union of the two kinds' kernels, buffers and semaphores, the kernels of the other kind idle.

--lead (stage S5.4a, b1/ROWS_PROGRAM.md 5.9) puts layer 2's lead launch at R rows (rows_program/lead_launch.py) before its GDN
launch, on each row's captured residual before the attention; the GDN launch then takes its projection from OneShot.proj and
its residual and injection from hub r's L1.  Before the reference, each group's lead launch runs alone, and its outputs (each
row's projection row, hub r's four injection words, its block row) are layer 2's inputs in the one-row reference: the
projection row through Inputs.proj, the injection words written into CTRL's (the step's injection address 0).  They must be
within oneshot's bound for a tail's block (rms 1e-2) of float64 on the captured residual (the captured block and injection
are printed beside them, against the same float64).  In each pass the lead's outputs must be those bit for bit, and the
commit takes layer 2's q|k|v rows from OneShot.proj as the lead leaves them (layer 3's launch writes its own there).  With
--one-program the lead launch is the one program's third kind.

--between says what the host writes between P_R's launches inside a pass: none (the default: nothing, the chain as P_R runs
it) or host (RowsAttention.reset before every QSA launch at R rows, keeping the layer's ring, as rows_program_qsa_probe's
--switch p1 resets P_R's side before each).  Before every launch at R rows the probe reads the words that cross a launch, and
before every one-row launch the words P_1 reads before it writes them (rows_program_qsa_probe's guards: exit 5 if one is off,
nothing launched).  The position scalar is written by the host for each QSA launch, as QsaStep does for a probe.

On the mock cluster it builds every program (the three one-row launches, P_R's two launches, the QSA commit and the GDN commit's
copies) and allocates their buffers, reports each core kind's buffers against the room below the lowest L1 tensor and each
P_R launch's kernel-config ring a chip (b1/config_ring.py: exit 4 if a chip's is over the 70,656-byte buffer), and runs nothing.
It also reports the ring one program running both launches would take (each kernel the larger of its two builds, not built)
and what differs between the two launches' builds of a kernel.

usage: rows_program_pair_probe.py --rows 2 [--tokens 0] [--history] [--context 8192] [--residue 0] [--capture PATH]
                                  [--build kept] [--route tile,x4,w2,h1,one,join,link,two,rect] [--between none|host]
                                  [--one-hub] [--one-program] [--lead] [--passes 1] [--timeout 120] [--out DIR]
Exit 0 all equal, 4 a difference, 3 a launch that did not come back (reset the board), 5 a word that crosses a launch was not as
the next launch expects (the STALE lines; nothing launched, no reset needed)."""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["QWEN38_QSA_POS"] = "device"  # the QsaStep keeps a position scalar of its own; every QSA launch reads P from it
sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v]
import numpy as np  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import bench  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import lead_launch as rlead  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import one as rone  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import qsa_launch as ql  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import gdn_rows_launch_probe as glp  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import qsa_rows_probe as qrp  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import rows_program_gdn_probe as rpg  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import rows_program_qsa_probe as rpq  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs  # noqa: E402

TAG = "PROBE"
QKV = glp.QKV  # a projection row's q|k|v columns a chip: the conv ring slot
# P_R's GDN launch (b1/ROWS_PROGRAM.md 5.6, G1): GdnHeadRows split 4 with the fused carry, the lean and sender gates and the ring's
# history; the route's switches are --route's (both launches take them); the union CB ids, split links, V in the hub range and
# the rebased hub layout
GDN_VARIANT = {"fused": True, "reader": False, "depth": 2, "lean_gates": True, "sender_gates": True, "ring": True}
GDN_SPLIT = 4
STEMS = tuple(dict.fromkeys((*glp.STEMS, *rpq.STEMS, *rone.STEMS)))
LEAD_KINDS = ("GDN", "QSA", "LEAD")  # --lead --one-program: P_R's three kinds of launch, one program
BLOCK_ROWS_MAX = 16  # a tile's two top faces hold rows 0 .. 15


class RowOf:
    """Row ``r`` of an R-row DRAM tensor in today's tile form ([1, 1, R, 2560], each chip its 640 columns), as a tail's block
    output: the hub writes each tile's row 0 of face 0 and of face 1 at offsets 0 and 512 of its block address, so the tensor's
    address plus 32 r puts them at row r (the interleaved pages' bank offsets move with the address)."""

    def __init__(self, tensor, r: int):
        if not 0 <= r < BLOCK_ROWS_MAX:
            raise ValueError(f"row {r}: a tile's top faces hold rows 0 to {BLOCK_ROWS_MAX - 1}")
        self.tensor, self.r = tensor, r

    def buffer_address(self) -> int:
        return self.tensor.buffer_address() + 32 * self.r


def window(g: int, R: int) -> slice:
    """Group g's three older conv ring slots in the list [the history's three, then a slot a token]: the slots of tokens g R - 3
    .. g R - 1 (the history's for those before token 0)."""

    return slice(g * R, g * R + 3)


def ring_tensors(ts: list) -> list:
    """A launch's tensors with each RowOf as its tensor, without None (a step word 0: in L1) and without repeats."""

    seen, out = set(), []
    for x in ts:
        x = x.tensor if isinstance(x, RowOf) else x
        if x is None or id(x) in seen:
            continue
        seen.add(id(x))
        out.append(x)
    return out


@contextlib.contextmanager
def two_layers(gdn: int):
    """While open, rows_program_qsa_probe's Rig builds its OneShot with the GDN layer ``gdn`` before its QSA layer: both
    launch, both run the tail, the GDN layer starts with its own output projection."""

    plain = osh.OneShot

    def make(mesh, layers, opts=None, tail=(), defer=False, **kw):
        return plain(mesh, [gdn, *layers], opts, tail=[gdn, *tail], out=[gdn], defer=defer, **kw)

    osh.OneShot = make
    try:
        yield
    finally:
        osh.OneShot = plain


@contextlib.contextmanager
def hub_block(out: list):
    """While open, every route hub block gdn_rows builds (``gdn_rows.hub_blocks``: one a row, the same compile-time arguments)
    is appended to ``out``: the GDN launch's, for --one-hub."""

    plain = rop.hub_blocks

    def keep(parts, defines, rows):
        hs = plain(parts, defines, rows)
        out.append(hs[0])
        return hs

    rop.hub_blocks = keep
    try:
        yield
    finally:
        rop.hub_blocks = plain


class GdnSide(rpg.Probe):
    """The GDN layer's launches, rows_program_gdn_probe's (the one-row launch and P_R's at R rows), on the pair rig's OneShot,
    hub range and placement: nothing is allocated here but the layer's own tensors."""

    def __init__(self, rig: rpq.Rig, layer: int, a):  # noqa: D107 - not glp.Probe.__init__: the rig owns the mesh's tensors
        self.mesh, self.layer, self.rows, self.head, self.split = rig.mesh, layer, rig.R, "rows", GDN_SPLIT
        self.variant = dict(GDN_VARIANT)
        self.tile8, self.reduce = a.tile8, a.reduce
        self.opts = rpg.Opts(ids=True, links=True, vhub=True, rebase=True, rect=a.one_rect, union=True)
        self.older = None
        self.form = glp.form_of("rows", GDN_SPLIT, self.variant)
        one = self.one = rig.one
        if one.t[layer]["kind"] != (True, False, True):
            raise RuntimeError(f"layer {layer}: a GDN layer's launch with its output projection and the tail read (got kind {one.t[layer]['kind']})")
        geo = self.geo = rig.geo
        if bench.MOCK:  # the mock's gr_read.noc_map is all zeros (BUILDER-NOTES lesson 12)
            gs.gr_read.noc_map = lambda _mesh: geo.noc
        self.avoid = [rig.hub2]
        self.p1 = rop.placement(geo, 1, self.avoid)
        self.pr = rop.placement(geo, rig.R, self.avoid, split=GDN_SPLIT)
        if (self.pr.hubs, self.pr.fab) != (rig.pl.hubs, rig.pl.fab):
            raise RuntimeError(f"the GDN launch's hubs {self.pr.hubs} and fabric core {self.pr.fab} are not the QSA launch's {rig.pl.hubs}, {rig.pl.fab}")
        if set(map(tuple, rig.aggs)) & set(self.pr.heads):
            raise RuntimeError(f"the QSA launch's aggregators {rig.aggs} are head cores of the GDN launch")
        self.placements = {self.form[:2]: self.pr}
        self.i = rop.ids()
        self.stamps = None
        self.hub_check = (rig.base, rig.base, geo.grid[0] * geo.grid[1])  # the rig's hub range is the one over every core
        self.hub_bytes, self.act_bytes = osh.HUB_BYTES, fl.ACT_BYTES
        self.payload = rig.payload
        self.union_reports = []

    def rows_launch(self, *args, **kw):
        """P_R's GDN launch; the route hub block it built is ``self.hub`` (the QSA launch takes it with --one-hub)."""

        built = []
        with hub_block(built):
            prog, ts, g = super().rows_launch(*args, **kw)
        if len(built) != 1:
            raise RuntimeError(f"P_R's GDN launch built {len(built)} route hub blocks, not one")
        self.hub = built[0]
        return prog, ring_tensors(ts), g

    def lead_launch(self, gdn_args: tuple, rins: list, blocks: list, report=None):
        """P_R's lead launch of this layer at R rows (rows_program/lead_launch.py) -> (its program, its tensors after the lead
        weights, the hub range, the activation region and OneShot.proj).  It is built as the GDN launch built last (its route
        hub block, ``self.hub``; ``gdn_args``: that launch's projected, history, state, prefix and gated tensors, whose head
        cores it leaves idle) with the lead's route parts: row r's residual ``rins[r]`` and block row ``blocks[r]``."""

        hub = getattr(self, "hub", None)
        if hub is None:
            raise RuntimeError("the lead launch takes the GDN launch's route hub block: build the GDN launch first")
        routes = [(None, rin, None, blk) for rin, blk in zip(rins, blocks, strict=True)]
        self.parts = lambda g, attn, routes_, attn_in_l1: rlead.parts(self.one, self.layer, rins, blocks)
        try:
            with rlead.hub_as(hub):
                prog, ts, _ = self.rows_launch(*gdn_args, routes, report=report)
        finally:
            del self.parts
            self.hub = hub
        return rlead.idle_heads(prog), ts

    def fresh_one(self):
        return self.replicated(torch.zeros(1, 1, 1, gs.VALUE_WIDTH), ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)

    def fresh_rows(self):
        """P_R's outputs: the prefix states and the gated tile (in L1: hub r reads its row at + 32 r)."""

        return self.state(self.rows), self.replicated(torch.zeros(1, 1, 32, gs.VALUE_WIDTH), ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)

    def proj_one(self, inp, k: int):
        """Token k's projection row in L1, for its one-row launch."""

        return self.sharded([inp.proj[c][k].view(1, 1, 1, -1) for c in range(4)], ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)

    def proj_tile(self, inp, k0: int):
        """Tokens k0 .. k0 + R - 1's projections as rows 0 .. R - 1 of one tile row in L1, for P_R's launch."""

        tile = []
        for c in range(4):
            t = torch.zeros(1, 1, 32, osh.PROJ_WIDTH, dtype=torch.bfloat16)
            t[0, 0, : self.rows] = inp.proj[c][k0 : k0 + self.rows]
            tile.append(t)
        return self.sharded(tile, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)

    def slots(self, inp, n: int) -> tuple[list, list]:
        """The conv ring: the history's three slots (rows 0 .. 2) and ``n`` zero slots, one a token."""

        bf, dram = ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG
        older = [self.sharded([inp.hist[c][k].view(1, 1, 1, QKV) for c in range(4)], bf, dram) for k in range(3)]
        return older, [self.sharded([torch.zeros(1, 1, 1, QKV)] * 4, bf, dram) for _ in range(n)]


def route3_inputs(rig: rpq.Rig, k: int):
    """Layer 3's route tensors for token k: its captured injection, no residual tensor (the residual layer 2's launch kept in the
    hub's L1), and zero outputs (the residual out, the tail's block)."""

    tok, z = rig.toks[k], rig.caps_src
    return (osh.upload_replicated(rig.mesh, torch.from_numpy(z["attn_injection"][tok].copy()).reshape(1, 1, 1, 4)), None,
            osh.upload_sharded(rig.mesh, torch.zeros((1, 4, 1, 2560))), osh.upload_sharded(rig.mesh, torch.zeros((1, 1, 1, 2560))))


def chained_routes(rig: rpq.Rig, R: int) -> list:
    """--lead: layer 2's route tensors at R rows after its lead launch: no injection and no residual tensor (both in hub r's L1,
    as the lead left them), zero residual outputs, row r of the QSA launch's input tensor for the tail's block."""

    return [(None, None, osh.upload_sharded(rig.mesh, torch.zeros((1, 4, 1, 2560))), RowOf(rig.block_rows, r)) for r in range(R)]


def lead_rins(rig: rpq.Rig, inp, k0: int) -> list:
    """--lead: the lead launch's inputs, tokens k0 .. k0 + R - 1's residual before layer 2's attention write (captured)."""

    return [osh.upload_sharded(rig.mesh, torch.from_numpy(inp.caps["attn_residual"][inp.toks[k0 + r]].copy()).reshape(1, 4, 1, 2560))
            for r in range(rig.R)]


def launch_lead(rig: rpq.Rig, layer: int, prog, ts, timeout: float, what: str, on_hang=None):
    run(rig, prog, rlead.tensors(rig.one, layer, ring_tensors(ts)), timeout, what, on_hang)


INJ_BYTES = 16  # the injection as the lead's tail leaves it: four fp32 words at INJA (route_hub.hpp); the rest of INJA and INJB is
# what other launches left there (a launch that reads its injection from a tensor stages it in INJB)


def lead_outputs(rig: rpq.Rig) -> list[dict]:
    """After a lead launch at R rows, row r's outputs: its projection row a chip (bf16 bits), hub r's injection words a chip
    (bytes) and its block row."""

    R = rig.R
    proj = rig.proj_rows(R)
    inj = [[bytes(ttnn.cluster.read_from_core(d, *rig.geo.noc[tuple(h)], rig.base + rpq.REBASED["INJA_OFF"], INJ_BYTES)) for h in rig.pl.hubs]
           for d in rig.geo.device_ids]
    block = downloads(rig.block_rows).reshape(R, 2560)
    return [{"proj": proj[:, r].copy(), "inj": [inj[c][r] for c in range(len(inj))], "block": block[r].copy()} for r in range(R)]


def lead_check(outs: list, refs: list) -> dict:
    """--lead: each row's lead outputs in a pass against the pre-run's (the same inputs: they must be the same bits)."""

    out = {}
    for r, (o, ref) in enumerate(zip(outs, refs, strict=True)):
        out[f"row {r} lead projection"] = rpq.differing(o["proj"], ref["proj"])
        out[f"row {r} lead injection"] = int(o["inj"] != ref["inj"])
        out[f"row {r} lead block"] = rpq.differing(o["block"], ref["block"])
    return out


def take_lead(inp, outs: list):
    """--lead: the lead's projection rows as layer 2's projection inputs of the reference (Inputs.proj, a chip: [2 R, width])."""

    for c in range(len(inp.proj)):
        bits_ = np.stack([o["proj"][c] for o in outs]).astype(np.uint16)
        inp.proj[c] = torch.from_numpy(bits_.view(np.int16).copy()).view(torch.bfloat16)


def lead_accuracy(inp, outs: list, layer: int) -> tuple[str, dict, bool]:
    """--lead: the lead's block rows and injections against float64 on the same residual (layer.reference's attention-pair
    read), within oneshot's bound for a tail's block (rms 1e-2), and beside them the captured ones against the same float64.
    The captured residual is bf16-exact, so it is the lead's input bit for bit; the captured block and injection are the CPU
    oracle's (capture.py: the tt/ model in torch on the checkpoint's bf16 weights), whose arithmetic gives float64's bits no
    more than the lead's does, so neither is bit-equal to the other.  -> (the line, the record, within the bound)."""

    g = fl.Weights(layer, 2).gr[0]
    d = lambda t: t.double().numpy()
    sig = lambda v: 1 / (1 + np.exp(-v))

    def read(x):
        n = x / np.sqrt(np.mean(x**2, axis=1) + 1e-6)[:, None] * (1 + d(g["norm"]))
        low = np.einsum("rbh,bh->r", d(g["down"]), n) / 4
        low = low * sig(low)
        inj = 2 * sig(np.einsum("ibh,bh->i", d(g["inject"]), n) / 4)
        return np.mean(sig(np.einsum("bhr,r->bh", d(g["up"]), low)) * n, axis=0), inj

    toks = inp.toks[: len(outs)]
    want = [read(inp.caps["attn_residual"][t].astype(np.float64).reshape(4, 2560)) for t in toks]
    wb, wi = np.stack([w[0] for w in want]), np.stack([w[1] for w in want])
    blk = np.stack([o["block"] for o in outs]).astype(np.float64)
    inj = np.stack([np.frombuffer(o["inj"][0], np.float32) for o in outs]).astype(np.float64)
    cap_b = torch.from_numpy(inp.caps["attn_block_in"][toks].astype(np.float32)).bfloat16().double().numpy()
    cap_i = inp.caps["attn_injection"][toks].astype(np.float64)
    rms = lambda got, ref: float(np.sqrt(np.mean((got - ref) ** 2)) / np.sqrt(np.mean(ref**2)))
    rec = {"block rms": rms(blk, wb), "block max abs": float(np.abs(blk - wb).max()), "injection rms": rms(inj, wi),
           "captured block rms": rms(cap_b, wb), "captured injection rms": rms(cap_i, wi),
           "block rows bit-equal to the captured": int((blk == cap_b).all(axis=1).sum())}
    good = rec["block rms"] < 1e-2 and rec["injection rms"] < 1e-2
    line = (f"{'PASS' if good else 'WRONG'} lead launches at {len(outs) // 2} rows (both groups, alone) against float64 on the captured "
            f"residual: block rms {rec['block rms']:.2e} (max abs {rec['block max abs']:.3g}), injection rms {rec['injection rms']:.2e}; "
            f"the captured block rms {rec['captured block rms']:.2e}, injection rms {rec['captured injection rms']:.2e} against the same; "
            f"block rows bit-equal to the captured {rec['block rows bit-equal to the captured']} of {len(outs)}")
    return line, rec, good


def lead_prerun(rig: rpq.Rig, side: GdnSide, inp, case, a) -> list[dict]:
    """--lead, before the reference: each group's lead launch at R rows alone, from a pass's start state -> each token's lead
    outputs, which the one-row reference takes as layer 2's inputs (the projection row, and the injection words in CTRL's L1)."""

    R = rig.R
    rig.load(case)
    rig.reset_rows(False, full=True)
    rig.rows.write_ring(0, case.rings, rows_layout=True, union=True)
    state = side.state()
    older, newest = side.slots(inp, 2 * R)
    outs = []
    for g in range(2):
        k0 = g * R
        side.older = (older + newest)[window(g, R)]
        prefix, gated = side.fresh_rows()
        routes2, rins = chained_routes(rig, R), lead_rins(rig, inp, k0)
        rig.put(rig.block_rows, np.zeros((R, 2560), np.float32))
        rig.zero_proj()
        rig.route_layout(p1=False)
        gdn_args = (rig.one.proj, None, state, prefix, gated)
        side.rows_launch(*gdn_args, routes2)  # built for its route hub block, not run
        lprog, lts = side.lead_launch(gdn_args, rins, [RowOf(rig.block_rows, r) for r in range(R)])
        rpq.stale_guard(rig)
        rpq.clear_stamps(rig, rig.pl.hubs, rpq.REBASED["STAMP_OFF"])
        launch_lead(rig, side.layer, lprog, lts, a.timeout, f"group {g}: layer {side.layer}'s lead launch at {R} rows", lambda: rpq.post_mortem(rig))
        outs += lead_outputs(rig)
        for x in [prefix, gated, *rins, *[rt[2] for rt in routes2]]:
            ttnn.deallocate(x)
    for x in [state, *older, *newest]:
        ttnn.deallocate(x)
    line, a.lead_accuracy, a.lead_good = lead_accuracy(inp, outs, side.layer)
    print(f"{TAG} {line}", flush=True)
    return outs


def share_hub(rig: rpq.Rig, side: GdnSide, a):
    """--one-hub: P_R's next QSA launch takes the route hub's compile-time arguments of the GDN launch built last."""

    rig.route_kw.pop("hub", None)
    if a.one_hub:
        rig.route_kw["hub"] = side.hub


def run(rig: rpq.Rig, prog, ts, timeout: float, what: str, on_hang=None):
    qrp.guarded(rig.mesh, lambda: ttnn.generic_op(ring_tensors(ts), prog), timeout, what, on_hang)


def launch(rig: rpq.Rig, layer: int, prog, ts, timeout: float, what: str, on_hang=None):
    """A route launch of ``layer`` (OneShot's tensors first: the layer's weights, the hub range, the activation region the
    route takes, the projection tensor)."""

    t, one = rig.one.t[layer], rig.one
    run(rig, prog, [t["f"], t["gamma"], t["w"], rig.hub_t, one.act_t, one.proj, *ts], timeout, what, on_hang)


def downloads(t) -> np.ndarray:
    return osh.download_sharded(t)


def chips(t) -> list:
    return glp.per_chip(t)


def gated_row(t, r: int) -> np.ndarray:
    return np.concatenate([x[0, 0, r].float().numpy() for x in chips(t)])


def state_slot(t, r: int) -> np.ndarray:
    return np.concatenate([x[r].float().numpy().reshape(-1) for x in chips(t)])


def room(rig: rpq.Rig, side: GdnSide, rep: dict, label: str) -> bool:
    """A launch's buffers a core kind against the room below the lowest live L1 tensor; one line; False if one does not fit."""

    _, lowest, base = glp.l1_tensors(rig.mesh)
    kinds = {"streamer": rig.geo.streamers[0], "head": side.pr.heads[0], "route hub 0": rig.pl.hubs[0], f"route hub {rig.R - 1}": rig.pl.hubs[-1],
             "fabric": rig.pl.fab, "hub 2": rig.hub2, "aggregator": rig.aggs[0]}
    used = {k: rop.cb_bytes(rep["cbs"], c) for k, c in kinds.items()}
    if lowest is None or base is None:
        print(f"{TAG} L1, {label}: buffers a core " + ", ".join(f"{k} {v}" for k, v in used.items()) + " (the room is not known)", flush=True)
        return True
    left = lowest - base
    print(f"{TAG} L1, {label}: the lowest L1 tensor at {lowest}, the allocator base {base} ({left} B for buffers); "
          + ", ".join(f"{k} {v} ({'fits, ' + str(left - v) + ' left' if v <= left else 'DOES NOT FIT, ' + str(v - left) + ' over'})"
                      for k, v in used.items()), flush=True)
    return all(v <= left for v in used.values())


def cb_indices(rig: rpq.Rig, side: GdnSide, rep: dict) -> str:
    """A launch's buffer indices a core kind (the kernel-config ring's buffer part runs to the highest)."""

    kinds = {"streamer": rig.geo.streamers[0], "head": side.pr.heads[0], "route hub": rig.pl.hubs[0], "fabric": rig.pl.fab, "hub 2": rig.hub2,
             "aggregator": rig.aggs[0]}
    out = []
    for k, c in kinds.items():
        ids = sorted({int(f.buffer_index) for cb in rep["cbs"] for f in cb.format_descriptors if tuple(c) in rop._xy(cb.core_ranges)})
        if ids:
            out.append(f"{k} {ids[0]}..{ids[-1]} ({len(ids)})")
    return ", ".join(out)


def kernel_dirs() -> dict:
    cache = os.environ.get("TT_METAL_CACHE", "")
    return {stem: {d for d in glob.glob(f"{cache}/tt-metal-cache*/kernels/{stem}/*") if os.path.isdir(d)} for stem in STEMS}


def clear_kernels():
    """The mock: this probe's kernels out of the lane's JIT cache, so that the builds' binaries are this process's own."""

    for dirs in kernel_dirs().values():
        for d in dirs:
            subprocess.run(["rm", "-rf", d], check=True)


# ---- the commit
def qkv_rows(proj, R: int):
    """The R rows' q|k|v (a projection tensor's first QKV columns, rows 0 .. R - 1) copied into DRAM by ttnn.slice, for the
    commit's conv slots.  --lead: OneShot.proj holds layer 2's projection rows only until the next launch writes its own (layer
    3's QSA launch writes its projection rows there), so the copy is taken when the lead launch has written them."""

    return ttnn.slice(proj, [0, 0, 0, 0], [1, 1, R, QKV], memory_config=ttnn.DRAM_MEMORY_CONFIG)


def gdn_commit(side: GdnSide, prefix, proj, newest: list, k0: int):
    """Commit-all for the GDN layer, n = R: prefix slot R - 1 as the state (a new tensor) and row r's q|k|v (its projection
    row's first QKV columns) as token k0 + r's conv ring slot, by ttnn.slice into DRAM (data movement; the bits move as they
    are).  -> the state."""

    R, dram = side.rows, ttnn.DRAM_MEMORY_CONFIG
    state = ttnn.slice(prefix, [R - 1, 0, 0, 0], [R, gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM], memory_config=dram)
    for r in range(R):
        slot = ttnn.slice(proj, [0, 0, r, 0], [1, 1, r + 1, QKV], memory_config=dram)
        if slot.layout != ttnn.TILE_LAYOUT:  # the head reads its older slots as tiles
            slot = ttnn.to_layout(slot, ttnn.TILE_LAYOUT)
        ttnn.deallocate(newest[k0 + r])
        newest[k0 + r] = slot
    return state


def qsa_commit(rig: rpq.Rig, a, what: str):
    """QsaRowsCommit of the launch at R rows, P and n (= R) from the device scalars."""

    rows = rig.rows
    rows.write_n(rig.R)
    prog = rows.commit_program(0, None, None, union=True)
    run(rig, prog, [rig.step.position_tensor, rows.n_tensor(), rows.raw_tensor(), rig.hub_t], a.timeout, what)


# ---- step 1
def reference(rig: rpq.Rig, side: GdnSide, inp, case, a, lead: list | None = None) -> tuple[list, np.ndarray, np.ndarray]:
    """The 2 R tokens one row at a time (the module's doc, step 1): a record a token, then the cache and block keys.  ``lead``
    (--lead: lead_prerun's outputs): layer 2's one-row launch takes token k's injection from CTRL's L1, the lead's words
    written there, and its projection row from Inputs.proj (take_lead's)."""

    P, R2, step, rows = case.P, 2 * rig.R, rig.step, rig.rows
    rig.load(case)
    step.reset()  # a pass's start on P_1's side: hub 2's one-row region, the streamers' QSA S, CTRL's five done words
    rpq.restore_ctrl(rig)
    rows.write_ring(0, case.rings, rows_layout=False)
    state = side.state()
    older, newest = side.slots(inp, R2)
    ring = older + newest
    refs = []
    for k in range(R2):
        t0 = time.time()
        route2 = side.route_inputs(inp, k)
        if lead is not None:  # the injection in CTRL's L1 (the step's injection address 0), the lead's bytes
            ttnn.deallocate(route2[0])
            route2 = (None, *route2[1:])
            for c, d in enumerate(rig.geo.device_ids):
                rig.one.poke(d, osh.HUB["INJA_OFF"], lead[k]["inj"][c])
        out1, p = side.fresh_one(), side.proj_one(inp, k)
        rig.route_layout(p1=True)
        prog, ts, _ = side.one_row(p, ring[k : k + 3], newest[k], state, out1, route2)
        rpq.p1_guard(rig, f"layer {side.layer}'s one-row launch {k}", qsa=False)
        launch(rig, side.layer, prog, ts, a.timeout, f"token {k}: layer {side.layer} alone", lambda: rpq.p1_post_mortem(rig))
        ttnn.deallocate(p)
        ref = {"l2 residual": downloads(route2[2]), "l2 block": downloads(route2[3]), "l2 gated": gated_row(out1, 0),
               "state": state_slot(state, 0), "slot": gated_row(newest[k], 0)}
        blk = route2[3]
        prog = rows.one_program(0, P + k, rig.cache, rig.keys, blk)
        ts = [blk, rig.cache, rig.keys, step.strips[rig.layer]["tensor"], step.cos, step.sin, step.wstore, step.zeros, step.position_tensor, step.out]
        rpq.p1_guard(rig, f"layer {rig.layer}'s one-row QSA launch {k}", qsa=True)
        run(rig, prog, ts, a.timeout, f"token {k}: layer {rig.layer}'s QSA at P {P + k} alone", lambda: rpq.p1_post_mortem(rig))
        ref.update(attention=qrp.f32_bits(downloads(step.out)), lists=step.selected(), ring=rows.ring(0, rows_layout=False)[:])
        route3 = route3_inputs(rig, k)
        rig.zero_proj()
        rpq.clear_stamps(rig, [rig.geo.ctrl], osh.HUB["STAMP_OFF"])
        prog, ts = rig.ref_route(route3)
        rpq.p1_guard(rig, f"layer {rig.layer}'s one-row route launch {k}", qsa=False)
        run(rig, prog, ts, a.timeout, f"token {k}: layer {rig.layer}'s route alone", lambda: rpq.p1_post_mortem(rig))
        ref.update({"l3 residual": downloads(route3[2]), "l3 block": downloads(route3[3]), "projection": rig.proj_rows(1)[:, 0]})
        refs.append(ref)
        for x in [*[t for t in route2 if t is not None], out1, *[t for t in route3 if t is not None]]:
            ttnn.deallocate(x)
        print(f"{TAG} token {k} (captured {rig.toks[k]}) one row at a time: {time.time() - t0:.1f} s; layer {rig.layer} keeps "
              f"{len(ref['lists'])} blocks", flush=True)
    ref_cache, ref_keys = rig.cache_bits(), rig.key_bits()
    for x in [state, *older, *newest]:
        ttnn.deallocate(x)
    return refs, ref_cache, ref_keys


# ---- step 2
def group_check(rig, side, case, g, refs, routes2, routes3, prefix, gated, state_before, state_read, ring_before) -> dict:
    """Step 2c: {name: differing elements (or a flag)} for group g, after its two launches."""

    R, P = rig.R, case.P
    out = {}
    blocks = downloads(rig.block_rows).reshape(R, 2560)
    att = qrp.f32_bits(downloads(rig.out_rows)).reshape(R, 2560)
    lists = rig.s_lists(R) if rig.lists_intact(R) else None
    proj = rig.proj_rows(R)
    cache = rig.cache_bits()
    for r in range(R):
        k, ref = g * R + r, refs[g * R + r]
        out[f"row {r} l2 residual"] = rpq.differing(downloads(routes2[r][2]), ref["l2 residual"])
        out[f"row {r} l2 block"] = rpq.differing(blocks[r], ref["l2 block"])
        out[f"row {r} l2 gated"] = rpq.differing(gated_row(gated, r), ref["l2 gated"])
        out[f"row {r} l2 state"] = rpq.differing(state_slot(prefix, r), ref["state"])
        out[f"row {r} l3 attention"] = rpq.differing(att[r], ref["attention"])
        if lists is not None:
            out[f"row {r} l3 lists"] = rpq.differing(lists[r], ref["lists"])
        out[f"row {r} l3 K|V"] = rpq.differing(cache[:, P + k], case.ref_cache[:, P + k])
        out[f"row {r} l3 residual"] = rpq.differing(downloads(routes3[r][2]), ref["l3 residual"])
        out[f"row {r} l3 block"] = rpq.differing(downloads(routes3[r][3]), ref["l3 block"])
        out[f"row {r} l3 projection"] = rpq.differing(proj[:, r], ref["projection"])
    out["gated rows past R"] = int(any(glp.bits(x[0, 0, R:].float()).any() for x in chips(gated)))
    out["state read touched"] = rpq.differing(state_slot(state_read, 0), state_before)
    out["ring touched"] = int(rig.rows.ring(0, rows_layout=True, union=True) != ring_before)
    return out


def rows_pass(rig: rpq.Rig, side: GdnSide, inp, case, a, build, refs, n: int) -> tuple[bool, dict]:
    """Step 2 once: P_R's two groups with commit-all between (the module's doc)."""

    R, P, rows = rig.R, case.P, rig.rows
    rig.load(case)
    rig.reset_rows(False, full=True)  # a pass's start on P_R's side: RowsAttention.reset (hub 2's range and S), then the ring
    rows.write_ring(0, case.rings, rows_layout=True, union=True)
    state = side.state()
    older, newest = side.slots(inp, 2 * R)
    ok, recs = True, {}
    for g in range(2):
        k0, t0 = g * R, time.time()
        side.older = (older + newest)[window(g, R)]
        prefix, gated = side.fresh_rows()
        if a.lead:  # layer 2's lead launch first: the GDN launch takes its projection from OneShot.proj, the rest from hub r
            proj, routes2, rins = rig.one.proj, chained_routes(rig, R), lead_rins(rig, inp, k0)
            rig.zero_proj()
        else:
            proj, rins = side.proj_tile(inp, k0), []
            routes2 = []
            for r in range(R):
                inj, rin, rout, block = side.route_inputs(inp, k0 + r)
                ttnn.deallocate(block)
                routes2.append((inj, rin, rout, RowOf(rig.block_rows, r)))
        rig.put(rig.block_rows, np.zeros((R, 2560), np.float32))  # zeros: a row the GDN launch does not write cannot pass
        state_before = state_slot(state, 0)
        ring_start = rows.ring(0, rows_layout=True, union=True)  # layer 3's ring as the commit before left it
        rig.route_layout(p1=False)
        rep = {}
        prog, ts, _ = side.rows_launch(proj, None, state, prefix, gated, routes2, report=rep)
        if not room(rig, side, rep, f"pass {n} group {g}, layer {side.layer} at {R} rows"):
            return False, {"fits": False}
        if a.lead:
            lprog, lts = side.lead_launch((proj, None, state, prefix, gated), rins, [RowOf(rig.block_rows, r) for r in range(R)])
        if a.one_program:  # every kind is built before any runs, and they are made one program
            routes3 = [route3_inputs(rig, k0 + r) for r in range(R)]
            share_hub(rig, side, a)
            qprog, qts = rig.rows_launch(build, P + k0, routes3, {})
            if a.lead:
                (prog, qprog, lprog), merged = rone.merge_all([prog, qprog, lprog], LEAD_KINDS)
            else:
                (prog, qprog), merged = rone.merge_all([prog, qprog])
            if not room(rig, side, {"cbs": list(merged[0][0][0].cbs)}, f"pass {n} group {g}, one program at {R} rows"):
                return False, {"fits": False}
        lead_diff = {}
        if a.lead:
            rpq.stale_guard(rig)
            rpq.clear_stamps(rig, rig.pl.hubs, rpq.REBASED["STAMP_OFF"])
            launch_lead(rig, side.layer, lprog, lts, a.timeout, f"pass {n} group {g}: layer {side.layer}'s lead at {R} rows",
                        lambda: rpq.post_mortem(rig))
            lead_diff = lead_check(lead_outputs(rig), a.lead_ref[k0 : k0 + R])
            qkv = qkv_rows(rig.one.proj, R)  # layer 2's q|k|v rows for the commit, before layer 3's launch writes OneShot.proj
        rpq.stale_guard(rig)
        rpq.clear_stamps(rig, rig.pl.hubs, rpq.REBASED["STAMP_OFF"])
        launch(rig, side.layer, prog, ts, a.timeout, f"pass {n} group {g}: layer {side.layer} at {R} rows", lambda: rpq.post_mortem(rig))
        gdn_ring = int(rows.ring(0, rows_layout=True, union=True) != ring_start)  # the GDN launch must leave it
        if a.between == "host":  # RowsAttention.reset zeroes hub 2's whole range, the layer's ring with it: the ring is put back
            rig.reset_rows(False, full=True)
            rows.write_ring(0, ring_start, rows_layout=True, union=True)
        ring_before = rows.ring(0, rows_layout=True, union=True)
        rig.zero_proj()
        if not a.one_program:
            routes3 = [route3_inputs(rig, k0 + r) for r in range(R)]
            share_hub(rig, side, a)
            rep = {}
            qprog, qts = rig.rows_launch(build, P + k0, routes3, rep)
            if not room(rig, side, rep, f"pass {n} group {g}, layer {rig.layer} at {R} rows"):
                return False, {"fits": False}
        rpq.stale_guard(rig)
        rpq.clear_stamps(rig, rig.pl.hubs, rpq.REBASED["STAMP_OFF"])
        run(rig, qprog, qts, a.timeout, f"pass {n} group {g}: layer {rig.layer}'s {build.name} at {R} rows, P {P + k0}", lambda: rpq.post_mortem(rig))
        rig.p1_ok = build.p1
        diff = group_check(rig, side, case, g, refs, routes2, routes3, prefix, gated, state_before, state, ring_before)
        diff["ring touched by the GDN launch"] = gdn_ring
        diff.update(lead_diff)
        state_next = gdn_commit(side, prefix, qkv if a.lead else proj, newest, k0)
        qsa_commit(rig, a, f"pass {n} group {g}: layer {rig.layer}'s commit, n {R}")
        last = refs[k0 + R - 1]
        diff["commit: l2 state"] = rpq.differing(state_slot(state_next, 0), last["state"])
        for r in range(R):
            diff[f"commit: row {r} conv slot"] = rpq.differing(gated_row(newest[k0 + r], 0), refs[k0 + r]["slot"])
        diff["commit: l3 ring"] = int(rows.ring(0, rows_layout=True, union=True) != last["ring"])
        if g == 1:
            diff["cache"] = rpq.differing(rig.cache_bits(), case.ref_cache)
            diff["block keys"] = rpq.differing(rig.key_bits(), case.ref_keys)
        bad = {x: v for x, v in diff.items() if v}
        ok &= not bad
        recs[f"group {g}"] = diff
        print(f"{TAG} pass {n} group {g} (tokens {k0} .. {k0 + R - 1}, P {P + k0}): {time.time() - t0:.1f} s; "
              + (f"every row equal (layer {side.layer}: residual, block, gated row, state; layer {rig.layer}: attention, "
                 + ("lists, " if rig.lists_intact(R) else "") + "K|V, residual, block, projection), the commit equal (state, conv slots, ring)"
                 + (", the cache and block keys equal" if g == 1 else "") if not bad else "DIFFERS in " + ", ".join(f"{x} ({v})" for x, v in bad.items())),
              flush=True)
        for x in [qkv if a.lead else proj, prefix, gated, state, *rins, *[t for rt in routes2 for t in rt[:3] if t is not None],
                  *[t for rt in routes3 for t in rt if t is not None]]:
            ttnn.deallocate(x)
        state = state_next
    for x in [state, *older, *newest]:
        ttnn.deallocate(x)
    return ok, recs


# ---- the mock
def union_ring(binaries: glp.Binaries, first: list, second: list) -> list[dict]:
    """The kernel-config ring a chip of one program that runs both launches (``first`` and ``second``: each chip's
    ProgramDescriptor), as config_ring counts it: a kernel on the same cores in both is one kernel with the larger of its two
    binaries and each core's larger argument count; the semaphores and buffer indices of both.  "differ": the kernels whose
    binaries are not the same in the two launches (one program needs them made one)."""

    out = []
    for pa, pb in zip(first, second):
        merged, sems, cbs = {}, set(), set()
        for pd in (pa, pb):
            for kd in pd.kernels:
                cores, rta = set(), {}
                for r in kd.core_ranges.ranges():
                    for x in range(r.start.x, r.end.x + 1):
                        for y in range(r.start.y, r.end.y + 1):
                            cores.add((x, y))
                            rta[(x, y)] = len(kd.runtime_args[x][y])
                key = glp.kernel_key(kd)
                name = f"{Path(str(kd.kernel_source)).stem}.{'/'.join(glp.kernel_riscs(kd))}"
                m = merged.setdefault((name, frozenset(cores)), {"rta": {}, "crta": 0, "code": (), "keys": set()})
                for c, n in rta.items():
                    m["rta"][c] = max(m["rta"].get(c, 0), n)
                m["crta"] = max(m["crta"], len(kd.common_runtime_args))
                m["code"] = max(m["code"], binaries.known[key], key=sum)
                m["keys"].add(key)
                m.setdefault("kd", []).append(kd)
            sems |= {int(sm.id) for sm in pd.semaphores if "WORKER" in str(sm.core_type).upper()}
            cbs |= {int(f.buffer_index) for c in pd.cbs for f in c.format_descriptors}
        kernels = [glp.config_ring.Kernel(name, cores, m["rta"], m["crta"], m["code"]) for (name, cores), m in merged.items()]
        r = glp.config_ring.ring(kernels, sems, cbs)
        r["differ"] = sorted(name for (name, _), m in merged.items() if len(m["keys"]) > 1)
        r["why"] = {name: key_difference(*m["kd"][:2]) for (name, _), m in merged.items() if len(m["keys"]) > 1}
        out.append(r)
    return out


def key_difference(ka, kb) -> str:
    """What differs between two kernel descriptors' builds: their named compile-time arguments and defines (each side's own)."""

    parts = []
    for what, get in (("named", lambda kd: {tuple(map(str, v)) for v in kd.named_compile_time_args}),
                      ("defines", lambda kd: {tuple(map(str, v)) for v in kd.defines}),
                      ("positional", lambda kd: set(enumerate(int(v) for v in kd.compile_time_args)))):
        a, b = get(ka), get(kb)
        if a != b:
            parts.append(f"{what}: GDN {sorted(a - b)} QSA {sorted(b - a)}")
    return "; ".join(parts) or "the configuration"


def one_program_mock(rig: rpq.Rig, side: GdnSide, a, gdn_launch: tuple, qsa_launch: tuple, binaries, rings: dict,
                     lead_launch: tuple | None = None) -> bool:
    """--one-program on the mock: the launches made one program (rows_program/one.py; with --lead the lead launch too), each
    kind built and allocated, its buffers against the room and its kernel-config ring; one line of what the merge did; the
    program cache's entries after each kind's launch."""

    R = rig.R
    names = LEAD_KINDS if lead_launch is not None else rone.KINDS
    meshes, chips_ = rone.merge_all([gdn_launch[0], qsa_launch[0], *([lead_launch[0]] if lead_launch is not None else [])], names)
    s = chips_[0][1]
    print(f"{TAG} one program at {R} rows ({', '.join(names)}): every chip's programs hash the same and keep each core's argument "
          f"counts; shared {len(s['shared'])} kernels, "
          + ", ".join(f"idle in the {k} launch {', '.join(v) or 'none'}" for k, v in s["idle"].items())
          + f" (wrapped: {', '.join(s['wrapped'])}); {s['buffers']} buffers ({s['shared buffers']} shared), {s['semaphores']} semaphore "
          f"descriptors", flush=True)
    entries = getattr(rig.mesh, "num_program_cache_entries", None)
    counts = [entries() if entries else None]
    order = [("GDN", lambda: launch(rig, side.layer, meshes[0], gdn_launch[1], a.timeout, f"layer {side.layer} at {R} rows, one program"))]
    if lead_launch is not None:
        order.insert(0, ("lead", lambda: launch_lead(rig, side.layer, meshes[2], lead_launch[1], a.timeout, f"layer {side.layer}'s lead at {R} rows, one program")))
    order += [("QSA", lambda: run(rig, meshes[1], qsa_launch[1], a.timeout, f"layer {rig.layer} at {R} rows, one program")),
              ("second GDN", lambda: launch(rig, side.layer, meshes[0], gdn_launch[1], a.timeout, f"layer {side.layer} at {R} rows, one program again"))]
    for _, go in order:
        go()
        counts.append(entries() if entries else None)
    if entries:
        same = len(set(counts[1:])) == 1
        print(f"{TAG} one program at {R} rows: the program cache's entries {counts[0]} before, then "
              + ", ".join(f"{c} after the {name} launch" for (name, _), c in zip(order, counts[1:])) + ": "
              + ("one cached program for every kind" if same else "NOT ONE CACHED PROGRAM"), flush=True)
        if not same:
            return False
    fits = room(rig, side, {"cbs": list(chips_[0][0][0].cbs)}, f"one program at {R} rows")
    fits &= glp.ring_report(binaries, f"P_R as one program at {R} rows", [c[0][0] for c in chips_], rings)
    return fits


def mock(rig: rpq.Rig, side: GdnSide, inp, a, P: int, build) -> int:
    R, rows, step = rig.R, rig.rows, rig.step
    clear_kernels()
    state = side.state()
    older, newest = side.slots(inp, 2 * R)
    route2, out1, p = side.route_inputs(inp, 0), side.fresh_one(), side.proj_one(inp, 0)
    rig.route_layout(p1=True)
    prog, ts, _ = side.one_row(p, older, newest[0], state, out1, route2)
    launch(rig, side.layer, prog, ts, a.timeout, f"layer {side.layer} alone")
    blk = route2[3]
    prog = rows.one_program(0, P, rig.cache, rig.keys, blk)
    run(rig, prog, [blk, rig.cache, rig.keys, step.strips[rig.layer]["tensor"], step.cos, step.sin, step.wstore, step.zeros, step.position_tensor,
                    step.out], a.timeout, f"layer {rig.layer}'s QSA alone")
    route3 = route3_inputs(rig, 0)
    prog, ts = rig.ref_route(route3)
    run(rig, prog, ts, a.timeout, f"layer {rig.layer}'s route alone")
    print(f"{TAG} mock: the three one-row launches compiled and allocated", flush=True)
    binaries, rings, fits = glp.Binaries(), {}, True  # after the one-row launches: P_R's binaries are the directories its launches add
    side.older = older
    proj = side.proj_tile(inp, 0)
    prefix, gated = side.fresh_rows()
    routes2 = []
    for r in range(R):
        inj, rin, rout, block = side.route_inputs(inp, r)
        ttnn.deallocate(block)
        routes2.append((inj, rin, rout, RowOf(rig.block_rows, r)))
    rig.route_layout(p1=False)
    rep = {}
    prog, ts, _ = side.rows_launch(proj, None, state, prefix, gated, routes2, report=rep)
    gdn_launch = (prog, ts)
    fits &= room(rig, side, rep, f"layer {side.layer} at {R} rows")
    launch(rig, side.layer, prog, ts, a.timeout, f"layer {side.layer} at {R} rows")
    fits &= glp.ring_report(binaries, f"P_R's GDN launch at {R} rows", rep["programs"], rings)
    print(f"{TAG} buffers, P_R's GDN launch: indices a core kind {cb_indices(rig, side, rep)}", flush=True)
    gdn_programs = rep["programs"]
    lead = None
    if a.lead:  # the lead launch at R rows on the GDN launch's route hub block, and the GDN launch chained after it
        rins = lead_rins(rig, inp, 0)
        rep = {}
        lprog, lts = side.lead_launch((proj, None, state, prefix, gated), rins, [RowOf(rig.block_rows, r) for r in range(R)], report=rep)
        lead = (lprog, lts)
        fits &= room(rig, side, rep, f"layer {side.layer}'s lead at {R} rows")
        launch_lead(rig, side.layer, lprog, lts, a.timeout, f"layer {side.layer}'s lead at {R} rows")
        fits &= glp.ring_report(binaries, f"P_R's lead launch at {R} rows", [pd for _, pd in list(lprog)], rings)
        qkv = qkv_rows(rig.one.proj, R)  # the commit's q|k|v rows, as a pass takes them
        rep = {}
        chained = chained_routes(rig, R)
        prog, ts, _ = side.rows_launch(rig.one.proj, None, state, prefix, gated, chained, report=rep)
        gdn_launch = (prog, ts)
        fits &= room(rig, side, rep, f"layer {side.layer} at {R} rows after its lead")
        launch(rig, side.layer, prog, ts, a.timeout, f"layer {side.layer} at {R} rows after its lead")
        print(f"{TAG} mock: the lead launch at {R} rows and the GDN launch chained after it compiled and allocated", flush=True)
    routes3 = [route3_inputs(rig, r) for r in range(R)]
    share_hub(rig, side, a)
    rep = {}
    prog, ts = rig.rows_launch(build, P, routes3, rep)
    qsa_launch = (prog, ts)
    fits &= room(rig, side, rep, f"layer {rig.layer} at {R} rows")
    run(rig, prog, ts, a.timeout, f"layer {rig.layer}'s {build.name} at {R} rows")
    fits &= glp.ring_report(binaries, f"P_R's QSA launch ({build.name}) at {R} rows", rep["programs"], rings)
    print(f"{TAG} buffers, P_R's QSA launch: indices a core kind {cb_indices(rig, side, rep)}", flush=True)
    one = union_ring(binaries, gdn_programs, rep["programs"])
    c = max(range(len(one)), key=lambda k: one[k]["total"])
    rings["one program"] = {**one[c], "chips": [r["total"] for r in one]}
    print(f"{TAG} ring, one program for both launches at {R} rows (each kernel the larger of its two; not built): chip {c}, the largest: "
          f"{glp.config_ring.line(one[c])}; binaries that differ between the launches: {', '.join(one[c]['differ']) or 'none'}", flush=True)
    for name, why in one[c]["why"].items():
        print(f"{TAG} ring, one program: {name} differs in {why}", flush=True)
    rings["one program"].pop("why", None)
    if a.one_program:
        fits &= one_program_mock(rig, side, a, gdn_launch, qsa_launch, binaries, rings, lead)
    state_next = gdn_commit(side, prefix, qkv if a.lead else proj, newest, 0)
    qsa_commit(rig, a, f"layer {rig.layer}'s commit")
    print(f"{TAG} mock: P_R's two launches and the commit compiled and allocated; the GDN commit's state {list(state_next.shape)}, "
          f"its conv slots {list(newest[0].shape)} ({newest[0].layout}), the history's {list(older[0].shape)} ({older[0].layout})", flush=True)
    if list(state_next.shape) != list(state.shape) or list(newest[0].shape) != list(older[0].shape):
        print(f"{TAG} mock: the GDN commit's tensors are not the shapes the launches read", flush=True)
        return 4
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "rows_program_pair_mock.json").write_text(json.dumps({"rows": R, "rings": rings}, indent=1, default=str))
    if not fits:
        print(f"{TAG} mock: a launch does not fit (the L1 or ring lines above)", flush=True)
        return 4
    print(f"{TAG} mock: built", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=0, help="the first of the 2 R consecutive captured tokens")
    ap.add_argument("--history", action="store_true", help="the conv history: the three tokens before the first's projections")
    ap.add_argument("--gdn-layer", type=int, default=2)
    ap.add_argument("--layer", type=int, default=3, help="the QSA layer after the GDN layer")
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--residue", type=int, default=0)
    ap.add_argument("--capture", default="", help=f"layer 3 from a captured 8K cache (e.g. {qrp.CAPTURE})")
    ap.add_argument("--captures", default=osh.CAPTURES)
    ap.add_argument("--build", default="kept", help="P_R's QSA launch: a rows_program_qsa_probe build (default kept)")
    ap.add_argument("--route", default=rpq.KEPT_ROUTE, help="the route's switches at R rows, both launches (rows_program_qsa_probe --route)")
    ap.add_argument("--between", default="none", choices=("none", "host"), help="what the host writes between P_R's launches in a pass")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--one-program", action="store_true",
                    help="P_R's two launches as one program (rows_program/one.py; implies --one-hub)")
    ap.add_argument("--lead", action="store_true",
                    help="layer 2's lead launch at R rows before its GDN launch, which takes its projection and its hub inputs from it "
                         "(rows_program/lead_launch.py; implies --one-hub)")
    ap.add_argument("--one-hub", action="store_true",
                    help="P_R's QSA launch takes the GDN launch's route hub binary (its GO stride and gated accessor), as layer_route does")
    ap.add_argument("--fixed", default="bf8", choices=("bf8", "bf16"))
    ap.add_argument("--expert-fidelity", default="HiFi3", choices=("HiFi3", "HiFi4"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    a.one_hub |= a.one_program or a.lead
    R = a.rows
    if not 2 <= R <= 5:
        sys.exit("2 to 5 rows")
    if a.history and a.tokens < 3:
        sys.exit("--history takes the three tokens before the first: start at token 3 or later")
    if "," in a.build:
        sys.exit("--build: one build")
    toks = list(range(a.tokens, a.tokens + 2 * R))
    # rows_program_qsa_probe's Rig takes these
    a.tokens = toks
    names = [t for t in a.route.split(",") if t]
    a.tile8, a.one_rect = "tile" in names, "rect" in names
    rest = [t for t in names if t not in ("tile", "rect")]
    a.reduce = route_reduce.parse(",".join(rest)) if rest else 0
    if not (a.tile8 and a.reduce & route_reduce.ONE):
        sys.exit("--route: P_R's GDN launch takes the rows in one tile (tile) and P_1's restore needs RR_ONE (one)")
    (build,) = rpq.parse_builds(a.build, p1=bool(a.reduce & route_reduce.ONE))
    a.qhub_links, a.fabric_links, a.drop, a.switch = tuple(ql.QHUB_LINKS), tuple(rop.SPLIT_LINKS), (), "p1"
    rpg.QSA_FORM = "kept" if a.build == "kept" else "base"  # the GDN launch's union kernel takes the QSA launch's switches
    rpg.P1_RESTORE = build.p1
    gs.HEAD_EARLY = tuple(glp.SERVED_EARLY)
    bench.require_clone_ttnn()
    capacity = (a.context + 64 + 31) // 32 * 32
    P = a.context - 4 + a.residue
    mesh = osh.open_mesh()
    try:
        t0 = time.time()
        with two_layers(a.gdn_layer):
            rig = rpq.Rig(mesh, a, capacity)
        side = GdnSide(rig, a.gdn_layer, a)
        inp = glp.Inputs(a.gdn_layer, a.captures, toks, history=a.history)
        side.gdn_tensors(inp)
        if a.lead:
            rig.one.load_lead([a.gdn_layer])
        print(f"{TAG} layers {a.gdn_layer} (GDN) and {a.layer} (QSA), R {R}, two groups, tokens {toks}, P {P}; route hubs {rig.pl.hubs}, "
              f"fabric core {rig.pl.fab}, hub 2 {rig.hub2}, aggregators {rig.aggs}, {len(side.pr.heads)} head cores; the hub range at {rig.base}, "
              f"activation rows from {rig.act}, P_1's activation tensor at {rig.p1_act}; route: rows in one tile {'on' if a.tile8 else 'off'}, "
              f"ROUTE_REDUCE {a.reduce} ({route_reduce.describe(a.reduce)}), one rectangle {'on' if a.one_rect else 'off'}; GDN "
              f"{side.form.label()}, {side.opts.label()}; QSA build {build.name} (P_1's restore {'on' if build.p1 else 'off'}"
              f"{', the GDN launch route hub binary' if a.one_hub else ''}{', layer ' + str(a.gdn_layer) + "'s lead launch first" if a.lead else ''}{', every kind one program' if a.one_program else ''}); "
              f"between launches {a.between}; weights in {time.time() - t0:.0f} s", flush=True)
        if bench.MOCK:
            return mock(rig, side, inp, a, P, build)
        z = np.load(a.capture) if a.capture else None
        case = qrp.Case(P, 2 * R, capacity, np.random.default_rng(a.seed), z if (z is not None and a.context >= 8192) else None, a.layer)
        recs = {"P": P, "R": R, "tokens": toks, "build": vars(build), "between": a.between, "one_hub": a.one_hub, "one_program": a.one_program,
                "lead": a.lead, "captured": case.captured}
        a.lead_ref = None
        if a.lead:  # the lead's outputs first: the reference's layer 2 takes them as its inputs
            a.lead_ref = lead_prerun(rig, side, inp, case, a)
            take_lead(inp, a.lead_ref)
        refs, case.ref_cache, case.ref_keys = reference(rig, side, inp, case, a, a.lead_ref)
        stats = qrp.union_stats([x["lists"] for x in refs])
        print(f"{TAG} P {P}: kept blocks a row {stats['kept']}, their union {stats['union']}, overlap with the row before {stats['overlap_prev']}", flush=True)
        ok = a.lead_good if a.lead else True
        if a.lead:
            recs["lead accuracy"] = a.lead_accuracy
        for n in range(a.passes):
            good, rec = rows_pass(rig, side, inp, case, a, build, refs, n)
            ok &= good
            recs[f"pass {n}"] = rec
            if rec.get("fits") is False:
                print(f"{TAG} a launch at {R} rows does not fit beside this probe's L1 tensors; nothing launched", flush=True)
                return 4
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / "rows_program_pair_probe.json").write_text(json.dumps(recs, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        print(f"{TAG} {'PASS' if ok else 'FAIL'}", flush=True)
        return 0 if ok else 4
    finally:
        osh.close_mesh(mesh)


if __name__ == "__main__":
    sys.exit(main())
