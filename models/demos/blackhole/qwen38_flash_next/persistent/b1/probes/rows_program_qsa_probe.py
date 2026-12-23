"""Stage S5.2's chip probe (b1/ROWS_PROGRAM.md 5.6): one QSA layer inside the rows program P_R, bit for bit against R one-row
QSA and route launch pairs in sequence.

A case is a context, a first position P (the context minus 4 plus --residue) and R rows (--rows, one count a process).  Its
starting state is qsa_rows_probe's: the K|V cache rows before P, the block keys of the complete blocks and the layer's ring of raw
index keys, synthetic at the captured 8K context's scales or, with --capture, the captured 8K cache.  Row r's layer input is the
case's; its route inputs (the injection and the residual before the attention write) are captured token --tokens[r]'s
(captures-attn/layer<L>.npz).

  1. the reference, for r = 0 .. R - 1 in turn: the one-row QSA launch at P + r (qsa_rows.one_program: QsaStreamer and QsaHub
     with the position on the device), then the one-row route on CTRL reading that launch's output from DRAM (route_rows_probe's
     one-row build, with the layer's tail, its activation row in P_1's own tensor below the hub range, as oneshot keeps it).
     After each pair: its attention output, kept blocks and ring, the route's residual out, the tail's block and the next layer's
     projection row.  After the last: the whole cache and block-key tensor;
  2. P_R's QSA launch at R rows from the same state (rows_program/qsa_launch.py): row r's attention output, kept blocks (S's copy
     on a streamer, at two and three rows: from four rows the activation rows cover it, and hub 2's copy is in its PART buffer,
     which the partial sums reuse; there the attention output stands for them), residual out, block and projection row against
     reference pair r's; the whole cache and block-key tensor against the reference's; the layer's ring untouched;
  3. the commit, n = 1 .. R: the starting ring, then qsa_rows.commit_program with P and n read from device scalars and the raw keys
     from the RAW tensor: the ring against the one reference launch n - 1 left;
  4. --repeats N: step 2 N times (the first build);
  5. --alternate N: N rounds in this one process, each the R reference pairs and each build of --builds once (the order turns by
     one each round), every launch checked as in 1 and 2 and timed on every chip by its own clock: a build's launch from hub 2's
     start to the last route hub's last stamp, its attention (hub 2's start to its end), the route hubs' handoffs and steps; the
     pairs' attention and route hub times summed.  Each build's medians, and each build's paired difference from the first.
  6. --hunt p1,device: which words the switch misses, found on the chips (start_hunt).  p1: the leader is a launch at R rows of
     the first build with P_1's restore (from RowsAttention.reset), the follower the R pairs straight after it, and B the host's
     one-row reset (QsaStep.reset and CTRL's done words).  device: the leader is the R pairs (from the host's one-row reset), the
     follower the first build's launch at R rows straight after them, and B RowsAttention.reset.  B is the reset's writes,
     recorded instead of sent; A is read back after the leader over the same bytes.  Each trial runs the leader, writes B's bytes
     on the trial's sections and checks the follower against the references; the reduction leaves out what the follower does
     not need (by core kind, then layout field, an array field's slots together, then halves down to --hunt-grain bytes).  It
     prints each needed section with what the leader left there and what B has, and saves A and B (hunt-<direction>.npz in
     --out).  A trial whose follower would act on a stale word (STALE, exit 5) counts as wrong; a hang stops the run (exit 3).

A build is its switches joined by "+": base (none), agg (each row's selection sums and list merge on an aggregator: P_R's idle
cores, as the head kernel has no aggregator block yet), deep (qsa_rows' deep form), xg (each row's gated values exchanged as soon
as the row is gated), and qsa_rows' cuts: out (CUT_OUT: the hub's zeros back to back, and row r in one write of the whole row at
route hub r's ATTN, which the route hub takes with no copy), in (CUT_IN), ftrace (CUT_FTRACE), tile (CUT_ROWTILE: the streamers'
projections take the R rows in one tile, on the route's row-tile buffers), prep (CUT_PREP), heads (CUT_HEADS: the heads in one
tile, buffers 17 to 19), keys (CUT_KEYS), atomic (CUT_ATOMIC: the counts by atomic increments at the aggregators; needs agg),
stage (CUT_STAGE; needs heads and deep), keyed (CUT_KEYED), cands (CUT_CANDS; both need keys, cands also deep) and phased
(CUT_PHASED: the hub's fronts in two halves, the second during the selection; needs deep).  kept is the QSA lane's kept form,
1:1:1:1:1:4095 (deep, agg, xg and every cut but the diagnostics CUT_TTRACE and CUT_SERIAL).  p1off leaves out P_1's restore, which every build has when the
route has RR_ONE (b1/ROWS_PROGRAM.md 3.3: hub 0 zeroes CTRL's rankers' done words of today's layout and writes hub 2's scaler
tile, and each streamer writes back its one-row QSA words, at the launch's end).  The route's switches are --route's for every
build (default the route lane's kept build: the rows in one tile, x4, w2, h1, one, join, link, two and one rectangle).  --canary fills
every streamer's R activation rows and union with nonzero bytes before each launch at R rows, all but the GO and ready words
(zero), as the QSA block finds them after the route phase before it.

--switch says who writes each side's start state at the switches between the one-row pairs and P_R.  host: the host, as a
restore launch would (before every set of pairs QsaStep.reset and zeros in CTRL's five rankers' done words; before every launch
at R rows RowsAttention.reset, bounded to the hub range).  p1 (the default): after a P_R launch with P_1's restore the pairs
start from what it left, and the host still resets P_R's side.  device: neither, so each side starts from what the other left.
The rig's first pairs, as a pass's start, and the pairs after a p1off build always start from the host's writes.  The case's
starting state (the cache, block keys, rings and inputs) is written before every launch in every mode.

Before each launch at R rows it reads the words that cross a launch (the fabric core's handoff counts and done word, hub 2's
exchange counters, every streamer's QSA hold word, and on every route hub the rankers' done words, the MAILBOX words and the
exchange semaphores) and launches nothing if one is not zero: the launch would act on it.  The fabric core's and the route hubs'
words are zeroed once when the rig is built, as a pass's start would.  The other way, before every one-row launch it reads the
words that launch reads before writing them (plan.p1_words: CTRL's done words, MAILBOX words and exchange semaphores, the
streamers' GO word in P_1's activation tensor; before a QSA launch also hub 2's exchange index, counters and whole scaler tile and
the streamers' one-row GO word, zeros, unit row and ones tile) and launches nothing if one is not as P_1 leaves it.

Exit 0 all equal, 4 a difference, 3 a launch that did not come back (reset the board; a one-row launch's post-mortem reads CTRL's
words), 5 a word that crosses a launch was not as the next launch expects (the STALE lines; nothing launched, no reset needed).  On the mock cluster it builds every
program (the reference pair, each build at R rows, the commit) and allocates their buffers, reports each kernel's code size,
the buffers a core kind takes, the QSA words a core (QSA_RT_WORDS) and the kernel-config ring each build at R rows takes on a
chip (b1/config_ring.py: tt-metal's 70,656-byte kernel-config buffer, which the mock does not check; exit 4 if a chip's is
over), and runs nothing.

usage: rows_program_qsa_probe.py --rows 2 [--context 8192] [--residue 0] [--layer 3] [--capture PATH] [--tokens 0,1]
                                 [--builds base,kept] [--route tile,x4,w2,h1,one,join,link,two,rect] [--switch p1] [--repeats 1]
                                 [--alternate N] [--canary] [--hunt p1,device] [--hunt-grain 64] [--hunt-budget 300]
                                 [--qhub-links 1,0] [--fabric-links 0,1] [--drop fabric|route] [--out DIR] [--timeout 120]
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
from pathlib import Path

os.environ["QWEN38_QSA_POS"] = "device"  # the QsaStep keeps a position scalar of its own; every launch reads P from it
sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v]
import numpy as np  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import bench  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import qstep  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import plan  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import qsa_launch as ql  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import union as runion  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import gdn_rows_launch_probe as glp  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import qsa_rows_probe as qrp  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import route_rows_probe as rrp  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import start_hunt as sh  # noqa: E402

TAG = "PROBE"
STEMS = (runion.STEM, "route_hub_kernel", "route_fabric_kernel", "qsa_rows_hub_kernel", "qsa_rows_agg_kernel", "qsa_rows_commit_kernel",
         "qsa_one_streamer_kernel", "qsa_hub_kernel", "route_rows_kernel")
ELF_RISCS = ("ncrisc", "brisc", "trisc0", "trisc1", "trisc2")
REBASED = rop.hub_layout(True)
KEPT_ROUTE = "tile,x4,w2,h1,one,join,link,two,rect"  # the route lane's kept build (b1/REDUCE.md: K1+join+link+two+X+rect; group off)
ROUTE_STAMP_WORDS = 29  # a route hub's step stamps (words 0 .. 28; 29 to 31 are the waits')
QC_COMMON = (Path(qstep.__file__).parent / "kernels" / "qc_common.h").read_text()
QH_NC, QC_GO, QC_ZERO = (int(re.search(rf"constexpr uint32_t {n} = (\d+);", QC_COMMON).group(1)) for n in ("QH_NC", "QC_GO", "QC_ZERO"))
_ONES = np.zeros((4, 16, 16), np.float32)
_ONES[:, 0] = 1.0
_UNIT = np.zeros(32, np.float32)
_UNIT[0] = 1.0
P1_SCALER = qstep.bf16_bytes(_ONES.reshape(-1)) + bytes(2048)  # hub 2's one-row scaler tile, as QsaStep.reset writes it
# the one-row QSA streamer words P_1 reads before it writes them, as QsaStep.reset leaves them (name, offset, bytes)
P1_QC_WORDS = (("GO", QC_GO, bytes(4)), ("zeros", QC_ZERO, bytes(64)), ("unit row", qstep.QC["Q"] + 48 * 64, qstep.bf16_bytes(_UNIT)),
               ("ones tile", qstep.QC["ONES"], qstep.bf16_bytes(np.ones(1024, np.float32))))
P1_QC_END = max(lo + len(want) for _, lo, want in P1_QC_WORDS)


def bits(a) -> np.ndarray:
    """An array's elements as raw unsigned integers of their own width (bit-for-bit comparisons)."""

    if isinstance(a, torch.Tensor):
        a = a.view(torch.int16).numpy() if a.dtype == torch.bfloat16 else a.numpy()
    a = np.ascontiguousarray(a)
    return a.view({1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[a.dtype.itemsize])


def differing(got, want) -> int:
    got, want = bits(got), bits(want)
    return int(np.count_nonzero(got != want)) if got.shape == want.shape else -1


def per_chip(t) -> list:
    return [ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)]


class Build(types.SimpleNamespace):
    """A build at R rows: its name, agg (the aggregators on P_R's idle cores), deep, xg, cuts (qsa_rows' CUT_* word) and p1 (P_1's
    restore at the launch's end)."""


CUT_TOKENS = {"out": qr.CUT_OUT, "in": qr.CUT_IN, "ftrace": qr.CUT_FTRACE, "tile": qr.CUT_ROWTILE, "prep": qr.CUT_PREP, "heads": qr.CUT_HEADS,
              "keys": qr.CUT_KEYS, "atomic": qr.CUT_ATOMIC, "stage": qr.CUT_STAGE, "keyed": qr.CUT_KEYED, "cands": qr.CUT_CANDS,
              "phased": qr.CUT_PHASED}
# the QSA lane's kept form, 1:1:1:1:1:4095 (split 1, deep, agg, xg, union, every cut but the diagnostics CUT_TTRACE and CUT_SERIAL)
KEPT = {"deep", "agg", "xg", *CUT_TOKENS}


def parse_builds(text: str, p1: bool = True) -> list[Build]:
    """``p1``: P_1's restore is on in every build (the route has RR_ONE) unless the build says p1off."""

    out = []
    for name in text.split(","):
        toks = set(name.split("+")) - {"base", ""}
        if "kept" in toks:
            toks = (toks - {"kept"}) | KEPT
        if toks - {"agg", "deep", "xg", "p1off", *CUT_TOKENS}:
            raise SystemExit(f"build {name}: tokens are base, kept, agg, deep, xg, p1off and the cuts {', '.join(CUT_TOKENS)}")
        cuts = sum(bit for tok, bit in CUT_TOKENS.items() if tok in toks)
        try:
            qr.check_cuts(cuts, "deep" in toks, "agg" in toks)
        except ValueError as error:
            raise SystemExit(f"build {name}: {error}") from None
        out.append(Build(name=name, agg="agg" in toks, deep="deep" in toks, xg="xg" in toks, cuts=cuts, p1=p1 and "p1off" not in toks))
    return out


class Rig:
    """The mesh's tensors: the route's (OneShot, the layer and its tail), the QSA layer's (QsaStep, RowsAttention), P_R's hub
    range over every core, and the rows' inputs."""

    def __init__(self, mesh, a, capacity: int):
        R, layer = a.rows, a.layer
        self.mesh, self.R, self.layer, self.capacity = mesh, R, layer, capacity
        one = self.one = osh.OneShot(mesh, [layer], {"fixed": a.fixed, "w_fidelity": a.expert_fidelity}, tail=[layer], defer=True)
        one.load()
        kind = one.t[layer]["kind"]
        if not one.t[layer]["tail"] or kind[2]:
            raise RuntimeError(f"layer {layer}: a QSA layer's route with the tail and no output projection (kind {kind})")
        # the next layer's projection row (the tail's writer takes its accessor in every build): a whole tile of rows, so that the
        # R rows the tail writes at R rows can be read back
        one.proj = ttnn.from_torch(torch.zeros((1, 1, 32, osh.PROJ_WIDTH), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                   device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        geo = self.geo = one.geo
        self.hub2 = qstep.second_hub(geo)
        self.pl = rop.placement(geo, R, [self.hub2], split=rop.ROWS_SPLIT)
        self.aggs = list(self.pl.idle[:R])
        if len(self.aggs) < R:
            raise RuntimeError(f"{R} aggregators need {R} idle cores beside the head cores, the hubs and the fabric core; {len(self.pl.idle)} are left")
        # P_R's hub range: one tensor over every core at the hubs' lockstep address
        ttnn.deallocate(one.hub_t)
        ttnn.deallocate(one.act_t)
        self.hub_t = rop.hub_range(mesh, geo, osh.HUB_BYTES)
        self.base = self.hub_t.buffer_address()
        one.hub_t = one.act_t = self.hub_t
        one.hub = self.base
        one.act = self.act = self.base + plan.act_rows(R)[0]  # the R activation rows and the union at the span's top
        # P_1's activation region: its own tensor on the streamers below the hub range, where oneshot keeps it.  The reference pairs'
        # route takes its row there (``route_layout``): a row in the hub range would land on hub 2's one-row QSA region too, since
        # the route's rectangles cover the grid, and change what the next pair's QSA launch reads
        self.p1_act_t = fl.sharded_l1(mesh, geo.streamers, fl.ACT_BYTES)
        self.p1_act = self.p1_act_t.buffer_address()
        one.sems = [ttnn.create_global_semaphore(mesh, bench.crs(self.pl.hubs), 0) for _ in range(2)]
        if not bench.MOCK:  # the fabric core's counts, done word and descriptors, and the route hubs' words, from zero, once (a pass's start)
            for d in geo.device_ids:
                qstep.write(d, geo.noc[tuple(self.pl.fab)], self.base + plan.RF["RF_BASE"], bytes(plan.RF["RF_SLOTS"] - plan.RF["RF_BASE"]))
                for h in self.pl.hubs:
                    for _, address in hub_words(self.base):
                        qstep.write(d, geo.noc[h], address, bytes(4))
        if not bench.MOCK:  # every route hub's constants (ONES and MASK, at the same offsets in both layouts)
            ones = np.zeros((4, 16, 16), np.float32)
            ones[:, 0] = 1.0
            mask = np.zeros(1024, np.float32)
            mask[:640] = 1.0
            bf = lambda v: torch.from_numpy(np.ascontiguousarray(v)).bfloat16().view(torch.int16).numpy().tobytes()
            for d in geo.device_ids:
                for hub in self.pl.hubs:
                    for off, data in ((osh.HUB["ONES_OFF"], bf(ones)), (osh.HUB["MASK_OFF"], mask.tobytes())):
                        for k in range(0, len(data), 4096):
                            ttnn.cluster.write_to_core(d, *geo.noc[hub], self.base + off + k, data[k : k + 4096])
        self.payload = int(ttnn.get_tt_fabric_max_payload_size_bytes()) // 64 * 64
        # the QSA layer, its hub on hub 2 in the same range
        self.cos, self.sin = qstep.rope_tables(mesh, capacity)
        self.step = qstep.QsaStep(mesh, geo, self.base, qr.U["RANGE"], [layer], a.fixed, self.cos, self.sin)
        self.rows = qr.RowsAttention(self.step)
        self.qgeo = self.step.geo
        if list(map(tuple, self.qgeo.streamers)) != list(map(tuple, geo.streamers)):
            raise RuntimeError("the QSA block's streamers are not the route's, in the same order")
        host_kv = np.zeros((fl.RING, 1, capacity, 512), np.uint16)
        self.cache = ttnn.from_torch(qrp.as_bf16(host_kv), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                     mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
        self.keys = ttnn.from_torch(qrp.as_bf16(np.zeros((1, 1, capacity // 4, 128), np.uint16)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        self.block1 = osh.upload_sharded(mesh, torch.zeros((1, 1, 1, 2560)))
        self.block_rows = osh.upload_sharded(mesh, torch.zeros((1, 1, R, 2560)))
        self.out_rows = osh.upload_sharded(mesh, torch.zeros((1, 1, R, 2560)))
        self.caps_src = np.load(f"{a.captures}/layer{layer}.npz")
        self.toks = a.tokens
        self.route_kw = dict(tile8=a.tile8, reduce=a.reduce, links=a.fabric_links, qlinks=a.qhub_links, drop=a.drop,
                             v_hub=(self.hub_t, rop.V_HUB_OFFSET), one_rect=a.one_rect)
        self.switch = a.switch
        self.p1_ok = False  # the last launch left P_1's words as P_1 expects them (a P_R launch with P_1's restore)
        self.shown = set()  # the builds whose fabric connections were printed
        self.caps = {}  # build name -> QSA_RT_WORDS (the QSA block's words a streamer RISC, its own binary's)

    # ---- the rows' inputs and state
    def route_inputs(self, r: int):
        """Row r's route tensors: the injection and the residual before the attention write (captured token toks[r]), and zero
        outputs (the residual out, the tail's block)."""

        tok, z = self.toks[r], self.caps_src
        return (osh.upload_replicated(self.mesh, torch.from_numpy(z["attn_injection"][tok].copy()).reshape(1, 1, 1, 4)),
                osh.upload_sharded(self.mesh, torch.from_numpy(z["attn_residual"][tok].copy()).reshape(1, 4, 1, 2560)),
                osh.upload_sharded(self.mesh, torch.zeros((1, 4, 1, 2560))), osh.upload_sharded(self.mesh, torch.zeros((1, 1, 1, 2560))))

    def load(self, case):
        host = ttnn.from_torch(qrp.as_bf16(case.kv_bits.reshape(fl.RING, 1, self.capacity, 512)), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                               mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))
        ttnn.copy_host_to_device_tensor(host, self.cache)
        host = ttnn.from_torch(qrp.as_bf16(case.key_bits.reshape(1, 1, -1, 128)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
        ttnn.copy_host_to_device_tensor(host, self.keys)

    def put(self, tensor, rows: np.ndarray):
        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE

        host = ttnn.from_torch(torch.from_numpy(rows.reshape(1, 1, -1, 2560)).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=MESH_SHAPE, dims=(None, 3)))
        ttnn.copy_host_to_device_tensor(host, tensor)

    def zero_proj(self):
        host = ttnn.from_torch(torch.zeros((1, 1, 32, osh.PROJ_WIDTH), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
        ttnn.copy_host_to_device_tensor(host, self.one.proj)

    def proj_rows(self, n: int) -> np.ndarray:
        """[chips, n, PROJ_WIDTH] bf16 bits: the projection tensor's first n rows a chip."""

        return np.stack([bits(x[0, 0, :n]) for x in per_chip(self.one.proj)])

    def cache_bits(self) -> np.ndarray:
        return np.stack([ttnn.to_torch(t).view(torch.int16).numpy().reshape(self.capacity, 512) for t in ttnn.get_device_tensors(self.cache)]).view(np.uint16)

    def key_bits(self) -> np.ndarray:
        return np.stack([ttnn.to_torch(t).view(torch.int16).numpy().reshape(-1, 128) for t in ttnn.get_device_tensors(self.keys)]).view(np.uint16)

    def reset_rows(self, canary: bool = False, full: bool = True, *, writer=None):
        """Hub 2's and the streamers' QSA state before a launch at R rows, in the rows program's layout: with ``full``,
        RowsAttention.reset's, bounded to the hub range (hub 2's whole range, its windows' scaler tiles, the fabric semaphores; S at
        the span on the streamers and P_R's aggregator cores); without it (--switch device) nothing, so the launch starts from what
        the one-row launches before it left.  ``canary``: then every streamer's R activation rows and union filled with nonzero
        bytes but the GO and ready words, as the route phase before leaves them (it resets its GO words at its end), so the launch
        must not depend on zeros there that it does not write."""

        if bench.MOCK:
            return
        emit = writer or qstep.write
        if not full:
            if canary:
                for d in self.qgeo.device_ids:
                    for core in self.qgeo.streamers:
                        lo, hi = plan.act_rows(self.R)
                        emit(d, self.qgeo.noc[core], self.base + lo, b"\xa5" * (hi - lo))
                        for w in ql.zero_words(self.act, self.R):
                            emit(d, self.qgeo.noc[core], w, bytes(4))
            return
        geo, base, S = self.qgeo, self.base, qr.S
        ones = np.zeros((4, 16, 16), np.float32)
        ones[:, 0] = 1.0
        scaler = qstep.bf16_bytes(ones.reshape(-1)) + bytes(2048)
        unit = np.zeros(32, np.float32)
        unit[0] = 1.0
        sreg = base + qr.U["SPAN"]
        for d in geo.device_ids:
            emit(d, geo.ctrl_noc, base, bytes(qr.U["RANGE"]))
            for r in range(qr.R_MAX):
                emit(d, geo.ctrl_noc, base + qr.window(r, True) + qstep.QH["ONES"], scaler)
            for address in self.step.sem_addrs:
                emit(d, geo.ctrl_noc, address, bytes(4))
            for core in list(geo.streamers) + self.aggs:
                emit(d, geo.noc[core], sreg, bytes(S["REGION"]))
                emit(d, geo.noc[core], sreg + S["ONES"], qstep.bf16_bytes(np.ones(1024, np.float32)))
                for r in range(qr.R_MAX):
                    emit(d, geo.noc[core], sreg + S["Q"] + r * S["Q_ROW"] + 48 * 64, qstep.bf16_bytes(unit))
                if canary and core in geo.streamers:
                    lo, hi = plan.act_rows(self.R)
                    emit(d, geo.noc[core], base + lo, b"\xa5" * (hi - lo))
                    for w in ql.zero_words(self.act, self.R):
                        emit(d, geo.noc[core], w, bytes(4))

    # ---- the launches
    def ref_attention(self, P: int):
        prog = self.rows.one_program(0, P, self.cache, self.keys, self.block1)
        st = self.step
        return prog, [self.block1, self.cache, self.keys, st.strips[self.layer]["tensor"], st.cos, st.sin, st.wstore, st.zeros, st.position_tensor, st.out]

    def route_layout(self, p1: bool):
        """The route's activation region for the next build: P_1's tensor (a reference pair) or P_R's rows at the span's top."""

        one = self.one
        one.act, one.act_t = (self.p1_act, self.p1_act_t) if p1 else (self.act, self.hub_t)

    def ref_route(self, route):
        """The one-row route on CTRL reading the QSA launch's output (step.out) from DRAM: route_rows_probe's one-row build, its
        activation row in P_1's tensor."""

        self.route_layout(p1=True)
        self.one.block = route[3]
        shim = types.SimpleNamespace(one=self.one, geo=self.geo, layer=self.layer, tile8=False, reduce=0, stamps=0, hubs=[tuple(self.geo.ctrl)],
                                     fab=None, union=0)
        prog = rrp.Probe.program(shim, [(self.step.out, *route[:3])])
        return prog, [self.step.out, *route]

    def rows_launch(self, build: Build, P: int, routes: list, report: dict | None = None):
        """P_R's QSA launch at R rows (qsa_launch) and its tensors."""

        one, R = self.one, self.R
        self.route_layout(p1=False)
        parts = []
        for inj, rin, rout, block in routes:
            one.block = block
            parts.append(one.pieces(self.layer, self.out_rows, inj, rin, rout, ids=runion.ROUTE_IDS, force_ring=True, input_sem=rop.ids().handoff,
                                    input_count=1, uniform="all"))
        qs = ql.build_qsa(self.rows, 0, R, P, self.cache, self.keys, self.block_rows, self.out_rows, geo=self.geo, hubs=self.pl.hubs,
                          hub_base=self.base, act=self.act, aggs=self.aggs if build.agg else (), deep=build.deep, xg=build.xg, cuts=build.cuts)
        caps = self.caps.setdefault(build.name, ql.qsa_caps([s["rt"] for s in qs.stream]))
        report = {} if report is None else report
        p1 = (self.base, tuple(self.geo.noc[tuple(self.hub2)])) if build.p1 else None
        prog = ql.program(qs, parts, geo=self.geo, hubs=self.pl.hubs, fab=self.pl.fab, payload=self.payload, caps=caps, deep=build.deep,
                          p1=p1, report=report, **self.route_kw)
        if build.name not in self.shown:  # every connection of the launch, on the chips the routers they resolve to
            self.shown.add(build.name)
            for line in ql.fabric_rows(report["fabric"]):
                print(f"{TAG} fabric {build.name}: {line}", flush=True)
        t = one.t[self.layer]
        ts = [t["f"], t["gamma"], t["w"], self.hub_t, one.proj] + self.rows.tensors(0, self.cache, self.keys, self.block_rows, self.out_rows, union=True)
        return prog, ts + [x for rt in routes for x in rt]

    def run(self, prog, ts, timeout: float, what: str, p1: bool = False) -> float:
        """One launch under the watchdog; a launch that does not come back gets the post-mortem of its kind (``p1``: a one-row
        launch, P_1's words; else P_R's)."""

        t0 = time.perf_counter()
        qrp.guarded(self.mesh, lambda: ttnn.generic_op(ts, prog), timeout, what, lambda: (p1_post_mortem if p1 else post_mortem)(self))
        return time.perf_counter() - t0

    # ---- views
    def lists_intact(self, R: int) -> bool:
        """S's LISTS on a streamer outlive a launch at R rows when the R rows' lists (rank c's row r at c R_MAX + r) lie below the
        activation rows and no zeroed GO word falls in one: at two and three rows.  From four rows the activation rows cover them."""

        lo = qr.U["SPAN"] + qr.S["LISTS"]
        used = [(lo + (c * qr.R_MAX + r) * qr.LIST, lo + (c * qr.R_MAX + r + 1) * qr.LIST) for c in range(qr.RANKS) for r in range(R)]
        zeros = [w - self.base for w in ql.zero_words(self.act, R)]
        return all(b <= plan.act_rows(R)[0] for _, b in used) and not any(a <= z < b for a, b in used for z in zeros)

    def s_lists(self, R: int) -> list[np.ndarray]:
        """After a launch at R rows: each row's kept blocks, sorted, from S's LISTS on chip 0's first streamer (the four chips' lists
        as hub 2 multicast them).  Hub 2's own copy (XI) is in its PART buffer, which the attention's partial sums then reuse."""

        d, core = self.geo.device_ids[0], self.geo.streamers[0]
        raw = np.frombuffer(qstep.read(d, self.geo.noc[core], self.base + qr.U["SPAN"] + qr.S["LISTS"], qr.RANKS * qr.R_MAX * qr.LIST), np.uint16)
        raw = raw.reshape(qr.RANKS, qr.R_MAX, qr.LIST // 2)
        return [np.sort(np.concatenate([raw[c, r, 1 : 1 + int(raw[c, r, 0])].astype(np.int64) for c in range(qr.RANKS)])) for r in range(R)]

    def go_words(self, R: int) -> list[int]:
        """After a launch: the R rows' GO words and the ready word on every streamer of every chip, their distinct values."""

        vals = set()
        for d in self.geo.device_ids:
            for core in self.geo.streamers:
                for w in ql.zero_words(self.act, R):
                    vals.add(int(np.frombuffer(qstep.read(d, self.geo.noc[core], w, 4), np.uint32)[0]))
        return sorted(vals)


def u32(d: int, noc, addr: int, n: int = 1) -> np.ndarray:
    return np.frombuffer(qstep.read(d, noc, addr, 4 * n), np.uint32)


def hub_words(base: int) -> list[tuple[str, int]]:
    """A route hub's L1 words that a launch at R rows reads before it writes them, as (name, address): the five rankers' done
    words of the rebased layout (BRISC waits for them after the logits) and the two MAILBOX words.  Its end clears them."""

    out = [(f"ranker {q}'s done word", base + REBASED["TOP_OFF"] + 128 * q + 124) for q in range(plan.RANK_PARTS)]
    return out + [(name, base + off) for name, off in plan.MAILBOX_WORDS]


def crossing_words(rig: Rig) -> list[str]:
    """The words that cross a launch and must be zero before one at R rows, those that are not: the fabric core's handoff counts
    and done word (route_rows RF_COUNT .. RF_DONE: it acts on a count it finds), hub 2's two exchange counters (its first
    exchange waits for a count from zero), every streamer's QSA hold word (the last row's GO: the hold would pass at once), and
    on every route hub the five rankers' done words of the rebased layout, its two MAILBOX words and the route's two exchange
    semaphores (as P_1's route hub reads its own, ``ctrl_words``)."""

    out, RF = [], plan.RF
    fab = rig.geo.noc[tuple(rig.pl.fab)]
    hold = ql.last_go(rig.act + rig.R * fl.ACT_BYTES)
    words = hub_words(rig.base) + [(f"exchange semaphore {i}", int(ttnn.get_global_semaphore_address(s))) for i, s in enumerate(rig.one.sems)]
    for d in rig.geo.device_ids:
        for h in rig.pl.hubs:
            bad = [f"{name} {v:#x}" for name, a in words if (v := int(u32(d, rig.geo.noc[h], a)[0]))]
            if bad:
                out.append(f"chip {d} route hub {tuple(h)}: " + "; ".join(bad))
        counts = u32(d, fab, rig.base + RF["RF_COUNT"], RF["RF_MAX_ROWS"])
        done = int(u32(d, fab, rig.base + RF["RF_DONE"])[0])
        if counts.any() or done:
            out.append(f"chip {d} fabric core {tuple(rig.pl.fab)}: handoff counts {counts.tolist()}, done word {done}")
        xs = [int(u32(d, rig.qgeo.ctrl_noc, a)[0]) for a in rig.step.sem_addrs]
        if any(xs):
            out.append(f"chip {d} hub 2: exchange counters {xs}")
        bad = [(tuple(c), int(v)) for c in rig.geo.streamers if (v := u32(d, rig.geo.noc[c], hold)[0])]
        if bad:
            out.append(f"chip {d}: the QSA hold word {hold:#x} set on {len(bad)} streamers, e.g. {bad[:3]}")
    return out


def stale_guard(rig: Rig):
    """Before a launch at R rows (chips): exit 5 if a word that crosses a launch is not zero (crossing_words)."""

    if bench.MOCK:
        return
    stale = crossing_words(rig)
    for line in stale:
        print(f"{TAG} STALE {line}", flush=True)
    if stale:
        print(f"{TAG} a word that crosses a launch was not zero; nothing launched (exit 5)", flush=True)
        sys.exit(5)


def ctrl_words(rig: Rig) -> list[tuple[str, int]]:
    """CTRL's words a one-row route reads before it writes them (plan.p1_words), as (name, address): the five rankers' done words
    at today's TOP_OFF, NCRISC's exchange index and the ranking turn; then the route's two exchange semaphores."""

    out = [(w.name, rig.base + w.start) for w in plan.p1_words() if w.roles == ("hub0",)]
    return out + [(f"CTRL: the route's exchange semaphore {i}", int(ttnn.get_global_semaphore_address(s))) for i, s in enumerate(rig.one.sems)]


def restore_ctrl(rig: Rig):
    """The host's side of the switch on CTRL (--switch host, or after a build without P_1's restore): zero the words of P_1's
    route that P_R's broadcast span covers (plan.p1_words, keeper "end"): the five rankers' done words.  QsaStep.reset does
    hub 2's and the streamers' part."""

    if bench.MOCK:
        return
    words_ = [w for w in plan.p1_words() if w.roles == ("hub0",) and w.keeper == "end"]
    if len(words_) != plan.RANK_PARTS:
        raise RuntimeError(f"restore_ctrl: {len(words_)} of CTRL's words to zero, not the {plan.RANK_PARTS} done words")
    for d in rig.geo.device_ids:
        for w in words_:
            qstep.write(d, rig.geo.ctrl_noc, rig.base + w.start, bytes(w.end - w.start))


def p1_stale(rig: Rig, qsa: bool) -> list[str]:
    """Before a one-row launch: the words it reads before it writes them that do not hold what it expects.  Every one-row launch:
    CTRL's (``ctrl_words``, zero) and the GO slot of P_1's activation tensor on every core of the route's rectangles (zero; its
    tensor is uploaded on the streamers alone, OneShot's start write covers the rest).  ``qsa`` (a one-row QSA launch):
    hub 2's NCRISC exchange index and exchange counters (zero), its whole scaler tile and its nine slots' padding (zero: the
    bytes ``plan.p1_slot_rows`` leaves out; the rows it names hold the last one-row launch's vectors, and the next writes them
    before it reads them), and every
    streamer's one-row GO word and zeros (zero), unit row and ones tile (QsaStep.reset's)."""

    out, base = [], rig.base
    for d in rig.geo.device_ids:
        bad = [f"{name} {v:#x}" for name, a in ctrl_words(rig) if (v := int(u32(d, rig.geo.ctrl_noc, a)[0]))]
        if bad:
            out.append(f"chip {d} " + "; ".join(bad))
        go = [(tuple(c), hex(int(v[0])), int(np.count_nonzero(v))) for c in osh.rect_cores(rig.geo)
              if (v := u32(d, rig.geo.noc[c], rig.p1_act + plan.ACT_GO, (plan.ACT_BYTES - plan.ACT_GO) // 4)).any()]
        if go:
            out.append(f"chip {d}: P_1's GO slot not zero on {len(go)} cores (core, GO, words not zero), e.g. {go[:3]}")
        if not qsa:
            continue
        hub = [int(u32(d, rig.qgeo.ctrl_noc, base + QH_NC)[0])] + [int(u32(d, rig.qgeo.ctrl_noc, a)[0]) for a in rig.step.sem_addrs]
        scaler = qstep.read(d, rig.qgeo.ctrl_noc, base + qstep.QH["ONES"], len(P1_SCALER))
        if any(hub) or scaler != P1_SCALER:
            wrong = sum(x != y for x, y in zip(scaler, P1_SCALER))
            out.append(f"chip {d} hub 2: NCRISC's exchange index and exchange counters {hub}, scaler tile {wrong} of {len(P1_SCALER)} bytes off")
        pad = plan.p1_slot_padding(qstep.read(d, rig.qgeo.ctrl_noc, base + qstep.QH["SLOT"], qstep.QH["SS"] - qstep.QH["SLOT"]))
        if pad:
            out.append(f"chip {d} hub 2: the one-row slots' padding holds {len(pad)} nonzero bytes (slots {sorted({i // 4096 for i in pad})}, "
                       f"first at +{pad[0]:#x})")
        qs = []
        for c in rig.geo.streamers:
            got = qstep.read(d, rig.geo.noc[c], base, P1_QC_END)  # GO .. the ones tile, one read
            off = [name for name, lo, want in P1_QC_WORDS if got[lo : lo + len(want)] != want]
            if off:
                qs.append((tuple(c), off))
        if qs:
            out.append(f"chip {d}: P_1's QSA S off on {len(qs)} streamers, e.g. " + ", ".join(f"{c} ({', '.join(w)})" for c, w in qs[:3]))
    return out


def p1_guard(rig: Rig, what: str, qsa: bool):
    """Before a one-row launch (chips): exit 5 if a word it reads before writing it does not hold what it expects (p1_stale)."""

    if bench.MOCK:
        return
    stale = p1_stale(rig, qsa)
    for line in stale:
        print(f"{TAG} STALE before the {what}: {line}", flush=True)
    if stale:
        print(f"{TAG} a word P_1 reads before writing it was not as P_1 leaves it; nothing launched (exit 5)", flush=True)
        sys.exit(5)


def p1_post_mortem(rig: Rig):
    """A one-row launch that did not come back, a chip each: CTRL's route stamps set (cleared before the route), its ``ctrl_words``
    and the five rankers' first keys; hub 2's one-row stamps and exchange index; streamer 0's GO words (P_1's activation tensor and
    P_1's QSA S)."""

    try:
        st0 = rig.geo.streamers[0]
        for rank, d in enumerate(rig.geo.device_ids):
            d_r = f"chip {d} (rank {rank})"
            w = u32(d, rig.geo.ctrl_noc, rig.base + osh.HUB["STAMP_OFF"], fl.STAMP_WORDS)
            ctrl = "; ".join(f"{name.split(': ', 1)[-1]} {int(u32(d, rig.geo.ctrl_noc, a)[0]):#x}" for name, a in ctrl_words(rig))
            heads = [signed(u32(d, rig.geo.ctrl_noc, rig.base + plan.TOP_TODAY + 128 * q)[0]) for q in range(plan.RANK_PARTS)]
            print(f"{TAG} hang, {d_r}: CTRL step stamps set {int((w[:ROUTE_STAMP_WORDS] != 0).sum())}; {ctrl}; rankers' first keys {heads}",
                  flush=True)
            nc = int(u32(d, rig.qgeo.ctrl_noc, rig.base + QH_NC)[0])
            s = u32(d, rig.qgeo.ctrl_noc, rig.base + qstep.QH["STAMP"], 27)
            go = [int(u32(d, rig.geo.noc[st0], a)[0]) for a in (rig.p1_act + plan.ACT_GO, rig.base + QC_GO)]
            print(f"{TAG} hang, {d_r}: hub 2's one-row stamps set {int((s != 0).sum())}, NCRISC's exchange index {nc}; streamer {tuple(st0)} "
                  f"route GO {go[0]}, QSA GO {go[1]}", flush=True)
    except Exception as error:  # noqa: BLE001 - a report only
        print(f"{TAG} hang: the post-mortem read failed: {error!r}", flush=True)


def post_mortem(rig: Rig):
    """A launch at R rows that did not come back, a chip each: hub 2's phases (its stamps, cycles from START), its exchange counters
    and NCRISC's exchange index; the fabric core's handoff counts, done word and first descriptors; each route hub's start, reads
    hold and handoff (its stamps were cleared before the launch) and its step stamps set; streamer 0's QSA trace and its S GO,
    QSA hold and row 0 GO words."""

    RF = plan.RF
    try:
        fab = rig.geo.noc[tuple(rig.pl.fab)]
        st0 = rig.geo.streamers[0]
        sreg = rig.base + qr.U["SPAN"]
        hold = ql.last_go(rig.act + rig.R * fl.ACT_BYTES)
        for rank, d in enumerate(rig.geo.device_ids):
            d_r = f"chip {d} (rank {rank})"
            s = u32(d, rig.qgeo.ctrl_noc, rig.base + qstep.QH["STAMP"], qr.STAMP["WORDS"]).astype(np.int64)
            t0 = s[qr.STAMP["START"]]
            phases = [f"{k} {signed(int(s[w]) - t0)}" for k, w in sorted(qr.STAMP.items(), key=lambda kv: kv[1]) if k != "WORDS" and int(s[w])]
            xs = [int(u32(d, rig.qgeo.ctrl_noc, a)[0]) for a in rig.step.sem_addrs]
            nc = int(u32(d, rig.qgeo.ctrl_noc, rig.base + QH_NC)[0])
            print(f"{TAG} hang, {d_r}: hub 2 past {phases}; exchange counters {xs}, NCRISC's exchange index {nc}", flush=True)
            counts = u32(d, fab, rig.base + RF["RF_COUNT"], RF["RF_MAX_ROWS"]).tolist()
            done = int(u32(d, fab, rig.base + RF["RF_DONE"])[0])
            desc = u32(d, fab, rig.base + RF["RF_DESC"], 4 * 2 * rig.R).reshape(-1, 4).tolist()
            print(f"{TAG} hang, {d_r}: fabric core {tuple(rig.pl.fab)} handoff counts {counts}, done {done}, descriptors {desc}", flush=True)
            hubs = []
            for h in rig.pl.hubs:
                w = u32(d, rig.geo.noc[h], rig.base + REBASED["STAMP_OFF"], fl.STAMP_WORDS)
                hubs.append(f"{tuple(h)}: start {int(w[31] != 0)}, reads {int(w[29] != 0)}, handoff {int(w[30] != 0)}, "
                            f"step stamps set {int((w[:ROUTE_STAMP_WORDS] != 0).sum())}")
            print(f"{TAG} hang, {d_r}: route hubs " + "; ".join(hubs), flush=True)
            tr = u32(d, rig.geo.noc[st0], sreg + qr.S["TRACE"], qr.TRACE["WORDS"])
            names = [k for k, w in sorted(qr.TRACE.items(), key=lambda kv: kv[1]) if k != "WORDS" and int(tr[w])]
            go = [int(u32(d, rig.geo.noc[st0], a)[0]) for a in (sreg + qr.S["GO"], hold, rig.act + plan.ACT_GO)]
            print(f"{TAG} hang, {d_r}: streamer {tuple(st0)} QSA trace {names}; S GO {go[0]}, QSA hold word {go[1]}, row 0 GO {go[2]}",
                  flush=True)
    except Exception as error:  # noqa: BLE001 - a report only
        print(f"{TAG} hang: the post-mortem read failed: {error!r}", flush=True)


# ---- timing
def clear_stamps(rig: Rig, hubs, route_off: int):
    for d in rig.geo.device_ids:
        ttnn.cluster.write_to_core(d, *rig.qgeo.ctrl_noc, rig.base + qstep.QH["STAMP"], bytes(4 * qr.STAMP["WORDS"]))
        for h in hubs:
            ttnn.cluster.write_to_core(d, *rig.geo.noc[h], rig.base + route_off, bytes(4 * fl.STAMP_WORDS))


def words(rig: Rig, d: int, noc, addr: int, n: int) -> np.ndarray:
    return np.frombuffer(bytes(ttnn.cluster.read_from_core(d, *noc, addr, 4 * n)), np.uint32).astype(np.int64)


def signed(v) -> int:
    return ((int(v) + (1 << 31)) % (1 << 32)) - (1 << 31)


def last_stamp(w) -> int:
    return int(np.nonzero(w[:ROUTE_STAMP_WORDS])[0].max(initial=0))


def rows_view(rig: Rig, mhz: list, p1: bool = False) -> dict:
    """After a launch at R rows, every chip by its own clock, in us from hub 2's start: hub 2's end (its attention and handoffs),
    each route hub's handoff arrival (word 30), step start (word 0) and last stamp; the launch (the last route hub's end).  With
    ``p1`` (the build has P_1's restore) also the restore's stamps: hub 0's start and end ("p1_hub"), the streamers' latest end
    and longest restore ("p1_stream"); "done" is the launch's last write, the latest of the launch and the restores' ends."""

    out = {"attention": [], "launch": [], "handoff": [], "step": [], "end": [], "p1_hub": [], "p1_stream": [], "done": []}
    hub_at = runion.p1_hub_stamps(REBASED["STAMP_OFF"])
    for c, d in enumerate(rig.geo.device_ids):
        f = mhz[c]
        s = words(rig, d, rig.qgeo.ctrl_noc, rig.base + qstep.QH["STAMP"], qr.STAMP["WORDS"])
        t0 = s[qr.STAMP["START"]]
        ws = [words(rig, d, rig.geo.noc[h], rig.base + REBASED["STAMP_OFF"], fl.STAMP_WORDS) for h in rig.pl.hubs]
        rel = lambda v: signed(v - t0) / f
        ends = [rel(w[last_stamp(w)]) for w in ws]
        out["attention"].append(rel(s[qr.STAMP["END"]]))
        out["handoff"].append([rel(w[30]) for w in ws])
        out["step"].append([rel(w[0]) for w in ws])
        out["end"].append(ends)
        out["launch"].append(max(ends))
        done = max(ends)
        if p1:
            h = words(rig, d, rig.geo.ctrl_noc, rig.base + hub_at, 2)
            st = [words(rig, d, rig.geo.noc[core], rig.base + runion.P1_STREAMER_STAMPS, 2) for core in rig.geo.streamers]
            out["p1_hub"].append([rel(h[0]), rel(h[1])])
            out["p1_stream"].append([max(rel(w[1]) for w in st), max(signed(w[1] - w[0]) / f for w in st)])
            done = max(done, rel(h[1]), out["p1_stream"][-1][0])
        out["done"].append(done)
    return out


def pair_view(rig: Rig, mhz: list) -> dict:
    """After a reference pair's route launch: the attention launch's hub time (read before the route ran, ``att``) and the route
    hub's step (word 0 to its last stamp), every chip, in us."""

    out = []
    for c, d in enumerate(rig.geo.device_ids):
        w = words(rig, d, rig.geo.ctrl_noc, rig.base + osh.HUB["STAMP_OFF"], fl.STAMP_WORDS)
        out.append(signed(w[last_stamp(w)] - w[0]) / mhz[c])
    return out


def att_time(rig: Rig, mhz: list) -> list:
    out = []
    for c, d in enumerate(rig.geo.device_ids):
        s = words(rig, d, rig.qgeo.ctrl_noc, rig.base + qstep.QH["STAMP"], 27)
        out.append(signed(s[15] - s[0]) / mhz[c])
    return out


# ---- the checks
def reference(rig: Rig, case, a, mhz=None) -> tuple[list, dict]:
    """Step 1: the R pairs from the case's starting state.  With ``mhz``, each launch's hub times too."""

    P, R, step, rows = case.P, case.R, rig.step, rig.rows
    rig.load(case)
    # the switch from P_R to P_1 (ROWS_PROGRAM.md 3.3).  P_R's launches with P_1's restore leave P_1's words as P_1 expects them,
    # so with --switch p1 or device the pairs start from what the last launch left.  Otherwise (the rig's first pairs, as a
    # pass's start, --switch host, or after a build without the restore) the host writes them: QsaStep.reset (hub 2's one-row
    # region and the streamers' QSA S; the rings, which it zeroes too, are the case's again at once) and CTRL's five rankers' done
    # words.  The case's rings are its starting state, written either way.
    if rig.switch == "host" or not rig.p1_ok:
        step.reset()
        restore_ctrl(rig)
    rows.write_ring(0, case.rings, rows_layout=False)
    refs, times = [], {"attention": [], "route": []}
    for r in range(R):
        rig.put(rig.block1, case.inputs[r : r + 1])
        prog, ts = rig.ref_attention(P + r)
        p1_guard(rig, f"one-row QSA launch {r}", qsa=True)
        rig.run(prog, ts, a.timeout, f"P {P}: one-row QSA launch {r}", p1=True)
        ref = {"out": qrp.f32_bits(osh.download_sharded(step.out)), "lists": step.selected(), "ring": rows.ring(0, rows_layout=False)[:]}
        if mhz:
            times["attention"].append(att_time(rig, mhz))
        route = rig.route_inputs(r)
        rig.zero_proj()
        clear_stamps(rig, [rig.geo.ctrl], osh.HUB["STAMP_OFF"])  # the route's view and its post-mortem read this launch's stamps
        prog, ts = rig.ref_route(route)
        p1_guard(rig, f"one-row route launch {r}", qsa=False)
        rig.run(prog, ts, a.timeout, f"P {P}: one-row route launch {r}", p1=True)
        if mhz:
            times["route"].append(pair_view(rig, mhz))
        ref.update(rout=osh.download_sharded(route[2]), block=osh.download_sharded(route[3]), proj=rig.proj_rows(1)[:, 0])
        for x in route:
            ttnn.deallocate(x)
        refs.append(ref)
    return refs, times


def rows_check(rig: Rig, case, build: Build, refs: list, ref_cache, ref_keys, a, timed_mhz=None, report=None) -> dict:
    """Step 2: one launch at R rows from the case's starting state, against the references: {name: differing elements (or a
    flag)}, and with ``timed_mhz`` its view."""

    P, R, rows = case.P, case.R, rig.rows
    rig.load(case)
    rig.reset_rows(a.canary, full=rig.switch != "device")
    rows.write_ring(0, case.rings, rows_layout=True, union=True)
    rig.put(rig.block_rows, case.inputs)
    rig.zero_proj()
    routes = [rig.route_inputs(r) for r in range(R)]
    prog, ts = rig.rows_launch(build, P, routes, report)
    clear_stamps(rig, rig.pl.hubs, REBASED["STAMP_OFF"])  # every launch: the post-mortem's stamps are this launch's
    stale_guard(rig)
    rig.run(prog, ts, a.timeout, f"P {P}: {build.name} at {R} rows")
    rig.p1_ok = build.p1  # P_1's words as P_1 expects them after this launch (P_1's restore)
    view = rows_view(rig, timed_mhz, p1=build.p1) if timed_mhz else None
    out = {}
    att = qrp.f32_bits(osh.download_sharded(rig.out_rows)).reshape(R, 2560)
    lists = rig.s_lists(R) if rig.lists_intact(R) else None
    proj = rig.proj_rows(R)
    cache, keys = rig.cache_bits(), rig.key_bits()
    for r in range(R):
        p = P + r
        out[f"row {r} attention"] = differing(att[r], refs[r]["out"])
        if lists is not None:
            out[f"row {r} lists"] = differing(lists[r], refs[r]["lists"])
        out[f"row {r} K|V"] = differing(cache[:, p], ref_cache[:, p])
        out[f"row {r} residual"] = differing(osh.download_sharded(routes[r][2]), refs[r]["rout"])
        out[f"row {r} block"] = differing(osh.download_sharded(routes[r][3]), refs[r]["block"])
        out[f"row {r} projection"] = differing(proj[:, r], refs[r]["proj"])
    out["cache"] = differing(cache, ref_cache)
    out["block keys"] = differing(keys, ref_keys)
    out["ring touched"] = int(rows.ring(0, rows_layout=True, union=True) != case.rings)
    for x in routes:
        for t in x:
            ttnn.deallocate(t)
    return {"diff": out, "view": view, "go_words": None if bench.MOCK else rig.go_words(R), "lists": lists is not None}


def commit_check(rig: Rig, case, refs: list, a) -> dict:
    """Step 3: {n: equal}."""

    rows, out = rig.rows, {}
    for n in range(1, case.R + 1):
        rows.write_ring(0, case.rings, rows_layout=True, union=True)
        rows.write_n(n)
        prog = rows.commit_program(0, None, None, union=True)
        rig.run(prog, [rig.step.position_tensor, rows.n_tensor(), rows.raw_tensor(), rig.hub_t], a.timeout, f"commit {n}")
        out[n] = rows.ring(0, rows_layout=True, union=True) == refs[n - 1]["ring"]
    return out


def alternate(rig: Rig, case, a, refs, ref_cache, ref_keys, recs: dict) -> bool:
    """Step 5 (the module's doc)."""

    devs = rig.geo.device_ids
    mhz = [bench.wall_clock_mhz(d, *rig.geo.ctrl_noc) for d in devs]
    ok, launches = True, []
    for k in range(a.alternate):
        t0 = time.perf_counter()
        again, times = reference(rig, case, a, mhz)
        host = time.perf_counter() - t0
        bad = {f"pair {r} {x}": differing(again[r][x], refs[r][x]) for r in range(case.R) for x in ("out", "lists", "rout", "block", "proj")}
        bad = {x: v for x, v in bad.items() if v}
        ok &= not bad
        if bad:
            print(f"{TAG} alt pairs, round {k}: DIFFERS from the first reference in " + ", ".join(f"{x} ({v})" for x, v in bad.items()), flush=True)
        att, route = np.array(times["attention"]), np.array(times["route"])  # [R, chips]
        launches.append({"build": "pairs", "round": k, "attention": att.sum(0).tolist(), "route": route.sum(0).tolist(),
                         "launch": (att.sum(0) + route.sum(0)).tolist(), "host_s": host})
        n = len(a.builds)
        for b in a.builds[k % n :] + a.builds[: k % n]:
            r = rows_check(rig, case, b, refs, ref_cache, ref_keys, a, timed_mhz=mhz)
            bad = {x: v for x, v in r["diff"].items() if v}
            ok &= not bad
            if bad:
                print(f"{TAG} alt {b.name}, round {k}: DIFFERS in " + ", ".join(f"{x} ({v})" for x, v in bad.items()), flush=True)
            v = r["view"]
            launches.append({"build": b.name, "round": k, "equal": not bad, **v})
    med = lambda xs: float(np.median(xs)) if len(xs) else float("nan")
    names = ["pairs"] + [b.name for b in a.builds]
    print(f"{TAG} alt: {a.alternate} rounds, every launch's outputs {'equal to' if ok else 'NOT all equal to'} their references; each chip's "
          f"clock {' '.join(f'{x:.1f}' for x in mhz)} MHz", flush=True)
    for name in names:
        L = [v for v in launches if v["build"] == name]
        if name == "pairs":
            print(f"{TAG} alt pairs ({case.R} one-row QSA and route launch pairs, the hubs' times summed): chip 0 {med([v['launch'][0] for v in L]):.1f} us "
                  f"(attention {med([v['attention'][0] for v in L]):.1f}, route {med([v['route'][0] for v in L]):.1f}); the slowest chip's "
                  f"{med([max(v['launch']) for v in L]):.1f}; host {1e3 * med([v['host_s'] for v in L]):.1f} ms a round", flush=True)
            continue
        f1 = lambda xs: " ".join(f"{x:.1f}" for x in xs)
        H = np.median([v["handoff"][0] for v in L], axis=0)
        S = np.median([v["step"][0] for v in L], axis=0)
        E = np.median([v["end"][0] for v in L], axis=0)
        print(f"{TAG} alt {name}: chip 0's launch (hub 2's start to the last route hub's end) {med([v['launch'][0] for v in L]):.1f} us, the "
              f"slowest chip's {med([max(v['launch']) for v in L]):.1f}; hub 2's end {med([v['attention'][0] for v in L]):.1f}; route hubs "
              f"(chip 0, from hub 2's start): handoff {f1(H)}; step start {f1(S)}; end {f1(E)}", flush=True)
        if L and L[0]["p1_hub"]:
            hub0 = np.median([v["p1_hub"][0] for v in L], axis=0)
            stream = np.median([v["p1_stream"][0] for v in L], axis=0)
            print(f"{TAG} alt {name}: P_1's restore (chip 0, from hub 2's start): hub 0 {hub0[0]:.2f} to {hub0[1]:.2f} us ({hub0[1] - hub0[0]:.2f}), "
                  f"the streamers' latest end {stream[0]:.2f} (the longest restore {stream[1]:.2f}); the launch's last write "
                  f"{med([v['done'][0] for v in L]):.2f}, {med([v['done'][0] - v['launch'][0] for v in L]):+.2f} past the last route hub's end",
                  flush=True)
    rounds = range(a.alternate)
    pick = {(v["build"], v["round"]): v for v in launches}
    first = a.builds[0].name
    for name in names[2:] + ["pairs"]:
        d = [pick[(name, k)]["launch"][0] - pick[(first, k)]["launch"][0] for k in rounds]
        print(f"{TAG} alt {name} minus {first}, paired by round: chip 0 {med(d):+.1f} us (rounds {' '.join(f'{x:+.1f}' for x in d)})", flush=True)
        if name != "pairs":  # to each launch's last write: the restore's cost where one build has it and the other not
            d = [pick[(name, k)]["done"][0] - pick[(first, k)]["done"][0] for k in rounds]
            print(f"{TAG} alt {name} minus {first} to the last write, paired by round: chip 0 {med(d):+.2f} us", flush=True)
    recs["alternate"] = {"mhz": mhz, "launches": launches}
    return ok


def hunt_kinds(rig: Rig) -> dict:
    """Each core the resets write, by kind: hub 2, CTRL, the streamers and P_R's aggregator cores."""

    kinds = {}
    for d in rig.geo.device_ids:
        for c in rig.aggs:
            kinds[(d, tuple(rig.qgeo.noc[c]))] = "aggregators"
        for c in rig.geo.streamers:
            kinds[(d, tuple(rig.geo.noc[c]))] = "streamers"
        kinds[(d, tuple(rig.geo.ctrl_noc))] = "CTRL"
        kinds[(d, tuple(rig.qgeo.ctrl_noc))] = "hub 2"
    return kinds


def header_offsets() -> dict:
    """qc_common.h's one-row layout, every ``constexpr uint32_t NAME = expression;`` it can evaluate in order (QH_, QS_, QC_)."""

    env: dict = {}
    for name, expr in re.findall(r"constexpr uint32_t (\w+) = ([^;,]+);", QC_COMMON):
        try:
            env[name] = int(eval(re.sub(r"\b(0x[0-9A-Fa-f]+|\d+)u\b", r"\1", expr), {"__builtins__": {}}, dict(env)))  # noqa: S307
        except Exception:  # noqa: BLE001 - not an offset expression
            continue
    return env


# the one-row layout's array fields: (stride, slots)
P1_ARRAYS = {"QH_XH": (64, 16), "QH_XI": (1088, 4), "QH_HIST": (64, 160), "QH_IDS": (1088, 40), "QH_PART": (8192, 40), "QH_XG": (3072, 4),
             "QH_OUTP": (4096, 4), "QH_XIN": (1280, 4), "QH_XQ": (256, 4), "QS_SLOT": (4096, 9), "QS_SS": (256, 8), "QS_RING": (4096, 16),
             "QC_LISTS": (1088, 4), "QC_ACT": (3072, 4)}
# not offsets, or the FRONT-only layout past QH_XQ (the served launch is STEP: QS_)
P1_NOT_OFFSETS = ("QH_XI_STRIDE", "QH_CORES", "QH_REGION", "QH_FRONT_REGION", "QC_REGION", "QC_ROUNDS", "QC_GB", "QH_SLOT", "QH_GATEF", "QH_AB",
                  "QH_ONES")


def hunt_fields(rig: Rig, direction: str) -> dict:
    """The layout fields a kind's bytes are named by and cut at, (offset from the hub range's base, name, stride, slots); an array
    field (a slot a core, a rank or a round) has a stride.  p1: the one-row layout (qc_common.h's QH_ and QS_ on hub 2, QC_ on
    the streamers, plan.p1_words on CTRL); device: the rows program's (qsa_rows' H and U on hub 2, S at the span on the streamers
    and the aggregators).  Hub 2's exchange counters are named in both."""

    sems = [(int(a) - rig.base, f"exchange counter {i}", 0, 0) for i, a in enumerate(rig.step.sem_addrs)]
    if direction == "p1":
        env = {k: v for k, v in header_offsets().items() if k not in P1_NOT_OFFSETS}
        hub2 = [(v, k, *P1_ARRAYS.get(k, (0, 0))) for k, v in env.items() if k.startswith(("QH_", "QS_"))]
        stream = [(v, k, *P1_ARRAYS.get(k, (0, 0))) for k, v in env.items() if k.startswith("QC_")]
        ctrl = [(w.start, w.name, 0, 0) for w in plan.p1_words() if w.roles == ("hub0",)]
        return {"hub 2": sorted(hub2 + sems), "streamers": sorted(stream), "CTRL": sorted(ctrl), "aggregators": []}
    U, Hr, S = qr.U, qr.H, qr.S
    hub2 = [(v, f"H.{k}", 0, 0) for k, v in Hr.items() if isinstance(v, int) and v < U["RAW"]]
    hub2 += [(v, f"U.{k}", 0, 0) for k, v in U.items() if isinstance(v, int) and k not in ("RANGE", "WIN0")]
    hub2 += [(U["WIN0"], "U.WIN", Hr["WIN"], qr.R_MAX)]
    s_fields = [(U["SPAN"] + v, f"S.{k}", 0, 0) for k, v in S.items() if isinstance(v, int) and k != "REGION" and not k.endswith("_ROW")]
    return {"hub 2": sorted(hub2 + sems), "streamers": sorted(s_fields), "aggregators": sorted(s_fields), "CTRL": []}


def hunt(rig: Rig, case, a, refs, ref_cache, ref_keys, direction: str) -> dict:
    """Step 6 (the module's doc), one direction: {"needed": [section], "trials": n, "complete": bool}."""

    say = lambda m: print(f"{TAG} hunt {direction}: {m}", flush=True)  # noqa: E731
    kinds, fields, b = hunt_kinds(rig), hunt_fields(rig, direction), sh.Image()
    switch, p1_ok = rig.switch, rig.p1_ok
    build = next((x for x in a.builds if x.p1), None) if direction == "p1" else a.builds[0]
    if build is None:
        say("no build with P_1's restore (--builds); nothing to hunt")
        return {}
    pair_keys = ("out", "lists", "rout", "block", "proj")

    if direction == "p1":
        def leader():
            rig.switch = "p1"
            r = rows_check(rig, case, build, refs, ref_cache, ref_keys, a)  # from RowsAttention.reset: P_R's side the host's
            if any(r["diff"].values()):
                say(f"the leader ({build.name} at {case.R} rows) itself differs: {[x for x, v in r['diff'].items() if v]}")

        def follower() -> bool:
            rig.switch, rig.p1_ok = "p1", True  # the pairs start from what the leader left
            again, _ = reference(rig, case, a)
            return not any(differing(again[r][x], refs[r][x]) for r in range(case.R) for x in pair_keys)

        def reset():
            rig.step.reset()
            restore_ctrl(rig)
    else:
        def leader():
            rig.switch, rig.p1_ok = "p1", False  # the host's one-row reset, then the pairs
            again, _ = reference(rig, case, a)
            if any(differing(again[r][x], refs[r][x]) for r in range(case.R) for x in pair_keys):
                say("the leader (the pairs) itself differs from the first reference")

        def follower() -> bool:
            rig.switch = "device"  # the launch at R rows starts from what the pairs left
            return not any(rows_check(rig, case, build, refs, ref_cache, ref_keys, a)["diff"].values())

        def reset():
            rig.reset_rows(False, full=True)

    def checked() -> bool:
        try:
            return follower()
        except SystemExit as stop:
            if stop.code == 5:  # a stale word: nothing launched, the follower would have acted on it
                return False
            raise

    def trial(sections) -> bool:
        leader()
        sh.apply(b, sections, kinds, rig.base, qstep.write)
        return checked()

    def split(s):
        return sh.by_field(s, fields.get(s.kind, []), a.hunt_grain) if s.level == 0 else sh.halves(s, a.hunt_grain)

    t0 = time.perf_counter()
    try:
        with sh.recording(qstep, b):
            reset()
        leader()
        img = sh.dump(b, qstep.read)
        diff = sh.differences(img, b, kinds, rig.base, a.hunt_grain)
        say(f"B is {b.nbytes()} bytes on {len(b.keys)} cores; A differs from it on " +
            (", ".join(f"{k} {sum(hi - lo for lo, hi in r)} bytes ({len(r)} runs)" for k, r in diff.items()) or "nothing"))
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            sh.save(Path(a.out) / f"hunt-{direction}.npz", img, b, rig.base)
        top = [sh.Section(k, tuple(r), k, 0) for k, r in diff.items()]
        res = sh.reduce(top, trial, split, log=say, budget=a.hunt_budget)
    finally:
        rig.switch, rig.p1_ok = switch, p1_ok
    say(f"{res.trials} trials, {time.perf_counter() - t0:.0f} s; " + (res.note or ("complete" if res.complete else "incomplete")))
    for s in res.keep:
        say(f"NEEDED {sh.describe(s)}")
        for w in sh.words(img, b, s, kinds, rig.base):
            say(f"  {w}")
    return {"needed": [dict(kind=s.kind, label=s.label, runs=list(s.runs), period=s.period) for s in res.keep],
            "trials": res.trials, "complete": res.complete, "note": res.note}


# ---- the mock's report
def kernel_dirs() -> dict:
    cache = os.environ.get("TT_METAL_CACHE", "")
    return {stem: {d for d in glob.glob(f"{cache}/tt-metal-cache*/kernels/{stem}/*") if os.path.isdir(d)} for stem in STEMS}


def clear_kernels():
    for dirs in kernel_dirs().values():
        for d in dirs:
            subprocess.run(["rm", "-rf", d], check=True)


def code_sizes() -> dict:
    out = {}
    for stem, dirs in kernel_dirs().items():
        sizes = {}
        for d in dirs:
            for risc in ELF_RISCS:
                elf = Path(d) / risc / f"{risc}.elf"
                if elf.is_file():
                    sizes[risc] = max(sizes.get(risc, 0), qrp.elf_size(str(elf)))
        if sizes:
            out[stem] = {**{r: sizes[r] for r in ELF_RISCS if r in sizes}, "total": sum(sizes.values())}
    return out


def mock(rig: Rig, a, case_P: int) -> int:
    R = rig.R
    clear_kernels()
    rig.put(rig.block1, np.zeros((1, 2560), np.float32))
    prog, ts = rig.ref_attention(case_P)
    rig.run(prog, ts, a.timeout, "one-row QSA", p1=True)
    route = rig.route_inputs(0)
    prog, ts = rig.ref_route(route)
    rig.run(prog, ts, a.timeout, "one-row route", p1=True)
    sizes = {"pair": code_sizes()}
    l1, rings, fits = {}, {}, True
    binaries = glp.Binaries()  # after the pair: the builds' binaries are the directories their launches add (config_ring)
    for b in a.builds:
        clear_kernels()
        routes = [rig.route_inputs(r) for r in range(R)]
        report = {}
        prog, ts = rig.rows_launch(b, case_P, routes, report)
        rig.run(prog, ts, a.timeout, f"{b.name} at {R} rows")
        fits &= glp.ring_report(binaries, f"{b.name} at {R} rows", report["programs"], rings)
        sizes[b.name] = code_sizes()
        kinds = {"streamer": rig.geo.streamers[0], "hub 2": rig.hub2, "route hub 0": rig.pl.hubs[0], "route hub 1": rig.pl.hubs[1], "fabric": rig.pl.fab}
        if b.agg:
            kinds["aggregator"] = rig.aggs[0]
        l1[b.name] = {k: rop.cb_bytes(report["cbs"], c) for k, c in kinds.items()}
        print(f"{TAG} {b.name}: buffers a core " + ", ".join(f"{k} {v}" for k, v in l1[b.name].items()) + "; semaphores "
              + ", ".join(sorted({f"{int(s.id)}" for s in report["sems"]}, key=int)), flush=True)
        for rank, sems in enumerate(report.get("final_sems", [])):
            print(f"{TAG} {b.name}: rank {rank} semaphore ids a core, the fabric connections' included: "
                  + "; ".join(f"{k} {tuple(c)} {ql.sem_ids_on(sems, c)}" for k, c in kinds.items()), flush=True)
    clear_kernels()
    rows = rig.rows
    rig.run(rows.commit_program(0, None, None, union=True), [rig.step.position_tensor, rows.n_tensor(), rows.raw_tensor(), rig.hub_t], a.timeout, "commit")
    sizes["commit"] = code_sizes()
    for name, s in sizes.items():
        print(f"{TAG} code {name}: " + "; ".join(f"{k} " + " ".join(f"{r} {v}" for r, v in d.items()) for k, d in s.items()), flush=True)
    for name, caps in rig.caps.items():
        print(f"{TAG} QSA_RT_WORDS {name}: the QSA block's words a streamer, the most and the least over the cores: "
              + "; ".join(f"{risc} {max(c.values())} / {min(c.values())}" for risc, c in caps.items()), flush=True)
    l1t, lowest, base = qrp.l1_tensors(rig.mesh)
    most = max(v for d in l1.values() for v in d.values())
    if base is not None and lowest is not None:
        print(f"{TAG} L1: the most buffers a core takes {most} bytes, {lowest - base - most} below the lowest L1 tensor", flush=True)
    if base is not None and lowest is not None and base + most > lowest:
        print(f"{TAG} L1: the buffers reach the L1 tensors", flush=True)
        return 4
    if not fits:
        print(f"{TAG} ring: a build at {R} rows is over the {glp.config_ring.RING_BYTES}-byte kernel-config buffer on a chip", flush=True)
        return 4
    print(f"{TAG} L1: allocator base {base}, lowest L1 tensor {lowest}, the hub range at {rig.base} ({osh.HUB_BYTES} bytes); activation rows "
          f"from {rig.act} (span {plan.SPAN}), P_1's activation tensor at {rig.p1_act}; route hubs {rig.pl.hubs}, fabric core {rig.pl.fab}, hub 2 {rig.hub2}, aggregators {rig.aggs}", flush=True)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "rows_program_qsa_mock.json").write_text(json.dumps({"sizes": sizes, "l1": l1, "rings": rings, "caps": {b: {k: {str(c): n for c, n in v.items()} for k, v in caps.items()}
                                                                                                           for b, caps in rig.caps.items()}}, indent=1))
    for direction in [v for v in a.hunt.split(",") if v]:  # the hunt runs on the chips only; its kinds and fields are built here
        kinds, fields = hunt_kinds(rig), hunt_fields(rig, direction)
        counts = {k: sum(1 for v in kinds.values() if v == k) for k in sorted(set(kinds.values()))}
        print(f"{TAG} hunt {direction} (chips only): cores by kind {counts}; layout fields " +
              ", ".join(f"{k} {len(v)} ({sum(1 for f in v if f[2])} arrays)" for k, v in fields.items()), flush=True)
    print(f"{TAG} mock: built", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--residue", type=int, default=0)
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--capture", default="", help=f"start from a captured 8K cache (e.g. {qrp.CAPTURE})")
    ap.add_argument("--captures", default=osh.CAPTURES)
    ap.add_argument("--tokens", default="", help="the captured tokens of the rows' route inputs (default 0 .. R - 1)")
    ap.add_argument("--builds", default="base")
    ap.add_argument("--route", default=KEPT_ROUTE, help="the route's switches at R rows: tile (the rows in one tile), rect (one multicast "
                    "rectangle) and ROUTE_REDUCE's (x4, w2, turn, h1, union, one, group, join, link); default the route lane's kept build")
    ap.add_argument("--switch", default="p1", choices=("host", "p1", "device"), help="the switches between the one-row launches and P_R: "
                    "host, the host writes each side's start state (QsaStep.reset and CTRL's done words before the pairs, RowsAttention.reset "
                    "before a launch at R rows); p1, P_R's launches leave P_1's words themselves (P_1's restore) and the host resets P_R's "
                    "side; device, neither side is written by the host")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--alternate", type=int, default=0)
    ap.add_argument("--canary", action="store_true")
    ap.add_argument("--hunt", default="", help="p1, device or both (comma): find the words the switch misses (step 6)")
    ap.add_argument("--hunt-grain", type=int, default=64, help="the hunt's smallest section in bytes")
    ap.add_argument("--hunt-budget", type=int, default=300, help="the hunt's most trials a direction")
    ap.add_argument("--fixed", default="bf8", choices=("bf8", "bf16"))
    ap.add_argument("--expert-fidelity", default="HiFi3", choices=("HiFi3", "HiFi4"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--qhub-links", default=",".join(map(str, ql.QHUB_LINKS)), help="hub 2's fabric links, forward,backward (bisection)")
    ap.add_argument("--fabric-links", default=",".join(map(str, rop.SPLIT_LINKS)), help="the fabric core's links, forward,backward (bisection)")
    ap.add_argument("--drop", default="", help="leave out the fabric core (fabric) or the route hubs and the fabric core (route): the launch "
                    "does not come back by design; its post-mortem shows how far hub 2 got (bisection)")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    R = a.rows
    if not 2 <= R <= qr.R_MAX:
        sys.exit(f"2 to {qr.R_MAX} rows")
    a.tokens = [int(v) for v in a.tokens.split(",")] if a.tokens else list(range(R))
    if len(a.tokens) != R:
        sys.exit("--tokens: one a row")
    toks = [t for t in a.route.split(",") if t]
    a.tile8, a.one_rect = "tile" in toks, "rect" in toks
    rest = [t for t in toks if t not in ("tile", "rect")]
    a.reduce = route_reduce.parse(",".join(rest)) if rest else 0
    a.builds = parse_builds(a.builds, p1=bool(a.reduce & route_reduce.ONE))
    a.qhub_links = tuple(int(v) for v in a.qhub_links.split(","))
    a.fabric_links = tuple(int(v) for v in a.fabric_links.split(","))
    a.drop = tuple(v for v in a.drop.split(",") if v)
    if any(v not in ("p1", "device") for v in a.hunt.split(",") if v):
        sys.exit("--hunt: p1, device or both")
    bench.require_clone_ttnn()
    capacity = (a.context + 64 + 31) // 32 * 32
    P = a.context - 4 + a.residue
    mesh = osh.open_mesh()
    try:
        rig = Rig(mesh, a, capacity)
        print(f"{TAG} layer {a.layer}, R {R}, P {P}; route hubs {rig.pl.hubs}, fabric core {rig.pl.fab}, hub 2 {rig.hub2}, aggregators "
              f"{rig.aggs}; the hub range at {rig.base}; route switches: rows in one tile {'on' if a.tile8 else 'off'}, ROUTE_REDUCE {a.reduce} "
              f"{route_reduce.describe(a.reduce)}, one rectangle {'on' if a.one_rect else 'off'}; builds {[b.name for b in a.builds]} (P_1's "
              f"restore in {[b.name for b in a.builds if b.p1]}); switch {a.switch}", flush=True)
        if bench.MOCK:
            return mock(rig, a, P)
        z = np.load(a.capture) if a.capture else None
        case = qrp.Case(P, R, capacity, np.random.default_rng(a.seed), z if (z is not None and a.context >= 8192) else None, a.layer)
        recs = {"P": P, "R": R, "builds": [vars(b) for b in a.builds], "tokens": a.tokens, "captured_inputs": case.captured}
        refs, _ = reference(rig, case, a)
        ref_cache, ref_keys = rig.cache_bits(), rig.key_bits()
        stats = qrp.union_stats([x["lists"] for x in refs])
        print(f"{TAG} P {P}: kept blocks a row {stats['kept']}, their union {stats['union']}, overlap with the row before {stats['overlap_prev']}", flush=True)
        ok = True
        recs["checks"] = []
        for b in a.builds:
            for k in range(a.repeats):
                r = rows_check(rig, case, b, refs, ref_cache, ref_keys, a)
                bad = {x: v for x, v in r["diff"].items() if v}
                ok &= not bad
                recs["checks"].append({"build": b.name, "repeat": k, **r["diff"], "go_words": r["go_words"]})
                kept = "lists, " if r["lists"] else ""
                print(f"{TAG} {b.name}, launch {k}: " + (f"every row equal (attention, {kept}K|V, residual, block, projection), the cache and block "
                                                         "keys equal, the ring untouched" if not bad else "DIFFERS in " + ", ".join(f"{x} ({v})" for x, v in bad.items()))
                      + f"; GO and ready words after the launch {r['go_words']}", flush=True)
                if not r["lists"] and k == 0:
                    print(f"{TAG} {b.name}: the kept blocks are not read back at {R} rows (S's lists lie under the activation rows, hub 2's under "
                          "the partial sums); the attention output stands for them", flush=True)
        commits = commit_check(rig, case, refs, a)
        ok &= all(commits.values())
        recs["commit"] = commits
        print(f"{TAG} commit from device scalars: " + ", ".join(f"n {n} {'equal' if e else 'DIFFERS'}" for n, e in commits.items()), flush=True)
        if a.alternate:
            ok &= alternate(rig, case, a, refs, ref_cache, ref_keys, recs)
        for direction in [v for v in a.hunt.split(",") if v]:
            recs.setdefault("hunt", {})[direction] = hunt(rig, case, a, refs, ref_cache, ref_keys, direction)
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / "rows_program_qsa_probe.json").write_text(json.dumps(recs, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        print(f"{TAG} {'PASS' if ok else 'FAIL'}", flush=True)
        return 0 if ok else 4
    finally:
        osh.close_mesh(mesh)


if __name__ == "__main__":
    sys.exit(main())
