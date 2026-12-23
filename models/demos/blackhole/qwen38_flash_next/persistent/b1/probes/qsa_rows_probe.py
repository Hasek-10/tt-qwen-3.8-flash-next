"""Stage S4's chip probe (NOTES 30; b1/QSA_ROWS.md): a QSA layer's attention at R rows against R one-row launches in sequence,
bit for bit.

A case is a context (the KV cache filled to it), a first position P near the context's end and a count of rows R.  Its starting
state is what a sequential decode leaves before P: the K|V cache rows 0 .. P - 1, the block keys of the complete blocks, and the
layer's ring of raw index keys (the open block's positions before P).  The state and the rows' layer inputs are synthetic, drawn at
the captured 8K context's scales (V rms 0.47, K rms 1.30, block keys 0.97, raw keys 0.91, layer input 0.31); with --capture the
8K cases start from the captured cache and block keys instead, and a row whose position was captured takes its captured input and
raw key.  The layer's weights are the checkpoint's.

  1. the reference: R one-row launches in sequence (QsaStreamer and QsaHub with the position on the device, qsa_rows.one_program)
     from the starting state, at P, P + 1, ..; after launch r its attention output, its kept blocks and the layer's ring;
     after the last, the whole cache and the whole block-key tensor;
  2. the launch at R rows from the same starting state (qsa_rows.program): row r's attention output and kept blocks against
     reference launch r's, the whole cache and block-key tensor against the reference's (the R rows' K|V rows and block keys,
     and nothing else touched), the layer's ring untouched;
  3. the commit: for n = 1 .. R, the ring of the starting state, then qsa_rows.commit_program(P, n): the ring against the one
     reference launch n - 1 left;
  4. with --timing N: N more of each (R one-row launches first, then each form's launch at R rows), the host's time a launch and
     the hub's stamps;
  5. with --breakdown: the phases of the last launch at R rows, from the hub's stamps and every streamer's (and set B core's):
     the hub's phases, each row's front, gather, product, partial sums sent, taken and gated, the slowest core of each and the
     fastest, and the launch's segments (input, projections, fronts, selection, attention, output projection, output), the
     selection's by round (the cores' histograms, the sums, the exchange, the decisions) and its lists (the quotas and emit,
     the merge, the exchange, the multicast).

--forms runs steps 2, 4 and 5 for each form of the launch at R rows (split:deep[:agg[:xg[:union[:cuts]]]], qsa_rows.program's
switches; cuts a bit word: 1 the output's zeros back to back and each row handed in one write, 2 the input read a tile face at a
time and placed by local NoC writes, 4 the hub's compute stamps each row's front (and its BRISC two points of its
preparation), 8 the streamers' projections and output projection with the rows in one 8x32 tile (at R > 1), 16 the hub's
preparation with the scaler tiles copied and the tables converted a word a load, 32 the attention's six heads in one 8x32 tile
on the streamers (any R), 64 the streamers' rounds and emit reading the keys two a load, 128 (with agg) the streamers adding each
round's counts to the aggregators' words by NoC atomic increments, 256 (with 32 and deep) a row's heads pages staged in the
one-row layout and sent in one write, 512 (with 64) the scores stored as their keys, 1024 (with 64 and deep) rounds 2 and 3 on
round 1's list of matching keys, 2048 (with deep) each row's front in two halves on the hub's compute, the cache rows and queries
while the selection runs; 4095 all twelve.  Two more bits find what stops the halves: 4096 (with 2048 and 4) has each of the hub's
compute threads write the last point of the fronts it passed, which a hang's report prints, and 8192 (with 2048) has the hub's
BRISC wait for every second half before the index queries' exchange, so the second halves run alone)
against the same references, and prints each form as soon as it is done: 1:0 the streamers alone, 2:0 the odd rows' attention on
set B, 1:1 the deep form, 1:0:1 the rows' aggregators, 1:0:0:1 the gated values exchanged a row at a time, 1:0:0:0:1 the rows
program's layout (stage S5), and any mix.  When a launch at R rows does not come back, the probe reads each chip's hub stamps and
every set's GO, pacing words, row flags and stamps over the cluster (and with union, which stand-in route hubs had their
handoff), then the hub core's RISCs (their program counters in the kernel's code, the CBs' counts, the compute threads' Tensix
front ends; risc_state.py) before it exits 3.

A union form runs the launch as the rows program lays it out (ROWS_PROGRAM.md 2.4; qsa_rows.program with union): S at the
broadcast span's base, PART a buffer of the hub core, the rings at the one-row hub's offset, the raw keys also in the RAW tensor.
Row r's output goes to a stand-in for route hub r (an idle core running qsa_rows.receiver_kernel, which waits on its handoff
semaphore and does the route hub's part of the handoff's form), and to the output tensor unless the form has cut 1 (then only
with --union-out).  The form of the handoff: with cut 1 the row in one write in the route hub's layout, else the split halves
(the route hub copies the second into place).  The probe checks the bytes each stand-in holds against the reference's row (and the rows'
outputs come from them when no output tensor is written), each semaphore's count (1), and that R words of S (each row's first
gated word, as the route's GO words stand in the span) read zero on every streamer and stand-in after the launch; the breakdown
gives when each stand-in woke and when its row was in place.  Its commit reads P and n from device scalars and the raw keys from
the RAW tensor.

Each case first prints the R rows' kept blocks against each other (the references'): their union, against the R x K blocks the
R rows' gathers read, and each row's overlap with the row before.

When a row differs, the probe says where: its front window (the projections before the norms and rotations, the swapped pairs,
the scaler tile, the rotation weights, cos | sin) piece by piece against the one-row launch's; the cache row by part (V, the
key's rotated 64 values, the rest of the key), by chip and by 32-value tile, its largest difference, its zeros, and whether it
equals another row's reference or the starting state; the output by chip, likewise; the readers' groups a row; and when its
kept blocks differ, where (the counts, the first index, the blocks missing and extra) and its selection on the hubs (the key,
each round's prefix and need, each chip's quotas) against the base form's in the same case (list the base form first), with agg
also each round's counts as the row's aggregator took them.
--dump-rows r[,r] saves those rows' windows, cache rows and outputs (npz in --out) and compares their projections with the
one-row launch's and with the host's (float32 on the weights as the device holds them), whether or not the rows differ.

usage: qsa_rows_probe.py [--rows 2,3,5] [--contexts 2048,8192] [--residues 0,1,2,3] [--layer 3] [--capture PATH] [--timing N]
                         [--timeout 120] [--out DIR] [--seed 0] [--fixed bf8] [--dump-rows 1] [--forms 1:0,1:0:1] [--breakdown]
                         [--union-out]
The first position of a case is the context minus 4 plus the residue (a context of 2,048 puts the rows across the point where the
blocks stop all being kept, 512 complete blocks; 8,192 runs the selection's rounds on every row).
Exit 0 all equal, 4 a difference, 3 a launch that did not come back (reset the board).  On the mock cluster it builds the
programs (each R, the one-row reference and the commit) and allocates their buffers, reports each kernel's code size and the
L1 a core kind takes, and runs nothing (every R in each form of --forms).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["QWEN38_QSA_POS"] = "device"  # the QsaStep keeps a position scalar of its own; both launches read P from it
sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v]
import numpy as np  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import bench  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import qsa_ref as ref  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import qstep  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr  # noqa: E402

TAG = "PROBE"
STEMS = ("qsa_rows_streamer_kernel", "qsa_rows_hub_kernel", "qsa_one_streamer_kernel", "qsa_hub_kernel", "qsa_rows_commit_kernel", "qsa_rows_agg_kernel",
         "qsa_rows_receiver_kernel")
ELF_RISCS = ("ncrisc", "brisc", "trisc0", "trisc1", "trisc2")
SCALE = dict(v=0.47, k=1.30, keys=0.97, raw=0.91, input=0.31)  # the captured 8K context's (layer 3, position 8189)
CAPTURE = os.path.expanduser("~/flash-next-persistent/runs/full-ctx8k-today-20261218T161540Z/qsa-capture.npz")
QH_NC = 8  # kernels/qc_common.h's QH_NC: the exchange index the hub's BRISC gives its NCRISC (0 once the NCRISC is done)
HANG_OUT = ""  # --out: a hang's raw RISC state goes there (hang-hub-<time>.npz)
HUB_CBS = ("VG", "VH", "VB", "TOK", "OUT", "VF", "O2", "X2", "SS", "RC", "M", "O1", "Q", "O3")  # qstep's H_* CB indices 0 .. 13


def bf16_bits(x: np.ndarray) -> np.ndarray:
    return torch.from_numpy(np.ascontiguousarray(x, np.float32)).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)


def as_bf16(bits: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(bits).view(np.int16).copy()).view(torch.bfloat16)


def f32_bits(x) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(x, np.float32)).view(np.uint32)


# ---- the mock's report: code sizes and L1 (gdn_rows_launch_probe.py's helpers, for this probe's kernels)
def kernel_dirs() -> dict:
    cache = os.environ.get("TT_METAL_CACHE", "")
    return {stem: {d for d in glob.glob(f"{cache}/tt-metal-cache*/kernels/{stem}/*") if os.path.isdir(d)} for stem in STEMS}


def clear_kernels():
    for dirs in kernel_dirs().values():
        for d in dirs:
            subprocess.run(["rm", "-rf", d], check=True)


def elf_size(path: str) -> int:
    tool = Path(os.environ["TT_METAL_HOME"]) / "runtime" / "sfpi" / "compiler" / "bin" / "riscv-tt-elf-size"
    text, data, *_ = subprocess.run([str(tool), path], check=True, capture_output=True, text=True).stdout.splitlines()[1].split()
    return int(text) + int(data)


def code_sizes() -> dict:
    out = {}
    for stem, dirs in kernel_dirs().items():
        sizes = {}
        for d in dirs:
            for risc in ELF_RISCS:
                elf = Path(d) / risc / f"{risc}.elf"
                if elf.is_file():
                    sizes[risc] = max(sizes.get(risc, 0), elf_size(str(elf)))
        if sizes:
            out[stem] = {**{r: sizes[r] for r in ELF_RISCS if r in sizes}, "total": sum(sizes.values())}
    return out


def l1_tensors(mesh) -> tuple:
    from models.demos.blackhole.qwen38_flash_next.persistent.serving import prefill

    rows = [(a, n) for a, n in prefill.l1_map(mesh) if isinstance(a, int)]
    try:
        base = int(ttnn._ttnn.device.GetAllocatorBaseAddress(mesh, ttnn.BufferType.L1))
    except Exception:  # noqa: BLE001 - a report only
        base = None
    return sum(n for _, n in rows), (rows[0][0] if rows else None), base


class Case:
    """A case's starting state (host arrays a chip) and its rows' inputs."""

    def __init__(self, P: int, R: int, capacity: int, rng, z=None, layer: int = 3):
        self.P, self.R = P, R
        kv = np.zeros((fl.RING, capacity, 512), np.float32)
        kv[:, :P, :256] = rng.standard_normal((fl.RING, P, 256)) * SCALE["v"]
        kv[:, :P, 256:] = rng.standard_normal((fl.RING, P, 256)) * SCALE["k"]
        self.kv_bits = bf16_bits(kv)
        blocks = capacity // 4
        keys = np.zeros((blocks, 128), np.float32)
        keys[: P // 4] = rng.standard_normal((P // 4, 128)) * SCALE["keys"]
        self.key_bits = bf16_bits(keys)
        self.inputs = (rng.standard_normal((R, 2560)) * SCALE["input"]).astype(np.float32)
        raw = {p: (rng.standard_normal((fl.RING, 128)) * SCALE["raw"]).astype(np.float32) for p in range(P & ~3, P)}
        self.captured = []
        if z is not None:
            cap_kv, cap_keys = z[f"L{layer}_kv_bf16"], z[f"L{layer}_block_keys_bf16"]
            n = min(P, cap_kv.shape[1])
            self.kv_bits[:, :n] = cap_kv[:, :n]
            nb = min(P // 4, len(cap_keys), blocks)
            self.key_bits[:nb] = cap_keys[:nb]
            for p in ref.positions(z, layer):
                rec = ref.record(z, layer, p)
                if P <= p < P + R:
                    self.inputs[p - P] = rec["input"].reshape(-1)
                    self.captured.append(p)
                if p in raw:
                    raw[p] = rec["raw_key"].reshape(fl.RING, 128).astype(np.float32)
        self.rings = []
        for c in range(fl.RING):
            tile = np.zeros(1024, np.float32)
            for p, key in raw.items():
                s = p % 4
                tile[s * 128 : (s + 1) * 128] = key[c]
                tile[512 + s * 64 : 512 + (s + 1) * 64] = key[c][qstep.SWAP]
            self.rings.append(tile.tobytes())


class Rig:
    """The mesh's tensors and the two launches."""

    def __init__(self, mesh, layer: int, fixed: str, capacity: int, max_rows: int):
        self.mesh, self.layer, self.capacity = mesh, layer, capacity
        geo = bench.geometry(mesh, fl.R)
        hub2 = qstep.second_hub(geo)
        self.region = max(qstep.QH["REGION"], qr.H["REGION"])
        self.hub_t = fl.sharded_l1(mesh, [hub2], self.region)
        self.cos, self.sin = qstep.rope_tables(mesh, capacity)
        self.step = qstep.QsaStep(mesh, geo, self.hub_t.buffer_address(), self.region, [layer], fixed, self.cos, self.sin)
        self.rows = qr.RowsAttention(self.step)
        host_kv = np.zeros((fl.RING, 1, capacity, 512), np.uint16)
        self.cache = ttnn.from_torch(as_bf16(host_kv), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                     mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
        self.keys = ttnn.from_torch(as_bf16(np.zeros((1, 1, capacity // 4, 128), np.uint16)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        self.block1 = osh.upload_sharded(mesh, torch.zeros((1, 1, 1, 2560)))
        self.block_rows = {r: osh.upload_sharded(mesh, torch.zeros((1, 1, r, 2560))) for r in range(1, max_rows + 1)}
        self.out_rows = {r: osh.upload_sharded(mesh, torch.zeros((1, 1, r, 2560))) for r in range(1, max_rows + 1)}
        for t in [self.cache, self.keys, self.block1, *self.block_rows.values(), *self.out_rows.values()]:
            if t.buffer_address() % 64:
                raise RuntimeError("a tensor is not 64-byte aligned in DRAM")
        # union: the stand-ins for the route hubs, the idle cores after set B's and the aggregators'
        self.receivers = qr.idle_cores(geo)[qr.CORES + qr.R_MAX : qr.CORES + 2 * qr.R_MAX]
        if len(self.receivers) < qr.R_MAX or RECV_RECEIPT + 16 > self.region:
            raise RuntimeError("no room for the stand-in route hubs")
        self.union_out = False  # main sets it from --union-out

    def set_rects(self, n: int):
        """The QSA hub's multicast rectangles for the launches built next, one-row and at R rows: 4, geometry's, or 3, the same
        cores with column 6 and columns 7 to 10 as one (QsaStep.three_rects).  The binaries are the same; the hub's arguments
        carry the rectangles."""

        if n not in RECTS:
            raise ValueError(f"the QSA hub multicasts to {sorted(RECTS)} rectangles, not {n}")
        self.step.three_rects = n == 3

    def form_kwargs(self, form: tuple, R: int) -> dict:
        """qsa_rows.program's switches for a form; with union, S at the span's base, the handoff to the stand-ins and R words of S
        (each row's first gated word) to zero."""

        split, deep, agg, xg, union, cuts = form
        kw = dict(split=split, deep=deep, agg=agg, xg=xg, cuts=cuts)
        if union:
            base = self.step.base
            sreg = base + qr.U["SPAN"]
            geo = self.step.geo
            one = bool(cuts & qr.CUT_OUT)  # the row in one write
            kw.update(union=True, s_base=sreg, zero_words=[sreg + qr.S["ACT"] + r * qr.ACT_ROW for r in range(R)],
                      handoff=qr.Handoff(hubs=[geo.noc[c] for c in self.receivers], attn=base + RECV_ATTN, stage=0 if one else base + RECV_STAGE,
                                         receivers=self.receivers, receipt=base + RECV_RECEIPT))
        return kw

    def writes_out(self, form: tuple) -> bool:
        """Whether a form writes the output tensor: always without union; with union, unless it hands the rows over with cut 1 (the
        rows program writes none), and always with --union-out."""

        return not form[4] or not form[5] & qr.CUT_OUT or self.union_out

    def clear_receivers(self):
        for d in self.step.geo.device_ids:
            for c in self.receivers:
                qstep.write(d, self.step.geo.noc[c], self.step.base + RECV_ATTN, bytes(RECV_RECEIPT - RECV_ATTN + 16))

    def receipts(self, R: int) -> np.ndarray:
        """[chips, rows, 4] the stand-ins' receipts: the clock at the wake, the count each saw, its semaphore's address, the clock once
        its row was in place."""

        geo = self.step.geo
        return np.stack([np.stack([np.frombuffer(qstep.read(d, geo.noc[c], self.step.base + RECV_RECEIPT, 16), np.uint32) for c in self.receivers[:R]])
                         for d in geo.device_ids])

    def handed_rows(self, R: int) -> np.ndarray:
        """[R, 2560] the rows as the stand-ins hold them at ATTN once in place (the four chips' 640 values each), as float32 bits."""

        geo = self.step.geo
        got = np.zeros((R, 2560), np.uint32)
        for r in range(R):
            for c, d in enumerate(geo.device_ids):
                row = np.frombuffer(qstep.read(d, geo.noc[self.receivers[r]], self.step.base + RECV_ATTN, 1280), np.uint16)
                got[r, c * 640 : (c + 1) * 640] = row.astype(np.uint32) << 16
        return got

    def handoff_check(self, R: int, ref_bits: np.ndarray, zero_words: list[int]) -> dict:
        """After a union launch: each stand-in's row against the reference's (its chip's 640 values), each semaphore's count, and the
        zeroed words on every streamer and stand-in."""

        geo = self.step.geo
        rec = self.receipts(R)
        handed = self.handed_rows(R)
        equal, sems = [], []
        for r in range(R):
            equal.append(bool(np.array_equal(handed[r], ref_bits[r])))
            sems.append([int(np.frombuffer(qstep.read(d, geo.noc[self.receivers[r]], int(rec[c, r, 2]), 4), np.uint32)[0]) if int(rec[c, r, 2]) else 0
                         for c, d in enumerate(geo.device_ids)])
        nonzero = 0
        for d in geo.device_ids:
            for core in list(geo.streamers) + list(self.receivers[:R]):
                nonzero += sum(int(np.frombuffer(qstep.read(d, geo.noc[core], w, 4), np.uint32)[0]) != 0 for w in zero_words)
        return {"bytes": equal, "sems": sems, "zero_words_nonzero": nonzero, "receipt_clocks": rec[:, :, 0].tolist(), "handed": handed,
                "pass": all(equal) and all(s == 1 for row in sems for s in row) and nonzero == 0}

    def load(self, case: Case):
        host = ttnn.from_torch(as_bf16(case.kv_bits.reshape(fl.RING, 1, self.capacity, 512)), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                               mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))
        ttnn.copy_host_to_device_tensor(host, self.cache)
        host = ttnn.from_torch(as_bf16(case.key_bits.reshape(1, 1, -1, 128)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
        ttnn.copy_host_to_device_tensor(host, self.keys)

    def put(self, tensor, rows: np.ndarray):
        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE

        host = ttnn.from_torch(torch.from_numpy(rows.reshape(1, 1, -1, 2560)).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=MESH_SHAPE, dims=(None, 3)))
        ttnn.copy_host_to_device_tensor(host, tensor)

    def cache_bits(self) -> np.ndarray:
        return np.stack([ttnn.to_torch(t).view(torch.int16).numpy().reshape(self.capacity, 512) for t in ttnn.get_device_tensors(self.cache)]).view(np.uint16)

    def key_bits(self) -> np.ndarray:
        return np.stack([ttnn.to_torch(t).view(torch.int16).numpy().reshape(-1, 128) for t in ttnn.get_device_tensors(self.keys)]).view(np.uint16)

    def one(self, P: int, timeout: float):
        prog = self.rows.one_program(0, P, self.cache, self.keys, self.block1)
        ts = [self.block1, self.cache, self.keys, self.step.strips[self.layer]["tensor"], self.step.cos, self.step.sin, self.step.wstore,
              self.step.zeros, self.step.position_tensor, self.step.out]
        return prog, ts

    def run(self, prog, ts, timeout: float, what: str, on_hang=None) -> float:
        t0 = time.perf_counter()
        guarded(self.mesh, lambda: ttnn.generic_op(ts, prog), timeout, what, on_hang)
        return time.perf_counter() - t0


def compare(got, want) -> dict:
    got, want = np.asarray(got), np.asarray(want)
    n = int(np.count_nonzero(got != want)) if got.shape == want.shape else -1
    return {"equal": n == 0, "differing": n, "of": int(want.size)}


def kv_detail(got: np.ndarray, want: np.ndarray, others: dict) -> dict:
    """A differing cache row ([chips, 512] bf16 bits: V in 0..255, the key in 256..511, its first 64 values rotated)."""

    g, w = ref.bf16(got).astype(np.float64), ref.bf16(want).astype(np.float64)
    bad = got != want
    with np.errstate(invalid="ignore"):
        diff = np.abs(g - w)
    same = lambda part: [name for name, o in others.items() if np.array_equal(got[:, part], o[:, part])]
    return {"max_abs": float(np.nanmax(diff)) if np.isfinite(diff).any() else None, "max_ref": float(np.abs(w).max()),
            "zero": int((got == 0).sum()), "nonfinite": int((~np.isfinite(g)).sum()), "of": int(got.size),
            "V": int(bad[:, :256].sum()), "K_rotated": int(bad[:, 256:320].sum()), "K_rest": int(bad[:, 320:].sum()),
            "by_chip": bad.sum(1).tolist(), "by_tile": bad.reshape(len(bad), 16, 32).sum(2).tolist(),
            "equals": same(slice(0, 512)), "V_equals": same(slice(0, 256)), "K_equals": same(slice(256, 512))}


def out_detail(got: np.ndarray, want: np.ndarray, others: dict) -> dict:
    """A differing output row (fp32 bits, [2560]: 640 a chip)."""

    g, w = got.view(np.float32).astype(np.float64), want.view(np.float32).astype(np.float64)
    bad = got != want
    with np.errstate(invalid="ignore"):
        diff = np.abs(g - w)
    return {"max_abs": float(np.nanmax(diff)) if np.isfinite(diff).any() else None, "max_ref": float(np.abs(w).max()),
            "zero": int((got == 0).sum()), "nonfinite": int((~np.isfinite(g)).sum()), "by_chip": bad.reshape(fl.RING, -1).sum(1).tolist(),
            "equals": [name for name, o in others.items() if np.array_equal(got, o)]}


def window_parts(buf: bytes) -> dict:
    """A front window's pieces (the one-row layout from qstep.QH["SLOT"]): the projections before the norms and rotations
    (index query, key, value, six queries, the gate), the swapped pairs, the scaler tile, the rotation weights, cos | sin."""

    f, u = np.frombuffer(buf, np.float32), np.frombuffer(buf, np.uint32)
    at = lambda key: (qstep.QH[key] - qstep.QH["SLOT"]) // 4
    slot = lambda i: f[i * 1024 : (i + 1) * 1024]
    gatef = f[at("GATEF") : at("GATEF") + 2048]
    return {"iq_raw": slot(qstep.S_IQ)[:128], "k_raw": slot(qstep.S_K)[256:512], "v_raw": slot(qstep.S_V)[:256],
            "q_raw": np.stack([slot(qstep.S_Q + h)[:256] for h in range(6)]), "gate": np.concatenate([gatef[:1024], gatef[1024:1536]]),
            "pairs": f[at("SS") : at("SS") + 512], "ones": u[at("ONES") : at("ONES") + 512], "rot_w": f[at("W") : at("W") + 1024],
            "cos_sin": f[at("CS") : at("CS") + 256]}


def window_diff(got: list[bytes], want: list[bytes]) -> dict:
    """Per piece: the words that differ over the four chips (the launch at R rows against the one-row launch)."""

    g, w = [window_parts(b) for b in got], [window_parts(b) for b in want]
    return {k: int(sum(np.count_nonzero(np.asarray(gc[k]).view(np.uint32) != np.asarray(wc[k]).view(np.uint32)) for gc, wc in zip(g, w))) for k in g[0]}


def host_projections(rig: Rig, x: np.ndarray) -> list[dict]:
    """The projections on the host (float32, the weights as the device holds them; qstep.QsaStep.examine's): a dict a chip."""

    held = rig.step.mats(rig.layer)[2]
    x32 = ref.bf16(bf16_bits(x)).astype(np.float32)
    outs = [(held[c] @ x32).astype(np.float64) for c in range(fl.RING)]
    return [{"iq_raw": o[:128], "rawk": o[128:256], "k_raw": o[256:512], "v_raw": o[512:768], "q_raw": o[768:2304].reshape(6, 256), "gate": o[2304:]}
            for o in outs]


def dump_row(rig: Rig, case: Case, r: int, got_win: list[bytes], ref_win: list[bytes], raw_got: list[bytes], ref_ring: list[bytes], extra: dict,
             path: Path) -> dict:
    """Row r's projections before the norms and rotations, the launch at R rows and the one-row launch, against the host."""

    p = case.P + r
    host = host_projections(rig, case.inputs[r])
    got = [window_parts(b) for b in got_win]
    want = [window_parts(b) for b in ref_win]
    for c in range(fl.RING):
        got[c]["rawk"] = np.frombuffer(raw_got[c], np.float32)[r * qr.RAW_ROW // 4 : r * qr.RAW_ROW // 4 + 128]
        want[c]["rawk"] = np.frombuffer(ref_ring[c], np.float32)[(p % 4) * 128 : (p % 4) * 128 + 128]
    rep = {}
    for name in ("iq_raw", "rawk", "k_raw", "v_raw", "q_raw", "gate"):
        h = np.concatenate([np.ravel(host[c][name]) for c in range(fl.RING)])
        gr = np.concatenate([np.ravel(got[c][name]).astype(np.float64) for c in range(fl.RING)])
        wr = np.concatenate([np.ravel(want[c][name]).astype(np.float64) for c in range(fl.RING)])
        rep[name] = {"rows_vs_one_row_differing": int(np.count_nonzero(gr.astype(np.float32).view(np.uint32) != wr.astype(np.float32).view(np.uint32))),
                     "rows_vs_host": float(np.max(np.abs(gr - h))), "one_row_vs_host": float(np.max(np.abs(wr - h))), "host_max": float(np.max(np.abs(h)))}
    arrays = {f"rows_window_chip{c}": np.frombuffer(got_win[c], np.uint8) for c in range(fl.RING)}
    arrays.update({f"one_row_window_chip{c}": np.frombuffer(ref_win[c], np.uint8) for c in range(fl.RING)})
    arrays.update({f"host_{name}": np.stack([np.ravel(host[c][name]) for c in range(fl.RING)]) for name in host[0]})
    arrays.update({k: np.asarray(v) for k, v in extra.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return rep


BASE_FORM = (1, False, False, False, False, 0)
# the stand-ins for the route hubs (union): where a row's output lands on one (ATTN: a tile's 32 values in 64 bytes; STAGE: the
# split form's second halves), and its receipt (the clock at the wake, the count it saw, the
# semaphore's address, the clock once the row is in place), from the region's base on an idle core
RECV_ATTN, RECV_STAGE, RECV_RECEIPT = 589824, 589824 + 2048, 589824 + 4096


def parse_forms(text: str) -> list[tuple[int, bool, bool, bool, bool, int]]:
    """"split:deep[:agg[:xg[:union[:cuts]]]][,..]" -> [(split, deep, agg, xg, union, cuts)]."""

    forms = []
    for item in text.split(","):
        parts = item.split(":") + ["0", "0", "0", "0", "0"]
        forms.append((int(parts[0]), *(bool(int(v or 0)) for v in parts[1:5]), int(parts[5] or 0)))
        if forms[-1][0] not in (1, 2):
            raise SystemExit(f"form {item}: split 1 or 2")
        try:
            qr.check_cuts(forms[-1][5], forms[-1][1], forms[-1][2])
        except ValueError as e:
            raise SystemExit(f"form {item}: {e}") from None
    return forms


def form_name(form: tuple) -> str:
    return (f"split {form[0]} deep {int(form[1])} agg {int(form[2])} xg {int(form[3])} union {int(form[4])}"
            + (f" cuts {form[5]}" if form[5] else ""))


def form_key(form: tuple) -> str:
    if form == BASE_FORM:
        return ""
    return f"_split{form[0]}_deep{int(form[1])}_agg{int(form[2])}_xg{int(form[3])}_union{int(form[4])}" + (f"_cuts{form[5]}" if form[5] else "")


def list_detail(got: np.ndarray, want: np.ndarray) -> dict:
    """Where a row's kept blocks (sorted) differ from the reference's: the counts, the first index that differs, and the blocks
    missing from the row's list and the extra ones (how many, and the first few)."""

    got, want = np.asarray(got), np.asarray(want)
    n = min(len(got), len(want))
    neq = np.nonzero(got[:n] != want[:n])[0]
    first = int(neq[0]) if len(neq) else (n if len(got) != len(want) else None)
    missing, extra = np.setdiff1d(want, got), np.setdiff1d(got, want)
    return {"count": int(len(got)), "ref_count": int(len(want)), "first": first, "missing": int(len(missing)), "missing_first": missing[:8].tolist(),
            "extra": int(len(extra)), "extra_first": extra[:8].tolist()}


def selection_detail(sel: list, base: list | None, r: int, agg_counts: np.ndarray | None) -> dict:
    """A row's selection on the hubs (RowsAttention.selection) against the base form's in the same case, when it ran: the key,
    each round's prefix and need (chip 0's; every chip decides alike), each chip's quotas (their sum, and the first core that
    differs); and with agg, each round's counts summed over the cores and the chips, as the hub decided on them."""

    me = [chip[r] for chip in sel]
    out = {"key": me[0]["key"], "rounds": me[0]["rounds"], "quota_sums": [sum(c["quotas"]) for c in me],
           "chips_agree": all(c["key"] == me[0]["key"] and c["rounds"] == me[0]["rounds"] for c in me)}
    if base is not None:
        b = [chip[r] for chip in base]
        out["base_key"], out["base_rounds"], out["base_quota_sums"] = b[0]["key"], b[0]["rounds"], [sum(c["quotas"]) for c in b]
        out["first_round_differing"] = next((k for k in range(qr.ROUNDS) if me[0]["rounds"][k] != b[0]["rounds"][k]), None)
        out["quotas_first_differing"] = [next((j for j in range(qr.CORES) if m["quotas"][j] != bb["quotas"][j]), None) for m, bb in zip(me, b)]
    if agg_counts is not None:
        out["agg_sums"] = agg_counts.astype(np.int64).sum(axis=(0, 2)).tolist()  # [rounds][16]
    return out


def union_stats(lists: list) -> dict:
    """The R rows' kept blocks (the references'): each row's count, the union's, and each row's overlap with the row before."""

    sets = [set(np.asarray(x).tolist()) for x in lists]
    union = set().union(*sets)
    return {"kept": [len(x) for x in sets], "union": len(union), "read": sum(len(x) for x in sets),
            "overlap_prev": [len(sets[r] & sets[r - 1]) for r in range(1, len(sets))]}


def guarded(mesh, fn, timeout: float, what: str, on_hang=None):
    """oneshot.guarded, and on a launch that does not come back, ``on_hang()`` first: the cores' stamps and pacing words, read
    over the cluster while the launch hangs (its own 90 s at most), then exit 3 for a board reset."""

    import threading

    box = {}

    def work():
        try:
            box["value"] = fn()
            ttnn.synchronize_device(mesh)
        except BaseException as error:  # noqa: BLE001
            box["error"] = error

    th = threading.Thread(target=work, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        print(f"WATCHDOG: {what} did not finish in {timeout:.0f} s; exiting 3 for a board reset", flush=True)
        if on_hang is not None:
            pm = threading.Thread(target=on_hang, daemon=True)
            pm.start()
            pm.join(90)
        os._exit(3)
    if "error" in box:
        raise box["error"]
    return box.get("value")


HUB_PER_ROW, HUB_PER_ROUND = ("FRONT", "PART", "GATE"), ("HIST", "SUMS", "XH", "ROUND")
CORE_PER_ROW, CORE_PER_ROUND = ("TN_GATHER", "TB_PFREE", "TB_SENT", "TT_TILIZE", "TT_EXP", "TT_PRODUCT"), ("TB_HIST",)


def word_labels(table: dict, per_row: tuple, per_round: tuple) -> dict[int, str]:
    """A stamp table's word index -> its name (a per-row or per-round name with its row or round)."""

    out = {}
    for name, w in table.items():
        if name == "WORDS":
            continue
        if name in per_row:
            out.update({w + r: f"{name} {r}" for r in range(qr.R_MAX)})
        elif name in per_round:
            out.update({w + k: f"{name} {k}" for k in range(qr.ROUNDS)})
        else:
            out[w] = name
    return out


def breakdown(rig: Rig, R: int, split: int, mhz: float, agg: bool = False, union: bool = False, cuts: int = 0) -> dict:
    """The last launch at R rows, phase by phase: a chip's hub stamps and its cores' stamps as us from that chip's hub start
    (None: a phase not run).  Per chip: "hub" (STAMP's names, per-row and per-round ones as lists; with union, HANDOFF and
    IN_PLACE a row: when the stand-in for route hub r woke and when its row was in place; with cut 4, FRONT_COMPUTE a row: the
    hub's compute's front, its unpacker's start once the row's token is in and its packer's end, and PREP_READS and PREP_WRITTEN:
    the BRISC's preparation, its reads in and its tables and scaler tiles written; with cuts 4 and 2048, SECOND_COMPUTE: the second
    halves on the hub's compute, start and end, SECOND_SENT: the BRISC's last second half sent, SECOND_EARLY: how many it had sent
    before the lists), "cores" (a TRACE name: [slowest, its core, fastest] over the cores that ran it;
    per-row ones from the set that ran the row; with agg, AGG_SUMS a round and AGG_LIST: the aggregators' sends), "segments"."""

    rows, geo = rig.rows, rig.step.geo
    T, C = qr.STAMP, qr.TRACE
    hubs = rows.stamps()
    receipts = rig.receipts(R) if union else None
    fronts = rows.front_trace() if cuts & qr.CUT_FTRACE else None
    sets = [rows.trace(geo.streamers)] + ([rows.trace(qr.set_b_cores(geo))] if split == 2 else [])
    aggs = rows.trace(qr.agg_cores(geo)[:R]) if agg else None
    out = []
    for c, hub in enumerate(hubs):
        t0 = int(hub[T["START"]])
        rel = lambda v: None if int(v) == 0 else ((int(v) - t0) % (1 << 32)) / mhz
        h = {}
        for name, w in T.items():
            if name == "WORDS":
                continue
            if name in HUB_PER_ROW:
                h[name] = [rel(hub[w + r]) for r in range(R)]
            elif name in HUB_PER_ROUND:
                h[name] = [rel(hub[w + k]) for k in range(qr.ROUNDS)]
            else:
                h[name] = rel(hub[w])
        if receipts is not None:
            h["HANDOFF"] = [rel(receipts[c, r, 0]) for r in range(R)]
            h["IN_PLACE"] = [rel(receipts[c, r, 3]) for r in range(R)]
        if fronts is not None:
            h["FRONT_COMPUTE"] = [[rel(fronts[c][2 * r]), rel(fronts[c][2 * r + 1])] for r in range(R)]
            h["PREP_READS"], h["PREP_WRITTEN"] = rel(fronts[c][qr.C_PREP]), rel(fronts[c][qr.C_PREP + 1])
            if cuts & qr.CUT_PHASED:
                h["SECOND_COMPUTE"] = [rel(fronts[c][qr.C_SECOND]), rel(fronts[c][qr.C_SECOND + 1])]
                h["SECOND_SENT"], h["SECOND_EARLY"] = rel(fronts[c][qr.C_SECOND + 2]), int(fronts[c][qr.C_SECOND + 3])

        def spread(words):
            vals = [(rel(v), j) for j, v in enumerate(words) if int(v) != 0]
            if not vals:
                return None
            slow, fast = max(vals), min(vals)
            return [round(slow[0], 2), slow[1], round(fast[0], 2)]

        cores = {}
        for name, w in C.items():
            if name == "WORDS":
                continue
            if name in CORE_PER_ROW:
                cores[name] = [spread(sets[(r % split) if split == 2 else 0][c, :, w + r]) for r in range(R)]
            elif name in CORE_PER_ROUND:
                cores[name] = [spread(sets[0][c, :, w + k]) for k in range(qr.ROUNDS)]
            else:
                cores[name] = spread(sets[0][c, :, w])
                if name in ("TN_ATTN", "TB_ATTN", "TT_ATTN") and split == 2:
                    cores[name + "_B"] = spread(sets[1][c, :, w])
        if aggs is not None:
            cores["AGG_SUMS"] = [spread(aggs[c, :, C["TB_HIST"] + k]) for k in range(qr.ROUNDS)]
            cores["AGG_LIST"] = spread(aggs[c, :, C["TB_EMIT"]])
        seg = {}
        if None not in (h["XIN"], h["PROJ"], h["SCORES"], h["EMIT"], h["LISTS"], h["OUTP"], h["END"]) and None not in h["FRONT"] + h["GATE"]:
            rounds = []
            before = h["SCORES"]
            for k in range(qr.ROUNDS):
                if None in (h["HIST"][k], h["SUMS"][k], h["XH"][k], h["ROUND"][k]):
                    break
                rounds.append({"cores": h["HIST"][k] - before, "sums": h["SUMS"][k] - h["HIST"][k], "exchange": h["XH"][k] - h["SUMS"][k],
                               "decide": h["ROUND"][k] - h["XH"][k]})
                before = h["ROUND"][k]
            lists = None
            if None not in (h["MERGE"], h["XI"]):
                lists = {"quotas_and_emit": h["EMIT"] - before, "merge": h["MERGE"] - h["EMIT"], "exchange": h["XI"] - h["MERGE"],
                         "multicast": h["LISTS"] - h["XI"]}
            seg = {"input": h["XIN"], "projections": h["PROJ"] - h["XIN"], "fronts": h["FRONT"][-1] - h["PROJ"],
                   "front_a_row": [h["FRONT"][r] - (h["FRONT"][r - 1] if r else h["PROJ"]) for r in range(R)],
                   "index_queries_and_scores": h["SCORES"] - h["FRONT"][-1], "rounds": rounds, "lists": lists,
                   "selection": h["LISTS"] - h["FRONT"][-1], "attention": h["GATE"][-1] - h["LISTS"], "attention_first_row": h["GATE"][0] - h["LISTS"],
                   "attention_a_further_row": (h["GATE"][-1] - h["GATE"][0]) / (R - 1) if R > 1 else None,
                   "gate_a_row": [h["GATE"][r] - h["PART"][r] for r in range(R)],
                   "output_projection": h["OUTP"] - h["GATE"][-1], "output": h["END"] - h["OUTP"], "total": h["END"]}
        out.append({"hub": h, "cores": cores, "segments": seg})
    return {"split": split, "chips": out}


def print_breakdown(what: str, form: tuple, b: dict, R: int):
    f = lambda v: "-" if v is None else f"{v:.1f}"
    g = lambda v: "-" if v is None else f"{v[0]:.1f} (c{v[1]}) / {v[2]:.1f}"
    c0 = b["chips"][0]
    h, k, seg = c0["hub"], c0["cores"], c0["segments"]
    p = lambda text: print(f"{TAG}     {text}", flush=True)
    print(f"{TAG}   breakdown {what} ({form_name(form)}), chip 0, us from the hub's start; a core phase: slowest (core) / fastest", flush=True)
    p(f"hub: in {f(h['IN'])} | xin {f(h['XIN'])} | prep {f(h['PREP'])} | proj {f(h['PROJ'])} | fronts " + " ".join(f(v) for v in h["FRONT"])
      + f" | xq {f(h['XQ'])} | scores {f(h['SCORES'])} | rounds (hist in / sums / exchanged / decided) "
      + ", ".join(f"{f(a_)}/{f(b_)}/{f(c_)}/{f(d_)}" for a_, b_, c_, d_ in zip(h["HIST"], h["SUMS"], h["XH"], h["ROUND"]))
      + f" | emit {f(h['EMIT'])} | merged {f(h['MERGE'])} | exchanged {f(h['XI'])} | lists {f(h['LISTS'])}")
    p(f"streamers: proj weights in {g(k['TN_PROJ'])}, packed {g(k['TT_PROJ'])}, sent {g(k['TB_PROJ'])} | keys in {g(k['TN_KEYS'])} | scores "
      f"packed {g(k['TT_SCORES'])}, sent {g(k['TB_SCORES'])} | hist sent " + ", ".join(g(v) for v in k["TB_HIST"])
      + f" | emit {g(k['TB_EMIT'])} | all weights in {g(k['TN_STRIP'])}")
    if "AGG_SUMS" in k:
        p("aggregators (slowest (row) / fastest): sums sent " + ", ".join(g(v) for v in k["AGG_SUMS"]) + f" | list sent {g(k['AGG_LIST'])}")
    p(f"attention seen: NCRISC {g(k['TN_ATTN'])}, TRISC {g(k['TT_ATTN'])}, BRISC {g(k['TB_ATTN'])}"
      + (f"; set B: NCRISC {g(k.get('TN_ATTN_B'))}, TRISC {g(k.get('TT_ATTN_B'))}, BRISC {g(k.get('TB_ATTN_B'))}" if b["split"] == 2 else ""))
    for r in range(R):
        p(f"row {r}{' (set B)' if b['split'] == 2 and r % 2 else ''}: gathered {g(k['TN_GATHER'][r])} | tilized {g(k['TT_TILIZE'][r])} | exp "
          f"{g(k['TT_EXP'][r])} | product {g(k['TT_PRODUCT'][r])} | pfree {g(k['TB_PFREE'][r])} | sent {g(k['TB_SENT'][r])} | hub: partials in "
          f"{f(h['PART'][r])}, gated {f(h['GATE'][r])}")
    p(f"out: xg {f(h['XG'])} | outs packed {g(k['TT_OUTS'])}, sent {g(k['TB_OUTS'])} | outp {f(h['OUTP'])}"
      + (f" | zeros sent {f(h['ZEROS'])} | row 0 summed {f(h['ROW0'])}" if h.get("ZEROS") is not None else "")
      + f" | rows out {f(h['OUT'])} | end {f(h['END'])}"
      + (" | route hubs woke " + " ".join(f(v) for v in h["HANDOFF"]) + ", rows in place " + " ".join(f(v) for v in h["IN_PLACE"])
         if "HANDOFF" in h else ""))
    if "PREP_READS" in h:
        p(f"preparation (the hub's BRISC, from xin {f(h['XIN'])}): reads in {f(h['PREP_READS'])}, tables and scaler tiles written "
          f"{f(h['PREP_WRITTEN'])}, the ring copied {f(h['PREP'])}; the projections in {f(h['PROJ'])}")
    if "FRONT_COMPUTE" in h:
        ends = [b_ for _, b_ in h["FRONT_COMPUTE"]]
        p("fronts on the hub's compute (the unpacker's start - the packer's end, then the time since the row before's end): " + "; ".join(
            f"row {r} {f(a_)}-{f(b_)} ({f(b_ - ends[r - 1]) if r and None not in (b_, ends[r - 1]) else f(b_ - a_) if None not in (a_, b_) else '-'})"
            for r, (a_, b_) in enumerate(h["FRONT_COMPUTE"])))
    if "SECOND_COMPUTE" in h:
        a_, b_ = h["SECOND_COMPUTE"]
        p(f"second halves on the hub's compute (cut 2048): {f(a_)}-{f(b_)} ({f(b_ - a_) if None not in (a_, b_) else '-'}); the last row's "
          f"cache row and queries sent {f(h['SECOND_SENT'])}, {h['SECOND_EARLY']} of {R} before the last drain (before the lists exchange)")
    if seg:
        rounds = "; ".join(f"{i}: cores {f(v['cores'])}, sums {f(v['sums'])}, exchange {f(v['exchange'])}, decide {f(v['decide'])}"
                           for i, v in enumerate(seg["rounds"])) or "none"
        li = seg["lists"]
        lists = (f"quotas and emit {f(li['quotas_and_emit'])}, merge {f(li['merge'])}, exchange {f(li['exchange'])}, multicast {f(li['multicast'])}"
                 if li else "-")
        p(f"segments: input {f(seg['input'])}, projections {f(seg['projections'])}, fronts {f(seg['fronts'])} ("
          + " ".join(f(v) for v in seg["front_a_row"]) + f"), index queries and scores {f(seg['index_queries_and_scores'])}, selection "
          f"{f(seg['selection'])}, attention {f(seg['attention'])} (first row {f(seg['attention_first_row'])}, then {f(seg['attention_a_further_row'])} "
          "a row; the hub's sums and gate a row " + " ".join(f(v) for v in seg["gate_a_row"]) + f"), output projection {f(seg['output_projection'])}, "
          f"output {f(seg['output'])}; total {f(seg['total'])} (chips: " + " ".join(f(ch['segments'].get('total')) for ch in b["chips"]) + ")")
        p(f"selection: rounds {rounds} | lists: {lists}")


def post_mortem(rig: Rig, R: int, form: tuple):
    """After a launch at R rows hangs (the launch still on the cores): each chip's hub stamps in cycles from its start (a phase
    not reached is left out), the exchange index the BRISC last gave the NCRISC, with CUT_FTRACE the compute's front stamps
    (with CUT_PHASED its second halves, the BRISC's last second half sent and how many it had sent before its last drain), with
    CUT_TTRACE the last point of the fronts each of the compute's three threads passed, and
    for set A, set B and the aggregators GO, the pacing words, the row flags and how many cores reached each of their stamps;
    then the hub core's RISCs (hub_risc_state)."""

    try:
        geo, base, sreg = rig.step.geo, rig.step.base, rig.rows.sreg
        hub_names = word_labels(qr.STAMP, HUB_PER_ROW, HUB_PER_ROUND)
        core_names = word_labels(qr.TRACE, CORE_PER_ROW, CORE_PER_ROUND)
        S = qr.S
        for c, d in enumerate(geo.device_ids):
            hub = np.frombuffer(qstep.read(d, geo.ctrl_noc, base + qstep.QH["STAMP"], 4 * qr.STAMP["WORDS"]), np.uint32)
            t0 = int(hub[0])
            reached = ", ".join(f"{hub_names.get(w, w)} {(int(v) - t0) % (1 << 32)}" for w, v in enumerate(hub) if int(v) and w)
            print(f"{TAG} hang, chip {c}: hub stamps (cycles from its start): {reached}", flush=True)
            nc = int(np.frombuffer(qstep.read(d, geo.ctrl_noc, base + QH_NC, 4), np.uint32)[0])
            note = f"{TAG}   hub: the exchange index given to the NCRISC {nc}"
            if form[5] & qr.CUT_FTRACE:
                w = np.frombuffer(qstep.read(d, geo.ctrl_noc, base + qr.H_CTRACE, 4 * qr.C_WORDS), np.uint32)
                rel = lambda v: str((int(v) - t0) % (1 << 32)) if int(v) else "-"
                note += "; compute fronts " + ", ".join(f"row {r} {rel(w[2 * r])}-{rel(w[2 * r + 1])}" for r in range(R))
                note += f"; preparation {rel(w[qr.C_PREP])} {rel(w[qr.C_PREP + 1])}"
                if form[5] & qr.CUT_PHASED:
                    note += (f"; second halves {rel(w[qr.C_SECOND])}-{rel(w[qr.C_SECOND + 1])}, the last row sent {rel(w[qr.C_SECOND + 2])}, "
                             f"{int(w[qr.C_SECOND + 3])} of {R} sent before the last drain")
            if form[5] & qr.CUT_TTRACE:
                t = np.frombuffer(qstep.read(d, geo.ctrl_noc, base + qr.H_TTRACE, 4 * qr.C_THREADS), np.uint32)
                note += "; threads: " + ", ".join(f"{name} {qr.where(int(v))}" for name, v in zip(("unpacker", "math", "packer"), t))
            print(note, flush=True)
            sets = [("set A", list(geo.streamers))]
            sets += [("set B", qr.set_b_cores(geo))] if form[0] == 2 else []
            sets += [("aggregators", qr.agg_cores(geo)[:R])] if form[2] else []
            for name, cores in sets:
                words = np.stack([np.frombuffer(qstep.read(d, geo.noc[x], sreg, S["FLAG"] + 64), np.uint32) for x in cores])
                trace = np.stack([np.frombuffer(qstep.read(d, geo.noc[x], sreg + S["TRACE"], 4 * qr.TRACE["WORDS"]), np.uint32) for x in cores])
                vals = lambda off: sorted(set(int(v) for v in words[:, off // 4]))
                flags = [sorted(set(hex(int(v)) for v in words[:, S["FLAG"] // 4 + r])) for r in range(R)]
                counts = ", ".join(f"{core_names.get(w, w)} {int((trace[:, w] != 0).sum())}" for w in range(trace.shape[1]) if (trace[:, w] != 0).any())
                print(f"{TAG}   {name} ({len(cores)} cores): GO {vals(S['GO'])}, PFREE {vals(S['PFREE'])}, PFREE_B {vals(S['PFREE_B'])}, "
                      f"PB {vals(S['PB'])}, PA {vals(S['PA'])}, flags {flags}; cores past each stamp: {counts}", flush=True)
            if form[4]:
                woke = [int(np.frombuffer(qstep.read(d, geo.noc[x], base + RECV_RECEIPT, 16), np.uint32)[1]) for x in rig.receivers[:R]]
                print(f"{TAG}   stand-in route hubs: the count each woke on (0: no handoff yet) {woke}", flush=True)
    except Exception as error:  # noqa: BLE001 - a report only
        print(f"{TAG} hang: the post-mortem read failed: {error!r}", flush=True)
    try:
        hub_risc_state(rig)
    except Exception as error:  # noqa: BLE001 - a report only
        print(f"{TAG} hang: the hub's RISCs could not be read: {error!r}", flush=True)


def hub_risc_state(rig: Rig):
    """Each chip's hub core read over the NoC with its RISCs left running (risc_state.py): each RISC's program counter, placed in
    the hub kernel's code, the CBs' page counts, and each compute thread's Tensix front end (the instruction at its head and what
    stalls it); then, half a second later, whether a program counter or a count moved.  The raw values and each RISC's local
    memory go to --out (hang-hub-<time>.npz)."""

    import struct

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import risc_state as rs

    geo = rig.step.geo
    x, y = geo.ctrl_noc
    known = rs.signal_map()
    signals = {}
    for n in range(len(rs.THREADS)):
        signals.update(rs.thread_signals(known, n))
    home = os.environ["TT_METAL_HOME"]
    cache = os.environ.get("TT_METAL_CACHE", "")
    placer = rs.Placer(kernel_dirs()["qsa_rows_hub_kernel"], Path(home) / "runtime" / "sfpi" / "compiler" / "bin",
                       glob.glob(f"{cache}/tt-metal-cache*/firmware"))
    ops = rs.opcodes(home)
    names = {**dict(enumerate(HUB_CBS)), qr.PA_CB: "PA", qr.PB_CB: "PB"}
    cores, dump = [], {}
    for c, d in enumerate(geo.device_ids):
        core = rs.Core(lambda a, d=d: ttnn.cluster.read_reg(d, x, y, a),
                       lambda a, v, d=d: ttnn.cluster.write_to_core_immediate(d, x, y, a, struct.pack("<I", v)),
                       lambda a, n, d=d: qstep.read(d, (x, y), a, n))
        lines, raw = rs.report(core, placer, names, signals, ops, f"{TAG}   hub chip {c}")
        for line in lines:
            print(line, flush=True)
        cores.append((core, raw))
        dump[f"chip{c}_pcs"] = np.asarray(raw["pcs"], np.uint32)
        dump[f"chip{c}_cbs"] = np.asarray(raw["cbs"], np.uint32)
        dump[f"chip{c}_words"] = np.asarray([[*map(int, k.split(":")), v] for k, v in raw["words"].items()], np.uint32)
    time.sleep(0.5)
    for c, (core, raw) in enumerate(cores):
        pcs, cbs = core.pcs(4), core.cbs(len(raw["cbs"]))
        moved = [r for i, r in enumerate(rs.PC_RISCS) if {p[i] for p in pcs} - {q[i] for q in raw["pcs"]}]
        counts = [names.get(i, i) for i, (now, then) in enumerate(zip(cbs, raw["cbs"])) if now != then]
        print(f"{TAG}   hub chip {c} half a second later: program counters off the first samples' "
              f"{', '.join(moved) or 'none'}; CB counts that moved {', '.join(map(str, counts)) or 'none'}", flush=True)
        for risc, mem in core.local().items():
            dump[f"chip{c}_{risc}_local"] = np.frombuffer(mem, np.uint8)
    if HANG_OUT:
        os.makedirs(HANG_OUT, exist_ok=True)
        path = os.path.join(HANG_OUT, f"hang-hub-{time.strftime('%H%M%S')}.npz")
        np.savez(path, **dump)
        print(f"{TAG}   hub RISCs' raw state: {path}", flush=True)


def print_rec(rec: dict, why: dict, what: str, R: int):
    """A form's result, as soon as the form is done."""

    form = (rec["form"]["split"], rec["form"]["deep"], rec["form"]["agg"], rec["form"]["xg"], rec["form"]["union"], rec["form"]["cuts"])
    line = "; ".join(f"row {r} " + " ".join(f"{k} {'=' if v['equal'] else 'DIFFERS ' + str(v['differing'])}" for k, v in row.items() if isinstance(v, dict) and "equal" in v)
                     for r, row in enumerate(rec["rows"]))
    commits = " ".join(f"{c['n']}{'=' if c['equal'] else '!'}" for c in rec["commit"]) or "(the first form's)"
    rects = rec.get("rects", 4)
    timing = ""
    if "timing" in rec:
        t = rec["timing"]
        timing = f"; hub {t['rows_hub_us']:.1f} us"
        one = t.get("one_row_x_R_hub_us" if rects == 4 else "one_row_x_R_hub_us_rects3")
        if one is not None:
            timing += f" against {one:.1f} us for {R} one-row launches"
        if "minus_rects4_us" in t:
            timing += f", {t['minus_rects4_us']:+.2f} us against four rectangles (paired, the median of the launches' differences)"
    print(f"{TAG} {what} ({form_name(form)}{RECTS[rects]}): {'PASS' if rec['pass'] else 'FAIL'}: {line}; cache {'=' if rec['cache']['equal'] else 'DIFFERS'}, keys "
          f"{'=' if rec['keys']['equal'] else 'DIFFERS'}, ring untouched {rec['ring_untouched']}; commits {commits}{timing}", flush=True)
    if "handoff" in rec:
        ho = rec["handoff"]
        print(f"{TAG}   handoff ({ho['form']}): each stand-in's row against the reference's " + " ".join("=" if e else "DIFFERS" for e in ho["bytes"])
              + f"; semaphore counts a row (a chip each) {ho['sems']}; zeroed words read nonzero {ho['zero_words_nonzero']} times", flush=True)
    for r, w in why.items():
        parts = " ".join(f"{k} {'=' if v == 0 else v}" for k, v in w["window"].items())
        msg = f"{TAG}   row {r}: window against the one-row launch's: {parts}"
        if "kv_row" in w:
            d = w["kv_row"]
            msg += (f"; kv_row V {d['V']} K rotated {d['K_rotated']} K rest {d['K_rest']} of {d['of']}, max |d| {d['max_abs']} (ref max {d['max_ref']:.3g}), "
                    f"zero {d['zero']}, nonfinite {d['nonfinite']}, by chip {d['by_chip']}, equals {d['equals'] or '-'}, V equals {d['V_equals'] or '-'}, "
                    f"K equals {d['K_equals'] or '-'}")
        if "out" in w:
            d = w["out"]
            msg += (f"; out max |d| {d['max_abs']} (ref max {d['max_ref']:.3g}), zero {d['zero']}, nonfinite {d['nonfinite']}, by chip {d['by_chip']}, "
                    f"equals {d['equals'] or '-'}")
        print(msg, flush=True)
        if "lists" in w:
            d, sd = w["lists"], w["selection"]
            print(f"{TAG}   row {r} lists: {d['count']} kept against {d['ref_count']}, first differing at {d['first']}, missing {d['missing']} "
                  f"{d['missing_first']}, extra {d['extra']} {d['extra_first']}", flush=True)
            line = (f"{TAG}   row {r} selection: key {sd['key']:#06x}, rounds (prefix, need) {sd['rounds']}, quotas a chip {sd['quota_sums']}, "
                    f"chips agree {sd['chips_agree']}")
            if "base_key" in sd:
                line += (f"; the base form's key {sd['base_key']:#06x}, rounds {sd['base_rounds']}, quotas {sd['base_quota_sums']}: first round "
                         f"differing {sd['first_round_differing']}, first core whose quota differs a chip {sd['quotas_first_differing']}")
            print(line, flush=True)
            if "agg_sums" in sd:
                print(f"{TAG}   row {r} the aggregator's counts a round (bins 0 .. 15), summed over the cores and the chips: "
                      + "; ".join(f"{k}: {v}" for k, v in enumerate(sd["agg_sums"])), flush=True)
        if "host" in w:
            print(f"{TAG}   row {r} against the host (max |d|; {w['dump']}): " + "; ".join(
                f"{k} rows {v['rows_vs_host']:.3g} one-row {v['one_row_vs_host']:.3g} (of {v['host_max']:.3g}, rows vs one-row differ {v['rows_vs_one_row_differing']})"
                for k, v in w["host"].items()), flush=True)
    if "groups" in rec:
        print(f"{TAG}   groups a row (all cores, all chips): sum {rec['groups']['sum']}, max a core {rec['groups']['max']}", flush=True)
    if "breakdown" in rec:
        print_breakdown(what, form, rec["breakdown"], R)


def run_case(rig: Rig, case: Case, a, recs: list) -> bool:
    P, R, q = case.P, case.R, 0
    step, rows = rig.step, rig.rows
    what = f"P {P} R {R}"
    # 1. the reference: R one-row launches in sequence, with the hub's four rectangles
    rig.set_rects(4)
    rig.load(case)
    step.reset()
    rows.write_ring(q, case.rings, rows_layout=False)
    refs = []
    for r in range(R):
        rig.put(rig.block1, case.inputs[r : r + 1])
        prog, ts = rig.one(P + r, a.timeout)
        rig.run(prog, ts, a.timeout, f"{what}: one-row launch {r}")
        refs.append({"out": f32_bits(osh.download_sharded(step.out)), "lists": step.selected(), "ring": rows.ring(q, rows_layout=False)[:],
                     "window": rows.window_bytes(None)})
    ref_cache, ref_keys = rig.cache_bits(), rig.key_bits()
    ok_all = True
    if 3 in a.rects:
        # 1b. the same R one-row launches with three rectangles, against the reference bit for bit
        rig.set_rects(3)
        rig.load(case)
        step.reset()
        rows.write_ring(q, case.rings, rows_layout=False)
        same = lambda x, y: bool(np.array_equal(np.asarray(x), np.asarray(y)))
        one3 = {"P": P, "R": R, "one_row_rects": 3, "rows": []}
        for r in range(R):
            rig.put(rig.block1, case.inputs[r : r + 1])
            prog, ts = rig.one(P + r, a.timeout)
            rig.run(prog, ts, a.timeout, f"{what}: one-row launch {r} with three rectangles")
            got = {"out": f32_bits(osh.download_sharded(step.out)), "lists": step.selected(), "ring": rows.ring(q, rows_layout=False)[:],
                   "window": rows.window_bytes(None)}
            one3["rows"].append({k: same(v, refs[r][k]) for k, v in got.items()})
        one3["cache"], one3["keys"] = same(rig.cache_bits(), ref_cache), same(rig.key_bits(), ref_keys)
        one3["pass"] = all(all(row.values()) for row in one3["rows"]) and one3["cache"] and one3["keys"]
        ok_all &= one3["pass"]
        recs.append(one3)
        line = "; ".join(f"row {r} " + " ".join(f"{k} {'=' if v else 'DIFFERS'}" for k, v in row.items()) for r, row in enumerate(one3["rows"]))
        print(f"{TAG} {what}: {R} one-row launches with three rectangles against the reference: {'PASS' if one3['pass'] else 'FAIL'}: {line}; "
              f"cache {'=' if one3['cache'] else 'DIFFERS'}, keys {'=' if one3['keys'] else 'DIFFERS'}", flush=True)
        rig.set_rects(4)
    # the rows' kept blocks against each other: what one gather of their union would read against R gathers
    union = union_stats([x["lists"] for x in refs])
    print(f"{TAG} {what}: kept blocks a row {union['kept']}, their union {union['union']} of {union['read']} read by the R rows, overlap with "
          f"the row before {union['overlap_prev']}", flush=True)
    base_sel = None
    mhz = bench.wall_clock_mhz(rig.step.geo.device_ids[0], *rig.step.geo.ctrl_noc) if (a.timing or a.breakdown) else None
    # 4. timing, the reference first (so each form's line can carry it): R one-row launches, N times; with three rectangles as
    #    well, the two in turns every round
    one_row = {}
    if a.timing:
        settings = [4, 3] if 3 in a.rects else [4]
        host_one, dev_one = {n: [] for n in settings}, {n: [] for n in settings}
        for _ in range(a.timing):
            for n in settings:
                rig.set_rects(n)
                step.reset()
                rows.write_ring(q, case.rings, rows_layout=False)
                t, d = 0.0, 0.0
                for r in range(R):
                    rig.put(rig.block1, case.inputs[r : r + 1])
                    p1, t1 = rig.one(P + r, a.timeout)
                    t += rig.run(p1, t1, a.timeout, f"{what}: timed one-row launch {r}{RECTS[n]}")
                    s = np.frombuffer(qstep.read(rig.step.geo.device_ids[0], rig.step.geo.ctrl_noc, rig.step.base + qstep.QH["STAMP"], 108), np.uint32)
                    d += ((int(s[15]) - int(s[0])) % (1 << 32)) / mhz
                host_one[n].append(t)
                dev_one[n].append(d)
        rig.set_rects(4)
        one_row = {"one_row_x_R_host_ms": 1e3 * float(np.median(host_one[4])), "one_row_x_R_hub_us": float(np.median(dev_one[4]))}
        msg = f"{TAG} {what}: {R} one-row launches: hub {one_row['one_row_x_R_hub_us']:.1f} us"
        if 3 in settings:
            one_row["one_row_x_R_hub_us_rects3"] = float(np.median(dev_one[3]))
            one_row["one_row_x_R_minus_rects4_us"] = float(np.median(np.subtract(dev_one[3], dev_one[4])))
            msg += (f"; with three rectangles {one_row['one_row_x_R_hub_us_rects3']:.1f} us, {one_row['one_row_x_R_minus_rects4_us']:+.2f} paired "
                    f"({one_row['one_row_x_R_minus_rects4_us'] / R:+.2f} a launch)")
        print(msg, flush=True)
    committed = set()  # the layouts whose commit ran (the form does not enter it otherwise: once a case and layout)
    for fi, form in enumerate(a.forms):
        split, deep, agg, xg, uni, cuts = form
        built = []  # each rectangle setting's launch: (rectangles, its record, its rows' detail, the program, its tensors, its name)
        for nr in a.rects:
            rig.set_rects(nr)
            name = f"{what} ({form_name(form)}{RECTS[nr]})"
            hang = lambda: post_mortem(rig, R, form)
            # 2. the launch at R rows from the same state
            rig.load(case)
            rows.reset()
            rows.write_ring(q, case.rings, rows_layout=True, union=uni)
            rig.put(rig.block_rows[R], case.inputs)
            kw = rig.form_kwargs(form, R)
            out_t = rig.out_rows[R] if rig.writes_out(form) else None
            if uni:
                rig.clear_receivers()
            prog = rows.program(q, R, P, rig.cache, rig.keys, rig.block_rows[R], out_t, **kw)
            ts = rows.tensors(q, rig.cache, rig.keys, rig.block_rows[R], out_t, union=uni)
            rig.run(prog, ts, a.timeout, f"{name}: the launch at {R} rows", hang)
            out = f32_bits(osh.download_sharded(out_t)).reshape(R, 2560) if out_t is not None else None
            lists = rows.lists(R)
            cache, keys = rig.cache_bits(), rig.key_bits()
            windows = [rows.window_bytes(r, uni) for r in range(R)]
            raw_got = rows.raw(q, R, uni)
            rec = {"P": P, "R": R, "form": {"split": split, "deep": deep, "agg": agg, "xg": xg, "union": uni, "cuts": cuts}, "captured_inputs": case.captured,
                   "rows": []}
            if uni:
                ho = rig.handoff_check(R, np.stack([refs[r]["out"] for r in range(R)]), kw["zero_words"])
                ho["form"] = "one write" if not kw["handoff"].stage else "split halves"
                ho["output_tensor"] = out is not None
                if out is None:
                    out = ho["handed"]  # the rows' outputs as the route hubs hold them
                rec["handoff"] = {k: v for k, v in ho.items() if k != "handed"}
            sel = rows.selection(R)
            if form == BASE_FORM:
                base_sel = sel
            ok = True
            why = {}
            for r in range(R):
                row = {"out": compare(out[r], refs[r]["out"]), "lists": compare(lists[r], refs[r]["lists"]), "kept": int(len(refs[r]["lists"]))}
                p = P + r
                row["kv_row"] = compare(cache[:, p], ref_cache[:, p])
                if p % 4 == 3:
                    row["block_key"] = compare(keys[:, p // 4], ref_keys[:, p // 4])
                row_ok = all(v["equal"] for k, v in row.items() if isinstance(v, dict) and "equal" in v)
                ok &= row_ok
                if not row_ok or r in a.dump_rows:
                    # what differs, and where: the cache row by part, the output by chip, against the other rows' references and the
                    # starting state; the front window (the projections before the norms and rotations) against the one-row launch's
                    others = {**{f"ref row {k}": ref_cache[:, P + k] for k in range(R) if k != r}, "start": case.kv_bits[:, p]}
                    w = {"window": window_diff(windows[r], refs[r]["window"])}
                    if not row["kv_row"]["equal"]:
                        w["kv_row"] = kv_detail(cache[:, p], ref_cache[:, p], others)
                    if not row["out"]["equal"]:
                        w["out"] = out_detail(out[r], refs[r]["out"], {f"ref row {k}": refs[k]["out"] for k in range(R) if k != r})
                    if not row["lists"]["equal"]:
                        w["lists"] = list_detail(lists[r], refs[r]["lists"])
                        w["selection"] = selection_detail(sel, None if form == BASE_FORM else base_sel, r, rows.agg_counts(r) if agg else None)
                    if r in a.dump_rows:
                        dump = Path(a.out or ".") / f"qsa_rows_dump_P{P}_R{R}{form_key(form) or '_base'}_row{r}.npz"
                        w["host"] = dump_row(rig, case, r, windows[r], refs[r]["window"], raw_got, refs[r]["ring"],
                                             {"kv_rows": cache[:, p], "kv_one_row": ref_cache[:, p], "out_rows": out[r], "out_one_row": refs[r]["out"]}, dump)
                        w["dump"] = str(dump)
                    row["why"] = why[r] = w
                rec["rows"].append(row)
            if not ok:
                flags = rows.flags(R, split)  # [chips, cores, rows]
                groups = flags & 0xFF
                rec["groups"] = {"sum": groups.sum((0, 1)).tolist(), "max": groups.max((0, 1)).tolist()}
            rec["union"] = union
            rec["cache"] = compare(cache, ref_cache)
            rec["keys"] = compare(keys, ref_keys)
            rec["ring_untouched"] = rows.ring(q, rows_layout=True, union=uni) == case.rings
            ok &= rec["cache"]["equal"] and rec["keys"]["equal"] and rec["ring_untouched"] and rec.get("handoff", {"pass": True})["pass"]
            if a.breakdown and not a.timing:
                rec["breakdown"] = breakdown(rig, R, split, mhz, agg, uni, cuts)
            # 3. the commit of the first n rows against the ring reference launch n - 1 left, once a case and layout (union: P and n
            #    from the device's scalars, the raw keys from the RAW tensor)
            rec["commit"] = []
            for n in range(1, R + 1) if uni not in committed else ():
                rows.write_ring(q, case.rings, rows_layout=True, union=uni)
                if uni:
                    rows.write_n(n)
                    commit, cts = rows.commit_program(q, None, None, union=True), [rig.step.position_tensor, rows.n_tensor(), rows.raw_tensor(), rig.hub_t]
                else:
                    commit, cts = rows.commit_program(q, P, n), [rig.step.position_tensor, rig.hub_t]
                rig.run(commit, cts, a.timeout, f"{what}: commit {n}")
                got = rows.ring(q, rows_layout=True, union=uni)
                equal = got == refs[n - 1]["ring"]
                rec["commit"].append({"n": n, "equal": equal})
                ok &= equal
            committed.add(uni)
            rec["rects"] = nr
            rec["pass"] = bool(ok)
            built.append((nr, rec, why, prog, ts, name, hang))
        rig.set_rects(4)
        # 4. timing: each setting's launch at R rows N times, the settings in turns, the hub's start to end each time; then the
        #    stamps (and 5, the breakdown) of a last launch of each
        if a.timing:
            T = qr.STAMP
            dev = {nr: [] for nr, *_ in built}
            host = {nr: [] for nr, *_ in built}
            for _ in range(a.timing):
                for nr, rec, why, prog, ts, name, hang in built:
                    if uni:
                        rig.clear_receivers()
                    host[nr].append(rig.run(prog, ts, a.timeout, f"{name}: timed launch at {R} rows", hang))
                    s = rows.stamps()[0]
                    dev[nr].append(((int(s[T["END"]]) - int(s[T["START"]])) % (1 << 32)) / mhz)
            for nr, rec, why, prog, ts, name, hang in built:
                if len(built) > 1:
                    if uni:
                        rig.clear_receivers()
                    rig.run(prog, ts, a.timeout, f"{name}: the last launch at {R} rows", hang)
                last = rows.stamps()[0]
                rec["timing"] = {"rows_host_ms": 1e3 * float(np.median(host[nr])), "rows_hub_us": float(np.median(dev[nr])), "rows_hub_all_us": dev[nr],
                                 "rows_stamps_us": {k: (((int(last[w]) - int(last[T["START"]])) % (1 << 32)) / mhz if int(last[w]) else None)
                                                    for k, w in T.items() if k != "WORDS"}, **one_row}
                if nr == 3 and 4 in dev:
                    rec["timing"]["minus_rects4_us"] = float(np.median(np.subtract(dev[3], dev[4])))
                if a.breakdown:
                    rec["breakdown"] = breakdown(rig, R, split, mhz, agg, uni, cuts)
        for nr, rec, why, prog, ts, name, hang in built:
            ok_all &= rec["pass"]
            recs.append(rec)
            print_rec(rec, why, what, R)
        if a.out:
            write_recs(a.out, recs)
    return ok_all


RECTS = {4: "", 3: ", three rectangles"}  # the QSA hub's rectangles (Rig.set_rects) and how a form's name says them


def write_recs(out: str, recs: list):
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "qsa_rows_probe.json").write_text(json.dumps(recs, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="2,3,5", help=f"counts of rows (1 to {qr.R_MAX})")
    ap.add_argument("--contexts", default="2048,8192")
    ap.add_argument("--residues", default="0,1,2,3", help="first positions: the context - 4 + each")
    ap.add_argument("--layer", type=int, default=3, help="a QSA layer (the checkpoint's weights)")
    ap.add_argument("--capture", default="", help=f"start the 8K cases from a capture (e.g. {CAPTURE})")
    ap.add_argument("--timing", type=int, default=0, help="N timed launches of each form after a case's checks")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--fixed", default="bf8", choices=("bf8", "bf16"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--dump-rows", default="", help="rows (e.g. 1 or 0,1) whose projections before the norms and rotations are saved "
                    "(npz in --out) and compared with the one-row launch's and the host's, whether or not they differ")
    ap.add_argument("--forms", default="1:0", help="forms of the launch at R rows, split:deep[:agg[:xg[:union[:cuts]]]] each (1:0 the streamers "
                    "alone, 2:0 the odd rows' attention on set B, 1:1 the deep form, 1:0:1 the rows' aggregators, 1:0:0:1 the gated values a row "
                    "at a time, 1:0:0:0:1 the rows program's layout with the handoff, 1:1:1:1:1:4095 that with the twelve cuts (1 output, "
                    "2 input, 4 the front stamps, 8 the rows in one tile, 16 the preparation, 32 the heads in one tile, 64 the keys two a "
                    "load, 128 the counts by atomic increments (agg), 256 the heads' row staged and sent in one write (32, deep), 512 the "
                    "scores stored as keys (64), 1024 the rounds' candidate lists (64, deep), 2048 the fronts in two halves (deep); for finding "
                    "a hang in the halves, 4096 each compute thread's last point (2048 and 4) and 8192 the second halves before the index "
                    "queries' exchange (2048)); any mix; the "
                    "base form first for the "
                    "selection's comparison)")
    ap.add_argument("--union-out", action="store_true", help="union forms with cut 1 also write the output tensor (the bit checks then read both)")
    ap.add_argument("--breakdown", action="store_true", help="the phases of each form's last launch at R rows (the hub's and every core's stamps)")
    ap.add_argument("--rects", default="4", help="the QSA hub's multicast rectangles, 4 (geometry's) or 3 (QsaStep.three_rects: the same cores, "
                    "column 6 and columns 7 to 10 as one), one or both: with 3 the R one-row launches run again with three against the "
                    "reference (which has four), every form runs with each, and --timing runs the settings in turns and pairs them")
    a = ap.parse_args(argv)
    global HANG_OUT
    HANG_OUT = a.out
    a.dump_rows = {int(v) for v in a.dump_rows.split(",") if v != ""}
    a.forms = parse_forms(a.forms)
    a.rects = [int(v) for v in a.rects.split(",") if v]
    if not a.rects or len(set(a.rects)) != len(a.rects) or not set(a.rects) <= set(RECTS):
        sys.exit("--rects: 4, 3 or both, once each")
    bench.require_clone_ttnn()
    Rs = [int(v) for v in a.rows.split(",")]
    if not all(1 <= r <= qr.R_MAX for r in Rs):
        sys.exit(f"1 to {qr.R_MAX} rows")
    contexts = [int(v) for v in a.contexts.split(",")]
    residues = [int(v) for v in a.residues.split(",")]
    capacity = (max(contexts) + 64 + 31) // 32 * 32
    z = np.load(a.capture) if a.capture else None
    mesh = osh.open_mesh()
    try:
        rig = Rig(mesh, a.layer, a.fixed, capacity, max(Rs))
        rig.union_out = a.union_out
        geo = rig.step.geo
        print(f"{TAG} hub {geo.ctrl}; region {rig.region} bytes (rows layout {qr.H['REGION']}, one-row {qstep.QH['REGION']}); streamers' rows region "
              f"{qr.S['REGION']}; {len(geo.rects)} multicast rectangles ({len(qstep.merged_rects(geo.rects))} with --rects 3)", flush=True)
        if bench.MOCK:
            P = contexts[-1] - 4
            sizes = {}
            for nr in a.rects:  # the first setting's builds under their names, a further one's with _rects<n>
                rig.set_rects(nr)
                tag = "" if nr == a.rects[0] else f"_rects{nr}"
                clear_kernels()
                prog, ts = rig.one(P, a.timeout)
                rig.run(prog, ts, a.timeout, f"one-row{RECTS[nr]}")
                sizes[f"one_row{tag}"] = code_sizes()
                for form in a.forms:
                    for R in Rs:
                        clear_kernels()
                        out_t = rig.out_rows[R] if rig.writes_out(form) else None
                        rows_t = rig.rows.tensors(0, rig.cache, rig.keys, rig.block_rows[R], out_t, union=form[4])
                        prog = rig.rows.program(0, R, P, rig.cache, rig.keys, rig.block_rows[R], out_t, **rig.form_kwargs(form, R))
                        rig.run(prog, rows_t, a.timeout, f"{R} rows ({form_name(form)}{RECTS[nr]})")
                        sizes[f"rows{R}{form_key(form)}{tag}"] = code_sizes()
            rig.set_rects(4)
            clear_kernels()
            rig.run(rig.rows.commit_program(0, P, 1), [rig.step.position_tensor, rig.hub_t], a.timeout, "commit")
            sizes["commit"] = code_sizes()
            if any(form[4] for form in a.forms):  # the same binary, its scalars and the RAW tensor as arguments
                rows = rig.rows
                rig.run(rows.commit_program(0, None, None, union=True), [rig.step.position_tensor, rows.n_tensor(), rows.raw_tensor(), rig.hub_t], a.timeout,
                        "commit (device scalars)")
            for name, s in sizes.items():
                if not s:  # a further setting's build: the build cache had every binary (the rectangles are runtime arguments)
                    print(f"{TAG} code {name}: no binary built, the first setting's reused", flush=True)
                    continue
                print(f"{TAG} code {name}: " + "; ".join(f"{k} " + " ".join(f"{r} {v}" for r, v in d.items()) for k, d in s.items()), flush=True)
            l1, lowest, base = l1_tensors(mesh)
            p = rig.step.pieces(0, P, rig.cache, rig.keys, rig.block1)
            cbs = p.stream_cbs + [p.f_cb, p.act_cb]
            stream_cb = sum(int(c.total_size) for c in cbs)
            hub_cb = sum(int(c.total_size) for c in p.hub_cbs)
            deep_cb = stream_cb + 128 * (qr.DEEP_OUT_PAGES - 16)
            set_b_cb = deep_cb - int(p.f_cb.total_size) + 10 * p.f_tile
            part_b = 2 * qr.CORES * 4096
            hub_most = hub_cb + part_b + 2048 * (2 * qr.header_pages()["O1_PAGES"] - qr.header_pages()["O1_PAGES"] + 2)  # PART_B, O1 and Q deep
            lay = qr.describe_layout()
            room = lambda n: (lowest - base - n) if lowest and base else "?"
            print(f"{TAG} L1: allocator base {base}, lowest L1 tensor {lowest}, L1 tensors {l1} bytes a core (the region {rig.region}); "
                  f"buffers: streamer {stream_cb} bytes ({deep_cb} deep), hub {hub_cb} ({hub_most} split and deep), set B {set_b_cb} (deep); "
                  f"room under the lowest tensor: streamer {room(stream_cb)} ({room(deep_cb)} deep), hub {room(hub_cb)} ({room(hub_most)} "
                  f"split and deep), set B {room(set_b_cb)}; set B cores {qr.set_b_cores(geo)}; aggregators {qr.agg_cores(geo)} (no buffers; their "
                  f"arrays at {qr.A['HIST']} .. {qr.A['END']} of the region)", flush=True)
            print(f"{TAG} rows layout: hub region {lay.hub_region} (front windows {lay.windows}, raw keys {lay.raw}; in PART "
                  f"{lay.before_attention} before the attention and {lay.after_attention} after, of {lay.part}); streamers {lay.stream_region}", flush=True)
            print(f"{TAG} the rows program's layout (union): the hub's region below {lay.union_low} and from {lay.union_rings} to {lay.union_end} (the "
                  f"hub range {qr.U['RANGE']}), PART a buffer of {qr.PART_BYTES} (hub buffers {hub_cb + qr.PART_BYTES}, {room(hub_cb + qr.PART_BYTES)} "
                  f"under the lowest tensor); S from {lay.union_span} to {lay.union_span + lay.stream_region}; the aggregators' arrays to "
                  f"{lay.union_span + qr.A['END']}; stand-in route hubs {rig.receivers}", flush=True)
            if a.out:
                Path(a.out).mkdir(parents=True, exist_ok=True)
                (Path(a.out) / "qsa_rows_mock.json").write_text(json.dumps({"sizes": sizes, "l1": [l1, lowest, base], "stream_cb": stream_cb, "hub_cb": hub_cb,
                                                                             "deep_cb": deep_cb, "set_b_cb": set_b_cb, "part_b": part_b, "hub_split_deep_cb": hub_most,
                                                                             "set_b_cores": qr.set_b_cores(geo), "agg_cores": qr.agg_cores(geo), "layout": vars(lay)}, indent=1))
            print(f"{TAG} mock: built", flush=True)
            return 0
        rng = np.random.default_rng(a.seed)
        recs, ok = [], True
        for ctx in contexts:
            for R in Rs:
                for k in residues:
                    P = ctx - 4 + k
                    case = Case(P, R, capacity, rng, z if (z is not None and ctx >= 8192) else None, a.layer)
                    ok &= run_case(rig, case, a, recs)
        if a.out:
            write_recs(a.out, recs)
        print(f"{TAG} {'PASS' if ok else 'FAIL'}: {len(recs)} cases", flush=True)
        return 0 if ok else 4
    finally:
        osh.close_mesh(mesh)


if __name__ == "__main__":
    sys.exit(main())
