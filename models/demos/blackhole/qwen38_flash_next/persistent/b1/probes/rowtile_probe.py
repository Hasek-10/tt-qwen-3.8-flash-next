"""ON THE CHIPS (on the mock cluster it only builds): rows in one tile (b1/ROWTILE.md), one core a chip.  U units of KT fixed weight
tiles (one output column a unit) applied to R activation rows in four ways (kernels/rowtile_probe_kernel.cpp):

  mode 0  today's rows mode: each weight tile against the R rows' 1x32 tiles (matmul rt_dim = R); and, as the reference, the
          one-row matmul (rt_dim 1) on each row alone;
  mode 1  each weight tile against one 8x32 tile whose rows 0 .. R - 1 are the rows (the host lays the tiles out);
  mode 2  mode 1 with the 8x32 tiles staged by the unpack thread from today's 1x32 rows just before their first matmul (the cost
          of the layout transform, overlapped with the matmuls as the streamer would run it);
  mode 3  mode 1 with the unpacker gathering each 8x32 tile from today's 1x32 rows itself (RowTile::Gather in row_tile.hpp: one
          16-value unpack a row and face, nothing staged), as RouteStreamer's switch runs;
  mode 4  the staging alone (no matmul): what mode 2's transform costs the unpack thread a K tile.

Every row's 32 fp32 outputs of every unit must be bit-equal across the one-row reference and modes 0 to 3 on every chip (and near a
float64 product of the device's own weights).  Modes 1 to 3 start on 1x32 tiles and switch to 8x32 tiles (mode 3 to the gather)
as the streamer does, and after the timed iterations make its round trip (1x32 tiles for a unit, then 8x32 again): both results
must match too.  Times: the pack thread's stamps, the median iteration (ITERS iterations a launch, the weights already in L1), per
weight tile.  The difference mode 0 - mode 1 is what 8x32 tiles save in the matmuls; mode 2 - mode 1 is what the staging costs on
top, and mode 3 - mode 1 what the gather costs.

usage: rowtile_probe.py [--rows 2,3,5] [--dtypes bf8,bfp4] [--cases grd,proj] [--iters 16] [--timeout 120] [--json PATH]
cases  grd   8 units of kt 20, each on its own 20 activation tiles (the route's GRD units: a staged tile serves one weight tile);
       proj  4 units of kt 80 on the same 80 activation tiles (the GDN projection's units: a staged tile serves four).
dtypes bf8 at HiFi4 (the fixed weights), bfp4 at HiFi3 (the experts' weights and fidelity).
Exit codes: 0 every row bit-equal, 4 a difference, 3 a launch did not finish (watchdog: reset the board).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v] + [os.environ.get("R", "")]
import numpy as np  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import bench  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp  # noqa: E402

TAG = "ROWTILE"
KERNEL = Path(__file__).resolve().parent / "kernels" / "rowtile_probe_kernel.cpp"
W_CB, ACT_CB, ACT8_CB, OUT_CB, OUT8_CB = 0, 1, 2, 3, 4
STR = fl.ACT_BYTES // 64  # a row's 1x32 tiles: the rows' pitch in the streamer's activation regions
CORE = (0, 0)
CASES = {"grd": (20, 8, 0), "proj": (80, 4, 1)}  # kt, units, share
DTYPES = {"bf8": (ttnn.bfloat8_b, 1088, ttnn.MathFidelity.HiFi4), "bfp4": (ttnn.bfloat4_b, 576, ttnn.MathFidelity.HiFi3)}
MODES = ("ref", "m0", "m1", "m2", "m3")
TRIPS = ("m1", "m2", "m3")  # the modes that make the round trip
STAMP_BYTES = 256  # 1 + iters words


def layout(rows: int, kt: int, units: int, share: int) -> tuple[dict, int]:
    """The arena's regions (byte offsets, 64-byte aligned) and its size."""

    k8 = kt if share else kt * units
    if k8 > STR:
        raise ValueError(f"{k8} activation tiles a row: more than a row's {STR}")
    sizes = {"act": rows * STR * 64, "pre8": k8 * 512, "scratch": kt * 512, "ref": rows * units * 128, "m0": rows * units * 128,
             "m1": (units + 1) * 1024, "m2": (units + 1) * 1024, "m3": (units + 1) * 1024, "side_m1": 128, "side_m2": 128,
             "side_m3": 128, "st_ref": rows * STAMP_BYTES, "st_m0": STAMP_BYTES, "st_m1": STAMP_BYTES, "st_m2": STAMP_BYTES,
             "st_m3": STAMP_BYTES, "st_m4": STAMP_BYTES}
    off, at = {}, 0
    for name, n in sizes.items():
        off[name] = at
        at += -(-n // 64) * 64
    return off, at


def tile_cb(index, dtype, page_bytes, pages, cores, shape):
    return ttnn.CBDescriptor(total_size=pages * page_bytes, core_ranges=cores, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes, tile=ttnn.TileDescriptor(ttnn.Tile(shape)))])


def program(mesh, mode: int, rows: int, kt: int, units: int, share: int, iters: int, dtype_name: str, w, args: list[int]):
    dtype, page, fidelity = DTYPES[dtype_name]
    st = bench.crs([CORE])
    cc = ttnn.CoreCoord(*CORE)
    named = {"ncrisc": {"n_w": kt * units, "w_page": page}, "brisc": {},
             "trisc": {"mode": mode, "rows": rows, "str": STR, "kt": kt, "units": units, "share": share, "iters": iters}}
    rt = {"ncrisc": [(cc, [w.buffer_address()])], "brisc": [(cc, [])], "trisc": [(cc, [int(a) for a in args])]}
    kernels = builder.unified_kernel(KERNEL, st, rt, named, {"ncrisc": fp.accessor_args(w)},
                                     builder.compute_config(fidelity, fp32_dest=True, full_sync=True))
    cbs = [fp.cb_descriptor(W_CB, dtype, page, kt * units, st), tile_cb(ACT_CB, ttnn.bfloat16, 64, 4, st, [1, 32]),
           tile_cb(ACT8_CB, ttnn.bfloat16, 512, 4, st, [8, 32]), tile_cb(OUT_CB, ttnn.float32, 128, 8, st, [1, 32]),
           tile_cb(OUT8_CB, ttnn.float32, 1024, 8, st, [8, 32])]
    mpd = ttnn.MeshProgramDescriptor()
    mpd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, mesh.shape[1] - 1))] = fp.program_descriptor(kernels, cbs, [])
    return mpd


def bf16_bytes(t: torch.Tensor) -> bytes:
    return t.contiguous().view(torch.int16).numpy().tobytes()


def pre8_tiles(acts: torch.Tensor, rows: int, k8: int) -> bytes:
    """Activation tiles 0 .. k8 - 1 as 8x32 bf16 tiles: face 0 (values 0-15 of rows 0-7), then face 1; rows from R on zero."""

    t = torch.zeros(k8, 8, 32, dtype=torch.bfloat16)
    t[:, :rows] = acts[:, : k8 * 32].reshape(rows, k8, 32).transpose(0, 1)
    return bf16_bytes(torch.cat([t[:, :, :16].reshape(k8, 128), t[:, :, 16:].reshape(k8, 128)], dim=1))


def outputs(raw: bytes, kind: str, rows: int, units: int) -> np.ndarray:
    """A region's outputs as uint32 bit patterns, (unit, row, 32); modes 1 to 3 have the round trip's unit 0 as unit U."""

    w = np.frombuffer(raw, dtype=np.uint32)
    if kind == "ref":
        return w.reshape(rows, units, 32).transpose(1, 0, 2)
    if kind == "m0":
        return w.reshape(units, rows, 32)
    t = w.reshape(-1, 2, 8, 16)  # face, row, value
    return np.concatenate([t[:, 0], t[:, 1]], axis=2)[:, :rows]


def size_of(region: str, rows: int, units: int) -> int:
    return {"ref": rows * units * 128, "m0": rows * units * 128, "m1": (units + 1) * 1024, "m2": (units + 1) * 1024,
            "m3": (units + 1) * 1024}.get(region, 128)


def read(dev: int, noc, addr: int, n: int) -> bytes:
    out = bytearray()
    for i in range(0, n, 65536):
        out += bytes(ttnn.cluster.read_from_core(dev, *noc, addr + i, min(65536, n - i)))
    return bytes(out)


def write(dev: int, noc, addr: int, data: bytes) -> None:
    for i in range(0, len(data), 4096):
        ttnn.cluster.write_to_core(dev, *noc, addr + i, data[i : i + 4096])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="2,3,5")
    ap.add_argument("--dtypes", default="bf8,bfp4")
    ap.add_argument("--cases", default="grd,proj")
    ap.add_argument("--iters", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    rows_list = [int(v) for v in a.rows.split(",")]
    if not 1 <= a.iters <= STAMP_BYTES // 4 - 1 or any(not 2 <= r <= 8 for r in rows_list):
        sys.exit("iters 1 .. 63, rows 2 .. 8")
    torch.manual_seed(37)
    mesh = osh.open_mesh()
    ok, records = True, []
    try:
        geo = bench.geometry(mesh, fl.R)
        noc = geo.noc[CORE]
        mhz = None if bench.MOCK else bench.wall_clock_mhz(geo.device_ids[0], *geo.ctrl_noc)
        biggest = max(layout(r, *CASES[c])[1] for r in rows_list for c in a.cases.split(","))
        arena = fl.sharded_l1(mesh, [CORE], biggest)
        base = arena.buffer_address()
        print(f"{TAG} core {CORE} (NoC {noc}), arena {biggest} B at {base:#x}, wall clock "
              + ("(mock)" if mhz is None else f"{mhz:.1f} MHz"), flush=True)
        for dname in a.dtypes.split(","):
            dtype = DTYPES[dname][0]
            for case in a.cases.split(","):
                kt, units, share = CASES[case]
                n_w = kt * units
                w_host = torch.randn(1, 1, 32, n_w * 32) * 0.05
                w = ttnn.from_torch(w_host, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
                w_dev = None if bench.MOCK else ttnn.to_torch(ttnn.get_device_tensors(w)[0]).double().reshape(32, n_w * 32)
                for rows in rows_list:
                    off, size = layout(rows, kt, units, share)
                    k8 = kt if share else n_w
                    acts = (torch.randn(rows, STR * 32) * 0.5).bfloat16()
                    image = bytearray(size)
                    image[off["act"] : off["act"] + rows * STR * 64] = bf16_bytes(acts)
                    image[off["pre8"] : off["pre8"] + k8 * 512] = pre8_tiles(acts, rows, k8)
                    for m in MODES + tuple(f"side_{t}" for t in TRIPS):  # unwritten outputs read as NaN, never as an agreeing zero
                        n = size_of(m, rows, units)
                        image[off[m] : off[m] + n] = b"\xff" * n
                    if not bench.MOCK:
                        for d in geo.device_ids:
                            write(d, noc, base, bytes(image))
                    at = {k: base + v for k, v in off.items()}
                    launches = [("ref", 0, 1, [at["act"] + r * STR * 64, at["pre8"], at["scratch"], at["ref"] + r * units * 128,
                                                at["st_ref"] + r * STAMP_BYTES, 0]) for r in range(rows)]
                    launches += [(f"m{m}", m, rows, [at["act"], at["pre8"], at["scratch"], at[f"m{m}"] if m < 4 else 0, at[f"st_m{m}"],
                                                     at[f"side_m{m}"] if f"m{m}" in TRIPS else 0]) for m in range(5)]
                    what = f"{dname} {case} rows {rows}"
                    for name, mode, r_build, args in launches:
                        mpd = program(mesh, mode, r_build, kt, units, share, a.iters, dname, w, args)
                        osh.guarded(mesh, lambda mpd=mpd: ttnn.generic_op([arena, w], mpd), a.timeout, f"{what} {name}")
                    print(f"{TAG} {what}: {len(launches)} launches built and ran ({n_w} weight tiles, kt {kt}, {units} units, "
                          f"share {share}, {a.iters} iterations)", flush=True)
                    if bench.MOCK:
                        continue
                    rec = {"dtype": dname, "case": case, "rows": rows, "kt": kt, "units": units, "weight_tiles": n_w, "chips": []}
                    for d in geo.device_ids:
                        got = {m: outputs(read(d, noc, at[m], size_of(m, rows, units)), m, rows, units) for m in MODES}
                        trip = {}  # the round trip: unit 0 on row 0 with 1x32 tiles after the 8x32 ones, then with 8x32 tiles again
                        for m in TRIPS:
                            side = np.frombuffer(read(d, noc, at[f"side_{m}"], 128), dtype=np.uint32)
                            trip[m] = bool(np.array_equal(side, got["ref"][0, 0]) and np.array_equal(got[m][units], got[m][0]))
                            got[m] = got[m][:units]
                        same = {m: bool(np.array_equal(got["ref"], got[m])) for m in MODES[1:]}
                        nan = int(np.isnan(got["ref"].view(np.float32)).sum())
                        y = torch.from_numpy(got["ref"].view(np.float32).copy()).double()
                        want = torch.zeros(units, rows, 32, dtype=torch.float64)
                        for u in range(units):
                            a0 = 0 if share else u * kt
                            x = acts[:, a0 * 32 : (a0 + kt) * 32].double()
                            want[u] = x @ w_dev[:, u * kt * 32 : (u + 1) * kt * 32].reshape(32, kt, 32).transpose(0, 1).reshape(kt * 32, 32)
                        rel = float((y - want).abs().max() / want.abs().max())
                        rows_diff = {m: [int((got["ref"][:, r] != got[m][:, r]).sum()) for r in range(rows)] for m in MODES[1:]}
                        times = {}
                        for m in MODES + ("m4",):
                            words = np.frombuffer(read(d, noc, at[f"st_{m}"], 4 * (1 + a.iters)), dtype=np.uint32).astype(np.int64)
                            ends = words[1:]
                            step = np.median(((ends[1:] - ends[:-1]) & 0xFFFFFFFF)) if a.iters > 1 else float((ends[0] - words[0]) & 0xFFFFFFFF)
                            times[m] = {"iter_us": step / mhz, "first_us": float((ends[0] - words[0]) & 0xFFFFFFFF) / mhz,
                                        "ns_per_weight_tile": 1000 * step / mhz / n_w, "ns_per_k_tile": 1000 * step / mhz / k8}
                        good = all(same.values()) and all(trip.values()) and nan == 0 and rel < 2e-2
                        ok &= good
                        rec["chips"].append({"device": d, "bit_equal": same, "round_trip": trip, "differing_values_by_row": rows_diff, "nan": nan,
                                             "rel_err_vs_float64": rel, "times": times})
                        print(f"{TAG} {what} chip {d}: bit-equal to the one-row matmul: mode 0 {same['m0']}, mode 1 {same['m1']}, mode 2 "
                              f"{same['m2']}, mode 3 {same['m3']}; 1x32 and back {trip['m1']} {trip['m2']} {trip['m3']}; NaN {nan}; "
                              f"max |one-row - float64| / max {rel:.2e}"
                              + ("" if good else f"; differing {rows_diff}"),
                              flush=True)
                        print(f"{TAG} {what} chip {d}: ns a weight tile (median iteration): one row "
                              f"{times['ref']['ns_per_weight_tile']:.1f}, mode 0 {times['m0']['ns_per_weight_tile']:.1f}, mode 1 "
                              f"{times['m1']['ns_per_weight_tile']:.1f}, mode 2 {times['m2']['ns_per_weight_tile']:.1f}, mode 3 "
                              f"{times['m3']['ns_per_weight_tile']:.1f}; saved by 8x32 "
                              f"{times['m0']['ns_per_weight_tile'] - times['m1']['ns_per_weight_tile']:.1f}, staging "
                              f"{times['m2']['ns_per_weight_tile'] - times['m1']['ns_per_weight_tile']:.1f}, gather "
                              f"{times['m3']['ns_per_weight_tile'] - times['m1']['ns_per_weight_tile']:.1f}; staging alone "
                              f"{times['m4']['ns_per_k_tile']:.1f} a K tile ({k8} K tiles an iteration)", flush=True)
                    records.append(rec)
        if a.json:
            Path(a.json).write_text(json.dumps(records, indent=1))
        if bench.MOCK:
            print(f"{TAG} mock: every launch built", flush=True)
            return 0
        print(f"{TAG} {'PASS' if ok else 'FAIL'}", flush=True)
        return 0 if ok else 4
    finally:
        osh.close_mesh(mesh)


if __name__ == "__main__":
    sys.exit(main())
