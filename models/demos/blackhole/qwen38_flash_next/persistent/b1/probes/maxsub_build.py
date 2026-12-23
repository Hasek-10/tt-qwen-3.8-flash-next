"""PD_QSA_MAXSUB on the mock cluster (b1/ROWS_PROGRAM.md 5.17): the two kernels the draft program changes, built from the served build's recorded inputs.

For ``layer_route_streamer_kernel`` and ``layer_route_qsa_hub_kernel`` the probe compiles, on the mock cluster with the toolchain's own preprocessor and
compiler, (1) the sources before the draft program (``--base``), (2) this checkout's, and (3) this checkout's with PD_QSA_MAXSUB defined.  It prints, a RISC, the
loadable size of each and whether (1) and (2) are byte-identical (the backbone's binaries must be), and whether (3) compiled: a syntax error, an undefined
name or a missing include in the new code fails it here and not on the chips.  The served inputs (named arguments, defines, circular buffers) come from a JIT
cache of a build with the QSA layers (``--cache``, default the lane's chip cache).

    bin/offchip draft98 py -B $R/models/demos/blackhole/qwen38_flash_next/persistent/b1/probes/maxsub_build.py OUT_DIR [--base=COMMIT] [--cache=DIR]

Exit 0 when every build succeeds and (1) equals (2) on every RISC, 4 otherwise."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p1_identity as pi  # noqa: E402

KERNELS = ("layer_route_streamer_kernel", "layer_route_qsa_hub_kernel")
DEFINE = ("PD_QSA_MAXSUB", "1")


def positional(kernel: str, acc: list) -> dict:
    """The positional compile-time arguments the served build does not record: the streamer BRISC's tensor accessor, the QSA hub's circular buffer indexes."""

    if kernel == "layer_route_streamer_kernel":
        return {"brisc": acc * 8}
    from models.demos.blackhole.qwen38_flash_next.persistent import qstep

    H = {n: i for i, n in enumerate(("VG", "VH", "VB", "TOK", "OUT", "VF", "O2", "X2", "SS", "RC", "M", "O1", "Q", "O3"))}
    qh = qstep.QH
    eps = int.from_bytes(__import__("struct").pack("<f", 1e-6), "little")
    trisc = [H["VG"], H["VH"], H["VB"], H["TOK"], H["OUT"], qh["PART"], qh["GATE"], H["VF"], H["O2"], qh["OUTP"], H["X2"], H["SS"], H["RC"], H["M"], H["O1"], H["Q"],
             qh["SLOT"], qh["W"], qh["ONES"], qh["GATEF"], eps, qh["SS"], qh["CS"], H["O3"]]
    dm = [H["TOK"], H["OUT"], H["O2"], H["O1"], H["Q"], H["O3"]]
    return {"ncrisc": dm, "brisc": dm, "trisc": trisc}


def build(out: Path, cache: Path, base: str) -> bool:
    import torch
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.persistent import bench
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    if not bench.MOCK:
        raise SystemExit("maxsub_build runs on the mock cluster only (bin/offchip)")
    variants = [("base", pi.source_tree(out, base), False), ("lane", pi.LANE, False), ("lane+maxsub", pi.LANE, True)]
    mesh = osh.open_mesh()
    report, ok = {}, True
    try:
        cc = ttnn.CoreCoord(1, 1)
        core = ttnn.CoreRangeSet([ttnn.CoreRange(cc, cc)])
        mk = lambda: ttnn.from_torch(torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        stand, stand2 = mk(), mk()
        acc = fp.accessor_args(stand)
        sems = [fp.semaphore_descriptor(k, core) for k in range(16)]
        for kernel in KERNELS:
            s = pi.served_inputs(cache, kernel)
            a = s["arrays"]
            cbs, fp32_cbs = [], []
            for index, fmt in enumerate(a["unpack_src_format"]):
                if fmt == 255:
                    continue
                size = a["unpack_tile_size"][index]
                tile = ttnn.TileDescriptor(ttnn.Tile([a["unpack_tile_r_dim"][index], a["unpack_tile_c_dim"][index]]))
                cbs.append(ttnn.CBDescriptor(total_size=2 * size, core_ranges=core, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=index, data_format=getattr(ttnn, pi.FORMATS[fmt]), page_size=size, tile=tile)]))
                if fmt == 0 and a["unpack_dst_format"][index] == 0:
                    fp32_cbs.append(index)
            fidelity = {0: ttnn.MathFidelity.LoFi, 2: ttnn.MathFidelity.HiFi2, 3: ttnn.MathFidelity.HiFi3, 4: ttnn.MathFidelity.HiFi4}[s["fidelity"]]
            config = builder.compute_config(fidelity, fp32_dest=s["fp32"], approx=s["approx"], full_sync=s["full_sync"], unpack_fp32=fp32_cbs)
            rt = {risc: [(cc, [0] * 160)] for risc in ("ncrisc", "brisc", "trisc")}
            rel = "models/" + s["source"].split("/models/", 1)[1]
            for name, root, maxsub in variants:
                before = set(map(str, pi.builds(Path(os.environ["TT_METAL_CACHE"]))))
                desc = ttnn.MeshProgramDescriptor()
                defines = [*s["defines"], *([DEFINE] if maxsub else [])]
                kern = builder.unified_kernel(str(root / rel), core, rt, {k: dict(v) for k, v in s["named"].items()}, positional(kernel, acc), config, defines)
                desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, 3))] = fp.program_descriptor(kern, cbs=cbs, semaphores=sems)
                try:
                    ttnn.generic_op([stand, stand2], desc)
                    ttnn.synchronize_device(mesh)
                    error = None
                except Exception as e:  # noqa: BLE001 - the compiler's message is the result
                    error = f"{type(e).__name__}: {str(e)[-1500:]}"
                new = sorted(set(map(str, pi.builds(Path(os.environ["TT_METAL_CACHE"])))) - before)
                report[(kernel, name)] = ([Path(d) for d in new], error)
                print(f"MAXSUB build {kernel} {name}: {len(new)} build(s)" + (f"; ERROR {error}" if error else ""), flush=True)
    finally:
        osh.close_mesh(mesh) if hasattr(osh, "close_mesh") else ttnn.close_mesh_device(mesh)
    objcopy = pi.LANE / "runtime/sfpi/compiler/bin/riscv-tt-elf-objcopy"
    results = {}
    for kernel in KERNELS:
        per = {}
        for name, _, _ in variants:
            dirs, error = report[(kernel, name)]
            sizes = {}
            for d in dirs:
                for elf in sorted(d.glob("*/*.elf")):
                    if elf.name.endswith(".xip.elf"):
                        continue
                    with tempfile.NamedTemporaryFile() as t:
                        subprocess.run([str(objcopy), "-O", "binary", str(elf), t.name], check=True)
                        raw = Path(t.name).read_bytes()
                    sizes[elf.stem] = (len(raw), hashlib.md5(raw).hexdigest())
            per[name] = {"error": error, "sizes": sizes}
        same = {r for r in per["base"]["sizes"] if per["base"]["sizes"][r][1] == per["lane"]["sizes"].get(r, (0, ""))[1]}
        identical = bool(per["base"]["sizes"]) and same == set(per["base"]["sizes"]) == set(per["lane"]["sizes"])
        built = all(per[n]["error"] is None and per[n]["sizes"] for n in per)
        ok &= identical and built
        print(f"MAXSUB {kernel}: base against lane binaries {'IDENTICAL' if identical else 'DIFFER'}; builds {'all succeeded' if built else 'FAILED'}", flush=True)
        for r in sorted(per["lane"]["sizes"]):
            print(f"MAXSUB   {r}: base {per['base']['sizes'].get(r, ('-',))[0]} bytes, lane {per['lane']['sizes'][r][0]}, with PD_QSA_MAXSUB "
                  f"{per['lane+maxsub']['sizes'].get(r, ('-',))[0]}", flush=True)
        results[kernel] = {k: {"error": v["error"], "sizes": v["sizes"]} for k, v in per.items()}
    (out / "maxsub_build.json").write_text(json.dumps(results, indent=1, sort_keys=True))
    return ok


def main(argv=None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])
    opts = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    args = [a for a in argv if not a.startswith("--")]
    if len(args) != 1:
        raise SystemExit(__doc__.split("\n\n")[2])
    out = Path(args[0])
    out.mkdir(parents=True, exist_ok=True)
    os.environ["TT_METAL_CACHE"] = str(out / "jit")  # a cache of its own: a build another run made would not show as new
    cache = Path(opts.get("cache", str(pi.PD / "jit-cache-draft98-chip")))
    return 0 if build(out, cache, opts.get("base", "ff984bcb44")) else 4


if __name__ == "__main__":
    sys.exit(main())
