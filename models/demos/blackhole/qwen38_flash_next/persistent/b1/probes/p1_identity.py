"""P_1's identity (b1/ROWS_PROGRAM.md 3.2): the one-row program the lane would build is serve/next's, kernel for kernel.

The served program's kernels are the builds in the served JIT cache (``--cache``, the lead-on reference's), each with the list of
every file it compiled (the ``.dephash`` files).  Three checks, none of which opens a device:

  deps    every file any served kernel compiled, at serve/next's commit (``--ref``) and in this checkout: the files that differ
          and the kernels they reach.  A kernel none of whose files differ compiles to the served binary from the same arguments.
  args    the Python files on the one-row program's argument path (the persistent package without its tests) that differ from
          serve/next's: the arguments those files give P_1 may differ.
  build   for each kernel ``deps`` names: the kernel built on the mock cluster from serve/next's sources and from this checkout's,
          with the served build's named compile-time arguments and defines (its generated headers), its circular buffers'
          formats and tiles (its chlkc_descriptors.h) and its compute configuration, and the same positional arguments for both
          (the served build does not record those: a stand-in tensor accessor's, repeated); on the lane's side with the named
          argument this checkout's Python adds for P_1 (stage3_hubs.route_hub's rh_rows = 1).  The two builds' generated headers must
          match the served build's, and each RISC's loadable bytes (objcopy -O binary) must be equal between the two trees.

    bin/offchip rowsprog py -B $R/models/demos/blackhole/qwen38_flash_next/persistent/b1/probes/p1_identity.py deps
    bin/offchip rowsprog py -B $R/models/demos/blackhole/qwen38_flash_next/persistent/b1/probes/p1_identity.py args
    bin/offchip rowsprog py -B $R/models/demos/blackhole/qwen38_flash_next/persistent/b1/probes/p1_identity.py build OUT_DIR
        [--kernels=K1,K2] [--commits=C1,C2]   (also from these commits' sources: which commit changed a binary)
    bin/offchip rowsprog py -B $R/.../p1_identity.py cmp CACHE_A CACHE_B   (two JIT caches of the same program, e.g. P_1 built
                                                                             from serve/next and from this lane)

Exit 0 when every check holds, 4 when one does not."""

from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PD = Path(os.environ.get("PD", str(Path.home() / "flash-next-persistent")))
LANE = Path(os.environ.get("R", str(Path(__file__).resolve().parents[7])))
MODEL = "models/demos/blackhole/qwen38_flash_next"
PKG = f"{MODEL}/persistent"
SERVED_CACHE = PD / "jit-cache-next-chip"
SERVED_TREE = PD / "flash-next"  # the served checkout (the dephash paths start with it)
REF = "bc4440cfd9"  # serve/next: 8bf2714dc5's kernels and arguments (the commits after it change documents)
RISCS = ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")


def git(*args, cwd=LANE) -> bytes:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True).stdout


def builds(cache: Path) -> list[Path]:
    """Every kernel build directory of a JIT cache (kernels/<name>/<hash>)."""

    return sorted(Path(d) for d in glob.glob(str(cache / "*" / "kernels" / "*" / "*")) if Path(d).is_dir())


def dependencies(cache: Path, tree: Path) -> dict[str, set[str]]:
    """{path relative to ``tree``: the kernels that compiled it} from every build's dephash files."""

    out = collections.defaultdict(set)
    prefix = str(tree).rstrip("/") + "/"
    for d in builds(cache):
        for f in d.glob("*/*.dephash"):
            for line in f.read_text().splitlines():
                p = line.split("\t")[0].strip('"')
                if p.startswith(prefix):
                    out[os.path.normpath(p[len(prefix):])].add(d.parent.name)
    return out


def at_ref(path: str, ref: str) -> bytes | None:
    """The file at serve/next's commit; a file git does not track (the toolchain, the precompiled firmware) as the served
    checkout has it."""

    try:
        return git("show", f"{ref}:{path}")
    except subprocess.CalledProcessError:
        served = SERVED_TREE / path
        return served.read_bytes() if served.exists() else None


def check_deps(cache: Path, ref: str) -> tuple[bool, dict]:
    deps = dependencies(cache, SERVED_TREE)
    differ = {}
    for path, kernels in sorted(deps.items()):
        here = LANE / path
        mine = here.read_bytes() if here.exists() else None
        if mine != at_ref(path, ref):
            differ[path] = sorted(kernels)
    print(f"P1ID deps: {len(deps)} files compiled into {len({k for ks in deps.values() for k in ks})} served kernels; {len(differ)} differ from {ref}")
    for path, kernels in differ.items():
        print(f"P1ID   {path}: {', '.join(kernels)}")
    return not differ, differ


def check_args(ref: str) -> tuple[bool, list]:
    names = git("diff", "--name-only", "--diff-filter=MD", ref, "HEAD", "--", f"{PKG}/*.py").decode().split()
    worktree = git("diff", "--name-only", "--diff-filter=MD", "--", f"{PKG}/*.py").decode().split()
    paths = sorted({n for n in names + worktree if not Path(n).name.startswith("test_") and "/probes/" not in n and "/analysis/" not in n and "/b1/tools/" not in n})
    print(f"P1ID args: {len(paths)} Python file(s) on the argument path differ from {ref}")
    for p in paths:
        print(f"P1ID   {p}")
    return not paths, paths


# ---- build: the served kernels from both trees on the mock cluster

def served_inputs(cache: Path, kernel: str) -> dict:
    """The served build's recorded inputs for ``kernel``: named args a RISC, defines, CB formats and tiles, compute mode."""

    named, defines, desc, source = {}, None, None, None
    for d in sorted((cache.glob(f"*/kernels/{kernel}/*"))):
        risc = next((r for r in RISCS if (d / r).is_dir()), None)
        text = (d / "named_args_generated.h").read_text() if (d / "named_args_generated.h").exists() else ""
        args = {k: int(v) for k, v in re.findall(r"static constexpr uint32_t (\w+) = (\d+);", text)}
        key = "trisc" if risc and risc.startswith("trisc") else risc
        named[key] = args
        inc = (d / "kernel_includes.hpp")
        if inc.exists():
            m = re.search(r'#include "([^"]+\.cpp)"', inc.read_text())
            source = m.group(1) if m else source
        if key == "trisc":
            defines = [(k, v) for k, v in re.findall(r"#define (\w+) (.*)", (d / "defines_generated.h").read_text()) if k != "NOC_MODE"]
            desc = (d / "chlkc_descriptors.h").read_text()
    if desc is None or source is None:
        raise RuntimeError(f"{kernel}: no TRISC build or no source in {cache}")
    arrays = {n: [int(x) for x in body.replace("\n", "").split(",") if x.strip()]
              for n, body in re.findall(r"constexpr uint8_t (\w+)\[\d+\] = \{([^}]*)\}", desc)}
    arrays.update({n: [int(x) for x in body.replace("\n", "").split(",") if x.strip()]
                   for n, body in re.findall(r"constexpr uint16_t (\w+)\[\d+\] = \{([^}]*)\}", desc)})
    fidelity = int(re.search(r"MathFidelity>\((\d+)\)", desc).group(1))
    approx = "APPROX = true" in desc
    fp32 = "DST_ACCUM_MODE = true" in desc
    full = "SyncFull" in desc
    return {"named": named, "defines": defines, "arrays": arrays, "fidelity": fidelity, "approx": approx, "fp32": fp32, "full_sync": full,
            "source": source, "desc": desc}


FORMATS = {0: "float32", 5: "bfloat16", 6: "bfloat8_b", 7: "bfloat4_b"}


ARCHIVED = (f"{PKG}/b1", f"{PKG}/kernels", f"{MODEL}/ttnn/fused", "models/demos/deepseek_v3_b1/unified_kernels")


def source_tree(out: Path, commit: str) -> Path:
    """A commit's kernel sources at their relative places (the kernels' relative includes reach these four directories);
    everything else a kernel compiles (tt_metal, the toolchain) is this checkout's, which ``deps`` shows is the served one."""

    root = out / f"src-{commit}"
    if not (root / PKG).exists():
        root.mkdir(parents=True, exist_ok=True)
        archive = subprocess.run(["git", "archive", commit, *ARCHIVED], cwd=LANE, check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(root)], input=archive, check=True)
    return root


def build(out: Path, cache: Path, kernels: list[str], commits=()) -> bool:
    import torch
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.persistent import bench
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent.b1 import builder
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    if not bench.MOCK:
        raise SystemExit("build runs on the mock cluster only (bin/offchip)")
    trees = [("serve", source_tree(out, REF)), *[(c, source_tree(out, c)) for c in commits], ("lane", LANE)]
    mesh = osh.open_mesh()
    ok = True
    report = {}
    try:
        cc = ttnn.CoreCoord(1, 1)
        core = ttnn.CoreRangeSet([ttnn.CoreRange(cc, cc)])
        stand = ttnn.from_torch(torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        stand2 = ttnn.from_torch(torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                 mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        acc = fp.accessor_args(stand)
        sems = [fp.semaphore_descriptor(k, core) for k in range(16)]
        for kernel in kernels:
            s = served_inputs(cache, kernel)
            a = s["arrays"]
            cbs, fp32_cbs = [], []
            for index, fmt in enumerate(a["unpack_src_format"]):
                if fmt == 255:
                    continue
                if fmt not in FORMATS:
                    raise RuntimeError(f"{kernel}: CB {index} has data format {fmt}")
                r_dim = a["unpack_tile_r_dim"][index]
                size = a["unpack_tile_size"][index]
                tile = ttnn.TileDescriptor(ttnn.Tile([r_dim, a["unpack_tile_c_dim"][index]]))
                cbs.append(ttnn.CBDescriptor(total_size=2 * size, core_ranges=core, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=index, data_format=getattr(ttnn, FORMATS[fmt]), page_size=size, tile=tile)]))
                if fmt == 0 and a["unpack_dst_format"][index] == 0:
                    fp32_cbs.append(index)
            fidelity = {0: ttnn.MathFidelity.LoFi, 2: ttnn.MathFidelity.HiFi2, 3: ttnn.MathFidelity.HiFi3, 4: ttnn.MathFidelity.HiFi4}[s["fidelity"]]
            config = builder.compute_config(fidelity, fp32_dest=s["fp32"], approx=s["approx"], full_sync=s["full_sync"],
                                            unpack_fp32=fp32_cbs)
            # the positional arguments' form a kernel (the served build does not record their values): route_hub's DM RISCs take
            # the gamma tensor's accessor then the gated tensor's; GdnHead's reader and writer take the rows (1) then accessors;
            # layer_route's streamer BRISC the projection row tensor's accessor
            positional = {"route_hub_kernel": {"ncrisc": acc * 8, "brisc": acc * 8},
                          "layer_route_head_kernel": {"ncrisc": [1, *acc * 16], "brisc": [1, *acc * 16]},
                          "layer_route_streamer_kernel": {"brisc": acc * 8}}.get(kernel, {})
            rt = {risc: [(cc, [0] * 160)] for risc in ("ncrisc", "brisc", "trisc")}
            rel = s["source"].split(str(SERVED_TREE) + "/", 1)[-1]
            for tree, root in trees:
                named = {k: dict(v) for k, v in s["named"].items()}
                if tree != "serve" and kernel == "route_hub_kernel" and "rh_rows" in (root / rel).read_text():
                    for risc in ("ncrisc", "brisc"):
                        named[risc]["rh_rows"] = 1  # stage3_hubs.route_hub's rows = 1 (this lane's P_1 named arguments)
                before = set(map(str, builds(Path(os.environ["TT_METAL_CACHE"]))))
                desc = ttnn.MeshProgramDescriptor()
                kern = builder.unified_kernel(str(root / rel), core, rt, named, positional, config, s["defines"])
                desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, 3))] = fp.program_descriptor(kern, cbs=cbs, semaphores=sems)
                ttnn.generic_op([stand, stand2], desc)
                ttnn.synchronize_device(mesh)
                new = sorted(set(map(str, builds(Path(os.environ["TT_METAL_CACHE"])))) - before)
                report[(kernel, tree)] = [Path(d) for d in new]
                print(f"P1ID build {kernel} from {tree}: {len(new)} build(s)", flush=True)
    finally:
        osh.close_mesh(mesh) if hasattr(osh, "close_mesh") else ttnn.close_mesh_device(mesh)
    objcopy = LANE / "runtime/sfpi/compiler/bin/riscv-tt-elf-objcopy"
    results = {}
    for kernel in kernels:
        served = served_inputs(cache, kernel)
        sides = {}
        for tree, _ in trees:
            per = {}
            for d in report[(kernel, tree)]:
                risc = next(r for r in RISCS if (d / r).is_dir())
                key = "trisc" if risc.startswith("trisc") else risc
                gen = (d / "named_args_generated.h").read_text()
                args = {k: int(v) for k, v in re.findall(r"static constexpr uint32_t (\w+) = (\d+);", gen)}
                same_named = {k: v for k, v in args.items() if k != "rh_rows"} == served["named"][key]
                same_desc = key != "trisc" or (d / "chlkc_descriptors.h").read_text() == served["desc"]
                md5 = {}
                for elf in sorted(d.glob("*/*.elf")):
                    if elf.name.endswith(".xip.elf"):
                        continue
                    with tempfile.NamedTemporaryFile() as t:
                        subprocess.run([str(objcopy), "-O", "binary", str(elf), t.name], check=True)
                        md5[elf.stem] = hashlib.md5(Path(t.name).read_bytes()).hexdigest()
                per[key] = {"named_as_served": same_named, "descriptors_as_served": same_desc, "md5": md5}
            sides[tree] = per
        inputs = all(v["named_as_served"] and v["descriptors_as_served"] for side in sides.values() for v in side.values())
        results[kernel] = {"inputs_as_served": inputs, **sides}
        for tree, _ in trees[1:]:
            differ = sorted(r for k in sides["serve"] for r in sides["serve"][k]["md5"] if sides["serve"][k]["md5"][r] != sides[tree].get(k, {}).get("md5", {}).get(r))
            results[kernel][f"differ_{tree}"] = differ
            ok &= not differ and inputs
            print(f"P1ID {kernel} from {tree}: binaries {'EQUAL to serve/next' if not differ else 'DIFFER from serve/next on ' + ', '.join(differ)}; "
                  f"recorded inputs {'as served' if inputs else 'NOT as served'}", flush=True)
    (out / "p1_identity_build.json").write_text(json.dumps(results, indent=1, sort_keys=True))
    return ok


def cache_index(cache: Path) -> dict:
    """{(kernel, named-args and defines key): [per-RISC md5 of the loadable bytes]} for every build in a JIT cache."""

    objcopy = LANE / "runtime/sfpi/compiler/bin/riscv-tt-elf-objcopy"
    out = collections.defaultdict(list)
    for d in builds(cache):
        gen = b"".join((d / n).read_bytes() for n in ("named_args_generated.h", "defines_generated.h", "chlkc_descriptors.h") if (d / n).exists())
        md5 = {}
        for elf in sorted(d.glob("*/*.elf")):
            if elf.name.endswith(".xip.elf"):
                continue
            with tempfile.NamedTemporaryFile() as t:
                subprocess.run([str(objcopy), "-O", "binary", str(elf), t.name], check=True)
                md5[elf.stem] = hashlib.md5(Path(t.name).read_bytes()).hexdigest()
        out[(d.parent.name, hashlib.md5(gen).hexdigest()[:12])].append(tuple(sorted(md5.items())))
    return out


def compare(a: Path, b: Path) -> bool:
    ia, ib = cache_index(a), cache_index(b)
    missing = sorted(set(ia) - set(ib))
    extra = sorted(set(ib) - set(ia))
    differ = sorted(k for k in set(ia) & set(ib) if sorted(ia[k]) != sorted(ib[k]))
    print(f"P1ID cmp: {len(ia)} builds in {a}, {len(ib)} in {b}; {len(missing)} only in the first, {len(extra)} only in the second, "
          f"{len(differ)} with other binaries")
    for k in missing:
        print(f"P1ID   only in the first: {k[0]} {k[1]}")
    for k in extra:
        print(f"P1ID   only in the second: {k[0]} {k[1]}")
    for k in differ:
        print(f"P1ID   other binaries: {k[0]} {k[1]}")
    return not missing and not differ


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cache = SERVED_CACHE
    if "--cache" in argv:
        i = argv.index("--cache")
        cache = Path(argv[i + 1])
        del argv[i : i + 2]
    what = argv[0] if argv else "deps"
    if what == "deps":
        return 0 if check_deps(cache, REF)[0] else 4
    if what == "args":
        return 0 if check_args(REF)[0] else 4
    if what == "build":
        out = Path(argv[1]) if len(argv) > 1 else Path(os.environ.get("LANE_RUNS", "/tmp")) / "p1-identity"
        out.mkdir(parents=True, exist_ok=True)
        os.environ["TT_METAL_CACHE"] = str(out / "jit")  # a fresh JIT cache: each build's binaries are the directories it adds
        (out / "jit").mkdir(exist_ok=True)
        _, differ = check_deps(cache, REF)
        kernels = sorted({k for ks in differ.values() for k in ks})
        commits = [a.split("=", 1)[1] for a in argv if a.startswith("--commits=")]
        commits = commits[0].split(",") if commits else []
        only = [a.split("=", 1)[1] for a in argv if a.startswith("--kernels=")]
        kernels = only[0].split(",") if only else kernels
        return 0 if build(out, cache, kernels, commits) else 4
    if what == "cmp":
        return 0 if compare(Path(argv[1]), Path(argv[2])) else 4
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
