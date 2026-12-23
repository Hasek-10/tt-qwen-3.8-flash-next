"""Run a probe on the mock and dump what each program it builds puts on chosen cores: every ttnn.ProgramDescriptor made is
recorded with its caller, and for each core given, the kernels that run there (source, defines, compile-time arguments, named
ones, the core's runtime arguments, config), the semaphores declared there and the circular buffers (ids, sizes, a tensor's
address when one backs it).  Programs are numbered in the order they are made; a launch's ranks are consecutive.

usage: rows_program_desc_dump.py OUT.json X,Y[;X,Y...] -- PROBE.py [ARGS...]
"""

from __future__ import annotations

import inspect
import json
import os
import runpy
import sys

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v]
import ttnn  # noqa: E402

RECORDS = []
_PD = ttnn.ProgramDescriptor


def ranges_have(crs, xy) -> bool:
    for rg in crs.ranges():
        if rg.start.x <= xy[0] <= rg.end.x and rg.start.y <= xy[1] <= rg.end.y:
            return True
    return False


def plain(v):
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if hasattr(v, "x") and hasattr(v, "y"):
        return [int(v.x), int(v.y)]
    try:
        return [plain(x) for x in v]
    except TypeError:
        return str(v)


def rt_for(k, xy):
    rt = k.runtime_args
    try:  # [x][y] -> args
        return [int(a) for a in rt[xy[0]][xy[1]]]
    except Exception:  # noqa: BLE001
        pass
    try:  # [(core, args)]
        for core, args in rt:
            if (int(core.x), int(core.y)) == tuple(xy):
                return [int(a) for a in args]
    except Exception:  # noqa: BLE001
        pass
    return str(rt)[:200]


def on_core(pd, xy):
    ks = []
    for k in pd.kernels:
        if not ranges_have(k.core_ranges, xy):
            continue
        ks.append({"source": str(k.kernel_source).split("/")[-1][:120], "config": type(k.config).__name__ + ":" + str(plain(getattr(k.config, "processor", ""))),
                   "defines": plain(k.defines), "ct": plain(k.compile_time_args), "named": plain(k.named_compile_time_args), "rt": rt_for(k, xy),
                   "common_rt": plain(k.common_runtime_args)})
    sems = sorted((int(s.id), int(s.initial_value)) for s in pd.semaphores if ranges_have(s.core_ranges, xy))
    cbs = []
    for c in pd.cbs:
        if ranges_have(c.core_ranges, xy):
            cbs.append({"ids": [int(f.buffer_index) for f in c.format_descriptors], "size": int(c.total_size),
                        "pages": [int(f.page_size) for f in c.format_descriptors], "fmt": [int(f.data_format_as_uint8) for f in c.format_descriptors],
                        "backed": int(c.buffer_address()) if c.has_buffer() else None, "offset": int(getattr(c, "address_offset", 0) or 0)})
    return {"kernels": ks, "semaphores": sems, "cbs": cbs}


class PD(_PD):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        fr = inspect.stack()[1]
        RECORDS.append((f"{fr.filename.split('/')[-2]}/{fr.filename.split('/')[-1]}:{fr.lineno}:{fr.function}", self))


def main():
    argv = sys.argv[1:]
    cut = argv.index("--")
    out, cores = argv[0], [tuple(int(v) for v in c.split(",")) for c in argv[1].split(";")]
    ttnn.ProgramDescriptor = PD
    sys.argv = [argv[cut + 1]] + argv[cut + 2 :]
    code = 0
    try:
        runpy.run_path(argv[cut + 1], run_name="__main__")
    except SystemExit as e:
        code = e.code
    finally:
        dump = []
        for n, (caller, pd) in enumerate(RECORDS):
            dump.append({"n": n, "caller": caller, "cores": {f"{x},{y}": on_core(pd, (x, y)) for x, y in cores}})
        with open(out, "w") as fh:
            json.dump(dump, fh, indent=1)
        print(f"DESCDUMP {len(RECORDS)} programs -> {out} (probe exit {code})", flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
