"""P_R as one program (b1/ROWS_PROGRAM.md 5.8): a GDN launch and a QSA launch at the same R (``merge``), or any kinds of launch
at it such as P_R's lead launch (``merge_all``; rows_program/lead_launch.py, section 5.9), made the same program on every chip,
so that tt-metal keeps one program, and its binaries in the kernel-config ring, for every kind of launch.

tt-metal's cache key for a generic_op launch is each chip's program descriptor's structure (``ttnn.compute_program_descriptor_hash``:
every kernel's source, cores, compile-time arguments, defines and configuration, the buffers and the semaphores; not the values
of the runtime arguments or the buffers' addresses), and a cached program must keep each core's count of runtime arguments
(``layer_route.shape``).  ``merge`` takes the two launches as their builders make them (gdn_rows.program with the union
streamers; qsa_launch.program with ``hub=`` the GDN launch's route hub block) and gives every kind the union:

  * a kernel that several kinds run (the union streamer kernel, the route hubs, the fabric core; with the lead launch the
    heads too) must be built the same by each, its runtime arguments padded with zeros to the largest count a core;
  * a kernel that a kind does not run runs there idle, with zeros, when it has an idle first word: the heads
    (layer_route_head_kernel.cpp) in a QSA launch, and the QSA launch's hub 2 and aggregators in the others, as
    kernels/rows_qsa_hub_kernel.cpp and kernels/rows_agg_kernel.cpp (qsa_rows' kernels with a first word that is 1 in a QSA
    launch and 0 elsewhere);
  * the buffers are every kind's: each kind's sit on cores of their own or are the same buffer, and an index that two kinds
    give different buffers on one core is refused;
  * the semaphores are every kind's, one descriptor for each id and initial value over the cores of any; an id with two
    initial values on one core is refused.

With ``lean_stamps`` (the default) the route hubs take ROUTE_LEAN_STAMPS: a step's stamps are its start and end alone, which
frees the code the one program's kernel-config ring needs at three and five rows.  A kernel that only one kind runs and that has
no idle word is refused.  Nothing here changes a kernel that another program runs: the two wrappers are this program's own
files, and every other build compiles route_hub.hpp without ROUTE_LEAN_STAMPS.
"""

from __future__ import annotations

from pathlib import Path

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.layer_route import op as lr
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.stage3_hubs import op as hop

KDIR = Path(__file__).resolve().parent / "kernels"
QSA_HUB_KERNEL = KDIR / "rows_qsa_hub_kernel.cpp"
AGG_KERNEL = KDIR / "rows_agg_kernel.cpp"
# the QSA launch's kernels that the GDN launch does not run, and their wrappers with the idle word
WRAP = {Path(qr.ROWS_HUB).name: QSA_HUB_KERNEL, Path(qr.AGG).name: AGG_KERNEL}
# the kernels whose first runtime word 0 leaves them idle (the rest of their arguments zeros)
IDLE = {Path(rop.HEAD_KERNEL).name, QSA_HUB_KERNEL.name, AGG_KERNEL.name}
STEMS = (QSA_HUB_KERNEL.stem, AGG_KERNEL.stem)
# the route hubs' stamps in the one program: a step's start and end alone (route_hub.hpp), the code the ring needs
LEAN = ("ROUTE_LEAN_STAMPS", "1")
ROUTE_HUB = Path(str(hop.ROUTE_KERNEL)).name
KINDS = ("GDN", "QSA")  # merge's two kinds; merge_all takes any, e.g. with P_R's lead launch (rows_program/lead_launch.py)


def cores(crs) -> list[tuple[int, int]]:
    return sorted({(x, y) for r in crs.ranges() for x in range(r.start.x, r.end.x + 1) for y in range(r.start.y, r.end.y + 1)})


def core_set(cs) -> ttnn.CoreRangeSet:
    """A CoreRangeSet of the cores ``cs``: one range a run of consecutive x in a row."""

    ranges, rows = [], {}
    for x, y in sorted(set(cs)):
        rows.setdefault(y, []).append(x)
    for y, xs in sorted(rows.items()):
        start = prev = xs[0]
        for x in xs[1:] + [None]:
            if x is not None and x == prev + 1:
                prev = x
                continue
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(start, y), ttnn.CoreCoord(prev, y)))
            if x is not None:
                start = prev = x
    return ttnn.CoreRangeSet(ranges)


def args(kd, core) -> list[int]:
    try:
        return [int(v) for v in kd.runtime_args[core[0]][core[1]]]
    except IndexError:  # no runtime arguments on this core
        return []


def risc(kd) -> str:
    name = type(kd.config).__name__
    if "Compute" in name:
        return "trisc"
    if "Reader" in name:
        return "ncrisc"
    if "Writer" in name:
        return "brisc"
    return "brisc" if str(kd.config.processor).endswith("RISCV_0") else "ncrisc"


def key(kd) -> tuple:
    """A kernel within a program: its file, its RISC and its cores."""

    return Path(str(kd.kernel_source)).name, risc(kd), tuple(cores(kd.core_ranges))


def build(kd) -> tuple:
    """What a kernel's binary is built from, as layer_route.shape takes it: compile-time arguments, defines and configuration."""

    return lr.shape(ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=[]))[0][0][2:6]


def set_args(kd, core, values: list[int]):
    kd.runtime_args[core[0]][core[1]] = [int(v) for v in values]


def own(pd) -> ttnn.ProgramDescriptor:
    """A copy of a chip's program to change (ProgramDescriptor copies what it is given; its kernels index by reference)."""

    return ttnn.ProgramDescriptor(kernels=list(pd.kernels), semaphores=list(pd.semaphores), cbs=list(pd.cbs))


def wrap(pd) -> list[str]:
    """The QSA launch's hub 2 and aggregator kernels in ``pd`` as their wrappers, with the first word 1 on every core."""

    done = []
    for i in range(len(pd.kernels)):
        kd = pd.kernels[i]
        name = Path(str(kd.kernel_source)).name
        if name in WRAP:
            kd.kernel_source = str(WRAP[name])
            for c in cores(kd.core_ranges):
                set_args(kd, c, [1] + args(kd, c))
            done.append(f"{name}:{risc(kd)}")
    return done


def cb_key(cb) -> tuple:
    # the data format does not convert to Python; a buffer's page size follows it (layer_route.shape)
    return int(cb.total_size), tuple(cores(cb.core_ranges)), tuple((int(f.buffer_index), int(f.page_size)) for f in cb.format_descriptors)


def lean(pd) -> int:
    """The route hubs' kernels in ``pd`` with ROUTE_LEAN_STAMPS -> how many."""

    n = 0
    for i in range(len(pd.kernels)):
        kd = pd.kernels[i]
        if Path(str(kd.kernel_source)).name == ROUTE_HUB:
            kd.defines = [tuple(d) for d in kd.defines if tuple(d)[0] != LEAN[0]] + [LEAN]
            n += 1
    return n


def merge_chips(progs: list, names=KINDS, lean_stamps: bool = True) -> tuple:
    """One chip's programs of several kinds (``progs``, named ``names``) -> ([each kind's program], a summary): one program,
    a set of arguments a kind.  ``lean_stamps``: the route hubs with ROUTE_LEAN_STAMPS (every kind)."""

    n = len(progs)
    if n < 2 or len(names) != n:
        raise ValueError("two kinds or more, one name a kind")
    ps = [own(p) for p in progs]
    wrapped = [w for p in ps for w in wrap(p)]
    if lean_stamps and len({lean(p) for p in ps}) != 1:
        raise RuntimeError("the kinds do not run the same route hubs")
    keep = []  # the one-kernel programs that hold the idle copies until the chip's programs are made
    idx = []
    for p in ps:
        k = {key(p.kernels[i]): i for i in range(len(p.kernels))}
        if len(k) != len(p.kernels):
            raise RuntimeError("two kernels of one launch share a file, a RISC and cores")
        idx.append(k)
    order = []
    for k in idx:
        order += [x for x in k if x not in order]
    out = [[] for _ in ps]
    shared, idle = [], {name: [] for name in names}
    for k in order:
        have = [p.kernels[idx[j][k]] if k in idx[j] else None for j, p in enumerate(ps)]
        present = [kd for kd in have if kd is not None]
        if any(build(kd) != build(present[0]) for kd in present[1:]):
            raise RuntimeError(f"{k[0]} ({k[1]}): the kinds build it differently: one program needs one binary")
        if len(present) < n and k[0] not in IDLE:
            kinds = [names[j] for j in range(n) if have[j] is not None]
            raise RuntimeError(f"{k[0]} ({k[1]}) runs only in the {', '.join(kinds)} launch and has no idle word")
        for c in k[2]:
            m = max(len(args(kd, c)) for kd in present)
            for kd in present:
                xa = args(kd, c)
                set_args(kd, c, xa + [0] * (m - len(xa)))
        if len(present) > 1:
            shared.append(f"{k[0]}:{k[1]}")
        for j in range(n):
            if have[j] is not None:
                out[j].append(have[j])
                continue
            tmp = ttnn.ProgramDescriptor(kernels=[present[0]], semaphores=[], cbs=[])
            keep.append(tmp)
            copy = tmp.kernels[0]
            for c in k[2]:
                set_args(copy, c, [0] * len(args(present[0], c)))
            out[j].append(copy)
            idle[names[j]].append(f"{k[0]}:{k[1]}")
    # the buffers: each kind's own descriptor of a buffer the kinds share (a buffer backed by a tensor names its tensor)
    groups = []
    for j, p in enumerate(ps):
        for x in p.cbs:
            g = next((g for g in groups if g[j] is None and cb_key(g[next(i for i in range(n) if g[i] is not None)]) == cb_key(x)), None)
            if g is None:
                g = [None] * n
                groups.append(g)
            g[j] = x
    first = [next(x for x in g if x is not None) for g in groups]
    slots = {}
    for x in first:
        size, cs, fmts = cb_key(x)
        for c in cs:
            for index, page in fmts:
                if (c, index) in slots and slots[(c, index)] != (size, page):
                    raise RuntimeError(f"core {c}: buffer {index} is {slots[(c, index)]} in one kind and {(size, page)} in another")
                slots[(c, index)] = (size, page)
    # the semaphores: one descriptor an id, initial value and core type, over the cores of every kind
    init, proto = {}, {}
    for pd in ps:
        for s in pd.semaphores:
            t, i, v = str(s.core_type), int(s.id), int(s.initial_value)
            for c in cores(s.core_ranges):
                if init.get((t, i, c), v) != v:
                    raise RuntimeError(f"core {c}: semaphore {i} starts at {init[(t, i, c)]} in one kind and {v} in another")
                init[(t, i, c)] = v
            proto.setdefault((t, i, v), s)
    by = {}
    for (t, i, c), v in init.items():
        by.setdefault((t, i, v), set()).add(c)
    sems = []
    for (t, i, v), cs in sorted(by.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        sems.append(ttnn.SemaphoreDescriptor(id=i, core_type=proto[(t, i, v)].core_type, core_ranges=core_set(cs), initial_value=v))
    programs = [ttnn.ProgramDescriptor(kernels=out[j], semaphores=sems, cbs=[g[j] if g[j] is not None else f for g, f in zip(groups, first)])
                for j in range(n)]
    del keep
    summary = {"lean stamps": lean_stamps, "shared": shared, "idle": idle, "wrapped": wrapped, "buffers": len(groups),
               "shared buffers": sum(1 for g in groups if sum(x is not None for x in g) > 1), "semaphores": len(sems)}
    return programs, summary


def merge_chip(pg, pq, lean_stamps: bool = True) -> tuple:
    """One chip's GDN and QSA programs -> (the GDN launch's, the QSA launch's, a summary): ``merge_chips`` of the two."""

    (G, Q), summary = merge_chips([pg, pq], KINDS, lean_stamps)
    return G, Q, summary


def check(*programs) -> None:
    """Refuses programs that tt-metal would cache as more than one (the hash) or that differ in a core's count of arguments."""

    if len({ttnn.compute_program_descriptor_hash(p) for p in programs}) != 1:
        raise RuntimeError("the kinds' programs hash differently: more than one program")
    if any(lr.shape(p) != lr.shape(programs[0]) for p in programs[1:]):
        raise RuntimeError("the kinds' programs differ in their shape (a core's count of runtime arguments)")


def merge_all(meshes: list, names=KINDS, lean_stamps: bool = True) -> tuple:
    """Launches of several kinds at one R (``meshes``, named ``names``) as one program on every chip -> ([each kind's
    MeshProgramDescriptor], [([each kind's chip program], its summary)] in the mesh's order).  ``lean_stamps``: the route hubs'
    step stamps are the start and end alone (ROUTE_LEAN_STAMPS), which the one program's kernel-config ring needs at three and
    five rows."""

    by = [{str(r): (r, pd) for r, pd in list(m)} for m in meshes]  # a MeshProgramDescriptor iterates as (range, program)
    if any(set(b) != set(by[0]) for b in by[1:]):
        raise RuntimeError("the launches are not on the same chips")
    outs, chips = [ttnn.MeshProgramDescriptor() for _ in meshes], []
    for name in by[0]:
        r = by[0][name][0]
        programs, summary = merge_chips([b[name][1] for b in by], names, lean_stamps)
        check(*programs)
        for o, p in zip(outs, programs):
            o[r] = p
        chips.append((programs, summary))
    return outs, chips


def restore_at(mesh: ttnn.MeshProgramDescriptor, last: bool, hub0, streamer: str, flag: int, flags_arg: int) -> tuple:
    """A launch at R rows built with ROUTE_RESTORE_LAST, as a verify pass's last launch (``last``) or another: in the last,
    hub 0's step flags (its data-movement kernel's word 13 + 6 x its rectangles + ``flags_arg``) take ``flag``, so it restores
    P_1's words; in the others the streamers' restore word (the union kernel ``streamer``'s word 2) is 0, so they do not.  The
    arguments' counts stay: the same program.  -> (the launch, the hub words and the streamer words changed a chip)."""

    out, hubs, words = ttnn.MeshProgramDescriptor(), 0, 0
    for r, pd in list(mesh):
        p = own(pd)
        for i in range(len(p.kernels)):
            kd = p.kernels[i]
            name = Path(str(kd.kernel_source)).name
            if name == ROUTE_HUB and risc(kd) == "brisc" and last:
                for c in cores(kd.core_ranges):
                    if tuple(c) == tuple(hub0):
                        a = args(kd, c)
                        at = 13 + 6 * a[12] + flags_arg
                        a[at] |= flag
                        set_args(kd, c, a)
                        hubs += 1
            elif name == streamer and not last:
                for c in cores(kd.core_ranges):
                    a = args(kd, c)
                    if len(a) > 2 and a[2]:
                        a[2] = 0
                        set_args(kd, c, a)
                        words += 1
        out[r] = p
    n = len(list(mesh))
    if last and hubs != n:
        raise RuntimeError(f"the pass's last launch: hub 0's data-movement kernel found on {hubs} of {n} chips")
    return out, (hubs // n if n else 0, words // n if n else 0)


def merge(gdn: ttnn.MeshProgramDescriptor, qsa: ttnn.MeshProgramDescriptor, lean_stamps: bool = True) -> tuple:
    """The GDN launch and the QSA launch at one R as one program on every chip -> (the GDN launch's MeshProgramDescriptor, the
    QSA launch's, [(chip's GDN program, its QSA program, its summary)] in the mesh's order): ``merge_all`` of the two."""

    (G, Q), chips = merge_all([gdn, qsa], KINDS, lean_stamps)
    return G, Q, [(ps[0], ps[1], s) for ps, s in chips]
