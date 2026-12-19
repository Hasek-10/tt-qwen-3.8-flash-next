"""One registry for a program's ids and the checks of BUILDER-NOTES sections 2 and 8, before anything is built or run.

A program is described by its kernels (a core set, the code size a RISC from a mock build, the defines, the blocks it runs), its
buffers (an index on a core set, the producer and the acknowledger, whether the block leaves it empty), its semaphores (an id on
a core set, and the cores whose slot of that id other cores write: a multicast's or a remote increment's reach), the L1 tensors
(allocated in lockstep: one core's tensor costs every core) and the fabric senders.  Nothing here imports ttnn: a description is
plain data, so the checks run on the CPU (``today_gdn_route``, ``today_attention_route`` and ``stage3`` build theirs from the ops'
own id functions and a geometry given as plain data).

Ids.  Program semaphore ids are per core: a program declares each id on a core range, and a core's slot n is only another
core's business if that core writes it.  So an id is *occupied* on a core when a semaphore with that id is declared there or
some semaphore's reach covers the core.  ``sem`` hands out the lowest id that is free on its cores and its reach (or checks a
fixed one); that is the allocation scheme section 2 asks for: id 15 can be the head split's gather on the head cores and the LM
head's DONE on the LM hub core, because neither reaches the other's cores.  Buffer indices are per core the same way.

Checks (``check``), each a ``Problem(kind, text)``:
  budget.code     the kernels' code on a core (all five RISCs) over the kernel-config buffer, 69 KB (from mock builds)
  budget.sems     a core needing more than 16 semaphore ids (raised by ``sem`` at assignment)
  budget.l1       the buffers on a core plus every L1 tensor (lockstep) over 1,536 KB
  budget.fabric   two senders on one link and direction of a chip
  budget.cores    more cores than the grid, or a core with two kernels on one RISC
  lint.producer   a buffer with more than one producer or acknowledger on a core (lesson 1)
  lint.drain      a buffer a block leaves holding pages (lesson 2)
  lint.define     a define two blocks of one kernel give different values, a reserved name (lesson 3: RUN), or an unprefixed
                  define in a kernel of several blocks (a warning: ``warn=True``)
  lint.signal     a signal to another core that is not preceded by an acknowledged write barrier (lesson 4)
  lint.size       one buffer index with two sizes on overlapping cores, or inside one kernel's core range (lesson 7)
  lint.reach      a semaphore's reach covering a core where its id is another semaphore's (lesson 9)
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict

Core = tuple  # (x, y), logical

CODE_BYTES = 69 * 1024  # the kernel-config buffer a core (tt_metal/llrt/hal/tt-1xx/blackhole/bh_hal_tensix.cpp)
SEM_IDS = 16
CB_IDS = 64
L1_BYTES = 1536 * 1024
RISCS = ("ncrisc", "brisc", "trisc0", "trisc1", "trisc2")
RESERVED_DEFINES = {"RUN"}  # tt-fabric's RouterCommand::RUN (BUILDER-NOTES lesson 3)


@dataclasses.dataclass
class Problem:
    kind: str
    text: str
    warn: bool = False

    def __str__(self):
        return f"{'warning' if self.warn else 'error'} {self.kind}: {self.text}"


@dataclasses.dataclass
class Kernel:
    name: str
    cores: frozenset
    code: dict  # risc -> bytes (riscv-tt-elf-size text + data), from a mock build
    blocks: tuple = ()
    defines: dict = dataclasses.field(default_factory=dict)  # name -> (value, block)
    riscs: tuple = RISCS
    prefixes: dict = dataclasses.field(default_factory=dict)  # block -> define prefix (blocks that prefix theirs)


@dataclasses.dataclass
class Sem:
    name: str
    id: int
    cores: frozenset
    reach: frozenset = frozenset()


@dataclasses.dataclass
class Buf:
    name: str
    index: int
    cores: frozenset
    bytes: int
    producers: tuple
    acknowledgers: tuple
    drained: bool = True


@dataclasses.dataclass
class Signal:
    sem: str
    sender: str
    to: frozenset
    acked: bool


class Registry:
    def __init__(self, grid=(11, 10), *, code_bytes=CODE_BYTES, sem_ids=SEM_IDS, cb_ids=CB_IDS, l1_bytes=L1_BYTES):
        self.grid, self.code_bytes, self.sem_ids, self.cb_ids, self.l1_bytes = tuple(grid), code_bytes, sem_ids, cb_ids, l1_bytes
        self.kernels: list[Kernel] = []
        self.sems: dict[str, Sem] = {}
        self.bufs: list[Buf] = []
        self.tensors: list[tuple[str, int]] = []
        self.senders: list[tuple[int, str, int, int, str]] = []  # (chip, kernel, link, direction, what)
        self.signals: list[Signal] = []
        self.problems: list[Problem] = []

    # ---- ids
    def _sem_busy(self, core) -> set:
        return {s.id for s in self.sems.values() if core in s.cores or core in s.reach}

    def sem(self, name: str, cores, *, reach=(), fixed: int | None = None) -> int:
        """A semaphore on ``cores`` whose slot other cores write on ``reach`` (multicast or remote increment targets).
        ``fixed``: today's id (checked, not chosen)."""

        if name in self.sems:
            raise ValueError(f"semaphore {name} is registered twice")
        cores, reach = frozenset(map(tuple, cores)), frozenset(map(tuple, reach)) - frozenset(map(tuple, cores))
        busy = set()
        for c in cores | reach:
            busy |= self._sem_busy(c)
        if fixed is None:
            free = [i for i in range(self.sem_ids) if i not in busy]
            if not free:
                self.problems.append(Problem("budget.sems", f"no semaphore id left for {name} on its {len(cores)} cores and {len(reach)} reached"))
                return -1
            fixed = free[0]
        elif fixed >= self.sem_ids:
            self.problems.append(Problem("budget.sems", f"{name} has id {fixed}, past the {self.sem_ids} a core"))
        elif fixed in busy:
            other = [s.name for s in self.sems.values() if s.id == fixed and (s.cores | s.reach) & (cores | reach)]
            self.problems.append(Problem("lint.reach", f"{name} takes id {fixed} where {other} already use it (declared or reached)"))
        self.sems[name] = Sem(name, fixed, cores, reach)
        return fixed

    def buf(self, name: str, cores, page_bytes: int, pages: int, *, producer: str | tuple, acknowledger: str | tuple, drained: bool = True,
            fixed: int | None = None) -> int:
        cores = frozenset(map(tuple, cores))
        producers = (producer,) if isinstance(producer, str) else tuple(producer)
        acks = (acknowledger,) if isinstance(acknowledger, str) else tuple(acknowledger)
        if fixed is None:
            busy = {b.index for b in self.bufs if b.cores & cores}
            free = [i for i in range(self.cb_ids) if i not in busy]
            if not free:
                raise RuntimeError(f"no buffer index left for {name}")
            fixed = free[0]
        self.bufs.append(Buf(name, fixed, cores, page_bytes * pages, producers, acks, drained))
        return fixed

    def kernel(self, name: str, cores, code: dict, *, blocks=(), defines=None, riscs=RISCS, prefixes=None):
        """``defines``: name -> (value, block) or name -> value (the kernel's only block)."""

        d = {}
        for k, v in (defines or {}).items():
            d[k] = v if isinstance(v, tuple) else (v, blocks[0] if blocks else name)
        self.kernels.append(Kernel(name, frozenset(map(tuple, cores)), dict(code), tuple(blocks), d, tuple(riscs), dict(prefixes or {})))

    def define_clash(self, kernel: str, name: str, value, block: str):
        """A second block of ``kernel`` gives the define ``name``: recorded, checked by ``check``."""

        k = next(k for k in self.kernels if k.name == kernel)
        if name in k.defines and k.defines[name][0] != value:
            self.problems.append(Problem("lint.define", f"{kernel}: {name} is {k.defines[name][0]!r} for {k.defines[name][1]} and {value!r} for {block}"))
        k.defines.setdefault(name, (value, block))

    def l1_tensor(self, name: str, n_bytes: int):
        self.tensors.append((name, int(n_bytes)))

    def sender(self, chip: int, kernel: str, link: int, direction: int, what: str = ""):
        self.senders.append((chip, kernel, link, direction, what))

    def signal(self, sem: str, sender: str, to, *, acked: bool):
        self.signals.append(Signal(sem, sender, frozenset(map(tuple, to)), acked))

    # ---- the checks
    def check(self) -> list[Problem]:
        out = list(self.problems)
        n_cores = self.grid[0] * self.grid[1]
        used = set()
        by_core_risc = defaultdict(list)
        code = defaultdict(int)
        for k in self.kernels:
            used |= k.cores
            for c in k.cores:
                code[c] += sum(k.code.get(r, 0) for r in k.riscs)
                for r in k.riscs:
                    by_core_risc[(c, r)].append(k.name)
            # defines
            for name, (value, block) in k.defines.items():
                if name in RESERVED_DEFINES:
                    out.append(Problem("lint.define", f"{k.name}: {name} is a reserved name (tt-fabric RouterCommand::{name}); prefix it"))
                if len(k.blocks) > 1:
                    pre = k.prefixes.get(block)
                    if not pre or not name.startswith(pre):
                        out.append(Problem("lint.define", f"{k.name}: {block}'s define {name} has no block prefix in a kernel of {len(k.blocks)} blocks",
                                           warn=True))
        outside = [c for c in used if not (0 <= c[0] < self.grid[0] and 0 <= c[1] < self.grid[1])]
        if outside or len(used) > n_cores:
            out.append(Problem("budget.cores", f"{len(used)} cores used of {n_cores}; outside the grid: {sorted(outside)[:4]}"))
        for (c, r), names in by_core_risc.items():
            if len(names) > 1:
                out.append(Problem("budget.cores", f"core {c} runs {names} on {r}"))
        for c, n in sorted(code.items()):
            if n > self.code_bytes:
                out.append(Problem("budget.code", f"core {c}: {n} B of kernel code, over {self.code_bytes} B"))
        # L1: the core's buffers plus every L1 tensor
        lockstep = sum(n for _, n in self.tensors)
        l1 = defaultdict(int)
        for b in self.bufs:
            for c in b.cores:
                l1[c] += b.bytes
        for c in used | set(l1):
            if l1[c] + lockstep > self.l1_bytes:
                out.append(Problem("budget.l1", f"core {c}: buffers {l1[c]} B + L1 tensors {lockstep} B over {self.l1_bytes} B"))
        # fabric
        seen = {}
        for chip, kname, link, direction, what in self.senders:
            key = (chip, link, direction)
            if key in seen and seen[key] != kname:
                out.append(Problem("budget.fabric", f"chip {chip} link {link} direction {direction}: {seen[key]} and {kname}"))
            seen.setdefault(key, kname)
        # buffers: one producer and one acknowledger, drained, one size per index on a core and per kernel range
        for b in self.bufs:
            if len(b.producers) != 1 or len(b.acknowledgers) != 1:
                out.append(Problem("lint.producer", f"buffer {b.name} (index {b.index}): producers {b.producers}, acknowledgers {b.acknowledgers}"))
            if not b.drained:
                out.append(Problem("lint.drain", f"buffer {b.name} (index {b.index}) is left holding pages"))
        for i, b in enumerate(self.bufs):
            for b2 in self.bufs[i + 1:]:
                if b.index == b2.index and b.cores & b2.cores:
                    what = "two sizes" if b.bytes != b2.bytes else "declared twice"
                    out.append(Problem("lint.size", f"index {b.index} on {len(b.cores & b2.cores)} shared cores: {b.name} and {b2.name} ({what})"))
        for k in self.kernels:
            sizes = defaultdict(set)
            for b in self.bufs:
                if b.cores & k.cores:
                    sizes[b.index].add(b.bytes)
            for index, s in sizes.items():
                if len(s) > 1:
                    out.append(Problem("lint.size", f"{k.name}: buffer index {index} has sizes {sorted(s)} inside the kernel's core range"))
        # semaphores: reach against the ids on the reached cores
        for s in self.sems.values():
            for s2 in self.sems.values():
                if s2 is s or s2.id != s.id:
                    continue
                clash = s.reach & (s2.cores | s2.reach)
                if clash and (s.name < s2.name or not (s2.reach & (s.cores | s.reach))):
                    out.append(Problem("lint.reach", f"{s.name} (id {s.id}) reaches {len(clash)} cores where {s2.name} has the same id, e.g. {sorted(clash)[0]}"))
        for g in self.signals:
            if g.sem not in self.sems:
                out.append(Problem("lint.signal", f"{g.sender} signals {g.sem}, which no core declares"))
            elif not g.to <= self.sems[g.sem].cores:
                out.append(Problem("lint.signal", f"{g.sender} signals {g.sem} on cores where it is not declared"))
            if not g.acked:
                out.append(Problem("lint.signal", f"{g.sender} signals {g.sem} without first waiting for its writes' acknowledgements"))
        return out

    def ids(self) -> dict:
        return {name: s.id for name, s in self.sems.items()}


# ------------------------------------------------------------------------------------------------ geometry as plain data


def plain_geometry(grid=(11, 10), ctrl=(5, 9), qsa=(5, 8), streamers=None, heads: int = 24, lm_hub=None):
    """The roles of a chip's cores as plain data: the route hub ``ctrl``, the QSA hub ``qsa`` (qstep.second_hub), 40 streamers, the
    GDN head cores, and the LM head's hub.  Default streamers: 40 cores in row order away from both hubs (the real placement is
    by DRAM bank, bench.geometry; the checks here depend only on which cores have which role)."""

    every = [(x, y) for y in range(grid[1]) for x in range(grid[0])]
    taken = {ctrl, qsa}
    if streamers is None:
        streamers = [c for c in every if c not in taken][:40]
    taken |= set(streamers)
    idle = [c for c in every if c not in taken]
    head_cores = idle[:heads]
    lm = lm_hub or next(c for c in idle[heads:])
    return dict(grid=grid, every=every, ctrl=ctrl, qsa=qsa, streamers=list(streamers), heads=head_cores, idle=idle, lm_hub=lm)


# code sizes measured with mock builds (lane 4, 2026-12-19, b1/probes/mock_hubs.py; BUILDER-NOTES 3.x for the others)
CODE = {
    "route_hub_all": {"ncrisc": 4460, "brisc": 23932, "trisc0": 15192, "trisc1": 12412, "trisc2": 9640},
    "route_hub_today_max": {"ncrisc": 4184, "brisc": 21732, "trisc0": 14724, "trisc1": 12120, "trisc2": 9616},
    "qsa_hub_block": {"ncrisc": 3048, "brisc": 12608, "trisc0": 13588, "trisc1": 10956, "trisc2": 6360},
    "qsa_hub_today": {"ncrisc": 3112, "brisc": 12328, "trisc0": 13404, "trisc1": 10892, "trisc2": 6292},
    # attention_route's fused streamer kernel (NOTES 2071: 4.4, 4.5, 11.6 / 14.4 / 7.1 KB) and the GDN head (BUILDER-NOTES 3.5, largest)
    "streamer_fused": {"ncrisc": 4506, "brisc": 4608, "trisc0": 11878, "trisc1": 14746, "trisc2": 7270},
    "gdn_head": {"ncrisc": 11800, "brisc": 7000, "trisc0": 14000, "trisc1": 14400, "trisc2": 12000},
    "lm_head_hub": {"ncrisc": 3000, "brisc": 8900},
}


def _route_hub(reg: Registry, geo, code, *, block: bool):
    """The route hub core: its kernel and its 18 buffers.  ``block``: the RouteHub block, whose compute alone acknowledges the
    tail read's injection page (CB_INJ); today's one-step kernels let BRISC pop it (two acknowledgers of one buffer, lesson 1:
    safe only while a launch runs one step)."""

    ctrl = geo["ctrl"]
    reg.kernel("route_hub", [ctrl], code, blocks=("RouteHub",))
    for k in range(18):  # fl.HUB_CBS: CB_VF .. CB_XM (sizes from layer.py; producer and acknowledger per the hub's code)
        prod, ack = HUB_CB_ROLES[k]
        if k == 10 and not block:
            ack = ("trisc", "brisc")
        reg.buf(f"route.hub.{k}", [ctrl], *HUB_CB_SIZES[k], producer=prod, acknowledger=ack, fixed=k)
    return ctrl


# the route hub's 18 buffers (layer.HUB_CBS): (page bytes, pages); their producer and acknowledger (RISC) in fl_hub_*.cpp
HUB_CB_SIZES = [(4096, 1), (4096, 1), (2048, 1), (2048, 4), (2048, 4), (4096, 4), (4096, 4), (4096, 1), (4096, 2), (2048, 1), (4096, 1),
                (2048, 1), (4096, 1), (4096, 2), (2048, 2), (2048, 4), (4096, 1), (2048, 4)]
HUB_CB_ROLES = [("view", "view"), ("view", "view"), ("view", "view"), ("brisc", "trisc"), ("trisc", "brisc"), ("trisc", "trisc"), ("trisc", "brisc"),
                ("trisc", "trisc"), ("trisc", "trisc"), ("trisc", "brisc"), ("trisc", "trisc"), ("trisc", "brisc"), ("trisc", "brisc"),
                ("trisc", "brisc"), ("trisc", "brisc"), ("trisc", "brisc"), ("view", "view"), ("trisc", "trisc")]


def today_gdn_route(geo, ids, *, split: int = 2, reads: bool = True, steps: int = 1) -> Registry:
    """gdn_route's program (b1/fused_ops/gdn_route/op.py) with today's fixed ids (``ids``: that op's ``ids()``)."""

    reg = Registry(geo["grid"])
    every, ctrl, st, heads = geo["every"], geo["ctrl"], geo["streamers"], geo["heads"][: 12 * split]
    for p in range(7):  # route DONE 0..6: declared on the full grid (OneShot.pieces), raised on the hub by the streamers
        reg.sem(f"route.done{p}", every, fixed=ids.route_sem0 + p)
    reg.sem("handoff", [ctrl], fixed=ids.handoff)
    reg.signal("handoff", "gdn_head", [ctrl], acked=True)  # Handoff::Signal: write barrier first
    for k in range(2):
        reg.sem(f"gdn{k}", heads, fixed=ids.gdn_sem0 + k)
    if split > 1:
        reg.sem("gather", heads, fixed=ids.gather)
    if reads:
        reg.sem("reads", [ctrl], fixed=ids.reads)
        reg.signal("reads", "gdn_head", [ctrl], acked=True)
        # prefetch: declared on the streamers and the hub, set by the hub's multicast over the whole grid (head cores included)
        reg.sem("prefetch", st + [ctrl], reach=every, fixed=ids.prefetch)
    if steps > 1:  # RUN_STEPS: the hub's count of the projections written, declared on the heads and multicast over the grid
        reg.sem("proj", heads, reach=every, fixed=ids.proj)
    _route_hub(reg, geo, CODE["route_hub_today_max"], block=steps > 1)
    reg.kernel("gdn_route_streamer", st, CODE["streamer_fused"], blocks=("RouteStreamer",))
    reg.kernel("gdn_route_head", heads, CODE["gdn_head"], blocks=("GdnHead",))
    reg.l1_tensor("hub region (OneShot.hub_t)", 565376)
    reg.l1_tensor("activation region (OneShot.act_t)", 22528)
    reg.sender(0, "route_hub", 0, +1, "route exchange")
    return reg


def today_attention_route(geo, ids) -> Registry:
    """attention_route's program (b1/fused_ops/attention_route/op.py) with today's fixed ids."""

    reg = Registry(geo["grid"])
    every, ctrl, qsa, st = geo["every"], geo["ctrl"], geo["qsa"], geo["streamers"]
    for p in range(7):
        reg.sem(f"route.done{p}", every, fixed=ids.route_sem0 + p)
    for p in range(2):  # QsaStep.pieces declares its two DONE counters on the full grid as well
        reg.sem(f"attention.done{p}", every, fixed=ids.attention_sem0 + p)
    reg.sem("handoff", [ctrl], fixed=ids.handoff)
    reg.signal("handoff", "qsa_hub", [ctrl], acked=True)
    _route_hub(reg, geo, CODE["route_hub_today_max"], block=False)
    reg.kernel("qsa_hub", [qsa], CODE["qsa_hub_today"], blocks=("QsaHub",))
    reg.kernel("attention_route_streamer", st, CODE["streamer_fused"], blocks=("QsaStreamer", "RouteStreamer"),
               prefixes={"QsaStreamer": "QSA_", "RouteStreamer": "ROUTE_"})
    reg.l1_tensor("hub region (OneShot.hub_t)", 565376)
    reg.l1_tensor("activation region (OneShot.act_t)", 22528)
    reg.sender(0, "route_hub", 0, +1, "route exchange")
    reg.sender(0, "qsa_hub", 1, +1, "attention exchange")
    return reg


def stage3(geo, *, split: int = 2, lm_head: bool = True) -> Registry:
    """The stage-3 program's ids, assigned by the registry (no fixed ids): every block of the 48 layers in one program on one
    chip, with the multicast reaches today's hubs have.  -> the registry; ``ids()`` gives the assignment."""

    reg = Registry(geo["grid"])
    every, ctrl, qsa, st, heads = geo["every"], geo["ctrl"], geo["qsa"], geo["streamers"], geo["heads"][: 12 * split]
    # the route hub's counters, raised by remote increments on the hub only; the hub multicasts GO into an L1 tensor (no id)
    for p in range(7):
        reg.sem(f"route.done{p}", [ctrl])
    for p in range(2):
        reg.sem(f"attention.done{p}", [qsa])
    reg.sem("handoff", [ctrl])  # the QSA hub's and the GDN heads' handoffs, counted on over the layers
    reg.sem("reads", [ctrl])
    reg.sem("prefetch", st + [ctrl], reach=every)  # multicast over the grid by the route hub
    reg.sem("proj", heads, reach=every)  # multicast over the grid by the route hub
    reg.sem("qsa.input", [qsa])  # the route hub's signal that a QSA layer's input is written (RouteHub F_SIGNAL, QsaHub Q_WAIT)
    for k in range(2):
        reg.sem(f"gdn{k}", heads)
    if split > 1:
        reg.sem("gather", heads)
    if lm_head:
        reg.sem("lm.done", [geo["lm_hub"]])
    for name, to, by in (("handoff", [ctrl], "qsa_hub"), ("handoff", [ctrl], "gdn_head"), ("reads", [ctrl], "gdn_head"),
                         ("qsa.input", [qsa], "route_hub")):
        reg.signal(name, by, to, acked=True)
    _route_hub(reg, geo, CODE["route_hub_all"], block=True)
    reg.kernel("qsa_hub", [qsa], CODE["qsa_hub_block"], blocks=("QsaHub",))
    reg.kernel("stage3_streamer", st, CODE["streamer_fused"], blocks=("QsaStreamer", "RouteStreamer"),
               prefixes={"QsaStreamer": "QSA_", "RouteStreamer": "ROUTE_"})
    reg.kernel("stage3_head", heads, CODE["gdn_head"], blocks=("GdnHead",))
    if lm_head:
        reg.kernel("lm_head_hub", [geo["lm_hub"]], CODE["lm_head_hub"], blocks=("LmHeadHub",), riscs=("ncrisc", "brisc"))
    reg.l1_tensor("hub region (OneShot.hub_t)", 565376)
    reg.l1_tensor("activation region (OneShot.act_t)", 22528)
    reg.sender(0, "route_hub", 0, +1, "route exchange")
    reg.sender(0, "qsa_hub", 1, +1, "attention exchange")
    return reg
