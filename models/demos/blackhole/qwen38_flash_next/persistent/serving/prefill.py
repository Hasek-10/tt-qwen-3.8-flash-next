# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The chunked prefill of a persistent chain: production's chunk bodies, with the routed experts computed from the launches'
quarter-expert banks by the ``expert_rows`` op instead of ``moe_compute`` on the resident experts.

Why: a persistent process holds the launches' quarter-expert banks (each chip a quarter of every expert's hidden units, 17 GB a
chip) and no resident experts, which take as much again and do not fit beside them.  Without this the prompt goes through the
decode step, about 7.5 ms a token.  With it the chunk bodies run as they do in production (attention, GDN, the gated residuals, the
router and the shared expert on today's dense weights), and only the routed experts change place.

How it plugs in (``install``, from the mode's install hook, after the launches are installed and before the chain allocates its
chunk states):

- every backbone layer's ``expert_streamer`` becomes a ``BankSource``: its ``layer(index)`` yields the layer's bank tensor (wrapped
  in ``Banks``) instead of loading the layer's resident pair from the host cache.  Only the chunk bodies call it once the launches
  are installed: the decode is the launches';
- ``Qwen38TTNNMoE._routed_partial`` dispatches on that wrapper: a chunk instance handed ``Banks`` runs ``routed_partial`` below
  (expert_rows into the instance's own local-combine buffer, then today's weighted reduce with every expert owned by every chip);
  anything else runs today's method.  The four chips' partials are summed by the caller's reduce-scatter, as today.

The chunked part of a prompt must start and end on a QSA block boundary (a multiple of four): the QSA launch keeps the open
block's raw index keys in its hub's L1, and the chunk bodies keep theirs in the decode's ring and staging tile.  The chunk driver's
alignment steps start it on its grid; ``forced_tail`` says how many prompt tokens to leave to the decode step at the end.

The chunk bodies' programs and the hub's L1 region (``HubRoom``).  L1 tensors are allocated in lockstep on every core, top-down,
and a program's circular buffers must end below the lowest of them.  The chunk bodies' GDN program needs circular buffers to
1,115,136 bytes of a core; the launches' L1 tensors take about 600 KB from the top, most of it the hub's region (565,376 bytes on
the route hub's core, and the same range on the second hub's and the streamers' cores for the QSA launch's state).  So the hub's
region is allocated below the launches' other L1 tensors (``HUB_RESERVE``), and it is freed while a chunk body runs eagerly or is
captured, then allocated again at the same address (the decode traces hold it) with its contents written back.  A chunk replay
runs with the region allocated, its contents saved before and written back after.  Either way the QSA launch's state on its own
cores is reset (``QsaStep.reset``), which at a block boundary is the state it would have."""

from __future__ import annotations

import contextlib
import dataclasses
import os
from typing import Any, Callable

BLOCK = 4  # QSA tokens a block
# The launches' L1 tensors allocated after the hub's region, in bytes a core: the activation region (22,656), eleven global
# semaphores (64 each), the projection tensor (4,096 a core), and a 7,744-byte temporary of the install that is freed again.
# OneShot holds this much above the hub's region while it allocates it, so they land above it (measured on the server,
# 2026-12-20; ``HubRoom.layout`` names the difference if it changes).  The temporary's hole is kept on purpose: it lies between
# the semaphores, not against the hub's region, and the decode step puts a 6,144-byte buffer there that otherwise lands below
# the hub's region and pushes the step's later temporaries below where its embedding program's circular buffers end.
INSTALL_TEMPORARY = 7744
HUB_RESERVE = 22656 + 11 * 64 + 4096 + INSTALL_TEMPORARY
# A second hole, above every launch tensor (OneShot's hub_spare, freed at install): the L1 that a chunk body makes on its first
# run and keeps (on 2026-12-20 eight global semaphores of the ops, besides the CCL manager's that ``prepare`` makes first) lands
# there, the highest free block, and not in the decode step's hole above.  4,096 bytes: 64 semaphores.
HUB_SPARE = 4096


def forced_tail(committed: int, count: int) -> int:
    """Of ``count`` prompt tokens that would be chunk-prefilled from position ``committed``, how many to leave to the decode step so
    that the chunked part ends on a block boundary (0 to 3)."""

    if count < 0 or committed < 0:
        raise ValueError(f"forced_tail({committed}, {count})")
    return (committed + count) % BLOCK if count >= BLOCK else count


@dataclasses.dataclass(frozen=True)
class Banks:
    """A layer's quarter-expert banks, as a layer hands them to its MoE in place of the resident pair."""

    layer: int
    tensor: Any


class BankSource:
    """A layer's ``expert_streamer`` on a persistent chain: ``layer(index)`` yields ``(Banks, Banks)`` for the layer's banks."""

    def __init__(self, banks: dict[int, Any], fallback: Any = None):
        self.banks = dict(banks)
        self.fallback = fallback  # the builder's streamer: anything that is not a backbone layer (the MTP namespace)
        self._active = None

    @contextlib.contextmanager
    def layer(self, layer_index: int, *, namespace: str = "backbone"):
        if namespace != "backbone" or layer_index not in self.banks:
            if self.fallback is None:
                raise RuntimeError(f"a persistent chain holds no experts for {namespace} layer {layer_index}")
            with self.fallback.layer(layer_index, namespace=namespace) as tensors:
                yield tensors
            return
        if self._active is not None:
            raise RuntimeError(f"the bank source already serves layer {self._active}")
        self._active = layer_index
        try:
            banks = Banks(layer_index, self.banks[layer_index])
            yield (banks, banks)
        finally:
            self._active = None


def tp_expert_mapping(mesh):
    """The weighted reduce's ownership table for quarter experts: row d (device d's) names d for every expert, so every chip keeps
    every slot (moe.py's table names the one chip that holds each whole expert)."""

    import torch
    import ttnn

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import replicate_tensor_2d_mesh_mapper

    mapping = torch.arange(4, dtype=torch.int32).unsqueeze(1).repeat(1, 512).contiguous()
    return ttnn.from_torch(mapping, device=mesh, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint16, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh))


@dataclasses.dataclass
class Prefill:
    """What ``install`` did, for its undo and the log."""

    layers: list
    cores: list
    mapping: Any
    originals: dict
    calls: int = 0
    room: Any = None  # HubRoom, or None when the launches hold no hub region (the tests' fakes)
    owner: Any = None  # tp_owner_rows, made at the first fused post

    def summary(self) -> dict:
        out = {"routed_experts": "expert_rows on the quarter-expert banks", "layers": len(self.layers), "cores": len(self.cores),
               "calls": self.calls}
        if self.room is not None:
            out.update(hub_frees=self.room.frees, hub_keeps=self.room.keeps)
        return out


_STATE: dict = {}  # the process's one Prefill (the patched method reads it)


def tp_owner_rows(mesh):
    """``moe_post``'s owner rows for quarter experts: every chip keeps every slot (moe.py's rows mark the 128 experts each chip
    holds whole); sharded as moe.py shards its own, device d's ``[1, 512]`` row."""

    import torch
    import ttnn

    from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module

    return ttnn.from_torch(torch.ones((4, 512), dtype=torch.int16), device=mesh, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint16,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=moe_module.MESH_SHAPE, dims=(None, 0)))


def combine_rows(moe, full_hidden, routing, banks, observe) -> Any:
    """``expert_rows`` on the layer's ``Banks`` into the instance's own local-combine buffer (``[10, rows, 2560]``: what
    ``moe_compute`` writes, every slot filled), which it returns."""

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.expert_rows import op as expert_rows
    from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module

    state = _STATE.get("prefill")
    if state is None:
        raise RuntimeError("the persistent prefill is not installed")
    if moe.routed_calls != 1:
        raise RuntimeError("the persistent prefill requires one routed call")
    rows = int(moe.rows)
    observe("before-routed-dispatch")
    sparse_input = ttnn.to_layout(full_hidden, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    indices = routing.indices
    if indices.layout != ttnn.ROW_MAJOR_LAYOUT:
        indices = ttnn.to_layout(indices, ttnn.ROW_MAJOR_LAYOUT)
    indices_dram = ttnn.to_memory_config(indices, ttnn.DRAM_MEMORY_CONFIG)  # a page a row of ten (uint16 does not reshape)
    observe("before-moe-compute-launch")
    combine = moe.local_combine_output
    # every op gives its outputs a topology from its inputs (mesh_device_operation_utils.hpp), and the banks' is one-axis
    # (ShardTensorToMesh): the shared combine buffer keeps the model's (1, 4)
    topology = combine.tensor_topology() if hasattr(combine, "tensor_topology") else None
    expert_rows.run(sparse_input, indices_dram, banks.tensor, combine, rows, state.cores)
    if topology is not None:
        combine.update_tensor_topology(topology)
    state.calls += 1
    observe("after-moe-compute-launch")
    _dealloc = getattr(moe_module, "_deallocate")
    temporaries = []
    for tensor in (sparse_input, indices, indices_dram):  # only what this call made: a conversion may return its input
        if not any(_same_buffer(tensor, other) for other in (full_hidden, routing.indices, *temporaries)):
            temporaries.append(tensor)
    _dealloc(*temporaries)
    return combine


def routed_partial(moe, full_hidden, routing, packed_w0_w1, packed_w2, *, phase_observer=None):
    """``Qwen38TTNNMoE._routed_partial`` for a chunk instance handed ``Banks``: the routed partial (the chip's share, weighted and
    summed over the ten slots) of ``full_hidden``'s rows, as today's method returns it."""

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

    observe = phase_observer or (lambda _name: None)
    combine = combine_rows(moe, full_hidden, routing, packed_w0_w1, observe)
    state = _STATE["prefill"]
    rows = int(moe.rows)
    _dealloc = getattr(moe_module, "_deallocate")
    observe("before-selective-reduce")
    if moe.slab:
        # Use the ordinary slab reduction with all slots owned on every chip.
        # The original instance owns its tensors and must retain its mappings.
        import copy

        reducer = copy.copy(moe)
        reducer.expert_mapping = state.mapping
        if getattr(moe, "slab_combine_fused", False):
            if state.owner is None:
                state.owner = tp_owner_rows(moe.mesh_device)
            reducer.expert_owner = state.owner
        return reducer._weighted_reduce_slab_blocks(combine, full_hidden, routing, observe)
    if rows == moe_module.LONG_PREFILL_CHUNK_ROWS:
        combine_flat = ttnn.to_layout(ttnn.reshape(combine, (moe_module.TOP_K * rows, moe_module.HIDDEN_SIZE)), ttnn.TILE_LAYOUT,
                                      memory_config=ttnn.L1_MEMORY_CONFIG, pad_value=0.0)
        stack = ttnn.experimental.view(combine_flat, moe.row_contract.fast_reduce_input)
    else:
        stack = ttnn.to_layout(ttnn.unsqueeze(combine, dim=1), ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG, pad_value=0.0)
    scores = routing.scores if rows == 1 else ttnn.reshape(routing.scores, moe.row_contract.fast_reduce_scores)
    out = ttnn.experimental.deepseek_moe_fast_reduce_nc_fused(
        stack, routing.indices, state.mapping, reduce_dim=0, split_size=moe_module.HIDDEN_SIZE, cluster_axis=moe_module.LOCAL_COMBINE_AXIS,
        output_memory_config=ttnn.DRAM_MEMORY_CONFIG, scores_tensor=scores, num_shared_experts=0, shared_expert_scale=1.0,
        compute_kernel_config=moe.compute_config)
    _dealloc(stack)
    if len(out) != 1:
        raise RuntimeError("the weighted routed reduce must return one partial")
    moe.mesh_contract.validate_tensor(out[0], placement=TensorPlacement.LOCAL_PARTIAL)
    observe("after-selective-reduce")
    return out[0]


def routed_local_sum(moe, full_hidden, routing, packed_w0_w1, packed_w2, shared, *, phase_observer, sparse_rows=None):
    """``Qwen38TTNNMoE._routed_local_sum`` (the fused post, the one-tile default) for a chunk instance handed ``Banks``: the
    combine from ``expert_rows``, then today's ``moe_post`` program with every slot owned, the shared partial (gated, or the
    fused shared expert's pair) added.  ``sparse_rows`` stay the caller's, which frees them."""

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import moe_post

    combine = combine_rows(moe, full_hidden, routing, packed_w0_w1, phase_observer)
    state = _STATE["prefill"]
    if state.owner is None:
        state.owner = tp_owner_rows(moe.mesh_device)
    phase_observer("before-selective-reduce")
    shared_partial, sigmoid = (shared.partial, shared.sigmoid) if hasattr(shared, "sigmoid") else (shared, None)
    local_sum = moe_post.moe_post(combine, routing.scores, routing.indices, state.owner, shared_partial, sigmoid=sigmoid,
                                  memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if tuple(int(v) for v in local_sum.shape) != tuple(moe.row_contract.full_hidden):
        raise RuntimeError(f"the MoE post program produced {tuple(local_sum.shape)}, expected {moe.row_contract.full_hidden}")
    phase_observer("after-selective-reduce")
    return local_sum


def l1_map(mesh) -> list:
    """The mesh's live L1 buffers as sorted (address, bytes a bank) pairs, lowest first (deduplicated across chips)."""

    import ttnn

    try:
        reports = getattr(ttnn, "reports", None) or ttnn._ttnn.reports
        infos = reports.get_buffers(mesh)
    except Exception as exc:  # noqa: BLE001 - a diagnostic only
        return [("unavailable", repr(exc))]
    return sorted({(int(b.address), int(b.max_size_per_bank)) for b in infos if b.buffer_type == ttnn.BufferType.L1})


def prepare(builder: Any) -> None:
    """Before the launches allocate their L1: what a chunk body would otherwise make on its first run and keep, so that it lies
    above the launches' tensors.  The model's CCL manager (``builder.tt_ccl``, built at its first collective: 36 global semaphores;
    the decode on a persistent chain runs none) is the one known."""

    resolve = getattr(getattr(builder, "tt_ccl", None), "_resolve", None)
    if callable(resolve):
        resolve()


def _same_buffer(a: Any, b: Any) -> bool:
    """Whether two device tensors share a buffer: ``ttnn.to_memory_config`` and ``ttnn.to_layout`` return their input when it
    already has the asked form, and freeing the result then frees the input."""

    if a is b:
        return True
    try:
        return (int(a.buffer_address()) == int(b.buffer_address())
                and a.memory_config().buffer_type == b.memory_config().buffer_type)
    except Exception:  # noqa: BLE001 - a host stand-in, or a freed tensor: nothing shared
        return False


def l1_map_text(mesh) -> str:
    rows = l1_map(mesh)
    return f"{len(rows)} L1 buffers: " + ", ".join(f"{a}+{n}" for a, n in rows)


def hub_layout(rows: list, address: int, size: int) -> str | None:
    """None if the hub's region (``address``, ``size`` bytes) is the lowest of the live L1 buffers ``rows`` (``l1_map``) and the
    next one starts where it ends; otherwise why not.  Freed, the region then joins the free space below it, and allocated again
    it lands at the top of that space: at ``address``."""

    if not rows or not isinstance(rows[0][0], int):
        return f"the L1 buffers cannot be listed ({rows[:1]})"
    if rows[0][0] != address:
        below = sum(n for a, n in rows if a < address)
        return (f"the hub's region at {address} is not the lowest L1 buffer: {below} bytes lie below it, lowest at {rows[0][0]} "
                f"(HUB_RESERVE {HUB_RESERVE} would need {HUB_RESERVE + below} for them)")
    above = [a for a, _ in rows if a > address]
    if above and min(above) != address + size:
        return (f"{min(above) - address - size} free bytes lie between the hub's region and the next L1 buffer at {min(above)} "
                f"(HUB_RESERVE {HUB_RESERVE} is that much too large)")
    return None


def reset_program(step):
    """Compile QsaStep.reset() into per-core zero spans and word runs."""
    import numpy as np
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.persistent import bench, qstep
    from models.demos.blackhole.qwen38_flash_next.persistent.switch_image import constant_runs
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    geo = step.geo
    cores = [geo.ctrl, *geo.streamers]
    images = {geo.ctrl_noc: np.zeros(qstep.QH["REGION"], np.uint8)}
    images.update({geo.noc[c]: np.zeros(qstep.QC["REGION"], np.uint8) for c in geo.streamers})

    def write(d, noc, addr, data):
        if d != geo.device_ids[0] or (noc == geo.ctrl_noc and addr in step.sem_addrs):
            return
        offset = addr - step.base
        image = images[noc]
        if offset < 0 or offset + len(data) > image.size:
            raise ValueError("prefill reset outside the QSA scratch area")
        image[offset:offset + len(data)] = np.frombuffer(data, np.uint8)

    step.reset(writer=write)
    args = []
    for core in cores:
        image = images[geo.noc[core]]
        runs = [(step.base + 4*i, n, val) for i, n, val in constant_runs(image)]
        if core == geo.ctrl:
            runs.extend((addr, 1, 0) for addr in step.sem_addrs)
        args.append((ttnn.CoreCoord(*core), [step.base, image.size, len(runs), *(v for r in runs for v in r)]))
    size = max(len(rt) for _, rt in args)
    if size > 240:
        raise ValueError("prefill reset exceeds the runtime argument budget")
    for _, rt in args:
        rt.extend([0] * (size - len(rt)))
    kernel = fp.writer_kernel(f"{bench.KDIR}/prefill_reset.cpp", bench.crs(cores), [size], args)
    return fp.program_descriptor([kernel])


class HubRoom:
    """The hub's L1 region freed around a chunk body's eager run or capture (``freed``), and its contents kept across chunk
    replays (``kept``).  ``one``: the route launches (``OneShot``; ``one.hub_t`` is replaced by the region allocated again);
    ``step``: the QSA launch (``QsaStep``) or None, whose state on its own cores lies in the region's range and is reset after."""

    def __init__(self, one: Any, step: Any, mesh: Any, *, size: int, log: Callable[[str], None] | None = None):
        self.one, self.step, self.mesh, self.size, self.log = one, step, mesh, size, log
        self.address = int(one.hub_t.buffer_address())
        self.released = False
        self.frees = 0
        self.keeps = 0
        self.reset_program = None
        self.fast_reset = os.environ.get("QWEN38_PREFILL_DEVICE_RESET") == "1"
        self.mapped = False

    def layout(self) -> str | None:
        return hub_layout(l1_map(self.mesh), self.address, self.size)

    def _after(self) -> None:
        """The QSA launch's state on its own cores (zeros and its constants): restore only after all chunk writes finish."""

        import ttnn

        ttnn.synchronize_device(self.mesh)
        if self.step is None:
            return
        if not getattr(self, "fast_reset", False):
            self.step.reset()
            return
        first = self.reset_program is None
        if first:
            self.reset_program = reset_program(self.step)
        topology = self.step.out.tensor_topology()
        ttnn.generic_op([self.step.cos, self.step.out], self.reset_program)
        self.step.out.update_tensor_topology(topology)
        ttnn.synchronize_device(self.mesh)
        if first and self.step.clobbered()[0]:
            raise RuntimeError("persistent prefill reset left invalid QSA constants")

    def _allocate(self, saved: Any) -> Any:
        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

        hub = fl.sharded_l1(self.mesh, [self.one.geo.ctrl], self.size)
        address = int(hub.buffer_address())
        if address != self.address:
            raise RuntimeError(f"the hub's L1 region came back at {address}, not {self.address}: the decode traces hold "
                               f"{self.address}.  {l1_map_text(self.mesh)}")
        ttnn.copy_host_to_device_tensor(saved, hub)
        try:  # the chunk trace's temporaries lie in this range by design: its contents are written back after every replay
            from ttnn.unsafe_allocation_tracker import UnsafeAllocationTracker

            UnsafeAllocationTracker.mark_corruptible(hub)
        except Exception as exc:  # noqa: BLE001 - tracking off: nothing to unmark
            if self.log is not None and self.frees == 0:
                self.log(f"persistent prefill: the hub's region not unmarked for the trace allocation tracker ({exc!r})")
        return hub

    @contextlib.contextmanager
    def freed(self):
        """Around a chunk body's eager run or capture: the region freed, then allocated again at its address with its
        contents.  Nested calls (the capture runs the body) pass through."""

        if self.released:
            yield
            return
        import ttnn

        why = self.layout()
        if why is not None:
            raise RuntimeError(f"the hub's L1 region cannot be freed alone for a prefill chunk: {why}")
        ttnn.synchronize_device(self.mesh)
        saved = ttnn.from_device(self.one.hub_t)
        ttnn.deallocate(self.one.hub_t)
        self.released = True
        try:
            if not self.mapped and self.log is not None:
                self.mapped = True
                self.log("persistent prefill: the hub's region freed for a chunk body, " + l1_map_text(self.mesh))
            yield
        except BaseException:
            # the body's own error is the one to report: its frames may still hold temporaries where the region goes
            self.released = False
            try:
                self.one.hub_t = self._allocate(saved)
                self._after()
            except Exception as restore:  # noqa: BLE001 - reported, the body's error propagates
                if self.log is not None:
                    self.log(f"persistent prefill: the hub's region not restored after a failed chunk body: {restore}")
            raise
        self.released = False
        self.one.hub_t = self._allocate(saved)
        self._after()
        self.frees += 1

    @contextlib.contextmanager
    def kept(self):
        """Around chunk replays: the region stays allocated (the replays' circular buffers and temporaries were placed with it
        free, at capture); its contents are saved before and written back after."""

        if self.released:
            yield
            return
        import ttnn

        saved = ttnn.from_device(self.one.hub_t)
        try:
            yield
        finally:
            ttnn.synchronize_device(self.mesh)
            ttnn.copy_host_to_device_tensor(saved, self.one.hub_t)
            self._after()
            self.keeps += 1


def install(installed: Any, model: Any, mesh: Any, *, log: Callable[[str], None] | None = None) -> Prefill:
    """The chunked prefill on the launches' banks, for the process: every backbone layer's streamer becomes a ``BankSource`` and
    ``Qwen38TTNNMoE._routed_partial`` dispatches on ``Banks``.  Call after ``install.install`` (it needs the banks) and before the
    chain allocates its chunk states.  -> ``Prefill``; ``uninstall`` undoes it."""

    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.expert_rows import op as expert_rows
    from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module

    if "prefill" in _STATE:
        raise RuntimeError("the persistent prefill is already installed in this process")
    one = installed.one
    if one is None:
        raise RuntimeError("the persistent prefill needs the route launches' banks (install.install's OneShot)")
    layers = list(getattr(model, "layers", ()))
    banks = {i: one.t[i]["w"] for i in range(len(layers)) if i in one.t and "w" in one.t[i]}
    if len(banks) != len(layers):
        raise RuntimeError(f"the launches hold banks for {len(banks)} of {len(layers)} layers")
    originals = {"_routed_partial": moe_module.Qwen38TTNNMoE._routed_partial,
                 "_routed_local_sum": moe_module.Qwen38TTNNMoE._routed_local_sum}
    streamers = {}
    for i, layer in enumerate(layers):
        streamers[i] = layer.expert_streamer
    fallback = streamers[0] if streamers else None
    source = BankSource(banks, fallback=fallback)
    for layer in layers:
        layer.expert_streamer = source
    original = originals["_routed_partial"]

    def dispatch(self, full_hidden, routing, packed_w0_w1, packed_w2, *, phase_observer=None):
        if isinstance(packed_w0_w1, Banks):
            return routed_partial(self, full_hidden, routing, packed_w0_w1, packed_w2, phase_observer=phase_observer)
        return original(self, full_hidden, routing, packed_w0_w1, packed_w2, phase_observer=phase_observer)

    moe_module.Qwen38TTNNMoE._routed_partial = dispatch
    # the one-tile default (moe_post): its method runs moe_compute on the resident experts; on Banks, expert_rows and the program
    original_sum = originals["_routed_local_sum"]

    def dispatch_sum(self, full_hidden, routing, packed_w0_w1, packed_w2, shared, *, phase_observer, sparse_rows=None):
        form = routed_local_sum if isinstance(packed_w0_w1, Banks) else original_sum
        return form(self, full_hidden, routing, packed_w0_w1, packed_w2, shared, phase_observer=phase_observer,
                    sparse_rows=sparse_rows)

    moe_module.Qwen38TTNNMoE._routed_local_sum = dispatch_sum
    # A target built without resident experts fences its MoE: a device drain at each of six stage boundaries of every layer,
    # for a streamer that reuses its buffers.  The banks never change, and a trace capture forbids the drain.  The chunk states'
    # instances copy the layer's policy when the chain builds them, after this.
    originals["sync_policies"] = {}
    for i, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "synchronization_policy"):
            originals["sync_policies"][i] = mlp.synchronization_policy
            mlp.synchronization_policy = moe_module.Qwen38TTNNMoESyncPolicy.RESIDENT_ASYNC
    room = None
    if getattr(one, "hub_t", None) is not None:
        # the hub's L1 region freed around every chunk body's eager run and capture, kept across chunk replays (HubRoom)
        from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
        from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session_module

        room = HubRoom(one, getattr(installed, "step", None), mesh, size=osh.HUB_BYTES, log=log)
        why = room.layout()
        if why is not None:
            raise RuntimeError(f"the persistent prefill frees the hub's L1 region alone, so it must be the launches' lowest L1 "
                               f"tensor (OneShot's hub_reserve): {why}.  {l1_map_text(mesh)}")
        if getattr(one, "spare_t", None) is not None:  # the launches' L1 is all allocated: open the spare hole (HUB_SPARE)
            import ttnn

            ttnn.deallocate(one.spare_t)
            one.spare_t = None
        forward, capture = model.forward_prefill_chunk_generic, model.capture_prefill_chunk

        def forward_prefill_chunk_generic(*args, **kwargs):
            with room.freed():
                return forward(*args, **kwargs)

        def capture_prefill_chunk(*args, **kwargs):
            with room.freed():
                return capture(*args, **kwargs)

        model.forward_prefill_chunk_generic = forward_prefill_chunk_generic
        model.capture_prefill_chunk = capture_prefill_chunk
        originals["chunk_prefill"] = chunk_prefill_method = session_module.Qwen38TracedChain.chunk_prefill

        def chunk_prefill(chain, *args, **kwargs):
            if chain.built_target.model is not model:
                return chunk_prefill_method(chain, *args, **kwargs)
            with room.kept():
                return chunk_prefill_method(chain, *args, **kwargs)

        session_module.Qwen38TracedChain.chunk_prefill = chunk_prefill
        head = getattr(model, "forward_decode_generic_head", None)
        if log is not None and head is not None:
            # diagnostic: the L1 buffers at the first decode step's head, and again if it fails
            def forward_decode_generic_head(*args, **kwargs):
                model.__dict__.pop("forward_decode_generic_head", None)
                log("persistent prefill: at the first decode head, " + l1_map_text(mesh))
                try:
                    return head(*args, **kwargs)
                except Exception:
                    log("persistent prefill: the first decode head failed, " + l1_map_text(mesh))
                    raise

            model.forward_decode_generic_head = forward_decode_generic_head
    state = Prefill(layers=list(range(len(layers))), cores=expert_rows.worker_cores(mesh), mapping=tp_expert_mapping(mesh),
                    originals={"streamers": streamers, **originals}, room=room)
    _STATE["prefill"] = state
    if log is not None:
        log(f"persistent prefill: the chunk bodies' routed experts on the launches' banks ({len(banks)} layers, "
            f"{len(state.cores)} cores a chip)")
        log("persistent prefill: at install, " + l1_map_text(mesh))
    return state


def uninstall(model: Any) -> None:
    from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module

    state = _STATE.pop("prefill", None)
    if state is None:
        return
    moe_module.Qwen38TTNNMoE._routed_partial = state.originals["_routed_partial"]
    moe_module.Qwen38TTNNMoE._routed_local_sum = state.originals["_routed_local_sum"]
    for i, policy in state.originals.get("sync_policies", {}).items():
        model.layers[i].mlp.synchronization_policy = policy
    if "chunk_prefill" in state.originals:
        from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session_module

        session_module.Qwen38TracedChain.chunk_prefill = state.originals["chunk_prefill"]
        for name in ("forward_prefill_chunk_generic", "capture_prefill_chunk"):
            model.__dict__.pop(name, None)
    for i, layer in enumerate(getattr(model, "layers", ())):
        if i in state.originals["streamers"]:
            layer.expert_streamer = state.originals["streamers"][i]

def prepare_handoffs(chain):
    """Trace the 48 layer copies for aligned persistent prompts. Position stays dynamic."""
    if os.environ.get("QWEN38_TRACE_HANDOFF") != "1":
        return
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import replicate_tensor_2d_mesh_mapper

    mesh = chain.mesh
    # No open four-row block, hence the raw-key selector is always zero.
    chain.handoff_select = ttnn.from_torch(
        qsa.chunk_handoff_ring_select_rows(32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
    )


def capture_handoffs(chain, model, state, chunk):
    if not hasattr(chain, "handoff_select"):
        return
    import ttnn

    mesh = chain.mesh
    chain.eager_finish = model.finish_prefill
    chain.handoff_traces = {}
    for position in (32, 28):
        with ttnn.corruptible_allocation_scope(mesh):
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                for layer, generic, carry in zip(model.layers, state.layers, chunk.layers):
                    layer.finish_chunk_state_inplace(
                        carry, generic, prefilled=position, qsa_ring_select=chain.handoff_select
                    )
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
        chain.handoff_traces[position % 32 != 0] = trace

    def finish(generic, carry, prefilled, *, rope_shift=0):
        if generic is not state or carry is not chunk or prefilled % 4:
            return chain.eager_finish(generic, carry, prefilled, rope_shift=rope_shift)
        model.set_generic_position(state, prefilled, rope_shift=rope_shift)
        ttnn._ttnn_execute_trace(mesh, chain.handoff_traces[prefilled % 32 != 0], cq_id=0, blocking=False)
        model.write_chunk_accepted(chunk, 31)

    model.finish_prefill = finish
