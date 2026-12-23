# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The PLE of a verify pass's R rows as P_1's fused PLE programs (``rows_full.py --outer-fused ple|both``, with ``--outer``
``ple|both``).  Off by default: without the switch ``--outer ple`` runs production's rows chain (``rows_outer.PleRows``).

P_1's one-row PLE (``ple_row.body_from_full_row`` with the paired norms, on ``ple_proj``'s launch) is twelve programs: the
residual's permute, the projection launch, the key's reshape, the paired stats, a gather, the paired normalize, a gather, the
gate, the conv norm's stats, gather and normalize, and the conv with the layer's add.  Here the same twelve run once for the R
rows, plus one pack of the R residual rows, each on the kernels P_1's run on:

  * the projection: the lm_head op's rows form (``op.parts(rows=R)``): the key and value weights read once, R embedding rows in
    the activation tiles, each row's key and value in a lane of its own ([1, R, 1, 2560] and [1, R, 1, 640]);
  * the norms: one core a row (two a row for the key/query pair), each core the one-row program's kernel on its row's pages;
  * the gate: one core a row, the one-row gate kernels on the row's key/query pairs (kernels/gate_rows_reader.cpp is P_1's
    paired reader with the pairs starting at the row's first tile; the compute and writer kernels are P_1's own files, with
    its row-SFPU and hoist switches);
  * the conv: twenty cores a row (one a column tile, as P_1's), P_1's conv kernels with the layer's add and no shift.

Every program takes a row's operands from that row's pages and writes that row's pages alone, and every kernel is the one-row
kernel with other addresses and page offsets, so a row's values go through the one-row instructions in the one-row order.

**The conv history.**  Row r of a pass reads the state the one-row step would hold after rows 0 to r - 1.  With ``old`` the
nine conv rows before the pass, ``new`` the R normalized rows of the pass and W = old ++ new, that state is W[r .. r + 8], and
the conv's four taps read W[r], W[r + 3], W[r + 6] and W[r + 9] = new[r] (``conv_taps``).  A normalized row depends on its own
row alone (the key, the value, the residual), never on the conv state, so the R rows' norms and gates run side by side and each
conv core gets the addresses of its row's four tensors: a state row or an earlier row's normalized row.  The pass writes no
state: the nine rows stay ``old`` until the commit.

**The commit and a partial accept.**  ``commit(n)`` (1 <= n <= R) makes the state W[n .. n + 8], the state after n one-row
steps, with one program (kernels/state_shift.cpp: twenty cores, each column tile's nine sources read, then its nine state rows
written; whole tiles, no arithmetic), and sets the host n-gram context to the one after row n - 1.  Nothing is saved before
the pass and nothing is rolled back after it, so ``ple_rollback.py``'s window is not used on this path (it serves the R one-row
passes of ``--outer none|final``, as before); a commit of fewer than R rows is this same program with another n.

``layout`` functions below are pure (no device): the tests check them against the one-row forms."""

from __future__ import annotations

import types

CONV_ROWS = 9  # ple.CONV_STATE_LENGTH
TAPS = (0, 3, 6, 9)  # the conv's four rows in the window of the nine state rows and the new row
LOCAL_TILES, GLOBAL_TILES, STATS_TILES, RANKS = 20, 80, 4, 4
MAX_ROWS = 5  # twenty conv cores a row on the 11 x 10 grid, ten cores for the key/query pairs


# ----------------------------------------------------------------------------------------------------------------- the layout


def conv_taps(r: int) -> tuple[int, int, int, int]:
    """Row r's four conv rows as indices into W = old[0..8] ++ new[0..R - 1]."""

    return tuple(r + t for t in TAPS)


def commit_sources(n: int) -> list[int]:
    """The nine rows of the state after n rows, as indices into W."""

    return list(range(n, n + CONV_ROWS))


def window(old: list, new: list, index: int):
    """W[index] for W = old ++ new."""

    if len(old) != CONV_ROWS:
        raise ValueError(f"the conv state has {CONV_ROWS} rows, got {len(old)}")
    return old[index] if index < CONV_ROWS else new[index - CONV_ROWS]


def pair_index(u: int, kq: int) -> int:
    """The key (kq 0) or query (kq 1) of row u among the paired norms' 2R inputs."""

    return 2 * u + kq


def stats_page(i: int) -> int:
    """Input i's stats tile in the local stats tensor [1, 1, 4, 32 count]."""

    return i


def gathered_stats_stream(i: int, count: int) -> tuple[int, int]:
    """(first page, stride) of input i's four ranks' stats tiles in the gathered stats [1, 1, 4, 128 count]: the gather puts
    rank d's ``count`` tiles at d * count."""

    return i, count


def pair_out_stream(u: int, kq: int) -> tuple[int, int]:
    """(first page, stride) of row u's normalized key (kq 0) or query (kq 1) tiles in the local [1, R, 4, 1280] tensor: lane u
    holds forty tiles, the key's and the query's alternating (P_1's paired layout, a lane a row)."""

    return 2 * LOCAL_TILES * u + kq, 2


def gate_first(u: int) -> tuple[int, int]:
    """(first key/query tile, first value tile) of row u for the gate's reader: lane u of the gathered [1, R, 4, 5120] pairs
    (160 tiles: four ranks of forty) and lane u of the value lanes [1, R, 1, 640]."""

    return 2 * GLOBAL_TILES * u, LOCAL_TILES * u


def gate_pages(u: int) -> tuple[list[int], list[int]]:
    """The pages gate_rows_reader.cpp reads for row u: key tile g at first + 2 g, query tile g at first + 1 + 2 g."""

    first, _ = gate_first(u)
    return [first + 2 * g for g in range(GLOBAL_TILES)], [first + 1 + 2 * g for g in range(GLOBAL_TILES)]


def gathered_pair_page(u: int, rank: int, tile: int, kq: int) -> int:
    """Where the gather of the local [1, R, 4, 1280] pairs on dim 3 puts row u's rank-``rank`` tile ``tile``: lane u's 160 tiles
    are the four ranks' forty in rank order."""

    first, stride = pair_out_stream(0, kq)
    return 2 * GLOBAL_TILES * u + 2 * LOCAL_TILES * rank + first + stride * tile


def conv_core(start: int) -> tuple[int, int]:
    """Work unit ``start`` of the conv's 20 R units -> (row, column tile)."""

    return divmod(start, LOCAL_TILES)


# ------------------------------------------------------------------------------------------------------------------ programs


def _mods():
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_read as gr
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple as fple
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    return ttnn, fp, fple, gr


def _same_accessor(fp, tensors, label: str) -> None:
    first = fp.accessor_args(tensors[0])
    for i, t in enumerate(tensors[1:], 1):
        if fp.accessor_args(t) != first:
            raise RuntimeError(f"{label}: tensor {i} is not laid out as tensor 0 (one accessor reads them all)")


def stats_program(sources):
    """The one-row stats kernel on one core a source.  ``sources``: [(tensor, first page)], each a [.., 4, 640] bf16 row block
    of twenty tiles from its first page.  -> the stats [1, 1, 4, 32 count] (source i's tile at page i)."""

    ttnn, fp, fple, gr = _mods()
    count = len(sources)
    _same_accessor(fp, [t for t, _ in sources], "PLE rows stats")
    mesh = sources[0][0].device()
    out = fp.allocate((1, 1, fple.BRANCHES, count * fp.TILE), fple.BF16, ttnn.TILE_LAYOUT, mesh)
    cores, workers = fple._norm_cores(count)
    cbs = [fp.cb_descriptor(0, fple.BF16, fple.TILE_BF16, LOCAL_TILES, workers), fp.cb_descriptor(1, fple.FP32, fple.TILE_FP32, 1, workers),
           fp.cb_descriptor(2, fple.FP32, fple.TILE_FP32, LOCAL_TILES, workers), fp.cb_descriptor(16, fple.BF16, fple.TILE_BF16, 1, workers)]
    reader = gr._reader(workers, [(sources[0][0], 0)], [(gr.CONST_SCALER, 1)],
                        [(core, ([gr._stream(src, 1, LOCAL_TILES, first, 1, 0, 4)], [gr._bits(1.0)])) for core, (src, first) in zip(cores, sources)])
    compute = fp.compute_kernel(gr.STATS, workers, [LOCAL_TILES], fp32_dest=True)
    writer = gr._writer(workers, [(out, 16)], [(core, [(1, stats_page(i), 1, 1)]) for i, core in enumerate(cores)])
    io = list(dict((id(t), t) for t, _ in sources).values()) + [out]
    return fp.run_program(io, fp.program_descriptor([reader, compute, writer], cbs=cbs))


def normalize_program(sources, gathered_stats, outs):
    """The one-row normalize kernel (the unit and the gamma multiply) on one core a source.  ``sources``: [(tensor, first page,
    gamma)]; ``gathered_stats``: the gathered ``stats_program`` output; ``outs``: [(tensor, first page, stride)], source i's
    twenty normalized tiles."""

    ttnn, fp, fple, gr = _mods()
    count = len(sources)
    _same_accessor(fp, [t for t, _, _ in sources], "PLE rows normalize inputs")
    _same_accessor(fp, [g for _, _, g in sources], "PLE rows normalize weights")
    _same_accessor(fp, [t for t, _, _ in outs], "PLE rows normalize outputs")
    scaler_bits, scaler_dtype = gr.avg_scaler("chain")
    cores, workers = fple._norm_cores(count)
    cbs = [fp.cb_descriptor(0, fple.BF16, fple.TILE_BF16, LOCAL_TILES, workers), fp.cb_descriptor(1, fple.BF16, fple.TILE_BF16, STATS_TILES, workers),
           fp.cb_descriptor(2, scaler_dtype, fp.TILE_BYTES[scaler_dtype], 1, workers), fp.cb_descriptor(3, fple.BF16, fple.TILE_BF16, 1, workers),
           fp.cb_descriptor(4, fple.FP32, fple.TILE_FP32, LOCAL_TILES, workers), fp.cb_descriptor(5, fple.FP32, fple.TILE_FP32, 1, workers),
           fp.cb_descriptor(6, fple.FP32, fple.TILE_FP32, 1, workers), fp.cb_descriptor(7, fple.FP32, fple.TILE_FP32, LOCAL_TILES, workers),
           fp.cb_descriptor(16, fple.BF16, fple.TILE_BF16, LOCAL_TILES, workers)]
    runtime = []
    for i, (core, (src, first, gamma)) in enumerate(zip(cores, sources)):
        s_first, s_stride = gathered_stats_stream(i, count)
        runtime.append((core, ([gr._stream(gathered_stats, 1, STATS_TILES, s_first, s_stride, 0, STATS_TILES),
                                gr._stream(src, 1, LOCAL_TILES, first, 1, 0, 4), gr._stream(gamma, 1, LOCAL_TILES, 0, 1, 0, 4)],
                               [scaler_bits, gr._bits(fple.EPS)])))
    reader = gr._reader(workers, [(gathered_stats, 1), (sources[0][0], 0), (sources[0][2], 4)], [(gr.CONST_SCALER, 2), (gr.CONST_COL_SCALAR, 3)], runtime)
    compute = fp.compute_kernel(fple.NORM_COMPUTE, workers, [LOCAL_TILES, STATS_TILES, 4, 16], fp32_dest=True)
    # gr_read's writer with an address a core: the accessor is the first output's, which every output shares
    writer = fp.writer_kernel(gr.WRITER, workers, [1, 16, 0, 0] + 3 * fp.accessor_args(outs[0][0]),
                              [(core, [out.buffer_address(), LOCAL_TILES, first, stride, 4]) for core, (out, first, stride) in zip(cores, outs)])
    unique = lambda ts: list(dict((id(t), t) for t in ts).values())  # noqa: E731
    io = unique([t for t, _, _ in sources]) + [gathered_stats] + unique([g for _, _, g in sources]) + unique([t for t, _, _ in outs])
    fp.run_program(io, fp.program_descriptor([reader, compute, writer], cbs=cbs))


def gate_program(pairs, value_lanes, outs):
    """P_1's gate kernel (paired; its row-SFPU and hoist switches as installed) on one core a row.  ``pairs``: the gathered
    normalized key/query pairs [1, R, 4, 5120]; ``value_lanes``: [1, R, 1, 640]; ``outs``: a [1, 1, 4, 640] tensor a row."""

    ttnn, fp, fple, gr = _mods()
    rows = len(outs)
    _same_accessor(fp, outs, "PLE rows gate outputs")
    mesh = pairs.device()
    scale, zero = fple.constants(mesh)
    cores, core_set = fple._norm_cores(rows)
    cbs = [fp.cb_descriptor(0, fple.BF16, fple.TILE_BF16, GLOBAL_TILES, core_set), fp.cb_descriptor(1, fple.BF16, fple.TILE_BF16, GLOBAL_TILES, core_set),
           fp.cb_descriptor(2, fple.FP32, fple.TILE_FP32, GLOBAL_TILES, core_set)]
    cbs += [fp.cb_descriptor(i, fple.FP32, fple.TILE_FP32, 1, core_set) for i in (3, 4, 5, 6, 7, 8)]
    cbs += [fp.cb_descriptor(9, fple.BF16, fple.TILE_BF16, LOCAL_TILES, core_set), fp.cb_descriptor(16, fple.BF16, fple.TILE_BF16, LOCAL_TILES, core_set)]
    tensors = (pairs, pairs, value_lanes, scale, zero)
    reader = fp.reader_kernel(fp.kernel_source(fple.NAME, "gate_rows_reader.cpp"), core_set,
                              [GLOBAL_TILES, LOCAL_TILES] + sum((fp.accessor_args(t) for t in tensors), []),
                              [(c, [t.buffer_address() for t in tensors] + list(gate_first(u))) for u, c in enumerate(cores)])
    compute = fp.compute_kernel(fple.GATE_COMPUTE, core_set, [GLOBAL_TILES, LOCAL_TILES, 0, fple.GATE_ROW_SFPU],
                                defines=[("PLE_HOIST", "1")] if fple.HOIST_GATE and fple.GATE_ROW_SFPU else [], fp32_dest=True,
                                unpack_to_dest_fp32=(2, 4, 5, 6, 7, 8))
    writer = fp.writer_kernel(fple.GATE_WRITER, core_set, [LOCAL_TILES, 0] + 3 * fp.accessor_args(outs[0]),
                              [(c, [out.buffer_address()] * 3 + [0]) for c, out in zip(cores, outs)])
    fp.run_program([pairs, value_lanes, scale, zero, *outs], fp.program_descriptor([reader, compute, writer], cbs=cbs))


def conv_program(state_rows, normalized, taps, gated, residuals, injected):
    """P_1's conv kernels with the layer's add and without the shift, twenty cores a row: row r's cores read W[r], W[r + 3],
    W[r + 6] and its normalized row (``conv_taps``), its gated row and its residual row, and write its injected row."""

    ttnn, fp, fple, gr = _mods()
    rows = len(normalized)
    if len(state_rows) != CONV_ROWS or len(taps) != fple.CONV_TAPS or not len(gated) == len(residuals) == len(injected) == rows:
        raise ValueError("PLE rows conv: nine state rows, four taps, and a normalized, gated, residual and injected tensor a row")
    _same_accessor(fp, [*state_rows, *normalized], "PLE rows conv window")
    _same_accessor(fp, gated, "PLE rows conv gated rows")
    _same_accessor(fp, residuals, "PLE rows conv residual rows")
    _same_accessor(fp, injected, "PLE rows conv injected rows")
    mesh = normalized[0].device()
    work = fp.split_work(rows * LOCAL_TILES, mesh)
    if len(work) != rows * LOCAL_TILES:
        raise ValueError(f"the PLE's conv at {rows} rows needs {rows * LOCAL_TILES} cores (one a column tile a row), the grid gives {len(work)}")
    cores = fp.core_rectangle(work, mesh)
    others = [state_rows[i] for i in (1, 2, 4, 5, 7, 8)]  # accessor slots 9 to 14 (the shift's rows: not read here)
    slots = [state_rows[0], state_rows[3], state_rows[6], normalized[0], *taps, gated[0], *others, residuals[0]]
    cbs = [fp.cb_descriptor(i, fple.BF16, fple.TILE_BF16, 1, cores) for i in range(12)]
    cbs += [fp.cb_descriptor(16, fple.BF16, fple.TILE_BF16, 1, cores), fp.cb_descriptor(17, fple.BF16, fple.TILE_BF16, 1, cores)]
    cbs += [fp.cb_descriptor(i, fple.BF16, fple.TILE_BF16, fple.BRANCHES, cores) for i in (18, 19, 20)]
    reader_rt, writer_rt = [], []
    for w in work:
        r, t = conv_core(w.start)
        w0, w3, w6, w9 = (window(state_rows, normalized, i) for i in conv_taps(r))
        row = [w0, w3, w6, w9, *taps, gated[r], *others, residuals[r]]
        reader_rt.append((w.core, [x.buffer_address() for x in row] + [t, t]))
        writer_rt.append((w.core, [gated[r].buffer_address(), t, injected[r].buffer_address()]))  # arg 0: the delta's slot, not written
    reader = fp.reader_kernel(fple.CONV_READER, cores, [1, 0, 1] + sum((fp.accessor_args(x) for x in slots), []), reader_rt)
    compute = fp.compute_kernel(fple.CONV_COMPUTE, cores, [1, int(fple.MAC_FORM), 0, 1], fp32_dest=False)
    writer = fp.writer_kernel(fple.CONV_WRITER, cores, [1, 1] + fp.accessor_args(gated[0]) + fp.accessor_args(injected[0]), writer_rt)
    io = [*state_rows, *normalized, *taps, *gated, *residuals, *injected]  # the last is an output of this launch
    fp.run_program(io, fp.program_descriptor([reader, compute, writer], cbs=cbs))


STATE_SHIFT = None  # the kernel's path, resolved at the first commit


def shift_program(state_rows, sources):
    """state row j <- sources[j] (kernels/state_shift.cpp), twenty cores, a column tile each."""

    ttnn, fp, fple, gr = _mods()
    global STATE_SHIFT
    if STATE_SHIFT is None:
        STATE_SHIFT = fp.kernel_source(fple.NAME, "state_shift.cpp")
    if len(state_rows) != CONV_ROWS or len(sources) != CONV_ROWS:
        raise ValueError("the PLE's state shift moves nine rows")
    _same_accessor(fp, [*state_rows, *sources], "PLE rows state shift")
    mesh = state_rows[0].device()
    work = fp.split_work(LOCAL_TILES, mesh)
    cores = fp.core_rectangle(work, mesh)
    reader = fp.reader_kernel(STATE_SHIFT, cores, [1] + fp.accessor_args(state_rows[0]),
                              [(w.core, [t.buffer_address() for t in (*sources, *state_rows)] + [w.start]) for w in work])
    cbs = [fp.cb_descriptor(0, fple.BF16, fple.TILE_BF16, CONV_ROWS, cores)]
    unique = list(dict((id(t), t) for t in (*sources, *state_rows)).values())
    fp.run_program(unique, fp.program_descriptor([reader], cbs=cbs))


# --------------------------------------------------------------------------------------------------------------- the schedule


class RowsProj:
    """The PLE's key and value projections of R embedding rows as one launch: the lm_head op's rows form on ``ple_proj``'s
    weights (DRAM width-sharded copies of today's key and value).  The outputs are persistent lanes, zeroed once: the launch
    writes row 0 of every page (and row 1 as zeros), and rows 2 to 31 stay zero, as ``ple_proj``'s outputs do."""

    def __init__(self, mesh, geo, weights, rows_act, rows: int):
        import torch

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent import ple_proj
        from models.demos.blackhole.qwen38_flash_next.ttnn import ple as pm

        self.mesh, self.geo, self.weights, self.rows_act, self.rows = mesh, geo, list(weights), rows_act, rows
        self.columns = (ple_proj.KEY_COLUMNS, ple_proj.VALUE_COLUMNS)
        rows_act.reserve(rows)
        self.outputs = [ttnn.from_torch(torch.zeros(1, rows, 1, n * pm.TP_SIZE, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                        device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=pm.MESH_SHAPE, dims=(None, 3))) for n in self.columns]

    def parts(self, embedding_rows):
        from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import op

        region, act, go_off = self.rows_act.region(self.rows)
        return region, op.parts(self.mesh, self.geo, self.weights, embedding_rows, mode="logits", outputs=self.outputs, act=act, go_off=go_off,
                                columns=self.columns, rows=self.rows)

    def __call__(self, embedding_rows):
        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.lm_head import op

        topologies = [t.tensor_topology() for t in self.outputs]
        region, p = self.parts(embedding_rows)
        ttnn.generic_op(p.tensors + [region], op.program(p))
        for t, topology in zip(self.outputs, topologies):  # a launch imputes its output's topology from its inputs
            t.update_tensor_topology(topology)
        return self.outputs[0], self.outputs[1]


class FusedPleRows:
    """``rows_outer.PleRows``' interface (enter, leave, inject, commit) on the fused programs above, working on the served PLE
    state itself.  ``module``: the layer's ``Qwen38TTNNPLE``; ``state``: a callable giving the served ``Qwen38TTNNPLEState``
    (asked every time: the model state's object changes with a commit); ``project``: a ``RowsProj``; ``host_token``: a token id
    -> the host tensor the one-row lookup takes."""

    def __init__(self, module, state, rows: int, project, host_token, mesh=None):
        if not 2 <= rows <= MAX_ROWS:
            raise ValueError(f"the fused PLE at R rows: 2 to {MAX_ROWS} rows (twenty conv cores a row), got {rows}")
        self.module, self.state, self.rows, self.project, self.host_token = module, state, rows, project, host_token
        self.mesh = mesh if mesh is not None else module.mesh_device
        self.pending = None  # (the prepared rows, the pass's normalized rows) from inject to commit
        self.passes, self.commits = 0, 0

    # rows_served calls these around a switch; the state is the served one, so there is nothing to move
    def enter(self) -> None:
        pass

    def leave(self) -> None:
        if self.pending is not None:
            raise RuntimeError("leaving with a pending PLE group")

    @property
    def prepared(self):
        return None if self.pending is None else self.pending[0]

    def prepare(self, tokens):
        """Host work, before any capture: each token's n-gram row looked up as the one-row step looks it up (the same lookup,
        the context chained from the state's), and the R rows uploaded as one replicated BF16 tile row block [1, 1, R, 2560]
        (``ple_row.FullRow``'s upload, R rows).  -> (the tensor, contexts[c] = the context after c rows)."""

        import torch

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.ttnn import ple as pm
        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

        if len(tokens) != self.rows:
            raise ValueError(f"a PLE group of {len(tokens)} tokens, not {self.rows}")
        st = self.state()
        st.validate()
        context = st.token_context
        contexts, rows = [None if context is None else context.clone()], []
        for token in tokens:
            embedding, context = self.module.host_embedding.lookup(self.host_token(token), context)
            if tuple(embedding.shape) != (1, 1, pm.EMBEDDING_WIDTH) or embedding.dtype != torch.bfloat16:
                raise RuntimeError(f"host PLE lookup must return BF16 [1,1,{pm.EMBEDDING_WIDTH}]")
            rows.append(embedding.reshape(1, 1, 1, pm.EMBEDDING_WIDTH))
            contexts.append(context.clone())
        tensor = ttnn.from_torch(torch.cat(rows, dim=2).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                 mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=pm.MESH_SHAPE, dims=(None, None)))
        self.module.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
        return types.SimpleNamespace(embedding=tensor, contexts=contexts, tokens=tuple(int(t) for t in tokens))

    def body(self, residuals, prepared):
        """The device pass (the module's doc): R layer-0 residual rows ([1, 4, 1, 640] each, kept) -> (the R injected rows, the R
        normalized rows).  It reads the conv state and writes none of it."""

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent import rows_outer
        from models.demos.blackhole.qwen38_flash_next.ttnn import ple as pm
        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple as fple
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

        m, R, dram = self.module, self.rows, ttnn.DRAM_MEMORY_CONFIG
        if len(residuals) != R:
            raise ValueError(f"a PLE group of {len(residuals)} rows, not {R}")
        st = self.state()
        st.validate()
        hidden = residuals[0].tensor_topology()
        contract = m.mesh_contract

        def sharded(t):
            t.update_tensor_topology(hidden)
            contract.validate_tensor(t, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
            return t

        def gather(local):
            out = ttnn.all_gather(sharded(local), dim=3, cluster_axis=fple.TP_AXIS, memory_config=dram)
            ttnn.deallocate(local)
            contract.validate_tensor(out, placement=TensorPlacement.REPLICATED)
            return out

        packed = rows_outer.pack(residuals)  # [1, 4, R, 640]
        query = ttnn.permute(packed, (0, 2, 1, 3), memory_config=dram)  # the layer's permute, R rows: [1, R, 4, 640]
        ttnn.deallocate(packed)
        m._validate_rows_residual(sharded(query), R, label="PLE rows residual input")
        key_flat, value = self.project(prepared.embedding)  # persistent lanes [1, R, 1, 2560] and [1, R, 1, 640]
        key = ttnn.reshape(key_flat, (1, R, pm.RESIDUAL_BRANCHES, pm.LOCAL_HIDDEN_SIZE))  # the one-row reshape, a lane a row
        sharded(key)
        pairs = [(t, LOCAL_TILES * u, w) for u in range(R) for t, w in ((key, m.weights.norm_key), (query, m.weights.norm_query))]
        stats = gather(stats_program([(t, first) for t, first, _ in pairs]))
        both_local = fp.allocate((1, R, fple.BRANCHES, 2 * fple.LOCAL_HIDDEN), fple.BF16, ttnn.TILE_LAYOUT, self.mesh)
        normalize_program(pairs, stats, [(both_local, *pair_out_stream(u, kq)) for u in range(R) for kq in (0, 1)])
        ttnn.deallocate(stats)
        ttnn.deallocate(key)
        ttnn.deallocate(query)
        both = gather(both_local)
        gated = [fp.allocate(pm.RESIDUAL_LOCAL_SHAPE, fple.BF16, ttnn.TILE_LAYOUT, self.mesh) for _ in range(R)]
        gate_program(both, value, gated)
        ttnn.deallocate(both)
        for t in gated:
            m._validate_residual(sharded(t), label="PLE gated value")
        stats = gather(stats_program([(t, 0) for t in gated]))
        normalized = [fp.allocate(pm.RESIDUAL_LOCAL_SHAPE, fple.BF16, ttnn.TILE_LAYOUT, self.mesh) for _ in range(R)]
        normalize_program([(t, 0, m.weights.norm_conv) for t in gated], stats, [(t, 0, 1) for t in normalized])
        ttnn.deallocate(stats)
        for t in normalized:
            m._validate_residual(sharded(t), label="PLE group-norm output")
        injected = [fp.allocate(tuple(int(v) for v in residuals[0].shape), fple.BF16, ttnn.TILE_LAYOUT, self.mesh) for _ in range(R)]
        topologies = [t.tensor_topology() for t in st.conv]
        conv_program(list(st.conv), normalized, list(m.weights.conv_taps), gated, list(residuals), injected)
        for t, topology in zip(st.conv, topologies):
            t.update_tensor_topology(topology)
        for t in gated:
            ttnn.deallocate(t)
        for t in injected:
            sharded(t)
        self.passes += 1
        return injected, normalized

    def inject(self, residuals, tokens, *, keep=False):
        import ttnn

        if self.pending is not None:
            raise RuntimeError("previous PLE group not committed")
        prepared = self.prepare(tokens)
        try:
            injected, normalized = self.body(residuals, prepared)
        except BaseException:
            ttnn.deallocate(prepared.embedding)
            raise
        if not keep:
            for t in residuals:
                ttnn.deallocate(t)
        self.pending = (prepared, normalized)
        return injected

    def replay(self, residuals):
        """The pending group's device pass again (rows_time's traced replays): the same rows, nothing kept, nothing advanced."""

        import ttnn

        if self.pending is None:
            raise RuntimeError("no pending PLE group to replay")
        injected, normalized = self.body(residuals, self.pending[0])
        for t in normalized:
            ttnn.deallocate(t)
        return injected

    def commit(self, n: int) -> None:
        """The state after the first ``n`` rows of the pending pass (the module's doc)."""

        import ttnn

        if self.pending is None:
            raise RuntimeError("no pending PLE group")
        if not 1 <= n <= self.rows:
            raise ValueError(f"a commit of {n} of {self.rows} rows: 1 to {self.rows}")
        prepared, normalized = self.pending
        st = self.state()
        conv = list(st.conv)
        topologies = [t.tensor_topology() for t in conv]
        shift_program(conv, [window(conv, normalized, i) for i in commit_sources(n)])
        for t, topology in zip(conv, topologies):
            t.update_tensor_topology(topology)
        st.token_context = prepared.contexts[n].clone()
        st.validate()
        for t in (*normalized, prepared.embedding):
            ttnn.deallocate(t)
        self.pending = None
        self.commits += 1


def served(src, rows: int, rows_act=None) -> FusedPleRows:
    """The fused PLE at R rows on the served build (``rows_served.ServedSource``): layer 1's PLE module and state, the installed
    ``ple_proj`` launch's weights (``--ple-full-row --ple-proj``, which the served preset has)."""

    from models.demos.blackhole.qwen38_flash_next.persistent import lm_head, ple_row

    proj = getattr(ple_row.PROJECT, "__self__", None)
    module = src._model.layers[1].ple
    if proj is None or id(module) not in getattr(proj, "_state", {}):
        raise RuntimeError("the fused PLE at R rows takes ple_proj's weights: the served build needs --ple-full-row --ple-proj")
    if rows_act is None:
        rows_act = lm_head.RowsAct(proj.mesh, proj.geo, proj.act_t)
    project = RowsProj(proj.mesh, proj.geo, proj._state[id(module)].weights, rows_act, rows)
    return FusedPleRows(module, lambda: src._backend.state.layers[1].ple, rows, project, src.host_token, mesh=src.mesh)
