# SPDX-License-Identifier: Apache-2.0
"""Opt-in verifier outer operations. Keep the serving state untouched until commit."""

from __future__ import annotations


def outputs(final, hidden, logits, rows):
    """Separate a branch-major residual and token-major outputs without mixing branches."""
    if final.shape[:3] != (1, 4, rows) or hidden.shape[:3] != (1, 1, rows) or logits.shape[:3] != (1, 1, rows):
        raise ValueError(f"unexpected verifier shapes {final.shape}, {hidden.shape}, {logits.shape}")
    return [dict(final=final[0, :, r, :].reshape(-1), hidden=hidden[0, 0, r], logits=logits[0, 0, r]) for r in range(rows)]


def pack(ts):
    """Concatenate logical rows without including tile padding."""
    import ttnn

    packed = ttnn.concat(ts, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    packed.update_tensor_topology(ts[0].tensor_topology())
    if tuple(packed.shape) != (1, 4, len(ts), 640):
        raise ValueError(f"packed verifier residuals have shape {packed.shape}")
    return packed


def final_rows(src, ts):
    import ttnn

    model, harness = src._model, src._h
    residual = pack(ts)
    hidden = model.final_mixer.rows(residual, flat_views=True)
    logits = model.model_io.lm_head(hidden)
    full = model.model_io.lm_head.gather_full_logits(logits)
    try:
        return outputs(harness.download_sharded(residual).numpy(), harness.download_sharded(hidden).numpy(),
                       ttnn.to_torch(ttnn.get_device_tensors(full)[0]).float().numpy(), len(ts))
    finally:
        for tensor in (full, logits.tensor, hidden, residual):
            ttnn.deallocate(tensor)


def history_bounds(length, rows, n):
    """Slice the last length entries of [old history | first n normalized tokens]."""
    if not 1 <= n <= rows:
        raise ValueError(f"invalid committed count {n} for {rows} rows")
    return n, length + n


class PleRows:
    """A separate rows history. Import and export the nine one-row slots only on switches."""

    def __init__(self, src, rows):
        self.src = src
        self.module = src._model.layers[1].ple
        self.state = self.module.allocate_rows_state(rows)
        self.prepared = None

    def enter(self):
        self.state.load_from_state(self.src._backend.state.layers[1].ple)

    def leave(self):
        if self.prepared is not None:
            raise RuntimeError("leaving with a pending PLE group")
        self.state.store_to_state(self.src._backend.state.layers[1].ple)

    def inject(self, residuals, tokens, *, keep=False):
        import ttnn

        if self.prepared is not None:
            raise RuntimeError("previous PLE group not committed")
        self.prepared = self.module.prepare_rows_input(tokens, self.state)
        packed = pack(residuals)
        if not keep:
            for t in residuals:
                ttnn.deallocate(t)
        result = self.module.inject_rows(packed, self.prepared, self.state)
        try:
            rows = []
            for r in range(len(tokens)):
                row = ttnn.slice(result, (0, 0, r, 0), (1, 4, r + 1, 640), memory_config=ttnn.DRAM_MEMORY_CONFIG)
                row.update_tensor_topology(result.tensor_topology())
                rows.append(row)
            return rows
        finally:
            ttnn.deallocate(result)

    def commit(self, n):
        import ttnn
        from models.demos.blackhole.qwen38_flash_next.ttnn.ple import CONV_STATE_LENGTH, _copy_inplace

        if self.prepared is None:
            raise RuntimeError("no pending PLE group")
        start, end = history_bounds(CONV_STATE_LENGTH, self.state.rows, n)
        window = self.module._conv_window_rows(self.state)
        history = ttnn.slice(window, (0, start, 0, 0), (1, end, 4, 640), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _copy_inplace(history, self.state.history, label="persistent PLE history")
        ttnn.deallocate(history)
        ttnn.deallocate(window)
        self.module.commit_rows_host(self.state, self.prepared, n - 1)
        self.prepared.release()
        self.prepared = None


# ---- the outer pieces on P_1's fused programs (rows_full.py / rounds.py --outer-fused ple|final|both; off by default) ----
#
# Without the switch the grouped PLE is production's rows chain (PleRows above) and the grouped final mixer and LM head are
# production's unfused chains (final_rows above).  With it:
#
#   ple     persistent/ple_rows.py: P_1's fused PLE programs once for the R rows.
#   final   the final mixer below on P_1's fused mixer programs, and the LM head as one launch for the R rows
#           (lm_head.FusedLmHead.enable_rows: the op's rows form, the vocabulary read once).
#
# Each row keeps the one-row order of operations: the kernels are P_1's own, on tiles that hold the R rows or on one core a row.

FUSED = ("none", "ple", "final", "both")


def low_rank_rows(gathered_partials, rows: int):
    """The fused mixer's low-rank fold (``fused/final_mixer.low_rank``: the four chips' fp32 partial rows summed as the chain's
    all-reduce sums them, the typecast, the SiLU) for R rows: one core a row, each folding its row of the gathered partials
    [4, 1, R, 320] (kernels/lowrank_rows_reader.cpp: P_1's reader with the row to read) into a [1, 1, 1, 320] row of its own.  The fold
    stacks a row's four partials in rows 0 to 3 of a tile and reduces the tile's columns, so a row needs a tile of its own, as
    in the one-row program."""

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import final_mixer as fm
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple as fple
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    shape = tuple(int(v) for v in gathered_partials.shape)
    if shape != (fm.TP_SIZE, 1, rows, fm.RANK) or gathered_partials.dtype != fm.FP32 or gathered_partials.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"final mixer gathered partials must be fp32 TILE [4, 1, {rows}, {fm.RANK}], got {shape}")
    if not 1 <= rows <= 16:
        raise ValueError(f"the low-rank fold reads a face row a row: 1 to 16 rows, got {rows}")
    mesh = gathered_partials.device()
    zero = fm.zero_tile(mesh)
    outs = [fp.allocate((1, 1, 1, fm.RANK), fm.BF16, ttnn.TILE_LAYOUT, mesh) for _ in range(rows)]
    cores, core_set = fple._norm_cores(rows)
    t = fm.RANK_TILES
    cbs = [fp.cb_descriptor(0, fm.FP32, fm.TILE_FP32, t, core_set), fp.cb_descriptor(1, fm.FP32, fm.TILE_FP32, 1, core_set),
           fp.cb_descriptor(2, fm.FP32, fm.TILE_FP32, t, core_set), fp.cb_descriptor(3, fm.BF16, fm.TILE_BF16, t, core_set),
           fp.cb_descriptor(16, fm.BF16, fm.TILE_BF16, t, core_set)]
    reader = fp.reader_kernel(fp.kernel_source(fm.NAME, "lowrank_rows_reader.cpp"), core_set,
                              [t, fm.TP_SIZE, t] + fp.accessor_args(gathered_partials) + fp.accessor_args(zero),
                              [(core, [gathered_partials.buffer_address(), zero.buffer_address(), 0, r]) for r, core in enumerate(cores)])
    compute = fp.compute_kernel(fm.LOWRANK_COMPUTE, core_set, [t], fp32_dest=True, unpack_to_dest_fp32=(0, 2))
    writer = fp.writer_kernel(fm.LOWRANK_WRITER, core_set, [t] + fp.accessor_args(outs[0]), [(core, [out.buffer_address()]) for core, out in zip(cores, outs)])
    fp.run_program([gathered_partials, zero, *outs], fp.program_descriptor([reader, compute, writer], cbs=cbs))
    return outs


def mixer_rows_fused(module, residual_rows, *, merged=None):
    """The final mixer on R branch-major residual rows [1, 4, R, 640] -> [1, 1, R, 640], on P_1's fused mixer programs
    (``fused/final_mixer.final_mixer_fused``, which takes one row): its stats, its gather, its normalize and down (one program,
    or two in the split form), its gather of the partials, then the low-rank fold a row (``low_rank_rows``), a concat of the R
    low-rank rows and the split form's gate program.  The stats, normalize, down and gate kernels work on tiles that hold the
    R rows, a row a tile row, each row its own sums."""

    import warnings

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import final_mixer as fm
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_read as gr

    shape = tuple(int(v) for v in residual_rows.shape)
    rows = shape[2] if len(shape) == 4 else 0
    if shape != (1, fm.BRANCHES, rows, fm.LOCAL_HIDDEN) or not 1 <= rows <= 16 or residual_rows.dtype != fm.BF16:
        raise ValueError(f"final mixer rows must be TILE BF16 [1, 4, 1..16, 640], got {shape} {residual_rows.dtype}")
    contract, dram = module.mesh_contract, ttnn.DRAM_MEMORY_CONFIG
    contract.validate_tensor(residual_rows, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    stats_local = gr.stats(residual_rows)
    gr._topology(module, stats_local, 3)
    gathered_stats = ttnn.all_gather(stats_local, dim=3, cluster_axis=fm.TP_AXIS, memory_config=dram)
    ttnn.deallocate(stats_local)
    contract.validate_tensor(gathered_stats, placement=TensorPlacement.REPLICATED)
    merged = fm.merged_enabled() if merged is None else merged
    if merged:
        try:
            gr.noc_map(residual_rows.device())
        except gr.NocMapMismatch as error:
            warnings.warn(f"final mixer rows: split form ({error})", RuntimeWarning, stacklevel=2)
            merged = False
    if merged:
        normalized, partial = fm.normalize_down(residual_rows, gathered_stats, fm.module_norm_scale_rows(module), module.weights.down)
    else:
        normalized = gr.normalize(residual_rows, gathered_stats, fm.module_norm_scale_rows(module))
        partial = fm.down(normalized, module.weights.down)
    ttnn.deallocate(gathered_stats)
    gr._topology(module, normalized, 3)
    contract.mark_local_partial(partial, replicated_reference=module.weights.replicated_anchor, expected_shape=(1, 1, rows, fm.RANK))
    gathered_partials = ttnn.all_gather(partial, dim=0, cluster_axis=fm.TP_AXIS, memory_config=dram)
    ttnn.deallocate(partial)
    contract.validate_tensor(gathered_partials, placement=TensorPlacement.REPLICATED)
    lows = low_rank_rows(gathered_partials, rows)
    for t in lows:
        t.update_tensor_topology(gathered_partials.tensor_topology())
    low = ttnn.concat(lows, dim=2, memory_config=dram) if rows > 1 else lows[0]
    low.update_tensor_topology(gathered_partials.tensor_topology())
    if rows > 1:
        for t in lows:
            ttnn.deallocate(t)
    block = fm.gate(low, normalized, module.weights.up)
    for t in (low, gathered_partials, normalized):
        ttnn.deallocate(t)
    gr._topology(module, block, 3)
    contract.validate_tensor(block, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    if tuple(int(v) for v in block.shape) != (1, 1, rows, fm.LOCAL_HIDDEN) or block.dtype != fm.BF16:
        raise RuntimeError(f"fused final mixer rows produced {tuple(block.shape)} {block.dtype}")
    return block


class FinalRowsFused:
    """``final_rows`` with the mixer on P_1's fused programs and the LM head's rows launch.  ``mixer``: the packed rows -> the
    hidden rows (rows_time's ``final`` piece calls it too)."""

    def __init__(self, src, rows: int, rows_act=None):
        model = src._model
        head = model.model_io.lm_head
        if not hasattr(head, "enable_rows"):
            raise RuntimeError("--outer-fused final: the LM head at R rows is the fused LM head's rows form (the served build needs --lm-head logits)")
        if getattr(model.final_mixer, "_fused_forward", None) is None:
            raise RuntimeError("--outer-fused final: P_1's final mixer is not the fused one (QWEN38_FUSED has no final_mixer), so its rows form "
                               "would not be P_1's programs")
        self.rows = rows
        self.rows_act = head.enable_rows(rows, rows_act)
        self.mixer = lambda packed: mixer_rows_fused(model.final_mixer, packed)

    def __call__(self, src, ts):
        import ttnn

        model, harness = src._model, src._h
        if len(ts) != self.rows:
            raise ValueError(f"a final group of {len(ts)} rows, not {self.rows}")
        residual = pack(ts)
        hidden = self.mixer(residual)
        logits = model.model_io.lm_head(hidden)
        full = model.model_io.lm_head.gather_full_logits(logits)
        try:
            return outputs(harness.download_sharded(residual).numpy(), harness.download_sharded(hidden).numpy(),
                           ttnn.to_torch(ttnn.get_device_tensors(full)[0]).float().numpy(), len(ts))
        finally:
            for tensor in (full, logits.tensor, hidden, residual):
                ttnn.deallocate(tensor)


def check_fused(outer: str, fused: str, rows: int | None = None) -> None:
    """``--outer-fused`` against ``--outer``: a piece is fused only where it is grouped."""

    if fused not in FUSED:
        raise ValueError(f"--outer-fused {fused!r}: one of {', '.join(FUSED)}")
    if fused == "none":
        return
    need = {"ple": ("ple", "both"), "final": ("final", "both"), "both": ("both",)}[fused]
    if outer not in need:
        raise ValueError(f"--outer-fused {fused} needs --outer {' or '.join(need)} (the piece runs grouped), got --outer {outer}")
    if rows is not None and not 2 <= rows <= 5:
        raise ValueError(f"--outer-fused: 2 to 5 rows, got {rows}")


def fuse(rows, src, outer: str, fused: str) -> None:
    """``rows_served.ServedRows``' hook: put the fused forms in for the pieces ``fused`` names.  The two share one activation
    region (``lm_head.RowsAct``)."""

    check_fused(outer, fused, rows.R)
    rows_act = None
    if fused in ("final", "both"):
        rows.final_rows = FinalRowsFused(src, rows.R)
        rows.mixer_rows, rows_act = rows.final_rows.mixer, rows.final_rows.rows_act
    if fused in ("ple", "both"):
        from models.demos.blackhole.qwen38_flash_next.persistent import ple_rows

        rows.ple_rows = ple_rows.served(src, rows.R, rows_act)
        if rows_act is None:
            rows_act = getattr(getattr(rows.ple_rows, "project", None), "rows_act", None)
    rows.rows_act = rows_act  # rows_served allocates its own L1 region (five rows) at the switch to P_R and frees it at the switch to P_1
    rows.outer_fused = fused
