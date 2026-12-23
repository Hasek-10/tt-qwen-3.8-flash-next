# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The MTP drafter's plumbing on production's components, without the persistent build (b1/ROWS_PROGRAM.md 5.14): builds the model's
embedding and LM head and the MTP components (the input mixer, the decoder layer with its experts, the final mixer), then runs the
drafter's own bookkeeping over random roots: a prompt's alignment, a round's alignment, extension rows with the checkpoint and its
restore, a one-row round.  The values are meaningless (the roots are random); what it checks is that every call, shape, layout and
ownership rule of the eager MTP row holds on this mesh, on the mock cluster or on the chips (where it is the cheapest step of
``mtpdraft.fish``: no persistent weights, no P_R).

    mtp_smoke.py [--rows 5] [--prompt 12] [--rounds 3] [--out DIR]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import types
from pathlib import Path

import numpy as np


def build(mesh, out: Path, allocated_context: int, stub_layer: bool = False):
    """full.build_model up to the builder (the target's layers are not built), then the model I/O and the MTP components."""

    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: F401
    from models.demos.blackhole.qwen38_flash_next.tests.tp_harness import Qwen38TPHarness
    from models.demos.blackhole.qwen38_flash_next.tools.live_decode_diagnostic import prepare_live_decode_diagnostic
    from models.demos.blackhole.qwen38_flash_next.tools.runtime_admission import sha256_of
    from models.demos.blackhole.qwen38_flash_next.ttnn.builder import Qwen38TTNNBuilder
    import ttnn

    os.environ["QWEN38_CACHE_LABEL"] = f"c{allocated_context}-vllm"
    h = Qwen38TPHarness(mesh, out)
    extension = Path(ttnn._ttnn.__file__).resolve()
    prepared = prepare_live_decode_diagnostic(
        checkpoint_root=h.checkpoint.root, component_cache_root=h.component_cache_root, routed_bf4_scratch_root=h.caches / "bf4-experts",
        model_io_cache_root=h.caches / h.cache_label / "model-io", tt_metal_sha=h.tt_metal_sha, runtime_extension=extension,
        runtime_sha256=sha256_of(extension), physical_ids=h.contract.physical_ids, bf4_corpus_root=None, bf4_corpus_verification=None,
        allocated_context=allocated_context)
    builder = Qwen38TTNNBuilder(
        checkpoint=prepared.checkpoint, placement=prepared.placement, mesh_device=mesh, mesh_contract=prepared.mesh_contract,
        provenance=prepared.provenance, cache_roots=prepared.cache_roots, collective_topology=h.topology, expert_residency="streamed",
        qsa_cache_capacity=prepared.qsa_cache_capacity)
    model_io = builder._build_model_io()
    components = builder.build_mtp_components() if not stub_layer else stub_components(builder)
    model = types.SimpleNamespace(model_io=model_io, rope=h.rope)
    return h, builder, model, components


class StubLayer:
    """The mock's stand-in for the MTP decoder layer (its BF4 experts are keyed to the chips' DRAM bank order, so the mock cannot
    stage them): it checks the input as the layer does and returns a residual of the layer's output form."""

    def __init__(self, builder):
        self.builder, self.layer_index = builder, 0

    def allocate_state(self):
        return types.SimpleNamespace(position=0)

    def release_state(self, state):
        pass

    def snapshot_state(self, state):
        return types.SimpleNamespace(position=state.position)

    def restore_state(self, state, snapshot):
        return types.SimpleNamespace(position=snapshot.position)

    def forward_decode(self, mixed, state, *, token_id, cos, sin, block_start_cos, block_start_sin, reuse_qsa_selection, retain_input_state, return_routing):
        import ttnn
        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

        b = self.builder
        if tuple(mixed.shape) != (1, 4, 1, 640) or mixed.dtype != ttnn.bfloat16 or mixed.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError(f"the layer's input must be BF16 TILE [1,4,1,640] a chip, got {tuple(mixed.shape)} {mixed.dtype} {mixed.layout}")
        b.mesh_contract.validate_tensor(mixed, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        residual = ttnn.clone(mixed, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(mixed)
        return types.SimpleNamespace(residual_sharded=residual, state=types.SimpleNamespace(position=state.position + 1))


def stub_components(builder):
    """The MTP input mixer and final mixer as ``build_mtp_components`` makes them, with the stub layer."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.mtp import Qwen38TTNNMTPInput, Qwen38TTNNMTPInputWeights

    weights = Qwen38TTNNMTPInputWeights.from_checkpoint(
        builder.checkpoint, builder.placement, builder.mesh_device, builder.mesh_contract, builder.component_cache_root,
        tt_metal_sha=builder.dense_cache.revision, ttnn_runtime_sha256=builder.provenance.ttnn_runtime_sha256,
        projection_dtype=builder.dense_weight_plan.dtype("mtp"))
    mixer = Qwen38TTNNMTPInput(builder.mesh_device, builder.mesh_contract, weights, collective_topology=builder.collective_topology)
    return types.SimpleNamespace(input_mixer=mixer, decoder_layer=StubLayer(builder), final_mixer=builder._build_final_mixer(namespace="mtp"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", type=int, default=5, help="R: a round proposes R - 1 drafts")
    ap.add_argument("--prompt", type=int, default=12, help="prompt tokens to align")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--context", type=int, default=262144, help="the QSA cache capacity (the served build's)")
    ap.add_argument("--stub-layer", action="store_true", help="the mock: a stand-in for the decoder layer (its experts need the chips' DRAM layout)")
    ap.add_argument("--out", default="mtp-smoke")
    a = ap.parse_args(argv)
    from models.demos.blackhole.qwen38_flash_next.persistent import bench, mtp_drafts, rounds
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    bench.require_clone_ttnn()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mesh = osh.open_mesh()
    try:
        t0 = time.time()
        h, builder, model, components = build(mesh, out, a.context, a.stub_layer)
        print(f"mtp_smoke: the MTP components built in {time.time() - t0:.0f} s", flush=True)
        ops = mtp_drafts.ChipMtp(model, components, h)
        drafter = mtp_drafts.MtpDrafter(ops, a.rows, check_prefill=True)
        rng = np.random.default_rng(1)
        final = lambda: (rng.standard_normal(mtp_drafts.BRANCHES * mtp_drafts.HIDDEN) * 0.5).astype(np.float32)  # noqa: E731
        prompt = [int(t) for t in rng.integers(1000, 5000, a.prompt)]
        drafter.start(prompt, [final() for _ in prompt], 1234)
        position = a.prompt
        emitted = [1234]
        for r in range(a.rounds):
            drafts = drafter.propose(emitted, a.rows - 1)
            kept = [a.rows, 1, 2][r % 3] if a.rows > 2 else 2
            kept = min(kept, a.rows)
            record = rounds.RoundRecord("group", position, emitted[-1], drafts, [0] * a.rows, kept - 1, [int(t) for t in rng.integers(1000, 5000, kept)])
            outs = [types.SimpleNamespace(final=final()) for _ in range(a.rows)]
            drafter.observe(record, outs)
            position += kept
            emitted += record.emitted
            print(f"mtp_smoke: round {r}: drafts {drafts}, kept {kept}, the MTP layer at {drafter.position}", flush=True)
        record = rounds.RoundRecord("one", position, emitted[-1], [], [7], 0, [7])
        drafter.observe(record, [types.SimpleNamespace(final=final())])
        print(f"mtp_smoke: a one-row round, the MTP layer at {drafter.position}, next drafts {drafter.propose(emitted, a.rows - 1)}", flush=True)
        for line in drafter.report():
            print(line, flush=True)
        drafter.close()
        print("mtp_smoke: PASS", flush=True)
        return 0
    finally:
        osh.close_mesh(mesh)


if __name__ == "__main__":
    sys.exit(main())
