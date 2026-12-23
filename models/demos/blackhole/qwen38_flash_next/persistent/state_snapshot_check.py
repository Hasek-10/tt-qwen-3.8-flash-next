# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""On the mock cluster: a snapshot restored through ``state_snapshot.TtnnOps`` leaves tensors that pass the model's own
checks, for both forms of a snapshot.  The states are today's own (``Qwen38TTNNGDNState.allocate``,
``Qwen38TTNNPLEState.allocate``, and the QSA caches allocated and tagged as ``Qwen38TTNNQSA.allocate_state`` does), and the
checks are theirs (``validate``, and ``Qwen38TTNNQSA._validate_state``'s three placement checks).  A host tensor copied into
a device tensor gives it the host's topology; the first 8K load failed on exactly that (the block keys came back with a
flat (4,) distribution).  The mock stores no bytes, so this shows placements and shapes, not values.

    bin/offchip fast79 py -m models.demos.blackhole.qwen38_flash_next.persistent.state_snapshot_check DIR
(test_state_snapshot.py runs it when the mock cluster is the environment.)"""

import dataclasses
import shutil
import sys
import types
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
from models.demos.blackhole.qwen38_flash_next.persistent import state_snapshot as ss
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qm
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import Qwen38MeshContract, TensorPlacement
from models.demos.blackhole.qwen38_flash_next.ttnn.gdn import Qwen38TTNNGDNState
from models.demos.blackhole.qwen38_flash_next.ttnn.ple import Qwen38TTNNPLEState

CTX = 4096


@dataclasses.dataclass(frozen=True)
class Qsa:
    next_position: int
    compressed_blocks: int
    raw_tail_count: int
    raw_index_tail: object
    packed_kv_cache: object
    compressed_index_cache: object
    kv_staging: object
    kv_staging_owned: bool = True
    last_selection: object = None


@dataclasses.dataclass(frozen=True)
class Layer:
    position: int
    attention: object
    ple: object


@dataclasses.dataclass(frozen=True)
class State:
    position: int
    layers: tuple
    _owner: object = None


class Model:
    def __init__(self, mesh):
        self.mesh, self.contract = mesh, Qwen38MeshContract(tuple(int(d) for d in mesh.get_device_ids()))

    def _pair_grouped(self, shape):  # Qwen38TTNNQSA._allocate_pair_grouped
        value = ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        qm._canonicalize_flat_replicated_topology(value, self.contract)
        qm._retag_tensor(value, reference=value, shard_dim=1)
        return value

    def _qsa(self, position=0):
        keys = ttnn.zeros((1, 1, CTX // 4, qm.INDEX_HEAD_DIM), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG)  # _allocate_replicated_tile_zeros
        qm._canonicalize_flat_replicated_topology(keys, self.contract)
        return Qsa(position, position // 4, position % 4, None, self._pair_grouped((1, 1, CTX, 2 * qm.HEAD_DIM)), keys,
                   self._pair_grouped((1, 1, qm.CACHE_WRITE_ROWS, 2 * qm.HEAD_DIM)))

    def allocate(self, position):
        layers = []
        for index in range(4):
            if index == 3:
                attention = self._qsa(position)
            else:
                attention = Qwen38TTNNGDNState.allocate(self.mesh, self.contract, layer_index=index)
                attention.conv_phase = position % 4
            ple = Qwen38TTNNPLEState.allocate(self.mesh, self.contract) if index == 1 else None
            if ple is not None and position:
                ple.token_context = torch.tensor([[5, 6]], dtype=torch.long)
            layers.append(Layer(position, attention, ple))
        return State(position, tuple(layers), self)

    def reset_state(self, state):
        layers = []
        for layer in state.layers:
            attention = layer.attention
            if ss.is_qsa(attention):
                for t in (attention.packed_kv_cache, attention.compressed_index_cache, attention.kv_staging):
                    if t.is_allocated():
                        ttnn.deallocate(t)
                attention = self._qsa(0)
            else:
                attention.reset_inplace()
            if layer.ple is not None:
                layer.ple.reset_inplace()
            layers.append(dataclasses.replace(layer, position=0, attention=attention))
        return State(0, tuple(layers), self)

    def _validate_state(self, state):
        """The model's own checks of every state tensor (the QSA ones as ``Qwen38TTNNQSA._validate_state`` makes them)."""

        for layer in state.layers:
            attention = layer.attention
            if ss.is_qsa(attention):
                self.contract.validate_tensor(attention.packed_kv_cache, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
                self.contract.validate_tensor(attention.compressed_index_cache, placement=TensorPlacement.REPLICATED)
                self.contract.validate_tensor(attention.kv_staging, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
            else:
                attention.validate()
            if layer.ple is not None:
                layer.ple.validate()


def main(argv=None) -> int:
    out = Path((argv or sys.argv[1:])[0])
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    mesh = osh.open_mesh()
    try:
        model, ops, ids = Model(mesh), ss.TtnnOps(mesh), list(range(200))
        today = types.SimpleNamespace(step=None)
        launch = types.SimpleNamespace(step=types.SimpleNamespace(enabled=True, layers=[3], _position_written=0))
        made = ss.made_with(options={"tail": True}, allocated_context=CTX, context=64, identity={"commit": "c", "dirty": False})
        quiet = lambda message: None  # noqa: E731
        for saved_form, built in (("today", today), ("launch", launch)):
            state = model.allocate(64)
            model._validate_state(state)
            ss.save(out / saved_form, state=state, built=built, ops=ops, made=made, ids=ids, log=quiet)
            for into_name, into in (("today", today), ("launch", launch)):
                restored = ss.restore(ss.Snapshot(out / saved_form), model=model, state=model.allocate(1), built=into, ops=ops, now=made, ids=ids,
                                      log=quiet)  # restore validates the state through model._validate_state
                # the writes a zero snapshot skips: a K|V tile with values, both ways of making its stage
                qsa = restored.layers[3].attention
                host = ttnn.from_torch(torch.randn(4, 1, 64, 2 * qm.HEAD_DIM).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                       mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
                for in_place in (False, True):
                    ops._stage_in_place = in_place
                    ops.write_kv(qsa.packed_kv_cache, host, 64)
                keys = ttnn.from_torch(torch.randn(4, 1, 64, qm.INDEX_HEAD_DIM).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                       mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
                ops.write_keys(qsa.compressed_index_cache, keys, 64)  # the chips' rows differ: the other mapper
                model._validate_state(restored)
                print(f"a {saved_form} snapshot restored into a build on {into_name}: every state tensor passes the model's checks", flush=True)
        print("STATE CHECK OK", flush=True)
        return 0
    finally:
        osh.close_mesh(mesh)


if __name__ == "__main__":
    sys.exit(main())
