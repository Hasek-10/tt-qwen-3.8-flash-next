# SPDX-License-Identifier: Apache-2.0
"""Compile the fixed per-core reset writes into one replicated, height-sharded upload."""

import numpy as np


class SwitchImage:
    def __init__(self, geo, base, size, semaphores):
        self.base, self.size = base, size
        w, h = geo.grid
        self.indices = {tuple(geo.noc[x, y]): y * w + x for y in range(h) for x in range(w)}
        if len(self.indices) != w * h or size % 4:
            raise ValueError("invalid hub shard geometry")
        self.data = np.zeros((w * h, size), dtype=np.uint8)
        self.device = geo.device_ids[0]
        self.semaphores = set(semaphores)
        self.external = {}

    def write(self, device, noc, addr, data):
        # The reset routines emit the same constants on every chip. Rings vary and are restored separately.
        if device != self.device:
            return
        noc = tuple(noc)
        start = addr - self.base
        if addr in self.semaphores and len(data) == 4:
            self.external[noc, addr] = data
        elif 0 <= start <= self.size - len(data):
            self.data[self.indices[noc], start:start + len(data)] = np.frombuffer(data, np.uint8)
        else:
            raise ValueError(f"reset outside hub shard at offset {start}, length {len(data)}")

    def upload(self, mesh, geo):
        import torch
        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent import bench

        w, h = geo.grid
        cores = [(x, y) for y in range(h) for x in range(w)]
        n = self.size // 4
        spec = ttnn.ShardSpec(bench.crs(cores), (1, n), ttnn.ShardOrientation.ROW_MAJOR)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
        host = torch.from_numpy(self.data.view(np.int32)).reshape(1, 1, len(cores), n)
        return ttnn.from_torch(host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mc,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def constant_runs(shard):
    """Represent the exact final 32-bit contents, including overlapping writes, as nonzero runs."""
    words = shard.view(np.uint32)
    edges = np.flatnonzero(words[1:] != words[:-1]) + 1
    boundaries = [0, *edges.tolist(), len(words)]
    return [(i, j - i, int(words[i])) for i, j in zip(boundaries, boundaries[1:]) if words[i]]


class DeviceReset:
    """Reuse the fixed reset program and verify all shards on the first launch."""

    def __init__(self, image, geo):
        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent import bench
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

        w, h = geo.grid
        cores = [(x, y) for y in range(h) for x in range(w)]
        runs = [constant_runs(shard) for shard in image.data]
        largest = max(map(len, runs))
        if 2 + 3 * largest > 240 or image.size % 64:
            raise ValueError(f"unsupported reset geometry: {largest} runs in {image.size} bytes")
        args = []
        for core, values in zip(cores, runs, strict=True):
            rt = [image.base, len(values), *(v for triple in values for v in triple)]
            args.append((ttnn.CoreCoord(*core), rt + [0] * (3 * (largest - len(values)))))
        crs = bench.crs(cores)
        kernel = fp.writer_kernel(f"{bench.KDIR}/switch_reset.cpp", crs, [image.size, largest], args)
        self.program = fp.program_descriptor([kernel])
        n = image.size // 4
        spec = ttnn.ShardSpec(crs, (1, n), ttnn.ShardOrientation.ROW_MAJOR)
        self.mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
        self.shape = ttnn.Shape([1, 1, len(cores), n])
        self.image = image
        self.checked = False
        self.chips = len(geo.device_ids)
        print(f"device reset: {len(cores)} shards of {image.size} bytes per chip, max {largest} runs", flush=True)

    def allocate(self, mesh, timeout, reference):
        import ttnn
        from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import qsa_rows_probe

        hub = ttnn.allocate_tensor_on_device(self.shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, self.mc)
        if hub.buffer_address() != self.image.base:
            raise RuntimeError("hub allocation moved before device reset")
        qsa_rows_probe.guarded(mesh, lambda: ttnn.generic_op([reference, hub], self.program), timeout, "grouped L1 reset")
        if not self.checked:
            shards = ttnn.get_device_tensors(hub)
            if len(shards) != self.chips:
                raise RuntimeError("incomplete reset image")
            for rank, shard in enumerate(shards):
                actual = ttnn.to_torch(shard).contiguous().numpy().view(np.uint8).reshape(self.image.data.shape)
                if not np.array_equal(actual, self.image.data):
                    core, offset = np.argwhere(actual != self.image.data)[0]
                    raise RuntimeError(f"reset mismatch rank {rank}, core {core}, byte {offset}")
            self.checked = True
            print("device reset: all chips match host image", flush=True)
        return hub
