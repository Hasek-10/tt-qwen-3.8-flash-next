"""The hub range over every core (gdn_rows/op.py ``hub_range``; b1/ROWS_PROGRAM.md 2.4), on the chips or the mock cluster.
No program is launched but the NoC map's own (bench.geometry): the probe allocates, writes and reads L1.

The rows program keeps V (the streamers' W2 units at R rows) in the hub range: a buffer backed by the hub-range tensor at an
offset, which needs that tensor to hold a shard on every core at the address the hubs-only region tensor has.  For each R of
--rows, on every chip:
1. the hub region at R rows (``regions(R, mask)``'s first value, the kept build's mask by default) on the route hub, the rows'
   hubs and the fabric core alone, as the GDN launch's probe allocates it: its address, then it is freed;
2. the same bytes a core sharded over every core of the grid (``hub_range``): it must land at that address;
3. on the chips, each core's shard gets a pattern of its own written at that address through the NoC
   (``ttnn.cluster.write_to_core``: the core's NoC x and y and the word's index), and the tensor read back through ttnn must
   hold every core's pattern once: every core, streamers included, has its shard at that address (the mock skips this step);
4. V's buffer on the streamers (``v_in_hub``, at V_HUB_OFFSET on CB 14) must be backed by the tensor, ``v_bytes(R)`` long, and
   take no L1 for buffers (``cb_bytes``).

It prints a ``HUBRANGE`` line per step and ``HUBRANGE PASS`` or ``HUBRANGE FAIL``.  Exit 0 on a pass, 4 on a mismatch.

usage: hub_range_probe.py [--rows 2,3,5] [--reduce x4,w2,turn,h1]   (on the chips, or under bin/offchip LANE)
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v]
import numpy as np  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import bench  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.gdn_rows import op as rop  # noqa: E402

TAG = "HUBRANGE"
WORDS = 64  # the pattern's words a core, at the start of its shard (V's place) and at its end


def pattern(noc, n_words: int) -> np.ndarray:
    """A core's words: its NoC x and y in the high half, the word's index in the low half."""

    return ((noc[0] << 24) | (noc[1] << 16) | np.arange(n_words, dtype=np.uint32)).astype(np.uint32)


def check_pattern(mesh, geo, t, n_bytes: int) -> list[str]:
    """Step 3: write each core's pattern at the tensor's address and at its last WORDS words, and read the tensor back."""

    at, n = t.buffer_address(), n_bytes // 4
    cores = [(x, y) for y in range(geo.grid[1]) for x in range(geo.grid[0])]
    want = {}
    for core in cores:
        noc = geo.noc[core]
        words = pattern(noc, WORDS)
        tail = words ^ 0xFFFF
        for d in geo.device_ids:
            ttnn.cluster.write_to_core(d, *noc, at, words.tobytes())
            ttnn.cluster.write_to_core(d, *noc, at + n_bytes - 4 * WORDS, tail.tobytes())
        want[(int(words[0]), int(tail[0]))] = core
    problems = []
    for d in geo.device_ids:  # the NoC's view first: each core's words where they were written
        for core in cores:
            noc = geo.noc[core]
            got = np.frombuffer(bytes(ttnn.cluster.read_from_core(d, *noc, at, 4 * WORDS)), np.uint32)
            if not np.array_equal(got, pattern(noc, WORDS)):
                problems.append(f"chip {d} core {core}: the words at {at:#x} are not the pattern written there")
    shards = ttnn.get_device_tensors(t)  # a readback a chip (gr_read.noc_map: to_torch of the mesh tensor needs it)
    for d, shard in enumerate(shards):
        rows = ttnn.to_torch(shard).to(torch.int64).numpy().reshape(-1, n) & 0xFFFFFFFF  # uint32 comes as torch.uint32
        seen = {}
        for row in rows:
            key = (int(row[0]), int(row[n - WORDS]))
            core = want.get(key)
            if core is None:
                problems.append(f"chip {d}: a shard holds no core's pattern ({key[0]:#010x}, {key[1]:#010x})")
                continue
            if not (np.array_equal(row[:WORDS], pattern(geo.noc[core], WORDS))
                    and np.array_equal(row[n - WORDS:], pattern(geo.noc[core], WORDS) ^ 0xFFFF)):
                problems.append(f"chip {d}: core {core}'s shard differs from its pattern")
            seen[core] = seen.get(core, 0) + 1
        if sorted(seen) != sorted(cores) or set(seen.values()) != {1}:
            problems.append(f"chip {d}: {len(seen)} cores' patterns in {rows.shape[0]} shards, not every core's once")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="2,3,5")
    ap.add_argument("--reduce", default="x4,w2,turn,h1", help="the hub region's ROUTE_REDUCE mask (b1/route_reduce.py)")
    a = ap.parse_args(argv)
    mask = route_reduce.parse(a.reduce)
    mesh = osh.open_mesh()
    problems = []
    try:
        geo = bench.geometry(mesh, fl.R)
        cores = geo.grid[0] * geo.grid[1]
        st = bench.crs(geo.streamers)
        for R in [int(v) for v in a.rows.split(",")]:
            hub_bytes = rop.regions(R, mask)[0]
            hubs = [geo.ctrl] + geo.idle[:R]  # R - 1 more hubs and the fabric core: any cores, the allocation is lockstep
            only = fl.sharded_l1(mesh, hubs, hub_bytes)
            at = only.buffer_address()
            ttnn.deallocate(only)
            t = rop.hub_range(mesh, geo, hub_bytes)
            got = t.buffer_address()
            print(f"{TAG} rows {R}: the hub region ({hub_bytes} B a core) on {len(hubs)} cores at {at:#x}; over all {cores} cores "
                  f"at {got:#x}: {'the same address' if got == at else 'DIFFERENT'}", flush=True)
            if got != at:
                problems.append(f"rows {R}: the hub range over every core is at {got:#x}, the hubs-only region at {at:#x}")
            if bench.MOCK:
                print(f"{TAG} rows {R}: the pattern check reads the chips' L1 (skipped on the mock)", flush=True)
            else:
                found = check_pattern(mesh, geo, t, hub_bytes)
                problems += [f"rows {R}: {p}" for p in found]
                print(f"{TAG} rows {R}: every core's own pattern at {got:#x} and {got + hub_bytes - 4 * WORDS:#x} on "
                      f"{len(geo.device_ids)} chips, read back through the NoC and through the tensor: "
                      f"{'every core once' if not found else str(len(found)) + ' problems'}", flush=True)
            cb = rop.v_in_hub(rop.UNION_V_CB, R, st, t)
            v_ok = (cb.has_buffer() and int(cb.total_size) == rop.v_bytes(R) and int(cb.address_offset) == rop.V_HUB_OFFSET
                    and rop.cb_bytes([cb], geo.streamers[0]) == 0)
            print(f"{TAG} rows {R}: V's buffer on the {len(geo.streamers)} streamers: CB {rop.UNION_V_CB}, {int(cb.total_size)} B at "
                  f"offset {int(cb.address_offset)} of the tensor, {'backed by it, no L1 for buffers' if v_ok else 'WRONG'}", flush=True)
            if not v_ok:
                problems.append(f"rows {R}: V's buffer is not the tensor's {rop.v_bytes(R)} B at offset {rop.V_HUB_OFFSET}")
            ttnn.deallocate(t)
    finally:
        osh.close_mesh(mesh)
    for p in problems:
        print(f"{TAG} DIFFERS {p}", flush=True)
    print(f"{TAG} {'PASS' if not problems else 'FAIL'}", flush=True)
    return 0 if not problems else 4


if __name__ == "__main__":
    sys.exit(main())
