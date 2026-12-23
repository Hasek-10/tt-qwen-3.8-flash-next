# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The MTP layer's launch on the mock cluster (stage D1, b1/ROWS_PROGRAM.md 5.17): what a build can check before a chip run.  With
``PERSIST_MTP_LAUNCH=1`` it builds the stand-in of the served build (``rows_served.MockSource``, 48 layers, the experts shared to keep the load
short), adds the MTP layer's strips (``OneShot.load_extra``) and its QSA step entry (``QsaStep.add_layer``: the strip, the norms, the rotation tile,
the thirteenth ring), and builds the thirteenth layer's QSA pieces at the four position classes, as ``LayerRoute.install`` does for the twelve:
the ring offsets, the weight store's tile, the argument counts and the buffers.  It checks the region's size against the hub range's, and that
the layer's strip is the kind of layer 47's.  What the mock cannot say: the launch's numbers, or the union program's kernel-config ring with
the thirteenth layer (the union's binaries are unchanged: nothing is added to them).

    PERSIST_MTP_LAUNCH=1 PERSIST_DEBUG_EXPERT_LAYERS=1 bin/offchip draft98 py -m ...persistent.mtp_launch_mock
"""

from __future__ import annotations

import sys
import time


def main() -> int:
    from models.demos.blackhole.qwen38_flash_next.persistent import bench, qstep, rows_served as rs
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.layer_route import op
    from models.demos.blackhole.qwen38_flash_next.persistent.layer import MTP_LAYER

    if not bench.MOCK:
        sys.exit("mtp_launch_mock is the mock's")
    if qstep.N_QSA != 13:
        sys.exit("PERSIST_MTP_LAUNCH=1 gives the region its thirteenth ring: set it before the process starts")
    bench.require_clone_ttnn()
    print(f"mtp_launch_mock: hub 2's region {qstep.QH['REGION']} bytes of the hub range's {osh.HUB_BYTES}; rings at {qstep.QH['RING']} + q x 4096, "
          f"the thirteenth at {qstep.QH['RING'] + 12 * 4096}", flush=True)
    if qstep.QH["REGION"] > osh.HUB_BYTES:
        print("mtp_launch_mock: FAIL the region does not fit the hub range", flush=True)
        return 4
    mesh = osh.open_mesh()
    try:
        t0 = time.time()
        src = rs.MockSource(mesh, 1088, 17, 48, 40)
        one, step = src.one, src.p1_step
        print(f"mtp_launch_mock: the stand-in of the served build for 48 layers built in {time.time() - t0:.0f} s; QSA layers {step.layers}", flush=True)
        t0 = time.time()
        one.load_extra(MTP_LAYER)
        q = step.add_layer(MTP_LAYER)
        print(f"mtp_launch_mock: layer {MTP_LAYER}'s strips and QSA entry in {time.time() - t0:.0f} s: ring slot {q}, kind {one.t[MTP_LAYER]['kind']} "
              f"(layer 47's {one.t[47]['kind']}), {len(step.layers)} QSA layers", flush=True)
        if one.t[MTP_LAYER]["kind"] != one.t[47]["kind"] or q != 12 or step.layers[-1] != MTP_LAYER:
            print("mtp_launch_mock: FAIL the layer is not a thirteenth QSA layer of layer 47's kind", flush=True)
            return 4
        i = op.ids()
        for position in (64, 65, 66, 67):
            parts = step.pieces(q, position, one.block, one.block, one.block, ids=i.attention, sem0=i.attention_sem0, ring=i.ring,
                                handoff=(i.handoff, *one.geo.ctrl_noc))
            print(f"mtp_launch_mock: pieces of the MTP layer at position class {position % 4} built: {len(parts.tensors)} tensors", flush=True)
        print("mtp_launch_mock: PASS", flush=True)
        return 0
    finally:
        osh.close_mesh(mesh)


if __name__ == "__main__":
    sys.exit(main())
