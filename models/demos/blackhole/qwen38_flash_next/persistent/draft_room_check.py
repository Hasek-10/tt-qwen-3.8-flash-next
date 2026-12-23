# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""What the mock can say about L1 room for the MTP layer's programs beside the served build (b1/ROWS_PROGRAM.md 5.16), before a chip run.

The mock opens with the chips' ``l1_small_size`` (``oneshot.open_mesh``), allocates L1 tensors with the chips' allocator (a stand-in of the
served build's OneShot and QSA step, ``rows_served.MockSource``, in the harness's order or the server's ``hub_reserve`` order), and validates
a program's circular buffers against the lowest L1 buffer when it is enqueued, as the chips do.  Its addresses are the chips' plus 256 (the
top of its L1 is 256 bytes higher: the stand-in's hub range is at 982,912, the chips' at 982,656).  What it runs of the MTP layer: the
embedding, the input mixer, the final mixer (eager: the fused one needs the chips' NoC map) and the LM head, with a stand-in for the
decoder layer (the layer's BF4 experts are keyed to the chips' DRAM bank order).  What it cannot say: the circular buffers of the layer's
own programs (the QSA decode, the GRs, the MoE), nor anything that depends on data (a mock device reads zeros), nor whether the chips
leave the same L1 buffers as the stand-in (the install's own temporaries, the CCL manager's semaphores): ``draft_room.DraftRoom.layout``
checks that on the chips before it frees anything.

    draft_room_check.py --layout default|server [--room] [--need] [--out DIR]
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import types
from pathlib import Path

import numpy as np

MOCK_TO_CHIPS = -256


def l1_text(rows) -> str:
    return ", ".join(f"{a}+{n}" for a, n in rows)


def run_flow(ops, rows: int = 5, prompt: int = 6):
    """The drafter's hooks over random roots: the prompt, a proposal of rows - 1 drafts, a round's alignment, a one-row round."""

    from models.demos.blackhole.qwen38_flash_next.persistent import mtp_drafts, rounds

    rng = np.random.default_rng(1)
    final = lambda: (rng.standard_normal(mtp_drafts.BRANCHES * mtp_drafts.HIDDEN) * 0.5).astype(np.float32)  # noqa: E731
    drafter = mtp_drafts.MtpDrafter(ops, rows)
    toks = [int(t) for t in rng.integers(1000, 5000, prompt)]
    drafter.start(toks, [final() for _ in toks], 1234)
    drafts = drafter.propose([1234], rows - 1)
    rec = rounds.RoundRecord("group", prompt, 1234, drafts, [0] * rows, 1, [5, 6])
    drafter.observe(rec, [types.SimpleNamespace(final=final()) for _ in range(rows)])
    drafter.propose([1234, 5, 6], rows - 1)
    drafter.close()


def draft_room_size() -> int:
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh

    return osh.HUB_BYTES


def clash(text: str) -> dict | None:
    m = re.search(r"static dataflow buffer region ends at (\d+)", text, re.I)
    lo = re.search(r"L1 buffer allocated at (\d+)", text, re.I)
    return {"cb_end": int(m.group(1)), "lowest": int(lo.group(1))} if m and lo else None


def need_search(mesh, ops_factory, top_hint: int | None = None) -> int:
    """The least address X such that the flow passes with an L1 wall over [X, top): the end of the circular buffers of the programs the
    mock can run.  A wall is a tensor of ``top - X`` bytes, which lands at the top of L1."""

    from models.demos.blackhole.qwen38_flash_next.persistent import bench, layer as fl

    geo = bench.geometry(mesh, fl.R)
    probe = fl.sharded_l1(mesh, [geo.ctrl], 4096)
    top = int(probe.buffer_address()) + 4096
    import ttnn

    ttnn.deallocate(probe)
    lo, hi = 24576, top - 4096  # lo: certainly too low (the L1 small region); hi: passes with a wall of 4096 bytes
    while hi - lo > 256:
        mid = (lo + hi) // 2 // 64 * 64
        wall = fl.sharded_l1(mesh, [geo.ctrl], top - mid)
        try:
            run_flow(ops_factory())
            hi = mid
        except RuntimeError as e:
            if clash(str(e)) is None:
                raise
            lo = mid
        finally:
            ttnn.deallocate(wall)
    return hi


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--layout", choices=("default", "server", "none"), default="default",
                    help="the stand-in's L1 order: the harness's, the server's (hub_reserve and hub_spare), or no persistent tensors")
    ap.add_argument("--room", action="store_true", help="the drafter's hooks run inside DraftRoom.freed")
    ap.add_argument("--need", action="store_true", help="search the end of the circular buffers of the programs the mock can run")
    ap.add_argument("--out", default="draft-room-check")
    a = ap.parse_args(argv)
    from models.demos.blackhole.qwen38_flash_next.persistent import bench, draft_room, mtp_drafts, mtp_smoke, rows_served as rs
    from models.demos.blackhole.qwen38_flash_next.persistent import oneshot as osh
    from models.demos.blackhole.qwen38_flash_next.persistent.serving import prefill

    if not bench.MOCK:
        sys.exit("draft_room_check is the mock's: the chips' L1 is read by DraftRoom.layout itself")
    bench.require_clone_ttnn()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mesh = osh.open_mesh()
    try:
        t0 = time.time()
        h, builder, model, components = mtp_smoke.build(mesh, out, 262144, stub_layer=True)
        print(f"draft_room_check: the model I/O and the MTP components built in {time.time() - t0:.0f} s; L1 buffers: {prefill.l1_map_text(mesh)}", flush=True)
        if a.layout == "server":
            prefill.prepare(builder)  # the CCL manager's semaphores first, as the server's install hook does
        src, room = None, None
        if a.layout != "none":
            reserve = {"hub_reserve": draft_room.RESERVE, "hub_spare": draft_room.SPARE} if a.layout == "server" else None
            src = rs.MockSource(mesh, 1088, 17, 4, 40, reserve=reserve)
            if a.layout == "server" and src.one.spare_t is not None:
                import ttnn

                ttnn.deallocate(src.one.spare_t)
                src.one.spare_t = None
            before = prefill.l1_map(mesh)
            print(f"draft_room_check: the stand-in's L1 buffers ({a.layout} order), mock addresses (the chips' are 256 lower): {l1_text(before)}", flush=True)
            print(f"draft_room_check: hub range {src.one.hub_t.buffer_address()} (chips {src.one.hub_t.buffer_address() + MOCK_TO_CHIPS}), "
                  f"activation tensor {src.one.act} (chips {src.one.act + MOCK_TO_CHIPS}), lowest buffer {before[0][0]} (chips {before[0][0] + MOCK_TO_CHIPS})", flush=True)
            room = draft_room.DraftRoom(draft_room.TtnnRoomOps(src.one, src.p1_step, mesh), log=lambda m: print(f"draft_room_check: {m}", flush=True))
            print(f"draft_room_check: DraftRoom.layout: {room.layout() or 'the hub range is the lowest L1 buffer'}", flush=True)
        if a.layout == "default":
            prefill.prepare(builder)  # the harness's probe step makes them after the launches' tensors
        ops = mtp_drafts.ChipMtp(model, components, h, room=room if a.room else None)
        try:
            run_flow(ops)
            print(f"draft_room_check: the MTP flow ran ({'inside' if a.room else 'without'} the room)", flush=True)
        except RuntimeError as e:
            c = clash(str(e))
            if c is None:
                raise
            print(f"draft_room_check: CLASH: circular buffers end at {c['cb_end']}, the lowest L1 buffer is at {c['lowest']} "
                  f"(chips {c['lowest'] + MOCK_TO_CHIPS}); the program's buffers would overlap by {c['cb_end'] - c['lowest']} bytes", flush=True)
            return 4
        if src is not None:
            after = prefill.l1_map(mesh)
            hub = (src.one.hub_t.buffer_address(), draft_room_size())
            new = sorted(set(after) - set(before))
            gone = sorted(set(before) - set(after))
            print(f"draft_room_check: after the flow the hub range is {'at ' + str(hub[0]) if hub in after else 'NOT in the L1 buffers'}; "
                  f"{len(new)} L1 buffers are new ({l1_text(new)}), {len(gone)} are gone ({l1_text(gone)})", flush=True)
            if hub not in after or gone or any(a < hub[0] + hub[1] for a, _ in new):
                print("draft_room_check: FAIL: a buffer is gone, or a new one lies in or below the hub range", flush=True)
                return 5
        if a.need:
            if a.layout != "none":
                sys.exit("--need runs without the stand-in (--layout none)")
            end = need_search(mesh, lambda: mtp_drafts.ChipMtp(model, components, h))
            print(f"draft_room_check: the programs the mock can run need L1 free to {end} bytes (chips {end + MOCK_TO_CHIPS})", flush=True)
        print("draft_room_check: done", flush=True)
        return 0
    finally:
        osh.close_mesh(mesh)


if __name__ == "__main__":
    sys.exit(main())
