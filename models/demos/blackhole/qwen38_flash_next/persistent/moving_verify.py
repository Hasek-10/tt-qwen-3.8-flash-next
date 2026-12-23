# SPDX-License-Identifier: Apache-2.0
"""Two fixed-address verify traces per convolution phase. Optional GDN commit replay. PLE and QSA commits stay outside capture."""
import os
import sys
import time
import traceback


def phase(position, rows, step):
    if step.position_source != "device" or not step._own_position:
        raise RuntimeError("moving verify requires the harness's device position scalar")
    if position < 0 or rows not in (2, 3, 5):
        raise ValueError((position, rows))
    return position % 4


class MovingVerify:
    def __init__(self, rows):
        self.rows = rows
        self.traces = {}
        self.inputs = {}
        self.outputs = None
        self.layout = None

    def close(self):
        r = self.rows
        r.ttnn.synchronize_device(r.src.mesh)
        for trace, _ in self.traces.values():
            r.ttnn.release_trace(r.src.mesh, trace)
        self.traces.clear()

    def _feed(self, first, tensors):
        from models.demos.blackhole.qwen38_flash_next.persistent.rows_served import copy_into

        if first not in self.inputs:
            self.inputs[first] = [self.rows._zeros((1, 4, 1, 2560)) for _ in tensors]
        for source, target in zip(tensors, self.inputs[first], strict=True):
            copy_into(source, target, "moving verify input")

    def _segment(self, first, stop, position, residue):
        r = self.rows
        mesh, tt = r.src.mesh, r.ttnn
        key = (first, residue)

        def body():
            saved = {}
            for layer in range(first, stop):
                if layer in self.prefix:
                    _, saved[layer] = r._gdn(layer, self.inputs.get(layer), position, "moving")
                else:
                    r._qsa(layer, position, "moving")
            return saved

        if key not in self.traces:
            # Warm each program, checking the actual L1 allocation before capture.
            r.trace_warm = True
            try:
                warm = body()
                tt.synchronize_device(mesh)
                for _, qkv in warm.values():
                    if not getattr(r, "launch_qkv", False):  # with it the q|k|v tensors are the layers' own, kept
                        tt.deallocate(qkv)
            finally:
                r.trace_warm = False
            try:
                trace = tt.begin_trace_capture(mesh, cq_id=0)
                saved = body()
                tt.end_trace_capture(mesh, trace, cq_id=0)
            except BaseException:
                # As in hybrid.traced, closing a partially captured mesh can hang.
                traceback.print_exc()
                sys.stderr.flush()
                os._exit(3)
            self.traces[key] = trace, saved
        trace, saved = self.traces[key]
        r._guard_trace_boundary()
        r.pp.qrp.guarded(mesh, lambda: tt.execute_trace(mesh, trace, cq_id=0, blocking=False),
                         r.a.timeout, f"moving layers {first}..{stop-1} at {position}", lambda: r.rpq.post_mortem(r.rig))
        return saved

    def commit_gdn(self, position, pending, accepted):
        """Replay 36 picks and 36 conv updates. Only the scalar contents change between hits."""
        from models.demos.blackhole.qwen38_flash_next.persistent.rows_served import conv_slot

        r = self.rows
        writes = []
        for layer in r.gdn_layers:
            prefix, qkv = pending[layer]
            slots = [r.conv[layer][conv_slot(position + i)] for i in range(r.R)]
            writes.append((prefix, qkv, r.recurrent[layer], *slots))

        def issue():
            from models.demos.blackhole.qwen38_flash_next.persistent import round_accept
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_scan

            for prefix, qkv, state, *slots in writes:
                topology = state.tensor_topology()
                try:
                    gdn_rows_scan.run_pick(accepted, prefix, state)
                finally:
                    state.update_tensor_topology(topology)
                round_accept.conv_commit(accepted, qkv, slots, launch_width=r.pp.QKV)

        addresses = (accepted.buffer_address(), *(t.buffer_address() for layer in writes for t in layer))
        self._commit_trace(conv_slot(position), addresses, issue)
        r.pick["layers"] += len(writes)
        r.convc["layers"] += len(writes)

    def _commit_trace(self, slot, addresses, issue):
        r = self.rows
        mesh, tt = r.src.mesh, r.ttnn
        key = ("commit", slot)
        if key not in self.traces:
            # Both programs overwrite from independent sources. Repeating this group is idempotent.
            issue()
            tt.synchronize_device(mesh)
            try:
                trace = tt.begin_trace_capture(mesh, cq_id=0)
                issue()
                tt.end_trace_capture(mesh, trace, cq_id=0)
            except BaseException:
                traceback.print_exc()
                sys.stderr.flush()
                os._exit(3)  # as in _segment, never close a partially captured mesh
            self.traces[key] = trace, addresses
        trace, saved = self.traces[key]
        if addresses != saved:
            raise RuntimeError(f"GDN commit address drift for conv slot {slot}")
        r.pp.qrp.guarded(mesh, lambda: tt.execute_trace(mesh, trace, cq_id=0, blocking=False),
                         r.a.timeout, f"GDN commit slot {slot}", lambda: r.rpq.post_mortem(r.rig))

    def group(self, tokens, position):
        r = self.rows
        step, tt = r.rig.step, r.ttnn
        residue = phase(position, r.R, step)
        r.rig.rows._check(r.R, position)
        start = time.perf_counter()
        hit = self.last_hit = (1, residue) in self.traces and (0, residue) in self.traces
        if self.outputs is None:
            self.outputs = [[r._zeros((1, 4, 1, 2560)) for _ in tokens] for _ in range(r.n)]
            self.prefix = {l: r.sides[l].state(r.R) for l in r.gdn_layers}
        # DRAM buffers persist. Reacquire the L1 tile after every switch from the drafter.
        gated = r.rig.extra["moving_gate"]
        try:
            live = {**r.held(), "hub": r.rig.hub_t, "gated": gated, "position": step.position_tensor}
            layout = {k: v.buffer_address() for k, v in live.items()}
            if self.layout is not None and layout != self.layout:
                raise RuntimeError(f"moving verify address drift: {[(k, self.layout.get(k), layout[k]) for k in layout if layout[k] != self.layout.get(k)]}")
            self.layout = layout
            r.replay_buffers = self.outputs, self.prefix, gated
            self._feed(0, [r.src.embed(t) for t in tokens])
            pending = self._segment(0, 1, position, residue).copy()
            injected = r.ple_rows.inject(self.outputs[0], tokens, keep=True)
            self._feed(1, injected)
            # The first capture writes P through QsaStep.pieces. Replays must refresh it explicitly.
            if hit:
                step.write_position(position)
            pending.update(self._segment(1, r.n, position, residue))
        finally:
            r.replay_buffers = None
        result = r.final_rows(r.src, self.outputs[-1])
        r.pending = position, pending
        print(f"moving: p={position} phase={residue} hit={int(hit)} ms={(time.perf_counter()-start)*1000:.3f}", flush=True)
        return result
