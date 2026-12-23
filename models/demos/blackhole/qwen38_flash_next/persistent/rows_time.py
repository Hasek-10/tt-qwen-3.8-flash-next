# SPDX-License-Identifier: Apache-2.0
"""Measure verify replay at one real position before commit. Uploads and observation stay outside capture.

``verify`` times the whole verify body.  ``parts`` (rows_full.py --time-verify-parts) times the body's pieces as traced replays
of their own at the same position, then calls ``verify``:

  lead0+layer0        layer 0's lead launch, the copy of its q|k|v rows and its GDN launch, from the embedded rows
  ple                 the grouped PLE on layer 0's rows: the pack, production's rows chain and the R slices
  lead1+layer1        layer 1's lead launch, its q|k|v copy and its GDN launch, from the PLE's rows
  layers1-47          lead 1 and layers 1 to 47 (and -nocopy: the same without the 35 q|k|v copies)
  final               the pack of layer 47's rows, the grouped final mixer and the LM head
  layerG, layerH      one GDN layer alone: G before a GDN layer, H before a QSA layer (and -nocopy)
  layerQ              one QSA layer alone
  (verify)            the whole body, as --time-verify times it

Every piece but the single layers starts from DRAM tensors, so each of its replays computes the observed pass's values again,
and its outputs are compared with the observed pass after the replays.  A single layer takes its inputs from what the launch
before it left in L1 (the route hubs' residual and injection, the projection tile), and its own tail overwrites part of that.
So before a single layer is timed, layers 1 to l - 1 run again eagerly from the PLE's rows; the layer's first launch is then
compared with the observed pass, and its later launches run on what its own tail wrote (a launch's time does not depend on
the values, as full.py's --time-layers assumes too).  A single layer writes residual rows and prefix states of its own, never
the pending group's.  ``verify`` runs last: it runs the whole pass again from the embedded rows and compares every layer, the
hidden rows and the logits with the observed pass, which puts back every speculative row a single layer's replays wrote (the
QSA layer's K|V rows and raw keys, the hubs' L1) before the commit.  Nothing here advances the committed state.

After each single layer's replays one more launch runs with the hubs' stamp words cleared, and the route hubs' stamps are
printed as full.py's --time-layers prints the one-row hub's ("hub chip 0: step ... us to word ...")."""

import numpy as np


def verify(rows, tokens, position, expected, repeats):
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.persistent import hybrid, rows_outer

    # The observed pass set the device position and produced the reference outputs.
    # Replays overwrite the same speculative KV rows. Never advance the committed state.
    model, mesh = rows.src._model, rows.src.mesh
    ple = rows.ple_rows
    r = len(tokens)
    inputs = [rows.src.embed(t) for t in tokens]
    outputs = [[rows._zeros((1, 4, 1, 2560)) for _ in tokens] for _ in range(rows.n)]
    prefix = {l: rows.pending[1][l][0] for l in rows.gdn_layers}
    spare, gated = rows.sides[0].fresh_rows()
    ttnn.deallocate(spare)
    head = model.model_io.lm_head
    expected_logits = np.stack([x["logits"] for x in expected]).tobytes()
    expected_hidden = np.stack([x["hidden"] for x in expected]).tobytes()
    written = written_layers(rows)  # with skip_rout: the layers whose rows still reach DRAM in a replay (0 and 47)

    def body():
        # Preserve the convolution inputs through replay just as in the eager pass.
        qkv = []
        for l in range(rows.n):
            x = None
            if l == 0:
                x = inputs
            if l == 1 and hasattr(ple, "replay"):  # --outer-fused: the fused PLE's pass on the pending group's rows
                x = ple.replay(outputs[0])
            elif l == 1:
                injected = ple.module.inject_rows(rows_outer.pack(outputs[0]), ple.prepared, ple.state)
                x = [ttnn.slice(injected, (0, 0, i, 0), (1, 4, i + 1, 640), memory_config=ttnn.DRAM_MEMORY_CONFIG)
                     for i in range(r)]
                for t in x:
                    t.update_tensor_topology(injected.tensor_topology())
                ttnn.deallocate(injected)
            if l in prefix:
                _, (_, saved) = rows._gdn(l, x, position, "verify")
                qkv.append(saved)
            else:
                rows._qsa(l, position, "verify")
        packed = rows_outer.pack(outputs[-1])
        mixer = getattr(rows, "mixer_rows", None)  # --outer-fused: the mixer on P_1's fused programs
        hidden = mixer(packed) if mixer is not None else model.final_mixer.rows(packed, flat_views=True)
        logits = head(hidden)
        return hidden, logits, qkv

    def download(result):
        hidden, logits, _ = result
        full = head.gather_full_logits(logits)
        raw = ttnn.to_torch(ttnn.get_device_tensors(full)[0]).float().numpy()
        ttnn.deallocate(full)
        if raw.tobytes() != expected_logits or rows.src._h.download_sharded(hidden).numpy().tobytes() != expected_hidden:
            raise RuntimeError(f"verify differs from observed hidden or logits at {position}")
        for l in written:
            for i, t in enumerate(outputs[l]):
                if rows.src.download(t).tobytes() != expected[i]["layers"][l].tobytes():
                    raise RuntimeError(f"verify differs at {position + i}, layer {l}")
        return raw

    rows.replay_buffers = (outputs, prefix, gated)
    rows.replay_skip_rout = len(written) < rows.n
    try:
        samples, same = hybrid.traced(mesh, body, repeats, download)
        if not same:
            raise RuntimeError("replay logits differ")
        print(f"VERIFY56 rows={r} position={position} residue={position % 4} repeats={repeats} "
              f"median_us={np.median(samples):.2f} samples={samples} exact", flush=True)
        return float(np.median(samples))
    finally:
        rows.replay_buffers = None
        rows.replay_skip_rout = False
        for t in inputs + [gated] + [t for group in outputs for t in group]:
            ttnn.deallocate(t)


def written_layers(rows) -> list[int]:
    """The layers whose rows' residuals a timer's replay writes to DRAM, and so compares: all of them, or with the rows
    program's skip_rout (rows_served.probe_args) those without a tail (0 and 47); the hidden rows and the logits are compared
    either way, and they come from every layer."""

    from models.demos.blackhole.qwen38_flash_next.persistent.rows_served import KINDS

    skip = bool(getattr(getattr(rows, "a", None), "skip_rout", False))
    return [l for l in range(rows.n) if not (skip and KINDS[l][0])]


def head_lines(rows, l: int, mhz: list) -> list[str]:
    """After one launch of GDN layer ``l`` in the head stamps build (rows_served.probe_args' head_stamps): the head cores'
    stamps over every chip and core, the median and the slowest core's: their reader's start and their hubs' signal after hub
    0's start (the hub's wait for the handoffs ends with the last signal), every stamped event from a core's reader start,
    and the pack thread's phases (head_rows.stamp_names and stamp_phases)."""

    hr, tt, rig, rpq, R = rows.head_rows, rows.ttnn, rows.rig, rows.rpq, rows.R
    raw = [np.asarray(tt.to_torch(s), dtype=np.int64).reshape(-1, hr.STAMP_RISCS, hr.STAMP_WORDS) & 0xFFFFFFFF
           for s in tt.get_device_tensors(rows.head_stamps_t)]
    at, phases, start, end = {}, {}, [], []
    by_chip = []  # a chip's (core index in the stamp tensor, its gated norm phase, its hubs' signal after hub 0's start)
    for c, d in enumerate(rig.geo.device_ids):
        by_chip.append([])
        hub = int(rpq.words(rig, d, rig.geo.noc[rig.pl.hubs[0]], rig.base + rpq.REBASED["STAMP_OFF"], STAMP_WORDS)[31])
        for words in raw[c]:
            st = hr.stamp_phases(words, R, mhz[c])
            for k, v in st["at"].items():
                at.setdefault(k, []).append(v)
            for k, v in st["phases"].items():
                phases.setdefault(k, []).append(v)
            for word, into in ((words[0, 0], start), (words[1, hr.STAMP_END], end)):
                if int(word):
                    into.append(_signed(int(word) - hub) / mhz[c])
            if int(words[1, hr.STAMP_END]) and "gated norm" in st["phases"]:
                by_chip[c].append((len(by_chip[c]), st["phases"]["gated norm"], _signed(int(words[1, hr.STAMP_END]) - hub) / mhz[c]))
    both = lambda v, worst=max: f"{float(np.median(v)):.1f} ({worst(v):.1f})" if v else "none"  # noqa: E731
    head = f"{TAG} heads rows={R} layer={l}"
    return ([f"{head} us after hub 0's start, median (latest core): reader start {both(start)}, hubs signalled {both(end)}; "
            f"{len(start)} cores stamped",
            f"{head} us from a core's reader start, median (slowest core): "
            + ", ".join(f"{k} {both(v)}" for k, v in sorted(at.items(), key=lambda kv: float(np.median(kv[1])))),
            f"{head} the pack thread's phases, us, median (slowest core): " + ", ".join(f"{k} {both(v)}" for k, v in phases.items())]
            + [f"{head} gated norm by chip {c}: {len(v)} cores, median {float(np.median([x[1] for x in v])):.1f}, "
               f"sorted {' '.join(f'{x[1]:.1f}' for x in sorted(v, key=lambda x: x[1]))}; the six slowest (index: phase, signal) "
               + ", ".join(f"{x[0]}: {x[1]:.1f}, {x[2]:.1f}" for x in sorted(v, key=lambda x: -x[1])[:6])
               for c, v in enumerate(by_chip) if v])


TAG = "PARTS78"
PART_LAYERS = (25, 26, 27)  # the single layers timed by default: a GDN layer before a GDN layer, one before a QSA layer, a QSA layer
STEP_STAMPS = 29  # a route hub's step stamps (words 0 .. 28); 29: the reads hold, 30: the handoffs' arrival, 31: the hub's start
STAMP_WORDS = 32  # layer.STAMP_WORDS


def parse_layers(text) -> tuple[int, int, int]:
    """``--time-verify-layers G,H,Q``: a GDN layer before a GDN layer (4k or 4k + 1, from 4: layers 0 and 1 lead and are timed
    with their lead launches), a GDN layer before a QSA layer (4k + 2) and a QSA layer (4k + 3)."""

    from models.demos.blackhole.qwen38_flash_next.persistent.rows_served import LAYERS, is_qsa

    try:
        g, h, q = (int(v) for v in str(text).split(","))
    except ValueError:
        raise ValueError(f"--time-verify-layers {text!r}: three layers, G,H,Q") from None
    if not (4 <= g < LAYERS - 1 and not is_qsa(g) and not is_qsa(g + 1)):
        raise ValueError(f"--time-verify-layers: layer {g} is not a GDN layer before a GDN layer (4k or 4k + 1, from 4)")
    if not (2 <= h < LAYERS - 1 and not is_qsa(h) and is_qsa(h + 1)):
        raise ValueError(f"--time-verify-layers: layer {h} is not a GDN layer before a QSA layer (4k + 2)")
    if not (0 <= q < LAYERS and is_qsa(q)):
        raise ValueError(f"--time-verify-layers: layer {q} is not a QSA layer (4k + 3)")
    return g, h, q


def layer_counts(n: int = 48) -> tuple[int, int, int]:
    """Layers 2 to n - 1 by the kind ``parse_layers`` names: GDN before GDN, GDN before QSA (or last), QSA."""

    from models.demos.blackhole.qwen38_flash_next.persistent.rows_served import is_qsa

    gdn = [l for l in range(2, n) if not is_qsa(l)]
    before_qsa = [l for l in gdn if l + 1 >= n or is_qsa(l + 1)]
    return len(gdn) - len(before_qsa), len(before_qsa), sum(is_qsa(l) for l in range(2, n))


def _signed(v) -> int:
    return ((int(v) + (1 << 31)) % (1 << 32)) - (1 << 31)


def _last(w) -> int:
    set_ = np.nonzero(np.asarray(w[:STEP_STAMPS]))[0]
    return int(set_.max()) if set_.size else 0


def stamp_view(ws: list, mhz: float) -> dict:
    """One chip's route hubs' stamp words after a GDN or lead launch at R rows (``ws[r]``: hub r's 32 words; ``mhz``: the
    chip's wall clock), in us as gdn_rows_launch_probe's launch_view reads them: from hub 0's start (word 31) to the heads'
    handoffs (word 30; None when not stamped) and to their reads (word 29); hub 0's step (word 0 to its last step stamp, and
    that word's index); every hub's last step stamp and the latest of them (the launch); ``t0``: hub 0's start, in cycles."""

    w = ws[0]
    t0 = int(w[31])
    rel = lambda v: _signed(int(v) - t0) / mhz  # noqa: E731
    n = _last(w)
    ends = [rel(x[_last(x)]) for x in ws]
    return {"t0": t0, "wait": rel(w[30]) if int(w[30]) else None, "reads": rel(w[29]) if int(w[29]) else None, "start": rel(w[0]),
            "step": _signed(int(w[n]) - int(w[0])) / mhz, "word": n, "ends": ends, "launch": max(ends)}


def _us(v) -> str:
    return "none" if v is None else f"{v:.1f}"


def hub_lines(rows, l: int, mhz: list) -> list[str]:
    """After one launch of layer ``l`` at R rows with the stamps cleared before it: the hubs' stamps, a line a kind of fact.
    A GDN layer: chip 0's ``stamp_view`` and every chip's launch; with P_1's restore compiled in, hub 0's restore.  A QSA
    layer: rows_program_qsa_probe's rows_view on chip 0 (from hub 2's start) and every chip's launch."""

    from models.demos.blackhole.qwen38_flash_next.persistent.rows_served import is_qsa

    rig, rpq = rows.rig, rows.rpq
    p1 = bool(rows.a.qsa_build.p1)
    head = f"{TAG} hubs rows={rows.R} layer={l}"
    if is_qsa(l):
        v = rpq.rows_view(rig, mhz, p1=p1)
        out = [f"{head} kind=QSA chip 0, us from hub 2's start: attention {v['attention'][0]:.1f}; each route hub's handoff "
               f"{[round(x, 1) for x in v['handoff'][0]]}, step start {[round(x, 1) for x in v['step'][0]]}, end "
               f"{[round(x, 1) for x in v['end'][0]]}; launch {v['launch'][0]:.1f}; chips' launches {[round(x, 1) for x in v['launch']]}"]
        if p1:
            out.append(f"{head} kind=QSA chip 0, P_1's restore: hub 0 {v['p1_hub'][0][0]:.1f} to {v['p1_hub'][0][1]:.1f}, the streamers' "
                       f"latest end {v['p1_stream'][0][0]:.1f} (the longest {v['p1_stream'][0][1]:.2f}); the launch's last write "
                       f"{v['done'][0]:.1f}")
        return out
    at = rig.base + rpq.REBASED["STAMP_OFF"]
    views = [stamp_view([rpq.words(rig, d, rig.geo.noc[h], at, STAMP_WORDS) for h in rig.pl.hubs], mhz[c])
             for c, d in enumerate(rig.geo.device_ids)]
    v = views[0]
    out = [f"{head} kind=GDN hub chip 0: step {v['step']:.1f} us to word {v['word']}, handoffs {_us(v['wait'])} us after its start "
           f"(the heads' reads {_us(v['reads'])}), then {_us(None if v['wait'] is None else v['start'] - v['wait'])} us to the step's "
           f"start; each hub's end {[round(x, 1) for x in v['ends']]} and the launch {v['launch']:.1f} us from hub 0's start; chips' "
           f"launches {[round(x['launch'], 1) for x in views]}"]
    if p1:
        d = rig.geo.device_ids[0]
        h = rpq.words(rig, d, rig.geo.ctrl_noc, rig.base + rpq.runion.p1_hub_stamps(rpq.REBASED["STAMP_OFF"]), 2)
        a, b = (_signed(int(x) - v["t0"]) / mhz[0] for x in h)
        out.append(f"{head} kind=GDN chip 0, P_1's restore: hub 0 {a:.1f} to {b:.1f} us from its start ({b - a:.2f}), "
                   f"{b - v['launch']:+.2f} past the last hub's end")
    return out


def parts(rows, tokens, position, expected, repeats, layers=PART_LAYERS, traced=None, whole=None, log=None):
    """The verify body's pieces as traced replays of their own (the module's doc), then the whole body (``whole``: ``verify``).
    ``rows``: the ServedRows whose group at ``position`` over ``tokens`` has just run and is pending; ``expected``: that pass's
    rows.  -> {piece: median us a replay}."""

    from models.demos.blackhole.qwen38_flash_next.persistent import rows_outer
    from models.demos.blackhole.qwen38_flash_next.persistent.rows_served import LAYERS, LEADS, is_qsa

    if traced is None:
        from models.demos.blackhole.qwen38_flash_next.persistent import hybrid

        traced = hybrid.traced
    whole = verify if whole is None else whole
    log = (lambda line: print(line, flush=True)) if log is None else log
    tt, src, mesh = rows.ttnn, rows.src, rows.src.mesh
    model, ple = src._model, rows.ple_rows
    r, n = len(tokens), rows.n
    g1, g2, q = layers
    if n != LAYERS or ple is None:
        raise ValueError("the verify body's parts need all 48 layers and the grouped PLE (--outer both)")
    if rows.pending is None or rows.pending[0] != position or rows.replay_buffers is not None:
        raise RuntimeError(f"the parts are timed on the pending group at {position}, before its commit")
    head = model.model_io.lm_head
    expected_logits = np.stack([x["logits"] for x in expected]).tobytes()
    expected_hidden = np.stack([x["hidden"] for x in expected]).tobytes()
    inputs = [src.embed(t) for t in tokens]
    outputs = [[rows._zeros((1, 4, 1, 2560)) for _ in tokens] for _ in range(n)]
    # the pending group's own prefix states: only passes that compute the observed values again write them
    prefix = {l: rows.pending[1][l][0] for l in rows.gdn_layers}
    spare, gated = rows.sides[0].fresh_rows()
    tt.deallocate(spare)
    kept = (outputs, prefix, gated)
    held = [*inputs, gated, *(t for group in outputs for t in group)]
    us, mhz = {}, []
    tag = f"{TAG} rows={r} position={position}"
    written = set(written_layers(rows))  # with skip_rout the chains' replays write, and compare, layers 0 and 47 alone
    skip = len(written) < n

    def timed(name, body, download, note):
        samples, same = traced(mesh, body, repeats, download)
        if not same:
            raise RuntimeError(f"{name}: the trace's last output differs from the untraced run's")
        us[name] = float(np.median(samples))
        log(f"{tag} part={name} repeats={repeats} median_us={us[name]:.2f} samples={[round(float(s), 2) for s in samples]} {note}")

    def differs(l, tensors):
        return [i for i, t in enumerate(tensors) if src.download(t).tobytes() != expected[i]["layers"][l].tobytes()]

    def exact(name, ls):
        def download(_):
            for l in (l for l in ls if l in written):
                bad = differs(l, outputs[l])
                if bad:
                    raise RuntimeError(f"{name}: layer {l} differs from the observed pass at {[position + i for i in bad]}")
            return np.zeros(1, np.uint8)  # the comparison above is the check, before and after the replays

        return download

    def layer(l, x=None):
        if is_qsa(l):
            rows._qsa(l, position, TAG)
        else:
            rows._gdn(l, x if l in LEADS else None, position, TAG)  # a replay's q|k|v copy stays with its trace, as verify's does

    def inject():  # verify's: the grouped PLE on layer 0's rows, then a row a slice
        if hasattr(ple, "replay"):  # --outer-fused: the fused PLE's pass on the pending group's rows
            return ple.replay(outputs[0])
        injected = ple.module.inject_rows(rows_outer.pack(outputs[0]), ple.prepared, ple.state)
        x = [tt.slice(injected, (0, 0, i, 0), (1, 4, i + 1, 640), memory_config=tt.DRAM_MEMORY_CONFIG) for i in range(r)]
        for t in x:
            t.update_tensor_topology(injected.tensor_topology())
        tt.deallocate(injected)
        return x

    def chain(x, first, stop):
        for l in range(first, stop):
            layer(l, x)

    def final():  # verify's
        mixer = getattr(rows, "mixer_rows", None)  # --outer-fused: the mixer on P_1's fused programs
        packed = rows_outer.pack(outputs[-1])
        hidden = mixer(packed) if mixer is not None else model.final_mixer.rows(packed, flat_views=True)
        return hidden, head(hidden)

    def final_download(result):
        hidden, logits = result
        full = head.gather_full_logits(logits)
        raw = tt.to_torch(tt.get_device_tensors(full)[0]).float().numpy()
        tt.deallocate(full)
        if raw.tobytes() != expected_logits or src._h.download_sharded(hidden).numpy().tobytes() != expected_hidden:
            raise RuntimeError(f"final: the hidden rows or the logits differ from the observed pass at {position}")
        return raw

    def stamps(l):
        if rows.bench.MOCK:
            return
        tt.synchronize_device(mesh)
        rows.rpq.clear_stamps(rows.rig, rows.rig.pl.hubs, rows.rpq.REBASED["STAMP_OFF"])
        copy, rows.replay_qkv = rows.replay_qkv, False
        try:
            layer(l)
        finally:
            rows.replay_qkv = copy
        tt.synchronize_device(mesh)
        try:  # a report only
            if not mhz:
                mhz.extend(rows.bench.wall_clock_mhz(d, *rows.rig.geo.ctrl_noc) for d in rows.rig.geo.device_ids)
            for line in hub_lines(rows, l, mhz):
                log(line)
            if not is_qsa(l) and getattr(rows, "head_stamps_t", None) is not None:
                for line in head_lines(rows, l, mhz):
                    log(line)
        except Exception as error:  # noqa: BLE001
            log(f"{TAG} hubs rows={r} layer={l}: the stamps could not be read: {error!r}")

    def alone(x, l, copy):
        name = f"layer{l}" + ("" if copy else "-nocopy")
        rows.replay_buffers, rows.replay_qkv = kept, False
        chain(x, 1, l)  # eagerly, with the observed values: the hubs, the projection tile and the QSA input rows are layer l - 1's
        scratch = [rows._zeros((1, 4, 1, 2560)) for _ in tokens]
        own = None if is_qsa(l) else rows.sides[l].state(r)
        # with the launches' own q|k|v (probe_args' launch_qkv) the layer writes those rows too: a tensor of its own for them
        qkv = rows._zeros((1, 1, 32, 4 * 2560)) if own is not None and getattr(rows, "launch_qkv", False) else None
        held.extend(t for t in (*scratch, own, qkv) if t is not None)
        rows.replay_buffers, rows.replay_qkv = ({l: scratch}, {l: own}, gated, {l: qkv}), copy
        rows.replay_skip_rout = False  # a single layer writes its rows: its first launch is compared
        seen = []

        def download(_):
            if not seen:  # the first launch ran on layer l - 1's outputs: the observed pass's rows
                bad = differs(l, scratch)
                if bad:
                    raise RuntimeError(f"{name}: the first launch differs from the observed pass at {[position + i for i in bad]}")
            seen.append(True)
            return np.zeros(1, np.uint8)

        try:
            timed(name, lambda: layer(l), download, "first launch exact, the later ones on their own tail's outputs")
            if copy:
                stamps(l)
        finally:
            rows.replay_buffers, rows.replay_qkv, rows.replay_skip_rout = kept, True, skip

    rows.replay_buffers, rows.replay_keep_rins, rows.replay_skip_rout = kept, True, skip
    if skip:
        log(f"{tag} skip_rout: the chains' replays write no DRAM copy of layers 1 to {n - 2}'s residuals and compare layers "
            f"{sorted(written)}; the single layers write theirs")
    try:
        timed("lead0+layer0", lambda: layer(0, inputs), exact("lead0+layer0", [0]), "exact")
        x = inject()  # layer 1's input rows, kept for every piece that starts at lead 1
        held.extend(x)
        want = np.concatenate([src.download(t) for t in x]).tobytes()

        def ple_download(xs):
            got = np.concatenate([src.download(t) for t in xs])
            if got.tobytes() != want:
                raise RuntimeError(f"ple: the injected rows differ from the eager ones at {position}")
            return got

        timed("ple", inject, ple_download, "equal to the eager rows")
        timed("lead1+layer1", lambda: layer(1, x), exact("lead1+layer1", [1]), "exact")
        timed("layers1-47", lambda: chain(x, 1, n), exact("layers1-47", range(1, n)), "exact")
        rows.replay_qkv = False
        timed("layers1-47-nocopy", lambda: chain(x, 1, n), exact("layers1-47-nocopy", range(1, n)), "exact")
        rows.replay_qkv = True
        timed("final", final, final_download, "exact")
        for l in (g1, g2):
            alone(x, l, True)
            alone(x, l, False)
        alone(x, q, True)
    finally:
        rows.replay_buffers, rows.replay_qkv, rows.replay_keep_rins, rows.replay_skip_rout = None, True, False, False
        for t in held:
            tt.deallocate(t)
    # last: the whole pass again from the embedded rows, every layer, the hidden rows and the logits against the observed pass
    us["whole"] = whole(rows, tokens, position, expected, repeats)
    for line in summary(us, layers, n):
        log(f"{tag} {line}")
    return us


def summary(us: dict, layers, n: int = 48) -> list[str]:
    """The pieces against the whole body and against each other, a line a comparison (us a replay)."""

    g1, g2, q = layers
    out = []
    pieces = us["lead0+layer0"] + us["ple"] + us["layers1-47"] + us["final"]
    if us.get("whole") is not None:
        out.append(f"summary whole_us={us['whole']:.2f} pieces_us={pieces:.2f} (lead0+layer0 + ple + layers1-47 + final) "
                   f"whole_minus_pieces_us={us['whole'] - pieces:+.2f}")
    gg, gq, nq = layer_counts(n)
    single = us["lead1+layer1"] + gg * us[f"layer{g1}"] + gq * us[f"layer{g2}"] + nq * us[f"layer{q}"]
    out.append(f"summary layers1-47_us={us['layers1-47']:.2f} from_single_layers_us={single:.2f} (lead1+layer1 + {gg} x layer {g1} + "
               f"{gq} x layer {g2} + {nq} x layer {q}) chain_minus_single_us={us['layers1-47'] - single:+.2f}")
    copies = gg + gq + 1  # the GDN layers of 1 .. n - 1
    saved = us["layers1-47"] - us["layers1-47-nocopy"]
    out.append(f"summary qkv_copy_us={saved:.2f} over {copies} GDN layers ({saved / copies:.2f} a layer); alone: layer {g1} "
               f"{us[f'layer{g1}'] - us[f'layer{g1}-nocopy']:+.2f}, layer {g2} {us[f'layer{g2}'] - us[f'layer{g2}-nocopy']:+.2f}")
    return out
