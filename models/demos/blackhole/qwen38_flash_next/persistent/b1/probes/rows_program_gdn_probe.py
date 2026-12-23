"""Stage S5.1's chip probe (b1/ROWS_PROGRAM.md 5.1): one GDN layer's launch at R rows as the rows program P_R builds it, against
R one-row launches in sequence, bit for bit, and timed against gdn_rows' own launch in one process.

This is gdn_rows_launch_probe.py (its inputs, references, checks, mock report, --time and --alternate) with the R-row launch's
streamers as P_R's (rows_program/union.py): the union streamer kernel (the QSA rows block compiled in and idle, then the route at
R rows), the QSA block's buffers beside the route's at the union's ids, and the route's parts at layer_route's ids.  The rest of
the launch is gdn_rows' with the rows program's options, which the command line names as gdn_rows_launch_probe's do.  The S5.1
form of P_R is

    --head rows --split 4 --fused-carry --lean-gates --sender-gates --ring-history --row-tile --reduce x4,w2,turn,h1
    --union-ids --split-links --v-hub

with no helpers (the GDN launch at rows has none: plan.STUBS HELPERS_AT_ROWS).  The command line's R-row launch is always the
union form; in --builds the token ``union`` makes a build the union form (it needs ``ids`` and ``tile``), and a build without it
is gdn_rows' own launch, so --alternate times the union against gdn_rows' kept build and the options build in the same process:

    --alternate 10 --builds s4+fused+lean+sender+tile+x4+w2+turn+h1,s4+fused+lean+sender+ring+tile+x4+w2+turn+h1+ids+links+vhub,
                            s4+fused+lean+sender+ring+tile+x4+w2+turn+h1+ids+links+vhub+union

Every launch is checked as gdn_rows_launch_probe checks it: each row's residual out, block, gated row and prefix state slot
against the one-row launches', rows R..31 of the gated tile zero, the state read untouched.  On the mock cluster it builds and
allocates every build and reports the code and the L1 for buffers a core kind (the union streamer's own kernel among them), and
checks the union build's streamer buffers against the union's ids and sizes (union.check_streamer_cbs).

The union streamer and the route hubs are built as P_R builds them for every launch kind, so a GDN launch runs the QSA launch's
binaries: --qsa-form gives the QSA block's switches compiled into the union kernel (base, or kept: the QSA lane's kept form,
deep, agg, the heads in one tile and the streamers' cuts word; default kept), and with ROUTE_REDUCE's one P_1's restore is on
(the streamers' restore word and the route hubs' ROUTE_P1_RESTORE, b1/ROWS_PROGRAM.md 3.3) unless --no-p1-restore.

usage: rows_program_gdn_probe.py [gdn_rows_launch_probe.py's options] [--qsa-form kept|base] [--no-p1-restore]
Exit 0 all equal, 4 a difference, 3 a launch that did not come back (reset the board)."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from typing import NamedTuple

sys.path[0:0] = [v for v in os.environ.get("PYTHONPATH", "").split(":") if v]
import ttnn  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import bench  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent import qstep  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1 import route_reduce  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.qsa_rows import op as qr  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import plan  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.fused_ops.rows_program import union  # noqa: E402
from models.demos.blackhole.qwen38_flash_next.persistent.b1.probes import gdn_rows_launch_probe as glp  # noqa: E402


class Opts(NamedTuple):
    """gdn_rows_launch_probe's rows-program options (every field of its Opts), and ``union``: the streamers as P_R's
    (rows_program/union.py)."""

    ids: bool = False
    links: bool = False
    vhub: bool = False
    rebase: bool = False
    fine: bool = False
    rect: bool = False
    union: bool = False

    def label(self) -> str:
        on = [n for n, v in (("union CB ids", self.ids), ("split links", self.links), ("V in the hub range", self.vhub),
                             ("rebased hub layout", self.rebase), ("finer hub stamps", self.fine), ("one multicast rectangle", self.rect),
                             ("P_R's union streamer", self.union)) if v]
        return ", ".join(on) or "no rows-program options"


# --qsa-form: the QSA block's switches compiled into the union kernel, as the QSA launch of that form builds it (qsa_launch)
KEPT_CUTS = qr.CUTS & ~(qr.CUT_TTRACE | qr.CUT_SERIAL)  # the QSA lane's kept form, 1:1:1:1:1:4095: every cut but the diagnostics
QSA_FORMS = {"base": dict(deep=False, agg=False, qsa_row_tile=False, heads=False, scuts=0),
             "kept": dict(deep=True, agg=True, qsa_row_tile=True, heads=True, scuts=KEPT_CUTS & qr.STREAM_CUTS)}
QSA_FORM, P1_RESTORE = "kept", True


class Probe(glp.Probe):
    """gdn_rows_launch_probe's Probe whose R-row launch builds P_R's streamers when its options say ``union`` (the command
    line's always does)."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.opts = Opts(**{**self.opts._asdict(), "union": True})
        self.union_reports = []  # (build options, the streamer buffers' problems) a union launch built
        if not bench.MOCK and self.pr.fab is not None:
            # the fabric core's handoff counts, done word and descriptors (route_rows RF_*) from zero, once, as a pass's start: they
            # cross a launch, and another process's L1 (a one-row QSA launch's S at its own range base) may be there
            rf = plan.RF
            for d in self.geo.device_ids:
                ttnn.cluster.write_to_core(d, *self.geo.noc[self.pr.fab], self.one.hub + rf["RF_BASE"], bytes(rf["RF_SLOTS"] - rf["RF_BASE"]))

    @contextmanager
    def _route_ids(self):
        """OneShot.pieces at the union's route ids while the R-row launch's parts are built."""

        one = self.one
        plain = type(one).pieces
        one.pieces = lambda *a, **k: plain(one, *a, **{**k, "ids": union.ROUTE_IDS})
        try:
            yield
        finally:
            del one.pieces

    def rows_launch(self, projected, history, recurrent, prefix, out, routes, report=None, form=None, tile8=None, reduce=None, opts=None):
        opts = self.opts if opts is None else opts
        if not getattr(opts, "union", False):
            return super().rows_launch(projected, history, recurrent, prefix, out, routes, report=report, form=form, tile8=tile8,
                                       reduce=reduce, opts=opts)
        tile8 = self.tile8 if tile8 is None else tile8
        if not (opts.ids and tile8):
            raise ValueError("P_R's union streamer takes the union's CB ids and the rows in one tile (--union-ids --row-tile; ids+tile)")
        rep = {} if report is None else report
        p1 = None
        if P1_RESTORE and (self.reduce if reduce is None else reduce) & route_reduce.ONE:
            hub2 = tuple(self.geo.noc[tuple(qstep.second_hub(self.geo))])
            p1 = (self.one.hub, [tuple(c) for c in self.geo.streamers], hub2, self.reduce if reduce is None else reduce)
        form_kw = QSA_FORMS[QSA_FORM]
        with union.gdn_launch(self.rows, **form_kw, p1=p1), self._route_ids():
            built = super().rows_launch(projected, history, recurrent, prefix, out, routes, report=rep, form=form, tile8=tile8,
                                        reduce=reduce, opts=opts)
        bad = union.check_streamer_cbs(rep["cbs"], tuple(self.geo.streamers[0]), rows=self.rows, v_hub=opts.vhub, deep=form_kw["deep"],
                                       heads=form_kw["heads"])
        if bad:
            raise RuntimeError("P_R's streamer buffers: " + "; ".join(bad))
        if not self.union_reports:
            sizes = union.streamer_cbs(rep["cbs"], tuple(self.geo.streamers[0]))
            print(f"{glp.TAG} union: the streamers run {union.STEM} with {len(sizes)} buffers, {sum(sizes.values())} B a core "
                  f"({opts.label()}); the QSA block's form {QSA_FORM}; P_1's restore {'on' if p1 else 'off'}", flush=True)
        self.union_reports.append(opts)
        return built


def main(argv=None) -> int:
    global QSA_FORM, P1_RESTORE
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--qsa-form" in argv:
        k = argv.index("--qsa-form")
        QSA_FORM = argv[k + 1]
        del argv[k : k + 2]
        if QSA_FORM not in QSA_FORMS:
            sys.exit(f"--qsa-form: {sorted(QSA_FORMS)}")
    if "--no-p1-restore" in argv:
        argv.remove("--no-p1-restore")
        P1_RESTORE = False
    missing = set(glp.Opts._fields) - set(Opts._fields)
    if missing:
        raise RuntimeError(f"gdn_rows_launch_probe's Opts has fields this probe's lacks: {sorted(missing)}")
    glp.Opts = Opts
    glp.OPT_TOKENS = {**glp.OPT_TOKENS, "union": "union"}
    glp.Probe = Probe
    glp.STEMS = tuple(glp.STEMS) + (union.STEM,)
    return glp.main(argv)


if __name__ == "__main__":
    sys.exit(main())
