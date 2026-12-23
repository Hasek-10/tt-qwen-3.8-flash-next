# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The PLE's state after n of a verify pass's R rows, the one piece a commit of fewer than R rows needs besides the GDN, QSA and
counter commits that rows_served.py already does for any n (b1/ROWS_PROGRAM.md 5.12).

The PLE (layer 1's per-layer embedding) runs as R one-row passes in a verify pass, each on its row's layer-0 residual.  A pass moves
two things on: the nine conv rows (nine fixed-address tensors; the pass shifts them one place toward row 0 and writes its
normalized row into row 8) and the host n-gram context (the last two tokens).  After R passes both stand R rows on, so a commit
of n < R rows needs the state after n passes, which the later passes overwrote.

Call the nine rows before the pass ``old[0..8]`` and the R rows the passes write ``new[0..R - 1]``; with ``W = old ++ new`` the
state after t passes is ``W[t .. t + 8]``.  The state after all R passes holds ``W[R .. R + 8]``: the R new rows and the last
nine - R old ones.  The state after n passes is ``W[n .. n + 8]``, so it needs ``old[n .. R - 1]``, the old rows the passes pushed
out, and it is the state after R passes shifted by R - n places.  That is the whole design:

  * before row 0's pass, ``begin`` copies ``old[1 .. R - 1]`` (R - 1 tensors) to saved tensors;
  * after each pass, ``after_row`` records the host context (a host copy, no device work);
  * a commit of n = R does nothing; a commit of n < R (``commit``) shifts the nine rows R - n places (conv[j] <- conv[j - (R - n)],
    j from 8 down) and fills the first R - n rows from the saved ones (conv[j] <- saved[n + j]), then sets the context recorded
    after row n - 1.  Every step is a copy of a whole tensor: no arithmetic, so the state is exactly the one-row run's.

The other way, a snapshot of all nine rows after every pass (``mode="snap"``), costs nine copies a row a verify pass (45 at R = 5)
on the path of every round, against R - 1 before it and nine after a rejection here; it is kept as the check (``check=True`` takes
the snapshots beside the window mode and compares the two states after each commit) and as the fallback.  Rerunning rows 0 to n - 1
would need every row's layer-0 residual kept and the nine rows saved anyway, and costs n passes.

The module has no device code of its own: ``PleRollback`` works through an adapter (``TtnnPle`` on the chips, ``ListPle`` in the
tests), so the plan and the bookkeeping are tested without a device."""

from __future__ import annotations

from typing import Callable, Sequence

CONV_ROWS = 9  # the PLE's conv state (ple.CONV_STATE_LENGTH: (kernel 4 - 1) x dilation 3)
MODES = ("window", "snap")


def saved_rows(rows: int) -> range:
    """The old rows a commit of n < R rows may need back: ``old[1 .. R - 1]`` (``old[0]`` never, because n >= 1)."""

    return range(1, rows)


def plan(rows: int, n: int) -> list[tuple[str, int, int]]:
    """The copies that turn the state after ``rows`` passes into the state after ``n``, in order: ("conv", i, j) copies conv row i
    to conv row j, ("saved", m, j) copies the saved ``old[m]`` to conv row j.  Empty for n = rows."""

    if not 1 <= n <= rows:
        raise ValueError(f"a commit of {n} of {rows} rows: 1 to {rows}")
    shift = rows - n
    if shift == 0:
        return []
    if rows > CONV_ROWS:
        raise ValueError(f"{rows} rows: the nine conv rows hold at most {CONV_ROWS}")
    steps = [("conv", j - shift, j) for j in range(CONV_ROWS - 1, shift - 1, -1)]  # descending: a source is never written before it is read
    steps += [("saved", n + j, j) for j in range(shift)]
    return steps


class PleRollback:
    """One verify pass's PLE bookkeeping for R rows through ``ple``, an adapter with:

        conv()              the nine state tensors, in order (fixed addresses)
        like(tensor)        a new tensor of the same shape and layout
        copy(source, target)    the whole tensor, in place
        context()           a host copy of the n-gram context; set_context(c) puts one back
        read(tensor)        the tensor's values on the host (the check)
        validate()          the state's own consistency check (shapes, layouts, topologies), after the copies

    ``begin`` runs before row 0's pass, ``after_row`` after each pass, ``commit`` once the verify pass is over."""

    def __init__(self, ple, rows: int, mode: str = "window", check: bool = False, log: Callable[[str], None] = print):
        if mode not in MODES:
            raise ValueError(f"PLE rollback mode {mode!r}: {', '.join(MODES)}")
        if not 1 <= rows <= CONV_ROWS:
            raise ValueError(f"{rows} rows: 1 to {CONV_ROWS}")
        self.ple, self.rows, self.mode, self.check, self.log = ple, rows, mode, check, log
        self.saved: dict[int, object] = {}
        self.snaps: list[list] = []  # snap mode and the check: per row, the nine rows after its pass
        self.contexts: list = []
        self.open = False
        self.compared = 0

    def _saved(self) -> dict:
        if not self.saved:
            conv = self.ple.conv()
            self.saved = {m: self.ple.like(conv[m]) for m in saved_rows(self.rows)}
        return self.saved

    def _snaps(self, r: int) -> list:
        while len(self.snaps) <= r:
            self.snaps.append([self.ple.like(t) for t in self.ple.conv()])
        return self.snaps[r]

    def begin(self) -> None:
        if self.open:
            raise RuntimeError("a PLE pass began while the one before is not committed")
        self.open, self.contexts = True, []
        if self.mode == "window" and self.rows > 1:
            conv, saved = self.ple.conv(), self._saved()
            for m in saved_rows(self.rows):
                self.ple.copy(conv[m], saved[m])

    def after_row(self) -> None:
        r = len(self.contexts)
        if not self.open or r >= self.rows:
            raise RuntimeError(f"a PLE pass {r} outside a verify pass of {self.rows} rows")
        self.contexts.append(self.ple.context())
        if self.mode == "snap" or self.check:
            for source, target in zip(self.ple.conv(), self._snaps(r)):
                self.ple.copy(source, target)

    def commit(self, n: int) -> None:
        """The state after ``n`` of the pass's rows (n = rows: it already is)."""

        if not self.open or len(self.contexts) != self.rows:
            raise RuntimeError(f"a commit of {n} rows after {len(self.contexts)} PLE passes of {self.rows}")
        if not 1 <= n <= self.rows:
            raise ValueError(f"a commit of {n} of {self.rows} rows: 1 to {self.rows}")
        self.open = False
        if n == self.rows:
            if self.check and self.mode == "window":
                self._compare(n)
            return
        conv = self.ple.conv()
        if self.mode == "snap":
            for source, target in zip(self._snaps(n - 1), conv):
                self.ple.copy(source, target)
        else:
            saved = self._saved()
            for kind, i, j in plan(self.rows, n):
                self.ple.copy(conv[i] if kind == "conv" else saved[i], conv[j])
        self.ple.set_context(self.contexts[n - 1])
        self.ple.validate()
        if self.check and self.mode == "window":
            self._compare(n)

    def _compare(self, n: int) -> None:
        """The check: the window's state against the snapshot taken after row n - 1, tensor by tensor (the host's values)."""

        for i, (a, b) in enumerate(zip(self.ple.conv(), self._snaps(n - 1))):
            if self.ple.read(a).tobytes() != self.ple.read(b).tobytes():
                raise RuntimeError(f"PLE rollback: after a commit of {n} of {self.rows} rows conv row {i} is not the state after row {n - 1}")
        self.compared += 1
        self.log(f"rows_served: PLE rollback check: the state after a commit of {n} of {self.rows} rows equals the snapshot after row {n - 1} "
                 f"({self.compared} checked)")


class ListPle:
    """The tests' adapter: a "tensor" is a list [value] holding one integer, the pass writes a new value into row 8."""

    def __init__(self, rows: Sequence[int] = tuple(range(CONV_ROWS)), context=(0, 0)):
        self.rows_, self.ctx, self.copies = [[v] for v in rows], tuple(context), 0

    def conv(self):
        return self.rows_

    def like(self, tensor):
        return [None]

    def copy(self, source, target):
        target[0] = source[0]
        self.copies += 1

    def context(self):
        return self.ctx

    def set_context(self, c):
        self.ctx = c

    def read(self, tensor):
        import numpy as np

        return np.array([tensor[0]], np.int64)

    def validate(self):
        pass

    def pass_(self, value: int, token: int) -> None:
        """One PLE pass: the rows shift toward row 0, the pass's normalized row (``value``) goes into row 8, the context advances."""

        for i in range(CONV_ROWS - 1):
            self.rows_[i][0] = self.rows_[i + 1][0]
        self.rows_[CONV_ROWS - 1][0] = value
        self.ctx = (self.ctx[1], token)

    def state(self):
        return [r[0] for r in self.rows_], self.ctx


class TtnnPle:
    """The chips' adapter over the served PLE state (``state()`` -> ttnn/ple.py's Qwen38TTNNPLEState of layer 1; asked every time
    because the model state's object changes with a commit, while its PLE state keeps its tensors)."""

    def __init__(self, state: Callable[[], object], download: Callable[[object], object]):
        self.state, self.download = state, download

    def conv(self):
        return list(self.state().conv)

    def like(self, tensor):
        import ttnn

        return ttnn.empty_like(tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def copy(self, source, target):
        from models.demos.blackhole.qwen38_flash_next.ttnn import ple

        ple._copy_inplace(source, target, label="PLE rollback copy")

    def context(self):
        c = self.state().token_context
        return None if c is None else c.clone()

    def set_context(self, c):
        self.state().token_context = None if c is None else c.clone()

    def read(self, tensor):
        import numpy as np

        return np.asarray(self.download(tensor))

    def validate(self):
        self.state().validate()
