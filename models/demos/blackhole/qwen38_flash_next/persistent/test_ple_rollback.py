# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""ple_rollback.py: the PLE's state after n of R rows, against n one-row passes.  No device:
bin/offchip loop py -m pytest -q .../persistent/test_ple_rollback.py"""

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.persistent import ple_rollback as pr

OLD = tuple(range(10, 19))  # nine distinct conv rows before the verify pass


def one_row_state(n: int, tokens, context=(7, 8)):
    ple = pr.ListPle(OLD, context)
    for r in range(n):
        ple.pass_(100 + r, tokens[r])
    return ple.state()


def verify_pass(rows: int, n: int, mode: str, check: bool = False, tokens=None):
    tokens = tokens or [50 + r for r in range(rows)]
    ple = pr.ListPle(OLD, (7, 8))
    rb = pr.PleRollback(ple, rows, mode, check, log=lambda line: None)
    rb.begin()
    for r in range(rows):
        ple.pass_(100 + r, tokens[r])
        rb.after_row()
    before = ple.copies
    rb.commit(n)
    return ple, rb, ple.copies - before


@pytest.mark.parametrize("mode", ["window", "snap"])
@pytest.mark.parametrize("rows", range(1, 10))
def test_the_state_after_n_rows_is_n_one_row_passes(mode, rows):
    for n in range(1, rows + 1):
        tokens = [50 + r for r in range(rows)]
        ple, _, _ = verify_pass(rows, n, mode, tokens=tokens)
        assert ple.state() == one_row_state(n, tokens), (mode, rows, n)


def test_the_window_costs_r_minus_one_copies_before_and_at_most_nine_after():
    for rows in range(2, 6):
        for n in range(1, rows + 1):
            ple = pr.ListPle(OLD)
            rb = pr.PleRollback(ple, rows)
            rb.begin()
            assert ple.copies == rows - 1
            for r in range(rows):
                ple.pass_(100 + r, r)
                rb.after_row()
            assert ple.copies == rows - 1, "a pass takes no copy"
            rb.commit(n)
            assert ple.copies - (rows - 1) == (0 if n == rows else 9), (rows, n)


def test_a_snapshot_takes_nine_copies_after_every_row():
    ple, rb, after = verify_pass(5, 5, "snap")
    assert ple.copies == 5 * 9 and after == 0
    ple, rb, after = verify_pass(5, 2, "snap")
    assert ple.copies == 5 * 9 + 9 and after == 9


def test_the_plan_never_reads_a_row_it_has_written():
    for rows in range(2, 10):
        for n in range(1, rows):
            written = set()
            for kind, i, j in pr.plan(rows, n):
                assert kind != "conv" or i not in written, (rows, n, i)
                written.add(j)
            assert written == set(range(9))
    assert pr.plan(5, 5) == []
    assert pr.plan(5, 4) == [("conv", j - 1, j) for j in range(8, 0, -1)] + [("saved", 4, 0)]
    assert pr.plan(2, 1) == [("conv", 0, 1), ("conv", 1, 2), ("conv", 2, 3), ("conv", 3, 4), ("conv", 4, 5), ("conv", 5, 6), ("conv", 6, 7), ("conv", 7, 8)][::-1] + [("saved", 1, 0)]


def test_the_saved_rows_are_exactly_the_ones_a_smaller_commit_reads():
    for rows in range(2, 10):
        reads = {i for n in range(1, rows) for kind, i, _ in pr.plan(rows, n) if kind == "saved"}
        assert reads == set(pr.saved_rows(rows)) == set(range(1, rows))


def test_the_check_compares_the_window_with_the_snapshot_and_names_a_wrong_row(monkeypatch):
    lines = []
    ple = pr.ListPle(OLD)
    rb = pr.PleRollback(ple, 3, "window", True, log=lines.append)
    rb.begin()
    for r in range(3):
        ple.pass_(100 + r, r)
        rb.after_row()
    rb.commit(2)
    assert rb.compared == 1 and "equals the snapshot after row 1" in lines[0]
    original = pr.plan
    monkeypatch.setattr(pr, "plan", lambda rows, n: [step for step in original(rows, n) if step[2] != 4])  # a window that forgets conv row 4
    ple = pr.ListPle(OLD)
    rb = pr.PleRollback(ple, 3, "window", True, log=lines.append)
    rb.begin()
    for r in range(3):
        ple.pass_(100 + r, r)
        rb.after_row()
    with pytest.raises(RuntimeError, match=r"conv row 4 is not the state after row 1"):
        rb.commit(2)


def test_the_context_is_the_one_after_row_n_minus_one():
    ple, _, _ = verify_pass(4, 1, "window", tokens=[31, 32, 33, 34])
    assert ple.ctx == (8, 31)
    ple, _, _ = verify_pass(4, 3, "window", tokens=[31, 32, 33, 34])
    assert ple.ctx == (32, 33)
    ple, _, _ = verify_pass(4, 4, "window", tokens=[31, 32, 33, 34])
    assert ple.ctx == (33, 34)


def test_the_bookkeeping_refuses_what_is_out_of_order():
    ple = pr.ListPle(OLD)
    rb = pr.PleRollback(ple, 3)
    with pytest.raises(RuntimeError, match="outside a verify pass"):
        rb.after_row()
    with pytest.raises(RuntimeError, match="after 0 PLE passes"):
        rb.commit(1)
    rb.begin()
    with pytest.raises(RuntimeError, match="not committed"):
        rb.begin()
    for r in range(3):
        ple.pass_(100 + r, r)
        rb.after_row()
    with pytest.raises(RuntimeError, match="outside a verify pass"):
        rb.after_row()
    with pytest.raises(ValueError):
        rb.commit(4)
    with pytest.raises(ValueError):
        rb.commit(0)
    rb.commit(3)
    with pytest.raises(ValueError):
        pr.PleRollback(ple, 3, "other")
    with pytest.raises(ValueError):
        pr.PleRollback(ple, 10)


def test_back_to_back_verify_passes_follow_the_one_row_run():
    """Commits of 2, 1, 3, 3, 1 rows in a row at R = 3, each pass beginning on the state the commit before left."""

    ple, ref = pr.ListPle(OLD, (7, 8)), pr.ListPle(OLD, (7, 8))
    rb = pr.PleRollback(ple, 3)
    tokens = iter(range(200, 300))
    value = iter(range(1000, 2000))
    for n in (2, 1, 3, 3, 1):
        rb.begin()
        group = [next(tokens) for _ in range(3)]
        values = [next(value) for _ in range(3)]
        for r in range(3):
            ple.pass_(values[r], group[r])
            rb.after_row()
        rb.commit(n)
        for r in range(n):
            ref.pass_(values[r], group[r])
        assert ple.state() == ref.state(), n


def test_read_returns_bytes_for_the_check():
    assert pr.ListPle().read([5]).tobytes() == np.array([5], np.int64).tobytes()
