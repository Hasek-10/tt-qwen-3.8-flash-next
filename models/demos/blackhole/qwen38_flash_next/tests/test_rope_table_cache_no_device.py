# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The RoPE host tables kept between starts: loaded only when they are the rows ``_host_rope`` builds.

``ttnn/model.py`` ``_rope_host_tables`` builds the two BF16 tables one ``_host_rope`` row at a time (the batched path
may differ in the last bit) and, given a cache directory, stores them under a key of everything that decides their
bits; a later start loads them after a four-row spot check.  Anything else builds the rows again.
"""

from __future__ import annotations

import pytest

pytest.importorskip("ttnn")

import torch  # noqa: E402

from models.demos.blackhole.qwen38_flash_next.ttnn import model as model_module  # noqa: E402

ROWS = 96
INVERSE = 1.0 / (10_000_000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))


def _count_rows(monkeypatch) -> list[int]:
    calls: list[int] = []
    real = model_module._host_rope

    def counting(position, inverse_frequency):
        calls.append(position)
        return real(position, inverse_frequency)

    monkeypatch.setattr(model_module, "_host_rope", counting)
    return calls


def _reference():
    return model_module._rope_rows_by_position(INVERSE, ROWS)


def test_without_a_directory_the_rows_are_built_each_time(monkeypatch) -> None:
    calls = _count_rows(monkeypatch)
    cos, sin = model_module._rope_host_tables(INVERSE, ROWS, None)
    assert calls == list(range(ROWS))
    assert cos.shape == (1, 1, ROWS, 64) and cos.dtype == sin.dtype == torch.bfloat16


def test_a_stored_table_is_loaded_with_a_spot_check_and_equals_the_rows(tmp_path, monkeypatch) -> None:
    expected = _reference()
    calls = _count_rows(monkeypatch)
    first = model_module._rope_host_tables(INVERSE, ROWS, tmp_path)
    assert calls == list(range(ROWS)) and len(list(tmp_path.glob("rope-*.pt"))) == 1
    calls.clear()
    second = model_module._rope_host_tables(INVERSE, ROWS, tmp_path)
    assert sorted(set(calls)) == [0, 1, ROWS // 2, ROWS - 1]  # only the spot check
    for table, built, reference in zip(second, first, expected):
        assert torch.equal(table.view(torch.int16), reference.view(torch.int16))
        assert torch.equal(built.view(torch.int16), reference.view(torch.int16))
    assert not list(tmp_path.glob(".rope-*"))  # no staged leftovers


@pytest.mark.parametrize("damage", ("flip_a_spot_checked_row", "truncate", "wrong_shape"))
def test_a_stored_table_that_fails_its_checks_is_built_again(tmp_path, monkeypatch, damage) -> None:
    model_module._rope_host_tables(INVERSE, ROWS, tmp_path)
    (path,) = tmp_path.glob("rope-*.pt")
    cos, sin = torch.load(path, weights_only=True)
    if damage == "flip_a_spot_checked_row":
        cos = cos.clone()
        cos.view(torch.int16)[0, 0, ROWS // 2, 5] ^= 1
        torch.save((cos, sin), path)
    elif damage == "truncate":
        path.write_bytes(path.read_bytes()[:100])
    else:
        torch.save((cos[:, :, :32, :], sin[:, :, :32, :]), path)
    calls = _count_rows(monkeypatch)
    rebuilt = model_module._rope_host_tables(INVERSE, ROWS, tmp_path)
    assert calls[-ROWS:] == list(range(ROWS))
    for table, reference in zip(rebuilt, _reference()):
        assert torch.equal(table.view(torch.int16), reference.view(torch.int16))


def test_the_key_covers_the_rope_source_the_torch_build_and_the_geometry(tmp_path, monkeypatch) -> None:
    base = model_module._rope_table_cache_key(INVERSE, ROWS)
    assert model_module._rope_table_cache_key(INVERSE, ROWS + 32) != base
    assert model_module._rope_table_cache_key(INVERSE * 2, ROWS) != base
    monkeypatch.setattr(torch, "__version__", "0.0.0-other")
    assert model_module._rope_table_cache_key(INVERSE, ROWS) != base
    monkeypatch.undo()
    source = tmp_path / "mrope.py"
    source.write_bytes(open(model_module.mrope.__file__, "rb").read() + b"\n# changed\n")
    monkeypatch.setattr(model_module.mrope, "__file__", str(source))
    assert model_module._rope_table_cache_key(INVERSE, ROWS) != base


def test_an_unwritable_directory_still_builds_the_rows(tmp_path, monkeypatch) -> None:
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("x")
    cos, _ = model_module._rope_host_tables(INVERSE, ROWS, blocker / "rope")
    assert torch.equal(cos.view(torch.int16), _reference()[0].view(torch.int16))


def test_the_builder_hands_the_model_its_rope_cache_directory() -> None:
    import inspect

    from models.demos.blackhole.qwen38_flash_next.ttnn import builder

    source = inspect.getsource(builder.Qwen38TTNNBuilder.build_target)
    assert 'rope_cache_dir=Path(self.component_cache_root) / "rope"' in source
    for method in (
        model_module.Qwen38TTNNTextModel.allocate_generic_state,
        model_module.Qwen38TTNNTextModel.allocate_lane_state,
    ):
        assert 'cache_dir=getattr(self, "rope_cache_dir", None)' in inspect.getsource(method)
