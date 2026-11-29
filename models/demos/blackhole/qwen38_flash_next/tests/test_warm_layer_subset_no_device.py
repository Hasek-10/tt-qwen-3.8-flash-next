"""The warm passes' layer subset (ttnn/model.py): which layers run, the switch, the context, and the capture guard."""

from __future__ import annotations

import inspect

import pytest

from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session
from models.demos.blackhole.qwen38_flash_next.ttnn import model as model_module
from models.demos.blackhole.qwen38_flash_next.ttnn.layer import PLE_CHECKPOINT_LAYER, Qwen38TTNNLayerType
from models.demos.blackhole.qwen38_flash_next.ttnn.model import (
    BACKBONE_LAYERS,
    GENERIC_HEAD_LAYERS,
    Qwen38TTNNTextModel,
    warm_layer_indices,
    warm_layer_mode,
)

GDN, QSA = Qwen38TTNNLayerType.GDN, Qwen38TTNNLayerType.QSA
PATTERN = [GDN, GDN, GDN, QSA] * 12


def test_the_served_pattern_runs_five_layers():
    assert len(PATTERN) == BACKBONE_LAYERS
    assert warm_layer_indices(PATTERN, head_layers=GENERIC_HEAD_LAYERS, ple_layer=PLE_CHECKPOINT_LAYER) == (
        0,
        1,
        2,
        3,
        47,
    )


def test_every_role_and_type_is_covered():
    chosen = warm_layer_indices(PATTERN, head_layers=1, ple_layer=1)
    head, tail = [i for i in chosen if i < 1], [i for i in chosen if i >= 1]
    assert {PATTERN[i] for i in head} == {PATTERN[i] for i in range(1)}
    assert {PATTERN[i] for i in tail} == set(PATTERN[1:])
    plain = [i for i in tail if i not in (1,)]
    assert {PATTERN[i] for i in plain} == {GDN, QSA}
    assert 1 in chosen and BACKBONE_LAYERS - 1 in chosen


def test_another_pattern_and_head_split():
    pattern = [QSA, GDN, GDN, GDN, QSA, GDN]
    assert warm_layer_indices(pattern, head_layers=2, ple_layer=3) == (0, 1, 2, 3, 4, 5)
    assert warm_layer_indices([GDN] * 6, head_layers=1, ple_layer=1) == (0, 1, 2, 5)


@pytest.mark.parametrize("head_layers, ple_layer", [(0, 1), (48, 1), (1, 48), (1, -1)])
def test_bad_split_refused(head_layers, ple_layer, expect_error):
    with expect_error(ValueError, "outside 48 layers"):
        warm_layer_indices(PATTERN, head_layers=head_layers, ple_layer=ple_layer)


def test_mode_switch(expect_error):
    assert warm_layer_mode({}) == "subset"
    assert warm_layer_mode({"QWEN38_WARM_LAYERS": ""}) == "subset"
    assert warm_layer_mode({"QWEN38_WARM_LAYERS": "full"}) == "full"
    with expect_error(ValueError, "QWEN38_WARM_LAYERS must be one of"):
        warm_layer_mode({"QWEN38_WARM_LAYERS": "half"})


def _bare_model():
    return Qwen38TTNNTextModel.__new__(Qwen38TTNNTextModel)


def test_subset_context_skips_and_restores(expect_error):
    model = _bare_model()
    assert not model._warm_skips(7)
    with model.warm_layer_subset((0, 1, 2, 3, 47)) as indices:
        assert indices == frozenset({0, 1, 2, 3, 47})
        assert not model._warm_skips(3) and model._warm_skips(4) and model._warm_skips(46)
        with expect_error(RuntimeError, "records the whole body"):
            model._require_full_layers("capture_decode_generic")
    assert not model._warm_skips(4)
    model._require_full_layers("capture_decode_generic")


def test_subset_context_restores_on_error(expect_error):
    model = _bare_model()
    with expect_error(KeyError, "boom"):
        with model.warm_layer_subset((0,)):
            raise KeyError("boom")
    assert not model._warm_skips(5)


@pytest.mark.parametrize("bad", [(), (48,), (-1,)])
def test_subset_must_name_backbone_layers(bad, expect_error):
    with expect_error(ValueError, "must name backbone layers"):
        with _bare_model().warm_layer_subset(bad):
            pass


def test_the_three_loops_skip_and_the_captures_guard():
    for name in ("forward_decode_generic_head", "forward_decode_generic_tail", "forward_prefill_chunk_generic"):
        assert "if self._warm_skips(layer_index):" in inspect.getsource(getattr(Qwen38TTNNTextModel, name)), name
    for name in ("capture_decode_generic", "capture_prefill_chunk", "capture_decode_lanes"):
        assert f'self._require_full_layers("{name}")' in inspect.getsource(getattr(Qwen38TTNNTextModel, name)), name
    for name in ("forward_decode_generic_head", "forward_decode_generic_tail", "forward_prefill_chunk_generic"):
        assert "_require_full_layers" not in inspect.getsource(getattr(Qwen38TTNNTextModel, name)), name


def test_the_session_runs_the_subset_only_on_repeated_passes():
    source = inspect.getsource(session)
    first = source.split('marker("before-chat-warm-pass")', 1)[1].split('marker("after-chat-warm-pass")', 1)[0]
    assert "with warm_layers() if position > 0 else contextlib.nullcontext():" in first
    mtp = source.split('marker("before-chat-mtp-warm-pass")', 1)[1].split('marker("after-chat-mtp-warm-pass")', 1)[0]
    assert "whole = warm_form not in warmed_forms" in mtp
    assert "with contextlib.nullcontext() if whole else warm_layers():" in mtp
    for before, after in (
        ("before-chat-long-chunk-warm-pass", "after-chat-long-chunk-warm-pass"),
        ("before-chat-chunk-warm-pass", "after-chat-chunk-warm-pass"),
    ):
        body = source.split(f'marker("{before}")', 1)[1].split(f'marker("{after}")', 1)[0]
        assert "warm_layers" not in body, before
    slab = source.split("for warm_slab_state in", 1)[1].split("if long_chunks:", 1)[0]
    assert "warm_layers" not in slab
    captures = source.split('marker("before-chat-captures")', 1)[1]
    assert "warm_layers" not in captures
    assert session.warm_layer_mode is model_module.warm_layer_mode


def test_the_mtp_verify_and_commit_loops_skip_and_their_captures_guard():
    from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2

    assert "if model._warm_skips(layer_index):" in inspect.getsource(mtp_v2.forward_verify)
    assert "if model._warm_skips(layer_index):" in inspect.getsource(mtp_v2.forward_verify_head)
    assert "if model._warm_skips(layer.layer_index):" in inspect.getsource(mtp_v2.forward_commit)
    for name in (
        "capture_verify",
        "capture_verify_head",
        "capture_verify_tail",
        "capture_verify_sampled",
        "capture_commit",
        "capture_draft_history",
        "capture_draft",
    ):
        assert f'model._require_full_layers("{name}")' in inspect.getsource(getattr(mtp_v2, name)), name
    # no forward body carries a capture guard (the warm passes run them inside the subset)
    for name in ("forward_verify", "forward_verify_head", "forward_verify_tail", "forward_commit", "forward_draft"):
        assert "_require_full_layers" not in inspect.getsource(getattr(mtp_v2, name)), name


def test_every_capture_guard_is_inside_the_function_it_names():
    import ast

    from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2

    found = []
    for module in (model_module, mtp_v2):
        tree = ast.parse(inspect.getsource(module))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                for child in node.body:
                    for call in ast.walk(child) if not isinstance(child, (ast.FunctionDef, ast.ClassDef)) else ():
                        if (
                            isinstance(call, ast.Call)
                            and getattr(call.func, "attr", None) == "_require_full_layers"
                            and call.args
                            and isinstance(call.args[0], ast.Constant)
                        ):
                            found.append((module.__name__.rsplit(".", 1)[1], node.name, call.args[0].value))
    assert found and all(owner == named for _, owner, named in found), found
    assert {named for _, _, named in found} == {
        "capture_decode_generic",
        "capture_prefill_chunk",
        "capture_decode_lanes",
        "capture_verify",
        "capture_verify_head",
        "capture_verify_tail",
        "capture_verify_sampled",
        "capture_commit",
        "capture_draft_history",
        "capture_draft",
    }
