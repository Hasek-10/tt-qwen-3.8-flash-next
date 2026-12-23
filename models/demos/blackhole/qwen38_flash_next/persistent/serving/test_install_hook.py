# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The chain's install hook (SERVING.md section 2.2), without a device.

``Qwen38TracedChain.open`` is a thousand lines of device calls, so these tests read its source: the hook has to sit
after the generic state exists (the persistent QSA launch reads the device position that state owns) and before the
prepared inputs, the warm pass, the miss guard and the captures (so that the warm pass compiles the persistent programs
and the eight decode traces record them). ``construct_chain`` is small enough to call with its two callees replaced.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
import types

import pytest

pytest.importorskip("ttnn")

from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session  # noqa: E402


def _open_tree() -> ast.AST:
    return ast.parse(textwrap.dedent(inspect.getsource(session.Qwen38TracedChain.open)))


def _dotted(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _first_call_line(tree: ast.AST, name: str, *, argument: str | None = None) -> int:
    """The first source line that calls ``name`` (with the string ``argument`` as its first argument, if given)."""

    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _dotted(node.func) != name:
            continue
        if argument is not None:
            first = node.args[0] if node.args else None
            if not isinstance(first, ast.Constant) or first.value != argument:
                continue
        lines.append(node.lineno)
    assert lines, f"open() does not call {name}" + (f"({argument!r})" if argument else "")
    return min(lines)


def test_open_and_construct_chain_take_the_install_hook():
    for function in (session.Qwen38TracedChain.open, session.construct_chain):
        parameter = inspect.signature(function).parameters["install_hook"]
        assert parameter.default is None and parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_the_hook_is_called_once_with_the_builder_the_target_and_the_generic_state():
    calls = [node for node in ast.walk(_open_tree()) if isinstance(node, ast.Call) and _dotted(node.func) == "install_hook"]
    assert len(calls) == 1
    assert [_dotted(argument) for argument in calls[0].args] == ["builder", "built_target", "state"]
    assert not calls[0].keywords


def test_the_hook_runs_after_the_generic_state_and_before_the_warm_pass_and_the_captures():
    tree = _open_tree()
    hook = _first_call_line(tree, "install_hook")
    assert _first_call_line(tree, "builder.build_target") < hook
    assert _first_call_line(tree, "model.allocate_generic_state") < hook
    # What must come after it: every other state (they are sized beside the hook's buffers), the prepared PLE row (it is
    # uploaded through the PLE module's methods, which the hook may replace), the warm pass, the miss guard, the captures.
    for later in ("model.allocate_chunk_state", "model.allocate_generic_snapshot", "model.prepare_generic_decode_inputs",
                  "set_misses_allowed", "model.capture_decode_generic"):
        assert hook < _first_call_line(tree, later), later
    assert hook < _first_call_line(tree, "marker", argument="before-chat-warm-pass")
    assert hook < _first_call_line(tree, "marker", argument="before-chat-captures")


def test_the_hook_is_bracketed_by_its_markers_and_a_synchronize():
    tree = _open_tree()
    hook = _first_call_line(tree, "install_hook")
    before = _first_call_line(tree, "marker", argument="before-chat-install-hook")
    after = _first_call_line(tree, "marker", argument="after-chat-install-hook")
    assert before < hook < after
    synchronizes = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call) and _dotted(node.func) == "synchronize"]
    assert any(hook < line < after for line in synchronizes)


def test_the_hook_is_optional():
    """Without a hook the open makes none of the hook's calls: the call and its markers sit under ``if install_hook is not None``."""

    guards = []
    for node in ast.walk(_open_tree()):
        if isinstance(node, ast.If) and any(isinstance(inner, ast.Call) and _dotted(inner.func) == "install_hook" for inner in ast.walk(node)):
            guards.append(ast.unparse(node.test))
    assert guards == ["install_hook is not None"]


def test_construct_chain_passes_the_hook_to_open(monkeypatch):
    seen = {}
    construction = object()
    monkeypatch.setattr(session, "construct_live_decode_diagnostic", lambda prepared, **kw: construction)
    monkeypatch.setattr(session.Qwen38TracedChain, "open", classmethod(lambda cls, built, **kw: seen.update(kw, construction=built) or "chain"))

    def hook(builder, built_target, state):  # pragma: no cover - passed through, not called
        raise AssertionError

    prepared = types.SimpleNamespace(expert_residency="resident")
    assert session.construct_chain(prepared, object(), marker=lambda phase: None, install_hook=hook) == "chain"
    assert seen["install_hook"] is hook and seen["construction"] is construction
    seen.clear()
    session.construct_chain(prepared, object(), marker=lambda phase: None)
    assert seen["install_hook"] is None
