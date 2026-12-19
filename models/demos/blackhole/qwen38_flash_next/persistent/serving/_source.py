# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Load one function from a source file without importing its module (the spike's and production's modules import
ttnn at module level). The tests use it to check this package's maps against the code they mirror, as it stands."""

from __future__ import annotations

import ast
from pathlib import Path

PERSISTENT = Path(__file__).resolve().parents[1]
MODEL = PERSISTENT.parent  # models/demos/blackhole/qwen38_flash_next


def load_function(path: Path, name: str, namespace: dict | None = None):
    """The top-level function ``name`` of ``path``, compiled alone with ``namespace`` as its globals."""

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            module = ast.Module(body=[node], type_ignores=[])
            scope = dict(namespace or {})
            exec(compile(module, str(path), "exec"), scope)  # noqa: S102  our own repository's source
            return scope[name]
    raise LookupError(f"{path} has no top-level function {name}")


def top_level_imports(path: Path) -> set[str]:
    """Module names imported at the top level of ``path`` (not inside functions)."""

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names
