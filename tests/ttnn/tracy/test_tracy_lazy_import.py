"""``import tracy`` (every ``import ttnn`` imports it) defers the ops-log processor and its pandas/seaborn stack."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

TOOLS = pathlib.Path(__file__).resolve().parents[3] / "tools"


def _run(code: str, **env) -> str:
    environ = {**os.environ, "PYTHONPATH": f"{TOOLS}{os.pathsep}{os.environ.get('PYTHONPATH', '')}", **env}
    environ.pop("TRACY_EAGER_IMPORTS", None)
    environ.update(env)
    return subprocess.run([sys.executable, "-c", code], env=environ, capture_output=True, text=True, check=True).stdout


def test_import_tracy_leaves_the_ops_log_processor_unimported():
    out = _run(
        "import sys, tracy; print(tracy.__file__); print('tracy.process_ops_logs' in sys.modules, 'seaborn' in sys.modules)"
    )
    origin, loaded = out.splitlines()
    assert origin.startswith(str(TOOLS))
    assert loaded == "False False"


def test_the_switch_imports_it_eagerly():
    out = _run("import sys, tracy; print('tracy.process_ops_logs' in sys.modules)", TRACY_EAGER_IMPORTS="1")
    assert out.strip() == "True"


def test_process_ops_forwards_to_the_processor_on_first_use():
    code = (
        "import sys, types, tracy\n"
        "fake = types.ModuleType('tracy.process_ops_logs')\n"
        "fake.process_ops = lambda *a, **k: ('called', a, sorted(k))\n"
        "sys.modules['tracy.process_ops_logs'] = fake\n"
        "print(tracy.process_ops('out', 'name', True, device_only=False))\n"
    )
    assert _run(code).strip() == "('called', ('out', 'name', True), ['device_only'])"
