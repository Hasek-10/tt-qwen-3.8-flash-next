# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""run_qwen38_chat_server.sh exports glibc malloc tunables by default, keeps a caller's GLIBC_TUNABLES, and skips them
under QWEN38_MALLOC_TUNABLES=0.  The launcher's own block runs in bash under each environment."""

from __future__ import annotations

import os
import pathlib
import re
import subprocess

import pytest

LAUNCHER = pathlib.Path(__file__).resolve().parents[1] / "tools" / "run_qwen38_chat_server.sh"
VALUE = (
    "glibc.malloc.tcache_count=1024:glibc.malloc.trim_threshold=4294967296:"
    "glibc.malloc.mmap_threshold=33554432:glibc.malloc.top_pad=67108864"
)


def _block() -> str:
    source = LAUNCHER.read_text(encoding="utf-8")
    match = re.search(r"^QWEN38_MALLOC_TUNABLES_VALUE=.*?^fi$", source, flags=re.MULTILINE | re.DOTALL)
    assert match, "the launcher's tunables block is missing"
    return match.group(0)


def _exported(environment: dict[str, str]) -> str | None:
    script = _block() + '\nprintf "%s" "${GLIBC_TUNABLES-<unset>}"\n'
    clean = {key: value for key, value in os.environ.items() if key not in ("GLIBC_TUNABLES", "QWEN38_MALLOC_TUNABLES")}
    out = subprocess.run(
        ["bash", "-c", script], env={**clean, **environment}, capture_output=True, text=True, check=True
    )
    return None if out.stdout == "<unset>" else out.stdout


@pytest.mark.parametrize(
    "environment, expected",
    (
        ({}, VALUE),
        ({"QWEN38_MALLOC_TUNABLES": "1"}, VALUE),
        ({"QWEN38_MALLOC_TUNABLES": "0"}, None),
        ({"GLIBC_TUNABLES": "glibc.malloc.arena_max=2"}, "glibc.malloc.arena_max=2"),
    ),
)
def test_the_launcher_exports_the_measured_tunables_unless_told_otherwise(environment, expected) -> None:
    assert _exported(environment) == expected


def test_glibc_accepts_the_tunables_and_the_launcher_reports_them() -> None:
    # glibc ignores unknown or out-of-range tunables silently; this at least runs a process under them.
    subprocess.run(["true"], env={**os.environ, "GLIBC_TUNABLES": VALUE}, check=True)
    assert "printf 'run_qwen38_chat_server: GLIBC_TUNABLES=%s\\n'" in LAUNCHER.read_text(encoding="utf-8")
    assert f"QWEN38_MALLOC_TUNABLES_VALUE={VALUE}" in _block()
