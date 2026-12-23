# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Rebuild both one-row hubs and compare each RISC with the checked-in mock build.

The historical comparison in b1/probes/p1_identity.py needs the original served JIT
cache and its private source tree. The optimized hubs deliberately differ from
that revision. Use the build manifest for the current schedule in a clean clone.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PROBES = Path(__file__).resolve().parents[2] / "probes"


def test_one_row_hub_binaries_match_the_release(tmp_path):
    if not os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        pytest.skip("requires the mock cluster and Blackhole build toolchain")
    out = tmp_path / "one_row_hubs.json"
    subprocess.run([sys.executable, "-B", str(PROBES / "one_row_hubs.py"), str(out)], check=True, timeout=3600)
    expected = json.loads((PROBES / out.name).read_text())
    built = json.loads(out.read_text())
    assert built["sources"] == expected["sources"]
    assert built["ring_bytes"] == expected["ring_bytes"]
    assert built["builds"].keys() == expected["builds"].keys()
    for variant, reference in expected["builds"].items():
        actual = built["builds"][variant]
        assert actual["defines"] == reference["defines"]
        for hub in ("route hub", "QSA hub"):
            assert actual[hub] == reference[hub], (variant, hub)
