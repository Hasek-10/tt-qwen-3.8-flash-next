# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual route exchange table, reverse direction and both address expressions."""

from pathlib import Path
import re
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("packed", [0, 1, 2])
def test_projection_exchange(packed, tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("host C++ compiler unavailable")
    hub = (Path(__file__).parent / "b1/unified_kernels/route_hub.hpp").read_text()
    table = hub[hub.index("constexpr uint32_t RING = 4;"):hub.index("constexpr uint32_t packets(")]
    sender = re.findall(r"const uint32_t src = base \+ X\[kind\].*?;", hub, re.S)
    assert len(sender) == 2
    schedule = re.search(r"const uint32_t kind = lead \?.*?;", hub).group()
    code = """
#include <cassert>
#include <cstdint>
constexpr uint32_t PAIRS=1, X12_OFF=0, X12_STRIDE=5696, X12_BYTES=5696;
constexpr uint32_t X3_OFF=65536, X3_STRIDE=3456, X3_BYTES=3456;
constexpr uint32_t X4_OFF=98304, X4_STRIDE=10240, X4_BYTES=10240;
""" + table + """
int main() {
    constexpr uint32_t base=8192;
    for (unsigned PRE: {0u, 1u}) for (bool lead: {false, true}) {
        const unsigned n = lead ? 2 : PRE + NX + 2;
        for (unsigned slot=0; slot<n; ++slot) {
            """ + schedule + """
            bool last = slot + 1 == n;
            if (!last) {
                assert(kind == (lead ? 3 : slot < PRE ? (PACKED == 2 ? PAIRS + 4 : PAIRS) : slot - PRE));
                if (lead || slot >= PRE) continue;
            }
            unsigned stride = !last ? (PACKED == 2 ? 3072 : X3_STRIDE) : PACKED ? 1280 : X3_STRIDE;
            assert(X[kind].bytes == stride);
            for (unsigned s=0; s<4; ++s) for (unsigned rank=0; rank<4; ++rank) {
                unsigned start = base + X3_OFF + (s & 1) * 4 * X3_STRIDE;
                unsigned expected = start + rank * stride;
                assert(expected + stride <= start + 4 * X3_STRIDE);
                """ + "\n".join("{\n" + expr + "\nassert(src == expected); }" for expr in sender) + """
            }
        }
    }
}
"""
    exe = tmp_path / "exchange"
    flags = ["-DPD_PACK_TAIL"] if packed else []
    if packed == 2:
        flags.append("-DPD_PACK_GDN")
    subprocess.run([compiler, "-std=c++17", "-include", "initializer_list", *flags, f"-DPACKED={int(packed)}",
                    "-x", "c++", "-", "-o", str(exe)], input=code, text=True, check=True)
    subprocess.run([exe], check=True)


def test_gdn_writer_slots():
    from types import SimpleNamespace
    from . import layer
    from .b1.fused_ops.gdn_route.op import out_hub_writer

    g = SimpleNamespace(writer=[(1, [7, 8, 0, 0, 0, 9])])
    r = SimpleNamespace(hub_noc=(3, 4), ranks=[SimpleNamespace(hub_rt=[0, 0, i * 65536]) for i in range(4)])
    for rank in range(4):
        for packed in (False, True):
            start = rank * 65536 + layer.HUB["X3_OFF"] + rank * (3072 if packed else layer.SIZES["X3_STRIDE"])
            assert out_hub_writer(g, r, rank, packed=packed) == [(1, [7, 8, 3, 4, start, 9])]
