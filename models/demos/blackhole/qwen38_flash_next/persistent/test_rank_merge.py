# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Compile the route hub's five-way merge and compare its outputs with a stable host sort."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_rank_merge_stable(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("host C++ compiler unavailable")
    root = Path(__file__).parent
    src = (root / "b1/unified_kernels/route_hub.hpp").read_text()
    start = src.index("void merge_top10(")
    # Widen the L1 address only, so the same function accepts a host pointer.
    merge = src[start : src.index("\n}", start) + 2].replace("uint32_t records", "uintptr_t records")
    code = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <numeric>
#include <random>
#include "fl_rank.h"
""" + merge + r"""
int main() {
    std::mt19937 rng(105);
    std::array<uint32_t,512> in, ids;
    for (int trial = 0; trial < 2048; ++trial) {
        for (unsigned i = 0; i < in.size(); ++i) {
            switch (trial % 5) {
            case 0: in[i] = i; break;
            case 1: in[i] = 512 - i; break;
            case 2: in[i] = rng() % 8; break;
            case 3: in[i] = 0; break;
            default: in[i] = rng() & 0xff7fffff;  // finite logits of either sign
            }
        }
        std::iota(ids.begin(), ids.end(), 0);
        auto key = [&](unsigned i) { return order_key(in[i]); };
        std::stable_sort(ids.begin(), ids.end(), [&](auto a, auto b) { return key(a) > key(b); });
        int32_t records[32 * RANK_PARTS] = {};
        unsigned n[RANK_PARTS] = {};
        for (auto id : ids) {
            const unsigned q = id / RANK_LEN;
            if (n[q] == 10) continue;
            int32_t *slot = records + 32*q + n[q]++;
            slot[0] = key(id);
            slot[10] = id;
        }
        uint32_t got[10];
        merge_top10(reinterpret_cast<uintptr_t>(records), got);
        assert(std::equal(got, got+10, ids.begin()));
    }
}
"""
    exe = tmp_path / "merge"
    subprocess.run([compiler, "-O2", "-DPD_TAIL_EARLY", "-I", str(root / "kernels"), "-std=c++17",
                    "-x", "c++", "-", "-o", str(exe)], input=code, text=True, check=True)
    subprocess.run([exe], check=True)
