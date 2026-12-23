# SPDX-License-Identifier: Apache-2.0
import pytest

from models.demos.blackhole.qwen38_flash_next.tools.qwen38_prefill_driver import slab_trace_for_end


@pytest.mark.parametrize("boundary,following", [(16384, 65536), (65536, 131072), (131072, None)])
def test_position_window(boundary, following):
    traces = {131072: 131072, 16384: 16384, 65536: 65536}
    assert slab_trace_for_end(traces, None, boundary) == boundary
    assert slab_trace_for_end(traces, None, boundary + 1) == following
    assert slab_trace_for_end({}, 7, boundary) == 7


@pytest.mark.parametrize("cores", [8, 112, 130, 140])
def test_striped_expert_groups(cores):
    # Mirror the reader's remainder update. Include long runs of empty experts,
    # a hot expert spanning multiple workers and a final incomplete tile.
    for counts in ([0] * 511 + [2048], [1, 32, 33, 64, 1025] * 102 + [0, 1], [2048] * 10 + [0] * 502):
        reference = [(e, r) for e, n in enumerate(counts) for r in range(0, n, 32)]
        for core in range(cores):
            index = core
            actual = []
            for e, n in enumerate(counts):
                tiles = (n + 31) // 32
                actual.extend((e, r) for r in range(index * 32, n, cores * 32))
                while index < tiles:
                    index += cores
                index -= tiles
            assert actual == reference[core::cores]
            assert len(actual) == (len(reference) + cores - 1 - core) // cores
