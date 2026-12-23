# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from models.demos.blackhole.qwen38_flash_next.persistent.moving_verify import MovingVerify, phase
from models.demos.blackhole.qwen38_flash_next.persistent.rows_served import older_slots


@pytest.mark.parametrize("rows", [2, 3, 5])
def test_key_tracks_all_convolution_windows(rows):
    step = NS(position_source="device", _own_position=True)
    windows = {}
    for p in range(500):
        key = phase(p, rows, step)
        assert windows.setdefault(key, older_slots(p)) == older_slots(p)
    assert set(windows) == {0, 1, 2, 3}


@pytest.mark.parametrize("source,own", [("args", True), ("device", False)])
def test_wrong_position_source(source, own):
    with pytest.raises(RuntimeError):
        phase(1, 5, NS(position_source=source, _own_position=own))


def test_distinct_segment_and_phase_lifetimes():
    events = []
    traces = iter(range(10))
    tt = NS(begin_trace_capture=lambda mesh, cq_id: next(traces),
            end_trace_capture=lambda mesh, trace, cq_id: events.append(("capture", trace)),
            execute_trace=lambda mesh, trace, **kw: events.append(("execute", trace)),
            release_trace=lambda mesh, trace: events.append(("release", trace)),
            synchronize_device=lambda mesh: None)
    rows = NS(ttnn=tt, src=NS(mesh=1), a=NS(timeout=1), _guard_trace_boundary=lambda: None,
              pp=NS(qrp=NS(guarded=lambda mesh, fn, *args: fn())), _qsa=lambda *args: None)
    mv = MovingVerify(rows)
    mv.prefix = {}
    for p in (51, 53, 55):
        for layer in (0, 1):
            mv._segment(layer, layer + 1, p, p % 4)
    mv.close()
    mv.close()
    assert [v for k, v in events if k == "capture"] == [0, 1, 2, 3]
    assert [v for k, v in events if k == "execute"] == [0, 1, 2, 3, 0, 1]
    assert [v for k, v in events if k == "release"] == [0, 1, 2, 3]
    assert not rows.trace_warm


def test_packed_switch_places_translated_cores_and_preserves_overlays():
    from models.demos.blackhole.qwen38_flash_next.persistent.switch_image import SwitchImage

    geo = NS(grid=(2, 2), noc={(0, 0): (1, 3), (1, 0): (4, 3), (0, 1): (1, 8), (1, 1): (4, 8)}, device_ids=[5, 2])
    image = SwitchImage(geo, 100, 16, [80])
    image.write(5, (1, 8), 104, b"1234")
    image.write(5, (1, 8), 106, b"56")
    image.write(5, (4, 3), 80, bytes(4))
    assert image.data[2].tobytes() == bytes(4) + b"1256" + bytes(8)
    assert image.data[[0, 1, 3]].sum() == 0
    assert image.external == {((4, 3), 80): bytes(4)}
    for addr in (99, 113):
        with pytest.raises(ValueError, match="outside"):
            image.write(5, (1, 3), addr, bytes(4))


def test_invalid_trace_key_is_rejected():
    step = NS(position_source="device", _own_position=True)
    for position, count in [(-1, 5), (2, 1), (3, 4)]:
        with pytest.raises(ValueError):
            phase(position, count, step)


@pytest.mark.parametrize("words", [[0], [0, 1, 1, 0, 2, 0, 2], [0xFFFFFFFF, 0, 1, 0xFFFF0000], [5] * 128])
def test_sparse_image_roundtrip(words):
    import numpy as np
    from models.demos.blackhole.qwen38_flash_next.persistent.switch_image import constant_runs

    expected = np.array(words, dtype=np.uint32)
    result = np.zeros_like(expected)
    for start, count, value in constant_runs(expected.view(np.uint8)):
        assert value and 0 <= start < start + count <= len(expected)
        result[start:start + count] = value
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("rows", [2, 3, 5])
def test_commit_trace_tracks_slot_and_checks_all_addresses(rows):
    from models.demos.blackhole.qwen38_flash_next.persistent.moving_verify import MovingVerify

    events = []
    traces = iter(range(4))
    tt = NS(begin_trace_capture=lambda mesh, cq_id: next(traces),
            end_trace_capture=lambda mesh, trace, cq_id: None,
            execute_trace=lambda mesh, trace, **kw: events.append(("execute", trace)),
            release_trace=lambda mesh, trace: events.append(("release", trace)),
            synchronize_device=lambda mesh: None)
    guarded = lambda mesh, run, *args: run()
    r = NS(src=NS(mesh=1), ttnn=tt, pp=NS(qrp=NS(guarded=guarded)), a=NS(timeout=1))
    m = MovingVerify(r)
    build = lambda: events.append(("build", None))
    for i in range(8):
        addresses = (10, 11, 12, 13, *((i + k) % 4 for k in range(rows)))
        m._commit_trace(i % 4, addresses, build)
    for i in range(len(addresses)):
        with pytest.raises(RuntimeError, match="address drift"):
            m._commit_trace(3, addresses[:i] + (999,) + addresses[i + 1:], build)
    m.close()
    assert [v for k, v in events if k == "execute"] == list(range(4)) * 2
    assert [v for k, v in events if k == "release"] == list(range(4))
    assert events.count(("build", None)) == 8
