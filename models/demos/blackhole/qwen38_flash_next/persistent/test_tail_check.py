# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np

from models.demos.blackhole.qwen38_flash_next.persistent import qstep


def test_tail_operand_is_sampled_before_reuse_only_while_checking(monkeypatch):
    events = []
    geo = SimpleNamespace(device_ids=[3, 2, 1, 0], streamers=["first"], noc={"first": (2, 4)})
    one = SimpleNamespace(geo=geo, act=4096)
    checker = qstep.Checker(None, "mesh", 128)

    def read(device, core, address, size):
        events.append(device)
        assert core == (2, 4) and address == one.act + qstep.fl.ACT["ACT_H"]
        assert size == 5120
        return np.full(2560, 0x3F80 + device * 128, dtype=np.uint16).tobytes()

    monkeypatch.setattr(qstep, "read", read)
    monkeypatch.setattr(qstep.ttnn, "synchronize_device", events.append)
    checker.capture_tail(one, 2, 8192)
    checker.active = False
    checker.capture_tail(one, 3, 8192)
    assert events == ["mesh", *geo.device_ids]
    q, p, inputs = checker.pending_tail
    assert (q, p) == (2, 8192)
    for d in geo.device_ids:
        np.testing.assert_array_equal(inputs[d], np.full(2560, 2**d))
