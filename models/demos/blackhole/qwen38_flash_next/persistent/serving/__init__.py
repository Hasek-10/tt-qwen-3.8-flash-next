# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Serving adapter for the persistent decode path (lane 3, off-chip).

The design is in ``SERVING.md`` next to this package. This package holds the parts of the integration that can be
written and tested without the chips:

- ``position``: everything a decode step at position ``P`` derives from ``P``, written once so the server side, the
  kernels' runtime arguments and production's device derivation can be compared on the CPU.
- ``state_map``: index maps between production's generic decode state and the persistent launches' layout (the
  K|V cache row, the K|V staging tile, the raw index-key ring and the hub's ring tile, the GDN conv ring), with the
  cost of each handoff.
- ``lifecycle``: the request state machine, the step watchdog and the failure policy the server would follow.
- ``adapter``: the interface the chat server would call (prepare, hand over prefill state, step, hand back,
  recover). The parts that need the chips raise ``ChipRequired``.

Nothing in this package imports ttnn at import time. The chip stubs import it inside the functions that need it.
"""

from . import adapter, lifecycle, position, state_map

__all__ = ["adapter", "lifecycle", "position", "state_map"]
