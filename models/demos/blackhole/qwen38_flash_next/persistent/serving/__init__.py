# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Serving the persistent decode: the chat server's persistent mode and its device-free models.

``SERVING.md`` next to this package describes the mode. The package holds:

- ``install``: builds the persistent launches and installs them on a built model, for the harness's eager body and for
  production's position-generic body.
- ``server_mode``: what ``tools/qwen38_chat_server.py --persistent-decode`` needs from this package, as one object.
- ``lifecycle``: the request state machine, the step watchdog and the failure policy; the watchdog's threads for a
  server process.
- ``position``: everything a decode step at position ``P`` derives from ``P``, written once so the server side, the
  kernels' runtime arguments and production's device derivation can be compared on the CPU.
- ``state_map``: index maps between production's generic decode state and the persistent launches' layout (the
  K|V cache row, the K|V staging tile, the raw index-key ring and the hub's ring tile, the GDN conv ring), with the
  cost of each handoff.
- ``adapter``: a CPU model of a server that mixes production's decode body and the launches.

Nothing in this package imports ttnn when it is imported. ``install`` and ``server_mode`` import it inside the
functions that need it, and are not imported here: production's server imports ``server_mode`` only under its flag.
"""

from . import adapter, lifecycle, position, state_map

__all__ = ["adapter", "lifecycle", "position", "state_map"]
