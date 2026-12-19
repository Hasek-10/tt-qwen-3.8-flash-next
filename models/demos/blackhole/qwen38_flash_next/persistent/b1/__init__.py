# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Persistent-decode kernels as blocks in tt-metal's DeepSeek B1 unified-kernel format: unified_kernels/ (one header a block),
fused_ops/ (a launch composed of blocks: its kernel sources and its program builder), builder.py (what a fused op needs that is
not specific to one). Flash-Next's schedule (which layer runs what, and when) stays outside, in persistent/*.py."""
