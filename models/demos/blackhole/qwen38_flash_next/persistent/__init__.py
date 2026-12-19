# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Persistent-decode spike (branch perf/persistent-decode): a persistent tt-metal program per chip of the 1x4 line,
driven through an L1 mailbox, streaming weights as bank-local strips.  Design and results:
~/flash-next-persistent/NOTES.md and spike-report.md on the QuietBox."""
