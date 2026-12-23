// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The route at several rows (the MTP verify pass, NOTES 29b): where the route hubs (RouteHub with rows > 1, one a row) meet
// the fabric core (RouteFabric).  The fabric core holds a shard of the hub region tensor, so a region offset is the same
// address on it and on every hub.  The offsets below are in the fabric core's shard, which runs no hub code.  They start at
// RF_BASE, above the one-row QSA launch's broadcast region (qc_common.h QC_REGION, 32,768 bytes at the region's base on every
// core but CTRL and the QSA hub): the one-row program runs between the row launches and writes there on this core (QC_COMPLETE
// at 64, QC_PARAM at 128), and the counts and RF_DONE are read before this launch writes them (b1/ROWS_PROGRAM.md rule 2).
#pragma once

#include <cstdint>

namespace pd_blocks::route_rows {

constexpr uint32_t RF_MAX_ROWS = 5;
constexpr uint32_t RF_BASE = 32768;          // qc_common.h QC_REGION
constexpr uint32_t RF_COUNT = RF_BASE + 64;  // word r: row r's handoffs so far (raised by its hub)
constexpr uint32_t RF_DONE = RF_BASE + 96;   // the fabric core's NCRISC has seen every row's stop
// descriptor j = 2 r + (handoff & 1) of row r, 16 bytes: the destination (the address the payload had on the sending hub,
// which is where it goes on the other chips' hubs of the row), the bytes (0: the row's stop), the counter it raises there
constexpr uint32_t RF_DESC = RF_BASE + 128;
constexpr uint32_t RF_SLOTS = RF_BASE + 1024;  // payload slot j, RF_SLOT_BYTES apart
constexpr uint32_t RF_SLOT_BYTES = 10240;  // the largest exchange (X4)
static_assert(RF_DESC + 16 * 2 * RF_MAX_ROWS <= RF_SLOTS, "the descriptors end before the slots");

}  // namespace pd_blocks::route_rows
