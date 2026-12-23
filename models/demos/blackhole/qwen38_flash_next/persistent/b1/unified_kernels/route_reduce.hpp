// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The route at several rows, stage S2 (b1/REDUCE.md): the switch.  ROUTE_REDUCE is a define whose value is a mask of the bits
// below; a launch at several rows gives it to every kernel of its route (the streamers', the hubs' and the fabric core's).
// Without the define every build is today's: each change sits in an `if constexpr (RR_ON(...))` that is then false, or behind
// `#ifdef ROUTE_REDUCE`.  Every bit changes only who sends what where and when; no sum changes its operands or its order, so
// every row's residual stays bit-equal to its one-row launch.
#pragma once

#include <cstdint>

namespace pd_blocks::route_reduce {

// The union where it is used: each hub multicasts its ten to its own row's ids words with its own ids GO (as one row's hub
// does), and every streamer's reader merges the rows' tens itself (mr_union.h), so the experts' stream starts without hub 0's
// merge and multicast.  The reader then raises RR_READY in the union's 256 bytes for its compute.
constexpr uint32_t RR_UNION = 1;
// X4 as slices: a chip needs only its own 640 values of another chip's partial, so the fabric core sends each other chip only
// that chip's quarter of each row's X4 payload, one unicast packet each, which raises the hub's arrival counter by the packets
// of the whole payload (the hub's count is today's).  The busiest link carries a third of the bytes.
constexpr uint32_t RR_X4 = 2;
// The down projection as its units land: a column's place waits only for its own W2 unit (the units land in the union's order),
// and the columns are rows-major (row r's two outputs together), so the first rows' columns run while the last row's units
// stream.  Each column sums its row's ten experts in place order, then the shared down, as before.
constexpr uint32_t RR_W2 = 4;
// The hubs take turns: at several rows each hub multicasts its row's part of a phase and that row's GO to the same rectangles,
// and issued together those path-reserved multicasts hold each other up (NOTES 8q).  With this bit a hub's event (a phase's
// multicasts and its GO) waits until the hub of the row before has had its own acknowledged, so one hub multicasts at a time,
// in row order (route_hub.hpp's turn_take and turn_pass).
constexpr uint32_t RR_TURN = 8;
// h in one multicast: the hub puts the four chips' block outputs (h, 1280 bytes each in its X3 slots) side by side in its own
// L1 first, then multicasts the 5120 bytes once a rectangle, not four times (route_hub.hpp's h_cat).
constexpr uint32_t RR_H1 = 16;
constexpr uint32_t RR_ALL = RR_UNION | RR_X4 | RR_W2 | RR_TURN | RR_H1;
// One issuer: hub 0 multicasts every row's events (route_hub.hpp's one_mc, one_signal and one_rows).  The other hubs hand an
// event's bytes to their slots in hub 0's staging buffer (RR_ONE_CB) and raise a count there, so no two hubs multicast at once
// and no event waits for another hub's acknowledgements.  It replaces RR_TURN, and it is outside RR_ALL, so that a build with
// "all" keeps its binaries.
constexpr uint32_t RR_ONE = 32;
constexpr uint32_t RR_ONE_CB = 18;  // RR_ONE: hub 0's staging, a buffer on every hub after layer.HUB_CBS' ids (0 to 17)
// With RR_ONE only: hub 0 sends the other rows' parts of an event in groups, every row whose part has come, behind one flush
// (route_hub.hpp's one_group), instead of each row's bytes and GO behind a flush each.
constexpr uint32_t RR_GROUP = 64;
// With RR_ONE only: hub 0 records a row's pieces of an event joined where a piece's destination continues the piece before
// (route_hub.hpp's one_mc).  The other hubs write an event's pieces side by side in their slots, so a joined piece is
// contiguous at both ends: PRE's four 3072-byte parts go to a rectangle in one multicast, not four.
constexpr uint32_t RR_JOIN = 128;
// With RR_ONE only, not with RR_GROUP: hub 0 sends a row's bytes to each rectangle linked (the NoC keeps their path for the
// next command), flushes, then sends the row's GO to that rectangle, which ends the chain (route_hub.hpp's one_link).
constexpr uint32_t RR_LINK = 256;
// With RR_ONE and RR_LINK: a second issuer.  Hub 0's NCRISC sends the last R / 2 rows' parts of every event on NoC 0 while its
// BRISC sends the other rows' on NoC 1, from descriptors the BRISC posts at each event's GO (route_hub.hpp's two_post,
// two_serve).  A row's parts always come from the same RISC.  The staging buffer is one page longer (the descriptors).
constexpr uint32_t RR_TWO = 512;

// RR_UNION: the word in the streamers' union area (the 256 bytes after the rows' regions: the count, then up to 50 words) that
// the reader sets to s + 1 once step s's union is in; the writer clears it at the end of the launch.
constexpr uint32_t RR_READY = 240;

#ifdef ROUTE_REDUCE
constexpr uint32_t RR = ROUTE_REDUCE;
static_assert((RR & ~(RR_ALL | RR_ONE | RR_GROUP | RR_JOIN | RR_LINK | RR_TWO)) == 0, "ROUTE_REDUCE: a mask of the RR_ bits");
static_assert((RR & RR_TURN) == 0 || (RR & RR_ONE) == 0, "ROUTE_REDUCE: RR_ONE replaces RR_TURN");
static_assert((RR & RR_GROUP) == 0 || (RR & RR_ONE) != 0, "ROUTE_REDUCE: RR_GROUP is RR_ONE's");
static_assert((RR & (RR_JOIN | RR_LINK)) == 0 || (RR & RR_ONE) != 0, "ROUTE_REDUCE: RR_JOIN and RR_LINK are RR_ONE's");
static_assert((RR & RR_LINK) == 0 || (RR & RR_GROUP) == 0, "ROUTE_REDUCE: RR_LINK and RR_GROUP send the rows' parts two ways");
static_assert((RR & RR_TWO) == 0 || (RR & (RR_ONE | RR_LINK)) == (RR_ONE | RR_LINK), "ROUTE_REDUCE: RR_TWO is RR_ONE's with RR_LINK");
#define RR_ON(bit) ((pd_blocks::route_reduce::RR & (pd_blocks::route_reduce::bit)) != 0)
#else
#define RR_ON(bit) false
#endif

}  // namespace pd_blocks::route_reduce
