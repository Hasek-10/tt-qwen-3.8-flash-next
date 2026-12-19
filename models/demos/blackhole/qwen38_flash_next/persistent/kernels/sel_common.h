// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA measurement B: the top-K blocks of N scores held on P cores, as an exact radix select.  A score is a BF16 bit
// pattern; `sel_key` maps it to a 16-bit integer in the same order.  Four rounds of a 16-bin histogram fix the 16 bits of
// the K-th largest key from the top nibble down: a scan core counts its keys that carry the nibbles fixed so far, the
// hub sums the counts and picks the bin holding the K-th.  A last pass emits every block above that key and, of the
// blocks equal to it, the first `quota` in core order (so the lowest block numbers when the cores hold ascending
// slices).  Offsets are in every core's slot, the same address on every core; all are multiples of 64.
#pragma once

#include "pd_common.h"

constexpr uint32_t SEL_ROUNDS = 4;
constexpr uint32_t SEL_GO = 0;         // the round counter the hub multicasts: r + 1 starts round r, ROUNDS + 1 the emit
constexpr uint32_t SEL_SCRATCH = 64;   // hub: the multicast's source word
constexpr uint32_t SEL_PARAM = 128;    // word 0 the nibbles fixed so far (at the emit, the key); from +16 a u16 quota a core
constexpr uint32_t SEL_STAMP = 256;    // wall clock stamps
constexpr uint32_t SEL_HIST = 320;     // scan core: this round's 16 u16 counts
constexpr uint32_t SEL_RES = 384;      // scan core: word 0 the number chosen, from +64 their u16 block numbers
constexpr uint32_t SEL_KEYS = 4096;    // scan core: its u16 scores
constexpr uint32_t SEL_HUB_HIST = 8192;  // hub: 64 bytes a (round, core)

FORCE_INLINE uint32_t sel_key(uint32_t bits) {
    return (bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits << 16) >> 31) | 0x8000u)) & 0xFFFFu;
}
