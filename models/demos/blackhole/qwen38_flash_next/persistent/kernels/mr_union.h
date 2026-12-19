// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Several rows a step: the union of the rows' ten experts.  One word an expert: bits 0-8 its id, then four bits a row:
// the expert's place in that row's ten, or 15 when the row did not choose it.  Order: first appearance, rows in order,
// places in order.  No device dependency: the tests build this file for the host.
#pragma once
#include <cstdint>

constexpr uint32_t MR_MAX_ROWS = 5, MR_PICKS = 10, MR_NOT_CHOSEN = 0xF;

inline __attribute__((always_inline)) uint32_t mr_id(uint32_t word) { return word & 0x1FF; }
inline __attribute__((always_inline)) uint32_t mr_place(uint32_t word, uint32_t row) { return (word >> (9 + 4 * row)) & 0xF; }

// ids: rows x stride words, the first ten of each row its experts (distinct within a row).  out: the count, then the
// words.  seen: 512 bytes of scratch.  Returns the count.
inline uint32_t mr_merge(const uint32_t* ids, uint32_t rows, uint32_t stride, volatile uint32_t* out, uint32_t* seen) {
    for (uint32_t i = 0; i < 128; ++i) {
        seen[i] = 0;
    }
    uint8_t* at = reinterpret_cast<uint8_t*>(seen);  // 1 + the expert's index in the union
    uint32_t words[MR_MAX_ROWS * MR_PICKS];
    uint32_t n = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t p = 0; p < MR_PICKS; ++p) {
            const uint32_t id = ids[r * stride + p] & 0x1FF;
            uint32_t k = at[id];
            if (k == 0) {
                words[n] = id | (0xFFFFFu << 9);
                k = at[id] = static_cast<uint8_t>(++n);
            }
            const uint32_t shift = 9 + 4 * r;
            words[k - 1] = (words[k - 1] & ~(0xFu << shift)) | (p << shift);
        }
    }
    for (uint32_t i = 0; i < n; ++i) {
        out[1 + i] = words[i];
    }
    out[0] = n;
    return n;
}
