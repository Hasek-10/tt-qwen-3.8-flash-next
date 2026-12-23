// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The router's top-10 of 512 fp32 logits, split over the hub's five RISCs: each ranks one contiguous range into its
// own L1 record, BRISC ranks the last range and merges.  Integer compares only; the lower index wins a tie.
// Record (32 words): 0..9 keys descending, 10..19 ids, 31 the step that wrote it (+ 1).
#pragma once
#include <cstdint>

constexpr uint32_t RANK_PARTS = 5, RANK_LEN = 104;  // ranges 0..3 hold 104 logits, range 4 the last 96
constexpr uint32_t rank_len(uint32_t part) { return part + 1 < RANK_PARTS ? RANK_LEN : 512 - RANK_LEN * (RANK_PARTS - 1); }

// fp32 order as integer order
inline __attribute__((always_inline)) int32_t order_key(int32_t raw) {
    return raw ^ static_cast<int32_t>(static_cast<uint32_t>(raw >> 31) >> 1);
}

inline __attribute__((noinline)) void rank_part(const uint32_t* logits, uint32_t part, uint32_t records, uint32_t stamp) {
    int32_t key[11];
    uint32_t ids[11];
    const uint32_t first = part * RANK_LEN;
    const int32_t* p = reinterpret_cast<const int32_t*>(logits + first);
    const uint32_t len = rank_len(part);
#ifdef PD_TAIL_EARLY
    // A single inlined insertion site keeps the ten keys and their
    // indices visible to register allocation across candidates.
#pragma GCC unroll 10
    for (uint32_t j = 0; j < 10; ++j) {
        key[j] = static_cast<int32_t>(0x80000000u);
        ids[j] = 0;
    }
    auto insert = [&](int32_t k, uint32_t id) __attribute__((always_inline)) {
#pragma GCC unroll 9
        for (int j = 9; j > 0; --j) {
            if (key[j - 1] >= k) {
                key[j] = k;
                ids[j] = id;
                return;
            }
            key[j] = key[j - 1];
            ids[j] = ids[j - 1];
        }
        key[0] = k;
        ids[0] = id;
    };
#pragma GCC unroll 1
    for (uint32_t i = 0; i < len; ++i) {
        const int32_t k = order_key(p[i]);
        if (__builtin_expect(k > key[9], 0)) insert(k, first + i);
    }
#else
    uint32_t n = 0;
    int32_t floor_key = static_cast<int32_t>(0x80000000);
    auto insert = [&](uint32_t i, int32_t k) {
        if (k <= floor_key) {
            return;
        }
        uint32_t j = n < 10 ? n : 9;
        while (j > 0 && key[j - 1] < k) {
            key[j] = key[j - 1];
            ids[j] = ids[j - 1];
            --j;
        }
        key[j] = k;
        ids[j] = first + i;
        if (n < 10) {
            ++n;
        }
        if (n == 10) {
            floor_key = key[9];
        }
    };
    for (uint32_t i = 0; i < len; i += 4) {  // four loads in flight before the first compare
        const int32_t a = p[i], b = p[i + 1], c = p[i + 2], d = p[i + 3];
        const int32_t ka = order_key(a), kb = order_key(b), kc = order_key(c), kd = order_key(d);
        if (__builtin_expect(ka > floor_key, 0)) insert(i, ka);
        if (__builtin_expect(kb > floor_key, 0)) insert(i + 1, kb);
        if (__builtin_expect(kc > floor_key, 0)) insert(i + 2, kc);
        if (__builtin_expect(kd > floor_key, 0)) insert(i + 3, kd);
    }
#endif
    volatile uint32_t* out = reinterpret_cast<volatile uint32_t*>(records + part * 128);
#ifdef PD_TAIL_EARLY
#pragma GCC unroll 10
#endif
    for (uint32_t j = 0; j < 10; ++j) {
        out[j] = static_cast<uint32_t>(key[j]);
        out[10 + j] = ids[j];
    }
    out[31] = stamp;
}
