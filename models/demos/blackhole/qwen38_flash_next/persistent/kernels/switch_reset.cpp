// SPDX-License-Identifier: Apache-2.0
// Initialize this core's allocated hub shard. Apply the sparse constant runs only after zeroing.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t bytes = get_compile_time_arg_val(0);
    constexpr uint32_t max_runs = get_compile_time_arg_val(1);
    const uint32_t base = get_arg_val<uint32_t>(0);
    const uint32_t runs = get_arg_val<uint32_t>(1);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t offset = 0; offset < bytes; offset += MEM_ZEROS_SIZE) {
        uint32_t left = bytes - offset;
        noc_async_read(zeros, base + offset, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    for (uint32_t i = 0; i < runs && i < max_runs; ++i) {
        const uint32_t start = get_arg_val<uint32_t>(2 + 3 * i);
        const uint32_t count = get_arg_val<uint32_t>(3 + 3 * i);
        const uint32_t value = get_arg_val<uint32_t>(4 + 3 * i);
        if (start >= bytes / 4 || count > bytes / 4 - start) {
            return;
        }
        for (uint32_t j = 0; j < count; ++j) {
            words[start + j] = value;
        }
    }
}
