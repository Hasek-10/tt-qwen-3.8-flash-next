// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Rebuild the QSA scratch area and clear rings at the chunk handoff.
void kernel_main() {
    const uint32_t base = get_arg_val<uint32_t>(0);
    const uint32_t bytes = get_arg_val<uint32_t>(1);
    const uint32_t runs = get_arg_val<uint32_t>(2);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t offset = 0; offset < bytes; offset += MEM_ZEROS_SIZE) {
        const uint32_t left = bytes - offset;
        noc_async_read(zeros, base + offset, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < runs; ++i) {
        auto* ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(3 + 3*i));
        const uint32_t count = get_arg_val<uint32_t>(4 + 3*i);
        const uint32_t value = get_arg_val<uint32_t>(5 + 3*i);
        for (uint32_t j = 0; j < count; ++j) ptr[j] = value;
    }
}
