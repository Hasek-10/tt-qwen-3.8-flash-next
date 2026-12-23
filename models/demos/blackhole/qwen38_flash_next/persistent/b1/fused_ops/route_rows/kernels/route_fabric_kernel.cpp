// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The route at several rows, the fabric core: the RouteFabric block (b1/unified_kernels/route_fabric.hpp) alone, from runtime
// argument 0 on each RISC.  Named CT args (NCRISC and BRISC): rf_rows, rf_max_payload.  RT args: the block's.
#include "../../../unified_kernels/route_fabric.hpp"

namespace blk = pd_blocks;
#define CTA(name) get_named_compile_time_arg_val(name)

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
    using CT = blk::RouteFabric::CTArgs<CTA("rf_rows"), CTA("rf_max_payload")>;
    blk::RouteFabric::Op<CT, true> fabric;
    fabric(blk::Args{0});
#endif
}
