// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_rows, a row's aggregator on a core the launch otherwise leaves idle (BRISC alone): the QsaRowsAgg block
// (b1/unified_kernels/qsa_rows.hpp).  RT args: the block's.
#include "../../../unified_kernels/qsa_rows.hpp"

void kernel_main() {
    pd_blocks::QsaRowsAgg::Op<true> agg;
    agg(pd_blocks::Args{0});
}
