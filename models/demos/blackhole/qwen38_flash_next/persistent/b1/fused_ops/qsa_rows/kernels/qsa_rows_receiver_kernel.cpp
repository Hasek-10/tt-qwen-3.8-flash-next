// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_rows, the probe's stand-in for a route hub that takes a row's output (BRISC alone): the QsaRowsReceiver block
// (b1/unified_kernels/qsa_rows.hpp).  RT args: the block's.
#include "../../../unified_kernels/qsa_rows.hpp"

void kernel_main() {
    pd_blocks::QsaRowsReceiver::Op<true> receiver;
    receiver(pd_blocks::Args{0});
}
