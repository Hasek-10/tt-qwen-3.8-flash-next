// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_rows, the commit on the hub core (BRISC alone): the QsaRowsCommit block (b1/unified_kernels/qsa_rows.hpp).  RT args: the
// block's.
#include "../../../unified_kernels/qsa_rows.hpp"

void kernel_main() {
    pd_blocks::QsaRowsCommit::Op<true> commit;
    commit(pd_blocks::Args{0});
}
