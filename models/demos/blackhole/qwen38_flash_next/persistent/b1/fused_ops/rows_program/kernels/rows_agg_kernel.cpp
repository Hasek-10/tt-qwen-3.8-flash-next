// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// rows_program (P_R) as one program, a row's aggregator (BRISC alone): qsa_rows_agg_kernel.cpp with a first runtime word that
// says whether the launch is a QSA layer's (1) or a GDN layer's (0: nothing to do, the other arguments zeros), so that both
// kinds of launch at R rows are one program (rows_program/one.py).  RT args: 0 that word; 1.. the QsaRowsAgg block's.
#include "../../../unified_kernels/qsa_rows.hpp"

void kernel_main() {
    if (get_arg_val<uint32_t>(0) == 0) {
        return;
    }
    pd_blocks::QsaRowsAgg::Op<true> agg;
    agg(pd_blocks::Args{1});
}
