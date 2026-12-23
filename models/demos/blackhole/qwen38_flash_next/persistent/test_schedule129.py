# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Check both device directions at the QSA bypass boundary and GO protocol."""
from pathlib import Path
import shutil
import subprocess

import pytest

HERE = Path(__file__).parent
BLOCKS = HERE / "b1/unified_kernels"


def test_local_list_and_rounds(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("host compiler unavailable")
    hub = (BLOCKS / "qsa_hub.hpp").read_text()
    common = (HERE / "kernels/qc_common.h").read_text()
    kept = common[common.index("bool qc_all_kept("):common.index("FORCE_INLINE uint32_t qc_key")]
    fast = hub[hub.index("const uint32_t blocks = (position"):hub.index("} else\n#endif", hub.index("const uint32_t blocks = (position"))]
    skip = hub[hub.index("auto nc_skips"):hub.index("#ifdef PD_FRONT", hub.index("auto nc_skips"))]
    streamer = (BLOCKS / "qsa_streamer.hpp").read_text()
    first = streamer.index("const uint32_t local_count")
    direct = streamer[first:streamer.index("} else", first)]
    source = r"""
#include <cassert>
#include <cstdint>
#include <cstring>
#define tt_l1_ptr
#define PD_QSA_LOCAL_LIST
""" + kept + r"""
int main() {
    constexpr uint32_t RING=4, QH_XI_STRIDE=1088, QH_XI=0, QH_PARAM=0, QH_POS=0;
    constexpr uint32_t XB=2, QC_ROUNDS=4, NX=8, QSTEP_ARGS=32, Q_TAIL=4, QC_POS_DEVICE=~0u;
    uint16_t region[4][544];
    uintptr_t base = reinterpret_cast<uintptr_t>(region);
    uint32_t args[128]={}, stamp[32]={}, nc_flag=0;
    auto invalidate_l1_cache=[](){};
    unsigned marker=0;
    auto pd_store=[&](uintptr_t dst, uint32_t value){if(dst==base+8) marker=value;};
    unsigned position;
    auto pd_load=[&](uintptr_t){return position;};
    """ + skip + r"""
    for (position=0; position<300; ++position) for (unsigned k : {0u, 31u, 32u, 64u, 512u}) {
        const bool all_kept=qc_all_kept(position,k);
        args[6]=k;
        unsigned n=(position+1)/4, x=6, marks=0;
        auto mark=[&](){++marks;};
        memset(region, 0xff, sizeof(region));
        """ + fast + r"""
        }
        const bool local=n<=32 && (n==0 || k>=32);
        assert(x==6+local && marks==2*local);
        for (unsigned step : {0u,1u}) for (unsigned src : {0u, QC_POS_DEVICE}) {
            args[10+step*32]=position;
            args[10+step*32+Q_TAIL]=src;
            for (unsigned i=0;i<NX;++i)
                assert(nc_skips(step*NX+i)==(i==6 ? local : i>=2 && i<6 && all_kept));
        }
        if (local) {
            assert(marker==n+1 && stamp[26]==n);
            for (unsigned j=0;j<40;++j) {
                unsigned turn=0, mine[1]={}, expected=n, n=0, QC_PARAM=0;
                auto pd_load=[&](uintptr_t){return marker;};
                """ + direct + r"""
                }
                assert(turn==expected && n==(j<expected));
                if(n) assert(mine[0]==(j | (4u<<16)));
            }
        }
    }
}
"""
    exe = tmp_path / "boundaries"
    subprocess.run([compiler, "-include", "initializer_list", "-std=c++17", "-x", "c++", "-", "-o", exe],
                   input=source, text=True, check=True)
    subprocess.run([exe], check=True)
