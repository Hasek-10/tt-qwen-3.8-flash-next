# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the generated one-row head transfers."""
from pathlib import Path
import shutil
import subprocess

import pytest

HEAD = (Path(__file__).parent / "b1/unified_kernels/gdn_head.hpp").read_text()


def test_qk_publish_bytes(tmp_path):
    """Compare both publication points to the old writer, including untouched padding."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("host C++ compiler unavailable")
    writer = HEAD.split("#ifdef PD_QK_FIRST", 1)[1].split("#endif", 1)[0]
    fast, old = writer.split("#else")
    src = r"""
#include <cassert>
#include <cstdint>
#include <cstring>
int main() {
    constexpr unsigned QKV_TILES_W=12, HALF_ROW_BYTES=32, BF16_TILE=2048, FACE_BYTES=512, CB_QKV_W=0;
    uint32_t src[512], expected[12*512]={}, actual[12*512]={};
    for (unsigned i=0; i<512; ++i) src[i]=0x90010001u+i;
    auto* dst=expected;
    unsigned pages=0;
    auto cb_push_back=[&](unsigned cb,unsigned size) {
        assert(cb==CB_QKV_W);
        if(dst==expected) {assert(size==12); return;}
        assert(size==(pages==0?8:4));
        pages+=size;
        assert(pages<=12 && !memcmp(expected, actual, pages*BF16_TILE));
        if(pages==8) assert(actual[8*512]==0);
    };
    """ + old + """
    dst=actual;
    """ + fast + """
    assert(pages==12);
}
"""
    exe = tmp_path / "qk"
    subprocess.run([compiler, "-std=c++17", "-x", "c++", "-", "-o", exe], input=src, text=True, check=True)
    subprocess.run([exe], check=True)


def test_state_is_held_until_final_drain():
    writer = HEAD.split("cb_wait_front(CB_OUTS, STATE_TILES);", 1)[1]
    begin = writer.index("noc_async_write_page(page, state,")
    done = writer.index("noc_async_write_barrier_with_trid(1);", begin)
    notify = writer.index('get_named_compile_time_arg_val("handoff_sem")', done)
    mirror = writer.index("noc_async_write_page(page, out,", notify)
    drain = writer.index("noc_async_write_barrier();", mirror)
    assert writer.count("noc_async_write_one_packet_with_trid(", begin, done) == 2
    assert writer.index("noc_async_write_set_trid(0);", begin) < done
    assert "#ifndef PD_STATE_TRID" in writer[begin:done]
    assert drain < writer.index("cb_pop_front(CB_OUTS,", drain) < writer.index("cb_pop_front(CB_OUTG,", drain)
