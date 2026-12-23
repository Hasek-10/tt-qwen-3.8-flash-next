"""Generate b1/unified_kernels/gdn_head.hpp from ttnn/fused/gdn_step/kernels/{reader,writer,compute}.cpp.

The code is copied verbatim; DEBUG_TAPS is dropped; the kernel_main() bodies become the RISCs' parts of GdnHead::Op; every
circular buffer becomes CT::cb0 plus its index there and the two semaphores CT::sem0 and CT::sem0 + 1; runtime arguments are
read through Args.  With the head split (GDN_SPLIT), the writer's gather semaphore is CT::gsem.  Usage: gen_gdn_head.py <gdn_step
kernels dir> <output .hpp>"""
import re
import sys
from pathlib import Path

src = Path(sys.argv[1])
reader, writer, compute = ((src / f).read_text() for f in ("reader.cpp", "writer.cpp", "compute.cpp"))


def drop_debug(s):
    out, skip = [], 0
    for ln in s.split("\n"):
        st = ln.strip()
        if not skip and st == "#ifdef DEBUG_TAPS":
            skip = 1
            continue
        if skip:
            if st.startswith("#if"):
                skip += 1
            elif st == "#endif":
                skip -= 1
            elif st == "#else" and skip == 1:
                raise RuntimeError("DEBUG_TAPS with an #else branch")
            continue
        out.append(ln)
    return "\n".join(out)


def body_of(s, name="void kernel_main() {"):
    i = s.index(name) + len(name)
    depth, j = 1, i
    while depth:
        depth += (s[j] == "{") - (s[j] == "}")
        j += 1
    return s[i : j - 1]


def namespace_block(s):
    return s[s.index("namespace {") + len("namespace {") : s.index("}  // namespace")]


def indent(s, n):
    pad = " " * n
    return "\n".join((pad + ln) if ln.strip() else "" for ln in s.split("\n"))


def one(s, old, new):
    assert s.count(old) == 1, (old, s.count(old))
    return s.replace(old, new)


# ---- reader (NCRISC)
rns = drop_debug(namespace_block(reader))
rns = one(rns, "constexpr uint32_t CB_P = 0, CB_S = 1, CB_T = 2, CB_Z = 3, CB_AB = 4, CB_DTNA = 5, CB_W = 6, CB_STATE = 7;\n"
          "constexpr uint32_t CB_MASK = 8, CB_SCALER = 9;\n", "")
rns = one(rns, "constexpr uint32_t SEM_READY = 0, SEM_VALID = 1, SMALL_COUNT = QKV_TILES + 1;", "constexpr uint32_t SMALL_COUNT = QKV_TILES + 1;")
rns = one(rns, "constexpr uint32_t packed_offset(", "FORCE_INLINE constexpr uint32_t packed_offset(")
rbody = drop_debug(body_of(reader))

# For a single pair, both cores have the identical CB addresses and one item.
# The receiver supplies S1,S2. Its READY now also acknowledges the remote copy.
ready = "            noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(SEM_READY)), 1);"
assert rbody.count(ready) == 1
rbody = rbody.replace(ready, """#ifdef PD_SHARE_CONV
#if GDN_SPLIT != 2 || !defined(GDN_STATE_LATE) || !defined(GDN_GATES_EARLY) || !defined(GDN_PACKED_TAPS)
#error PD_SHARE_CONV requires two packed partners with late state and early gates
#endif
            noc_async_read_set_trid(1);
            bool pushed = false;
            for (uint32_t t = 0; t < QKV_TILES; ++t) {
                if (!pushed && ncrisc_noc_read_with_transaction_id_flushed(noc_index, TRID_GATES)) {
                    push_gates();
                    pushed = true;
                }
                const uint64_t at = s1.get_noc_addr(ids[t], 0);
                const uint32_t offset = static_cast<uint32_t>(at) - s1_addr;
                const uint32_t dst = s_l1 + BF16_TILE + packed_offset(t);
                noc_async_read_one_packet_set_state(at, PACKED_ROWS_BYTES);
                noc_async_read_one_packet_with_state(s1_addr + offset, dst);
                noc_async_read_one_packet_with_state(s1_addr + offset + FACE_BYTES, dst + FACE_BYTES);
                noc_async_read_one_packet_with_state(s2_addr + offset, dst + BF16_TILE);
                noc_async_read_one_packet_with_state(s2_addr + offset + FACE_BYTES, dst + BF16_TILE + FACE_BYTES);
            }
            noc_async_read_set_trid(0);
            if (!pushed) {
                noc_async_read_barrier_with_trid(TRID_GATES);
                push_gates();
            }
            noc_async_read_barrier_with_trid(1);
            noc_async_write(s_l1 + BF16_TILE, get_noc_addr(sx, sy, s_l1 + BF16_TILE), 2 * BF16_TILE);
            noc_async_write_barrier();
#endif
""" + ready)
i = rbody.index("#ifdef GDN_GATES_FIRST", rbody.index(ready))
rbody = rbody[:i] + rbody[i:].replace("#ifdef GDN_GATES_FIRST", "#if defined(GDN_GATES_FIRST) && !defined(PD_SHARE_CONV)", 1)
a = rbody.index("            rows(s1_addr,")
b = rbody.index(";", rbody.index("rows(s2_addr,", a)) + 1
rbody = rbody[:a] + "#ifndef PD_SHARE_CONV\n" + rbody[a:b] + "\n#endif" + rbody[b:]
i = rbody.index("        cb_push_back(CB_P, 1);", rbody.index("if (!gates_pushed)"))
j = rbody.index("#else", rbody.index("            mcast_count(1);", i))
rbody = rbody[:i] + """#ifdef PD_SHARE_CONV
        // Both partners have one item. The two directions write disjoint slots,
        // so the sender can issue its three transfers while S1 and S2 return.
        mcast(p_l1, BF16_TILE);
        mcast(s_l1, BF16_TILE);
        mcast(t_l1, 4 * BF16_TILE);
        mcast_count(1);
        noc_semaphore_wait(ready, receivers);
        noc_semaphore_set(ready, 0);
        cb_push_back(CB_P, 1);
        cb_push_back(CB_S, 3);
        cb_push_back(CB_T, 4);
#else
""" + rbody[i:j] + "#endif\n" + rbody[j:]

# The route streams weights only after every head has completed every DRAM read.
# Move only that notification. State writes and the gated output retain their own barriers.
def insert_release(body, after, predicate):
    assert body.count(after) == 1
    pad = after[:len(after) - len(after.lstrip())]
    code = [
        "#ifdef PD_RELEASE_READS",
        'if constexpr (get_named_compile_time_arg_val("reads_signal") != 0) {',
        '    if (' + predicate + ') {',
        '        noc_semaphore_inc(get_noc_addr(get_named_compile_time_arg_val("hub_x"), get_named_compile_time_arg_val("hub_y"),',
        '            get_semaphore(get_named_compile_time_arg_val("reads_sem"))), 1);',
        '    }',
        '}',
        "#endif",
    ]
    return body.replace(after, after + "".join("\n" + pad + line for line in code))

rbody = insert_release(rbody, "    const uint32_t items = get_arg_val<uint32_t>(arg++);", "!items")
rbody = insert_release(rbody, "        noc_async_read_barrier_with_trid(TRID_SMALL);", "item + 1 == items")
rbody = insert_release(rbody, "            noc_async_read_barrier();", "item + 1 == items")

assert rbody.count("get_arg_val<uint32_t>(arg++)") == 25
rbody = rbody.replace("get_arg_val<uint32_t>(arg++)", "args[arg++]")
rbody = ("\n    constexpr uint32_t CB_P = CT::cb0 + 0, CB_S = CT::cb0 + 1, CB_T = CT::cb0 + 2, CB_Z = CT::cb0 + 3, CB_AB = CT::cb0 + 4;"
         "\n    constexpr uint32_t CB_DTNA = CT::cb0 + 5, CB_W = CT::cb0 + 6, CB_STATE = CT::cb0 + 7, CB_MASK = CT::cb0 + 8;"
         "\n    constexpr uint32_t CB_SCALER = CT::cb0 + 9, SEM_READY = CT::sem0, SEM_VALID = CT::sem0 + 1;" + rbody)

# ---- writer (BRISC)
wns = drop_debug(namespace_block(writer))
wns = one(wns, "constexpr uint32_t CB_OUTS = 25, CB_OUTG = 26, CB_OOWN = 29, CB_OG = 30, CB_DBG = 28;\n", "")
wns = one(wns, "constexpr uint32_t SEM_GATHER = 2;\n", "")
wns = one(wns, "constexpr uint32_t CB_QKV_W = 11, CB_QKVP_W = 31, QKV_TILES_W = 12;\n", "constexpr uint32_t QKV_TILES_W = 12;\n")
wns = one(wns, "HEADS = 12, HT = 4, DBG_TILES = 28;", "HEADS = 12, HT = 4;")
wbody = drop_debug(body_of(writer))

# The norm consumer waits for Q and K (eight tiles), then pops them before
# recurrence waits for V (four tiles). Retain the original 12-page reservation.
begin_qkv = wbody.index("            for (uint32_t t = 0; t < QKV_TILES_W;")
end_qkv = wbody.index("            cb_pop_front(CB_QKVP_W", begin_qkv)
wbody = wbody[:begin_qkv] + """#ifdef PD_QK_FIRST
            static_assert(QKV_TILES_W == 12 && HALF_ROW_BYTES == 32);
            auto expand = [&](uint32_t t) {
                const uint32_t row = (t / 8) * (2 * FACE_BYTES / 4) + (t % 8) * 16;
                const uint32_t tile = t * BF16_TILE / 4;
                #pragma GCC unroll 8
                for (uint32_t w = 0; w < 8; ++w) {
                    dst[tile + w] = src[row + w];
                    dst[tile + FACE_BYTES / 4 + w] = src[row + FACE_BYTES / 4 + w];
                }
            };
            for (uint32_t t = 0; t < 8; ++t) expand(t);
            cb_push_back(CB_QKV_W, 8);
            for (uint32_t t = 8; t < 12; ++t) expand(t);
            cb_push_back(CB_QKV_W, 4);
#else
""" + wbody[begin_qkv:end_qkv] + "#endif\n" + wbody[end_qkv:]

# The hub consumes only its own L1 copy. Acknowledge it after every owned
# row has landed. The ordinary output tensor still drains before CB release.
gated = "        cb_wait_front(CB_OUTG, HT);"
assert wbody.count(gated) == 1
mirror = "#ifdef GDN_OUT_HUB\n                {"
assert wbody.count(mirror) == 1
wbody = wbody.replace(mirror, "#if defined(GDN_OUT_HUB) && !defined(PD_HEAD_READY)\n                {")
# The OUTS reservation must survive until all state pages have landed.
# Keep the common final barrier for both tensors, including nonfinal items.
state_begin = wbody.index("        cb_wait_front(CB_OUTS, STATE_TILES);")
state_end = wbody.index("        noc_async_write_barrier();", state_begin)
issue = wbody[state_begin:state_end]
drain = wbody[state_end:wbody.index(gated, state_end)]
assert drain.strip() == "noc_async_write_barrier();\n        cb_pop_front(CB_OUTS, STATE_TILES);"
wbody = wbody.replace(issue + drain, issue + "#ifndef PD_STATE_TRID\n" + drain + "#endif\n")
pop = "        cb_pop_front(CB_OUTG, HT);"
assert wbody.count(pop) == 1
wbody = wbody.replace(pop, """#ifdef PD_STATE_TRID
        cb_pop_front(CB_OUTS, STATE_TILES);
#endif
""" + pop)
wbody = wbody.replace(gated, gated + """
#ifdef PD_HEAD_READY
#ifndef GDN_OUT_HUB
#error PD_HEAD_READY needs the GDN hub destination
#endif
        {
            const uint32_t l1 = get_read_ptr(CB_OUTG);
            for (uint32_t c = col0; c < col0 + NJ; ++c) {
                const uint32_t src = l1 + c * BF16_TILE;
                const uint64_t to = get_noc_addr(hub_x, hub_y, hub_slot + 64 * (head * HT + c));
#ifdef PD_STATE_TRID
                noc_async_write_one_packet_with_trid(src, to, HALF_ROW_BYTES, 1);
                noc_async_write_one_packet_with_trid(src + FACE_BYTES, to + HALF_ROW_BYTES, HALF_ROW_BYTES, 1);
#else
                noc_async_write(src, to, HALF_ROW_BYTES);
                noc_async_write(src + FACE_BYTES, to + HALF_ROW_BYTES, HALF_ROW_BYTES);
#endif
            }
#ifdef PD_STATE_TRID
            noc_async_write_set_trid(0);
#endif
            if (item + 1 == items) {
#ifdef PD_STATE_TRID
                noc_async_write_barrier_with_trid(1);
#else
                noc_async_write_barrier();
#endif
                noc_semaphore_inc(get_noc_addr(hub_x, hub_y, get_semaphore(get_named_compile_time_arg_val("handoff_sem"))), 1);
            }
        }
#endif""")
wbody += """
#ifdef PD_HEAD_READY
    if (!items) {
        noc_semaphore_inc(get_noc_addr(hub_x, hub_y, get_semaphore(get_named_compile_time_arg_val("handoff_sem"))), 1);
    }
    noc_async_atomic_barrier();
#endif
"""

assert "DEBUG" not in wbody and "dbg" not in wbody
wbody = wbody.replace("get_arg_val<uint32_t>(arg++)", "args[arg++]")
wbody = ("\n    constexpr uint32_t CB_OUTS = CT::cb0 + 25, CB_OUTG = CT::cb0 + 26, CB_OOWN = CT::cb0 + 29, CB_OG = CT::cb0 + 30;"
         "\n    constexpr uint32_t CB_QKV_W = CT::cb0 + 11, CB_QKVP_W = CT::cb0 + 31;  // the packed conv's (GDN_PACKED)"
         "\n    constexpr uint32_t SEM_GATHER = CT::gsem;" + wbody)

# ---- compute (TRISC)
cns = drop_debug(namespace_block(compute))
cb_line = re.search(r"constexpr uint32_t CB_P = 0,.*?CB_DBG = 28;\n", cns, re.S).group(0)
names = [(n, v) for n, v in re.findall(r"(CB_[A-Z0-9]+) = (\d+)", cb_line) if n != "CB_DBG"]
assert len(names) == 31
cns = one(cns, cb_line, "".join(f"static constexpr uint32_t {n} = CB0 + {v};\n" for n, v in names))
cns = one(cns, "constexpr uint32_t CB_OBF = CB_CONVSUM,", "static constexpr uint32_t CB_OBF = CB_CONVSUM,")
cns = one(cns, '#if defined(DEBUG_TAPS) && GDN_SPLIT > 1\n#error "DEBUG_TAPS with the head split"\n#endif\n', "")
for k in ("HT = 4;", "QKV_TILES = 12;", "STATE_TILES = 4 * NJ;", "SPLIT = GDN_SPLIT;", "NJ = 4 / SPLIT;", "CB_OO =", "EPS_1E6 =",
          "QK_SCALE =", "F_ONE ="):
    cns = one(cns, f"constexpr uint32_t {k}", f"static constexpr uint32_t {k}")
cns = cns.replace("\nALWI void ", "\nstatic ALWI void ")
assert "DEBUG" not in cns and "tap(" not in cns.replace("_tap", "")
cbody = drop_debug(body_of(compute))
cbody = one(cbody, "get_arg_val<uint32_t>(0)", "args[0]")
cbody = one(cbody, "get_arg_val<uint32_t>(1)", "args[1]")
for f in ("conv_silu(", "conv_silu_packed(", "l2_norm(", "l2_norms_paired(", "l2_norms_rne(", "gdn_rne_row(", "gate_scalars(", "recurrence(", "recurrence_merged(", "gated_norm("):
    cbody = re.sub(rf"(?<![\w:]){re.escape(f)}", f"K::{f}", cbody)
for n in [n for n, _ in names] + ["HT", "QKV_TILES", "STATE_TILES", "SPLIT"]:
    cbody = re.sub(rf"(?<!::)\b{n}\b", f"K::{n}", cbody)
cbody = "\n    using K = Kernel<CT::cb0>;" + cbody
# gdn_step sets up the norm weights and the reduce scalers once a program and never pops them; the block pops them when its
# run ends, so a core can run it again in the same launch (the next layer's step).  A single run is unchanged.
cbody = cbody.rstrip() + ("\n    cb_pop_front(K::CB_W, K::HT);  // the run's set-up, so the block can run again in this launch"
                          "\n    cb_pop_front(K::CB_SCALER, 2);\n")

out = f'''// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// GdnHead: one GDN decode step on a head core, for its (lane, value head) items, from the fused projection to the gated output,
// in the B1 unified-kernel format: conv + SiLU, the q/k l2 norms, the decay and write gates, the fp32 delta-rule state update,
// the read-out and the gated RMSNorm.  GENERATED by b1/tools/gen_gdn_head.py from ttnn/fused/gdn_step/kernels/reader.cpp
// (NCRISC), writer.cpp (BRISC) and compute.cpp (TRISC): their code verbatim without the DEBUG_TAPS taps, so the rounding is
// today's gdn_step.  Every circular buffer is CT::cb0 plus its index there (29 ids: 24 and 25 are one allocation), the head
// group's two semaphores are CT::sem0 and CT::sem0 + 1 (unused with one core a head), and the runtime arguments are read
// through Args (named args: the reader's own code has a local a).  A core may run the block more than once in a launch (one
// GDN layer's step after another): the compute pops what a run sets up once.  With the define GDN_SPLIT = X > 1 (the head
// split, one row) a value head runs on X cores of one head group, each owning 4 / X of its value tile columns; the writer
// gathers the head's o tiles over the group (buffers CT::cb0 + 29 and 30, semaphore CT::gsem).  Edit gdn_step and regenerate,
// not this file.
//
// Positional compile-time args are gdn_step's: NCRISC 0 rows, then the TensorAccessorArgs of projected, slot0..2, tap0..3,
// dtna, norm, state, newest; BRISC 0 rows, then those of state and out.  Runtime args are gdn_step's, in its order (see its
// kernels' headers).  The compute needs HiFi4, fp32 DST and UnpackToDestFp32 on CT::cb0 + 5, 7, 18, 19, 21 and 22, and the
// define INP_FLOAT32.
#pragma once

#include "block_common.hpp"

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"
#elif defined(COMPILE_FOR_TRISC)
#ifndef REDUCE_OP
#define REDUCE_OP (PoolType::SUM)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)
#endif
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/transpose.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#endif
#include "../../../ttnn/fused/kernels/zones.h"

namespace pd_blocks {{

#if defined(COMPILE_FOR_NCRISC)
namespace gdn_head_reader {{
{rns}
}}  // namespace gdn_head_reader
#elif defined(COMPILE_FOR_BRISC)
namespace gdn_head_writer {{
{wns}
}}  // namespace gdn_head_writer
#elif defined(COMPILE_FOR_TRISC)
namespace gdn_head_compute {{
using namespace ckernel;

template <uint32_t CB0>
struct Kernel {{
{indent(cns, 4)}
}};
}}  // namespace gdn_head_compute
#endif

struct GdnHead {{
    template <uint32_t cb0_, uint32_t sem0_>
    struct ReaderCTArgs {{
        static constexpr uint32_t cb0 = cb0_, sem0 = sem0_;
    }};
    template <uint32_t cb0_, uint32_t gsem_ = 0>
    struct WriterCTArgs {{
        static constexpr uint32_t cb0 = cb0_, gsem = gsem_;
    }};
    template <uint32_t cb0_>
    struct ComputeCTArgs {{
        static constexpr uint32_t cb0 = cb0_;
    }};

    template <typename CT, bool IsActiveCore>
    class Op {{
    public:
        FORCE_INLINE void operator()(Args args) {{
            if constexpr (IsActiveCore) {{
                run(args);
            }}
        }}

    private:
#if defined(COMPILE_FOR_NCRISC)
        static FORCE_INLINE void run(Args args) {{
            using namespace gdn_head_reader;
{indent(rbody, 8)}
        }}
#elif defined(COMPILE_FOR_BRISC)
        static FORCE_INLINE void run(Args args) {{
            using namespace gdn_head_writer;
{indent(wbody, 8)}
        }}
#elif defined(COMPILE_FOR_TRISC)
        static FORCE_INLINE void run(Args args) {{
            using namespace gdn_head_compute;
{indent(cbody, 8)}
        }}
#endif
    }};
}};

}}  // namespace pd_blocks
'''
out = re.sub(r"\n{3,}", "\n\n", out)
out = re.sub(r"\n\s*\n(\s*\})", r"\n\1", out)
Path(sys.argv[2]).write_text(out)
print("wrote", sys.argv[2], out.count("\n"), "lines")
