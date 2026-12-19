"""Generate b1/unified_kernels/gdn_rows_head.hpp from ttnn/fused/gdn_rows_scan/kernels/{reader,writer,compute}.cpp.

GdnRowsHead is production's verify-rows GDN program (gdn_rows_scan: R sequential tokens through one GDN layer, bitwise R
gdn_step calls, every prefix state written) as a B1 block, so the persistent path's head cores can run the MTP verify rows.  The
code is copied verbatim; DEBUG_TAPS is dropped; the kernel_main() bodies become the RISCs' parts of GdnRowsHead::Op; every
circular buffer becomes CT::cb0 plus its index there; the writer's exchange semaphore (gdn_rows_scan's semaphore 0) becomes
CT::xsem; runtime arguments are read through Args.  The compute pops the run's one-time set-up (norm weights, reduce scalers)
when it ends, so a core can run the block once a GDN layer in one launch (as gen_gdn_head.py does for GdnHead).

The generator refuses input it cannot parse whole: every substitution must match exactly once, and the counts of argument
reads, circular buffers and functions are checked.  Usage: gen_gdn_rows_head.py <gdn_rows_scan kernels dir> <output .hpp>"""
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
    if skip:
        raise RuntimeError("unterminated #ifdef DEBUG_TAPS")
    return "\n".join(out)


def body_of(s, name="void kernel_main() {"):
    if s.count(name) != 1:
        raise RuntimeError(f"expected one {name!r}")
    i = s.index(name) + len(name)
    depth, j = 1, i
    while depth:
        depth += (s[j] == "{") - (s[j] == "}")
        j += 1
    if s[j:].strip():
        raise RuntimeError("code after kernel_main()")
    return s[i : j - 1]


def namespace_block(s):
    if s.count("namespace {") != 1 or s.count("}  // namespace") != 1:
        raise RuntimeError("expected one anonymous namespace")
    return s[s.index("namespace {") + len("namespace {") : s.index("}  // namespace")]


def indent(s, n):
    pad = " " * n
    return "\n".join((pad + ln) if ln.strip() else "" for ln in s.split("\n"))


def one(s, old, new):
    if s.count(old) != 1:
        raise RuntimeError(f"expected exactly one {old!r}, found {s.count(old)}")
    return s.replace(old, new)


def count(s, what, n):
    if s.count(what) != n:
        raise RuntimeError(f"expected {n} x {what!r}, found {s.count(what)}")


def includes(s, prefix):
    return [ln for ln in s.split("\n") if ln.startswith(f'#include "{prefix}')]


# Every include must be one the header provides: the api headers, zones.h and row_mask.h.
known = {'#include "../../kernels/zones.h"', '#include "../../kernels/row_mask.h"', "#include <cstdint>"}
for text in (reader, writer, compute):
    for ln in text.split("\n"):
        if ln.startswith("#include") and not ln.startswith('#include "api/') and ln not in known:
            raise RuntimeError(f"unknown include {ln!r}")
compute_includes = includes(compute, "api/")
dm_includes = sorted(set(includes(reader, "api/")) | set(includes(writer, "api/")))

# ---- reader (NCRISC)
rns = drop_debug(namespace_block(reader))
rns = one(rns, "constexpr uint32_t CB_P = 0, CB_S = 1, CB_T = 2, CB_Z = 3, CB_AB = 4, CB_DTNA = 5, CB_W = 6, CB_STATE = 7;\n"
          "constexpr uint32_t CB_MASK = 8, CB_SCALER = 9, CB_GALL = 13, CB_BETA = 18, CB_DECAY = 19;\n", "")
rbody = drop_debug(body_of(reader))
count(rbody, "get_arg_val<uint32_t>(arg++)", 12)
rbody = rbody.replace("get_arg_val<uint32_t>(arg++)", "args[arg++]")
rbody = ("\n    constexpr uint32_t CB_P = CT::cb0 + 0, CB_S = CT::cb0 + 1, CB_T = CT::cb0 + 2, CB_Z = CT::cb0 + 3, CB_AB = CT::cb0 + 4;"
         "\n    constexpr uint32_t CB_DTNA = CT::cb0 + 5, CB_W = CT::cb0 + 6, CB_STATE = CT::cb0 + 7, CB_MASK = CT::cb0 + 8;"
         "\n    constexpr uint32_t CB_SCALER = CT::cb0 + 9, CB_GALL = CT::cb0 + 13, CB_BETA = CT::cb0 + 18, CB_DECAY = CT::cb0 + 19;"
         + rbody)

# ---- writer (BRISC)
wns = drop_debug(namespace_block(writer))
wns = one(wns, "constexpr uint32_t CB_OUTS = 25, CB_OUTG = 26, CB_DBG = 28, CB_OROWS = 29, CB_OBF = 31;\n", "")
wns = re.sub(r"constexpr uint32_t DBG_TILES = [^\n]*\n", "", wns, count=1)
if "DBG" in wns:
    raise RuntimeError("the writer's debug constants changed")
wbody = drop_debug(body_of(writer))
if "DEBUG" in wbody or "dbg" in wbody:
    raise RuntimeError("debug code outside DEBUG_TAPS in the writer")
count(wbody, "get_arg_val<uint32_t>(arg++)", 7)
wbody = wbody.replace("get_arg_val<uint32_t>(arg++)", "args[arg++]")
wbody = one(wbody, "get_semaphore(0)", "get_semaphore(CT::xsem)")
wbody = ("\n    constexpr uint32_t CB_OUTS = CT::cb0 + 25, CB_OUTG = CT::cb0 + 26, CB_OROWS = CT::cb0 + 29, CB_OBF = CT::cb0 + 31;"
         + wbody)

# ---- compute (TRISC)
cns = drop_debug(namespace_block(compute))
cb_lines = re.search(r"constexpr uint32_t CB_P = 0,.*?CB_OBF = 31;\n", cns, re.S).group(0)
names = [(n, v) for n, v in re.findall(r"(CB_[A-Z0-9]+) = (\d+)", cb_lines) if n != "CB_DBG"]
if len(names) != 31 or len({v for _, v in names}) != 31:
    raise RuntimeError(f"expected 31 distinct circular buffers in the compute, found {len(names)}")
cns = one(cns, cb_lines, "".join(f"static constexpr uint32_t {n} = CB0 + {v};\n" for n, v in names))
cns = one(cns, "constexpr uint32_t CB_NRMW = CB_SQ,", "static constexpr uint32_t CB_NRMW = CB_SQ,")
for k in ("ROWS = get_compile_time_arg_val(0);", "VBT = get_compile_time_arg_val(1);", "HT = 4;", "QK_TILES = 2 * HT;",
          "NT = QK_TILES + VBT;", "ST = HT * VBT;", "EPS_1E6 =", "QK_SCALE =", "F_ONE ="):
    cns = one(cns, f"constexpr uint32_t {k}", f"static constexpr uint32_t {k}")
if re.search(r"(?m)^constexpr", cns):
    raise RuntimeError("a compute constant the generator does not know")
functions = re.findall(r"\nALWI void (\w+)\(", cns)
if sorted(functions) != sorted(["conv_silu", "l2_norm", "k_columns", "gates_all", "recurrence", "gated_norm"]):
    raise RuntimeError(f"the compute's functions changed: {functions}")
cns = cns.replace("\nALWI void ", "\nstatic ALWI void ")
if "DEBUG" in cns or "tap(" in cns.replace("_tap", ""):
    raise RuntimeError("debug code outside DEBUG_TAPS in the compute")
cbody = drop_debug(body_of(compute))
cbody = one(cbody, "get_arg_val<uint32_t>(0)", "args[0]")
if "get_arg_val" in cbody:
    raise RuntimeError("the compute reads more runtime arguments")
for f in functions:
    cbody = re.sub(rf"(?<![\w:]){re.escape(f)}\(", f"K::{f}(", cbody)
for n in [n for n, _ in names] + ["ROWS", "VBT", "HT", "QK_TILES", "NT", "ST"]:
    cbody = re.sub(rf"(?<!::)\b{n}\b", f"K::{n}", cbody)
cbody = "\n    using K = Kernel<CT::cb0>;" + cbody
# gdn_rows_scan sets up the norm weights and the reduce scalers once a program and never pops them; the block pops them when its
# run ends, so a core can run it again in the same launch (the next GDN layer).  A single run is unchanged.
cbody = cbody.rstrip() + ("\n    cb_pop_front(K::CB_W, K::HT);  // the run's set-up, so the block can run again in this launch"
                          "\n    cb_pop_front(K::CB_SCALER, 2);\n")
for text in (rbody, wbody, cbody):
    if "get_arg_val" in text or "get_semaphore(0)" in text:
        raise RuntimeError("an argument or semaphore read was not substituted")

nl = "\n"
out = f'''// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// GdnRowsHead: the MTP verify rows of one GDN layer on a head core -- R sequential tokens (rows 0..R-1 of the projection tile)
// through the delta-rule recurrence for its (value head, state column block) items, in the B1 unified-kernel format: conv + SiLU
// and both l2 norms once over the 32-row tile, the gates of every row in one pass, then per row the fp32 state update and the
// read-out with the state carried in L1, every prefix state written (slot a = the state after a + 1 rows), and the gated
// RMSNorm once on the assembled o rows.  GENERATED by b1/tools/gen_gdn_rows_head.py from
// ttnn/fused/gdn_rows_scan/kernels/reader.cpp (NCRISC), writer.cpp (BRISC) and compute.cpp (TRISC): their code verbatim without
// the DEBUG_TAPS taps, so the rounding is production's gdn_rows_scan, which is bitwise R sequential gdn_step calls.  Every
// circular buffer is CT::cb0 plus its index there (31 ids, 0..31 without 28; 25 and 30 are one allocation), the column-block
// exchange semaphore is CT::xsem (unused with a whole head an item), and the runtime arguments are read through Args.  A core
// may run the block more than once in a launch (one GDN layer after another): the compute pops what a run sets up once.  Edit
// gdn_rows_scan and regenerate, not this file.
//
// Positional compile-time args are gdn_rows_scan's: NCRISC 0 rows, 1 vbt, then the TensorAccessorArgs of projected, history,
// tap0..3, dtna, norm, state; BRISC 0 rows, 1 vbt, then those of prefix and out; TRISC 0 rows, 1 vbt.  Runtime args are
// gdn_rows_scan's, in its order (see its kernels' headers).  The compute needs HiFi4, fp32 DST and UnpackToDestFp32 on
// CT::cb0 + 5, 7, 18, 19, 21, 22 and 30, and the define INP_FLOAT32.
#pragma once

#include "block_common.hpp"

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
{nl.join(dm_includes)}
#include "../../../ttnn/fused/kernels/row_mask.h"
#elif defined(COMPILE_FOR_TRISC)
#ifndef REDUCE_OP
#define REDUCE_OP (PoolType::SUM)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)
#endif
{nl.join(compute_includes)}
#endif
#include "../../../ttnn/fused/kernels/zones.h"

namespace pd_blocks {{

#if defined(COMPILE_FOR_NCRISC)
namespace gdn_rows_head_reader {{
{rns}
}}  // namespace gdn_rows_head_reader
#elif defined(COMPILE_FOR_BRISC)
namespace gdn_rows_head_writer {{
{wns}
}}  // namespace gdn_rows_head_writer
#elif defined(COMPILE_FOR_TRISC)
namespace gdn_rows_head_compute {{
using namespace ckernel;

template <uint32_t CB0>
struct Kernel {{
{indent(cns, 4)}
}};
}}  // namespace gdn_rows_head_compute
#endif

struct GdnRowsHead {{
    template <uint32_t cb0_, uint32_t sem0_ = 0>
    struct ReaderCTArgs {{
        static constexpr uint32_t cb0 = cb0_, sem0 = sem0_;  // sem0: unused, the shape of GdnHead's
    }};
    template <uint32_t cb0_, uint32_t xsem_ = 0>
    struct WriterCTArgs {{
        static constexpr uint32_t cb0 = cb0_, xsem = xsem_;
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
            using namespace gdn_rows_head_reader;
{indent(rbody, 8)}
        }}
#elif defined(COMPILE_FOR_BRISC)
        static FORCE_INLINE void run(Args args) {{
            using namespace gdn_rows_head_writer;
{indent(wbody, 8)}
        }}
#elif defined(COMPILE_FOR_TRISC)
        static FORCE_INLINE void run(Args args) {{
            using namespace gdn_rows_head_compute;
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
