"""Generate the two hub blocks of the persistent decode from today's hub kernels:

    b1/unified_kernels/route_hub.hpp   from kernels/fl_hub_dm.cpp (NCRISC and BRISC) and kernels/fl_hub_compute.cpp (TRISC)
    b1/unified_kernels/qsa_hub.hpp     from kernels/qc_hub_dm.cpp (NCRISC and BRISC) and kernels/qc_hub_compute.cpp (TRISC)

usage: gen_hubs.py <persistent/kernels dir> <output dir>

Why a generator and not a hand port: the fused launches must run the same code as today's hub kernels, bit for bit, and must
not drift from them when they change (BUILDER-NOTES lessons 10 and 19).  So the code is copied, and every change to it is
either one of three mechanical rewrites or one of a list of anchored substitutions, each of which must match the source
exactly as often as stated, or the generator stops:

  1. Preprocessor conditionals are parsed whole (``#if``, ``#ifdef``, ``#ifndef``, ``#elif``, ``#else``, ``#endif``; anything else
     that starts with ``#if`` stops the generator).  Every symbol in a condition must be known.  A condition is resolved here if
     it reads only *fixed* symbols (the decode step's configuration, the same in every launch: ``ONESHOT``, ``PAIRS = 1``,
     ``RUN_STEPS``, ``FRONT``, ``STEP``), kept as a preprocessor conditional if it reads only *kept* symbols (the RISC selectors and
     the debug build's ``CHECK_STEPS``), and turned into a C++ ``if`` if it reads a *variant* symbol (``TAIL_READ``, ``GDN_PROJ``,
     ``GDN_OUT``, ``INPUT_SEM``, ``READS_SEM``, ``HANDOFF_SEM``).  A condition that mixes kept and variant symbols stops the
     generator.
  2. A variant symbol becomes ``RH_ON(F_...)`` (``QH_ON(Q_...)`` in the QSA hub): true when the block was compiled with that
     variant (the compile-time mask ``CT::has``, so a build of one variant folds the other branches away and is the size of
     today's kernel) and the step's runtime flags word has it.  The all-variants build (``has`` = every bit) is the binary a
     program that stays loaded across layers runs.
  3. ``get_arg_val<uint32_t>(i)`` in a kernel's body becomes ``args[i]`` (``pd_blocks::Args``), so the block's arguments start
     wherever its kernel puts them; a step's block of arguments is an ``Args`` of its own (``xs`` / ``fa``), which is what a layer
     table page replaces (STAGE3.md).

The substitutions (``ROUTE_DM``, ``ROUTE_COMPUTE``, ``QSA_DM``, ``QSA_COMPUTE`` below) do what a runtime branch cannot do by itself:
a step's own arguments and flags (today one launch has one variant; a loaded program runs a different variant at each step),
counters that run on over steps of different kinds (running totals in place of ``count * (s + 1)``), the semaphore ids as
compile-time arguments, and the steps loop of the QSA hub.  Each is commented where it is defined.  Everything else is the
source verbatim (indentation aside).

The rounding is today's: no arithmetic is touched, only which code runs and where its arguments come from.  A one-step launch
of the block runs the same operations, in the same order, as the variant of today's kernel its flags name, with one exception
in protocol only: the route hub's compute, not BRISC, acknowledges the tail read's injection page (it is RUN_STEPS's form, the
only one that is correct over several steps, BUILDER-NOTES lesson 1), and the block drains that page at its end (lesson 2).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# ------------------------------------------------------------------------------------------------ preprocessor conditionals


class GenError(RuntimeError):
    pass


TOKEN = re.compile(r"\s*(defined|[A-Za-z_]\w*|\d+|&&|\|\||==|!=|<=|>=|[()!<>])")


def tokenize(expr: str) -> list[str]:
    out, at = [], 0
    expr = expr.split("//")[0].strip()
    while at < len(expr):
        m = TOKEN.match(expr, at)
        if not m:
            raise GenError(f"cannot parse the condition {expr!r} at {expr[at:]!r}")
        out.append(m.group(1))
        at = m.end()
    return out


class Cond:
    """A conditional's expression, evaluated against the symbol classes.  ``value`` is True/False when it reads fixed symbols
    only, or None; ``cpp`` is the C++ expression when it reads variant symbols; ``kept`` is set when it reads kept symbols."""

    def __init__(self, tokens: list[str], cls):
        self.t, self.i, self.cls = tokens, 0, cls
        self.kept = self.variant = False
        node = self.or_()
        if self.i != len(self.t):
            raise GenError(f"trailing tokens in condition {' '.join(self.t)}")
        if self.kept and self.variant:
            raise GenError(f"condition {' '.join(self.t)} mixes kept and variant symbols")
        self.node = node

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def eat(self, tok=None):
        v = self.peek()
        if v is None or (tok is not None and v != tok):
            raise GenError(f"expected {tok!r} in {' '.join(self.t)}")
        self.i += 1
        return v

    def or_(self):
        parts = [self.and_()]
        while self.peek() == "||":
            self.eat()
            parts.append(self.and_())
        return parts[0] if len(parts) == 1 else ("or", parts)

    def and_(self):
        parts = [self.unary()]
        while self.peek() == "&&":
            self.eat()
            parts.append(self.unary())
        return parts[0] if len(parts) == 1 else ("and", parts)

    def unary(self):
        if self.peek() == "!":
            self.eat()
            return ("not", self.unary())
        left = self.primary()
        if self.peek() in ("==", "!=", "<", ">", "<=", ">="):
            op = self.eat()
            return ("cmp", op, left, self.primary())
        return left

    def primary(self):
        tok = self.eat()
        if tok == "(":
            node = self.or_()
            self.eat(")")
            return node
        if tok == "defined":
            if self.peek() == "(":
                self.eat("(")
                name = self.eat()
                self.eat(")")
            else:
                name = self.eat()
            return ("defined", self.symbol(name))
        if tok.isdigit():
            return ("num", int(tok))
        return ("value", self.symbol(tok))

    def symbol(self, name):
        kind = self.cls(name)
        if kind == "kept":
            self.kept = True
        elif kind == "variant":
            self.variant = True
        return name


class Symbols:
    def __init__(self, fixed: dict, variant: dict, kept: set):
        self.fixed, self.variant, self.kept = fixed, variant, kept

    def cls(self, name):
        if name in self.fixed:
            return "fixed"
        if name in self.variant:
            return "variant"
        if name in self.kept:
            return "kept"
        raise GenError(f"unknown symbol {name} in a preprocessor condition: classify it in the generator")

    def fold(self, node):
        """-> a Python value (bool/int) when the node reads fixed symbols only, else a C++ string."""

        kind = node[0]
        if kind == "num":
            return node[1]
        if kind == "defined":
            name = node[1]
            if name in self.fixed:
                return self.fixed[name] is not None
            return self.variant[name]
        if kind == "value":
            name = node[1]
            if name in self.fixed:
                if self.fixed[name] is None:
                    raise GenError(f"{name} is fixed as undefined but its value is read")
                return self.fixed[name]
            raise GenError(f"the value of variant symbol {name} is read in a condition")
        if kind == "not":
            v = self.fold(node[1])
            return (not v) if not isinstance(v, str) else f"!{v}"
        if kind == "cmp":
            a, b = self.fold(node[2]), self.fold(node[3])
            if isinstance(a, str) or isinstance(b, str):
                raise GenError("a comparison on a variant symbol")
            return {"==": a == b, "!=": a != b, "<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[node[1]]
        if kind in ("and", "or"):
            vals = [self.fold(p) for p in node[1]]
            consts = [v for v in vals if not isinstance(v, str)]
            exprs = [v for v in vals if isinstance(v, str)]
            if kind == "and":
                if any(not v for v in consts):
                    return False
                if not exprs:
                    return True
                return exprs[0] if len(exprs) == 1 else "(" + " && ".join(exprs) + ")"
            if any(consts):
                return True
            if not exprs:
                return False
            return exprs[0] if len(exprs) == 1 else "(" + " || ".join(exprs) + ")"
        raise GenError(f"bad node {node}")


DIRECTIVE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$")


def parse_groups(lines: list[str]):
    """-> a list of items: a str (one line) or a group {"branches": [(kind, expr, [items])], "end": line}.  Fails on an
    unbalanced conditional."""

    root: list = []
    stack = [root]
    groups = []
    for ln in lines:
        m = DIRECTIVE.match(ln)
        if not m:
            if re.match(r"^\s*#\s*if", ln):
                raise GenError(f"unparsed conditional {ln!r}")
            stack[-1].append(ln)
            continue
        kind, rest = m.group(1), m.group(2).strip()
        if kind in ("if", "ifdef", "ifndef"):
            g = {"branches": [(kind, rest, [], ln)]}
            stack[-1].append(g)
            groups.append(g)
            stack.append(g["branches"][-1][2])
        elif kind in ("elif", "else"):
            if not groups:
                raise GenError(f"#{kind} without #if: {ln!r}")
            g = groups[-1]
            stack.pop()
            g["branches"].append((kind, rest, [], ln))
            stack.append(g["branches"][-1][2])
        else:
            if not groups:
                raise GenError(f"#endif without #if: {ln!r}")
            g = groups.pop()
            g["end"] = ln
            stack.pop()
    if groups:
        raise GenError(f"unterminated conditional starting {groups[-1]['branches'][0][3]!r}")
    return root


def branch_cond(kind, rest, syms: Symbols):
    if kind == "ifdef":
        c = Cond(["defined", "(", rest.split()[0], ")"], syms.cls)
    elif kind == "ifndef":
        c = Cond(["!", "defined", "(", rest.split()[0], ")"], syms.cls)
    elif kind in ("if", "elif"):
        c = Cond(tokenize(rest), syms.cls)
    else:
        return None
    return c


def render(items, syms: Symbols, depth_note="") -> list[str]:
    out = []
    for it in items:
        if isinstance(it, str):
            out.append(it)
            continue
        branches = it["branches"]
        conds = [branch_cond(k, r, syms) for k, r, _, _ in branches]
        kept = any(c is not None and c.kept for c in conds)
        variant = any(c is not None and c.variant for c in conds)
        if kept and variant:
            raise GenError(f"a conditional group mixes kept and variant symbols: {branches[0][3]!r}")
        if kept:  # a RISC selector or a debug switch: the preprocessor keeps it
            for (kind, rest, body, line), c in zip(branches, conds):
                if c is not None and any(syms.cls(n) != "kept" for n in symbols_of(c.node)):
                    raise GenError(f"a kept conditional reads a non-kept symbol: {line!r}")
                out.append(line)
                out.extend(render(body, syms))
            out.append(it["end"])
        elif variant:  # a runtime branch, at the indentation of the code it encloses, which moves in by four
            bodies = [render(body, syms) for _, _, body, _ in branches]
            code = [ln for b in bodies for ln in b if ln.strip() and not ln.lstrip().startswith("#")]
            pad = " " * min((len(ln) - len(ln.lstrip()) for ln in code), default=0)
            first = True
            for (kind, rest, body, line), c, inner in zip(branches, conds, bodies):
                if c is None:
                    out.append(pad + "} else {")
                else:
                    v = syms.fold(c.node)
                    expr = v if isinstance(v, str) else ("true" if v else "false")
                    out.append(pad + (f"if ({expr}) {{" if first else f"}} else if ({expr}) {{"))
                first = False
                out.extend(("    " + ln) if ln.strip() and not ln.lstrip().startswith("#") else ln for ln in inner)
            out.append(pad + "}")
        else:  # fixed: resolved here
            for (kind, rest, body, line), c in zip(branches, conds):
                if c is None or syms.fold(c.node):
                    out.extend(render(body, syms))
                    break
    return out


def symbols_of(node):
    if node[0] in ("defined", "value"):
        return [node[1]]
    if node[0] == "num":
        return []
    if node[0] == "not":
        return symbols_of(node[1])
    if node[0] == "cmp":
        return symbols_of(node[2]) + symbols_of(node[3])
    return [n for p in node[1] for n in symbols_of(p)]


def preprocess(text: str, syms: Symbols) -> str:
    return "\n".join(render(parse_groups(text.split("\n")), syms))


# ------------------------------------------------------------------------------------------------ text helpers


def sub(s: str, old: str, new: str, count: int = 1, why: str = "") -> str:
    n = s.count(old)
    if n != count:
        raise GenError(f"expected {count} occurrence(s), found {n}, of:\n{old}\n({why})")
    return s.replace(old, new)


def body_of(s: str, name: str = "void kernel_main() {") -> tuple[str, str]:
    """-> (text before kernel_main, kernel_main's body).  The body is found by brace matching and must be the file's last item."""

    if s.count(name) != 1:
        raise GenError(f"{name} must occur once")
    i = s.index(name) + len(name)
    depth, j = 1, i
    while depth:
        if j >= len(s):
            raise GenError("kernel_main's braces do not balance")
        depth += (s[j] == "{") - (s[j] == "}")
        j += 1
    if s[j:].strip():
        raise GenError(f"text after kernel_main: {s[j:j + 80]!r}")
    return s[: s.index(name)], s[i : j - 1]


def args_calls(s: str, view: str = "args") -> str:
    """``get_arg_val<uint32_t>(E)`` -> ``view[E]``, with E's parentheses matched (E may hold another call)."""

    key = "get_arg_val<uint32_t>("
    out, at = [], 0
    while True:
        k = s.find(key, at)
        if k < 0:
            out.append(s[at:])
            return "".join(out)
        out.append(s[at:k])
        i, depth = k + len(key), 1
        j = i
        while depth:
            depth += (s[j] == "(") - (s[j] == ")")
            j += 1
        inner = args_calls(s[i : j - 1], view)
        out.append(f"{view}[{inner}]")
        at = j


def strip_includes(s: str, includes: list[str]) -> str:
    """Every #include of the source is made by the block header (outside its namespaces, under the same RISC guard): each must
    be listed, and occur once."""

    for inc in includes:
        s = sub(s, inc + "\n", "", why="an include the block header makes itself")
    left = re.findall(r"^\s*#\s*include.*$", s, re.M)
    if left:
        raise GenError(f"an #include the generator does not know: {left}")
    return s


def indent(s: str, n: int) -> str:
    pad = " " * n
    return "\n".join((pad + ln) if ln.strip() and not ln.lstrip().startswith("#") else ln for ln in s.split("\n"))


def tidy(s: str) -> str:
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s


def drop_header_comment(s: str) -> str:
    """The file's leading comment (the SPDX lines and the kernel's description) stays in the source; the block has its own."""

    lines = s.split("\n")
    k = 0
    while k < len(lines) and (lines[k].startswith("//") or not lines[k].strip()):
        k += 1
    return "\n".join(lines[k:])


# ------------------------------------------------------------------------------------------------ the route hub

ROUTE_FIXED = {"ONESHOT": 1, "PAIRS": 1, "RUN_STEPS": 1}
ROUTE_VARIANT = {"TAIL_READ": "RH_ON(F_TAIL)", "GDN_PROJ": "RH_ON(F_PROJ)", "GDN_OUT": "RH_ON(F_OUT)", "INPUT_SEM": "RH_ON(F_INPUT)",
                 "READS_SEM": "RH_ON(F_READS)", "LEAD_TAIL": "RH_ON(F_LEAD)"}
KEPT = {"PD_TAIL_EARLY", "COMPILE_FOR_BRISC", "COMPILE_FOR_NCRISC", "COMPILE_FOR_TRISC", "TRISC_MATH", "TRISC_UNPACK", "TRISC_PACK", "CHECK_STEPS",
        "ROUTE_HUB_FINE", "ROUTE_P1_RESTORE", "PD_QSA_MAXSUB"}

# Substitutions on fl_hub_dm.cpp, before its conditionals are processed: (old, new, count, why)
ROUTE_DM = [
    # -- what the block header provides
    ("#ifdef INPUT_SEM\n#include \"../b1/unified_kernels/handoff.hpp\"\n#ifndef INPUT_COUNT\n#define INPUT_COUNT 1\n#endif\n#endif\n", "", 1,
     "handoff.hpp is always included; INPUT_COUNT is a step's argument"),
    ("constexpr uint32_t DONE_SEM0 = 0;\n", "", 1, "the DONE counters' first id is the compile-time argument done_sem0"),
    ("#if defined(TAIL_READ) && PAIRS == 1\n    {X12_OFF + 8 * X12_STRIDE, X12_STRIDE, X12_BYTES},  // the tail read's, after the step's three\n#endif\n",
     "    {X12_OFF + 8 * X12_STRIDE, X12_STRIDE, X12_BYTES},  // the tail read's, after the step's three\n", 1,
     "the tail read's exchange slots exist in every build (a step without a tail never uses them)"),
    ("constexpr uint32_t RECT0 = 13;\n", "static uint32_t RECT0 = 13;  // the block's base + 13, set when the block starts\n", 1,
     "the multicast rectangles are absolute argument indices: the block's base is added"),
    # -- a step's arguments: one fixed-size block a step (STEP_ARGS words, route_hub::A_*), in place of the variants' layouts
    ("#ifdef GDN_OUT\n    constexpr uint32_t PRE = 1;\n#else\n    constexpr uint32_t PRE = 0;\n#endif\n", "", 1,
     "PRE (the step starts with the GDN output projection) is a step's flag, defined at the top of each step"),
    ("#if defined(ONESHOT) && defined(GDN_PROJ)\n    constexpr uint32_t ONESHOT_ARGS = 8 + PRE;\n#elif defined(ONESHOT) && defined(TAIL_READ)\n"
     "    constexpr uint32_t ONESHOT_ARGS = 6 + PRE;\n#elif defined(ONESHOT)\n    constexpr uint32_t ONESHOT_ARGS = 5 + PRE;\n#else\n"
     "    constexpr uint32_t ONESHOT_ARGS = 0;\n#endif\n", "", 1, "a step's block of arguments has one size, STEP_ARGS"),
    ("#ifdef RUN_STEPS\n    // RUN_STEPS: one block of ONESHOT arguments a step, in step order, then the fabric's; a step's GO values are G apart\n"
     "    size_t arg_idx = 13 + 6 * get_arg_val<uint32_t>(12) + ONESHOT_ARGS * n_steps;\n    [[maybe_unused]] constexpr uint32_t G = PH + PRE + 3;\n"
     "#else\n    size_t arg_idx = 13 + 6 * get_arg_val<uint32_t>(12) + ONESHOT_ARGS;\n    [[maybe_unused]] constexpr uint32_t G = PH;\n#endif\n",
     "    // one block of STEP_ARGS arguments a step, in step order, then the fabric's; a step's GO values are G apart (the\n"
     "    // compile-time go_stride: 11 covers the output projection, the step's 7 phases and the tail's 3)\n"
     "    size_t arg_idx = args.base + 13 + 6 * get_arg_val<uint32_t>(12) + STEP_ARGS * n_steps;\n    [[maybe_unused]] const uint32_t G = CT::go_stride;\n",
     1, "the steps' arguments, then the fabric's"),
    ("    const uint32_t xa = 13 + 6 * n_rects;\n",
     "    RECT0 = args.base + 13;\n    const uint32_t xa = 13 + 6 * n_rects;\n"
     "    uint32_t rh_flags = get_arg_val<uint32_t>(xa + A_FLAGS);  // step 0's until the steps start\n"
     "    auto flags_of = [&](uint32_t l) { return get_arg_val<uint32_t>(xa + l * STEP_ARGS + A_FLAGS); };\n"
     "    // the counters run on over the steps: each wait is for the running total of what this and every earlier step raise\n"
     "    uint32_t need[7] = {0, 0, 0, 0, 0, 0, 0}, need_input = 0, need_reads = 0, proj_written = 0;\n"
     "    bool tail_open = false;  // the last step's tail left its injection page for the compute to acknowledge\n",
     1, "a step's flags and the running totals"),
    ("    auto gamma_address = [&](uint32_t l) { return get_arg_val<uint32_t>(xa + l * ONESHOT_ARGS); };  // step l's\n",
     "    auto gamma_address = [&](uint32_t l) { return get_arg_val<uint32_t>(xa + l * STEP_ARGS); };  // step l's\n", 1, "the step layout"),
    ("#ifdef TAIL_READ\n        constexpr uint32_t gamma_pages = 4 * PAIRS + 4;  // the next layer's attention pair after this layer's\n#else\n"
     "        constexpr uint32_t gamma_pages = 4 * PAIRS;\n#endif\n",
     "        // with a tail read, the next layer's attention pair after this layer's\n"
     "        const bool tail_l = (CT::has & F_TAIL) != 0 && ((CT::on & F_TAIL) != 0 || (flags_of(l) & F_TAIL) != 0);\n"
     "        const uint32_t gamma_pages = tail_l ? 4 * PAIRS + 4 : 4 * PAIRS;\n",
     1, "step l's own tail flag decides how many gamma pages it fetches"),
    ("    pd_blocks::Handoff::Wait<pd_blocks::Handoff::CTArgs<READS_SEM>, true>{}({INPUT_COUNT});\n"
     "    mc_go(base + 48, get_semaphore(PREFETCH_SEM), 1);",
     "    pd_blocks::Handoff::Wait<pd_blocks::Handoff::CTArgs<CT::reads_sem>, true>{}({need_reads += get_arg_val<uint32_t>(xa + A_READS)});\n"
     "    mc_go(base + 48, get_semaphore(CT::prefetch_sem), 1);", 1, "step 0's reads count; the ids are compile-time arguments"),
    ("    pd_blocks::Handoff::Wait<pd_blocks::Handoff::CTArgs<INPUT_SEM>, true>{}({INPUT_COUNT});\n",
     "    pd_blocks::Handoff::Wait<pd_blocks::Handoff::CTArgs<CT::input_sem>, true>{}({need_input += get_arg_val<uint32_t>(xa + A_INPUT)});\n", 1,
     "step 0's handoff count"),
    ("#ifdef GDN_OUT\n    constexpr auto gated_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();\n",
     "    constexpr auto gated_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();  // in every build: any step may be a GDN layer's\n#ifdef GDN_OUT\n",
     1, "the gated tensor's accessor arguments are positional compile-time arguments of every build"),
    # -- the top of a step: its arguments, flags and counts
    ("    for (uint32_t s = 0; s < n_steps; ++s) {\n#ifndef ONESHOT\n",
     "    for (uint32_t s = 0; s < n_steps; ++s) {\n"
     "        const pd_blocks::Args xs{args.base + xa + s * STEP_ARGS};  // this step's arguments\n"
     "        rh_flags = xs[A_FLAGS];\n"
     "        const uint32_t PRE = RH_ON(F_OUT) ? 1 : 0;  // the step starts with its GDN output projection\n"
     "        for (uint32_t p = 0; p < 5; ++p) {\n            cores[p] = xs[A_CORES + p];  // the cores that raise DONE p in this step\n        }\n"
     "        tail_open = false;\n"
     "#ifndef ONESHOT\n",
     1, "a step's arguments are an Args of their own"),
    ("        const uint32_t xs = xa + s * ONESHOT_ARGS;  // this step's ONESHOT arguments\n", "", 1, "xs is defined at the top of the step"),
    # -- a later step's inputs: any step may be a GDN layer's or a QSA layer's (RUN_STEPS assumed GDN pairs)
    ("            pd_blocks::Handoff::Wait<pd_blocks::Handoff::CTArgs<READS_SEM>, true>{}({INPUT_COUNT * (s + 1)});\n"
     "            mc_go(base + 48, get_semaphore(PREFETCH_SEM), s + 1);  // this step's weights may stream\n",
     "            pd_blocks::Handoff::Wait<pd_blocks::Handoff::CTArgs<CT::reads_sem>, true>{}({need_reads += xs[A_READS]});\n"
     "            mc_go(base + 48, get_semaphore(CT::prefetch_sem), s + 1);  // this step's weights may stream\n", 1, "running total"),
    ("            pd_blocks::Handoff::Wait<pd_blocks::Handoff::CTArgs<INPUT_SEM>, true>{}({INPUT_COUNT * (s + 1)});\n"
     "            stamp[30] = static_cast<uint32_t>(pd_clock());\n"
     "            const auto gated_s = TensorAccessor(gated_args, get_arg_val<uint32_t>(xs + 1), 2048);\n"
     "            for (uint32_t t = 0; t < 48; ++t) {\n"
     "                noc_async_read(gated_s.get_noc_addr(t, 0), gxs + rank * X3_STRIDE + 64 * t, 32);\n"
     "                noc_async_read(gated_s.get_noc_addr(t, 512), gxs + rank * X3_STRIDE + 64 * t + 32, 32);\n"
     "            }\n",
     "#ifdef INPUT_SEM\n"
     "            pd_blocks::Handoff::Wait<pd_blocks::Handoff::CTArgs<CT::input_sem>, true>{}({need_input += xs[A_INPUT]});\n"
     "            stamp[30] = static_cast<uint32_t>(pd_clock());\n"
     "#endif\n"
     "#ifdef GDN_OUT\n"
     "            const auto gated_s = TensorAccessor(gated_args, get_arg_val<uint32_t>(xs + 1), 2048);\n"
     "            for (uint32_t t = 0; t < 48; ++t) {\n"
     "                noc_async_read(gated_s.get_noc_addr(t, 0), gxs + rank * X3_STRIDE + 64 * t, 32);\n"
     "                noc_async_read(gated_s.get_noc_addr(t, 512), gxs + rank * X3_STRIDE + 64 * t + 32, 32);\n"
     "            }\n"
     "#else\n"
     "            const auto attn_s = TensorAccessor(gamma_args, get_arg_val<uint32_t>(xs + 1), 2048);  // a QSA layer's output\n"
     "            for (uint32_t t = 0; t < 20; ++t) {  // as step 0's read before the steps\n"
     "                noc_async_read(attn_s.get_noc_addr(t, 0), base + ATTN_OFF + 64 * t, 32);\n"
     "                noc_async_read(attn_s.get_noc_addr(t, 512), base + STAGE_OFF + 64 * t, 32);\n"
     "            }\n"
     "#endif\n",
     1, "a later step waits only if it has an input from other cores, and reads a gated tensor or a QSA layer's output"),
    ("        pd_wait_ge(get_semaphore(DONE_SEM0 + 6), get_arg_val<uint32_t>(xs + ONESHOT_ARGS - 1) * (s + 1));  // the partial rows are in\n",
     "        pd_wait_ge(get_semaphore(CT::done_sem0 + 6), need[6] += xs[A_OUT_CORES]);  // the partial rows are in\n", 1, "running total"),
    ("#ifdef RUN_STEPS\n            const uint32_t reads = (PAIRS + 1) * s + p + 1;  // gated-residual reads up to and including this one, the tails' too\n"
     "#else\n            const uint32_t reads = PAIRS * s + p + 1;  // gated-residual reads up to and including this one\n#endif\n", "", 1,
     "the pair's DONE 0 and 1 waits use running totals"),
    ("            pd_wait_ge(done[0], cores[0] * reads);\n", "            pd_wait_ge(done[0], need[0] += cores[0]);\n", 1, "running total"),
    ("            pd_wait_ge(done[1], cores[1] * reads);\n", "            pd_wait_ge(done[1], need[1] += cores[1]);\n", 1, "running total"),
    ("        pd_wait_ge(done[2], cores[2] * (s + 1));\n", "        pd_wait_ge(done[2], need[2] += cores[2]);\n", 1, "running total"),
    ("        pd_wait_ge(done[3], cores[3] * (s + 1));\n", "        pd_wait_ge(done[3], need[3] += cores[3]);\n", 1, "running total"),
    ("        pd_wait_ge(done[4], cores[4] * (s + 1));\n", "        pd_wait_ge(done[4], need[4] += cores[4]);\n", 1, "running total"),
    ("        if (s + 2 * LAYERS >= n_steps) {  // keep the last two passes' residuals (one per input) where the host reads them\n"
     "            const uint32_t keep = ((s / LAYERS) & 1) * LAYERS + s % LAYERS;\n",
     "        {  // keep every step's residual where the host reads it, the region's slots in turn (today's for up to KEEP_SLOTS steps)\n"
     "            const uint32_t keep = s % KEEP_SLOTS;\n", 1, "a launch of more steps than the region's slots must not write past them"),
    ("            pd_wait_ge(done[0], cores[0] * (PAIRS + 1) * (s + 1));\n", "            pd_wait_ge(done[0], need[0] += cores[0]);\n", 1, "running total"),
    ("            pd_wait_ge(done[1], cores[1] * (PAIRS + 1) * (s + 1));\n", "            pd_wait_ge(done[1], need[1] += cores[1]);\n", 1, "running total"),
    ("                pd_store(base + INJA_OFF + 4 * b, pd_load(get_read_ptr(CB_INJ) + 4 * (320 + b)));\n            }\n            noc_async_write_barrier();\n",
     "                pd_store(base + INJA_OFF + 4 * b, pd_load(get_read_ptr(CB_INJ) + 4 * (320 + b)));\n            }\n            noc_async_write_barrier();\n"
     "            tail_open = true;  // the compute acknowledges the injection page (at the next step's start, or at the end)\n"
     "            if (RH_ON(F_SIGNAL)) {  // the next layer is a QSA layer of this launch: its input is written\n"
     "                pd_blocks::Handoff::Signal<pd_blocks::Handoff::CTArgs<CT::qsa_sem>, true>{}({CT::qsa_x, CT::qsa_y});\n"
     "            }\n",
     1, "the tail's injection page and, new for a loaded program, the QSA hub's input signal"),
    ("                pd_wait_ge(get_semaphore(DONE_SEM0 + 5), get_arg_val<uint32_t>(xs + 7) * (s + 1));\n"
     "                if (s + 1 < n_steps) {  // the next step's heads may read it (the streamers' writes are acknowledged)\n"
     "                    mc_go(base + 48, get_semaphore(PROJ_SEM), s + 1);\n",
     "                pd_wait_ge(get_semaphore(CT::done_sem0 + 5), need[5] += xs[7]);\n"
     "                if (s + 1 < n_steps) {  // the next step's heads may read it (the streamers' writes are acknowledged)\n"
     "                    mc_go(base + 48, get_semaphore(CT::proj_sem), ++proj_written);\n",
     1, "running totals; the heads count the projections written"),
    ("        pd_store(base + 4, s + 1);\n    }\n#ifdef ONESHOT\n",
     "        pd_store(base + 4, s + 1);\n    }\n"
     "    if (tail_open) {  // the compute acknowledges the last tail's injection page once it is copied (the block drains what it sets up)\n"
     "        token();\n    }\n#ifdef ONESHOT\n",
     1, "the drain"),
    # -- a lead step (F_LEAD, new): the tail alone, for a layer whose launch before ran no tail (layers 0 and 1: the embedding
    # and the PLE come between).  The step's own phases and its residual write are skipped; the residual BRISC read into L1 is
    # what the tail reads, and stays there for the layer's own launch.
    ("(base + INJB_OFF)[b]) << 16);\n        }\n#endif\n",
     "(base + INJB_OFF)[b]) << 16);\n        }\n#endif\n#ifndef LEAD_TAIL\n", 1, "a lead step skips the step's own phases"),
    ("#endif\n#ifdef ONESHOT\n        // the new residual: kept here for the next launch, and row 0 of the residual tensor's 80 tiles\n",
     "#endif\n#endif\n#ifdef ONESHOT\n        // the new residual: kept here for the next launch, and row 0 of the residual tensor's 80 tiles\n#ifndef LEAD_TAIL\n", 1,
     "(the own phases' end) and a lead step writes no residual"),
    ("        (void)rout_t;\n        noc_async_write_barrier();\n#ifdef TAIL_READ\n",
     "        (void)rout_t;\n        noc_async_write_barrier();\n#endif\n#ifdef TAIL_READ\n", 1, "(the residual write's end)"),
    ("        cb_pop_front(CB_XO, 4);\n        pd_store(base + 4, s + 1);\n",
     "#ifndef LEAD_TAIL\n        cb_pop_front(CB_XO, 4);\n#endif\n        pd_store(base + 4, s + 1);\n", 1, "a lead step's compute writes no residual"),
    # -- NCRISC: the backward half of the exchanges, a step at a time (a step's exchanges depend on its flags)
    ("#if defined(ONESHOT) && defined(GDN_PROJ)\n"
     "    // the output projection's gather (the X3 slots), the step's exchanges, the tail read's (the second X12 region), then\n"
     "    // the projection's gather (the X3 slots again)\n"
     "    const uint32_t xb = 13 + 6 * get_arg_val<uint32_t>(12);\n"
     "    const uint32_t nx = PRE + NX + (get_arg_val<uint32_t>(xb + 5) ? 1 : 0) + (get_arg_val<uint32_t>(xb + 6) ? 1 : 0);\n"
     "#elif defined(ONESHOT) && defined(TAIL_READ)\n"
     "    const uint32_t nx = PRE + NX + (get_arg_val<uint32_t>(13 + 6 * get_arg_val<uint32_t>(12) + 5) ? 1 : 0);\n"
     "#else\n"
     "    constexpr uint32_t nx = PRE + NX;\n"
     "#endif\n"
     "    for (uint32_t x = 0; x < nx * n_steps; ++x) {\n"
     "#if defined(ONESHOT) && (defined(GDN_PROJ) || defined(GDN_OUT))\n"
     "        const uint32_t slot = x % nx, s = x / nx;\n"
     "        const uint32_t kind = slot < PRE ? PAIRS : slot - PRE <= PAIRS + 2 ? slot - PRE : PAIRS;\n"
     "#else\n"
     "        const uint32_t kind = x % nx, s = x / nx;\n"
     "#endif\n",
     "    // a step's exchanges: the output projection's gather (the X3 slots) with PRE, the step's three, the tail read's (the\n"
     "    // second X12 region) with a tail, then the projection's gather (the X3 slots again) with a projection\n"
     "    const uint32_t xa = 13 + 6 * get_arg_val<uint32_t>(12);\n"
     "    uint32_t rh_flags = 0;\n"
     "    for (uint32_t s = 0, x = 0; s < n_steps; ++s) {\n"
     "    const pd_blocks::Args xs{args.base + xa + s * STEP_ARGS};\n"
     "    rh_flags = xs[A_FLAGS];\n"
     "    const uint32_t PRE = RH_ON(F_OUT) ? 1 : 0;\n"
     "    const bool lead = RH_ON(F_LEAD);  // a lead step: the tail read's exchange and the projection's gather only\n"
     "    const uint32_t nx = (lead ? 0 : PRE + NX) + (RH_ON(F_TAIL) && xs[5] ? 1 : 0) + (RH_ON(F_PROJ) && xs[6] ? 1 : 0);\n"
     "    for (uint32_t slot = 0; slot < nx; ++slot, ++x) {\n"
     "        const uint32_t kind = lead ? (slot == 0 ? PAIRS + 2 : PAIRS) : slot < PRE ? PAIRS : slot - PRE <= PAIRS + 2 ? slot - PRE : PAIRS;\n",
     1, "NCRISC walks the steps' own exchanges"),
    ("#if defined(ONESHOT) && !defined(RUN_STEPS)\n            pd_store(base + 32, 0);  // this RISC is the word's only reader\n#endif\n", "", 1,
     "the word is cleared once, after the last step (RUN_STEPS's form)"),
    ("        send(line, x, src, X[kind].bytes, sems[x & 1]);\n    }\n#ifdef ONESHOT\n    pd_store(nc_flag, 0);",
     "        send(line, x, src, X[kind].bytes, sems[x & 1]);\n    }\n    }\n#ifdef ONESHOT\n    pd_store(nc_flag, 0);", 1, "the steps loop's end"),
    # -- rows > 1 (the MTP verify pass, NOTES 29b): one hub a row; a fabric core (RouteFabric) owns the route's channels and hub 0
    # merges the rows' experts.  Every change is a constexpr branch on CT::rows, so a one-row build is today's code.
    ("    LineSender line;\n    line.open<RING>(rank, arg_idx);\n",
     "    LineSender line;\n"
     "    if constexpr (CT::rows == 1) {\n        line.open<RING>(rank, arg_idx);\n"
     "    } else {  // rows > 1: this hub's arguments where the fabric's would start\n        rows_args(static_cast<uint32_t>(arg_idx));\n"
     "        if constexpr (RR_ON(RR_TURN)) {\n            turn_args(static_cast<uint32_t>(arg_idx) + 6, base);\n        }\n"
     "        if constexpr (RR_ON(RR_ONE)) {\n            one_args(static_cast<uint32_t>(arg_idx) + 6, base, CT::rows);\n        }\n    }\n",
     1, "rows > 1: the fabric core owns the channels; the row's arguments"),
    ("    uint32_t total[2] = {0, 0};\n    uint32_t x = 0;\n    auto exchange = [&](uint32_t kind, uint32_t s) {\n",
     "    [[maybe_unused]] uint32_t ids_need = 0;  // rows > 1, hub 0: the other rows' tens so far\n"
     "    uint32_t total[2] = {0, 0};\n    uint32_t x = 0;\n    auto exchange = [&](uint32_t kind, uint32_t s) {\n",
     1, "rows > 1: the handoff to the fabric core"),
    ("        pd_store(nc_flag, x + 1);\n        send(line, x, src, X[kind].bytes, sems[x & 1]);\n",
     "        pd_store(nc_flag, x + 1);\n"
     "        if constexpr (CT::rows == 1) {  // (this branch first: the closure's captures keep today's order)\n"
     "            send(line, x, src, X[kind].bytes, sems[x & 1]);\n"
     "        } else {\n            rows_handoff(base, x, src, X[kind].bytes, sems[x & 1]);\n        }\n",
     1, "rows > 1: BRISC hands the exchange over instead of sending it"),
    ("        mc(base + IDS_OFF, act + ACT_IDS, 64);\n        mc_go(scratch, go_addr, g0 + PH - 2);\n",
     "        if constexpr (CT::rows > 1 && !RR_ON(RR_UNION)) {\n"
     "            // rows: the experts phase streams the union of the rows' tens (mr_union.h), which hub 0 merges and multicasts\n"
     "            // after the rows' regions with that phase's GO, its alone; another hub sends its ten to hub 0.  With RR_UNION\n"
     "            // (route_reduce.hpp) every hub sends its ten to its row's ids words with its GO, as one row's does (the else\n"
     "            // branch), and the streamers merge the tens themselves\n"
     "            if (rh_row != 0) {\n"
     "                noc_async_write(base + IDS_OFF, rh_hub0 | static_cast<uint64_t>(base + RH_UIN + 64 * rh_row), 64);\n"
     "                noc_async_writes_flushed();\n"
     "                noc_semaphore_inc(rh_hub0 | static_cast<uint64_t>(base + RH_IDS), 1);\n"
     "            } else {\n"
     "                static uint32_t rows_seen[128];\n"
     "                for (uint32_t i = 0; i < 10; ++i) {\n                    pd_store(base + RH_UIN + 4 * i, ids[i]);\n                }\n"
     "                pd_wait_ge(base + RH_IDS, ids_need += CT::rows - 1);\n"
     "                invalidate_l1_cache();\n"
     "                mr_merge(reinterpret_cast<const uint32_t*>(base + RH_UIN), CT::rows, 16, reinterpret_cast<volatile uint32_t*>(base + RH_UOUT),\n"
     "                         rows_seen);\n"
     "                mc(base + RH_UOUT, rh_union, 256, false);  // hub 0's alone: no turn (RR_TURN)\n"
     "                mc_go(scratch, go_addr, g0 + PH - 2, false);\n"
     "            }\n"
     "        } else {\n"
     "            mc(base + IDS_OFF, act + ACT_IDS, 64);\n"
     "            mc_go(scratch, go_addr, g0 + PH - 2);\n"
     "        }\n",
     1, "rows > 1: the ids phase carries the rows' union"),
    ("    mc_go(scratch, go_addr, 0);  // every streamer is past its last GO wait: the next launch starts from zero\n",
     "    mc_go(scratch, go_addr, 0);  // every streamer is past its last GO wait: the next launch starts from zero\n"
     "    if constexpr (CT::rows > 1) {\n"
     "        rows_handoff(base, x, 0, 0, 0);  // this row's stop: the fabric core is done with it\n"
     "        pd_store(base + RH_IDS, 0);  // hub 0's count (every other row's ten has come)\n"
     "        if constexpr (RR_ON(RR_TURN)) {\n"
     "            pd_store(base + RH_TURN, 0);  // every turn the hub before passes has come: this hub's last event waited for it\n"
     "        }\n"
     "        if constexpr (RR_ON(RR_ONE)) {\n"
     "            if constexpr (RR_ON(RR_TWO)) {\n"
     "                two_stop();  // hub 0: the NCRISC is through every event it took, and has left\n"
     "            }\n"
     "            one_end();  // hub 0's counts and hub r's free count, once every event of the launch is through\n"
     "        }\n"
     "#ifdef ROUTE_P1_RESTORE\n"
     "        // P_R's end leaves P_1's words as P_1 expects them (b1/ROWS_PROGRAM.md 3.3, rule 2 the other way).  The activation\n"
     "        // rows lie over three of them: on CTRL (hub 0) the five rankers' done words of today's layout, P1_TOP_OFF + 128 q +\n"
     "        // 124, which P_1's route hub waits for after the logits; on hub 2 the one-row QSA hub's scaler tile, P1_QH_ONES,\n"
     "        // which its compute reads and nothing in a one-row launch writes, and its nine slots, P1_QS_SLOT, which its compute\n"
     "        // reads as whole fp32 tiles of which a one-row launch writes some rows (the padding stays).  With RR_ONE hub 0 sent every\n"
     "        // row's multicasts (with RR_TWO its NCRISC sends some, then its write barrier before the exit two_stop waited\n"
     "        // for), so once they are acknowledged nothing of this launch lands there again: hub 0 zeroes its five\n"
     "        // words, writes hub 2's tile as QsaStep.reset does (its own ONES tile, the same bytes, then 2,048 zeros) and zeroes\n"
     "        // the slots (row R - 1's GO word among them from three rows, zero at this point already).  It stamps the restore's\n"
     "        // start and end in the two words after the launch's step stamps and ROUTE_HUB_FINE's words (P1_STAMP_SKIP; written\n"
     "        // with or without it), which nothing reads but a probe.\n"
     "        static_assert(RR_ON(RR_ONE), \"ROUTE_P1_RESTORE: hub 0 must send the activation rows' multicasts (RR_ONE)\");\n"
     "        static_assert(P1_QS_SLOT % 16 == 0 && P1_QS_SLOT_BYTES % 512 == 0, \"hub 2's slots go out 512 zero bytes a write\");\n"
     "        constexpr uint32_t P1_STAMP_SKIP = 4 * (8 + 5 * 12);\n"
     "#ifdef ROUTE_HUB_FINE\n"
     "        static_assert(P1_STAMP_SKIP == 4 * FINE_WORDS, \"P_1's restore stamps follow the fine stamps' words\");\n"
     "#endif\n"
     "        if (rh_row == 0) {\n"
     "            const uint32_t t0 = static_cast<uint32_t>(pd_clock());\n"
     "            noc_async_write_barrier();\n"
     "            for (uint32_t q = 0; q < RANK_PARTS; ++q) {\n"
     "                pd_store(base + P1_TOP_OFF + 128 * q + 124, 0);\n"
     "            }\n"
     "            const uint64_t ones = get_noc_addr(P1_HUB2_X, P1_HUB2_Y, base + P1_QH_ONES);\n"
     "            noc_async_write(base + ONES_OFF, ones, 2048);\n"
     "            for (uint32_t k = 0; k < 4; ++k) {\n"
     "                noc_async_write(MEM_ZEROS_BASE, ones + 2048 + 512 * k, 512);\n"
     "            }\n"
     "            const uint64_t slots = get_noc_addr(P1_HUB2_X, P1_HUB2_Y, base + P1_QS_SLOT);\n"
     "            for (uint32_t k = 0; k < P1_QS_SLOT_BYTES / 512; ++k) {\n"
     "                noc_async_write(MEM_ZEROS_BASE, slots + 512 * k, 512);\n"
     "            }\n"
     "            noc_async_write_barrier();\n"
     "            const uint32_t at = base + STAMP_OFF + 128 * n_steps + P1_STAMP_SKIP;\n"
     "            pd_store(at, t0);\n"
     "            pd_store(at + 4, static_cast<uint32_t>(pd_clock()));\n"
     "        }\n"
     "#endif\n"
     "    }\n",
     1, "rows > 1: the row's stop and hub 0's count"),
    ("        send(line, x, src, X[kind].bytes, sems[x & 1]);\n    }\n    }\n#ifdef ONESHOT\n    pd_store(nc_flag, 0);",
     "        if constexpr (CT::rows == 1) {  // rows > 1: the fabric core sends\n            send(line, x, src, X[kind].bytes, sems[x & 1]);\n        }\n"
     "    }\n    }\n#ifdef ONESHOT\n    pd_store(nc_flag, 0);",
     1, "rows > 1: NCRISC still walks the exchanges (its ranking is between two of them) but sends nothing"),
    # -- stage S2's RR_TWO (route_reduce.hpp): hub 0's NCRISC sends the last rows' parts of every event while it waits for its own
    # words (two_wait) and after its last exchange (two_finish); constexpr branches, so a build without the bit is today's code
    ("    uint32_t rh_flags = 0;\n    for (uint32_t s = 0, x = 0; s < n_steps; ++s) {\n",
     "    uint32_t rh_flags = 0;\n"
     "    if constexpr (CT::rows > 1 && RR_ON(RR_TWO)) {  // the rectangles the NCRISC sends its rows' parts to (two_serve)\n"
     "        two_args(args.base + 13, get_arg_val<uint32_t>(12));\n    }\n"
     "    for (uint32_t s = 0, x = 0; s < n_steps; ++s) {\n",
     1, "RR_TWO: the NCRISC's rectangles"),
    ("            pd_wait_ge(base + 32, s + 1);\n",
     "            if constexpr (CT::rows > 1 && RR_ON(RR_TWO)) {  // hub 0 serves the posted events while it waits (two_wait)\n"
     "                two_wait(base + 32, s + 1);\n            } else {\n                pd_wait_ge(base + 32, s + 1);\n            }\n",
     1, "RR_TWO: the NCRISC serves events while it waits for the logits"),
    ("        pd_wait_ge(nc_flag, x + 1);\n",
     "        if constexpr (CT::rows > 1 && RR_ON(RR_TWO)) {  // hub 0 serves the posted events while it waits (two_wait)\n"
     "            two_wait(nc_flag, x + 1);\n        } else {\n            pd_wait_ge(nc_flag, x + 1);\n        }\n",
     1, "RR_TWO: the NCRISC serves events while it waits for an exchange"),
    ("#ifdef RUN_STEPS\n    pd_store(base + 32, 0);  // after the last step's ranking\n#endif\n",
     "#ifdef RUN_STEPS\n    pd_store(base + 32, 0);  // after the last step's ranking\n#endif\n"
     "    if constexpr (CT::rows > 1 && RR_ON(RR_TWO)) {\n        two_finish();  // hub 0: every event until the BRISC's stop\n    }\n",
     1, "RR_TWO: the NCRISC serves the launch's last events"),
    ("    line.close();\n", "    if constexpr (CT::rows == 1) {\n        line.close();\n    }\n", 1, "rows > 1: no channel was opened"),
    # -- stage S2's RR_TURN and RR_H1 (route_reduce.hpp, b1/REDUCE.md): constexpr branches on the switch, so a build without it
    # is today's code
    ("FORCE_INLINE void mc(uint32_t src, uint32_t dst, uint32_t bytes) {\n    for (uint32_t r = 0; r < n_rects; ++r) {\n",
     "FORCE_INLINE void mc(uint32_t src, uint32_t dst, uint32_t bytes, [[maybe_unused]] bool turn = true) {\n"
     "#ifdef ROUTE_HUB_FINE\n"
     "    if constexpr (RR_ON(RR_ONE)) {  // ROUTE_HUB_FINE: an event's first multicast starts its clock\n"
     "        if (turn && !rh_one.open) {\n            rh_fine_t = fine_clock();\n        }\n    }\n"
     "#endif\n"
     "    if constexpr (RR_ON(RR_TURN)) {  // rows > 1: an event's first multicast waits for this hub's turn (turn_take)\n"
     "        if (turn) {\n            turn_take();\n        }\n    }\n"
     "    if constexpr (RR_ON(RR_ONE)) {  // rows > 1: hub r >= 1 hands an event's bytes to hub 0, which multicasts them (one_mc)\n"
     "        if (turn && one_mc(src, dst, bytes)) {\n            return;\n        }\n    }\n"
     "    for (uint32_t r = 0; r < n_rects; ++r) {\n",
     1, "RR_TURN: an event starts with its first multicast; RR_ONE: hub r's bytes go to hub 0"),
    ("FORCE_INLINE void mc_go(uint32_t scratch, uint32_t go_addr, uint32_t value) {\n",
     "FORCE_INLINE void mc_go(uint32_t scratch, uint32_t go_addr, uint32_t value, [[maybe_unused]] bool turn = true) {\n"
     "#ifdef ROUTE_HUB_FINE\n"
     "    if constexpr (RR_ON(RR_ONE)) {  // ROUTE_HUB_FINE: the event's own multicasts end; its GO (hub r: its count) starts\n"
     "        if (turn && rh_one.open) {\n            fine_add(rh_one.events, 0, rh_fine_t);\n            rh_fine_t = fine_clock();\n        }\n    }\n"
     "#endif\n"
     "    if constexpr (RR_ON(RR_TWO)) {  // rows > 1: one_signal, or on hub 0 the event's post for the NCRISC (two_signal)\n"
     "        if (turn && two_signal(go_addr, value)) {\n            return;\n        }\n"
     "    } else if constexpr (RR_ON(RR_ONE)) {  // rows > 1: hub r >= 1 ends its event with its count on hub 0, not a GO (one_signal)\n"
     "        if (turn && one_signal()) {\n            return;\n        }\n    }\n",
     1, "RR_TURN: an event ends with its GO; RR_ONE: hub r's event ends with its count on hub 0; RR_TWO: hub 0 posts it"),
    ("            noc_semaphore_set_multicast(scratch, to, get_arg_val<uint32_t>(a + 4));\n        }\n    }\n    noc_async_writes_flushed();\n}\n",
     "            noc_semaphore_set_multicast(scratch, to, get_arg_val<uint32_t>(a + 4));\n        }\n    }\n"
     "    if constexpr (RR_ON(RR_GROUP)) {  // hub 0's GO of an open event: one_group's flush covers it (the scratch word keeps its value)\n"
     "        if (!(turn && rh_one.open && rh_row == 0 && rh_one.rows > 1)) {\n            noc_async_writes_flushed();\n        }\n"
     "    } else {\n        noc_async_writes_flushed();\n    }\n"
     "    if constexpr (RR_ON(RR_TURN)) {  // rows > 1: the next hub's turn, once every core has the event (turn_pass)\n"
     "        if (turn) {\n            turn_pass();\n        }\n    }\n"
     "    if constexpr (RR_ON(RR_ONE)) {  // rows > 1, hub 0: then every other row's part of the event (one_rows)\n"
     "        if (turn) {\n            one_rows(scratch, go_addr, value);\n        }\n    }\n}\n",
     1, "RR_TURN: the event's GO passes the turn; RR_ONE: hub 0 issues the other rows' parts"),
    ("        for (uint32_t c = 0; c < RING; ++c) {\n            mc(x3 + c * X3_STRIDE, act + ACT_H + c * 1280, 1280);\n        }\n",
     "        if constexpr (CT::rows > 1 && RR_ON(RR_H1)) {  // the four chips' slices side by side here, then one multicast (h_cat)\n"
     "            h_cat(x3, self, base);\n            mc(base + RH_HCAT, act + ACT_H, RING * 1280);\n"
     "        } else {\n"
     "            for (uint32_t c = 0; c < RING; ++c) {\n                mc(x3 + c * X3_STRIDE, act + ACT_H + c * 1280, 1280);\n            }\n"
     "        }\n",
     1, "RR_H1: the step's h in one multicast"),
    ("                for (uint32_t c = 0; c < RING; ++c) {\n                    mc(x3t + c * X3_STRIDE, act + ACT_H + c * 1280, 1280);\n                }\n",
     "                if constexpr (CT::rows > 1 && RR_ON(RR_H1)) {  // as the step's h\n"
     "                    h_cat(x3t, self, base);\n                    mc(base + RH_HCAT, act + ACT_H, RING * 1280);\n"
     "                } else {\n"
     "                    for (uint32_t c = 0; c < RING; ++c) {\n                        mc(x3t + c * X3_STRIDE, act + ACT_H + c * 1280, 1280);\n                    }\n"
     "                }\n",
     1, "RR_H1: the projection's h in one multicast"),
    # -- ROUTE_HUB_FINE (the launch probe's --fine-stamps; absent by default): finer stamps inside u out and tail X12
    ("    for (uint32_t s = 0; s < n_steps; ++s) {\n        const pd_blocks::Args xs{args.base + xa + s * STEP_ARGS};  // this step's arguments\n",
     "#ifdef ROUTE_HUB_FINE\n    fine_start(base + STAMP_OFF + 128 * n_steps);  // after every step's stamp words (32 a step at most)\n#endif\n"
     "    for (uint32_t s = 0; s < n_steps; ++s) {\n        const pd_blocks::Args xs{args.base + xa + s * STEP_ARGS};  // this step's arguments\n",
     1, "ROUTE_HUB_FINE: the words cleared at the launch's start"),
    ("        exchange(PAIRS, s);  // every chip's gated values\n",
     "        exchange(PAIRS, s);  // every chip's gated values\n#ifdef ROUTE_HUB_FINE\n        fine_mark(0);\n#endif\n", 1, "ROUTE_HUB_FINE: the gated values exchanged"),
    ("        mc_go(scratch, go_addr, G * s + 1);\n"
     "        pd_wait_ge(get_semaphore(CT::done_sem0 + 6), need[6] += xs[A_OUT_CORES]);  // the partial rows are in\n",
     "        mc_go(scratch, go_addr, G * s + 1);\n#ifdef ROUTE_HUB_FINE\n        fine_mark(1);\n#endif\n"
     "        pd_wait_ge(get_semaphore(CT::done_sem0 + 6), need[6] += xs[A_OUT_CORES]);  // the partial rows are in\n"
     "#ifdef ROUTE_HUB_FINE\n        fine_mark(2);\n#endif\n", 1, "ROUTE_HUB_FINE: PRE's GO (hub r: its count), the partial rows in"),
    ("            cb_wait_front(CB_U, 4);\n            mc(get_read_ptr(CB_U), act + ACT_U, 8192);\n            mc_go(scratch, go_addr, g0 + 2 * p + 1);\n",
     "            cb_wait_front(CB_U, 4);\n#ifdef ROUTE_HUB_FINE\n            if (p == 0) {\n                fine_mark(3);\n            }\n#endif\n"
     "            mc(get_read_ptr(CB_U), act + ACT_U, 8192);\n            mc_go(scratch, go_addr, g0 + 2 * p + 1);\n", 1, "ROUTE_HUB_FINE: u ready"),
    ("            cb_wait_front(CB_U, 4);\n            mc(get_read_ptr(CB_U), act + ACT_U, 8192);\n            mc_go(scratch, go_addr, g0 + PH + 1);\n",
     "            cb_wait_front(CB_U, 4);\n#ifdef ROUTE_HUB_FINE\n            fine_mark(4);\n#endif\n"
     "            mc(get_read_ptr(CB_U), act + ACT_U, 8192);\n            mc_go(scratch, go_addr, g0 + PH + 1);\n#ifdef ROUTE_HUB_FINE\n            fine_mark(5);\n#endif\n",
     1, "ROUTE_HUB_FINE: the tail's u ready, its GO (hub r: its count)"),
    ("#endif\n            exchange(PAIRS + 2, s);\n",
     "#endif\n#ifdef ROUTE_HUB_FINE\n            fine_mark(6);\n#endif\n            exchange(PAIRS + 2, s);\n", 1, "ROUTE_HUB_FINE: GR gathered"),
]

# Substitutions on fl_hub_compute.cpp
ROUTE_COMPUTE = [
    ("    for (uint32_t s = 0; s < n_steps; ++s) {\n        const uint32_t par = s & 1;\n",
     "    uint32_t rh_flags = 0;\n    bool prev_tail = false;  // the step before ran a tail read: its injection page is still at CB_INJ's front\n"
     "    for (uint32_t s = 0; s < n_steps; ++s) {\n        rh_flags = args[3 + s];  // this step's flags\n        const bool cur_tail = RH_ON(F_TAIL);\n"
     "        const uint32_t par = s & 1;\n", 1, "a step's flags (one word a step after n_steps, base and rank)"),
    ("        // LAYERS steps are one pass through a chain of layers.  The first layer reads one of two inputs, which take turns\n"
     "        // pass by pass, so a stale read cannot pass; every other layer reads the residual the step before it wrote.\n"
     "        const uint32_t l = s % LAYERS, turn = (s / LAYERS) & 1;\n        uint32_t x = l == 0 ? base + XIN_OFF + turn * 8192 : xo_base;\n",
     "        uint32_t x = s == 0 ? base + XIN_OFF : xo_base;  // step 0 reads the residual BRISC put in L1, a later step the one before wrote\n",
     1, "ONESHOT launches run one chain (LAYERS = the steps): l = s, turn = 0"),
    ("        uint32_t x = s == 0 ? base + XIN_OFF : xo_base;  // step 0 reads the residual BRISC put in L1, a later step the one before wrote\n",
     "        uint32_t x = s == 0 ? base + XIN_OFF : xo_base;  // step 0 reads the residual BRISC put in L1, a later step the one before wrote\n"
     "        if (RH_ON(F_LEAD)) {\n"
     "            // a lead step: the tail's read alone, of the residual BRISC put in L1, into the tail's X12 slots (BRISC's tail runs it\n"
     "            // as a tail step's); the drain after the steps acknowledges its injection page\n"
     "            await();\n"
     "            gr_read(base + XIN_OFF, base + GAMMA_OFF + 16384, base + X12_OFF + (2 + par) * 4 * X12_STRIDE);\n"
     "            prev_tail = true;\n"
     "            continue;\n"
     "        }\n", 1, "a lead step"),
    ("#if defined(RUN_STEPS) && defined(TAIL_READ)\n        if (s > 0 && get_arg_val<uint32_t>(3)) {",
     "        if (s > 0 && prev_tail) {", 1, "the previous step's tail, not the launch's"),
    ("            cb_pop_front(CB_INJ, 1);\n        }\n#endif\n", "            cb_pop_front(CB_INJ, 1);\n        }\n", 1, "(the group's end)"),
    ("        if (get_arg_val<uint32_t>(3)) {  // the next layer's attention pair reads the residual just written (BRISC says when)",
     "        if (cur_tail) {  // the next layer's attention pair reads the residual just written (BRISC says when)", 1, "this step's tail"),
    ("            gr_read(xo_base, base + GAMMA_OFF + 16384, base + X12_OFF + 8 * X12_STRIDE);\n#endif\n        }\n#endif\n    }\n}",
     "            gr_read(xo_base, base + GAMMA_OFF + 16384, base + X12_OFF + 8 * X12_STRIDE);\n#endif\n        }\n#endif\n        prev_tail = cur_tail;\n    }\n"
     "    if (prev_tail) {  // the last tail's injection page, once BRISC has copied it (the block drains what it sets up)\n"
     "        await();\n        cb_pop_front(CB_INJ, 1);\n    }\n}", 1, "the drain"),
]

ROUTE_DM_INCLUDES = ['#include "pd_common.h"', '#include "fl_rank.h"', '#include "../../ttnn/fused/gr_fold/kernels/transport_phase.h"']
ROUTE_COMPUTE_INCLUDES = ['#include <cstdint>', '#include "api/compute/compute_kernel_api.h"', '#include "api/compute/compute_kernel_hw_startup.h"',
                          '#include "api/compute/copy_dest_values.h"', '#include "api/compute/eltwise_binary.h"', '#include "api/compute/eltwise_binary_sfpu.h"',
                          '#include "api/compute/eltwise_unary/binop_with_scalar.h"', '#include "api/compute/eltwise_unary/exp.h"',
                          '#include "api/compute/eltwise_unary/rsqrt.h"', '#include "api/compute/pack.h"', '#include "api/compute/reconfig_data_format.h"',
                          '#include "api/compute/reduce.h"', '#include "api/compute/tile_move_copy.h"', '#include "fl_rank.h"',
                          '#include "sfpu/ckernel_sfpu_converter.h"']


def _relay_route(body: str) -> str:
    """Send the packed block to the other hub only for a tail without a GDN projection."""
    dest = body.index("blk_t.get_noc_addr(t, 0)")
    start = body.rindex("for (uint32_t t = 0; t < 20; ++t)", 0, dest)
    end = body.index("cb_wait_front(CB_INJ, 1);", dest)
    pad = body[body.rindex("\n", 0, start) + 1:start]
    before = """#ifdef PD_QSA_RELAY
// The existing tail write barrier completes the packed transfer before QSA launches.
if (!RH_ON(F_PROJ)) {
    const uint64_t to = get_noc_addr(PD_RELAY_X, PD_RELAY_Y, base + PD_RELAY_XIN + rank * 1280);
    noc_async_write(get_read_ptr(CB_BLK), to, 1280);
} else
#endif
{"""
    return (body[:start-len(pad)] + indent(before, len(pad)) + "\n"
            + indent(body[start-len(pad):end].rstrip(), 4) + "\n" + pad + "}\n" + body[end-len(pad):])


def _relay_qsa(body: str) -> str:
    """The relay fills the local input, but a device position still needs its read barrier."""
    start = body.rindex("{", 0, body.index("const uint32_t blk = qa[8]"))
    end = body.index("if (pos_device)", body.index("to[8 * h + w]", start))
    pad = body[body.rindex("\n", 0, start) + 1:start]
    before = """#ifdef PD_QSA_RELAY
if (pos_device) {
    noc_async_read_barrier();
    invalidate_l1_cache();
}
#else"""
    body = (body[:start-len(pad)] + indent(before, len(pad)) + "\n"
            + body[start-len(pad):end-len(pad)] + "#endif\n" + body[end-len(pad):])
    # Adjacent rank slabs are already ordered in memory. Keep packets below 8 KiB.
    for region, size, chunk in (("QH_XIN", 1280, 5120), ("QH_XG", 3072, 6144)):
        call = f"mc(base + {region} + c * {size}, sreg + QC_ACT + c * {size}, {size});"
        site = body.index(call)
        first = body.rindex("for (uint32_t c = 0; c < RING; ++c)", 0, site)
        last = body.index("}", site) + 1
        pad = body[body.rindex("\n", 0, first) + 1:first]
        packed = [f"mc(base + {region} + {off}, sreg + QC_ACT + {off}, {chunk});"
                  for off in range(0, 4 * size, chunk)]
        body = (body[:first-len(pad)] + "#ifdef PD_QSA_PACK\n" + indent("\n".join(packed), len(pad))
                + "\n#else\n" + body[first-len(pad):last] + "\n#endif" + body[last:])
    # Only the single-row union sets PD_FRONT. The earlier tail has already
    # exchanged XIN, so both fabric senders must skip exchange zero.
    call = body.index("#ifdef PD_QSA_PACK")
    begin = body.rindex("exchange();", 0, call)
    end = body.index("#endif", call) + len("#endif")
    pad = body[body.rindex("\n", 0, begin) + 1:begin]
    front = """#ifdef PD_FRONT
// Rows 4..7 and the swapped pair use XIN as temporary space until the
// current position is known. qa[8] now supplies this layer's ring offset.
++x;
noc_async_write(base + QH_XIN, self | static_cast<uint64_t>(base + qa[8] + (position & 3) * 512), 512);
noc_async_write(base + QH_XIN + 512, self | static_cast<uint64_t>(base + qa[8] + 2048 + (position & 3) * 256), 256);
noc_async_write_barrier();
#else"""
    body = (body[:begin-len(pad)] + indent(front, len(pad)) + "\n"
            + body[begin-len(pad):end] + "\n#endif" + body[end:])
    loop = "for (uint32_t x = 0; x < NX * n_steps; ++x) {"
    if body.count(loop) != 1:
        raise GenError("missing reverse QSA exchanges")
    return body.replace(loop, """#ifdef PD_FRONT
    constexpr uint32_t first_exchange = 1;
#else
    constexpr uint32_t first_exchange = 0;
#endif
    for (uint32_t x = first_exchange; x < NX * n_steps; ++x) {""")


# ---- line edits on a generated body: by a line's text without its indentation, new lines taking that line's indentation
def _lines(body: str) -> list[str]:
    return body.split("\n")


def _find(lines: list[str], text: str, *, prefix: bool = False, count: int = 1, nth: int = 0) -> int:
    """The index of the line whose text (without indentation) is ``text`` (``prefix``: starts with it); it must occur
    ``count`` times, and the ``nth`` of them is returned."""

    hits = [i for i, ln in enumerate(lines) if (ln.strip().startswith(text) if prefix else ln.strip() == text)]
    if len(hits) != count:
        raise GenError(f"expected {count} line(s), found {len(hits)}: {text!r}")
    return hits[nth]


def _padded(lines: list[str], at: int, new: list[str]) -> list[str]:
    """``new`` with line ``at``'s indentation (a preprocessor line stays at column 0; four more spaces a leading tab)."""

    pad = lines[at][: len(lines[at]) - len(lines[at].lstrip())]
    out = []
    for ln in new:
        depth = len(ln) - len(ln.lstrip("\t"))
        ln = ln.lstrip("\t")
        out.append(ln if not ln or ln.startswith("#") else pad + "    " * depth + ln)
    return out


# ---- The rows program's edits of route_hub.hpp (wt/qsarows and wt/rowsprog made them in the block itself), as steps of the
# generator, so that the committed block is this file's output.
ATTN_READ = "for (uint32_t t = 0; t < 20; ++t) {  // value j of the attention output goes to byte 2 j of its slab"
ATTN_ELSE = "} else if (CT::rows == 1 || args[xa + 1] > 1) {  // rows > 1, 0 or 1: a QSA rows hub handed row r over (the header)"
ATTN_HALF = "if (!RH_ON(F_OUT) && !(CT::rows > 1 && xs[1] == 1)) {  // 1: the QSA rows hub wrote the row in place"
CLOCK = "static_cast<uint32_t>(pd_clock())"


def _rows_program_body(body: str) -> str:
    """A QSA rows hub's row handed over in L1 (step word 1 is 0 or 1), and ROUTE_LEAN_STAMPS."""

    ls = _lines(body)
    at = _find(ls, ATTN_READ) - 1
    if ls[at].strip() != "} else {":
        raise GenError("the attention output's read is not the gated tensor's else branch")
    ls[at : at + 1] = _padded(ls, at, [ATTN_ELSE])
    at = _find(ls, f"auto mark = [&]() {{ stamp[at++] = {CLOCK}; }};")
    ls[at : at + 1] = _padded(ls, at, ["#if defined(ROUTE_LEAN_STAMPS)", "auto mark = [&]() {};", "(void)at;", "#else", ls[at].strip(), "#endif"])
    at = _find(ls, "mark();  // start")
    ls[at + 1 : at + 1] = _padded(ls, at, ["#if defined(ROUTE_LEAN_STAMPS)", f"stamp[0] = {CLOCK};", "#endif"])
    at = _find(ls, "half(base + STAGE_OFF + 64 * t, base + ATTN_OFF + 64 * t + 32);") - 2
    if ls[at].strip() != "if (!RH_ON(F_OUT)) {":
        raise GenError("the attention output's second halves are not copied under !F_OUT")
    ls[at : at + 1] = _padded(ls, at, [ATTN_HALF])
    at = _find(ls, "pd_store(base + 4, s + 1);")
    ls[at:at] = _padded(ls, at, ["#if defined(ROUTE_LEAN_STAMPS)", f"stamp[1] = {CLOCK};  // the step's end", "#endif"])
    return "\n".join(ls)


# ---- The one-row switches of wt/one81 (full.py --hub-tail-early, --hub-no-keep, --qsa-out-relay, --edge-stamps): each is a
# define that layer_route's union adds to both hubs, absent by default, so every other build keeps its code.
def _edge(ls: list[str], area: str, words: dict) -> None:
    """PD_EDGE_STAMPS: the kernel's own ends in free stamp words: before the fabric connection opens, before it closes, and
    after the last barrier, a word each for the BRISC and the NCRISC (``words``: risc -> (in, closing, out))."""

    def stamps(k: int, note: str) -> list[str]:
        return ["#ifdef PD_EDGE_STAMPS", "#if defined(COMPILE_FOR_BRISC)", f"pd_store(base + {area} + 4 * {words['brisc'][k]}, {CLOCK});  // {note}",
                "#else", f"pd_store(base + {area} + 4 * {words['ncrisc'][k]}, {CLOCK});", "#endif", "#endif"]

    at = _find(ls, "LineSender line;")
    ls[at:at] = _padded(ls, at, ["// PD_EDGE_STAMPS (full.py --edge-stamps, a diagnostic build): this kernel's own ends in the stamp words no phase takes",
                                 *stamps(0, "the kernel's entry, before its fabric connection opens")])
    at = _find(ls, "line.close();")
    at = at if ls[at - 1].strip() != "if constexpr (CT::rows == 1) {" else at - 1
    ls[at:at] = _padded(ls, at, stamps(1, "every step done (the NCRISC: every exchange sent), before the connection closes"))
    at = _find(ls, "noc_async_full_barrier();")
    ls[at + 1 : at + 1] = _padded(ls, at, stamps(2, "the kernel's exit"))


CHAIN_WORDS = {"launches": 0, "inside": 1, "gaps": 2, "largest gap": 3, "GDN inside": 4, "QSA inside": 5, "previous exit": 6, "GDN launches": 7,
               "QSA launches": 8, "launch of the largest gap": 9, "launches a step": 10, "position in the step": 11, "gap by position": 16,
               "inside by position": 72}
CHAIN_POSITIONS = 56  # launches a step that have a word of their own (words 16 to 71 and 72 to 127); the area is 128 words


def _chain(ls: list[str]) -> None:
    """PD_CHAIN_LOG (full.py --chain-log, a diagnostic build): the route hub's BRISC adds up, over every launch since the host
    zeroed the words, its own residency and the gaps between its launches (``CHAIN_WORDS``; persistent/chain_log.py reads them)."""

    w = CHAIN_WORDS
    at = _find(ls, "LineSender line;")
    ls[at:at] = _padded(ls, at, [
        "// PD_CHAIN_LOG (full.py --chain-log N, a diagnostic build; its value: the log's 128 words from this hub's base, the last",
        "// four steps' stamp words, which no launch of the one program reaches): running sums over the launches since the host",
        "// zeroed the words, in clock ticks.  Word 0 the launches, 1 the sum of (this kernel's exit - its entry), 2 the sum of",
        "// (entry - the launch before's exit), 3 the largest of those gaps and 9 the launch it came before, 4 and 7 the GDN",
        "// launches' part of word 1 and their count, 5 and 8 the QSA launches' (a lead launch is in neither), 6 the last exit",
        "// (0: none yet).  When the host wrote the launches of a step into word 10, word 11 is this launch's position in",
        f"// its step and words {w['gap by position']} + p and {w['inside by position']} + p add up the gap before position p and its residency (p < {CHAIN_POSITIONS}).",
        "// Nothing else writes these words: a launch's stamps are its steps' 32 words each from STAMP_OFF, and the host writes",
        "// the hub's ones and mask alone.",
        "#ifdef PD_CHAIN_LOG", "#if defined(COMPILE_FOR_BRISC)",
        'static_assert(CT::rows == 1, "PD_CHAIN_LOG: a one-row launch");',
        f"const uint32_t pd_chain_in = {CLOCK};", "#endif", "#endif"])
    at = _find(ls, "noc_async_full_barrier();")
    ls[at + 1 : at + 1] = _padded(ls, at, [
        "#ifdef PD_CHAIN_LOG", "#if defined(COMPILE_FOR_BRISC)",
        "{",
        "\tvolatile tt_l1_ptr uint32_t* chain = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + PD_CHAIN_LOG);",
        f"\tconst uint32_t out = {CLOCK} | 1u;  // never 0: 0 is no launch yet",
        "\tconst uint32_t inside = out - pd_chain_in, before = chain[6], per = chain[10], pos = chain[11];",
        f"\tconst bool own = pos < per && pos < {CHAIN_POSITIONS};",
        "\tif (before != 0) {",
        "\t\tconst uint32_t gap = pd_chain_in - before;",
        "\t\tchain[2] = chain[2] + gap;",
        "\t\tif (gap > chain[3]) {",
        "\t\t\tchain[3] = gap;",
        "\t\t\tchain[9] = chain[0];",
        "\t\t}",
        "\t\tif (own) {",
        f"\t\t\tchain[{w['gap by position']} + pos] = chain[{w['gap by position']} + pos] + gap;",
        "\t\t}",
        "\t}",
        "\tchain[0] = chain[0] + 1;",
        "\tchain[1] = chain[1] + inside;",
        "\tif (RH_ON(F_OUT)) {  // a GDN layer's launch",
        "\t\tchain[4] = chain[4] + inside;",
        "\t\tchain[7] = chain[7] + 1;",
        "\t} else if (!RH_ON(F_LEAD)) {  // a QSA layer's",
        "\t\tchain[5] = chain[5] + inside;",
        "\t\tchain[8] = chain[8] + 1;",
        "\t}",
        "\tif (own) {",
        f"\t\tchain[{w['inside by position']} + pos] = chain[{w['inside by position']} + pos] + inside;",
        "\t}",
        "\tchain[11] = pos + 1 < per ? pos + 1 : 0;",
        "\tchain[6] = out;",
        "}",
        "#endif", "#endif"])


def _one81_route(body: str) -> str:
    ls = _lines(body)
    # --qsa-out-relay, the route hub's side: at one row too a step whose attention-output address is 1 has its row in place
    at = _find(ls, ATTN_ELSE)
    ls[at : at + 1] = _padded(ls, at, ["} else if ((CT::rows == 1 && !PD_ATTN_IN_PLACE) || args[xa + 1] > 1) {  // 0 or 1: a QSA hub of the launch handed the row over (the header)"])
    at = _find(ls, ATTN_HALF)
    ls[at : at + 1] = _padded(ls, at, ["if (!RH_ON(F_OUT) && !((CT::rows > 1 || PD_ATTN_IN_PLACE) && xs[1] == 1)) {  // 1: the QSA hub wrote the row in place"])
    # --hub-tail-early: the tail's token as soon as the residual is packed
    at = _find(ls, "mark();  // residual written")
    ls[at + 1 : at + 1] = _padded(ls, at, [
        "#ifdef PD_TAIL_EARLY",
        "// PD_TAIL_EARLY (full.py --hub-tail-early): the tail's read takes the new residual from CB_XO, which is packed by now, so the",
        "// compute starts it here, beside the copies of the residual below, and not after them",
        "if (RH_ON(F_TAIL) && xs[5]) {", "\ttoken();", "}", "#endif"])
    at = _find(ls, "const uint32_t x12 = base + X[PAIRS + 2].off + (s & 1) * 4 * X12_STRIDE;") + 1
    if ls[at].strip() != "token();":
        raise GenError("the tail's token does not follow its X12 slots")
    ls[at : at + 1] = _padded(ls, at, ["#ifdef PD_TAIL_EARLY", "if (RH_ON(F_LEAD)) {  // a lead step writes no residual: its tail's token is still here",
                                       "\ttoken();", "}", "#else", "token();", "#endif"])
    # --hub-no-keep: the host's copies of every step's residual and expert ids
    at = _find(ls, "{  // keep every step's residual where the host reads it", prefix=True)
    end = next(i for i in range(at + 1, len(ls)) if ls[i] == ls[at][: len(ls[at]) - len(ls[at].lstrip())] + "}")
    if not any("KEPT_OFF" in ln for ln in ls[at:end]) or not any("noc_async_write_barrier();" in ln for ln in ls[at:end]):
        raise GenError("the kept residual's block is not the one expected")
    ls[end + 1 : end + 1] = ["#endif"]
    ls[at:at] = _padded(ls, at, ["#ifndef PD_NO_KEEP  // PD_NO_KEEP (full.py --hub-no-keep): no copy for the host (oneshot.hub_view reads stale slots)"])
    _chain(ls)  # before _edge: the log's entry is read first and its exit written last
    _edge(ls, "STAMP_OFF", {"brisc": (27, 23, 26), "ncrisc": (24, 22, 25)})
    return "\n".join(ls)


QSA_END = ["cb_wait_front(O2_CB, 1);", "noc_async_write(get_read_ptr(O2_CB), self | static_cast<uint64_t>(base + QH_OUT), 2560);", "{", None,
           "cb_wait_front(O3_CB, 1);", "const uint32_t o3 = get_read_ptr(O3_CB), outt = qa[9];", "for (uint32_t t = 0; t < 20; ++t) {",
           "const uint64_t tile = get_noc_addr_from_bank_id<true>(t & 7, outt + (t >> 3) * 2048);", "noc_async_write(o3 + 64 * t, tile, 32);",
           "noc_async_write(o3 + 64 * t + 32, tile + 512, 32);", "}", "noc_async_write_barrier();", "cb_pop_front(O3_CB, 1);", "}",
           "noc_async_write_barrier();", "cb_pop_front(O2_CB, 1);", "mark();", "stamp[24] = prefix;", None, None, "mc_go(scratch, go, 0);",
           "if (QH_ON(Q_HANDOFF)) {", None, "}"]


def _one81_qsa(body: str) -> str:
    ls = _lines(body)
    # --qsa-out-relay, the QSA hub's side: the packed row to the route hub's slab, the handoff, then today's tensor
    at = _find(ls, QSA_END[0])
    old = ls[at : at + len(QSA_END)]
    if any(want is not None and got.strip() != want for want, got in zip(QSA_END, old)):
        raise GenError("the QSA hub's last phase is not the one --qsa-out-relay rewrites")
    signal = old[22].strip()
    if "Handoff::Signal" not in signal:
        raise GenError("the QSA hub's handoff is not where --qsa-out-relay expects it")
    new = ["// PD_QSA_OUT_RELAY (full.py --qsa-out-relay; its value: the route hub's attention slab, from this hub's base, which is the",
           "// route hub's): the packed row (value j at byte 2 j, as the route hub lays it out after its own read) goes straight into",
           "// the route hub's slab, which its step takes as it stands (its attention-output address is 1), and the handoff follows",
           "// once it has landed; today's tensor is written after the handoff, beside the route, for the host",
           QSA_END[0], QSA_END[1], "cb_wait_front(O3_CB, 1);",
           "noc_async_write(get_read_ptr(O3_CB), get_noc_addr(CT::handoff_x, CT::handoff_y, base + PD_QSA_OUT_RELAY), 1280);",
           "noc_async_write_barrier();", "mark();", "stamp[24] = prefix;", "mc_go(scratch, go, 0);  // before the handoff, as below",
           "if (QH_ON(Q_HANDOFF)) {", "\t" + signal, "}", "{", "\tconst uint32_t o3 = get_read_ptr(O3_CB), outt = qa[9];",
           "\tfor (uint32_t t = 0; t < 20; ++t) {", "\t\t" + QSA_END[7], "\t\t" + QSA_END[8], "\t\t" + QSA_END[9], "\t}",
           "\tnoc_async_write_barrier();", "\tcb_pop_front(O3_CB, 1);", "}", "cb_pop_front(O2_CB, 1);"]
    ls[at : at + len(QSA_END)] = ["#ifdef PD_QSA_OUT_RELAY", *_padded(ls, at, new), "#else", *old, "#endif"]
    _edge(ls, "QH_STAMP", {"brisc": (20, 18, 21), "ncrisc": (22, 19, 23)})
    return "\n".join(ls)


def route_hub(kdir: Path) -> str:
    dm = (kdir / "fl_hub_dm.cpp").read_text()
    cm = (kdir / "fl_hub_compute.cpp").read_text()
    for old, new, count, why in ROUTE_DM:
        dm = sub(dm, old, new, count, why) if count else dm
    for old, new, count, why in ROUTE_COMPUTE:
        cm = sub(cm, old, new, count, why)
    dm, cm = strip_includes(dm, ROUTE_DM_INCLUDES), strip_includes(cm, ROUTE_COMPUTE_INCLUDES)
    syms = Symbols(ROUTE_FIXED, ROUTE_VARIANT, KEPT)
    dm, cm = preprocess(drop_header_comment(dm), syms), preprocess(drop_header_comment(cm), syms)
    dm_top, dm_body = body_of(dm)
    cm_top, cm_body = body_of(cm)
    # semaphore ids: compile-time arguments
    dm_body = dm_body.replace("DONE_SEM0", "CT::done_sem0")
    code = re.sub(r"//.*", "", dm_body + dm_top + cm_body + cm_top)
    for name in ("INPUT_SEM", "READS_SEM", "PREFETCH_SEM", "PROJ_SEM", "INPUT_COUNT", "LAYERS", "ONESHOT_ARGS", "GAMMA_ADDRS"):
        if re.search(rf"\b{name}\b", code):
            raise GenError(f"{name} is left in the route hub's code")
    # a step's arguments: xs (and x0, step 0's, before the steps) are Args views
    dm_body = re.sub(r"get_arg_val<uint32_t>\(xs \+ (\w+)\)", r"xs[\1]", dm_body)
    dm_body = args_calls(dm_body)
    dm_body = _relay_route(dm_body)
    dm_body = _rows_program_body(dm_body)
    dm_body = _one81_route(dm_body)
    cm_body = args_calls(cm_body)
    for top in (dm_top, cm_top):
        if "get_arg_val" in top.replace("get_arg_val<uint32_t>(a", ""):
            raise GenError("a file-scope argument read that is not a multicast rectangle's")
    text = ROUTE_TEMPLATE.format(dm_top=indent(tidy(dm_top).strip("\n"), 0), dm_body=indent(tidy(dm_body).strip("\n"), 8),
                                 cm_top=indent(tidy(cm_top).strip("\n"), 0), cm_body=indent(tidy(cm_body).strip("\n"), 8))
    return _restore_last(_pack_gdn(_pack_tail(_early_gu(text))))


def _pack_gdn(text: str) -> str:
    """Only the GDN output gather uses 3072-byte slices. Rank-local X3 and tail layouts are independent."""
    text = sub(text, "// contiguous rank slices in the now free X3 region", """// contiguous projection rows
#ifdef PD_PACK_GDN
    {X3_OFF, 3072, 3072},
#endif""")
    marker = "constexpr uint32_t packets(uint32_t bytes)"
    text = sub(text, marker, """#ifdef PD_PACK_GDN
static_assert(X3_STRIDE >= 3072);
constexpr uint32_t GATED_X = PAIRS + 4;
#else
constexpr uint32_t GATED_X = PAIRS;
#endif

""" + marker)
    text = sub(text, "kind == PROJ_X ? X3_STRIDE", "kind >= PROJ_X ? X3_STRIDE", 2)
    text = sub(text, "slot < PRE ? PAIRS :", "slot < PRE ? GATED_X :")
    text = sub(text, "exchange(PAIRS, s);  // every chip's gated values", "exchange(GATED_X, s);  // every chip's gated values")
    for name in ("gx", "gxs"):
        text = sub(text, name + " + rank * X3_STRIDE + 64 * t", name + " + rank * X[GATED_X].stride + 64 * t", 2)
    start = text.rindex("for (uint32_t c = 0; c < RING; ++c) {", 0, text.index("mc(gxs + c * X3_STRIDE"))
    end = text.index("mc_go(scratch, go_addr, G * s + 1);", start)
    return text[:start] + """#ifdef PD_PACK_GDN
                        mc(gxs, act + ACT_U, 6144);
                        mc(gxs + 6144, act + ACT_U + 6144, 6144);
#else
                        """ + text[start:end] + """#endif
                        """ + text[end:]


def _pack_tail(text: str) -> str:
    """Only the projected tail needs a compact exchange. Preserve X3 parity and both preceding uses."""
    text = sub(text, "constexpr Exchange X[4]", "constexpr Exchange X[]")
    end = "// the tail read's, after the step's three"
    text = sub(text, end, end + """
#ifdef PD_PACK_TAIL
    {X3_OFF, 1280, 1280},  // contiguous rank slices in the now free X3 region
#endif""")
    definition = "constexpr uint32_t packets(uint32_t bytes)"
    text = sub(text, definition, """#ifdef PD_PACK_TAIL
static_assert(PAIRS == 1 && RING == 4 && X3_STRIDE >= 1280);
constexpr uint32_t PROJ_X = PAIRS + 3;
#else
constexpr uint32_t PROJ_X = PAIRS;
#endif

""" + definition)
    # The backward sender and forward sender must address identical rank slices.
    src = "base + X[kind].off + (s & 1) * 4 * X[kind].stride + rank * X[kind].stride"
    text = sub(text, src, """base + X[kind].off + (s & 1) * 4 *
#ifdef PD_PACK_TAIL
                    (kind == PROJ_X ? X3_STRIDE : X[kind].stride)
#else
                    X[kind].stride
#endif
                    + rank * X[kind].stride""", 2)
    text = sub(text, "lead ? (slot == 0 ? PAIRS + 2 : PAIRS) : slot < PRE ? PAIRS : slot - PRE <= PAIRS + 2 ? slot - PRE : PAIRS;",
               "lead ? (slot == 0 ? PAIRS + 2 : PROJ_X) : slot < PRE ? PAIRS : slot - PRE <= PAIRS + 2 ? slot - PRE : PROJ_X;")
    begin = text.index("noc_async_write(get_read_ptr(CB_BLK), self | static_cast<uint64_t>(x3t")
    end = text.index("mc_go(scratch, go_addr, g0 + PH + 3);", begin)
    packed = """#ifdef PD_PACK_TAIL
                                noc_async_write(get_read_ptr(CB_BLK), self | static_cast<uint64_t>(x3t + rank * 1280), 1280);
                                noc_async_write_barrier();
                                exchange(PROJ_X, s);
                                mc(x3t, act + ACT_H, RING * 1280);
#else
                                """
    return text[:begin] + packed + text[begin:end] + "#endif\n                                " + text[end:]


def _early_gu(text: str) -> str:
    """Reuse the drained router counter, keeping the original full gate/up barrier for slab two."""
    wait = "pd_wait_ge(done[3], need[3] += cores[3]);"
    text = sub(text, wait, """
#ifdef PD_EARLY_GU
                    // No expert can signal before all router arrivals: its weights require the ID GO.
                    pd_wait_ge(done[2], need[2] += cores[3]);
#else
                    pd_wait_ge(done[3], need[3] += cores[3]);
#endif""".lstrip())
    wait_hp = "cb_wait_front(CB_HP, 2);"
    text = sub(text, wait_hp, """#ifdef PD_EARLY_GU
                    pd_wait_ge(done[3], need[3] += cores[3]);
                    token();
#endif
                    cb_wait_front(CB_HP, 2);""")
    loop = "for (uint32_t t = 0; t < 2; ++t) {\n                    fpu_sums();"
    return sub(text, loop, """for (uint32_t t = 0; t < 2; ++t) {
#ifdef PD_EARLY_GU
                    if (t == 1) { await(); }
#endif
                    fpu_sums();""")


def _restore_last(text: str) -> str:
    """ROUTE_RESTORE_LAST (rows_served.probe_args' restore_last; absent by default): P_1's restore in a verify pass's last
    launch alone.  Applied to the finished text and not to kernel_main's body: the two forms of the condition open the same
    block, which the body's brace matching (``body_of``) does not read through a preprocessor conditional."""

    at = " " * 16
    old = f"{at}if (rh_row == 0) {{\n{at}    const uint32_t t0 = static_cast<uint32_t>(pd_clock());\n{at}    noc_async_write_barrier();\n"
    new = ("#ifdef ROUTE_RESTORE_LAST\n"
           f"{at}// ROUTE_RESTORE_LAST: the restore runs in the launches whose step flags carry bit 7 alone (the host sets it\n"
           f"{at}// on hub 0 in a verify pass's last launch): the words are P_1's, and no P_1 launch runs inside a pass.\n"
           f"{at}if (rh_row == 0 && (rh_flags & 128u) != 0) {{\n"
           "#else\n"
           f"{at}if (rh_row == 0) {{\n"
           "#endif\n"
           f"{at}    const uint32_t t0 = static_cast<uint32_t>(pd_clock());\n{at}    noc_async_write_barrier();\n")
    return sub(text, old, new, 1, "ROUTE_RESTORE_LAST: the condition of P_1's restore")


ROUTE_TEMPLATE = """\
// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// RouteHub: the route hub of the persistent decode (one core a chip) as a block in the B1 unified-kernel format.  GENERATED by
// b1/tools/gen_hubs.py from kernels/fl_hub_dm.cpp (NCRISC and BRISC) and kernels/fl_hub_compute.cpp (TRISC); edit those and
// regenerate, not this file.  It multicasts the activations and GO, waits for the streamers' DONE counts, exchanges with the
// other chips over its fabric line, and runs the gated-residual math and the router's top-10, as today's kernels do.
//
// Variants.  Today's kernels are built per launch with the defines TAIL_READ, GDN_PROJ, GDN_OUT, INPUT_SEM (with INPUT_COUNT)
// and READS_SEM; here each is a bit of a step's flags word (F_TAIL, F_PROJ, F_OUT, F_INPUT, F_READS), so one binary runs any
// layer's launch, and one launch may run steps of different kinds (a program that stays loaded across layers).  The
// compile-time mask CT::has says which variants the build carries: a build with one variant's bits is that variant's kernel;
// the stage-3 build has every bit.  RUN_STEPS (several steps a launch) is the only form: one step is today's one-step launch.
// F_SIGNAL is new: after a step's tail read the hub raises CT::qsa_sem on the QSA hub (CT::qsa_x, CT::qsa_y), whose next layer
// reads that input in the same launch.  F_LEAD is new too: a lead step runs only the tail (the attention GR read of the layer
// whose launch follows, on the residual it reads into L1, and that layer's GDN projection), for a layer whose launch before
// ran no tail (layers 0 and 1: the embedding and the PLE come between); the residual stays in L1 for the layer's own launch.
//
// Compile-time arguments: positional, today's (the gamma tensor's accessor, then the gated tensor's, in every build); named
// (route_hub::DmCTArgs, both data-movement RISCs): has, go_stride, done_sem0, input_sem, reads_sem, prefetch_sem, proj_sem,
// qsa_sem, qsa_x, qsa_y, rows; (ComputeCTArgs): has.  Defines: today's layout defines (the hub region's offsets, the activation
// region's, the exchange sizes, the buffer ids CB_*, MAX_PAYLOAD, STAMP_WORDS; oneshot.OneShot.pieces's names without the
// variant defines and without LAYERS, PAIRS, ONESHOT, GAMMA_ADDRS, RUN_STEPS).
//
// Runtime arguments, from the block's base (data-movement RISCs): 0 n_steps, 1 rank, 2 region base, 3 activation base, 4 and 5
// the exchange counters' addresses, 6 unused, 7..11 unused (the counts are a step's), 12 n_rects, 13.. n_rects x (x0, y0, x1,
// y1, dests, loopback); then n_steps blocks of STEP_ARGS words (route_hub::A_*): 0 gamma, 1 the attention output (a GDN step:
// the gated tensor), 2 the injection (0: in L1), 3 the residual to read (0: in L1), 4 the residual to write, 5 the next layer's
// block input (a tail step; else 0), 6 1 with a projection, 7 the cores raising the projection's DONE, 8 the cores raising the
// output projection's DONE, 9 the flags, 10 the handoffs to wait for (INPUT), 11 the reads to wait for (READS), 12..16 the
// cores raising DONE 0..4; then the fabric connection's.  TRISC: 0 n_steps, 1 region base, 2 rank, then a flags word a step.
// The compute needs HiFi4, fp32 DST, full sync and UnpackToDestFp32 on CB_VF, as today.
//
// rows > 1 (the MTP verify pass, NOTES 29b; new): the hub of one row of a launch at several rows.  Its activation base is its
// row's region in the streamers' L1.  A fabric core (route_fabric.hpp) owns the route's channels: each exchange's payload goes
// to it, and it sends the one-row hub's packets to this row's hub on the other chips.  Hub 0 merges every row's ten experts into
// their union (mr_union.h) and multicasts it with the ids phase's GO; the other hubs raise no GO for that phase.  In place of the
// fabric connection's arguments: 0 the row, 1-2 the fabric core's NOC x y, 3-4 hub 0's, 5 the union's address in the streamers'
// L1.  The region is RH_ROWS_BYTES longer than today's (this hub's scratch).  The compute is today's.  A QSA layer's step whose
// attention-output address (step word 1) is 0 or 1 reads nothing: a QSA rows hub of the same launch wrote row r before raising
// this hub's INPUT semaphore, with 0 each tile's first and second 16 values into ATTN and STAGE (the hub copies STAGE in, as
// after its own read), with 1 the whole row in place at ATTN (no copy) (the rows program, b1/ROWS_PROGRAM.md 5.6).
//
// Stage S2 (b1/REDUCE.md; the define ROUTE_REDUCE, a mask of route_reduce.hpp's bits, absent by default): with RR_UNION every
// hub multicasts its own ten to its row's ids words with the ids phase's GO, as one row's hub does, and the streamers merge
// the union themselves; with RR_X4 a handoff's descriptor word 3 is the slice each other chip gets (X4: a quarter of the
// payload, else 0), and the fabric core sends X4 as those slices.  With RR_TURN the hubs multicast one at a time in row order
// (turn_take, turn_pass), with three more RT args after the row's six; with RR_H1 a hub multicasts h, the four chips' block
// outputs, as one 5120-byte write a rectangle instead of four (h_cat; the region is RH_HCAT_BYTES longer still).  With RR_ONE
// (not with RR_TURN) hub 0 multicasts every row's events from the staging buffer RR_ONE_CB that the other hubs fill (one_mc,
// one_signal, one_rows), with 2 R more RT args after the row's six; RR_GROUP sends them in groups behind one flush (one_group).
// With RR_TWO (with RR_ONE and RR_LINK) hub 0's NCRISC sends the last R / 2 rows' parts of every event on NoC 0 while its BRISC
// sends the others' on NoC 1 (two_post, two_serve; the staging buffer is one page longer for the event descriptors).
#pragma once

#if defined(TAIL_READ) || defined(GDN_PROJ) || defined(GDN_OUT) || defined(INPUT_SEM) || defined(READS_SEM) || defined(RUN_STEPS) || defined(LAYERS) || defined(LEAD_TAIL)
#error "RouteHub takes today's variant defines as flags and compile-time arguments: do not pass them (stage3_hubs/op.py drops them)"
#endif

#include "block_common.hpp"
#include "handoff.hpp"
#include "route_rows.hpp"
#include "route_reduce.hpp"

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "../../kernels/fl_rank.h"
#include "../../kernels/mr_union.h"
#include "../../../ttnn/fused/gr_fold/kernels/transport_phase.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "../../kernels/fl_rank.h"
#ifdef TRISC_MATH
#include "sfpu/ckernel_sfpu_converter.h"
#endif
#endif

namespace pd_blocks {{

namespace route_hub {{
static_assert(PAIRS == 1, "RouteHub is generated for one gated-residual pair a step (ONESHOT)");
// a step's flags
constexpr uint32_t F_OUT = 1, F_TAIL = 2, F_PROJ = 4, F_INPUT = 8, F_READS = 16, F_SIGNAL = 32, F_LEAD = 64, F_ALL = 127;
// a step's block of arguments
constexpr uint32_t STEP_ARGS = 17, A_FLAGS = 9, A_INPUT = 10, A_READS = 11, A_CORES = 12, A_OUT_CORES = 8;
}}  // namespace route_hub

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
namespace route_hub_dm {{
using namespace route_hub;
constexpr uint32_t KEEP_SLOTS = (KEPT_OFF - XOUT_OFF) / 8192;  // the region's residual slots for the host
// rows > 1: this hub's scratch after today's region: the descriptor it hands the fabric core; hub 0's count of the other rows'
// tens, the turns the hub before has passed (RR_TURN), the rows' tens (64 bytes a row), the union; with RR_H1 then the four
// chips' h slices side by side (RH_HCAT_BYTES more)
constexpr uint32_t RH_ROWS = STAGE_OFF + 100 * 64, RH_DESC = RH_ROWS, RH_IDS = RH_ROWS + 16, RH_TURN = RH_ROWS + 32, RH_UIN = RH_ROWS + 64;
constexpr uint32_t RH_UOUT = RH_UIN + 64 * MR_MAX_ROWS, RH_ROWS_BYTES = RH_UOUT + 256 - RH_ROWS;
constexpr uint32_t RH_HCAT = RH_ROWS + RH_ROWS_BYTES, RH_HCAT_BYTES = 4 * 1280;
static_assert(X12_BYTES <= route_rows::RF_SLOT_BYTES && X3_BYTES <= route_rows::RF_SLOT_BYTES && X4_BYTES <= route_rows::RF_SLOT_BYTES,
              "an exchange fits a fabric core's slot");
// rows > 1: this hub's row, the fabric core and hub 0 (NOC addresses at 0), and the union's address in the streamers' L1, set
// when the block starts (statics, as RECT0 is, so the step's lambdas capture nothing new)
static uint32_t rh_row, rh_union;
static uint64_t rh_fab, rh_hub0;
FORCE_INLINE void rows_args(uint32_t at) {{
    rh_row = get_arg_val<uint32_t>(at);
    rh_fab = get_noc_addr(get_arg_val<uint32_t>(at + 1), get_arg_val<uint32_t>(at + 2), 0);
    rh_hub0 = get_noc_addr(get_arg_val<uint32_t>(at + 3), get_arg_val<uint32_t>(at + 4), 0);
    rh_union = get_arg_val<uint32_t>(at + 5);
}}
// rows > 1: an exchange's payload goes to the fabric core (slot j = 2 row + n % 2), then its descriptor (where it goes on the
// other chips' hubs of this row, which is its address here; its bytes; the counter it raises there), then this row's count
// there.  The fabric core sends it with the packets send() sends, so this hub's arrival counts are today's.  bytes 0: the stop.
FORCE_INLINE void rows_handoff(uint32_t base, uint32_t n, uint32_t src, uint32_t bytes, uint32_t sem) {{
    const uint32_t j = 2 * rh_row + (n & 1);
    if (bytes) {{
        noc_async_write(src, rh_fab | static_cast<uint64_t>(base + route_rows::RF_SLOTS + j * route_rows::RF_SLOT_BYTES), bytes);
    }}
    pd_store(base + RH_DESC, src);
    pd_store(base + RH_DESC + 4, bytes);
    pd_store(base + RH_DESC + 8, sem);
    if constexpr (RR_ON(RR_X4)) {{  // word 3: what each other chip gets (X4: its quarter, route_reduce.hpp), else 0
        pd_store(base + RH_DESC + 12, bytes == X4_BYTES ? X4_BYTES / 4 : 0);
    }}
    noc_async_write(base + RH_DESC, rh_fab | static_cast<uint64_t>(base + route_rows::RF_DESC + 16 * j), 16);
    noc_async_writes_flushed();  // the payload and the descriptor leave before the count, on the same VC
    noc_semaphore_inc(rh_fab | static_cast<uint64_t>(base + route_rows::RF_COUNT + 4 * rh_row), 1);
}}
// RR_TURN (route_reduce.hpp), rows > 1: the hubs multicast one at a time, in row order.  An event is a phase's multicasts with
// their GO, from its first mc() to its mc_go().  Hub r's k-th event waits until the hub of row r - 1 has passed k turns (its
// RH_TURN word here counts them; hub 0 never waits), and a hub passes its turn once every core has acknowledged the event's
// writes.  Every hub has the same events in the same order (the union, which hub 0 alone multicasts, is not one), so a hub's
// last event has had every turn the hub before passes, and it clears RH_TURN at its end.  RT args after the row's six: the next
// row's hub (NOC x y), the rows.
struct RowsTurn {{
    uint32_t word, events, rows;
    bool open;
    uint64_t next;
}};
[[maybe_unused]] static RowsTurn rh_turn;
FORCE_INLINE void turn_args(uint32_t at, uint32_t base) {{
    rh_turn = {{base + RH_TURN, 0, get_arg_val<uint32_t>(at + 2), false,
               get_noc_addr(get_arg_val<uint32_t>(at), get_arg_val<uint32_t>(at + 1), 0)}};
}}
[[maybe_unused]] static void __attribute__((noinline)) turn_take() {{  // a call at each event: the code stays small
    if (!rh_turn.open) {{
        rh_turn.open = true;
        ++rh_turn.events;
        if (rh_row != 0) {{
            pd_wait_ge(rh_turn.word, rh_turn.events);
        }}
    }}
}}
[[maybe_unused]] static void __attribute__((noinline)) turn_pass() {{
    if (rh_turn.open) {{
        rh_turn.open = false;
        if (rh_row + 1 < rh_turn.rows) {{
            noc_async_write_barrier();  // every core has the event's data and its GO
            noc_semaphore_inc(rh_turn.next | static_cast<uint64_t>(rh_turn.word), 1);
        }}
    }}
}}
// RR_H1 (route_reduce.hpp), rows > 1: h, the four chips' block outputs (the first 1280 bytes of each X3 slot), side by side at
// RH_HCAT, so that the hub multicasts it once (ACT_H holds them side by side too); the copies are this core's own NoC writes.
FORCE_INLINE void h_cat(uint32_t x3, uint64_t self, uint32_t base) {{
    for (uint32_t c = 0; c < 4; ++c) {{
        noc_async_write(x3 + c * X3_STRIDE, self | static_cast<uint64_t>(base + RH_HCAT + c * 1280), 1280);
    }}
    noc_async_write_barrier();
}}
// RR_ONE (route_reduce.hpp), rows > 1: one issuer.  Hub 0 multicasts every row's events (an event as RR_TURN's: a phase's
// multicasts and their GO, from its first mc() to its mc_go()), so no two hubs multicast at once and no event waits for another
// hub's acknowledgements.  At an event's mc() hub r (r >= 1) writes the bytes to its slot in hub 0's staging buffer (RR_ONE_CB,
// on every hub, so at the same address on all of them: two slots a row r >= 1, by the event's parity, ONE_SLOT bytes each), and
// at its mc_go() it raises its count on hub 0 instead of multicasting its GO.  Hub 0 multicasts its own row as before and
// records each piece's destination and bytes; after its GO it takes rows 1 .. R - 1 in order: it waits for row r's count,
// multicasts row r's bytes from the slot to the same destinations RH_ACT_BYTES r further on (row r's activation region) and
// row r's GO (the same value) to row r's GO word, then raises hub r's free count.  Hub r writes an event's slot once its free
// count has reached the event before last.  Every hub has the same events in the same order (hub 0's union and the semaphore
// GOs open none), and every event is followed by a DONE wait of its phase, so each row's GO has landed before its hub resets it
// at the launch's end.  Then hub 0 clears its counts (it waited for every one), and hub r waits for its free count to reach its
// events before clearing it.  RT args after the row's six: every row's hub (NOC x y), row 0's first.
constexpr uint32_t RH_ONE_CNT = RH_ROWS + 36, RH_ONE_FREE = RH_ROWS + 52;  // row r's count on hub 0: RH_ONE_CNT + 4 (r - 1)
constexpr uint32_t RH_ACT_BYTES = ACT_GO + 64;  // a row's activation region (layer.ACT: the GO word is last)
constexpr uint32_t ONE_SLOT = 12288, ONE_PIECES = 4;  // the largest event: PRE's four 3072-byte parts (route_reduce.ONE_SLOT)
static_assert(RH_ONE_CNT + 4 * (MR_MAX_ROWS - 1) <= RH_ONE_FREE && RH_ONE_FREE + 4 <= RH_UIN, "RR_ONE's words: the row scratch's free words");
struct RowsOne {{
    uint32_t base, stage, events, rows, n, off;
    bool open;
    uint32_t dst[ONE_PIECES], bytes[ONE_PIECES];
    uint64_t hub[MR_MAX_ROWS];
}};
[[maybe_unused]] static RowsOne rh_one;
// ROUTE_LEAN_STAMPS (P_R as one program, rows_program/one.py; absent by default, so every other build keeps its code): a step's
// stamps are its start (word 0) and its end (word 1) alone, without the phase marks between them, which saves the code the
// one program's kernel-config ring has no room for.  Word 28 (the projection written, in a launch of more than one step) and
// step 0's words 29 to 31 (the waits before the steps) stay.
// PD_QSA_OUT_RELAY (full.py --qsa-out-relay, one row; absent by default, so every other build keeps its code): the QSA hub of
// the launch writes its packed output row (value j at byte 2 j) into this hub's attention slab before its handoff, and the
// step's attention-output address is 1, as a QSA rows hub's at rows > 1.
#ifdef PD_QSA_OUT_RELAY
#define PD_ATTN_IN_PLACE 1
#else
#define PD_ATTN_IN_PLACE 0
#endif
#ifdef ROUTE_HUB_FINE
// ROUTE_HUB_FINE (the launch probe's --fine-stamps; absent by default, so every other build keeps its code): finer stamps in the
// words after the launch's last step's stamp words (rh_fine = STAMP_OFF + 128 n_steps), cleared at the launch's start.  Words 0
// to 6 are clock stamps inside two segments: the gated values exchanged, PRE's GO, the partial rows in and u ready (u out); the
// tail's u ready, its GO and GR gathered (tail X12).  With RR_ONE, word 8 + 5 (e - 1) + k adds up the clock's ticks of event e
// (1 .. FINE_EVENTS, in the hub's event order): k = 0 the event's own multicasts (hub r: its unicasts to hub 0), 1 its own GO
// (hub r: its count on hub 0), and on hub 0, 2 the waits for the other rows' counts, 3 their multicasts, 4 their GOs and free
// counts.  A GO here is the one before PRE's or u's mark, so the marks after it include the other rows' parts on hub 0.
constexpr uint32_t FINE_EVENTS = 12, FINE_WORDS = 8 + 5 * FINE_EVENTS;
[[maybe_unused]] static uint32_t rh_fine, rh_fine_t;
FORCE_INLINE uint32_t fine_clock() {{
    return static_cast<uint32_t>(pd_clock());
}}
FORCE_INLINE void fine_start(uint32_t at) {{
    rh_fine = at;
    for (uint32_t k = 0; k < FINE_WORDS; ++k) {{
        pd_store(at + 4 * k, 0);
    }}
}}
FORCE_INLINE void fine_mark(uint32_t k) {{
    pd_store(rh_fine + 4 * k, fine_clock());
}}
FORCE_INLINE void fine_add(uint32_t event, uint32_t k, uint32_t from) {{
    if (event >= 1 && event <= FINE_EVENTS) {{
        const uint32_t a = rh_fine + 4 * (8 + 5 * (event - 1) + k);
        pd_store(a, pd_load(a) + (fine_clock() - from));
    }}
}}
#endif
FORCE_INLINE void one_args(uint32_t at, uint32_t base, uint32_t rows) {{
    rh_one.base = base;
    if constexpr (RR_ON(RR_ONE)) {{
        rh_one.stage = get_write_ptr(route_reduce::RR_ONE_CB);  // no page is ever pushed: the buffer's start
    }}
    rh_one.events = 0;
    rh_one.rows = rows;
    rh_one.open = false;
    for (uint32_t r = 0; r < rows; ++r) {{
        rh_one.hub[r] = get_noc_addr(get_arg_val<uint32_t>(at + 2 * r), get_arg_val<uint32_t>(at + 2 * r + 1), 0);
    }}
}}
FORCE_INLINE uint32_t one_slot(uint32_t row, uint32_t event) {{
    return rh_one.stage + (2 * (row - 1) + (event & 1)) * ONE_SLOT;
}}
[[maybe_unused]] static bool __attribute__((noinline)) one_mc(uint32_t src, uint32_t dst, uint32_t bytes) {{
    if (!rh_one.open) {{  // the event's first multicast
        rh_one.open = true;
        ++rh_one.events;
        rh_one.n = 0;
        rh_one.off = 0;
        if (rh_row != 0 && rh_one.events > 2) {{
            pd_wait_ge(rh_one.base + RH_ONE_FREE, rh_one.events - 2);  // hub 0 has multicast this slot's last event
        }}
    }}
    if (rh_row == 0) {{  // hub 0 multicasts its own row now, and the other rows' to the same places after its GO
        if constexpr (RR_ON(RR_JOIN)) {{  // a piece that continues the last one's destination joins it (as their bytes do in a slot)
            if (rh_one.n != 0 && rh_one.dst[rh_one.n - 1] + rh_one.bytes[rh_one.n - 1] == dst) {{
                rh_one.bytes[rh_one.n - 1] += bytes;
                return false;
            }}
        }}
        rh_one.dst[rh_one.n] = dst;
        rh_one.bytes[rh_one.n] = bytes;
        ++rh_one.n;
        return false;
    }}
    noc_async_write(src, rh_hub0 | static_cast<uint64_t>(one_slot(rh_row, rh_one.events) + rh_one.off), bytes);
    rh_one.off += bytes;
    return true;
}}
[[maybe_unused]] static bool __attribute__((noinline)) one_signal() {{
    if (!rh_one.open || rh_row == 0) {{
        return false;
    }}
    rh_one.open = false;
    noc_async_writes_flushed();  // the event's bytes leave before the count, on the same VC
    noc_semaphore_inc(rh_hub0 | static_cast<uint64_t>(rh_one.base + RH_ONE_CNT + 4 * (rh_row - 1)), 1);
#ifdef ROUTE_HUB_FINE
    fine_add(rh_one.events, 1, rh_fine_t);
#endif
    return true;
}}
#if defined(COMPILE_FOR_BRISC)
[[maybe_unused]] static void one_rows(uint32_t scratch, uint32_t go_addr, uint32_t value);  // after mc() and mc_go(), which it calls
[[maybe_unused]] static void two_post(uint32_t go_addr, uint32_t value);  // after one_rows
[[maybe_unused]] static bool two_signal(uint32_t go_addr, uint32_t value);  // after two_post
#endif
FORCE_INLINE void one_end() {{
    if (rh_row == 0) {{
        for (uint32_t r = 1; r < rh_one.rows; ++r) {{
            pd_store(rh_one.base + RH_ONE_CNT + 4 * (r - 1), 0);
        }}
    }} else {{
        pd_wait_ge(rh_one.base + RH_ONE_FREE, rh_one.events);  // hub 0 has read every slot this hub wrote
        pd_store(rh_one.base + RH_ONE_FREE, 0);
    }}
}}
// RR_TWO (route_reduce.hpp, with RR_ONE and RR_LINK), hub 0: a second issuer.  Hub 0's NCRISC, on NoC 0 while its BRISC issues
// on NoC 1, sends rows two_from(R) .. R - 1's part of every event (the last R / 2 rows), and the BRISC sends rows 1 ..
// two_from(R) - 1's.  A row's parts, GOs and free counts so always come from one RISC on one NoC, in its events' order.  At an
// event's GO, before its own, the BRISC writes the event's pieces, its GO value and its GO word to the descriptor of the event's
// parity (one of two, in the page after the staging buffer's slots: two_box) and raises the posted count RH_TWO_POST; first
// it waits until the NCRISC has served the event before last, which used the same descriptor.  The NCRISC serves the posted
// events in order whenever it waits for a word of its own (two_wait) and after its last exchange (two_finish): for each of its
// rows it waits for the row's count, sends the row's bytes linked and its GO to each rectangle as one_link does, from its own
// scratch word and on NoC 0's corners (the arguments' NoC-1 corners swapped), flushes, then raises the row's free count; then
// it raises its served count RH_TWO_DONE.  At the launch's end the BRISC sets the posted count's stop bit and waits until the
// NCRISC has served every event and left (TWO_EXIT, after its barriers), then clears both words.
constexpr uint32_t RH_TWO_POST = RH_ROWS + 56, RH_TWO_DONE = RH_ROWS + 60;
static_assert(RH_ONE_FREE + 4 <= RH_TWO_POST && RH_TWO_DONE + 4 <= RH_UIN, "RR_TWO's words: the row scratch's free words");
constexpr uint32_t TWO_STOP = 0x80000000u, TWO_EXIT = 0xffffffffu;
constexpr uint32_t TWO_DESC = 64, TWO_DESC_BYTES = 64;  // the box: the NCRISC's GO scratch word at 0, the descriptors from 64
static_assert(12 + 8 * ONE_PIECES <= TWO_DESC_BYTES, "a descriptor: n, value, GO word, the pieces' destinations and bytes");
FORCE_INLINE uint32_t two_from(uint32_t rows) {{
    return rows - rows / 2;
}}
FORCE_INLINE uint32_t two_box() {{
    return rh_one.stage + 2 * (rh_one.rows - 1) * ONE_SLOT;  // route_reduce.one_bytes: one page more with RR_TWO
}}
{dm_top}
#if defined(COMPILE_FOR_NCRISC)
struct RowsTwo {{
    uint32_t served, rect0, n_rects;
}};
[[maybe_unused]] static RowsTwo rh_two;
FORCE_INLINE void two_args(uint32_t rect0, uint32_t n_rects) {{
    rh_two = {{0, rect0, n_rects}};
}}
// RR_TWO, hub 0's NCRISC: event e's part of its rows (two_from(R) .. R - 1), then its served count
[[maybe_unused]] static void __attribute__((noinline)) two_serve(uint32_t e) {{
    const uint32_t d = two_box() + TWO_DESC + TWO_DESC_BYTES * (e & 1), scratch = two_box();
    invalidate_l1_cache();
    const uint32_t n = pd_load(d), go = pd_load(d + 8);
    uint32_t dst[ONE_PIECES], bytes[ONE_PIECES];
    for (uint32_t i = 0; i < n; ++i) {{
        dst[i] = pd_load(d + 12 + 4 * i);
        bytes[i] = pd_load(d + 12 + 4 * ONE_PIECES + 4 * i);
    }}
    pd_store(scratch, pd_load(d + 4));  // the event's GO value, the rows' GOs' source
    for (uint32_t r = two_from(rh_one.rows); r < rh_one.rows; ++r) {{
        pd_wait_ge(rh_one.base + RH_ONE_CNT + 4 * (r - 1), e);
        const uint32_t shift = r * RH_ACT_BYTES;
        for (uint32_t k = 0; k < rh_two.n_rects; ++k) {{
            const uint32_t a = rh_two.rect0 + 6 * k;  // the NoC-1 corners, bottom-right first: NoC 0 starts top-left
            const uint32_t x0 = get_arg_val<uint32_t>(a + 2), y0 = get_arg_val<uint32_t>(a + 3), x1 = get_arg_val<uint32_t>(a);
            const uint32_t y1 = get_arg_val<uint32_t>(a + 1), dests = get_arg_val<uint32_t>(a + 4);
            const bool loop = get_arg_val<uint32_t>(a + 5) != 0;
            uint32_t src = one_slot(r, e);
            for (uint32_t i = 0; i < n; ++i) {{
                const uint64_t to = get_noc_multicast_addr(x0, y0, x1, y1, dst[i] + shift);
                if (loop) {{
                    noc_async_write_multicast_loopback_src(src, to, bytes[i], dests, true);
                }} else {{
                    noc_async_write_multicast(src, to, bytes[i], dests, true);
                }}
                src += bytes[i];
            }}
            noc_async_writes_flushed();  // the bytes leave before their GO, which goes on the other command buffer
            const uint64_t to = get_noc_multicast_addr(x0, y0, x1, y1, go + shift);
            if (loop) {{
                noc_semaphore_set_multicast_loopback_src(scratch, to, dests);
            }} else {{
                noc_semaphore_set_multicast(scratch, to, dests);
            }}
        }}
        noc_async_writes_flushed();  // the GOs and the slot's bytes have left
        noc_semaphore_inc(rh_one.hub[r] | static_cast<uint64_t>(rh_one.base + RH_ONE_FREE), 1);
    }}
    rh_two.served = e;
    pd_store(rh_one.base + RH_TWO_DONE, e);
}}
// RR_TWO, hub 0's NCRISC: wait for one of its own words, serving the posted events meanwhile.  The word is read before the
// posted count, so every event the BRISC posted before it raised the word has been served when this returns.
[[maybe_unused]] static void __attribute__((noinline)) two_wait(uint32_t addr, uint32_t target) {{
    if (rh_row != 0) {{
        pd_wait_ge(addr, target);
        return;
    }}
    while (true) {{
        const bool ready = static_cast<int32_t>(pd_load(addr) - target) >= 0;
        if ((pd_load(rh_one.base + RH_TWO_POST) & ~TWO_STOP) != rh_two.served) {{
            two_serve(rh_two.served + 1);
        }} else if (ready) {{
            return;
        }}
    }}
}}
// RR_TWO, hub 0's NCRISC, after its last exchange: every event until the BRISC's stop, then its barriers and its exit
[[maybe_unused]] static void __attribute__((noinline)) two_finish() {{
    if (rh_row != 0) {{
        return;
    }}
    while (true) {{
        const uint32_t posted = pd_load(rh_one.base + RH_TWO_POST);  // one read: the count and the stop bit together
        if ((posted & ~TWO_STOP) != rh_two.served) {{
            two_serve(rh_two.served + 1);
        }} else if ((posted & TWO_STOP) != 0) {{
            break;
        }}
    }}
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    pd_store(rh_one.base + RH_TWO_DONE, TWO_EXIT);
}}
#endif
#if defined(COMPILE_FOR_BRISC)
// RR_GROUP: a GO to one row's GO word from the scratch word as it stands (mc_go's multicasts, without its store and flushes)
FORCE_INLINE void one_go(uint32_t scratch, uint32_t go) {{
    for (uint32_t k = 0; k < n_rects; ++k) {{
        const uint32_t a = RECT0 + 6 * k;
        const uint64_t to = get_noc_multicast_addr(
            get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), get_arg_val<uint32_t>(a + 2), get_arg_val<uint32_t>(a + 3), go);
        if (get_arg_val<uint32_t>(a + 5)) {{
            noc_semaphore_set_multicast_loopback_src(scratch, to, get_arg_val<uint32_t>(a + 4));
        }} else {{
            noc_semaphore_set_multicast(scratch, to, get_arg_val<uint32_t>(a + 4));
        }}
    }}
}}
// RR_GROUP (with RR_ONE), hub 0: the other rows' parts of an event in groups.  Each pass takes every row whose count has
// reached the event, multicasts those rows' bytes from their slots, and flushes once.  A GO goes out on another command
// buffer than the bytes, so it must not be programmed before the bytes it guards have left; after the flush they have, and the
// rows' hubs may write the slots again.  Then the rows' GOs, from the scratch word that hub 0's own GO left holding the event's
// value (every row's is the same, so there is no store and no flush between them), then the rows' free counts.  Each row's GO
// still follows its own bytes, and rows whose parts come together share one flush instead of two flushes each.  Hub 0's own
// GO skips mc_go's last flush: this function's flush covers it, and the next store to the scratch word follows mc_go's first.
[[maybe_unused]] static void __attribute__((noinline)) one_group(uint32_t scratch, uint32_t go_addr) {{
    uint32_t left = 0;
    for (uint32_t r = 1; r < rh_one.rows; ++r) {{
        left |= 1u << r;
    }}
    while (left != 0) {{
        invalidate_l1_cache();
        uint32_t ready = 0;
        for (uint32_t r = 1; r < rh_one.rows; ++r) {{
            const uint32_t count = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rh_one.base + RH_ONE_CNT + 4 * (r - 1));
            if ((left >> r & 1) != 0 && static_cast<int32_t>(count - rh_one.events) >= 0) {{
                ready |= 1u << r;
            }}
        }}
        if (ready == 0) {{
            continue;
        }}
        for (uint32_t r = 1; r < rh_one.rows; ++r) {{
            if ((ready >> r & 1) != 0) {{
                const uint32_t shift = r * RH_ACT_BYTES;
                uint32_t src = one_slot(r, rh_one.events);
                for (uint32_t i = 0; i < rh_one.n; ++i) {{
                    mc(src, rh_one.dst[i] + shift, rh_one.bytes[i], false);
                    src += rh_one.bytes[i];
                }}
            }}
        }}
        noc_async_writes_flushed();  // the group's bytes have left their slots
        for (uint32_t r = 1; r < rh_one.rows; ++r) {{
            if ((ready >> r & 1) != 0) {{
                one_go(scratch, go_addr + r * RH_ACT_BYTES);
            }}
        }}
        for (uint32_t r = 1; r < rh_one.rows; ++r) {{
            if ((ready >> r & 1) != 0) {{
                noc_semaphore_inc(rh_one.hub[r] | static_cast<uint64_t>(rh_one.base + RH_ONE_FREE), 1);
            }}
        }}
        left &= ~ready;
    }}
}}
// RR_LINK (with RR_ONE), hub 0: one row's part of the event, rectangle by rectangle.  The row's bytes to a rectangle go linked,
// so the NoC keeps the path the first of them reserved for the next command.  A flush follows: the GO goes on the other command
// buffer and must not leave before the bytes it guards.  Then the GO from the scratch word as it stands (hub 0's own GO left
// the event's value there, the same for every row, so there is no store), unlinked, which ends the chain on the same path.
// After the last rectangle, a flush: the GOs and the slot's bytes have left, so the caller may raise the row's free count.
[[maybe_unused]] static void __attribute__((noinline)) one_link(uint32_t scratch, uint32_t go, uint32_t slot, uint32_t shift) {{
    for (uint32_t k = 0; k < n_rects; ++k) {{
#ifdef ROUTE_HUB_FINE
        uint32_t t = fine_clock();
#endif
        const uint32_t a = RECT0 + 6 * k;
        const uint32_t x0 = get_arg_val<uint32_t>(a), y0 = get_arg_val<uint32_t>(a + 1), x1 = get_arg_val<uint32_t>(a + 2);
        const uint32_t y1 = get_arg_val<uint32_t>(a + 3), dests = get_arg_val<uint32_t>(a + 4);
        const bool loop = get_arg_val<uint32_t>(a + 5) != 0;
        uint32_t src = slot;
        for (uint32_t i = 0; i < rh_one.n; ++i) {{
            const uint64_t to = get_noc_multicast_addr(x0, y0, x1, y1, rh_one.dst[i] + shift);
            if (loop) {{
                noc_async_write_multicast_loopback_src(src, to, rh_one.bytes[i], dests, true);
            }} else {{
                noc_async_write_multicast(src, to, rh_one.bytes[i], dests, true);
            }}
            src += rh_one.bytes[i];
        }}
#ifdef ROUTE_HUB_FINE
        fine_add(rh_one.events, 3, t);
        t = fine_clock();
#endif
        noc_async_writes_flushed();  // the bytes leave before their GO, which goes on the other command buffer
        const uint64_t to = get_noc_multicast_addr(x0, y0, x1, y1, go);
        if (loop) {{
            noc_semaphore_set_multicast_loopback_src(scratch, to, dests);
        }} else {{
            noc_semaphore_set_multicast(scratch, to, dests);
        }}
#ifdef ROUTE_HUB_FINE
        fine_add(rh_one.events, 4, t);
#endif
    }}
#ifdef ROUTE_HUB_FINE
    const uint32_t t = fine_clock();
#endif
    noc_async_writes_flushed();  // the GOs and the slot's bytes have left
#ifdef ROUTE_HUB_FINE
    fine_add(rh_one.events, 4, t);
#endif
}}
// RR_ONE, hub 0: the end of the BRISC's rows (with RR_TWO the NCRISC sends rows two_from(R) .. R - 1)
FORCE_INLINE uint32_t one_rows_end() {{
    if constexpr (RR_ON(RR_TWO)) {{
        return two_from(rh_one.rows);
    }}
    return rh_one.rows;
}}
// RR_ONE, hub 0: rows 1 .. R - 1's part of the event that its GO just closed (a GO that closes no event: nothing)
[[maybe_unused]] static void __attribute__((noinline)) one_rows(uint32_t scratch, uint32_t go_addr, uint32_t value) {{
    if (!rh_one.open) {{
        return;
    }}
    rh_one.open = false;
#ifdef ROUTE_HUB_FINE
    fine_add(rh_one.events, 1, rh_fine_t);  // hub 0's own GO
#endif
    if constexpr (RR_ON(RR_GROUP)) {{
        one_group(scratch, go_addr);
        return;
    }}
    for (uint32_t r = 1; r < one_rows_end(); ++r) {{
#ifdef ROUTE_HUB_FINE
        uint32_t t = fine_clock();
#endif
        pd_wait_ge(rh_one.base + RH_ONE_CNT + 4 * (r - 1), rh_one.events);
#ifdef ROUTE_HUB_FINE
        fine_add(rh_one.events, 2, t);
        t = fine_clock();
#endif
        const uint32_t shift = r * RH_ACT_BYTES;
        uint32_t src = one_slot(r, rh_one.events);
        if constexpr (RR_ON(RR_LINK)) {{
            one_link(scratch, go_addr + shift, src, shift);  // flushed: the slot has been read
#ifdef ROUTE_HUB_FINE
            t = fine_clock();
#endif
        }} else {{
            for (uint32_t i = 0; i < rh_one.n; ++i) {{
                mc(src, rh_one.dst[i] + shift, rh_one.bytes[i], false);
                src += rh_one.bytes[i];
            }}
#ifdef ROUTE_HUB_FINE
            fine_add(rh_one.events, 3, t);
            t = fine_clock();
#endif
            mc_go(scratch, go_addr + shift, value, false);  // flushed: the slot has been read
        }}
        noc_semaphore_inc(rh_one.hub[r] | static_cast<uint64_t>(rh_one.base + RH_ONE_FREE), 1);
#ifdef ROUTE_HUB_FINE
        fine_add(rh_one.events, 4, t);
#endif
    }}
}}
// RR_TWO, hub 0's BRISC: the open event's descriptor for the NCRISC, then the posted count (before hub 0's own GO)
[[maybe_unused]] static void __attribute__((noinline)) two_post(uint32_t go_addr, uint32_t value) {{
    const uint32_t e = rh_one.events, d = two_box() + TWO_DESC + TWO_DESC_BYTES * (e & 1);
    if (e > 2) {{
        pd_wait_ge(rh_one.base + RH_TWO_DONE, e - 2);  // the NCRISC has served the event that used this descriptor
    }}
    pd_store(d, rh_one.n);
    pd_store(d + 4, value);
    pd_store(d + 8, go_addr);
    for (uint32_t i = 0; i < rh_one.n; ++i) {{
        pd_store(d + 12 + 4 * i, rh_one.dst[i]);
        pd_store(d + 12 + 4 * ONE_PIECES + 4 * i, rh_one.bytes[i]);
    }}
    pd_store(rh_one.base + RH_TWO_POST, e);
}}
// RR_TWO, the BRISC's end of an event in mc_go: hub r >= 1's count on hub 0 (one_signal, true: no GO follows), or on hub 0 the
// open event's post for the NCRISC (two_post) before hub 0's own GO.  One call a GO site, as one_signal's is without RR_TWO:
// mc_go is inlined at every exchange, and the post's conditions there cost about 800 bytes of BRISC code.
[[maybe_unused]] static bool __attribute__((noinline)) two_signal(uint32_t go_addr, uint32_t value) {{
    if (one_signal()) {{
        return true;
    }}
    if (rh_one.open && rh_row == 0 && rh_one.rows > 1) {{
        two_post(go_addr, value);
    }}
    return false;
}}
// RR_TWO, hub 0's BRISC at the launch's end: the stop, the NCRISC's exit, then both words cleared for the next launch
[[maybe_unused]] static void __attribute__((noinline)) two_stop() {{
    if (rh_row != 0 || rh_one.rows < 2) {{
        return;
    }}
    pd_store(rh_one.base + RH_TWO_POST, rh_one.events | TWO_STOP);
    while (pd_load(rh_one.base + RH_TWO_DONE) != TWO_EXIT) {{
    }}
    pd_store(rh_one.base + RH_TWO_POST, 0);
    pd_store(rh_one.base + RH_TWO_DONE, 0);
}}
#endif
}}  // namespace route_hub_dm
#elif defined(COMPILE_FOR_TRISC)
namespace route_hub_compute {{
using namespace route_hub;
{cm_top}
}}  // namespace route_hub_compute
#endif

// a variant runs in this step: the build carries it and the step's flags have it.  Both masks fold at compile time: a build
// without the variant drops its code, and a build whose every step has it (CT::on) does not test the flags.
#define RH_ON(f) (((CT::has & (f)) != 0) && (((CT::on & (f)) != 0) || ((rh_flags & (f)) != 0)))

struct RouteHub {{
    template <uint32_t has_, uint32_t on_, uint32_t go_stride_, uint32_t done_sem0_, uint32_t input_sem_, uint32_t reads_sem_,
              uint32_t prefetch_sem_, uint32_t proj_sem_, uint32_t qsa_sem_ = 0, uint32_t qsa_x_ = 0, uint32_t qsa_y_ = 0, uint32_t rows_ = 1>
    struct DmCTArgs {{
        static constexpr uint32_t has = has_, on = on_, go_stride = go_stride_, done_sem0 = done_sem0_, input_sem = input_sem_;
        static constexpr uint32_t reads_sem = reads_sem_, prefetch_sem = prefetch_sem_, proj_sem = proj_sem_;
        static constexpr uint32_t qsa_sem = qsa_sem_, qsa_x = qsa_x_, qsa_y = qsa_y_, rows = rows_;
        static_assert(rows >= 1 && rows <= route_rows::RF_MAX_ROWS, "rows 1-5");
    }};
    template <uint32_t has_, uint32_t on_>
    struct ComputeCTArgs {{
        static constexpr uint32_t has = has_, on = on_;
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
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
        static FORCE_INLINE void run(Args args) {{
            using namespace route_hub_dm;
{dm_body}
        }}
#elif defined(COMPILE_FOR_TRISC)
        static FORCE_INLINE void run(Args args) {{
            using namespace route_hub_compute;
{cm_body}
        }}
#endif
    }};
}};

#undef RH_ON

}}  // namespace pd_blocks
"""

# ------------------------------------------------------------------------------------------------ the QSA hub

QSA_FIXED = {"FRONT": 1, "STEP": 1}
QSA_VARIANT = {"HANDOFF_SEM": "QH_ON(Q_HANDOFF)"}

QSA_DM = [
    ("#ifndef QC_SEM0\n#define QC_SEM0 0\n#endif\n#ifdef HANDOFF_SEM\n#include \"../b1/unified_kernels/handoff.hpp\"\n#endif\n", "", 1,
     "the DONE counters' first id is the compile-time argument sem0; handoff.hpp is always included"),
    ("constexpr uint32_t XB = 2, FRONT_ARGS = 10;\n", "constexpr uint32_t XB = 2;  // a step's ten front arguments open its block (qsa_hub::QSTEP_ARGS)\n", 1,
     "a step's block of arguments has one size"),
    ("    size_t arg_idx = 10 + 6 * get_arg_val<uint32_t>(9) + FRONT_ARGS;\n",
     "    const uint32_t n_steps = get_arg_val<uint32_t>(7);  // QSA layers this launch (today one)\n"
     "    size_t arg_idx = args.base + 10 + 6 * get_arg_val<uint32_t>(9) + QSTEP_ARGS * n_steps;  // the steps' blocks, then the fabric's\n",
     1, "one block of arguments a step, then the fabric's"),
    ("constexpr uint32_t RECT0 = 10;\n", "static uint32_t RECT0 = 10;  // the block's base + 10, set when the block starts\n", 1, "absolute indices"),
    ("    n_rects = get_arg_val<uint32_t>(9);\n", "    n_rects = get_arg_val<uint32_t>(9);\n    RECT0 = args.base + 10;\n", 1, "the rectangles' absolute index"),
    ("        send(line, x_src(base, rank, x), x_bytes(x), sems[x & 1]);\n        total[x & 1] += (RING - 1) * packets(x_bytes(x));\n",
     "        send(line, x_src(base, rank, x % NX), x_bytes(x % NX), sems[x & 1]);  // x runs on over the steps (NX is even)\n"
     "        total[x & 1] += (RING - 1) * packets(x_bytes(x % NX));\n", 1, "an exchange's kind is its index in the step"),
    ("        if (x < XB || x >= XB + QC_ROUNDS) {\n            return false;\n        }\n"
     "        uint32_t position = get_arg_val<uint32_t>(10 + 6 * get_arg_val<uint32_t>(9));\n"
     "        if (get_arg_val<uint32_t>(7) == QC_POS_DEVICE) {",
     "        if (x % NX < XB || x % NX >= XB + QC_ROUNDS) {\n            return false;\n        }\n"
     "        const uint32_t step_args = 10 + 6 * get_arg_val<uint32_t>(9) + (x / NX) * QSTEP_ARGS;  // step x / NX's\n"
     "        uint32_t position = get_arg_val<uint32_t>(step_args);\n"
     "        if (get_arg_val<uint32_t>(step_args + Q_TAIL) == QC_POS_DEVICE) {",
     1, "the all-kept rule on NCRISC: an exchange's step and kind, and the step's own position word"),
    ("    const bool pos_device = get_arg_val<uint32_t>(7) == QC_POS_DEVICE;\n", "    const bool pos_device = qa[Q_TAIL] == QC_POS_DEVICE;\n", 1,
     "the position on the device is a step's: its tail-block word says so"),
    ("        const uint32_t tail_rows = get_arg_val<uint32_t>(8);\n"
     "        const uint32_t tail_block = pos_device ? (tail_rows ? (position + 1) >> 2 : 0) : get_arg_val<uint32_t>(7);\n",
     "        const uint32_t tail_rows = qa[Q_TAIL + 1];\n"
     "        const uint32_t tail_block = pos_device ? (tail_rows ? (position + 1) >> 2 : 0) : qa[Q_TAIL];\n", 1,
     "the tail block and its rows are a step's (the position on the device derives the block)"),
    ("    for (uint32_t x = 0; x < NX; ++x) {\n        pd_wait_ge(nc_flag, x + 1);\n        if (nc_skips(x)) {\n            continue;\n        }\n"
     "        send(line, x_src(base, rank, x), x_bytes(x), sems[x & 1]);\n",
     "    for (uint32_t x = 0; x < NX * n_steps; ++x) {  // every step's exchanges\n        pd_wait_ge(nc_flag, x + 1);\n"
     "        if (nc_skips(x)) {\n            continue;\n        }\n"
     "        send(line, x_src(base, rank, x % NX), x_bytes(x % NX), sems[x & 1]);\n", 1, "NCRISC likewise"),
    ("    const uint32_t done0 = get_semaphore(QC_SEM0), done1 = get_semaphore(QC_SEM0 + 1);\n",
     "    const uint32_t done0 = get_semaphore(CT::sem0), done1 = get_semaphore(CT::sem0 + 1);\n", 1, "ids as compile-time arguments"),
    ("    uint32_t need = get_arg_val<uint32_t>(6);\n", "", 1, "K is set again at each step's start"),
    ("    uint32_t at = 0;\n", "    uint32_t at = 0, waited = 0;\n", 1, "the input waits' running count"),
    ("    const uint64_t self = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);\n    mark();\n#ifdef FRONT\n",
     "    const uint64_t self = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);\n"
     "    uint32_t counted = 0, done1_need = 0;  // the DONE counters run on over the steps\n"
     "    for (uint32_t s = 0; s < n_steps; ++s) {\n"
     "    const pd_blocks::Args qa{args.base + 10 + 6 * n_rects + s * QSTEP_ARGS};  // this step's arguments\n"
     "    if ((CT::has & Q_WAIT) != 0 && (qa[Q_FLAGS] & Q_WAIT) != 0) {  // the route hub has written this layer's input in this launch\n"
     "        pd_blocks::Handoff::Wait<pd_blocks::Handoff::CTArgs<CT::in_sem>, true>{}({++waited});\n"
     "    }\n"
     "    uint32_t need = get_arg_val<uint32_t>(6);\n"
     "    at = 0;\n"
     "    mark();\n#ifdef FRONT\n",
     1, "the steps loop's start"),
    ("    const uint32_t fa = 10 + 6 * n_rects;\n", "", 1, "a step's arguments are qa"),
    ("    uint32_t counted = cores;\n    pd_wait_ge(done0, counted);  // every core's projection rows are in the slots\n",
     "    counted += cores;\n    pd_wait_ge(done0, counted);  // every core's projection rows are in the slots\n", 1, "running"),
    ("    pd_wait_ge(done1, cores);  // every core's partial sums are in its slot\n",
     "    pd_wait_ge(done1, done1_need += cores);  // every core's partial sums are in its slot\n", 1, "running"),
    ("    pd_store(base + QH_PARAM + 4, get_arg_val<uint32_t>(7) | (get_arg_val<uint32_t>(8) << 16));\n",
     "    pd_store(base + QH_PARAM + 4, qa[Q_TAIL] | (qa[Q_TAIL + 1] << 16));\n", 1, "the tail block and its rows are a step's"),
    ("        const uint32_t o3 = get_read_ptr(O3_CB), outt = get_arg_val<uint32_t>(10 + 6 * n_rects + 9);\n",
     "        const uint32_t o3 = get_read_ptr(O3_CB), outt = qa[9];\n", 1, "the output tensor is a step's"),
    ("#ifdef HANDOFF_SEM\n    pd_blocks::Handoff::Signal<pd_blocks::Handoff::CTArgs<HANDOFF_SEM>, true>{}({HANDOFF_X, HANDOFF_Y});\n#endif\n"
     "    mark();\n    stamp[24] = prefix;\n"
     "    mc_go(scratch, go, 0);  // every core is past its last GO wait: the next launch starts from zero\n    pd_store(sems[0], 0);\n    pd_store(sems[1], 0);\n",
     "    mark();\n    stamp[24] = prefix;\n"
     "    // every core is past its last GO wait: the next layer (or launch) starts from zero.  The reset goes out before the\n"
     "    // handoff, whose write barrier sees it land, so no core can meet a stale GO at the next QSA layer of the launch.\n"
     "    mc_go(scratch, go, 0);\n"
     "#ifdef HANDOFF_SEM\n    pd_blocks::Handoff::Signal<pd_blocks::Handoff::CTArgs<CT::handoff_sem>, true>{}({CT::handoff_x, CT::handoff_y});\n#endif\n"
     "    }\n"
     "    pd_store(sems[0], 0);  // the exchange counters, once every step's exchanges are in\n    pd_store(sems[1], 0);\n",
     1, "the steps loop's end; the GO reset lands before the handoff"),
]

QSA_COMPUTE = [
    ("    const uint32_t base = get_arg_val<uint32_t>(0), cores = get_arg_val<uint32_t>(1);\n    compute_kernel_hw_startup(VG, VH, OUT_CB);\n",
     "    const uint32_t base = get_arg_val<uint32_t>(0), cores = get_arg_val<uint32_t>(1), n_steps = get_arg_val<uint32_t>(2);\n"
     "    compute_kernel_hw_startup(VG, VH, OUT_CB);\n    for (uint32_t s = 0; s < n_steps; ++s) {\n", 1,
     "the steps: RT args 0 base, 1 cores, 2 n_steps, then (completing, ring offset) a step"),
    ("    front(base, get_arg_val<uint32_t>(2), base + get_arg_val<uint32_t>(3));\n",
     "    front(base, get_arg_val<uint32_t>(3 + 2 * s), base + get_arg_val<uint32_t>(4 + 2 * s));\n", 1, "a step's own"),
    ("    tile_regs_release();\n}", "    tile_regs_release();\n    }\n}", 1, "the steps loop's end"),
]

QSA_DM_INCLUDES = ['#include "qc_common.h"', '#include "../../ttnn/fused/gr_fold/kernels/transport_phase.h"']
QSA_COMPUTE_INCLUDES = ['#include <cstdint>', '#include "api/compute/compute_kernel_api.h"', '#include "api/compute/compute_kernel_hw_startup.h"',
                        '#include "api/compute/eltwise_binary.h"', '#include "api/compute/pack.h"', '#include "api/compute/reconfig_data_format.h"',
                        '#include "api/compute/tile_move_copy.h"', '#include "sfpu/ckernel_sfpu_sigmoid.h"',
                        '#include "api/compute/eltwise_unary/rsqrt.h"', '#include "api/compute/reduce.h"']


def qsa_hub(kdir: Path) -> str:
    text = _qsa_base(kdir)
    # Read the request shift alongside P. The rotation weights reuse QS_W only
    # after the layer input barrier and the scalar load. KV and ring indices use P.
    rd = "                noc_async_read(get_noc_addr_from_bank_id<true>(0, position), base + QH_POS, 4);"
    text = sub(text, rd, rd + """
#ifdef PD_ROPE_SHIFT
                noc_async_read(get_noc_addr_from_bank_id<true>(0, PD_ROPE_SHIFT), base + QS_W, 4);
#endif""")
    begin = text.index("                noc_async_read(get_noc_addr_from_bank_id<true>(qa[6], qa[5])")
    end = text.index("                noc_async_read_barrier();", begin)
    original = text[begin:end]
    shifted = original.replace("p0 = position & ~3u;", "p0 = (position & ~3u) - shift;")
    shifted = shifted.replace("(position & 7,", "(rotary & 7,").replace("((position >> 3)", "((rotary >> 3)")
    text = text[:begin] + """#ifdef PD_ROPE_SHIFT
                const uint32_t shift = pos_device ? pd_load(base + QS_W) : 0;
                const uint32_t rotary = position - shift;
""" + shifted + "#else\n" + original + "#endif\n" + text[end:]
    # Jump directly to ATTN on a local list. Never omit the preceding KV / index append.
    score = "            mc_go(scratch, go, QC_GO_SCORE);"
    finish = "            pd_wait_ge(done0, counted);  // every core's scores are in its array"
    text = sub(text, score, """#ifdef PD_QSA_LOCAL_LIST
            if (!(qc_all_kept(position, need) && ((position + 1) >> 2) <= 32))
#endif
            {
""" + score)
    text = sub(text, finish, finish + "\n            }")
    # With at most one scored row, rank 0/core 0 owns every complete block.
    # Encode its length in the existing parameter packet. The partial block stays separate.
    begin = text.index("            pd_store(base + QH_PARAM, prefix);\n            mc(base + QH_PARAM, sreg + QC_PARAM, 128);")
    end = text.index("            // the four lists and the tail block", begin)
    text = text[:begin] + """#ifdef PD_QSA_LOCAL_LIST
            const uint32_t blocks = (position + 1) >> 2;
            if (all_kept && blocks <= 32) {
                // Zero distinguishes the ordinary list path from even an empty local prefix.
                pd_store(base + QH_PARAM + 8, blocks + 1);
                pd_store(nc_flag, ++x);
                stamp[26] = blocks;
                mark();
                mark();
            } else
#endif
            {
""" + text[begin:end] + """            }
""" + text[end:]
    param = "            mc(base + QH_PARAM, sreg + QC_PARAM, 16);"
    lists = "            mc(base + QH_XI, sreg + QC_LISTS, RING * QH_XI_STRIDE);"
    text = sub(text, "\n" + param + "\n" + lists, """
#ifdef PD_QSA_LOCAL_LIST
            if (!(all_kept && blocks <= 32)) pd_store(base + QH_PARAM + 8, 0);
#endif
""" + param + """
#ifdef PD_QSA_LOCAL_LIST
            if (!(all_kept && blocks <= 32))
#endif
                mc(base + QH_XI, sreg + QC_LISTS, RING * QH_XI_STRIDE);""")
    guard = "if (x % NX < XB || x % NX >= XB + QC_ROUNDS) {"
    text = sub(text, guard, """#ifdef PD_QSA_LOCAL_LIST
                if (x % NX < XB || x % NX > XB + QC_ROUNDS) {
#else
                if (x % NX < XB || x % NX >= XB + QC_ROUNDS) {
#endif""")
    key = "return qc_all_kept(position, args[6]);"
    return sub(text, key, """#ifdef PD_QSA_LOCAL_LIST
                if (x % NX == XB + QC_ROUNDS && ((position + 1) >> 2) > 32) return false;
#endif
                return qc_all_kept(position, args[6]);""")


def _qsa_base(kdir: Path) -> str:
    dm = (kdir / "qc_hub_dm.cpp").read_text()
    cm = (kdir / "qc_hub_compute.cpp").read_text()
    for old, new, count, why in QSA_DM:
        dm = sub(dm, old, new, count, why) if count else dm
    for old, new, count, why in QSA_COMPUTE:
        cm = sub(cm, old, new, count, why)
    dm, cm = strip_includes(dm, QSA_DM_INCLUDES), strip_includes(cm, QSA_COMPUTE_INCLUDES)
    syms = Symbols(QSA_FIXED, QSA_VARIANT, KEPT)
    dm, cm = preprocess(drop_header_comment(dm), syms), preprocess(drop_header_comment(cm), syms)
    dm_top, dm_body = body_of(dm)
    cm_top, cm_body = body_of(cm)
    code = re.sub(r"//.*", "", dm_body + dm_top)
    for name in ("QC_SEM0", "HANDOFF_SEM", "HANDOFF_X", "HANDOFF_Y", "FRONT_ARGS"):
        if re.search(rf"\b{name}\b", code):
            raise GenError(f"{name} is left in the QSA hub's code")
    dm_body = re.sub(r"get_arg_val<uint32_t>\(fa \+ (\d+)\)", r"qa[\1]", dm_body)
    dm_body = dm_body.replace("get_arg_val<uint32_t>(fa)", "qa[0]")
    if re.search(r"\bfa\b", re.sub(r"//.*", "", dm_body)):
        raise GenError("a front argument is left unconverted")
    dm_body = args_calls(dm_body)
    dm_body = _relay_qsa(dm_body)
    dm_body = _one81_qsa(dm_body)
    cm_body = args_calls(cm_body)
    return QSA_TEMPLATE.format(dm_top=tidy(dm_top).strip("\n"), dm_body=indent(tidy(dm_body).strip("\n"), 8),
                               cm_top=tidy(cm_top).strip("\n"), cm_body=indent(tidy(cm_body).strip("\n"), 8))


QSA_TEMPLATE = """\
// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QsaHub: the QSA hub of the persistent decode (one core a chip, beside the route hub) as a block in the B1 unified-kernel
// format.  GENERATED by b1/tools/gen_hubs.py from kernels/qc_hub_dm.cpp (NCRISC and BRISC) and kernels/qc_hub_compute.cpp
// (TRISC), in the decode step's configuration (FRONT and STEP); edit those and regenerate, not this file.  It runs one QSA
// layer's attention a step: the layer input's exchange, the projections' norms and rotations, the selection's rounds over the
// four chips, the lists and the table of blocks, the attention's sums, the gate and the output projection's sum.
//
// Variants: QC_SEM0 and HANDOFF_SEM / HANDOFF_X / HANDOFF_Y are compile-time arguments (sem0; has bit Q_HANDOFF with
// handoff_sem, handoff_x, handoff_y).  New for a program that stays loaded: several steps a launch (one QSA layer each, the
// DONE counters and the exchange counters running on over the steps, GO reset after each step as today after each launch), and
// the has bit Q_WAIT with in_sem: a step whose flags have Q_WAIT first waits for the route hub's signal that this layer's input
// is written (the k-th such step for a count of k).
//
// Compile-time arguments: positional, today's (BRISC and NCRISC: TOK, OUT_CB, O2_CB, O1_CB, Q_CB, O3_CB; TRISC: the 24 of
// qc_hub_compute.cpp); named (QsaHub::DmCTArgs): has, sem0, handoff_sem, handoff_x, handoff_y, in_sem; (ComputeCTArgs): none
// beyond a placeholder.  Defines: FRONT, STEP and MAX_PAYLOAD (qc_common.h's layout reads FRONT and STEP).
//
// Runtime arguments, from the block's base (data-movement RISCs): 0 rank, 1 hub region, 2 streamers' region, 3 and 4 the
// exchange counters, 5 cores, 6 K, 7 n_steps, 8 unused, 9 n_rects, 10.. n_rects x (x0, y0, x1, y1, dests, loopback); then
// n_steps blocks of QSTEP_ARGS words (qsa_hub::Q_*): 0 position, 1 cache, 2 keys, 3 cos, 4 sin, 5 rotation weights, 6 their
// bank, 7 their byte offset, 8 the input block tensor, 9 the output tensor, 10 the tail block, 11 its rows (0: none), 12 the
// flags; then the fabric connection's.  TRISC: 0 region base, 1 cores, 2 n_steps, then (completing, ring offset) a step.
#pragma once

#if !defined(FRONT) || !defined(STEP) || defined(QC_SEM0) || defined(HANDOFF_SEM)
#error "QsaHub is generated for the decode step (define FRONT and STEP); QC_SEM0 and HANDOFF_* are compile-time arguments"
#endif

#include "block_common.hpp"
#include "handoff.hpp"

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "../../kernels/qc_common.h"
#include "../../../ttnn/fused/gr_fold/kernels/transport_phase.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reduce.h"
#ifdef TRISC_MATH
#include "sfpu/ckernel_sfpu_sigmoid.h"
#endif
#endif

namespace pd_blocks {{

namespace qsa_hub {{
constexpr uint32_t Q_HANDOFF = 1, Q_WAIT = 2, Q_ALL = 3;  // has bits; Q_WAIT is also a step's flag
constexpr uint32_t QSTEP_ARGS = 13, Q_TAIL = 10, Q_FLAGS = 12;
}}  // namespace qsa_hub

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
namespace qsa_hub_dm {{
using namespace qsa_hub;
{dm_top}
}}  // namespace qsa_hub_dm
#elif defined(COMPILE_FOR_TRISC)
namespace qsa_hub_compute {{
using namespace qsa_hub;
{cm_top}
}}  // namespace qsa_hub_compute
#endif

#define QH_ON(f) ((CT::has & (f)) != 0)

struct QsaHub {{
    template <uint32_t has_, uint32_t sem0_, uint32_t handoff_sem_ = 0, uint32_t handoff_x_ = 0, uint32_t handoff_y_ = 0, uint32_t in_sem_ = 0>
    struct DmCTArgs {{
        static constexpr uint32_t has = has_, sem0 = sem0_, handoff_sem = handoff_sem_, handoff_x = handoff_x_, handoff_y = handoff_y_, in_sem = in_sem_;
    }};
    template <uint32_t has_ = 0>
    struct ComputeCTArgs {{
        static constexpr uint32_t has = has_;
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
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
        static FORCE_INLINE void run(Args args) {{
            using namespace qsa_hub_dm;
{dm_body}
        }}
#elif defined(COMPILE_FOR_TRISC)
        static FORCE_INLINE void run(Args args) {{
            using namespace qsa_hub_compute;
{cm_body}
        }}
#endif
    }};
}};

#undef QH_ON

}}  // namespace pd_blocks
"""


def main(argv):
    if len(argv) != 3:
        raise SystemExit(__doc__.split("\n\n")[1])
    kdir, out = Path(argv[1]), Path(argv[2])
    for name, text in (("route_hub.hpp", route_hub(kdir)), ("qsa_hub.hpp", qsa_hub(kdir))):
        (out / name).write_text(text)
        print("wrote", out / name, text.count("\n"), "lines")


if __name__ == "__main__":
    main(sys.argv)
