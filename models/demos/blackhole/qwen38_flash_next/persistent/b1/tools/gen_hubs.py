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
KEPT = {"COMPILE_FOR_BRISC", "COMPILE_FOR_NCRISC", "COMPILE_FOR_TRISC", "TRISC_MATH", "TRISC_UNPACK", "TRISC_PACK", "CHECK_STEPS"}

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
    cm_body = args_calls(cm_body)
    for top in (dm_top, cm_top):
        if "get_arg_val" in top.replace("get_arg_val<uint32_t>(a", ""):
            raise GenError("a file-scope argument read that is not a multicast rectangle's")
    return ROUTE_TEMPLATE.format(dm_top=indent(tidy(dm_top).strip("\n"), 0), dm_body=indent(tidy(dm_body).strip("\n"), 8),
                                 cm_top=indent(tidy(cm_top).strip("\n"), 0), cm_body=indent(tidy(cm_body).strip("\n"), 8))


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
// qsa_sem, qsa_x, qsa_y; (ComputeCTArgs): has.  Defines: today's layout defines (the hub region's offsets, the activation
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
#pragma once

#if defined(TAIL_READ) || defined(GDN_PROJ) || defined(GDN_OUT) || defined(INPUT_SEM) || defined(READS_SEM) || defined(RUN_STEPS) || defined(LAYERS) || defined(LEAD_TAIL)
#error "RouteHub takes today's variant defines as flags and compile-time arguments: do not pass them (stage3_hubs/op.py drops them)"
#endif

#include "block_common.hpp"
#include "handoff.hpp"

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "../../kernels/fl_rank.h"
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
{dm_top}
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
              uint32_t prefetch_sem_, uint32_t proj_sem_, uint32_t qsa_sem_ = 0, uint32_t qsa_x_ = 0, uint32_t qsa_y_ = 0>
    struct DmCTArgs {{
        static constexpr uint32_t has = has_, on = on_, go_stride = go_stride_, done_sem0 = done_sem0_, input_sem = input_sem_;
        static constexpr uint32_t reads_sem = reads_sem_, prefetch_sem = prefetch_sem_, proj_sem = proj_sem_;
        static constexpr uint32_t qsa_sem = qsa_sem_, qsa_x = qsa_x_, qsa_y = qsa_y_;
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
    ("        return x >= XB && x < XB + QC_ROUNDS && qc_all_kept(get_arg_val<uint32_t>(10 + 6 * get_arg_val<uint32_t>(9)), get_arg_val<uint32_t>(6));\n",
     "        return x % NX >= XB && x % NX < XB + QC_ROUNDS &&\n"
     "               qc_all_kept(get_arg_val<uint32_t>(10 + 6 * get_arg_val<uint32_t>(9) + (x / NX) * QSTEP_ARGS), get_arg_val<uint32_t>(6));  // step x / NX's\n",
     1, "the all-kept rule on NCRISC: an exchange's step and kind"),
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
