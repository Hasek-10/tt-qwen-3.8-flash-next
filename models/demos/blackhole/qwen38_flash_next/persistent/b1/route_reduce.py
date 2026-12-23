"""Stage S2's switch (b1/REDUCE.md): the define ROUTE_REDUCE on the kernels of a route launch at several rows.

The define's value is a mask (unified_kernels/route_reduce.hpp): UNION, every streamer merges the rows' tens itself (each hub
sends its own ten with its ids GO, as one row's hub does); X4, the fabric core sends each other chip only its quarter of a
row's X4 partial; W2, the streamers' down projection runs each row's columns as that row's units land; TURN, the hubs
multicast one at a time in row order; H1, a hub multicasts h (the four chips' block outputs) once, not in four parts; ONE,
hub 0 multicasts every row's events from a staging buffer the other hubs fill (not with TURN, and outside ALL, so that "all"
is the S3 builds' mask); GROUP, with ONE only, hub 0 sends the other rows' parts of an event in groups behind one flush; JOIN,
with ONE only, hub 0 sends a row's pieces of an event that continue each other at their destination as one; LINK, with ONE
only and not with GROUP, hub 0 sends a row's bytes to each rectangle linked, then the row's GO to it; TWO, with ONE and LINK,
hub 0's NCRISC sends the last R / 2 rows' parts of every event on NoC 0 beside its BRISC (two_from).  A launch gives the define
to all three kernels of its route (the streamers', the hubs', the fabric core's), and the streamers' reader takes two named CT
args with it.  TURN adds three runtime args to each hub's and ONE two a row (turn_args), H1 makes the hubs' region H1_BYTES
longer (hub_bytes), and ONE adds the staging buffer on the hubs (hub_cbs, one_bytes), which TWO makes one page longer.  Without
the define every build is today's, argument for argument.  No bit changes a sum's operands or their order: every row's
residual stays bit-equal to its one-row launch.
"""

from __future__ import annotations

UNION, X4, W2, TURN, H1, ONE, GROUP, JOIN, LINK, TWO = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512
ALL = UNION | X4 | W2 | TURN | H1
# every bit a mask may have (ONE and the bits after it are not in ALL: "all" is the S3 builds')
BITS = ALL | ONE | GROUP | JOIN | LINK | TWO
NAMES = {"union": UNION, "x4": X4, "w2": W2, "turn": TURN, "h1": H1, "one": ONE, "group": GROUP, "join": JOIN, "link": LINK, "two": TWO,
         "all": ALL}
H1_BYTES = 4 * 1280  # route_hub.hpp's RH_HCAT_BYTES: the four chips' h side by side, after the hub's rows scratch
READY = 240  # route_reduce.hpp's RR_READY: the reader's ready word in the streamers' union area (256 bytes)
ACT_BYTES, ACT_IDS, ACT_GO = 22656, 22528, 22592  # layer.py's activation region of a row (checked by the tests)
ONE_CB = 18  # route_reduce.hpp's RR_ONE_CB: hub 0's staging buffer, on every hub after layer.HUB_CBS' ids
ONE_SLOT = 12288  # route_hub.hpp's ONE_SLOT: a slot holds an event's bytes (the largest, PRE's, is four 3072-byte parts)
ONE_PAGE = 2048  # the staging buffer's page (bf16 pages: the buffer is only bytes)


def parse(text: str) -> int:
    """A mask from ``all``, a comma list of the names (``union,w2``), or a number; 0 is the switch off."""

    text = str(text).strip().lower()
    if not text:
        return 0
    if text.isdigit():
        mask = int(text)
    else:
        mask = 0
        for part in text.split(","):
            if part.strip() not in NAMES:
                raise ValueError(f"route_reduce: {part!r} is not one of {sorted(NAMES)}")
            mask |= NAMES[part.strip()]
    if mask & ~BITS:
        raise ValueError(f"route_reduce: mask {mask} has bits beyond {BITS}")
    if mask & TURN and mask & ONE:
        raise ValueError("route_reduce: one (a single issuer) replaces turn")
    if mask & GROUP and not mask & ONE:
        raise ValueError("route_reduce: group is one's (hub 0's groups of the other rows' parts)")
    if mask & JOIN and not mask & ONE:
        raise ValueError("route_reduce: join is one's (hub 0's record of the other rows' pieces)")
    if mask & LINK and not mask & ONE:
        raise ValueError("route_reduce: link is one's (hub 0's sends of the other rows' parts)")
    if mask & LINK and mask & GROUP:
        raise ValueError("route_reduce: link and group send the other rows' parts two ways")
    if mask & TWO and (mask & (ONE | LINK)) != ONE | LINK:
        raise ValueError("route_reduce: two needs one and link (hub 0's NCRISC sends its rows' parts as one_link does)")
    return mask


def describe(mask: int) -> str:
    return "+".join(n for n, b in NAMES.items() if n != "all" and mask & b) or "off"


def define(mask: int) -> tuple:
    if not mask or mask != parse(mask):
        raise ValueError(f"route_reduce: the define is for a mask of the bits in {BITS}, not {mask}")
    return ("ROUTE_REDUCE", str(mask))


def hub_bytes(mask: int) -> int:
    """The bytes the switch adds to the hubs' region (after route_hub.hpp's rows scratch)."""

    return H1_BYTES if mask & H1 else 0


def turn_args(mask: int, row: int, hub_nocs: list) -> list:
    """Row ``row``'s hub's runtime args after its six rows args: with TURN the next row's hub (NOC x, y), then the rows (the
    last row's hub passes to no one); with ONE every row's hub (NOC x, y), row 0's first.  ``hub_nocs``: every row's hub."""

    if mask & ONE:
        return [int(v) for xy in hub_nocs for v in xy]
    if not mask & TURN:
        return []
    rows = len(hub_nocs)
    return [*hub_nocs[(row + 1) % rows], rows]


def one_bytes(mask: int, rows: int) -> int:
    """The staging buffer's bytes a hub with ONE: two slots (by an event's parity) for each row after row 0, and with TWO one
    page more (route_hub.hpp's two_box: the NCRISC's GO scratch word and the two event descriptors)."""

    if not (mask & ONE and rows > 1):
        return 0
    return 2 * (rows - 1) * ONE_SLOT + (ONE_PAGE if mask & TWO else 0)


def two_from(rows: int) -> int:
    """route_hub.hpp's two_from: with TWO, hub 0's BRISC sends rows 1 .. two_from(rows) - 1's parts and its NCRISC the rest."""

    return rows - rows // 2


def hub_cbs(mask: int, rows: int, cores) -> list:
    """The buffers ONE adds on the hubs ``cores`` (every hub: the staging buffer's address is then the same on all of them,
    and the other hubs write theirs on hub 0 at their own buffer's address); none without it."""

    n = one_bytes(mask, rows)
    if not n:
        return []
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    return [fp.cb_descriptor(ONE_CB, ttnn.bfloat16, ONE_PAGE, n // ONE_PAGE, cores)]


def named(rows: int) -> dict:
    """The streamers' named CT args the switch adds (RISC -> {name: value}): the rows' stride and a row's ten from its GO."""

    if rows < 2:
        raise ValueError("route_reduce is a rows > 1 mode")
    return {"ncrisc": {"rr_row_bytes": ACT_BYTES, "rr_ids_from_go": (ACT_IDS - ACT_GO) % 2**32}}


def add_named(named_args: dict, rows: int) -> dict:
    """``named_args`` (RISC -> {name: value}) with the switch's args added (a new dict)."""

    out = {risc: dict(v) for risc, v in named_args.items()}
    for risc, extra in named(rows).items():
        out.setdefault(risc, {}).update(extra)
    return out
