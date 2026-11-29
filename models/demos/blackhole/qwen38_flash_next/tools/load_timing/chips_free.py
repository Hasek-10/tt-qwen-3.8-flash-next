#!/usr/bin/env python3
"""Refuse a timed start while anything else has a Tenstorrent device open.

Each /dev/tenstorrent/<n> is opened with O_EXCL | O_NONBLOCK, which the KMD treats as a trylock on the device
(tt-kmd 3d5abc9f, first released in ttkmd-2.11.0): it fails with EAGAIN while any other fd is open, whoever holds
it (a server, tt-smi, a container, another user), where a /proc scan sees only this user's processes.  While the
exclusive fd is held a plain nonblocking open must fail too; if it does not, the driver predates exclusive opens,
nothing can be proven, and the check warns and passes.  Every fd is closed before returning: the check takes no
lock for the run itself.

Exit status: 0 free (or unverifiable, with a warning), 1 a device is busy, 2 no devices, 3 a device cannot be
opened.  Standard library only:  python3 -I chips_free.py [--dev-dir /dev/tenstorrent]
"""

from __future__ import annotations

import argparse
import errno
import os
import sys

BUSY_ERRNOS = (errno.EAGAIN, errno.EBUSY)
FLAGS = os.O_RDWR | os.O_CLOEXEC | os.O_NONBLOCK


def device_nodes(dev_dir: str) -> list[str]:
    """The numeric device nodes under ``dev_dir``, in numeric order."""

    try:
        names = os.listdir(dev_dir)
    except FileNotFoundError:
        return []
    return [os.path.join(dev_dir, name) for name in sorted((n for n in names if n.isdigit()), key=int)]


def probe(path: str, opener=os.open, closer=os.close) -> str:
    """``"free"``, ``"busy"`` or ``"unverified"`` for one device node; other open errors propagate."""

    try:
        exclusive = opener(path, FLAGS | os.O_EXCL)
    except OSError as error:
        if error.errno in BUSY_ERRNOS:
            return "busy"
        raise
    try:
        try:
            second = opener(path, FLAGS)
        except OSError as error:
            if error.errno in BUSY_ERRNOS:
                return "free"
            raise
        closer(second)
        return "unverified"
    finally:
        closer(exclusive)


def main(argv: list[str] | None = None, opener=os.open, closer=os.close) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dev-dir", default="/dev/tenstorrent")
    args = parser.parse_args(argv)
    nodes = device_nodes(args.dev_dir)
    if not nodes:
        print(f"chips_free: no devices under {args.dev_dir}", file=sys.stderr)
        return 2
    states = {}
    for path in nodes:
        try:
            states[path] = probe(path, opener, closer)
        except OSError as error:
            print(f"chips_free: cannot open {path}: {error.strerror}", file=sys.stderr)
            return 3
    busy = [path for path, state in states.items() if state == "busy"]
    if busy:
        print(f"chips_free: in use by another process: {' '.join(busy)}", file=sys.stderr)
        return 1
    unverified = [path for path, state in states.items() if state == "unverified"]
    if unverified:
        print(
            f"chips_free: warning: the driver did not enforce the exclusive open on {' '.join(unverified)}; "
            "cannot verify that the chips are free",
            file=sys.stderr,
        )
    else:
        print(f"chips_free: {len(nodes)} devices free")
    return 0


if __name__ == "__main__":
    sys.exit(main())
