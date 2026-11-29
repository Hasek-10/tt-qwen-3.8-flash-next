"""chips_free.py's decisions, against fake openers (the real exclusive-open semantics need the KMD)."""

from __future__ import annotations

import errno
import importlib.util
import pathlib

import pytest

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "load_timing" / "chips_free.py"


def _load():
    spec = importlib.util.spec_from_file_location("chips_free", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


chips_free = _load()


class FakeDriver:
    """Opens per path: ``holders`` other fds already open; ``enforces`` whether O_EXCL is honoured."""

    def __init__(self, holders=None, enforces=True):
        self.holders = dict(holders or {})
        self.enforces = enforces
        self.exclusive = set()
        self.open_fds = {}
        self.next_fd = 10

    def open(self, path, flags):
        exclusive = bool(flags & chips_free.os.O_EXCL)
        others = self.holders.get(path, 0) + sum(1 for p in self.open_fds.values() if p == path)
        if self.enforces and (path in self.exclusive or (exclusive and others)):
            raise OSError(errno.EAGAIN, "Resource temporarily unavailable")
        fd = self.next_fd
        self.next_fd += 1
        self.open_fds[fd] = path
        if exclusive and self.enforces:
            self.exclusive.add(path)
        return fd

    def close(self, fd):
        path = self.open_fds.pop(fd)
        self.exclusive.discard(path)


def _nodes(tmp_path, count=4):
    for index in range(count):
        (tmp_path / str(index)).touch()
    (tmp_path / "by-id").mkdir()
    return [str(tmp_path / str(index)) for index in range(count)]


def test_free_devices_pass_and_every_fd_is_closed(tmp_path):
    _nodes(tmp_path)
    driver = FakeDriver()
    assert chips_free.main(["--dev-dir", str(tmp_path)], driver.open, driver.close) == 0
    assert driver.open_fds == {} and driver.exclusive == set()


def test_a_held_device_is_busy(tmp_path, capsys):
    nodes = _nodes(tmp_path)
    driver = FakeDriver(holders={nodes[2]: 1})
    assert chips_free.main(["--dev-dir", str(tmp_path)], driver.open, driver.close) == 1
    assert nodes[2] in capsys.readouterr().err
    assert driver.open_fds == {}


def test_a_driver_without_exclusive_opens_warns_and_passes(tmp_path, capsys):
    _nodes(tmp_path)
    driver = FakeDriver(enforces=False)
    assert chips_free.main(["--dev-dir", str(tmp_path)], driver.open, driver.close) == 0
    assert "did not enforce" in capsys.readouterr().err
    assert driver.open_fds == {}


def test_no_devices(tmp_path):
    assert chips_free.main(["--dev-dir", str(tmp_path / "missing")]) == 2


def test_an_unopenable_device_is_an_error(tmp_path, capsys):
    _nodes(tmp_path, 1)

    def denied(path, flags):
        raise OSError(errno.EACCES, "Permission denied")

    assert chips_free.main(["--dev-dir", str(tmp_path)], denied, lambda fd: None) == 3
    assert "Permission denied" in capsys.readouterr().err


def test_nodes_are_numeric_and_in_numeric_order(tmp_path):
    for name in ("10", "2", "by-id", "0"):
        (tmp_path / name).touch()
    assert [pathlib.Path(p).name for p in chips_free.device_nodes(str(tmp_path))] == ["0", "2", "10"]


@pytest.mark.parametrize("err", [errno.EAGAIN, errno.EBUSY])
def test_both_busy_errnos(tmp_path, err):
    _nodes(tmp_path, 1)

    def refuse(path, flags):
        raise OSError(err, "busy")

    assert chips_free.probe(str(tmp_path / "0"), refuse, lambda fd: None) == "busy"
