# SPDX-License-Identifier: Apache-2.0
"""resident.py off the chips: its own flags are stripped, and the package is imported afresh from another tree."""
import importlib
import shutil
import sys
from pathlib import Path

from models.demos.blackhole.qwen38_flash_next.persistent import resident


def test_strip_own_removes_only_the_resident_flags():
    argv = ["--path", "hybrid", "--resident", "/x", "--time", "120", "--resident-idle=5", "--observe"]
    assert resident.strip_own(argv) == ["--path", "hybrid", "--time", "120", "--observe"]


def test_swap_imports_the_package_from_the_other_tree(tmp_path):
    here = Path(resident.__file__).resolve().parent
    other = tmp_path / resident.PKG_REL
    shutil.copytree(here, other, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "probes", "kernels", "*.cpp", "*.hpp", "*.h", "*.json", "*.npz"))
    (other / "round_cost.py").write_text((other / "round_cost.py").read_text() + "\nSWAPPED = 97\n")
    saved = {n: m for n, m in sys.modules.items() if n == resident.PKG or n.startswith(resident.PKG + ".")}
    try:
        package = resident.swap(tmp_path)
        assert package == other.resolve()
        rc = importlib.import_module(f"{resident.PKG}.round_cost")
        assert rc.SWAPPED == 97 and Path(rc.__file__).resolve().parent == other.resolve()
        bench = importlib.import_module(f"{resident.PKG}.bench")
        assert bench.KDIR == str(other.resolve() / "kernels")
        layer = importlib.import_module(f"{resident.PKG}.layer")
        assert layer.KDIR == bench.KDIR  # modules that copy KDIR at import see the tree's kernels
        assert sys.modules[f"{resident.PKG}.resident"] is resident  # the serving module itself is not replaced
    finally:
        for n in [n for n in sys.modules if n == resident.PKG or n.startswith(resident.PKG + ".")]:
            del sys.modules[n]
        sys.modules.update(saved)


def _other_tree(tmp_path):
    here = Path(resident.__file__).resolve().parent
    other = tmp_path / resident.PKG_REL
    shutil.copytree(here, other, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "probes", "kernels", "*.cpp", "*.hpp", "*.h", "*.json", "*.npz"))
    return other


def test_a_request_of_another_kind_is_served_by_its_own_trees_module(tmp_path):
    other = _other_tree(tmp_path)
    (other / "resident_rows.py").write_text(
        "from . import qlayer, weight_cache as wc\n"
        "def serve(req, ctx, say):\n"
        "    say('served')\n"
        "    wc.POOL['seen'] = 1\n"
        "    return {'results': [{'name': 'stub', 'rows': req['rows'], 'pooled': wc.POOL is ctx['pool'], 'strips': qlayer.load_strip.__name__}], 'dead': None}\n")
    (other / "resident_long.py").unlink(missing_ok=True)
    saved = {n: m for n, m in sys.modules.items() if n == resident.PKG or n.startswith(resident.PKG + ".")}
    said, ctx = [], {"pool": {}, "pool_stats": {"hit": 2, "miss": 3}}
    try:
        answer = resident.serve_one({"id": "r1", "kind": "rows", "tree": str(tmp_path), "rows": 3}, ctx, said.append)
        assert (answer["id"], answer["kind"], answer["tree"], answer["package"], answer["dead"]) == ("r1", "rows", str(tmp_path), str(other.resolve()), None)
        assert answer["results"] == [{"name": "stub", "rows": 3, "pooled": True, "strips": "<lambda>"}] and said == ["served"]
        assert ctx["pool"] == {"seen": 1} and ctx["pool_stats"] == {"hit": 2, "miss": 3}
        qlayer = importlib.import_module(f"{resident.PKG}.qlayer")
        assert qlayer.load_strip.__name__ == "load_strip"  # the QSA strips' pooling is undone after the request
        try:
            resident.serve_one({"id": "r2", "kind": "long", "tree": str(tmp_path)}, ctx, said.append)
            raise AssertionError("a tree without the kind's module was served")
        except FileNotFoundError as error:
            assert "resident_long.py" in str(error) and "older than the long requests" in str(error)
    finally:
        for n in [n for n in sys.modules if n == resident.PKG or n.startswith(resident.PKG + ".")]:
            del sys.modules[n]
        sys.modules.update(saved)


def test_an_unknown_kind_is_refused_before_anything_is_imported(tmp_path):
    before = sys.modules[f"{resident.PKG}.resident"]
    try:
        resident.serve_one({"id": "x", "kind": "moving", "tree": str(tmp_path)}, {}, print)
        raise AssertionError("an unknown kind was served")
    except ValueError as error:
        assert "'moving'" in str(error) and "rows" in str(error) and "long" in str(error)
    assert sys.modules[f"{resident.PKG}.resident"] is before
