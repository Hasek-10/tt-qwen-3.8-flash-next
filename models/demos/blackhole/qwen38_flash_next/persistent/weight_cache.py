# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""An opt-in disk cache for the launches' converted weight tensors (``OneShot.load`` and ``load_lead``).

Converting one layer's weights takes about 10 s on the host: about 3.4 s to read the experts from the checkpoint and
lay them out in banks (``layer.expert_banks``), about 4.2 s to pack them as bfloat4_b, and about 0.5 s for the fixed
weights (2026-12-21, layer 4, measured off-chip).  A probe step loads one layer, and a whole-model run loads 48, so the
conversion is about half of a typical probe step and about 85 % of a whole-model run.  With the cache, a layer whose
tensors were converted once is read back from disk and uploaded instead.

The cache is off unless ``PERSIST_WEIGHT_CACHE`` names a directory.  When it is off, ``Fixed`` and ``experts`` run
today's code, call for call, so a run without the variable is unchanged.

What is cached.  Only tensors that today's path also converts on the host: bfloat4_b and bfloat8_b.  ttnn packs the
block-float formats on the host unless ``from_torch`` is given ``enable_bfloat_opt`` (ttnn/core/tensor/py_to_tt_tensor.cpp:
``enable_device_typecast`` is false for them), so the bytes the cache stores are the bytes today's
``ttnn.from_torch(..., device=mesh)`` writes to the device.  BF16 and float32 tensors are never cached: with a device,
ttnn may tilize and typecast them on the device, and a host conversion might not give the same bits.  Those keep
today's call.

The key.  An entry is found by a SHA-256 over everything its bytes depend on:
  - the tensor's role (``experts`` or ``fixed``), its layer, dtype, shape and memory config, and for the fixed banks the
    launch kind and the helper-core count;
  - the code that builds the host tensor: for the experts, the text of ``layer.py`` and the source of every class of the
    weights object's type (``LaunchWeights`` and its bases); for the fixed banks, the text of ``layer.py``,
    ``layout.py``, ``oneshot.py``, ``checkpoint.py``, ``config.py`` and ``tt/gdn.py``.  Any edit to them makes new
    entries;
  - the native packer: the path, size and modification time of every loaded ``_ttnn.so`` and ``libtt_metal`` library
    (a rebuilt runtime makes new entries), and the torch and numpy versions;
  - the checkpoint: its directory, the SHA-256 of ``model.safetensors.index.json`` and ``config.json``, and the size and
    modification time of every safetensors file;
  - whether the run is on the mock cluster (a mock run's experts are zeros; its entries never serve a chip run).

An entry is two files: ``KEY.tensorbin`` (``ttnn.dump_tensor`` of the host tensor: the four chips' shards and the memory
config) and ``KEY.json`` (the key's fields, the tensorbin's size, modification time and inode when written, and for the
fixed banks the strips' offsets and T).  Both are written under temporary names and renamed, the json last.  A hit needs
the json and a tensorbin whose size, modification time and inode equal the json's; anything else is a miss, and a miss
converts the tensor as today and writes the entry again.

    python -m models.demos.blackhole.qwen38_flash_next.persistent.weight_cache list [DIR]
    python -m models.demos.blackhole.qwen38_flash_next.persistent.weight_cache prune --keep-gb 300 [DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
import threading
import time
from pathlib import Path

ENV = "PERSIST_WEIGHT_CACHE"
VERSION = 1
PERSISTENT = Path(__file__).resolve().parent
MODEL = PERSISTENT.parent  # models/demos/blackhole/qwen38_flash_next
FIXED_SOURCES = ("persistent/layer.py", "persistent/layout.py", "persistent/oneshot.py", "checkpoint.py", "config.py", "tt/gdn.py")

# this process's hits and misses, for the load's summary line
STATS = {"hit": 0, "miss": 0, "read_bytes": 0, "written_bytes": 0, "seconds": 0.0}
# A pool of device tensors kept from one install to the next in one process (variants.py turns it on; None: off, and
# every load below is today's).  The experts (about 72 GB) depend on the layer alone, a fixed-weight strip on the layer,
# its launch kind, the helpers' count and the format, a QSA strip on the layer and the format: a variant session loads
# each once and a later install with the same key takes the tensor that is already on the mesh.
POOL: dict | None = None
POOL_STATS = {"hit": 0, "miss": 0}


def pooled(key, build):
    """``build()``'s result, kept under ``key`` while the pool is on; off, ``build()``."""

    if POOL is None:
        return build()
    if key in POOL:
        POOL_STATS["hit"] += 1
    else:
        POOL[key] = build()
        POOL_STATS["miss"] += 1
    return POOL[key]


def pool_tensors() -> list:
    """The device tensors the pool holds (a teardown leaves them allocated)."""

    out = []
    for value in (POOL or {}).values():
        value = value[0] if isinstance(value, tuple) else value
        out.append(value["tensor"] if isinstance(value, dict) else value)
    return out


def directory() -> Path | None:
    """The cache's directory, or None when the cache is off (``PERSIST_WEIGHT_CACHE`` unset or empty)."""

    d = os.environ.get(ENV, "").strip()
    return Path(d) if d else None


def cacheable(dtype) -> bool:
    """True for the dtypes today's path packs on the host (the cached bytes are then today's bytes)."""

    import ttnn

    return dtype in (ttnn.bfloat4_b, ttnn.bfloat8_b)


# ------------------------------------------------------------------------------------------------ identity


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_MEMO: dict = {}


def _memo(name, fn):
    if name not in _MEMO:
        _MEMO[name] = fn()
    return _MEMO[name]


def source_identity(paths=FIXED_SOURCES) -> dict:
    """{relative path: SHA-256 of its text} for files under the model directory."""

    return {p: _sha_file(MODEL / p) for p in paths}


def class_sources(cls) -> dict:
    """{file under the model directory:qualified name: SHA-256 of its source} for every class of ``cls``'s MRO defined under
    the model directory (named by file, so a module run as ``__main__`` gives the same key)."""

    out = {}
    for c in cls.__mro__:
        try:
            path = Path(inspect.getsourcefile(c) or "").resolve()
            rel = path.relative_to(MODEL)
        except (TypeError, ValueError, OSError):
            continue
        out[f"{rel}:{c.__qualname__}"] = _sha_bytes(inspect.getsource(c).encode())
    return out


def native_identity() -> dict:
    """The loaded packer: (path, size, mtime_ns) of every mapped ``_ttnn`` and ``libtt_metal`` library; torch and numpy."""

    def build():
        import numpy as np
        import torch

        import ttnn  # noqa: F401  (loads _ttnn.so and libtt_metal)

        libs = set()
        try:
            with open("/proc/self/maps") as maps:
                for line in maps:
                    path = line.split()[-1] if len(line.split()) >= 6 else ""
                    base = os.path.basename(path)
                    if base.startswith("_ttnn") and ".so" in base or base.startswith("libtt_metal"):
                        libs.add(os.path.realpath(path))
        except OSError:
            pass
        if not libs:
            raise RuntimeError("weight cache: no _ttnn or libtt_metal library is mapped; the packer's identity is unknown")
        out = {}
        for p in sorted(libs):
            st = os.stat(p)
            out[p] = [st.st_size, st.st_mtime_ns]
        return {"libraries": out, "torch": torch.__version__, "numpy": np.__version__}

    return _memo("native", build)


def checkpoint_identity(path: str) -> dict:
    """The checkpoint directory's identity: its real path, the index's and config's SHA-256, every shard's size and mtime."""

    def build():
        root = Path(path)
        shards = {}
        for p in sorted(root.glob("*.safetensors")):
            st = p.stat()
            shards[p.name] = [st.st_size, st.st_mtime_ns]
        return {"path": os.path.realpath(root), "index": _sha_file(root / "model.safetensors.index.json"),
                "config": _sha_file(root / "config.json"), "shards": _sha_bytes(json.dumps(shards, sort_keys=True).encode())}

    return _memo(("checkpoint", path), build)


def key_of(fields: dict) -> str:
    return _sha_bytes(json.dumps(fields, sort_keys=True, default=str).encode())


def base_fields(role: str, layer, dtype, shape, mc) -> dict:
    from models.demos.blackhole.qwen38_flash_next.persistent import bench

    return {"version": VERSION, "role": role, "layer": layer, "dtype": str(dtype), "shape": [int(v) for v in shape],
            "memory_config": str(mc), "mock": bool(bench.MOCK), "native": native_identity(),
            "checkpoint": checkpoint_identity(bench.CHECKPOINT)}


# ------------------------------------------------------------------------------------------------ entries


def _paths(d: Path, key: str) -> tuple[Path, Path]:
    return d / f"{key}.tensorbin", d / f"{key}.json"


def _signature(st) -> list:
    return [st.st_size, st.st_mtime_ns, st.st_ino]


def lookup(d: Path, key: str) -> dict | None:
    """The entry's json when the entry is whole (its tensorbin's stat equals the json's), else None."""

    tb, js = _paths(d, key)
    try:
        meta = json.loads(js.read_text())
        st = tb.stat()
    except (OSError, ValueError):
        return None
    if meta.get("key") != key or meta.get("signature") != _signature(st):
        return None
    return meta


def store(d: Path, key: str, host, fields: dict, extra: dict | None = None) -> dict:
    """Write ``host`` (a host ttnn tensor) and its json under temporary names, then rename them into place, json last."""

    import ttnn

    d.mkdir(parents=True, exist_ok=True)
    tb, js = _paths(d, key)
    tag = f"tmp-{os.getpid()}-{threading.get_ident()}"
    tmp_tb = d / f"{key}.{tag}.tensorbin"
    tmp_js = d / f"{key}.{tag}.json.part"
    try:
        ttnn.dump_tensor(str(tmp_tb), host)
        os.replace(tmp_tb, tb)
        meta = {"key": key, "fields": fields, "signature": _signature(tb.stat()), "created_unix": time.time(),
                "host": _describe(host), **(extra or {})}
        tmp_js.write_text(json.dumps(meta, indent=1, sort_keys=True, default=str))
        os.replace(tmp_js, js)
    finally:
        for p in (tmp_tb, tmp_js):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
    return meta


def host_tensor(mesh, torch_tensor, dtype, mc):
    """Today's conversion (``layer.per_chip``'s ``from_torch``) without the device: the four chips' packed host shards."""

    import ttnn

    return ttnn.from_torch(torch_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=mc, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))


def _describe(host) -> dict:
    """What a host tensor's json records and a hit checks: dtype, shard shape, shard count, memory config, topology.
    (A sharded host tensor's ``shape`` is one chip's shard, and its memory config is the one ``from_torch`` filled in.)"""

    import ttnn

    return {"dtype": str(host.dtype), "shard_shape": [int(v) for v in host.shape], "shards": len(ttnn.get_device_tensors(host)),
            "host_memory_config": str(host.memory_config()), "topology": str(host.tensor_topology())}


def _load_host(mesh, d: Path, key: str, meta: dict, dtype, shape):
    import ttnn

    tb, _ = _paths(d, key)
    host = ttnn.load_tensor(str(tb))
    got = _describe(host)
    n = mesh.get_num_devices()
    want_shard = [int(shape[0]) // n, *[int(v) for v in shape[1:]]]
    if got != meta.get("host") or got["dtype"] != str(dtype) or got["shards"] != n or got["shard_shape"] != want_shard:
        raise RuntimeError(f"weight cache: entry {key[:12]} holds {got}, not {dtype} in {n} shards of {want_shard} as written")
    STATS["read_bytes"] += tb.stat().st_size
    return host


def cached_host(mesh, build, dtype, shape, mc, fields: dict, extra: dict | None = None):
    """(host tensor, json): the entry's on a hit; on a miss ``build()`` (a torch tensor), today's host conversion, and
    the new entry.  Only for ``cacheable`` dtypes."""

    d = directory()
    key = key_of(fields)
    t0 = time.perf_counter()
    meta = lookup(d, key)
    if meta is not None:
        try:
            host = _load_host(mesh, d, key, meta, dtype, shape)
            try:  # the json's mtime is the entry's last use, for prune
                os.utime(_paths(d, key)[1])
            except OSError:
                pass
            STATS["hit"] += 1
            STATS["seconds"] += time.perf_counter() - t0
            return host, meta
        except RuntimeError as error:
            print(f"weight cache: entry {key[:12]} not used ({error}); converting again", flush=True)
    t = build()
    if [int(v) for v in t.shape] != [int(v) for v in shape]:
        raise RuntimeError(f"weight cache: built {list(t.shape)}, expected {list(shape)}")
    host = host_tensor(mesh, t, dtype, mc)
    del t
    STATS["miss"] += 1
    try:
        meta = store(d, key, host, fields, extra)
        STATS["written_bytes"] += meta["signature"][0]
    except (OSError, RuntimeError) as error:  # a full disk, say: the run goes on with the tensor it converted
        print(f"weight cache: entry {key[:12]} not written ({error})", flush=True)
        meta = {"key": key, **(extra or {})}
    STATS["seconds"] += time.perf_counter() - t0
    return host, meta


def prefetch(path: Path):
    """Ask the kernel to read ``path`` into the page cache in the background (an entry the next layer will load)."""

    def run():
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            return
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
        except (OSError, AttributeError):
            pass
        finally:
            os.close(fd)

    threading.Thread(target=run, daemon=True).start()


def summary() -> str:
    s = STATS
    return (f"weight cache {directory()}: {s['hit']} hits, {s['miss']} misses (written), {s['read_bytes'] / 1e9:.2f} GB read, "
            f"{s['written_bytes'] / 1e9:.2f} GB written, {s['seconds']:.1f} s in the cache's conversions and reads")


# ------------------------------------------------------------------------------------------------ the launches' tensors


def expert_shape():
    from models.demos.blackhole.qwen38_flash_next.persistent import bench
    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

    return (fl.RING, 1, 32, fl.S * (1 if bench.MOCK else fl.EXPERTS) * fl.SHARE * 32)


def expert_fields(layer: int, weights_type) -> dict:
    import ttnn

    from models.demos.blackhole.qwen38_flash_next.persistent import bench
    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

    mc = fl.bank_config(fl.R * fl.SHARE * (1 if bench.MOCK else fl.EXPERTS))
    f = base_fields("experts", layer, ttnn.bfloat4_b, expert_shape(), mc)
    f["code"] = {"persistent/layer.py": source_identity(("persistent/layer.py",))["persistent/layer.py"], "classes": class_sources(weights_type)}
    return f


def experts(mesh, w, layer: int):
    """A layer's expert banks on the mesh (bfloat4_b).  Off: today's two lines in ``OneShot.load``.  With the pool on, the
    tensor a former install of this process put there."""

    return pooled(("experts", int(layer), type(w).__qualname__), lambda: _experts(mesh, w, layer))


def _experts(mesh, w, layer: int):
    import torch

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.persistent import bench
    from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

    mc = fl.bank_config(fl.R * fl.SHARE * (1 if bench.MOCK else fl.EXPERTS))
    build = lambda: torch.zeros((fl.RING, 1, 32, fl.S * fl.SHARE * 32), dtype=torch.bfloat16) if bench.MOCK else fl.expert_banks(w)
    if directory() is None:
        experts_t = build()
        banks = fl.per_chip(mesh, experts_t, ttnn.bfloat4_b, mc)
        del experts_t
        return banks
    host, _ = cached_host(mesh, build, ttnn.bfloat4_b, expert_shape(), mc, expert_fields(layer, type(w)))
    return host.to(mesh, mc)


def expert_entry(layer: int, weights_type) -> Path | None:
    """The tensorbin of a layer's expert entry (for ``prefetch``), or None when the cache is off."""

    d = directory()
    return None if d is None else _paths(d, key_of(expert_fields(layer, weights_type)))[0]


class Fixed:
    """A layer's fixed-weight banks: ``info`` and ``T`` (``layer.fixed_banks``'s placement) now, the mesh tensor from
    ``upload(mesh)``, which ``OneShot`` calls where today's ``per_chip`` call is, so the device allocations keep their
    order.  Off, or for a dtype that is not ``cacheable``: today's ``fixed_banks`` here and today's ``per_chip`` in
    ``upload``."""

    def __init__(self, mesh, w, plan, banks, dtype, *, layer: int, kind, helpers: int):
        from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

        self.dtype, self.host, self.fixed = dtype, None, None
        self.key = ("fixed", int(layer), tuple(kind) if isinstance(kind, tuple) else kind, int(helpers), str(dtype))
        self.kept = None
        if POOL is not None and self.key in POOL:  # a former install's strip of the same layer, kind, helpers and format
            self.kept, self.info, self.T = POOL[self.key]
            POOL_STATS["hit"] += 1
            return
        if directory() is None or not cacheable(dtype):
            self.fixed, self.info, self.T = fl.fixed_banks(w, plan, banks)
            return
        info, T = fl.fixed_info(plan, banks)
        mc = fl.bank_config(T)
        shape = (fl.RING, 1, 32, fl.BANKS * T * 32)
        fields = base_fields("fixed", layer, dtype, shape, mc)
        fields.update(kind=list(kind) if isinstance(kind, tuple) else kind, helpers=int(helpers), code=source_identity(FIXED_SOURCES))

        if isinstance(kind, tuple) and kind[1] == 2:
            fields["code"].update(source_identity(("persistent/qlayer.py",)))

        def build():
            import torch

            fixed, info2, T2 = fl.fixed_banks(w, plan, banks)
            if [list(x) for x in info2] != [list(x) for x in info] or T2 != T:
                raise RuntimeError("weight cache: fixed_banks's placement differs from fixed_info's")
            return torch.from_numpy(fixed)

        self.host, meta = cached_host(mesh, build, dtype, shape, mc, fields, extra={"info": [list(x) for x in info], "T": T})
        if [list(x) for x in meta.get("info", [])] != [list(x) for x in info] or meta.get("T") != T:
            raise RuntimeError(f"weight cache: entry {meta['key'][:12]} has another placement than the plan's")
        self.info, self.T, self.mc = [tuple(x) for x in info], T, mc

    def upload(self, mesh):
        import torch

        from models.demos.blackhole.qwen38_flash_next.persistent import layer as fl

        if self.kept is not None:
            return self.kept
        if self.host is None:
            t = fl.per_chip(mesh, torch.from_numpy(self.fixed), self.dtype, fl.bank_config(self.T))
        else:
            t = self.host.to(mesh, self.mc)
            self.host = None
        if POOL is not None:
            POOL[self.key] = (t, self.info, self.T)
            POOL_STATS["miss"] += 1
        return t


# ------------------------------------------------------------------------------------------------ the command line


def entries(d: Path) -> list[dict]:
    out = []
    for js in d.glob("*.json"):
        try:
            meta = json.loads(js.read_text())
            tb = d / f"{meta['key']}.tensorbin"
            st = tb.stat()
        except (OSError, ValueError, KeyError):
            continue
        out.append({"key": meta["key"], "role": meta["fields"].get("role"), "layer": meta["fields"].get("layer"),
                    "bytes": st.st_size, "used": js.stat().st_mtime, "whole": meta.get("signature") == _signature(st),
                    "tensorbin": tb, "json": js})
    return sorted(out, key=lambda e: e["used"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("list", "prune"))
    ap.add_argument("dir", nargs="?", default=os.environ.get(ENV, ""))
    ap.add_argument("--keep-gb", type=float, default=300.0, help="prune: remove the least recently used entries above this size")
    a = ap.parse_args(argv)
    if not a.dir:
        ap.error(f"give the cache's directory or set {ENV}")
    d = Path(a.dir)
    es = entries(d)
    total = sum(e["bytes"] for e in es)
    if a.command == "list":
        for e in es:
            print(f"{e['key'][:16]} {e['role']:7s} layer {e['layer']!s:>3} {e['bytes'] / 1e9:7.3f} GB "
                  f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(e['used']))}{'' if e['whole'] else ' NOT WHOLE'}")
        print(f"{len(es)} entries, {total / 1e9:.1f} GB in {d}")
        return 0
    keep = a.keep_gb * 1e9
    removed = 0
    for e in es:
        if total <= keep and e["whole"]:
            continue
        for p in (e["json"], e["tensorbin"]):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
        total -= e["bytes"]
        removed += 1
    for p in d.glob("*.tmp-*"):  # a writer that died between dump and rename
        if time.time() - p.stat().st_mtime > 3600:
            p.unlink()
    print(f"removed {removed} entries; {total / 1e9:.1f} GB left in {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
