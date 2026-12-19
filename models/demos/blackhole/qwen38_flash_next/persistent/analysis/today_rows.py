"""Today's MoE and gated-residual cost per layer, from the device profile of 2026-12-17 (chip 0): which programs, how many
rows, and microseconds a layer, for the plain 1-row step and the greedy MTP-4 pass.

    python today_rows.py ~/flash-next-profile/run-20261217T171043Z"""
import collections, csv, statistics, sys
run = sys.argv[1]
rows_of = {}
for r in csv.DictReader(open(f"{run}/out/fused-meta.tsv"), delimiter="\t"):
    for op in range(int(r["first"]), int(r["end"])):
        rows_of[op] = int(r["rows"])
spans = sorted((int(a), int(b), q, l, n) for a, b, q, l, n in (x.rstrip("\n").split("\t") for x in list(open(f"{run}/out/attribution.tsv"))[1:]))
def owners(op):
    return [(q, l, n) for a, b, q, l, n in spans if a <= op < b]
for name in ("plain-8k", "mtp4-greedy-8k"):
    R = list(csv.DictReader(open(f"{run}/analysis/{name}-programs-chip0.csv")))
    units = {"plain-8k": 4, "mtp4-greedy-8k": 2}[name]
    want = lambda b: b.startswith("MoE") or b.startswith("hyperconnection")
    print(f"== {name}: {len(R)} programs, {units} units")
    cache, agg, n, rows, role = {}, collections.defaultdict(float), collections.Counter(), collections.Counter(), collections.Counter()
    layers = collections.defaultdict(lambda: collections.defaultdict(float))
    for r in R:
        if not want(r["block"]):
            continue
        op = int(r["op_id"])
        if op not in cache:
            cache[op] = owners(op)
        own = cache[op]
        ns = next((x[2] for x in own if x[2]), r["namespace"]) or "?"
        lay = next((x[1] for x in own if x[1] not in ("", "None")), r["layer"]) or "?"
        kind = r["fused_kernel"] or r["name"].replace("DeviceOperation", "")
        k = (ns, r["block"][:34], kind)
        agg[k] += float(r["kernel_ns"]) / 1e3; n[k] += 1
        rows[(ns, kind, rows_of.get(op))] += 1
        role[(r["trace_role"], ns)] += 1
        layers[(ns, lay)]["GR" if r["block"].startswith("hyper") else "MoE"] += float(r["kernel_ns"]) / 1e3
    print("  trace role x namespace", dict(role))
    for k, v in sorted(agg.items()):
        print(f"  {k[0]:9s} {k[1]:35s} {k[2]:42s} x{n[k] / units:6.1f} a unit  {v / units / 1e3:7.3f} ms a unit  {v / n[k]:7.1f} us each")
    print("  rows", {f"{k[0]}/{k[1]}": v for k, v in ()} or sorted(((k, v) for k, v in rows.items() if k[2] is not None), key=str))
    b = {k: v for k, v in layers.items() if k[0] == "backbone"}
    if b:
        g = [v["GR"] / units for v in b.values()]; m = [v["MoE"] / units for v in b.values()]
        print(f"  backbone layers seen {len(b)}: GR mean {statistics.mean(g):.1f}, MoE mean {statistics.mean(m):.1f}, both {statistics.mean(g) + statistics.mean(m):.1f} us a layer")
