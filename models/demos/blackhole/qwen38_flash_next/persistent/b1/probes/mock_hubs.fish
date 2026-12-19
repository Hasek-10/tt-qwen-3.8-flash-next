#!/usr/bin/env fish
# Mock builds of the hub blocks against today's hub kernels (mock_hubs.py), in a fresh JIT cache so that each build's binaries are
# the cache directories it adds.  Lane 4 runs it as: ~/flash-next-persistent/bin/offchip hubs fish $P/b1/probes/mock_hubs.fish OUT_DIR
set -l out $argv[1]
test -n "$out"; or set out $LANE_RUNS/mock-hubs-(date +%Y%m%d-%H%M%S)
mkdir -p $out
set -gx TT_METAL_CACHE $PD_SCRATCH/jit-sizes-(date +%s)
mkdir -p $TT_METAL_CACHE
echo "MOCKHUBS cache $TT_METAL_CACHE out $out"
$PY $R/models/demos/blackhole/qwen38_flash_next/persistent/b1/probes/mock_hubs.py $out/mock_hubs.json 2>&1 | tee $out/mock_hubs.log
