#!/usr/bin/env fish
# Off-chip: the lm_head op's unit tests, then its program built on the 11x10 mock cluster in each mode (one process a mode, so
# each mode's report holds all five binaries of both kernels), with the code size of every RISC and the L1 of each core kind.
# Run it inside a lane's wrapper, which hides the devices and sets the lane's environment ($PY, $LANE_RUNS, the mock cluster
# description, the lane's JIT cache):
#   ~/flash-next-persistent/bin/offchip lm-head fish models/demos/blackhole/qwen38_flash_next/persistent/b1/probes/lm_mock.fish [MODE...]
if not set -q TT_METAL_MOCK_CLUSTER_DESC_PATH; or not set -q LANE_RUNS
    echo "run me through bin/offchip LANE (the mock cluster and the lane's directories are not set)"; exit 2
end
set -l P models/demos/blackhole/qwen38_flash_next/persistent
set -l modes $argv
test (count $modes) -gt 0; or set modes logits topk both
$PY -m pytest -q $P/test_lm_head.py -p no:cacheprovider 2>&1 | grep -E "passed|failed|^E  |^FAILED" | head -12
set -l worst 0
for mode in $modes
    set -l log $LANE_RUNS/lm-mock-$mode.log
    $PY $P/b1/probes/lm_build.py --modes $mode > $log 2>&1
    set -l rc $status
    test $rc -ne 0; and set worst $rc
    echo "lm_build $mode rc $rc compiled "(grep -c "^compiled" $log)" (log $log)"
    grep -E "^LMBUILD|^compiled" $log
    grep -E "error:|Error:|Traceback|TT_FATAL|TT_THROW" -A6 $log | head -40
end
# the shared-ring configuration: the route's 300-tile bf8 ring, left two pages off a chunk boundary
set -l log $LANE_RUNS/lm-mock-shared-ring.log
$PY $P/b1/probes/lm_build.py --modes both --f-ring 300 --lead 2 > $log 2>&1
set -l rc $status
test $rc -ne 0; and set worst $rc
echo "lm_build both, ring 300, lead 2: rc $rc compiled "(grep -c "^compiled" $log)" (log $log)"
grep -E "^LMBUILD both|^compiled" $log
grep -E "error:|Error:|Traceback|TT_FATAL|TT_THROW" -A6 $log | head -40
exit $worst
