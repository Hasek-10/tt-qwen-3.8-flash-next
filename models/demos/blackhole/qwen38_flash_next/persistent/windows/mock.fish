#!/usr/bin/env fish
# Off-chip: the unit tests, then compile a sweep on the mock cluster with the devices hidden.  usage: mock.fish SWEEP...
source (dirname (status filename))/../env.fish
set -x TT_METAL_MOCK_CLUSTER_DESC_PATH $PD/mock/qb2_11x10.yaml  # the 4-chip description with two core columns masked: the real 11x10 grid
cd $R
set -l P models/demos/blackhole/qwen38_flash_next/persistent
$PD/bin/nodev $PY -m pytest -q $P/test_persistent.py -p no:cacheprovider 2>&1 | grep -E "passed|failed|^E  |^FAILED" | head -12
for s in $argv
    if test $s = layer
        $PD/bin/nodev $PY -m models.demos.blackhole.qwen38_flash_next.persistent.layer --pairs 1 --steps 4 --out $PD/runs/mock-$s > $PD/logs/mock-$s.log 2>&1
        and $PD/bin/nodev $PY -m models.demos.blackhole.qwen38_flash_next.persistent.layer --pairs 2 --steps 4 --out $PD/runs/mock-$s >> $PD/logs/mock-$s.log 2>&1
        and $PD/bin/nodev $PY -m models.demos.blackhole.qwen38_flash_next.persistent.layer --pairs 2 --layers 2,12 --steps 4 --out $PD/runs/mock-$s >> $PD/logs/mock-$s.log 2>&1
    else
        $PD/bin/nodev $PY -m models.demos.blackhole.qwen38_flash_next.persistent.bench --sweep $s --out $PD/runs/mock-$s > $PD/logs/mock-$s.log 2>&1
    end
    set -l rc $status
    echo "$s rc $rc compiled "(grep -c "^compiled" $PD/logs/mock-$s.log)" errors "(grep -c -E "error:|Error" $PD/logs/mock-$s.log)
    grep -E "error:|Error:|Traceback" -A3 $PD/logs/mock-$s.log | head -12
end
