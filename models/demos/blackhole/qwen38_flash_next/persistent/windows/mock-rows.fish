#!/usr/bin/env fish
# Off-chip only: the unit tests, then compile the multi-row layer for 2, 3 and 5 rows, devices hidden, lowest priority.
source (dirname (status filename))/../env.fish
set -x TT_METAL_MOCK_CLUSTER_DESC_PATH $PD/mock/qb2_11x10.yaml  # the 4-chip description with two core columns masked: the real 11x10 grid
cd $R
set -l P models/demos/blackhole/qwen38_flash_next/persistent
nice -n 19 ionice -c3 $PD/bin/nodev $PY -m pytest -q $P/test_persistent.py -p no:cacheprovider 2>&1 | grep -E "passed|failed|^E  |^FAILED|SKIP" | head -20
set -l log $PD/logs/mock-rows.log
echo "" > $log
for c in "2 2,3,5" "1 2,3,5" "2 2,5 --fabs 1" "2 2,5 --no-caster" "2 5 --no-caster --concurrent-mc" "2 5 --row-calls" "2 5 --gate-sigmoid fast --x12-probe"
    set -l v (string split " " $c)
    nice -n 19 ionice -c3 $PD/bin/nodev $PY -m models.demos.blackhole.qwen38_flash_next.persistent.rows --pairs $v[1] --rows $v[2] $v[3..-1] --steps 4 --out $PD/runs/mock-rows >> $log 2>&1
    set -l rc $status
    echo "pairs $v[1] rows $v[2] $v[3..-1]: rc $rc"
end
grep -h -E "error:|Error:|clash" $log | sort | uniq -c | cut -c1-330 | head -12
