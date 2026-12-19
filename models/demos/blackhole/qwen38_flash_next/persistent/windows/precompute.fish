#!/usr/bin/env fish
# Off-chip only: the float64 references of every captured row, for both scopes, saved beside the captures.
source (dirname (status filename))/../env.fish
set -x TT_METAL_MOCK_CLUSTER_DESC_PATH $PD/mock/qb2_11x10.yaml
cd $R
for p in 1 2
    nice -n 19 ionice -c3 $PD/bin/nodev $PY -m models.demos.blackhole.qwen38_flash_next.persistent.rows --precompute --pairs $p --layers 2,12,47 2>&1 | grep -E "^references|Error"
end
echo done
