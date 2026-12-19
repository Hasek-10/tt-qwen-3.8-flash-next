#!/usr/bin/env fish
# Off-chip: compile program B on the 11x10 mock with the devices hidden, and the one-row layer beside it (unchanged builds).
source (dirname (status filename))/../env.fish
set -x TT_METAL_MOCK_CLUSTER_DESC_PATH $PD/mock/qb2_11x10.yaml
cd $R
set -l P models.demos.blackhole.qwen38_flash_next.persistent
nice -n 19 ionice -c3 $PD/bin/nodev $PY -m $P.oneshot --mode self --layers 2 --rows 50 --repeats 1 --out $PD/runs/mock-oneshot > $PD/logs/mock-oneshot.log 2>&1
echo "oneshot rc $status compiled "(grep -c "^compiled" $PD/logs/mock-oneshot.log)
nice -n 19 ionice -c3 $PD/bin/nodev $PY -m $P.oneshot --mode self --layers 2,3 --rows 50 --repeats 1 --tail --out $PD/runs/mock-oneshot > $PD/logs/mock-oneshot-tail.log 2>&1
echo "oneshot with tail rc $status compiled "(grep -c "^compiled" $PD/logs/mock-oneshot-tail.log)
nice -n 19 ionice -c3 $PD/bin/nodev $PY -m $P.oneshot --mode self --layers 4,5 --rows 50 --repeats 1 --tail --proj --fixed bf8 --out $PD/runs/mock-oneshot > $PD/logs/mock-oneshot-proj.log 2>&1
echo "oneshot with tail and projection rc $status compiled "(grep -c "^compiled" $PD/logs/mock-oneshot-proj.log)
nice -n 19 ionice -c3 $PD/bin/nodev $PY -m $P.oneshot --mode self --layers 2,3,4,5 --rows 50 --repeats 1 --tail --proj --outproj --fixed bf8 --out $PD/runs/mock-oneshot > $PD/logs/mock-oneshot-out.log 2>&1
echo "oneshot with tail, projection and output projection rc $status compiled "(grep -c "^compiled" $PD/logs/mock-oneshot-out.log)
grep -E "error:|Error:|Traceback" -A8 $PD/logs/mock-oneshot-out.log | head -40
nice -n 19 ionice -c3 $PD/bin/nodev $PY -m $P.oneshot --mode self --layers 4 --rows 50 --repeats 1 --outproj --out $PD/runs/mock-oneshot > $PD/logs/mock-oneshot-out0.log 2>&1
echo "oneshot with the output projection alone rc $status compiled "(grep -c "^compiled" $PD/logs/mock-oneshot-out0.log)
grep -E "error:|Error:|Traceback" -A8 $PD/logs/mock-oneshot-out0.log | head -40
grep -E "error:|Error:|Traceback" -A8 $PD/logs/mock-oneshot-proj.log | head -40
grep -E "error:|Error:|Traceback" -A8 $PD/logs/mock-oneshot-tail.log | head -40
grep -E "error:|Error:|Traceback" -A6 $PD/logs/mock-oneshot.log | head -30
for pairs in 1 2
    nice -n 19 ionice -c3 $PD/bin/nodev $PY -m $P.layer --pairs $pairs --steps 4 --out $PD/runs/mock-layer > $PD/logs/mock-layer-p$pairs.log 2>&1
    echo "layer pairs $pairs rc $status"
    grep -E "error:|Error:|Traceback" -A4 $PD/logs/mock-layer-p$pairs.log | head -10
end
