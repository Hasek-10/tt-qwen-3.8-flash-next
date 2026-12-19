#!/usr/bin/env fish
# The benchmark window (production must be down): today's path, traced, beside the persistent layer, in both scopes; then
# a chain of four consecutive real layers.  A failed part is logged and the rest still run (each script resets the boards
# itself after a hang).  usage: bench-all.fish
set -l W (dirname (status filename))
set -l log ~/flash-next-persistent/logs/bench-all.log
date -u +"start %FT%TZ" > $log
function part
    set -l log $argv[1]
    fish $argv[2..-1] > ~/flash-next-persistent/tmp/ba.txt 2>&1
    set -l rc $status
    grep -E "==|segm|Error|WATCHDOG" ~/flash-next-persistent/tmp/ba.txt | cut -c1-500 >> $log
    if test $rc -ne 0
        echo "FAIL rc $rc: $argv[2..-1]" >> $log
    end
end
for p in 1 2
    for L in 2 12 47
        part $log $W/layer.fish side-p$p-L$L --pairs $p --layer $L --rows 50/17 --steps 200
    end
end
part $log $W/layer.fish seq-check --pairs 2 --layers 2,3,4,5 --rows 50/17,10/33 --steps 4,200 --check
part $log $W/layer.fish seq-time --pairs 2 --layers 2,3,4,5 --rows 50/17,10/33,0/49 --steps 200
part $log $W/chain.fish today-time --time 200 --layers 2,12,47
date -u +"end %FT%TZ" >> $log
