#!/usr/bin/env fish
# The gate evidence for both scopes: 25 row pairs on layers 2, 12 and 47, 200 steps, once with per-step checksums and once
# for timing; then today's chain on the same rows with both pairs.  Stops at the first failure or at ~/flash-next-persistent/PAUSE.
set -l W (dirname (status filename))
set -l log ~/flash-next-persistent/logs/evidence.log
date -u +"start %FT%TZ" > $log
for p in 2 1
    for L in 2 12 47
        test -e ~/flash-next-persistent/PAUSE; and echo paused >> $log; and exit 0
        fish $W/layer.fish ev-p$p-check-L$L --pairs $p --layer $L --rows 0/1,2/3,4/5,6/7,8/9,10/11,12/13,14/15,16/17,18/19,20/21,22/23,24/25,26/27,28/29,30/31,32/33,34/35,36/37,38/39,40/41,42/43,44/45,46/47,48/49 --steps 200 --check > ~/flash-next-persistent/tmp/ev.txt 2>&1
        or begin; echo "FAIL check p$p L$L" >> $log; tail -20 ~/flash-next-persistent/tmp/ev.txt >> $log; exit 1; end
        fish $W/layer.fish ev-p$p-time-L$L --pairs $p --layer $L --rows 0/1,2/3,4/5,6/7,8/9,10/11,12/13,14/15,16/17,18/19,20/21,22/23,24/25,26/27,28/29,30/31,32/33,34/35,36/37,38/39,40/41,42/43,44/45,46/47,48/49 --steps 200 > ~/flash-next-persistent/tmp/ev.txt 2>&1
        or begin; echo "FAIL time p$p L$L" >> $log; tail -20 ~/flash-next-persistent/tmp/ev.txt >> $log; exit 1; end
        date -u +"done p$p L$L %FT%TZ" >> $log
    end
end
fish $W/chain.fish ev-p2 --pairs 2 --layers 2,12,47 --rows 0-49 > ~/flash-next-persistent/tmp/ev.txt 2>&1
set -l rc $status
grep -E "==|Error" ~/flash-next-persistent/tmp/ev.txt >> $log
echo "chain rc $rc" >> $log
date -u +"end %FT%TZ" >> $log
