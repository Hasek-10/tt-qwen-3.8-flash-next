#!/usr/bin/env fish
# Five rows a step, the default against one variant at a time, on the window script's layers and windows (timing only, launches
# interleaved so drift hits every variant alike), then the one-row step.  It never stops or restores production.
#   fish variants.fish            base, the fast gate sigmoid, the smaller-exchange TIMING PROBE (wrong results by design: rc 4),
#                                 the second fabric channel, and the hubs multicasting without turns.  env TAG=x names the runs rows-vx<variant>-*.
set -l W (dirname (status filename))
set -q TAG; or set -g TAG ""
set -l log ~/flash-next-persistent/logs/variants$TAG.log
echo "start "(date -u +%FT%TZ) > $log
for p in 2 1
    for L in 2 12 47
        for v in "v"$TAG"base-" "v"$TAG"fast- --gate-sigmoid fast" "v"$TAG"probe- --x12-probe" "v"$TAG"fab1- --fabs 1" "v"$TAG"turns- --no-caster"
            set -l a (string split -n ' ' -- $v)
            env PART_LIMIT=120 fish $W/rows.fish $a[1]p$p-L$L --pairs $p --layers $L --rows 5 --steps 200 --modes time $a[2..] >> $log 2>&1
            echo "== $a[1]p$p-L$L rc $status" >> $log
        end
    end
end
for p in 1 2
    env PART_LIMIT=120 fish $W/layer.fish one-row-p$p --pairs $p --layer 2 --rows 50/17 --steps 200 >> $log 2>&1
    echo "== one-row-p$p rc $status" >> $log
end
echo "end "(date -u +%FT%TZ) >> $log
