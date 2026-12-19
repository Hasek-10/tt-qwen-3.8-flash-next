#!/usr/bin/env fish
# The multi-row window (production must be down; run only after main says so).  Its own script: it shares nothing with
# bench-all.fish.  Every part has a hard limit, a failed part does not stop the later ones, and nothing new starts after
# WINDOW_S seconds.  Order: first contact, correctness, timing, today's 5-row path, the one-row step.  It never stops or restores production.
#   env DRY=1: print the parts instead of running them (DRY_FAIL="tag=rc ..." makes parts fail), for testing this script.
set -l W (dirname (status filename))
set -g LOG ~/flash-next-persistent/logs/bench-rows.log
set -q WINDOW_S; or set -g WINDOW_S 1200
set -g T0 (date +%s)
if set -q DRY
    set -g LOG /dev/stdout
else
    date -u +"start %FT%TZ" > $LOG
end
set -g FAILED

function part --description 'part LIMIT_S SCRIPT TAG args...: run one part, log its result lines, return its exit code'
    set -l limit $argv[1]
    set -l script $argv[2]
    set -l tag $argv[3]
    set -l spent (math (date +%s) - $T0)
    if test $spent -gt $WINDOW_S
        echo "SKIPPED $tag: $spent s into the window" >> $LOG
        set -a FAILED "$tag(skipped)"
        return 9
    end
    set -l rc 0
    if set -q DRY
        for f in (string split ' ' -- "$DRY_FAIL")
            if string match -q "$tag=*" -- $f
                set rc (string split '=' -- $f)[2]
            end
        end
        echo "would run (limit $limit s): $script $argv[3..-1] -> rc $rc" >> $LOG
    else
        env PART_LIMIT=$limit fish $script $argv[3..-1] > ~/flash-next-persistent/tmp/br.txt 2>&1
        set rc $status
        grep -E "==|segm|^layer|Error|WATCHDOG|^chip|  GO" ~/flash-next-persistent/tmp/br.txt | cut -c1-700 >> $LOG
        echo "-- $tag: rc $rc, "(math (date +%s) - $T0)" s into the window" >> $LOG
    end
    if test $rc -ne 0
        set -a FAILED "$tag(rc $rc)"
    end
    return $rc
end

# 1. first contact: two rows, two steps; if it hangs or is wrong, try the fallbacks (the NoC one, the matmul one, both)
set -l flags
set -l works 0
for try in "" "--no-caster" "--row-calls" "--no-caster --row-calls"
    set -l extra (string split -n ' ' -- $try)
    if part 90 $W/rows.fish first(string replace -a ' ' '' -- "$try") --pairs 2 --layers 2 --rows 2 --windows 17/30 --steps 2 --modes check $extra
        set flags $extra
        set works 1
        break
    end
end
if test $works -eq 1
    if test (count $flags) -eq 0
        echo "variant: as designed" >> $LOG
    else
        echo "variant: fallback $flags" >> $LOG
    end
    # 2. correctness first: 2, 3 and 5 rows, every step's checksum, windows that share many experts, few and none
    part 180 $W/rows.fish check --pairs 2 --layers 2 --rows 2,3,5 --steps 1,2,200 --modes check $flags
    # 3. both scopes on the gate's layers: each launch once with checksums and once for timing
    for p in 2 1
        for L in 2 12 47
            part 180 $W/rows.fish p$p-L$L --pairs $p --layers $L --rows 2,3,5 --steps 200 --modes check,time $flags
        end
    end
    # 4. what one call for all rows is worth, if it works
    if test (count $flags) -eq 0
        part 120 $W/rows.fish rowcalls --pairs 2 --layers 2 --rows 5 --steps 200 --modes time --row-calls
    end
else
    echo "no variant of the multi-row layer works; its other parts are left out" >> $LOG
end
# 5. today's 5-row form, traced, on the same 5-row windows; last, because it could not be dry-run off the chips
part 420 $W/chain.fish today-five --time-five 200 --layers 2,12,47
# 6. the one-row step must not have moved (50.0 and 63.5 us in the gate runs); its kernels are separate files
for p in 1 2
    part 120 $W/layer.fish one-row-p$p --pairs $p --layer 2 --rows 50/17 --steps 200
end
if test (count $FAILED) -eq 0
    echo "all parts passed" >> $LOG
else
    echo "not passed: $FAILED" >> $LOG
end
echo "end, "(math (date +%s) - $T0)" s" >> $LOG
