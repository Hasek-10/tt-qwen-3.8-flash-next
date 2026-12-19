#!/usr/bin/env fish
# Program B (the one-pair kernels launched once a layer) on the chips, alone or inside today's layers; production must be
# down.  With run.fish's watchdog.  usage: oneshot.fish TAG [oneshot.py arguments...]
source (dirname (status filename))/common.fish
set -q PART_LIMIT; or set -g PART_LIMIT 1800
set -l tag $argv[1]
set -l rest $argv[2..-1]
if systemctl is-active -q $UNIT
    log "oneshot: $UNIT is active; refusing"
    exit 2
end
set -l users (device_users)
if test -n "$users"
    log "oneshot: device held by $users; refusing"
    exit 2
end
source $PD/env.fish
set -l out $PD/runs/oneshot-$tag-(date -u +%Y%m%dT%H%M%SZ)
mkdir -p $out
log "oneshot: $rest -> $out"
cd $R
set -x QWEN38_CACHE_ROOT $PD/chain-cache
set -x QWEN38_CHECKPOINT /data/Qwen3.8-Flash-Next
set -x QWEN38_HARDWARE_MODE diagnostic_non_promoting
if string match -q 'watch*' $tag
    set -x TT_METAL_WATCHER 2
    set -x TT_METAL_WATCHER_NOINLINE 1
end
timeout --signal=TERM --kill-after=15 $PART_LIMIT $PY -m models.demos.blackhole.qwen38_flash_next.persistent.oneshot --out $out $rest > $out/bench.log 2>&1
set -l rc $status
log "oneshot: rc $rc"
ln -sfn $out $PD/runs/latest
if string match -q 'watch*' $tag
    cp $R/generated/watcher/watcher.log $out/ 2>/dev/null
end
grep -E "^==|skip|^   seg|WATCHDOG|Traceback|Error|error:" $out/bench.log | cut -c1-600
if test $rc -eq 3; or test $rc -eq 124; or test $rc -eq 137; or test $rc -ge 128
    log "oneshot: watchdog: rc $rc, resetting the boards"
    board_reset
end
exit $rc
