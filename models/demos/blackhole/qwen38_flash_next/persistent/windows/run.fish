#!/usr/bin/env fish
# One on-chip window: run a bench sweep on the chips (production must be down), with the watchdog:
#   in-process: a step not acked in --step-timeout s -> abort word; a program still running -> exit 3
#   here:       exit 3, a hard timeout (124/137) or a crash -> board reset (tt-smi -r)
# usage: run.fish SWEEP [ONLY_LABELS] [LIMIT_S]
source (dirname (status filename))/common.fish
set -l sweep $argv[1]
set -l only ""
if test (count $argv) -ge 2
    set only $argv[2]
end
set -l limit 3600
if test (count $argv) -ge 3
    set limit $argv[3]
end
if systemctl is-active -q $UNIT
    log "run: $UNIT is active; refusing (stop-prod.fish first)"
    exit 2
end
set -l users (device_users)
if test -n "$users"
    log "run: device held by $users; refusing"
    exit 2
end
source $PD/env.fish
set -l stamp (date -u +%Y%m%dT%H%M%SZ)
set -l out $PD/runs/$sweep-$stamp
mkdir -p $out
log "run: $sweep only='$only' -> $out (limit $limit s)"
cd $R
set -l args --sweep $sweep --out $out
if test -n "$only"
    set args $args --only $only
end
timeout --signal=TERM --kill-after=30 $limit $PY -m models.demos.blackhole.qwen38_flash_next.persistent.bench $args > $out/bench.log 2>&1
set -l rc $status
log "run: bench rc $rc"
if test $rc -ne 0
    grep -v -i "nanobind\|leaked\|skipped remainder" $out/bench.log | tail -40 > $out/bench.tail
    if test $rc -eq 3; or test $rc -eq 124; or test $rc -eq 137; or test $rc -ge 128
        log "run: watchdog: rc $rc, resetting the boards"
        board_reset
    end
end
ln -sfn $out $PD/runs/latest
exit $rc
