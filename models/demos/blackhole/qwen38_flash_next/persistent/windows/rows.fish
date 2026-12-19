#!/usr/bin/env fish
# The multi-row layer on the chips (production must be down), with the watchdog of layer.fish and a hard limit.
# Exit: 0 right, 4 finished with a wrong result, 3 hung (boards reset), other: crashed.  usage: rows.fish TAG [rows.py arguments...]
source (dirname (status filename))/common.fish
set -q PART_LIMIT; or set -g PART_LIMIT 300
set -l tag $argv[1]
set -l rest $argv[2..-1]
if systemctl is-active -q $UNIT
    log "rows: $UNIT is active; refusing (stop-prod.fish first)"
    exit 2
end
set -l users (device_users)
if test -n "$users"
    log "rows: device held by $users; refusing"
    exit 2
end
source $PD/env.fish
set -l out $PD/runs/rows-$tag-(date -u +%Y%m%dT%H%M%SZ)
mkdir -p $out
log "rows: $rest -> $out (limit $PART_LIMIT s)"
cd $R
timeout --signal=TERM --kill-after=15 $PART_LIMIT $PY -m models.demos.blackhole.qwen38_flash_next.persistent.rows --out $out $rest > $out/bench.log 2>&1
set -l rc $status
log "rows: rc $rc"
grep -E "^==|^   seg|^layer|WATCHDOG|^chip|^  GO|Error|error:" $out/bench.log | cut -c1-700
if test $rc -eq 3; or test $rc -eq 124; or test $rc -eq 137; or test $rc -ge 128
    log "rows: watchdog: rc $rc, resetting the boards"
    board_reset
end
exit $rc
