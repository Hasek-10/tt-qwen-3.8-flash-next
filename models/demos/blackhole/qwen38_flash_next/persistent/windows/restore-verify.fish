#!/usr/bin/env fish
# Restore production after the spike and verify it: board reset (the chips ran another runtime), start the UNCHANGED
# unit, wait for READY, re-snapshot, and compare with the snapshot taken before the stop: unit file + drop-ins +
# Environment, the process environment, the command line (run directory aside), the fingerprint, the repo HEAD and a
# clean tree; then one chat request.  Prints PASS or FAIL lines; exit 0 only if all pass.
source (dirname (status filename))/common.fish
if not test -e $SNAP/prod-before.unit
    log "restore: no snapshot at $SNAP; refusing"
    exit 2
end
if systemctl is-active -q $UNIT
    log "restore: $UNIT is already active"
else
    set -l users (device_users)
    if test -n "$users"
        log "restore: device held by $users; stop those first"
        exit 2
    end
    board_reset; or log "restore: board reset failed; starting anyway (the unit's ExecStartPre may reset again)"
    log "restore: starting $UNIT"
    set -l t0 (date +%s)
    sudo -n systemctl start $UNIT
    if not wait_ready 8002 $UNIT 1500
        sudo -n journalctl -u $UNIT --no-pager -n 200 -o short-iso > $SNAP/prod-restart-fail.journal 2>&1
        log "FAIL restore: $UNIT did not reach READY (journal tail in $SNAP/prod-restart-fail.journal)"
        exit 1
    end
    set -l t1 (date +%s)
    log "restore: $UNIT READY "(math $t1 - $t0)" s after start; down "(math $t1 - (cat $SNAP/prod-stop.epoch))" s in all"
end
snapshot_prod after
set -l fails 0
diff $SNAP/prod-before.unit $SNAP/prod-after.unit > $SNAP/prod-unit.diff
if test $status -eq 0; log "PASS unit file, drop-ins, Environment identical"; else; log "FAIL unit differs ($SNAP/prod-unit.diff)"; set fails (math $fails + 1); end
diff $SNAP/prod-before.environ $SNAP/prod-after.environ > $SNAP/prod-environ.diff
if test $status -eq 0; log "PASS process environment identical"; else; log "FAIL environment differs ($SNAP/prod-environ.diff)"; set fails (math $fails + 1); end
grep -v -E '^(/data/qwen38-cache/runs|--phase-log|--evidence)' $SNAP/prod-before.cmdline | grep -v 'q38-chat-server' > $SNAP/b.cmd
grep -v -E '^(/data/qwen38-cache/runs|--phase-log|--evidence)' $SNAP/prod-after.cmdline | grep -v 'q38-chat-server' > $SNAP/a.cmd
diff $SNAP/b.cmd $SNAP/a.cmd > $SNAP/prod-cmdline.diff
if test $status -eq 0; log "PASS command line identical (run directory aside)"; else; log "FAIL command line differs ($SNAP/prod-cmdline.diff)"; set fails (math $fails + 1); end
set -l fb (python3 -c "import json; print(json.load(open('$SNAP/prod-before.health.json')).get('system_fingerprint'))" 2>&1)
set -l fa (python3 -c "import json; print(json.load(open('$SNAP/prod-after.health.json')).get('system_fingerprint'))" 2>&1)
if test "$fb" = "$fa"; log "PASS fingerprint $fa"; else; log "FAIL fingerprint before $fb after $fa"; set fails (math $fails + 1); end
if test (cat $SNAP/prod-before.head) = (cat $SNAP/prod-after.head); and test (count (cat $SNAP/prod-after.porcelain)) -eq 0
    log "PASS /data/flash-next HEAD "(cat $SNAP/prod-after.head)" and a clean tree"
else
    log "FAIL /data/flash-next HEAD or tree changed"
    set fails (math $fails + 1)
end
set -l t0 (date +%s.%N)
curl -s -m 300 -H 'Content-Type: application/json' -d @$REQ 127.0.0.1:8002/v1/chat/completions > $SNAP/prod-check.json
set -l answer (python3 -c "import json; d=json.load(open('$SNAP/prod-check.json')); c=d['choices'][0]; print(repr(c['message'].get('content')), c.get('finish_reason'))" 2>&1)
if string match -q -i "*ready*" -- $answer
    log "PASS check request ("(math (date +%s.%N) - $t0)" s): $answer"
else
    log "FAIL check request: $answer"
    set fails (math $fails + 1)
end
log "restore: MainPID "(cat $SNAP/prod-after.pid)", "(cat $SNAP/prod-after.state | string join ' ')
if test $fails -eq 0
    log "restore: ALL PASS"
    exit 0
end
log "restore: $fails check(s) failed"
exit 1
