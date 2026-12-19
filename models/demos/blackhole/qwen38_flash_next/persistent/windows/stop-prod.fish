#!/usr/bin/env fish
# Snapshot qwen38-server-256k (unit, drop-ins, environment, start timestamp, command line, fingerprint, repo HEAD) into
# ~/flash-next-persistent/prod-snapshot/prod-before.*, then stop it.  Run only after main has been told.
source (dirname (status filename))/common.fish
if not systemctl is-active -q $UNIT
    log "stop-prod: $UNIT is already "(systemctl is-active $UNIT)"; snapshot kept as it was"
    exit 1
end
if test -e $SNAP/prod-before.unit
    mv $SNAP $SNAP.(date -u +%Y%m%dT%H%M%SZ)
end
snapshot_prod before
log "stop-prod: snapshot in $SNAP (MainPID "(cat $SNAP/prod-before.pid)", "(cat $SNAP/prod-before.state | string join ' ')", fingerprint "(python3 -c "import json; print(json.load(open('$SNAP/prod-before.health.json')).get('system_fingerprint'))" 2>&1)")"
date +%s > $SNAP/prod-stop.epoch
set -l t0 (date +%s)
sudo -n systemctl stop $UNIT
log "stop-prod: $UNIT "(systemctl is-active $UNIT)" after "(math (date +%s) - $t0)" s"
sleep 2
set -l users (device_users)
if test -n "$users"
    log "stop-prod: device still held by: $users"
    exit 2
end
log "stop-prod: no process holds /dev/tenstorrent"
