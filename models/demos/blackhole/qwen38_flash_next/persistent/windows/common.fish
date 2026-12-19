# Shared by the spike's window scripts (sourced).  Production unit handling reuses ~/flash-next-profile/run.fish's
# snapshot / wait_ready / verify logic; the unit, its drop-ins, flags and environment are never edited.
set -g PD /home/ttuser/flash-next-persistent
set -g UNIT qwen38-server-256k
set -g SNAP $PD/prod-snapshot
set -g WLOG $PD/logs/windows.log
set -g REQ /home/ttuser/flash-next-profile/req-check.json

function log
    set -l line (date -u +%FT%TZ)" $argv"
    echo $line >> $WLOG
    echo $line
end

function health_field --argument-names port field
    curl -s -m 5 127.0.0.1:$port/health | python3 -c "import json,sys; print(json.load(sys.stdin).get('$field'))" 2>/dev/null
end

function wait_ready --argument-names port unit limit
    set -l t0 (date +%s)
    while test (math (date +%s) - $t0) -lt $limit
        if test "$(health_field $port status)" = ready
            return 0
        end
        if not systemctl is-active -q $unit
            log "wait_ready: $unit is "(systemctl is-active $unit)
            return 1
        end
        sleep 5
    end
    log "wait_ready: no READY on $port after $limit s"
    return 1
end

# run.fish's snapshot_prod, into $SNAP/prod-<tag>.*
function snapshot_prod --argument-names tag
    mkdir -p $SNAP
    set -l pid (systemctl show $UNIT -p MainPID --value)
    echo $pid > $SNAP/prod-$tag.pid
    systemctl cat $UNIT > $SNAP/prod-$tag.unit 2>&1
    systemctl show $UNIT -p Environment -p DropInPaths >> $SNAP/prod-$tag.unit
    systemctl show $UNIT -p ExecMainStartTimestamp -p ActiveState > $SNAP/prod-$tag.state
    if test "$pid" != 0
        tr '\0' '\n' < /proc/$pid/cmdline > $SNAP/prod-$tag.cmdline
        tr '\0' '\n' < /proc/$pid/environ | grep -E '^(QWEN38_|TT_METAL_|TTNN_|TRACY_)' | grep -v '^TT_METAL_LOGS_PATH=' | sort > $SNAP/prod-$tag.environ
    end
    curl -s -m 5 127.0.0.1:8002/health > $SNAP/prod-$tag.health.json
    ls /run/systemd/system/$UNIT.service.d > $SNAP/prod-$tag.runtime-dropins 2>&1
    git -C /data/flash-next rev-parse HEAD > $SNAP/prod-$tag.head
    git -C /data/flash-next status --porcelain > $SNAP/prod-$tag.porcelain
end

# Board reset (all PCIe boards): the watchdog's recovery and the restore's first step.  About 43 s on this box.
function board_reset
    log "board reset: tt-smi -r"
    set -l t0 (date +%s)
    /home/ttuser/.tenstorrent-venv/bin/tt-smi -r > $PD/logs/tt-smi-reset-(date -u +%Y%m%dT%H%M%SZ).log 2>&1
    set -l rc $status
    log "board reset: rc $rc in "(math (date +%s) - $t0)" s"
    return $rc
end

function device_users
    # processes holding a Tenstorrent device node, other than ourselves
    sudo -n fuser /dev/tenstorrent/* 2>/dev/null | string trim
end
