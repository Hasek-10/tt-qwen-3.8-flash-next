#!/usr/bin/env fish
# Stage 3's hub-block probe on the chips (lane 4 wrote it, lane 0 runs it; never run by lane 4).  Production must be down and the
# devices free.  Three decodes of one full.py command: today's hub kernels, the blocks built per variant, the blocks built with
# every variant; then each against today's, bit for bit (b1/probes/hub_probe.py).
# usage: hub_probe.fish TAG [full.py arguments]     default: the best build, 12 tokens, every layer's residual saved
# HUB_PROBE_R=<checkout>: run another checkout's code (e.g. $PD/wt/hubs before the branch is merged), else env.fish's clone.
source ~/flash-next-persistent/windows/common.fish
set -q PART_LIMIT; or set -g PART_LIMIT 1800
set -l tag $argv[1]
if test -z "$tag"
    echo "usage: hub_probe.fish TAG [full.py arguments]"; exit 2
end
set -l rest $argv[2..-1]
if test (count $rest) -eq 0
    set rest --path hybrid --tail --proj --outproj --fixed bf8 --qsa --fuse --fuse-gdn --fuse-gdn-hold reads --observe --allocated-context 262144 --tokens 12
end
if systemctl is-active -q $UNIT
    log "hub_probe: $UNIT is active; refusing"
    exit 2
end
set -l users (device_users)
if test -n "$users"
    log "hub_probe: device held by $users; refusing"
    exit 2
end
source $PD/env.fish
if set -q HUB_PROBE_R
    set -gx R $HUB_PROBE_R
    set -gx TT_METAL_HOME $R
    set -gx PYTHONPATH $R:$R/ttnn:$R/tools
end
set -l out $PD/runs/hubprobe-$tag-(date -u +%Y%m%dT%H%M%SZ)
mkdir -p $out
log "hub_probe: $R: $rest -> $out"
cd $R
set -x R $R
set -x QWEN38_CACHE_ROOT $PD/chain-cache
set -x QWEN38_CHECKPOINT /data/Qwen3.8-Flash-Next
set -x QWEN38_HARDWARE_MODE diagnostic_non_promoting
set -l probe $R/models/demos/blackhole/qwen38_flash_next/persistent/b1/probes/hub_probe.py
for mode in today blocks all
    timeout --signal=TERM --kill-after=15 $PART_LIMIT $PY $probe run $mode $out/$mode $rest > $out/$mode.log 2>&1
    set -l rc $status
    log "hub_probe: $mode rc $rc"
    grep -E "^HUBPROBE|^==|^token|Traceback|Error|error:" $out/$mode.log | cut -c1-400 | head -20
    if test $rc -eq 3; or test $rc -eq 124; or test $rc -eq 137; or test $rc -ge 128
        log "hub_probe: watchdog: rc $rc, resetting the boards"
        board_reset
        exit 3
    end
    if test $rc -ne 0; and test $rc -ne 4  # 4: full.py's own checks failed; the arrays are still saved
        log "hub_probe: $mode failed (rc $rc); stopping"
        exit 1
    end
end
set -l result 0
for mode in blocks all
    $PY $probe compare $out/today $out/$mode | tee $out/compare-$mode.txt
    test $pipestatus[1] -eq 0; or set result 4
end
ln -sfn $out $PD/runs/latest-hubprobe
exit $result
