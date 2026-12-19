#!/usr/bin/env fish
# ON THE CHIPS (lane 0 runs it; production must be down): the lm_head op against today's LM head, lm_probe.py.  Modeled on
# $PD/tmp/gdn_probe2.fish.  usage: lm_probe.fish [CHECKOUT]   (default: $R of $PD/env.fish, the main clone, once these files
# are deployed there; or a checkout that holds them, e.g. $PD/wt/lm-head).  LM_PROBE_* variables pass through (lm_probe.py).
source ~/flash-next-persistent/windows/common.fish
if systemctl is-active -q $UNIT
    echo "server active; refusing"; exit 2
end
set -l users (device_users)
if test -n "$users"
    echo "device held by $users; refusing"; exit 2
end
source $PD/env.fish
if test (count $argv) -ge 1
    set -gx R (realpath $argv[1])
    set -gx TT_METAL_HOME $R
    set -gx PYTHONPATH $R:$R/ttnn:$R/tools
end
set -l script $R/models/demos/blackhole/qwen38_flash_next/persistent/b1/probes/lm_probe.py
test -f $script; or begin; echo "no $script: deploy the lm_head files to $R first"; exit 2; end
cd $R
set -x R $R
set -x QWEN38_CACHE_ROOT $PD/chain-cache
set -x QWEN38_CHECKPOINT /data/Qwen3.8-Flash-Next
set -x QWEN38_HARDWARE_MODE diagnostic_non_promoting
set -l out $PD/tmp/lm_probe.out
timeout --signal=TERM --kill-after=15 900 $PY -I $script > $out 2>&1
set -l rc $status
echo "rc $rc (log $out)"
grep -E "LMPROBE|WATCHDOG|Traceback|RuntimeError|TT_FATAL|TT_THROW" $out | cut -c1-400 | head -60
grep -E "error:" $out | sed -E "s|.*/persistent/||" | sort | uniq -c | sort -rn | head -20
if test $rc -eq 3; or test $rc -eq 124; or test $rc -ge 128
    echo "timed out or watchdog: resetting the boards"
    board_reset
end
exit $rc
