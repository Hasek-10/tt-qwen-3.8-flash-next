#!/usr/bin/env fish
# ON THE CHIPS (lane 0 runs it; production must be down): the GdnRowsHead block (gdn_route's head kernel, GDN_ROWS) against gdn_step run R times and against gdn_rows_scan.run, gdn_rows_probe.py.
# Modeled on $PD/tmp/gdn_probe2.fish and lane 1's lm_probe.fish.  usage: gdn_rows_probe.fish [CHECKOUT [SPLIT ...]]
# CHECKOUT (default: $R of $PD/env.fish) must hold the MTP5 files and have b1/proposals/gdn_route_rows.patch applied:
#   git -C CHECKOUT apply models/demos/blackhole/qwen38_flash_next/persistent/b1/proposals/gdn_route_rows.patch
# GDN_ROWS_PROBE_R (the rows, default 5) passes through.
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
set -l here $R/models/demos/blackhole/qwen38_flash_next/persistent
set -l script $here/b1/probes/gdn_rows_probe.py
test -f $script; or begin; echo "no $script: deploy the MTP5 files to $R first"; exit 2; end
grep -q "def gdn_rows_pieces" $here/gdn_route.py; or begin; echo "gdn_route_rows.patch is not applied in $R"; exit 2; end
cd $R
set -x R $R
set -x QWEN38_CACHE_ROOT $PD/chain-cache
set -x QWEN38_HARDWARE_MODE diagnostic_non_promoting
set -l out $PD/tmp/gdn_rows_probe.out
timeout --signal=TERM --kill-after=15 900 $PY -I $script $argv[2..-1] > $out 2>&1
set -l rc $status
echo "rc $rc (log $out)"
grep -E "GDNROWSPROBE|WATCHDOG|Traceback|RuntimeError|TT_FATAL|TT_THROW" $out | cut -c1-400 | head -60
grep -E "error:" $out | sed -E "s|.*/persistent/||" | sort | uniq -c | sort -rn | head -20
if test $rc -eq 3; or test $rc -eq 124; or test $rc -ge 128
    echo "timed out or watchdog: resetting the boards"
    board_reset
end
exit $rc
