#!/usr/bin/env fish
# CPU only, devices hidden: the tt/ oracle through all 48 layers on the captured prompt.
source (dirname (status filename))/../env.fish
cd $R
nice -n 19 ionice -c3 $PD/bin/nodev $PY -m models.demos.blackhole.qwen38_flash_next.persistent.oracle_full --out $PD/captures-full > $PD/logs/oracle-full.log 2>&1
echo "rc $status" >> $PD/logs/oracle-full.log
