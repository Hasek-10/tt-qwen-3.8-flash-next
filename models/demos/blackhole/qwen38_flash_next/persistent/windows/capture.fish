#!/usr/bin/env fish
# CPU only, devices hidden: capture real residual rows with the tt/ oracle.  usage: capture.fish LAYERS
source (dirname (status filename))/../env.fish
cd $R
$PD/bin/nodev $PY -m models.demos.blackhole.qwen38_flash_next.persistent.capture --layers $argv[1] --out $PD/captures-attn > $PD/logs/capture.log 2>&1
echo "rc $status" >> $PD/logs/capture.log
