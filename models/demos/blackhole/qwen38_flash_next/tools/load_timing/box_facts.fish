#!/usr/bin/env fish
# What bounds a weight load on this box: cores, free memory (page cache room) and the disk the caches live on.
# Usage: box_facts.fish [CACHE_ROOT]   (default /data/qwen38-cache)
set -l cache_root (test (count $argv) -gt 0; and echo $argv[1]; or echo /data/qwen38-cache)
echo "== commit"; git log -1 --oneline
echo "== cores"; nproc
echo "== memory (GiB)"; free -g
set -l source (df --output=source $cache_root | tail -1)
echo "== cache disk: $source"; df -h $cache_root
lsblk -o NAME,MODEL,SIZE,ROTA,TRAN,MOUNTPOINT (string replace -r 'p?[0-9]+$' '' -- $source) 2>/dev/null; or lsblk
echo "== cache sizes"; du -sh $cache_root/caches/* 2>/dev/null
