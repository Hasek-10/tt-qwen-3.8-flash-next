#!/usr/bin/env fish
# Table of every timed start in Q38_TIMING_DIR (default /data/qwen38-cache/load-timing).
set -q Q38_TIMING_DIR; or set -l Q38_TIMING_DIR /data/qwen38-cache/load-timing
python3 (dirname (status filename))/summarize.py table $Q38_TIMING_DIR
