#!/usr/bin/env fish
# One timed warm start of the chat server: launch, wait for READY, stop, record the phase timings.
#
# Usage (from the repository root, with the systemd service stopped):
#   time_warm_start.fish LABEL [--cold] [-- extra server flags]
# Environment (all optional):
#   Q38_CACHE_ROOT   default /data/qwen38-cache
#   Q38_CHECKPOINT   default /data/Qwen3.8-Flash-Next
#   Q38_TIMING_DIR   default $Q38_CACHE_ROOT/load-timing
#   Q38_ACCEPTANCE   1 adds --acceptance --require-json-96 (the startup replays, about 38 s); off by default, as
#                    in docs/QUIETBOX2.md
#   TT_PARALLEL_LOAD, TT_PARALLEL_LOAD_WORKERS, TT_PARALLEL_LOAD_LOOKAHEAD, TT_PARALLEL_LOAD_PREFETCH_BYTES pass through.
# --cold drops the Linux page cache first (asks for sudo), so the disk is measured rather than RAM.
# Before each start, reset_if_needed.py resets the boards only when the last run did not stop cleanly
# (Q38_RESET=auto, the default; always = every start, the old behaviour; never, or Q38_NO_RESET=1). A start
# that skipped the reset and then fails before READY is retried once after a reset.
# Before that it refuses while another process has a chip open (chips_free.py; Q38_NO_CHIP_CHECK=1 skips it).

argparse cold -- $argv; or exit 2
if test (count $argv) -lt 1
    echo "usage: time_warm_start.fish LABEL [--cold] [-- extra server flags]" >&2
    exit 2
end
set -l label $argv[1]
set -l extra $argv[2..-1]
test "$extra[1]" = --; and set extra $extra[2..-1]

set -q Q38_CACHE_ROOT; or set -l Q38_CACHE_ROOT /data/qwen38-cache
set -q Q38_CHECKPOINT; or set -l Q38_CHECKPOINT /data/Qwen3.8-Flash-Next
set -q Q38_TIMING_DIR; or set -l Q38_TIMING_DIR $Q38_CACHE_ROOT/load-timing
mkdir -p $Q38_TIMING_DIR
set -l out $Q38_TIMING_DIR/$label.json
set -lx TT_PARALLEL_LOAD_REPORT $Q38_TIMING_DIR/$label.parallel-load.jsonl
rm -f $TT_PARALLEL_LOAD_REPORT

set -l launcher models/demos/blackhole/qwen38_flash_next/tools/run_qwen38_chat_server.sh
test -x $launcher; or begin
    echo "run this from the repository root ($launcher not found)" >&2
    exit 2
end

# Refuse while anything else holds a chip: chips_free.py takes and drops an exclusive trylock on each device, which
# also sees holders a /proc scan cannot (root, containers). Older copies of these tools have no chips_free.py; the
# check is then skipped with a warning. Q38_NO_CHIP_CHECK=1 skips it.
if not set -q Q38_NO_CHIP_CHECK
    set -l chips_free (dirname (status filename))/chips_free.py
    if test -f $chips_free
        python3 -I $chips_free; or begin
            echo "[$label] a Tenstorrent device is in use or unavailable; stop its process first (Q38_NO_CHIP_CHECK=1 skips this check)" >&2
            exit 1
        end
    else
        echo "[$label] warning: $chips_free not found; starting without the chip check" >&2
    end
end

if set -q _flag_cold
    echo "dropping the page cache (sudo)"
    sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'; or exit 1
end

# Reset the boards only when the last run did not stop cleanly (tools/reset_if_needed.py; docs/QUIETBOX2.md): a
# reset costs about 43 s, most of it Ethernet link retraining, and a SIGTERM-stopped server leaves the boards ready.
# The reset is not timed. Older tool copies without the helper reset every time, as before.
set -l reset_helper (dirname (status filename))/../reset_if_needed.py
set -l reset_mode auto
set -q Q38_RESET; and set reset_mode $Q38_RESET
set -q Q38_NO_RESET; and set reset_mode never
set -l reset_decision reset
if test -f $reset_helper
    python3 -I $reset_helper --cache-root $Q38_CACHE_ROOT --mode $reset_mode --log $Q38_TIMING_DIR/$label.reset.log \
        --decision-file $Q38_TIMING_DIR/$label.reset-decision; or begin
        echo "[$label] the board reset failed or a server is still running; see $Q38_TIMING_DIR/$label.reset.log" >&2
        exit 1
    end
    set reset_decision (cat $Q38_TIMING_DIR/$label.reset-decision)
else if test $reset_mode != never
    set -l smi (command -s tt-smi; or path filter -x ~/.tenstorrent-venv/bin/tt-smi)
    if test -z "$smi[1]"
        echo "tt-smi not found; set Q38_RESET=never to start without a board reset" >&2
        exit 1
    end
    echo "[$label] resetting the boards ($smi[1] -r)"
    $smi[1] -r >>$Q38_TIMING_DIR/$label.reset.log 2>&1; or begin
        echo "tt-smi -r failed; see $Q38_TIMING_DIR/$label.reset.log" >&2
        exit 1
    end
else
    set reset_decision skip
end

# The flags of docs/QUIETBOX2.md, on a private port so a client never reaches this run.
set -l acceptance
test "$Q38_ACCEPTANCE" = 1; and set acceptance --acceptance --require-json-96
set -l flags --profile qb2 --host 127.0.0.1 --port 8011 --allocated-context 65536 \
    --mtp 4 --lanes 6 --prefill-slab 2048 --lanes-prefix-reuse --lanes-conversations 20 \
    --checkpoint $Q38_CHECKPOINT --cache-root $Q38_CACHE_ROOT $acceptance $extra

set -l log $Q38_TIMING_DIR/$label.log
echo "[$label] TT_PARALLEL_LOAD="(set -q TT_PARALLEL_LOAD; and echo $TT_PARALLEL_LOAD; or echo "1 (default)")" log: $log"

# In auto mode, a start that skipped the reset gets one retry after a reset if it fails before READY (a device left
# dirty by something that wrote no run record). Only the successful attempt is timed. Q38_RESET=never never resets.
set -l attempts 1
test "$reset_decision" = skip; and test $reset_mode = auto; and test -f $reset_helper; and set attempts 2
set -l started
set -l ready_at
set -l run_dir
set -l ready 0
for attempt in (seq $attempts)
    set started (date +%s.%N)
    $launcher $flags >$log 2>&1 &
    set -l pid $last_pid

    # The launcher execs the server, so the run directory carries this pid.
    set run_dir
    set ready 0
    for i in (seq 3600)
        if not kill -0 $pid 2>/dev/null
            break
        end
        set run_dir (path filter -d $Q38_CACHE_ROOT/runs/q38-chat-server-*-$pid)[1]
        if test -n "$run_dir"; and test -e $run_dir/READY
            set ready 1
            break
        end
        sleep 1
    end
    set ready_at (date +%s.%N)

    kill -TERM $pid 2>/dev/null
    while kill -0 $pid 2>/dev/null
        sleep 1
    end

    test $ready -eq 1; and break
    if test $attempt -lt $attempts
        echo "[$label] the start failed before READY without a board reset; resetting and retrying once" >&2
        tail -5 $log >&2
        mv $log $log.no-reset-attempt
        rm -f $TT_PARALLEL_LOAD_REPORT
        python3 -I $reset_helper --cache-root $Q38_CACHE_ROOT --mode always --log $Q38_TIMING_DIR/$label.reset.log; or begin
            echo "[$label] the retry's board reset failed; see $Q38_TIMING_DIR/$label.reset.log" >&2
            exit 1
        end
        echo retried >$Q38_TIMING_DIR/$label.reset-decision
    end
end

if test $ready -ne 1
    echo "[$label] the server stopped or timed out before READY; see $log" >&2
    tail -20 $log >&2
    exit 1
end

python3 (dirname (status filename))/summarize.py record $label $started $ready_at $run_dir $TT_PARALLEL_LOAD_REPORT $out
