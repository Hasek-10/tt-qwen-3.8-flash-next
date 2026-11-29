#!/usr/bin/env bash
# Run the chat server, and once more after a board reset when a start whose reset was skipped fails before READY.
#
#   reset_retry.sh RUN_DIR CACHE_ROOT COMMAND [ARGS...]
#
# run_qwen38_chat_server.sh execs this (keeping its pid, which names RUN_DIR) when QWEN38_LAUNCHER_RESET_RETRY=1.  The
# unit's ExecStartPre runs tools/reset_if_needed.py with --decision-file CACHE_ROOT/runs/.reset-decision (or
# QWEN38_RESET_DECISION_FILE); a decision written in the last QWEN38_RESET_DECISION_MAX_AGE seconds (default 600) is
# this start's.  When it is "skip" and COMMAND exits non-zero with no READY in RUN_DIR and no stop was asked for, the
# boards reset now (reset_if_needed.py --mode always; QWEN38_RESET_SMI names tt-smi) and COMMAND runs once more in a new
# run directory: the start a skipped reset could not open (2026-11-29, twice in about 20 such starts: device 1's power
# state could not be set, then "NOC0 is hung") costs the reset, not RestartSec on top.  Anything else exits with
# COMMAND's status.  SIGTERM and SIGINT are forwarded to COMMAND as SIGTERM (a non-interactive shell starts a background
# command with SIGINT ignored; the server stops the same way on either).  Run the unit with KillMode=mixed so systemd's
# SIGTERM reaches only this process and the server sees it once.
set -u

if [[ $# -lt 3 ]]; then
    echo "usage: reset_retry.sh RUN_DIR CACHE_ROOT COMMAND [ARGS...]" >&2
    exit 2
fi
run_dir=$1
cache_root=$2
shift 2
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
decision_file=${QWEN38_RESET_DECISION_FILE:-$cache_root/runs/.reset-decision}
max_age=${QWEN38_RESET_DECISION_MAX_AGE:-600}

# This start's reset decision, read before the server can write anything.
decision=
if [[ -f "$decision_file" ]]; then
    age=$(( $(date +%s) - $(stat -c %Y "$decision_file") ))
    if (( age >= 0 && age <= max_age )); then
        decision=$(tr -d '[:space:]' <"$decision_file")
    fi
fi

child=
stopping=
forward() {
    stopping=1
    [[ -z "$child" ]] || kill -s "$1" "$child" 2>/dev/null
}
trap 'forward TERM' TERM INT

run_once() {
    "$@" &
    child=$!
    local status
    while :; do
        wait "$child"
        status=$?
        kill -0 "$child" 2>/dev/null || break # a trapped signal ends wait early: wait again until the child is gone
    done
    child=
    return "$status"
}

run_once "$@"
status=$?
if [[ "$status" == 0 || -n "$stopping" || -e "$run_dir/READY" || "$decision" != skip ]]; then
    exit "$status"
fi

echo "reset_retry: the start failed before READY (exit $status) after a skipped reset; resetting the boards and" \
    "starting once more" >&2
# --exited-pid: the failed start's run directory is named for this process, which is alive (and names the server in
# its arguments) but whose server child has exited.
reset_args=(--cache-root "$cache_root" --mode always --log "$run_dir/reset-retry.log" --exited-pid "$$")
[[ -z "${QWEN38_RESET_SMI:-}" ]] || reset_args+=(--smi "$QWEN38_RESET_SMI")
if ! python3 -I "$here/reset_if_needed.py" "${reset_args[@]}"; then
    echo "reset_retry: the board reset failed; see $run_dir/reset-retry.log" >&2
    exit "$status"
fi
[[ -z "$stopping" ]] || exit "$status"

# A new run directory (same name pattern, a new UTC stamp, this pid), so the failed start's records stay as they are.
base=$(basename -- "$run_dir")
next="$(dirname -- "$run_dir")/${base%-*-*}-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$next/tmp"
export TT_METAL_LOGS_PATH="$next/metal-logs" TMPDIR="$next/tmp"
args=()
for arg in "$@"; do
    case "$arg" in
        "$run_dir") args+=("$next") ;;
        "$run_dir"/*) args+=("$next${arg#"$run_dir"}") ;;
        *) args+=("$arg") ;;
    esac
done
echo "reset_retry: run $next" >&2
run_once "${args[@]}"
exit $?
