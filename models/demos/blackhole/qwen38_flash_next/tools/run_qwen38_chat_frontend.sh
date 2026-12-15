#!/usr/bin/env bash
# The two-process lanes server's HTTP front end (tools/qwen38_chat_frontend.py) against a running device daemon
# (run_qwen38_chat_server.sh ... --lanes B --device-socket PATH).  It opens no device: the template and tokenizer, the
# OpenAI-compatible API, the lane scheduler over the daemon's socket; it restarts in seconds (docs/QUIETBOX2.md).
#
#   run_qwen38_chat_frontend.sh --device-socket PATH --checkpoint DIR --cache-root DIR
#       [--host H] [--port P] [--allow-lan] [--request-deadline-seconds S] [--connect-timeout-seconds S] [--python PY]
#
# The run directory is CACHE_ROOT/runs/q38-chat-frontend-UTC-PID (READY, STOPPED, result.json, requests.jsonl); the
# daemon's runs keep their q38-chat-server-* names, which tools/reset_if_needed.py reads.
set -euo pipefail
readonly HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
readonly MODEL_DIR="$(cd -- "$HERE/.." && pwd -P)"
readonly REPO_ROOT="$(cd -- "$MODEL_DIR/../../../.." && pwd -P)"
readonly FRONTEND="$HERE/qwen38_chat_frontend.py"
die() { printf 'run_qwen38_chat_frontend: %s\n' "$*" >&2; exit 2; }
usage() { sed -n '2,/^[^#]/s/^# \{0,1\}//p' "$0" >&2; exit 2; }
device_socket= checkpoint= cache_root= host=127.0.0.1 port=8000 allow_lan= deadline= connect_timeout= python=
while [[ $# -gt 0 ]]; do
    case "$1" in
        --device-socket) device_socket=${2-}; shift 2 ;;
        --checkpoint) checkpoint=${2-}; shift 2 ;;
        --cache-root) cache_root=${2-}; shift 2 ;;
        --host) host=${2-}; shift 2 ;;
        --port) port=${2-}; shift 2 ;;
        --allow-lan) allow_lan=1; shift ;;
        --request-deadline-seconds) deadline=${2-}; shift 2 ;;
        --connect-timeout-seconds) connect_timeout=${2-}; shift 2 ;;
        --python) python=${2-}; shift 2 ;;
        -h|--help) usage ;;
        *) die "unknown argument $1 (see --help)" ;;
    esac
done
[[ -n "$device_socket" && -n "$checkpoint" && -n "$cache_root" ]] || usage
[[ -d "$checkpoint" ]] || die "--checkpoint $checkpoint is not a directory"
for name in device_socket checkpoint cache_root python; do
    [[ -z "${!name}" || "${!name}" == /* ]] || printf -v "$name" '%s/%s' "$PWD" "${!name}"
done
cd "$REPO_ROOT"  # the real ttnn package first, as the server's launcher
python=${python:-$REPO_ROOT/python_env/bin/python}
[[ -x "$python" ]] || die "no python at $python: build this checkout (create_venv.sh) or pass --python"
run_dir="$cache_root/runs/q38-chat-frontend-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$run_dir/tmp"
export TT_METAL_HOME="$REPO_ROOT"
export TMPDIR="$run_dir/tmp"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
args=(--device-socket "$device_socket" --checkpoint "$checkpoint" --evidence "$run_dir" --host "$host" --port "$port")
[[ -z "$allow_lan" ]] || args+=(--allow-lan)
[[ -z "$deadline" ]] || args+=(--request-deadline-seconds "$deadline")
[[ -z "$connect_timeout" ]] || args+=(--connect-timeout-seconds "$connect_timeout")
printf 'run_qwen38_chat_frontend: checkout %s head %s; device socket %s; run %s\n' "$REPO_ROOT" \
    "$(git -C "$REPO_ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)" "$device_socket" "$run_dir" >&2
exec "$python" "$FRONTEND" "${args[@]}"
