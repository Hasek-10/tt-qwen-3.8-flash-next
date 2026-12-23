#!/usr/bin/env bash
# Start the persistent decode's test build of the chat server (persistent/SERVING.md): production's own server,
# tools/qwen38_chat_server.py, with --persistent-decode, on 127.0.0.1:8012, with 32,768 tokens of allocated context
# and a cache root of its own.  It is a test build beside production, never in its place: it refuses to start while
# production's unit is active or while any process holds a Tenstorrent device.
#
#   persistent/serving/run_test_server.sh [--dry-run] [launcher options]
#
#   --dry-run               run the checks, print the launcher command it would start, and stop
#   launcher options        passed on to tools/run_qwen38_chat_server.sh after this script's own, e.g. --sampling is
#                           the launcher's default and is turned off here: pass --with-sampling to keep it;
#                           --acceptance replays the shipped greedy records before READY; --serve-seconds N stops
#                           the server after N seconds
#
# Environment (each has the default of this machine's layout):
#   QWEN38_TEST_CACHE_ROOT  the test build's cache root (~/flash-next-persistent/serve-cache): converted weights,
#                           the BF4 expert cache, the model I/O cache, the JIT cache, the launches' scratch files,
#                           the run directories
#   QWEN38_TEST_BF4_CACHE   an existing BF4 expert cache directory to link as the cache root's caches/bf4-experts
#                           when it has none.  The build never reads the experts, but the builder verifies that the
#                           cache is complete, and an empty one is filled on the first start: 49 layers converted
#                           on the chips.  Unset: the cache root's own.
#   QWEN38_CHECKPOINT       the checkpoint directory (/data/Qwen3.8-Flash-Next; the launches read the same one)
#   QWEN38_TEST_PYTHON      the interpreter (/data/flash-next/python_env/bin/python, read only)
#   QWEN38_TEST_UNITS       the systemd units that must not be active ("qwen38-server-256k qwen38-server")
#   QWEN38_PERSISTENT_PROBE 0 skips the probe step before the launches' weights load (default: on)
#
# Run it from the checkout that holds the build (the launcher admits only a ttnn built in its own checkout).  It
# resets no board and starts or stops no unit.  A start that fails after the mesh opened leaves the boards as the
# failure left them: whether they need a reset is the operator's decision (the run directory's result.json says how
# the run ended; tools/reset_if_needed.py is what production's unit runs before a start).
set -euo pipefail

readonly HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
readonly MODEL_DIR="$(cd -- "$HERE/../.." && pwd -P)"
readonly REPO_ROOT="$(cd -- "$MODEL_DIR/../../../.." && pwd -P)"
readonly LAUNCHER="$MODEL_DIR/tools/run_qwen38_chat_server.sh"
readonly HOST=127.0.0.1 PORT=8012 ALLOCATED_CONTEXT=32768

die() { printf 'run_test_server: %s\n' "$*" >&2; exit 2; }
note() { printf 'run_test_server: %s\n' "$*" >&2; }

dry_run= sampling=--no-sampling
passed=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) dry_run=1; shift ;;
        --with-sampling) sampling=; shift ;;
        -h|--help) sed -n '2,/^[^#]/s/^# \{0,1\}//p' "$0" >&2; exit 2 ;;
        # what this script decides is not the caller's to change: another port or context is another build
        --host|--port|--allocated-context|--profile|--checkpoint|--cache-root|--python|--persistent-decode)
            die "$1 is set by this script (the test build is $HOST:$PORT, $ALLOCATED_CONTEXT tokens, --persistent-decode)" ;;
        *) passed+=("$1"); shift ;;
    esac
done

cache_root=${QWEN38_TEST_CACHE_ROOT:-$HOME/flash-next-persistent/serve-cache}
checkpoint=${QWEN38_CHECKPOINT:-/data/Qwen3.8-Flash-Next}
python=${QWEN38_TEST_PYTHON:-/data/flash-next/python_env/bin/python}
units=${QWEN38_TEST_UNITS:-qwen38-server-256k qwen38-server}
device_glob=${QWEN38_TEST_DEVICE_GLOB:-/dev/tenstorrent/*}

[[ -x "$LAUNCHER" ]] || die "no launcher at $LAUNCHER"
[[ -d "$checkpoint" ]] || die "the checkpoint $checkpoint is not a directory (QWEN38_CHECKPOINT)"
[[ -x "$python" ]] || die "no interpreter at $python (QWEN38_TEST_PYTHON)"
case "$cache_root" in /data/qwen38-cache|/data/qwen38-cache/*) die "the cache root $cache_root is production's" ;; esac

# -- production must not be running: its unit holds the four chips, and two servers on them corrupt both ---------------
for unit in $units; do
    state=$(systemctl is-active "$unit" 2>/dev/null || true)
    case "$state" in
        active|activating|reloading|deactivating)
            die "the unit $unit is $state: it holds the chips.  The test build starts only when production is down; this script stops no unit." ;;
    esac
done

# -- no other process may hold a Tenstorrent device ---------------------------------------------------------------------
# A process holds a device through an open descriptor on its node.  /proc shows this user's processes (production's
# unit and the harness both run as this user); with passwordless sudo, fuser shows every user's.
holders=()
shopt -s nullglob
for descriptor in /proc/[0-9]*/fd/*; do
    target=$(readlink -- "$descriptor" 2>/dev/null) || continue
    # shellcheck disable=SC2254  # the glob is meant to match
    case "$target" in
        $device_glob)
            pid=${descriptor#/proc/}; pid=${pid%%/*}
            [[ "$pid" == "$$" ]] || holders+=("$pid") ;;
    esac
done
if command -v fuser >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
    for node in $device_glob; do
        for pid in $(sudo -n fuser "$node" 2>/dev/null | tr -cs '0-9' ' '); do holders+=("$pid"); done
    done
fi
shopt -u nullglob
if [[ ${#holders[@]} -gt 0 ]]; then
    unique=$(printf '%s\n' "${holders[@]}" | sort -un | tr '\n' ' ')
    described=
    for pid in $unique; do described+=" $pid ($(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | cut -c1-80))"; done
    die "a process holds a Tenstorrent device:$described.  The test build needs the four chips to itself."
fi

# -- the cache root ---------------------------------------------------------------------------------------------------
mkdir -p "$cache_root/caches"
bf4="$cache_root/caches/bf4-experts"
if [[ ! -e "$bf4" && -n "${QWEN38_TEST_BF4_CACHE:-}" ]]; then
    [[ -d "$QWEN38_TEST_BF4_CACHE" ]] || die "QWEN38_TEST_BF4_CACHE=$QWEN38_TEST_BF4_CACHE is not a directory"
    case "$(readlink -f -- "$QWEN38_TEST_BF4_CACHE")" in /data/qwen38-cache/*) die "QWEN38_TEST_BF4_CACHE is production's cache: the build writes its verification ledger there" ;; esac
    ln -s -- "$(readlink -f -- "$QWEN38_TEST_BF4_CACHE")" "$bf4"
    note "linked the BF4 expert cache $QWEN38_TEST_BF4_CACHE"
fi
if [[ ! -e "$bf4" ]] || [[ -z "$(find -L "$bf4" -mindepth 2 -maxdepth 2 -name manifest.json -print -quit 2>/dev/null)" && -z "$(find -L "$bf4" -maxdepth 1 -name manifest.json -print -quit 2>/dev/null)" ]]; then
    note "the BF4 expert cache under $bf4 is empty: this start converts the 49 expert layers on the chips before the model builds (QWEN38_TEST_BF4_CACHE links an existing cache instead)"
fi

# -- the environment the launcher inherits ------------------------------------------------------------------------------
# The interpreter is production's, read only; this checkout's ttnn and tools come first on its path (the launcher puts
# the repository root before them).  Nothing of a lane's or the harness's environment may leak in: a mock cluster
# description would open no chip, and another TT_METAL_HOME is refused by the launcher.
unset TT_METAL_MOCK_CLUSTER_DESC_PATH TT_MESH_GRAPH_DESC_PATH TT_METAL_CACHE TT_VISIBLE_DEVICES QWEN38_CACHE_LABEL QWEN38_CACHE_ROOT
export TT_METAL_HOME="$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/ttnn:$REPO_ROOT/tools"
export TTNN_CONFIG_OVERRIDES="{\"cache_path\": \"$cache_root/ttnn-cache\", \"tmp_dir\": \"$cache_root/ttnn-tmp\", \"model_cache_path\": \"$cache_root/ttnn-cache/models\"}"
# the launches' weight conversion writes its temporary files here (persistent/bench.py; /tmp without it)
mkdir -p "$cache_root/scratch"
export PD_SCRATCH="$cache_root/scratch"
# the validated build's fused-kernel switch (persistent/README.md, "Running it")
export QWEN38_FUSED=final_mixer
export QWEN38_CHECKPOINT="$checkpoint"

command=("$LAUNCHER" --profile qb2 --host "$HOST" --port "$PORT" --allocated-context "$ALLOCATED_CONTEXT" --persistent-decode
         --checkpoint "$checkpoint" --cache-root "$cache_root" --python "$python")
[[ -z "$sampling" ]] || command+=("$sampling")
command+=("${passed[@]}")

note "checkout $REPO_ROOT, cache root $cache_root, QWEN38_FUSED=$QWEN38_FUSED"
if [[ -n "$dry_run" ]]; then
    printf '%q ' "${command[@]}"; printf '\n'
    exit 0
fi
exec "${command[@]}"
