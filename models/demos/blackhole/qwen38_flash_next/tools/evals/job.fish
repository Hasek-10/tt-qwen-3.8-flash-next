#!/usr/bin/env fish
# The QuietBox 2 eval run (spec: "Flash-Next QuietBox 2 eval run spec (2026-12-15)").
#
#   job.fish phase1     items 1-6 on the running qwen38-server-256k (127.0.0.1:8002), no restart
#   job.fish phase1-aligned   item 1's sizes 8k/32k/128k again, 24 tokens longer (the prompt's tail inside the slabs)
#   job.fish lanes-up   record the 256k server's state, stop it, start the six-lane 64k config as a transient unit
#                       (qwen38-evals-lanes, 127.0.0.1:8010, the README's flags), wait for ready
#   job.fish phase2     items 7-9 on the lanes server; AIME and GPQA stop launching at the downtime cap
#   job.fish restore    stop the lanes unit, start qwen38-server-256k, wait for ready, compare with the recorded state
#   job.fish summary    write summary.md
#
# Results go to the directory this file sits in (raw/, logs/, summary.md).  The harness is the committed tools/evals.

set -g D (realpath (status dirname))
set -g E /data/flash-next/models/demos/blackhole/qwen38_flash_next/tools/evals
set -g PY /data/flash-next/python_env/bin/python
set -g BPY $D/venv-bfcl/bin/python
set -g URL256 http://127.0.0.1:8002
set -g URLLANES http://127.0.0.1:8010
set -g CAP_SECONDS 21600     # 6 h of downtime, counted from the 256k server's stop
set -g RESTORE_MARGIN 1800   # stop starting work this long before the cap: the restore and its start fit in it
set -g RUN /data/flash-next/models/demos/blackhole/qwen38_flash_next/tools/run_qwen38_chat_server.sh

function log
    echo (date -u +%FT%TZ) $argv | tee -a $D/logs/job.log
end

function start_power --argument-names name
    $PY -I $E/power.py --out $D/raw/power-$name.jsonl &
    set -g POWER_PID $last_pid
    log "power sampler $name pid $POWER_PID"
end

function stop_power
    kill -TERM $POWER_PID 2>/dev/null
    wait $POWER_PID 2>/dev/null
    log "power sampler stopped"
end

function wait_ready --argument-names url limit
    for i in (seq (math $limit / 5))
        if curl -s -m 5 $url/health | $PY -I -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("status") == "ready" else 1)' 2>/dev/null
            return 0
        end
        sleep 5
    end
    return 1
end

function record_state --argument-names tag
    set -l pid (systemctl show -p MainPID --value qwen38-server-256k)
    begin
        echo "unit: "(systemctl is-active qwen38-server-256k)" "(systemctl is-enabled qwen38-server-256k)
        echo "pid: $pid"
        echo "fragment sha256: "(sudo sha256sum /etc/systemd/system/qwen38-server-256k.service /etc/systemd/system/qwen38-server-256k.service.d/translated.conf | string join ' ')
        systemctl show qwen38-server-256k -p ExecStart -p Environment -p User -p WorkingDirectory -p LimitMEMLOCK
        if test "$pid" != 0
            echo "cmdline: "(tr '\0' ' ' < /proc/$pid/cmdline)
            echo "environ sha256: "(sudo cat /proc/$pid/environ | sha256sum | string split ' ')[1]
            echo "environ names: "(sudo cat /proc/$pid/environ | tr '\0' '\n' | string replace -r '=.*' '' | sort | string join ' ')
        end
        echo "repo HEAD: "(git -C /data/flash-next rev-parse HEAD)" branch "(git -C /data/flash-next branch --show-current)
    end > $D/logs/256k-$tag.txt
    curl -s -m 10 $URL256/health > $D/logs/256k-health-$tag.json
    log "recorded 256k state ($tag)"
end

switch $argv[1]
    case phase1
        mkdir -p $D/raw $D/logs
        log "phase1 start"
        curl -s -m 10 $URL256/health > $D/logs/health-phase1-before.json
        start_power phase1
        $PY -I $E/decode_ctx.py --url $URL256 --out-dir $D --power-phases; or log "decode_ctx exit $status"
        $PY -I $E/needle.py --url $URL256 --out-dir $D; or log "needle exit $status"
        $PY -I $E/speed_bench.py --url $URL256 --out-dir $D --data $D/data; or log "speed_bench exit $status"
        $BPY -I $E/bfcl_ast.py --url $URL256 --out-dir $D; or log "bfcl exit $status"
        $PY -I $E/json_schema.py --url $URL256 --out-dir $D; or log "json_schema exit $status"
        stop_power
        curl -s -m 10 $URL256/health > $D/logs/health-phase1-after.json
        log "phase1 done"

    case phase1-aligned
        log "phase1-aligned start"
        $PY -I $E/decode_ctx.py --url $URL256 --out-dir $D --sizes 8k,32k,128k --reps 1 --sampled '' \
            --offset 24 --phase decode_ctx_aligned; or log "decode_ctx aligned exit $status"
        log "phase1-aligned done"

    case lanes-up
        record_state before
        set -l now (date +%s)
        echo $now > $D/logs/downtime-start
        log "stopping qwen38-server-256k (downtime starts "(date -u -d @$now +%FT%TZ)")"
        sudo systemctl stop qwen38-server-256k; or begin; log "stop failed"; exit 1; end
        /usr/bin/python3 -I /data/flash-next/models/demos/blackhole/qwen38_flash_next/tools/reset_if_needed.py \
            --cache-root /data/qwen38-cache --smi /home/ttuser/.tenstorrent-venv/bin/tt-smi 2>&1 | tee -a $D/logs/job.log
        log "starting the six-lane 64k config as qwen38-evals-lanes on 127.0.0.1:8010"
        sudo systemd-run --unit=qwen38-evals-lanes --collect --description="Flash-Next eval run: six lanes, 64k (transient)" \
            -p User=ttuser -p WorkingDirectory=/data/flash-next -p LimitMEMLOCK=infinity -p TimeoutStopSec=180 \
            -p Environment=TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=103079215104 \
            $RUN --profile qb2 --host 127.0.0.1 --port 8010 --allocated-context 65536 --mtp 4 --lanes 6 \
            --prefill-slab 2048 --lanes-prefix-reuse --lanes-conversations 20 \
            --checkpoint /data/Qwen3.8-Flash-Next --cache-root /data/qwen38-cache
        if wait_ready $URLLANES 900
            curl -s -m 10 $URLLANES/health > $D/logs/lanes-health-ready.json
            log "lanes server ready"
        else
            log "lanes server not ready after 900 s"
            exit 1
        end

    case phase2
        set -l deadline (math (cat $D/logs/downtime-start) + $CAP_SECONDS - $RESTORE_MARGIN)
        log "phase2 start; work deadline "(date -u -d @$deadline +%FT%TZ)
        start_power phase2
        $PY -I $E/concurrency.py --url $URLLANES --out-dir $D; or log "concurrency exit $status"
        $PY -I $E/aime.py --url $URLLANES --out-dir $D --data $D/data/aime_2025.parquet --deadline $deadline; or log "aime exit $status"
        $PY -I $E/gpqa.py --url $URLLANES --out-dir $D --deadline $deadline; or log "gpqa exit $status"
        stop_power
        curl -s -m 10 $URLLANES/health > $D/logs/lanes-health-after.json
        log "phase2 done"

    case restore
        log "stopping qwen38-evals-lanes"
        sudo systemctl stop qwen38-evals-lanes
        log "starting qwen38-server-256k"
        sudo systemctl start qwen38-server-256k
        if wait_ready $URL256 1200
            set -l now (date +%s)
            log "qwen38-server-256k ready; downtime "(math --scale=0 "($now - "(cat $D/logs/downtime-start)") / 60")" min"
            record_state after
            for key in "fragment sha256" ExecStart Environment User WorkingDirectory LimitMEMLOCK cmdline "environ sha256" "environ names"
                set -l a (string match -r "^$key.*" < $D/logs/256k-before.txt | string replace -r ' pid=[0-9]+' '' | string replace -r 'start_time=\[[^]]*\]' '' | string replace -r 'stop_time=\[[^]]*\]' '' | string replace -r 'code=\S+ status=\S+' '')
                set -l b (string match -r "^$key.*" < $D/logs/256k-after.txt | string replace -r ' pid=[0-9]+' '' | string replace -r 'start_time=\[[^]]*\]' '' | string replace -r 'stop_time=\[[^]]*\]' '' | string replace -r 'code=\S+ status=\S+' '')
                if test "$a" = "$b"
                    log "restore check: $key identical"
                else
                    log "restore check: $key DIFFERS"
                end
            end
        else
            log "qwen38-server-256k not ready after 1200 s"
            exit 1
        end

    case summary
        $PY -I $E/summarize.py --out-dir $D

    case '*'
        echo "usage: job.fish phase1|phase1-aligned|lanes-up|phase2|restore|summary"
        exit 2
end
