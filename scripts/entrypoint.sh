#!/usr/bin/env bash
# Validate settings, packed shard, and RoCEv2 GID, generate fleet.conf, then launch Ergo runtime.
set -euo pipefail

# Prefix all stdout/stderr lines with UTC ISO-8601 timestamps (YYYY-MM-DDTHH:MM:SS.mmmZ).
if [[ "${ERGO_LOG_TIMESTAMPS:-1}" != "0" ]]; then
  exec > >(python3 -S -u -c '
import datetime, signal, sys
signal.signal(signal.SIGTERM, signal.SIG_IGN)
signal.signal(signal.SIGINT, signal.SIG_IGN)
out = sys.stdout.buffer
for line in sys.stdin.buffer:
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z "
    out.write(ts.encode("ascii") + line)
    out.flush()
') 2>&1
fi

STATE_PATH="${STATE_PATH:-/state}"
PACKED_DIR="${PACKED_DIR:-/packed}"
IPC_PORT="${IPC_PORT:-18700}"
HOST_PORT="${HOST_PORT:-8910}"
ERGOFRONT_PORT="${ERGOFRONT_PORT:-8911}"
KV_PAGES="${KV_PAGES:-12288}"
PREFILL_CHUNK="${PREFILL_CHUNK:-8192}"
MAX_CONC="${MAX_CONC:-3}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-524288}"
USE_DSPARK="${USE_DSPARK:-1}"
FLEET_CONF="${STATE_PATH}/fleet.conf"

mkdir -p -m 755 "${STATE_PATH}/logs" "${STATE_PATH}/run" "${STATE_PATH}/spill"

ROCE_GID_INDEX="$(python3 -S /opt/llm/ergo_config.py --write-fleet "${FLEET_CONF}")"
echo "Ergo-UNCENSORED-JANGHT3.0: rank=${NODE_RANK}/${NNODES}, RoCEv2 GID=${ROCE_GID_INDEX}, kv_pages=${KV_PAGES}, dspark=${USE_DSPARK}"

RANK_ARGS=(
  --weights "${PACKED_DIR}/rank${NODE_RANK}.e3w"
  --fleet "${FLEET_CONF}"
  --rank "${NODE_RANK}"
  --mode serve
  --port "${IPC_PORT}"
  --prefill-chunk "${PREFILL_CHUNK}"
  --kv-pages "${KV_PAGES}"
)
if [[ "${USE_DSPARK}" == "0" ]]; then
  RANK_ARGS+=(--no-dspark)
fi

if [[ "${NODE_RANK}" != "0" ]]; then
  exec /opt/ergo/bin/ergo_rank "${RANK_ARGS[@]}"
fi

wait_for_port() {
  local port="$1"
  local pid="$2"
  python3 -S - "${port}" "${pid}" <<'PY'
import os
from pathlib import Path
import sys
import time

port_hex = f'{int(sys.argv[1]):04X}'
pid = int(sys.argv[2])


def listening():
    for table in ('/proc/net/tcp', '/proc/net/tcp6'):
        path = Path(table)
        if not path.exists():
            continue
        for line in path.read_text().splitlines()[1:]:
            fields = line.split()
            if len(fields) >= 4 and fields[3] == '0A' and fields[1].endswith(':' + port_hex):
                return True
    return False


while True:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        sys.exit(1)
    if listening():
        sys.exit(0)
    time.sleep(0.5)
PY
}

RANK_PID=""
FRONT_PID=""
PROXY_PID=""
stop_children() {
  [[ -n "${PROXY_PID}" ]] && kill -TERM "${PROXY_PID}" 2>/dev/null || true
  [[ -n "${FRONT_PID}" ]] && kill -TERM "${FRONT_PID}" 2>/dev/null || true
  [[ -n "${RANK_PID}" ]] && kill -TERM "${RANK_PID}" 2>/dev/null || true
  [[ -n "${PROXY_PID}" ]] && wait "${PROXY_PID}" 2>/dev/null || true
  [[ -n "${FRONT_PID}" ]] && wait "${FRONT_PID}" 2>/dev/null || true
  [[ -n "${RANK_PID}" ]] && wait "${RANK_PID}" 2>/dev/null || true
}
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  stop_children
  exit "${rc}"
}
trap cleanup INT TERM

/opt/ergo/bin/ergo_rank "${RANK_ARGS[@]}" &
RANK_PID=$!

echo "Waiting for rank0 IPC server on 127.0.0.1:${IPC_PORT} ..."
wait_for_port "${IPC_PORT}" "${RANK_PID}"

FRONT_ARGS=(
  --tokenizer "${MODEL_PATH}/tokenizer.json"
  --engine "127.0.0.1:${IPC_PORT}"
  --bind "127.0.0.1:${ERGOFRONT_PORT}"
  --model-name "${SERVED_MODEL_NAME}"
  --max-conc "${MAX_CONC}"
)
if [[ -n "${ERGO_API_KEY:-}" ]]; then
  FRONT_ARGS+=(--api-key "${ERGO_API_KEY}")
fi
if [[ "${USE_DSPARK}" == "0" ]]; then
  FRONT_ARGS+=(--no-dspark)
fi

echo "Starting internal ergofront on 127.0.0.1:${ERGOFRONT_PORT} (model=${SERVED_MODEL_NAME}, max_conc=${MAX_CONC})"
/opt/ergo/bin/ergofront "${FRONT_ARGS[@]}" &
FRONT_PID=$!
wait_for_port "${ERGOFRONT_PORT}" "${FRONT_PID}"

KV_POOL_TOKENS=$((KV_PAGES * 64))
if (( MAX_MODEL_LEN > KV_POOL_TOKENS )); then
  MAX_MODEL_LEN="${KV_POOL_TOKENS}"
fi
STATUS_LOG_INTERVAL="${STATUS_LOG_INTERVAL:-30}"
THINKING_COALESCE_CHARS="${THINKING_COALESCE_CHARS:-512}"
THINKING_COALESCE_SECONDS="${THINKING_COALESCE_SECONDS:-5}"
echo "Starting Anthropic Messages proxy on 0.0.0.0:${HOST_PORT} -> 127.0.0.1:${ERGOFRONT_PORT} (max_model_len=${MAX_MODEL_LEN}, status_interval=${STATUS_LOG_INTERVAL}s, thinking_coalesce=${THINKING_COALESCE_CHARS}ch/${THINKING_COALESCE_SECONDS}s)"
python3 -u /opt/llm/ergo_anthropic_proxy.py \
  --bind-host 0.0.0.0 \
  --bind-port "${HOST_PORT}" \
  --upstream-host 127.0.0.1 \
  --upstream-port "${ERGOFRONT_PORT}" \
  --model-name "${SERVED_MODEL_NAME}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-conc "${MAX_CONC}" \
  --status-interval "${STATUS_LOG_INTERVAL}" \
  --thinking-coalesce-chars "${THINKING_COALESCE_CHARS}" \
  --thinking-coalesce-seconds "${THINKING_COALESCE_SECONDS}" &
PROXY_PID=$!

set +e
wait -n "${RANK_PID}" "${FRONT_PID}" "${PROXY_PID}"
EXIT_CODE=$?
set -e
trap - INT TERM
stop_children
exit "${EXIT_CODE}"
