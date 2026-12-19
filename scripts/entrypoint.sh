#!/usr/bin/env bash
set -euo pipefail
cfg=/opt/llm/deepseek41_config.py
rank=${NODE_RANK:?Set NODE_RANK to 0, 1, 2 or 3}
[[ $rank =~ ^[0-3]$ ]] || exit 2
if [[ ${1:-} == pack ]]; then
    python3 -BS "$cfg" pack
    out=/packed/rank$rank.dsw
    if [[ -e $out || -e /packed/provenance-r$rank.json ]]; then
        python3 -BS "$cfg" verify
        echo "Rank $rank already packed"
        exit 0
    fi
    python3 -BS /opt/mia/make_hashmap_stdlib.py /checkpoint /packed/engram_hashmap.bin
    cp /checkpoint/tokenizer.json /packed/tokenizer.json
    dsw_convert --ckpt /checkpoint --rank "$rank" --out "$out.tmp"
    dsw_verify --ckpt /checkpoint --file "$out.tmp" --threads 4
    engram_pack /checkpoint /packed "$rank"
    dsw_load "$out.tmp" --verify-crc --rank "$rank"
    mv "$out.tmp" "$out"
    python3 -BS "$cfg" receipt
    exit 0
fi

python3 -BS "$cfg"
mkdir -p /state/spill
# Use the same flag generator as start-switchless.sh. Compose owns rank lifecycle.
source /opt/mia/scripts/common.sh
FABRIC_MODE=ring
DERISKED=1
MODEL_NAME=$SERVED_MODEL_NAME
CHECKPOINT_DIR=/packed
WEIGHTS_SUBDIR=packed
FLEET_FILE=/tmp/fleet.conf
PORT=$HOST_PORT
LISTEN_ADDRS="127.0.0.1 $HEAD_NODE_IP"
CF_MLP_FILE=/opt/mia/cfmlp_cml.bin
# Keep the host daemon, its key and remote vision out of the rank containers.
ATTIC=0
VISION_HOST=
VISION_PORT=18950
MAX_TOKENS=32768  # Preserve the v1.2 per-request cap.
AUTO_DOWNLOAD=0
load_config
build_service_env
read -r -a engine_args <<< "$DSGB10_ENGINE_ARGS"
read -r -a front_args <<< "$DSGB10_FRONT_ARGS"
sock=/tmp/dsgb10.sock
engine=(dsgb10_rank --fleet "$FLEET" --rank "$rank" --mode serve --socket "$sock"
        --disk-tag ds1214 --keep-gib 4 "${engine_args[@]}")
if [[ $rank != 0 ]]; then
    exec "${engine[@]}"
fi
if [[ -n ${DS_API_KEY:-} ]]; then
    (umask 077; printf '%s\n' "$DS_API_KEY" >/tmp/ds-api-key)
    front_args+=(--api-key-file /tmp/ds-api-key)
    unset DS_API_KEY
fi
addresses=$(python3 -BS "$cfg" listen-addrs)
[[ -n $addresses ]] || { echo "No API listen addresses" >&2; exit 1; }
listen_args=()
while IFS= read -r addr; do
    [[ -n $addr ]] && listen_args+=(--listen "$addr")
done <<< "$addresses"
echo "dsfront listening on: ${listen_args[*]}"
"${engine[@]}" &
engine_pid=$!
dsfront serve --engine-socket "$sock" "${listen_args[@]}" \
    --table-file /state/front.table "${front_args[@]}" &
front_pid=$!
stop_children() {
    kill -TERM "$front_pid" "$engine_pid" 2>/dev/null || true
    wait || true
}
trap stop_children EXIT
trap 'exit 0' TERM INT
wait -n "$engine_pid" "$front_pid"
