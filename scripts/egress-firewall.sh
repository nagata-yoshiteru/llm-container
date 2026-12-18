#!/usr/bin/env bash
# Restrict outbound packets from the DeepSeek 1214 container UID to:
#   1. loopback (127.0.0.1 healthcheck / optional local vision encoder)
#   2. direct-cable RoCEv2 optical ring interfaces (ROCE_IF_NAME)
#   3. ESTABLISHED/RELATED replies to inbound API requests (e.g. :8910 responses on LAN/Tailscale)
# All unsolicited outbound connections (new TCP/UDP, DNS, ICMP) are dropped and counted.
#
# Usage:
#   ./scripts/egress-firewall.sh render   # Print nftables ruleset (no sudo)
#   sudo ./scripts/egress-firewall.sh apply   # Apply ruleset + fix runtime/packed permissions
#   sudo ./scripts/egress-firewall.sh status  # Show active rules and drop counters
#   sudo ./scripts/egress-firewall.sh remove  # Remove table inet llm_ds1214_egress
set -euo pipefail
cd "$(dirname "$0")/.."

CMD="${1:-}"
if [[ -z "${CMD}" ]]; then
  echo "Usage: $0 {render|apply|status|remove}" >&2
  exit 2
fi

render_nft() {
  python3 - <<'PY'
import os
import re
import sys
sys.path.insert(0, 'scripts')
from pathlib import Path
from deepseek41_config import read_env

env_path = Path('.env') if Path('.env').exists() else Path('.env.example')
env = read_env(env_path)
uid = int(env.get('DS_UID', '61234') or '61234')
if not 1000 <= uid <= 65533:
    raise SystemExit(f'DS_UID must be a dedicated non-root UID in 1000..65533, got {uid}')
ifaces = [x.strip() for x in env.get('ROCE_IF_NAME', '').split(',') if x.strip()]
if len(ifaces) != 4 or any(not re.fullmatch(r'[A-Za-z0-9_.-]+', i) for i in ifaces):
    raise SystemExit('ROCE_IF_NAME must list 4 valid network interface names')
iface_set = ', '.join(f'"{i}"' for i in ifaces)

print(f'''# Managed by scripts/egress-firewall.sh (DeepSeek 1214 container egress isolation)
table inet llm_ds1214_egress
flush table inet llm_ds1214_egress

table inet llm_ds1214_egress {{
    chain output {{
        type filter hook output priority filter; policy accept;

        # Only restrict sockets owned by the dedicated DeepSeek container UID.
        meta skuid != {uid} accept

        # Allow loopback (local healthcheck, optional head-local vision encoder).
        oifname "lo" accept

        # Allow direct-cable RoCEv2 ring ports (point-to-point L2 RDMA + ring bootstrap TCP).
        oifname {{ {iface_set} }} accept

        # Allow replies to inbound API connections only (no new outbound connections).
        ct state established,related accept

        # Drop and count all unsolicited outbound packets (TCP SYN, DNS, UDP, ICMP, etc.).
        counter drop
    }}
}}''')
PY
}

read_uid_gid_and_packed() {
  python3 - <<'PY'
import sys
sys.path.insert(0, 'scripts')
from pathlib import Path
from deepseek41_config import read_env

env = read_env(Path('.env'))
uid = int(env.get('DS_UID', '61234') or '61234')
gid = int(env.get('DS_GID', str(uid)) or str(uid))
if not (1000 <= uid <= 65533 and 1000 <= gid <= 65533):
    raise SystemExit('DS_UID / DS_GID must be in 1000..65533')
packed = env.get('PACKED_PATH', '').strip()
print(f'{uid}:{gid}\t{packed}')
PY
}

case "${CMD}" in
  render)
    render_nft
    ;;
  apply)
    [[ "${EUID}" -eq 0 ]] || { echo "Run with sudo: sudo $0 apply" >&2; exit 1; }
    command -v nft >/dev/null || { echo "nft (nftables) is not installed." >&2; exit 1; }
    IFS=$'\t' read -r UG PACKED_DIR < <(read_uid_gid_and_packed)
    mkdir -p .cache/ds1214-tp4/runtime/spill
    chown -R "${UG}" .cache/ds1214-tp4/runtime
    chmod a+rx scripts/entrypoint.sh
    chmod a+r scripts/deepseek41_config.py
    if [[ -n "${PACKED_DIR}" && -d "${PACKED_DIR}" ]]; then
      chmod a+rX "${PACKED_DIR}"
      chmod a+r "${PACKED_DIR}"/* 2>/dev/null || true
    fi
    render_nft | nft -f -
    echo "Applied table inet llm_ds1214_egress and prepared runtime (${UG}) + read permissions."
    nft list table inet llm_ds1214_egress
    ;;
  status)
    [[ "${EUID}" -eq 0 ]] || { echo "Run with sudo: sudo $0 status" >&2; exit 1; }
    nft list table inet llm_ds1214_egress
    ;;
  remove)
    [[ "${EUID}" -eq 0 ]] || { echo "Run with sudo: sudo $0 remove" >&2; exit 1; }
    nft delete table inet llm_ds1214_egress 2>/dev/null || true
    echo "Removed table inet llm_ds1214_egress."
    ;;
  *)
    echo "Unknown command: ${CMD}. Usage: $0 {render|apply|status|remove}" >&2
    exit 2
    ;;
esac
