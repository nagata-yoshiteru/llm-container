#!/usr/bin/env bash
# Restrict outbound packets from the Ergo container UID to:
#   1. loopback (127.0.0.1 IPC / internal ergofront / healthcheck)
#   2. direct-cable RoCEv2 optical ring interfaces (ROCE_IF_NAME)
#   3. ESTABLISHED/RELATED replies to inbound API requests (e.g. :8910 responses)
# All unsolicited outbound connections (new TCP/UDP, DNS, ICMP) are dropped and counted.
#
# Usage:
#   ./scripts/egress-firewall.sh render   # Print nftables ruleset (no sudo)
#   sudo ./scripts/egress-firewall.sh apply   # Apply ruleset + fix state dir ownership
#   sudo ./scripts/egress-firewall.sh status  # Show active rules and drop counters
#   sudo ./scripts/egress-firewall.sh remove  # Remove table inet llm_ergo_egress
set -euo pipefail
cd "$(dirname "$0")/.."

CMD="${1:-}"
if [[ -z "${CMD}" ]]; then
  echo "Usage: $0 {render|apply|status|remove}" >&2
  exit 2
fi

render_nft() {
  python3 - <<'PY'
import re
import sys
sys.path.insert(0, 'scripts')
from ergo_config import read_env

env = read_env()
uid = int(env.get('ERGO_UID', '61234'))
if not 1000 <= uid <= 65533:
    raise SystemExit(f'ERGO_UID must be a dedicated non-root UID in 1000..65533, got {uid}')
ifaces = [x.strip() for x in env.get('ROCE_IF_NAME', '').split(',') if x.strip()]
if len(ifaces) != 4 or any(not re.fullmatch(r'[A-Za-z0-9_.-]+', i) for i in ifaces):
    raise SystemExit('ROCE_IF_NAME must list 4 valid network interface names')
iface_set = ', '.join(f'"{i}"' for i in ifaces)

print(f'''# Managed by scripts/egress-firewall.sh (Ergo container egress isolation)
table inet llm_ergo_egress
flush table inet llm_ergo_egress

table inet llm_ergo_egress {{
    chain output {{
        type filter hook output priority filter; policy accept;

        # Only restrict sockets owned by the dedicated Ergo container UID.
        meta skuid != {uid} accept

        # Allow loopback (rank0 IPC, internal ergofront, local healthcheck).
        oifname "lo" accept

        # Allow direct-cable RoCEv2 ring ports (point-to-point L2 only).
        oifname {{ {iface_set} }} accept

        # Allow replies to inbound API connections only (no new outbound connections).
        ct state established,related accept

        # Drop and count all unsolicited outbound packets (TCP SYN, DNS, UDP, ICMP, etc.).
        counter drop
    }}
}}''')
PY
}

read_uid_gid() {
  python3 - <<'PY'
import sys
sys.path.insert(0, 'scripts')
from ergo_config import read_env

env = read_env()
uid = int(env.get('ERGO_UID', '61234'))
gid = int(env.get('ERGO_GID', str(uid)))
if not (1000 <= uid <= 65533 and 1000 <= gid <= 65533):
    raise SystemExit('ERGO_UID / ERGO_GID must be in 1000..65533')
print(f'{uid}:{gid}')
PY
}

case "${CMD}" in
  render)
    render_nft
    ;;
  apply)
    [[ "${EUID}" -eq 0 ]] || { echo "Run with sudo: sudo $0 apply" >&2; exit 1; }
    command -v nft >/dev/null || { echo "nft (nftables) is not installed." >&2; exit 1; }
    UG="$(read_uid_gid)"
    mkdir -p .cache/ergo-tp4/runtime/state/logs .cache/ergo-tp4/runtime/state/run .cache/ergo-tp4/runtime/state/spill
    chown -R "${UG}" .cache/ergo-tp4/runtime/state
    render_nft | nft -f -
    echo "Applied table inet llm_ergo_egress and set .cache/ergo-tp4/runtime/state ownership to ${UG}."
    nft list table inet llm_ergo_egress
    ;;
  status)
    [[ "${EUID}" -eq 0 ]] || { echo "Run with sudo: sudo $0 status" >&2; exit 1; }
    nft list table inet llm_ergo_egress
    ;;
  remove)
    [[ "${EUID}" -eq 0 ]] || { echo "Run with sudo: sudo $0 remove" >&2; exit 1; }
    nft delete table inet llm_ergo_egress 2>/dev/null || true
    echo "Removed table inet llm_ergo_egress."
    ;;
  *)
    echo "Unknown command: ${CMD}. Usage: $0 {render|apply|status|remove}" >&2
    exit 2
    ;;
esac
