#!/usr/bin/env bash
# Read-only Ergo TP=4 checks; never invokes Docker or sudo.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 scripts/preflight-ergo.py "$@"
