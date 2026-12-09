#!/usr/bin/env bash
# Downloads pinned Ergo-UNCENSORED-JANGHT3.0 checkpoint, including tokenizer and bundled DSpark.
# Run separately on each host (or download once and sync over management LAN); no sudo, Docker, or remote writes.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -n "${HF_CLI:-}" ]]; then
  HF_BIN="${HF_CLI}"
elif [[ -x ./venv/bin/hf ]]; then
  HF_BIN="./venv/bin/hf"
elif command -v hf >/dev/null 2>&1; then
  HF_BIN="$(command -v hf)"
else
  echo 'Install huggingface_hub (hf CLI) or set HF_CLI first.' >&2
  exit 1
fi
export HF_BIN
python3 - "$@" <<'PY'
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, 'scripts')
from ergo_config import LOCK, ROOT, check_model, read_env

env = read_env()
pin = LOCK['model']
if env.get('MODEL_REPO') != pin['repository'] or env.get('MODEL_REVISION') != pin['revision']:
    raise SystemExit('MODEL_REPO / MODEL_REVISION must match patches/ergo/source-lock.json')
if len(sys.argv) > 2:
    raise SystemExit('Usage: fetch-model.sh [destination]')
destination = Path(sys.argv[1]) if len(sys.argv) == 2 else ROOT / env['MODEL_PATH']
destination.mkdir(parents=True, exist_ok=True)
if (destination / 'config.json').exists():
    if hashlib.sha256((destination / 'config.json').read_bytes()).hexdigest() != pin['config_sha256']:
        raise SystemExit('Destination contains a different model/config; choose an empty directory')
free = shutil.disk_usage(destination).free / 2**30
print(f'{pin["repository"]}@{pin["revision"]} -> {destination}', flush=True)
print(f'Checkpoint ~391 GiB; free={free:.1f} GiB. Existing downloads can resume.', flush=True)
subprocess.run(
    [
        os.environ['HF_BIN'],
        'download',
        pin['repository'],
        '--revision',
        pin['revision'],
        '--local-dir',
        str(destination),
        '--max-workers',
        os.environ.get('HF_MAX_WORKERS', '4'),
    ],
    check=True,
)
check_model(destination, check_shards=True, check_dspark=True)
print('135 shards, tokenizer, and bundled DSpark validated. Next: python3 scripts/prepare-ergo-tp4.py --pack <role>')
PY
