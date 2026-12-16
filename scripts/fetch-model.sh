#!/usr/bin/env bash
# Downloads pinned native checkpoint, including Engram and DSpark weights.
# Run separately on each host; no sudo, Docker, conversion or remote writes.
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v hf >/dev/null && [[ -x venv/bin/hf ]]; then
    export PATH="$PWD/venv/bin:$PATH"
fi
command -v hf >/dev/null || { echo 'Install huggingface_hub (hf CLI) first.' >&2; exit 1; }
python3 - "$@" <<'PY'
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
sys.path.insert(0, 'scripts')
from deepseek41_config import LOCK, ROOT, read_env, check_model
# Stage alongside an active, unrelated model before switching the live .env.
if sys.argv[1:2] == ['--example']:
    env = read_env(ROOT / '.env.example')
    del sys.argv[1]
else:
    env = read_env()
pin = LOCK['model']
if env.get('MODEL_REPO') != pin['repository'] or env.get('MODEL_REVISION') != pin['revision']:
    raise SystemExit('MODEL_REPO / MODEL_REVISION must match source-lock.json')
if len(sys.argv) > 2:
    raise SystemExit('Usage: fetch-model.sh [--example] [destination]')
destination = Path(sys.argv[1]) if len(sys.argv) == 2 else ROOT / env['MODEL_PATH']
destination.mkdir(parents=True, exist_ok=True)
index = destination / 'model.safetensors.index.json'
if index.exists() and hashlib.sha256(index.read_bytes()).hexdigest() != pin['index_sha256']:
    raise SystemExit('Refusing to mix checkpoint revisions')
if (destination / 'tp3-preparation.json').exists():
    raise SystemExit('Refusing a GLM padded serving directory')
if (destination / 'config.json').exists():
    if hashlib.sha256((destination / 'config.json').read_bytes()).hexdigest() != pin['config_sha256']:
        raise SystemExit('Destination contains a different model/config; choose an empty directory')
free = shutil.disk_usage(destination).free / 2**30
print(f'{pin["repository"]}@{pin["revision"]} -> {destination}', flush=True)
print(f'Checkpoint ~475 GiB; free={free:.1f} GiB. Existing downloads can resume.', flush=True)
files = ['model.safetensors.index.json', 'config.json', 'tokenizer.json', 'inference/config.json',
         'inference/image_processor.py', 'inference/vision.py', 'tokenizer_config.json', 'LICENSE', 'SHA256SUMS']
files.extend(f'model-{i:05d}-of-00048.safetensors' for i in range(1, 49))
subprocess.run(['hf', 'download', pin['repository'], *files, '--revision', pin['revision'],
                '--local-dir', str(destination), '--max-workers', '4'], check=True)
check_model(destination)
print('1214 native checkpoint validated. Run the local pack step before serving.')
PY
