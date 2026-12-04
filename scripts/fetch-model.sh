#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# > 1 )); then
  echo "Usage: $0 [model-directory]" >&2
  exit 2
fi
if (( $# == 1 )); then
  model=$1
else
  model=$(docker compose config --format json | python3 -c '
import json, sys
mounts = json.load(sys.stdin)["services"]["llm"]["volumes"]
print(next(m["source"] for m in mounts if m["target"] == "/model"))
')
fi
cache=.cache/ergo/upstream
revision=ca71aedd45c61c8e1348ba5e03140a8a8f882b02
hf=${HF_CLI:-hf}
mkdir -p "$model" "$cache"
exec 9>"$cache/prepare.lock"
flock 9
"$hf" download antirez/ergo-gguf Ergo-IQ2_XXS-Q2_K.gguf LICENSE.md --revision 6d4d3445d2d0a91250a5c898e1a4fbe05584ef16 --local-dir "$model"
"$hf" download ggml-org/Ergo-GGUF Ergo-MXFP4-00007-of-00007.gguf --revision "$revision" --local-dir "$cache"
curl -fLsS --retry 3 --range 0-16777215 --max-filesize 16777216 \
  "https://huggingface.co/ggml-org/Ergo-GGUF/resolve/$revision/Ergo-MXFP4-00001-of-00007.gguf" -o "$cache/ref"
python3 scripts/prepare-ergo.py "$model" "$cache"
