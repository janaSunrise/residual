#!/usr/bin/env bash
# Download model weights + config from the Hugging Face Hub into models/<org>__<name>/.
#
# usage: ./download.sh [REPO_ID[@REVISION] ...]
# with no arguments, downloads the default pair below.
#
# Pin a commit hash as REVISION so results are reproducible.
set -euo pipefail
cd "$(dirname "$0")"

DEFAULT=(
  HuggingFaceTB/SmolLM2-135M@93efa2f097d58c2a74874c7e644dbc9b0cee75a2
  HuggingFaceTB/SmolLM2-135M-Instruct@12fd25f77366fa6b3b4b768ec3050bf629380bac
)
if [ $# -eq 0 ]; then set -- "${DEFAULT[@]}"; fi

for spec in "$@"; do
  repo="${spec%@*}"
  rev="${spec#*@}"
  [ "$rev" = "$spec" ] && rev=main
  dest="models/${repo//\//__}"
  uv run hf download "$repo" --revision "$rev" --local-dir "$dest" \
    --include "*.safetensors" --include "config.json" --include "*.safetensors.index.json" \
    --include "adapter_config.json"
  echo "$repo@$rev -> $dest"
done
