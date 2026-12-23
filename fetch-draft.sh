#!/usr/bin/env bash
set -euo pipefail
dest=$HOME/thor-hf-cache/puli-dflash-b54ffdd
mkdir -p "$dest"
cd "$dest"
if [[ ${1:-} != verify ]]; then
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$dest:/draft" \
    --entrypoint python3 vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67 -c '
from huggingface_hub import snapshot_download
snapshot_download("z-lab/Muse-Glimmer-30B-DFlash2",
    revision="b54ffdd11fa9cfe2af370012e5763d492c904128",
    local_dir="/draft", allow_patterns=["model.safetensors", "config.json", "README.md"])'
fi
sha256sum -c - <<'SUMS'
cb684d6f688a22619a63ea1debe7d30c139c195bf3141fd86a763763ab34b5d9  config.json
6613c1523c785a804f6bd6e9d523da8d198e3795fe35a935da380e6f01d0defa  model.safetensors
SUMS
