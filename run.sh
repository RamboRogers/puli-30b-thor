#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
weights=$HOME/thor-hf-cache/puli-4050012
image=vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67
mkdir -p "$weights"
if [[ ${1:-} == fetch ]]; then
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$weights:/model" --entrypoint python3 "$image" -c '
from huggingface_hub import snapshot_download
snapshot_download("LoyalAI/Loyal-Puli-30B", revision="4050012f91e3fb088446b4938b4fbb3553564bc0", local_dir="/model", max_workers=4)'
fi
(
  cd "$weights"
  echo '653cf2ffb831cb5c1bd9e1bedd394858b1ea7921a18c129bcb04260bf06a5f16  SHA256SUMS' | sha256sum -c -
  # The pinned release changed its README after generating the manifest.
  sed 's/^[a-f0-9]*  README.md$/bdabbf40dfbf68a6320190b45977e0046590b151bbe7addca483fdcdb4410441  README.md/' SHA256SUMS | sha256sum --quiet -c -
)
if [[ ${1:-} == fetch ]]; then exit 0; fi
awk '/MemAvailable/ {exit ($2 < 20*1024*1024)}' /proc/meminfo || {
  echo "Less than 20 GiB available" >&2
  exit 1
}
if [[ ${1:-} == serve ]]; then
  bash fetch-draft.sh verify
  exec docker run --rm --name puli-chat --runtime nvidia -p 127.0.0.1:8011:8011 \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=/model -e NVIDIA_VISIBLE_DEVICES=all \
    -v "$weights:/model:ro" -v "$HOME/thor-hf-cache/puli-dflash-b54ffdd:/draft:ro" \
    -v "$PWD:/app:ro" -w /model --entrypoint python3 "$image" -Bu /app/serve.py
fi
entry=bench.py
mounts=()
for arg in "$@"; do
  case "$arg" in
    --native) entry=fast.py ;;
    --draft)
      entry=fast.py
      bash fetch-draft.sh verify
      mounts=(-v "$HOME/thor-hf-cache/puli-dflash-b54ffdd:/draft:ro")
      ;;
  esac
done
exec docker run "${mounts[@]}" --rm --name puli-bench --runtime nvidia --network none \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=/model -e NVIDIA_VISIBLE_DEVICES=all \
  -v "$weights:/model:ro" -v "$PWD:/app:ro" -w /model \
  --entrypoint python3 "$image" -Bu "/app/$entry" "$@"
