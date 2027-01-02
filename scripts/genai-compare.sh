#!/usr/bin/env bash
# Plugin vs OpenVINO GenAI on the same IR, OpenVINO build and CPU budget.
#
#   ./scripts/genai-compare.sh [model ...]
#   MTP=k ./scripts/genai-compare.sh Qwen3.5-2B-int4-ov   # both sides draft k MTP tokens
#
# Each side runs scripts/genai-bench.py in the image with --cpus=8
# --memory=16g, one after the other. GenAI (continuous batching, the pipeline
# the plugin follows) is the nightly matching the image's OpenVINO, installed
# once under $GENAI_DIR. Throughput moves with host load, so read a gap of a
# few percent as a tie.
set -euo pipefail

# GenAI runs on the stock nightly: the default image carries a patched CPU
# plugin. Set GENAI_IMAGE too when IMAGE is another patched image.
GENAI_IMAGE="${GENAI_IMAGE:-${IMAGE:-quay.io/joopark/vllm-openvino:stock}}"
IMAGE="${IMAGE:-quay.io/joopark/vllm-openvino}"
MODEL_BASE="${MODEL_BASE:-$HOME/hf/OpenVINO}"
# GenAI's SchedulerConfig default is off; 1 gives it the plugin's default.
GENAI_PREFIX_CACHING="${GENAI_PREFIX_CACHING:-1}"
GENAI_DIR="${GENAI_DIR:-$HOME/.cache/vllm-openvino-genai}"
# MTP=k drafts k tokens with the export's MTP head on both sides (Qwen3.5/3.6/4).
MTP="${MTP:-0}"
spec=()
[[ $MTP -gt 0 ]] && spec=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP}")
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME=vllm-genai-compare
MODELS=("$@")
[[ ${#MODELS[@]} -gt 0 ]] || MODELS=(Qwen3-1.7B-int4-ov Qwen3.5-0.8B-int4-ov LFM2.5-8B-A1B-int4-ov)

ov_version=$(podman run --rm --entrypoint python3 "$GENAI_IMAGE" -c \
  "from importlib.metadata import version; print(version('openvino'))")
# openvino 2027.0.0.dev20261208 pairs with openvino-genai 2027.0.0.0.dev20261208.
genai_version=$(sed -E 's/^([0-9]+\.[0-9]+\.[0-9]+)(\.dev.*)?$/\1.0\2/' <<<"$ov_version")
site="$GENAI_DIR/$genai_version"
if [[ ! -d "$site/openvino_genai" ]]; then
  mkdir -p "$site"
  podman run --rm --entrypoint pip -v "$site:/genai:Z" "$GENAI_IMAGE" install -q --no-cache-dir \
    --no-deps --target /genai --pre \
    --extra-index-url https://storage.openvinotoolkit.org/simple/wheels/nightly \
    "openvino-genai==$genai_version" "openvino-tokenizers==$genai_version"
fi
echo "OpenVINO $ov_version, GenAI $genai_version"

trap 'podman rm -f "$NAME" >/dev/null 2>&1 || true' EXIT

for model in "${MODELS[@]}"; do
  dir="$MODEL_BASE/$model"
  echo "=== $model ==="

  podman run --replace -d --name "$NAME" -p 8080:8080 --cpus=8 --memory=16g \
    -v "$PROJECT_ROOT/vllm_openvino:/opt/app-root/vllm_openvino:Z" -v "$dir:/models:Z" \
    -e VLLM_OPENVINO_AUTO_MTP=0 -e VLLM_OPENVINO_AUTO_NGRAM=0 \
    "$IMAGE" --port=8080 --model /models --max-model-len 4096 "${spec[@]}" >/dev/null
  for _ in $(seq 1 120); do
    curl -sf http://127.0.0.1:8080/health >/dev/null && break
    sleep 2
  done
  echo "  plugin: $(python3 "$PROJECT_ROOT/scripts/genai-bench.py" api)"
  podman rm -f "$NAME" >/dev/null

  # A --target install loses the wheel's rpath to openvino/libs.
  echo "  genai:  $(podman run --rm --name "$NAME" --cpus=8 --memory=16g --entrypoint bash \
    -v "$site:/genai:Z" -v "$dir:/models:Z" -v "$PROJECT_ROOT/scripts:/scripts:Z" "$GENAI_IMAGE" -c \
    'export PYTHONPATH=/genai LD_LIBRARY_PATH=$(python3 -c "import openvino, os; print(os.path.dirname(openvino.__file__))")/libs
     python3 /scripts/genai-bench.py genai /models 8 $1 $2' _ "$GENAI_PREFIX_CACHING" "$MTP" 2>/dev/null | tail -1)"
done
