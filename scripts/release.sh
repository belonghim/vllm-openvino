#!/usr/bin/env bash
# release.sh — Build the stock and patched images from HEAD, check them and
# publish them.
#
#   ./scripts/release.sh            # build, smoke-test, publish
#   ./scripts/release.sh --publish  # publish the candidates of a run that
#                                   # finished its checks, after judging the
#                                   # failed ones by hand
#
# The patched image always gets the full smoke test and Qwen4. So does the
# stock one when the dependencies or the CPU-plugin patches changed since the
# published image; after plugin-only changes it runs Qwen3.5, the models whose
# kernels differ most between the two. Takes about 30 or 60 minutes.
set -euo pipefail
cd "$(dirname "$0")/.."

REPO="${REPO:-quay.io/joopark/vllm-openvino}"
STOCK=localhost/vllm-openvino:candidate
PATCHED=localhost/vllm-openvino:candidate-patched
QWEN35='Qwen3.5-0.8B-int4-ov VLLM_OPENVINO_AUTO_MTP=0;Qwen3.5-0.8B-int4-ov --no-enable-prefix-caching --speculative-config={"method":"mtp","num_speculative_tokens":2}'
QWEN4='Qwen4-35B-A3B-int4-ov --language-model-only --tokenizer-mode=hf'

# What the last finished run checked: candidates().
CHECKED="${XDG_CACHE_HOME:-$HOME/.cache}/vllm-openvino-release-checked"
# These would narrow or change the smoke tests below.
unset SMOKE_MODELS SMOKE_MEMORY SMOKE_ENV

label() { python3 -c 'import json,sys; print((json.load(sys.stdin).get("Labels") or {}).get(sys.argv[1], ""))' "$1"; }
published() { skopeo inspect "docker://$REPO:$1" 2>/dev/null | label org.opencontainers.image.revision 2>/dev/null || true; }
candidates() { echo "$REPO $head" $(podman image inspect --format '{{.Id}}' "$STOCK" "$PATCHED"); }
unchanged() { git diff --quiet "$old" "$head" -- "$@" 2>/dev/null; }

git fetch -q origin
[[ -z "$(git status --porcelain)" && "$(git rev-parse HEAD)" == "$(git rev-parse origin/main)" ]] \
  || { echo "Commit and push first: the images are labelled with a commit on origin/main."; exit 1; }
head=$(git rev-parse --short HEAD)
version=$(sed -nE 's/^ARG VLLM_SPEC="vllm==([^"]+)"/\1/p' Containerfile)-ov$(sed -nE 's/^ARG OPENVINO_SPEC=.*\.dev([0-9]+)"/\1/p' Containerfile)
[[ "$version" =~ ^[0-9.]+-ov[0-9]{8}$ ]] || { echo "Cannot read the versions from the Containerfile: $version"; exit 1; }

if [[ "${1:-}" != "--publish" ]]; then
  old=$(published latest)
  echo "$REPO:latest is ${old:-missing}, HEAD is $head ($version)"
  deps=(Containerfile pyproject.toml scripts/build-cpu-plugin.sh)
  if [[ -n "$old" ]] && unchanged vllm_openvino "${deps[@]}"; then
    echo "Nothing in the images changed."
    exit 0
  fi
  full=true
  [[ -n "$old" ]] && unchanged "${deps[@]}" && full=false

  podman build -q -f Containerfile --label "org.opencontainers.image.revision=$head" -t "$STOCK" . >/dev/null
  IMAGE="$STOCK" TAG="$PATCHED" ./scripts/build-cpu-plugin.sh

  # Every check runs even after one failed, so that --publish never publishes
  # an image nothing was run on.
  logs=$(mktemp -d /tmp/vllm-openvino-release.XXXX)
  failed=()
  smoke() {
    local name=$1 log=$logs/$1.log rc=0; shift
    echo "== $name (log: $log)"
    env SMOKE_IMAGE_CODE=1 "$@" ./scripts/smoke-test.sh >"$log" 2>&1 || rc=$?
    grep -E " -> .*tok/s|FAIL|SKIP|[Nn]o baseline" "$log" || tail -5 "$log"
    # smoke-test.sh passes a model without a baseline: nothing was compared.
    if (( rc != 0 )) || grep -q "[Nn]o baseline" "$log"; then failed+=("$name"); fi
  }
  smoke patched IMAGE="$PATCHED"
  smoke patched-qwen4 IMAGE="$PATCHED" SMOKE_MEMORY=32g SMOKE_MODELS="$QWEN4"
  if $full; then
    smoke stock IMAGE="$STOCK"
    smoke stock-qwen4 IMAGE="$STOCK" SMOKE_MEMORY=32g SMOKE_MODELS="$QWEN4"
  else
    smoke stock IMAGE="$STOCK" SMOKE_MODELS="$QWEN35"
  fi
  candidates >"$CHECKED"
  if (( ${#failed[@]} )); then
    echo "Not published, failed: ${failed[*]}. If all of it is harmless: $0 --publish"
    exit 1
  fi
fi

[[ "$(candidates)" == "$(cat "$CHECKED" 2>/dev/null)" ]] \
  || { echo "The candidates of $head have not been through all checks: run $0"; exit 1; }
# The version tags keep the first image of their versions, to roll back to.
# :latest goes last: the next run compares HEAD with it.
stock_tags=(stock) patched_tags=(patched)
[[ -n "$(published "$version")" ]] || stock_tags+=("$version")
[[ -n "$(published "$version-patched")" ]] || patched_tags+=("$version-patched")
patched_tags+=(latest)
push() {
  local image=$1 tag; shift
  for tag in "$@"; do
    podman tag "$image" "$REPO:$tag"
    podman push -q "$REPO:$tag" >/dev/null
    [[ "$(published "$tag")" == "$head" ]] || { echo "$REPO:$tag is not $head after the push"; exit 1; }
    echo "published $REPO:$tag ($head)"
  done
}
push "$STOCK" "${stock_tags[@]}"
push "$PATCHED" "${patched_tags[@]}"
