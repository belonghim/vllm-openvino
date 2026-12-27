#!/usr/bin/env bash
# Build libopenvino_intel_cpu_plugin.so at the image's OpenVINO commit with
# upstream CPU-plugin PRs that no nightly has yet, and layer it on the image.
#
#   ./scripts/build-cpu-plugin.sh            # patched plugin -> $IMAGE-based $TAG
#   ./scripts/build-cpu-plugin.sh --base     # unpatched control build -> $TAG-base
#
# Only PRs that touch nothing but src/plugins/intel_cpu qualify: the plugin is
# the one library replaced, and it must come from the exact commit of the
# wheel's libopenvino.so, so rebuild after every OPENVINO_SPEC bump. That
# includes PRs to openvinotoolkit/oneDNN, the plugin's oneDNN submodule
# (ONEDNN_PATCHES). Each PR is pinned to a head commit; drop it once a nightly
# contains it.
# See docs/upgrade-checklist.md (Patched CPU Plugin).
set -euo pipefail

PATCHES=(
  "40818 3caf2e441fa307ff67de9f565abb15cc04845427"  # PagedGatedDeltaNet: q/k once per token, sequences innermost
  "40823 81d0210d7baceea430f28fe099ee37e16f6ab7c6"  # PagedCausalConv1D: taps from input rows
  "40984 4dd8cec6a124d7e5914042c58e3e70c983e8d2c3"  # PagedSparseAttention: items interleaved over threads
  "40985 ee7bb68768940da48021958bf511dc87d6c76ba7"  # GatherMatmul: per-row GEMVs in parallel
  "41341 e242d3a2492828481ce21d45bf0fd3058ab99f1b"  # GatherCompressed: scales of large mapped tables stay f16
)
# PRs to openvinotoolkit/oneDNN, against the branch the plugin's submodule follows.
ONEDNN_BRANCH=v3.13_for_ie_master
ONEDNN_PATCHES=(
  "354 4464a217df800635683a81a1344e56f3d361f90c"  # dynamic quantization: weights prefetch distance
)

IMAGE="${IMAGE:-quay.io/joopark/vllm-openvino}"
TAG="${TAG:-localhost/vllm-openvino:cpu-patched}"
OV_SRC="${OV_SRC:-$HOME/prj/upstream/openvino}"
WORK="${WORK:-$HOME/.cache/vllm-openvino-cpu-plugin}"
BUILDER=localhost/vllm-openvino-ovbuild
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[[ "${1:-}" == "--base" ]] && variant=base || variant=patched

# "2027.0.0-24251-cde763a4afd" -> cde763a4afd
ov_build=$(podman run --rm --entrypoint python3 "$IMAGE" -c \
  "import openvino; print(openvino.get_version())")
commit="${ov_build##*-}"
src="$WORK/src-$commit"
out="$WORK/$commit-$variant"
echo "OpenVINO $ov_build -> $out"

if [[ ! -d "$src" ]]; then
  git -C "$OV_SRC" cat-file -e "$commit^{commit}" 2>/dev/null || git -C "$OV_SRC" fetch -q origin master
  git -C "$OV_SRC" worktree add --detach "$src" "$commit"
  git -C "$src" submodule update --init --recursive --depth 1 --jobs 8
fi

onednn="$src/src/plugins/intel_cpu/thirdparty/onednn"
git -C "$src" checkout -q -- src/plugins/intel_cpu
git -C "$onednn" checkout -q -- .
if [[ $variant == patched ]]; then
  git -C "$OV_SRC" fetch -q origin master
  for patch in "${PATCHES[@]}"; do
    read -r pr head <<<"$patch"
    git -C "$OV_SRC" cat-file -e "$head^{commit}" 2>/dev/null \
      || git -C "$OV_SRC" fetch -q origin "refs/pull/$pr/head"
    # The PR's own changes: its branch may start after the image's commit.
    base=$(git -C "$src" merge-base "$head" origin/master)
    # Sources only: the PRs' test changes reach outside the plugin target.
    git -C "$src" diff "$base" "$head" -- src/plugins/intel_cpu/src | git -C "$src" apply
    echo "  applied #$pr $head"
  done
  for patch in "${ONEDNN_PATCHES[@]}"; do
    read -r pr head <<<"$patch"
    # The submodule is a depth-1 clone: fetch enough history for the merge base.
    git -C "$onednn" fetch -q --depth 300 origin \
      "+refs/heads/$ONEDNN_BRANCH:refs/remotes/origin/$ONEDNN_BRANCH" "refs/pull/$pr/head"
    base=$(git -C "$onednn" merge-base "$head" "origin/$ONEDNN_BRANCH")
    git -C "$onednn" diff "$base" "$head" -- src | git -C "$onednn" apply
    echo "  applied oneDNN#$pr $head"
  done
fi

empty=$(mktemp -d)
trap 'rmdir "$empty"' EXIT
podman build -q -t "$BUILDER" -f - "$empty" >/dev/null <<'EOF'
FROM registry.access.redhat.com/ubi10/ubi:latest
RUN dnf install -y gcc-c++ cmake ninja-build git python3 && dnf clean all
EOF

podman run --rm -v "$src:/src:Z" "$BUILDER" bash -ec '
  cmake -S /src -B /src/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_INTEL_GPU=OFF -DENABLE_INTEL_NPU=OFF -DENABLE_AUTO=OFF -DENABLE_AUTO_BATCH=OFF \
    -DENABLE_HETERO=OFF -DENABLE_MULTI=OFF -DENABLE_TEMPLATE=OFF -DENABLE_PROXY=OFF \
    -DENABLE_PYTHON=OFF -DENABLE_TESTS=OFF -DENABLE_SAMPLES=OFF -DENABLE_DOCS=OFF \
    -DENABLE_OV_ONNX_FRONTEND=OFF -DENABLE_OV_PADDLE_FRONTEND=OFF -DENABLE_OV_TF_FRONTEND=OFF \
    -DENABLE_OV_TF_LITE_FRONTEND=OFF -DENABLE_OV_PYTORCH_FRONTEND=OFF -DENABLE_OV_JAX_FRONTEND=OFF \
    -DENABLE_OV_GGUF_FRONTEND=OFF >/src/build-configure.log 2>&1
  cmake --build /src/build --target openvino_intel_cpu_plugin >/src/build.log 2>&1' \
  || { tail -30 "$src/build.log" "$src/build-configure.log"; exit 1; }

mkdir -p "$out"
cp "$src/bin/intel64/Release/libopenvino_intel_cpu_plugin.so" "$out/"
{ git -C "$src" diff --stat -- src/plugins/intel_cpu; git -C "$onednn" diff --stat; } >"$out/patches.txt"

[[ $variant == base ]] && TAG="$TAG-base"
libs=$(podman run --rm --entrypoint python3 "$IMAGE" -c \
  "import openvino, os; print(os.path.dirname(openvino.__file__) + '/libs/')")
applied=""
[[ $variant == patched ]] && applied="${PATCHES[*]} ${ONEDNN_PATCHES[*]/#/oneDNN#}"
podman build -q -t "$TAG" -f - "$out" >/dev/null <<EOF
FROM $IMAGE
COPY libopenvino_intel_cpu_plugin.so $libs
LABEL openvino.cpu-plugin.commit="$commit" openvino.cpu-plugin.patches="$applied"
EOF
echo "Built $TAG; check it with IMAGE=$TAG $PROJECT_ROOT/scripts/smoke-test.sh"
