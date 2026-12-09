FROM registry.access.redhat.com/ubi10/ubi:latest AS builder
RUN dnf install -y python3 && \
    dnf clean all
ENV VIRTUAL_ENV=/opt/vllm-env
RUN python3 -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
# Pre-release check: --build-arg VLLM_SPEC=<wheel URL linked from wheels.vllm.ai/<commit>/vllm/>
ARG VLLM_SPEC="vllm==0.35.0"
# A pinned OpenVINO nightly; try a newer one with --build-arg OPENVINO_SPEC=openvino==<version>
ARG OPENVINO_SPEC="openvino==2027.0.0.dev20261208"
RUN pip install -U pip setuptools wheel && \
    PIP_EXTRA_INDEX_URL="https://download.pytorch.org/whl/cpu https://storage.openvinotoolkit.org/simple/wheels/nightly" \
    pip install --no-cache-dir "torch==2.14.0+cpu" "torchvision==0.29.2+cpu" "$OPENVINO_SPEC" "transformers==5.25.1" "$VLLM_SPEC" && \
    pip uninstall -y \
        triton \
        flashinfer-cubin flashinfer-python \
        cuda-bindings cuda-core cuda-pathfinder cuda-python cuda-tile cuda-toolkit \
        nvidia-cuda-cccl nvidia-cuda-crt nvidia-cuda-nvcc nvidia-cuda-nvrtc nvidia-cuda-runtime \
        nvidia-cuda-tileiras nvidia-cuda-nvdisasm nvidia-cudnn-frontend nvidia-cutlass-dsl \
        nvidia-cutlass-dsl-libs-core nvidia-cutlass-dsl-libs-cu12 \
        nvidia-cutlass-dsl-libs-base nvidia-cutlass-dsl-libs-cu13 \
        nvidia-ml-py nvidia-nvjitlink nvidia-nvvm \
        humming-kernels pynvvideocodec quack-kernels \
        tokenspeed-mla tokenspeed-triton tilelang && \
    pip cache purge && \
    SP=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') && \
    test -d "$SP/vllm" && \
    rm -rf $SP/vllm/vllm_flash_attn $SP/vllm/third_party/deep_gemm $SP/vllm/_flashkda_C.abi3.so $SP/nccl && \
    { find /opt/vllm-env -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true; }
WORKDIR /opt/vllm
COPY pyproject.toml ./
RUN pip install --no-deps --no-cache-dir .
FROM registry.access.redhat.com/ubi10/ubi-minimal:latest
RUN microdnf install -y python3 && microdnf clean all
COPY --from=builder /opt/vllm-env /opt/vllm-env
ENV VIRTUAL_ENV=/opt/vllm-env
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
WORKDIR /opt/app-root
COPY vllm_openvino ./vllm_openvino
RUN mkdir /tmp/hf_home && chgrp -R 0 . && chmod -R g+rwX .
ENV PYTHONPATH=/opt/app-root VLLM_CACHE_ROOT=/tmp/vllm HOME=/tmp HF_HOME=/tmp/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_COMPILE_DISABLE=1 OMP_WAIT_POLICY=PASSIVE
# --build-arg GIT_SHA=$(git rev-parse --short HEAD) records the plugin commit.
ARG GIT_SHA=unknown
LABEL org.opencontainers.image.revision=$GIT_SHA
ENTRYPOINT ["vllm", "serve"]
