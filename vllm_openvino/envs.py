# SPDX-License-Identifier: Apache-2.0

import os
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    VLLM_OPENVINO_KVCACHE_SPACE: float = 0
    VLLM_OPENVINO_KV_CACHE_PRECISION: str | None = None
    VLLM_OPENVINO_PERFORMANCE_MODE: str = "THROUGHPUT"
    VLLM_OPENVINO_CPU_THREADS_NUM: int = 0
    VLLM_OPENVINO_NUM_STREAMS: str | int = 1
    VLLM_OPENVINO_ENABLE_HYPER_THREADING: bool | None = None
    VLLM_OPENVINO_INFERENCE_PRECISION: str | None = None
    VLLM_OPENVINO_ENABLE_CPU_PINNING: bool | None = None
    VLLM_OPENVINO_DYNAMIC_QUANTIZATION_GROUP_SIZE: int | None = None
    VLLM_OPENVINO_LM_HEAD_INT4: bool = False
    VLLM_OPENVINO_LA_CACHE_INTERVAL_MULTIPLIER: int = -1
    VLLM_OPENVINO_AUTO_MTP: bool = True
    VLLM_OPENVINO_AUTO_NGRAM: bool = True
    VLLM_OPENVINO_MTP_DRAFT_VOCAB: int = 32768
    VLLM_OPENVINO_MTP_DRAFT_CHARS: str = "가-힣"
    VLLM_OPENVINO_CACHE_DIR: str | None = None
    VLLM_OPENVINO_SCHEDULING_CORE_TYPE: str | None = None
    VLLM_OPENVINO_FAST_SAMPLER: bool = True

KV_CACHE_PRECISION_MAP: dict[str, str] = {
    "u8": "u8", "i8": "i8",
    "f16": "f16", "fp16": "f16",
    "bf16": "bf16",
    "f32": "f32", "fp32": "f32",
}

TRUE_VALUES = ("1", "true", "yes", "on")


def _env_bool(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in TRUE_VALUES


def _env_tristate(name: str) -> bool | None:
    v = os.getenv(name, "").strip().lower()
    return None if v in ("", "auto") else v in TRUE_VALUES


def _env_float(name: str, default: str) -> float:
    val = os.getenv(name, default)
    try:
        return float(val)
    except ValueError:
        raise ValueError(f"Invalid value for {name}={val!r}: expected a number.")


def _env_optional_uint(name: str) -> int | None:
    val = os.getenv(name, "").strip()
    if not val:
        return None
    try:
        out = int(val)
    except ValueError:
        out = -1
    if out < 0:
        raise ValueError(
            f"Invalid value for {name}={val!r}: expected a non-negative integer.")
    return out


def _env_int(name: str, default: str) -> int:
    val = os.getenv(name, default)
    try:
        return int(val)
    except ValueError:
        raise ValueError(f"Invalid value for {name}={val!r}: expected an integer.")


environment_variables: dict[str, Callable[[], Any]] = {
    # OpenVINO key-value cache space
    # in GiB (fractions allowed), default is 0 (auto: sized from the memory limit)
    "VLLM_OPENVINO_KVCACHE_SPACE":
    lambda: _env_float("VLLM_OPENVINO_KVCACHE_SPACE", "0"),

    # OpenVINO KV cache precision
    # default 'undefined', which means plugin will automatically set
    # proper value based on model analysis
    "VLLM_OPENVINO_KV_CACHE_PRECISION":
    lambda: os.getenv("VLLM_OPENVINO_KV_CACHE_PRECISION", None),

    # OpenVINO performance mode: LATENCY or THROUGHPUT
    # LATENCY is recommended for faster first-token response on CPU
    "VLLM_OPENVINO_PERFORMANCE_MODE":
    lambda: os.getenv("VLLM_OPENVINO_PERFORMANCE_MODE", "THROUGHPUT").upper(),

    # CPU-only: cap total inference threads used by OpenVINO CPU plugin
    # 0 means OpenVINO auto-selects threads
    "VLLM_OPENVINO_CPU_THREADS_NUM":
    lambda: _env_int("VLLM_OPENVINO_CPU_THREADS_NUM", "0"),

    # Number of CPU inference streams.
    # vLLM V1 issues a single blocking infer per step, so multiple streams
    # fragment the thread budget without any concurrency to fill them.
    # Keep this at 1 unless the plugin is modified for async inference.
    # AUTO remains an accepted user-supplied value (OpenVINO heuristic).
    "VLLM_OPENVINO_NUM_STREAMS":
    lambda: (lambda v: int(v) if v.isdigit() else v.upper())(
        os.getenv("VLLM_OPENVINO_NUM_STREAMS", "1")),

    # CPU-only: enable/disable hyperthreading. When disabled, uses 1 thread
    # per physical core instead of 2 (useful on oversubscription-prone systems).
    "VLLM_OPENVINO_ENABLE_HYPER_THREADING":
    lambda: _env_tristate("VLLM_OPENVINO_ENABLE_HYPER_THREADING"),

    # CPU-only: inference precision hint (f32, f16, bf16). Forces specific
    # precision for matmul operations. On CPUs without int8 acceleration, this
    # can avoid expensive int8->fp dequantization overhead.
    "VLLM_OPENVINO_INFERENCE_PRECISION":
    lambda: os.getenv("VLLM_OPENVINO_INFERENCE_PRECISION", None),

    # CPU-only: enable/disable CPU core pinning. When enabled, threads are
    # pinned to specific CPU cores to avoid migration penalties.
    "VLLM_OPENVINO_ENABLE_CPU_PINNING":
    lambda: _env_tristate("VLLM_OPENVINO_ENABLE_CPU_PINNING"),

    # CPU-only: group size of the dynamic int8 quantization of activations in
    # compressed-weight matmuls. Unset = 64, OpenVINO's 32 on MoE
    # (model_loader/openvino.py); 0 disables it.
    # Larger groups raise prefill speed (compute bound) at a small, hard to
    # measure accuracy cost; decode (bandwidth bound) is unaffected.
    "VLLM_OPENVINO_DYNAMIC_QUANTIZATION_GROUP_SIZE":
    lambda: _env_optional_uint("VLLM_OPENVINO_DYNAMIC_QUANTIZATION_GROUP_SIZE"),

    # Requantize an 8-bit lm_head to 4 bits at load. Decode is bandwidth
    # bound and the lm_head is 20-40% of the bytes a small model reads per
    # token; costs some accuracy (docs/compatibility.md), so off by default.
    "VLLM_OPENVINO_LM_HEAD_INT4":
    lambda: _env_bool("VLLM_OPENVINO_LM_HEAD_INT4", "0"),

    # Hybrid-PA prefix caching: the scheduler block (and conv/SSM checkpoint
    # interval) spans this many OpenVINO KV blocks. Default -1: 8 (256
    # tokens), fewer where the pool has room (checkpoint_multiplier).
    # 0 = as OpenVINO GenAI's automatic cache_interval_multiplier:
    # max(8, checkpoint bytes / KV block bytes), so a checkpoint costs about
    # one KV block. Smaller values give finer prefix hits at the cost of more
    # checkpoint memory.
    "VLLM_OPENVINO_LA_CACHE_INTERVAL_MULTIPLIER":
    lambda: _env_int("VLLM_OPENVINO_LA_CACHE_INTERVAL_MULTIPLIER", "-1"),

    # Draft with the IR's own MTP head when no --speculative-config is given
    # (dense Qwen3.5/3.6). 0 = off.
    "VLLM_OPENVINO_AUTO_MTP":
    lambda: _env_bool("VLLM_OPENVINO_AUTO_MTP", "1"),

    # N-gram drafts on dense PagedAttention models when no
    # --speculative-config is given. 0 = off.
    "VLLM_OPENVINO_AUTO_NGRAM":
    lambda: _env_bool("VLLM_OPENVINO_AUTO_NGRAM", "1"),

    # MTP drafting: the draft lm_head keeps only token ids below this value
    # (a sliced copy of the compressed weight), since reading the whole
    # vocabulary's lm_head dominates an MTP step. Drafts are verified, so
    # this changes speed, not output. 0 = whole vocabulary.
    "VLLM_OPENVINO_MTP_DRAFT_VOCAB":
    lambda: _env_int("VLLM_OPENVINO_MTP_DRAFT_VOCAB", "32768"),

    # The draft lm_head also keeps every token whose text contains a
    # character of this regex character class. Byte-level BPE vocabularies
    # order tokens by merge rank, so the low ids cover English and code but
    # few tokens of other scripts (Qwen3.5: 36 of 6,807 Hangul tokens are
    # below 32k). Default: Hangul syllables. Empty = low ids only.
    "VLLM_OPENVINO_MTP_DRAFT_CHARS":
    lambda: os.getenv("VLLM_OPENVINO_MTP_DRAFT_CHARS", "가-힣"),

    # Directory for OpenVINO's compiled-model disk cache. When set, OpenVINO
    # skips recompiling the model on process restart if a matching cached
    # blob exists (keyed by model + OpenVINO version). When unset (default),
    # the plugin auto-uses ~/.cache/vllm-openvino if it can be created;
    # caching is disabled (with an INFO log) if that path is not writable.
    "VLLM_OPENVINO_CACHE_DIR":
    lambda: os.getenv("VLLM_OPENVINO_CACHE_DIR", None),

    # CPU-only: scheduling core type on hybrid P-core/E-core CPUs
    # (PCORE_ONLY, ECORE_ONLY, ANY_CORE). None keeps OpenVINO default.
    "VLLM_OPENVINO_SCHEDULING_CORE_TYPE":
    lambda: (lambda v: v.upper() if v else None)(
        os.getenv("VLLM_OPENVINO_SCHEDULING_CORE_TYPE", None)),

    # Replace vLLM V1's CPU sampling routines (random sample, top-k/top-p,
    # penalties) with versions that avoid full (batch, vocab) work. Default 1
    # (enabled); set to 0 to fall back to stock vLLM. The random-sample patch
    # only fires for batches without per-request seeds, so seeded requests
    # keep stock torch.Generator semantics and stay reproducible.
    "VLLM_OPENVINO_FAST_SAMPLER":
    lambda: _env_bool("VLLM_OPENVINO_FAST_SAMPLER", "1"),
}

# end-env-vars-definition

def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(environment_variables.keys())
