# SPDX-License-Identifier: Apache-2.0
"""An OpenVINO KV cache implementation for V1 KVCache interface."""
import math

from vllm_openvino import envs
from vllm_openvino.utils import ov_cache_dtype
from vllm.config import CacheConfig

try:
    import openvino as ov
except ImportError:
    ov = None  # type: ignore[assignment]

str_to_ov_type: dict[str, ov.Type] = {
    "u8": ov.Type.u8,
    "i8": ov.Type.i8,
    "f16": ov.Type.f16,
    "bf16": ov.Type.bf16,
    "f32": ov.Type.f32,
} if ov is not None else {}


def index_cache_dims(pshape: "ov.PartialShape") -> list[int]:
    """Per-block dims of a PagedQSAIndexer cache; the CPU plugin fixes all
    but the block count when it compiles."""
    if not all(dim.is_static for dim in list(pshape)[1:]):
        raise ValueError(f"Indexer cache shape {pshape} is not static "
                         "past the block dimension.")
    return [dim.get_length() for dim in list(pshape)[1:]]


class OpenVINOCacheEngine:
    """Manages the KV cache for OpenVINO backend, implementing the V1 KVCache interface.

    Allocates the CPU KV caches and the Hybrid-PA conv/SSM state caches.
    """

    def __init__(
        self,
        cache_config: CacheConfig,
        key_cache_config: list[ov.PartialShape],
        value_cache_config: list[ov.PartialShape],
        ssm_cache_config: list[ov.PartialShape] | None = None,
        conv_cache_config: list[ov.PartialShape] | None = None,
        ssm_cache_dtypes: list[str] | None = None,
        conv_cache_dtypes: list[str] | None = None,
        num_ssm_blocks: int | None = None,
        kv_blocks_per_block: int = 1,
        zero_state: bool = True,
        index_cache_config: list[tuple[str, ov.PartialShape, str]] | None = None,
    ) -> None:
        self.cache_config = cache_config

        self.key_cache_config = key_cache_config
        self.value_cache_config = value_cache_config
        self.ssm_cache_config = ssm_cache_config if ssm_cache_config is not None else []
        self.conv_cache_config = conv_cache_config if conv_cache_config is not None else []
        self.ssm_cache_dtypes = ssm_cache_dtypes if ssm_cache_dtypes is not None else []
        self.conv_cache_dtypes = conv_cache_dtypes if conv_cache_dtypes is not None else []
        self.num_layers = len(self.value_cache_config)

        self.block_size = cache_config.block_size
        # CacheConfig.num_gpu_blocks is the scheduler's block count; here the
        # blocks are CPU memory.
        self.num_device_blocks = cache_config.num_gpu_blocks * kv_blocks_per_block
        self.zero_state = zero_state

        # OpenVINO uses its own attention backend directly (no vLLM standard backend needed).

        cache_dtype = ov_cache_dtype(self.cache_config)
        normalized = envs.KV_CACHE_PRECISION_MAP.get(cache_dtype, cache_dtype)
        if normalized not in str_to_ov_type:
            raise ValueError(
                f"Invalid cache_dtype '{cache_dtype}' for OpenVINO backend. "
                f"Valid options are: {list(str_to_ov_type.keys())}"
            )
        self.ov_cache_dtype = str_to_ov_type[normalized]

        # Initialize the cache.
        self.kv_cache: list[tuple[ov.Tensor, ov.Tensor]] = self._allocate_kv_cache(
            self.num_device_blocks)
        # Indexer caches share the KV block table, so they get as many blocks.
        self.index_cache: list[tuple[str, ov.Tensor]] = [
            (name, ov.Tensor(str_to_ov_type[dtype],
                             ov.Shape([self.num_device_blocks,
                                       *index_cache_dims(pshape)])))
            for name, pshape, dtype in index_cache_config or []]

        # Hybrid-PA conv/SSM state: one slot per running sequence, or one
        # checkpoint per scheduler block with prefix caching.
        ssm_blocks = num_ssm_blocks if num_ssm_blocks is not None else 0
        self.ssm_cache: list[ov.Tensor] = self._allocate_state_cache(
            ssm_blocks, self.ssm_cache_config, self.ssm_cache_dtypes)
        self.conv_cache: list[ov.Tensor] = self._allocate_state_cache(
            ssm_blocks, self.conv_cache_config, self.conv_cache_dtypes)

    def _make_cache_dims(self, num_blocks: int, pshape: "ov.PartialShape") -> list[int]:
        return [
            num_blocks if i == 0 else (dim.get_length() if dim.is_static else self.block_size)
            for i, dim in enumerate(pshape)
        ]

    def _allocate_kv_cache(
        self,
        num_blocks: int,
    ) -> list[tuple[ov.Tensor, ov.Tensor]]:
        """Allocates KV cache."""
        kv_cache: list[tuple[ov.Tensor, ov.Tensor]] = []

        for key_cache_pshape, value_cache_pshape in zip(self.key_cache_config, self.value_cache_config):
            key_dims = self._make_cache_dims(num_blocks, key_cache_pshape)
            key_cache_shape = ov.PartialShape(key_dims).to_shape()

            value_dims = self._make_cache_dims(num_blocks, value_cache_pshape)
            value_cache_shape = ov.PartialShape(value_dims).to_shape()

            kv_cache.append((ov.Tensor(self.ov_cache_dtype, key_cache_shape),
                             ov.Tensor(self.ov_cache_dtype, value_cache_shape)))

        return kv_cache

    def _allocate_state_cache(
        self,
        num_blocks: int,
        cache_config: list["ov.PartialShape"],
        cache_dtypes: list[str],
    ) -> list[ov.Tensor]:
        cache: list[ov.Tensor] = []
        for idx, pshape in enumerate(cache_config):
            dims = [
                num_blocks if i == 0 else (dim.get_length() if dim.is_static else 1)
                for i, dim in enumerate(pshape)
            ]
            shape = ov.PartialShape(dims).to_shape()
            dtype_str = cache_dtypes[idx] if idx < len(cache_dtypes) else "f32"
            ov_type = str_to_ov_type.get(dtype_str, ov.Type.f32)

            tensor = ov.Tensor(ov_type, shape)
            if self.zero_state:
                tensor.data.fill(0)
            cache.append(tensor)
        return cache

    @staticmethod
    def get_index_cache_block_size(
        index_cache_config: list[tuple[str, ov.PartialShape, str]],
    ) -> int:
        return sum(str_to_ov_type[dtype].size * math.prod(index_cache_dims(pshape))
                   for _, pshape, dtype in index_cache_config)

    @staticmethod
    def get_cache_block_size(
        cache_dtype: str,
        key_cache_config: list[ov.PartialShape],
        value_cache_config: list[ov.PartialShape],
        ssm_cache_config: list[ov.PartialShape] | None = None,
        conv_cache_config: list[ov.PartialShape] | None = None,
        block_size: int = 1,
        ssm_cache_dtypes: list[str] | None = None,
        conv_cache_dtypes: list[str] | None = None,
    ) -> int:
        normalized = envs.KV_CACHE_PRECISION_MAP.get(cache_dtype, cache_dtype)

        def _dim_len(dim, idx: int = -1):
            if dim.is_static:
                return dim.get_length()
            if idx == 2:
                return block_size
            return 1

        total_elements = 0
        for key_cache_shape, value_cache_shape in zip(key_cache_config, value_cache_config):
            total_elements += _dim_len(key_cache_shape[1]) * _dim_len(key_cache_shape[2], 2) * _dim_len(key_cache_shape[3])
            total_elements += _dim_len(value_cache_shape[1]) * _dim_len(value_cache_shape[2], 2) * _dim_len(value_cache_shape[3])

        kv_type_size = str_to_ov_type[normalized].size
        total_bytes = kv_type_size * total_elements

        # The PA transformation can store SSM/conv state as bf16; sized with
        # the element types _allocate_state_cache() allocates (f32 if unknown).
        for state_cache, dtypes in ((ssm_cache_config, ssm_cache_dtypes),
                                    (conv_cache_config, conv_cache_dtypes)):
            if not state_cache:
                continue
            dtypes = dtypes or []
            for idx, state_shape in enumerate(state_cache):
                elements = 1
                for dim_idx, dim in enumerate(state_shape[1:], start=1):
                    elements *= _dim_len(dim, dim_idx)
                dtype = dtypes[idx] if idx < len(dtypes) else "f32"
                total_bytes += elements * str_to_ov_type.get(
                    dtype, ov.Type.f32).size

        return total_bytes

