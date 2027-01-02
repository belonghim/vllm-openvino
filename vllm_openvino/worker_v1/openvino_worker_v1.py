# SPDX-License-Identifier: Apache-2.0
import copy
import dataclasses
import math
import time
from array import array
from pathlib import Path

import numpy as np
import openvino as ov
import openvino.properties as ov_props
import torch
import torch.distributed
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.distributed import (ensure_model_parallel_initialized,
                              init_distributed_environment)

from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.utils.torch_utils import set_random_seed
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.sampling_params import SamplingParams

from vllm.v1.worker.utils import bind_kv_cache
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec, KVCacheConfig
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.worker.worker_base import WorkerBase, CompilationTimes
from vllm.v1.core.sched.output import SchedulerOutput, NewRequestData

import vllm_openvino.envs as envs
from vllm_openvino.worker_v1.openvino_model_runner_v1 import (
    OpenVINOModelRunnerV1, num_state_slots)
from vllm_openvino.kv_cache import OpenVINOCacheEngine, str_to_ov_type
from vllm_openvino.platform import KV_BLOCK_SIZE, find_model_ir_path
from vllm_openvino.utils import (
    canonical_vllm_cache_dtype,
    format_memory_size,
    image_input_enabled,
)
from vllm_openvino.model_executor.model_loader.openvino import (
    INDEX_CACHES,
    SSM_STATE_TABLES,
    detect_model_type_and_shapes,
)

logger = init_logger(__name__)

str_to_torch_type: dict[str, torch.dtype] = {
    "u8": torch.uint8,
    "i8": torch.int8,
    "fp16": torch.float16,
    "f16": torch.float16,
    "bf16": torch.bfloat16,
    "f32": torch.float32,
    "fp32": torch.float32
}

# Largest dummy image prompt the warmup encodes regardless of the step size.
# Bigger maximum-size dummies (Qwen3.5: 16k tokens) need a quadratic merger
# mask far beyond realistic images and are skipped.
IMAGE_WARMUP_MAX_TOKENS = 2048
MTP_CACHE_PREFIX = "mtp/"


def checkpoint_multiplier(state_bytes: int, kv_block_bytes: int,
                          pool_bytes: int, blocks_per_request: float) -> int:
    """KV blocks per conv/SSM checkpoint. A prefix hit recomputes half an
    interval on average, a shorter one leaves the pool fewer tokens: take it
    only where 4 full-length requests still fit. 2 is for checkpoints of a few
    KV blocks (LFM); writing large ones (Qwen3.5) that often slows prefill."""
    multiplier = 2 if state_bytes <= 4 * kv_block_bytes else 4
    request_bytes = blocks_per_request * (
        kv_block_bytes + state_bytes / multiplier)
    return multiplier if pool_bytes >= 4 * request_bytes else 8


class OpenVINOWorkerV1(WorkerBase):
    """A worker class that executes the model on OpenVINO backend.

    Each worker is associated with a single OpenVINO device. The worker is
    responsible for maintaining the KV cache and executing the model on the
    OpenVINO backend.
    """

    def __init__(
            self,
            vllm_config: VllmConfig,
            local_rank: int,
            rank: int,
            distributed_init_method: str,
            is_driver_worker: bool = False,
    ):
        super().__init__(vllm_config=vllm_config,
                         local_rank=local_rank,
                         rank=rank,
                         distributed_init_method=distributed_init_method,
                         is_driver_worker=is_driver_worker)
        self.ov_core = ov.Core()
        self.ov_core.set_property({ov_props.enable_mmap: True})
        cache_dir = envs.VLLM_OPENVINO_CACHE_DIR
        if not cache_dir:
            default_cache = Path.home() / ".cache" / "vllm-openvino"
            try:
                default_cache.mkdir(parents=True, exist_ok=True)
                cache_dir = str(default_cache)
            except OSError as e:
                logger.info(
                    "[OV-WORKER] Compiled model cache disabled: default path "
                    "%s not writable (%s). Set VLLM_OPENVINO_CACHE_DIR to a "
                    "writable path to enable caching.", default_cache, e)
                cache_dir = None
        if cache_dir:
            self.ov_core.set_property({ov_props.cache_dir: cache_dir})
            logger.info("[OV-WORKER] Compiled model cache at %s", cache_dir)
        self.parallel_config.rank = rank

        if self.model_config.trust_remote_code:
            # note: lazy import to avoid importing torch before initializing
            from transformers.dynamic_module_utils import init_hf_modules

            init_hf_modules()
        self.model_runner = OpenVINOModelRunnerV1(
            vllm_config=self.vllm_config,
            device=self.device,
            ov_core=self.ov_core,
        )

        # Uninitialized cache engine. Will be initialized by
        # initialize_cache.
        self.cache_engine: OpenVINOCacheEngine
        self.kv_cache: list[tuple[ov.Tensor, ov.Tensor]]

        # Cache shape metadata (needed before determine_available_memory()).
        self.key_cache_config = []
        self.value_cache_config = []
        self.ssm_cache_config = []
        self.conv_cache_config = []
        self.ssm_cache_dtypes = []
        self.conv_cache_dtypes = []
        self.index_cache_config: list[tuple[str, ov.PartialShape, str]] = []
        self._index_block_bytes = 0
        self._preloaded_model_type = None
        self._preloaded_ssm_state_shapes = None
        self._preloaded_ov_model = None
        self._la_state_bytes = 0
        self._kv_blocks_per_block = 1
        self.cache_dtype: str | None = None

        # Preload SSM/conv cache shapes from model IR so memory sizing includes
        # hybrid-model state tensors even before load_model() is called.
        self._preload_state_cache_shapes()

    def init_device(self) -> None:
        self.init_distributed_environment()
        # Set random seed.
        set_random_seed(self.model_config.seed)

    def _preload_state_cache_shapes(self) -> None:
        """Read the IR once and keep its type and SSM/conv state shapes for
        the loader, which transforms the same ov.Model in place."""
        ir_path = find_model_ir_path(self.model_config.model)
        if ir_path is None:
            return

        try:
            ov_model = self.ov_core.read_model(str(ir_path))
        except (RuntimeError, FileNotFoundError) as e:
            logger.warning("Failed to preload %s: %r", ir_path, e)
            return
        self._preloaded_model_type, self._preloaded_ssm_state_shapes = (
            detect_model_type_and_shapes(ov_model))
        self._preloaded_ov_model = ov_model

    def load_model(self):
        self.model_runner.load_model(
            preloaded_model_type=self._preloaded_model_type,
            preloaded_ssm_state_shapes=self._preloaded_ssm_state_shapes,
            preloaded_ov_model=self._preloaded_ov_model,
        )
        # Release reference; loader consumes it and applies in-place PA transformation.
        self._preloaded_ov_model = None

        model = self.model_runner.get_model()
        compiled_model = model.ov_request.get_compiled_model()

        # OpenVINO 2027.0 reports the block size its PagedAttention kernels
        # use; block tables built for another size address the wrong tokens
        # without an error. Older versions do not report it.
        runtime_model = compiled_model.get_runtime_model()
        if runtime_model.has_rt_info("paged_attention_block_size"):
            ov_block_size = runtime_model.get_rt_info(
                "paged_attention_block_size").astype(int)
            if ov_block_size != KV_BLOCK_SIZE:
                raise RuntimeError(
                    f"OpenVINO PagedAttention uses {ov_block_size}-token "
                    f"blocks; this plugin builds block tables for "
                    f"{KV_BLOCK_SIZE}.")

        ssm_shapes = getattr(model, "ssm_state_shapes", {})
        self.ssm_cache_config = [shape for shape, dtype in ssm_shapes.get("ssm", [])]
        self.conv_cache_config = [shape for shape, dtype in ssm_shapes.get("conv", [])]
        self.ssm_cache_dtypes = [dtype for shape, dtype in ssm_shapes.get("ssm", [])]
        self.conv_cache_dtypes = [dtype for shape, dtype in ssm_shapes.get("conv", [])]

        new_key_cache_config = []
        new_value_cache_config = []
        new_conv_cache_config = []
        new_conv_cache_dtypes = []
        new_ssm_cache_config = []
        new_ssm_cache_dtypes = []
        self.index_cache_config = []
        for input_port in compiled_model.inputs:
            input_name = input_port.get_any_name()
            if input_name.startswith("key_cache."):
                self.cache_dtype = input_port.get_element_type().to_string()
                new_key_cache_config.append(input_port.get_partial_shape())
            elif input_name.startswith("value_cache."):
                new_value_cache_config.append(input_port.get_partial_shape())
            elif input_name.startswith("conv_state_table."):
                # PA transformation may change conv/SSM state precision
                # (e.g. f32 -> bf16); the preloaded (pre-transform) dtype is stale.
                new_conv_cache_config.append(input_port.get_partial_shape())
                new_conv_cache_dtypes.append(input_port.get_element_type().to_string())
            elif input_name.startswith(SSM_STATE_TABLES):
                new_ssm_cache_config.append(input_port.get_partial_shape())
                new_ssm_cache_dtypes.append(input_port.get_element_type().to_string())
            elif input_name.startswith(INDEX_CACHES):
                self.index_cache_config.append(
                    (input_name, input_port.get_partial_shape(),
                     input_port.get_element_type().to_string()))
        self._index_block_bytes = OpenVINOCacheEngine.get_index_cache_block_size(
            self.index_cache_config)
        # The MTP layer's KV cache is one more attention layer on the same
        # block table, so vLLM budgets its pages with the main layers'. A
        # Gemma-4 drafter reads the main layers' cache and adds none.
        self.model_runner.num_main_kv_layers = len(new_key_cache_config)
        if model.ov_mtp_compiled is not None and model.mtp_shared_kv is None:
            # The MTP layer's indexer caches share the block table too; the
            # prefix keeps their input names apart from the main model's.
            self.index_cache_config += [
                (MTP_CACHE_PREFIX + port.get_any_name(), port.get_partial_shape(),
                 port.get_element_type().to_string())
                for port in model.ov_mtp_compiled.inputs
                if port.get_any_name().startswith(INDEX_CACHES)]
            self._index_block_bytes = OpenVINOCacheEngine.get_index_cache_block_size(
                self.index_cache_config)
            for name, config in (("key_cache.0", new_key_cache_config),
                                 ("value_cache.0", new_value_cache_config)):
                port = model.ov_mtp_compiled.input(name)
                if port.get_element_type().to_string() != self.cache_dtype:
                    raise ValueError(
                        f"MTP {name} is {port.get_element_type()}, the main "
                        f"model's KV cache is {self.cache_dtype}.")
                config.append(port.get_partial_shape())
        self.key_cache_config = new_key_cache_config
        self.value_cache_config = new_value_cache_config
        if new_conv_cache_config:
            self.conv_cache_config = new_conv_cache_config
            self.conv_cache_dtypes = new_conv_cache_dtypes
        if new_ssm_cache_config:
            self.ssm_cache_config = new_ssm_cache_config
            self.ssm_cache_dtypes = new_ssm_cache_dtypes
        logger.info(
            "[OV-WORKER] key_cache=%d, value_cache=%d, "
            "ssm_cache=%d, conv_cache=%d, index_cache=%d",
            len(self.key_cache_config), len(self.value_cache_config),
            len(self.ssm_cache_config), len(self.conv_cache_config),
            len(self.index_cache_config),
        )
        self._configure_la_prefix_cache()

    def _configure_la_prefix_cache(self) -> None:
        """Hybrid-PA prefix caching keeps one conv/SSM checkpoint per scheduler
        block, so a prefix hit (always block-aligned) restores the recurrent
        state from the last hit block. A scheduler block spans
        ``kv_blocks_per_block`` OpenVINO KV blocks; that span is the
        checkpoint interval (OpenVINO GenAI's cache_interval)."""
        self._la_state_bytes = 0
        self._kv_blocks_per_block = 1
        if not (self._is_hybrid_pa_model()
                and self.cache_config.enable_prefix_caching
                and (self.ssm_cache_config or self.conv_cache_config)):
            return
        for shapes, dtypes in ((self.ssm_cache_config, self.ssm_cache_dtypes),
                               (self.conv_cache_config, self.conv_cache_dtypes)):
            for pshape, dtype in zip(shapes, dtypes):
                self._la_state_bytes += str_to_ov_type[dtype].size * math.prod(
                    dim.get_length() for dim in list(pshape)[1:])
        kv_block_bytes = OpenVINOCacheEngine.get_cache_block_size(
            self._kv_cache_dtype(), self.key_cache_config,
            self.value_cache_config) + self._index_block_bytes
        ov_block_size = self.cache_config.block_size
        multiplier = envs.VLLM_OPENVINO_LA_CACHE_INTERVAL_MULTIPLIER
        if multiplier < 0:
            multiplier = checkpoint_multiplier(
                self._la_state_bytes, kv_block_bytes,
                self.cache_config.openvino_kvcache_space_bytes,
                self.model_config.max_model_len / ov_block_size)
        elif multiplier == 0:
            multiplier = max(8, math.ceil(self._la_state_bytes / kv_block_bytes))
        self._kv_blocks_per_block = multiplier
        self.cache_config.block_size = ov_block_size * multiplier
        self.model_runner.configure_la_prefix_cache(
            self.cache_config.block_size, multiplier)
        logger.info(
            "[OV-WORKER] Hybrid-PA prefix caching: checkpoint every %d tokens "
            "(%d KV blocks of %d), checkpoint=%d bytes, KV block=%d bytes, "
            "state dtypes=%s",
            self.cache_config.block_size, multiplier, ov_block_size,
            self._la_state_bytes, kv_block_bytes,
            sorted(set(self.ssm_cache_dtypes) | set(self.conv_cache_dtypes)),
        )

    def _kv_cache_dtype(self) -> str:
        # Before the IR is compiled neither is known; OpenVINO defaults to f16.
        return (self.cache_dtype
                or getattr(self.cache_config, 'openvino_kv_dtype', None)
                or "fp16")

    def _validate_num_blocks(self, num_blocks: int) -> None:
        """Raise errors if the num_blocks is invalid."""
        if num_blocks <= 0:
            raise ValueError(
                "No available memory for the cache blocks. "
                "Try increasing `VLLM_OPENVINO_KVCACHE_SPACE` when "
                "initializing the engine.")

        max_seq_len = self.cache_config.block_size * num_blocks
        if self.model_config.max_model_len > max_seq_len:
            raise ValueError(
                f"The model's max seq len ({self.model_config.max_model_len}) "
                f"is larger than the maximum number of tokens that can be "
                f"stored in KV cache ({max_seq_len}). Try increasing "
                "`VLLM_OPENVINO_KVCACHE_SPACE` or decreasing `max_model_len` "
                "when initializing the engine.")

    def _init_cache_engine(self) -> None:
        detected_dtype = self._kv_cache_dtype()
        # IR-detected precision wins; cache_dtype stays a vLLM CacheDType
        # literal (validated during KV cache layout resolution).
        self.cache_config.openvino_kv_dtype = detected_dtype
        self.cache_config.cache_dtype = canonical_vllm_cache_dtype(detected_dtype)

        num_ssm_blocks = None
        is_hybrid_pa = self._is_hybrid_pa_model()
        if self._la_state_bytes:
            # One checkpoint per scheduler block, zeroed on a fresh prefill,
            # then the draft slots.
            num_blocks = self.cache_config.num_gpu_blocks
            num_ssm_blocks = num_blocks + num_state_slots(
                self.vllm_config, checkpoints=True)
            self.model_runner._first_temp_slot = num_blocks
            self.model_runner._conv_slot_free = list(
                range(num_blocks, num_ssm_blocks))
        elif is_hybrid_pa and (self.ssm_cache_config or self.conv_cache_config):
            num_ssm_blocks = num_state_slots(self.vllm_config)
            logger.info(
                "[OV-WORKER] Hybrid-PA model: conv/SSM physical slots=%d "
                "(scheduler blocks=%d)",
                num_ssm_blocks, self.cache_config.num_gpu_blocks,
            )

        self.cache_engine = OpenVINOCacheEngine(
            self.cache_config,
            self.key_cache_config,
            self.value_cache_config,
            self.ssm_cache_config,
            self.conv_cache_config,
            self.ssm_cache_dtypes,
            self.conv_cache_dtypes,
            num_ssm_blocks,
            kv_blocks_per_block=self._kv_blocks_per_block,
            zero_state=not self._la_state_bytes,
            index_cache_config=self.index_cache_config,
        )
        self.kv_cache = self.cache_engine.kv_cache
        self._set_index_caches(self.cache_engine.index_cache)
        self.model_runner.kv_caches = self.kv_cache
        self.model_runner.ssm_caches = self.cache_engine.ssm_cache
        self.model_runner.conv_caches = self.cache_engine.conv_cache
        bind_kv_cache({}, self.compilation_config.static_forward_context, [])
        self.model_runner.block_size = self.cache_engine.block_size

        if self.kv_cache is None:
            raise RuntimeError("kv_cache was not initialized by _init_cache_engine")

    def _set_index_caches(self, caches: list[tuple[str, ov.Tensor]]) -> None:
        runner = self.model_runner
        runner.index_caches = [(name, t) for name, t in caches
                               if not name.startswith(MTP_CACHE_PREFIX)]
        runner.mtp_index_caches = [(name[len(MTP_CACHE_PREFIX):], t)
                                   for name, t in caches
                                   if name.startswith(MTP_CACHE_PREFIX)]

    def get_model(self) -> nn.Module:
        return self.model_runner.get_model()

    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
    ) -> ModelRunnerOutput | None:
        if scheduler_output.total_num_scheduled_tokens == 0:
            # The step after the last request finishes schedules nothing but
            # carries finished_req_ids once; update states as upstream does.
            self.model_runner._update_states(scheduler_output)
            return ModelRunnerOutput(
                req_ids=[],
                sampled_token_ids=[],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=None,
            )
        new_block_ids_to_zero = scheduler_output.new_block_ids_to_zero
        if new_block_ids_to_zero and not isinstance(new_block_ids_to_zero[0], int):
            # vLLM #71224 sends one list per KV cache group; the plugin has one.
            new_block_ids_to_zero = [b for ids in new_block_ids_to_zero for b in ids]
        if new_block_ids_to_zero and self.kv_cache:
            num_blocks = self.kv_cache[0][0].shape[0]
            ratio = self._kv_blocks_per_block
            valid_ids = (np.asarray(new_block_ids_to_zero, dtype=np.int64)[:, None]
                         * ratio + np.arange(ratio)).ravel()
            valid_ids = valid_ids[valid_ids < num_blocks]
            if valid_ids.size:
                for key_cache, value_cache in self.kv_cache:
                    key_cache.data[valid_ids] = 0
                    value_cache.data[valid_ids] = 0
                for _, index_cache in self.cache_engine.index_cache:
                    index_cache.data[valid_ids] = 0
        self.model_runner.execute_model(scheduler_output)
        return None

    def sample_tokens(self, grammar_output) -> ModelRunnerOutput:
        return self.model_runner.sample_tokens(grammar_output)

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self.model_runner.take_draft_token_ids()

    def init_distributed_environment(self) -> None:
        """Initialize the distributed environment."""

        parallel_config = self.parallel_config
        rank = self.rank
        distributed_init_method = self.distributed_init_method
        init_distributed_environment(
            world_size=parallel_config.world_size,
            rank=rank,
            distributed_init_method=distributed_init_method,
            backend="gloo",
        )

        # A small all_reduce for warmup.
        torch.distributed.all_reduce(torch.zeros(1).cpu())

        ensure_model_parallel_initialized(
            parallel_config.tensor_parallel_size,
            parallel_config.pipeline_parallel_size,
        )

    def get_cache_block_size_bytes(self) -> int:
        """Return the size in bytes of a single KV cache block."""
        if self._la_state_bytes:
            return (OpenVINOCacheEngine.get_cache_block_size(
                self._kv_cache_dtype(), self.key_cache_config,
                self.value_cache_config,
            ) + self._index_block_bytes) * self._kv_blocks_per_block \
                + self._la_state_bytes
        # Without checkpoints, Hybrid-PA conv/SSM state is a separate
        # fixed-size slot pool (see _conv_reservation_bytes), not per block.
        return OpenVINOCacheEngine.get_cache_block_size(
            self._kv_cache_dtype(),
            self.key_cache_config,
            self.value_cache_config,
            block_size=self.cache_config.block_size,
        ) + self._index_block_bytes

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        """Get specifications for KV cache implementation."""
        key_cache_config = self.key_cache_config
        value_cache_config = self.value_cache_config
        block_size = self.cache_config.block_size
        # Must resolve identically to determine_available_memory(): prefer the
        # actual compiled model's key_cache.N dtype over the unresolved
        # "dynamic"/unresolved cache_config.cache_dtype, or block sizing
        # here diverges from actual cache allocation and corrupts memory
        # under concurrency.
        cache_type = self._kv_cache_dtype()
        if cache_type not in str_to_torch_type:
            raise ValueError(f"Unexpected cache type {cache_type!r}")
        kv_cache_spec = {}

        logger.info(
            "[OV-WORKER] get_kv_cache_spec: key=%d, value=%d, "
            "ssm=%d, conv=%d, block_size=%d, cache_type=%s",
            len(key_cache_config), len(value_cache_config),
            len(self.ssm_cache_config), len(self.conv_cache_config),
            block_size, cache_type,
        )

        # Hybrid-PA checkpoints and indexer caches live in the attention
        # blocks' pages so vLLM sizes the block pool for KV + one conv/SSM
        # checkpoint + the indexer rows per block.
        page_size_padded = None
        if (self._la_state_bytes or self._index_block_bytes) and key_cache_config:
            page_size_padded = -(-self.get_cache_block_size_bytes()
                                 // len(key_cache_config))
        for idx, (key_cache_shape, value_cache_shape) in enumerate(zip(key_cache_config, value_cache_config)):
            spec = AttentionSpec(
                block_size=block_size,
                num_kv_heads=max(key_cache_shape[1].get_length(), value_cache_shape[1].get_length()),
                head_size=max(key_cache_shape[3].get_length(), value_cache_shape[3].get_length()),
                dtype=str_to_torch_type[cache_type],
                page_size_padded=page_size_padded)
            if page_size_padded is None:
                # u8 keys carry their per-channel scale/zero-point as extra
                # rows ([heads, block + 8, head]), which the spec's
                # block x head page does not count; vLLM would then plan more
                # blocks than the pool budget holds.
                layer_bytes = OpenVINOCacheEngine.get_cache_block_size(
                    cache_type, [key_cache_shape], [value_cache_shape],
                    block_size=block_size)
                if layer_bytes > spec.page_size_bytes:
                    spec = dataclasses.replace(spec, page_size_padded=layer_bytes)
            kv_cache_spec[str(idx)] = spec

        # Hybrid-PA conv/SSM state lives in a private slot pool in the model
        # runner (or in the blocks' padded pages with checkpoints), not in a
        # MambaSpec: vLLM stripes >6 mamba layers across multiple block
        # tables, but the model has one shared set of state-table inputs.
        return kv_cache_spec

    def get_kv_cache_layer_configs(self):
        """vLLM (#61452) asks for the spec plus its allocation policy."""
        from vllm.v1.core.single_type_kv_cache_manager import (  # noqa: PLC0415
            FullAttentionManager)
        return {name: FullAttentionManager.layer_config(spec)
                for name, spec in self.get_kv_cache_spec().items()}

    def determine_available_memory(self) -> int:
        """Determines how much memory is needed for KV-cache
        """
        cache_dtype = self._kv_cache_dtype()
        self.cache_config.openvino_kv_dtype = cache_dtype
        self.cache_config.cache_dtype = canonical_vllm_cache_dtype(cache_dtype)
        cache_block_size = self.get_cache_block_size_bytes()
        kv_space = getattr(self.cache_config, 'openvino_kvcache_space_bytes', 0)
        logger.info(
            "[OV-WORKER] determine_available_memory: cache_dtype=%s, "
            "cache_block_size=%d bytes, kv_space=%d bytes",
            cache_dtype, cache_block_size, kv_space,
        )
        # Post-load RSS recheck: the initial budget (set in
        # check_and_update_config before model load) used .bin file sizes to
        # estimate model RAM, which understates compiled-model overhead (IR
        # graph parsing, PA/Gather-before-matmul transformation ops, OV
        # compilation artifacts). Now that the model is compiled and in memory
        # we can measure actual RSS and size the KV cache budget from it.
        # Two ordering facts matter for the measurement: the warmup runs first
        # because the CPU plugin repacks weights into anonymous memory on the
        # first infer, and only the anonymous part is compared against the
        # limit because the kernel reclaims the memory-mapped weights under
        # pressure (on the 26B VmRSS reads 30.6 GB of which 16.9 GB is
        # anonymous).
        from vllm_openvino.utils import (  # noqa: PLC0415
            get_process_rss_bytes, get_process_anon_rss_bytes,
            detect_memory_limit, format_memory_size)
        from vllm_openvino.platform import (  # noqa: PLC0415
            KV_CACHE_MEMORY_MARGIN_BYTES, KV_CACHE_MIN_BYTES,
            apiserver_overhead_bytes, auto_kv_cache_bytes)
        self._warm_up_before_sizing()
        rss = get_process_anon_rss_bytes() or get_process_rss_bytes()
        effective_limit = detect_memory_limit()
        if rss > 0:
            logger.info(
                "[OV-WORKER] Post-load anon RSS %s, VmRSS %s",
                format_memory_size(rss),
                format_memory_size(get_process_rss_bytes()))
        else:
            logger.warning(
                "[OV-WORKER] Could not measure process memory after model "
                "load; keeping the startup KV pool estimate (%s), which "
                "does not include the CPU plugin's weight repack. Set "
                "VLLM_OPENVINO_KVCACHE_SPACE explicitly if the container "
                "is close to its memory limit.",
                format_memory_size(
                    self.cache_config.openvino_kvcache_space_bytes))
        if rss > 0 and envs.VLLM_OPENVINO_KVCACHE_SPACE == 0:
            kvcache_before = self.cache_config.openvino_kvcache_space_bytes
            kvcache_after = auto_kv_cache_bytes(rss, self.model_config)
            self.cache_config.openvino_kvcache_space_bytes = kvcache_after
            logger.info(
                "[OV-WORKER] Auto-sized KV pool %s -> %s",
                format_memory_size(kvcache_before),
                format_memory_size(kvcache_after))
        elif rss > 0 and effective_limit is not None:
            api_overhead = apiserver_overhead_bytes(self.model_config)
            available = (effective_limit - rss - api_overhead
                         - KV_CACHE_MEMORY_MARGIN_BYTES)
            kvcache_now = self.cache_config.openvino_kvcache_space_bytes
            if kvcache_now > available:
                fitted = max(KV_CACHE_MIN_BYTES, available)
                logger.warning(
                    "[OV-WORKER] Post-load anon RSS %s + %s APIServer "
                    "overhead (limit %s) "
                    "leaves only %s for KV cache (initially %s); reducing "
                    "pool to avoid OOM. Increase container memory limit or "
                    "set VLLM_OPENVINO_KVCACHE_SPACE.",
                    format_memory_size(rss),
                    format_memory_size(api_overhead),
                    format_memory_size(effective_limit),
                    format_memory_size(max(0, available)),
                    format_memory_size(kvcache_now))
                self.cache_config.openvino_kvcache_space_bytes = fitted
        conv_reservation = (self._conv_reservation_bytes()
                            if self._is_hybrid_pa_model() else 0)
        original_space_bytes = self.cache_config.openvino_kvcache_space_bytes
        num_device_blocks = int(
            max(0, original_space_bytes - conv_reservation) // cache_block_size)
        logger.info(
            "[OV-WORKER] determine_available_memory: num_device_blocks=%d",
            num_device_blocks)
        self._warn_if_pool_cannot_serve_one_request(
            num_device_blocks, cache_block_size, original_space_bytes,
            conv_reservation)
        return num_device_blocks * cache_block_size

    def _warn_if_pool_cannot_serve_one_request(
            self, num_device_blocks: int, cache_block_size: int,
            pool_bytes: int, conv_reservation: int) -> None:
        """Explain an undersized pool before vLLM rejects the engine.

        vLLM raises its own ValueError when the pool cannot hold one
        ``max_model_len`` request, but its message suggests raising
        ``gpu_memory_utilization``, which the OpenVINO backend ignores. Log the
        levers that actually change this pool's size instead.
        """
        blocks_per_request = math.ceil(
            self.model_config.max_model_len / self.cache_config.block_size)
        if num_device_blocks >= blocks_per_request:
            return
        if num_device_blocks and self.model_config.original_max_model_len == -1:
            return  # vLLM shortens the length to the pool.
        from vllm_openvino.utils import format_memory_size  # noqa: PLC0415
        from vllm_openvino.platform import (  # noqa: PLC0415
            APISERVER_OVERHEAD_BYTES, GIB_BYTES, KV_CACHE_MEMORY_MARGIN_BYTES,
            apiserver_overhead_bytes)
        api_overhead = apiserver_overhead_bytes(self.model_config)
        explicit_space = (
            envs.VLLM_OPENVINO_KVCACHE_SPACE > 0
            and pool_bytes >= int(envs.VLLM_OPENVINO_KVCACHE_SPACE * GIB_BYTES))
        remedies = []
        if not explicit_space:
            remedies.append(
                "lower --max-num-batched-tokens (%d; the prefill buffers it "
                "sizes are part of the runtime baseline)"
                % self.scheduler_config.max_num_batched_tokens)
        if conv_reservation:
            from vllm_openvino.worker_v1.openvino_model_runner_v1 import (  # noqa: PLC0415
                num_state_slots)
            cause = (
                "The %s pool first reserves %s for %d conv/SSM state slots "
                "(scaled by --max-num-seqs, %d)"
                % (format_memory_size(pool_bytes),
                   format_memory_size(conv_reservation),
                   num_state_slots(self.vllm_config,
                                   checkpoints=bool(self._la_state_bytes)),
                   self.scheduler_config.max_num_seqs))
            remedies.append("lower --max-num-seqs")
        elif explicit_space:
            cause = ("VLLM_OPENVINO_KVCACHE_SPACE=%g sets the pool to %s"
                     % (envs.VLLM_OPENVINO_KVCACHE_SPACE,
                        format_memory_size(pool_bytes)))
        else:
            cause = (
                "The memory limit leaves nothing above the runtime baseline, "
                "the %s APIServer budget and the %s headroom"
                % (format_memory_size(api_overhead),
                   format_memory_size(KV_CACHE_MEMORY_MARGIN_BYTES)))
        if self._la_state_bytes and self._kv_blocks_per_block > 1:
            remedies.append(
                "set VLLM_OPENVINO_LA_CACHE_INTERVAL_MULTIPLIER=0 to coarsen "
                "the conv/SSM checkpoints (currently one %s checkpoint every "
                "%d tokens)"
                % (format_memory_size(self._la_state_bytes),
                   self.cache_config.block_size))
        if api_overhead > APISERVER_OVERHEAD_BYTES:
            remedies.append(
                "serve text only with --language-model-only or "
                "--limit-mm-per-prompt '{\"image\":0,\"video\":0}' to drop the "
                "vision APIServer budget (image requests then fail with HTTP 400)")
        remedies.append(
            "lower --max-model-len or raise VLLM_OPENVINO_KVCACHE_SPACE"
            if explicit_space else
            "lower --max-model-len, raise the container memory limit, or set "
            "VLLM_OPENVINO_KVCACHE_SPACE explicitly")
        logger.warning(
            "[OV-WORKER] KV pool holds %d blocks of %s (%s) but one request at "
            "--max-model-len %d needs %d blocks (%s); vLLM will refuse to "
            "start. %s. Try: %s.",
            num_device_blocks, format_memory_size(cache_block_size),
            format_memory_size(num_device_blocks * cache_block_size),
            self.model_config.max_model_len, blocks_per_request,
            format_memory_size(blocks_per_request * cache_block_size),
            cause, "; ".join(remedies))

    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        """Allocate OpenVINO KV cache with the specified kv_cache_config."""
        self._validate_num_blocks(kv_cache_config.num_blocks)
        self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks
        self._init_cache_engine()

    def compile_or_warm_up_model(self) -> CompilationTimes:
        # OpenVINO compiles in load_model() and determine_available_memory()
        # runs the warmup; callers ignore the return value.
        from vllm_openvino.utils import (  # noqa: PLC0415
            get_process_anon_rss_bytes, get_cgroup_memory_usage_bytes,
            format_memory_size)
        from vllm_openvino.platform import (  # noqa: PLC0415
            apiserver_overhead_bytes)
        rss_after = get_process_anon_rss_bytes()
        cgroup_after = get_cgroup_memory_usage_bytes()
        if rss_after > 0:
            logger.info(
                "[OV-WARMUP] Anon RSS after warmup: %s (EngineCore), "
                "%s (container anon)",
                format_memory_size(rss_after),
                format_memory_size(cgroup_after)
                if cgroup_after > 0 else "unknown")
        if rss_after > 0 and cgroup_after > rss_after:
            observed = cgroup_after - rss_after
            logger.info(
                "[OV-WARMUP] APIServer footprint: observed %s, "
                "budgeted %s.",
                format_memory_size(observed),
                format_memory_size(
                    apiserver_overhead_bytes(self.model_config)))
        return CompilationTimes(language_model=0.0, encoder=0.0)

    def _warm_up_before_sizing(self) -> None:
        """Run the PA warmup against a throwaway 1-block cache.

        Called before the post-load memory measurement so the measured baseline
        includes the CPU plugin's first-infer weight repack.
        """
        prompt_len = min(self.scheduler_config.max_num_batched_tokens,
                         self.model_config.max_model_len - 2)
        warmup_prompts = [([0] * (prompt_len + 1), [])]
        if image_input_enabled(self.model_config):
            image_prompt = self._image_warmup_prompt()
            # The encoder runs on the whole image; the LM prefills only the
            # first step of a longer prompt, as chunked prefill would.
            max_image_prompt = min(max(prompt_len + 1, IMAGE_WARMUP_MAX_TOKENS),
                                   self.model_config.max_model_len - 1)
            if len(image_prompt[0]) <= max_image_prompt:
                warmup_prompts.append(image_prompt)
            else:
                logger.info("[OV-WARMUP] Skipping image warmup: dummy image "
                            "prompt has %d tokens, above %d",
                            len(image_prompt[0]), max_image_prompt)
        tmp_cache_config = copy.copy(self.cache_config)
        max_warmup_tokens = max(min(len(ids), prompt_len + 1)
                                for ids, _ in warmup_prompts)
        tmp_cache_config.num_gpu_blocks = math.ceil(
            max_warmup_tokens / self.cache_config.block_size) + 1
        # Without checkpoints the warmup request holds slot 0 only (it
        # schedules no drafts), so one slot suffices.
        num_state = (tmp_cache_config.num_gpu_blocks if self._la_state_bytes
                     else 1)
        engine = OpenVINOCacheEngine(
            tmp_cache_config,
            self.key_cache_config,
            self.value_cache_config,
            self.ssm_cache_config,
            self.conv_cache_config,
            self.ssm_cache_dtypes,
            self.conv_cache_dtypes,
            num_state,
            kv_blocks_per_block=self._kv_blocks_per_block,
            zero_state=not self._la_state_bytes,
            index_cache_config=self.index_cache_config,
        )
        runner = self.model_runner
        prev_kv, prev_ssm, prev_conv, prev_index = (
            runner.kv_caches, runner.ssm_caches, runner.conv_caches,
            runner.index_caches)
        prev_block_size = runner.block_size
        prev_free_slots = runner._conv_slot_free
        runner.kv_caches = engine.kv_cache
        runner.ssm_caches = engine.ssm_cache
        runner.conv_caches = engine.conv_cache
        prev_mtp_index = runner.mtp_index_caches
        self._set_index_caches(engine.index_cache)
        runner.block_size = engine.block_size
        if not self._la_state_bytes:
            runner._conv_slot_free = [0]
        try:
            warmup_start = time.perf_counter()
            for prompt_token_ids, mm_features in warmup_prompts:
                self._warm_up_paged_attention(
                    prompt_token_ids, mm_features, prompt_len)
            runner._step_stats.reset()
            logger.info("[OV-WARMUP] PagedAttention warmup took %.2f s",
                        time.perf_counter() - warmup_start)
        finally:
            runner.kv_caches, runner.ssm_caches, runner.conv_caches = (
                prev_kv, prev_ssm, prev_conv)
            runner.index_caches = prev_index
            runner.mtp_index_caches = prev_mtp_index
            runner.block_size = prev_block_size
            runner._conv_slot_free = prev_free_slots
            del engine  # release the throwaway cache before the measurement

    def _image_warmup_prompt(self) -> tuple[list[int], list[MultiModalFeatureSpec]]:
        processor = MULTIMODAL_REGISTRY.create_processor(self.model_config)
        dummy = processor.get_dummy_mm_inputs(
            {"image": 1}, scheduler_config=self.scheduler_config)
        features = [
            MultiModalFeatureSpec(
                data=item,
                modality="image",
                identifier=f"__warmup_image_{i}__",
                mm_position=position,
            )
            for i, (item, position) in enumerate(zip(
                dummy["mm_kwargs"]["image"], dummy["mm_placeholders"]["image"]))
        ]
        return list(dummy["prompt_token_ids"]), features

    def _warm_up_paged_attention(
        self, prompt_token_ids: list[int],
        mm_features: list[MultiModalFeatureSpec],
        max_prefill_tokens: int | None = None,
    ) -> None:
        """Run one prefill step, and a decode step when the prefill covers the
        whole prompt, to warm kernels before measurement."""
        from vllm.v1.core.sched.output import CachedRequestData
        runner = self.model_runner
        total_len = len(prompt_token_ids)
        num_prefill = total_len - 1
        if max_prefill_tokens is not None:
            num_prefill = min(num_prefill, max_prefill_tokens)
        params = SamplingParams(temperature=0.0, max_tokens=2)
        num_warmup_blocks = math.ceil((num_prefill + 1) / runner.block_size)
        blocks = list(range(num_warmup_blocks))
        # vLLM after 0.36.0 (#75084) sends new requests' blocks as int32
        # arrays in `packed_block_ids`; `block_ids` became a read-only view.
        if "packed_block_ids" in NewRequestData.__dataclass_fields__:
            block_kwargs = {"packed_block_ids": (array("i", blocks), )}
        else:
            block_kwargs = {"block_ids": (blocks, )}

        def step(req_id, num_computed, num_tokens, finished, features):
            new_req = NewRequestData(
                req_id=req_id,
                prompt_token_ids=prompt_token_ids,
                prefill_token_ids=prompt_token_ids,
                mm_features=features,
                sampling_params=params,
                pooling_params=None,
                num_computed_tokens=num_computed,
                lora_request=None,
                **block_kwargs,
            )
            return SchedulerOutput(
                scheduled_new_reqs=[new_req],
                scheduled_cached_reqs=CachedRequestData.make_empty(),
                num_scheduled_tokens={req_id: num_tokens},
                total_num_scheduled_tokens=num_tokens,
                scheduled_spec_decode_tokens={},
                scheduled_encoder_inputs=(
                    {req_id: list(range(len(features)))} if features else {}),
                finished_req_ids=finished,
                free_encoder_mm_hashes=[],
                num_spec_tokens_to_schedule=runner._num_spec_tokens,
            )

        try:
            runner.execute_model(step("__warmup_prefill__", 0, num_prefill,
                                      set(), mm_features))
            runner.sample_tokens(None)
            if num_prefill == total_len - 1:
                runner.execute_model(step("__warmup_decode__", total_len - 1, 1,
                                          {"__warmup_prefill__"}, []))
                runner.sample_tokens(None)
        finally:
            runner._update_states(SchedulerOutput(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=CachedRequestData.make_empty(),
                num_scheduled_tokens={},
                total_num_scheduled_tokens=0,
                scheduled_spec_decode_tokens={},
                scheduled_encoder_inputs={},
                finished_req_ids={"__warmup_prefill__", "__warmup_decode__"},
                free_encoder_mm_hashes=[f.identifier for f in mm_features],
            ))

    def update_max_model_len(self, max_model_len: int) -> None:
        """--max-model-len -1 was fitted to the KV pool."""
        self.model_config.max_model_len = max_model_len
        if self.model_runner.drafter is not None:
            self.model_runner.drafter.max_model_len = max_model_len

    def _is_hybrid_pa_model(self) -> bool:
        model = getattr(self.model_runner, 'model', None)
        return getattr(model, '_has_linear_attention_inputs', False)


    def _conv_reservation_bytes(self) -> int:
        if not self.conv_cache_config and not self.ssm_cache_config:
            return 0
        num_conv_slots = num_state_slots(
            self.vllm_config, checkpoints=bool(self._la_state_bytes))
        per_slot_bytes = OpenVINOCacheEngine.get_cache_block_size(
            self._kv_cache_dtype(),
            [], [],
            self.ssm_cache_config, self.conv_cache_config,
            ssm_cache_dtypes=self.ssm_cache_dtypes,
            conv_cache_dtypes=self.conv_cache_dtypes)
        return per_slot_bytes * num_conv_slots

    def get_supported_tasks(self) -> tuple[str, ...]:
        return ('generate',)

    def list_loras(self) -> set[int]:
        raise NotImplementedError("LoRA is not supported.")

    def pin_lora(self, lora_id: int) -> bool:
        raise NotImplementedError("LoRA is not supported.")

    def remove_lora(self, lora_id: int) -> bool:
        raise NotImplementedError("LoRA is not supported.")

    def add_lora(self, lora_request: LoRARequest) -> bool:
        raise NotImplementedError("LoRA is not supported.")

    def shutdown(self) -> None:
        logger.info("[OV-WORKER] Shutting down OpenVINO worker")
        model = getattr(self.model_runner, 'model', None)
        if model is not None and hasattr(model, 'shutdown'):
            model.shutdown()

    def determine_num_available_blocks(self) -> tuple[int, int]:
        raise NotImplementedError(
            "Use determine_available_memory() instead. "
            "This method is not used in V1 engine."
        )
