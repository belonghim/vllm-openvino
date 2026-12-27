# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: SIM117
import json
import operator
import os
import re
import time
from collections import OrderedDict
from pathlib import Path
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import openvino as ov
import openvino.properties as props
import openvino.properties.hint as hints
import torch

from openvino._offline_transformations import paged_attention_transformation
from torch import nn
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.v1.outputs import SamplerOutput

import vllm_openvino.envs as envs
from vllm_openvino.sampler import OpenVINOSampler, SamplingMetadata
from vllm_openvino.utils import (NGRAM_EMBEDDINGS_IR, cpu_thread_limit,
                                 format_memory_size, image_input_enabled,
                                 model_weights_bytes)

logger = init_logger(__name__)


def has_op_with_type(function: ov.Model, type_name: str):
    for op in function.get_ops():
        if op.get_type_name() == type_name:
            return True
    return False


ATTENTION_ONLY = "attention_only"
HYBRID_MAMBA = "hybrid_mamba"
MTP_IR = "openvino_mtp_model.xml"
# SSM state inputs after the PA transformation: GatedDeltaNet (Qwen3.5) and
# Mamba2 (Nemotron-H). Both page through the la.* slots like conv state.
SSM_STATE_TABLES = ("gated_delta_state_table.", "selective_ssm_state_table.")
# PagedQSAIndexer caches (Qwen4 sparse attention): per attention layer, paged
# with the KV cache's block table.
INDEX_CACHES = ("index_key_cache.", "index_block_rope_cache.",
                "block_index_keys_cache.")


def detect_model_type_and_shapes(ov_model: ov.Model) -> tuple[str, dict[str, list]]:
    """Model type and SSM/conv state shapes from ReadValue variable IDs.

    'ssm' or 'conv' in a var_id marks HYBRID_MAMBA (Qwen3.5, LFM2.5); any
    other model, stateful KV exports included (e.g. Gemma-4), is
    ATTENTION_ONLY. OpenVINO GenAI uses the state rank (3D=SSM, 4D=KV)
    instead (PR #3359), but Qwen3.5 SSM states export as 4D, so the name is
    more robust.
    """
    ssm_shapes = []
    conv_shapes = []
    for op in ov_model.get_ops():
        if op.get_type_name() != "ReadValue":
            continue
        var_id = op.get_variable_id()
        if "ssm" in var_id:
            ssm_shapes.append((op.output(0).get_partial_shape(), op.get_element_type().to_string()))
        elif "conv" in var_id:
            conv_shapes.append((op.output(0).get_partial_shape(), op.get_element_type().to_string()))
    model_type = HYBRID_MAMBA if ssm_shapes or conv_shapes else ATTENTION_ONLY
    return model_type, {"ssm": ssm_shapes, "conv": conv_shapes}


def apply_paged_attention_transformation(model: ov.Model, model_type: str) -> None:
    """Attention layers become PagedAttention; on HYBRID_MAMBA models the
    conv/SSM layers become a linear-attention paged state (la.* with
    conv_state_table.* and, for true SSM state, one of SSM_STATE_TABLES)."""
    if not (has_op_with_type(model, "ScaledDotProductAttention")
            or has_op_with_type(model, "SparseAttention")):
        raise ValueError(
            "The model has no ScaledDotProductAttention or SparseAttention "
            "ops, so it cannot be transformed to PagedAttention. Re-export "
            "the model with SDPA.")
    declares_position_ids = any(p.get_friendly_name() == "position_ids"
                                for p in model.get_parameters())
    paged_attention_transformation(
        model,
        allow_adaptive_rkv=False,
        allow_cache_rotation=False,
    )
    # An IR that declares position_ids but builds RoPE positions from the
    # sequence length leaves it unused; under PagedAttention every token of a
    # step then gets the same position (Qwen3.5 text-only export,
    # openvino#39652). NoPE models (Nemotron-H) declare none and pass.
    if declares_position_ids and any(
            p.get_friendly_name() == "position_ids"
            and not p.output(0).get_target_inputs()
            for p in model.get_parameters()):
        raise ValueError(
            "The model does not use its position_ids input after the "
            "PagedAttention transformation, so rotary positions would be "
            "wrong. Qwen3.5 text-only exports hit this (openvino#39652 does "
            "not match current optimum-intel exports); export the multimodal "
            "model instead.")
    move_conv_swish_before_unsqueeze(model)
    squeeze_conv_gate_multiplies(model)
    if model_type == HYBRID_MAMBA:
        logger.info(
            "Hybrid model: applied PagedAttention transformation "
            "(attention layers -> PagedAttention, conv/SSM layers -> "
            "linear attention paged state).")


def move_conv_swish_before_unsqueeze(model: ov.Model) -> None:
    """PagedCausalConv1D -> Unsqueeze -> Swish becomes PagedCausalConv1D ->
    Swish -> Unsqueeze. On the dynamic [tokens, channels, 1] shape the CPU
    plugin calls its eltwise kernel once per element (it works along the last
    dim and does not collapse dims of dynamic shapes): 18 such Swish ops took
    303 of 1707 ms of a Qwen3.5-0.8B prefill, 31 ms on [tokens, channels]."""
    for op in model.get_ops():
        if op.get_type_name() != "Swish" or op.get_input_size() != 1:
            continue
        unsqueeze = op.input_value(0).get_node()
        if (unsqueeze.get_type_name() != "Unsqueeze"
                or unsqueeze.input_value(0).get_node().get_type_name()
                != "PagedCausalConv1D"
                or len(unsqueeze.output(0).get_target_inputs()) != 1):
            continue
        swish = ov.opset8.swish(unsqueeze.input_value(0))
        moved = ov.opset8.unsqueeze(swish, unsqueeze.input_value(1))
        for target in list(op.output(0).get_target_inputs()):
            target.replace_source_output(moved.output(0))


def squeeze_conv_gate_multiplies(model: ov.Model) -> None:
    """LFM short-conv gates multiply [tokens, channels, 1] tensors: B * x
    feeds Transpose -> Reshape -> PagedCausalConv1D, and C * y takes the
    conv output through an Unsqueeze. Same per-element eltwise calls as above;
    computing them on [tokens, channels] gives the same values and +5-7%
    prefill on LFM3-1.7B."""
    def feeds_conv(op) -> bool:
        users = list(op.output(0).get_target_inputs())
        if len(users) != 1 or users[0].get_node().get_type_name() != "Transpose":
            return False
        users = list(users[0].get_node().output(0).get_target_inputs())
        return (len(users) == 1
                and users[0].get_node().get_type_name() == "Reshape"
                and any(t.get_node().get_type_name() == "PagedCausalConv1D"
                        for t in users[0].get_node().output(0).get_target_inputs()))

    def from_conv(value) -> bool:
        node = value.get_node()
        return (node.get_type_name() == "Unsqueeze"
                and node.input_value(0).get_node().get_type_name() == "PagedCausalConv1D")

    axis = ov.opset8.constant(np.array([2], dtype=np.int64))
    for op in model.get_ops():
        if op.get_type_name() != "Multiply":
            continue
        shape = op.get_output_partial_shape(0)
        if (shape.rank.is_dynamic or shape.rank.get_length() != 3
                or shape[2] != ov.Dimension(1)
                or any(op.get_input_partial_shape(i) != shape for i in range(2))):
            continue
        a, b = op.input_value(0), op.input_value(1)
        if not (feeds_conv(op) or from_conv(a) or from_conv(b)):
            continue
        product = ov.opset8.multiply(ov.opset8.squeeze(a, axis),
                                     ov.opset8.squeeze(b, axis))
        moved = ov.opset8.unsqueeze(product, axis)
        for target in list(op.output(0).get_target_inputs()):
            target.replace_source_output(moved.output(0))


def find_llm_matmul(model: ov.Model):
    last_node = model.output(0).get_node().input_value(0).get_node()

    # PagedAttention moves all tokens to the batch dimension.
    slice_gather_dim = 0
    last_node_type = last_node.get_type_name()
    matmul = last_node
    if last_node_type == "MatMul":
        # Matmul -> Result
        return matmul, slice_gather_dim
    elif last_node_type == "Add":
        # Matmul -> Add -> Result
        matmul = last_node.input_value(0).node
    elif last_node_type == "Transpose":
        # Matmul -> Transpose -> Result
        matmul = last_node.input_value(0).node
        order = last_node.input_value(1).node.data
        slice_gather_dim = order[slice_gather_dim]
    elif last_node_type == "Multiply":
        # MatMul -> [Multiply ->] Divide -> Tanh -> Multiply -> Result; the
        # inner Multiply is Muse Glimmer's output_multiplier.
        multiply = last_node
        tanh = multiply.input_value(0).node
        if tanh.get_type_name() == "Tanh":
            divide = tanh.input_value(0).node
            if divide.get_type_name() == "Divide":
                matmul = divide.input_value(0).node
                if matmul.get_type_name() == "Multiply":
                    matmul = matmul.input_value(0).node
    if matmul.get_type_name() != "MatMul":
        raise ValueError(
            f"Could not find MatMul in model output. "
            f"Last node type: '{last_node_type}'. "
            "Supported output patterns: MatMul, Add->MatMul, "
            "Transpose->MatMul, Multiply->Tanh->Divide->[Multiply->]MatMul."
        )
    return matmul, slice_gather_dim


def _is_small_group_weight(op) -> bool:
    """A 4-bit weight [..., groups, group size] with a group size below 64;
    zero points have a last dim of 1."""
    return (op.get_type_name() == "Constant"
            and op.get_element_type() in (ov.Type.u4, ov.Type.i4)
            and len(op.shape) >= 3 and 1 < op.shape[-1] < 64)


def _sampled_tokens_indices() -> ov.op.Parameter:
    indices = ov.op.Parameter(ov.Type.i64, ov.PartialShape([-1]))
    indices.set_friendly_name("sampled_tokens_indices")
    indices.output(0).get_tensor().set_names({"sampled_tokens_indices"})
    return indices


def apply_gather_before_matmul_transformation(model: ov.Model):
    matmul, slice_gather_dim = find_llm_matmul(model)
    if matmul.get_type_name() == "MatMul" and matmul.input(0).get_partial_shape().rank == 3:
        indices = _sampled_tokens_indices()
        axis = ov.op.Constant(ov.Type.i64, ov.Shape([1]), [slice_gather_dim])
        gather = ov.opset8.gather(matmul.input_value(0), indices, axis)
        matmul.input(0).replace_source_output(gather.output(0))
        model.add_parameters([indices])


def _slice_weight_rows(weight: ov.Output, rows: np.ndarray) -> ov.Output | None:
    """Copy of a [rows, hidden] weight subgraph keeping the given rows:
    per-row constants (compressed weight, scales, zero points) are cut, so
    the copy stays a compressed weight. None if the subgraph has other ops
    than element-wise decompression or sub-byte constants."""
    total_rows = weight.get_partial_shape()[0].get_length()
    builders = {
        "Convert": lambda node, a: ov.opset8.convert(
            a, node.get_output_element_type(0)),
        "Subtract": lambda node, a, b: ov.opset8.subtract(a, b),
        "Multiply": lambda node, a, b: ov.opset8.multiply(a, b),
    }

    def clone(output: ov.Output) -> ov.Output | None:
        node = output.get_node()
        if node.get_type_name() == "Constant":
            shape = node.get_output_shape(0)
            if len(shape) == 0 or shape[0] != total_rows:
                return output
            if node.get_element_type().bitwidth < 8:
                return None
            new = ov.op.Constant(node.get_data()[rows])
        elif node.get_type_name() in builders:
            inputs = [clone(node.input_value(i))
                      for i in range(node.get_input_size())]
            if any(value is None for value in inputs):
                return None
            new = builders[node.get_type_name()](node, *inputs)
        else:
            return None
        return new.output(0)

    return clone(weight) if len(rows) < total_rows else None


def quantize_int4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric 4-bit values and f16 scales of a float [rows, groups, 64]
    weight. Each group takes the scale with the smallest squared error among
    those that clip its largest value by 0, 6 and 12%."""
    peak = weight.gather(-1, weight.abs().argmax(-1, keepdim=True))
    best_error = torch.full_like(peak, float("inf"))
    best_scale = torch.zeros_like(peak)
    for clip in (0, 0.06, 0.12):
        scale = (peak / -8 * (1 - clip)).half().float()
        values = (weight / scale).nan_to_num(0, 0, 0).round().clamp(-8, 7)
        error = (values * scale - weight).square().sum(-1, keepdim=True)
        better = error < best_error
        best_error = torch.where(better, error, best_error)
        best_scale = torch.where(better, scale, best_scale)
    values = (weight / best_scale).nan_to_num(0, 0, 0).round().clamp(-8, 7)
    return values.to(torch.int8), best_scale.half()


def requantize_lm_head_int4(model: ov.Model, ov_core: ov.Core) -> bool:
    """Replace the 8-bit lm_head weight by a 4-bit one in groups of 64.
    Returns False if the lm_head is not a per-row [vocab, hidden] weight of
    8 bits or more."""
    lm_head, _ = find_llm_matmul(model)
    weight = lm_head.input_value(1)
    num_rows, hidden = (dim.get_length() for dim in weight.get_partial_shape())
    if not lm_head.get_transpose_b() or hidden % 64:
        return False
    packed = np.empty((num_rows, hidden // 2), dtype=np.uint8)
    scales = np.empty((num_rows, hidden // 64, 1), dtype=np.float16)
    for start in range(0, num_rows, 2048):  # blocks that fit the CPU cache
        rows = np.arange(start, min(start + 2048, num_rows))
        part = _slice_weight_rows(weight, rows)
        if part is None:
            return False
        part = ov.opset8.convert(part, ov.Type.f32)
        floats = ov_core.compile_model(
            ov.Model([part], []), "CPU",
            {hints.inference_precision: ov.Type.f32, props.cache_dir: ""})([])[0]
        values, scale = quantize_int4(
            torch.from_numpy(floats).view(len(rows), -1, 64))
        nibbles = values.view(len(rows), -1).numpy().view(np.uint8) & 15
        packed[rows] = nibbles[:, 0::2] | nibbles[:, 1::2] << 4
        scales[rows] = scale.numpy()
    constant = ov.op.Constant(
        ov.Tensor(packed, ov.Shape([num_rows, hidden // 64, 64]), ov.Type.i4),
        shared_memory=False)
    scaled = ov.opset8.multiply(ov.opset8.convert(constant, ov.Type.f16),
                                ov.op.Constant(scales))
    reshaped = ov.opset8.reshape(
        scaled, np.array([num_rows, hidden], dtype=np.int64), False)
    lm_head.input(1).replace_source_output(
        ov.opset8.convert(reshaped, ov.Type.f32).output(0))
    model.validate_nodes_and_infer_types()
    return True


def _draft_token_ids(model_config: ModelConfig,
                     num_rows: int) -> np.ndarray | None:
    """Ascending token ids of the MTP draft lm_head: ids below
    VLLM_OPENVINO_MTP_DRAFT_VOCAB plus higher-id tokens whose text contains
    a VLLM_OPENVINO_MTP_DRAFT_CHARS character. None = whole vocabulary."""
    first = envs.VLLM_OPENVINO_MTP_DRAFT_VOCAB
    if not first or first >= num_rows:
        return None
    ids = np.arange(first)
    if envs.VLLM_OPENVINO_MTP_DRAFT_CHARS:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_config.tokenizer,
            trust_remote_code=model_config.trust_remote_code)
        pattern = re.compile(f"[{envs.VLLM_OPENVINO_MTP_DRAFT_CHARS}]")
        texts = tokenizer.batch_decode(
            [[i] for i in range(first, min(len(tokenizer), num_rows))])
        ids = np.concatenate([ids, [first + n for n, text in enumerate(texts)
                                    if pattern.search(text)]]).astype(np.int64)
    return ids


def _add_hidden_states_result(model: ov.Model, hidden: ov.Output) -> None:
    result = ov.opset8.result(hidden)
    result.output(0).get_tensor().set_names({"last_hidden_state"})
    model.add_results([result])


def prepare_shared_kv_drafter(model: ov.Model, drafter: ov.Model,
                              drafter_dir: Path, text_config) -> dict[str, int]:
    """Gemma-4 MTP: the assistant model has no KV cache, its layers read the
    cache of the last target layer of their attention type that owns one.
    Returns the main KV layer behind each cache input of the drafter. The
    main model also returns the lm_head input of every token
    (``last_hidden_state``) and must already be PagedAttention- and
    gather-before-matmul-transformed."""
    lm_head, _ = find_llm_matmul(model)
    hidden = lm_head.input_value(0).get_node().input_value(0)
    hidden_size = hidden.get_partial_shape()[-1].get_length()
    # The drafter reads a token embedding and a hidden state, concatenated.
    drafter_width = drafter.input("inputs_embeds").get_partial_shape()[-1].get_length()
    if drafter_width != 2 * hidden_size:
        raise ValueError(
            f"The drafter in {drafter_dir} is for a target with hidden size "
            f"{drafter_width // 2}; this model's is {hidden_size}.")
    _add_hidden_states_result(model, hidden)
    model.validate_nodes_and_infer_types()

    paged_attention_transformation(drafter, is_draft_model=True)
    if has_op_with_type(drafter, "ScaledDotProductAttention"):
        raise ValueError(
            f"Could not transform every attention layer of the drafter in "
            f"{drafter_dir} to PagedAttention.")
    drafter_types = json.loads((drafter_dir / "config.json").read_text())[
        "text_config"]["layer_types"]
    num_shared = getattr(text_config, "num_kv_shared_layers", 0) or 0
    own_types = text_config.layer_types[:len(text_config.layer_types) - num_shared]
    last_layer = {layer_type: i for i, layer_type in enumerate(own_types)}
    names = (inp.get_any_name() for inp in drafter.inputs)
    return {name: last_layer[drafter_types[int(name.rsplit(".", 1)[1])]]
            for name in names if name.startswith(("key_cache.", "value_cache."))}


def prepare_mtp_models(model: ov.Model, mtp_model: ov.Model,
                       model_config: ModelConfig) -> np.ndarray | None:
    """MTP drafting as OpenVINO GenAI's mtp_model_transforms: the main model
    also returns the lm_head input of every token (``last_hidden_state``),
    and the MTP model gets the main model's lm_head on its own hidden state,
    gathered at ``sampled_tokens_indices`` like the main logits. Both must
    already be PagedAttention-transformed, the main model also
    gather-before-matmul transformed. Returns the token id of each draft
    logit, None when the draft covers the whole vocabulary."""
    lm_head, _ = find_llm_matmul(model)
    hidden = lm_head.input_value(0).get_node().input_value(0)
    if model.has_rt_info("mtp_hidden_states"):
        # Qwen4: the MTP head reads the hyper-connection streams before the
        # final mixer, which the export names in rt_info (as GenAI reads it).
        producer = json.loads(model.get_rt_info("mtp_hidden_states").astype(str))
        hidden = next(op for op in model.get_ops()
                      if op.get_friendly_name() == producer["producer"]
                      ).output(producer["output_index"])
    _add_hidden_states_result(model, hidden)

    indices = _sampled_tokens_indices()
    mtp_hidden = next(
        (out for out in mtp_model.outputs
         if "last_hidden_state" in out.get_names()),
        mtp_model.output(0)).get_node().input_value(0)
    gathered = ov.opset8.gather(
        mtp_hidden, indices, ov.op.Constant(ov.Type.i64, ov.Shape([1]), [0]))
    weight = lm_head.input_value(1)
    draft_ids = None
    if lm_head.get_transpose_b():
        draft_ids = _draft_token_ids(
            model_config, weight.get_partial_shape()[0].get_length())
        sliced = None if draft_ids is None else _slice_weight_rows(
            weight, draft_ids)
        if sliced is None:
            draft_ids = None
        else:
            weight = sliced
            logger.info("MTP draft lm_head: %d of %d tokens", len(draft_ids),
                        lm_head.input_value(1).get_partial_shape()[0].get_length())
    logits = ov.opset8.matmul(gathered, weight, False,
                              lm_head.get_transpose_b())
    logits_result = ov.opset8.result(logits)
    logits_result.output(0).get_tensor().set_names({"logits"})
    mtp_model.add_parameters([indices])
    mtp_model.add_results([logits_result])
    model.validate_nodes_and_infer_types()
    mtp_model.validate_nodes_and_infer_types()
    return draft_ids


class OpenVINOInputBuilder(ABC):
    """Abstract base class for building OpenVINO model inputs.

    Subclasses implement ``build_inputs()`` to prepare the input
    list or dict consumed by an OpenVINO ``InferRequest``.
    """

    @abstractmethod
    def build_inputs(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_caches: list[tuple[ov.Tensor, ov.Tensor]],
        ssm_caches: list[ov.Tensor] | None = None,
        conv_caches: list[ov.Tensor] | None = None,
        mm_embeds: list[np.ndarray] | None = None,
        image_position_ids: torch.Tensor | None = None,
        num_requests: int | None = None,
        token_type_ids: np.ndarray | None = None,
        index_caches: list[tuple[str, ov.Tensor]] | None = None,
        ngram_history: np.ndarray | None = None,
    ) -> list | dict:
        """Build and return inputs for the OpenVINO inference request.

        Args:
            input_ids: Token IDs tensor.
            positions: Position IDs tensor.
            kv_caches: List of KV cache tensor pairs.
            ssm_caches: Optional SSM state tensors (hybrid models).
            conv_caches: Optional convolution cache tensors (hybrid models).
            mm_embeds: Optional merged vision embeddings [tokens, hidden], one
                per image, from the runner's encoder cache.
            image_position_ids: Optional [num_slots, 4] rows of
                (batch_start, batch_end, patch_offset, image_index) text
                insertion slots; image_index selects the entry of
                ``mm_embeds`` that fills the slot.
            num_requests: Actual number of requests in batch.
            token_type_ids: Optional per-token types (1 for image embedding
                positions, 0 otherwise); ``None`` keeps the text-only default.
            index_caches: Optional (input name, tensor) PagedQSAIndexer caches.
            ngram_history: Optional [tokens, 2] ids of each token's two
                predecessors, for models with an n-gram embeddings IR.

        Returns:
            A list or dict suitable for ``ov_request.infer()``.
        """
        ...


_TEXT_EMB_CACHE_MAX_SIZE = 8


class OpenVINOCausalLM(nn.Module):

    def __init__(
        self,
        ov_core: ov.Core,
        model_config: ModelConfig,
        preloaded_model_type: str | None = None,
        preloaded_ssm_state_shapes: dict | None = None,
        preloaded_ov_model: ov.Model | None = None,
        mtp_dir: str | None = None,
    ) -> None:
        super().__init__()
        self.model_config = model_config
        self.logits_processor = LogitsProcessor(
            model_config.get_vocab_size(), logits_as_input=True)
        self.sampler = OpenVINOSampler()
        self.last_infer_s = 0.0
        load_start = time.perf_counter()

        # Only support local pre-exported IR files
        model_dir = Path(model_config.model)
        if not model_dir.is_dir():
            raise ValueError(
                f"Model path {model_config.model} is not a local directory. "
                "This plugin only supports pre-exported OpenVINO IR files. "
                "Please provide a local path containing openvino_model.xml "
                "and openvino_model.bin files.")

        # Find and load IR files
        self.use_text_embeddings_model = False
        self.use_vision_embeddings_model = False
        if (model_dir / "openvino_language_model.xml").exists():
            ir_filename = "openvino_language_model.xml"
            text_emb_path = model_dir / "openvino_text_embeddings_model.xml"
            if text_emb_path.exists():
                self.use_text_embeddings_model = True
            vision_emb_path = model_dir / "openvino_vision_embeddings_model.xml"
            if vision_emb_path.exists() and image_input_enabled(model_config):
                self.use_vision_embeddings_model = True
            self._vision_warning_logged = False
        else:
            ir_filename = "openvino_model.xml"

        ov_model = preloaded_ov_model if preloaded_ov_model is not None else ov_core.read_model(str(model_dir / ir_filename))

        if preloaded_model_type is not None and preloaded_ssm_state_shapes is not None:
            self.model_type = preloaded_model_type
            self.ssm_state_shapes = preloaded_ssm_state_shapes
        else:
            detected_type, detected_shapes = detect_model_type_and_shapes(ov_model)
            self.model_type = preloaded_model_type if preloaded_model_type is not None else detected_type
            self.ssm_state_shapes = preloaded_ssm_state_shapes if preloaded_ssm_state_shapes is not None else detected_shapes

        apply_paged_attention_transformation(ov_model, self.model_type)
        apply_gather_before_matmul_transformation(ov_model)
        ov_model.validate_nodes_and_infer_types()
        mtp_model = None
        self.mtp_draft_ids: torch.Tensor | None = None
        # Gemma-4: main KV layer read by each cache input of the drafter.
        self.mtp_shared_kv: dict[str, int] | None = None
        if mtp_dir is not None and (model_dir / MTP_IR).exists():
            mtp_model = ov_core.read_model(str(model_dir / MTP_IR))
            apply_paged_attention_transformation(mtp_model, ATTENTION_ONLY)
            draft_ids = prepare_mtp_models(ov_model, mtp_model, model_config)
            if draft_ids is not None:
                self.mtp_draft_ids = torch.from_numpy(draft_ids)
        elif mtp_dir is not None:
            mtp_model = ov_core.read_model(str(Path(mtp_dir) / "openvino_model.xml"))
            self.mtp_shared_kv = prepare_shared_kv_drafter(
                ov_model, mtp_model, Path(mtp_dir), model_config.hf_text_config)
        # After the MTP models: the draft lm_head is cut from the 8-bit one.
        if envs.VLLM_OPENVINO_LM_HEAD_INT4:
            start = time.perf_counter()
            if requantize_lm_head_int4(ov_model, ov_core):
                logger.info("lm_head requantized to 4 bits in %.1f s",
                            time.perf_counter() - start)
            else:
                logger.warning(
                    "VLLM_OPENVINO_LM_HEAD_INT4 ignored: the lm_head already "
                    "has fewer than 8 bits or an unsupported layout")
        ov_device = "CPU"

        perf_mode = envs.VLLM_OPENVINO_PERFORMANCE_MODE
        perf_hint = {hints.performance_mode: hints.PerformanceMode.LATENCY} \
            if perf_mode == "LATENCY" else {hints.performance_mode: hints.PerformanceMode.THROUGHPUT}
        paged_attention_kv_precision: ov.Type | None = None

        cpu_hint: dict[str, Any] = {}

        cpu_threads_num, thread_limit_reason = cpu_thread_limit()
        if cpu_threads_num:
            logger.info(
                "[OV-LOADER] Capping OpenVINO inference threads to %d (%s). "
                "Set VLLM_OPENVINO_CPU_THREADS_NUM explicitly to override.",
                cpu_threads_num, thread_limit_reason)
            # AVX2-only CPUs are often compute-bound; capping threads can
            # reduce oversubscription and improve stable token throughput.
            cpu_hint[props.inference_num_threads] = cpu_threads_num

        num_streams = envs.VLLM_OPENVINO_NUM_STREAMS
        if isinstance(num_streams, int) and num_streams > 0:
            # Multiple streams can increase throughput on CPUs by enabling
            # parallel infer request execution.
            cpu_hint[props.num_streams] = num_streams
        elif num_streams == "AUTO":
            # Keep OpenVINO stream heuristic (default behavior).
            pass

        enable_ht = envs.VLLM_OPENVINO_ENABLE_HYPER_THREADING
        if enable_ht is not None:
            cpu_hint[hints.enable_hyper_threading()] = enable_ht

        inference_prec = envs.VLLM_OPENVINO_INFERENCE_PRECISION
        if inference_prec is not None:
            cpu_hint[hints.inference_precision] = inference_prec

        enable_pinning = envs.VLLM_OPENVINO_ENABLE_CPU_PINNING
        if enable_pinning is not None:
            cpu_hint[hints.enable_cpu_pinning()] = enable_pinning

        dq_group_size = envs.VLLM_OPENVINO_DYNAMIC_QUANTIZATION_GROUP_SIZE
        # 64 gives +10-21% prefill over OpenVINO's 32 for 0.0002-0.0025 nats
        # (docs/compatibility.md) except on MoE (router TopK), which gains
        # little at a larger cost, and on 4-bit weights in groups below 64,
        # where a larger group is as slow as no quantization. A group the IR's
        # runtime_options name (optimum-intel sets one per model) is applied
        # by compile_model unless the config overrides it.
        if (dq_group_size is None
                and not ov_model.has_rt_info(
                    ["runtime_options", "DYNAMIC_QUANTIZATION_GROUP_SIZE"])
                and not any(op.get_type_name() == "TopK" or _is_small_group_weight(op)
                            for op in ov_model.get_ops())):
            dq_group_size = 64
        if dq_group_size is not None:
            cpu_hint["DYNAMIC_QUANTIZATION_GROUP_SIZE"] = dq_group_size

        # The CPU plugin caches executors per input shape, 5000 of each kind by
        # default. Nearly every step has a new token count, so on a long-running
        # server that is GiBs of growth the KV pool sizing does not see.
        cpu_hint["CPU_RUNTIME_CACHE_CAPACITY"] = 300

        core_type = envs.VLLM_OPENVINO_SCHEDULING_CORE_TYPE
        if core_type:
            core_type_enum = getattr(hints.SchedulingCoreType, core_type, None)
            if core_type_enum is not None:
                cpu_hint[hints.scheduling_core_type] = core_type_enum
            else:
                logger.warning(
                    "[OV-LOADER] Unknown VLLM_OPENVINO_SCHEDULING_CORE_TYPE=%s, "
                    "expected one of PCORE_ONLY/ECORE_ONLY/ANY_CORE; ignoring",
                    core_type)

        kv_prec_key = (envs.VLLM_OPENVINO_KV_CACHE_PRECISION or "").lower()
        if kv_prec_key:
            paged_attention_kv_precision = {
                "u8": ov.Type.u8,
                "f16": ov.Type.f16,
                "bf16": ov.Type.bf16,
            }.get(envs.KV_CACHE_PRECISION_MAP.get(kv_prec_key))
            if paged_attention_kv_precision is None:
                logger.warning(
                    "[OV-LOADER] VLLM_OPENVINO_KV_CACHE_PRECISION=%s is not "
                    "supported by CPU PagedAttention (supported: u8, f16, "
                    "bf16); using the model default precision instead.",
                    kv_prec_key)

        perf_hint = {**perf_hint, **cpu_hint}

        main_hint: dict[str, Any] = dict(perf_hint)
        if paged_attention_kv_precision is not None:
            main_hint["KV_CACHE_PRECISION"] = paged_attention_kv_precision
        compile_start = time.perf_counter()
        ov_compiled = ov_core.compile_model(ov_model, ov_device, main_hint)
        compile_s = time.perf_counter() - compile_start
        self.ov_compiled = ov_compiled
        self.ov_request = ov_compiled.create_infer_request()
        self._bound_caches: list[ov.Tensor] = []
        self._input_builder: OpenVINOInputBuilder | None = None
        self.ov_mtp_compiled = None
        self.mtp_request = None
        self.last_hidden_states: np.ndarray | None = None
        self.last_inputs_embeds: np.ndarray | None = None
        if mtp_model is not None:
            mtp_hint = main_hint
            if self.mtp_shared_kv is not None:
                # The drafter alone would compile to another cache precision.
                kv_type = ov_compiled.input("key_cache.0").get_element_type()
                mtp_hint = {**perf_hint, "KEY_CACHE_PRECISION": kv_type,
                            "VALUE_CACHE_PRECISION": kv_type}
            self.ov_mtp_compiled = ov_core.compile_model(
                mtp_model, ov_device, mtp_hint)
            for name, layer in (self.mtp_shared_kv or {}).items():
                port = self.ov_mtp_compiled.input(name)
                main = ov_compiled.input(f"{name.split('.')[0]}.{layer}")
                if (port.get_element_type() != main.get_element_type()
                        or port.get_partial_shape() != main.get_partial_shape()):
                    raise ValueError(
                        f"Drafter {name} is {port.get_element_type()} "
                        f"{port.get_partial_shape()}, the main model's layer "
                        f"{layer} is {main.get_element_type()} "
                        f"{main.get_partial_shape()}.")
            self.mtp_request = self.ov_mtp_compiled.create_infer_request()

        # Hybrid PA models additionally expose a linear-attention paged-state
        # mechanism for conv layers (conv_state_table.*) and/or true SSM
        # state (SSM_STATE_TABLES), sharing one set of la.* paging indices.
        self._has_linear_attention_inputs = any(
            inp.get_any_name().startswith(("conv_state_table.", *SSM_STATE_TABLES))
            for inp in ov_compiled.inputs
        )
        self.ssm_state_table = next(
            (prefix for inp in ov_compiled.inputs for prefix in SSM_STATE_TABLES
             if inp.get_any_name().startswith(prefix)), SSM_STATE_TABLES[0])
        self._position_input_name: str | None = None
        self._position_input_channels = 1
        known_names = {"input_ids", "inputs_embeds", "max_context_len",
                       "past_lens", "subsequence_begins", "block_indices",
                       "block_indices_begins", "sampled_tokens_indices",
                       "token_type_ids", "per_layer_inputs",
                       "ngram_embeddings"}
        known_prefixes = ("key_cache.", "value_cache.", *INDEX_CACHES,
                           "conv_state_table.", *SSM_STATE_TABLES, "la.")
        for inp in ov_compiled.inputs:
            name = inp.get_any_name()
            if name in known_names or name.startswith(known_prefixes):
                continue
            self._position_input_name = name
            pshape = inp.get_partial_shape()
            # Multi-channel position_ids (e.g. M-RoPE [4, seq]): the
            # runner passes M-RoPE models 2D positions; otherwise only the
            # first channel is filled.
            if pshape.rank.get_length() == 2 and pshape[0].is_static:
                self._position_input_channels = pshape[0].get_length()
            break

        logger.info("OpenVINO model loaded: type=%s", self.model_type)

        # Load text embeddings model for multimodal OV models (e.g. Gemma 3)
        self.ov_text_emb_compiled = None
        self._text_emb_cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
        if self.use_text_embeddings_model:
            text_emb_model = ov_core.read_model(
                str(model_dir / "openvino_text_embeddings_model.xml"))
            self.ov_text_emb_compiled = ov_core.compile_model(
                text_emb_model, ov_device, perf_hint)
            self.text_emb_request = self.ov_text_emb_compiled.create_infer_request()

        self.ov_vision_emb_compiled = None
        self.ov_vision_merger_compiled = None
        if self.use_vision_embeddings_model:
            vision_emb_model = ov_core.read_model(
                str(model_dir / "openvino_vision_embeddings_model.xml"))
            self.ov_vision_emb_compiled = ov_core.compile_model(
                vision_emb_model, ov_device, perf_hint)
            self.vision_emb_request = self.ov_vision_emb_compiled.create_infer_request()
            # With mm_device_do_normalize (vLLM's default for Qwen-VL) the
            # processor sends raw uint8 pixels and the model normalises them.
            self.mm_input_norm = build_mm_input_norm(model_config)

            vision_merger_path = model_dir / "openvino_vision_embeddings_merger_model.xml"
            if vision_merger_path.exists():
                vision_merger_model = ov_core.read_model(str(vision_merger_path))
                self.ov_vision_merger_compiled = ov_core.compile_model(
                    vision_merger_model, ov_device, perf_hint)
                self.vision_merger_request = self.ov_vision_merger_compiled.create_infer_request()
                self._merger_rope_cache: dict[tuple, np.ndarray] = {}
                self._merger_attn_mask: np.ndarray | None = None

            # Qwen3-VL/Qwen3.5: learned position embeddings on a square grid,
            # bilinearly interpolated to the image grid and added to the patch
            # embeddings before the merger (OpenVINO GenAI qwen3_vl).
            self.vision_pos_request = None
            vision_pos_path = model_dir / "openvino_vision_embeddings_pos_model.xml"
            if vision_pos_path.exists():
                vision_config = model_config.hf_config.vision_config
                self._pos_grid_side = int(
                    vision_config.num_position_embeddings ** 0.5)
                self._spatial_merge_size = vision_config.spatial_merge_size
                self.vision_pos_request = ov_core.compile_model(
                    ov_core.read_model(str(vision_pos_path)), ov_device,
                    perf_hint).create_infer_request()

        self.use_per_layer_embeddings_model = False
        self.ov_per_layer_emb_compiled = None
        per_layer_emb_path = model_dir / "openvino_text_embeddings_per_layer_model.xml"
        if per_layer_emb_path.exists():
            self.use_per_layer_embeddings_model = True
            per_layer_emb_model = ov_core.read_model(str(per_layer_emb_path))
            self.ov_per_layer_emb_compiled = ov_core.compile_model(
                per_layer_emb_model, ov_device, perf_hint)
            self.per_layer_emb_request = self.ov_per_layer_emb_compiled.create_infer_request()

        self.ngram_request = None
        if any(inp.get_any_name() == "ngram_embeddings"
               for inp in ov_compiled.inputs):
            self.ngram_request = ov_core.compile_model(
                str(model_dir / NGRAM_EMBEDDINGS_IR), ov_device,
                perf_hint).create_infer_request()

        logger.info(
            "[OV-LOADER] Model loading took %s of weights and %.2f s "
            "(compile %.2f s on %s)",
            format_memory_size(model_weights_bytes(str(model_dir))),
            time.perf_counter() - load_start, compile_s, ov_device)

    @staticmethod
    def _as_numpy_no_copy(tensor_like: np.ndarray | ov.Tensor | torch.Tensor) -> np.ndarray:
        if isinstance(tensor_like, np.ndarray):
            return tensor_like
        if isinstance(tensor_like, ov.Tensor):
            return tensor_like.data
        if isinstance(tensor_like, torch.Tensor):
            tensor = tensor_like.detach().cpu()
            if tensor.dtype == torch.bfloat16:
                tensor = tensor.to(torch.float32)
            return tensor.numpy()
        return np.asarray(tensor_like)

    def _prepare_vision_inputs(
        self,
        pixel_values: torch.Tensor,
        pixel_position_ids: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        pixel_values_np = self._as_numpy_no_copy(pixel_values)
        if pixel_values_np.ndim == 2:
            pixel_values_np = pixel_values_np[np.newaxis, :, :]
        if pixel_values_np.ndim == 5 and pixel_values_np.shape[1] == 1:
            pixel_values_np = pixel_values_np.squeeze(1)

        image_pos_np = None
        if pixel_position_ids is not None:
            pix_pos_np = self._as_numpy_no_copy(pixel_position_ids)
            if pix_pos_np.ndim == 2:
                pix_pos_np = pix_pos_np[np.newaxis, :, :]
            second_col = pix_pos_np[0, :, 1]
            # Heuristic: if >90% of entries have Y=0 (ignoring padding),
            # vLLM provided (patch_idx, 0) format.
            non_neg = second_col[second_col >= 0]
            if non_neg.size > 0 and np.mean(non_neg == 0) > 0.9:
                num_patches = pix_pos_np.shape[1]
                image_pos_np = np.stack(
                    [np.arange(num_patches), np.zeros(num_patches)],
                    axis=1,
                ).astype(np.int64)
                image_pos_np = image_pos_np[np.newaxis, :, :]
            else:
                image_pos_np = pix_pos_np

        return pixel_values_np, image_pos_np

    def _compute_merger_rotary_pos_emb(
        self,
        image_grid_thw: torch.Tensor,
        num_patches: int,
    ) -> np.ndarray:
        """Compute [num_patches, dim] rotary position embeddings for the vision merger."""
        spatial_merge_size = 2
        rope_dim_per_spatial = self.ov_vision_merger_compiled.input(
            "rotary_pos_emb").get_partial_shape()[1].get_length() // 2
        theta = 10000.0
        grid_thw_np = self._as_numpy_no_copy(image_grid_thw)
        if grid_thw_np.ndim == 1:
            grid_thw_np = grid_thw_np[np.newaxis, :]
        cache_key = grid_thw_np.tobytes()
        cached = self._merger_rope_cache.get(cache_key)
        if cached is not None:
            return cached
        inv_freq = (1.0 / (theta ** (np.arange(rope_dim_per_spatial,
                                               dtype=np.float32)
                                     / rope_dim_per_spatial)))  # [16]
        all_hpos: list[np.ndarray] = []
        all_wpos: list[np.ndarray] = []
        for thw in grid_thw_np:
            t, h, w = int(thw[0]), int(thw[1]), int(thw[2])
            hpos = np.arange(h, dtype=np.int64)[:, None].repeat(w, axis=1)
            hpos = (hpos.reshape(h // spatial_merge_size, spatial_merge_size,
                                  w // spatial_merge_size, spatial_merge_size)
                    .transpose(0, 2, 1, 3).flatten())
            wpos = np.arange(w, dtype=np.int64)[None, :].repeat(h, axis=0)
            wpos = (wpos.reshape(h // spatial_merge_size, spatial_merge_size,
                                  w // spatial_merge_size, spatial_merge_size)
                    .transpose(0, 2, 1, 3).flatten())
            for _ in range(t):
                all_hpos.append(hpos)
                all_wpos.append(wpos)
        hpos_ids = np.concatenate(all_hpos)
        wpos_ids = np.concatenate(all_wpos)
        max_pos = max(int(hpos_ids.max()), int(wpos_ids.max())) + 1
        rope_table = np.outer(np.arange(max_pos, dtype=np.float32), inv_freq)  # [max_pos, 16]
        h_rope = rope_table[hpos_ids]  # [num_patches, 16]
        w_rope = rope_table[wpos_ids]  # [num_patches, 16]
        result = np.concatenate([h_rope, w_rope], axis=-1)  # [num_patches, 32]
        if len(self._merger_rope_cache) < 8:
            self._merger_rope_cache[cache_key] = result
        return result

    def _interpolated_pos_embeds(self, image_grid_thw: torch.Tensor) -> np.ndarray:
        """Return [t*h*w, hidden] position embeddings in spatial-merge order."""
        t, h, w = (int(x) for x in self._as_numpy_no_copy(image_grid_thw).reshape(3))
        side = self._pos_grid_side

        def grid_idxs(n: int) -> np.ndarray:
            # torch.linspace(0, side - 1, n) rounding, as in OpenVINO GenAI.
            scale = np.float32((side - 1) / (n - 1)) if n > 1 else np.float32(0)
            i = np.arange(n, dtype=np.float32)
            return np.where(i < n // 2, i * scale,
                            np.float32(side - 1) - scale * (n - 1 - i)
                            ).astype(np.float32)

        h_idx, w_idx = grid_idxs(h), grid_idxs(w)
        h0 = h_idx.astype(np.int64)
        w0 = w_idx.astype(np.int64)
        h1 = np.minimum(h0 + 1, side - 1)
        w1 = np.minimum(w0 + 1, side - 1)
        dh = (h_idx - h0)[:, None]
        dw = (w_idx - w0)[None, :]
        indices = np.stack([
            (h0[:, None] * side + w0[None, :]),
            (h0[:, None] * side + w1[None, :]),
            (h1[:, None] * side + w0[None, :]),
            (h1[:, None] * side + w1[None, :]),
        ]).reshape(4, -1)
        weights = np.stack([
            (1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw), dh * dw,
        ]).reshape(4, -1, 1).astype(np.float32)
        self.vision_pos_request.infer([indices], share_outputs=True)
        corners = self.vision_pos_request.get_output_tensor(0).data
        pos = (corners * weights).sum(axis=0)  # [h*w, hidden]
        m = self._spatial_merge_size
        pos = (pos.reshape(h // m, m, w // m, m, -1)
               .transpose(0, 2, 1, 3, 4).reshape(h * w, -1))
        return np.tile(pos, (t, 1))

    def encode_image(
        self,
        pixel_values: torch.Tensor,
        pixel_position_ids: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
    ) -> np.ndarray:
        """Return the merged vision embeddings [num_tokens, hidden] of one image."""
        pixel_values = self.mm_input_norm(pixel_values, torch.float32)
        pixel_values_np, image_pos_np = self._prepare_vision_inputs(
            pixel_values.unsqueeze(0),
            pixel_position_ids.unsqueeze(0) if pixel_position_ids is not None else None)

        expected_rank = len(self.ov_vision_emb_compiled.inputs[0].partial_shape)
        if pixel_values_np.ndim == expected_rank + 1 and pixel_values_np.shape[0] == 1:
            pixel_values_np = pixel_values_np.squeeze(0)

        if any("image_grid_thw" in inp.get_names()
               for inp in self.ov_vision_emb_compiled.inputs):
            # Muse Glimmer: one IR runs the whole vision tower on the grid.
            self.vision_emb_request.infer({
                "pixel_values": pixel_values_np,
                "image_grid_thw": self._as_numpy_no_copy(
                    image_grid_thw).reshape(-1, 3),
            }, share_outputs=True)
        elif image_pos_np is not None:
            self.vision_emb_request.infer([pixel_values_np, image_pos_np],
                                         share_outputs=True)
        else:
            self.vision_emb_request.infer([pixel_values_np], share_outputs=True)
        vision_embeds = self.vision_emb_request.get_output_tensor(0)
        vision_embeds_2d = vision_embeds.data.reshape(-1, vision_embeds.shape[-1])
        if self.vision_pos_request is not None and image_grid_thw is not None:
            vision_embeds_2d = (vision_embeds_2d
                                + self._interpolated_pos_embeds(image_grid_thw))

        if self.ov_vision_merger_compiled is not None:
            num_patches = vision_embeds_2d.shape[0]
            if (self._merger_attn_mask is None
                    or self._merger_attn_mask.shape[1] != num_patches):
                self._merger_attn_mask = np.ones(
                    (1, num_patches, num_patches), dtype=np.float32)
            if image_grid_thw is not None:
                rotary_pos_emb = self._compute_merger_rotary_pos_emb(
                    image_grid_thw.unsqueeze(0), num_patches)
            else:
                rotary_pos_emb = np.zeros((num_patches, 32), dtype=np.float32)
            self.vision_merger_request.infer({
                "hidden_states": vision_embeds_2d,
                "attention_mask": self._merger_attn_mask,
                "rotary_pos_emb": rotary_pos_emb,
            }, share_outputs=True)
            vision_embeds = self.vision_merger_request.get_output_tensor(0)
            vision_embeds_2d = vision_embeds.data.reshape(
                -1, vision_embeds.shape[-1])

        # OpenVINO reuses output buffers, so detach before the next image.
        return vision_embeds_2d.copy()

    def _prepare_embeddings(
        self,
        input_ids: torch.Tensor,
        mm_embeds: list[np.ndarray] | None = None,
        image_position_ids: torch.Tensor | None = None,
    ) -> np.ndarray:
        input_ids_np = self._as_numpy_no_copy(input_ids).reshape(1, -1)
        cache_key = (input_ids_np.tobytes(), input_ids_np.shape,
                     input_ids_np.dtype)
        inputs_embeds_2d = self._text_emb_cache.get(cache_key)
        if inputs_embeds_2d is None:
            self.text_emb_request.infer([input_ids_np], share_outputs=True)
            inputs_embeds = self.text_emb_request.get_output_tensor(0)
            inputs_embeds_2d = inputs_embeds.data.reshape(
                -1, inputs_embeds.shape[-1])
            # OpenVINO reuses output buffers across infer calls, so cache a
            # detached copy keyed by exact input bytes/shape/dtype.
            self._text_emb_cache[cache_key] = inputs_embeds_2d.copy()
            if len(self._text_emb_cache) > _TEXT_EMB_CACHE_MAX_SIZE:
                self._text_emb_cache.popitem(last=False)

        if mm_embeds:
            if image_position_ids is not None:
                # Scatter mutates in place; copy so cached text embeddings
                # are never modified.
                inputs_embeds_2d = inputs_embeds_2d.copy()
                rows = self._as_numpy_no_copy(image_position_ids).tolist()
                for start, end, patch_offset, image_idx in rows:
                    vision_embeds_2d = mm_embeds[image_idx]
                    if start >= inputs_embeds_2d.shape[0]:
                        continue
                    end = min(end, inputs_embeds_2d.shape[0])
                    num_patches = end - start
                    if num_patches <= 0:
                        continue
                    avail = vision_embeds_2d.shape[0] - patch_offset
                    if avail < num_patches:
                        if not self._vision_warning_logged:
                            logger.warning(
                                "[OV-VISION] Vision output (%d) shorter than "
                                "text slots (%d), padding with zeros",
                                avail, num_patches)
                            self._vision_warning_logged = True
                        inputs_embeds_2d[start:end] = 0
                        if avail > 0:
                            inputs_embeds_2d[start:start + avail] = \
                                vision_embeds_2d[patch_offset:patch_offset + avail]
                    else:
                        inputs_embeds_2d[start:end] = vision_embeds_2d[
                            patch_offset:patch_offset + num_patches]

        return inputs_embeds_2d

    def _bind_caches(
        self,
        kv_caches: list[tuple[ov.Tensor, ov.Tensor]],
        ssm_caches: list[ov.Tensor] | None = None,
        conv_caches: list[ov.Tensor] | None = None,
        index_caches: list[tuple[str, ov.Tensor]] | None = None,
    ) -> None:
        """Set the cache tensors on the infer request when they change (the
        worker swaps a throwaway cache in for the warmup), as OpenVINO GenAI
        binds them once at allocation. Feeding them in every step's input
        dict re-binds each one: 0.4 ms per step for 80 inputs."""
        index_caches = index_caches or []
        tensors = [tensor for pair in kv_caches for tensor in pair]
        tensors += conv_caches or []
        tensors += ssm_caches or []
        tensors += [tensor for _, tensor in index_caches]
        if (len(tensors) == len(self._bound_caches)
                and all(map(operator.is_, tensors, self._bound_caches))):
            return
        names = [name for i in range(len(kv_caches))
                 for name in (f"key_cache.{i}", f"value_cache.{i}")]
        names += [f"conv_state_table.{i}" for i in range(len(conv_caches or []))]
        names += [f"{self.ssm_state_table}{i}"
                  for i in range(len(ssm_caches or []))]
        names += [name for name, _ in index_caches]
        for name, tensor in zip(names, tensors):
            self.ov_request.set_tensor(name, tensor)
        self._bound_caches = tensors

    def _ngram_embeddings(self, input_ids: torch.Tensor,
                          ngram_history: np.ndarray) -> np.ndarray:
        """[tokens, 1, 1, hidden]: one row per token, so tokens of different
        requests and steps batch into a single call."""
        self.ngram_request.infer({
            "input_ids": self._as_numpy_no_copy(input_ids).reshape(-1, 1),
            "ngram_history": ngram_history,
        }, share_outputs=True)
        return self.ngram_request.get_tensor("ngram_embeddings").data

    def _get_input_builder(self) -> OpenVINOInputBuilder:
        if self._input_builder is None:
            self._input_builder = (HybridPAInputBuilder(self)
                                   if self._has_linear_attention_inputs
                                   else PAInputBuilder(self))
        return self._input_builder

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_caches: list[tuple[ov.Tensor, ov.Tensor]],
        ssm_caches: list[ov.Tensor] | None = None,
        conv_caches: list[ov.Tensor] | None = None,
        mm_embeds: list[np.ndarray] | None = None,
        image_position_ids: torch.Tensor | None = None,
        num_requests: int | None = None,
        token_type_ids: np.ndarray | None = None,
        index_caches: list[tuple[str, ov.Tensor]] | None = None,
        ngram_history: np.ndarray | None = None,
    ) -> torch.Tensor:
        builder = self._get_input_builder()
        inputs = builder.build_inputs(
            input_ids=input_ids,
            positions=positions,
            kv_caches=kv_caches,
            ssm_caches=ssm_caches,
            conv_caches=conv_caches,
            mm_embeds=mm_embeds,
            image_position_ids=image_position_ids,
            num_requests=num_requests,
            token_type_ids=token_type_ids,
            index_caches=index_caches,
            ngram_history=ngram_history,
        )
        infer_start = time.perf_counter()
        # Outputs are read through get_tensor; the default share_outputs=False
        # would also copy every output (128 x 152k logits: 25 ms per step).
        self.ov_request.infer(inputs, share_outputs=True)
        self.last_infer_s = time.perf_counter() - infer_start
        if self.mtp_request is not None:
            self.last_hidden_states = self.ov_request.get_tensor(
                "last_hidden_state").data
        logits = torch.from_numpy(self.ov_request.get_tensor("logits").data)
        return logits[:, -1, :] if logits.dim() == 3 else logits

    def compute_logits(self, hidden_states: torch.Tensor,
                       sampling_metadata: SamplingMetadata) -> torch.Tensor:
        logits = self.logits_processor(None, hidden_states, sampling_metadata)
        return logits

    @torch._dynamo.disable
    def sample(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> SamplerOutput | None:
        next_tokens = self.sampler(logits, sampling_metadata)
        return next_tokens

    def shutdown(self) -> None:
        try:
            if hasattr(self, 'ov_request') and self.ov_request is not None:
                self.ov_request = None
            if (hasattr(self, 'text_emb_request')
                    and self.text_emb_request is not None):
                self.text_emb_request = None
            if (hasattr(self, 'vision_emb_request')
                    and self.vision_emb_request is not None):
                self.vision_emb_request = None
            if (hasattr(self, 'per_layer_emb_request')
                    and self.per_layer_emb_request is not None):
                self.per_layer_emb_request = None
            if getattr(self, 'vision_merger_request', None) is not None:
                self.vision_merger_request = None
            if getattr(self, 'vision_pos_request', None) is not None:
                self.vision_pos_request = None
            if getattr(self, 'mtp_request', None) is not None:
                self.mtp_request = None
            self.ngram_request = None
            if getattr(self, 'ov_mtp_compiled', None) is not None:
                self.ov_mtp_compiled.release_memory()
                self.ov_mtp_compiled = None

            if hasattr(self, 'ov_compiled') and self.ov_compiled is not None:
                self.ov_compiled.release_memory()
                self.ov_compiled = None
            if (hasattr(self, 'ov_text_emb_compiled')
                    and self.ov_text_emb_compiled is not None):
                self.ov_text_emb_compiled.release_memory()
                self.ov_text_emb_compiled = None
            if (hasattr(self, 'ov_vision_emb_compiled')
                    and self.ov_vision_emb_compiled is not None):
                self.ov_vision_emb_compiled.release_memory()
                self.ov_vision_emb_compiled = None
            if getattr(self, 'ov_vision_merger_compiled', None) is not None:
                self.ov_vision_merger_compiled.release_memory()
                self.ov_vision_merger_compiled = None
            if (hasattr(self, 'ov_per_layer_emb_compiled')
                    and self.ov_per_layer_emb_compiled is not None):
                self.ov_per_layer_emb_compiled.release_memory()
                self.ov_per_layer_emb_compiled = None
        except Exception as e:
            logger.error("[OV-MODEL] shutdown failed: %s", e)
            raise


class PAInputBuilder(OpenVINOInputBuilder):
    """Builds list-based inputs for PA-transformed OpenVINO models.

    This builder encapsulates the exact input preparation logic previously
    inline in :meth:`OpenVINOCausalLM.forward` for PA-transformed models.
    """

    def __init__(self, model: "OpenVINOCausalLM") -> None:
        self.model = model
        self._max_ctx_ov: "ov.Tensor | bool | None" = None
        self._max_ctx_buf: np.ndarray | None = None
        input_names = {inp.get_any_name() for inp in model.ov_compiled.inputs}
        # PagedAttention takes token_type_ids as [B_token, 1] (the PA graph
        # keeps it rank 2); [1, B_token] broadcasts wrongly inside the op.
        self._token_type_ids_buf = (
            np.zeros((model.model_config.max_model_len, 1), dtype=np.int64)
            if "token_type_ids" in input_names else None)
        self._feed_per_layer_inputs = (
            model.use_per_layer_embeddings_model
            and "per_layer_inputs" in input_names)

    def build_inputs(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_caches: list[tuple[ov.Tensor, ov.Tensor]],
        ssm_caches: list[ov.Tensor] | None = None,
        conv_caches: list[ov.Tensor] | None = None,
        mm_embeds: list[np.ndarray] | None = None,
        image_position_ids: torch.Tensor | None = None,
        num_requests: int | None = None,
        token_type_ids: np.ndarray | None = None,
        index_caches: list[tuple[str, ov.Tensor]] | None = None,
        ngram_history: np.ndarray | None = None,
    ) -> list | dict:
        """Build inputs for a PA-transformed OpenVINO model inference request.

        Compiled-model parameter order differs across IR producers
        (optimum-intel stateful exports reordered vs. original ATTENTION_ONLY
        exports), so inputs are fed by name instead of by position.
        """
        model = self.model
        attn_metadata = get_forward_context().attn_metadata
        named: dict[str, object] = {}
        if model.use_text_embeddings_model:
            named["inputs_embeds"] = model._prepare_embeddings(
                input_ids, mm_embeds, image_position_ids)
        else:
            named["input_ids"] = input_ids
        num_tokens = input_ids.shape[0]
        if self._token_type_ids_buf is not None:
            # PA keeps token_type_ids rank 2 as [tokens, 1]; the runner
            # supplies the real per-token types when the step carries images.
            if token_type_ids is not None:
                named["token_type_ids"] = token_type_ids.reshape(-1, 1)
            else:
                named["token_type_ids"] = (
                    self._token_type_ids_buf[:num_tokens]
                    if num_tokens <= self._token_type_ids_buf.shape[0]
                    else np.zeros((num_tokens, 1), dtype=np.int64))
        if self._feed_per_layer_inputs:
            # The PA graph keeps per_layer_inputs rank 4 with tokens on dim 0:
            # [num_tokens, 1, num_layers, hidden]. hidden is 0 on Gemma-4
            # 26B-A4B, so the token count must be explicit in the reshape.
            model.per_layer_emb_request.infer(
                [model._as_numpy_no_copy(input_ids).reshape(1, -1)],
                share_outputs=True)
            ple = model.per_layer_emb_request.get_output_tensor(0).data
            named["per_layer_inputs"] = ple.reshape(
                num_tokens, 1, ple.shape[2], ple.shape[3])
        if model._position_input_name is not None:
            named[model._position_input_name] = positions
        named["past_lens"] = attn_metadata.past_lens
        named["subsequence_begins"] = attn_metadata.subsequence_begins
        named["block_indices"] = attn_metadata.block_indices
        named["block_indices_begins"] = attn_metadata.block_indices_begins
        named["max_context_len"] = self._resolve_max_context_len(attn_metadata)
        named["sampled_tokens_indices"] = attn_metadata.sampled_token_indices
        if model.ngram_request is not None:
            named["ngram_embeddings"] = model._ngram_embeddings(
                input_ids, ngram_history)
        model._bind_caches(kv_caches, index_caches=index_caches)
        return named

    def _resolve_max_context_len(
        self,
        attn_metadata: "OpenVINOAttentionMetadata",
    ) -> ov.Tensor:
        """Match max_context_len scalar rank (0-dim vs [1] shape) once.

        optimum-intel stateful exports turn into a scalar max_context_len
        parameter during PA transformation, while vLLM-side metadata carries
        a shape-[1] tensor; feeding it by name would fail the static shape
        check. Cache an in-place-updated shared-memory scalar for this case.
        """
        if self._max_ctx_ov is None:
            shp = None
            for inp in self.model.ov_compiled.inputs:
                if inp.get_any_name() == "max_context_len":
                    shp = inp.get_partial_shape()
                    break
            if shp is not None and shp.rank.get_length() == 0:
                self._max_ctx_buf = np.zeros((), dtype=np.int32)
                self._max_ctx_ov = ov.Tensor(
                    self._max_ctx_buf, shared_memory=True)
            else:
                self._max_ctx_ov = False
        if self._max_ctx_ov is False:
            return attn_metadata.max_context_len
        self._max_ctx_buf[()] = attn_metadata.max_context_len.data[0]
        return self._max_ctx_ov


class HybridPAInputBuilder(OpenVINOInputBuilder):
    """Builds named-dict inputs for hybrid PA-transformed models.

    Attention layers use real PagedAttention (key_cache.N/value_cache.N,
    identical semantics to PAInputBuilder). Conv/SSM layers use a separate
    linear-attention paged-state mechanism (la.*/conv_state_table.N and/or
    la.* with an SSM_STATE_TABLES input), one physical slot per running sequence
    shared across both groups, fed from ``attn_metadata``.
    """

    def __init__(self, model: "OpenVINOCausalLM") -> None:
        self.model = model
        # Pre-allocated 0-dim buffer for max_context_len.
        # Model (PA-transformed) expects scalar shape=[]; attn_metadata provides
        # shape=(1), so we maintain our own 0-dim OV tensor and update in-place.
        _buf = np.zeros((), dtype=np.int32)
        self._max_ctx_buf = _buf
        # shared_memory=True is required: the 1-arg ov.Tensor(array) ctor
        # defaults to copying, which would freeze this tensor at 0 and feed
        # max_context_len=0 into PagedAttention on every step.
        self._max_ctx_ov = ov.Tensor(_buf, shared_memory=True)
        # Reused across steps for multi-channel position inputs (e.g.
        # M-RoPE). Rows 1+ stay zero for the buffer's lifetime; only row 0
        # (real positions) is written each step, so caching by exact width
        # avoids a fresh allocation + zero-fill on every call.
        self._pos_multi_buf: np.ndarray | None = None

    def build_inputs(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_caches: list[tuple[ov.Tensor, ov.Tensor]],
        ssm_caches: list[ov.Tensor] | None = None,
        conv_caches: list[ov.Tensor] | None = None,
        mm_embeds: list[np.ndarray] | None = None,
        image_position_ids: torch.Tensor | None = None,
        num_requests: int | None = None,
        token_type_ids: np.ndarray | None = None,
        index_caches: list[tuple[str, ov.Tensor]] | None = None,
        ngram_history: np.ndarray | None = None,
    ) -> dict:
        model = self.model
        attn_metadata = get_forward_context().attn_metadata

        self._max_ctx_buf[()] = attn_metadata.max_context_len.data[0]
        max_context_len = self._max_ctx_ov

        if model.use_text_embeddings_model:
            token_input = {"inputs_embeds": model._prepare_embeddings(
                input_ids, mm_embeds, image_position_ids)}
            model.last_inputs_embeds = token_input["inputs_embeds"]
        else:
            token_input = {"input_ids": input_ids}

        inputs: dict[str, object] = {
            **token_input,
            "past_lens": attn_metadata.past_lens,
            "subsequence_begins": attn_metadata.subsequence_begins,
            "block_indices": attn_metadata.block_indices,
            "block_indices_begins": attn_metadata.block_indices_begins,
            "max_context_len": max_context_len,
            "sampled_tokens_indices": attn_metadata.sampled_token_indices,
            "la.block_indices": attn_metadata.la_block_indices,
            "la.block_indices_begins": attn_metadata.la_block_indices_begins,
            "la.past_lens": attn_metadata.la_past_lens,
            "la.cache_interval": attn_metadata.la_cache_interval,
        }
        if model.ngram_request is not None:
            inputs["ngram_embeddings"] = model._ngram_embeddings(
                input_ids, ngram_history)
        if model._position_input_name is not None:
            pos_np = model._as_numpy_no_copy(positions)
            if pos_np.ndim == 2:
                inputs[model._position_input_name] = np.ascontiguousarray(pos_np)
            elif model._position_input_channels > 1:
                pos_np = pos_np.reshape(-1)
                seq_len = pos_np.shape[0]
                if (self._pos_multi_buf is None
                        or self._pos_multi_buf.shape[1] != seq_len):
                    self._pos_multi_buf = np.zeros(
                        (model._position_input_channels, seq_len), dtype=np.int64)
                self._pos_multi_buf[0, :] = pos_np
                inputs[model._position_input_name] = self._pos_multi_buf
            else:
                inputs[model._position_input_name] = positions

        model._bind_caches(kv_caches, ssm_caches, conv_caches, index_caches)
        return inputs


def get_model(
    vllm_config: VllmConfig,
    ov_core: ov.Core,
    preloaded_model_type: str | None = None,
    preloaded_ssm_state_shapes: dict | None = None,
    preloaded_ov_model: ov.Model | None = None,
) -> torch.nn.Module:
    spec_config = vllm_config.speculative_config
    with set_current_vllm_config(vllm_config):
        return OpenVINOCausalLM(
            ov_core,
            vllm_config.model_config,
            preloaded_model_type=preloaded_model_type,
            preloaded_ssm_state_shapes=preloaded_ssm_state_shapes,
            preloaded_ov_model=preloaded_ov_model,
            mtp_dir=(spec_config.model if spec_config is not None
                     and spec_config.method == "mtp" else None),
        )

 
