# Compatibility

## Requirements

- vLLM `0.36.0`
- OpenVINO `>= 2026.4.1`; the image pins nightly `2027.0.0.dev20261229`
  (`16151121f1c`, see OpenVINO Upgrades in `upgrade-checklist.md`). The
  stock wheel, the unpatched control build and the patched CPU plugin give
  the same smoke-test output and logprobs hashes, Qwen4 included. The hashes
  had not changed from `2026.5.0` through `dev20261222`; this nightly changes
  them on every model with SiLU and not on Gemma-4 (GELU). The cause is the
  oneDNN update in openvinotoolkit/openvino#40787, a new AVX-512
  logistic/swish formula: the same nightly built with the previous oneDNN
  commit gives the old hashes back on all six models tested. Against
  `dev20261222`, chosen-token logprobs move by 0.01-0.02 on average up to the
  first different token (max 0.40), and Qwen3-1.7B and Qwen3.5-0.8B diverge
  only where the top two tokens are within 0.25. Throughput is unchanged. On
  a loaded host (two runs, plugin / GenAI tok/s) decode is 22.6-22.8 /
  23.2-24.0 on Qwen3-1.7B, 39.3-39.6 / 40.4-41.8 on Qwen3.5-0.8B and 25.9 /
  25.6-26.4 on LFM2.5-8B-A1B, 8 concurrent 167-172 / 164-171, 143-149 /
  147-151 and 70-74 / 74-75.
  `dev20261210` brought the native GroupedMatMul (#39241) that LFM2.5 and
  Qwen4 run on. 2026.5 is the oldest release with the MoE prefill fix
  (#39086) that reads IRs exported with 2026.5 (LFM3)
- Linux x86-64 with AVX2 or newer
- OpenVINO IR model; HuggingFace source models are not loaded directly
- Tensor and pipeline parallelism are unsupported; multi-socket scaling is poor
  (see Performance Profile)
- vLLM V1 engine only

Set `TORCH_COMPILE_DISABLE=1`. torch.compile/Inductor is incompatible with
the OpenVINO execution path.

## Upstream vLLM Compatibility

The plugin ships its own worker and model runner and keeps trimmed copies of
the MRV1 pieces it used, which give the same output as vLLM 0.32's:
`sampler.py` (V1 `Sampler`, `SamplingMetadata`), `worker_v1/input_batch.py`
(`InputBatch`, `CachedRequestState`), `worker_v1/ngram_proposer.py`, and
`apply_grammar_bitmask` in the runner (about 3x faster than vLLM's xgrammar
call on CPU). It imports none of the modules upstream removes. The sampler
needs no `torch.ops._C` kernel; vLLM's CPU path calls `greedy_argmax` and
`fused_gumbel_argmax`, which the `VLLM_TARGET_DEVICE=empty` wheel lacks.

Since 0.34.0 vLLM has no MRV1 and no `VLLM_USE_V2_MODEL_RUNNER` switch (#63373);
leave the variable unset. The plugin's platform and runner do not depend on
`HAS_TRITON`, which is false on CPU hosts with the PyPI wheel.

Tracked upstream:

- [#61995](https://github.com/vllm-project/vllm/pull/61995) (in 0.34.0) adds `StandaloneCPUModelRunner`, an MRV2 runner
  with no `vllm/v1/worker/gpu` dependency. It is selected only when
  `not HAS_TRITON and cpu_architecture != X86`, so nothing changes on x86. It
  needs ten `torch.ops._C.*_cpu` ops missing from the `empty` wheel and does
  not support speculative decoding.
- [#63373](https://github.com/vllm-project/vllm/pull/63373) (in 0.34.0) removes MRV1 (`gpu_input_batch.py`,
  `cpu_model_runner.py`, the V1 `Sampler`, `VLLM_USE_V2_MODEL_RUNNER`) and
  makes `CpuPlatform` refuse x86 without Triton (the plugin's platform is not
  `CpuPlatform`). It also moves the scheduler-worker interface to MRV2's, the
  only one the runner and worker accept: `CachedRequestData` loses
  `resumed_req_ids` and `all_token_ids`, `ModelRunnerOutput` loses
  `req_id_to_index`, `NewRequestData.prefill_token_ids` becomes required, and
  a preempted request resumes through `scheduled_new_reqs` with
  `prefill_token_ids` holding prompt plus generated tokens. The runner
  restores the generated tokens into `output_token_ids` (so penalties and
  n-gram lookups see them) and keeps the request's `torch.Generator` (so a
  seeded request continues its sequence). The platform's `validate_environ`
  rejects `VLLM_USE_V2_MODEL_RUNNER` values other than `1`, as upstream does.
  Verified with the merge-commit wheel (`aac1b2a4f`): under the same
  preemptions Qwen3-1.7B greedy and seeded output matched 0.33.0 (dropping the
  restore or the generator changed every preempted request), and the smoke
  test passed at 0.33.0's throughput. `encoder_input_updates` only manage the
  worker's copy of multimodal payloads; the runner keeps its own
  `mm_features`.
- [#61452](https://github.com/vllm-project/vllm/pull/61452) (in 0.35.0) moves allocation policy from `KVCacheSpec`
  onto the KV cache managers: `FullAttentionSpec` is removed and
  `get_kv_cache_spec()` becomes `get_kv_cache_layer_configs()`. The worker
  builds `AttentionSpec`s and wraps each in
  `FullAttentionManager.layer_config()`.
  `page_size_padded` stays on `AttentionSpec`. On main `5ec99956a`
  Qwen3-1.7B and Qwen3.5-0.8B planned the same blocks as on 0.33.0 with
  identical greedy output, MTP drafted, and the smoke test passed on both
  frontends. That main pins `torchvision==0.29.2`.
- [#63830](https://github.com/vllm-project/vllm/pull/63830) (in 0.35.0)
  removes `mamba_cache_mode`; prefix caching alone now selects Mamba
  state caching. Hybrid-PA is unaffected because
  it exposes only attention specs: `has_mamba_layers` stays false, so the
  scheduler never reads `mamba_block_size`, and the core's Mamba block-size
  resolution (#67994) finds no Mamba spec. Async scheduling depth (#64145)
  leaves `async_scheduling=False` in force. On main `6abe321bd` the smoke test
  passed (preemption, prefix hit next to MTP drafts) at or above 0.34.0's
  throughput, and Qwen3.5-0.8B and Qwen3-1.7B planned the same blocks with
  identical greedy output, sequential and concurrent.
- [#69814](https://github.com/vllm-project/vllm/pull/69814) (in 0.35.0) drops the ungrouped memory helpers (`estimate_max_model_len`,
  `check_enough_kv_cache_memory`, `may_override_num_blocks`) and passes
  `num_blocks` straight into config materialization; #69706 drops
  `pcp_world_size` from the KV cache managers. The plugin uses none of them
  and still reports bytes from `determine_available_memory()`. On main
  `baf1dbedb` (needs `torchvision==0.29.2`) the smoke test passed on both
  frontends with every output hash unchanged and throughput within 3% of
  0.34.0. Main `e1b888134` (0.35.0rc1.dev76, after `v0.35.0rc0`, same
  `torchvision==0.29.2` pin) also passed on both frontends with every output
  hash unchanged and decoded at 0.34.0's speed when alternated on the same
  host; it drops `MambaSpec.state_alignment` (#65510), which the plugin does
  not use. Main `85be8bbf5` (0.35.0rc1.dev231) passed on both frontends with
  every output hash unchanged and throughput within 6% of the baseline on a
  loaded host. It includes #67506, which batches each step's sample logprobs
  for transport: Qwen3-1.7B output-token `logprobs` and `top_logprobs`
  (single, and 8 concurrent requests mixing them with plain ones) and
  completions `logprobs` matched 0.34.0 exactly on both frontends, and the
  smoke test's logprobs hash is unchanged on every path. Main `d81a40fe7`
  (0.35.0rc1.dev529, after the 0.35.0 tag; includes #72081 and #71717) passed
  on both frontends with every output and logprobs hash unchanged. Main
  `2ad1e9531` (0.35.0rc1.dev962; includes #70994's
  `SchedulerOutput.mamba_prefill_checkpoints`, which Hybrid-PA does not read
  because it exposes no Mamba spec, #72685, #72933 and #72219) passed on both
  frontends with every output and logprobs hash unchanged, Qwen4 included
  (`--tokenizer-mode=hf`), and refuses `draft_temperature_scale` for MTP at
  startup. `v0.36.0rc0` (`86057816a`; includes #71176, which drops
  `KVCacheGroup.distinct_specs` and `generate_scheduler_kv_cache_config` and
  makes `KVCacheConfig.needs_kv_cache_zeroing` a plain field, and #69406's
  `Platform.get_accelerator_view_from_cpu_tensor`, none of which the plugin
  uses) passed on both frontends with every output and logprobs hash
  unchanged, Qwen4 included (`--tokenizer-mode=hf`). Main `badb265cf`
  (0.36.0rc1.dev132; includes #72769, which makes `VLLM_USE_RUST_FRONTEND`
  default to `auto`) passed with the variable unset and with it set to `1`,
  every output and logprobs hash unchanged, Qwen4 included; Qwen3.5 and
  Gemma-4 image requests worked under the Rust frontend.
- [#75084](https://github.com/vllm-project/vllm/pull/75084) (main after
  0.36.0rc0, not in 0.36.0) sends new requests' blocks as int32 arrays in
  `NewRequestData.packed_block_ids`; `block_ids` becomes a read-only list view,
  so reads are unchanged but the warmup's constructor call failed at startup.
  The warmup passes whichever field the installed vLLM has. Main `4dbe93475`
  (0.36.0rc1.dev380) and 0.35.0 then passed the smoke test with the default
  frontend, every output and logprobs hash unchanged.
- [#57294](https://github.com/vllm-project/vllm/pull/57294) (main after
  0.36.0rc0, `ece69698e`; not in 0.36.0) adds vLLM's own Qwen4
  CPU backend, whose startup check refuses hosts without AMX whenever
  `current_platform.is_cpu()`. The plugin's platform is therefore
  `PlatformEnum.OOT`, as vLLM's plugin guide asks, not `PlatformEnum.CPU`:
  main `e99e178e3` serves Qwen4 unmodified on a host without AMX with the
  baseline's hashes, and on 0.36.0 the full smoke test keeps every hash and
  Qwen3.5 and Gemma-4 image requests their text. What the switch changes:
  - `device_name` is `cpu`, because vLLM builds `torch.device` from it.
  - vLLM's server default for `max_num_seqs` would be 256; the platform sets
    the CPU backend's 128 as the CLI default, since Hybrid-PA reserves state
    per slot. A `--max-num-batched-tokens` below 128 now needs
    `--max-num-seqs` lowered as well. The offline `LLM` class, which has no
    CLI, defaults to 8192 batched tokens instead of 4096.
  - With `--shutdown-timeout`, the EngineCore ends its teardown with a
    `Cannot access accelerator device when none is available` traceback:
    `cleanup_dist_env_and_memory` empties the accelerator cache on every
    platform but `is_cpu()`. It is the last step and the server still exits
    with 0. [#79182](https://github.com/vllm-project/vllm/pull/79182) (open,
    ours) skips it without an accelerator; with it, main `e99e178e3` shuts
    down without the traceback.

  `v0.36.0rc1` (`89a179d97`) does not include #57294: it passed the full
  smoke test on both frontends with every output and logprobs hash
  unchanged, and served the current Qwen4 IR (`--tokenizer-mode=hf`) without
  any check lifted, with the same hashes as main `4dbe93475` with the check
  removed; Qwen3.5, Gemma-4 and Qwen4 image requests worked (Qwen3.5 and
  Gemma-4 also on Rust). Main `5c87bb10d` (0.36.0rc1.dev514; includes
  #75728, which removes `vllm/v1/sample` and `vllm/v1/spec_decode`, #75768,
  #63851 and #75415, none of which the plugin uses) passed the full smoke
  test with every hash unchanged. Main `e99e178e3` (0.36.0rc1.dev1050;
  includes #71466's per-layer parallelism groups) passed it with the default
  frontend, Qwen4 not run, every hash unchanged and at 0.36.0's speed when
  alternated on the same loaded host. It adds the platform name to the model
  info cache files (`...-openvino.json`), so the `Containerfile` check that
  the cache was filled matches both names.
- [#71224](https://github.com/vllm-project/vllm/pull/71224) (open) hands out
  equal slabs instead of equal blocks: `KVCacheConfig.num_blocks` counts
  slabs, and a group holds `blocks_per_slab` blocks per slab. The plugin's
  layers form one uniform full-attention group, which keeps
  `blocks_per_slab=1`, and `AttentionSpec.page_size_padded` still sets the
  page, so block counts are unchanged. It also makes
  `new_block_ids_to_zero` a tuple of per-group lists. Passed unchanged, it
  breaks the worker's zeroing on Hybrid-PA with block checkpoints (8 KV
  blocks per scheduler block): numpy fails to broadcast, or when exactly 8
  blocks are new it silently zeroes the wrong ones. The worker flattens the
  per-group lists and still accepts 0.35.0's flat list.
- [#68976](https://github.com/vllm-project/vllm/pull/68976) (in 0.35.0) adds `--masked-token-ids` (`ModelConfig.masked_token_ids`). MRV2
  runners, not the sampler, set those logits to `-inf`, so the plugin's runner
  ignored it silently; it now does the same before the grammar bitmask. Drafts are verified against the masked
  logits, so a masked draft token is never accepted. On main `fa5edca2e`
  (0.35.0rc1.dev320, needs `torchvision==0.29.2`) masking Qwen3-1.7B's
  `<think>` removed it from greedy, seeded and concurrent output, also with
  n-gram drafts, and the smoke test passed on both frontends with every
  output and logprobs hash unchanged (decoding at 0.34.0's speed when
  alternated on the same host).
- [#53558](https://github.com/vllm-project/vllm/pull/53558) (in 0.33.0) lets a
  platform supply a `KVCacheConfigBuilder`. The plugin keeps the default:
  Hybrid-PA exposes only attention specs and allocates conv/SSM state itself.

vLLM 0.36.0 (PyPI wheel, tag `770a0d5ea`; four commits after rc1, none in code
the plugin uses) needs `torch==2.14.0`, `torchvision==0.29.2` and
`transformers >= 5.18, < 5.28`; the image keeps Transformers 5.25.1 (vLLM's
own tests run 5.27.0, untested here). The full smoke test passed on both
frontends with every output and logprobs hash unchanged from 0.35.0, and
throughput matched 0.35.0 when alternated on the same loaded host (two rounds,
0.35.0 / 0.36.0 tok/s: Qwen3-1.7B 23.4-23.6 / 23.3-23.6, Qwen3.5-0.8B
39.6-40.3 / 40.9-41.3, Qwen2.5-Coder-0.5B 68.4-68.7 / 68.9-69.9). Image
requests worked on Qwen3.5 and Gemma-4 (both frontends) and Qwen4 (Python).
The patched CPU plugin gave the same hashes, Qwen4 included.

The copies track vLLM-side formats the plugin consumes. Since 0.33.0 the
grammar bitmask gives each structured-output request a fixed block of
`num_speculative_tokens + 1` rows, and `apply_grammar_bitmask` indexes it that
way; the 0.32 packed layout returned HTTP 500 on 0.33.0 when n-gram
speculation was on and several structured-output requests were batched.

### Why the plugin keeps its own runner

vLLM offers no upstream runner for an x86 plugin that cannot use Triton
(#61995 is non-x86 only); #57684 is closed on that basis. A prototype on
branch `mrv2-prototype` (vLLM 0.34.0rc4, `VLLM_OPENVINO_MRV2_PROTOTYPE=1`)
subclasses `StandaloneCPUModelRunner` and keeps only the model, the KV cache
and the forward call. On Qwen3-1.7B, greedy output, penalties, JSON schema,
`min_tokens` and `logit_bias` matched the plugin's runner and logprobs were
within 4e-5; single-stream decode was 11% slower (21.5 vs 24.2 tok/s) and 8
concurrent equal (153 tok/s). It needed:

- PyTorch replacements for eight of ten `vllm._cpu_ops`
  (`gather_block_table_cpu`, `post_update_cpu`, `gumbel_sample_cpu`, ...) that
  exist only in CPU builds of `_C` (seeded samples then differ from the C++ op);
- unwrapping the `torch.compile(fullgraph=True)` helpers
  (`compute_token_logprobs`, `_compute_token_ranks`, `_apply_min_p`), which
  raise under `TORCH_COMPILE_DISABLE=1`;
- overriding `execute_model`, `sample`, `load_model` and
  `initialize_kv_cache`, because there is no forward seam.

It loses drafts (`decode_query_len != 1` raises), so MTP and n-gram, and
hybrid models select `MambaHybridModelState`, which Hybrid-PA's state slots do
not fit.

`/v1/decisions` (on by default since 0.33.0) reads label probabilities from one
greedy token with `logprob_token_ids`, not `prompt_logprobs`, so it works;
concurrent and sequential requests returned the same probabilities.

## Serving Paths

The plugin selects a path from the model IR:

| Model shape | Path | Behavior |
|---|---|---|
| `ReadValue` with `ssm`/`conv` variable IDs, with SDPA | Hybrid-PA | External attention/state cache and concurrent batching |
| Any other model with SDPA (stateful KV exports and Gemma-4 included) | PagedAttention | External KV cache and concurrent batching |
| No SDPA | Rejected at startup | — |

The sequential stateful path that served IRs without SDPA was removed because
no tested model needed it. `VLLM_OPENVINO_STATEFUL_PA=0` is rejected at
startup and `=1` only logs that the variable is redundant.

### PagedAttention

Stateful plain-attention exports (optimum-intel defaults such as
Qwen2.5-Coder-int4-ov) are transformed at load time; `max_num_seqs` keeps its
default 128. The KV cache defaults to u8, the CPU plugin's own default on
x86_64/ARM64: with the variable unset the loader passes no
`KV_CACHE_PRECISION`. `VLLM_OPENVINO_KV_CACHE_PRECISION` selects
`u8`/`f16`/`bf16`; on a CPU whose runtime precision is bf16 the CPU plugin
stores `bf16` for an `f16` request (`scaled_attn.cpp`
`side_cache_precision`), and `f32`/`i8` are rejected by CPU PagedAttention and
fall back to the default with a warning. vLLM sees `cache_dtype="auto"` for
float caches: 0.34 rejects a `float16`/`bfloat16` cache dtype that differs from
the model dtype (bf16 here), which made `f16` fail at startup.
On Qwen2.5-Coder-0.5B, Qwen3-1.7B,
TinyLlama-1.1B and Phi-3.5-mini, concurrency-8 throughput was 4.9-7.0x the
removed sequential path and single-stream -7.8% to +4%. Greedy output matched
the stateful IR on TinyLlama and differed on Qwen-family models with u8 and
bf16 caches alike, so the difference comes from the transformed attention,
not cache precision.

Sliding-window models take the same path; the PagedAttention op applies the
window. Gemma-4 E2B and 26B-A4B gave the same greedy output as their stateful
IR on text and image prompts, with 6.7x / 3.2x its concurrency-8 throughput
(18.7 -> 125.2 and 9.8 -> 30.9 tok/s). When concurrent requests split long
prompts at different chunk boundaries, greedy output can change at near-tie
tokens.

Gemma-4 inputs keep their rank. `per_layer_inputs` is fed as
`[tokens, 1, layers, hidden]` (as in OpenVINO GenAI's `ModelRunner`); 26B-A4B
has hidden 0, so reshapes name the token count instead of `-1`. Without it the
first infer failed in a sliding-window layer (`Eltwise shape infer ... dim
index: 0 mismatch`). The transformation leaves the parameter
`[?, ?, ?, 256]` on E2B, so its dynamic dim 1 broadcasts into every layer
(2,570 ops with two or more dynamic dims, some PA queries `[?, ?]`);
openvinotoolkit/openvino#36908 pinned it to 1 but was closed unmerged. Pinning it in the loader
gave identical output and no measurable change on CPU (E2B single stream,
4 concurrent, 2k-token prefill and an image request, alternated runs), so the
plugin leaves it to the transformation. `token_type_ids` is fed as `[tokens, 1]` with the step's
real per-token types (1 on image embedding positions); the PA kernel reads it
(input 25), so tokens inside a contiguous type-1 run attend bidirectionally
and text stays causal. Adjacent runs with no separating token merge into one
block. The E2B IR has no `token_type_ids` input, so its image tokens stay
causal.

### Hybrid-PA

Hybrid-PA serves hybrid Mamba/attention models (Qwen3.5, LFM2.5, LFM3,
Nemotron-H, Qwen4) with standard (Qwen4: sparse) PagedAttention for attention layers
and paged conv/SSM state. Gemma-4 is not a candidate: its state is transformer
KV. The PA transformation names the SSM state input after the op:
`gated_delta_state_table.N` for GatedDeltaNet (Qwen3.5),
`selective_ssm_state_table.N` for Mamba2 (Nemotron-H); both page through the
same `la.*` slots, as in GenAI's `LinearAttentionCacheManager`.

Nemotron-H (NVIDIA-Nemotron-3-Nano-4B: 21 Mamba2, 4 attention layers, no
RoPE) was checked on a bf16 IR: greedy output matched the stateful IR token
for token on 7 prompts of 5-868 tokens, sequentially, as 7 concurrent
requests and on a prefix-cache hit. Export it with optimum-intel >= 2.4.0
(#2085), which caps Transformers below 5.16, and without
`--trust-remote-code`: the checkpoint's remote code imports the CUDA-only
`mamba-ssm`, while Transformers' built-in `nemotron_h` exports. The stateful
IR's own single-shot prefill of 869 tokens exceeded 16 GiB; the plugin's PA
path serves it within the same limit.

LFM3 (conv width 7, full and 256-token sliding-window attention) needs vLLM
0.34, whose `Lfm3ForCausalLM` and config validate the IR's `config.json`
without `--trust-remote-code` (0.33 needed a plugin-registered arch and remote
code, which failed under an arbitrary UID). Its IR is exported with OpenVINO
2026.5. A 1746-token
prompt gave byte-identical 400-token greedy output against the stateful IR.

Qwen4-35B-A3B (`qwen4_exp`: 30 GatedDeltaNet, 10 sparse-attention layers, PLE
conv, n-gram embeddings) needs an OpenVINO 2027.0 nightly, whose
`SDPAToPagedAttention` turns `SparseAttention` into `PagedSparseAttention` and
its block selector into `PagedQSAIndexer`. That op adds three caches per
attention layer (`index_key_cache.N` with a block's tokens,
`index_block_rope_cache.N` and `block_index_keys_cache.N` with one row per
4-token key block) on the KV block table, so the worker counts their bytes in
the attention page and allocates them with the KV blocks. The PLE conv state is
one more `conv_state_table`. `openvino_ngram_embeddings_model.xml` hashes each
token with its two predecessors (EOS before the prompt, as in GenAI's
`qwen4_exp`); the runner feeds it one row per token, `input_ids [tokens, 1]`
and `ngram_history [tokens, 2]`, which gave the same embeddings as GenAI's
whole-prompt call at any chunk split. vLLM resolves the IR's
`Qwen4MoeForConditionalGeneration` to its Transformers fallback, whose
processor serves images; positions use the Qwen3.5 M-RoPE path.
vLLM 0.36.0 ([#71659](https://github.com/vllm-project/vllm/pull/71659))
defaults this architecture to `tokenizer_mode=qwen4`, which needs the
checkpoint's native `tokenization_qwen4.py`; the IR ships the Jinja
`tokenizer-compat` tokenizer, so every chat request returns 400 ("requires
native chat encoding"). With `--tokenizer-mode=hf` the text smoke test on main
`cf60410fc` kept both hashes, and a greedy image request gave the same prompt
token count and text as on 0.35.0 (so did Qwen3.5 and Gemma-4).

The 2026-12-17 re-export (optimum-intel `2d0d633`, Transformers 5.27.1; the
model card asks for OpenVINO `2027.0.0.dev20261217`) names the config
`qwen4_moe`, which Transformers 5.25.1 cannot parse; vLLM's temporary adapter,
in 0.36.0, rewrites it to `qwen4_exp` (0.35.0 stops at startup). On main `4dbe93475` with `--tokenizer-mode=hf`
and #57294's check lifted (no longer needed), the text smoke test passed on `dev20261216` and
`dev20261218` with the same (new) hashes, and on `dev20261216` a greedy
image request described the image correctly.

Measured on the int4 IR (8 CPUs, 64 GiB, OpenVINO `2027.0.0.dev20261208`):
- Greedy output matched GenAI's continuous-batching `VLMPipeline` for 64
  English and 96 Korean tokens. A 3816-token prompt (beyond the 2048-token
  indexer budget, so blocks are selected) found both planted passwords on
  every path, but the wording varies with the prefill chunk split: the
  logprobs of a near-tie moved by up to 0.8 nats between the 2048-token chunk,
  a prefix hit and 256-token chunks, where the dense Qwen3.5 moves by 0.07.
  With 256-token chunks hit and cold were bit-identical.
- That variation does not cost accuracy: on 30 prompts of 3.7-4.8k tokens,
  each asking for 3 of 230-300 vault passwords with similar numbers, 2048- and
  256-token chunks and GenAI all answered 90/90, and the 2048-token chunk
  gave GenAI's text on all 30 (256-token chunks on 29).
- After a preemption, 4 concurrent 1.2k-token prompts listed all 60 of their
  passwords.
- EngineCore anon RSS 21.7-22.3 GiB: the 20.8 GB n-gram table stays
  memory-mapped. A conv/SSM checkpoint is 33.6 MB (bf16), so 256-token
  blocks cost 38.5 MB.
- 32 GiB is enough: with `--language-model-only` the pool is 6.94 GB (49k
  tokens), and with 70% of it filled, leaving 4.1 GB of page cache for the
  mapped files, decode stayed at 12.4-12.8 tok/s, since each step reads only a
  few rows of the n-gram table.
- The 2026-12-17 IR stores the n-gram table as `i4` (10.2 GB, plus 0.3 GB of
  `f16` scales) instead of 20.8 GB. The CPU plugin expands the scales to 0.64
  GB of anonymous `f32`, and rows not in the page cache are read with the
  kernel's default readahead. openvinotoolkit/openvino#41341 (open, in `PATCHES`)
  keeps the scales mapped and prefetches the rows. At `e242d3a2` on the
  patched plugin (vLLM 0.36.0rc1, 8 CPUs, 32 GiB, text only, loaded host),
  without -> with it: anonymous memory 25.4 -> 24.8 GB, KV pool 20.7k ->
  25.1k tokens, and over 10 prompts of 1.3k tokens with rows not read before
  (three alternated rounds) median TTFT 7.95-8.53 -> 7.29-7.46 s, slowest
  8.7-11.7 -> 7.8-8.1 s, major faults per prompt 15-19k -> 6-7k. The output
  is unchanged. The first prompt after a start takes 26-35 s either way.
- Cold prefill 86 tok/s (3.8k tokens), decode 12.4 tok/s single and 12.8 at
  3.8k context, against GenAI's 78 and 13. MTP: see MTP Speculative Decoding.
- The model mixes Japanese and Chinese into Korean answers; GenAI gives the
  same tokens.

Conv/SSM state storage depends on prefix caching.

**Prefix caching on (default).** Each scheduler block owns one conv/SSM
checkpoint slot with the same index, following OpenVINO GenAI's prefix
layout: read the checkpoint of the block holding token `num_computed - 1`,
write one per touched interval (`la.cache_interval` = scheduler block size).
Hits are block-aligned, so a hit restores the state at the last hit block.

- A scheduler block spans `N` 32-token KV blocks and the runner expands each
  block id to its `N` KV block ids. `N` is
  `VLLM_OPENVINO_LA_CACHE_INTERVAL_MULTIPLIER`, default 8 (256 tokens). `0`
  selects GenAI's `max(8, checkpoint bytes / KV block bytes)`: 8 for
  LFM2.5-350M (61 KB checkpoint), 47 (1504 tokens) for Qwen3.5-0.8B
  (10.3 MB). Checkpoints are part of the block page, so a 4 GiB
  pool holds 570k tokens for LFM2.5 and 90k for Qwen3.5 (280k at 1504 tokens).
- Checkpoints follow the CPU plugin's state precision: bf16 with AVX-512-BF16,
  f32 otherwise. Qwen3.5-0.8B's checkpoint is then 20.6 MB instead of 10.3 MB,
  and a limit that fits the bf16 pool can leave the f32 pool at the 256 MiB
  floor (11 blocks where one 4096-token request needs 16); the worker logs the
  remedies before vLLM's own ValueError.
- vLLM caches a block when it allocates it, so a request can hit a block that
  another request fills in the same step. The runner splits such a batch into
  waves (writer first) so the checkpoint read follows its write; without waves
  3 of 4 concurrent identical prompts had different logprobs. A drafting
  request has `1 + drafts` logits rows and MTP reads the main model's hidden
  states and embeddings at the request's token offset, so the runner
  concatenates every wave's rows and MTP inputs in batch order. With one row
  per request, a same-step hit next to a drafting request killed the engine
  (`IndexError` in `_sample_with_drafts`); `scripts/smoke-test.sh` covers it.
- With speculative decoding, a draft step reads the checkpoint (or the
  request's private slot) and writes per-token states (`la.cache_interval` 1)
  into temporary slots. A token that ends a block writes that block's
  checkpoint directly: if it is rejected the block is not full of known tokens,
  so vLLM has not cached it. The accepted state becomes the request's private
  slot, so nothing is copied. The temporary and private slots (`2 + k` per
  drafting request) come out of the KV pool.
- A prefix hit can change greedy output against a cold run whose chunk
  boundaries differ: restoring the bf16 checkpoint and reading past tokens
  from the u8 cache moved first-token logprobs by up to 0.07. With chunks on
  checkpoint boundaries (`--max-num-batched-tokens 256`, or 1504 at the
  automatic interval) hit and cold runs were bit-identical, image prompts whose
  hit boundary falls inside the image included.
- Hit TTFT: LFM2.5 2.1k-token prompt 0.74 -> 0.06 s; Qwen3.5 2.4k / 4.0k-token
  prompts 8.2 / 13.9 -> 0.20 / 0.56 s (2.9 / 3.4 s at 1504-token hits).
  Concurrency-8 decode was unchanged.
- Mixed-load stress test (8-16 concurrent greedy, sampled, prefix-hit, image,
  logprobs, JSON and aborted requests, with a per-step check that free +
  private + temporary state slots equal the pool): Qwen3.5-2B MTP for 60 min
  and for 20 min with a 7.9k-token pool (20 preemptions), Qwen3.5-0.8B n-gram
  k=4 for 20 min (9 preemptions). No errors and no slot drift.

**Prefix caching off.** Conv/SSM state lives in a separate slot pool of
`max_num_seqs + 1` slots, taken out of the KV pool first. Slots are released
when a request finishes or is preempted (`preempted_req_ids`, as MRV2 frees a
preempted request) and reset on a fresh or re-prefilled start; holding only
running requests, the pool cannot be exhausted. A recomputed request can
diverge late in the text from its uninterrupted output (prefill vs decode
numerics).

## Runtime Constraints

- Only the OpenVINO CPU device is supported. KV block size is `32`. Hybrid-PA with prefix
  caching uses a larger scheduler block (a multiple of the KV block size).
  OpenVINO 2027.0 reports the size its kernels use as
  `paged_attention_block_size` on the runtime model
  (openvinotoolkit/openvino#37928; `32` on nightly `2027.0.0.dev20261127`),
  and the worker refuses to start if it is not `32`. 2026.5.0 does not
  report it.
- `vllm serve` defaults to `--max-model-len -1` here (vLLM: the model's full
  length): a context that does not fit the KV pool is shortened to it instead
  of refusing to start. In 16 GiB with MTP, Qwen3.5's 262144 tokens become
  202k on 0.8B, 53k on 4B and 33k on 9B; Qwen3-1.7B (40960), gemma-4-E2B
  (131072) and LFM2.5-8B-A1B (128000) keep theirs. Requests ran to the last
  position on every path and with MTP and n-gram drafts, and
  full-length requests on 4B (53k) and 9B (33k) left 12.8 and 11.3 GiB of
  anonymous memory. The offline `LLM` class is not covered: pass
  `max_model_len=-1`.
- `vllm serve` defaults to `--max-num-batched-tokens 512` here (vLLM: 2048).
  Patched, 8 CPUs, two alternated rounds, 2048 -> 512: longest pause of four
  running answers while four long prompts arrive, and wall time of 32
  requests at once (480-640 tokens in, 96 out):

  | | pause | 32 at once | 2k-prompt TTFT |
  |---|---|---|---|
  | Qwen3-1.7B | 2.7-2.8 -> 0.8 s | 33-34 -> 34 s | 2.7-2.9 -> 2.7-2.8 s |
  | Qwen3.5-4B | 8.2-8.5 -> 2.2-2.3 s | 100-105 -> 101-102 s | 8.5-9.3 -> 8.7-8.9 s |
  | gemma-4-E2B | 4.1 -> 1.2-1.3 s | 47-50 -> 48-50 s | 4.3-4.4 -> 4.2-4.5 s |
  | LFM3-1.7B | 3.0-3.2 -> 0.8 s | 28-29 -> 30-31 s | 2.0-2.2 -> 2.0 s |
  | LFM2.5-8B-A1B | 4.0 -> 1.1-1.3 s | 47-48 -> 52-53 s | 3.2 -> 3.6 s |

  It is a CLI default, so vLLM takes it for a user's choice: it no longer
  raises the value to the largest item of Gemma-4 or to the context length
  under `--no-enable-chunked-prefill` (which then fails at startup), and
  `--performance-mode throughput` does not double it. Images larger than a
  chunk are split over steps. Where image tokens attend to each other
  (`token_type_ids`), a split image loses the attention across the cut:
  gemma-4-12B transcribed a six-line image identically at five cut positions,
  logprobs moved by at most 0.002. The offline `LLM` class keeps vLLM's value.
- `VLLM_OPENVINO_CPU_THREADS_NUM=0` uses the cgroup CPU quota when it is
  tighter than the visible cores and also caps the Torch/OMP pools unless
  `OMP_NUM_THREADS` is set. An explicit value takes precedence. On an
  8-quota/24-core host a 32-request burst went from 4.5 s wall with 3.1 s of
  CFS throttling to 3.6 s with none.
- The image sets `OMP_WAIT_POLICY=PASSIVE`. With libgomp's default spin-wait,
  the 3 extra Torch workers spun after every sampler call (even greedy
  `argmax`) and took 6.5 CPU-seconds per 10 s from OpenVINO's 4 threads under
  a 4-CPU quota. Passive waiting raised aggregate decode at 4 CPUs (LFM2.5-350M
  c4 / c16 208-214 / 611 -> 233-265 / 763 tok/s, Qwen3.5-0.8B 73 / 110 -> 82 /
  117) and at 8 CPUs by 3-9% (Qwen3-1.7B, Qwen3.5-2B c4-c16); sampling stayed
  as fast as before (64 x 248k-vocab top-k/top-p 52 ms; one thread takes
  102 ms, which is why the plugin does not set `OMP_NUM_THREADS=1` itself).
  libgomp reads the variable when `import torch` loads it, before the plugin
  runs, so it has to be in the process environment.
- Do not add zero-fill to `_allocate_kv_cache()`; OpenVINO initializes the
  cache and extra zero-fill can cause OOM. SSM/conv state caches are
  zero-filled. The worker zero-fills scheduler-reported
  `new_block_ids_to_zero` blocks as upstream does (no measurable cost).
- The KV cache is one fixed-size mapping whose pages become resident only as
  blocks are used, so RSS grows toward `baseline + pool` and then plateaus.
  Prefix caching retains freed blocks, so unique prompts keep touching new
  pages; `--no-enable-prefix-caching` holds the resident set at the working
  set.
- vLLM plans the block count from each layer's spec page, so that page must
  be the OpenVINO block's real size. u8 keys keep per-channel scale and zero
  point as extra rows (`[heads, 32 + 8, head]`); `get_kv_cache_spec` pads such
  layers (`page_size_padded`). Without the padding vLLM planned 8.8% more
  blocks than the budget on Qwen3-1.7B and the pool grew that much over it.
- CPU pool sizing (`VLLM_OPENVINO_KVCACHE_SPACE=0`), from a memory ceiling
  (cgroup limit, else host MemAvailable):
  - before model load (estimate): ceiling - `openvino_*.bin` sizes - 1.5 GiB
    runtime - APIServer overhead - 2.2 GiB headroom;
  - after model load and warmup: ceiling - EngineCore anonymous RSS -
    APIServer overhead - 2.2 GiB headroom, never below 256 MiB. Anonymous RSS
    excludes the memory-mapped weights, which the kernel reclaims (26B: VmRSS
    33.5 GB, 19.8 GB anonymous); evicting them did not slow decode;
  - APIServer overhead is 1.5 GiB for text models and 2.75 GiB with a vision
    encoder (measured 0.55-0.87 GiB text, 2.1-2.7 GiB vision);
  - an explicit value is only reduced when it does not fit, with a warning;
  - swapped-out anonymous pages (`VmSwap`) count toward the baseline. podman
    allows swap up to twice `--memory` by default, and host memory pressure
    during startup swapped out 6 GiB of Qwen3.6-35B-A3B (RssAnon 14.6 instead
    of 20.5 GiB), which would have sized the pool 6 GiB too large.
- Where the baseline goes (gemma-4-26B-A4B, GiB, swap off): compile leaves
  15.3 anonymous for 13.0 of language-model weights (the CPU plugin copies the
  u4 weights; every measured model except gemma-4-E2B ends above its weight
  size), the 2048-token warmup prefill adds 2.6 (1.8 at
  `--max-num-batched-tokens 512`), and the vision encoder with its dummy
  image adds 1.9. Qwen3.6-35B-A3B, with the same u4/f16 weight layout, ends
  2.4 above its weights text-only and 0.4 more with vision. The plugin cannot
  avoid the copy (openvinotoolkit/openvino#38379 asks for a property that
  skips it; open, no response); `--language-model-only` and a smaller
  `--max-num-batched-tokens` are the levers.
- The warmup must run the real maximum prefill. PA models run one prefill of
  `max_num_batched_tokens` and one decode on the null block 0, against a
  throwaway cache, inside `determine_available_memory` before the post-load
  measurement, so the first-infer weight repack and prefill buffers are in the
  baseline. Multimodal models also encode one maximum-size dummy image and
  prefill the first step of its prompt (skipped when the image limit is 0 or
  the prompt exceeds both 2048 tokens and one step). With a 16-token warmup
  the 26B baseline read 16.9 GB instead of 19.8 GB and the pool was OOM-killed
  once fully resident; leaving out the image put the baseline 0.5-0.6 GB low
  on gemma-4-E2B. The warmup also halves first-request latency
  (Qwen3-1.7B 1.51 -> 0.79 s). Startup cost: 26 s on the 26B, 11 s on E2B.
- The CPU plugin keeps an LRU of executors keyed by input shape, 5000 of each
  kind by default (`CPU_RUNTIME_CACHE_CAPACITY`). A step's shape is its token
  count, so serving mixed prompts keeps adding entries after the KV pool is
  sized: prompts of 1 to 500 tokens, one of each, took 1.19 GiB on
  Qwen3.5-0.8B, and a second pass over the same lengths nothing. Qwen3.5-9B
  under mixed load (6 clients, long prompts, chat, images, aborts, MTP, 512
  tokens a step) in 16 GiB rose from 14.86 GiB at 10 minutes, with the pool
  filled, to 15.42 at 55. With the loader's 300 it went from 14.87 to 15.02,
  0.03 of it in the last 10 minutes; neither run had an error or a wrong
  answer. 300 keeps 0.26 GiB on the same
  500 lengths (0.47 at 1000, 0.11 at 100), at the same speed on Qwen3.5-0.8B
  and 9B, Qwen3-1.7B and LFM2.5-8B-A1B (`genai-bench.py`, prefill, decode, 8
  and 16 concurrent). No cache at all cost about 10% of single-stream decode.
  `ONEDNN_PRIMITIVE_CACHE_CAPACITY` makes no difference.
- Hybrid-PA conv/SSM slots come out of the KV pool first: without prefix
  caching `max_num_seqs + 1` plus `1 + k` per drafting request; with prefix
  caching `2 + k` per drafting request. At most `min(max_num_seqs, 8)`
  requests draft per step. A Qwen3.6-35B-A3B slot is about 64 MiB, so the
  default 128 requests reserve 8 GiB; lower `--max-num-seqs`. The startup
  warning reports the reservation.
- Images are encoded when vLLM lists them in `scheduled_encoder_inputs`; the
  merged embeddings stay in the runner's encoder cache until
  `free_encoder_mm_hashes`, so an image split across steps is encoded once and
  a repeated image behind a different prefix skips the vision tower.
  Embeddings are scattered by `(batch_start, batch_end, patch_offset,
  image_index)` rows, one per contiguous `is_embed` run. For text-only serving
  of a multimodal checkpoint, `--language-model-only` or
  `--limit-mm-per-prompt '{"image":0,"video":0}'` skips the vision encoder and
  its warmup and budgets the text APIServer overhead (gemma-4-E2B at 16 GiB:
  pool 7.21 -> 9.59 GB).
- bf16 tensors must be converted to float32 before NumPy conversion because
  OpenVINO does not accept bf16 NumPy arrays.
- `paged_attention_transformation()` and gather-before-matmul are applied to
  every model.
- OpenVINO import failure must stay deferred until configuration validation
  so plugin discovery can inspect other platforms safely.

## Model Files

- Text model: `openvino_model.xml`
- Language model: `openvino_language_model.xml`
- Text embeddings: `openvino_text_embeddings_model.xml`
- Vision encoder: `openvino_vision_embeddings_model.xml`
- Vision merger: `openvino_vision_embeddings_merger_model.xml`
- Vision position embeddings (Qwen3.5/3.6): `openvino_vision_embeddings_pos_model.xml`
- MTP head (Qwen3.5/3.6): `openvino_mtp_model.xml`
- N-gram embeddings (Qwen4): `openvino_ngram_embeddings_model.xml`

The vision encoder expects a 2D `[num_patches, features]` input. Vision merger
calls require `hidden_states`, `attention_mask`, and `rotary_pos_emb`.
Qwen3.5 and Muse-Glimmer multimodal inputs use `pixel_values` and
`image_grid_thw`; Gemma-4 uses `pixel_values`.

### Qwen3.5 / Qwen3.6 images

Same steps as OpenVINO GenAI's `qwen3_vl` and `qwen3_5`; Qwen3.5-0.8B gives
the same answer as GenAI 2026.4.1 on the same IR, also with chunked prefill,
cached images and concurrent requests:

- vLLM enables `mm_device_do_normalize` for this family, so `pixel_values`
  arrive as raw uint8. The loader applies vLLM's `build_mm_input_norm`.
- The position IR takes the four bilinear corner indices `[4, n]` of the 48x48
  learned grid; the weighted sum is permuted to merge order and added to the
  patch embeddings before the merger.
- `rotary_pos_emb` width comes from the merger IR (32 on Qwen3.5-0.8B, 36 on
  Qwen3.6-35B-A3B), with `dim/2` frequencies per axis.
- The LM's `position_ids [4, n]` carry text positions in row 0 and M-RoPE
  (t, h, w) in rows 1-3, computed by vLLM's `Qwen3VLForConditionalGeneration`;
  decode positions are `index + rope_delta`.

Qwen3.5-4B and 9B (`OpenVINO/Qwen3.5-4B-int4-ov`, `-9B-int4-ov`, 0.36.0
`:patched` image, `dev20261222`, MTP with 2 drafts to 8 requests, 16 GiB,
8 CPUs, `--max-model-len 8192`) worked in English and Korean, with images
(single, two in a prompt, concurrent), JSON schema, tool calls (auto, parallel,
forced, result turns, thinking on and off) and a 3.2k-token retrieval prompt,
cold and repeated. On 9B, JSON with thinking on was still thinking at the 1,500
token limit. The KV pool was 46k tokens on 4B and 24k on 9B. One round on a
loaded host, 160 tokens, tok/s:

| `:patched` | 1 thinking | 1 not thinking | 8 | 16 | prefill | GSM8K, 300 questions |
|---|---|---|---|---|---|---|
| 4B | 11.3 | 11.4 | 71 | 110 | 278 | - |
| 4B, MTP | 22.7 | 21.7 | 93 | 108 | 271 | 269 |
| 9B | 6.8 | 6.8 | 46 | 74 | 147 | - |
| 9B, MTP | 13.9 | 13.8 | 58 | 69 | 134 | 278 |

- 120 greedy tokens of six prompts on 4B were identical to GenAI's with
  `VLLM_OPENVINO_DYNAMIC_QUANTIZATION_GROUP_SIZE=32`. At the plugin's default
  of 64 all six part from it at some point, as expected from the setting.
- Both misread short text in 640x320 test images (`INVOICE 4729` as `INVOICE
  47`). It is not the plugin or the IR: GenAI misreads the same images, and so
  does the original 4B in PyTorch (`INVOICE 47`, `rom86` for `ROOM 83516`).
  The vision embeddings match PyTorch's (median cosine 0.996-0.999).

### MiniCPM5

MiniCPM5-1B is a `LlamaForCausalLM` stateful export and runs on the PA path
with no model-specific code. Greedy tokens matched OpenVINO GenAI 2026.5.0 on
the same IR for 2-96 tokens on four prompts (thinking on and off, English and
Korean), so wrong answers without thinking (17*23 = 159) are the model's.

- Its template opens `<think>` only when `enable_thinking` is set; unset, the
  model decides, and the `qwen3` reasoning parser then returns direct answers
  and tool calls as reasoning. With `--default-chat-template-kwargs
  '{"enable_thinking": true}'` reasoning, streaming, `thinking_token_budget`,
  `minicpm5` tool calls (auto, streamed, `required`, named, parallel, tool
  result turns) and `json_schema` output worked; requests can still send
  `enable_thinking: false`. Under greedy decoding the model can loop: a
  parallel tool call thought past 2048 tokens and an unbounded JSON array
  never closed. With OpenBMB's sampling (`temperature 0.9, top_p 0.95`) or
  `maxItems`, both finished.
- The Rust frontend has no `minicpm5` tool parser (0.36.0); reasoning, budgets and JSON schema work there.
- 8 CPUs, 256-token greedy completions on a loaded host (load 9-15): 47 /
  164 / 284 / 513 / 707 tok/s aggregate at 1 / 4 / 8 / 16 / 32 requests.
  N-gram (k=4) took a code rename from 41 to 114 tok/s single-stream and 146
  to 368 at 4 concurrent, with the same output; free text was unchanged in
  speed (43 -> 45).

### Muse-Glimmer

Muse-Glimmer-1.5-30B-int4 (`muse_glimmer`, dense, sliding-window and full
attention) runs on the PA path. On `dev20261222` with the patched plugin,
120 greedy tokens of six chat prompts (English and Korean) were identical to
GenAI's on the same IR, at the same speed (`genai-bench.py`: prefill 35 tok/s,
decode 2.3, 8 concurrent 13).

- The logits pass through a scalar `output_multiplier` between the lm_head
  and the soft cap; `find_llm_matmul` steps over it.
- The vision IR is the whole tower and takes `pixel_values [patches, 1176]`
  and `image_grid_thw`, both as vLLM's processor emits them. Shapes, text in
  an image, two images and a photo were answered correctly. Video is untested.
- An image takes up to 4096 tokens, so a large photo is rejected with 400 at
  `--max-model-len 4096`; `--mm-processor-kwargs '{"max_image_tokens":1024}'`
  caps it. Per-request `mm_processor_kwargs` need `--trust-request-mm-kwargs`.
- 32 GiB: 15.4 GB anon and a 12.9 GB pool text-only (260k tokens; the IR asks
  for an `f16` KV cache). 4 concurrent requests can differ from single ones
  where two tokens are nearly tied, as on other bf16 models.

## Sampler

`sampler.py` follows vLLM 0.32's V1 `Sampler` and its builtin `min_p`,
`logit_bias` and `min_tokens` processors step for step. An all-greedy batch
returns after a bare `argmax`, as upstream does.

- Random draws: vLLM's CPU path uses a C++ Gumbel-max kernel the wheel does
  not ship. The plugin samples softmax -> cumsum -> `searchsorted(right=True)`
  with one uniform per row from the per-row seed vLLM passes (from the
  request's `torch.Generator` when it sets `seed`). 20k draws matched the
  softmax probabilities within 0.4 points and never chose a masked token;
  `seed=42` requests were identical alone and batched with unseeded ones.
- `VLLM_OPENVINO_FAST_SAMPLER=1` (default) replaces two routines whose cost
  scales with `(batch, vocab)`: top-k/top-p takes a partial `topk` over
  `max(k)` candidates (1024 when only `top_p` is set) and falls back to the
  full sort when they hold less than `p` of the mass; the repetition penalty
  is applied only at prompt/output token positions and presence/frequency
  penalties only at output token positions (as vLLM's `CPUPenalties` fast
  path, but subtracted in two steps like the dense path, so the logits stay
  bit-identical). At batch 8, vocab 151,936: top-k+top-p 17.8 -> 0.9 ms,
  repetition penalty 3.3 -> 0.3 ms. With `presence_penalty=1.5` (1k-token
  prompts, 500 output tokens) the penalty step at batch 16 went from 13 to
  1.1-2.0 ms (vocab 151,936) and from 23-26 to 2.1-2.7 ms (248,320); 16
  concurrent sampled requests on Qwen3-1.7B (8 CPUs, alternated) went from
  235 to 276-281 tok/s.
- With top-k, or top-p on every row below 1, the fast path also draws from
  those candidates (sorted by token id, so a given uniform selects the same
  token as the full-vocabulary cumsum) instead of scattering them back for a
  softmax and cumsum over the whole vocabulary. Tokens tied with the k-th
  value are kept, as the full routines do: bf16 logits tie there on most
  steps, and falling back to the full sort for them cost ~100 ms per step at
  batch 64. At 64 concurrent `temperature=0.7, top_k=20, top_p=0.8`
  requests the sampler went from 18-20 to 5.5 ms per step, and throughput
  (8 CPUs, alternated) from 928-996 to 1194-1233 tok/s on
  Qwen2.5-Coder-0.5B and from 198-204 to 209-220 on Qwen3.5-0.8B;
  single-stream was unchanged. Against `FAST_SAMPLER=0`, seeded draws were
  identical on float32 logits and with top-k alone; with top-p, tokens inside
  a tie group at the nucleus boundary can differ because the full sort's
  order among equal values is arbitrary (12 of 1,920 bf16-rounded draws).
- Equivalence: 56 cases each (greedy, seeded and unseeded random,
  top-k/top-p, penalties, logprobs, logprob token ids, allowed tokens, bad
  words) gave bit-identical tokens and logprobs against vLLM 0.32's `Sampler`,
  with `FAST_SAMPLER` on and off.
- An in-graph TopK was not pursued: the host-side partial `topk` leaves at
  most 0.9 ms to save, and OpenVINO GenAI also samples host-side over full
  logits.

### Thinking Token Budget

`thinking_token_budget` follows MRV2's CPU implementation
(`CPUThinkingBudgetState`, `vllm/v1/worker/cpu/sampler.py`): a request is
reasoning while its last reasoning start marker follows its last natural end
marker, and once the tokens after that start marker (prompt included) reach
the budget, the next token of `reasoning_end_str` gets logit `1e9` after every
other logits stage and before temperature. Marker positions are cached per
row, so each step scans only new tokens. vLLM rejects the parameter unless the
server runs with `--reasoning-parser` (or `--reasoning-config`). Requests with
a budget get no drafts. Qwen3-1.7B (greedy, 600 tokens): reasoning of 1926
characters unbudgeted, 0 / 122 / 452 at budgets 0 / 32 / 128; concurrent
requests returned the same text as single ones, also with n-gram on.

## N-gram Speculative Decoding

`method=ngram` is accepted on PagedAttention and Hybrid-PA models, `mtp` on
Hybrid-PA IRs that ship an MTP model (next section); `check_and_update_config`
raises for any other method. `execute_model` computes logits for the 1+k query
positions of each draft request, and `sample_tokens` verifies them (the stock
rejection sampler needs Triton). Greedy requests accept drafts while they
match the argmax. Sampled requests use speculative sampling as OpenVINO GenAI
does since openvino.genai#4769: accept draft d with probability
min(1, p(d)/q(d)), else emit a sample of norm(max(0, p - q)) and stop, where p
is the sampler's distribution after temperature, min_p, top-k and top-p and q
is the one the draft was drawn from (one-hot for n-gram), so the output
follows p alone. Drafts are proposed only for requests without penalties,
`logit_bias`, `allowed_token_ids`, `bad_words`, `min_tokens`, logprobs, or
structured output; other requests in the batch use the normal sampler.
Drafts return through `take_draft_token_ids`, which needs the synchronous
scheduling the platform sets for every model (Performance Profile): vLLM
0.34 enables async scheduling for ngram, and the scheduler then sends `-1`
placeholders instead of the drafts, which accepted no draft and changed
greedy output. Model
`generation_config.json` defaults count: LFM2.5 ships `repetition_penalty:
1.05`, so no request drafts unless it sets `repetition_penalty=1.0` or the
server runs with `--generation-config vllm`.

Hybrid-PA: a draft request runs with `la.cache_interval=1` and
`la.block_indices = [committed slot, 1+d temporary slots]`, so token t's
state lands in temporary slot t; after verification the last accepted slot
becomes the committed slot. Drafts go to at most 8 requests per step
(`MAX_DRAFTING_REQS`), so the pool holds
`max_num_seqs + 1 + min(max_num_seqs, 8) * (k + 1)` slots; past 8 concurrent
requests verification is no longer free on CPU (table below). Without the cap
Qwen3.5-0.8B with k=4 and the default 128 requests reserved 14.8 GiB and did
not start in 16 GiB.

Measured (8 CPUs, k=4, `prompt_lookup_min=5`, `prompt_lookup_max=8`,
tok/s, baseline -> spec; copy-heavy / free-form output):

| Model | 1 request | 4 concurrent | 8 concurrent | 16 concurrent |
|---|---|---|---|---|
| Qwen3-1.7B (PA) | 23 -> 57 / 23 -> 23 | 82 -> 148 / 82 -> 85 | 154 -> 282 / 160 -> 149 | 268 -> 358 / 267 -> 274 |
| Qwen3.5-2B (Hybrid-PA) | 21 -> 43 / 22 -> 21 | 56 -> 92 / 64 -> 64 | 86 -> 114 / 102 -> 90 | - -> 124 / - |
| LFM2.5-8B-A1B (Hybrid-PA, MoE) | 23 -> 42 / 25 -> 50 | 44 -> 60 / 49 -> 78 | 56 -> 69 / 66 -> 88 | - |

LFM2.5-8B-A1B ran with `--generation-config vllm`; its free-form prompt loops
under greedy decoding without a repetition penalty, so that column is not
representative. Free-form output is neutral up to 4 concurrent requests and
loses up to ~10% on Hybrid-PA at 8. Keep `prompt_lookup_min` high: with 2,
spurious matches cost 7-11% on free-form output. Output can diverge from
non-spec runs at near-tie tokens because kernel numerics vary with query
length. On gemma-4-E2B copying 300 tokens of code ran at 28 tok/s including
prefill (17.5 without speculation), 138 of 152 drafts accepted.

## MTP Speculative Decoding

Qwen3.5/3.6/4 exports ship `openvino_mtp_model.xml`, a one-layer
multi-token-prediction head, and `--speculative-config
'{"method":"mtp","num_speculative_tokens":1}'` drafts with it, following
OpenVINO GenAI's MTP strategy (`mtp_model_transforms.cpp`):

- The loader adds a `last_hidden_state` output to the main model (the lm_head
  input of every token, before gather-before-matmul) and grafts the main
  lm_head onto the PagedAttention-transformed MTP model, gathered at the
  sampled rows.
- The MTP layer at position i reads the main hidden state h_i and the
  embedding of token i+1 (the main step's own input embedding when that token
  was in the step, so image positions keep their image embedding) and
  predicts token i+2, at position i (the vLLM EAGLE convention).
- Its KV cache is one more attention layer behind the main layers on the same
  block table, so vLLM budgets it with them; the main model gets
  `kv_caches[:num_main_kv_layers]`.
- After each step's verification, the MTP layer catches up on the positions
  the main model committed (prefill chunks included), which gives the first
  draft. Each further draft feeds the MTP hidden state and the previous draft
  one position later; that draft-only KV is overwritten by the next catch-up
  and stays within the k lookahead slots the scheduler reserves.
- Requests that cannot take drafts (same rules as n-gram) skip the MTP layer.
  Sampled requests draw each draft from the sampler's distribution over the
  draft logits (top-k clamped to the draft vocabulary) and keep it as q for
  verification. This is vLLM's `draft_sample_method="probabilistic"` whatever
  the option says; `draft_temperature_scale`
  ([#72219](https://github.com/vllm-project/vllm/pull/72219), in
  0.36.0) is rejected at startup. Both change acceptance only, not the output
  distribution.

The full lm_head (248,320 x 2,048 u8, 508 MB on Qwen3.5-2B) made a k=1 draft
step 18 ms against 49 ms for the main model. The draft lm_head keeps token
ids below `VLLM_OPENVINO_MTP_DRAFT_VOCAB` (default 32768) plus every token
whose text contains a `VLLM_OPENVINO_MTP_DRAFT_CHARS` character (default
`가-힣`, Hangul syllables), copied at load time from the rows of the
compressed weight and its per-row scale and zero point, so it stays a
compressed matmul (6 ms at 32k). The drafter maps draft logits back to token
ids and spreads q over them for verification. Drafts are verified, so this
changes speed, not output. A `Gather` on the compressed weight was slower
than the full lm_head.

The draft is what is left to tune, and little of it is overhead. On
Qwen3.5-0.8B with k=2 on the patched plugin it is 5.7-6.8 ms of a 29 ms
(1 request) to 49-56 ms (8) step; the two MTP infers take 3.0-3.2 ms
(catch-up) and 2.2-2.4 ms (chain), embedding and argmax 0.5 ms. The
39,525-row u8 draft lm_head is 1.18 ms of an infer, at the bandwidth limit.
A second infer request for the chain, so the two shapes do not alternate on
one request, changed nothing. A `u4` copy of the draft lm_head would save
about 1.2 ms a step (4% of single-request MTP) for a requantization step in
the loader; not done.

The low ids alone cover English and code but not Korean: byte-level BPE
orders tokens by merge rank, and only 36 of Qwen3.5's 6,807 Hangul tokens are
below 32k (median id 189k). On Qwen3.5-2B's own outputs the first 32k ids
covered 45% of Korean tokens and 90% of English ones; adding the Hangul
tokens (39,525 rows) covers 96% of Korean and leaves English unchanged.
Tokenizing the candidate tokens adds about 1.7 s to an MTP start.

openvino.genai#4848 (open) takes the other route for DFlash drafts: optimum-intel
exports the pruned vocabulary with its own lm_head and a constant `d2t`
output mapping draft token i to target token `i + d2t[i]` (as EAGLE3 does),
and GenAI checks at load that `d2t` maps to distinct target tokens, then
removes the output. If MTP drafts are ever exported that way, the drafter must
read `d2t` instead of pruning the lm_head itself.

Measured (8 CPUs, greedy, 256 tokens, mostly English/code prompts; tok/s for
1 request / 4 / 8 concurrent):

| Qwen3.5-2B-int4 | 1 | 4 | 8 | acceptance |
|---|---|---|---|---|
| no speculation | 20.8 | 61.7 | 94.0 | - |
| k=1, whole vocabulary | 24.0 | 67.6 | 95.5 | 0.75 |
| k=1, 32k | 27.4 | 69.2 | 94.7 | 0.73 |
| k=2, 32k | 29.1 | 65.9 | 88.5 | 0.65, 0.41 |
| k=1, 16k | 27.7 | 68.4 | 94.5 | 0.66 |

| Qwen3.6-35B-A3B-int4 (32 GiB, `--max-num-seqs 4`) | 1 | 4 | acceptance |
|---|---|---|---|
| no speculation | 10.8 | 18.1 | - |
| k=1, whole vocabulary | 12.7 | 19.7 | 0.86 |
| k=1, 32k | 13.8 | 19.4 | 0.81 |
| k=2, 32k | 14.7 | 19.4 | 0.73, 0.62 |

Sampled (`temperature=0.7, top_k=20, top_p=0.8`, 256 tokens, one request):
Qwen3.5-2B 20.2-20.7 -> 25.5 tok/s at k=1 (acceptance 0.59) and 24.3 at k=2
(0.40 per draft). The verifier reproduced p on synthetic distributions
(total variation 0.002-0.005 over 200k draws, acceptance equal to
sum(min(p, q))), and 600 seeded `temperature=1.0` requests gave per-position
output distributions as far from two non-speculative runs as those runs are
from each other.

Korean prompts (Qwen3.5-2B k=1, 256 tokens, thinking off; tok/s for 1
request greedy / 1 sampled / 4 / 8 concurrent greedy, acceptance greedy,
sampled):

| draft vocabulary | 1 greedy | 1 sampled | 4 | 8 | acceptance |
|---|---|---|---|---|---|
| no speculation | 21.1 | 20.6 | 58.6 | 77.2 | - |
| first 32k ids | 23.5-24.3 | 20.9-21.1 | 56.4 | 71.9 | 0.34, 0.32 |
| first 32k + Hangul | 27.2-27.9 | 24.9-25.0 | 63.8 | 80.9 | 0.58, 0.62 |

English on the same runs was within noise between the two vocabularies
(29.3-30.7 tok/s single, 68.9-69.8 at 4, 88.2-89.5 at 8, acceptance 0.71
on both). Keeping 32k rows in total (first 26k + Hangul) lowered Korean
sampled acceptance to 0.54. At k=2 the Hangul draft gave 30.0 tok/s greedy
and 24.2 sampled (acceptance 0.50, 0.42 per draft) against 22.0 and 19.7 at
32k, so k=2 helps Korean greedy single streams but not sampled ones.

Qwen3.6-35B-A3B (k=1, 32 GiB, `--max-num-seqs 4`, 4 prompts, two runs on a
loaded host; tok/s for 1 request greedy / 1 sampled / 4 concurrent greedy):

| draft vocabulary | Korean | English | acceptance ko, en |
|---|---|---|---|
| no speculation | 11.0 / 11.1 / 19.4 | 11.3 / - / 17.8 | - |
| first 32k ids | 9.3-11.2 / 10.0-10.1 / 16.8-17.1 | 13.9-14.0 / - / 19.3-19.4 | 0.38, 0.80 |
| first 32k + Hangul | 11.7-13.7 / 12.4-12.6 / 19.3-20.1 | 13.6-13.7 / - / 18.6-19.7 | 0.70, 0.80 |

The 32k draft was slower than no speculation on Korean; with the Hangul
tokens Korean gains at one request and breaks even at four, while English
single streams lose about 2% to the 6.8k extra rows. Verifying two tokens costs 1.43x a decode
step on the MoE model against ~1.05x on the dense one, so concurrency erases
the gain sooner there. Use k=1 for mixed load; k=2 helps a single stream and
loses at 8 concurrent requests.

On the patched CPU plugin (#40818 and #40823 make the multi-token verify
steps cheaper) the gain lasts to 8 concurrent requests and k=2 pays up to 4.
Qwen3.5-2B-int4, 2027.0.0.dev20261216, 8 English/code chat prompts, greedy,
256 tokens, two alternated rounds on a loaded host (tok/s for 1 / 4 / 8
concurrent; acceptance 0.67 at k=1, 0.66/0.40 at k=2, 0.68/0.40/0.24 at k=3):

| | stock | patched |
|---|---|---|
| no speculation | 20.3-21.8 / 66.3-68.8 / 101-108 | 22.9-23.4 / 84.4-85.1 / 147-149 |
| k=1 | 30.2-30.3 / 76.5-79.3 / 101-109 | 33.1-33.4 / 103.0-103.1 / 169-173 |
| k=2 | 30.4-32.5 / 73.2-76.3 / 92.9-93.9 | 35.1-36.4 / 107.0-107.4 / 160-162 |
| k=3 | 30.5-31.6 / 65.1-70.7 / 79.5-85.6 | 35.6-36.4 / 100.2-102.5 / 139-149 |

On the stock plugin k=1 stays the choice. On the patched one k=2 is 5-9%
faster than k=1 for one request and 4% at four, and 5-7% slower at eight;
k=3 adds nothing over k=2 alone and loses with concurrency.

`num_speculative_tokens_per_batch_size` in the speculative config picks k by
the number of scheduled requests; the scheduler sends it with every step
(`num_spec_tokens_to_schedule`) and both drafters follow it. At k=0 the
Qwen3.5/3.6/4 MTP layer still catches up, since a later draft reads those
positions: requests drafting again after a phase with 12 in flight accepted
0.75 / 0.56 / 0.67 of their drafts against 0.69 / 0.56 / 0.61 alone. The
Gemma-4 drafter has no cache and is skipped. Patched plugin, `dev20261222`,
greedy, 128 tokens, English/code chat prompts, two alternated rounds, tok/s:

| | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| gemma-4-E2B, no speculation | 20.5-20.8 | 75-76 | 139-141 | 249 |
| gemma-4-E2B, k=2 | 35.6-35.7 | 102-104 | 164 | 207-211 |
| gemma-4-E2B, k=2 to 8 requests, then 0 | 35.8-36.0 | 105-106 | 157-165 | 238-246 |
| Qwen3.5-2B, no speculation | 23.2-24.1 | 85 | 149 | 251 |
| Qwen3.5-2B, k=2 | 36.7-37.9 | 94-109 | 157-167 | 193-194 |
| Qwen3.5-2B, k=2 to 4, 1 to 8, then 0 | 37.4-38.0 | 103-105 | 164-173 | 223-231 |

The rest of the gap to no speculation at 16 was mostly the catch-up on
Qwen3.5: at k=0 decoding requests now hold their hidden states and the MTP
layer catches up 16 steps at a time (`HOLD_STEPS`). Patched, 192 tokens, two
alternated rounds of two waves, mean tok/s without MTP / catching up every
step / held: Qwen3.5-0.8B 388 / 343 / 368 at 16 and 501 / 458 / 474 at 32,
Qwen3.5-4B 116 / 105 / 112 and 149 / 142 / 145. Three 500-token requests that
draft again after a phase with 13 in flight accept as before (0.56 against
0.58 on 0.8B, 0.60 on both on 4B; 0.50 and 0.57 if the positions are skipped).
On Qwen4 (vLLM 0.36.0rc1, one run) k=2 still beat no drafts at 4 requests
(17.3 against 15.5 tok/s) and tied at 8, so keep it on there.

**On by default** (`VLLM_OPENVINO_AUTO_MTP`): without `--speculative-config`
`check_and_update_config` drafts with the IR's MTP head, 2 tokens up to 4
scheduled requests, 1 up to 8 and none above. Against
`VLLM_OPENVINO_AUTO_MTP=0`, vLLM 0.36.0, `dev20261229`, 16 GiB, greedy, 128
tokens, English/Korean/code chat prompts, two alternated rounds on a loaded
host, before the catch-up was held (above), tok/s:

| off -> on | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| Qwen3.5-4B, patched | 9.7-11.5 -> 16.4-18.7 | 32-41 -> 46-50 | 57-71 -> 74-82 | 96-116 -> 98-102 |
| Qwen3.5-4B, stock | 9.9-10.0 -> 14.5-15.7 | 29-31 -> 32-34 | 44-47 -> 47-49 | 58-63 -> 60 |
| Qwen3.5-0.8B, patched | 43-44 -> 57-60 | 145-151 -> 148-155 | 252-261 -> 243-258 | 375-395 -> 343 |
| Qwen3.5-0.8B, stock | 39-40 -> 44-46 | 103-104 -> 91-93 | 137-143 -> 132-138 | 184-189 -> 171-178 |

It stays off on MoE models (small gain above; Qwen4 with it does not start in
32 GiB) and when the estimated pool is below 2 GiB (half the weights on larger
models) plus one `--max-model-len` request (4096 tokens when the length is automatic)
at 0.12 MiB a token. MTP takes 1.6
GiB of the pool on 4B and 1.9 on 9B, and without this rule 0.8B in 6 GiB, 2B
in 8 and 4B in 10, which serve without MTP, did not start. The EngineCore runs
the hook again after loading, so the decision is stored in the cache config.

DFlash (a block-diffusion draft model, `z-lab/Qwen3.5-4B-DFlash`) is not
implemented: it beats MTP only for a single thinking stream. Measured before
writing any code, with GenAI running DFlash (draft exported to int4) and the
plugin running MTP on the same Qwen3.5-4B-int4 IR and OpenVINO build. 8 CPUs,
greedy, 8 English/Korean/code prompts, 160 tokens, one round on a loaded host.
tok/s (acceptance) for 1 request thinking / 1 request not thinking, and tok/s
for 8 concurrent thinking requests including prefill:

| Qwen3.5-4B | stock | patched |
|---|---|---|
| plugin, no speculation | 10.7-10.8 / 10.7-10.8 / 47 | 12.0 / 12.0 / 75 |
| plugin, MTP k=1 | 16.7 (0.82) / 17.0 (0.76) / 48 | 19.5 / 18.9 / 91 |
| plugin, MTP k=2 | 18.9 (0.68) / 18.3 (0.63) / 49 | 23.1 / 21.7 / 94 |
| plugin, MTP k=3 | 20.5 (0.62) / 18.5 (0.53) / 42 | 26.1 / 23.5 / 88 |
| GenAI, no speculation | 11.2-11.3 / 11.3-11.5 / 47 | 12.0 / 12.1 / 68 |
| GenAI, DFlash k=3 | 20.5 (0.69) / 16.7 (0.47) / 47 | 24.5 / 19.7 / 83 |
| GenAI, DFlash k=5 | 22.8 (0.55) / 16.0 (0.33) / 41 | 28.3 / 20.2 / 73 |
| GenAI, DFlash k=7 | 22.9 (0.46) / 15.3 (0.26) / 35 | 30.5 / 20.5 / 62 |
| GenAI, DFlash k=15 | 18.4 (0.26) / 11.1 (0.13) / 22 | - |

An int8 draft accepted no more (0.68 at k=3, 0.48 at k=7). DFlash accepts
longer blocks on thinking text, but every rejected token still costs a target
row, which 8 concurrent requests cannot spare. It also needs a separately
trained and exported draft per target, while the MTP head ships in the IR.
Reconsider if a draft reaches MTP's acceptance outside thinking text.

Qwen4-35B-A3B's MTP head differs in three ways, all following GenAI. It
reads the 8192-wide hyper-connection streams before the final mixer instead
of the lm_head input; the main model names that node in its
`mtp_hidden_states` rt_info, and the loader exports it as
`last_hidden_state`. It chains further drafts on its own
`next_hidden_states` output. Its layer is sparse attention too, so its three
indexer caches join the main ones on the block table, and it takes
`[4, n]` M-RoPE positions from the runner's M-RoPE rows at the main
model's positions. Measured (64 GiB, `--max-num-seqs 4`, 4 English/code/Korean
prompts, 256 tokens; tok/s):

| Qwen4-35B-A3B-int4 | 1 greedy | 1 sampled | 4 greedy | acceptance |
|---|---|---|---|---|
| no speculation | 11.9-13.0 | 12.8-12.9 | 20.6 | - |
| k=1 | 13.1-15.8 | 14.9 | 23.7 | 0.76 |
| k=2 | 10.5-16.2 | 13.8-14.9 | 21.5 | 0.77, 0.36 |

Greedy output first diverged from the non-speculative run at near-ties
("Is"/"is"), as two-token verify steps change the numerics. An image
request under MTP described the image correctly.

With the 2026-12-17 IR, MTP does not start in 32 GiB at
`--max-num-batched-tokens 2048` (the default is 512): 699 MB are left for the pool and the draft
state slots take 1 GiB of it. The memory goes to prefill buffers, not
weights (anonymous GiB, text only):

| | no MTP | k=2 |
|---|---|---|
| compiled, before the warmup | 22.5 | 23.0 |
| main model's 2046-token prefill | +2.9 | +3.7 |
| MTP layer's prefill of the same chunk | - | +0.9 |
| baseline | 25.4 | 27.6 |

The buffers follow the chunk size, and smaller chunks cost no speed here
(vLLM 0.36.0rc1, 8 CPUs, k=2; TTFT of a 2.9k-token uncached prompt; decode
of two 128-token answers):

| container | `--max-num-batched-tokens` | baseline | KV pool | TTFT | tok/s |
|---|---|---|---|---|---|
| 48 GiB | 2048 | 27.6 | 109.8k tokens | 40.9-43.1 s | 12.5-12.9 |
| 32 GiB | 2048 | 27.6 | does not start | - | - |
| 32 GiB | 1024 | 26.3 | 6.7k tokens | 40.2-40.3 s | 12.2-12.9 |
| 32 GiB | 512 | 25.6 | 11.3k tokens | 40.8-41.0 s | 12.6-13.2 |

`--max-num-seqs 4` alone still fails, so the startup warning names the chunk
size first.

### Gemma-4

The drafter is a separate 4-layer model (`google/gemma-4-*-it-assistant`)
passed as `speculative_config.model`, as in vLLM. Its attention layers have
only Q projections and read K/V from the target's last full-attention and
last sliding-window layers that own a cache (14 and 13 on E2B). optimum-intel
exports it since #1763 (on main, after v2.4.1; `--task text-generation`, 158
MB at fp16 for E2B); the target IR is served as it is.

`paged_attention_transformation(..., is_draft_model=True)`
(openvinotoolkit/openvino#38519, in 2026.5) turns the drafter's SDPA into
PagedAttention that never writes the cache. The loader compiles it with the
main model's cache precision (alone it compiled to `bf16`) and checks that
the block shapes match; `SharedKVMtpProposer` binds the main model's cache
tensors and passes the request's own block table. The drafter therefore adds
nothing to the KV pool and needs no catch-up, so chunked prefill, prefix
cache hits and preemption work without extra handling (openvino.genai#4686,
open, turns prefix caching off and drafts greedy requests only). Every draft
of a step is queried at the position of the last sampled token.

gemma-4-E2B-it-int4 on the stock `dev20261218` (8 CPUs, 192 tokens, four
English, Korean and code prompts; sampled: `temperature=0.7, top_k=64,
top_p=0.95`; 4, 8 and 16 greedy requests at once, 128 tokens), tok/s:

| k | 1 greedy | 1 sampled | 4 | 8 | 16 | acceptance |
|---|---|---|---|---|---|---|
| 0 | 19.6-20.1 | 19.5-19.6 | 63-66 | 114-115 | 209-214 | - |
| 1 | 29.3-29.9 | 27.1 | 72-77 | 132-135 | 207-209 | 0.56 |
| 2 | 34.2-34.5 | 30.6 | 75-77 | 129-133 | 176-178 | 0.45 |
| 3 | 35.8 | 31.9 | 73 | 126 | 159 | 0.37 |
| 4 | 34.2 | - | 74 | 111 | 136 | 0.30 |

k=2 suits up to 8 concurrent requests, k=1 costs nothing at 16. The patched
CPU plugin changes none of this, unlike on Qwen3.5 (two alternated rounds;
16 at once: k=0 205-210, k=1 200-204, k=2 179-181).

With numerics that do not depend on how many tokens a step has (`f32` inference,
`f16` KV cache, dynamic quantization off), k=2 to 4 gave exactly the output of
k=0: sequential, concurrent, on prefix cache hits, with 256-token prefill
chunks, on a prompt longer than the 512-token window, and through 19
preemptions. With the defaults it diverges at near-ties like Qwen3.5, and
even first-token logprobs differ from k=0: returning the hidden state changes
the `bf16` rounding of the main model. Over 12 prompts the top-2 logprobs are
0.39 off `f32` on average at k=2 and 0.42 at k=0, with the same top token in
all; with `f32` k=0 and k=2 agree exactly. Image requests, the Rust frontend
and vLLM 0.36.0rc1 work.

gemma-4-E4B-it (`OpenVINO/gemma-4-E4B-it-int4-ov` and `-int8-ov`, 0.36.0 image,
stock `dev20261222`, 16 GiB, 8 CPUs) works with its own drafter exported the
same way: chat in English and Korean, images (single, two in a prompt,
concurrent), JSON schema, tool calls and a 3.4k-token retrieval prompt, cold
and on a prefix hit. Up to 120 greedy tokens of six prompts were identical to GenAI's on
the int4 IR, at 306-308 against 248-256 tok/s prefill, 10.1-10.2 against 10.5
decode and 77 against 75-77 at 8 concurrent. Asked for the circles in an image
of five, the int8 IR answers six, and so does GenAI. 160 tokens per request, English, Korean
and code chat prompts, loaded host, two alternated rounds for int4 and one for
int8, tok/s:

| E4B | 1 greedy | 1 sampled | 4 | 8 | 16 | acceptance |
|---|---|---|---|---|---|---|
| int4 | 10.0-10.3 | 9.8-9.9 | 39-40 | 74-75 | 137-138 | - |
| int4, k=1 | 16.7-16.8 | 15.5-15.6 | 55-56 | 96-97 | 135-139 | 0.67 |
| int4, k=2 | 19.9-20.0 | 18.4-19.0 | 64-65 | 100-103 | 120-127 | 0.54 |
| int4, k=3 | 22.0-22.3 | 21.1-21.4 | 67 | 96-97 | 110-113 | 0.46 |
| int4, 4-bit lm_head | 10.9-11.0 | 10.8-10.9 | 43-44 | 80-82 | 143-147 | - |
| int4, 4-bit lm_head, k=2 | 21.6-21.9 | 20.3 | 63-65 | 101-105 | 126-129 | 0.55 |
| int8 | 7.1 | 7.0 | 28 | 51 | 99 | - |
| int8, k=2 | 14.5 | 13.3 | 46 | 77 | 124 | 0.59 |

GSM8K, first 300 questions, greedy with k=2: int8 277, int4 279, int4 with the
4-bit lm_head 278. `gemma4_unified_assistant` (the drafter of gemma-4-12B) has
no optimum-intel export.

Drawing a token from a probability row (drafts, and verification of sampled
requests) uses a cumulative sum instead of `torch.multinomial`: 0.26 against
4.3 ms on Gemma's 262k vocabulary, 25.5 -> 30.6 tok/s for a sampled request
at k=2.

## Performance Profile

Measured on Ryzen 9 7900 (no AMX), 8-CPU quota, OpenVINO 2026.4.1, greedy
decode. Where the time goes, so tuning effort is not spent in the wrong place:

- **Runner overhead is negligible.** Qwen2.5-Coder-0.5B: client inter-token
  latency 13.7 ms (1 request) / 19.8 ms (8) vs step time 13.9 / 20.1 ms;
  `infer` is ~95% of the step, input preparation 0.1 ms, sampling 0.5-1.1 ms.
  The same IR as a plain stateful model decodes in 13.3-14.5 ms, so the
  PagedAttention transformation costs nothing. At 32-128 concurrent greedy
  requests the EngineCore's wall time per step matches the runner's step time
  within 1-2 ms, and `infer` is 97-98% of the step on Qwen3-1.7B and
  LFM2.5-8B-A1B (c128: 230-290 / 430-460 ms steps, sampling 4 / 5-6 ms).
  Only Qwen2.5-Coder-0.5B at c128 spends 7% outside `infer` (sampling
  6-7.5 ms of 88-97 ms, half of it the `argmax` over 128 x 152k logits).
  Greedy argmax runs in numpy: its SIMD reduction on one thread beat torch's
  on eight (128 x 152k: 2.7-3.5 vs 3.4 ms; 16 rows: 0.1-0.2 vs 0.4 ms; one
  row: 0.008 vs 0.096 ms) with the same tie and NaN order. Splitting rows
  over 8 threads reached 2.05 ms (38 GB/s, near this host's read ceiling) and
  was not worth a thread pool for at most 1.5% of a step.
  Async scheduling overlaps nothing here: the UniProcExecutor runs the worker
  inline unless it returns an `AsyncModelRunnerOutput`, so scheduling and
  output processing are serial with `infer`. It costs latency instead:
  `step_with_batch_queue` returns a step's outputs only once its two-deep
  queue is full, and with an inline worker that is after the next step has
  run, so every token reached the client one step late. The platform
  therefore turns `async_scheduling` off for every model: on Qwen3-1.7B the
  first token of a 7-token prompt came after 47-52 ms instead of 93-96, and
  of a prefix hit on a 2.1k-token context after 68-77 ms instead of 119-130,
  with 8-concurrent throughput unchanged (169.7-177.5 against 171.7-180.4
  tok/s, alternated, on a loaded host) and every smoke-test hash unchanged.
  Scheduling and output processing are too small to move to a
  worker thread: 0.2 / 0.5 / 0.8 ms of 15 / 23 / 49 ms steps at 1 / 16 / 64
  greedy requests on Qwen2.5-Coder-0.5B, 1.8 of 150 ms on Qwen3-1.7B at 64.
  Hybrid-PA and Gemma-4 are the same on the patched plugin: `infer` was
  96-98% of the step on Qwen3.5-0.8B and gemma-4-E2B at 1 / 8 / 32
  concurrent greedy requests, with the steps back to back.
- **Infer calls pass `share_outputs=True`.** The Python `InferRequest.infer`
  copies every output by default, and the runner reads outputs through
  `get_tensor` anyway: 128 x 152k logits took 25 ms to copy. Skipping the copy
  raised 128-concurrent decode on Qwen3-1.7B from 442-443 to 475-476 tok/s and
  on Qwen3.5-0.8B (248k vocabulary) from 221 to 236-239, and 32-concurrent by
  1-2.5%, with unchanged output (alternating runs). Cache tensors are bound
  with `set_tensor` only when the worker swaps them (warmup, then the real
  pool), as GenAI binds them at allocation, instead of in every step's input
  dict (0.4 ms for 80 inputs): Qwen2.5-Coder-0.5B single-stream 66-70 -> 70-71
  tok/s, LFM2.5-350M within noise.
- **A new container starts in 19-20 s**, against 36-41 s as root and 43 s as
  UID 1001 with the image before it (Qwen2.5-Coder-0.5B, 8 CPUs, three
  alternated starts each). Loading and compiling the IR is 1 s of it; the rest
  is Python imports, so two caches ship in the image. pip's `__pycache__`
  (347 MB, 140 MB compressed) brings the start to 25 s. vLLM's model info
  cache (`ModelRegistry.fill_model_info_cache()`, 1 MB) saves the 5 s
  subprocess that inspects the model class; a volume mounted over `/tmp` hides
  it. `VLLM_OPENVINO_CACHE_DIR` does not shorten the start of small models.
- **Sampled requests spend 6-16% of the step sampling** at 64 concurrent
  (temperature, top-k 20, top-p 0.8: 7.2 of 44 ms on Qwen2.5-Coder-0.5B, 11.8
  of 103 on Qwen3.5-0.8B, 6.7 of 108 on Qwen3-1.7B), mostly `topk` over the
  vocabulary. Searching only the column blocks with the highest maxima returns
  the same candidates but saves 0.7 ms of 2.3 (64 x 152k) and 1.5 of 3.6
  (64 x 248k), about 1.5% of a step, and was not worth the code.
- **Decode is memory-bandwidth bound** at ~27-32 GB/s for dense and MoE alike
  (weight bytes per token over step time: Qwen3-1.7B 1.18 GB in 36 ms,
  LFM2.5-8B-A1B 1.0 GB in 34 ms, Gemma-4 26B-A4B 2.4 GB in 90 ms), against a
  45-48 GB/s read ceiling on this machine. Plain OpenVINO decode of Qwen3-1.7B
  is flat from 4 to 24 threads (33.5-34.5 ms), so a single stream needs ~4
  CPUs; only reading fewer bytes makes it faster. On MoE models
  `GatherMatmulCompressed` is 62-78% of node time.
- **Dense and PagedAttention kernels show no waste in the profile**, though
  llama.cpp decodes a single stream faster (Comparison with llama.cpp).
  Per-node `PERF_COUNT` profile on `2027.0.0.dev20261208` (8 CPUs, ms per
  infer):

  | | prefill 2.1k | decode c1 | decode c8 | prefill chunk at 6-14k | decode at 13.8k |
  |---|---|---|---|---|---|
  | Qwen3-1.7B: compressed matmuls | 1066 | 28.7 (lm_head 6.8) | 31.3 (lm_head 7.0) | 1917 | 29.9 |
  | Qwen3-1.7B: PagedAttention | 178 | 1.0 | 1.9 | 1952 | 29.8 |
  | LFM2.5-8B-A1B: expert matmuls | 1891 | 14.8 | 67.3 | - | - |
  | LFM2.5-8B-A1B: dense matmuls | 521 | 12.0 (lm_head 5.8) | 13.1 | - | - |

  Decode reads at the bandwidth limit everywhere: the tied `u8` lm_head
  (311 MB on Qwen3-1.7B) takes 6.8 ms, 45 GB/s, and is 22% of a single-stream
  step; at 13.8k context PagedAttention reads ~0.8 GB of `u8` KV in 29.8 ms.
  Long-context prefill attention runs at ~1.9 TFLOP/s, the matmul ceiling.
  More rows are almost free on a dense model (8 rows cost 34 ms against 30
  for one), which is what speculative decoding uses, and cost 4.6x on the
  MoE experts. So an exact gain on dense models can only come from fewer
  target forwards per token.
- **A draft model would give dense models about 1.2-1.35x, single stream.**
  Qwen3-0.6B-int4 as the draft for Qwen3-1.7B-int4 (6 chat prompts in
  English, Python/bash and Korean, 256 greedy tokens each; the draft's
  next token compared at every position of the target's text): it agrees on
  70% of positions (62-77% per prompt), so k=1 / 2 / 3 drafts yield 1.70 /
  2.21 / 2.47 tokens per target forward. With a 30.3 ms target step, 0.55 ms
  per extra verified row and a 13.5 ms draft step (408 MB read per token)
  that is 26.1 / 26.4 / 29.1 ms per token, 1.16x at best; a draft lm_head
  cut to the MTP draft vocabulary (about 9 ms) would reach 1.29x / 1.36x at
  k=1 / 2. vLLM 0.35.0 accepts an IR directory as the `draft_model` (only
  the plugin's method check rejects it), and it would be served like the
  MTP layer: draft KV as extra layers on the target's block table. Not
  implemented: 1.16x is single-stream on dense models only and fades with
  concurrency as MTP's does, the vocabulary cut needs a token list no draft
  IR ships, and it needs a smaller IR with the target's vocabulary.
- **Qwen4-35B-A3B: concurrent decode waits on per-expert GEMVs.** Per-node
  `PERF_COUNT` profile on the patched plugin (`cde763a4afd` with #40818 and
  #40823; 8 CPUs, 32 GiB, a host that other VMs kept at 75-80% of its usual
  speed; ms per infer):

  | | prefill 2.2k | decode c1 | decode c8 |
  |---|---|---|---|
  | expert matmuls (`GatherMatmulCompressed`) | 6020 | 21.0 | 182 |
  | dense matmuls (`FullyConnectedCompressed`) | 2786 | 39.5 (lm_head 13.7) | 48.1 |
  | `GatedResidual` | 1229 | 9.1 | 15.6 |
  | `PagedGatedDeltaNet` | 1414 | 1.6 | 10.8 |
  | `PagedSparseAttention` | 1101 | 0.4 | 0.7 |
  | infer | 14008 | 82.5 | 278 |

  Single-stream decode is read-bound like the other models: 4 threads give
  the 8-thread step (85.5 ms), one thread 168 ms. With 8 requests the experts
  are 68% of the step. A step runs 8 experts x 3 matmuls x 40 layers per row,
  each a GEMV over 0.5 MB of `u4` weights that the plugin splits over all
  threads, one GEMV after another: 8 threads run them only 2.8x faster than
  one (182 against 504 ms). Running several GEMVs at once
  (openvinotoolkit/openvino#40985, merged, ours, in the image from `dev20261229`) took the
  experts to 145-149 ms. On the `dev20261210` pin, against the same patched
  build without it, Qwen4 8-concurrent decode went from 27.6-34.2 to
  32.4-38.4 tok/s (two alternations); the full smoke test and Qwen4 kept
  every hash, and MTP k=2 on Qwen4 and ngram k=3 on LFM2.5-8B-A1B, the two
  single-request ways to get several rows per step, kept their greedy text.
  LFM2.5's 8-concurrent throughput did not move measurably. On master
  (`16c0b98b`) the upstream `*GroupedMatMul*`, `*WeightsDecompression*`,
  `*MoE*` and `*FullyConnected*` functional tests pass with it (3843 passed,
  0 failed; the 130 skips are bf16/Brgemm FC cases this host cannot run),
  and the uneven-routing MoE cases run GEMVs and GEMMs in the same call.
  Seeded `n > 1` requests are not a reproducible check on MoE models (Known
  Limitations).
  With the 2026-12-17 IR on `dev20261222` (vLLM 0.36.0rc1, loaded host,
  alternated) the gain is smaller: 20.6-21.6 -> 23.4-23.6 tok/s at 8
  requests, 26.4-27.3 -> 29.6-30.4 at 16. The pinned head (`ee7bb687`) fixes
  a crash in builds without `TBB_ADAPTIVE` and is as fast. Keeping each GEMV
  on one thread lost 5% at 8 requests and 8% at 16 on the loaded host, though
  a single layer timed alone showed no difference.
  What is left of the 8-concurrent expert time is per-row arithmetic, not
  bandwidth, and little of it is avoidable. 8 concurrent essay prompts
  (62 steps x 40 layers) picked 38.8 distinct experts per layer for 64
  picks (56.8 if routing were uniform), so reading each once would be
  2.34 GB a step against 3.87 GB row by row. Timed inside the executor
  (patched `4f69002a305`, 64 GiB), per-row GEMVs take about 90% of
  `GatherMatmul`. Running every GEMV a second time on the same thread,
  with its weights in cache, added 60-62% to that phase (30.1-30.4 ->
  48.2-49.2 s over the run, same output), so a GEMV is mostly `u4`
  decompression and arithmetic, and only the 39% of rows that repeat an
  expert another row already uses could save part of it: at most about 10%
  of 8-concurrent throughput on these prompts, about 3% with uniform routing. oneDNN's GEMM
  does not get there: sending experts with 2 or more rows to it took c8
  from 37 to 35 tok/s, all of them to 25-26, and all-GEMV left it at 37.5.
  A kernel that decompresses an expert once for its 2-8 rows would belong
  in oneDNN, a submodule outside the `PATCHES` rule. Which of the two paths
  an expert takes follows its row count, so batch composition changes MoE
  output (GEMM only gave the same c8 text on every run).
  On `2027.0.0.dev20261210` `PERF_COUNT` puts single-stream expert time
  anywhere from 28 to 53 ms per step between runs, against a stable
  18.6-18.8 on `dev20261208`, while client-timed decode is the same on both
  (128 tokens in 10.8-11.3 s); check per-node numbers on it against client
  timing.
  Prefill has one more kernel off its ceiling: `PagedSparseAttention`
  (110 ms per layer for a 2048-token chunk, 8% of the prefill) splits its
  (token, head pack) items over the threads in token order. A causal token
  attends its past, so with the static TBB partitioner this model compiles
  to, the thread holding the last tokens gets nearly twice the average work.
  Giving each thread every eighth item instead takes the ten layers from
  1094-1119 to 679-711 ms per 2048-token chunk (3% of the prefill) with the
  same text and logprobs on 2.3k-token prompts and unchanged smoke-test
  hashes; the 246-token second chunk, whose tokens all attend the full
  2048-token budget, stays at 173-193 ms. `TBB_PARTITIONER=AUTO` balances it
  as well (631-645 ms) but slows `GatedResidual` from 1230 to 1630 ms. The
  change is not AMX-specific, since the AMX tile items are split the same
  way. It is openvinotoolkit/openvino#40984 (open, ours) and the third
  entry of `PATCHES`: the patched build kept every smoke-test hash, Qwen4's
  included, and the upstream `*SparsePA*` functional tests pass.
  The SIMD kernels themselves are register-blocked FMA loops; what is left
  without AMX is their f32 arithmetic.
  `GatedResidual` (the hyper-connection mix, 80 nodes, 1.18-1.21 s of a
  2048-token chunk, 10%) has no such fix. Timed inside the executor (patched
  `4f69002a305`, 256-row tiles, ms per chunk over the 80 nodes): down GEMM
  (8192 -> 256) 443-453, up GEMM (256 -> 8192) 422-428, the two RMSNorm
  passes 130-138, mix 56-60, inject GEMM (8192 -> 4) 128-130. The two
  GEMMs run at about 1.5 TFLOP/s, and larger tiles make every step slower
  (2048-row tiles: down 563-582, RMSNorm 441, mix 341-348), since the f32
  tile buffers then leave the cache. The inject GEMM costs as much as one
  64-column block of the down GEMM for 4 columns. Computing it outside
  oneDNN would change its arithmetic, and so the output hashes, to save
  about 1% of the prefill; deriving the bf16 RMSNorm copy from the f32 one
  would save at most another 0.5%. Neither is worth a PR.
  `VLLM_OPENVINO_DYNAMIC_QUANTIZATION_GROUP_SIZE=0` does not change the
  picture (down 374-381, up 465-476, inject 114-119).
- **Hybrid-PA time goes to OpenVINO's GatedDeltaNet kernel.** Per-node
  `PERF_COUNT` profile on 2026.5.0 (1906-token prefill, 128-token greedy
  decode, loaded host). The CPU plugin reports each node's running average
  over the request's infers, so per-infer times are differences of averages;
  they summed to within 2.5 ms of the infer wall time.

  | | prefill | decode c1 | decode c16 |
  |---|---|---|---|
  | Qwen3-1.7B | 2.66 s: matmul 84%, PA 11% | 40 ms: matmul 94% | 50 ms: matmul 86%, PA 10% |
  | Qwen3.5-0.8B | 6.99 s: GDN 75%, matmul 12% | 23.5 ms: matmul 77%, GDN 16% | 84 ms: GDN 62%, matmul 26% |
  | Qwen3.5-2B | 8.27 s: GDN 62%, matmul 27% | 45 ms: matmul 88%, GDN 8% | 106 ms: GDN 46%, matmul 44% |

  `PagedGatedDeltaNet` costs the same on both Qwen3.5 sizes (5.1-5.2 s
  prefill, 3.3 ms c1, 48-50 ms c16; both have 18 GDN layers of 16 x 128 x
  128), and it is why Hybrid-PA prefill and batched decode trail dense models.
  The CPU kernel (`recurrent_linear_attn_paged_impl`, last changed in #36160)
  splits work over (sequence, value head, value dim) and walks tokens one at a
  time in each item, re-reading and L2-normalizing q and k in all 128 items of
  a head through scalar indexed loads. Its prefill runs the ~72 GFLOP
  recurrence at about 14 GFLOP/s, and at c16 it reads and writes ~0.3 GB of
  bf16 state per step, about 10 ms at this host's bandwidth, in 48-50 ms.
  `PagedCausalConv1D` is 3-5%. It is OpenVINO kernel work, not a plugin
  setting. openvinotoolkit/openvino#40818 (open, ours) gives a work item 32
  state rows of a head, so q and k are loaded and normalized once per token
  for all of them, with the same per-row arithmetic. A 2026.5.0 plugin built
  with it kept every smoke-test output and logprobs hash and, alternated with
  the unpatched build (3 x 1906-token prefill / 128 tokens at 1 request / at
  16 concurrent, seconds): Qwen3.5-0.8B 16.8-20.8 / 2.6-2.7 / 9.8-11.3 ->
  6.0 / 2.3 / 5.1; Qwen3.5-2B 21.3-22.1 / 4.8-5.0 / 12.6-13.3 -> 10.3-10.5 /
  4.5 / 7.8; Qwen3.6-35B-A3B (4 concurrent) 76-89 / 9.7-10.5 / 22-30 ->
  26.7 / 8.3 / 16.4. The GDN node on Qwen3.5-0.8B went from 3876 to 270 ms
  per prefill and from 33 to 5.1 ms per c16 step. Re-measure the Hybrid-PA
  rows of this document once it is in a release; until then
  `scripts/build-cpu-plugin.sh` builds it and #40823 into the image's CPU
  plugin (Comparison with OpenVINO GenAI).

  #40818 alone gives Qwen3.5-4B-int4 nearly all of what the patched plugin
  does (`dev20261222`, `genai-bench.py`, no speculation, two alternated rounds
  on a loaded host, tok/s):

  | | prefill, 2.2k tokens | 1 | 8 | 16 |
  |---|---|---|---|---|
  | stock | 98-102 | 10.7-10.8 | 51-52 | 68 |
  | #40818 only | 260-269 | 11.6 | 76-79 | 125 |
  | all patches | 286-291 | 11.8-12.1 | 71-75 | 121-126 |

  The kernel also slows a prompt down when others decode. Its work items are
  ordered by sequence first, and the static partition gives a long prompt's
  contiguous items to a few threads while the rest get one-token sequences.
  Each decoding request added about 9% to a prefill step. Iterating the
  sequences innermost, a one-line change in #40818's
  head `3caf2e44`, removes it: Qwen3.5-4B, 2.7k-token prompt in 512-token chunks next to 0 / 4 /
  8 decoding requests, no speculation, 280-288 / 189-199 / 155-165 -> 262-289 /
  265-274 / 262-269 tok/s; 8 and 16 concurrent decodes unchanged; every
  smoke-test hash unchanged, Qwen4 included. In the README's chunked prefill
  load the longest pause at 512 goes 3.1-3.2 -> 2.0-2.2 s on 4B and
  5.2-5.5 -> 3.9-4.1 s on 9B, and the whole load finishes about 20% sooner
  (85-87 -> 68 s, 141-145 -> about 120 s). The same reordering of `PagedCausalConv1D` made no clear
  difference.

  With that kernel fixed, a Qwen3.5-0.8B prefill is 1707 ms, of which the
  18 `Swish` ops behind the conv take 303. The transformation leaves
  `PagedCausalConv1D -> Unsqueeze -> Swish` on `[tokens, 6144, 1]`, and for a
  dynamic shape the CPU eltwise executor does not collapse dims: it calls its
  JIT kernel once per run of the last dim, here once per element. The loader
  moves the `Swish` in front of the `Unsqueeze` (31 ms on `[tokens, 6144]`);
  openvinotoolkit/openvino#40824 reports the executor (a bare `Swish` on
  `[?, 6144, 1]` with 1906 rows: 18.0 ms, 2.1 ms with a static shape).
  Output and logprobs hashes are unchanged on every smoke-test configuration
  and on Qwen3.5-2B; on stock 2026.5.0 it cut 3 x 1906-token prefill by
  4-11% and 16-concurrent decode by 2-8% on Qwen3.5-0.8B and 2B, and with #40818 the prefill goes
  1707 -> 1467 ms.
  `PagedCausalConv1D` itself (271-283 ms of that prefill) shifts its state
  per channel and re-converts the weights on every token.
  openvinotoolkit/openvino#40823 (open, ours) reads the taps from the input
  rows once a sequence has `window - 1` tokens in the call, with the same
  multiply-add chain: 283 -> 50 ms, decode unchanged. With `cache_interval`
  1 (draft verification) a flushed state is copied from the input rows
  straight into the cache when the cache has the input's type; without that,
  a sequence of exactly `window` tokens lost 5% to the f32 rebuild. Node time
  at 6144 x 4 taps, bf16, 16 sequences: 4 tokens 664 -> 634 us, 8 tokens
  1306 -> 756, 64 tokens 11730 -> 3882, output and state bit-identical. The
  head `0dfd2a43` (now `81d0210d`, two preprocessor lines more, same hashes)
  only restructures that code after review: the full
  smoke test keeps every hash, Qwen4's current IR gives the stock plugin's
  (vLLM 0.36.0rc1), and LFM3-1.7B decodes at 25.5-26.4 tok/s against 26.4-26.6
  before, alternated. A 2026.5.0 plugin with
  #40818 and #40823 kept every smoke-test hash; against #40818 alone, 3 x
  1906-token prefill went 4.46-4.52 -> 3.69-3.72 s on Qwen3.5-0.8B and
  7.97-8.05 -> 7.32-7.44 s on Qwen3.5-2B (16.7-16.8 and 20.8-22.0 s on stock
  2026.5.0 before the `Swish` move). What remains of the 0.8B prefill
  (1232 ms) is compressed matmuls 698 and the GDN kernel 316.

  LFM short-conv blocks (LFM2.5, LFM3) hit the same executor through their
  gates: the in-projection is transposed to `[tokens, 3 x channels, 1]` and
  split, and `B * x` (before the conv) and `C * y` (after it) multiply
  `[tokens, channels, 1]` tensors, 26 ops on LFM3-1.7B and 36 on
  LFM2.5-8B-A1B. The loader squeezes them to `[tokens, channels]`. Output and
  logprobs hashes are unchanged; alternated runs on the 2027.0 nightly
  (1616-token prefill, 8 CPUs): LFM3-1.7B 645-664 -> 690-702 tok/s,
  LFM2.5-8B-A1B 486-506 -> 519-520, decode and 8-concurrent unchanged. On
  LFM3-1.7B the int4 matmuls are then 87% of a prefill and the rest is the
  conv 4%, PagedAttention 3%, the SwiGLU `Multiply` 2% and the gate split 1%;
  the matmuls are 88-92% of decode and 8-concurrent steps. GenAI is at parity
  without the move (prefill 657, decode 25.9, c8 189 against the plugin's 688,
  26.2, 185 before it). Dynamic quantization group 64 would add 13-25% to
  this prefill, but it costs 2.5% of single-stream decode (26.5 -> 25.9 tok/s;
  group `0` 25.7), as it costs dense models about 1% (Qwen3-1.7B 24.5 ->
  24.2). The cost is the lm_head: oneDNN's dynamic
  quantization kernel prefetches the weights one `rd_block` ahead, and
  `rd_block` is the group, so 64 doubles the distance. A one-row u4
  FullyConnected of 128000 x 2048 took 3.7 ms at 32 and 4.5 ms at 64 (8 CPUs);
  every size up to 65536 x 2048 was within 1%, and with the distance held at
  32 rows the two groups matched. openvinotoolkit/oneDNN#354 (open, ours) caps
  it at 32 rows (group 32 compiles to the same code): group 64 128000-row
  FullyConnected 4149-4982 -> 3408-4072 us, group 64 decode faster in 3 of 3
  alternated rounds on LFM3-1.7B and 3 of 4 on Qwen3-1.7B with prefill
  unchanged, every smoke-test hash unchanged. On the dense defaults (group
  64), the patched plugin without and with it, three alternated rounds:
  Qwen3-1.7B (152k vocabulary) 23.20-23.31 -> 23.79-24.31 tok/s and
  gemma-4-E2B (262k) 18.33-19.39 -> 19.24-20.30, same outputs.
  `scripts/build-cpu-plugin.sh` builds it into the patched image.
- **KV precision: the `u8` default is the fastest.** Qwen3-1.7B decode at
  1.2k / 4.5k / 8.7k / 17.5k context: `u8` 36 / 43 / 51 / 70 ms, `bf16`
  37 / 48 / 61 / 88 ms; prefill is the same. On 80 teacher-forced positions
  per model (500-12k-token prompts) `u8` vs `bf16` top-1 agreement was 79/80
  on Qwen3-1.7B and Qwen2.5-Coder-0.5B, mean top-20 KL 0.007 / 0.016 nats,
  not growing with context; the flips were near ties. This bounds the effect;
  it does not replace a task benchmark.
  The CPU plugin on 2026.5.0 also accepts `KV_CACHE_PRECISION=u4` (key
  `[heads, 32 + 16, head]`, value `[heads, 32, head + 16]`, 53% of the u8
  block). The plugin does not offer it. A local trial on Qwen3-1.7B decoded
  at 0.9k / 7.6k / 16.9k context in 43 / 57 / 74 ms (`u8` 46 / 64 / 85,
  `bf16` 45 / 72 / 110). Against `bf16` on 33 next-token positions
  (0.3k-20k tokens), top-20 KL was 0.029 nats mean / 0.29 max with 30/33
  top-1 agreement; `u8` gave 0.0028 / 0.013 and 33/33. Serving u4 would
  also need a spec page smaller than vLLM's `uint8` page, which
  `page_size_padded` cannot express.
- **Prefill is at the matmul ceiling** (~2.5 TFLOP/s; Qwen3-1.7B ~840-890
  tok/s at 1k tokens) and slows with context (845 / 732 / 607 / 403 tok/s at
  the four lengths above) as attention grows to about half the time. The PA
  op's XAttention sparse prefill is not used: the CPU kernel applies it only
  to single-sequence steps and it approximates attention.
- **Dynamic activation quantization** is the one prefill lever found.
  `VLLM_OPENVINO_DYNAMIC_QUANTIZATION_GROUP_SIZE` (unset = the IR's
  `runtime_options` group if it names one, else OpenVINO's 32; the plugin
  then sets 64 except on MoE models). 192 teacher-forced positions per model
  (48 cuts of up to 3.6k tokens in English prose, Python and Korean), top-20
  KL against `0` (unquantized activations); 95% paired-bootstrap interval of
  the excess over 32. Runs are deterministic (a repeated run gave KL 0).
  Prefill on a loaded host, compare within a model:

  | | prefill 1k / 3.6k (tok/s) | mean KL (nats) | top-1 agreement | excess over 32 |
  |---|---|---|---|---|
  | Qwen3-1.7B, 0 | 595 / 530 | - | - | - |
  | Qwen3-1.7B, 32 (default) | 718-734 / 619-650 | 0.0017 | 189/192 | - |
  | Qwen3-1.7B, 64 | 913 / 781 | 0.0029 | 189/192 | +0.0012 [0.0005, 0.0022] |
  | Qwen3-1.7B, 128 | 1023 / 836 | 0.0044 | 188/192 | +0.0027 [0.0019, 0.0035] |
  | Qwen3.5-0.8B (Hybrid-PA), 0 | 282 / 269 | - | - | - |
  | Qwen3.5-0.8B, 32 | 291 / 281 | 0.0015 | 185/192 | - |
  | Qwen3.5-0.8B, 64 | 303 / 290 | 0.0020 | 188/192 | +0.0005 [0.0002, 0.0008] |
  | Qwen3.5-0.8B, 128 | 292 / 276 | 0.0027 | 183/192 | +0.0012 [0.0009, 0.0015] |
  | LFM2.5-8B-A1B (MoE), 0 | 474 / 470 | - | - | - |
  | LFM2.5-8B-A1B, 32 | 508-514 / 502-513 | 0.032 | 169/192 | - |
  | LFM2.5-8B-A1B, 64 | 525 / 520 | 0.032 | 172/192 | -0.0000 [-0.0073, 0.0070] |
  | LFM2.5-8B-A1B, 128 | 525 / 536 | 0.047 | 174/192 | +0.014 [0.0008, 0.035] |
  | gemma-4-E2B, 0 / 32 | 434 / 374 -> 517 / 443 | 0.0096 | 184/192 | - |
  | Qwen3.6-35B-A3B (MoE, Hybrid-PA), 0 / 32 | 63 / 64 -> 72 / 72 | 0.0070 | 179/192 | - |
  | gemma-4-26B-A4B (MoE), 0 / 32 | 202 / 197 -> 214-223 / 206-209 | 0.238 | 150/192 | - |

  (The last three in 16 GiB / 32 GiB containers with `--language-model-only`.)
  On the dense model 64/128 give +25-40% prefill over 32 at a measurable but
  small cost, below the `u8` KV cache's 0.007 nats. Qwen3.5 prefill barely
  moves on the stock plugin (the matmuls are not its bottleneck), and 128 adds a heavy tail on
  LFM2.5-8B-A1B (max 2.3 nats, Korean mean 0.10) for 2-4% more prefill.
  The cost of 32 itself is per model, not per architecture: 0.007-0.010
  nats on Qwen3.6-35B-A3B and gemma-4-E2B, 0.032 on LFM2.5-8B-A1B, and 0.238
  on gemma-4-26B-A4B, where a fifth of the argmax tokens flip (repeated runs
  were identical), for +5-10% prefill. Next-token accuracy on the same text
  did not drop with 32 on any of them (gemma-4-26B-A4B 82/192 both), and on
  the first 300 GSM8K test questions (greedy chat, 768 tokens)
  gemma-4-26B-A4B solved 289 with `0` and 288 with 32: only 86 answers were
  identical, 2 were solved only with `0` and 1 only with 32. The shift
  changes wording, not accuracy. Single-stream decode is fastest at 32:
  64 costs Qwen3-1.7B about 1% (24.5 -> 24.2 tok/s, three alternated
  rounds), which the dense default accepts for the prefill; the cost is a
  oneDNN prefetch distance on the lm_head that openvinotoolkit/oneDNN#354
  fixes (Performance Profile, LFM short-conv).
  The plugin sets 64 when the variable is unset on PA models without a
  router `TopK` (dense) and, for the reasons below, on Hybrid-PA models
  without one, and leaves OpenVINO's 32 on MoE.
  A group in the IR's `runtime_options` wins over both. Keep it within the
  weight compression group: gemma-4-12B-it (int4, weight group 64, 3.2k-token
  prefill, 8 CPUs) ran 96 / 115 / 76 tok/s at 32 / 64 / 128, whether 128
  came from the variable or from an IR hint. optimum-intel's hints match the
  weight group (gemma-4-26B-A4B 64, gemma-4-31B 128).
  Teacher-forced through the serving path (48 cuts of up to 3.6k tokens of
  this repository's README, runner source and Korean AGENTS.md; top-20 KL
  against `0`, both sides renormalized over their top-20, token ids as keys;
  95% paired-bootstrap interval of 64's excess over 32; 3k-token prefill, 8
  CPUs, loaded host):

  | | prefill 0 / 32 / 64 (tok/s) | KL 32 / 64 (nats) | top-1 32 / 64 | excess of 64 |
  |---|---|---|---|---|
  | Qwen3-1.7B int4 | 514-542 / 620-672 / 745-796 | 0.0020 / 0.0029 | 46 / 47 | +0.0008 [0.0002, 0.0016] |
  | Qwen3-1.7B int8 | 513-534 / 636-683 / 715-773 | 0.0014 / 0.0027 | 48 / 47 | +0.0012 [0.0004, 0.0023] |
  | gemma-4-E2B | 395-405 / 445-483 / 532-573 | 0.0110 / 0.0126 | 44 / 47 | +0.0016 [-0.0029, 0.0057] |
  | MiniCPM5-1B | 993-1032 / 1137-1232 / 1352-1437 | 0.0020 / 0.0022 | 47 / 47 | +0.0002 [-0.0006, 0.0009] |
  | Qwen2.5-Coder-0.5B | 1699-1918 / 1892-2265 / 2104-2637 | 0.0015 / 0.0022 | 46 / 48 | +0.0007 [0.0001, 0.0013] |
  | Phi-3.5-mini | 211-216 / 256-262 / 297-310 | 0.0054 / 0.0079 | 46 / 48 | +0.0025 [-0.0034, 0.0115] |

  Phi-3.5-mini's worst cut grows from 0.061 to 0.251 nats; elsewhere the
  maximum stays within 0.02 of 32's.

  Hybrid-PA gains as much once the GatedDeltaNet and conv kernels are out of
  the way. Group 32 -> 64 on `dev20261222`, means of three alternated rounds
  of `genai-bench.py` on a loaded host (tok/s; TTFT in ms):

  | | prefill | decode | c8 | repeated-context TTFT |
  |---|---|---|---|---|
  | Qwen3.5-0.8B, patched | 1231 -> 1359 | 47.1 -> 47.6 | 265 -> 276 | 213 -> 176 |
  | Qwen3.5-2B, patched | 642 -> 749 | 24.0 -> 23.7 | 143 -> 152 | 379 -> 328 |
  | LFM3-1.7B, patched | 695 -> 817 | 26.9 -> 26.8 | 191 -> 193 | 182 -> 164 |
  | Qwen3.5-0.8B, stock | 305 -> 297 | 41.7 -> 41.8 | 158 -> 157 | 774 -> 739 |
  | Qwen3.5-2B, stock | 248 -> 268 | 22.3 -> 21.9 | 110 -> 112 | 913 -> 876 |
  | LFM3-1.7B, stock | 699 -> 831 | 26.7 -> 25.5 | 189 -> 189 | 181 -> 158 |

  On the stock plugin LFM3 pays 3-4% of single-stream decode (the lm_head
  prefetch) until openvinotoolkit/oneDNN#354 is in the nightly, which only
  prompts more than about 8 times as long as the answer win back; set the
  variable to 32 there for decode-heavy use. Teacher-forced as above with 96
  cuts and no prefix cache, KL against `0` at 32 / 64: Qwen3.5-2B 0.0012 /
  0.0019 (excess +0.0007 [0.0003, 0.0012], top-1 92 / 93), LFM3-1.7B 0.0029 /
  0.0043 (+0.0013 [0.0003, 0.0025], 93 / 90); the text's next token was the
  top-1 on 56 / 56 / 55 and 47 / 48 / 46 cuts at `0` / 32 / 64.
- **MoE expert matmuls run without that quantization.** On LFM2.5-8B-A1B
  `GatherMatmulCompressed` is 67% of a 1904-token prefill (2.18 of 3.27 s)
  and 83% of a 16-concurrent decode step (110 of 133 ms). 92% of the prefill
  share is inside the per-expert oneDNN GEMMs (gather/scatter 6%, bucket
  padding 7% of rows), which run at 1.0-1.07 TMAC/s from 128 to 2048 rows
  for every expert shape, against 1.39-1.49 for the dense
  `FullyConnectedCompressed` nodes of the same model with the same `u4`
  weights and group-128 scales. The difference is the quantization above:
  the CPU plugin applies it to `u4`/`u8` weights in `FullyConnected`, but in
  `GatherMatmul` only to `u3` (2026.5.0 and master). A 2026.5.0 plugin with
  that restriction lifted for `u4`/`u8` ran the expert GEMMs at 1.32-1.43
  TMAC/s (alternated runs, 3 x 1904-token prefill / 128 tokens at 16 or 4
  concurrent; KL as in the table, against group size `0`, 192 positions):

  | | prefill | concurrent decode | KL: dense only -> with experts | excess |
  |---|---|---|---|---|
  | LFM2.5-8B-A1B | 9.6 -> 7.8-7.9 s | 18.6-19.8 -> 15.3-15.4 s | 0.0275 -> 0.0270 | -0.0006 [-0.0074, 0.0073] |
  | Qwen3.6-35B-A3B | 20.5 -> 18.6-19.7 s | 17.1-17.4 -> 16.0-16.1 s | 0.0068 -> 0.0062 | -0.0006 [-0.0021, 0.0007] |
  | gemma-4-26B-A4B | 19.9-20.1 -> 16.3-16.6 s | 18.3-18.7 -> 15.5-15.6 s | 0.255 -> 0.440 | +0.185 [0.017, 0.423] |

  Single-stream decode is unchanged. The gain remains on top of #40985:
  the same change over the patched plugin (alternated servers, four rounds on
  LFM2.5, three on Qwen4 with vLLM 0.36.0rc1; tok/s; KL over 144 positions):

  | | prefill | 4 concurrent | 16 (LFM2.5) / 8 (Qwen4) | KL | excess |
  |---|---|---|---|---|---|
  | LFM2.5-8B-A1B | 535 -> 624 | 55.7 -> 60.0 | 132 -> 147 | 0.0262 -> 0.0340 | +0.0078 [0.0005, 0.0161] |
  | Qwen4-35B-A3B | 1549 -> 1630 | 22.5 -> 23.8 | 33.4 -> 35.3 | 0.0302 -> 0.0229 | -0.0072 [-0.0208, 0.0026] |

  Group 64 instead of 32 changes nothing on LFM2.5 (0.0334). 144 positions
  are too few to judge the KL; over 14.6k positions (full vocabulary, stateful
  IR, group 32 against `0`, patched plugin on `dev20261222`; 48 passages of
  English docs, Python and Korean, and 24 chat answers; 95% bootstrap over
  passages) the experts cost nothing on LFM2.5 and a little on Qwen4:

  | | KL: dense only -> with experts | excess | on chat answers | log loss of the text |
  |---|---|---|---|---|
  | LFM2.5-8B-A1B | 0.1003 -> 0.0981 | -0.0022 [-0.0109, 0.0058] | 0.0048 -> 0.0053 | -0.0007 [-0.0164, 0.0152] |
  | Qwen4-35B-A3B | 0.0350 -> 0.0370 | +0.0020 [0.0003, 0.0037] | 0.0313 -> 0.0319 | +0.0048 [-0.0007, 0.0102] |

  Another user's 6144 positions of LFM2.5 on AVX2-VNNI agree (0.0365 ->
  0.0372, in openvinotoolkit/openvino#40837); single-stream decode also went
  16 -> 24 tok/s there. The output does change, most on gemma-4-26B-A4B. Its answers do not get
  worse: on the first 300 GSM8K test questions (greedy chat, 768 tokens, 8
  concurrent, 32 GiB) it solved 289 with quantization off, 288 with the
  dense layers at the IR's group 64 and 289 with the experts too (one run
  each). Against quantization off, the expert run lost one question and won
  one, although only 77 answers were identical (85 with dense only).
  Throughput went 32.3 -> 36.2 tok/s. Its large
  KL is routing amplifying any rounding error on raw text, not something
  quantization does to it. Full-vocabulary KL in the stateful IR, patched
  plugin, group 64 (32 on LFM2.5), 1947 positions of README, Python and
  Korean text without a chat template / 581-685 positions of GSM8K answers in
  the chat template:

  | | gemma-4-26B-A4B | gemma-4-E2B | LFM2.5-8B-A1B |
  |---|---|---|---|
  | bf16 instead of f32, no quantization | 0.419 / 0.0018 | 0.005 / 0.0005 | 0.033 / 0.0042 |
  | bf16, dense layers quantized, against bf16 | 0.377 / 0.0041 | 0.037 / 0.0038 | 0.083 / 0.0076 |
  | bf16, experts quantized too, against bf16 | 0.413 / 0.0038 | - | - |

  In f32, quantization costs gemma-4-26B-A4B 0.515 on raw text and 0.044 with
  the router outputs fixed to the unquantized run's; the first ten layers
  alone cost 0.458, the last ten 0.021. Activation outliers do not explain it:
  the relative quantization error (1.1-1.4%) is that of E2B. Judge a precision
  change on this model with chat-formatted text or answers, not raw text.
  #40837 asks whether the `u3` restriction is intended;
  `GroupedMatMul` already quantizes `u4`/`u8`. The change is not in
  `PATCHES`, which takes only open upstream PRs.
- **Other CPU compile properties** (Qwen3-1.7B, concurrency 1/8) are best at
  OpenVINO's defaults: `INFERENCE_PRECISION` (already bf16), `ENABLE_CPU_PINNING`
  (already on). `ENABLE_HYPER_THREADING=false` cost 13% at concurrency 8 and
  `KEY/VALUE_CACHE_GROUP_SIZE=64` did not help. `PERFORMANCE_MODE=THROUGHPUT`
  gave +28-31% single-stream and +10% at concurrency 8 over LATENCY on
  Qwen2.5-Coder-0.5B, at 25 -> 34 ms first-token latency.
  `NUM_STREAMS=AUTO` fragments threads across streams vLLM never runs
  concurrently (one blocking `infer` per step): `NUM_STREAMS=1` was 3.56x
  faster at concurrency 8 on Qwen3-1.7B and 2.4-2.7x on Hybrid-PA models.
- **Concurrency scaling** (decode-heavy, 256 output tokens, streaming,
  aggregate tok/s over one wave; nightly `2026.5.0.dev20261030`, two runs
  within 2%):

  | N | 1 | 4 | 16 | 32 | 64 | 128 |
  |---|---|---|---|---|---|---|
  | Qwen3-1.7B-int4 | 29 | 110 | 358 | 506 | 548 | 580 |
  | Qwen2.5-Coder-0.5B-int4 | 89 | 307 | 938 | 1303 | 1539 | 1722 |
  | LFM2.5-8B-A1B-int4 (MoE) | 32 | 59 | 119 | 177 | 254 | 329 |

  Dense models scale almost linearly to N=8-16 and gain 15-32% from 32 to
  128. MoE scales worse because a larger batch reads more experts. With 4
  CPUs Qwen3-1.7B matches 8 CPUs up to N=4 but flattens at 318 tok/s.
- **Multi-socket** (2-socket Xeon E5-2670 v3, 12 cores per socket,
  Qwen3.5-0.8B, guidellm output tok/s at 2 / 8 streams): 8 threads on one
  node 14.7 / 22.7, split 4+4 across nodes 13.0 / 18.6; 12 threads on one
  node 18.5 / 27.6, 24 across both 18.7 / 30.0. `numactl --interleave=all`
  did not close the gap (29.7), so the limit is bandwidth, not locality.
- **AVX2-only CPUs (emulated).** `OV_CPU_MAX_ISA=AVX2` drops inference
  precision to `f32` while keeping Zen 4's caches and bandwidth, so it
  approximates the ISA of Haswell/Zen 2-3, not their speed. Qwen3-1.7B, host
  shared with VMs (compare rows with each other):

  | | prefill 0.9k / 3.7k (tok/s) | decode c=1 (ms/tok) | c=8 / c=32 (tok/s) |
  |---|---|---|---|
  | int4, native (bf16) | 719 / 627 | 42.7 | 153 / 402 |
  | int4, AVX2 | 307-312 / 285 | 41.7-42.5 | 96-99 / 198 |
  | int8, AVX2 | 304 / 279 | 56.6 | 86 / 189 |
  | fp16, AVX2 | 295 / 273 | 111.3 | 58 / 154 |

  Single-stream decode is unchanged; prefill is 2.2-2.3x and batched decode
  1.6-2x slower, all from f32 matmul throughput. int4 is the fastest format
  because it reads the fewest bytes. Dynamic quantization group size has no
  effect there. N-gram (k=4) still cut copy-heavy single-stream decode from
  44.4 to 31.1 ms/tok.

  The patched plugin keeps every hash of the stock one there: the full smoke
  test and Qwen4-35B-A3B (`0.36.0-ov20261229`), with
  `ONEDNN_MAX_CPU_ISA=AVX2` set as well, which caps the oneDNN primitives. The
  GatedDeltaNet and Conv1D patches still pay: Qwen3.5-0.8B prefills 2.2k
  tokens at 264-278 -> 580-584 tok/s and serves 8 concurrent requests at
  145-147 -> 186-190 (three alternated runs). LFM3-1.7B, LFM2.5-8B-A1B and
  Qwen3-1.7B are unchanged. The cap steers kernel selection only, so an
  AVX-512 instruction reached past it would not fault on this host.

## Comparison with OpenVINO GenAI

`scripts/genai-compare.sh` runs one workload through the plugin's API and
through GenAI's `ContinuousBatchingPipeline` (the pipeline this plugin
follows) on the same IR, in the same image and OpenVINO build, each with
`--cpus=8 --memory=16g`: raw prompts, greedy, `ignore_eos`, no repetition
penalty. Prefill is a ~2k-token prompt, decode a single 256-token stream,
c8 the aggregate of 8 concurrent 128-token requests. The plugin is timed at
the HTTP client, GenAI by its own `perf_metrics`. OpenVINO and GenAI
`2027.0.0.dev20261208`, tok/s, plugin / GenAI:

| | prefill | decode | c8 |
|---|---|---|---|
| Qwen3-1.7B-int4 (PA) | 814-822 / 829-836 | 30.0-30.7 / 30.5-31.1 | 210-211 / 218-220 |
| Qwen3.5-0.8B-int4 (Hybrid-PA) | 368-369 / 337-348 | 52.8-54.0 / 55.4-55.5 | 192-198 / 191-195 |
| LFM2.5-8B-A1B-int4 (Hybrid-PA, MoE) | 579 / 581 | 33.1 / 34.2 | 90 / 94 |

The two are at parity, as expected from the same CPU kernels: the plugin
is 1-4% behind on decode, which is the API server (about 1 ms per token of
scheduling, detokenizing and streaming that GenAI's in-process number does
not have), and 6-9% ahead on Qwen3.5 prefill. Parity is the floor; a gap
beyond 5% on decode or c8 after an OpenVINO or vLLM bump is a regression to
explain. On `2027.0.0.dev20261210`, with the plugin's group-64 dynamic
quantization on dense models, two runs on a loaded host (tok/s, plugin /
GenAI): Qwen3-1.7B prefill 782-818 / 691-702, decode 23.5-24.3 / 24.7-24.9,
c8 175-183 / 176-182; Qwen3.5-0.8B decode 41.6-42.9 / 43.0-43.8, c8
154-158 / 150-152; LFM2.5-8B-A1B (one run) decode 26.3 / 27.6, c8 74.8 /
73.7. The first run put decode 5-6% behind on all three and the second
0-2%, so the gap moves with the host. Two things made GenAI look different
before they were fixed in the script:

- GenAI's `SchedulerConfig` defaults to `enable_prefix_caching=False` and
  `max_num_batched_tokens=256`; the script gives it 2048-token chunks like
  the plugin and uses a new prompt every run, so prefix caching, on by
  default in the plugin, plays no part in these numbers.
- GenAI does not read the cgroup CPU quota. Without
  `INFERENCE_NUM_THREADS=8` its LFM2.5-8B-A1B c8 was 65 tok/s instead of 93;
  the plugin caps the threads itself.
- vLLM applies `repetition_penalty` from `generation_config.json` (1.05 on
  LFM2.5-8B-A1B) and a fresh GenAI `GenerationConfig` does not. The texts
  then differ, and on a MoE model the text decides how many experts a step
  reads: c8 was 83 against 93 until the request set the penalty to 1.0.

### Repeated context

The script's last number is the median TTFT of 4 questions appended to a
2k-token context that was served once, the shape of chat turns and RAG over
one document. Patched plugin image against GenAI on the stock nightly, on a
host that other VMs kept at 75-80% of its usual speed (ms):

| | plugin | GenAI, prefix caching on | GenAI default (off) |
|---|---|---|---|
| Qwen3-1.7B-int4 | 74-101 | 66-80 | 3210 |
| Qwen3.5-0.8B-int4 | 197 | 2607-2790 | - |
| LFM2.5-8B-A1B-int4 | 357 | 343-347 | - |

Prefix caching is on by default here and off in GenAI's `SchedulerConfig`,
which is the 30-40x on the dense model for a user who changes nothing. With
it on, dense and LFM2.5 are close (with async scheduling still on, which
held the first token for one step, the plugin took 119-126, 222 and 397),
and Qwen3.5 stays 13x ahead: GenAI recomputed about 740
tokens of the context, the plugin's 256-token checkpoints
(`VLLM_OPENVINO_LA_CACHE_INTERVAL_MULTIPLIER`) at most 255, on the patched
kernels. Re-measure the dense row on a quiet host.

### With the patched CPU plugin

Parity is the ceiling as long as both run the same kernels, so the lead has
to come from the CPU plugin. `scripts/build-cpu-plugin.sh` rebuilds only
`libopenvino_intel_cpu_plugin.so` at the nightly's commit (`cde763a4afd`)
with openvinotoolkit/openvino#40818 and #40823 (both open, both ours; rules
in `upgrade-checklist.md`, Patched CPU Plugin). The same build without the
patches kept every smoke-test hash and the nightly's throughput (-0.6 to
+1.7%), so the build options are not what differs; with the patches every
output and logprobs hash is again unchanged, and Qwen4-35B-A3B gave the same
text and logprobs as on the nightly for an English, a Korean and a
2.2k-token prompt. Same workload as above, patched plugin image against
GenAI on the stock nightly (`IMAGE=localhost/vllm-openvino:cpu-patched
GENAI_IMAGE=quay.io/joopark/vllm-openvino:stock`), tok/s:

| | prefill | decode | c8 |
|---|---|---|---|
| Qwen3.5-0.8B-int4 | 1552 / 350 | 60.2 / 55.7 | 323 / 195 |
| Qwen3.5-2B-int4 | 786 / 285 | 30.0 / 28.3 | 185 / 134 |
| LFM2.5-8B-A1B-int4 | 591 / 585 | 33.3 / 33.8 | 91 / 94 |
| Qwen3-1.7B-int4 | 815 / 836 | 30.6 / 30.7 | 213 / 221 |

The gain is where the patched kernels run: GatedDeltaNet models prefill
2.8-4.4x and serve 8 concurrent requests 1.4-1.7x faster than GenAI, and
single-stream decode moves 6-8% ahead. LFM2.5 (conv only, where #40823
touches 3-5% of a prefill) and dense models stay at parity. With
openvinotoolkit/oneDNN#354 added (two runs on a loaded host, plugin / GenAI):
Qwen3-1.7B decode 24.0 / 24.3-24.5 and prefill 784-803 / 652-680,
gemma-4-E2B decode 20.1-20.3 / 19.6-20.4 and prefill 556-559 / 459-471,
LFM3-1.7B decode 25.9-26.0 / 25.1-26.5; the dense models' decode gap to GenAI
on the stock nightly (Qwen3-1.7B about 3%, group 64's lm_head cost) closes
to within noise, and their prefill stays 15-23% ahead. Qwen4-35B-A3B
(30 GatedDeltaNet layers; 64 GiB, `--max-num-seqs 8 --language-model-only`,
plugin on the nightly -> patched): prefill 87 -> 214, decode 13.3 -> 14.2,
c8 32.8 -> 41.8 tok/s. The lead lasts until the PRs reach a nightly that
GenAI ships with; the patches then leave the script.

### With MTP

`MTP=k ./scripts/genai-compare.sh` drafts k tokens with the export's MTP
head on both sides (GenAI: `draft_model` on the same directory,
`num_assistant_tokens=k`, confidence threshold 0). Qwen3.5-2B-int4, OpenVINO
and GenAI `2027.0.0.dev20261218`, loaded host (load 14-18), tok/s, plugin /
GenAI, two runs each on the stock nightly:

| | decode | c8 |
|---|---|---|
| no drafts | 22.6 / 22.5 | 109.0 / 109.2 |
| k=1 | 30.4-30.5 / 24.9-25.9 | 110.0-113.4 / 95.2-100.9 |
| k=2 | 32.5-32.9 / 23.7-24.3 | 96.5-97.2 / 83.2-83.3 |
| k=1, patched plugin | 32.9 / 25.6 | 148.4 / 95.5 |
| k=2, patched plugin | 34.8 / 23.9 | 147.6 / 79.8 |

Same IR, prompts and greedy settings on both sides; on the stock nightly
this is where the plugin is ahead on single-stream decode: 17-22% at
k=1 and 35-37% at k=2, and 12-16% at 8 concurrent requests. The lead is the
draft lm_head cut to 39,525 rows (MTP Speculative Decoding): with
`VLLM_OPENVINO_MTP_DRAFT_VOCAB=0` the plugin's k=1 fell to GenAI's numbers
(decode 25.2 against 30.2, c8 101.3 against 108.6), and GenAI's k=2 is no
faster than its k=1. With the patched plugin the lead is 29-46% on decode
and 55-85% at 8 concurrent requests.

## Comparison with OVMS and vLLM's CPU Backend

Same host, `--cpus=8 --memory=16g`, same client (chat completions, greedy,
256 tokens with `ignore_eos`, streaming). Decode is single-stream tok/s after
the first token; c4-c16 are aggregate tok/s over one wave of concurrent
requests; prefill is a 2.1k-token prompt. Plugin `113e404` on vLLM 0.33.0 and
OpenVINO 2026.5 nightly; OVMS 2026.4.1 (`--task text_generation`, defaults
plus `--rest_workers 64`). Two alternating runs
each; they agreed within 5%.

| Qwen3-1.7B | decode | c4 | c8 | c16 | c16 TTFT | prefill tok/s | peak memory |
|---|---|---|---|---|---|---|---|
| plugin, int4 IR | 22.3 | 78 | 147 | 254 | 0.55 s | 604-641 | 4.8-5.1 GiB |
| OVMS, same IR | 21.5-22.6 | 83-86 | 151-155 | 146-157 | 7.0-7.4 s | 606-611 | 1.6 GiB |

| Qwen3.5-2B (hybrid) | decode | c4 | c8 | c16 | c16 TTFT | prefill tok/s | peak memory |
|---|---|---|---|---|---|---|---|
| plugin, int4 IR | 21.0-21.2 | 59-60 | 96 | 131-133 | 2.0-2.2 s | 213-220 | 7.3-9.2 GiB |
| OVMS, same IR | 21.3 | 64 | 100 | 96 | 11.7 s | 198 | 1.8 GiB |

- On the same IR the plugin and OVMS run at the same speed up to 8
  concurrent requests; both execute the same OpenVINO PagedAttention kernels.
  The plugin rows above predate `OMP_WAIT_POLICY=PASSIVE`, which was the
  5-8% c4-c8 gap: with it Qwen3-1.7B gave 82 / 153 / 261 and Qwen3.5-2B
  64 / 97 / 133 tok/s at c4 / c8 / c16. At 4 CPUs / 8 GiB
  (`--max-num-batched-tokens 512`) the plugin gave LFM2.5-350M-int8 63-69 /
  233-265 / 763 tok/s at c1 / c4 / c16 against OVMS's 69-71 / 259 / 270, and
  Qwen3.5-0.8B-int4 35 / 82 / 117 against 32 / 78 / 78.
- Accuracy matches OVMS on the same IR (4 CPUs, greedy, OVMS 2026.4.1, first
  300 GSM8K test questions, every 28th of MMLU's 14k test questions with the
  letter answer):

  | | GSM8K | MMLU (500) |
  |---|---|---|
  | LFM2.5-350M-int8, OVMS / plugin / plugin DQ 128 | 38.3 / 38.3 / 36.7% | 32.6 / 32.4 / 33.2% |
  | Qwen3.5-0.8B-int4 (no thinking), OVMS / plugin / plugin DQ 128 | 37.7 / 37.7 / 43.0% | 33.8 / 33.0 / 31.4% |

  The plugin's text matched OVMS's on 291/300 and 495/500 (LFM2.5) and 275/300
  and 483/500 (Qwen3.5) after stripping a trailing newline OVMS emits; no
  GSM8K question was solved by only one of them. Dynamic quantization group
  128 changes outputs at near-ties (57/300 identical on LFM2.5) without a
  consistent direction: Qwen3.5 gained 16 GSM8K questions and lost 8 MMLU
  ones.
- OVMS's 8 is a default, not a limit. It admits as many requests as it has
  CPUs (16 of 16 with `--cpus=16`), so c16 ran in two waves above. The
  setting is a comment line in `graph.pbtxt`: write the file with
  `ovms --configure --model_path <dir> --task text_generation` and change
  `# OVMS_GRAPH_QUEUE_MAX_SIZE: AUTO` to a number (clamped to the host's
  hardware threads, 24 here). On OVMS 2026.5.1 Qwen3-1.7B at c16 then went
  from 160-167 to 277 tok/s, against the plugin's 301-308 in the same session.
  `rest_workers` (default: the CPU count) has to be raised as well.
- Memory: OVMS grows its KV cache on demand (`cache_size 0`); the plugin's
  default pool is sized to the container limit and its pages become resident
  as blocks are used, so its peak reflects the pool touched by the run, not a
  floor.

### vLLM's CPU backend on 0.36.0

What a user without a GPU would otherwise run: `vllm/vllm-openai-cpu:v0.36.0`
against the image on the same vLLM version (`0.36.0-ov20261229`), each with
`--cpus=8 --memory=16g` and 4 GiB of KV space, `scripts/genai-bench.py api`,
at least two alternated rounds on a loaded host (load 12-28). vLLM CPU's threads are
bound to 8 cores (`VLLM_CPU_OMP_THREADS_BIND=0-7`), which was faster than its
`auto` (15.3 against 11.8 tok/s). Ready is `podman run` to the first
`/v1/models` answer, memory is anonymous memory after the run, repeated is the
TTFT of a question appended to a served 2k-token context:

| Qwen3-1.7B | prefill | decode | c8 | repeated (ms) | ready | memory |
|---|---|---|---|---|---|---|
| plugin | 730-782 | 21.3-23.1 | 146-167 | 77-80 | 23 s | 3.7 GiB |
| plugin, patched | 739-748 | 19.9-21.6 | 149-156 | 73-79 | 23-25 s | 3.7 GiB |
| plugin, patched, 4-bit lm_head | 734-740 | 24.3-24.8 | 161-182 | 79-87 | 26-28 s | 3.8 GiB |
| vLLM CPU, w4a16 | 260-264 | 14.9-15.0 | 82 | 583-584 | 95-97 s | 8.8 GiB |
| vLLM CPU, bf16 | 531-532 | 7.6-8.0 | 58-63 | 316-345 | 85-89 s | 10.8 GiB |

| Qwen3.5-4B | prefill | decode | c8 | repeated (ms) | ready | memory |
|---|---|---|---|---|---|---|
| plugin | 97 | 9.9-10.2 | 49-50 | 2353-2382 | 47-50 s | 6.2 GiB |
| plugin, patched | 266-274 | 10.8-11.5 | 70-75 | 864-929 | 35-36 s | 6.2 GiB |
| plugin, patched, 4-bit lm_head, MTP k=2 | 248-257 | 18.9-19.7 | 80 | 952-987 | 48 s | 8.0 GiB |
| vLLM CPU, w4a16 | 129-130 | 5.3 | 29-32 | 2828-2850 | 116-120 s | 13.3 GiB |

| Qwen3.5-0.8B | prefill | decode | c8 | repeated (ms) | ready | memory |
|---|---|---|---|---|---|---|
| plugin | 294-307 | 38.2-40.1 | 150-157 | 715-810 | 30-31 s | 3.4 GiB |
| plugin, patched | 1296-1329 | 42.2-45.5 | 233-255 | 184-203 | 25-26 s | 3.4 GiB |
| vLLM CPU, bf16 | 1137-1139 | 15.7-16.0 | 100-104 | 349-351 | 83-88 s | 9.6 GiB |

- **The stock image prefills Qwen3.5 slower than vLLM CPU**: 0.75x on 4B and
  0.27x on 0.8B, whose repeated contexts are slower too. The patched one is
  2.1x and 1.1-1.2x faster.
- On vLLM CPU 0.36.0 a one-token prompt alone in its step stops the engine on
  Qwen3.5 (`causal_conv1d_fwd_cpu: expect x to be transposed`; vLLM #79077,
  open). Benchmarks have to start with a longer prompt.
- Keeping vLLM CPU's compile cache (`/root/.cache/vllm`) brings its restart to
  81-82 s (Qwen3-1.7B).
- Not covered: AMX hosts, where vLLM CPU has its own kernels.

### Comparison with llama.cpp

`scripts/genai-bench.py api <base url> <model>` against each server, one at a
time with `--cpus=8 --memory=16g`: plugin 0.36.0 on `dev20261222` (stock and
patched), OVMS 2026.5.1 on the same IR with the graph queue raised,
llama.cpp build 13709 (`4d2408eae`, `ghcr.io/ggml-org/llama.cpp:server`,
`-t 8 -tb 8 -np 16 -c 65536`) on Q4_0 GGUFs of the same models. Two alternated
rounds on a loaded host (load 13-28); decode is single-stream, repeated is the
TTFT of a question appended to a served 2k-token context:

| Qwen3-1.7B | prefill | decode | c8 | c16 | repeated (ms) |
|---|---|---|---|---|---|
| plugin | 786-800 | 23.6-24.4 | 168-179 | 320-326 | 71-73 |
| plugin, patched | 775-788 | 23.7-24.8 | 182-183 | 310-329 | 76-79 |
| OVMS | 641-662 | 23.7-24.3 | 170-178 | 291 | 72-80 |
| llama.cpp | 337-353 | 28.8-31.3 | 94-98 | 215-224 | 121-132 |

| Qwen3.5-2B | prefill | decode | c8 | c16 | repeated (ms) |
|---|---|---|---|---|---|
| plugin | 268-269 | 19.7-22.3 | 113-114 | 156-159 | 819-860 |
| plugin, patched | 751-769 | 24.2-24.6 | 154-160 | 260-267 | 327-328 |
| llama.cpp | 371-377 | 25.7-26.4 | 70-72 | 129-131 | 127-137 |

| LFM2.5-8B-A1B | prefill | decode | c8 | c16 | repeated (ms) |
|---|---|---|---|---|---|
| plugin | 536-541 | 27.0-27.6 | 76-78 | 111-120 | 341-350 |
| plugin, patched | 541-551 | 27.0-27.7 | 80-81 | 123-125 | 322-325 |
| OVMS | 396-400 | 26.5-26.7 | 71-75 | 117-119 | 350-354 |
| llama.cpp | 259-267 | 32.1-33.1 | 92-93 | 124-126 | 174 |

- llama.cpp decodes a single stream faster on all three models; the next
  section splits the gap.
- The patched plugin prefills 2.0-2.3x faster than llama.cpp on every model
  (the stock one is slower on Qwen3.5-2B) and leads dense and Qwen3.5 batching. On the MoE model it is ahead at c8 and level
  at c16. Its Qwen3-1.7B c8 was 139-141 on a freshly started server.
- llama.cpp answers a repeated context sooner on the hybrid models. The plugin
  restarts at a 256-token state checkpoint; what llama.cpp recomputes was not
  checked.
- Not covered: output quality of Q4_0 against the int4 IRs, speculative
  decoding on either side, AMX, Qwen3.5 on OVMS (it takes no raw prompts for
  multimodal exports).

#### Where the single-stream gap comes from

Qwen3-1.7B, stateful IR in process on the patched plugin, 4 threads, against
`llama bench` (alternated, loaded host):

- **Not the matmul kernels.** They read the published IR's 1.16 GB of weights
  in 33.6-35.4 ms, 33-34 GB/s, the rate of the whole llama.cpp step (1.05 GB at
  31-34 tok/s).
- **Time outside the matmuls**: 4-5 ms of a 38 ms step, 1 ms of it attention
  and about 2 ms in no node at all (1.7 of 12.6 ms on Qwen2.5-Coder-0.5B).
- **Bytes read.** The published IR keeps the lm_head (311 MB) and a fifth of
  the layers in `u8`. Step time follows the bytes: 38 ms as published, 33-35
  with a `u4` lm_head, 29-30 with every weight in `u4`.

Those bytes do not buy accuracy over llama.cpp. KL to the unquantized model
and change of the next token's log loss (33 windows of 512 tokens of this
repository's text and code and GSM8K, second half scored; the GGUFs against
their own BF16 over the same text, 66 windows):

| Qwen3-1.7B | weights file | KL (nats) | log loss |
|---|---|---|---|
| published int4 IR (group 128, 20% `u8`) | 1.18 GB | 0.109 | +0.048 |
| the same with `VLLM_OPENVINO_LM_HEAD_INT4=1` | 1.03 GB | 0.122 | +0.053 |
| NNCF group 64, AWQ + scale estimation, layers all `u4` | 1.07 GB | 0.111 | +0.051 |
| NNCF group 32, AWQ + scale estimation, layers all `u4` | 1.13 GB | 0.087 | +0.043 |
| llama.cpp Q4_0 | 1.06 GB | 0.101 | +0.047 |
| llama.cpp Q4_K_M | 1.11 GB | 0.046 | +0.016 |

- **A 4-bit lm_head is the largest lever found**; the plugin offers it (next
  section).
- **Group 32 is more accurate but slower.** OpenVINO decodes it at 41 ms
  against 38 for the published IR although it reads fewer bytes. With dynamic
  quantization group 64, the plugin's default, it was as slow as with none
  (45 ms), so the loader now leaves 4-bit weights in groups below 64 at
  OpenVINO's 32: prefill 533-537 -> 673-685 tok/s, decode 21.7-21.8 -> 23.7,
  8 concurrent 138-143 -> 164-165. No published IR used here has such groups.

#### 4-bit lm_head

`VLLM_OPENVINO_LM_HEAD_INT4=1` replaces the published IRs' `u8` lm_head by an
`i4` one in groups of 64 while loading. Off by default because it changes the
output. The MTP draft lm_head is still cut from the 8-bit weight, so drafts do
not change. Patched plugin, 8 CPUs, off -> on, two alternated rounds (one for
Gemma-4 MTP) on a loaded host, tok/s; log loss of the next token as in the
table above, 95% paired-bootstrap interval:

| | decode | c8 | log loss |
|---|---|---|---|
| Qwen3-1.7B | 24.7-24.9 -> 27.5-27.7 | 175-183 -> 189-200 | +0.005 [0.001, 0.009] |
| Qwen3.5-0.8B | 48.2-48.9 -> 56.4-58.0 | 269-272 -> 294-312 | +0.011 [0.007, 0.015] |
| Qwen3.5-2B | 24.1-24.3 -> 27.8-28.7 | 145-159 -> 176-179 | +0.017 [0.013, 0.020] |
| Qwen3.5-2B, MTP k=1 | 33.8-34.3 -> 37.7-38.5 | 170-176 -> 186 | |
| LFM3-1.7B | 26.4-27.1 -> 29.8-30.1 | 188-199 -> 203-217 | -0.001 [-0.007, 0.003] |
| LFM2.5-8B-A1B | 26.3-26.9 -> 29.9 | 79-81 -> 80-81 | -0.003 [-0.015, 0.008] |
| gemma-4-E2B | 20.6-21.2 -> 23.3-23.4 | 143-151 -> 154-155 | -0.031 [-0.039, -0.023] |
| gemma-4-E2B, MTP k=2 | 55.0 -> 61.9 | 180 -> 207 | |
| MiniCPM5-1B | 49.1-49.8 -> 55.4-55.8 | 296-322 -> 368-383 | +0.040 [0.031, 0.049] |

- Prefill is unchanged. Qwen3-1.7B, Qwen3.5-2B and LFM2.5-8B-A1B were timed
  with IRs requantized offline to the same format.
- GSM8K, first 300 questions (greedy chat, thinking off, 768 tokens, 8
  concurrent, one run each), solved off / on: Qwen3.5-2B 202 / 217,
  Qwen3-1.7B 227 / 228, MiniCPM5-1B 108 / 105. Few answers stay identical and
  each side solves some the other does not (21 / 36, 16 / 17, 32 / 29), so
  these are ties, MiniCPM5's log loss notwithstanding.
- Gemma's lower log loss is probably no gain: its loss on this raw text is
  4.2 nats, twice the other models'.
- Weights below 8 bits (Muse-Glimmer's `u4` lm_head) are left alone with a
  warning. Untested: gemma-4-12B and the 26-35B models.

### OpenVINO's torch.compile integration for vLLM

openvinotoolkit/openvino#36346 (master `67f7f12`, newer than nightly
`2027.0.0.dev20261127`, in no release) adds a `vllm.general_plugins` entry
point to the `openvino` wheel that compiles the forward of vLLM's CPU model
runner with `torch.compile(backend="openvino")`. vLLM loads the HuggingFace
checkpoint and keeps scheduling, the KV pool and sampling; OpenVINO runs the
graph with PagedAttention. It is the opposite route to this plugin, which
serves an exported IR on its own platform and runner. It is documented for
`vllm-cpu` 0.25-0.28 and needs `VLLM_USE_LAYERNAME=0`, `--block-size 32` and
`--compilation-config '{"mode": "STOCK_TORCH_COMPILE", "backend": "openvino",
"custom_ops": ["none"]}'`.

Measured with the wheel from that commit's CI on `vllm-cpu` 0.28.0
(`OV_INFERENCE_NUM_THREADS=8`) against the plugin at `947afaf`: `--cpus=8`,
4 GiB of KV space on both, same client (chat completions, greedy, 128 tokens,
streaming; c8 and c32 are aggregate tok/s over one wave; prefill is the TTFT
of a 2.1k-token prompt), each measured twice on a loaded host (load 9-16):

| Qwen3-1.7B | c1 | c8 | c32 | prefill TTFT | anon memory after the run | ready |
|---|---|---|---|---|---|---|
| #36346, bf16 checkpoint | 8.2-8.5 | 49-50 | 134-139 | 7.8 s | 21.0 GiB | 48 s |
| plugin, fp16 IR | 9.2-9.7 | 70-72 | 221-237 | 3.9-4.0 s | 6.4 GiB | 42 s |
| plugin, int4 IR | 22.7-23.7 | 161 | 379-387 | 3.2-3.3 s | 3.8 GiB | 39 s |

- At the same weight precision the plugin was 1.1x faster single-stream, 1.4x
  at 8 and 1.7x at 32 concurrent requests, and 2x on prefill. Its README
  says that without AMX-BF16 (this host) it computes and caches KV in f32.
- It did not fit `--memory=16g`: the worker reached the limit and swapped
  7.4 GiB (throughput was the same), so its row is from `--memory=32g`,
  where anon memory was 9.9 GiB idle and 21.0 GiB after the run (cgroup peak
  24.7 GiB).
- Its greedy text was identical sequentially and in both waves (4 of 4
  prompts). The plugin's changed at near-ties when batched (2 of 4 on fp16,
  0 of 4 on int4). Two of the four fp16 texts matched the integration's.
- It takes no IR. Quantized weights need an NNCF-compressed torch checkpoint
  (`load_format="nncf_hooks"`), and its README sends speculative decoding,
  grammars and `logprobs` to vLLM's Python sampler. Qwen3.5-0.8B (hybrid, text
  only) ran at 14.0 tok/s single-stream.
- It did not run on the plugin's vLLM: on `vllm/vllm-openai-cpu` 0.33.0 the
  worker died at model load (`munmap_chunk(): invalid pointer`, with and
  without the tcmalloc preload), and `vllm-cpu` 0.34.0 from PyPI stops
  earlier because x86 requires `triton-cpu`.

The plugin stays the route for IR and int4 models. Re-measure when the
integration is released or supports the current vLLM.

## Known Limitations

- Models without SDPA or SparseAttention ops are not supported.
- A seed does not make `n > 1` reproducible on MoE models. vLLM adds the
  `n` children one by one, so the first step holds either all of them or
  only the first, and the CPU plugin computes an expert's rows as GEMVs or
  as one GEMM by how many rows it received, which round differently. On
  LFM2.5-8B-A1B with `seed` and `n=3`, 14 runs gave two texts, one for each
  arrival pattern (prefix caching off); `n=1` on it and `n=1` or `n=3` on
  the dense Qwen3-1.7B gave one text in 10 runs each. The same rounding
  moves greedy near-ties under concurrency.
- Qwen3.5 text-only exports (`openvino_model.xml`, `Qwen3_5ForCausalLM`) are
  rejected at startup. They build RoPE positions from the sequence length and
  leave `position_ids` unused, so after the PagedAttention transformation
  every token of a step gets position `max_context_len - num_tokens`: all
  prompt tokens land on position 0 and batched requests share one position.
  Output still reads well because only 6 of 24 layers are attention, but
  greedy tokens drift from the SDPA reference (an 869-token prompt diverged at
  token 4 at a 1.24-logit margin). openvinotoolkit/openvino#39652 (master,
  in 2027.0 nightlies, not 2026.5.1) rewires positions that go
  `Range -> Reshape [1,1,-1] -> Broadcast -> Unsqueeze -> Convert -> MatMul`
  in the rotary embedding. An export of Qwen3.5-0.8B with optimum-intel
  f9f04d3 and Transformers 5.15.1 adds the past length and slices in between
  (`Range -> Add -> Reshape -> Broadcast -> Slice -> Unsqueeze`), so on
  `2027.0.0.dev20261127` its `position_ids` stayed unused (reported on
  openvinotoolkit/openvino#38748, which was closed as fixed by #39652; no
  response). The loader rejects
  an IR that declares `position_ids` but has no consumer for it after the
  transformation;
  every other local IR, LFM2.5/LFM3 and the MTP heads included, has one.
  NoPE models (Nemotron-H) declare no `position_ids`, and the transformation
  adds an unused one, so they pass. Multimodal exports
  (`openvino_language_model.xml`) take `position_ids` and are not affected.
- LoRA, pin memory, and multi-socket execution are not supported.
- `prompt_logprobs` is not supported: the gather-before-matmul transformation
  computes logits only at sampled positions. `OpenVinoPlatform.validate_request`
  rejects such requests with HTTP 400. Output-token `logprobs` work.
- On OpenVINO 2026.4.x, MoE prefill is slow on CPUs without AMX
  (LFM2.5-8B-A1B ~108 tok/s, Qwen3.6-35B-A3B ~74 tok/s) because the CPU plugin
  batches routed rows per expert into a GEMM only on bf16+AMX.
  openvinotoolkit/openvino#39086 fixes it in 2026.5: LFM2.5-8B-A1B prefills a
  2.3k-token prompt at 480-510 tok/s on 2026.5.0 at 8 CPUs.
- `VLLM_USE_RUST_FRONTEND=1` replaces the Python API server with `vllm-rs`
  over the same engine boundary, so the plugin is unchanged; the smoke test
  passes on every path at the same throughput, and image (Qwen3.5, Gemma-4)
  and JSON-schema requests give the same answers, with every output and
  logprobs hash equal to the Python frontend's. One difference:
  `validate_request` is called only by the Python frontend, so
  `prompt_logprobs` is not rejected: since
  [#69865](https://github.com/vllm-project/vllm/pull/69865) (in 0.35.0) the
  request succeeds with `"prompt_logprobs": [null]`, and
  `echo` with `logprobs` returns `null` for every prompt token: the client
  gets no error and no scores.
  [#67623](https://github.com/vllm-project/vllm/pull/67623) (open) adds
  `Platform.supports_prompt_logprobs()` to the flag the engine reports to
  the frontends; with it a forced Rust frontend also returns 400.
  `VLLM_USE_RUST_FRONTEND=auto` is the default on vLLM main since
  [#72769](https://github.com/vllm-project/vllm/pull/72769) (after
  0.36.0rc0), and since
  [#74660](https://github.com/vllm-project/vllm/pull/74660) (`611d47bf6`)
  it picks Python when the platform overrides a hook only Python calls
  (`validate_request`, `get_max_output_tokens`). On main `d38892d99` the
  plugin starts on Python with `Frontend selection: frontend=python
  mode=auto reason=platform-hook: validate_request` and returns 400 for
  `prompt_logprobs` and `echo` with `logprobs`, also with the OpenVINO
  wheel's own general plugin filtered out (`VLLM_PLUGINS=openvino`). Before
  #74660 (`badb265cf`) only that general plugin, `openvino_vllm_cpu` from
  openvinotoolkit/openvino#36346, kept `auto` on Python; without it a text
  model started on Rust and `prompt_logprobs` returned 200 (the 2026.5.1
  release wheel has no such entry). `VLLM_USE_RUST_FRONTEND=1` still forces
  Rust and the 200. 0.36.0 has neither: it defaults to `0` (Python),
  and an explicit `auto` starts a text model on Rust (`prompt_logprobs` 200)
  and multimodal models on Python (`reason=multimodal`).
