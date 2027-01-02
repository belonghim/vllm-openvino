# Compatibility

## Requirements

- vLLM `0.36.0`
- OpenVINO `>= 2026.4.1`; the image pins nightly `2027.0.0.dev20261229`
  (`16151121f1c`, see OpenVINO Upgrades in `upgrade-checklist.md`). The stock
  wheel, the unpatched control build and the patched CPU plugin give the same
  smoke-test hashes, Qwen4 included (image answers: same text, see Qwen3.5 /
  Qwen3.6 images). 2026.5 is the oldest release with the MoE
  prefill fix (openvinotoolkit/openvino#39086) that reads IRs exported with
  2026.5 (LFM3)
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

Since 0.34.0 vLLM has no MRV1 and no `VLLM_USE_V2_MODEL_RUNNER` switch
([#63373](https://github.com/vllm-project/vllm/pull/63373)); leave the variable
unset. The plugin does not depend on `HAS_TRITON`, which is false on CPU hosts
with the PyPI wheel.

vLLM 0.36.0 needs `torch==2.14.0`, `torchvision==0.29.2` and
`transformers >= 5.18, < 5.28`; the image keeps Transformers 5.25.1. The full
smoke test and Qwen4 pass on it, on both frontends and both images. The last
main commit that passed the smoke test is `e99e178e3` (0.36.0rc1.dev1050).
`.github/workflows/checks.yml` runs the model-free checks against main weekly.

What the plugin relies on, by the change that set it:

- **Scheduler-worker interface** (#63373, 0.34.0): MRV2's, the only one the
  runner and worker accept. A preempted request resumes through
  `scheduled_new_reqs` with `prefill_token_ids` holding prompt plus generated
  tokens. The runner restores the generated tokens into `output_token_ids` (so
  penalties and n-gram lookups see them) and keeps the request's
  `torch.Generator` (so a seeded request continues its sequence).
  `encoder_input_updates` only manage the worker's copy of multimodal payloads;
  the runner keeps its own `mm_features`.
- **Grammar bitmask** (0.33.0): each structured-output request has a fixed
  block of `num_speculative_tokens + 1` rows; `apply_grammar_bitmask` indexes
  it that way.
- **KV cache layers** ([#61452](https://github.com/vllm-project/vllm/pull/61452),
  0.35.0): the worker builds `AttentionSpec`s, with `page_size_padded`, and
  wraps each in `FullAttentionManager.layer_config()`.
- **No Mamba specs**: Hybrid-PA exposes only attention specs and allocates
  conv/SSM state itself, so `has_mamba_layers` stays false and vLLM's Mamba
  block sizes and checkpoints do not apply
  ([#63830](https://github.com/vllm-project/vllm/pull/63830), 0.35.0).
- **`--masked-token-ids`** ([#68976](https://github.com/vllm-project/vllm/pull/68976),
  0.35.0) is applied by the runner, not the sampler, so the plugin's runner
  does it too, before the grammar bitmask. Drafts are verified against the
  masked logits.
- **Block ids as arrays** ([#75084](https://github.com/vllm-project/vllm/pull/75084),
  main, not in 0.36.0): `NewRequestData.packed_block_ids` replaces `block_ids`
  in the constructor; the warmup passes whichever the installed vLLM has.
- **`PlatformEnum.OOT`**: vLLM's CPU backend refuses Qwen4 on hosts without AMX
  whenever `current_platform.is_cpu()`
  ([#57294](https://github.com/vllm-project/vllm/pull/57294), main, not in
  0.36.0), so the platform is out-of-tree, as vLLM's plugin guide asks:
  - `device_name` is `cpu`, because vLLM builds `torch.device` from it.
  - vLLM's server default for `max_num_seqs` would be 256; the platform sets
    the CPU backend's 128 as the CLI default, since Hybrid-PA reserves state
    per slot. The offline `LLM` class, which has no CLI, defaults to 8192
    batched tokens.
  - With `--shutdown-timeout`, the EngineCore ends its teardown with a
    `Cannot access accelerator device when none is available` traceback. It is
    the last step and the server still exits with 0.
    [#79182](https://github.com/vllm-project/vllm/pull/79182) (open, ours)
    removes it.
- **Equal slabs** ([#71224](https://github.com/vllm-project/vllm/pull/71224),
  open): the plugin's layers form one group with `blocks_per_slab=1`, so block
  counts would not change. `new_block_ids_to_zero` becomes a tuple of per-group
  lists; the worker already accepts both forms. Passed unflattened it would
  silently zero the wrong blocks.

`/v1/decisions` reads label probabilities from one greedy token with
`logprob_token_ids`, not `prompt_logprobs`, so it works.

### Why the plugin keeps its own runner

vLLM offers no runner for an x86 plugin that cannot use Triton:
`StandaloneCPUModelRunner`
([#61995](https://github.com/vllm-project/vllm/pull/61995)) is selected only
off x86, and #57684 is closed on that basis. A prototype on branch
`mrv2-prototype` (vLLM 0.34.0rc4) subclasses it. Output matched, but
single-stream decode was 11% slower, and it needed PyTorch replacements for
eight `vllm._cpu_ops` missing from the `empty` wheel, unwrapped `torch.compile`
helpers, and overrides of `execute_model`, `sample`, `load_model` and
`initialize_kv_cache`, because there is no forward seam. It also loses MTP and
n-gram drafts (`decode_query_len != 1` raises) and hybrid models.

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
native chat encoding") without `--tokenizer-mode=hf`.

The 2026-12-17 re-export (optimum-intel `2d0d633`; the model card asks for
OpenVINO `2027.0.0.dev20261217`) names the config `qwen4_moe`, which
Transformers 5.25.1 cannot parse; an adapter in vLLM 0.36.0 rewrites it to
`qwen4_exp`.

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
  `VLLM_OPENVINO_LA_CACHE_INTERVAL_MULTIPLIER`. Unset, it is 2 where a
  checkpoint is at most 4 KV blocks (LFM) and 4 elsewhere, if the estimated
  pool then holds 4 requests of `max_model_len`, else 8 (256 tokens), so an
  automatic context length does not shrink for it (`checkpoint_multiplier`). At
  8 -> the default, TTFT of a question appended to a served context went 369 ->
  241 ms on LFM2.5-8B-A1B (pool 899k -> 683k tokens) and 371 -> 170 on
  Qwen3.5-2B (184k -> 100k), prefill and decode unchanged within 3%; on
  Qwen3.5-0.8B 2 instead of 4 cost 7-15% of prefill. `0`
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

Image answers are not bit-identical between `:stock` and `:patched`. The CPU
plugin's layer normalization differs in the last bit (2e-6) between the
nightly wheel (GCC 14.2.1) and a build of the same source with GCC 14.4.1, and
dynamic quantization in the vision merger amplifies it: a greedy answer kept
its text with logprobs up to 0.05-0.14 apart. It is the build, not the patches
(the unpatched control build gives the patched one's embeddings bit for bit;
compiler version and build options were not told apart), and neither measured
less accurate: in `f32` without dynamic quantization they agree,
and at the defaults both are equally far from that (1 - cosine 0.007-0.023 and
0.007-0.021 on three synthetic images). Gemma-4 E2B is identical.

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

**On by default** on dense PagedAttention models (`VLLM_OPENVINO_AUTO_NGRAM`,
no `--speculative-config`): these settings up to 4 scheduled requests, none
above. Hybrid-PA would pay with state slots and MoE with expert reads. Chat
requests on Qwen3-1.7B, thinking off, 200 tokens, mean of two alternated
rounds, tok/s off -> on, greedy / with the model's sampling defaults:

| | 1 | 4 | 8 (drafting, not the default) |
|---|---|---|---|
| edit a function | 22 -> 74 / 21 -> 69 | 67 -> 90 / 70 -> 110 | 93 -> 124 / 116 -> 162 |
| quote a document | 21 -> 25 / 21 -> 26 | 55 -> 56 / 65 -> 69 | 75 -> 81 / 100 -> 99 |
| Korean text | 23 -> 27 / 22 -> 23 | 90 -> 87 / 82 -> 84 | 166 -> 162 / 149 -> 137 |
| essay | 23 -> 24 / 23 -> 22 | 90 -> 89 / 87 -> 85 | 157 -> 163 / 153 -> 153 |
| write code | 23 -> 23 / 22 -> 23 | 90 -> 88 / 82 -> 82 | 166 -> 158 / 154 -> 148 |

Drafts change how many rows a step has, so greedy text can diverge at
near-ties; in `f32` with an `f16` cache and no dynamic quantization the smoke
test's output and logprobs hashes are the same with and without them on
Qwen3-1.7B, Gemma-4 E2B and MiniCPM5-1B. Start-up does not get longer.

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

The draft lm_head is cut, because the full one (248,320 x 2,048 u8, 508 MB on
Qwen3.5-2B) made a k=1 draft step 18 ms against 49 ms for the main model. It
keeps token ids below `VLLM_OPENVINO_MTP_DRAFT_VOCAB` (default 32768) plus
every token whose text contains a `VLLM_OPENVINO_MTP_DRAFT_CHARS` character
(default `가-힣`, Hangul syllables), copied at load time from the rows of the
compressed weight and its per-row scale and zero point, so it stays a
compressed matmul (6 ms at 32k). The drafter maps draft logits back to token
ids and spreads q over them for verification. Drafts are verified, so this
changes speed, not output. A `Gather` on the compressed weight was slower than
the full lm_head.

The low ids alone cover English and code but not Korean: byte-level BPE
orders tokens by merge rank, and only 36 of Qwen3.5's 6,807 Hangul tokens are
below 32k. On Qwen3.5-2B's own outputs the first 32k ids covered 45% of Korean
tokens and 90% of English ones; adding the Hangul tokens (39,525 rows) covers
96% of Korean and leaves English unchanged. Tokenizing the candidates adds
about 1.7 s to an MTP start. Korean, k=1, tok/s at 1 request / 8 concurrent
(acceptance): Qwen3.5-2B 21.1 / 77 without drafts, 23.5-24.3 / 72 (0.34) with
the first 32k ids, 27.2-27.9 / 81 (0.58) with Hangul; on Qwen3.6-35B-A3B the
32k draft was slower than none.

openvino.genai#4848 (open) exports pruned draft vocabularies with a `d2t`
output mapping (as EAGLE3 does). If MTP heads are ever exported that way, the
drafter must read `d2t` instead of pruning the lm_head itself.

Little of a draft is overhead: on Qwen3.5-0.8B with k=2 (patched) it is
5.7-6.8 ms of a 29 ms (1 request) to 49-56 ms (8) step, almost all of it the two
MTP infers. A second infer request for the chained draft changed nothing; a
`u4` draft lm_head would save about 1.2 ms.

Measured, greedy, 256 tokens, English/code prompts, loaded host, tok/s for 1 /
4 / 8 concurrent requests (acceptance 0.67 at k=1, 0.66/0.40 at k=2,
0.68/0.40/0.24 at k=3):

| Qwen3.5-2B-int4 | stock | patched |
|---|---|---|
| no speculation | 20.3-21.8 / 66.3-68.8 / 101-108 | 22.9-23.4 / 84.4-85.1 / 147-149 |
| k=1 | 30.2-30.3 / 76.5-79.3 / 101-109 | 33.1-33.4 / 103.0-103.1 / 169-173 |
| k=2 | 30.4-32.5 / 73.2-76.3 / 92.9-93.9 | 35.1-36.4 / 107.0-107.4 / 160-162 |
| k=3 | 30.5-31.6 / 65.1-70.7 / 79.5-85.6 | 35.6-36.4 / 100.2-102.5 / 139-149 |

On the stock plugin k=1 is the choice; on the patched one (#40818 and #40823
make multi-token verify steps cheaper) k=2 up to 4 requests and k=1 at 8.
Sampled requests gain less (`temperature=0.7, top_k=20, top_p=0.8`, stock:
20.2-20.7 -> 25.5 at k=1). The verifier reproduces the target distribution
(total variation 0.002-0.005 over 200k draws).

On MoE models the gain is small and gone sooner, since verifying two tokens
costs 1.43x a decode step against ~1.05x on a dense model: Qwen3.6-35B-A3B
(stock, 32 GiB) 10.8 -> 13.8 tok/s at one request and 18.1 -> 19.4 at four with
k=1 (acceptance 0.81).

`num_speculative_tokens_per_batch_size` in the speculative config picks k by
the number of scheduled requests; the scheduler sends it with every step
(`num_spec_tokens_to_schedule`) and both drafters follow it. At k=0 the
Qwen3.5/3.6/4 MTP layer must still catch up, since a later draft reads those
positions: decoding requests hold their hidden states and the layer catches up
16 steps at a time (`HOLD_STEPS`). The Gemma-4 drafter has no cache and is
skipped. Patched, tok/s without MTP / with the default schedule:
Qwen3.5-0.8B 388 / 368 at 16 concurrent and 501 / 474 at 32, Qwen3.5-4B
116 / 112 and 149 / 145. Requests that draft again after such a phase accept as
before (0.56-0.60; 0.50-0.57 if the positions are skipped). gemma-4-E2B at 16:
249 without, 207-211 with k=2 throughout, 238-246 with k=2 to 8 requests.

**On by default** (`VLLM_OPENVINO_AUTO_MTP`): without `--speculative-config`
`check_and_update_config` drafts with the IR's MTP head, 2 tokens up to 4
scheduled requests, 1 up to 8 and none above. Against
`VLLM_OPENVINO_AUTO_MTP=0`, vLLM 0.36.0, `dev20261229`, 16 GiB, greedy, 128
tokens, English/Korean/code chat prompts, loaded host, tok/s (16 concurrent:
above):

| off -> on | 1 | 4 | 8 |
|---|---|---|---|
| Qwen3.5-4B, patched | 9.7-11.5 -> 16.4-18.7 | 32-41 -> 46-50 | 57-71 -> 74-82 |
| Qwen3.5-4B, stock | 9.9-10.0 -> 14.5-15.7 | 29-31 -> 32-34 | 44-47 -> 47-49 |
| Qwen3.5-0.8B, patched | 43-44 -> 57-60 | 145-151 -> 148-155 | 252-261 -> 243-258 |
| Qwen3.5-0.8B, stock | 39-40 -> 44-46 | 103-104 -> 91-93 | 137-143 -> 132-138 |

It stays off on MoE models and when the estimated pool is below 2 GiB (half
the weights on larger models) plus one `--max-model-len` request (4096 tokens
when the length is automatic) at 0.12 MiB a token. MTP takes 1.6 GiB of the
pool on 4B and 1.9 on 9B; without this rule 0.8B in 6 GiB, 2B in 8 and 4B in
10, which serve without MTP, did not start. The EngineCore runs the hook again
after loading, so the decision is stored in the cache config.

DFlash (a block-diffusion draft model, `z-lab/Qwen3.5-4B-DFlash`) is not
implemented: it beats MTP only for a single thinking stream. On the same
Qwen3.5-4B IR (patched, tok/s for 1 thinking / 1 not thinking / 8 concurrent),
GenAI with DFlash ran 30.5 / 20.5 / 62 at its best single-stream k=7 and 24.5 /
19.7 / 83 at k=3, the plugin with MTP 26.1 / 23.5 / 88 at k=3 and 23.1 / 21.7 /
94 at k=2. It also needs a separately trained and exported draft per target.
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

MTP needs small prefill chunks in 32 GiB: with the 2026-12-17 IR (text only,
k=2) the anonymous baseline is 27.6 GiB at `--max-num-batched-tokens 2048`,
which does not start, and 25.6 at the default 512 (11.3k-token pool), at the
same TTFT and decode speed.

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
CPU plugin changes none of this.

With numerics that do not depend on how many tokens a step has (`f32`
inference, `f16` KV cache, dynamic quantization off), k=2 to 4 gave exactly
the output of k=0: sequential, concurrent, on prefix cache hits, with
256-token prefill chunks, past the 512-token window, and through 19
preemptions. With the defaults it diverges at near-ties like Qwen3.5: returning
the hidden state changes the main model's `bf16` rounding, no further from
`f32` than k=0 is.

gemma-4-E4B-it works with its own drafter exported the same way, in 16 GiB.
Its greedy tokens are GenAI's on the int4 IR. 160 tokens per request, loaded
host, tok/s:

| E4B | 1 greedy | 1 sampled | 4 | 8 | 16 | acceptance |
|---|---|---|---|---|---|---|
| int4 | 10.0-10.3 | 9.8-9.9 | 39-40 | 74-75 | 137-138 | - |
| int4, k=1 | 16.7-16.8 | 15.5-15.6 | 55-56 | 96-97 | 135-139 | 0.67 |
| int4, k=2 | 19.9-20.0 | 18.4-19.0 | 64-65 | 100-103 | 120-127 | 0.54 |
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

Measured on Ryzen 9 7900 (no AMX), 8-CPU quota, greedy decode. Where the time
goes, so tuning effort is not spent in the wrong place:

- **Runner overhead is negligible.** `infer` is 93-98% of a step on dense,
  Hybrid-PA, MoE and Gemma-4 models from 1 to 128 concurrent requests, with the
  steps back to back. Input preparation is 0.1 ms, scheduling and output
  processing 0.2-1.8 ms. Greedy argmax runs in numpy, whose SIMD reduction on
  one thread beats torch's on eight. The PagedAttention
  transformation costs nothing against the stateful IR.
- **Async scheduling overlaps nothing here** because the worker runs inline. It
  only holds each step's tokens until the next step has run, so the platform
  turns it off: first token of a 7-token prompt 47-52 ms instead of 93-96,
  throughput unchanged.
- **Infer calls pass `share_outputs=True`**: copying 128 x 152k logits took 25
  ms (128-concurrent Qwen3-1.7B 442 -> 475 tok/s). Cache tensors are bound with
  `set_tensor` only when the worker swaps them.
- **Start-up is mostly Python imports** (19-20 s for a small model, 1 s of it
  the IR), so the image ships pip's `__pycache__` and vLLM's model info cache
  (`ModelRegistry.fill_model_info_cache()`; a volume mounted over `/tmp` hides
  it). `VLLM_OPENVINO_CACHE_DIR` does not shorten the start of small models.
- **Sampled requests spend 6-16% of the step sampling** at 64 concurrent,
  mostly `topk` over the vocabulary.
- **Decode is memory-bandwidth bound** at ~27-32 GB/s for dense and MoE alike,
  against a 45-48 GB/s read ceiling on this machine. Qwen3-1.7B is flat from 4
  to 24 threads, so a single stream needs ~4 CPUs; only reading fewer bytes
  makes it faster. The `u8` lm_head is 22% of a single-stream step (4-bit
  lm_head below), and at 13.8k context PagedAttention reads as long as the
  matmuls (30 ms each).
- **More rows are almost free on a dense model** (8 rows 34 ms against 30 for
  one), which is what speculative decoding uses, and cost 4.6x on MoE experts.
  A separate draft model (Qwen3-0.6B for Qwen3-1.7B) would give 1.16x single
  stream, 1.3x with a cut lm_head; not implemented.
- **Prefill is at the matmul ceiling** (~2.5 TFLOP/s; Qwen3-1.7B ~840-890 tok/s
  at 1k tokens) and slows with context (845 / 732 / 607 / 403 tok/s at 1.2k /
  4.5k / 8.7k / 17.5k) as attention grows to about half the time. The PA op's
  XAttention sparse prefill is not used: the CPU kernel applies it only to
  single-sequence steps and it approximates attention.
- **KV precision: the `u8` default is the fastest.** Qwen3-1.7B decode at 1.2k /
  17.5k context: `u8` 36 / 70 ms, `bf16` 37 / 88 ms. Mean top-20 KL against
  `bf16` is 0.007 / 0.016 nats (Qwen3-1.7B, Qwen2.5-Coder-0.5B) and does not
  grow with context. `KV_CACHE_PRECISION=u4`, which the CPU plugin accepts, is
  not offered: 0.029 nats, and its page is smaller than vLLM's `uint8` page,
  which `page_size_padded` cannot express.
- **Other CPU compile properties are best at OpenVINO's defaults**
  (`INFERENCE_PRECISION`, `ENABLE_CPU_PINNING`, hyper-threading,
  `KEY/VALUE_CACHE_GROUP_SIZE`). `PERFORMANCE_MODE=THROUGHPUT` gave +28-31%
  single-stream over LATENCY. `NUM_STREAMS=AUTO` splits threads across streams
  vLLM never runs concurrently: `1` was 2.4-3.6x faster at 8 requests.
- **Concurrency scaling** (256 output tokens, aggregate tok/s over one wave):

  | N | 1 | 4 | 16 | 32 | 64 | 128 |
  |---|---|---|---|---|---|---|
  | Qwen3-1.7B-int4 | 29 | 110 | 358 | 506 | 548 | 580 |
  | Qwen2.5-Coder-0.5B-int4 | 89 | 307 | 938 | 1303 | 1539 | 1722 |
  | LFM2.5-8B-A1B-int4 (MoE) | 32 | 59 | 119 | 177 | 254 | 329 |

  MoE scales worse because a larger batch reads more experts. With 4 CPUs
  Qwen3-1.7B matches 8 CPUs up to N=4 but flattens at 318 tok/s.
- **Multi-socket** (2-socket Xeon E5-2670 v3, Qwen3.5-0.8B, tok/s at 2 / 8
  streams): 8 threads on one node 14.7 / 22.7, split 4+4 across nodes 13.0 /
  18.6; 12 threads on one node 18.5 / 27.6, 24 across both 18.7 / 30.0.
  `numactl --interleave=all` did not close the gap.
- **AVX2-only CPUs (emulated with `OV_CPU_MAX_ISA=AVX2`)** compute in `f32`:
  Qwen3-1.7B int4 prefills 2.2-2.3x and decodes batches 1.6-2x slower,
  single-stream decode is unchanged, int4 stays the fastest format, and the
  dynamic quantization group has no effect. The patched plugin keeps the stock
  one's hashes there (full smoke test and Qwen4, with `ONEDNN_MAX_CPU_ISA=AVX2`
  as well), and Qwen3.5-0.8B prefills at 264-278 -> 580-584 tok/s. The caps
  steer kernel selection only, so an AVX-512 instruction reached past them
  would not fault on this host.

### Hybrid-PA kernels

OpenVINO's `PagedGatedDeltaNet` kernel dominates Qwen3.5 on the stock plugin:
75% of a 1.9k-token prefill and 62% of a 16-concurrent step on 0.8B, 62% and
46% on 2B. It walks tokens one at a time in each work item and re-reads q and k
for every state row. Kernel work, not a plugin setting:

- openvinotoolkit/openvino#40818 (open, ours) loads and normalizes q and k once
  per token for 32 rows, and orders work items with the sequences innermost, so
  a long prompt is not left to a few threads while others decode.
- openvinotoolkit/openvino#40823 (open, ours) reads `PagedCausalConv1D`'s taps
  from the input rows (283 -> 50 ms of a 1.9k-token prefill on 0.8B).

`scripts/build-cpu-plugin.sh` builds both into the patched image. Qwen3.5-4B
(`genai-bench.py`, no speculation, loaded host, tok/s):

| | prefill, 2.2k tokens | 1 | 8 | 16 |
|---|---|---|---|---|
| stock | 98-102 | 10.7-10.8 | 51-52 | 68 |
| #40818 only | 260-269 | 11.6 | 76-79 | 125 |
| all patches | 286-291 | 11.8-12.1 | 71-75 | 121-126 |

The CPU eltwise executor calls its kernel once per element on a dynamic
`[tokens, channels, 1]` shape (openvinotoolkit/openvino#40824, open), so the
loader moves the `Swish` behind Qwen3.5's conv in front of its `Unsqueeze` and
squeezes the LFM gates' multiplies to `[tokens, channels]`: 4-11% of the prefill
on stock Qwen3.5, 303 -> 31 ms on the patched 0.8B, 3-7% on LFM, hashes
unchanged.

### Qwen4-35B-A3B

Per-node profile on the patched plugin (ms per infer):

| | prefill 2.2k | decode c1 | decode c8 |
|---|---|---|---|
| expert matmuls (`GatherMatmulCompressed`) | 6020 | 21.0 | 182 |
| dense matmuls (`FullyConnectedCompressed`) | 2786 | 39.5 (lm_head 13.7) | 48.1 |
| `GatedResidual` | 1229 | 9.1 | 15.6 |
| `PagedGatedDeltaNet` | 1414 | 1.6 | 10.8 |
| `PagedSparseAttention` | 1101 | 0.4 | 0.7 |
| infer | 14008 | 82.5 | 278 |

- Concurrent decode waits on per-expert GEMVs. openvinotoolkit/openvino#40985
  (merged, ours, in the image) runs several at once: 8 concurrent 20.6-21.6 ->
  23.4-23.6 tok/s on the 2026-12-17 IR. What is left is `u4` decompression and
  arithmetic per row; reading each distinct expert once would save at most 10%.
  Sending multi-row experts to oneDNN's GEMM was slower.
- Which path an expert takes follows its row count, so batch composition
  changes MoE output.
- `PagedSparseAttention` gives the thread with the last tokens twice the
  average work; openvinotoolkit/openvino#40984 (open, ours, in `PATCHES`)
  interleaves the items: 1094-1119 -> 679-711 ms per 2048-token chunk, 3% of the
  prefill.
- openvinotoolkit/openvino#41417 (open, a GEMV kernel for `GatedResidual`)
  changed neither decode nor 8 or 16 concurrent requests here.
- `GatedResidual` is already two GEMMs near the ceiling; the remaining ideas
  save at most 1% and would change the output.
- `PERF_COUNT` puts expert time anywhere from 28 to 53 ms between runs on
  `dev20261210` while client timing is stable; check it against client timing.

### Dynamic quantization group

`VLLM_OPENVINO_DYNAMIC_QUANTIZATION_GROUP_SIZE` is the one prefill lever found.
Unset, a group named in the IR's `runtime_options` wins; otherwise the plugin
sets 64 on models without a router `TopK` and leaves OpenVINO's 32 on MoE and on
4-bit weights in groups below 64. Keep it within the weight compression group:
gemma-4-12B-it (weight group 64) prefilled at 96 / 115 / 76 tok/s at 32 / 64 /
128.

Teacher-forced through the serving path (48 cuts of up to 3.6k tokens of
English, Python and Korean; top-20 KL against `0`, unquantized activations; 95%
paired-bootstrap interval of 64's excess over 32; loaded host):

| | prefill 0 / 32 / 64 (tok/s) | KL 32 / 64 (nats) | excess of 64 |
|---|---|---|---|
| Qwen3-1.7B int4 | 514-542 / 620-672 / 745-796 | 0.0020 / 0.0029 | +0.0008 [0.0002, 0.0016] |
| Qwen3-1.7B int8 | 513-534 / 636-683 / 715-773 | 0.0014 / 0.0027 | +0.0012 [0.0004, 0.0023] |
| gemma-4-E2B | 395-405 / 445-483 / 532-573 | 0.0110 / 0.0126 | +0.0016 [-0.0029, 0.0057] |
| MiniCPM5-1B | 993-1032 / 1137-1232 / 1352-1437 | 0.0020 / 0.0022 | +0.0002 [-0.0006, 0.0009] |
| Qwen2.5-Coder-0.5B | 1699-1918 / 1892-2265 / 2104-2637 | 0.0015 / 0.0022 | +0.0007 [0.0001, 0.0013] |
| Phi-3.5-mini | 211-216 / 256-262 / 297-310 | 0.0054 / 0.0079 | +0.0025 [-0.0034, 0.0115] |
| Qwen3.5-2B | see below | 0.0012 / 0.0019 | +0.0007 [0.0003, 0.0012] |
| LFM3-1.7B | see below | 0.0029 / 0.0043 | +0.0013 [0.0003, 0.0025] |

The cost stays below the `u8` KV cache's. Hybrid-PA gains as much once the
GatedDeltaNet and conv kernels are out of the way (32 -> 64, tok/s):

| | prefill | decode | c8 |
|---|---|---|---|
| Qwen3.5-0.8B, patched | 1231 -> 1359 | 47.1 -> 47.6 | 265 -> 276 |
| Qwen3.5-2B, patched | 642 -> 749 | 24.0 -> 23.7 | 143 -> 152 |
| LFM3-1.7B, patched | 695 -> 817 | 26.9 -> 26.8 | 191 -> 193 |
| Qwen3.5-0.8B, stock | 305 -> 297 | 41.7 -> 41.8 | 158 -> 157 |
| Qwen3.5-2B, stock | 248 -> 268 | 22.3 -> 21.9 | 110 -> 112 |
| LFM3-1.7B, stock | 699 -> 831 | 26.7 -> 25.5 | 189 -> 189 |

- On the stock plugin 64 costs single-stream decode about 1% on dense models
  and 3-4% on LFM3: oneDNN prefetches the lm_head's weights one group ahead.
  openvinotoolkit/oneDNN#354 (open, ours, in the patched image) caps the
  distance: Qwen3-1.7B 23.20-23.31 -> 23.79-24.31 tok/s, same outputs.
- On MoE models 64 buys 2-3% of prefill, and 128 adds a heavy tail
  (LFM2.5-8B-A1B up to 2.3 nats).
- gemma-4-26B-A4B shows a large KL on raw text with any rounding (0.24 at 32;
  0.42 for bf16 against f32) because its routing amplifies it, but not on
  answers: of 300 GSM8K questions it solved 289 with `0` and 288 with 32. Judge
  a precision change on this model with chat-formatted text or answers.
- MoE expert matmuls run without activation quantization: the CPU plugin
  applies it in `GatherMatmul` only to `u3` weights. Lifting that for `u4`/`u8`
  took LFM2.5-8B-A1B prefill from 535 to 624 tok/s and 16 concurrent from 132 to
  147, for an excess KL of -0.0022 [-0.0109, 0.0058] over 14.6k positions
  (Qwen4 +0.0020 [0.0003, 0.0037]); gemma-4-26B-A4B solved 289 GSM8K questions
  with it. openvinotoolkit/openvino#40837 asks whether the restriction is
  intended. Not in `PATCHES`, which takes only open upstream PRs.

## Comparison with OpenVINO GenAI

`scripts/genai-compare.sh` runs one workload through the plugin's API and
through GenAI's `ContinuousBatchingPipeline` (the pipeline this plugin
follows) on the same IR, in the same image and OpenVINO build, each with
`--cpus=8 --memory=16g`: raw prompts, greedy, `ignore_eos`, no repetition
penalty. Prefill is a ~2k-token prompt, decode a single 256-token stream,
c8 the aggregate of 8 concurrent 128-token requests. The plugin is timed at
the HTTP client, GenAI by its own `perf_metrics`. Stock nightly
`2027.0.0.dev20261208`, 2048-token chunks on both sides, tok/s, plugin / GenAI:

| | prefill | decode | c8 |
|---|---|---|---|
| Qwen3-1.7B-int4 (PA) | 814-822 / 829-836 | 30.0-30.7 / 30.5-31.1 | 210-211 / 218-220 |
| Qwen3.5-0.8B-int4 (Hybrid-PA) | 368-369 / 337-348 | 52.8-54.0 / 55.4-55.5 | 192-198 / 191-195 |
| LFM2.5-8B-A1B-int4 (Hybrid-PA, MoE) | 579 / 581 | 33.1 / 34.2 | 90 / 94 |

The two are at parity, as expected from the same CPU kernels: the plugin is
1-4% behind on decode, which is the API server (about 1 ms per token that
GenAI's in-process number does not have). Since then the plugin's dynamic
quantization group of 64 puts dense prefill 13-17% ahead. Parity is the floor; a
gap beyond 5% on decode or c8 after an OpenVINO or vLLM bump is a regression to
explain, but run it twice: on a loaded host the gap moves by 5%. The script
levels what would otherwise differ:

- GenAI's `SchedulerConfig` defaults to `enable_prefix_caching=False` and
  `max_num_batched_tokens=256`.
- GenAI does not read the cgroup CPU quota; without `INFERENCE_NUM_THREADS=8`
  its LFM2.5-8B-A1B c8 was 65 tok/s instead of 93.
- vLLM applies `repetition_penalty` from `generation_config.json` and a fresh
  GenAI `GenerationConfig` does not, and on a MoE model the text decides how
  many experts a step reads.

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

Prefix caching is on by default here and off in GenAI's `SchedulerConfig`. With
it on, dense and LFM2.5 are close and Qwen3.5 is far ahead: GenAI recomputed
about 740 tokens of the context, the plugin at most one checkpoint interval
(Hybrid-PA above). The plugin's hybrid rows are from 256-token intervals; the
default now takes 128 on Qwen3.5-0.8B (87-96 ms) and 64 on LFM2.5 (213-247).

### With the patched CPU plugin

Parity is the ceiling as long as both run the same kernels, so the lead has to
come from the CPU plugin (rules in `upgrade-checklist.md`, Patched CPU Plugin).
Patched image with #40818 and #40823 against GenAI on the stock nightly, tok/s:

| | prefill | decode | c8 |
|---|---|---|---|
| Qwen3.5-0.8B-int4 | 1552 / 350 | 60.2 / 55.7 | 323 / 195 |
| Qwen3.5-2B-int4 | 786 / 285 | 30.0 / 28.3 | 185 / 134 |
| LFM2.5-8B-A1B-int4 | 591 / 585 | 33.3 / 33.8 | 91 / 94 |
| Qwen3-1.7B-int4 | 815 / 836 | 30.6 / 30.7 | 213 / 221 |

With oneDNN#354 added the dense models' decode gap closes to within noise.
Qwen4-35B-A3B (plugin, nightly -> patched): prefill 87 -> 214, decode 13.3 ->
14.2, c8 32.8 -> 41.8 tok/s. The lead lasts until the PRs reach a nightly that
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

The lead is the draft lm_head cut to 39,525 rows (MTP Speculative Decoding):
with `VLLM_OPENVINO_MTP_DRAFT_VOCAB=0` the plugin's k=1 fell to GenAI's numbers.

## Comparison with OVMS and vLLM's CPU Backend

Against OVMS on the same IR the plugin runs at the same speed up to 8
concurrent requests, since both execute the same PagedAttention kernels; the
speed table with OVMS 2026.5.1 is under Comparison with llama.cpp.

- OVMS admits as many requests as it has CPUs, so 16 run in two waves. The
  setting is a comment line in `graph.pbtxt`: write the file with
  `ovms --configure --model_path <dir> --task text_generation` and change
  `# OVMS_GRAPH_QUEUE_MAX_SIZE: AUTO` to a number. Qwen3-1.7B at c16 then went
  from 160-167 to 277 tok/s, against the plugin's 301-308. `rest_workers`
  (default: the CPU count) has to be raised as well.
- Accuracy matches (greedy, first 300 GSM8K questions / 500 of MMLU): LFM2.5-350M
  38.3 / 32.6% on OVMS and 38.3 / 32.4% here, Qwen3.5-0.8B 37.7 / 33.8% and
  37.7 / 33.0%; no GSM8K question was solved by only one of them.
- OVMS grows its KV cache on demand (1.6 GiB peak on Qwen3-1.7B); the plugin's
  pool is sized to the container limit and becomes resident as blocks are used.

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
- llama.cpp answers a repeated context sooner on the hybrid models. The table
  has the plugin restart at a 256-token checkpoint; with the default interval it
  took 170 ms on Qwen3.5-2B and 241 on LFM2.5-8B-A1B (Hybrid-PA), llama.cpp not
  re-run.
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

- **An IR of our own is not worth hosting.** Group 64, AWQ + scale estimation,
  layers all `u4` against the published IR: decode 22.0-23.4 -> 24.0-24.5 tok/s,
  with the 4-bit lm_head on both 24.8-26.4 -> 25.9-28.1; GSM8K 228 and 234 of
  300 (228 and 228).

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

openvinotoolkit/openvino#36346 (2027.0 nightlies, in no release) adds a
`vllm.general_plugins` entry point to the `openvino` wheel that compiles the
forward of vLLM's CPU model runner with `torch.compile(backend="openvino")`. It
serves a HuggingFace checkpoint, the opposite route to this plugin, and is
documented for `vllm-cpu` 0.25-0.28. On 0.28.0 against the plugin (Qwen3-1.7B, 8
CPUs, loaded host; tok/s):

| | c1 | c8 | c32 | 2.1k-token TTFT | anon memory |
|---|---|---|---|---|---|
| #36346, bf16 checkpoint | 8.2-8.5 | 49-50 | 134-139 | 7.8 s | 21.0 GiB |
| plugin, fp16 IR | 9.2-9.7 | 70-72 | 221-237 | 3.9-4.0 s | 6.4 GiB |
| plugin, int4 IR | 22.7-23.7 | 161 | 379-387 | 3.2-3.3 s | 3.8 GiB |

It takes no IR, and it did not run on vLLM 0.33.0 or 0.34.0. Re-measure when it
is released or supports the current vLLM.

## Known Limitations

- Models without SDPA or SparseAttention ops are not supported.
- A seed does not make `n > 1` reproducible on MoE models. vLLM adds the
  `n` children one by one, so the first step holds either all of them or
  only the first, and the CPU plugin computes an expert's rows as GEMVs or
  as one GEMM by how many rows it received, which round differently. The same
  rounding moves greedy near-ties under concurrency.
- Qwen3.5 text-only exports (`openvino_model.xml`, `Qwen3_5ForCausalLM`) are
  rejected at startup. They build RoPE positions from the sequence length and
  leave `position_ids` unused, so after the PagedAttention transformation every
  prompt token lands on position 0 and batched requests share one position.
  Output still reads well, because only 6 of 24 layers are attention, but
  drifts from the reference. openvinotoolkit/openvino#39652 (2027.0 nightlies)
  rewires such positions but does not match exports from current optimum-intel.
  The loader rejects an IR that declares `position_ids` but has no consumer for
  it after the transformation. NoPE models (Nemotron-H) declare none and pass;
  multimodal exports (`openvino_language_model.xml`) are not affected.
- LoRA, pin memory, and multi-socket execution are not supported.
- `prompt_logprobs` is not supported: the gather-before-matmul transformation
  computes logits only at sampled positions. `OpenVinoPlatform.validate_request`
  rejects such requests with HTTP 400. Output-token `logprobs` work.
- On OpenVINO 2026.4.x, MoE prefill is slow on CPUs without AMX
  (LFM2.5-8B-A1B ~108 tok/s instead of 480-510); fixed in 2026.5
  (openvinotoolkit/openvino#39086).
- `VLLM_USE_RUST_FRONTEND=1` replaces the Python API server with `vllm-rs`
  over the same engine boundary: same hashes, same throughput, same image and
  JSON-schema answers. `validate_request` is called only by the Python
  frontend, so `prompt_logprobs` is not rejected: the request returns 200 with
  `null` scores. [#67623](https://github.com/vllm-project/vllm/pull/67623)
  (open) makes a forced Rust frontend return 400 as well. 0.36.0 defaults to
  Python. On main the default is `auto`
  ([#72769](https://github.com/vllm-project/vllm/pull/72769)), which picks
  Python because the platform overrides `validate_request`
  ([#74660](https://github.com/vllm-project/vllm/pull/74660)).
