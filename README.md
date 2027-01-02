# vllm-openvino

[GitHub](https://github.com/belonghim/vllm-openvino) · OpenVINO plugin for vLLM — run LLM inference on Intel CPUs.

## What is this?

An OpenVINO backend for vLLM: vLLM's scheduler and OpenAI-compatible API server run OpenVINO IR models on Intel CPUs. On the same IR and 8 CPUs it decodes as fast as OpenVINO Model Server 2026.5.1 and prefills about 1.2x (Qwen3-1.7B) to 1.35x (LFM2.5-8B-A1B) faster; OVMS batches only as many requests as it has CPUs until `OVMS_GRAPH_QUEUE_MAX_SIZE` is raised in its `graph.pbtxt`, the plugin needs no setting. Against llama.cpp (Q4_0) it prefills 2.2-2.4x and serves 16 concurrent requests 1.4-1.5x faster on Qwen3-1.7B, but llama.cpp decodes a single stream faster on all three models measured (7-25%, depending on model and image); `VLLM_OPENVINO_LM_HEAD_INT4=1` makes up for about half of that or more. Against vLLM's own CPU image on the same version (0.36.0, Qwen3-1.7B, 4-bit weights, no AMX) it starts in 23 s instead of 95, decodes 1.4-1.5x and prefills 2.8-3x faster, serves 8 concurrent requests 1.8-2x faster and uses 3.7 instead of 8.8 GiB. See `docs/compatibility.md` ("Comparison with OVMS and vLLM's CPU Backend", "Comparison with llama.cpp").

Models must be OpenVINO IRs: published ones or your own export with [optimum-intel](https://github.com/huggingface/optimum-intel). Only the OpenVINO CPU device is supported.

## Requirements

- Linux x86-64 with AVX2 or newer (measured on AVX-512 and emulated AVX2; AMX is untested)
- Python >= 3.11, vLLM 0.36.0, OpenVINO >= 2026.4.1

## Installation

### Container

```bash
podman run -p 8080:8080 -v vllm-hf:/tmp/hf_home \
  quay.io/joopark/vllm-openvino --model OpenVINO/Qwen3-1.7B-int4-ov --port=8080
```

`--model` takes a Hugging Face repository with an OpenVINO IR ([OpenVINO's](https://huggingface.co/OpenVINO) are ready to use) or a local directory. A context length that does not fit the memory is shortened to what does (Qwen3.5-4B in 16 GiB: 262144 -> 53k tokens; vLLM itself refuses to start), so `--max-model-len` is only needed to set it yourself. The volume keeps downloads across containers; set `HF_TOKEN` for gated repositories. Original checkpoints such as `Qwen/Qwen3-1.7B` are rejected before their weights are downloaded.

To build the image and serve a local directory:

```bash
podman build -f Containerfile --label org.opencontainers.image.revision=$(git rev-parse --short HEAD) \
  -t quay.io/joopark/vllm-openvino:stock .

podman run -d --name vllm-server -p 8080:8080 \
  -v ~/models:/models:Z \
  -v ~/ov-cache:/cache:Z -e VLLM_OPENVINO_CACHE_DIR=/cache \
  quay.io/joopark/vllm-openvino \
  --port=8080 --model /models/<model_dir>
```

A local directory needs the IR files (`openvino_model.xml` for text models, `openvino_language_model.xml` for multimodal ones) and starts without network access. To serve a repository from the cache without network access, set `HF_HUB_OFFLINE=1`. Mounting `VLLM_OPENVINO_CACHE_DIR` keeps the compiled model across restarts (otherwise every start recompiles, 22 s for a 14 GB IR).

`:latest` (also `:patched`) carries OpenVINO CPU kernels that are still in review upstream: Qwen3.5 prefills 2.8-4.5x faster, and text output is the same on every model tested (Qwen3.5 image answers can differ in rounding). It is untested on CPUs with AMX; use `:stock`, the unmodified OpenVINO nightly, there.

#### Fastest setup for Qwen3.5/3.6

The plugin drafts with the MTP head these IRs ship without being asked: 2 tokens up to 4 concurrent requests, 1 up to 8 and none above. It does so on the dense models and when the KV pool has room for it (16 GiB for 4B and 9B); the log says `Drafting with the model's MTP head`, or why not. `VLLM_OPENVINO_AUTO_MTP=0` turns it off, `--speculative-config` replaces it.

```bash
podman run -p 8080:8080 -v vllm-hf:/tmp/hf_home --memory=16g \
  quay.io/joopark/vllm-openvino --model OpenVINO/Qwen3.5-4B-int4-ov --port=8080
```

On 8 CPUs this takes Qwen3.5-4B-int4 from 10-12 to 16-19 tok/s for a single stream and from 57-71 to 74-82 at 8 concurrent requests; above 8 it costs 2-5%, and it takes 1.6-1.9 GiB of the KV pool. Gemma-4 E2B and E4B draft with a separate drafter model, see [Compatibility](#compatibility).

### From source

```bash
VLLM_TARGET_DEVICE="empty" PIP_EXTRA_INDEX_URL="https://download.pytorch.org/whl/cpu" pip install .
pip uninstall -y triton   # vLLM may pull in triton, which is incompatible with OpenVINO
TORCH_COMPILE_DISABLE=1 OMP_WAIT_POLICY=PASSIVE vllm serve --model /models/<model_dir>
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `VLLM_OPENVINO_KVCACHE_SPACE` | KV cache size in GiB, fractions allowed. `0` sizes the pool from the memory limit after model load (see [Memory](#memory)) | `0` |
| `VLLM_OPENVINO_KV_CACHE_PRECISION` | `u8`, `f16`, `bf16`; unset = OpenVINO's default (`u8` on CPU). `bf16` fails at startup on CPUs without AVX-512-BF16 (`expect kvcache type f32`); use `f16` there | unset |
| `VLLM_OPENVINO_PERFORMANCE_MODE` | `THROUGHPUT` or `LATENCY` | `THROUGHPUT` |
| `VLLM_OPENVINO_CPU_THREADS_NUM` | Inference threads; `0` = the cgroup CPU quota if constrained, else OpenVINO's choice | `0` |
| `VLLM_OPENVINO_NUM_STREAMS` | Inference streams. Keep `1`: vLLM runs one blocking `infer` per step, so more streams only split the threads | `1` |
| `VLLM_OPENVINO_ENABLE_HYPER_THREADING` | `true`, `false`, `auto` | `auto` |
| `VLLM_OPENVINO_INFERENCE_PRECISION` | `f32`, `f16`, `bf16`; unset = OpenVINO's default | unset |
| `VLLM_OPENVINO_ENABLE_CPU_PINNING` | `true`, `false`, `auto` | `auto` |
| `VLLM_OPENVINO_DYNAMIC_QUANTIZATION_GROUP_SIZE` | Activation quantization group for compressed matmuls. Unset = `64` on dense and Hybrid-PA models (+10-21% prefill over OpenVINO's 32 for 0.0002-0.0025 nats, less than the `u8` KV cache; on the stock plugin Qwen3.5 gains 0-8% and LFM3 pays 3-4% of single-stream decode for +19%, `:patched` pays nothing) and OpenVINO's 32 on MoE (little gain, larger accuracy cost) and on 4-bit weights in groups below 64 (64 is slower there); a group named in the IR's `runtime_options` (optimum-intel sets 64 for gemma-4-26B-A4B, 128 for gemma-4-31B) is used instead. `0` disables it | unset |
| `VLLM_OPENVINO_LM_HEAD_INT4` | `1` requantizes an 8-bit `lm_head` to 4 bits at load (3-8 s): single-stream decode +10-20%, also with MTP drafts, for some accuracy. On the models tested it cost nothing measurable on LFM2.5, LFM3 and Gemma-4 E2B, little on Qwen3 and Qwen3.5, most on MiniCPM5 (`docs/compatibility.md`, "4-bit lm_head") | `0` |
| `VLLM_OPENVINO_SCHEDULING_CORE_TYPE` | Hybrid P/E-core CPUs: `PCORE_ONLY`, `ECORE_ONLY`, `ANY_CORE` | unset |
| `VLLM_OPENVINO_LA_CACHE_INTERVAL_MULTIPLIER` | Hybrid-PA prefix caching block in 32-token KV blocks (8 = 256 tokens). Unset = 2 on LFM models and 4 on the others when the KV pool then still holds 4 requests of `--max-model-len`, else 8. `0` = OpenVINO GenAI's automatic rule. Smaller = finer prefix hits, more memory per token | unset |
| `VLLM_OPENVINO_AUTO_MTP` | Draft with the MTP head of dense Qwen3.5/3.6 IRs when no `--speculative-config` is given and the KV pool has room. `0` = off | `1` |
| `VLLM_OPENVINO_AUTO_NGRAM` | Draft repeated text from the request itself (n-gram, 4 tokens, up to 4 concurrent requests) on dense PagedAttention models when no `--speculative-config` is given: Qwen3-1.7B edits code at 69-75 instead of 21-22 tok/s, free text is unchanged. `0` = off | `1` |
| `VLLM_OPENVINO_MTP_DRAFT_VOCAB` | MTP draft lm_head covers token ids below this value; changes speed, not output. `0` = whole vocabulary | `32768` |
| `VLLM_OPENVINO_MTP_DRAFT_CHARS` | Regex character class; the MTP draft lm_head also covers tokens whose text contains one of its characters (e.g. `가-힣ぁ-ヿ` to add kana). Empty = low ids only | `가-힣` |
| `VLLM_OPENVINO_FAST_SAMPLER` | Partial top-k/top-p and sparse repetition/presence/frequency penalties instead of full-vocabulary routines (same output) | `1` |
| `VLLM_OPENVINO_CACHE_DIR` | Compiled-model disk cache; unset = `~/.cache/vllm-openvino` if writable | auto |
| `TORCH_COMPILE_DISABLE` | Must be `1` (set in the image); torch.compile is incompatible with OpenVINO | — |
| `OMP_WAIT_POLICY` | `PASSIVE` (set in the image) stops idle Torch OpenMP threads from spinning on the CPUs OpenVINO needs: +10-20% at 4 concurrent requests on 4 CPUs. `OMP_NUM_THREADS=1` has the same effect but halves large-batch sampling speed | — |

## Performance

Measured on a Ryzen 9 7900 (no AMX) with an 8-CPU quota and int4 IRs; details in `docs/compatibility.md` ("Performance Profile").

- **Single-stream decode is memory-bandwidth bound** and needs only about 4 CPUs. int4 IRs are the fastest format because they read the fewest bytes.
- **Batch serving is compute bound.** Dense models scale almost linearly to 8-16 concurrent requests and gain 15-30% more from 32 to 128 (Qwen3-1.7B: 29 tok/s at 1, 358 at 16, 506 at 32, 580 at 128). Give batch serving more CPUs; MoE models scale worse.
- **Prefill is compute bound** (Qwen3-1.7B ~840 tok/s at 1k tokens, 403 at 17.5k) and 2.2x slower on AVX2-only CPUs, where single-stream decode is unchanged.
- **Hybrid-PA prefill and batched decode are bound by OpenVINO's CPU GatedDeltaNet kernel** on Qwen3.5 (62-75% of a 1.9k-token prefill, 46-62% of 16-concurrent decode), not by the matmuls. openvinotoolkit/openvino#40818 and #40823 (open) make that prefill 2.8-4.5x and the decode 1.7-2.2x faster with unchanged output. `./scripts/build-cpu-plugin.sh` builds both, with #40984 (open; Qwen4 sparse-attention prefill), #41341 (open; Qwen4's n-gram table: 0.6 GB less anonymous memory, fewer page faults) and openvinotoolkit/oneDNN#354 (removes the lm_head decode cost of dynamic quantization group 64), into the image's CPU plugin, published as `quay.io/joopark/vllm-openvino:latest` and `:patched` (every smoke-test hash unchanged on AVX-512 and on emulated AVX2, untested on AMX, where `:stock`, the unmodified nightly, is the safe choice): against OpenVINO GenAI on the stock nightly, Qwen3.5-0.8B prefills at 1552 against 350 tok/s and serves 8 concurrent requests at 323 against 195; Qwen4-35B-A3B prefill goes 87 -> 214 tok/s. Dense models stay at parity with GenAI. With MTP drafts the plugin is ahead on the stock nightly too: Qwen3.5-2B decodes at 30.4-30.5 against GenAI's 24.9-25.9 tok/s at k=1 and 32.5-32.9 against 23.7-24.3 at k=2, because its draft lm_head covers 39.5k tokens instead of 248k (`MTP=k ./scripts/genai-compare.sh`).
- **A repeated context costs only its new tokens.** Prefix caching is on by default (OpenVINO GenAI's is off): a question appended to a served 2k-token context gets its first token in 74-101 ms on Qwen3-1.7B (3.2 s on GenAI's defaults) and in 87-96 ms on Qwen3.5-0.8B (2.6-2.8 s on GenAI with prefix caching on). Async scheduling is always off, because with the inline worker it only delivered every token one step late.
- Other OpenVINO CPU properties were best at their defaults, apart from the dynamic quantization group size, which the plugin sets to 64 except on MoE models. Keep the KV cache at `u8`: it is the fastest and stayed within 0.007-0.016 nats of `bf16`.

### Memory

The KV pool is one fixed mapping whose pages become resident as blocks are used, so RSS climbs toward `baseline + pool` and plateaus; size the container for the sum. Prefix caching (on by default) retains freed blocks, so unique prompts eventually touch the whole pool.

With `VLLM_OPENVINO_KVCACHE_SPACE=0` the pool fills the memory ceiling (cgroup limit, else MemAvailable) minus the EngineCore's anonymous RSS after a full-size warmup, the APIServer (1.5 GiB text, 2.75 GiB vision) and 2.2 GiB headroom. Memory-mapped weights are not counted because the kernel can reclaim them without slowing decode. The CPU plugin still copies most weights into anonymous memory when it compiles, so the baseline is close to the weight size. Measured baselines (`--max-model-len 4096 --max-num-batched-tokens 2048`, swap off; the default of 512 takes less):

| Model | Weights | EngineCore anon RSS | APIServer |
|---|---|---|---|
| Qwen3-1.7B-int4 | 1.11 GiB | 1.87 GiB | 0.82 GiB |
| gemma-4-E2B-int4 | 4.03 GiB | 3.83 GiB | 2.65 GiB (vision) |
| gemma-4-E4B-int4 | 6.03 GiB | 5.29 GiB | 2.14 GiB (vision) |
| LFM2.5-8B-A1B-int4 | 4.23 GiB | 5.97 GiB | 0.81 GiB |
| Phi-3.5-mini-int4 | 1.94 GiB | 3.22 GiB | 0.54 GiB |
| MiniCPM5-1B-int4 | 0.70 GiB | 1.12 GiB | 0.79 GiB |
| Qwen3.6-35B-A3B-int4 | 18.07 GiB | 20.92 GiB (20.50 text-only) | 2.05 GiB (vision) |
| gemma-4-26B-A4B-int4 | 14.25 GiB | 19.79 GiB (17.94 text-only) | 2.72 GiB (vision) |
| Qwen4-35B-A3B-int4 | 37.63 GiB (20.8 GB mapped n-gram table) | 21.72 GiB | 1.67 GiB (vision) |

gemma-4-26B-A4B with vision needs a 32 GiB container (7.26 GiB pool). With `--language-model-only` it runs in 24 GiB: a 2.36 GiB pool (19.7k tokens) filled completely without OOM, decoding 5-7% slower than at 32 GiB because the mapped weights are squeezed out. Set an explicit `VLLM_OPENVINO_KVCACHE_SPACE` to cap the pool; it is only reduced when it does not fit. For text-only serving of a multimodal checkpoint, `--language-model-only` skips the vision encoder and frees its budget for KV. Hybrid-PA models also reserve conv/SSM state slots per request; on large hybrid models lower `--max-num-seqs` (Qwen3.6-35B-A3B: 64 MiB per slot). The baseline includes the buffers of one full prefill chunk, so a smaller `--max-num-batched-tokens` enlarges the pool (Qwen4-35B-A3B with MTP: 2.0 GiB at 512 instead of 2048).

### CPU placement

In containers the plugin detects the cgroup CPU quota and caps OpenVINO and Torch/OMP threads to it (an 8-CPU quota on a 24-core host removed 3.1 s of throttling from a 32-request burst). On multi-socket hosts bind the process to one socket's CPUs and set `VLLM_OPENVINO_CPU_THREADS_NUM` to its core count: splitting threads across sockets cost 12-18%, and doubling them across both sockets bought at most 9%.

### Chunked prefill (`--max-num-batched-tokens`)

Every running decode stalls while a prefill chunk runs, and vLLM's default of 2048 tokens takes about 3 s on CPU, so the plugin defaults to 512. Qwen3-1.7B, 4 decodes running while 4 ~2.7k-token prompts arrive:

| `--max-num-batched-tokens` | decode ITL p99 | prefill TTFT mean | total wall |
|---|---|---|---|
| 2048 (vLLM's default) | ~3.3 s | ~17.5 s | ~33 s |
| 1024 | ~1.75 s | ~16 s | ~33 s |
| 512 (default) | ~0.9 s | ~15.5 s | ~33 s |
| 256 | ~0.7 s | ~19–21 s | ~36–42 s |

Slower models stall longer. The same load on Qwen3.5 (`:patched`, 2 MTP drafts, two alternated rounds; longest pause of a running answer / mean TTFT of the long prompts / total wall):

| `--max-num-batched-tokens` | Qwen3.5-4B-int4 | Qwen3.5-9B-int4 |
|---|---|---|
| 2048 (vLLM's default) | 7.9-8.1 s / 28 s / 69-70 s | 15.0-15.2 s / 53 s / 122-123 s |
| 1024 | 3.8-4.3 s / 27-28 s / 67-68 s | 7.5-8.2 s / 53-54 s / 118-121 s |
| 512 (default) | 2.0-2.2 s / 27 s / 68 s | 3.9-4.1 s / 52 s / 120 s |
| 256 | 1.1 s / 28 s / 66-67 s | 2.1 s / 53-54 s / 117 s |

`512` also leaves more memory for the KV pool (Qwen3.5-9B in 16 GiB: 25k -> 33k tokens) and starts faster. Set `2048` for batch jobs on LFM models: 32 requests at once finish 9-10% sooner on LFM2.5-8B-A1B and 5-8% on LFM3 (0-3% on Gemma-4 E2B, Qwen3 and Qwen3.5). `--max-num-seqs` above 512 needs it raised as well. `256` halves the pause again on Qwen3.5 at the same throughput, but loses throughput on Qwen3-1.7B.

### Sampling

Sampling runs in the plugin's CPU sampler, which gives the same tokens and logprobs as vLLM's V1 sampler (`docs/compatibility.md`, "Sampler"). Greedy batches skip sampling entirely, so `temperature=0` is the fastest. `seed` is honored, also in batches with unseeded requests. Small Qwen3.5 models sampled at `temperature=1.0` without `top_k`/`top_p` emit stray foreign-script characters in Korean text; send `temperature=0.7, top_k=20, top_p=0.8` (Qwen's recommendation) per request.

### Benchmarking

`./scripts/smoke-test.sh` is the regression check (see `docs/upgrade-checklist.md`). `./scripts/benchmark.sh <model_path> [num_requests]` runs a warmed-up benchmark against the local endpoint. `./scripts/socket-experiment.sh <model_name> [seconds]` compares single-socket and split CPU sets. `./scripts/genai-compare.sh [model ...]` runs the same workload through OpenVINO GenAI's continuous batching on the same IR and OpenVINO build; the two are at parity (Qwen3-1.7B decode 30.0-30.7 against 30.5-31.1 tok/s, 8 concurrent 211 against 219), see `docs/compatibility.md` ("Comparison with OpenVINO GenAI").

## Serving Modes

The serving path is chosen from the IR. Both need `ScaledDotProductAttention` (or, on Qwen4, `SparseAttention`) ops; an IR without them is rejected at startup.

- **PagedAttention** for attention-only models, including stateful (`ReadValue`) exports and sliding-window models such as Gemma-4. Concurrency-8 throughput was 4.9-7.0x the removed sequential path on dense models and 3.2-6.7x on Gemma-4. Greedy output can differ from the stateful IR on Qwen-family models because of the transformed attention, not the cache precision.
- **Hybrid-PA** for hybrid Mamba/attention models (Qwen3.5, LFM2.5, LFM3, Nemotron-H): attention layers use PagedAttention and conv/SSM state is paged separately, so requests batch. Prefix caching works, also with speculative decoding, by keeping a state checkpoint per scheduler block; hits land on the checkpoint interval (`VLLM_OPENVINO_LA_CACHE_INTERVAL_MULTIPLIER`). Qwen3.5-0.8B 2.4k-token prompt: 8.2 s cold, 0.20 s on a hit.

## Compatibility

- Chunked prefill and prefix caching
- Structured outputs (`structured_outputs`, `response_format`, forced tool calls)
- N-gram speculative decoding (`--speculative-config '{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":5,"prompt_lookup_max":8}'`): speeds up copy-heavy output (code edits, quoting, RAG); on by default up to 4 concurrent requests on dense PagedAttention models (`VLLM_OPENVINO_AUTO_NGRAM`). Drafts for greedy and sampled requests without penalties, logprobs or structured output; sampled drafts are verified by speculative sampling, so output follows the target model's distribution
- MTP speculative decoding (`--speculative-config '{"method":"mtp","num_speculative_tokens":1}'`) on Qwen3.5/3.6/4 IRs that ship `openvino_mtp_model.xml`: single-stream Qwen3.5-2B 20.8 -> 27.4 tok/s greedy and 20.5 -> 25.5 sampled (`temperature=0.7, top_k=20, top_p=0.8`), Qwen3.6-35B-A3B 10.8 -> 13.8 tok/s; on Korean text Qwen3.5-2B 21.1 -> 27.9 greedy and 20.6 -> 25.0 sampled, Qwen3.6-35B-A3B 11.0 -> 11.7-13.7 greedy; the gain fades by 8 concurrent requests on the stock plugin and lasts there on `:patched` (Qwen3.5-2B, 8 concurrent: 147-149 -> 169-173 tok/s), where `"num_speculative_tokens":2` is 5-9% faster than 1 up to 4 concurrent requests. Qwen3.5-4B-int4 on `:patched` with 2 drafts: 12 -> 23 tok/s single stream, 75 -> 94 at 8 concurrent
- MTP on Gemma-4 E2B and E4B: export the assistant model with optimum-intel main (`optimum-cli export openvino -m google/gemma-4-E2B-it-assistant --task text-generation --weight-format fp16 <drafter_dir>`), mount it next to the model and pass `--speculative-config '{"method":"mtp","model":"<drafter_dir>","num_speculative_tokens":2}'`. The drafter reads the main model's KV cache, so the pool does not shrink. E2B single stream 20 -> 34 tok/s greedy and 20 -> 31 sampled, 8 concurrent 115 -> 131; E4B int4 10 -> 20, 10 -> 19 and 75 -> 101; past 8 concurrent requests drafts cost throughput (next item). Needs OpenVINO 2026.5 or newer
- Draft count by load: add `"num_speculative_tokens_per_batch_size":[[1,8,2],[9,128,0]]` (`[first, last, drafts]` per range of scheduled requests, at most `num_speculative_tokens`) to the MTP or n-gram config. On `:patched` with 16 concurrent requests, drafting off above 8 gave gemma-4-E2B 238-246 tok/s against 207-211 with k=2 throughout, and Qwen3.5-2B 223-231 against 193-194; lower loads are unchanged
- `thinking_token_budget` (needs `--reasoning-parser`)
- Gemma 3 and Gemma 4, text and image. For gemma-4-E4B prefer the int4 IR to the int8 one: 1.4x the single-stream speed at the same GSM8K score (279 against 277 of 300), and both run in 16 GiB
- Qwen3.5/3.6 text and image (Hybrid-PA): for tool calls add `--reasoning-parser qwen3 --tool-call-parser qwen3_coder --enable-auto-tool-choice`. Both fit in 16 GiB; Qwen3.5-4B-int4 runs 1.6x as fast as 9B (23 against 14 tok/s single stream, 93 against 58 at 8 concurrent, `:patched` with 2 MTP drafts) and solved 269 of 300 GSM8K questions against 278
- LFM2.5 (Hybrid-PA)
- Qwen4-35B-A3B text and image (Hybrid-PA with sparse attention and n-gram embeddings): serve with `--tokenizer-mode=hf` (vLLM's default for this model wants a native tokenizer the IR does not ship, and chat requests return 400). Needs the image's 2027.0 nightly and runs in 32 GiB (22 GiB anon; the 20.8 GB n-gram table stays memory-mapped and only a few rows are read per step). Matched GenAI's answers on 30 long-context retrieval prompts. MTP k=1: single stream 12.4 -> 14.8 tok/s, 4 concurrent 20.6 -> 23.7. The IR exported from 2026-12-17 on runs MTP in 32 GiB at the default `--max-num-batched-tokens 512`, not at 2048
- LFM3 (Hybrid-PA): needs OpenVINO 2026.5 or newer (the image pins a 2027.0 nightly). It ships `repetition_penalty: 1.1`, which disables n-gram drafts; send `"repetition_penalty": 1.0` to use them
- MiniCPM5 (PagedAttention; Llama architecture, no model-specific code): serve with `--reasoning-parser qwen3 --tool-call-parser minicpm5 --enable-auto-tool-choice --default-chat-template-kwargs '{"enable_thinking": true}'`. Without an `enable_thinking` default the model may skip `<think>`, and the `qwen3` parser then returns the whole answer, tool calls included, as reasoning
- Muse-Glimmer-1.5-30B text and image (PagedAttention): serve with `--reasoning-parser muse_glimmer --tool-call-parser muse_glimmer --enable-auto-tool-choice` in 32 GiB. An image takes up to 4096 tokens; cap it with `--mm-processor-kwargs '{"max_image_tokens":1024}'`. A dense 14 GB IR, so slow: 2.3 tok/s decode and 35 tok/s prefill on 8 CPUs, the same as GenAI
- Nemotron-H (Hybrid-PA, Mamba2): export with optimum-intel >= 2.4.0 and without `--trust-remote-code`
- `VLLM_USE_RUST_FRONTEND=1`, with the differences below

## Limitations

- LoRA, pin memory, and tensor/pipeline parallelism are not supported.
- `prompt_logprobs` (and `echo` with `logprobs`) is rejected with HTTP 400 because logits are computed only at sampled positions. Under `VLLM_USE_RUST_FRONTEND=1` the request returns 200 with `null` scores instead. Output-token `logprobs` work.
- With `VLLM_USE_RUST_FRONTEND=1`, MiniCPM5 tool calling is unavailable: the Rust frontend has no `minicpm5` tool parser and fails to start with `--tool-call-parser minicpm5`.
- Custom logits processors (`--logits-processors`) fail at startup; only vLLM's builtin `min_p`, `logit_bias` and `min_tokens` are applied.
- vLLM V1 engine only. Models without `ScaledDotProductAttention` or `SparseAttention` ops are rejected; re-export them with SDPA.
- Qwen3.5 text-only exports (`openvino_model.xml`) are rejected: PagedAttention gives them wrong rotary positions, and openvinotoolkit/openvino#39652 does not match exports from current optimum-intel. Use the multimodal export (`openvino_language_model.xml`, also with `--language-model-only`).

See `docs/compatibility.md` for implementation details and measurements.
