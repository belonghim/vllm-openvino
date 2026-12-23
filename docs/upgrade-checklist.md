# vLLM Upgrade Checklist

This plugin uses vLLM V1 internal APIs. Review the following areas whenever
the supported vLLM version changes.

## Before Upgrading

Catch breaking upstream changes before the release: when a PR that touches the
interfaces below is merged, build an image from that commit's wheel (listed at
`https://wheels.vllm.ai/<commit>/vllm/`, which links to the wheel one level
up; wheels appear about an hour after the merge) and run
`scripts/smoke-test.sh` against it:

```bash
podman build -f Containerfile -t vllm-openvino:next \
  --build-arg VLLM_SPEC="https://wheels.vllm.ai/<commit>/vllm-<version>-cp311-abi3-manylinux_2_28_x86_64.whl" .
IMAGE=vllm-openvino:next ./scripts/smoke-test.sh
```

1. Read the vLLM release notes.
2. Compare the imported `vllm.v1.*` modules and public configuration APIs.
3. Check worker, model runner, scheduler output, attention metadata, and
   KV-cache interface signatures.
4. Check platform registration and worker selection.
5. The plugin runs its own runner and keeps its own copies of the MRV1 pieces
   it used; the runner and worker accept the supported version's scheduler
   output only (see "Upstream vLLM Compatibility" in `compatibility.md`), so
   drop a compatibility branch once its version is no longer supported. The
   plugin consumes `WorkerBase`, `bind_kv_cache`, `SchedulerOutput`,
   `ModelRunnerOutput` and other `vllm.*` symbols without running the built-in
   runner, and borrows a private M-RoPE method from vLLM's Qwen3-VL
   model. `check-vllm-imports.py` resolves every such import,
   method and dataclass field (add new ones to its `ATTRS`); the smoke test
   runs it, or check a new wheel directly:

   ```bash
   podman run --rm -v "$PWD:/w:Z" -w /w --entrypoint python <new-image> scripts/check-vllm-imports.py
   ```

High-risk interfaces include:

- `vllm.v1.kv_cache_interface`
- `vllm.v1.attention.backend`
- `vllm.v1.attention.backends.utils`
- `vllm.v1.outputs`
- `vllm.v1.worker.worker_base`
- `vllm.v1.worker.utils`
- `vllm.v1.core.sched.output`

## Source Compatibility

Verify every overridden or consumed symbol in:

- `platform.py`
- `attention/backends/openvino.py`
- `model_executor/model_loader/openvino.py`
- `worker_v1/openvino_worker_v1.py`
- `worker_v1/openvino_model_runner_v1.py`
- `kv_cache.py`

`sampler.py`, `worker_v1/input_batch.py` and `worker_v1/ngram_proposer.py` are
copies of vLLM 0.32's V1 sampler, `InputBatch` and `NgramProposer`. They do
not break when vLLM changes, but compare them with the new release's sampling
semantics (new `SamplingParams` fields, changed defaults), and diff the
logits handling in MRV2's `sample()` (`vllm/v1/worker/gpu/model_runner.py`):
server-wide options such as `masked_token_ids` live there, not in the
sampler, and are silently ignored unless the plugin's runner mirrors them. The runner's
`apply_grammar_bitmask` reads the row layout produced by
`StructuredOutputManager.grammar_bitmask`; diff it against vLLM's
`apply_grammar_bitmask` (0.33 moved to a fixed stride per request).

Pay particular attention to `WorkerBase`, `ModelRunnerOutput`,
`SchedulerOutput`, `AttentionMetadata`, `KVCacheSpec`, `AttentionSpec`,
`bind_kv_cache`, and `CompilationTimes`.

## Version Pins

Update every place that names a version:

- `pyproject.toml`: `version`, `vllm`, `openvino` (Transformers follows vLLM's range)
- `Containerfile`: the `VLLM_SPEC` default, `torch`, `torchvision`, `openvino`,
  and `transformers`
- `AGENTS.md` and `CONTRIBUTING.md`: vLLM and OpenVINO versions
- `docs/compatibility.md`: Requirements and the version-specific notes

## OpenVINO Upgrades

The image tracks OpenVINO nightlies from
`storage.openvinotoolkit.org/simple/wheels/nightly`, pinned to one exact build
(`OPENVINO_SPEC` in the `Containerfile`), because new model exports (sparse
attention, n-gram embeddings) need conversion passes that reach a release
months later. Never float to the latest nightly: a rebuild would then change
OpenVINO without a commit, and an `OUTPUT CHANGED` could no longer be blamed
on the plugin or on OpenVINO.

To move to a newer nightly:

```bash
pip index versions --pre openvino --index-url https://storage.openvinotoolkit.org/simple/wheels/nightly
podman build -f Containerfile -t vllm-openvino:next \
  --build-arg OPENVINO_SPEC="openvino==<version>" .
IMAGE=vllm-openvino:next ./scripts/smoke-test.sh
```

Changed hashes are expected; read the changed outputs before
`--update-baseline`, and commit the new pin and baseline together. Also
re-check LFM2.5-8B-A1B prefill TTFT (480-510 tok/s for a 2.3k-token prompt at
8 CPUs on 2026.5.0) and run `./scripts/genai-compare.sh`, which installs the
matching GenAI nightly and runs the same workload on both: the plugin should
stay within 5% of GenAI on decode and 8 concurrent requests (Comparison with
OpenVINO GenAI in `compatibility.md`). The index keeps about six months of nightlies, so bump
before the pinned one is dropped or the image can no longer be rebuilt.
`pyproject.toml`'s floor stays at the oldest release the plugin code works
with; raise it only when the code needs a newer OpenVINO.

Once a pinned nightly contains openvinotoolkit/oneDNN#354 (OpenVINO's
`thirdparty/onednn` submodule bumped past it), dynamic quantization group 64
no longer costs single-stream decode. Then extend the loader's group-64
default from dense models to Hybrid-PA models without a router `TopK`
(LFM3-1.7B: +13-25% prefill, KL excess over 32 +0.0016 nats; Qwen3.5 gains
1-4%), and update the baseline after reading the changed outputs. Until then
the stock image would pay 2.5% of LFM3 decode for it.

## Patched CPU Plugin

Decode and prefill time is inside OpenVINO's `infer`, so being faster than
GenAI on the same OpenVINO takes CPU-plugin fixes that no nightly has yet.
`scripts/build-cpu-plugin.sh` builds `libopenvino_intel_cpu_plugin.so` at the
image's exact OpenVINO commit with the PRs listed in its `PATCHES` and
`ONEDNN_PATCHES` and layers
that one file on the image (`localhost/vllm-openvino:cpu-patched`); `--base`
builds the same commit unpatched (`...:cpu-patched-base`). The first build
takes about 8 minutes on 24 threads, a changed patch about one.

Rules:

- Only PRs open in openvinotoolkit/openvino that touch nothing but
  `src/plugins/intel_cpu`, and PRs open in openvinotoolkit/oneDNN (the
  plugin's `thirdparty/onednn` submodule) against `ONEDNN_BRANCH`, each pinned
  to a head commit; only the PRs' `src` changes are applied. No private
  patches: every one must be on its way into a nightly, and leaves its list
  once the pinned nightly contains it (a oneDNN PR also needs OpenVINO's
  submodule bump).
- A patch is accepted only if the smoke test (default list and Qwen4) keeps
  every output and logprobs hash on the patched image.
- The `--base` image is checked once per `OPENVINO_SPEC`, not per patch: that
  build must match the nightly wheel's hashes and throughput, or a difference
  could come from the build options instead of the patch. It does not change
  when the patch lists do.
- The plugin is tied to the commit of the wheel's `libopenvino.so`. After an
  `OPENVINO_SPEC` bump rebuild both variants and repeat the two smoke tests;
  a PR that no longer applies has to be rebased upstream first.
- Leave out openvinotoolkit/openvino#41341 (Qwen4's n-gram table: less
  anonymous memory, faster uncached prefill; numbers under Qwen4 in
  `compatibility.md`) until it compiles models whose embedding and lm_head
  share one compressed weight. At `91fa182e` (and `c069e647`) Qwen3-1.7B,
  LFM3-1.7B, Qwen2.5-Coder-0.5B and LFM2.5-8B-A1B stop at startup with
  `Arguments do not have the same element type (... f32, ... f16)`. A patch
  measured on one model still needs the full smoke test.

Published tags: the stock nightly image is
`quay.io/joopark/vllm-openvino:<vllm>-ov<nightly date>` (`0.35.0-ov20261222`)
and the patched one adds `-patched`; `:patched` moves to the newest patched
image. The image labels `openvino.cpu-plugin.commit` and
`openvino.cpu-plugin.patches` name the commit and the PR heads. `:latest`
stays on the stock nightly until the patched image has also passed the
smoke test on an AVX2-only and an AMX host.

```bash
R=quay.io/joopark/vllm-openvino
podman tag localhost/vllm-openvino:cpu-patched $R:<vllm>-ov<date>-patched $R:patched
podman push $R:<vllm>-ov<date>-patched && podman push $R:patched
```

## Validation

1. Run `python3 -m py_compile` on changed Python files.
2. Run the source-mounted Podman test from `podman-testing.md`.
3. Verify server startup and a real API response.
4. For runtime changes, verify single, sequential, and concurrent requests.
5. Compare logs for import errors, signature errors, cache allocation errors,
   and unexpected path selection.
6. Run `scripts/smoke-test.sh`, scoped by the table in `AGENTS.md` (회귀 테스트
   범위): the full list for shared runner code, an image push or a version
   bump, and otherwise only the configurations of the path the change
   touches, copied from the script's `MODELS` into `SMOKE_MODELS`
   (`;`-separated; this skips the preemption and draft checks). It first runs `check-vllm-imports.py` and
   `check-logic.py` (the runner's model-free logic against brute-force
   references) in the image, then starts each serving path (PagedAttention,
   Hybrid-PA with block checkpoints, Hybrid-PA with prefix caching off and
   MTP drafts, PagedAttention with the Gemma-4 drafter (needs
   `gemma-4-E2B-it-assistant-ov`, exported as in the README, next to the
   models), and the MoE model LFM2.5-8B-A1B) and checks greedy sequential throughput, an output hash and an
   output-token logprobs hash against the baseline, a concurrent burst, and
   a concurrent batch mixing logprob and plain requests. `OUTPUT CHANGED` or
   `LOGPROBS CHANGED` is expected after an OpenVINO, vLLM or IR change or an intended precision
   default change (review
   the text, then `--update-baseline`); with none of those it is a
   correctness regression. The hashes belong to the host that recorded the
   baseline (Ryzen 9 7900: AVX-512 BF16, no AMX): the CPU plugin picks the
   runtime precision and kernels from the ISA, and on MoE models also from
   the number of rows in a step, so on another CPU family record a baseline
   there before judging a change.
   It then forces preemption with a small pool and checks
   that every resumed request completes, and runs a same-step prefix hit next
   to MTP drafts on Hybrid-PA. Set `IMAGE=<candidate-image>` to run
   it against an image built for the new version. Throughput moves with host
   load; compare against the previous commit on the same host before calling
   a drop a regression. The baseline's tok/s were recorded with the host's
   other VMs running, its usual state; with them idle the same code is
   20-28% faster and reports `IMPROVED`.
7. Repeat it with `SMOKE_ENV=VLLM_USE_RUST_FRONTEND=1`, and send an image
   request (Qwen3.5, Gemma-4) and a `prompt_logprobs` request under it. The
   Rust frontend has its own tokenizer, chat templates and multimodal specs
   and does not call `Platform.validate_request`, so record what changed in
   `compatibility.md` (Known Limitations). From vLLM main `611d47bf6`
   (#74660) the default `auto` keeps the plugin on Python because it
   overrides `validate_request`: start a text model with the variable unset
   and `VLLM_PLUGINS=openvino`, and check that the `Frontend selection:` log
   line reads `reason=platform-hook: validate_request` and `prompt_logprobs`
   returns 400.
8. Qwen4-35B-A3B does not fit the default run's 16 GiB. Before an image
   push, after an OpenVINO or vLLM bump or a CPU-plugin patch, and after a
   change to the sparse-attention, n-gram or MTP code, run it on its own (about 10 minutes; the baseline has its entry,
   and `--update-baseline` here adds to the baseline instead of replacing
   it). Judge it by the hashes: its tok/s follows how much of the 40 GB of
   weights and n-gram table is already in the page cache (the entry was
   recorded cold on a loaded host, 7.5 tok/s against 13 warm). From vLLM
   0.36 the IR needs `--tokenizer-mode=hf` (`compatibility.md`, Qwen4); add it
   to the README and this command, and move the baseline entry to the new
   label. The current IR (re-exported 2026-12-17, `qwen4_moe`) does not start
   on vLLM 0.35.0, so this run waits for that bump, and the baseline entry
   (old IR) is replaced then. vLLM main also needs #57294's AMX check lifted
   (`compatibility.md`, Upstream vLLM Compatibility):

   ```bash
   SMOKE_MEMORY=32g SMOKE_MODELS="Qwen4-35B-A3B-int4-ov --language-model-only" \
     IMAGE=<image> ./scripts/smoke-test.sh
   ```
