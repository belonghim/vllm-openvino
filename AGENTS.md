# AGENTS.md — vllm-openvino

## 프로젝트 정체성

**vllm-openvino**는 [vLLM](https://github.com/vllm-project/vllm)의 **플러그인**으로, Intel OpenVINO(https://github.com/openvinotoolkit/openvino)를 LLM 추론 백엔드로 추가합니다.

**구현 참조**: [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai)의 추론 로직(상태 관리, SDPA 백엔드, 하이브리드 모델 처리)을 참고하여, 동일 OpenVINO IR 모델을 vLLM OpenAI-compatible API로 서빙하는 것이 핵심 목표다.

**대상**: GPU 없이 CPU 모델로 vLLM 환경(API, 배포, 연동)을 테스트하는 사용자다. 이들의 기본 선택지는 vLLM 자체 CPU 이미지이므로, 그보다 빠르고 가볍고 빨리 떠야 의미가 있다. 추론 속도만이 아니라 기동 시간, 메모리, 기본 설정 그대로의 성능을 함께 본다. 혼자 쓰는 데스크톱 용도와 GPU·음성·임베딩은 llama.cpp와 OVMS의 영역으로 둔다.

**성능 목표**: 같은 vLLM 버전의 CPU 이미지를 속도·기동 시간·메모리 모두에서 앞서고, 같은 IR·같은 CPU에서 GenAI와 동급 이상이다. prefill과 동시 요청에서 llama.cpp보다 빠르며, 단일 스트림 디코딩은 llama.cpp와의 격차를 줄인다. 추론 시간은 OpenVINO `infer` 안에 있으므로 같은 IR·같은 OpenVINO 위에서는 GenAI와 동급이 한계이고, 우위는 CPU 플러그인 패치와 IR이 읽는 바이트에서 나온다. GenAI와만 비교하면 IR에서 생기는 손해가 보이지 않으므로 llama.cpp와도 비교한다(`scripts/genai-compare.sh`, `scripts/genai-bench.py api`, `scripts/build-cpu-plugin.sh`).

- **vLLM 버전**: 0.36.0
- **OpenVINO 버전**: >= 2026.4.1 (이미지는 nightly `2027.0.0.dev20261229` 고정)
  - 이미지는 정식 릴리스 대신 OpenVINO nightly를 따라간다. 새 모델 export에 필요한 변환 패스가 릴리스보다 몇 달 먼저 들어오기 때문이다. 다만 항상 빌드 하나를 정확히 고정하고(`Containerfile`의 `OPENVINO_SPEC`), smoke-test를 통과시킨 뒤에만 올린다. 최신 nightly를 그대로 받으면 커밋 없이 OpenVINO가 바뀌어 `OUTPUT CHANGED`가 플러그인 탓인지 OpenVINO 탓인지 가를 수 없다. 절차는 `docs/upgrade-checklist.md`의 OpenVINO Upgrades를 따른다.
- **참고 업스트림**: 우위를 지키려면 경쟁·참고 프로젝트의 CPU 작업을 함께 본다. 목록과 볼 것은 `docs/upgrade-checklist.md`의 Upstreams to Watch에 있다. 가져올 것은 측정으로 고른다.
- **플러그인 등록**: `pyproject.toml`의 `[project.entry-points."vllm.platform_plugins"]`

### 설계 원칙

1. **upstream 계약 추종** — vLLM이 워커에 넘기고 받는 계약(`SchedulerOutput`, `ModelRunnerOutput`, KV cache spec, `WorkerBase`)을 정확히 따르고, 요청 수명주기(신규·재개·선점·종료)와 encoder 입력 처리는 MRV2와 standalone CPU 러너(`vllm/v1/worker/cpu/`)의 의미에 맞춘다. MRV1은 upstream에서 제거됐으므로 기준이 아니다. 러너·샘플러·`InputBatch`는 플러그인 소유 코드이고, upstream과 계약이 어긋나면 버전 업그레이드 시 호환성이 깨진다.
2. **플러그인 경계 준수** — vLLM core를 수정하거나, core의 동작을 가정하지 않는다. vLLM이 제공하는 플러그인 인터페이스만 사용한다.
3. **규모에 맞는 최소주의** — 현재 규모를 초과하는 복잡도와 추상화, 별도 테스트 인프라를 추가하지 않는다.
4. **현재 문제만 해결** — 실제 사용자 수요가 없거나 vLLM 아키텍처 제약으로 구현 불가능한 기능은 추가하지 않는다.

**원칙 충돌 시 우선순위**: upstream 호환성 > 플러그인 경계 > 최소주의

서빙 경로는 PA와 Hybrid-PA 둘뿐이다. 순차 stateful 경로는 사용하는 모델이 없어 제거했고, SDPA(Qwen4는 SparseAttention)가 없는 IR은 시작 시 거부한다. hybrid 모델의 확장은 Hybrid-PA 경로에서 한다.

### 문서 유지 원칙

- 개정 이력과 불필요한 작업 메타데이터는 남기지 않는다.
- 잘못된 정보는 삭제한다. 현재 판단에 필요한 상태, 제약, 검증 결과만 간결하게 기록한다.
- 새로 측정하면 이전 수치를 그 자리에서 바꾸고, 덧붙이지 않는다. 지난 측정과 버전별 통과 기록은 git 이력에 있다. 시도했다가 접은 방법은 결론과 대표 수치 하나만 남긴다.
- 측정값과 구현 세부는 `docs/compatibility.md`와 README에 둔다. 이 파일에는 규칙과 그 이유만 둔다.

### 작업 흐름

- 시작시 git pull 하고, 완료시 git push 까지 진행한다.

## 주요 파일

| 파일 | 역할 |
|------|------|
| `platform.py` | OpenVinoPlatform — vLLM Platform 인터페이스, 설정 검증, 시작 전 KV 풀 추정 |
| `envs.py` | 환경변수 정의 (VLLM_OPENVINO_*) |
| `utils.py` | cgroup CPU/메모리 감지, RSS 측정, 가중치 크기, `image_input_enabled` |
| `kv_cache.py` | OpenVINOCacheEngine — KV/SSM/conv 캐시 할당 |
| `attention/backends/openvino.py` | OpenVINO Attention 백엔드 |
| `model_executor/model_loader/openvino.py` | 모델 로딩, PagedAttention·gather-before-matmul 변환, 비전 IR |
| `worker_v1/openvino_worker_v1.py` | 워커 — warmup, 로드 후 KV 풀 산정, 캐시 할당 |
| `worker_v1/openvino_model_runner_v1.py` | ModelRunner — 입력 준비, 추론, 샘플링 |
| `sampler.py` | CPU 샘플러 — V1 `Sampler` 대체, fast path (`VLLM_OPENVINO_FAST_SAMPLER`) |
| `worker_v1/input_batch.py` | `InputBatch`, `CachedRequestState` — 요청별 토큰·샘플링 상태 |
| `worker_v1/ngram_proposer.py` | n-gram drafter (dense PA 모델은 기본으로 켜짐) |
| `worker_v1/mtp_proposer.py` | MTP drafter — Qwen3.5/3.6/4 `openvino_mtp_model.xml`, Gemma-4 assistant IR(`SharedKVMtpProposer`) |
| `scripts/smoke-test.sh`, `scripts/check-logic.py` | 회귀 게이트(해시·처리량 baseline), 모델 없는 러너 로직 검사 |
| `scripts/genai-compare.sh`, `scripts/build-cpu-plugin.sh` | GenAI 대비 측정, 패치 CPU 플러그인 이미지 빌드 |
| `scripts/release.sh`, `.github/workflows/checks.yml` | 이미지 빌드·검사·배포, 모델 없는 검사 CI(push마다, 매주 vLLM main) |

## 검증

- 코드를 수정하면 먼저 `python3 -m py_compile`을 실행한다.
- 런타임 변경은 빌드 없이 podman 소스 마운트로 검증한다. `pyproject.toml`이나 `Containerfile`을 바꾸면 `podman build`까지 돌린다.
- `scripts/smoke-test.sh`가 회귀 판정의 기준이다. greedy 출력, logprobs, 이미지 답변의 해시가 바뀌면(`OUTPUT CHANGED`, `LOGPROBS CHANGED`, `IMAGE CHANGED`) 실패로 끝나며, OpenVINO·vLLM·IR이나 의도한 정밀도 기본값(예: dynamic quantization group)을 바꾼 경우가 아닌 한 정확도 회귀로 본다 — 이 백엔드의 회귀는 HTTP 200과 정상 속도를 유지한 채 토큰만 틀리게 나오기 때문이다. 모델 없이 검증되는 러너 로직은 `scripts/check-logic.py`에 둔다.
- smoke-test는 변경이 닿는 범위만큼만 돌린다(아래 회귀 테스트 범위). Qwen4-35B-A3B는 16 GiB에 들어가지 않아 기본 실행에 없고 `SMOKE_MEMORY=32g SMOKE_MODELS="Qwen4-35B-A3B-int4-ov --language-model-only --tokenizer-mode=hf"`로 따로 돌린다.
- 단일·연속·동시 요청을 실제 API로 확인한다. 요청은 `localhost`가 아니라 `127.0.0.1`로 보낸다(IPv6로 풀리면 연결이 끊긴다).
- 성능 비교는 `--cpus=8 --memory=16g`로 CPU 수와 메모리를 고정한다. 호스트 부하가 처리량을 움직이므로, 회귀 판정은 같은 호스트에서 직전 커밋과 번갈아 측정해 비교한다.
- upstream의 깨지는 변경은 릴리스 전에 잡는다. CI가 매주 vLLM main으로 모델 없는 검사를 돌리고, 관련 PR이 머지되면 `--build-arg VLLM_SPEC=<per-commit 휠>`로 이미지를 빌드해 smoke-test를 돌린다(`docs/upgrade-checklist.md`).
- CPU 플러그인 패치는 openvinotoolkit/openvino에 열려 있고 `src/plugins/intel_cpu`만 건드리는 PR과, 그 submodule인 openvinotoolkit/oneDNN에 열린 PR만 head 커밋을 고정해 넣는다(`PATCHES`, `ONEDNN_PATCHES`). 사설 패치는 넣지 않는다 — nightly에 들어가면 사라질 패치만 유지 비용이 0으로 수렴한다. 패치 없는 패치 빌드의 smoke-test 해시가 그대로여야 채택하고(대조 빌드는 `OPENVINO_SPEC`마다 한 번 확인한다), `.so`는 wheel의 `libopenvino.so`와 같은 커밋에 묶이므로 `OPENVINO_SPEC`을 올리면 다시 빌드한다(`docs/upgrade-checklist.md`의 Patched CPU Plugin).
- 상세 절차는 `docs/podman-testing.md`를 따른다.

```bash
python3 -m py_compile <file>

podman run --replace -d --name vllm-server -p 8080:8080 --cpus=8 --memory=16g \
  -v ~/prj/vllm-openvino/vllm_openvino:/opt/app-root/vllm_openvino:Z \
  -v ~/hf:/models:Z \
  quay.io/joopark/vllm-openvino \
  --port=8080 --model <model_dir> --max-model-len 4096
```

### 회귀 테스트 범위

전체 실행은 약 18분, Qwen4는 약 10분이 더 든다. 커밋마다 전부 돌리지 않고 변경이 닿는 경로의 구성만 `SMOKE_MODELS`(`;` 구분)로 돌리되, 모든 경로를 바꾸는 것(OpenVINO·vLLM)은 두 이미지 모두, 밖으로 나가는 것(이미지 푸시)은 적어도 `:patched`를 전체로 막는다. 이미지는 `scripts/release.sh`로만 배포하며, 아래 표의 범위를 스크립트가 고른다. 범위를 잘못 골라 놓친 회귀는 이 전체 실행에서 잡힌다.

| 변경 | 실행 |
|------|------|
| 문서, 측정 스크립트, baseline 처리량 | 없음 |
| 한 경로·한 기능에 한정된 런타임 코드 | 해당 구성만 (`SMOKE_MODELS`) |
| 러너 공통부 — 스케줄링·선점·샘플러·`InputBatch`·KV 풀·`platform.py` | 전체 |
| 이미지 푸시, 플러그인 코드만 변경 | `:patched`는 전체 + Qwen4, `:stock`은 Qwen3.5 두 구성 (두 이미지는 CPU 커널만 다르다) |
| `OPENVINO_SPEC`·`VLLM_SPEC`·`Containerfile`·`pyproject.toml`, CPU 플러그인 패치 추가·변경 | 두 이미지 모두 전체 + Qwen4 |

- 경로별 구성: PA는 `Qwen3-1.7B-int4-ov`의 두 구성(초안 끔, 기본 n-gram; Gemma-4 입력은 `gemma-4-E2B-it-int4-ov`), Hybrid-PA는 `Qwen3.5-0.8B-int4-ov`와 `LFM3-1.7B-int4-ov`, MTP는 Qwen3.5와 `gemma-4-E2B-it-int4-ov`의 MTP 구성, MoE는 `LFM2.5-8B-A1B-int4-ov`, sparse attention·n-gram·Qwen4 MTP는 Qwen4. 구성 문자열은 `scripts/smoke-test.sh`의 `MODELS`에서 그대로 가져온다.
- `SMOKE_MODELS` 실행은 선점 검사와 draft 옆 prefix hit 검사를 건너뛴다. 그 둘이 걸리는 변경은 러너 공통부로 보고 전체를 돌린다. 정적 검사(`check-logic.py`)는 어느 실행에서나 돈다.
- 어느 경로에 닿는지 확신이 없으면 전체를 돌린다.
- 패치 없는 대조 빌드는 패치를 바꿔도 달라지지 않으므로 `OPENVINO_SPEC`마다 한 번만 돌린다.

## 깨지기 쉬운 규칙

상세 설명과 측정값은 `docs/compatibility.md` 참조.

- **`TORCH_COMPILE_DISABLE=1` 필수** — torch.compile/Inductor는 OpenVINO와 비호환.
- **`OMP_WAIT_POLICY=PASSIVE`는 프로세스 환경에 둔다** — 기본 spin-wait에서는 Torch OpenMP 워커가 샘플링 뒤에도 CPU를 계속 점유해 OpenVINO 스레드의 quota를 빼앗는다. libgomp가 `import torch` 시점에 값을 읽으므로 플러그인 코드에서는 설정할 수 없다. `OMP_NUM_THREADS=1`로 대신하면 큰 배치 샘플링이 느려진다.
- **`import openvino` 실패를 import 시점에 raise하지 않는다** — vLLM 플러그인 디스커버리가 다른 플랫폼을 검사하다 깨진다.
- **`_allocate_kv_cache()`에 `.fill(0)`을 넣지 않는다** — OpenVINO가 초기화하며, 추가하면 OOM. SSM/conv 캐시(`_allocate_state_cache()`)의 zero-fill은 유지한다.
- **bf16은 numpy 변환 전에 float32로** (`_as_numpy_no_copy()`) — OpenVINO는 bf16 numpy를 받지 않는다.
- **`execute_model`과 `sample_tokens`를 합치지 않는다** — `execute_model`은 logits까지만 계산하고, `sample_tokens(grammar_output)`이 grammar bitmask를 적용한 뒤 샘플링한다(upstream 워커 계약). 구조화 출력이 이 경계에 의존한다.
- **KV spec의 page 크기는 OpenVINO cache shape에서 계산한다** — vLLM은 spec의 page 크기로 블록 수를 정하고, 플러그인은 그 수만큼 실제 크기 블록을 할당한다. u8 key의 scale/zero-point 행처럼 spec이 모르는 바이트는 `page_size_padded`로 넣는다. 어긋나면 풀이 예산보다 조용히 커진다.
- **`async_scheduling`은 항상 끈다** — 워커가 EngineCore 안에서 inline으로 돌아 겹칠 작업이 없고, 켜면 각 step의 토큰이 다음 step이 끝난 뒤에야 나가 TTFT가 한 step 늦어진다. speculative decoding도 여기에 의존한다: ngram·MTP 모두 draft를 `take_draft_token_ids`로 돌려주는데, 켜지면 scheduler가 draft 대신 `-1`을 보낸다. sampled 요청의 MTP draft는 q를 함께 보관해 검증에 쓴다.
- **Qwen4 indexer cache는 KV block table을 공유한다** — `PagedQSAIndexer`의 cache 3종(`index_key_cache`, `index_block_rope_cache`, `block_index_keys_cache`)은 KV와 같은 블록 번호로 접근하므로, 바이트를 attention page에 넣고 KV 블록 수만큼 할당한다. 빠지면 풀이 예산보다 커지거나 블록 번호가 cache 밖을 가리킨다.
- **n-gram embedding은 토큰마다 직전 두 토큰으로 만든다** — 프롬프트 앞은 EOS로 채운다(GenAI `qwen4_exp`). chunk·preemption·draft 위치가 바뀌어도 `token_ids_cpu`에서 다시 계산하므로 별도 state를 두지 않는다.
- **MTP는 추가 KV 레이어에 의존한다** — MTP KV는 메인 레이어 뒤의 레이어라 메인 모델에는 `kv_caches[:num_main_kv_layers]`만 넘긴다. Qwen4 MTP의 indexer cache는 이름이 메인과 겹치므로 `mtp/` 접두사로 구분해 MTP 요청에만 넘기고, MTP 입력 hidden은 lm_head 입력이 아니라 rt_info `mtp_hidden_states`가 가리키는 노드다.
- **MTP 자동 켜기는 한 번만 결정한다** — `check_and_update_config`는 EngineCore에서 모델 로드 뒤에 다시 불리므로 결정을 `cache_config.openvino_auto_mtp`에 저장한다. KV 풀에 여유가 없으면 켜지 않는다. 조건을 느슨하게 하면 작은 메모리에서 되던 모델이 시작하지 못한다.
- **Gemma-4 drafter는 KV 레이어를 추가하지 않는다** — 자체 KV 없이 메인 레이어의 cache를 요청의 block table로 읽기만 한다(`mtp_shared_kv`). cache 정밀도를 메인과 같게 컴파일해야 하고, draft는 모두 마지막으로 샘플링한 토큰의 위치에서 뽑는다. hidden 행이나 위치가 어긋나면 출력은 맞은 채 수락률만 떨어지므로 smoke-test의 처리량으로 잡는다.
- **gather-before-matmul 때문에 `prompt_logprobs`는 미지원이다** — logits는 샘플링 위치에서만 계산되므로 `validate_request`가 400으로 거부한다.
- **서빙 경로는 IR로 판정한다** — `ReadValue`의 `variable_id`에 `ssm`/`conv`가 있으면 Hybrid-PA, 그 외 SDPA 모델은 PA(stateful KV export와 Gemma-4 포함), SDPA와 SparseAttention이 모두 없으면 거부. 단순한 `ReadValue`+SDPA 조합으로 판정하지 않는다.
- **KV 풀은 VmRSS가 아니라 EngineCore anon RSS로 산정한다** — VmRSS에는 회수 가능한 mmap 가중치가 들어 있다. 측정 전 warmup이 실제 최대 prefill(+더미 이미지)을 돌려야 baseline이 맞다. warmup을 줄이면 풀이 커져 가득 찼을 때 OOM이 난다.
- **Gemma-4 PA 입력은 rank를 유지해 넣는다** — `per_layer_inputs` `[tokens, 1, layers, hidden]`, `token_type_ids` `[tokens, 1]`. 빠지면 sliding-window 레이어에서 `Eltwise ... dim index: 0 mismatch`.
- **비전 merger에는 `hidden_states`, `attention_mask`, `rotary_pos_emb` 세 입력을 모두 넘긴다** — 하나만 넘기면 SDPA shape 불일치.
- **HuggingFace 원본은 로딩하지 않는다** — OpenVINO IR만 지원한다. `--model`이 HF 저장소 이름이면 `check_and_update_config`가 IR을 내려받아 `model_config.model`을 로컬 경로로 바꾼다(그 뒤 코드는 모두 로컬 디렉터리를 전제한다). IR 파일명과 모델별 mm 입력 키는 `docs/compatibility.md`의 Model Files 참조.
- **미지원**: GPU 디바이스, Pin memory, LoRA, TP·PP. 멀티소켓은 이득이 작으니 한 소켓 cpuset에 바인딩한다(README CPU placement).
