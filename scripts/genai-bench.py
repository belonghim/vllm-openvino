#!/usr/bin/env python3
"""One workload for the plugin's API and for OpenVINO GenAI on the same IR.

  genai-bench.py api [base url] [model]   # any OpenAI-compatible server, default the plugin on 127.0.0.1:8080
  genai-bench.py genai <model_dir> <threads> <prefix caching 0|1> [mtp k]   # in-process

Prints one JSON line: prefill tok/s of a ~2k-token prompt, single-stream
decode tok/s, the total tok/s of 8 concurrent requests, and the median TTFT
(ms) of 4 questions appended to a ~2k-token context that was served once. Prompts are raw
(no chat template) and greedy with ignore_eos and no repetition penalty (vLLM
would take one from generation_config.json), so both sides run the same
tokens until a near-tie flips; on MoE models the text decides which experts a
step reads. Driven by genai-compare.sh. BURST=16 changes the concurrent
request count (up to 16).
"""
import json
import os
import statistics
import sys
import time

DECODE_PROMPT = "Write a detailed essay about the history of computing.\n\n"
DECODE_TOKENS = 256
BURST = int(os.environ.get("BURST", 8))
BURST_TOKENS = 128
TOPICS = ["rivers", "volcanoes", "railways", "honey bees", "glaciers",
          "lighthouses", "typewriters", "coral reefs", "deserts", "bridges",
          "clocks", "tea", "submarines", "castles", "maps", "windmills"]


def long_prompt(nonce: int) -> str:
    # A different first line per run keeps either side's prefix cache out.
    lines = [f"Run {nonce}. The following is a ledger of warehouse entries."]
    lines += [f"Entry {i}: crate {i * 37 % 1000} holds {i * 13 % 97} units of part {i * 7 % 311}."
              for i in range(100)]
    return "\n".join(lines) + "\nSummary:"


def followups(nonce: int) -> list[str]:
    context = long_prompt(nonce)
    return [context] + [f"{context} done.\nQuestion {i}: what does crate {i * 37} hold?\nAnswer:"
                        for i in range(1, 5)]


def burst_prompts() -> list[str]:
    return [f"Write a long article about {t}.\n\n" for t in TOPICS[:BURST]]


def bench_api(base_url: str = "http://127.0.0.1:8080/v1", model: str = "/models") -> dict:
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    def stream(prompt: str, max_tokens: int) -> tuple[float, float, int, int]:
        body = {"model": model, "prompt": prompt, "max_tokens": max_tokens,
                "temperature": 0, "repetition_penalty": 1.0, "ignore_eos": True, "stream": True,
                "stream_options": {"include_usage": True}}
        req = urllib.request.Request(
            f"{base_url}/completions", json.dumps(body).encode(),
            {"Content-Type": "application/json"})
        start = time.perf_counter()
        first = last = start
        usage = {}
        with urllib.request.urlopen(req) as resp:
            for line in resp:
                if not line.startswith(b"data: {"):
                    continue
                chunk = json.loads(line[6:])
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if chunk.get("choices"):
                    last = time.perf_counter()
                    if first == start:
                        first = last
        return first - start, last - first, usage["prompt_tokens"], usage["completion_tokens"]

    stream(DECODE_PROMPT, 8)
    prefill = []
    for nonce in range(3):
        ttft, _, n_in, _ = stream(long_prompt(nonce), 2)
        prefill.append(n_in / ttft)
    decode = []
    for _ in range(3):
        _, span, _, n_out = stream(DECODE_PROMPT, DECODE_TOKENS)
        decode.append((n_out - 1) / span)
    start = time.perf_counter()
    with ThreadPoolExecutor(BURST) as ex:
        outs = list(ex.map(lambda p: stream(p, BURST_TOKENS), burst_prompts()))
    burst = sum(o[3] for o in outs) / (time.perf_counter() - start)
    context, *questions = followups(100)
    stream(context, 2)
    repeat = [stream(q, 2)[0] * 1000 for q in questions]
    return {"prompt_tokens": n_in, "prefill": statistics.median(prefill),
            "decode": statistics.median(decode), "burst": burst,
            "repeat_ttft_ms": statistics.median(repeat)}


def bench_genai(model_dir: str, threads: int, prefix_caching: bool, mtp: int) -> dict:
    import openvino_genai as ov_genai

    def config(max_tokens: int):
        cfg = ov_genai.GenerationConfig()
        cfg.max_new_tokens = max_tokens
        cfg.do_sample = False
        cfg.ignore_eos = True
        cfg.apply_chat_template = False
        if mtp:
            cfg.num_assistant_tokens = mtp
            cfg.assistant_confidence_threshold = 0.0
        return cfg

    sched = ov_genai.SchedulerConfig()
    sched.cache_size = 4
    sched.max_num_batched_tokens = 2048
    sched.enable_prefix_caching = prefix_caching
    props = {"INFERENCE_NUM_THREADS": threads}
    if mtp:
        # The export's openvino_mtp_model.xml, as GenAI's VLM samples load it.
        props["draft_model"] = ov_genai.draft_model(model_dir, "CPU")
    pipe = ov_genai.ContinuousBatchingPipeline(model_dir, sched, "CPU", props)
    # A VLM export has no openvino_model.xml and takes an image list per prompt.
    vlm = not os.path.exists(os.path.join(model_dir, "openvino_model.xml"))

    def generate(prompts: list[str], max_tokens: int):
        cfgs = [config(max_tokens)] * len(prompts)
        if vlm:
            return pipe.generate(prompts, images=[[]] * len(prompts), generation_config=cfgs)
        return pipe.generate(prompts, cfgs)

    generate([DECODE_PROMPT], 8)
    prefill = []
    for nonce in range(3):
        m = generate([long_prompt(nonce)], 2)[0].perf_metrics
        n_in = m.get_num_input_tokens()
        prefill.append(n_in / m.get_ttft().mean * 1000)
    decode = []
    for _ in range(3):
        m = generate([DECODE_PROMPT], DECODE_TOKENS)[0].perf_metrics
        decode.append(1000 / m.get_tpot().mean)
    start = time.perf_counter()
    outs = generate(burst_prompts(), BURST_TOKENS)
    # perf_metrics of a batched call count the whole batch in every result.
    burst = len(outs) * BURST_TOKENS / (time.perf_counter() - start)
    context, *questions = followups(100)
    generate([context], 2)
    repeat = [generate([q], 2)[0].perf_metrics.get_ttft().mean for q in questions]
    return {"prompt_tokens": n_in, "prefill": statistics.median(prefill),
            "decode": statistics.median(decode), "burst": burst,
            "repeat_ttft_ms": statistics.median(repeat)}


if __name__ == "__main__":
    if sys.argv[1] == "api":
        result = bench_api(*sys.argv[2:4])
    else:
        result = bench_genai(sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1",
                             int(sys.argv[5]) if len(sys.argv) > 5 else 0)
    print(json.dumps({k: round(v, 1) for k, v in result.items()}))
