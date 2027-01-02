# Checks the runner's model-free logic against brute-force references: the
# grammar bitmask row mapping, embedding runs, Hybrid-PA dependency waves and
# draft verification (greedy, and speculative sampling reproducing the target
# distribution), the fast sampler's seeded draws and the 4-bit lm_head. Run inside the image with the source mounted; smoke-test.sh
# does so.
import sys
from types import SimpleNamespace as NS

import numpy as np
import openvino as ov
import torch

from vllm_openvino.worker_v1.openvino_worker_v1 import checkpoint_multiplier
from vllm_openvino.model_executor.model_loader.openvino import requantize_lm_head_int4
from vllm_openvino.sampler import draw_token
from vllm_openvino.worker_v1.openvino_model_runner_v1 import (
    OpenVINOModelRunnerV1 as Runner, apply_grammar_bitmask, fill_ngram_history)

rng = np.random.default_rng(0)
failures = []


def check(name: str, ok: bool) -> None:
    print(f"  {name}: {'OK' if ok else 'FAIL'}")
    if not ok:
        failures.append(name)


def bitmask_case(vocab, words, req_ids, spec, masked_ids, stride):
    logits = torch.zeros(sum(1 + len(spec.get(r, ())) for r in req_ids), vocab)
    bitmask = rng.integers(-2**31, 2**31, (len(masked_ids) * stride, words),
                           dtype=np.int64).astype(np.int32)
    expected = torch.zeros_like(logits)
    row = 0
    for req_id in req_ids:
        rows = 1 + len(spec.get(req_id, ()))
        if req_id in masked_ids:
            base = masked_ids.index(req_id) * stride
            for r in range(rows):
                for v in range(min(vocab, words * 32)):
                    if not (int(bitmask[base + r, v // 32]) >> (v % 32)) & 1:
                        expected[row + r, v] = -float("inf")
        row += rows
    apply_grammar_bitmask(logits, req_ids, spec, NS(
        structured_output_request_ids=masked_ids, grammar_bitmask=bitmask))
    return torch.equal(logits, expected)


check("grammar bitmask, drafts and unmasked requests", bitmask_case(
    70, 3, ["a", "b", "c"], {"b": [1, 2], "c": [3]}, ["c", "a", "gone"], 3))
check("grammar bitmask, vocabulary wider than the bitmask", bitmask_case(
    100, 3, ["a", "b"], {"a": [5]}, ["b", "a"], 2))
check("grammar bitmask, every row masked", bitmask_case(
    64, 2, ["a", "b"], {}, ["a", "b"], 1))


def embed_runs_case(offset, is_embed, lo, hi):
    pos = NS(offset=offset, is_embed=None, embeds_cumsum=None)
    if is_embed is not None:
        pos.is_embed = torch.tensor(is_embed)
        # A list, as vLLM's PlaceholderRange.embeds_cumsum.
        pos.embeds_cumsum = pos.is_embed.cumsum(0).tolist()
        expected = [(offset + i, pos.embeds_cumsum[i] - 1)
                    for i, flag in enumerate(is_embed)
                    if flag and lo <= offset + i < hi]
    else:
        expected = [(t, t - offset) for t in range(lo, hi)]
    got = [(t, embed + t - start)
           for start, end, embed in Runner._embed_runs(pos, lo, hi)
           for t in range(start, end)]
    return got == expected


mask = [False, True, True, False, True, False, False, True, True, True]
check("embed runs", all(
    embed_runs_case(7, mask, lo, hi)
    for lo in range(7, 17) for hi in range(lo + 1, 18))
    and embed_runs_case(7, None, 9, 14))


def waves_case(interval, reqs):
    """reqs: {req_id: (num_computed, num_scheduled, blocks)}"""
    ids = list(reqs)
    stub = NS(
        _la_interval=interval,
        input_batch=NS(
            req_ids=ids, req_id_to_index={r: i for i, r in enumerate(ids)},
            num_computed_tokens_cpu=np.array([reqs[r][0] for r in ids])),
        requests={r: NS(block_ids=(reqs[r][2], )) for r in ids})
    return Runner._la_dependency_waves(stub, NS(
        num_scheduled_tokens={r: reqs[r][1] for r in ids}))


check("waves, independent requests", waves_case(4, {
    "a": (0, 8, [10, 11]), "c": (4, 4, [20, 21])}) is None)
# b hits the blocks a fills in this step; d hits the block b fills.
check("waves, chained same-step prefix hits", waves_case(4, {
    "a": (0, 8, [10, 11]), "b": (8, 2, [10, 11, 12]),
    "c": (4, 4, [20, 21]), "d": (12, 1, [10, 11, 12, 13])})
    == [["a", "c"], ["b"], ["d"]])


def verify_stub(greedy=()):
    return NS(
        _draft_probs={},
        input_batch=NS(
            req_ids=["a", "b", "c"], greedy_reqs=set(greedy),
            sampling_metadata=NS(
                generators={1: torch.Generator().manual_seed(0)})),
        model=NS(
            sampler=NS(random_probs=lambda logits, md, rows:
                       logits.softmax(-1)),
            sample=lambda logits, sampling_metadata: NS(
                sampled_token_ids=logits.argmax(-1), logprobs_tensors=None)))


# Rows: a (no drafts), b (drafts [3, 1]: first accepted, second rejected), c.
logits = torch.zeros(5, 6)
for row, token in enumerate([2, 3, 4, 0, 5]):
    logits[row, token] = 1.0
stub = verify_stub(greedy={"a", "b", "c"})
sampled, _ = Runner._sample_with_drafts(stub, logits, {"b": [3, 1]})
check("greedy draft verification", sampled == [2, [3, 4], 5])


def sampled_first_token_error(q, num_trials=20000):
    """Largest deviation of the emitted first/second token frequencies from
    the target p when the draft is drawn from q (one-hot if q is None)."""
    stub = verify_stub()
    stub._verify_sampled_drafts = lambda *args: Runner._verify_sampled_drafts(
        stub, *args)
    generator = torch.Generator().manual_seed(1)
    logits = torch.randn(2, 6, generator=generator)
    p = logits.softmax(-1)
    first, second, accepted = torch.zeros(6), torch.zeros(6), 0
    for _ in range(num_trials):
        draft = 2 if q is None else draw_token(q, generator)
        out = stub._verify_sampled_drafts(
            logits, [draft], 1, None if q is None else [q])
        first[out[0]] += 1
        if len(out) == 2:
            second[out[1]] += 1
            accepted += 1
    return max(float((first / num_trials - p[0]).abs().max()),
               float((second / accepted - p[1]).abs().max()))


check("speculative sampling follows p, one-hot draft",
      sampled_first_token_error(None) < 0.02)
# q covers a shorter draft vocabulary than p, as the MTP draft lm_head does.
check("speculative sampling follows p, sampled draft",
      sampled_first_token_error(torch.tensor([0.5, 0.1, 0.3, 0.1])) < 0.02)

def fast_sampler_mismatches(k, p, ties):
    """Seeded tokens that differ between FAST_SAMPLER=1 and 0."""
    from vllm_openvino.sampler import OpenVINOSampler, SamplingMetadata
    batch, vocab = 24, 8192
    generator = torch.Generator().manual_seed(2)
    logits = torch.randn(batch, vocab, generator=generator) * 3
    if ties:  # at the top-k boundary, as from low-precision lm_heads
        logits = (logits * 2).round() / 2
    temp = torch.full((batch, ), 0.7)
    temp[::5] = 0.0
    k = None if k is None else torch.randint(
        1, 60, (batch, ), generator=generator, dtype=torch.int32)
    if p is not None:
        p = torch.rand(batch, generator=generator) * 0.85 + 0.1
    tokens = []
    for fast in (True, False):
        sampler = OpenVINOSampler()
        sampler.fast = fast
        tokens.append(sampler(logits.clone(), SamplingMetadata(
            temperature=temp, all_greedy=False, all_random=False, top_p=p,
            top_k=k, generators={i: torch.Generator().manual_seed(i)
                                 for i in range(batch)},
            max_num_logprobs=None, no_penalties=True, prompt_token_ids=None,
            frequency_penalties=torch.zeros(batch),
            presence_penalties=torch.zeros(batch),
            repetition_penalties=torch.ones(batch),
            output_token_ids=[[] for _ in range(batch)],
            allowed_token_ids_mask=None, bad_words_token_ids={},
            logit_bias={}, min_tokens={}, min_p=None)).sampled_token_ids)
    return int((tokens[0] != tokens[1]).sum())


check("fast sampler draws, top-k/top-p", all(
    fast_sampler_mismatches(k, p, ties) == 0
    for k, p in ((True, True), (True, None), (None, True))
    for ties in (False, True) if not (k is None and ties)))

def fast_penalties_equal(presence, frequency, repetition):
    """Penalized logits bit-identical between FAST_SAMPLER=1 and 0."""
    from vllm_openvino.sampler import OpenVINOSampler, SamplingMetadata
    batch, vocab = 6, 4096
    generator = torch.Generator().manual_seed(3)
    logits = torch.randn(batch, vocab, generator=generator) * 3
    logits[0, :8] = float("-inf")
    prompt = torch.randint(0, vocab, (batch, 40), generator=generator)
    prompt[1, 20:] = vocab  # padding
    outputs = [torch.randint(0, 64, (n, ), generator=generator).tolist()
               for n in (30, 0, 5, 50, 1, 12)]
    outputs[2].append(-1)  # async scheduling placeholder
    outputs[0] += list(range(8))  # repeated -inf tokens

    def rows(values):
        t = torch.tensor(values, dtype=torch.float32)
        return t.repeat(batch // len(t))

    md = SamplingMetadata(
        temperature=None, all_greedy=True, all_random=False, top_p=None,
        top_k=None, generators={}, max_num_logprobs=None, no_penalties=False,
        prompt_token_ids=prompt, frequency_penalties=rows(frequency),
        presence_penalties=rows(presence),
        repetition_penalties=rows(repetition), output_token_ids=outputs,
        allowed_token_ids_mask=None, bad_words_token_ids={}, logit_bias={},
        min_tokens={}, min_p=None)
    out = []
    for fast in (True, False):
        sampler = OpenVINOSampler()
        sampler.fast = fast
        out.append(sampler._apply_penalties(logits.clone(), md))
    return torch.equal(out[0], out[1])


check("fast sampler penalties", all(
    fast_penalties_equal(*case) for case in (
        ([0.0], [0.0], [1.3]),
        ([1.5], [0.0], [1.0]),
        ([0.0], [0.37], [1.0]),
        ([0.3, -0.7], [0.11, -0.4], [1.05, 1.0]),
        ([1.5, 0.0, 0.0], [0.0, 0.0, 0.2], [1.0, 1.2, 1.0]),
    )))



def ngram_history_case(splits, pad=7):
    """Chunked rows against the whole-sequence definition."""
    tokens = rng.integers(100, 200, size=splits[-1])
    padded = np.concatenate([[pad, pad], tokens])
    want = np.stack([padded[:-2], padded[1:-1]], axis=1)
    got = np.empty_like(want)
    for lo, hi in zip((0, ) + splits, splits):
        fill_ngram_history(got[lo:hi], tokens, lo, pad)
    return np.array_equal(got, want)


check("ngram history across chunk splits", all(
    ngram_history_case(splits) for splits in (
        (1, ), (9, ), (1, 2, 3, 9), (2, 9), (5, 6, 7), (8, 9))))


def int4_lm_head_error(vocab=5000, hidden=128):
    """Relative error of the 4-bit rows of an 8-bit lm_head, read back through
    the graph, so a wrong nibble, group or row order shows. Row 7 is zero."""
    weight = rng.integers(0, 256, (vocab, hidden), dtype=np.uint8)
    zero_point = np.full((vocab, 1), 128, np.uint8)
    weight[7] = 128
    scale = rng.uniform(0.001, 0.002, (vocab, 1)).astype(np.float16)
    ops = ov.opset8
    dequantized = ops.convert(ops.multiply(ops.subtract(
        ops.convert(ov.op.Constant(weight), ov.Type.f16),
        ops.convert(ov.op.Constant(zero_point), ov.Type.f16)),
        ov.op.Constant(scale)), ov.Type.f32)
    states = ov.op.Parameter(ov.Type.f32, ov.PartialShape([-1, hidden]))
    model = ov.Model([ops.matmul(states, dequantized, False, True)], [states])
    core = ov.Core()
    config = {"INFERENCE_PRECISION_HINT": "f32",
              "DYNAMIC_QUANTIZATION_GROUP_SIZE": "0"}
    identity = np.eye(hidden, dtype=np.float32)
    before = core.compile_model(model, "CPU", config)([identity])[0].copy()
    assert requantize_lm_head_int4(model, core)
    after = core.compile_model(model, "CPU", config)([identity])[0]
    if after[:, 7].any():
        return float("inf")
    return np.linalg.norm(after - before) / np.linalg.norm(before)


# 16 levels over uniform weights leave 1 / 16 of their RMS, 6.3%.
check("4-bit lm_head", int4_lm_head_error() < 0.09)

# LFM2.5-8B-A1B and Qwen3.5-0.8B: bytes of a checkpoint and a KV block.
LFM, QWEN = (221184, 233472), (10321920, 224256)
check("checkpoint interval follows the pool", [
    checkpoint_multiplier(*LFM, 7 << 30, 128000 / 32),
    checkpoint_multiplier(*LFM, 2 << 30, 128000 / 32),
    checkpoint_multiplier(*QWEN, 9 << 30, 8192 / 32),
    checkpoint_multiplier(*QWEN, 9 << 30, 262144 / 32)] == [2, 8, 4, 8])


print("FAIL: " + ", ".join(failures) if failures else "logic checks passed")
sys.exit(1 if failures else 0)
