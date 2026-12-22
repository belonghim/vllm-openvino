# SPDX-License-Identifier: Apache-2.0
"""CPU sampler for the OpenVINO runner.

Follows vLLM 0.32's V1 `Sampler` with `raw_logprobs` and its builtin logits
processors step for step (logprobs from the unprocessed logits, allowed-token
mask, bad words, min_tokens, logit_bias, penalties, greedy/temperature, min_p,
top-k/top-p, random draw), so the plugin does not depend on the V1 sampler
that vLLM is removing with Model Runner V1.

At decode, sampling runs on the critical path of every step and, for small
models, costs as much as the OpenVINO inference itself. With
`VLLM_OPENVINO_FAST_SAMPLER=1` two routines whose upstream cost scales with
the full (batch, vocab) tensor use partial equivalents:

* top-p: upstream sorts the entire vocabulary. Top-k and the nucleus only
  ever keep a handful of tokens, so a partial `topk` over the candidates is
  enough, and the random draw runs over those candidates. Falls back to the
  full sort when the candidates cannot cover the nucleus or k is large.
* penalties: upstream builds dense (batch, vocab) bin-count and mask tensors
  every step. Repetition penalty only touches tokens that appeared in the
  prompt or output, and presence/frequency penalties only output tokens, so
  they are applied on those positions only.

The random draw matches vLLM's CPU path (`forward_cpu`): one seed per row,
taken from the request's `torch.Generator` when the request has a seed. The
C++ Gumbel kernel draws per-token noise over the whole vocabulary; a
categorical draw needs one uniform number per row: softmax -> cumsum ->
searchsorted(right=True) samples the same distribution. `right=True` returns
the first index whose cumulative mass is strictly greater than the draw, so
zero-probability (masked) tokens are never selected; the draw is scaled by
the row's own cumulative total, so float32 rounding cannot push it past the
last bucket.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from vllm.v1.outputs import LogprobsTensors, SamplerOutput

from vllm_openvino import envs

_SAMPLING_EPS = 1e-5
# Nucleus candidates when no top-k is set. Falls back to the full sort when
# the top candidates hold less than `p` of the probability mass.
_NUCLEUS_CANDIDATES = 1024
# Extra top-k candidates for tokens tied with the k-th value.
_TIE_CANDIDATES = 32


@dataclass
class SamplingMetadata:
    temperature: torch.Tensor | None
    all_greedy: bool
    all_random: bool
    top_p: torch.Tensor | None
    top_k: torch.Tensor | None
    # Only rows whose request has its own seed.
    generators: dict[int, torch.Generator]
    # None: no logprobs; 0: sampled token only.
    max_num_logprobs: int | None
    no_penalties: bool
    # Padded with vocab_size; set only when penalties apply.
    prompt_token_ids: torch.Tensor | None
    frequency_penalties: torch.Tensor
    presence_penalties: torch.Tensor
    repetition_penalties: torch.Tensor
    output_token_ids: list[list[int]]
    # True marks tokens to mask.
    allowed_token_ids_mask: torch.Tensor | None
    bad_words_token_ids: dict[int, list[list[int]]]
    logit_bias: dict[int, dict[int, float]]
    # row -> (min_tokens, live output token ids, stop token ids, structured)
    min_tokens: dict[int, tuple[int, list[int], set[int], bool]]
    min_p: torch.Tensor | None
    logprob_token_ids: dict[int, list[int]] | None = None
    # row -> reasoning end token forced by thinking_token_budget this step.
    thinking_force: dict[int, int] | None = None


class OpenVINOSampler:

    def __init__(self) -> None:
        self.fast = envs.VLLM_OPENVINO_FAST_SAMPLER

    def __call__(self, logits: torch.Tensor,
                 sampling_metadata: SamplingMetadata) -> SamplerOutput:
        md = sampling_metadata
        num_logprobs = md.max_num_logprobs
        raw_logprobs = None
        if num_logprobs is not None or md.logprob_token_ids:
            raw_logprobs = logits.log_softmax(dim=-1, dtype=torch.float32)

        logits = self._apply_logits_processors(logits.to(torch.float32), md)
        sampled = self._sample(logits, md).long()

        token_ids_logprobs = None
        if md.logprob_token_ids:
            token_ids_logprobs = _gather_specific_token_logprobs(
                raw_logprobs, md.logprob_token_ids, sampled)

        if token_ids_logprobs is not None:
            logprobs_tensors = token_ids_logprobs
        elif num_logprobs is None:
            logprobs_tensors = None
        elif num_logprobs == -1:
            logprobs_tensors = LogprobsTensors(torch.empty(0), raw_logprobs,
                                               torch.empty(0))
        else:
            logprobs_tensors = _gather_logprobs(raw_logprobs, num_logprobs,
                                                sampled)

        return SamplerOutput(
            sampled_token_ids=sampled.to(torch.int32).unsqueeze(-1),
            logprobs_tensors=logprobs_tensors,
        )

    def _apply_logits_processors(self, logits: torch.Tensor,
                                 md: SamplingMetadata) -> torch.Tensor:
        if md.allowed_token_ids_mask is not None:
            logits.masked_fill_(md.allowed_token_ids_mask, float("-inf"))
        if md.bad_words_token_ids:
            _apply_bad_words(logits, md.bad_words_token_ids,
                             md.output_token_ids)
        if md.min_tokens:
            _apply_min_tokens(logits, md.min_tokens)
        if md.logit_bias:
            _apply_logit_bias(logits, md.logit_bias)
        if not md.no_penalties:
            logits = self._apply_penalties(logits, md)
        # Last, as in Model Runner V2, so no other stage weakens the forced
        # end marker; temperature and top-k/top-p come after.
        if md.thinking_force:
            logits[list(md.thinking_force.keys()),
                   list(md.thinking_force.values())] = 1.0e9
        return logits

    def _sample(self, logits: torch.Tensor,
                md: SamplingMetadata) -> torch.Tensor:
        greedy = None
        if not md.all_random:
            # numpy's SIMD argmax beats torch's multithreaded one; same ties.
            greedy = torch.from_numpy(logits.numpy().argmax(-1))
            if md.all_greedy:
                return greedy

        temp = md.temperature
        if not md.all_random:
            temp = torch.where(temp < _SAMPLING_EPS, 1.0, temp)
        logits = logits.div_(temp.unsqueeze(dim=1))
        if md.min_p is not None:
            _apply_min_p(logits, md.min_p)
        cand = None
        # Without top-k, rows with p=1 draw from the whole vocabulary.
        if self.fast and (md.top_k is not None or
                          (md.top_p is not None
                           and not bool((md.top_p >= 1).any()))):
            cand = _top_k_top_p_candidates(logits, md.top_k, md.top_p)
        if cand is not None:
            # Token-id order keeps the cumulative sums, and so the token a
            # given draw selects, those of the full-vocabulary draw.
            vals, idx = cand
            idx, order = idx.sort(dim=-1)
            sampled = _random_sample(vals.gather(1, order), md.generators, idx)
        else:
            logits = self._apply_top_k_top_p(logits, md.top_k, md.top_p)
            sampled = _random_sample(logits, md.generators)
        if greedy is None:
            return sampled
        return torch.where(md.temperature < _SAMPLING_EPS, greedy, sampled,
                           out=greedy)

    def random_probs(self, logits: torch.Tensor, md: SamplingMetadata,
                     rows: torch.Tensor) -> torch.Tensor:
        """The distribution `_sample` draws batch row rows[i] from, for
        logits[i]. Logits narrower than the vocabulary (the MTP draft
        lm_head) clamp top-k to their width."""
        def pick(t):
            return None if t is None else t[rows]
        logits = logits.to(torch.float32).div(md.temperature[rows].unsqueeze(1))
        if md.min_p is not None:
            _apply_min_p(logits, md.min_p[rows])
        top_k = pick(md.top_k)
        if top_k is not None:
            top_k = top_k.clamp(max=logits.shape[1])
        return self._apply_top_k_top_p(logits, top_k,
                                       pick(md.top_p)).softmax(dim=-1)

    def _apply_top_k_top_p(self, logits: torch.Tensor, k: torch.Tensor | None,
                           p: torch.Tensor | None) -> torch.Tensor:
        if p is None:
            return logits if k is None else _apply_top_k_only(logits, k)
        if self.fast:
            out = _apply_top_k_top_p_partial(logits, k, p)
            if out is not None:
                return out
        return _apply_top_k_top_p_sort(logits, k, p)

    def _apply_penalties(self, logits: torch.Tensor,
                         md: SamplingMetadata) -> torch.Tensor:
        if self.fast:
            if bool((md.repetition_penalties != 1).any()):
                _apply_repetition_penalty_sparse(
                    logits, md.prompt_token_ids, md.repetition_penalties,
                    md.output_token_ids)
            if (bool((md.presence_penalties != 0).any())
                    or bool((md.frequency_penalties != 0).any())):
                _apply_output_penalties_sparse(logits, md.presence_penalties,
                                               md.frequency_penalties,
                                               md.output_token_ids)
            return logits
        return _apply_penalties_dense(logits, md.prompt_token_ids,
                                      md.presence_penalties,
                                      md.frequency_penalties,
                                      md.repetition_penalties,
                                      md.output_token_ids)


def draw_token(probs: torch.Tensor, generator: torch.Generator | None) -> int:
    """A token from unnormalized 1-D probabilities, never one of zero
    probability. torch.multinomial takes 4.3 ms on a 262k vocabulary, this
    0.3 ms."""
    cdf = probs.cumsum(0, dtype=torch.float64)
    u = torch.rand(1, dtype=torch.float64, generator=generator)
    return int(torch.searchsorted(cdf, u * cdf[-1], right=True))


def _random_sample(logits: torch.Tensor,
                   generators: dict[int, torch.Generator],
                   token_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Draws a column per row of `logits`; with `token_ids`, the columns are
    candidates and the token id at the drawn column is returned."""
    seeds = torch.randint(0, 2**31, (logits.shape[0], ), dtype=torch.long)
    for i, gen in generators.items():
        seeds[i] = torch.randint(0, 2**31, (1, ), generator=gen,
                                 dtype=torch.long).item()
    probs = logits.softmax(dim=-1, dtype=torch.float32)
    cdf = probs.cumsum(dim=-1)
    draw = torch.empty(cdf.shape[0], 1)
    generator = torch.Generator()
    for row, seed in enumerate(seeds.tolist()):
        draw[row] = torch.rand(1, generator=generator.manual_seed(seed))
    sampled = torch.searchsorted(cdf, draw * cdf[:, -1:], right=True).clamp_(
        max=cdf.shape[-1] - 1)
    if token_ids is not None:
        sampled = token_ids.gather(1, sampled)
    return sampled.view(-1)


def _apply_min_tokens(
        logits: torch.Tensor,
        min_tokens: dict[int, tuple[int, list[int], set[int], bool]]) -> None:
    rows, toks, restore_rows, restore_toks = [], [], [], []
    for row, (min_toks, output_ids, stop_ids, structured) in min_tokens.items():
        if len(output_ids) >= min_toks or not stop_ids:
            continue
        rows += [row] * len(stop_ids)
        toks += list(stop_ids)
        if structured:
            restore_rows += [row] * len(stop_ids)
            restore_toks += list(stop_ids)
    if not rows:
        return
    stop_logits = logits[restore_rows, restore_toks]
    logits[rows, toks] = float("-inf")
    if not restore_rows:
        return
    # A grammar that only allows stop tokens would leave the row all -inf;
    # keep its stop tokens then, as vLLM does.
    rows_t = torch.tensor(restore_rows)
    unique_rows, inverse = torch.unique_consecutive(rows_t, return_inverse=True)
    restore = (torch.isneginf(logits[unique_rows]).all(dim=-1)[inverse]
               & torch.isfinite(stop_logits))
    logits[rows_t[restore], torch.tensor(restore_toks)[restore]] = (
        stop_logits[restore])


def _apply_logit_bias(logits: torch.Tensor,
                      logit_bias: dict[int, dict[int, float]]) -> None:
    rows, toks, biases = [], [], []
    for row, bias in logit_bias.items():
        rows += [row] * len(bias)
        toks += bias.keys()
        biases += bias.values()
    logits[rows, toks] += torch.tensor(biases, dtype=torch.float32)


def _apply_min_p(logits: torch.Tensor, min_p: torch.Tensor) -> None:
    probs = logits.softmax(dim=-1)
    threshold = probs.amax(dim=-1, keepdim=True).mul_(min_p.unsqueeze(1))
    logits.masked_fill_(probs < threshold, -float("inf"))


def _apply_top_k_only(logits: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    no_top_k_mask = k == logits.shape[1]
    k = k.masked_fill(no_top_k_mask, 1)
    max_top_k = k.max()
    k_index = k.sub_(1).unsqueeze(1)
    top_k_mask = logits.topk(max_top_k, dim=1).values.gather(1, k_index.long())
    top_k_mask.masked_fill_(no_top_k_mask.unsqueeze(1), -float("inf"))
    return logits.masked_fill_(logits < top_k_mask, -float("inf"))


def _apply_top_k_top_p_sort(logits: torch.Tensor, k: torch.Tensor | None,
                            p: torch.Tensor) -> torch.Tensor:
    logits_sort, logits_idx = logits.sort(dim=-1, descending=False)
    if k is not None:
        top_k_mask = logits_sort.size(1) - k.to(torch.long)
        top_k_mask = logits_sort.gather(1, top_k_mask.unsqueeze(dim=1))
        logits_sort.masked_fill_(logits_sort < top_k_mask, -float("inf"))
    probs_sort = logits_sort.softmax(dim=-1)
    probs_sum = torch.cumsum(probs_sort, dim=-1, out=probs_sort)
    top_p_mask = probs_sum <= 1 - p.unsqueeze(dim=1)
    top_p_mask[:, -1] = False
    logits_sort.masked_fill_(top_p_mask, -float("inf"))
    return logits.scatter_(dim=-1, index=logits_idx, src=logits_sort)


def _top_k_top_p_candidates(
        logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """(values, token ids) of the top candidates, -inf where top-k/top-p drop
    them. Rows with p=1 and no top-k are left unfiltered over the candidates
    only. None when the full-vocabulary routines are needed."""
    vocab_size = logits.shape[1]
    num_cand = (min(int(k.max()), vocab_size) if k is not None
                else _NUCLEUS_CANDIDATES)
    if num_cand * 4 >= vocab_size:
        return None

    if k is None:
        vals, idx = logits.topk(num_cand, dim=-1)
        probs = (vals - logits.logsumexp(dim=-1, keepdim=True)).exp()
        if bool(((probs.sum(dim=-1) < p) & (p < 1)).any()):
            return None
    else:
        # The full routines keep every token tied with the k-th value; with
        # bf16 logits most steps have such ties.
        vals, idx = logits.topk(min(num_cand + _TIE_CANDIDATES, vocab_size),
                                dim=-1)
        kth = vals.gather(1, k.long()[:, None] - 1)
        if bool((vals[:, -1:] == kth).any()):
            return None
        vals.masked_fill_(vals < kth, -float("inf"))
        if p is None:
            return vals, idx
        probs = vals.softmax(dim=-1)

    # A token is dropped once the mass ranked above it already reaches p.
    above = probs.cumsum(dim=-1) - probs
    drop = (above >= p[:, None]) & (p < 1)[:, None]
    drop[:, 0] = False
    vals.masked_fill_(drop, -float("inf"))
    return vals, idx


def _apply_top_k_top_p_partial(logits: torch.Tensor, k: torch.Tensor | None,
                               p: torch.Tensor) -> torch.Tensor | None:
    cand = _top_k_top_p_candidates(logits, k, p)
    if cand is None:
        return None
    vals, idx = cand
    unfiltered = p >= 1
    # Without top-k, rows with p=1 keep the whole vocabulary.
    keep_rows = (logits.clone() if k is None and bool(unfiltered.any())
                 else None)
    out = logits.fill_(-float("inf")).scatter_(-1, idx, vals)
    if keep_rows is not None:
        out = torch.where(unfiltered[:, None], keep_rows, out)
    return out


def _pad_output_tokens(output_token_ids: list[list[int]],
                       pad: int) -> torch.Tensor:
    max_out = max((len(o) for o in output_token_ids), default=0)
    out = torch.full((len(output_token_ids), max_out), pad, dtype=torch.int64)
    for i, row in enumerate(output_token_ids):
        if row:
            out[i, :len(row)] = torch.tensor(row, dtype=torch.int64)
    return out


def _apply_repetition_penalty_sparse(
        logits: torch.Tensor, prompt_token_ids: torch.Tensor,
        repetition_penalties: torch.Tensor,
        output_token_ids: list[list[int]]) -> torch.Tensor:
    vocab_size = logits.shape[1]
    token_ids = torch.cat(
        [prompt_token_ids,
         _pad_output_tokens(output_token_ids, vocab_size)], dim=1)
    # Padding is vocab_size; async scheduling placeholders are -1.
    rows, cols = ((token_ids >= 0) & (token_ids < vocab_size)).nonzero(
        as_tuple=True)
    tokens = token_ids[rows, cols]
    vals = logits[rows, tokens]
    rep = repetition_penalties[rows]
    logits[rows, tokens] = torch.where(vals > 0, vals * (1.0 / rep),
                                       vals * rep)
    return logits


def _apply_output_penalties_sparse(logits: torch.Tensor,
                                   presence_penalties: torch.Tensor,
                                   frequency_penalties: torch.Tensor,
                                   output_token_ids: list[list[int]]) -> None:
    """Frequency and presence penalties at output token positions only, as
    vLLM's CPUPenalties fast path; subtracted in two steps like the dense
    path so the rounding matches."""
    vocab_size = logits.shape[1]
    tokens = _pad_output_tokens(output_token_ids, vocab_size)
    # Padding is vocab_size; async scheduling placeholders are -1.
    rows, cols = ((tokens >= 0) & (tokens < vocab_size)).nonzero(as_tuple=True)
    if rows.numel() == 0:
        return
    flat_ids, counts = torch.unique(rows * vocab_size + tokens[rows, cols],
                                    return_counts=True)
    count_rows = flat_ids // vocab_size
    flat = logits.view(-1)
    flat[flat_ids] -= frequency_penalties[count_rows] * counts
    flat[flat_ids] -= presence_penalties[count_rows]


def _token_bin_counts(tokens: torch.Tensor, vocab_size: int) -> torch.Tensor:
    bin_counts = torch.zeros((tokens.shape[0], vocab_size + 1),
                             dtype=torch.long)
    bin_counts.scatter_add_(1, tokens, torch.ones_like(tokens))
    return bin_counts[:, :vocab_size]


def _apply_penalties_dense(logits: torch.Tensor, prompt_token_ids: torch.Tensor,
                           presence_penalties: torch.Tensor,
                           frequency_penalties: torch.Tensor,
                           repetition_penalties: torch.Tensor,
                           output_token_ids: list[list[int]]) -> torch.Tensor:
    vocab_size = logits.shape[1]
    output_tokens = _pad_output_tokens(output_token_ids, vocab_size)
    output_tokens.masked_fill_(output_tokens == -1, vocab_size)
    prompt_mask = _token_bin_counts(prompt_token_ids, vocab_size) > 0
    output_bin_counts = _token_bin_counts(output_tokens, vocab_size)
    output_mask = output_bin_counts > 0

    penalties = torch.where(prompt_mask | output_mask,
                            repetition_penalties.unsqueeze(dim=1), 1.0)
    logits *= torch.where(logits > 0, 1.0 / penalties, penalties)
    logits -= frequency_penalties.unsqueeze(dim=1) * output_bin_counts
    logits -= presence_penalties.unsqueeze(dim=1) * output_mask
    return logits


def _apply_bad_words(logits: torch.Tensor,
                     bad_words_token_ids: dict[int, list[list[int]]],
                     past_tokens_ids: list[list[int]]) -> None:
    for i, bad_words_ids in bad_words_token_ids.items():
        past = past_tokens_ids[i]
        for bad_word_ids in bad_words_ids:
            if len(bad_word_ids) > len(past) + 1:
                continue
            prefix_length = len(bad_word_ids) - 1
            actual_prefix = past[-prefix_length:] if prefix_length > 0 else []
            if actual_prefix == bad_word_ids[:prefix_length]:
                logits[i, bad_word_ids[-1]] = float("-inf")


def _gather_logprobs(logprobs: torch.Tensor, num_logprobs: int,
                     token_ids: torch.Tensor) -> LogprobsTensors:
    topk_logprobs, topk_indices = torch.topk(logprobs, num_logprobs, dim=-1)
    token_ids = token_ids.unsqueeze(-1)
    token_logprobs = logprobs.gather(-1, token_ids)
    token_ranks = (logprobs >= token_logprobs).sum(-1)
    indices = torch.cat((token_ids, topk_indices), dim=1).to(torch.int32)
    return LogprobsTensors(indices,
                           torch.cat((token_logprobs, topk_logprobs), dim=1),
                           token_ranks)


def _gather_specific_token_logprobs(
        logprobs: torch.Tensor, logprob_token_ids: dict[int, list[int]],
        sampled: torch.Tensor) -> LogprobsTensors:
    batch_size = logprobs.shape[0]
    max_num_tokens = max(len(tids) for tids in logprob_token_ids.values())
    token_ids = torch.zeros(batch_size, max_num_tokens + 1, dtype=torch.int64)
    valid_mask = torch.zeros(batch_size, max_num_tokens + 1, dtype=torch.bool)
    valid_mask[:, 0] = True
    for req_idx, tids in logprob_token_ids.items():
        token_ids[req_idx, 1:len(tids) + 1] = torch.as_tensor(
            tids, dtype=torch.int64)
        valid_mask[req_idx, 1:len(tids) + 1] = True
    token_ids[:, 0] = sampled

    gathered = logprobs.gather(-1, token_ids).masked_fill(
        ~valid_mask, float("-inf"))
    sampled_logprobs = logprobs.gather(-1, sampled.unsqueeze(-1))
    token_ranks = (logprobs >= sampled_logprobs).sum(-1)
    return LogprobsTensors(
        logprob_token_ids=token_ids.to(torch.int32),
        logprobs=gathered,
        selected_token_ranks=token_ranks,
    )
