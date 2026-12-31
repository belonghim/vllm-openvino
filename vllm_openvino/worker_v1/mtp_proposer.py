# SPDX-License-Identifier: Apache-2.0
"""Multi-token prediction drafter for IRs that ship `openvino_mtp_model.xml`
(Qwen3.5/3.6 exports), following OpenVINO GenAI's MTP strategy.

The MTP layer at position i reads the main model's lm_head input h_i and the
embedding of token i+1 (the main step's own input embedding when token i+1
was in it, so image positions keep their image embedding), and its logits
predict token i+2. Its KV cache is one
more layer on the request's block table. Each step it first catches up on the
positions the main model just committed (prefill chunks included), which
yields the first draft from the last position; every further draft feeds the
MTP layer's own hidden state and the previous draft one position later.
Those chained positions hold draft-only KV that the next catch-up overwrites.
"""
import numpy as np
import openvino as ov
import torch
from vllm.config import VllmConfig

from vllm_openvino.sampler import draw_token


# Steps without drafts whose hidden states are held before the MTP layer
# catches up on them in one infer.
HOLD_STEPS = 16


class MtpProposer:

    def __init__(self, vllm_config: VllmConfig, model) -> None:
        self.max_model_len = vllm_config.model_config.max_model_len
        self.model = model
        self._max_ctx = np.zeros((), dtype=np.int32)
        self._max_ctx_ov = ov.Tensor(self._max_ctx, shared_memory=True)
        compiled = model.ov_mtp_compiled
        # Qwen4 chains its drafts on the hyper-connection streams
        # (next_hidden_states), not on the lm_head input.
        self._chain_hidden = next(
            (name for out in compiled.outputs for name in out.get_names()
             if name == "next_hidden_states"), "last_hidden_state")
        # M-RoPE MTP heads (Qwen4) take [4, n] positions; the runner sets
        # mrope_rows(batch_row, start, n) -> rows 1-3 for them.
        self._mrope = compiled.input("position_ids").get_partial_shape().rank.get_length() == 2
        self.mrope_rows = None
        # The runner's live requests; held rows of others are dropped.
        self.requests: dict = {}
        # req_id -> (position of the first held row, hidden states)
        self._held: dict[str, tuple[int, list[np.ndarray]]] = {}

    def _hold(self, catch_up: list[int], spans: list[tuple],
              hidden: np.ndarray) -> list[int]:
        """A step without drafts: decoding requests only keep their hidden
        state. Returns the spans to catch up on now, all of them once a
        request holds HOLD_STEPS rows."""
        self._held = {r: h for r, h in self._held.items() if r in self.requests}
        now = []
        for i in catch_up:
            _, past, num_new, row, emitted, _, req_id = spans[i]
            if num_new != 1 or not emitted:
                now.append(i)
                continue
            start, rows = self._held.get(req_id, (past, []))
            if start + len(rows) != past:  # preempted and resumed
                start, rows = past, []
            rows.append(hidden[row].copy())
            self._held[req_id] = (start, rows)
            if len(rows) >= HOLD_STEPS:
                return catch_up
        return now

    def propose(
        self,
        k: int,
        spans: list[tuple[int, int, int, int, bool, list[int], str]],
        token_ids_cpu: np.ndarray,
        kv_caches: list[tuple[ov.Tensor, ov.Tensor]],
        block_size: int,
        sampling_metadata,
        random_rows: set[int],
        index_caches: list[tuple[str, ov.Tensor]] | None = None,
    ) -> tuple[list[list[int]], list[list[torch.Tensor]]]:
        """k: drafts per request, 0 to only catch up (vLLM's
        num_speculative_tokens_per_batch_size varies it by batch size; the
        MTP cache must not miss positions a later draft reads).
        spans: per drafting request (InputBatch row, positions committed
        before this step, positions committed in this step, row of its first
        token in the main model's output, whether it emitted a token, block
        ids, request id). Returns the drafts of each span and, for spans whose row is in
        random_rows, the distribution each draft was drawn from."""
        drafts: list[list[int]] = [[] for _ in spans]
        draft_probs: list[list[torch.Tensor]] = [[] for _ in spans]
        catch_up = [i for i, span in enumerate(spans) if span[2]]
        hidden = self.model.last_hidden_states
        if not k:
            catch_up = self._hold(catch_up, spans, hidden)
        if not catch_up:
            return drafts, draft_probs
        # Held rows go first; this step's own may be among them.
        starts, held = [], []
        for i in catch_up:
            past = spans[i][1]
            start, rows = self._held.pop(spans[i][6], (past, []))
            if not start <= past <= start + len(rows):
                start = past
            starts.append(start)
            held.append(rows[:past - start])
        kv_cache = kv_caches[-1]  # the MTP layer's follows the main layers'
        # Copied first: the main embeddings may alias the embedding model's
        # output buffer, which the next embedding infer overwrites.
        main_embeds = [
            self.model.last_inputs_embeds[start + 1:start + num_new].copy()
            for _, _, num_new, start, *_ in (spans[i] for i in catch_up)]
        # Generated tokens: those after held rows and this step's last one.
        tokens = []
        for start, i in zip(starts, catch_up):
            row, past, num_new, *_ = spans[i]
            tokens += [*token_ids_cpu[row, start + 1:past + 1],
                       token_ids_cpu[row, past + num_new]]
        token_embeds = self._embed(tokens)
        embeds, pos = [], 0
        for part, rows in zip(main_embeds, held):
            end = pos + len(rows)
            embeds += [token_embeds[pos:end], part, token_embeds[end:end + 1]]
            pos = end + 1
        logits, hidden_rows = self._infer(
            hidden=np.concatenate([part for i, rows in zip(catch_up, held)
                                   for part in (*(r[None] for r in rows),
                                                hidden[spans[i][3]:spans[i][3] + spans[i][2]])]),
            embeds=np.concatenate(embeds),
            past_lens=starts,
            num_new=[spans[i][1] + spans[i][2] - start
                     for i, start in zip(catch_up, starts)],
            block_tables=[spans[i][5] for i in catch_up],
            kv_cache=kv_cache,
            batch_rows=[spans[i][0] for i in catch_up],
            index_caches=index_caches,
        )
        if not k:
            return drafts, draft_probs

        # (span, next position, row in the last MTP output) of requests that
        # emitted a token; partial prefill chunks only catch up.
        chain = []
        tokens, probs = self._next_tokens(
            logits, [spans[i][0] for i in catch_up], sampling_metadata,
            random_rows)
        for out_row, i in enumerate(catch_up):
            if spans[i][4]:
                drafts[i] = [tokens[out_row]]
                if probs[out_row] is not None:
                    draft_probs[i] = [probs[out_row]]
                chain.append((i, spans[i][1] + spans[i][2], out_row))
        for _ in range(k - 1):
            # The scheduler reserves blocks for k lookahead tokens.
            chain = [(i, pos, row) for i, pos, row in chain
                     if pos < min(len(spans[i][5]) * block_size,
                                  self.max_model_len - 1)]
            if not chain:
                break
            logits, hidden_rows = self._infer(
                hidden=hidden_rows[[row for *_, row in chain]],
                embeds=self._embed([drafts[i][-1] for i, *_ in chain]),
                past_lens=[pos for _, pos, _ in chain],
                num_new=[1] * len(chain),
                block_tables=[spans[i][5] for i, *_ in chain],
                kv_cache=kv_cache,
                batch_rows=[spans[i][0] for i, *_ in chain],
                index_caches=index_caches,
            )
            tokens, probs = self._next_tokens(
                logits, [spans[i][0] for i, *_ in chain], sampling_metadata,
                random_rows)
            for out_row, (token, q) in enumerate(zip(tokens, probs)):
                i, pos, _ = chain[out_row]
                drafts[i].append(token)
                if q is not None:
                    draft_probs[i].append(q)
                chain[out_row] = (i, pos + 1, out_row)
        return drafts, draft_probs

    def _next_tokens(self, logits: np.ndarray, batch_rows: list[int],
                     sampling_metadata, random_rows: set[int],
                     ) -> tuple[list[int], list[torch.Tensor | None]]:
        """Greedy requests draft the argmax; random requests draw from the
        distribution the target sampler applies to these logits, so the
        target can verify the draft against it. Draft logits of a reduced
        vocabulary map back to token ids through ``mtp_draft_ids``, and q
        is spread over token ids."""
        tokens = torch.from_numpy(logits.argmax(-1))
        logits = torch.from_numpy(logits)
        probs: list[torch.Tensor | None] = [None] * len(tokens)
        sel = [n for n, row in enumerate(batch_rows) if row in random_rows]
        if sel:
            q = self.model.sampler.random_probs(
                logits[sel], sampling_metadata,
                torch.tensor([batch_rows[n] for n in sel]))
            for m, n in enumerate(sel):
                probs[n] = q[m]
                tokens[n] = draw_token(
                    q[m], sampling_metadata.generators.get(batch_rows[n]))
        ids = self.model.mtp_draft_ids
        if ids is not None:
            tokens = ids[tokens]
            probs = [None if q is None else
                     q.new_zeros(int(ids[-1]) + 1).index_copy_(0, ids, q)
                     for q in probs]
        return tokens.tolist(), probs

    def _embed(self, token_ids: list[int]) -> np.ndarray:
        return self.model._prepare_embeddings(
            torch.tensor(token_ids, dtype=torch.int64))

    def _infer(self, hidden: np.ndarray, embeds: np.ndarray,
               past_lens: list[int], num_new: list[int],
               block_tables: list[list[int]],
               kv_cache: tuple[ov.Tensor, ov.Tensor],
               batch_rows: list[int],
               index_caches: list[tuple[str, ov.Tensor]] | None = None,
               ) -> tuple[np.ndarray, np.ndarray]:
        """One MTP step over several requests; returns the logits of each
        request's last position and the MTP hidden states of those rows."""
        ends = np.cumsum(num_new)
        subsequence_begins = np.concatenate(([0], ends)).astype(np.int32)
        positions = np.concatenate([
            np.arange(past, past + n) for past, n in zip(past_lens, num_new)])
        if self._mrope:
            positions = np.concatenate([positions[None], np.concatenate([
                self.mrope_rows(row, past, n)
                for row, past, n in zip(batch_rows, past_lens, num_new)],
                axis=1)])
        block_counts = [len(blocks) for blocks in block_tables]
        self._max_ctx[()] = max(p + n for p, n in zip(past_lens, num_new))
        request = self.model.mtp_request
        request.infer({
            "hidden_states": np.ascontiguousarray(hidden, dtype=np.float32),
            "inputs_embeds": embeds,
            "position_ids": positions.astype(np.int64),
            "max_context_len": self._max_ctx_ov,
            "past_lens": np.asarray(past_lens, dtype=np.int32),
            "subsequence_begins": subsequence_begins,
            "block_indices_begins": np.concatenate(
                ([0], np.cumsum(block_counts))).astype(np.int32),
            "block_indices": np.concatenate(block_tables).astype(np.int32),
            "sampled_tokens_indices": (ends - 1).astype(np.int64),
            "key_cache.0": kv_cache[0],
            "value_cache.0": kv_cache[1],
            **dict(index_caches or []),
        }, share_outputs=True)
        logits = request.get_tensor("logits").data
        mtp_hidden = request.get_tensor(self._chain_hidden).data
        return (logits.reshape(len(num_new), -1),
                mtp_hidden[ends - 1])


class SharedKVMtpProposer(MtpProposer):
    """Gemma-4 MTP: the drafter is a separate assistant model without a KV
    cache. Its layers only project queries and read the main model's cache
    under the request's own block table, so it has nothing to catch up on
    and prefix hits, chunked prefill and preemption need no handling. Every
    draft of a step is queried at the position of the last sampled token,
    whose KV the main model has not computed yet: the first from its
    embedding and the lm_head input it was sampled from, each further one
    from the previous draft and the drafter's own hidden state."""

    def propose(
        self,
        k: int,
        spans: list[tuple[int, int, int, int, bool, list[int], str]],
        token_ids_cpu: np.ndarray,
        kv_caches: list[tuple[ov.Tensor, ov.Tensor]],
        block_size: int,
        sampling_metadata,
        random_rows: set[int],
        index_caches: list[tuple[str, ov.Tensor]] | None = None,
    ) -> tuple[list[list[int]], list[list[torch.Tensor]]]:
        drafts: list[list[int]] = [[] for _ in spans]
        draft_probs: list[list[torch.Tensor]] = [[] for _ in spans]
        # (span, position of its last token)
        active = [(i, past + num_new)
                  for i, (_, past, num_new, _, emitted, *_) in enumerate(spans)
                  if emitted]
        if not (k and active):
            return drafts, draft_probs
        request = self.model.mtp_request
        for name, layer in self.model.mtp_shared_kv.items():
            request.set_tensor(
                name, kv_caches[layer][name.startswith("value_cache.")])
        tokens = [token_ids_cpu[spans[i][0], pos] for i, pos in active]
        hidden = self.model.last_hidden_states[  # [tokens, 1, hidden]
            [spans[i][3] + spans[i][2] - 1 for i, _ in active]
        ].reshape(len(active), -1)
        for step in range(k):
            logits, hidden = self._infer_shared(
                hidden, self._embed(tokens), [pos for _, pos in active],
                [spans[i][5][:-(-pos // block_size)] for i, pos in active])
            tokens, probs = self._next_tokens(
                logits, [spans[i][0] for i, _ in active], sampling_metadata,
                random_rows)
            for (i, _), token, q in zip(active, tokens, probs):
                drafts[i].append(token)
                if q is not None:
                    draft_probs[i].append(q)
            # The next draft would sit at pos + step + 2.
            keep = [n for n, (_, pos) in enumerate(active)
                    if pos + step + 2 < self.max_model_len]
            if not keep:
                break
            active = [active[n] for n in keep]
            tokens = [tokens[n] for n in keep]
            hidden = hidden[keep]
        return drafts, draft_probs

    def _infer_shared(self, hidden: np.ndarray, embeds: np.ndarray,
                      positions: list[int], block_tables: list[list[int]],
                      ) -> tuple[np.ndarray, np.ndarray]:
        """Logits and hidden state of one query per request."""
        n = len(positions)
        self._max_ctx[()] = max(positions)
        request = self.model.mtp_request
        request.infer({
            "inputs_embeds": np.concatenate(
                [embeds, hidden], axis=1, dtype=np.float32),
            "position_ids": np.asarray(positions, dtype=np.int64),
            "max_context_len": self._max_ctx_ov,
            # Computed tokens; the transformed drafter counts the last of
            # them as its one new token.
            "past_lens": np.asarray(positions, dtype=np.int32),
            "subsequence_begins": np.arange(n + 1, dtype=np.int32),
            "block_indices_begins": np.cumsum(
                [0] + [len(blocks) for blocks in block_tables], dtype=np.int32),
            "block_indices": np.concatenate(block_tables).astype(np.int32),
        }, share_outputs=True)
        return (request.get_tensor("logits").data.reshape(n, -1),
                request.get_tensor("last_hidden_state").data.reshape(n, -1))
