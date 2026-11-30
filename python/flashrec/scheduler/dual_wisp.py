"""Sequential dual-threshold width speculation for three-token catalog SIDs."""

from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from flashrec.core import BeamRequest, CascadeMeta, FinishReason, ForwardBatch
from flashrec.profiler import trace_range
from flashrec.search.expand import trie_candidate_width

if TYPE_CHECKING:
    from flashrec.scheduler.scheduler import FlashRecEngine


@dataclass
class _Frontier:
    tokens: torch.Tensor  # [rows, depth], absolute token IDs
    scores: torch.Tensor
    nodes: torch.Tensor
    parent_pages: torch.Tensor | None = None  # first-token KV for depth two

    def __len__(self) -> int:
        return self.scores.numel()

    def take(self, index: slice | torch.Tensor) -> _Frontier:
        pages = self.parent_pages
        return _Frontier(
            self.tokens[index],
            self.scores[index],
            self.nodes[index],
            None if pages is None else pages[index],
        )


@dataclass
class _Children:
    tokens: torch.Tensor
    scores: torch.Tensor
    pages: torch.Tensor

    def take(self, index: torch.Tensor) -> _Children:
        return _Children(self.tokens[index], self.scores[index], self.pages[index])


def _top(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    values, indices = scores.flatten().topk(min(k, scores.numel()))
    finite = torch.isfinite(values)
    return values[finite], indices[finite]


def _cutoff(scores: torch.Tensor, k: int) -> torch.Tensor:
    flat = scores.flatten()
    if flat.numel() < k:
        return flat.new_full((), -torch.inf)
    return flat.topk(k).values[-1]


class DualWiSPDecoder:
    """Score a narrow spine and batch the remaining work at each SID depth."""

    def __init__(self, engine: FlashRecEngine):
        self.engine = engine

    @torch.inference_mode()
    def try_decode(self, requests: list[BeamRequest]) -> bool:
        engine = self.engine
        requests = [
            req
            for req in requests
            if not req.finished
            and req.beam_width >= 2
            and req.temperature == 0.0
            and req.ignore_eos
            and engine.generation_token_limit(req.max_new_tokens) == 3
            and req.beam_list is not None
            and req.beam_list.cur_len == 1
            and req.beam_list.node_ids is not None
        ]
        if not requests:
            return False
        beam = requests[0].beam_width
        requests = [req for req in requests if req.beam_width == beam]
        k = min(engine.config.dual_wisp_top_k, beam)
        # The second-token rows need the first-token pages. Terminal pages can
        # be reused between forwards, so reserve at most a stock two-step wave.
        if engine.runner.kv_pool.available_size() < 2 * beam * len(requests):
            return False

        with trace_range(f"flashrec.dual_wisp reqs={len(requests)}"):
            owned: list[int] = []
            try:
                outputs = self._search(requests, beam, k, owned)
            finally:
                if owned:
                    engine.runner.free_tokens(owned)
        if outputs is None:
            return False
        finished = False
        for req, result in zip(requests, outputs):
            if result is None:
                continue
            tokens, scores = result
            beams = req.beam_list
            beams.token_ids = tokens
            beams.cum_logprobs = scores
            beams.last_tokens = tokens[:, -1]
            beams.node_ids = None
            beams.cur_len = 3
            beams.dense_authoritative = True
            req.seq_len += 2
            req.expanded = True
            req.finished = True
            req.finish_reason = FinishReason(type="length", length=req.max_new_tokens)
            finished = True
        return finished

    def _score(self, requests, frontiers, depth, beam, owned):
        """Score one homogeneous-depth forward using the existing LM head and trie."""
        runner = self.engine.runner
        trie = self.engine.valid_path
        sizes = [len(rows) for rows in frontiers]
        total = sum(sizes)
        vocab = runner.lm_head.codebook_k(depth)
        sparse = self.engine._want_sparse(depth)
        width = (
            min(2 * beam, trie.max_outdeg_at_depth(depth))
            if sparse
            else trie_candidate_width(beam, vocab, True)
        )
        device = self.engine.device
        if not total:
            empty = torch.empty((0, width), dtype=torch.long, device=device)
            return [_Children(empty, empty.float(), empty.flatten()) for _ in sizes]

        pages, page_ids = runner.alloc_tokens_cpu(total)
        # Keep first-token pages until the last forward. The local lists own
        # every speculative page even when the stock path needs to retry.
        staged_pages = owned if depth == 1 else []
        staged_pages.extend(page_ids)
        try:
            hidden = self._forward(requests, frontiers, depth, pages.split(sizes))
            if sparse:
                conditionals, tokens = self._sparse_scores(
                    hidden.split(sizes), frontiers, depth, width
                )
            else:
                logprobs, token_ids = runner.lm_head_level(hidden, depth)
                if width < vocab:
                    choices, order = logprobs.topk(width + 1, dim=1)
                    # The native top-k backend can choose either token at an
                    # equal-score shortlist boundary.
                    if bool((choices[:, width - 1] == choices[:, width]).any()):
                        return None
                    conditionals = choices[:, :width]
                    tokens = token_ids[order[:, :width]]
                else:
                    conditionals, tokens = logprobs, token_ids.expand_as(logprobs)
            nodes = torch.cat([rows.nodes for rows in frontiers])
            scores = torch.cat([rows.scores for rows in frontiers])
            joint = trie.mask_candidates(
                None,
                tokens,
                scores[:, None] + conditionals,
                depth,
                node_ids=nodes,
            )
            return [
                _Children(child_tokens, child_scores, child_pages)
                for child_tokens, child_scores, child_pages in zip(
                    tokens.split(sizes), joint.split(sizes), pages.split(sizes)
                )
            ]
        finally:
            if depth == 2:
                # All work here, and the next reuse of a freed page, use the
                # scheduler's serial CUDA stream.
                runner.free_tokens(staged_pages)

    def _sparse_scores(self, hidden_parts, frontiers, depth, width):
        scores, tokens = [], []
        for hidden, rows in zip(hidden_parts, frontiers):
            if len(rows):
                values, ids = self.engine._sparse_candidates(
                    hidden, rows.nodes, depth, width
                )
                pad = width - values.size(1)
                scores.append(F.pad(values, (0, pad), value=-torch.inf))
                tokens.append(F.pad(ids, (0, pad), value=0))
        # The sparse scorer pads to the widest node in each request's
        # frontier. Use a common width so repair and spine rows can be merged.
        return torch.cat(scores), torch.cat(tokens)

    def _forward(self, requests, frontiers, depth, pages):
        engine = self.engine
        runner = engine.runner
        table = runner.req_pool.req_to_token
        inputs, slots, lengths, paths = [], [], [], []
        prompts, tails, row_counts, prompt_lengths = [], [], [], []
        for req, rows, new_pages in zip(requests, frontiers, pages):
            count = len(rows)
            if count == 0:
                continue
            prompt = table[req.prefill_pool_idx, : req.prompt_len]
            tail = new_pages.to(dtype=table.dtype).unsqueeze(1)
            if rows.parent_pages is not None:
                tail = torch.cat(
                    (rows.parent_pages.to(dtype=table.dtype).unsqueeze(1), tail), dim=1
                )
            inputs.append(rows.tokens[:, -1])
            slots.append(req.beam_pool_indices[:1].expand(count))
            lengths.extend([req.prompt_len + depth] * count)
            paths.append(torch.cat((prompt.expand(count, -1), tail), dim=1).flatten())
            prompts.append(prompt)
            tails.append(tail.flatten())
            row_counts.append(count)
            prompt_lengths.append(req.prompt_len)

        cascade = None
        if (
            engine.config.enable_cascade_attention
            and runner.attn.supports_cascade
            and len(lengths) >= engine.config.cascade_min_rows
        ):
            q_rows = torch.arange(len(lengths) + 1, dtype=torch.int32)
            cascade = CascadeMeta(
                qo_indptr=[
                    torch.tensor([0, *accumulate(row_counts)], dtype=torch.int32),
                    q_rows,
                ],
                kv_indptr=[
                    torch.tensor([0, *accumulate(prompt_lengths)], dtype=torch.int32),
                    q_rows * depth,
                ],
                kv_indices=[torch.cat(prompts), torch.cat(tails)],
                last_page_len=[
                    torch.ones(len(row_counts), dtype=torch.int32),
                    torch.ones(len(lengths), dtype=torch.int32),
                ],
            )
        seq_cpu = torch.tensor(lengths, dtype=torch.long)
        seq_gpu = seq_cpu.to(engine.device, non_blocking=True)
        batch = ForwardBatch(
            input_ids=torch.cat(inputs),
            req_pool_indices=torch.cat(slots),
            seq_lens=seq_gpu,
            seq_lens_cpu=seq_cpu,
            positions=seq_gpu - 1,
            out_cache_loc=torch.cat(pages),
            kv_indices=torch.cat(paths),
            is_prefill=False,
            cascade=cascade,
        )
        graph = runner.graph
        use_graph = graph is not None and graph.can_replay(batch.n_rows)
        if cascade is not None and use_graph:
            use_graph = graph.can_replay_cascade(batch.n_rows, len(row_counts))
        start = time.perf_counter()
        hidden, _, _ = runner.forward(batch)
        engine._account_decode(
            batch.n_rows,
            len(row_counts),
            kind="graph" if use_graph else "eager",
            cascade=cascade is not None,
            expand_graph=False,
            elapsed=time.perf_counter() - start,
        )
        return hidden

    def _second_tokens(self, parents, children, limit):
        values, flat = _top(children.scores, limit)
        parent, column = flat // children.scores.size(1), flat % children.scores.size(1)
        tokens = children.tokens[parent, column]
        nodes = parents.nodes[:0]
        if parent.numel():
            nodes = self.engine.valid_path.advance_node_ids(
                parents.nodes, parent, tokens
            )
        return _Frontier(
            torch.cat((parents.tokens[parent], tokens[:, None]), dim=1),
            values,
            nodes,
            children.pages[parent],
        )

    def _search(self, requests, beam, k, owned):
        roots = []
        for req in requests:
            state = req.beam_list
            scores, order = _top(state.cum_logprobs, beam)
            if scores.numel() == 0:
                return None
            roots.append(
                _Frontier(state.token_ids[order, :1], scores, state.node_ids[order])
            )

        budget = min(96, beam // 2)
        initial = [root.take(slice(budget)) for root in roots]
        extensions = self._score(requests, initial, 1, beam, owned)
        if extensions is None:
            return None
        # Keep one extra prefix to recognize a tie crossing the native width.
        provisional = [
            self._second_tokens(root, children, beam + 1)
            for root, children in zip(initial, extensions)
        ]
        spine = [rows.take(slice(budget)) for rows in provisional]
        early = self._score(requests, spine, 2, beam, owned)
        if early is None:
            return None

        omitted = []
        repair = []
        for root, prefixes, leaves in zip(roots, provisional, early):
            remaining = root.take(slice(budget, None))
            # A root below the middle-beam cutoff cannot enter the beam.
            # Below the leaf cutoff it cannot beat a witness or evict a
            # witness's prefix. If repair evicts a witness, the retained
            # beam already consists of prefixes above this root's bound.
            cutoff = torch.maximum(
                _cutoff(prefixes.scores, beam), _cutoff(leaves.scores, k)
            )
            needed = remaining.scores >= cutoff
            repair.append(remaining.take(torch.where(needed)[0]))
            omitted.append(_cutoff(remaining.scores.masked_fill(needed, -torch.inf), 1))
        extensions = self._score(requests, repair, 1, beam, owned)
        if extensions is None:
            return None

        retained_spines, retained_leaves, tail, boundary_ties, use_stock = (
            [],
            [],
            [],
            [],
            [],
        )
        for old, drafted, leaves, roots_to_expand, children, omitted_bound in zip(
            provisional,
            spine,
            early,
            repair,
            extensions,
            omitted,
        ):
            new = self._second_tokens(roots_to_expand, children, beam + 1)
            combined = _Frontier(
                torch.cat((old.tokens, new.tokens)),
                torch.cat((old.scores, new.scores)),
                torch.cat((old.nodes, new.nodes)),
                torch.cat((old.parent_pages, new.parent_pages)),
            )
            values, order = _top(combined.scores, beam + 1)
            boundary = values.new_full((), -torch.inf)
            if values.numel() > beam:
                boundary = torch.where(
                    values[beam - 1] == values[beam], values[beam], boundary
                )
            boundary_ties.append(boundary)
            order = order[:beam]
            unary = False
            if self.engine.config.enable_unary_finish:
                # Native FlashRec can skip the entire final forward when all
                # second-token prefixes are unary. Preserve that scoring path
                # unless a non-unary prefix is guaranteed to be in its beam.
                degree = self.engine.valid_path._outdeg[combined.nodes[order]]
                protected = combined.scores[order] > torch.maximum(
                    omitted_bound, boundary
                )
                unary = not bool((protected & (degree > 1)).any())
            use_stock.append(unary)
            if unary:
                order = order[:0]
            survive = order[order < len(drafted)]
            leaf_rows = leaves.take(survive)
            retained_leaves.append(leaf_rows)
            retained_spines.append(drafted.take(survive))
            needed = (order >= len(drafted)) & (
                combined.scores[order] >= _cutoff(leaf_rows.scores, k)
            )
            tail.append(combined.take(order[torch.where(needed)[0]]))

        repaired = self._score(requests, tail, 2, beam, owned)
        if repaired is None:
            return None
        outputs = []
        for spine_rows, leaf_rows, tail_rows, extra, boundary, fallback in zip(
            retained_spines,
            retained_leaves,
            tail,
            repaired,
            boundary_ties,
            use_stock,
        ):
            scores = torch.cat((leaf_rows.scores, extra.scores))
            values, flat = _top(scores, k + 1)
            # Keep native tie handling for any tie that can affect the result.
            if (
                fallback
                or values.numel() < k
                or bool((boundary >= values[k - 1]) | (values[1:] == values[:-1]).any())
            ):
                outputs.append(None)
                continue
            parent, column = flat[:k] // scores.size(1), flat[:k] % scores.size(1)
            prefixes = torch.cat((spine_rows.tokens, tail_rows.tokens))
            tokens = torch.cat((leaf_rows.tokens, extra.tokens))[parent, column]
            outputs.append(
                (torch.cat((prefixes[parent], tokens[:, None]), dim=1), values[:k])
            )
        return outputs
