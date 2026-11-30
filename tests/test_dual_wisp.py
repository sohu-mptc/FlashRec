from collections import defaultdict
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flashrec.cli import _build_parser, config_from_args
from flashrec.config import FlashRecConfig
from flashrec.core import BeamRequest
from flashrec.scheduler.dual_wisp import DualWiSPDecoder
from flashrec.scheduler.pipeline import DecodePipeline
from flashrec.scheduler.scheduler import FlashRecEngine
from flashrec.search.state import BeamSearchList
from flashrec.search.trie import BeamValidPathTrie


class _FrozenRunner:
    def __init__(self, edges):
        self.edges = edges
        self.pages = {}
        self.calls = []
        self.free = list(range(2, 100))
        self.graph = None
        self._per_codebook = True
        self.lm_head = SimpleNamespace(
            codebook_k=lambda _: 4,
            num_levels=3,
            ready=True,
            compute_sparse=self.compute_sparse,
        )
        self.kv_pool = SimpleNamespace(available_size=lambda: len(self.free))
        self.req_pool = SimpleNamespace(req_to_token=torch.tensor([[1]]))

    def alloc_tokens_cpu(self, n):
        pages = self.free[-n:]
        del self.free[-n:]
        return torch.tensor(pages), pages

    def free_tokens(self, pages):
        assert not set(self.free).intersection(pages)
        self.free.extend(pages)

    def forward(self, batch):
        paths = batch.kv_indices.split(batch.seq_lens_cpu.tolist())
        prefixes = []
        for ids, token, page in zip(paths, batch.input_ids, batch.out_cache_loc):
            prior = self.pages[int(ids[-2])] if len(ids) == 3 else ()
            prefix = (*prior, int(token))
            self.pages[int(page)] = prefix
            prefixes.append(prefix)
        self.calls.append(prefixes)
        return torch.tensor(prefixes), None, None

    def compute_sparse(self, prefixes, tokens, mask):
        logits = [
            [self.edges[tuple(prefix)].get(token, -10.0) for token in row]
            for prefix, row in zip(prefixes.tolist(), tokens.tolist())
        ]
        return torch.tensor(logits).masked_fill(~mask, -torch.inf).log_softmax(dim=1)

    def lm_head_level(self, prefixes, depth):
        lo = 10 * (depth + 1)
        tokens = torch.arange(lo, lo + 4)
        scores = [
            [self.edges[tuple(prefix)].get(i, -10.0) for i in range(lo, lo + 4)]
            for prefix in prefixes.tolist()
        ]
        return torch.tensor(scores), tokens


def _case(first_edges, last_edges, k, *, sparse=False):
    root_scores = {10: -0.10, 11: -0.20, 12: -0.23, 13: -0.28}
    edges = {
        (a,): dict(zip(range(20, 23), scores))
        for a, scores in zip(root_scores, first_edges)
    }
    for (a,) in list(edges):
        for b in edges[(a,)]:
            default = (-1.0 - (a - 10) * 0.3 - (b - 20) * 0.05, -3.0)
            edges[(a, b)] = dict(zip((30, 31), last_edges.get((a, b), default)))
    children = defaultdict(set, {(): set(root_scores)})
    for parent, scores in edges.items():
        children[parent] = set(scores)
    trie = BeamValidPathTrie(mode="trie", children=children, max_depth=3)
    trie.finalize_index(token_base=10, vocab_size=24)
    runner = _FrozenRunner(edges)
    engine = FlashRecEngine.__new__(FlashRecEngine)
    engine.config = FlashRecConfig(
        model_path="unused", dual_wisp_top_k=k, enable_sparse_lm_head=sparse
    )
    engine._fused_sparse_score = False
    engine._dual_wisp = None
    engine.path_stats = defaultdict(float)
    engine.device = torch.device("cpu")
    engine.runner = runner
    engine.valid_path = trie
    state = BeamSearchList(
        token_ids=torch.tensor([[i, 0, 0] for i in root_scores]),
        cum_logprobs=torch.tensor(list(root_scores.values())),
        node_ids=torch.tensor([trie._prefix_to_node[(i,)] for i in root_scores]),
        cur_len=1,
        dense_authoritative=True,
    )
    req = BeamRequest(
        input_ids=[0],
        beam_width=4,
        max_new_tokens=3,
        beam_list=state,
        prompt_len=1,
        seq_len=1,
        prefill_pool_idx=0,
        beam_pool_indices=torch.tensor([1]),
    )
    if sparse:

        def conditionals(prefix):
            row = edges[prefix]
            logprobs = torch.tensor(list(row.values())).log_softmax(dim=0).tolist()
            return zip(row, logprobs)

    else:

        def conditionals(prefix):
            return edges[prefix].items()

    prefixes = [
        (score + conditional, (a, b))
        for a, score in root_scores.items()
        for b, conditional in conditionals((a,))
    ]
    leaves = [
        (score + conditional, (*prefix, c))
        for score, prefix in sorted(prefixes, reverse=True)[: req.beam_width]
        for c, conditional in conditionals(prefix)
    ]
    return engine, req, [path for _, path in sorted(leaves, reverse=True)[:k]]


def test_leaf_threshold_skips_roots_that_can_enter_the_middle_beam():
    engine, req, expected = _case(
        [
            (-0.01, -1.5, -2.0),
            (-0.01, -1.9, -2.1),
            (-0.2, -0.4, -1.0),
            (-0.1, -1.0, -1.5),
        ],
        {(10, 20): (-0.01, -3.0), (11, 20): (-0.01, -3.0)},
        k=2,
    )
    assert DualWiSPDecoder(engine).try_decode([req])
    assert [tuple(tokens) for tokens in req.beam_list.token_ids.tolist()] == expected
    assert len(engine.runner.calls) == 2
    assert engine.path_stats["decode_rows"] == 4
    assert engine.runner.kv_pool.available_size() == 98
    assert req.finished


def test_repair_recomputes_the_leaf_threshold_when_witnesses_are_evicted():
    engine, req, expected = _case(
        [
            (-0.6, -0.7, -0.85),
            (-0.65, -0.71, -0.93),
            (-0.04, -0.07, -0.09),
            (-0.11, -0.13, -0.16),
        ],
        {(10, 20): (-0.02, -3.0), (10, 21): (-0.05, -3.0)},
        k=1,
    )
    assert DualWiSPDecoder(engine).try_decode([req])
    assert [tuple(tokens) for tokens in req.beam_list.token_ids.tolist()] == expected
    assert engine.runner.calls[2] == [(12,), (13,)]
    assert all(prefix[0] in (12, 13) for prefix in engine.runner.calls[3])
    assert engine.runner.kv_pool.available_size() == 98


def test_terminal_ties_fall_back_without_mutating_the_request():
    engine, req, _ = _case(
        [
            (-0.01, -1.5, -2.0),
            (-0.01, -1.9, -2.1),
            (-0.2, -0.4, -1.0),
            (-0.1, -1.0, -1.5),
        ],
        {(10, 20): (-0.01, -0.01)},
        k=2,
    )
    original = req.beam_list.token_ids.clone()
    assert not DualWiSPDecoder(engine).try_decode([req])
    assert torch.equal(original, req.beam_list.token_ids)
    assert req.beam_list.cur_len == 1
    assert not req.finished
    assert engine.runner.kv_pool.available_size() == 98
    assert engine._result_limit(req) == 2
    req.temperature = 0.7
    assert engine._result_limit(req) == 4


def test_cli_flag_is_opt_in_and_keeps_beam_width_independent():
    parser = _build_parser()
    default = config_from_args(parser.parse_args(["--model-path", "x"]))
    assert default.dual_wisp_top_k == 0
    args = parser.parse_args(
        ["--model-path", "x", "--beam-width", "500", "--dual-wisp-top-k", "32"]
    )
    config = config_from_args(args)
    assert config.dual_wisp_top_k == 32
    assert config.beam_width == 500
    with pytest.raises(ValueError, match="non-negative"):
        FlashRecConfig("x", dual_wisp_top_k=-1)


def test_untied_request_completes_when_another_request_falls_back():
    engine, tied, _ = _case(
        [
            (-0.01, -1.5, -2.0),
            (-0.01, -1.9, -2.1),
            (-0.2, -0.4, -1.0),
            (-0.1, -1.0, -1.5),
        ],
        {(10, 20): (-0.01, -0.01)},
        k=2,
    )
    other = deepcopy(tied)
    other.beam_list.cum_logprobs = torch.tensor([-4.10, -0.10, -0.15, -4.20])
    engine._dual_wisp = DualWiSPDecoder(engine)
    engine.pipeline = DecodePipeline(stages=1, enabled=False)
    engine._forward_decode = Mock(return_value=(None, None, None))
    engine._run_expand_overlap = Mock()
    engine._decode_tick([tied, other])

    assert other.finished
    assert not tied.finished
    engine._forward_decode.assert_called_once_with([tied])
    assert engine.runner.kv_pool.available_size() == 98


def test_legal_set_scoring_matches_the_frozen_standard_beam():
    engine, req, expected = _case(
        [
            (-0.01, -1.5, -2.0),
            (-0.01, -1.9, -2.1),
            (-0.2, -0.4, -1.0),
            (-0.1, -1.0, -1.5),
        ],
        {(10, 20): (-0.01, -3.0), (11, 20): (-0.01, -3.0)},
        k=2,
        sparse=True,
    )
    assert DualWiSPDecoder(engine).try_decode([req])
    assert [tuple(tokens) for tokens in req.beam_list.token_ids.tolist()] == expected
    assert engine.runner.kv_pool.available_size() == 98


@pytest.mark.parametrize(
    ("field", "value"),
    [("enable_trie_budget", True), ("trie_budget_n_max", 2), ("trie_flush_leaves", 1)],
)
def test_nonstandard_beam_settings_keep_the_standard_search(field, value):
    engine, _, _ = _case([(-0.1, -0.2, -0.3)] * 4, {}, k=2)
    engine.device = torch.device("cuda")
    assert engine._can_use_dual_wisp()
    setattr(engine.config, field, value)
    assert not engine._can_use_dual_wisp()
