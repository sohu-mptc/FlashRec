"""GenRec beam scheduler: radix → prefill (batched) → expand n rows → decode pipeline."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from flashrec.config import FlashRecConfig
from flashrec.core import (
    BeamRequest,
    BeamResult,
    BeamSequence,
    CascadeMeta,
    FinishReason,
    ForwardBatch,
)
from flashrec.engine.engine import ModelEngine
from flashrec.engine.graph import ExpandCaptureSpec, LevelCaptureSpec
from flashrec.engine.staging import PinnedStage
from flashrec.hostpool import HostPool
from flashrec.kernel.beam_trie import (
    GenrecFusedResult,
    GenrecFusedWorkspace,
    genrec_mask_topk_expand,
    pick_pingpong_stack,
    rows_alias_stack,
    try_load_beam_trie,
)
from flashrec.kernel.trie_budget import MAX_DEG as TRIE_BUDGET_MAX_DEG
from flashrec.kernel.trie_budget import try_load_trie_budget
from flashrec.profiler import trace_range
from flashrec.scheduler.batching import (
    admission_cost,
    can_admit_kv,
    group_by_beam_depth,
)
from flashrec.scheduler.dual_wisp import DualWiSPDecoder
from flashrec.scheduler.kv_remap import remap_by_parents
from flashrec.scheduler.loop import InflightLoop
from flashrec.scheduler.pipeline import DecodePipeline
from flashrec.scheduler.warmup import warmup_shared_prefix
from flashrec.search.budget import (
    expand_group_tbb,
    target_select_k,
    try_leaf_flush,
)
from flashrec.search.expand import (
    apply_temperature,
    expand_step,
    init_from_prefill,
    init_from_prefill_batch,
    trie_candidate_width,
)
from flashrec.search.score import beam_score
from flashrec.search.trie import build_beam_valid_path
from flashrec.search.unary import try_unary_finish_request
from flashrec.tokenizer import TokenizerAdapter

logger = logging.getLogger(__name__)

# Kill switch for the numpy finalize fast path (rollout safety / A-B benching).
_DENSE_FINALIZE = os.getenv("FLASHREC_DENSE_FINALIZE", "1") != "0"


@dataclass
class _DecodeLaunch:
    reqs: List[BeamRequest]
    logprobs: Optional[torch.Tensor]
    cand_ids: Optional[torch.Tensor]
    pipe_id: Optional[int] = None
    replay_done: Optional[torch.cuda.Event] = None
    fused: Optional[GenrecFusedResult] = None


class FlashRecEngine:
    def __init__(self, config: FlashRecConfig):
        self.config = config
        self.path_stats: Dict[str, float] = {
            "prefill_batches": 0,
            "prefill_requests": 0,
            "prefill_s": 0.0,
            "decode_batches": 0,
            "decode_rows": 0,
            "decode_s": 0.0,
            "graph_replay_batches": 0,
            "eager_decode_batches": 0,
            "level_graph_batches": 0,
            "cascade_batches": 0,
            "cascade_graph_batches": 0,
            "expand_graph_batches": 0,
            "expand_s": 0.0,
            "fused_expand_batches": 0,
            "fused_expand_fallback_batches": 0,
            "eager_expand_batches": 0,
            "decode_token_pack_batches": 0,
            "decode_token_cat_batches": 0,
            "finalize_batches": 0,
            "finalize_requests": 0,
            "finalize_s": 0.0,
            "peak_decode_rows": 0,
        }
        self._beam_width_by_depth: Dict[int, Dict[str, int]] = {}
        self.runner = ModelEngine(config)
        self.device = self.runner.device
        self.tokenizer = TokenizerAdapter(
            config.model_path,
            codebook_sizes=config.parsed_codebook_sizes(),
        )
        self.host_pool = HostPool(int(getattr(config, "host_worker_threads", 4) or 0))
        self.prefix_cache = self.runner.prefix_cache
        special = config.parsed_sid_token_ids()
        self.valid_path = build_beam_valid_path(
            sid_file=config.sid_vocab_file,
            codebook_sizes=config.parsed_codebook_sizes(),
            special_token_ids=special,
        )
        self.boundary_ids = config.parsed_boundary_token_ids()
        self.system_prompt = config.system_prompt_text()
        self.pipeline = DecodePipeline(
            stages=max(config.pipeline_stages, 1), enabled=config.enable_pipeline
        )
        self._fused_ws = GenrecFusedWorkspace()
        self._fused_ws_pipe: Dict[Optional[int], GenrecFusedWorkspace] = {}
        self._expand_pipe_id: Optional[int] = None
        self._stage = PinnedStage()
        self._on_complete: Optional[Callable] = None
        self._defer_remap = False
        self._pending_remaps: List[Tuple[BeamRequest, torch.Tensor]] = []
        self._last_prefill_ev = None
        self._wave_pool_rows: Optional[torch.Tensor] = None
        self._wave_seq_base: Optional[torch.Tensor] = None
        self._wave_seq_base_sum: int = 0
        self._wave_reqs_key: Optional[tuple] = None
        self._wave_live_key: Optional[tuple] = None
        self._wave_n_rows: int = 0
        self._wave_step: int = 0
        self._wave_ones: List[int] = []
        # Level-0 cascade arrays (per-request shared prompt pages): constant
        # within a wave, rebuilt whenever the wave cache misses.
        self._wave_cascade_l0: Optional[tuple] = None
        self._wave_cascade_l1: Optional[tuple] = None
        self._level_node_offsets: Optional[List[int]] = None
        self._level_tables: Optional[dict] = None
        depth = int(getattr(self.valid_path, "max_depth", 0) or 0)
        prefs = config.preferred_batch_sizes()
        kv_check_fn = None
        if bool(getattr(config, "enable_kv_admission", True)):
            _kv_pool = self.runner.kv_pool
            _max_tokens = int(config.max_tokens)

            def _kv_ok(beam_width: int) -> bool:
                return can_admit_kv(_kv_pool.available_size(), beam_width, _max_tokens)

            kv_check_fn = _kv_ok
        admit_unit = str(getattr(config, "admission_unit", "row") or "row")
        admit_rows = int(getattr(config, "admission_request_rows", 0) or 0)

        def _slot_cost(req) -> int:
            return admission_cost(
                int(getattr(req, "beam_width", 1)), admit_unit, admit_rows
            )

        self.inflight = InflightLoop(
            slots=config.resolved_batch_slots(),
            preferred=prefs,
            inflight_min=config.target_admit_reqs(),
            short_genrec=0 < depth <= 3,
            prefill_fn=self._prefill_for_loop,
            decode_step_fn=self._decode_tick,
            complete_fn=self._complete_reqs,
            free_fn=self._free_reqs,
            pack_min=int(getattr(config, "decode_pack_min_requests", 6) or 6),
            pack_ratio=float(getattr(config, "decode_pack_ratio", 0.75) or 0.75),
            kv_check_fn=kv_check_fn,
            slot_cost_of=_slot_cost,
            row_cap=config.resolved_batch_slots(),
        )
        logger.info(
            "admission unit=%s request_rows=%s slot_budget=%s",
            admit_unit,
            admit_rows,
            config.resolved_batch_slots(),
        )
        if self.device.type == "cuda":
            self.valid_path._ensure_gpu_cache(self.device)
            if try_load_beam_trie():
                logger.info("beam_trie JIT loaded")
            else:
                logger.info("beam_trie JIT fallback (PyTorch)")
        # Fused sparse scorer: reads lm_head rows in place instead of gathering
        # [rows, deg, H], and sizes its plane from the trie's static max outdeg,
        # so the sparse decode step no longer syncs on deg.max().item().
        self._fused_sparse_score = bool(
            self.device.type == "cuda"
            and getattr(config, "enable_fused_sparse_score", True)
            and try_load_trie_budget()
        )
        if self.device.type == "cuda":
            logger.info(
                "fused sparse scorer: %s",
                "on" if self._fused_sparse_score else "off (PyTorch sparse path)",
            )
        # The line above only says whether the fused KERNEL loaded. Whether the
        # sparse (legal-set) scorer is used at all is a separate switch, and a
        # run that disables it must be auditable from the server log.
        logger.info(
            "sparse lm_head (legal-set scoring): %s",
            (
                "enabled"
                if bool(getattr(config, "enable_sparse_lm_head", False))
                else "disabled (full-codebook scoring)"
            ),
        )
        self._dual_wisp = None
        if config.dual_wisp_top_k:
            if self._can_use_dual_wisp():
                self._dual_wisp = DualWiSPDecoder(self)
                logger.info("Dual-WiSP enabled: top_k=%d", config.dual_wisp_top_k)
            else:
                logger.warning(
                    "Dual-WiSP needs a three-token trie and serial CUDA decode "
                    "with per-codebook LM heads. Using standard beam search "
                    "for this configuration."
                )
        if config.enable_warmup:
            n_warm = warmup_shared_prefix(self)
            if n_warm:
                logger.info("radix warmup locked %d shared prefix tokens", n_warm)
        self.profiler = None
        logger.info(
            "FlashRec ready: depth=%s radix=%s graph=%s pipeline=%s",
            getattr(self.valid_path, "max_depth", None),
            bool(self.prefix_cache),
            self.runner.graph is not None,
            self.pipeline.enabled,
        )
        self.pipeline.ensure_streams()

    def attach_profiler(self, profiler) -> None:
        self.profiler = profiler
        self.runner.profiler = profiler

    def ensure_cuda_graph(self) -> None:
        spec = self._expand_capture_spec()
        self.runner.ensure_cuda_graph(expand_spec=spec)
        if self.runner.graph is not None:
            self.pipeline.ensure_streams()
            self._capture_level_graphs()
            if self._dual_wisp is not None and any(
                level in (1, 2) and self._want_sparse(level)
                for _, level in self.runner.graph.graphs_level
            ):
                # Level graphs use full-codebook scoring at the depths where
                # the serial fallback can use legal-set scoring.
                self._dual_wisp = None
                logger.warning(
                    "Using standard beam search with captured level graphs and "
                    "legal-set scoring at the same depth. For Dual-WiSP with "
                    "legal-set scoring, pass --disable-level-graph."
                )
        self.log_serving_path()

    def log_serving_path(self) -> None:
        """One line the ablation runner greps after the port opens.

        Values are space-free so ``key=value`` splits cleanly. Empty lists
        are ``-``. ``graph`` here is capture success, not the earlier init
        log (capture runs on the worker after that line).
        """
        graph = self.runner.graph
        vp = self.valid_path

        def joined(values: list) -> str:
            return ",".join(str(v) for v in values) if values else "-"

        captured: list = []
        expand: list = []
        cascade: list = []
        level: list = []
        if graph is not None:
            captured = sorted(graph.graphs)
            expand = sorted(graph.graphs_expand)
            cascade = sorted(graph.graphs_cascade)
            level = [f"{bs}:{lv}" for bs, lv in sorted(graph.graphs_level)]
        if vp is None or not getattr(vp, "active", False):
            layout = "fullvocab"
            trie_mode = "none"
        else:
            trie_mode = str(getattr(vp, "mode", None) or "none")
            if getattr(vp, "_allow_table", None) is not None:
                layout = "dense"
            elif (
                getattr(vp, "_csr_keys", None) is not None
                or getattr(vp, "_csr_rowptr", None) is not None
            ):
                layout = "csr"
            elif trie_mode == "codebook":
                layout = "codebook"
            elif trie_mode == "none":
                layout = "fullvocab"
            else:
                layout = trie_mode
        logger.info(
            "serving path: graph=%s trie_mode=%s expand=%s radix=%s cascade=%s "
            "quant=%s kv=%s layout=%s level_graph=%s captured=%s "
            "cascade_captured=%s expand_captured=%s level_captured=%s",
            bool(captured),
            trie_mode,
            bool(expand) and bool(self.config.enable_graph_expand),
            self.prefix_cache is not None,
            bool(self.config.enable_cascade_attention),
            self.config.quantization or "-",
            self.config.kv_cache_dtype or "-",
            layout,
            bool(self.config.enable_level_graph),
            joined(captured),
            joined(cascade),
            joined(expand),
            joined(level),
        )

    def path_snapshot(self) -> Dict[str, float]:
        snap: Dict[str, float] = {}
        for key, value in self.path_stats.items():
            if key.endswith("_s"):
                snap[key] = round(float(value), 6)
            else:
                snap[key] = int(value)
        loop = getattr(self, "inflight", None)
        if loop is not None:
            for key in (
                "stat_prefill_waves",
                "stat_prefill_requests",
                "stat_prefill_multi_waves",
                "stat_decode_waves",
                "stat_decode_requests",
                "stat_decode_multi_waves",
                "stat_decode_max_requests",
                "stat_decode_max_rows",
            ):
                snap[key] = int(getattr(loop, key, 0))
        return snap

    def _account_decode(
        self,
        n_rows: int,
        n_reqs: int,
        *,
        kind: str,
        cascade: bool,
        expand_graph: bool,
        elapsed: float,
    ) -> None:
        del n_reqs
        st = self.path_stats
        rows = int(n_rows)
        st["decode_batches"] += 1
        st["decode_rows"] += rows
        st["decode_s"] += float(elapsed)
        if rows > int(st["peak_decode_rows"]):
            st["peak_decode_rows"] = rows
        if kind in ("graph", "level_graph"):
            st["graph_replay_batches"] += 1
        else:
            st["eager_decode_batches"] += 1
        if kind == "level_graph":
            st["level_graph_batches"] += 1
        if cascade:
            st["cascade_batches"] += 1
            if kind == "graph":
                st["cascade_graph_batches"] += 1
        if expand_graph:
            st["expand_graph_batches"] += 1

    def _expand_capture_spec(self) -> Optional[ExpandCaptureSpec]:
        if not self.config.enable_graph_expand or not self.config.enable_fused_expand:
            return None
        vp = self.valid_path
        if not vp.active or vp.mode != "trie":
            return None
        if not try_load_beam_trie():
            return None
        try:
            self.runner.lm_head.bind(self.runner.model.lm_head())
        except Exception:
            return None
        if not self.runner.lm_head.ready or not self.runner.lm_head.num_tokens:
            return None
        vp._ensure_gpu_cache(self.device)
        if vp._csr_rowptr is not None:
            from flashrec.kernel.csr_trie import module

            module()  # Compile before entering any existing capture region.
            bw = int(self.config.beam_width)
            k = int(self.runner.lm_head.num_tokens)
            return ExpandCaptureSpec(
                beam_width=bw,
                cand=trie_candidate_width(bw, k, True),
                select_k=bw,
                width=int(self.config.max_tokens),
                cand_ids=self.runner.lm_head.token_ids,
                allow_table=None,
                next_node=None,
                token_base=int(vp.token_base or 0),
                invalid_node=int(vp._invalid_node),
                csr_rowptr=vp._csr_rowptr,
                csr_columns=vp._csr_columns,
                csr_children=vp._csr_child,
            )
        if vp._allow_table is None or vp._next_node is None:
            return None
        bw = int(self.config.beam_width)
        k = int(self.runner.lm_head.num_tokens)
        if bw <= 0 or k <= 0:
            return None
        allow = vp._allow_table
        if allow.dtype == torch.bool:
            allow = allow.view(torch.uint8)
        nxt = vp._next_node
        if nxt.dtype != torch.int64:
            nxt = nxt.to(dtype=torch.int64)
        return ExpandCaptureSpec(
            beam_width=bw,
            cand=trie_candidate_width(bw, k, True),
            select_k=bw,
            width=int(self.config.max_tokens),
            cand_ids=self.runner.lm_head.token_ids.contiguous(),
            allow_table=allow.contiguous(),
            next_node=nxt.contiguous(),
            token_base=int(vp.token_base or 0),
            invalid_node=int(vp._invalid_node),
        )

    def _capture_level_graphs(self) -> None:
        """Build per-level LevelCaptureSpecs and capture per-level CUDA graphs."""
        if not bool(getattr(self.config, "enable_level_graph", True)):
            return
        graph = self.runner.graph
        if graph is None:
            return
        # Recapturing every generate_many rebuilds ~270MB level-1 tables and
        # recaptures 24+ graphs into the shared pool; the second capture's
        # first replay already dropped s_b (token 0).
        if graph.graphs_level:
            return
        if not self.runner._per_codebook or not self.runner.lm_head.per_codebook_ready:
            return
        vp = self.valid_path
        if not vp.active or vp.mode != "trie":
            return
        if not try_load_beam_trie():
            return
        cb = self.config.parsed_codebook_sizes()
        if not cb:
            return
        vp._ensure_gpu_cache(self.device)
        if vp._csr_rowptr is not None:
            from flashrec.kernel.csr_trie import module

            module()
            level_tables = {}
            base = int(vp.token_base or 0)
            for level, size in enumerate(cb):
                cand_ids = self.runner.lm_head._level_token_ids[level]
                level_tables[level] = (None, None, base, cand_ids)
                base += size
        else:
            level_tables = vp.build_level_tables(cb, device=self.device)
        if not level_tables:
            return
        self._level_tables = level_tables
        self._level_node_offsets = (
            [0] * len(cb) if vp._csr_rowptr is not None else vp.level_node_offsets()
        )
        bw = int(self.config.beam_width)
        width = int(self.config.max_tokens)
        invalid = int(vp._invalid_node)
        lm_head = self.runner.lm_head
        model_lm_weight = self.runner.model.lm_head()
        specs: Dict[int, LevelCaptureSpec] = {}
        for level, (allow_t, next_t, level_tb, cand_ids) in level_tables.items():
            k = int(lm_head.codebook_k(level))
            if k <= 0 or bw <= 0:
                continue
            level_weight = lm_head._level_weights[level]

            def _make_logits_fn(w=level_weight):
                import torch.nn.functional as _F

                def fn(hidden: torch.Tensor, out: torch.Tensor) -> None:
                    logits = _F.linear(hidden.to(dtype=w.dtype), w)
                    out.copy_(_F.log_softmax(logits.float(), dim=-1))

                return fn

            allow = allow_t
            if allow is not None and allow.dtype == torch.bool:
                allow = allow.view(torch.uint8)
            nxt = next_t
            if nxt is not None and nxt.dtype != torch.int64:
                nxt = nxt.to(dtype=torch.int64)
            espec = ExpandCaptureSpec(
                beam_width=bw,
                cand=trie_candidate_width(bw, k, True),
                select_k=bw,
                width=width,
                cand_ids=cand_ids.contiguous(),
                allow_table=allow.contiguous() if allow is not None else None,
                next_node=nxt.contiguous() if nxt is not None else None,
                token_base=int(level_tb),
                invalid_node=invalid,
                csr_rowptr=vp._csr_rowptr,
                csr_columns=vp._csr_columns,
                csr_children=vp._csr_child if vp._csr_rowptr is not None else None,
            )
            specs[level] = LevelCaptureSpec(
                level=level,
                logits_fn=_make_logits_fn(),
                logprobs_k=k,
                expand_spec=espec,
            )
        if specs:
            with torch.inference_mode():
                graph.capture_levels(
                    self.runner._model_fwd,
                    self.runner.attn.prepare,
                    specs,
                )

    def _can_graph_expand(self, reqs: List[BeamRequest], n_rows: int) -> bool:
        graph = self.runner.graph
        if graph is None or not graph.can_replay_expand(n_rows):
            return False
        spec = graph.expand_spec
        bw = int(graph.expand_bw or 0)
        if spec is None or bw <= 0 or int(n_rows) % bw != 0:
            return False
        if len(reqs) != int(n_rows) // bw:
            return False
        width = int(spec.width)
        for req in reqs:
            if not req.ignore_eos or int(req.beam_width) != bw:
                return False
            # Graph-captured fused select is deterministic top-k only.
            if req.temperature > 0.0:
                return False
            bl = req.beam_list
            if bl is None or bl.token_ids is None or bl.cum_logprobs is None:
                return False
            if bl.node_ids is None:
                return False
            if int(bl.token_ids.shape[0]) != bw or int(bl.token_ids.shape[-1]) != width:
                return False
        return True

    def _iter_other_reqs(self, skip_reqs: List[BeamRequest]):
        skip = {id(r) for r in skip_reqs}
        pipes = self.pipeline.pipes
        if not pipes:
            return
        for pipe in pipes:
            for r in pipe:
                if id(r) not in skip and not r.finished:
                    yield r

    def _detach_plane_aliases(
        self, plane: torch.Tensor, skip_reqs: List[BeamRequest], field: str
    ) -> None:
        """Clone live views that alias ``plane`` so the next graph write is safe."""
        target = plane.untyped_storage().data_ptr()
        for req in self._iter_other_reqs(skip_reqs):
            bl = req.beam_list
            if bl is None:
                continue
            live = getattr(bl, field, None)
            if live is None or not isinstance(live, torch.Tensor):
                continue
            if live.untyped_storage().data_ptr() == target:
                setattr(bl, field, live.clone())

    def _pack_graph_expand(self, reqs: List[BeamRequest], buf: dict) -> None:
        with trace_range(f"flashrec.pack_expand reqs={len(reqs)}"):
            n = len(reqs)
            n_pad = int(buf["exp_n"])
            device = self.device
            torch.stack(
                [
                    r.beam_list.cum_logprobs.to(device=device, dtype=torch.float32)
                    for r in reqs
                ],
                out=buf["exp_cum"][:n],
            )
            graph = self.runner.graph
            if graph is not None:
                tok_src, tok_dst, node_src, node_dst = graph.expand_io(buf, n)
            else:
                tok_src, tok_dst = buf["exp_tok_in"][:n], buf["exp_tok_out"]
                node_src, node_dst = buf["exp_nodes"][:n], buf["exp_node_out"]
            self._detach_plane_aliases(tok_dst, reqs, "token_ids")
            self._detach_plane_aliases(node_dst, reqs, "node_ids")
            tok_rows = [
                r.beam_list.token_ids.to(device=device, dtype=torch.int64) for r in reqs
            ]
            if not rows_alias_stack(tok_rows, tok_src):
                torch.stack(tok_rows, out=tok_src)
            node_rows = [
                r.beam_list.node_ids.to(device=device, dtype=torch.int64) for r in reqs
            ]
            if not rows_alias_stack(node_rows, node_src):
                torch.stack(node_rows, out=node_src)
            cols = [int(r.beam_list.cur_len) for r in reqs]
            self._stage.copy_list(
                "exp_col", cols, device, torch.int32, dest=buf["exp_col"][:n]
            )
            buf["exp_do"][:n].fill_(1)
            if n_pad > n:
                buf["exp_do"][n:n_pad].zero_()
                buf["exp_col"][n:n_pad].zero_()

    def _fused_coverage_keep(
        self,
        req: BeamRequest,
        node_ids: torch.Tensor,
        *,
        remain: int,
    ) -> int:
        """How many fused top-k survivors the coverage prefix keeps.

        The fused decode path never reaches ``_expand_groups``, so without this
        the trie-budget flag would trim the prefill frontier and the sparse
        decode path but leave every fused step at full width — the two arms
        would then differ in *which decode path they ran*, not only in beam
        width, and the A/B would stop being single-variable. It also has to
        come after the fact: ``genrec_mask_topk_expand`` already chose the top
        ``k``, and the prefix is a prefix of that ranking, so trimming the
        tail is the same rule the vectorized block applies before selecting.

        Skipped on the final expand (``remain <= 1``), which must fill the
        beam, matching ``_tbb_expand_group``.
        """
        k = int(node_ids.numel())
        if k <= 0 or remain <= 1:
            return k
        tau = self._budget_tau()
        vp = self.valid_path
        if tau <= 0.0 or not vp.active or vp.mode != "trie":
            return k
        if not vp.ensure_unary_tables(node_ids.device) or vp._leaf_count is None:
            return k
        from flashrec.search.budget import coverage_select_count

        table = vp._leaf_count.to(device=node_ids.device)
        n_leaf = int(table.shape[0])
        if n_leaf <= 0:
            return k
        leaf = table[node_ids.clamp(0, n_leaf - 1)]
        # Out-of-range ids must contribute zero mass, not clamp to a real leaf.
        leaf = torch.where(
            (node_ids >= 0) & (node_ids < n_leaf),
            leaf,
            torch.zeros_like(leaf),
        )
        return coverage_select_count(
            leaf, tau=tau, n_min=self._budget_floor(int(req.beam_width)), n_max=k
        )

    def _apply_fused(self, reqs: List[BeamRequest], fused: GenrecFusedResult) -> None:
        for i, req in enumerate(reqs):
            col = int(req.beam_list.cur_len)
            limit = self.generation_token_limit(req.max_new_tokens)
            gen = int(req.beam_list.generated_len())
            remain = limit - gen
            vals, toks, parents = fused.vals[i], fused.tokens[i], fused.parents[i]
            token_ids, node_ids = fused.token_ids[i], fused.node_ids
            if node_ids is not None:
                keep = self._fused_coverage_keep(req, node_ids[i], remain=remain)
                if keep < int(node_ids[i].numel()):
                    vals, toks, parents = vals[:keep], toks[:keep], parents[:keep]
                    if token_ids is not None:
                        token_ids = token_ids[:keep]
                    node_ids = node_ids[:keep]
            req.beam_list.cum_logprobs = vals
            req.beam_list.last_tokens = toks
            req.beam_list.token_ids = token_ids
            req.beam_list.cur_len = col + 1
            req.beam_list.dense_authoritative = True
            if node_ids is not None:
                req.beam_list.node_ids = node_ids[i]
            will_finish = req.beam_list.generated_len() >= limit
            if will_finish:
                req.finished = True
                req.finish_reason = FinishReason(
                    type="length", length=req.max_new_tokens
                )
            else:
                self._remap_req(req, parents)
            req.expanded = True
            if fused.node_ids is not None:
                self._note_live_width(
                    max(gen, 1), int(req.beam_width), int(parents.numel()), "fused"
                )

    def _cuda_stream(self):
        if torch.cuda.is_available():
            return torch.cuda.current_stream()
        return None

    def _wait_event(self, ev, stream=None) -> None:
        if ev is None:
            return
        if torch.cuda.is_available():
            (stream or torch.cuda.current_stream()).wait_event(ev)

    def _wait_pipe_ready(self, pipe_id: Optional[int], *, pop: bool = True) -> None:
        """Order this pipe's next forward after its expand/remap. Do not wait others."""
        stream = self._cuda_stream()
        for store in (self.pipeline.expand_done, self.pipeline.remap_done):
            ev = store.pop(pipe_id, None) if pop else store.get(pipe_id)
            self._wait_event(ev, stream)

    def _wait_reqs_expand(self, reqs: List[BeamRequest]) -> None:
        self._wait_reqs_expand_on(self._cuda_stream(), reqs)

    def _wait_reqs_expand_on(self, stream, reqs: List[BeamRequest]) -> None:
        if not reqs:
            return
        if not self.pipeline.active:
            self._wait_event(self.pipeline.expand_done.get(None), stream)
            self._wait_event(self.pipeline.remap_done.get(None), stream)
            return
        ids = {id(r) for r in reqs}
        for pid, pipe in enumerate(self.pipeline.pipes or []):
            if any(id(r) in ids for r in pipe):
                self._wait_event(self.pipeline.expand_done.get(pid), stream)
                self._wait_event(self.pipeline.remap_done.get(pid), stream)

    def _prefill_overlap(self) -> bool:
        return bool(
            self.pipeline.active
            and self.pipeline.prefill_stream is not None
            and getattr(self.runner.attn, "prefill_overlap_ok", False)
            and torch.cuda.is_available()
        )

    def _d2h_tensors(
        self,
        tensors: List[Optional[torch.Tensor]],
        wait_reqs: Optional[List[BeamRequest]] = None,
    ) -> List[Optional[torch.Tensor]]:
        """Copy GPU tensors to pinned host without draining the default stream.

        ``Tensor.cpu()`` on the default stream waits for in-flight 3-pipe
        decode. DMA on ``copy_stream`` + ``Event.synchronize`` only waits
        expand of the finished reqs (SGLang ``beam_copy_stream``).
        """
        out: List[Optional[torch.Tensor]] = []
        # DMA into grow-only pinned staging, then memcpy out after the event:
        # a fresh torch.empty(pin_memory=True) per tensor is a cudaHostAlloc
        # on the finalize path (2 per finished request), which lands straight
        # on tail latency. The post-sync clone() detaches the result from the
        # staging buffer so the next completion cannot clobber it.
        pending: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
        for t in tensors:
            if t is None:
                out.append(None)
                continue
            t = t.detach()
            if t.device.type != "cuda":
                out.append(t)
                continue
            out.append(None)  # filled in after the copy completes
            pin = self._stage.cpu(f"d2h{len(pending)}", int(t.numel()), t.dtype)
            pending.append((pin, t, len(out) - 1))
        if not pending:
            return out
        copy_stream = self.pipeline.copy_stream
        if copy_stream is None or not torch.cuda.is_available():
            for pin, src, oi in pending:
                pin.copy_(src.reshape(-1))
                out[oi] = pin.view(src.shape).clone()
            return out
        if wait_reqs:
            self._wait_reqs_expand_on(copy_stream, wait_reqs)
        expand = self.pipeline.expand_stream
        if expand is not None:
            copy_stream.wait_stream(expand)
        with torch.cuda.stream(copy_stream):
            for pin, src, _ in pending:
                pin.copy_(src.reshape(-1), non_blocking=True)
            done = torch.cuda.Event()
            done.record(copy_stream)
        done.synchronize()
        for pin, src, oi in pending:
            out[oi] = pin.view(src.shape).clone()
        return out

    def _wait_all_pipeline_events(self) -> None:
        stream = self._cuda_stream()
        for store in (self.pipeline.expand_done, self.pipeline.remap_done):
            for ev in list(store.values()):
                self._wait_event(ev, stream)
            store.clear()

    def generation_token_limit(self, max_new_tokens: int) -> int:
        requested = int(max_new_tokens)
        depth = int(getattr(self.valid_path, "max_depth", 0) or 0)
        # Catalog SID depth is the last codebook; extra tokens have no slice.
        if depth > 0 and requested > depth:
            return depth
        return requested

    def _is_three_token_catalog(self) -> bool:
        path = self.valid_path
        return path.active and path.mode == "trie" and path.max_depth == 3

    def _can_use_dual_wisp(self) -> bool:
        return (
            self.device.type == "cuda"
            and self._is_three_token_catalog()
            and self.runner._per_codebook
            and self.runner.lm_head.num_levels == 3
            and not self.config.enable_pipeline
            and not self.config.trie_flush_leaves
            and not self.config.enable_trie_budget
            and not self.config.trie_budget_n_max
        )

    def _result_limit(self, req: BeamRequest) -> int:
        k = self.config.dual_wisp_top_k
        if (
            k
            and self._is_three_token_catalog()
            and req.ignore_eos
            and req.temperature == 0.0
            and self.generation_token_limit(req.max_new_tokens) == 3
        ):
            return min(k, req.beam_width)
        return req.beam_width

    def tokenize_chat(
        self,
        messages: List[Dict[str, Any]],
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> List[int]:
        msgs = list(messages)
        if self.system_prompt and not any(m.get("role") == "system" for m in msgs):
            msgs = [{"role": "system", "content": self.system_prompt}] + msgs
        ids = self.tokenizer.apply_chat(msgs, chat_template_kwargs)
        return self._maybe_append_begin(ids)

    def tokenize_text(self, prompt: str) -> List[int]:
        return self._maybe_append_begin(self.tokenizer.encode(prompt))

    def _maybe_append_begin(self, input_ids: List[int]) -> List[int]:
        if not self.boundary_ids:
            return input_ids
        begin = int(self.boundary_ids[0])
        depth = int(getattr(self.valid_path, "max_depth", 0) or 0)
        if depth <= 0:
            return input_ids
        out = list(input_ids)
        if not out or out[-1] != begin:
            out.append(begin)
        return out

    def generate(
        self,
        prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        input_ids: Optional[Sequence[int]] = None,
        n: Optional[int] = None,
        max_tokens: Optional[int] = None,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> BeamResult:
        return self.generate_many(
            [
                self.make_request(
                    prompt=prompt,
                    messages=messages,
                    input_ids=input_ids,
                    n=n,
                    max_tokens=max_tokens,
                    chat_template_kwargs=chat_template_kwargs,
                )
            ]
        )[0]

    def submit(self, req: BeamRequest) -> None:
        self.inflight.submit(req)

    def has_work(self) -> bool:
        return self.inflight.has_work()

    def step(self) -> None:
        self.inflight.step()

    def run_burst(self, peek: Optional[Callable] = None) -> None:
        self.inflight.run_burst(peek)

    def flush_host(self) -> None:
        self.host_pool.flush()

    def generate_many(
        self,
        requests: List[BeamRequest],
        pull_more: Optional[Callable[..., List[BeamRequest]]] = None,
        fill_wait_s: float = 0.0,
    ) -> List[BeamResult]:
        if not requests:
            return []
        if self.profiler is not None:
            self.profiler.poll()
        self.ensure_cuda_graph()
        collected: Dict[str, BeamResult] = {}
        order: List[str] = []
        prev = self._on_complete

        def on_complete(req: BeamRequest, result: BeamResult) -> None:
            collected[req.rid] = result
            if prev is not None:
                prev(req, result)

        self._on_complete = on_complete
        try:
            with trace_range(f"flashrec.generate_many n={len(requests)}"):
                for req in requests:
                    self.submit(req)
                    order.append(req.rid)
                extra = []
                if pull_more is not None:
                    extra = list(
                        pull_more(
                            used_slots=self.inflight.used_slots()
                            + self.inflight.waiting_slots(),
                            used_reqs=len(self.inflight.waiting)
                            + len(self.inflight.running),
                            wait_s=float(fill_wait_s),
                        )
                        or []
                    )
                for req in extra:
                    self.submit(req)
                    order.append(req.rid)

                def peek() -> None:
                    if pull_more is None:
                        return
                    more = list(
                        pull_more(
                            used_slots=self.inflight.used_slots()
                            + self.inflight.waiting_slots(),
                            used_reqs=len(self.inflight.waiting)
                            + len(self.inflight.running),
                            wait_s=0.0,
                        )
                        or []
                    )
                    for req in more:
                        self.submit(req)
                        order.append(req.rid)

                self.run_burst(peek if pull_more is not None else None)
        finally:
            self.flush_host()
            self._on_complete = prev
        if self.profiler is not None:
            self.profiler.poll()
        return [collected[rid] for rid in order if rid in collected]

    def make_request(
        self,
        prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        input_ids: Optional[Sequence[int]] = None,
        n: Optional[int] = None,
        max_tokens: Optional[int] = None,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
        temperature: Optional[float] = None,
    ) -> BeamRequest:
        if input_ids is not None:
            ids = self._maybe_append_begin([int(x) for x in input_ids])
        elif messages is not None:
            ids = self.tokenize_chat(messages, chat_template_kwargs)
        elif prompt is not None:
            ids = self.tokenize_text(prompt)
        else:
            raise ValueError("provide prompt, messages, or input_ids")
        return BeamRequest(
            input_ids=ids,
            beam_width=int(n if n is not None else self.config.beam_width),
            max_new_tokens=int(
                max_tokens if max_tokens is not None else self.config.max_tokens
            ),
            messages=messages,
            ignore_eos=True,
            length_penalty=float(self.config.length_penalty),
            temperature=max(float(temperature or 0.0), 0.0),
        )

    def _prefill_for_loop(self, reqs: List[BeamRequest]) -> None:
        if not reqs:
            return
        t0 = time.perf_counter()
        try:
            self._prefill_for_loop_impl(reqs)
        finally:
            self.path_stats["prefill_batches"] += 1
            self.path_stats["prefill_requests"] += len(reqs)
            self.path_stats["prefill_s"] += time.perf_counter() - t0

    def _prefill_for_loop_impl(self, reqs: List[BeamRequest]) -> None:
        if not reqs:
            return

        def _run() -> None:
            if self.config.enable_prefill_batch:
                self._prefill_batch(reqs)
            else:
                for req in reqs:
                    self._prefill_batch([req])

        if not self._prefill_overlap():
            try:
                _run()
            except Exception:
                # Prefill pops waiting reqs before this returns. If slot/KV
                # alloc fails mid-wave, free whatever was already reserved or
                # the next wave death-spirals into 500s.
                try:
                    self._free_reqs(reqs)
                except Exception:
                    logger.exception("prefill failure cleanup also failed")
                raise
            return
        ps = self.pipeline.prefill_stream
        if self._last_prefill_ev is not None:
            ps.wait_event(self._last_prefill_ev)
        for store in (self.pipeline.expand_done, self.pipeline.remap_done):
            for ev in store.values():
                if ev is not None:
                    ps.wait_event(ev)
        with torch.cuda.stream(ps):
            _run()
        done = torch.cuda.Event()
        done.record(ps)
        self._last_prefill_ev = done
        for req in reqs:
            req.prefill_done = done

    def _free_reqs(self, reqs: List[BeamRequest]) -> None:
        if not reqs:
            return
        if self._prefill_overlap():
            self._wait_reqs_expand_on(self.pipeline.prefill_stream, reqs)
        else:
            self._wait_reqs_expand(reqs)
        for req in reqs:
            self._free_request(req)

    def _complete_reqs(self, reqs: List[BeamRequest]) -> None:
        if not reqs:
            return
        t0 = time.perf_counter()
        try:
            self._complete_reqs_impl(reqs)
        finally:
            self.path_stats["finalize_batches"] += 1
            self.path_stats["finalize_requests"] += len(reqs)
            self.path_stats["finalize_s"] += time.perf_counter() - t0

    def _complete_reqs_impl(self, reqs: List[BeamRequest]) -> None:
        if not reqs:
            return
        need_free = [
            r
            for r in reqs
            if r.prefill_pool_idx >= 0 or r.beam_pool_indices is not None
        ]
        if need_free:
            self._free_reqs(need_free)
        snap = self._snapshot_finalize(reqs)
        on_complete = self._on_complete

        def emit() -> None:
            results = self._emit_finalize(snap)
            if on_complete is None:
                return
            for req, result in zip(reqs, results):
                on_complete(req, result)

        # Inline emit so HTTP returns this tick. Host-pool detokenize delayed
        # EvalScope replacements until the rest of the 8-wide wave had finished.
        emit()

    def _match_prefix(self, ids: List[int]) -> Tuple[int, List[int]]:
        if self.prefix_cache is None or len(ids) <= 1:
            return 0, []
        hit_len, prefix_kv = self.prefix_cache.match_cpu(ids[:-1])
        return int(hit_len), prefix_kv

    def fill_prefix_kv(self, ids: List[int]) -> int:
        """Prefill ``ids`` into the radix cache and lock them (warmup pin)."""
        if self.prefix_cache is None or not ids:
            return 0
        n = len(ids)
        suffix_kv, suffix_cpu = self.runner.alloc_tokens_cpu(n)
        req_idx = self.runner.alloc_req_one()
        full_kv = torch.tensor(suffix_cpu, dtype=torch.int64, device=self.device)
        self.runner.write_prefill(req_idx, full_kv)
        table = self.runner.req_pool.req_to_token
        batch = ForwardBatch(
            input_ids=torch.tensor(ids, dtype=torch.int64, device=self.device),
            req_pool_indices=torch.tensor(
                [req_idx], dtype=torch.int64, device=self.device
            ),
            seq_lens=torch.tensor([n], dtype=torch.int64, device=self.device),
            seq_lens_cpu=torch.tensor([n], dtype=torch.int64),
            positions=torch.arange(n, dtype=torch.int64, device=self.device),
            out_cache_loc=suffix_kv,
            is_prefill=True,
            extend_prefix_lens=[0],
            extend_seq_lens=[n],
            kv_indices=table[req_idx, :n].to(dtype=torch.int32),
        )
        self.runner.forward(batch)
        canon = self.prefix_cache.insert_cpu(ids, suffix_cpu)
        dups = [a for a, b in zip(suffix_cpu, canon) if a != b]
        if dups:
            self.runner.free_tokens(dups)
        self.prefix_cache.lock(ids)
        self.runner.free_req_slots([req_idx])
        return n

    def _prefill_batch(self, reqs: List[BeamRequest]) -> None:
        with trace_range(f"flashrec.prefill reqs={len(reqs)}"):
            prepared = []
            table = self.runner.req_pool.req_to_token
            kv_writes = []
            for req in reqs:
                ids = list(req.input_ids)
                prompt_len = len(ids)
                if prompt_len <= 0:
                    raise ValueError("empty prompt")
                hit_len, prefix_list = self._match_prefix(ids)
                req.cached_tokens = hit_len
                req.prompt_len = prompt_len
                req.seq_len = prompt_len
                suffix_ids = ids[hit_len:]
                suffix_kv, suffix_cpu = self.runner.alloc_tokens_cpu(len(suffix_ids))
                req_idx = self.runner.alloc_req_one()
                req.prefill_pool_idx = req_idx
                full_cpu = prefix_list + suffix_cpu
                # Attach before later init so a mid-wave slot/KV failure can
                # still return these pages in `_free_request`.
                req.prefill_kv_cpu = list(full_cpu)
                kv_writes.append((full_cpu, table[req_idx, : len(full_cpu)]))
                prepared.append(
                    (req, ids, hit_len, suffix_ids, suffix_kv, None, full_cpu)
                )
            # One pinned H2D for every req's row instead of a pageable
            # torch.tensor(..., device=cuda) per req (host-blocking).
            self._stage.copy_lists(
                "prefill_full_kv", kv_writes, self.device, table.dtype
            )

            suffix_ids_cat = []
            suffix_kv_cat = []
            rows = []
            ext = []
            pfx = []
            pos_host = []
            seq_host = []
            for req, ids, hl, suffix_ids, suffix_kv, full_kv, full_cpu in prepared:
                suffix_ids_cat.extend(suffix_ids)
                suffix_kv_cat.append(suffix_kv)
                rows.append(req.prefill_pool_idx)
                e = len(suffix_ids)
                ext.append(e)
                pfx.append(hl)
                pos_host.extend(range(hl, hl + e))
                seq_host.append(req.prompt_len)
            ids_gpu, _ = self._stage.copy_list(
                "prefill_ids", suffix_ids_cat, self.device, torch.int64
            )
            rows_gpu, _ = self._stage.copy_list(
                "prefill_rows", rows, self.device, torch.int64
            )
            seq_gpu, seq_pin = self._stage.copy_list(
                "prefill_seq", seq_host, self.device, torch.int64
            )
            # One pinned H2D for positions instead of a GPU arange per request,
            # and one triton gather for kv_indices instead of a per-request
            # table slice + cast + cat.
            pos_gpu, _ = self._stage.copy_list(
                "prefill_pos", pos_host, self.device, torch.int64
            )
            kv_gpu = self.runner.gather_kv_indices(
                rows_gpu, seq_host, total=sum(seq_host)
            )
            batch = ForwardBatch(
                input_ids=ids_gpu,
                req_pool_indices=rows_gpu,
                seq_lens=seq_gpu,
                seq_lens_cpu=seq_pin,
                positions=pos_gpu,
                out_cache_loc=torch.cat(suffix_kv_cat),
                is_prefill=True,
                extend_prefix_lens=pfx,
                extend_seq_lens=ext,
                kv_indices=kv_gpu,
            )
            logprobs, cand_ids, _ = self.runner.forward(batch)
            precomputed = self._init_wave_precompute(prepared, logprobs, cand_ids)
            for i, (
                req,
                ids,
                hl,
                suffix_ids,
                suffix_kv,
                full_kv,
                full_cpu,
            ) in enumerate(prepared):
                self._init_after_prefill(
                    req,
                    ids,
                    full_kv,
                    full_cpu,
                    logprobs[i],
                    cand_ids,
                    hit_len=hl,
                    suffix_cpu=full_cpu[hl:],
                    prefix_list=full_cpu[:hl],
                    precomputed=precomputed[i] if precomputed is not None else None,
                )

    def _collect_completed(self, req: BeamRequest):
        completed = list(req.beam_list.completed)
        if not completed and req.beam_list.token_ids is not None:
            completed = req.beam_list.sequences_from_token_ids(
                req.beam_list.cum_logprobs,
                length_penalty=req.length_penalty,
                finish_reason=req.finish_reason,
            )
        completed.sort(key=lambda s: float(s.beam_score or 0.0), reverse=True)
        return completed[: self._result_limit(req)]

    def _snapshot_finalize_dense(self, req: BeamRequest) -> Optional[dict]:
        """Array fast path for the common GenRec finalize: no per-request
        ``completed`` stubs, dense CPU ``token_ids`` of uniform length. Scores,
        ordering, packing (+boundary) and detokenize all run as one numpy pass
        instead of building three Python objects per beam — at beam=512 this
        was ~50ms of GPU-idle scheduler time per 8-wide wave."""
        bl = req.beam_list
        if (
            not _DENSE_FINALIZE
            or bl is None
            or bl.completed
            or bl.token_ids is None
            or bl.cur_len <= 0
            or bl.token_ids.device.type != "cpu"
        ):
            return None
        cur_len = int(bl.cur_len)
        ids = bl.token_ids[:, :cur_len].numpy()
        n = int(ids.shape[0])
        if n == 0:
            return None
        if bl.cum_logprobs is not None:
            lp_t = bl.cum_logprobs
            if lp_t.device.type != "cpu" or int(lp_t.shape[0]) != n:
                return None
            lp = lp_t.numpy().astype(np.float64, copy=False)
        else:
            lp = np.zeros(n, dtype=np.float64)
        scores = lp / (float(cur_len) ** float(req.length_penalty))
        k = min(self._result_limit(req), n)
        order = np.argsort(-scores, kind="stable")[:k]
        ids = ids[order]
        if self.boundary_ids is not None:
            mat = np.empty((k, cur_len + 2), dtype=np.int64)
            mat[:, 0] = int(self.boundary_ids[0])
            mat[:, 1:-1] = ids
            mat[:, -1] = int(self.boundary_ids[1])
        else:
            mat = ids
        finish = req.finish_reason
        if hasattr(finish, "to_json"):
            finish = finish.to_json()
        elif not isinstance(finish, dict):
            finish = {"type": "length"}
        lp_list = lp[order].tolist()
        score_list = scores[order].tolist()
        snap = {
            "prompt_tokens": int(req.prompt_len),
            "cached_tokens": int(req.cached_tokens),
            "packed": mat.tolist(),
            "scores": [(a, b, finish) for a, b in zip(lp_list, score_list)],
        }
        texts = self.tokenizer.decode_matrix(mat)
        if texts is not None:
            snap["texts"] = texts
        return snap

    def _snapshot_finalize(self, reqs: List[BeamRequest]) -> List[dict]:
        """Pull token ids onto CPU on copy_stream before the next prefill."""
        gpu_reqs = [
            r
            for r in reqs
            if r.beam_list is not None
            and not r.beam_list.completed
            and r.beam_list.token_ids is not None
            and getattr(r.beam_list.token_ids, "device", None) is not None
            and r.beam_list.token_ids.device.type == "cuda"
        ]
        if gpu_reqs:
            tensors: List[Optional[torch.Tensor]] = []
            for req in gpu_reqs:
                bl = req.beam_list
                tensors.append(bl.token_ids[:, : bl.cur_len])
                tensors.append(bl.cum_logprobs)
            copied = self._d2h_tensors(tensors, wait_reqs=gpu_reqs)
            idx = 0
            for req in gpu_reqs:
                req.beam_list.token_ids = copied[idx]
                if copied[idx + 1] is not None:
                    req.beam_list.cum_logprobs = copied[idx + 1]
                idx += 2
        snaps: List[dict] = []
        for req in reqs:
            snap = self._snapshot_finalize_dense(req)
            if snap is not None:
                snaps.append(snap)
                continue
            completed = self._collect_completed(req)
            packed: List[List[int]] = []
            scores: List[tuple] = []
            for seq in completed:
                tokens = list(seq.tokens)
                if self.boundary_ids is not None:
                    tokens = [
                        int(self.boundary_ids[0]),
                        *tokens,
                        int(self.boundary_ids[1]),
                    ]
                packed.append(tokens)
                score = seq.beam_score
                if score is None:
                    score = beam_score(
                        float(seq.cum_logprob),
                        max(len(seq.tokens), 1),
                        req.length_penalty,
                    )
                finish = seq.finish_reason
                if hasattr(finish, "to_json"):
                    finish = finish.to_json()
                elif not isinstance(finish, dict):
                    finish = {"type": "length"}
                scores.append((float(seq.cum_logprob), float(score), finish))
            snaps.append(
                {
                    "prompt_tokens": int(req.prompt_len),
                    "cached_tokens": int(req.cached_tokens),
                    "packed": packed,
                    "scores": scores,
                }
            )
        return snaps

    def _emit_finalize(self, snaps: List[dict]) -> List[BeamResult]:
        packed: List[List[int]] = []
        spans: List[Optional[tuple]] = []
        for snap in snaps:
            if "texts" in snap:
                spans.append(None)
                continue
            start = len(packed)
            packed.extend(snap["packed"])
            spans.append((start, len(packed)))
        with trace_range(f"flashrec.finalize reqs={len(snaps)}"):
            decoded = self.tokenizer.batch_decode(packed) if packed else []
        out: List[BeamResult] = []
        for snap, span in zip(snaps, spans):
            texts = snap["texts"] if span is None else decoded[span[0] : span[1]]
            # positional args: kwargs init is measurably slower at 4096 beams/wave
            sequences: List[BeamSequence] = [
                BeamSequence(tokens, lp, score, text, finish)
                for tokens, (lp, score, finish), text in zip(
                    snap["packed"], snap["scores"], texts
                )
            ]
            top = sequences[0] if sequences else BeamSequence(tokens=[], text="")
            out.append(
                BeamResult(
                    text=top.text,
                    output_ids=list(top.tokens),
                    sequences=sequences,
                    prompt_tokens=int(snap["prompt_tokens"]),
                    completion_tokens=sum(len(s.tokens) for s in sequences),
                    cached_tokens=int(snap["cached_tokens"]),
                )
            )
        return out

    def _init_wave_precompute(
        self,
        prepared: List[tuple],
        logprobs: torch.Tensor,
        cand_ids: Optional[torch.Tensor],
    ) -> Optional[List[tuple]]:
        """Batch the per-request init work of a homogeneous prefill wave.

        One topk/mask/select pass + one beam-row alloc + one table copy for
        the whole wave. Returns per-request ``(beam_list, rows, rows_cpu)``
        or None when requests are heterogeneous (caller falls back to the
        per-request path in ``_init_after_prefill``).
        """
        if not prepared or not isinstance(logprobs, torch.Tensor):
            return None
        if logprobs.dim() != 2 or int(logprobs.shape[0]) != len(prepared):
            return None
        reqs = [p[0] for p in prepared]
        bw = int(reqs[0].beam_width)
        cand = int(reqs[0].beam_candidates)
        temp = float(reqs[0].temperature)
        limits = [self.generation_token_limit(r.max_new_tokens) for r in reqs]
        max_new = max(limits[0], int(reqs[0].max_new_tokens))
        for r, limit in zip(reqs, limits):
            if (
                int(r.beam_width) != bw
                or int(r.beam_candidates) != cand
                or float(r.temperature) != temp
                or max(limit, int(r.max_new_tokens)) != max_new
                or limit <= 1
            ):
                return None
        bls = init_from_prefill_batch(
            logprobs,
            beam_width=bw,
            beam_candidates=cand,
            max_new_tokens=max_new,
            prompt_lens=[int(r.prompt_len) for r in reqs],
            valid_path=self.valid_path,
            candidate_token_ids=(
                cand_ids if isinstance(cand_ids, torch.Tensor) else None
            ),
            temperature=temp,
            select_width=self._budget_select_width(bw),
            coverage_tau=self._budget_tau(),
            coverage_n_min=self._budget_floor(bw),
        )
        for r in reqs:
            self._note_live_width(
                1, int(r.beam_width), int(r.live_width), "prefill_batch"
            )
        n = len(reqs)
        all_rows = self.runner.alloc_req_slots(n * bw)
        all_rows_cpu = list(self.runner.req_pool.last_alloc_cpu)
        self.runner.copy_prefill_to_beams_many(
            [int(r.prefill_pool_idx) for r in reqs],
            all_rows.view(n, bw),
            [int(r.prompt_len) for r in reqs],
        )
        return [
            (
                bls[i],
                all_rows[i * bw : (i + 1) * bw],
                all_rows_cpu[i * bw : (i + 1) * bw],
            )
            for i in range(n)
        ]

    def _init_after_prefill(
        self,
        req: BeamRequest,
        ids: List[int],
        full_kv: torch.Tensor,
        full_cpu: List[int],
        logprobs: torch.Tensor,
        cand_ids: Optional[torch.Tensor],
        hit_len: int = 0,
        suffix_cpu: Optional[List[int]] = None,
        prefix_list: Optional[List[int]] = None,
        precomputed: Optional[tuple] = None,
    ) -> None:
        if self.prefix_cache is not None:
            hit = max(int(hit_len), 0)
            # Lock the matched prefix only on the critical path. Insert the
            # prompt into radix on finish (SGLang cache_finished) so unique
            # suffix pages can be reused without a  per-prefill trie walk.
            lock_ids = ids[:hit] if hit > 0 else []
            if lock_ids:
                self.prefix_cache.lock(lock_ids)
                req.radix_lock_tokens = list(lock_ids)
            else:
                req.radix_lock_tokens = None
            req.prefill_kv_cpu = list(full_cpu)
        else:
            req.prefill_kv_cpu = None
            req.prefill_kv_cpu_all = list(full_cpu)
        if precomputed is not None:
            # Wave-batched path: selection, beam rows and the prefill row copy
            # were done once for the whole wave (limit > 1 guaranteed there).
            req.beam_list, req.beam_pool_indices, req.beam_pool_indices_cpu = (
                precomputed
            )
            req.expanded = True
            return
        limit = self.generation_token_limit(req.max_new_tokens)
        req.beam_list = init_from_prefill(
            logprobs,
            beam_width=req.beam_width,
            beam_candidates=req.beam_candidates,
            max_new_tokens=max(limit, req.max_new_tokens),
            prompt_len=req.prompt_len,
            valid_path=self.valid_path,
            candidate_token_ids=(
                cand_ids if isinstance(cand_ids, torch.Tensor) else None
            ),
            temperature=req.temperature,
            select_width=self._budget_select_width(int(req.beam_width)),
            coverage_tau=self._budget_tau(),
            coverage_n_min=self._budget_floor(int(req.beam_width)),
        )
        self._note_live_width(
            1, int(req.beam_width), int(req.live_width), "prefill_single"
        )
        if limit <= 1:
            req.finished = True
            req.finish_reason = FinishReason(type="length", length=req.max_new_tokens)
            req.beam_list.completed = req.beam_list.sequences_from_token_ids(
                req.beam_list.cum_logprobs,
                length_penalty=req.length_penalty,
                finish_reason=req.finish_reason,
            )
            return
        beam_rows = self.runner.alloc_req_slots(req.beam_width)
        beam_rows_cpu = list(self.runner.req_pool.last_alloc_cpu)
        self.runner.copy_prefill_to_beams(
            req.prefill_pool_idx, beam_rows, req.prompt_len
        )
        req.beam_pool_indices = beam_rows
        req.beam_pool_indices_cpu = beam_rows_cpu
        req.expanded = True

    def _expand_groups(
        self,
        groups: List[List[BeamRequest]],
        logprobs: torch.Tensor,
        cand_ids: Optional[torch.Tensor],
    ) -> None:
        per_cb = cand_ids is None and self.runner._per_codebook
        offset = 0
        for group in groups:
            n_rows = sum(int(r.live_width) for r in group)
            sl = logprobs[offset : offset + n_rows]
            if per_cb:
                level = (
                    int(group[0].beam_list.generated_len())
                    if group[0].beam_list is not None
                    else 0
                )
                if self._try_sparse_expand(group, sl, level):
                    offset += n_rows
                    continue
                lp, cids = self.runner.lm_head_level(sl, level)
                self._expand_decode(group, lp, cids)
            else:
                self._expand_decode(group, sl, cand_ids)
            offset += n_rows

    def _want_sparse(self, depth: Optional[int] = None) -> bool:
        if not bool(getattr(self.config, "enable_sparse_lm_head", False)):
            return False
        vp = self.valid_path
        if not vp.active or vp.mode != "trie":
            return False
        outdeg = (
            int(getattr(vp, "_max_outdeg", 0) or 0)
            if depth is None
            else vp.max_outdeg_at_depth(int(depth))
        )
        if self._fused_sparse_score:
            # The fused scorer reads weight rows in place, so wide out-degree
            # costs bandwidth rather than an [rows, outdeg, H] tensor and the
            # sparse_max_outdeg cap does not apply. Its plane is bounded by
            # MAX_DEG, though: past that it would fall back to the reference
            # gather, which is exactly what the cap exists to avoid.
            return 0 < outdeg <= TRIE_BUDGET_MAX_DEG
        cap = int(getattr(self.config, "sparse_max_outdeg", 256) or 256)
        # A dense catalog is capped by construction; a CSR one is not, and
        # ignoring the cap here is what made wide-out-degree catalogs take the
        # [rows, outdeg, H] gather they were meant to skip.
        return 0 < outdeg <= cap

    def _budget_select_width(self, beam_width: int) -> int:
        """First-level selection width. Always the full beam.

        ``trie_budget_n0`` used to *cap* this at 64: n=128/512 beams kept only
        64 first-level SIDs (the wave path without even a coverage check), so
        the correct first code was often gone before decode began. n0 is now
        the coverage floor (``_budget_floor``); the tau prefix decides where
        between floor and beam_width the width actually lands.
        """
        return int(beam_width)

    def _budget_floor(self, beam_width: int) -> int:
        """Lower clamp for the coverage-tau prefix at any level.

        With ``enable_trie_budget`` off this returns ``beam_width``, which
        makes the clamp a no-op — that is what keeps the default path
        bit-identical to the pre-86e5129-forced full-beam decode.
        """
        bw = max(int(beam_width), 1)
        if not bool(getattr(self.config, "enable_trie_budget", False)):
            return bw
        n0 = int(getattr(self.config, "trie_budget_n0", 0) or 0)
        n_min = int(getattr(self.config, "trie_budget_n_min", 16) or 16)
        floor = max(n0, n_min) if n0 > 0 else max(n_min, 1)
        return max(min(floor, bw), 1)

    def _budget_tau(self) -> float:
        if not bool(getattr(self.config, "enable_trie_budget", False)):
            return 0.0
        return float(getattr(self.config, "trie_budget_tau", 0.0) or 0.0)

    def _note_live_width(
        self, level: int, requested: int, live: int, site: str = "unknown"
    ) -> None:
        """Record survivors per SID depth for the trie-budget A/B.

        The paper used "returned 192 of 200" for two different quantities —
        rows the decode step actually drove at an intermediate depth, and
        candidates the request finally returned. Only the second is a quality
        number. Keeping them in separate fields here is what lets the A/B say
        which one moved.
        """
        depth = max(int(level), 1)
        bucket = self._beam_width_by_depth.get(depth)
        if bucket is None:
            bucket = self._beam_width_by_depth[depth] = {
                "observations": 0,
                "requested_sum": 0,
                "live_sum": 0,
                "pruned_sum": 0,
                "live_min": 0,
                "sites": {},
            }
        bucket["observations"] += 1
        bucket["sites"][site] = bucket["sites"].get(site, 0) + 1
        bucket["requested_sum"] += max(int(requested), 0)
        bucket["live_sum"] += max(int(live), 0)
        bucket["pruned_sum"] += max(int(requested) - int(live), 0)
        if bucket["observations"] == 1:
            bucket["live_min"] = max(int(live), 0)
        elif int(live) < int(bucket["live_min"]):
            bucket["live_min"] = max(int(live), 0)

    def beam_width_by_depth(self) -> Dict[str, Dict[str, Any]]:
        """Per-SID-depth requested/live/pruned widths. Snapshot for the A/B."""
        out: Dict[str, Dict[str, Any]] = {}
        for depth, bucket in sorted(self._beam_width_by_depth.items()):
            n = max(int(bucket["observations"]), 1)
            out[str(depth)] = {
                "observations": int(bucket["observations"]),
                "requested_beam_mean": round(float(bucket["requested_sum"]) / n, 4),
                "live_beam_mean": round(float(bucket["live_sum"]) / n, 4),
                "pruned_mean": round(float(bucket["pruned_sum"]) / n, 4),
                "live_beam_min": int(bucket["live_min"]),
                "sites": dict(bucket["sites"]),
            }
        return out

    def _try_sparse_expand(
        self, reqs: List[BeamRequest], hidden: torch.Tensor, level: int
    ) -> bool:
        """Sparse-score + expand over legal trie neighbors."""
        if not reqs:
            return False
        # ``level`` is generated_len, which is also the trie depth of every node
        # in ``node_ids``, so the plane can be sized for this level's widest
        # out-degree instead of the root's.
        if not self._want_sparse(level):
            return False
        if not self.runner.lm_head.ready:
            return False
        # Validate the whole group before mutating any request so a mid-loop
        # failure cannot leave half the group expanded and then fall through
        # to a second dense ``_expand_decode``.
        if any(r.beam_list is None or r.beam_list.node_ids is None for r in reqs):
            return False
        if self._tbb_expand_group(reqs, hidden, level):
            return True
        offset = 0
        for req in reqs:
            live = int(req.live_width)
            h = hidden[offset : offset + live]
            offset += live
            vals, tokens = self._sparse_candidates(
                h, req.beam_list.node_ids, level, req.beam_candidates
            )
            limit = self.generation_token_limit(req.max_new_tokens)
            remain = limit - int(req.beam_list.generated_len())
            select_k = target_select_k(
                int(req.beam_width),
                int(req.beam_list.generated_len()),
                remain,
                int(getattr(self.config, "trie_budget_n0", 0) or 0),
                int(getattr(self.config, "trie_budget_n_max", 0) or 0),
            )
            parents = expand_step(
                req.beam_list,
                tokens,
                vals,
                beam_width=select_k,
                valid_path=self.valid_path,
                stop_token_ids=req.stop_token_ids,
                ignore_eos=req.ignore_eos,
                will_finish=remain <= 1,
                temperature=req.temperature,
                skip_mask=True,
            )
            if parents is not None:
                self._note_live_width(
                    level, int(req.beam_width), int(parents.numel()), "per_request"
                )
            if remain <= 1 or parents is None:
                req.finished = True
                req.finish_reason = FinishReason(
                    type="length", length=req.max_new_tokens
                )
            else:
                self._remap_req(req, parents)
        return True

    def _sparse_candidates(
        self,
        hidden: torch.Tensor,
        nodes: torch.Tensor,
        level: int,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return sorted log probabilities and IDs from the native sparse head."""
        head = self.runner.lm_head
        if self._fused_sparse_score:
            weight, base = head.restricted_weight, head.token_base
            if weight is not None and base is not None:
                scored = self.valid_path.score_neighbors(
                    hidden, weight, nodes, base, depth=level
                )
                if scored is not None:
                    # The fused scorer returns rows in descending order.
                    return scored.logprobs[:, :width], scored.tokens[:, :width]
        tokens, _, mask = self.valid_path.gather_neighbors(nodes)
        logprobs = head.compute_sparse(hidden, tokens, mask)
        if tokens.size(1) > width:
            values, indices = logprobs.topk(width, dim=1)
        else:
            values, indices = logprobs.sort(dim=1, descending=True)
        return values, tokens.gather(1, indices)

    def _tbb_expand_group(
        self, reqs: List[BeamRequest], hidden: torch.Tensor, level: int
    ) -> bool:
        """Whole-group fused-sparse score + batched select/expand.

        One ``score_neighbors`` launch over the concatenated frontier and one
        batched ``expand_group_tbb`` replace the per-request kernel A +
        ``expand_step`` chain (~10 launches per request per step). Requires
        the lock-step invariants the fallback loop tolerates violating:
        deterministic no-EOS decode and one live width / depth / table shape
        across the group. Returns False untouched when they do not hold.
        """
        if not self._fused_sparse_score:
            return False
        w = self.runner.lm_head.restricted_weight
        base = self.runner.lm_head.token_base
        if w is None or base is None:
            return False
        first = reqs[0]
        live = int(first.live_width)
        bw = int(first.beam_width)
        limit = self.generation_token_limit(first.max_new_tokens)
        bl0 = first.beam_list
        gen = int(bl0.generated_len())
        remain = limit - gen
        if remain <= 0 or bl0.token_ids is None or bl0.cum_logprobs is None:
            return False
        width = int(bl0.token_ids.shape[1])
        for r in reqs:
            bl = r.beam_list
            if (
                float(r.temperature) > 0.0
                or (not r.ignore_eos and r.stop_token_ids)
                or int(r.live_width) != live
                or int(r.beam_width) != bw
                or bl.token_ids is None
                or bl.cum_logprobs is None
                or int(bl.generated_len()) != gen
                or int(bl.cur_len) != gen
                or int(bl.token_ids.shape[0]) != live
                or int(bl.token_ids.shape[1]) != width
                or int(bl.cum_logprobs.numel()) != live
                or int(bl.node_ids.numel()) != live
                or self.generation_token_limit(r.max_new_tokens) != limit
            ):
                return False
        nodes_cat = torch.cat([r.beam_list.node_ids.reshape(-1) for r in reqs])
        scored = self.valid_path.score_neighbors(
            hidden, w, nodes_cat, base, depth=level
        )
        if scored is None:
            return False
        select_k = target_select_k(
            bw,
            gen,
            remain,
            int(getattr(self.config, "trie_budget_n0", 0) or 0),
            int(getattr(self.config, "trie_budget_n_max", 0) or 0),
        )
        # Per-step coverage budget (the "budget" in TBB): shrink the surviving
        # width to the ranked prefix holding tau of the reachable leaf mass.
        # Skipped on the final expand, which must fill the full beam.
        tau = self._budget_tau() if remain > 1 else 0.0
        leaf_count = self.valid_path._leaf_count if tau > 0.0 else None
        parents = expand_group_tbb(
            [r.beam_list for r in reqs],
            scored,
            live=live,
            select_k=select_k,
            tau=tau,
            n_min=self._budget_floor(bw),
            leaf_count=leaf_count,
        )
        if parents is None:
            return False
        for req, par in zip(reqs, parents):
            self._note_live_width(level, int(req.beam_width), len(par), "tbb_group")
            if remain <= 1:
                req.finished = True
                req.finish_reason = FinishReason(
                    type="length", length=req.max_new_tokens
                )
            else:
                self._remap_req(req, par)
        return True

    def _ordered_live(
        self, reqs: List[BeamRequest]
    ) -> Tuple[List[BeamRequest], List[List[BeamRequest]]]:
        live = [r for r in reqs if not r.finished]
        groups = group_by_beam_depth(
            live,
            lambda r: int(r.live_width),
            lambda r: (
                int(r.beam_list.generated_len()) if r.beam_list is not None else 0
            ),
        )
        ordered = [r for group in groups for r in group]
        return ordered, groups

    def _decode_tick(self, reqs: List[BeamRequest]) -> None:
        """One scheduler tick: process prior pipe result, launch one pipe (or serial)."""
        live = [r for r in reqs if not r.finished]
        if not live:
            return
        pipe = self.pipeline
        is_fin = lambda r: bool(r.finished)
        if pipe.enabled and (pipe.active or len(live) >= 2):
            if not pipe.active:
                self._wait_pipe_ready(None)
                pipe.try_materialize(live, is_fin)
            if pipe.active:
                pipe.sync_pipes_from_running(live, is_fin)
                pipe.try_dematerialize(
                    is_fin, wait_events=self._wait_all_pipeline_events
                )
                if pipe.active:
                    self._decode_one_pipe()
                    return
        self._decode_one_step(live)

    def _decode_one_pipe(self) -> None:
        pipe = self.pipeline

        def process(launch: _DecodeLaunch) -> None:
            self._process_pipe_result(launch)

        batch = pipe.get_next(process, lambda r: bool(r.finished))
        if batch is None:
            # Do not drain_all or serial-forward leftover live reqs. That path
            # launched the full conc=8 / 400-row batch and killed 3-pipe overlap.
            return
        launch = self._launch_pipe_forward(batch, pipe.current_pipe_id)
        if launch is None:
            return
        pipe.enqueue(pipe.current_pipe_id, launch)

    @torch.inference_mode()
    def _unary_finish_live(self, reqs: List[BeamRequest]) -> List[BeamRequest]:
        """Finish eligible requests in place before decode and return the rest."""
        enabled = bool(getattr(self.config, "enable_unary_finish", True))
        flush_leaves = int(getattr(self.config, "trie_flush_leaves", 0) or 0)
        vp = self.valid_path
        trie_ok = vp is not None and vp.active and vp.mode == "trie"
        use_leaf = flush_leaves > 0 and trie_ok
        use_unary = enabled and trie_ok

        if not (use_unary or use_leaf):
            return [req for req in reqs if not req.finished]

        suffix_bounds = getattr(vp, "_max_unary_suffix_len_by_depth", None)
        candidates = []
        for req in reqs:
            if req.finished or req.temperature > 0.0:
                continue
            bl = req.beam_list
            if bl is None or bl.node_ids is None or bl.token_ids is None:
                continue
            if not bl.node_ids.numel():
                continue
            depth = bl.generated_len()
            limit = self.generation_token_limit(req.max_new_tokens)
            remain = limit - depth
            unary = use_unary and remain > 0
            if unary and suffix_bounds is not None and 0 <= depth < len(suffix_bounds):
                # Valid frontier IDs represent prefixes of the generated length.
                unary = remain <= suffix_bounds[depth]
            leaf = use_leaf and remain >= 2
            if unary or leaf:
                candidates.append(
                    (req, bl.node_ids.reshape(-1), limit, remain, unary, leaf)
                )

        if not candidates or not vp.ensure_unary_tables(candidates[0][1].device):
            return [req for req in reqs if not req.finished]

        suffix = vp._unary_suffix_len if any(c[4] for c in candidates) else None
        leaves = vp._leaf_count if any(c[5] for c in candidates) else None
        min_suffix = leaf_ok = None
        if suffix is not None or leaves is not None:
            widths = [nodes.numel() for _, nodes, *_ in candidates]
            nodes = torch.cat([nodes for _, nodes, *_ in candidates]).to(torch.int64)
            safe = nodes.clamp(0, vp._outdeg.numel() - 1)
            valid = nodes == safe
            checks = []
            if suffix is not None:
                checks.append(suffix[safe].masked_fill_(~valid, 0))
            if leaves is not None:
                checks.append((valid & (leaves[safe] <= flush_leaves)).to(torch.int32))
            rows = torch.stack(checks) if len(checks) > 1 else checks[0].unsqueeze(0)
            # Widths are known on the host. Reduce contiguous rows without
            # uploading segment IDs or deriving an output shape on the GPU.
            if min(widths) == max(widths):
                reduced = rows.view(len(checks), len(widths), widths[0]).amin(dim=2)
            else:
                reduced = torch.stack(
                    [part.amin(dim=1) for part in rows.split(widths, dim=1)], dim=1
                )
            host = reduced.cpu().tolist()
            min_suffix = host[0] if suffix is not None else None
            leaf_ok = host[-1] if leaves is not None else None

        for i, (req, _, limit, remain, unary, leaf) in enumerate(candidates):
            if unary and (min_suffix is None or min_suffix[i] >= remain):
                if try_unary_finish_request(
                    req, vp, limit, gate=True if min_suffix is not None else None
                ):
                    continue
            if leaf and leaf_ok is not None and leaf_ok[i]:
                try_leaf_flush(req, vp, limit, flush_leaves)
        return [req for req in reqs if not req.finished]

    def _launch_pipe_forward(
        self, reqs: List[BeamRequest], pipe_id: Optional[int]
    ) -> Optional[_DecodeLaunch]:
        self._wait_pipe_ready(pipe_id)
        for req in reqs:
            ev = getattr(req, "prefill_done", None)
            if ev is not None:
                self._wait_event(ev)
                req.prefill_done = None
        live = self._unary_finish_live(reqs)
        if not live:
            return None
        ordered, _ = self._ordered_live(live)
        with trace_range(f"flashrec.pipe_fwd pipe={pipe_id} reqs={len(ordered)}"):
            logprobs, cands, fused = self._forward_decode(ordered)
        replay_done = None
        if torch.cuda.is_available():
            replay_done = torch.cuda.Event()
            replay_done.record()
        return _DecodeLaunch(
            reqs=ordered,
            logprobs=logprobs,
            cand_ids=cands,
            pipe_id=pipe_id,
            replay_done=replay_done,
            fused=fused,
        )

    def _run_expand_overlap(
        self,
        apply_fn: Callable[[], None],
        replay_done: Optional[torch.cuda.Event],
        pipe_id: Optional[int],
    ) -> None:
        t0 = time.perf_counter()
        try:
            self._run_expand_overlap_impl(apply_fn, replay_done, pipe_id)
        finally:
            self.path_stats["expand_s"] += time.perf_counter() - t0

    def _run_expand_overlap_impl(
        self,
        apply_fn: Callable[[], None],
        replay_done: Optional[torch.cuda.Event],
        pipe_id: Optional[int],
    ) -> None:
        """Expand on expand_stream; KV remap on copy_stream (SGLang beam_copy)."""
        expand_stream = self.pipeline.expand_stream
        overlap = (
            expand_stream is not None
            and torch.cuda.is_available()
            and isinstance(expand_stream, torch.cuda.Stream)
        )

        def _apply_with_pipe() -> None:
            prev = self._expand_pipe_id
            self._expand_pipe_id = pipe_id
            try:
                apply_fn()
            finally:
                self._expand_pipe_id = prev

        if not overlap:
            if replay_done is not None:
                self._wait_event(replay_done)
            _apply_with_pipe()
            return
        self._pending_remaps.clear()
        self._defer_remap = True
        try:
            if replay_done is not None:
                expand_stream.wait_event(replay_done)
            with torch.cuda.stream(expand_stream):
                _apply_with_pipe()
        finally:
            self._defer_remap = False
        ev = torch.cuda.Event()
        ev.record(expand_stream)
        self.pipeline.expand_done[pipe_id] = ev
        copy_stream = self.pipeline.copy_stream
        remap_stream = copy_stream if copy_stream is not None else expand_stream
        if self._pending_remaps:
            remap_stream.wait_event(ev)
            with torch.cuda.stream(remap_stream):
                self._flush_pending_remaps()
            remap_ev = torch.cuda.Event()
            remap_ev.record(remap_stream)
            self.pipeline.remap_done[pipe_id] = remap_ev
        else:
            self.pipeline.remap_done[pipe_id] = ev

    def _process_pipe_result(self, launch: _DecodeLaunch) -> None:
        def _apply() -> None:
            if launch.fused is not None:
                self._apply_fused(launch.reqs, launch.fused)
                return
            # Regroup with the same key _ordered_live used to lay out the
            # forward rows (live_width, generated_len). Keying on beam_width
            # merges requests whose live rows are not contiguous in
            # ``launch.logprobs``, and the per-group offset then reads
            # another request's rows.
            groups = group_by_beam_depth(
                launch.reqs,
                lambda r: int(r.live_width),
                lambda r: (
                    int(r.beam_list.generated_len()) if r.beam_list is not None else 0
                ),
            )
            self._expand_groups(groups, launch.logprobs, launch.cand_ids)

        self._run_expand_overlap(_apply, launch.replay_done, launch.pipe_id)

    def _decode_one_step(self, reqs: List[BeamRequest]) -> None:
        """Serial decode: one forward over all live reqs (conc=1 / pipeline off)."""
        self._wait_pipe_ready(None)
        live = self._unary_finish_live(reqs)
        if not live:
            return
        if self._dual_wisp is not None and self._dual_wisp.try_decode(live):
            live = [req for req in live if not req.finished]
            if not live:
                return
        ordered, groups = self._ordered_live(live)
        with trace_range(
            f"flashrec.decode_step reqs={len(ordered)} groups={len(groups)}"
        ):
            logprobs, cands, fused = self._forward_decode(ordered)
            replay_done = None
            if torch.cuda.is_available():
                replay_done = torch.cuda.Event()
                replay_done.record()

            def _apply() -> None:
                if fused is not None:
                    self._apply_fused(ordered, fused)
                    return
                self._expand_groups(groups, logprobs, cands)

            self._run_expand_overlap(_apply, replay_done, None)

    def _forward_decode(self, reqs: List[BeamRequest]):
        device = self.device
        # Trim tok_srcs to live_width to match the rows we drive. last_tokens
        # may be allocated at beam_width (e.g. right after prefill, before
        # _budget_prune has run), but decode only sees live_width rows.
        tok_srcs: List[torch.Tensor] = []
        for req in reqs:
            tok = req.beam_list.last_tokens.to(device=device, dtype=torch.int64)
            lw = int(req.live_width)
            if lw > 0 and tok.shape[0] != lw:
                tok_srcs.append(tok[:lw])
            else:
                tok_srcs.append(tok)
        # Wave cache: pool_rows persists across decode steps within the same wave.
        # _wave_seq_base holds seq_len at wave start; step counter gives O(1)
        # position/seq_lens computation without rebuilding Python lists or H2D.
        # Key on rid, not id(): CPython recycles addresses, so a freed request's
        # id() can reappear on a new one and make it inherit the previous wave's
        # _wave_step/_wave_seq_base -- decode then starts mid-sequence.
        reqs_key = tuple(r.rid for r in reqs)
        live_key = tuple(int(r.live_width) for r in reqs)
        # Invalidate the wave row cache when live_width changes between
        # steps — otherwise n_rows stays at the previous width and staging
        # copy_rows blows up.
        wave_hit = (
            self._wave_reqs_key == reqs_key
            and self._wave_pool_rows is not None
            and getattr(self, "_wave_live_key", None) == live_key
        )
        if wave_hit:
            pool_rows = self._wave_pool_rows
            n_rows = self._wave_n_rows
            self._wave_step += 1
        else:
            row_srcs = [req.beam_pool_indices.to(device=device) for req in reqs]
            n_rows = int(sum(int(t.numel()) for t in tok_srcs))
            # Use live_width (=last_tokens.shape[0]) rather than beam_width.
            # beam_pool_indices is allocated at the requested width and can be
            # longer than the rows decode actually drives. Truncate each
            # request's pool rows to its live_width and rebuild seq_base so the
            # wave cache matches the rows we drive.
            trimmed: List[torch.Tensor] = []
            for r, rows in zip(reqs, row_srcs):
                lw = int(r.live_width)
                if rows.shape[0] != lw:
                    trimmed.append(rows[:lw])
                else:
                    trimmed.append(rows)
            pool_rows = self._stage.copy_rows("dec_rows", trimmed, device, torch.int64)
            seq_base: List[int] = []
            for req in reqs:
                seq_base.extend([int(req.seq_len)] * int(req.live_width))
            seq_base_gpu, _ = self._stage.copy_list(
                "_wave_base", seq_base, device, torch.int64
            )
            self._wave_pool_rows = pool_rows
            self._wave_seq_base = seq_base_gpu
            self._wave_seq_base_sum = int(sum(seq_base))
            self._wave_reqs_key = reqs_key
            self._wave_live_key = live_key
            self._wave_n_rows = n_rows
            self._wave_step = 0
            # Reused every decode step of the wave; rebuilding an n_rows-long
            # Python list per step is pure interpreter churn.
            self._wave_ones = [1] * n_rows
            self._wave_cascade_l0 = None
            self._wave_cascade_l1 = None
        step = self._wave_step
        pack = bool(getattr(self.config, "enable_decode_pack", True))
        if pack:
            self.path_stats["decode_token_pack_batches"] += 1
        else:
            self.path_stats["decode_token_cat_batches"] += 1
            last_tokens = torch.cat(tok_srcs)
        out_cache = self.runner.alloc_tokens(n_rows)
        out_cache_cpu = self.runner.kv_pool.last_alloc_cpu
        table = self.runner.req_pool.req_to_token
        # Batched write_decode: column index = seq_base + step (positions where new KV is written)
        col_idx = self._wave_seq_base[:n_rows] + step
        table[pool_rows.to(dtype=torch.int64), col_idx] = out_cache.to(
            dtype=table.dtype
        ).view(-1)
        offset = 0
        for req in reqs:
            lw = int(req.live_width)
            req.beam_list.record_owned_decode_kv_cpu(
                out_cache_cpu[offset : offset + lw]
            )
            offset += lw
        for req in reqs:
            req.seq_len += 1
        graph = self.runner.graph
        # Per-level graphs bake the codebook logits + expand into one capture
        # and do not take a CascadeMeta, so _try_level_forward ignores anything
        # built below. Try it first: with --enable-cascade-attention on, packing
        # the static buffers and building the cascade index tables (a CPU
        # index_select + cat over req_to_token, every step) was pure waste and
        # cost 3.2x on p50 at beam=1000.
        level_t0 = time.perf_counter()
        with torch.inference_mode():
            with trace_range(f"flashrec.decode_fwd reqs={len(reqs)}"):
                level_result = self._try_level_forward(
                    reqs,
                    n_rows,
                    pool_rows,
                    out_cache,
                    step,
                    pack,
                    tok_srcs,
                )
                if level_result is not None:
                    self._account_decode(
                        n_rows,
                        len(reqs),
                        kind="level_graph",
                        cascade=False,
                        expand_graph=bool(
                            self.config.enable_graph_expand
                            and self.config.enable_fused_expand
                        ),
                        elapsed=time.perf_counter() - level_t0,
                    )
                    return level_result
        # Cascade decode reads each request's prompt KV once per step instead
        # of once per beam row. When a cascade CUDA graph was captured for this
        # padded batch size (and the request count fits the dummy slot), pack
        # into the static buffers and replay that graph; otherwise eager cascade.
        cascade_on = (
            bool(getattr(self.config, "enable_cascade_attention", False))
            and n_rows >= int(getattr(self.config, "cascade_min_rows", 128))
            and bool(getattr(self.runner.attn, "supports_cascade", False))
        )
        graph_ok = graph is not None and graph.can_replay(n_rows)
        cascade_graph = (
            cascade_on and graph_ok and graph.can_replay_cascade(n_rows, len(reqs))
        )
        packed = (
            graph.buffers_for(n_rows)
            if graph_ok and (not cascade_on or cascade_graph)
            else None
        )
        want_expand = False
        with torch.inference_mode():
            if packed is not None:
                _, buf = packed
                raw = n_rows
                if pack:
                    last_tokens = self._stage.copy_rows(
                        "dec_tok",
                        tok_srcs,
                        device,
                        torch.int64,
                        dest=buf["input_ids"][:raw],
                    )
                else:
                    buf["input_ids"][:raw].copy_(
                        last_tokens.view(-1)[:raw], non_blocking=True
                    )
                buf["req_pool"][:raw].copy_(pool_rows[:raw], non_blocking=True)
                buf["out_loc"][:raw].copy_(out_cache.view(-1)[:raw], non_blocking=True)
                # positions = base + step; seq_lens = base + step + 1
                torch.add(self._wave_seq_base[:raw], step, out=buf["positions"][:raw])
                torch.add(
                    self._wave_seq_base[:raw], step + 1, out=buf["seq_lens"][:raw]
                )
                buf["seq_lens_cpu"][:raw].copy_(
                    buf["seq_lens"][:raw], non_blocking=True
                )
                seq_after_total = self._wave_seq_base_sum + raw * (step + 1)
                with trace_range(f"flashrec.gather_kv rows={raw}"):
                    kv_indices = self.runner.gather_kv_indices(
                        pool_rows,
                        buf["seq_lens"][:raw],
                        out=buf["kv_indices"],
                        total=seq_after_total,
                    )
                want_expand = self._can_graph_expand(reqs, n_rows)
                if cascade_on and want_expand:
                    want_expand = graph.can_replay_cascade_expand(n_rows)
                if want_expand:
                    self._pack_graph_expand(reqs, buf)
                cascade = self._build_cascade_meta(reqs, n_rows) if cascade_on else None
                batch = ForwardBatch(
                    input_ids=buf["input_ids"][:raw],
                    req_pool_indices=buf["req_pool"][:raw],
                    seq_lens=buf["seq_lens"][:raw],
                    seq_lens_cpu=buf["seq_lens_cpu"][:raw],
                    positions=buf["positions"][:raw],
                    out_cache_loc=buf["out_loc"][:raw],
                    is_prefill=False,
                    extend_prefix_lens=None,
                    extend_seq_lens=self._wave_ones,
                    kv_indices=kv_indices,
                    buffers_ready=True,
                    want_expand=want_expand,
                    cascade=cascade,
                )
            else:
                if pack:
                    last_tokens = self._stage.copy_rows(
                        "dec_tok", tok_srcs, device, torch.int64
                    )
                positions_gpu = self._wave_seq_base + step
                seq_gpu = self._wave_seq_base + (step + 1)
                seq_after_total = self._wave_seq_base_sum + n_rows * (step + 1)
                with trace_range(f"flashrec.gather_kv rows={n_rows}"):
                    kv_indices = self.runner.gather_kv_indices(
                        pool_rows, seq_gpu, total=seq_after_total
                    )
                cascade = self._build_cascade_meta(reqs, n_rows) if cascade_on else None
                batch = ForwardBatch(
                    input_ids=last_tokens,
                    req_pool_indices=pool_rows,
                    seq_lens=seq_gpu,
                    seq_lens_cpu=seq_gpu,
                    positions=positions_gpu,
                    out_cache_loc=out_cache,
                    is_prefill=False,
                    extend_prefix_lens=None,
                    extend_seq_lens=self._wave_ones,
                    kv_indices=kv_indices,
                    cascade=cascade,
                )
            kind = "graph" if packed is not None else "eager"
            expand_graph = bool(packed is not None and want_expand)
            t0 = time.perf_counter()
            with trace_range(f"flashrec.decode_fwd reqs={len(reqs)}"):
                decoded = self.runner.forward(batch)
            self._account_decode(
                n_rows,
                len(reqs),
                kind=kind,
                cascade=cascade is not None,
                expand_graph=expand_graph,
                elapsed=time.perf_counter() - t0,
            )
            return decoded

    def _try_level_forward(
        self,
        reqs: List[BeamRequest],
        n_rows: int,
        pool_rows: torch.Tensor,
        out_cache: torch.Tensor,
        step: int,
        pack: bool,
        tok_srcs: List[torch.Tensor],
    ):
        """Try per-level CUDA graph (model_fwd + lm_head + expand).

        Returns ``(logprobs, cand_ids, fused)`` on success, or ``None`` to
        fall through to the base forward path.
        """
        if not bool(getattr(self.config, "enable_level_graph", True)):
            return None
        graph = self.runner.graph
        if graph is None or not graph.level_specs:
            return None
        if not reqs:
            return None
        bw = int(self.config.beam_width)
        if bw <= 0 or n_rows % bw != 0:
            return None
        if len(reqs) != n_rows // bw:
            return None
        depths = set()
        for req in reqs:
            if int(req.beam_width) != bw:
                return None
            if not req.ignore_eos or req.temperature > 0.0:
                return None
            bl = req.beam_list
            if bl is None or bl.node_ids is None or bl.token_ids is None:
                return None
            if bl.cum_logprobs is None:
                return None
            depths.add(int(bl.generated_len()))
        if len(depths) != 1:
            return None
        level = depths.pop()
        if not graph.can_replay_level(n_rows, level):
            return None
        bs = graph.pad_bs(n_rows)
        key = (bs, level)
        buf = graph.static_level.get(key)
        if buf is None:
            return None
        lspec = graph.level_specs[level]
        width = int(lspec.expand_spec.width)
        for req in reqs:
            bl = req.beam_list
            if int(bl.token_ids.shape[0]) != bw or int(bl.token_ids.shape[-1]) != width:
                return None

        device = self.device
        raw = n_rows
        if pack:
            self._stage.copy_rows(
                "dec_tok_lv",
                tok_srcs,
                device,
                torch.int64,
                dest=buf["input_ids"][:raw],
            )
        else:
            last_tokens = torch.cat(tok_srcs)
            buf["input_ids"][:raw].copy_(last_tokens.view(-1)[:raw], non_blocking=True)
        buf["req_pool"][:raw].copy_(pool_rows[:raw], non_blocking=True)
        buf["out_loc"][:raw].copy_(out_cache.view(-1)[:raw], non_blocking=True)
        torch.add(self._wave_seq_base[:raw], step, out=buf["positions"][:raw])
        torch.add(self._wave_seq_base[:raw], step + 1, out=buf["seq_lens"][:raw])
        buf["seq_lens_cpu"][:raw].copy_(buf["seq_lens"][:raw], non_blocking=True)
        seq_after_total = self._wave_seq_base_sum + raw * (step + 1)
        with trace_range(f"flashrec.gather_kv_lv rows={raw}"):
            kv_indices = self.runner.gather_kv_indices(
                pool_rows,
                buf["seq_lens"][:raw],
                out=buf["kv_indices"],
                total=seq_after_total,
            )
        self._pack_level_expand(reqs, buf, level)
        batch = ForwardBatch(
            input_ids=buf["input_ids"][:raw],
            req_pool_indices=buf["req_pool"][:raw],
            seq_lens=buf["seq_lens"][:raw],
            seq_lens_cpu=buf["seq_lens_cpu"][:raw],
            positions=buf["positions"][:raw],
            out_cache_loc=buf["out_loc"][:raw],
            is_prefill=False,
            extend_prefix_lens=None,
            extend_seq_lens=self._wave_ones,
            kv_indices=kv_indices,
            buffers_ready=True,
            codebook_level=level,
        )
        return self.runner.forward(batch)

    def _pack_level_expand(
        self, reqs: List[BeamRequest], buf: dict, level: int
    ) -> None:
        """Pack expand buffers for per-level graph with node ID remapping."""
        with trace_range(f"flashrec.pack_level_expand reqs={len(reqs)} level={level}"):
            n = len(reqs)
            n_pad = int(buf["exp_n"])
            device = self.device
            graph = self.runner.graph
            torch.stack(
                [
                    r.beam_list.cum_logprobs.to(device=device, dtype=torch.float32)
                    for r in reqs
                ],
                out=buf["exp_cum"][:n],
            )
            if graph is not None:
                tok_src, tok_dst, node_src, node_dst = graph.expand_io(buf, n)
            else:
                tok_src, tok_dst = buf["exp_tok_in"][:n], buf["exp_tok_out"]
                node_src, node_dst = buf["exp_nodes"][:n], buf["exp_node_out"]
            self._detach_plane_aliases(tok_dst, reqs, "token_ids")
            self._detach_plane_aliases(node_dst, reqs, "node_ids")
            tok_rows = [
                r.beam_list.token_ids.to(device=device, dtype=torch.int64) for r in reqs
            ]
            if not rows_alias_stack(tok_rows, tok_src):
                torch.stack(tok_rows, out=tok_src)
            node_rows = [
                r.beam_list.node_ids.to(device=device, dtype=torch.int64) for r in reqs
            ]
            offset = 0
            if self._level_node_offsets and level < len(self._level_node_offsets):
                offset = int(self._level_node_offsets[level])
            # Local-id remap is in-place on node_src. If that plane is a live
            # stolen view, subtract would corrupt global node ids held by
            # beam_list; clone the live rows off the graph plane first.
            if offset != 0 and rows_alias_stack(node_rows, node_src):
                for req in reqs:
                    bl = req.beam_list
                    if bl is not None and bl.node_ids is not None:
                        bl.node_ids = bl.node_ids.clone()
                node_rows = [
                    r.beam_list.node_ids.to(device=device, dtype=torch.int64)
                    for r in reqs
                ]
            if not rows_alias_stack(node_rows, node_src):
                torch.stack(node_rows, out=node_src)
            if offset != 0:
                valid = node_src[:n] >= 0
                node_src[:n] = torch.where(valid, node_src[:n] - offset, node_src[:n])
            cols = [int(r.beam_list.cur_len) for r in reqs]
            self._stage.copy_list(
                "exp_col_lv", cols, device, torch.int32, dest=buf["exp_col"][:n]
            )
            buf["exp_do"][:n].fill_(1)
            if n_pad > n:
                buf["exp_do"][n:n_pad].zero_()
                buf["exp_col"][n:n_pad].zero_()

    def _build_cascade_meta(
        self, reqs: List[BeamRequest], n_rows: int
    ) -> Optional[CascadeMeta]:
        """Index tables for two-level cascade decode (see ``CascadeMeta``).

        Level 0 (shared prompt pages, identical across a request's beam rows
        after ``copy_prefill_to_beams``) is keyed on ``prompt_len`` — not the
        wave-start seq_len, which after a mid-wave rebuild (narrowing) already
        counts decode steps whose pages are per-beam, not shared. indptr
        arrays live on CPU (plan is host work); indices stay on GPU.

        Level-1 qo_indptr / last_page_len are constant for a wave (n_rows
        fixed). kv_indptr is ``arange * dec_len`` when every row shares the
        same decode depth (lockstep). Prompt-homogeneous waves gather L1
        pages in one ``index_select``.
        """
        table = self.runner.req_pool.req_to_token
        l0 = self._wave_cascade_l0
        if l0 is None:
            qo0 = [0]
            kv0 = [0]
            idx0: List[torch.Tensor] = []
            for req in reqs:
                rows_cpu = req.beam_pool_indices_cpu
                if not rows_cpu:
                    return None
                pl = int(req.prompt_len)
                if pl <= 0:
                    return None
                # live_width, not the allocated beam_width. Trie-budget and
                # sparse top-k shrink the driven rows before the first decode
                # step; L1 is sized to that live count, and a stale L0 width
                # makes the cascade CUDA-graph plan reject the batch.
                qo0.append(qo0[-1] + int(req.live_width))
                kv0.append(kv0[-1] + pl)
                idx0.append(table[int(rows_cpu[0]), :pl])
            l0 = (
                torch.tensor(qo0, dtype=torch.int32),
                torch.tensor(kv0, dtype=torch.int32),
                torch.cat(idx0).contiguous() if len(idx0) > 1 else idx0[0].contiguous(),
                torch.ones(len(reqs), dtype=torch.int32),
            )
            self._wave_cascade_l0 = l0
        qo0_t, kv0_t, idx0_t, last0 = l0
        prompt_lens = [int(r.prompt_len) for r in reqs]
        dec_lens = [int(r.seq_len) - int(r.prompt_len) for r in reqs]
        if any(d <= 0 or r.beam_pool_indices is None for d, r in zip(dec_lens, reqs)):
            return None
        l1 = self._wave_cascade_l1
        if l1 is None or int(l1[0].numel()) != n_rows + 1:
            l1 = (
                torch.arange(n_rows + 1, dtype=torch.int32),
                torch.ones(n_rows, dtype=torch.int32),
            )
            self._wave_cascade_l1 = l1
        qo1_t, last1 = l1
        same_dec = len(set(dec_lens)) == 1
        if same_dec:
            kv1_t = qo1_t * int(dec_lens[0])
        else:
            kv1 = [0]
            for req, d in zip(reqs, dec_lens):
                base = kv1[-1]
                kv1.extend(base + d * (i + 1) for i in range(int(req.live_width)))
            kv1_t = torch.tensor(kv1, dtype=torch.int32)
        same_prompt = len(set(prompt_lens)) == 1
        pool = self._wave_pool_rows
        if (
            same_dec
            and same_prompt
            and pool is not None
            and int(pool.numel()) >= n_rows
        ):
            pl = int(prompt_lens[0])
            d = int(dec_lens[0])
            rows = pool.view(-1)[:n_rows]
            if rows.dtype != torch.int64:
                rows = rows.to(dtype=torch.int64)
            idx1 = table.narrow(1, pl, d).index_select(0, rows).reshape(-1)
        else:
            idx1_parts: List[torch.Tensor] = []
            for req, pl, d in zip(reqs, prompt_lens, dec_lens):
                rows = req.beam_pool_indices.view(-1)
                lw = int(req.live_width)
                if int(rows.shape[0]) != lw:
                    rows = rows[:lw]
                if rows.dtype != torch.int64:
                    rows = rows.to(dtype=torch.int64)
                idx1_parts.append(
                    table.narrow(1, pl, d).index_select(0, rows).reshape(-1)
                )
            idx1 = torch.cat(idx1_parts) if len(idx1_parts) > 1 else idx1_parts[0]
        return CascadeMeta(
            qo_indptr=[qo0_t, qo1_t],
            kv_indptr=[kv0_t, kv1_t],
            kv_indices=[idx0_t, idx1],
            last_page_len=[last0, last1],
        )

    def _expand_decode(
        self,
        reqs: List[BeamRequest],
        logprobs: torch.Tensor,
        cand_ids: Optional[torch.Tensor],
    ) -> None:
        with trace_range(f"flashrec.expand reqs={len(reqs)}"):
            self._expand_decode_body(reqs, logprobs, cand_ids)

    def _expand_decode_body(
        self,
        reqs: List[BeamRequest],
        logprobs: torch.Tensor,
        cand_ids: Optional[torch.Tensor],
    ) -> None:
        offset = 0
        use_fused = (
            self.config.enable_fused_expand
            and self.valid_path.active
            and self.valid_path.mode == "trie"
            # Fused kernels need the dense allow/next tables; large (CSR-only)
            # tries take the eager per-request path below.
            and (
                self.valid_path._allow_table is not None
                or (
                    self.valid_path._csr_rowptr is not None
                    and self.device.type == "cuda"
                )
            )
            and all(r.ignore_eos for r in reqs)
            # Fused CUDA select has no Gumbel-noise hook; sampled requests take
            # the eager per-request path below.
            and all(r.temperature <= 0.0 for r in reqs)
        )
        if use_fused and len(reqs) >= 1:
            try:
                self._expand_fused(reqs, logprobs, cand_ids)
                self.path_stats["fused_expand_batches"] += 1
                return
            except Exception:
                self.path_stats["fused_expand_fallback_batches"] += 1
                logger.debug("fused expand fallback", exc_info=True)
        self.path_stats["eager_expand_batches"] += 1
        for req in reqs:
            bw = int(req.beam_width)
            topk = trie_candidate_width(
                req.beam_width, int(logprobs.shape[1]), self.valid_path.active
            )
            row = logprobs[offset : offset + bw]
            # Temperature rescaling must see the full row (renormalization is
            # only exact over the whole candidate vocabulary), so it happens
            # before the per-row top-k truncation.
            row = apply_temperature(row, req.temperature)
            if row.shape[1] <= topk:
                vals, idx = torch.sort(row, dim=1, descending=True)
            else:
                vals, idx = torch.topk(row, topk, dim=1, largest=True, sorted=True)
            tokens = cand_ids[idx] if isinstance(cand_ids, torch.Tensor) else idx
            self._apply_expand(req, tokens, vals)
            offset += bw

    def _ws_for_expand(self) -> GenrecFusedWorkspace:
        pid = self._expand_pipe_id
        if pid is None:
            return self._fused_ws
        ws = self._fused_ws_pipe.get(pid)
        if ws is None:
            ws = GenrecFusedWorkspace()
            self._fused_ws_pipe[pid] = ws
        return ws

    def _expand_fused(
        self,
        reqs: List[BeamRequest],
        logprobs: torch.Tensor,
        cand_ids: Optional[torch.Tensor],
    ) -> None:
        n = len(reqs)
        bw = int(reqs[0].beam_width)
        topk = trie_candidate_width(bw, int(logprobs.shape[1]), self.valid_path.active)
        stacked = logprobs.view(n, bw, -1)
        if stacked.shape[-1] > topk:
            vals, idx = torch.topk(stacked, topk, dim=-1, largest=True, sorted=True)
        else:
            vals, idx = torch.sort(stacked, dim=-1, descending=True)
        tokens = cand_ids[idx] if isinstance(cand_ids, torch.Tensor) else idx
        ws = self._ws_for_expand()
        cum = ws.get("cum_in", (n, bw), torch.float32, self.device)
        width = int(reqs[0].beam_list.token_ids.shape[-1])
        token_ids = pick_pingpong_stack(
            ws,
            "tok",
            [r.beam_list.token_ids for r in reqs],
            (n, bw, width),
            torch.int64,
            self.device,
        )
        has_nodes = reqs[0].beam_list.node_ids is not None
        node_ids = None
        if has_nodes:
            node_ids = pick_pingpong_stack(
                ws,
                "node",
                [r.beam_list.node_ids for r in reqs],
                (n, bw),
                torch.int64,
                self.device,
            )
        cum_rows = [
            r.beam_list.cum_logprobs.to(device=self.device, dtype=torch.float32)
            for r in reqs
        ]
        if not rows_alias_stack(cum_rows, cum):
            # One stacked copy instead of n tiny copy_ launches.
            torch.stack(cum_rows, out=cum)
        self.valid_path._ensure_gpu_cache(self.device)
        cols = [int(r.beam_list.cur_len) for r in reqs]
        # Pinned staging: torch.tensor(list, device=cuda) is a pageable H2D
        # that stalls the host behind the in-flight forward on the expand
        # stream (the graph path already stages "exp_col" the same way).
        if self.device.type == "cuda":
            col_t, _ = self._stage.copy_list(
                "exp_col_eager", cols, self.device, torch.int32
            )
        else:
            col_t = torch.tensor(cols, dtype=torch.int32, device=self.device)
        limits = [self.generation_token_limit(r.max_new_tokens) for r in reqs]
        will_finish = [
            r.beam_list.generated_len() + 1 >= lim for r, lim in zip(reqs, limits)
        ]
        if self.valid_path._csr_rowptr is not None:
            from flashrec.kernel.csr_trie import run

            def buf(name, shape, dtype):
                return ws.get("csr_" + name, shape, dtype, self.device)

            out_vals = buf("values", (n, bw), torch.float32)
            out_parents = buf("parents", (n, bw), torch.int64)
            out_tokens = buf("tokens", (n, bw), torch.int64)
            out_indices = buf("indices", (n, bw), torch.int64)
            tok_out = buf("history", (n, bw, width), torch.int64)
            node_out = buf("nodes", (n, bw), torch.int64)
            run(
                self.valid_path._csr_rowptr,
                self.valid_path._csr_columns,
                self.valid_path._csr_child,
                int(self.valid_path._invalid_node),
                buf("scores", (n, bw * topk), torch.float32),
                cum,
                vals,
                tokens,
                node_ids,
                token_ids,
                col_t,
                ws.get_filled("csr_expand", (n,), torch.uint8, self.device, 1),
                out_vals,
                out_parents,
                out_tokens,
                out_indices,
                tok_out,
                node_out,
            )
            fused = GenrecFusedResult(
                out_vals,
                out_parents.clone(),
                out_tokens.clone(),
                out_indices.clone(),
                tok_out.clone(),
                node_out.clone(),
            )
        else:
            fused = genrec_mask_topk_expand(
                cum,
                vals.to(dtype=torch.float32),
                tokens.to(dtype=torch.int64),
                select_k=bw,
                node_ids=node_ids,
                allow_table=self.valid_path._allow_table,
                token_base=int(self.valid_path.token_base or 0),
                token_ids=token_ids,
                col=col_t,
                next_node=self.valid_path._next_node,
                invalid_node=int(self.valid_path._invalid_node),
                apply_mask=True,
                apply_expand=True,
                apply_advance=node_ids is not None,
                inplace=False,
                workspace=ws,
            )
        # One plane clone instead of n per-request clones; rows of the clone
        # are as safe to hold across steps as individual clones were.
        vals_owned = fused.vals[:n].clone()
        for i, req in enumerate(reqs):
            req.beam_list.cum_logprobs = vals_owned[i]
            req.beam_list.last_tokens = fused.tokens[i]
            req.beam_list.token_ids = fused.token_ids[i]
            req.beam_list.cur_len = cols[i] + 1
            req.beam_list.dense_authoritative = True
            if fused.node_ids is not None:
                req.beam_list.node_ids = fused.node_ids[i]
            parents = fused.parents[i]
            if will_finish[i]:
                req.finished = True
                req.finish_reason = FinishReason(
                    type="length", length=req.max_new_tokens
                )
            else:
                self._remap_req(req, parents)

    def _apply_expand(
        self, req: BeamRequest, tokens: torch.Tensor, vals: torch.Tensor
    ) -> None:
        limit = self.generation_token_limit(req.max_new_tokens)
        will_finish = req.beam_list.generated_len() + 1 >= limit
        parents = expand_step(
            req.beam_list,
            tokens,
            vals,
            beam_width=req.beam_width,
            valid_path=self.valid_path,
            stop_token_ids=req.stop_token_ids,
            ignore_eos=req.ignore_eos,
            will_finish=will_finish,
            temperature=req.temperature,
        )
        if will_finish or parents is None:
            req.finished = True
            req.finish_reason = FinishReason(type="length", length=req.max_new_tokens)
        else:
            self._remap_req(req, parents)

    def _flush_pending_remaps(self) -> None:
        for req, parents in self._pending_remaps:
            self._remap_req(req, parents)
        self._pending_remaps.clear()

    def _remap_req(self, req: BeamRequest, parents_rel: torch.Tensor) -> None:
        if self._defer_remap:
            self._pending_remaps.append((req, parents_rel))
            return
        if req.beam_pool_indices is None:
            return
        # Decode pages already on the rows: one per generated token before the
        # token just appended by expand_step. Do not divide owned KV by
        # beam_width — live_width can be shorter than beam_width, which made
        # n_decode collapse to 0 and skipped the gather.
        bl = req.beam_list
        n_decode = max(int(bl.generated_len()) - 1, 0) if bl is not None else 0
        seq_len = int(req.prompt_len) + n_decode
        remap_by_parents(
            self.runner.req_pool.req_to_token,
            req.beam_pool_indices,
            parents_rel,
            req.prompt_len,
            seq_len,
        )

    def _radix_cache_finished(self, req: BeamRequest) -> None:
        """Insert prompt KV into radix after decode (SGLang cache_finished)."""
        full = getattr(req, "prefill_kv_cpu", None)
        ids = list(req.input_ids or [])
        req.prefill_kv_cpu = None
        if self.prefix_cache is None or not full or len(ids) < 2:
            if full:
                start = int(req.cached_tokens)
                if start < len(full):
                    self.runner.free_tokens(full[start:])
            return
        if len(full) != len(ids):
            start = int(req.cached_tokens)
            if start < len(full):
                self.runner.free_tokens(full[start:])
            return
        if req.radix_lock_tokens:
            self.prefix_cache.unlock(req.radix_lock_tokens)
            req.radix_lock_tokens = None
        ins_tok = ids[:-1]
        ins_kv = full[:-1]
        max_ins = 128
        to_free: List[int] = [int(full[-1])]
        if len(ins_tok) > max_ins:
            to_free.extend(int(x) for x in full[max_ins:-1])
            ins_tok = ins_tok[:max_ins]
            ins_kv = ins_kv[:max_ins]
        if ins_tok:
            canon = self.prefix_cache.insert_cpu(ins_tok, ins_kv)
            to_free.extend(int(a) for a, b in zip(ins_kv, canon) if int(a) != int(b))
        cap = 49152
        extra = int(self.prefix_cache.num_cached_tokens) - cap
        if extra > 0:
            # Amortized eviction: one big evict(extra + 4096) walks thousands
            # of Python trie nodes and freezes every in-flight request for
            # 200ms+ (the periodic P99 wave). Each completion inserts <=128
            # tokens, so a bounded evict per completion keeps up while capping
            # a single stall at ~1-2ms.
            #
            # Evict AFTER re-inserting this request's prefix: the prefix was
            # just unlocked above, and evicting it first would return its KV
            # slots to the allocator while insert_cpu below re-creates nodes
            # that still point at those freed slots (use-after-free on prefix
            # hits, double-free on later eviction). insert_cpu refreshes
            # last_access on the whole path, so the fresh prefix is not the
            # LRU victim here.
            self.prefix_cache.evict(min(extra, 512))
        if to_free:
            self.runner.free_tokens(to_free)

    def _free_request(self, req: BeamRequest) -> None:
        if req.beam_list is not None:
            owned_cpu = req.beam_list.take_owned_decode_kv_cpu()
            if owned_cpu:
                self.runner.free_tokens(owned_cpu)
        if self.prefix_cache is not None and getattr(req, "prefill_kv_cpu", None):
            self._radix_cache_finished(req)
        else:
            if self.prefix_cache is not None and req.radix_lock_tokens:
                self.prefix_cache.unlock(req.radix_lock_tokens)
                req.radix_lock_tokens = None
            if req.prefill_pool_idx >= 0 and req.prompt_len > 0:
                start = int(req.cached_tokens) if self.prefix_cache is not None else 0
                if start < int(req.prompt_len):
                    full = getattr(req, "prefill_kv_cpu_all", None)
                    if full is not None:
                        self.runner.free_tokens(full[start : int(req.prompt_len)])
                        req.prefill_kv_cpu_all = None
                    else:
                        table = self.runner.req_pool.req_to_token
                        prefill_kv = table[
                            int(req.prefill_pool_idx), start : int(req.prompt_len)
                        ]
                        self.runner.free_tokens(prefill_kv.to(dtype=torch.int64))
        if req.prefill_pool_idx >= 0:
            self.runner.free_req_slots([req.prefill_pool_idx])
            req.prefill_pool_idx = -1
        if req.beam_pool_indices is not None:
            if req.beam_pool_indices_cpu is not None:
                self.runner.free_req_slots(req.beam_pool_indices_cpu)
                req.beam_pool_indices_cpu = None
            else:
                self.runner.free_req_slots(req.beam_pool_indices)
            req.beam_pool_indices = None


BeamRecEngine = FlashRecEngine
