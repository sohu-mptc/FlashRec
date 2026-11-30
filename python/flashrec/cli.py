"""CLI for FlashRec offline generate / HTTP serve / SID catalog convert."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import textwrap
from pathlib import Path
from typing import List, Optional

from flashrec.config import FlashRecConfig, parse_int_list


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="flashrec",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "FlashRec: Serving Generative Recommendation with "
            "Catalog-Constrained Wide-Beam Search"
        ),
        epilog=textwrap.dedent("""\
            examples:
              flashrec --catalog /path/to/benchmark_data
              flashrec --catalog sid2pid.json --catalog-out out.json
              flashrec --serve --model-path ./OneRec-1.7B \\
                --sid-vocab-file data/catalogs/sid2pid_beamrec_l4.json
            """),
    )
    cat = p.add_argument_group("catalog")
    cat.add_argument(
        "--catalog",
        default=None,
        metavar="PATH",
        help="Build a SID catalog from RecIF packed mappings. PATH is a "
        "benchmark_data directory (sid2pid.json / sid2iid.json) or a JSON "
        "file. Layer count is inferred from the source. Does not need "
        "--model-path.",
    )
    cat.add_argument(
        "--catalog-out",
        default=None,
        metavar="PATH",
        help="Catalog output JSON file, or directory when --catalog is a data "
        "dir (default: data/catalogs).",
    )
    cat.add_argument(
        "--catalog-task",
        choices=("video", "product", "both"),
        default="video",
        help="Which RecIF mapping to convert when --catalog is a directory "
        "(default: video).",
    )
    cat.add_argument(
        "--catalog-levels",
        type=int,
        default=None,
        metavar="N",
        help="Override inferred SID depth (default: auto from source keys).",
    )
    p.add_argument(
        "--model-path",
        default=None,
        help="Model directory (weights + tokenizer). Required unless --catalog.",
    )
    p.add_argument("--prompt", default=None)
    p.add_argument("--messages-json", default=None)
    p.add_argument("--beam-width", "--n", dest="beam_width", type=int, default=50)
    p.add_argument(
        "--dual-wisp-top-k",
        type=int,
        default=0,
        metavar="K",
        help="Enable Dual-WiSP and cap results at K for deterministic three-token "
        "SID requests. The beam width still controls search (0 disables).",
    )
    p.add_argument("--max-tokens", type=int, default=5)
    p.add_argument("--quantization", default="fp8")
    p.add_argument("--kv-cache-dtype", default="fp8_e4m3")
    # Production: --model-path + --sid-vocab-file; layout inferred from tokenizer.
    # --sid / the three split flags override inference.
    p.add_argument(
        "--sid-vocab-file",
        default=None,
        help="Valid-SID catalog (JSON). With --model-path, infers SID layout "
        "from the tokenizer. Unset = unconstrained full-vocab decode.",
    )
    p.add_argument(
        "--sid",
        default=None,
        help="Optional layout override START:END/SIZE,... when the tokenizer "
        "does not use <s_a_0> / <|sid_begin|>.",
    )
    p.add_argument("--sid-token-range", default=None)
    p.add_argument("--sid-codebook-sizes", default=None)
    p.add_argument("--sid-boundary-tokens", default=None)
    p.add_argument("--system-prompt", default=None)
    p.add_argument("--system-prompt-file", default=None)
    p.add_argument(
        "--warmup-user-a",
        default=None,
        help="Radix-warmup user text A. Set with --warmup-user-b to pin a "
        "shared user-head; unset pins template + system prompt only.",
    )
    p.add_argument("--warmup-user-b", default=None)
    p.add_argument(
        "--warmup-iters",
        type=int,
        default=10,
        help="Serve-mode warmup generations run before the port opens " "(0 disables).",
    )
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument(
        "--idle-gc-full",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow full-heap GC after 5 seconds of worker idle time, at most "
        "once every 5 minutes (default). Use --no-idle-gc-full for young GC only.",
    )
    p.add_argument("--length-penalty", type=float, default=1.0)
    p.add_argument("--cuda-graph-max-bs", type=int, default=800)
    p.add_argument("--mem-fraction-static", type=float, default=0.8)
    p.add_argument("--attention-backend", default="flashinfer")
    p.add_argument("--flashinfer-variant", default="fa2")
    p.add_argument("--disable-radix", action="store_true")
    p.add_argument("--disable-warmup", action="store_true")
    p.add_argument("--disable-cuda-graph", action="store_true")
    p.add_argument("--disable-prefill-batch", action="store_true")
    p.add_argument("--disable-fused-expand", action="store_true")
    p.add_argument("--disable-graph-expand", action="store_true")
    p.add_argument(
        "--disable-unary-finish",
        action="store_true",
        help="Disable forced trie suffix completion (unary finish).",
    )
    p.add_argument(
        "--legal-set-scoring",
        "--enable-sparse-lm-head",
        dest="enable_sparse_lm_head",
        action="store_true",
        help="Legal-set scoring (FR-legal): normalize over each parent's legal trie children.",
    )
    p.add_argument(
        "--full-codebook-scoring",
        "--disable-sparse-lm-head",
        dest="disable_sparse_lm_head",
        action="store_true",
        help=(
            "Full-codebook scoring (FR-full, default): normalize over the current "
            "SID codebook, then mask illegal trie edges."
        ),
    )
    p.add_argument("--sparse-max-outdeg", type=int, default=256)
    p.add_argument(
        "--enable-trie-budget",
        action="store_true",
        help="Use the truncated frontier from the trie-budget ablation. Each step "
        "keeps a ranked prefix targeting --trie-budget-tau of the reachable leaf "
        "mass. The default keeps the full frontier up to the requested beam width.",
    )
    p.add_argument("--trie-budget-n0", type=int, default=64)
    p.add_argument("--trie-budget-tau", type=float, default=0.9)
    p.add_argument("--trie-budget-n-max", type=int, default=0)
    p.add_argument("--trie-budget-n-min", type=int, default=16)
    p.add_argument(
        "--trie-flush-leaves",
        type=int,
        default=0,
        help="Enumerate catalog suffixes when subtrees are this small "
        "(0 = off; catalog DFS order, not a model ranking).",
    )
    p.add_argument("--disable-decode-pack", action="store_true")
    p.add_argument(
        "--enable-beam-shared-attention",
        "--enable-cascade-attention",
        dest="enable_cascade_attention",
        action="store_true",
        help="Enable beam-shared attention (BSA) to reuse prompt KV reads across beams.",
    )
    p.add_argument(
        "--beam-shared-attention-min-rows",
        "--cascade-min-rows",
        dest="cascade_min_rows",
        type=int,
        default=128,
        metavar="ROWS",
        help="Minimum decode batch size in beam rows for BSA (default: 128).",
    )
    p.add_argument(
        "--disable-level-graph",
        action="store_true",
        help="Skip per-level CUDA graphs so decode reaches paged or beam-shared attention.",
    )
    p.add_argument("--disable-fused-rms-fp8", action="store_true")
    p.add_argument("--disable-fused-silu-fp8", action="store_true")
    p.add_argument("--disable-fused-qk-rope-kv", action="store_true")
    p.add_argument(
        "--qk-norm",
        choices=("auto", "on", "off"),
        default="auto",
        help=(
            "Force the per-head Q/K RMSNorm instead of deriving it from the "
            "checkpoint. auto enables it for Qwen3 and disables it for Qwen2."
        ),
    )
    # 0 = pipeline off (default); N>=1 = N-stage decode pipelining.
    p.add_argument("--pipeline-stages", type=int, default=0)
    # Default: follow --cuda-graph-max-bs.
    p.add_argument("--batch-slots", type=int, default=None)
    p.add_argument("--batch-wait-ms", type=int, default=4)
    p.add_argument("--batch-wait-max-ms", type=int, default=10)
    # Keep waiting (up to --batch-wait-max-ms) until this many requests are
    # queued; stop admitting new requests into a wave at the max.
    p.add_argument("--target-batch-requests", type=int, default=8)
    p.add_argument("--max-batch-requests", type=int, default=16)
    p.add_argument("--max-running-requests", type=int, default=64)
    p.add_argument("--cuda-graph-capture-sizes", default=None)
    p.add_argument("--decode-pack-min-requests", type=int, default=6)
    p.add_argument("--decode-pack-ratio", type=float, default=0.75)
    p.add_argument(
        "--admission-unit",
        default="row",
        choices=("row", "request"),
        help="row charges each request its beam width; request charges "
        "--admission-request-rows against the same slot budget.",
    )
    p.add_argument(
        "--admission-request-rows",
        type=int,
        default=0,
        help="Fixed rows charged per request when --admission-unit=request. "
        "0 charges the real beam width.",
    )
    # Deadline-aware admission gate (P1-2). 0 budget = gate off (default).
    p.add_argument(
        "--admission-slo-budget-ms",
        type=int,
        default=0,
        help="End-to-end SLO budget per request. 0 disables the deadline gate "
        "(default). When >0, a queued request whose age plus estimated service "
        "time exceeds this budget is dropped (HTTP 503 deadline_exceeded_error).",
    )
    p.add_argument("--admission-deadline-slack-ms", type=int, default=0)
    p.add_argument("--admission-svc-base-ms", type=float, default=0.0)
    p.add_argument("--admission-svc-per-row-ms", type=float, default=0.0)
    p.add_argument("--admission-svc-queue-ahead-ms", type=float, default=0.0)
    p.add_argument(
        "--admission-deadline-source",
        default="server",
        choices=("server", "client"),
    )
    p.add_argument("--schedule-policy", default="lpm", choices=("lpm", "fcfs"))
    p.add_argument("--lpm-aging-ms", type=int, default=300)
    p.add_argument("--torch-compile", action="store_true")
    p.add_argument("--torch-compile-mode", default=None)
    p.add_argument("--host-worker-threads", type=int, default=4)
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--serve", action="store_true")
    # No authentication: only bind a public address on a trusted network.
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--log-level", default="info")
    p.add_argument("--access-log", action="store_true")
    # 0 = unbounded queue.
    p.add_argument("--max-queue-len", type=int, default=4096)
    return p


def _sparse_lm_head_enabled(args: argparse.Namespace) -> bool:
    """Choose legal-set scoring when explicitly enabled."""
    enabled = bool(getattr(args, "enable_sparse_lm_head", False))
    disabled = bool(getattr(args, "disable_sparse_lm_head", False))
    if enabled and disabled:
        raise ValueError(
            "pass only one of --legal-set-scoring and --full-codebook-scoring"
        )
    return enabled


def config_from_args(args: argparse.Namespace) -> FlashRecConfig:
    cfg = FlashRecConfig(
        model_path=args.model_path,
        mem_fraction_static=args.mem_fraction_static,
        quantization=args.quantization,
        kv_cache_dtype=args.kv_cache_dtype,
        attention_backend=args.attention_backend,
        flashinfer_variant=args.flashinfer_variant,
        cuda_graph_max_bs=args.cuda_graph_max_bs,
        gpu_id=args.gpu_id,
        max_running_requests=args.max_running_requests,
        sid=args.sid,
        sid_token_range=args.sid_token_range,
        sid_vocab_file=args.sid_vocab_file,
        sid_codebook_sizes=args.sid_codebook_sizes,
        sid_boundary_tokens=args.sid_boundary_tokens,
        system_prompt=args.system_prompt,
        system_prompt_file=args.system_prompt_file,
        warmup_user_a=args.warmup_user_a,
        warmup_user_b=args.warmup_user_b,
        warmup_iters=args.warmup_iters,
        idle_gc_full=args.idle_gc_full,
        max_seq_len=args.max_seq_len,
        length_penalty=args.length_penalty,
        beam_width=args.beam_width,
        max_tokens=args.max_tokens,
        dual_wisp_top_k=args.dual_wisp_top_k,
        enable_radix=not args.disable_radix,
        enable_warmup=not args.disable_warmup,
        enable_cuda_graph=not args.disable_cuda_graph,
        enable_prefill_batch=not args.disable_prefill_batch,
        enable_fused_expand=not args.disable_fused_expand,
        enable_graph_expand=not args.disable_graph_expand,
        enable_unary_finish=not args.disable_unary_finish,
        enable_sparse_lm_head=_sparse_lm_head_enabled(args),
        sparse_max_outdeg=args.sparse_max_outdeg,
        enable_trie_budget=args.enable_trie_budget,
        trie_budget_n0=args.trie_budget_n0,
        trie_budget_tau=args.trie_budget_tau,
        trie_budget_n_max=args.trie_budget_n_max,
        trie_budget_n_min=args.trie_budget_n_min,
        trie_flush_leaves=args.trie_flush_leaves,
        enable_decode_pack=not args.disable_decode_pack,
        enable_cascade_attention=args.enable_cascade_attention,
        cascade_min_rows=args.cascade_min_rows,
        enable_level_graph=not args.disable_level_graph,
        qk_norm=args.qk_norm,
        enable_fused_rms_fp8=not args.disable_fused_rms_fp8,
        enable_fused_silu_fp8=not args.disable_fused_silu_fp8,
        enable_fused_qk_rope_kv=not args.disable_fused_qk_rope_kv,
        pipeline_stages=args.pipeline_stages,
        batch_slots=args.batch_slots,
        batch_wait_ms=args.batch_wait_ms,
        batch_wait_max_ms=args.batch_wait_max_ms,
        target_batch_requests=args.target_batch_requests,
        max_batch_requests=args.max_batch_requests,
        decode_pack_min_requests=args.decode_pack_min_requests,
        decode_pack_ratio=args.decode_pack_ratio,
        admission_unit=args.admission_unit,
        admission_request_rows=args.admission_request_rows,
        admission_slo_budget_ms=args.admission_slo_budget_ms,
        admission_deadline_slack_ms=args.admission_deadline_slack_ms,
        admission_svc_base_ms=args.admission_svc_base_ms,
        admission_svc_per_row_ms=args.admission_svc_per_row_ms,
        admission_svc_queue_ahead_ms=args.admission_svc_queue_ahead_ms,
        admission_deadline_source=args.admission_deadline_source,
        schedule_policy=args.schedule_policy,
        lpm_aging_ms=args.lpm_aging_ms,
        enable_torch_compile=args.torch_compile,
        torch_compile_mode=args.torch_compile_mode,
        host_worker_threads=args.host_worker_threads,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        access_log=args.access_log,
        max_queue_len=args.max_queue_len,
    )
    sizes = parse_int_list(args.cuda_graph_capture_sizes)
    if sizes:
        cfg.cuda_graph_capture_sizes = sizes
    return cfg


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.catalog:
        from flashrec.catalog import run_catalog

        return run_catalog(
            Path(args.catalog),
            out=Path(args.catalog_out) if args.catalog_out else None,
            task=args.catalog_task,
            levels=args.catalog_levels,
        )
    if not args.model_path:
        parser.error("--model-path is required unless --catalog is set")
    if args.dual_wisp_top_k < 0:
        parser.error("--dual-wisp-top-k must be non-negative")
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = config_from_args(args)
    if args.serve:
        from flashrec.server.api import serve

        serve(cfg)
        return 0
    from flashrec.scheduler.scheduler import FlashRecEngine

    engine = FlashRecEngine(cfg)
    messages = json.loads(args.messages_json) if args.messages_json else None
    result = engine.generate(
        prompt=args.prompt,
        messages=messages,
        n=args.beam_width,
        max_tokens=args.max_tokens,
    )
    payload = {
        "text": result.text,
        "output_ids": result.output_ids,
        "meta_info": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "cached_tokens": result.cached_tokens,
            "beam_results": [
                {
                    "text": s.text,
                    "output_ids": s.tokens,
                    "meta_info": {
                        "finish_reason": s.finish_reason,
                        "sequence_score": s.beam_score,
                    },
                }
                for s in result.sequences
            ],
        },
    }
    json.dump(payload, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
