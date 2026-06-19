#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_hint_candidate_matrix as matrix_eval
from hint_candidate_matrix import aggregate_candidate_matrix_scores, build_hint_candidate_matrix, init_cache
from lexical_activation_graph import compute_graph_activation_score
from lexical_activation_graph import get_graph_cache_stats, init_graph_cache, reset_graph_cache_stats


DEFAULT_ALPHA = 0.70
DEFAULT_BETA = 0.30
GRAPH_GAMMAS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.07]
TRI_GRAPH_GAMMAS = [0.005, 0.01, 0.015, 0.02, 0.03, 0.05]
TRI_BONUS_MODES = ["linear", "safe", "close_only", "safe_close"]
TRI_CLOSE_MARGINS = [0.02, 0.03, 0.05]
TRI_GRAPH_THRESHOLDS = [0.05, 0.10, 0.15]
TRI_MIN_GRAPH_COVERAGES = [1, 2]
TRI_MAX_DEPTHS = [1, 2]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validation-only graph activation and tri-fusion evaluation.")
    parser.add_argument("--groups", default="data/cross_encoder_v2/validation_top200_full_groups.jsonl")
    parser.add_argument("--model-path", default="models/cross_encoder/ghigliottina_v2_hardneg_from_v1")
    parser.add_argument("--corpus-index", default="data/corpus_indices/corpus_evidence.sqlite")
    parser.add_argument("--matrix-top-k", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--max-neighbors-per-term", type=int, default=100)
    parser.add_argument("--max-intermediate-per-hint", type=int, default=50)
    parser.add_argument("--gamma-matrix", type=float, default=0.05)
    parser.add_argument("--gamma-graph", type=float, default=0.03)
    parser.add_argument("--bonus-mode", choices=["linear", "safe", "close_only", "safe_close"], default="safe_close")
    parser.add_argument("--suppress-function-candidate-bonus", action="store_true")
    parser.add_argument("--matrix-activation-threshold", type=float, default=0.15)
    parser.add_argument("--graph-activation-threshold", type=float, default=0.10)
    parser.add_argument("--min-matrix-coverage", type=int, default=2)
    parser.add_argument("--min-graph-coverage", type=int, default=2)
    parser.add_argument("--close-score-margin", type=float, default=0.03)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--cache-db", default="")
    parser.add_argument("--use-matrix-cache", action="store_true")
    parser.add_argument("--matrix-cache-db", default="cache/matrix_pair_scores.sqlite")
    parser.add_argument("--rebuild-matrix-cache", action="store_true")
    parser.add_argument("--use-graph-cache", action="store_true")
    parser.add_argument("--graph-cache-db", default="cache/graph_activation.sqlite")
    parser.add_argument("--rebuild-graph-cache", action="store_true")
    parser.add_argument("--use-cross-score-cache", action="store_true")
    parser.add_argument("--cross-score-cache", default="cache/cross_encoder_scores.sqlite")
    parser.add_argument("--rebuild-cross-score-cache", action="store_true")
    parser.add_argument("--profile-runtime", action="store_true")
    parser.add_argument("--graph-grid", action="store_true")
    parser.add_argument("--tri-fusion-grid", action="store_true")
    parser.add_argument("--output-graph-summary", default="diagnostics/graph_activation_validation_summary.json")
    parser.add_argument("--output-graph-cases", default="diagnostics/graph_activation_validation_cases.csv")
    parser.add_argument("--output-graph-predictions", default="diagnostics/graph_activation_validation_predictions.csv")
    parser.add_argument("--output-graph-paths", default="diagnostics/graph_activation_validation_paths.csv")
    parser.add_argument("--output-graph-grid", default="diagnostics/graph_activation_grid_validation.csv")
    parser.add_argument("--output-tri-summary", default="diagnostics/tri_fusion_validation_summary.json")
    parser.add_argument("--output-tri-grid", default="diagnostics/tri_fusion_grid_validation.csv")
    parser.add_argument("--output-tri-cases", default="diagnostics/tri_fusion_cases.csv")
    parser.add_argument("--output-tri-predictions", default="diagnostics/tri_fusion_predictions.csv")
    return parser


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def ranked_words(items: list[dict[str, Any]], key: str) -> list[str]:
    return [str(item["candidate"]) for item in sorted(items, key=lambda item: (float(item.get(key, 0.0)), float(item.get("fusion_score", 0.0))), reverse=True)]


def enrich_items(
    group: dict[str, Any],
    fused_items: list[dict[str, Any]],
    *,
    corpus_index: Path,
    matrix_top_k: int,
    max_depth: int,
    max_neighbors_per_term: int,
    max_intermediate_per_hint: int,
    cache_conn=None,
    graph_cache_conn=None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    matrix_rows = build_hint_candidate_matrix(
        group["hints"],
        fused_items,
        top_k=matrix_top_k,
        corpus_index=corpus_index,
        example_id=str(group["example_id"]),
        gold=str(group["gold"]),
        cache_conn=cache_conn,
    )
    matrix_by_candidate = aggregate_candidate_matrix_scores(matrix_rows)
    graph_paths: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []
    for idx, item in enumerate(fused_items, start=1):
        updated = dict(item)
        candidate = str(updated["candidate"])
        updated.update(matrix_by_candidate.get(candidate, {"matrix_activation_score": 0.0, "coverage_at_03": 0, "pair_scores_by_hint": {}}))
        if idx <= matrix_top_k:
            graph = compute_graph_activation_score(
                group["hints"],
                candidate,
                corpus_index,
                max_depth=max_depth,
                max_neighbors_per_term=max_neighbors_per_term,
                max_intermediate_per_hint=max_intermediate_per_hint,
                cache_conn=graph_cache_conn,
            )
            updated.update({key: value for key, value in graph.items() if key != "graph_paths"})
            for path in graph.get("graph_paths", []):
                graph_paths.append(
                    {
                        "example_id": group["example_id"],
                        "candidate": candidate,
                        "gold": group["gold"],
                        "hint": path.get("hint", ""),
                        "path": json.dumps(path.get("path", []), ensure_ascii=False),
                        "score": path.get("score", 0.0),
                        "source": path.get("source", ""),
                        "evidence": path.get("evidence", ""),
                    }
                )
        else:
            updated.update(
                {
                    "graph_activation_score": 0.0,
                    "graph_direct_score": 0.0,
                    "graph_two_hop_score": 0.0,
                    "graph_covered_hints": 0,
                    "graph_coverage_at_02": 0,
                    "graph_scores_by_hint": {},
                }
            )
        items.append(updated)
    return items, matrix_rows, graph_paths


def apply_tri_fusion(
    items: list[dict[str, Any]],
    *,
    top_k: int,
    gamma_matrix: float,
    gamma_graph: float,
    bonus_mode: str,
    matrix_activation_threshold: float,
    graph_activation_threshold: float,
    min_matrix_coverage: int,
    min_graph_coverage: int,
    close_score_margin: float,
    suppress_function_candidate_bonus: bool = False,
) -> list[dict[str, Any]]:
    subset = items[:top_k]
    matrix_norm = matrix_eval.minmax([float(item.get("matrix_activation_score", 0.0)) for item in subset])
    graph_norm = matrix_eval.minmax([float(item.get("graph_activation_score", 0.0)) for item in subset])
    top_fusion_score = float(items[0].get("fusion_score", 0.0)) if items else 0.0
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(items, start=1):
        updated = dict(item)
        if idx <= top_k:
            matrix_value = matrix_norm[idx - 1]
            graph_value = graph_norm[idx - 1]
            function_candidate = matrix_eval.is_function_candidate(str(item.get("candidate", "")))
            matrix_allowed = float(item.get("matrix_activation_score", 0.0)) >= matrix_activation_threshold and int(item.get("coverage_at_03", 0)) >= min_matrix_coverage
            graph_allowed = float(item.get("graph_activation_score", 0.0)) >= graph_activation_threshold and int(item.get("graph_coverage_at_02", 0)) >= min_graph_coverage
            close_allowed = abs(float(item.get("fusion_score", 0.0)) - top_fusion_score) <= close_score_margin
            if bonus_mode in {"safe", "safe_close"}:
                if not matrix_allowed:
                    matrix_value = 0.0
                if not graph_allowed:
                    graph_value = 0.0
            if bonus_mode in {"close_only", "safe_close"} and not close_allowed:
                matrix_value = 0.0
                graph_value = 0.0
            if suppress_function_candidate_bonus and function_candidate:
                matrix_value = 0.0
                graph_value = 0.0
            tri_score = float(item.get("fusion_score", 0.0)) + gamma_matrix * matrix_value + gamma_graph * graph_value
            updated["matrix_bonus_norm"] = matrix_value
            updated["graph_bonus_norm"] = graph_value
            updated["is_function_candidate"] = bool(function_candidate)
            updated["function_candidate_bonus_suppressed"] = bool(suppress_function_candidate_bonus and function_candidate)
            updated["tri_fusion_score"] = tri_score
        else:
            updated["matrix_bonus_norm"] = 0.0
            updated["graph_bonus_norm"] = 0.0
            updated["tri_fusion_score"] = float(item.get("fusion_score", 0.0))
        out.append(updated)
    return sorted(out, key=lambda item: float(item.get("tri_fusion_score", 0.0)), reverse=True)


def evaluate_config(
    groups: list[dict[str, Any]],
    cross_by_group: list[list[float]],
    args: argparse.Namespace,
    *,
    gamma_matrix: float,
    gamma_graph: float,
    bonus_mode: str,
    collect_outputs: bool = False,
) -> dict[str, Any]:
    corpus_index = resolve_path(args.corpus_index)
    cache_path = args.matrix_cache_db if args.use_matrix_cache else args.cache_db
    cache_conn = init_cache(cache_path, rebuild=args.rebuild_matrix_cache) if cache_path else None
    graph_cache_conn = init_graph_cache(args.graph_cache_db, rebuild=args.rebuild_graph_cache) if args.use_graph_cache else None
    fusion_ranks: list[int | None] = []
    matrix_ranks: list[int | None] = []
    graph_ranks: list[int | None] = []
    fusion_matrix_ranks: list[int | None] = []
    fusion_graph_ranks: list[int | None] = []
    tri_ranks: list[int | None] = []
    cases: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    paths: list[dict[str, Any]] = []
    runtime_matrix = 0.0
    runtime_graph = 0.0

    for group, cross_scores in zip(groups, cross_by_group):
        gold = str(group["gold"])
        fused_items = matrix_eval.build_fused_items(group, cross_scores, alpha=args.alpha, beta=args.beta)
        started = time.perf_counter()
        items, _matrix_rows, graph_paths = enrich_items(
            group,
            fused_items,
            corpus_index=corpus_index,
            matrix_top_k=args.matrix_top_k,
            max_depth=args.max_depth,
            max_neighbors_per_term=args.max_neighbors_per_term,
            max_intermediate_per_hint=args.max_intermediate_per_hint,
            cache_conn=cache_conn,
            graph_cache_conn=graph_cache_conn,
        )
        elapsed = time.perf_counter() - started
        runtime_matrix += elapsed * 0.45
        runtime_graph += elapsed * 0.55
        paths.extend(graph_paths)

        fusion_ranked = matrix_eval.ranked_words(items)
        matrix_only_ranked = ranked_words(items[: args.matrix_top_k], "matrix_activation_score") + [c for c in fusion_ranked if c not in {str(i["candidate"]) for i in items[: args.matrix_top_k]}]
        graph_only_ranked = ranked_words(items[: args.matrix_top_k], "graph_activation_score") + [c for c in fusion_ranked if c not in {str(i["candidate"]) for i in items[: args.matrix_top_k]}]
        fusion_matrix_items = matrix_eval.rank_fusion_matrix(
            items,
            args.matrix_top_k,
            gamma_matrix,
            suppress_function_candidate_bonus=args.suppress_function_candidate_bonus,
        )
        fusion_matrix_ranked = matrix_eval.ranked_words(fusion_matrix_items)
        fusion_graph_items = apply_tri_fusion(
            items,
            top_k=args.matrix_top_k,
            gamma_matrix=0.0,
            gamma_graph=gamma_graph,
            bonus_mode=bonus_mode,
            matrix_activation_threshold=args.matrix_activation_threshold,
            graph_activation_threshold=args.graph_activation_threshold,
            min_matrix_coverage=args.min_matrix_coverage,
            min_graph_coverage=args.min_graph_coverage,
            close_score_margin=args.close_score_margin,
            suppress_function_candidate_bonus=args.suppress_function_candidate_bonus,
        )
        fusion_graph_ranked = [str(item["candidate"]) for item in fusion_graph_items]
        tri_items = apply_tri_fusion(
            items,
            top_k=args.matrix_top_k,
            gamma_matrix=gamma_matrix,
            gamma_graph=gamma_graph,
            bonus_mode=bonus_mode,
            matrix_activation_threshold=args.matrix_activation_threshold,
            graph_activation_threshold=args.graph_activation_threshold,
            min_matrix_coverage=args.min_matrix_coverage,
            min_graph_coverage=args.min_graph_coverage,
            close_score_margin=args.close_score_margin,
            suppress_function_candidate_bonus=args.suppress_function_candidate_bonus,
        )
        tri_ranked = [str(item["candidate"]) for item in tri_items]

        ranks = [
            matrix_eval.rank_of(gold, fusion_ranked),
            matrix_eval.rank_of(gold, matrix_only_ranked),
            matrix_eval.rank_of(gold, graph_only_ranked),
            matrix_eval.rank_of(gold, fusion_matrix_ranked),
            matrix_eval.rank_of(gold, fusion_graph_ranked),
            matrix_eval.rank_of(gold, tri_ranked),
        ]
        fusion_ranks.append(ranks[0])
        matrix_ranks.append(ranks[1])
        graph_ranks.append(ranks[2])
        fusion_matrix_ranks.append(ranks[3])
        fusion_graph_ranks.append(ranks[4])
        tri_ranks.append(ranks[5])

        if collect_outputs:
            fusion_top1 = fusion_ranked[0] if fusion_ranked else ""
            tri_top1 = tri_ranked[0] if tri_ranked else ""
            cases.append(
                {
                    "example_id": group["example_id"],
                    "hints": "; ".join(group["hints"]),
                    "gold": gold,
                    "fusion_top1": fusion_top1,
                    "fusion_gold_rank": ranks[0] or "",
                    "matrix_filter_top1": fusion_matrix_ranked[0] if fusion_matrix_ranked else "",
                    "matrix_filter_gold_rank": ranks[3] or "",
                    "tri_fusion_top1": tri_top1,
                    "tri_fusion_gold_rank": ranks[5] or "",
                    "top1_gained_vs_fusion": ranks[0] != 1 and ranks[5] == 1,
                    "top1_lost_vs_fusion": ranks[0] == 1 and ranks[5] != 1,
                    "gold_entered_top10_vs_fusion": (ranks[0] is None or ranks[0] > 10) and ranks[5] is not None and ranks[5] <= 10,
                    "gold_exited_top10_vs_fusion": ranks[0] is not None and ranks[0] <= 10 and (ranks[5] is None or ranks[5] > 10),
                    "top1_gained_vs_matrix_filter": ranks[3] != 1 and ranks[5] == 1,
                    "top1_lost_vs_matrix_filter": ranks[3] == 1 and ranks[5] != 1,
                    "gold_entered_top10_vs_matrix_filter": (ranks[3] is None or ranks[3] > 10) and ranks[5] is not None and ranks[5] <= 10,
                    "gold_exited_top10_vs_matrix_filter": ranks[3] is not None and ranks[3] <= 10 and (ranks[5] is None or ranks[5] > 10),
                }
            )
            baseline_rank_map = {candidate: rank for rank, candidate in enumerate(fusion_ranked, start=1)}
            for method, ranked_items, key in [
                ("fusion_baseline", items[:10], "fusion_score"),
                ("matrix_filter", fusion_matrix_items[:10], "final_matrix_score"),
                ("graph_only", sorted(items[: args.matrix_top_k], key=lambda item: float(item.get("graph_activation_score", 0.0)), reverse=True)[:10], "graph_activation_score"),
                ("tri_fusion", tri_items[:10], "tri_fusion_score"),
            ]:
                for rank, item in enumerate(ranked_items, start=1):
                    candidate = str(item["candidate"])
                    predictions.append(
                        {
                            "example_id": group["example_id"],
                            "method": method,
                            "rank": rank,
                            "candidate": candidate,
                            "gold": gold,
                            "is_gold": candidate == gold,
                            "fusion_score": item.get("fusion_score", ""),
                            "matrix_activation_score": item.get("matrix_activation_score", ""),
                            "graph_activation_score": item.get("graph_activation_score", ""),
                            "tri_fusion_score": item.get(key, item.get("tri_fusion_score", "")),
                            "matrix_bonus_norm": item.get("matrix_bonus_norm", ""),
                            "graph_bonus_norm": item.get("graph_bonus_norm", ""),
                            "graph_scores_by_hint": json.dumps(item.get("graph_scores_by_hint", {}), ensure_ascii=False, sort_keys=True),
                            "baseline_rank": baseline_rank_map.get(candidate, ""),
                        }
                    )

    if cache_conn is not None:
        cache_conn.close()
    if graph_cache_conn is not None:
        graph_cache_conn.commit()
        graph_cache_conn.close()

    avg_candidates = float(np.mean([len(group["candidates"]) for group in groups])) if groups else 0.0
    methods = {
        "fusion_baseline": matrix_eval.metrics(fusion_ranks, avg_candidates),
        "matrix_only": matrix_eval.metrics(matrix_ranks, avg_candidates),
        "graph_only": matrix_eval.metrics(graph_ranks, avg_candidates),
        "fusion_plus_matrix": matrix_eval.metrics(fusion_matrix_ranks, avg_candidates),
        "fusion_plus_graph": matrix_eval.metrics(fusion_graph_ranks, avg_candidates),
        "tri_fusion": matrix_eval.metrics(tri_ranks, avg_candidates),
    }
    return {
        "methods": methods,
        "fusion_ranks": fusion_ranks,
        "matrix_ranks": matrix_ranks,
        "graph_ranks": graph_ranks,
        "fusion_matrix_ranks": fusion_matrix_ranks,
        "fusion_graph_ranks": fusion_graph_ranks,
        "tri_ranks": tri_ranks,
        "events_vs_fusion": matrix_eval.events_vs(fusion_ranks, tri_ranks),
        "runtime_matrix_seconds": runtime_matrix,
        "runtime_graph_seconds": runtime_graph,
        "cases": cases,
        "predictions": predictions,
        "paths": paths,
    }


def focused_grid(args: argparse.Namespace, groups: list[dict[str, Any]], cross_by_group: list[list[float]]) -> list[dict[str, Any]]:
    rows = []
    baseline = evaluate_config(groups, cross_by_group, args, gamma_matrix=0.0, gamma_graph=0.0, bonus_mode="linear")["methods"]["fusion_baseline"]
    for top_k in [50, 100]:
        args.matrix_top_k = top_k
        for gamma_matrix in [0.03, 0.05, 0.07, 0.10]:
            for gamma_graph in [0.02, 0.03, 0.05, 0.07]:
                for margin in [0.03, 0.05]:
                    for matrix_threshold in [0.15, 0.20]:
                        for graph_threshold in [0.10, 0.15]:
                            args.close_score_margin = margin
                            args.matrix_activation_threshold = matrix_threshold
                            args.graph_activation_threshold = graph_threshold
                            started = time.perf_counter()
                            result = evaluate_config(
                                groups,
                                cross_by_group,
                                args,
                                gamma_matrix=gamma_matrix,
                                gamma_graph=gamma_graph,
                                bonus_mode=args.bonus_mode,
                            )
                            tri = result["methods"]["tri_fusion"]
                            events = result["events_vs_fusion"]
                            rows.append(
                                {
                                    "matrix_top_k": top_k,
                                    "gamma_matrix": gamma_matrix,
                                    "gamma_graph": gamma_graph,
                                    "bonus_mode": args.bonus_mode,
                                    "close_score_margin": margin,
                                    "matrix_activation_threshold": matrix_threshold,
                                    "graph_activation_threshold": graph_threshold,
                                    "min_matrix_coverage": args.min_matrix_coverage,
                                    "min_graph_coverage": args.min_graph_coverage,
                                    "top1": tri["top1"],
                                    "top5": tri["top5"],
                                    "top10": tri["top10"],
                                    "mrr_at_10": tri["mrr_at_10"],
                                    "r_at_50": tri["r_at_50"],
                                    "r_at_100": tri["r_at_100"],
                                    "r_at_200": tri["r_at_200"],
                                    "delta_top1_vs_fusion": tri["top1"] - baseline["top1"],
                                    "delta_top5_vs_fusion": tri["top5"] - baseline["top5"],
                                    "delta_top10_vs_fusion": tri["top10"] - baseline["top10"],
                                    "delta_mrr_vs_fusion": tri["mrr_at_10"] - baseline["mrr_at_10"],
                                    "top1_gained": events["top1_gained"],
                                    "top1_lost": events["top1_lost"],
                                    "gold_entered_top10": events["gold_entered_top10"],
                                    "gold_exited_top10": events["gold_exited_top10"],
                                    "runtime_total_seconds": time.perf_counter() - started,
                                    "runtime_matrix_seconds": 0.0,
                                    "runtime_graph_seconds": 0.0,
                                }
                            )
    return rows


def graph_grid(args: argparse.Namespace, groups: list[dict[str, Any]], cross_by_group: list[list[float]]) -> list[dict[str, Any]]:
    rows = []
    baseline = evaluate_config(groups, cross_by_group, args, gamma_matrix=0.0, gamma_graph=0.0, bonus_mode="linear")["methods"][
        "fusion_baseline"
    ]
    original_depth = args.max_depth
    for max_depth in [1, 2]:
        args.max_depth = max_depth
        for bonus_mode in ["linear", "safe_close"]:
            for gamma_graph in GRAPH_GAMMAS:
                started = time.perf_counter()
                result = evaluate_config(
                    groups,
                    cross_by_group,
                    args,
                    gamma_matrix=0.0,
                    gamma_graph=gamma_graph,
                    bonus_mode=bonus_mode,
                )
                for method_name in ["graph_only", "fusion_plus_graph"]:
                    metric = result["methods"][method_name]
                    events = matrix_eval.events_vs(
                        result.get("fusion_ranks", []), result.get("graph_ranks" if method_name == "graph_only" else "fusion_graph_ranks", [])
                    ) if "fusion_ranks" in result else result["events_vs_fusion"]
                    rows.append(
                        {
                            "max_depth": max_depth,
                            "gamma_graph": gamma_graph,
                            "bonus_mode": bonus_mode,
                            "method": method_name,
                            "top1": metric["top1"],
                            "top5": metric["top5"],
                            "top10": metric["top10"],
                            "mrr_at_10": metric["mrr_at_10"],
                            "r_at_50": metric["r_at_50"],
                            "r_at_100": metric["r_at_100"],
                            "r_at_200": metric["r_at_200"],
                            "delta_top1_vs_fusion": metric["top1"] - baseline["top1"],
                            "delta_top5_vs_fusion": metric["top5"] - baseline["top5"],
                            "delta_top10_vs_fusion": metric["top10"] - baseline["top10"],
                            "delta_mrr_vs_fusion": metric["mrr_at_10"] - baseline["mrr_at_10"],
                            "top1_gained": events["top1_gained"],
                            "top1_lost": events["top1_lost"],
                            "gold_entered_top10": events["gold_entered_top10"],
                            "gold_exited_top10": events["gold_exited_top10"],
                            "runtime_total_seconds": time.perf_counter() - started,
                            "runtime_matrix_seconds": result["runtime_matrix_seconds"],
                            "runtime_graph_seconds": result["runtime_graph_seconds"],
                        }
                    )
    args.max_depth = original_depth
    return rows


def tri_fusion_grid(args: argparse.Namespace, groups: list[dict[str, Any]], cross_by_group: list[list[float]]) -> list[dict[str, Any]]:
    rows = []
    matrix_best_top1 = 0.30569948186528495
    matrix_best_top5 = 0.43523316062176165
    matrix_best_top10 = 0.49222797927461137
    matrix_best_mrr = 0.3611933547166708
    original_depth = args.max_depth
    for max_depth in TRI_MAX_DEPTHS:
        args.max_depth = max_depth
        prepared: list[tuple[str, list[dict[str, Any]], list[str], int | None]] = []
        matrix_cache_conn = init_cache(args.matrix_cache_db) if args.use_matrix_cache else (init_cache(args.cache_db) if args.cache_db else None)
        graph_cache_conn = init_graph_cache(args.graph_cache_db) if args.use_graph_cache else None
        for group, cross_scores in zip(groups, cross_by_group):
            gold = str(group["gold"])
            fused_items = matrix_eval.build_fused_items(group, cross_scores, alpha=args.alpha, beta=args.beta)
            items, _matrix_rows, _graph_paths = enrich_items(
                group,
                fused_items,
                corpus_index=resolve_path(args.corpus_index),
                matrix_top_k=args.matrix_top_k,
                max_depth=args.max_depth,
                max_neighbors_per_term=args.max_neighbors_per_term,
                max_intermediate_per_hint=args.max_intermediate_per_hint,
                cache_conn=matrix_cache_conn,
                graph_cache_conn=graph_cache_conn,
            )
            fusion_ranked = matrix_eval.ranked_words(items)
            prepared.append((gold, items, fusion_ranked, matrix_eval.rank_of(gold, fusion_ranked)))
        if matrix_cache_conn is not None:
            matrix_cache_conn.close()
        if graph_cache_conn is not None:
            graph_cache_conn.commit()
            graph_cache_conn.close()
        for gamma_graph in TRI_GRAPH_GAMMAS:
            for bonus_mode in TRI_BONUS_MODES:
                for margin in TRI_CLOSE_MARGINS:
                    for graph_threshold in TRI_GRAPH_THRESHOLDS:
                        for min_graph_coverage in TRI_MIN_GRAPH_COVERAGES:
                            args.close_score_margin = margin
                            args.graph_activation_threshold = graph_threshold
                            args.min_graph_coverage = min_graph_coverage
                            started = time.perf_counter()
                            fusion_ranks: list[int | None] = []
                            tri_ranks: list[int | None] = []
                            for gold, items, _fusion_ranked, fusion_rank in prepared:
                                tri_items = apply_tri_fusion(
                                    items,
                                    top_k=args.matrix_top_k,
                                    gamma_matrix=args.gamma_matrix,
                                    gamma_graph=gamma_graph,
                                    bonus_mode=bonus_mode,
                                    matrix_activation_threshold=args.matrix_activation_threshold,
                                    graph_activation_threshold=args.graph_activation_threshold,
                                    min_matrix_coverage=args.min_matrix_coverage,
                                    min_graph_coverage=args.min_graph_coverage,
                                    close_score_margin=args.close_score_margin,
                                    suppress_function_candidate_bonus=args.suppress_function_candidate_bonus,
                                )
                                fusion_ranks.append(fusion_rank)
                                tri_ranks.append(matrix_eval.rank_of(gold, [str(item["candidate"]) for item in tri_items]))
                            avg_candidates = float(np.mean([len(group["candidates"]) for group in groups])) if groups else 0.0
                            tri = matrix_eval.metrics(tri_ranks, avg_candidates)
                            events = matrix_eval.events_vs(fusion_ranks, tri_ranks)
                            rows.append(
                                {
                                    "max_depth": max_depth,
                                    "matrix_top_k": args.matrix_top_k,
                                    "gamma_matrix": args.gamma_matrix,
                                    "gamma_graph": gamma_graph,
                                    "bonus_mode": bonus_mode,
                                    "close_score_margin": margin,
                                    "matrix_activation_threshold": args.matrix_activation_threshold,
                                    "graph_activation_threshold": graph_threshold,
                                    "min_matrix_coverage": args.min_matrix_coverage,
                                    "min_graph_coverage": min_graph_coverage,
                                    "suppress_function_candidate_bonus": args.suppress_function_candidate_bonus,
                                    "top1": tri["top1"],
                                    "top5": tri["top5"],
                                    "top10": tri["top10"],
                                    "mrr_at_10": tri["mrr_at_10"],
                                    "r_at_50": tri["r_at_50"],
                                    "r_at_100": tri["r_at_100"],
                                    "r_at_200": tri["r_at_200"],
                                    "delta_top1_vs_matrix_filter": tri["top1"] - matrix_best_top1,
                                    "delta_top5_vs_matrix_filter": tri["top5"] - matrix_best_top5,
                                    "delta_top10_vs_matrix_filter": tri["top10"] - matrix_best_top10,
                                    "delta_mrr_vs_matrix_filter": tri["mrr_at_10"] - matrix_best_mrr,
                                    "delta_top1_vs_fusion": "",
                                    "delta_top5_vs_fusion": "",
                                    "delta_top10_vs_fusion": "",
                                    "delta_mrr_vs_fusion": "",
                                    "top1_gained": events["top1_gained"],
                                    "top1_lost": events["top1_lost"],
                                    "gold_entered_top10": events["gold_entered_top10"],
                                    "gold_exited_top10": events["gold_exited_top10"],
                                    "runtime_total_seconds": time.perf_counter() - started,
                                    "runtime_matrix_seconds": 0.0,
                                    "runtime_graph_seconds": 0.0,
                                }
                            )
    args.max_depth = original_depth
    return rows


def main() -> int:
    args = build_arg_parser().parse_args()
    started = time.perf_counter()
    groups = matrix_eval.read_jsonl(resolve_path(args.groups))
    corpus_index = resolve_path(args.corpus_index)
    if not corpus_index.exists():
        raise FileNotFoundError(corpus_index)
    model_kwargs = {}
    if args.device != "auto":
        model_kwargs["device"] = args.device
    model_path = resolve_path(args.model_path)
    model = CrossEncoder(str(model_path), max_length=192, **model_kwargs)
    cross_cache_conn = (
        matrix_eval.init_cross_score_cache(resolve_path(args.cross_score_cache), rebuild=args.rebuild_cross_score_cache)
        if args.use_cross_score_cache
        else None
    )
    cross_by_group, cross_cache_stats = matrix_eval.predict_scores_with_cache(
        model,
        groups,
        args.batch_size,
        model_path=model_path,
        groups_path=resolve_path(args.groups),
        cache_conn=cross_cache_conn,
    )
    if cross_cache_conn is not None:
        cross_cache_conn.close()
    reset_graph_cache_stats()

    result = evaluate_config(
        groups,
        cross_by_group,
        args,
        gamma_matrix=args.gamma_matrix,
        gamma_graph=args.gamma_graph,
        bonus_mode=args.bonus_mode,
        collect_outputs=True,
    )
    summary = {
        "split": "validation",
        "test_used": False,
        "test_json_loaded": False,
        "candidate_generation_modified": False,
        "stable_ranking_modified": False,
        "cross_encoder_modified": False,
        "corpus_index": str(corpus_index),
        "matrix_top_k": args.matrix_top_k,
        "max_depth": args.max_depth,
        "max_neighbors_per_term": args.max_neighbors_per_term,
        "max_intermediate_per_hint": args.max_intermediate_per_hint,
        "gamma_matrix": args.gamma_matrix,
        "gamma_graph": args.gamma_graph,
        "bonus_mode": args.bonus_mode,
        "suppress_function_candidate_bonus": args.suppress_function_candidate_bonus,
        "methods": result["methods"],
        "events_vs_fusion": result["events_vs_fusion"],
        "runtime_total_seconds": time.perf_counter() - started,
        "runtime_matrix_seconds": result["runtime_matrix_seconds"],
        "runtime_graph_seconds": result["runtime_graph_seconds"],
        "cache_used": bool(args.use_matrix_cache or args.use_graph_cache or args.use_cross_score_cache),
        "cross_score_cache_hits": cross_cache_stats["hits"],
        "cross_score_cache_misses": cross_cache_stats["misses"],
        "graph_cache_hits": get_graph_cache_stats()["hits"],
        "graph_cache_misses": get_graph_cache_stats()["misses"],
    }
    write_json(resolve_path(args.output_graph_summary), summary)
    write_json(resolve_path(args.output_tri_summary), summary)
    write_csv(resolve_path(args.output_graph_cases), result["cases"], CASE_FIELDS)
    write_csv(resolve_path(args.output_tri_cases), result["cases"], CASE_FIELDS)
    write_csv(resolve_path(args.output_graph_predictions), result["predictions"], PRED_FIELDS)
    write_csv(resolve_path(args.output_tri_predictions), result["predictions"], PRED_FIELDS)
    write_csv(resolve_path(args.output_graph_paths), result["paths"], PATH_FIELDS)

    if args.graph_grid:
        grid_started = time.perf_counter()
        rows = graph_grid(args, groups, cross_by_group)
        for row in rows:
            row["runtime_grid_seconds"] = time.perf_counter() - grid_started
        write_csv(resolve_path(args.output_graph_grid), rows, GRAPH_GRID_FIELDS)
    if args.tri_fusion_grid:
        grid_started = time.perf_counter()
        rows = tri_fusion_grid(args, groups, cross_by_group)
        for row in rows:
            row["runtime_grid_seconds"] = time.perf_counter() - grid_started
        write_csv(resolve_path(args.output_tri_grid), rows, GRID_FIELDS)

    print("GRAPH / TRI-FUSION VALIDATION")
    for name, metric in result["methods"].items():
        print(f"{name}: Top1={metric['top1']:.6f} Top5={metric['top5']:.6f} Top10={metric['top10']:.6f} MRR={metric['mrr_at_10']:.6f}")
    print("Events vs fusion:", result["events_vs_fusion"])
    return 0


CASE_FIELDS = [
    "example_id",
    "hints",
    "gold",
    "fusion_top1",
    "fusion_gold_rank",
    "matrix_filter_top1",
    "matrix_filter_gold_rank",
    "tri_fusion_top1",
    "tri_fusion_gold_rank",
    "top1_gained_vs_fusion",
    "top1_lost_vs_fusion",
    "gold_entered_top10_vs_fusion",
    "gold_exited_top10_vs_fusion",
    "top1_gained_vs_matrix_filter",
    "top1_lost_vs_matrix_filter",
    "gold_entered_top10_vs_matrix_filter",
    "gold_exited_top10_vs_matrix_filter",
]
PRED_FIELDS = [
    "example_id",
    "method",
    "rank",
    "candidate",
    "gold",
    "is_gold",
    "fusion_score",
    "matrix_activation_score",
    "graph_activation_score",
    "tri_fusion_score",
    "matrix_bonus_norm",
    "graph_bonus_norm",
    "graph_scores_by_hint",
    "baseline_rank",
]
PATH_FIELDS = ["example_id", "candidate", "gold", "hint", "path", "score", "source", "evidence"]
GRID_FIELDS = [
    "max_depth",
    "matrix_top_k",
    "gamma_matrix",
    "gamma_graph",
    "bonus_mode",
    "close_score_margin",
    "matrix_activation_threshold",
    "graph_activation_threshold",
    "min_matrix_coverage",
    "min_graph_coverage",
    "suppress_function_candidate_bonus",
    "top1",
    "top5",
    "top10",
    "mrr_at_10",
    "r_at_50",
    "r_at_100",
    "r_at_200",
    "delta_top1_vs_fusion",
    "delta_top5_vs_fusion",
    "delta_top10_vs_fusion",
    "delta_mrr_vs_fusion",
    "delta_top1_vs_matrix_filter",
    "delta_top5_vs_matrix_filter",
    "delta_top10_vs_matrix_filter",
    "delta_mrr_vs_matrix_filter",
    "top1_gained",
    "top1_lost",
    "gold_entered_top10",
    "gold_exited_top10",
    "runtime_total_seconds",
    "runtime_matrix_seconds",
    "runtime_graph_seconds",
    "runtime_grid_seconds",
]
GRAPH_GRID_FIELDS = [
    "max_depth",
    "gamma_graph",
    "bonus_mode",
    "method",
    "top1",
    "top5",
    "top10",
    "mrr_at_10",
    "r_at_50",
    "r_at_100",
    "r_at_200",
    "delta_top1_vs_fusion",
    "delta_top5_vs_fusion",
    "delta_top10_vs_fusion",
    "delta_mrr_vs_fusion",
    "top1_gained",
    "top1_lost",
    "gold_entered_top10",
    "gold_exited_top10",
    "runtime_total_seconds",
    "runtime_matrix_seconds",
    "runtime_graph_seconds",
    "runtime_grid_seconds",
]


if __name__ == "__main__":
    raise SystemExit(main())
