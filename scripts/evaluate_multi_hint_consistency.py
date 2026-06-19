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

from multi_hint_consistency import apply_multi_hint_consistency_rerank, compute_consistency_features


DEFAULT_ALPHA = 0.70
DEFAULT_BETA = 0.30
GRID_TOP_K = [20, 50, 100]
GRID_WEIGHTS = [0.25, 0.50, 0.75, 1.00]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validation-only evaluation for the Multi-Hint Consistency Reranker."
    )
    parser.add_argument("--groups", default="data/cross_encoder_v2/validation_top200_full_groups.jsonl")
    parser.add_argument("--model-path", default="models/cross_encoder/ghigliottina_v2_hardneg_from_v1")
    parser.add_argument("--output-summary", default="diagnostics/multi_hint_consistency_validation_summary.json")
    parser.add_argument("--output-cases", default="diagnostics/multi_hint_consistency_validation_cases.csv")
    parser.add_argument(
        "--output-predictions",
        default="diagnostics/multi_hint_consistency_validation_predictions.csv",
    )
    parser.add_argument("--output-grid", default="diagnostics/multi_hint_consistency_grid_validation.csv")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA)
    parser.add_argument("--consistency-top-k", type=int, default=50)
    parser.add_argument("--consistency-weight", type=float, default=1.0)
    parser.add_argument("--min-strong-coverage", type=int, default=3)
    parser.add_argument("--grid-search", action="store_true")
    parser.add_argument("--manual-paglia-debug", action="store_true")
    return parser


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def json_field(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if lo == hi:
        return [0.0 for _ in values]
    return [(value - lo) / (hi - lo) for value in values]


def rank_of(gold: str, ranked: list[str]) -> int | None:
    for idx, item in enumerate(ranked, start=1):
        if item == gold:
            return idx
    return None


def hit(ranks: list[int | None], k: int) -> float:
    return float(np.mean([rank is not None and rank <= k for rank in ranks])) if ranks else 0.0


def mrr10(ranks: list[int | None]) -> float:
    return float(np.mean([0.0 if rank is None or rank > 10 else 1.0 / rank for rank in ranks])) if ranks else 0.0


def metrics(ranks: list[int | None], avg_candidates: float) -> dict[str, float]:
    return {
        "top1": hit(ranks, 1),
        "top5": hit(ranks, 5),
        "top10": hit(ranks, 10),
        "mrr_at_10": mrr10(ranks),
        "r_at_50": hit(ranks, 50),
        "r_at_100": hit(ranks, 100),
        "r_at_200": hit(ranks, 200),
        "candidate_recall": hit(ranks, 200),
        "avg_candidates": avg_candidates,
    }


def predict_scores(model: CrossEncoder, groups: list[dict[str, Any]], batch_size: int) -> list[list[float]]:
    pairs: list[list[str]] = []
    spans: list[tuple[int, int]] = []
    for group in groups:
        start = len(pairs)
        query = group.get("query_text") or "Indizi: " + "; ".join(group["hints"])
        for candidate in group["candidates"]:
            pairs.append([query, f"Candidato: {candidate['word']}"])
        spans.append((start, len(pairs)))

    scores = model.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=True,
        activation_fn=torch.nn.Identity(),
        convert_to_numpy=True,
    )
    flat = [float(score) for score in np.asarray(scores).reshape(-1)]
    return [flat[start:end] for start, end in spans]


def gained_lost(base_ranks: list[int | None], new_ranks: list[int | None]) -> dict[str, int]:
    return {
        "top1_gained": sum(1 for b, n in zip(base_ranks, new_ranks) if b != 1 and n == 1),
        "top1_lost": sum(1 for b, n in zip(base_ranks, new_ranks) if b == 1 and n != 1),
        "gold_entered_top10": sum(
            1 for b, n in zip(base_ranks, new_ranks) if (b is None or b > 10) and n is not None and n <= 10
        ),
        "gold_exited_top10": sum(
            1 for b, n in zip(base_ranks, new_ranks) if b is not None and b <= 10 and (n is None or n > 10)
        ),
    }


def manual_paglia_debug() -> dict[str, Any]:
    return compute_consistency_features(
        candidate="paglia",
        hints=["benevento", "cocco", "cervello", "legno", "castagna"],
        fusion_score=0.734,
        sources=["demauro", "corpus_ngram"],
        evidence_by_hint={"legno": ["paglia di legno"]},
        weight=1.0,
    )


def build_fused_items(
    group: dict[str, Any],
    cross_scores: list[float],
    *,
    alpha: float,
    beta: float,
) -> list[dict[str, Any]]:
    candidates = group["candidates"]
    base_norm = minmax([float(candidate.get("score", 0.0)) for candidate in candidates])
    cross_norm = minmax(cross_scores)
    fused_items: list[dict[str, Any]] = []
    for candidate, cross_score, base_score_norm, cross_score_norm in zip(candidates, cross_scores, base_norm, cross_norm):
        fusion_score = alpha * base_score_norm + beta * cross_score_norm
        fused_items.append(
            {
                "candidate": candidate["word"],
                "stable_score": float(candidate.get("score", 0.0)),
                "stable_score_norm": float(base_score_norm),
                "cross_encoder_score": float(cross_score),
                "cross_encoder_score_norm": float(cross_score_norm),
                "fusion_score": float(fusion_score),
                "sources": candidate.get("sources", []),
                "evidence_by_hint": candidate.get("evidence_by_hint", {}),
            }
        )
    fused_items.sort(key=lambda item: (-float(item["fusion_score"]), str(item["candidate"])))
    return fused_items


def ranked_words(items: list[dict[str, Any]]) -> list[str]:
    return [str(item["candidate"]) for item in items]


def item_for_candidate(items: list[dict[str, Any]], candidate: str) -> dict[str, Any] | None:
    for item in items:
        if item.get("candidate") == candidate:
            return item
    return None


def features_for_item(item: dict[str, Any] | None, hints: list[str], weight: float) -> dict[str, Any]:
    if not item:
        return {}
    if "verified_hint_count" in item:
        return item
    features = compute_consistency_features(
        candidate=str(item["candidate"]),
        hints=hints,
        fusion_score=float(item.get("fusion_score", item.get("score", 0.0))),
        sources=item.get("sources", []),
        evidence_by_hint=item.get("evidence_by_hint", {}),
        weight=weight,
    )
    enriched = dict(item)
    enriched.update(features)
    return enriched


def evaluate_configuration(
    groups: list[dict[str, Any]],
    cross_by_group: list[list[float]],
    *,
    alpha: float,
    beta: float,
    top_k: int,
    weight: float,
    collect_rows: bool = False,
) -> dict[str, Any]:
    baseline_ranks: list[int | None] = []
    consistency_ranks: list[int | None] = []
    cases: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []

    for group, cross_scores in zip(groups, cross_by_group):
        gold = group["gold"]
        hints = group["hints"]
        fused_items = build_fused_items(group, cross_scores, alpha=alpha, beta=beta)
        baseline_words = ranked_words(fused_items)
        baseline_gold_rank = rank_of(gold, baseline_words)
        consistency_items = apply_multi_hint_consistency_rerank(fused_items, hints, top_k=top_k, weight=weight)
        consistency_words = ranked_words(consistency_items)
        consistency_gold_rank = rank_of(gold, consistency_words)
        baseline_ranks.append(baseline_gold_rank)
        consistency_ranks.append(consistency_gold_rank)

        if not collect_rows:
            continue

        baseline_top1 = fused_items[0] if fused_items else {}
        consistency_top1 = consistency_items[0] if consistency_items else {}
        baseline_top1_features = features_for_item(baseline_top1, hints, weight)
        consistency_top1_features = features_for_item(consistency_top1, hints, weight)
        gold_item = item_for_candidate(consistency_items, gold) or item_for_candidate(fused_items, gold)
        gold_features = features_for_item(gold_item, hints, weight)
        top1_gained = baseline_gold_rank != 1 and consistency_gold_rank == 1
        top1_lost = baseline_gold_rank == 1 and consistency_gold_rank != 1
        gold_entered_top10 = (baseline_gold_rank is None or baseline_gold_rank > 10) and (
            consistency_gold_rank is not None and consistency_gold_rank <= 10
        )
        gold_exited_top10 = (baseline_gold_rank is not None and baseline_gold_rank <= 10) and (
            consistency_gold_rank is None or consistency_gold_rank > 10
        )

        cases.append(
            {
                "example_id": group["example_id"],
                "hints": "; ".join(hints),
                "gold": gold,
                "baseline_top1": baseline_top1.get("candidate", ""),
                "baseline_gold_rank": baseline_gold_rank or "",
                "consistency_top1": consistency_top1.get("candidate", ""),
                "consistency_gold_rank": consistency_gold_rank or "",
                "top1_changed": baseline_top1.get("candidate") != consistency_top1.get("candidate"),
                "top1_gained": top1_gained,
                "top1_lost": top1_lost,
                "gold_entered_top10": gold_entered_top10,
                "gold_exited_top10": gold_exited_top10,
                "baseline_top1_verified_hint_count": baseline_top1_features.get("verified_hint_count", ""),
                "baseline_top1_confidence_label": baseline_top1_features.get("confidence_label", ""),
                "consistency_top1_verified_hint_count": consistency_top1_features.get("verified_hint_count", ""),
                "consistency_top1_confidence_label": consistency_top1_features.get("confidence_label", ""),
                "gold_verified_hint_count": gold_features.get("verified_hint_count", ""),
                "gold_confidence_label": gold_features.get("confidence_label", ""),
                "baseline_top1_fusion_score": baseline_top1.get("fusion_score", ""),
                "consistency_top1_fusion_score": consistency_top1.get("fusion_score", ""),
                "consistency_top1_final_consistency_score": consistency_top1.get("final_consistency_score", ""),
            }
        )

        baseline_rank_by_candidate = {candidate: idx for idx, candidate in enumerate(baseline_words, start=1)}
        consistency_rank_by_candidate = {candidate: idx for idx, candidate in enumerate(consistency_words, start=1)}
        for rank, item in enumerate(consistency_items[:10], start=1):
            candidate = str(item["candidate"])
            baseline_rank = baseline_rank_by_candidate.get(candidate)
            consistency_rank = consistency_rank_by_candidate.get(candidate, rank)
            predictions.append(
                {
                    "example_id": group["example_id"],
                    "rank": rank,
                    "candidate": candidate,
                    "gold": gold,
                    "is_gold": candidate == gold,
                    "fusion_score": item.get("fusion_score", ""),
                    "final_consistency_score": item.get("final_consistency_score", item.get("fusion_score", "")),
                    "consistency_adjustment": item.get("consistency_adjustment", ""),
                    "verified_hint_count": item.get("verified_hint_count", ""),
                    "uncovered_hint_count": item.get("uncovered_hint_count", ""),
                    "covered_hints": "; ".join(item.get("covered_hints", [])),
                    "uncovered_hints": "; ".join(item.get("uncovered_hints", [])),
                    "confidence_label": item.get("confidence_label", ""),
                    "sources": "; ".join(str(source) for source in item.get("sources", [])),
                    "source_coverage_by_hint": json_field(item.get("source_coverage_by_hint", {})),
                    "mwe_hint_count": item.get("mwe_hint_count", ""),
                    "coverage_penalty": item.get("coverage_penalty", ""),
                    "coverage_bonus": item.get("coverage_bonus", ""),
                    "evidence_concentration_penalty": item.get("evidence_concentration_penalty", ""),
                    "baseline_rank": baseline_rank or "",
                    "consistency_rank": consistency_rank,
                    "rank_delta": (baseline_rank - consistency_rank) if baseline_rank is not None else "",
                }
            )

    avg_candidates = float(np.mean([len(group["candidates"]) for group in groups])) if groups else 0.0
    baseline_metrics = metrics(baseline_ranks, avg_candidates)
    consistency_metrics = metrics(consistency_ranks, avg_candidates)
    events = gained_lost(baseline_ranks, consistency_ranks)
    delta = {
        "top1": consistency_metrics["top1"] - baseline_metrics["top1"],
        "top5": consistency_metrics["top5"] - baseline_metrics["top5"],
        "top10": consistency_metrics["top10"] - baseline_metrics["top10"],
        "mrr_at_10": consistency_metrics["mrr_at_10"] - baseline_metrics["mrr_at_10"],
    }
    return {
        "baseline_ranks": baseline_ranks,
        "consistency_ranks": consistency_ranks,
        "baseline_metrics": baseline_metrics,
        "consistency_metrics": consistency_metrics,
        "events": events,
        "delta": delta,
        "cases": cases,
        "predictions": predictions,
    }


def build_grid_rows(
    groups: list[dict[str, Any]],
    cross_by_group: list[list[float]],
    *,
    alpha: float,
    beta: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    baseline_reference: dict[str, float] | None = None
    for top_k in GRID_TOP_K:
        for weight in GRID_WEIGHTS:
            result = evaluate_configuration(
                groups,
                cross_by_group,
                alpha=alpha,
                beta=beta,
                top_k=top_k,
                weight=weight,
                collect_rows=False,
            )
            baseline = result["baseline_metrics"]
            if baseline_reference is None:
                baseline_reference = baseline
            metrics_new = result["consistency_metrics"]
            events = result["events"]
            rows.append(
                {
                    "consistency_top_k": top_k,
                    "consistency_weight": weight,
                    "top1": metrics_new["top1"],
                    "top5": metrics_new["top5"],
                    "top10": metrics_new["top10"],
                    "mrr_at_10": metrics_new["mrr_at_10"],
                    "r_at_50": metrics_new["r_at_50"],
                    "r_at_100": metrics_new["r_at_100"],
                    "r_at_200": metrics_new["r_at_200"],
                    "delta_top1_vs_fusion": metrics_new["top1"] - baseline["top1"],
                    "delta_top5_vs_fusion": metrics_new["top5"] - baseline["top5"],
                    "delta_top10_vs_fusion": metrics_new["top10"] - baseline["top10"],
                    "delta_mrr_vs_fusion": metrics_new["mrr_at_10"] - baseline["mrr_at_10"],
                    "top1_gained": events["top1_gained"],
                    "top1_lost": events["top1_lost"],
                    "gold_entered_top10": events["gold_entered_top10"],
                    "gold_exited_top10": events["gold_exited_top10"],
                }
            )
    return rows


def print_validation_summary(summary: dict[str, Any], saved_paths: list[Path]) -> None:
    baseline = summary["baseline_fusion"]
    consistency = summary["fusion_plus_consistency"]
    delta = summary["delta"]
    events = summary["events"]
    print("\nVALIDATION RESULTS\n")
    print("Baseline fusion:")
    print(f"Top1: {baseline['top1']:.6f}")
    print(f"Top5: {baseline['top5']:.6f}")
    print(f"Top10: {baseline['top10']:.6f}")
    print(f"MRR@10: {baseline['mrr_at_10']:.6f}")
    print(f"R@50/R@100/R@200: {baseline['r_at_50']:.6f} / {baseline['r_at_100']:.6f} / {baseline['r_at_200']:.6f}")
    print("\nFusion + Multi-Hint Consistency:")
    print(f"Top1: {consistency['top1']:.6f}")
    print(f"Top5: {consistency['top5']:.6f}")
    print(f"Top10: {consistency['top10']:.6f}")
    print(f"MRR@10: {consistency['mrr_at_10']:.6f}")
    print(
        f"R@50/R@100/R@200: {consistency['r_at_50']:.6f} / {consistency['r_at_100']:.6f} / {consistency['r_at_200']:.6f}"
    )
    print("\nDelta:")
    print(f"Top1: {delta['top1']:+.6f}")
    print(f"Top5: {delta['top5']:+.6f}")
    print(f"Top10: {delta['top10']:+.6f}")
    print(f"MRR@10: {delta['mrr_at_10']:+.6f}")
    print("\nEvents:")
    print(f"Top1 gained/lost: {events['top1_gained']} / {events['top1_lost']}")
    print(f"Gold entered/exited Top10: {events['gold_entered_top10']} / {events['gold_exited_top10']}")
    print("\nSaved:")
    for path in saved_paths:
        print(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def main() -> int:
    args = build_arg_parser().parse_args()
    started = time.time()
    groups_path = resolve_path(args.groups)
    model_path = resolve_path(args.model_path)
    summary_path = resolve_path(args.output_summary)
    cases_path = resolve_path(args.output_cases)
    predictions_path = resolve_path(args.output_predictions)
    grid_path = resolve_path(args.output_grid)

    groups = read_jsonl(groups_path)
    if any(group.get("split") == "test" for group in groups):
        raise ValueError("This script is validation-only; refusing to evaluate groups with split='test'.")

    manual_debug = manual_paglia_debug() if args.manual_paglia_debug else None
    device = None if args.device == "auto" else args.device
    model = CrossEncoder(str(model_path), max_length=args.max_length, device=device, activation_fn=torch.nn.Identity())
    cross_by_group = predict_scores(model, groups, args.batch_size)

    result = evaluate_configuration(
        groups,
        cross_by_group,
        alpha=args.alpha,
        beta=args.beta,
        top_k=args.consistency_top_k,
        weight=args.consistency_weight,
        collect_rows=True,
    )
    summary = {
        "split": "validation",
        "test_used": False,
        "training_done": False,
        "groups_file": args.groups,
        "model_path": args.model_path,
        "alpha": args.alpha,
        "beta": args.beta,
        "consistency_top_k": args.consistency_top_k,
        "consistency_weight": args.consistency_weight,
        "min_strong_coverage": args.min_strong_coverage,
        "baseline_fusion": result["baseline_metrics"],
        "fusion_plus_consistency": result["consistency_metrics"],
        "delta": result["delta"],
        "events": result["events"],
        "manual_paglia_debug": manual_debug,
        "runtime_seconds": time.time() - started,
    }

    write_json(summary_path, summary)
    write_csv(
        cases_path,
        result["cases"],
        [
            "example_id",
            "hints",
            "gold",
            "baseline_top1",
            "baseline_gold_rank",
            "consistency_top1",
            "consistency_gold_rank",
            "top1_changed",
            "top1_gained",
            "top1_lost",
            "gold_entered_top10",
            "gold_exited_top10",
            "baseline_top1_verified_hint_count",
            "baseline_top1_confidence_label",
            "consistency_top1_verified_hint_count",
            "consistency_top1_confidence_label",
            "gold_verified_hint_count",
            "gold_confidence_label",
            "baseline_top1_fusion_score",
            "consistency_top1_fusion_score",
            "consistency_top1_final_consistency_score",
        ],
    )
    write_csv(
        predictions_path,
        result["predictions"],
        [
            "example_id",
            "rank",
            "candidate",
            "gold",
            "is_gold",
            "fusion_score",
            "final_consistency_score",
            "consistency_adjustment",
            "verified_hint_count",
            "uncovered_hint_count",
            "covered_hints",
            "uncovered_hints",
            "confidence_label",
            "sources",
            "source_coverage_by_hint",
            "mwe_hint_count",
            "coverage_penalty",
            "coverage_bonus",
            "evidence_concentration_penalty",
            "baseline_rank",
            "consistency_rank",
            "rank_delta",
        ],
    )
    saved_paths = [summary_path, cases_path, predictions_path]

    if args.grid_search:
        grid_rows = build_grid_rows(groups, cross_by_group, alpha=args.alpha, beta=args.beta)
        write_csv(
            grid_path,
            grid_rows,
            [
                "consistency_top_k",
                "consistency_weight",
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
            ],
        )
        saved_paths.append(grid_path)

    print_validation_summary(summary, saved_paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
