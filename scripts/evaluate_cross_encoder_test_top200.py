from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from sentence_transformers import CrossEncoder


FIXED_TEST_GRID = [
    ("baseline", 1.00, 0.00),
    ("fusion_070_030", 0.70, 0.30),
    ("cross_only", 0.00, 1.00),
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Final test evaluation for the selected cross-encoder Top200 fusion.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--groups", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    return parser


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if math.isclose(lo, hi):
        return [0.0 for _ in values]
    return [(value - lo) / (hi - lo) for value in values]


def rank_of(gold: str, ranked_candidates: list[str]) -> int | None:
    for idx, candidate in enumerate(ranked_candidates, start=1):
        if candidate == gold:
            return idx
    return None


def topk(ranks: Iterable[int | None], k: int) -> float:
    values = [1.0 if rank is not None and rank <= k else 0.0 for rank in ranks]
    return float(np.mean(values)) if values else 0.0


def mrr_at_10(ranks: Iterable[int | None]) -> float:
    values = [0.0 if rank is None or rank > 10 else 1.0 / rank for rank in ranks]
    return float(np.mean(values)) if values else 0.0


def predict_scores(model: CrossEncoder, pairs: list[list[str]], batch_size: int) -> list[float]:
    if not pairs:
        return []
    scores = model.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=True,
        activation_fn=torch.nn.Identity(),
        convert_to_numpy=True,
    )
    return [float(score) for score in np.asarray(scores).reshape(-1)]


def metrics_from_ranks(
    config_name: str,
    alpha: float,
    beta: float,
    ranks: list[int | None],
    avg_candidates: float,
    baseline_ranks: list[int | None] | None = None,
) -> dict:
    top1_gained = top1_lost = gold_entered_top10 = gold_exited_top10 = 0
    if baseline_ranks is not None:
        top1_gained = sum(1 for baseline_rank, rank in zip(baseline_ranks, ranks) if baseline_rank != 1 and rank == 1)
        top1_lost = sum(1 for baseline_rank, rank in zip(baseline_ranks, ranks) if baseline_rank == 1 and rank != 1)
        gold_entered_top10 = sum(
            1
            for baseline_rank, rank in zip(baseline_ranks, ranks)
            if (baseline_rank is None or baseline_rank > 10) and rank is not None and rank <= 10
        )
        gold_exited_top10 = sum(
            1
            for baseline_rank, rank in zip(baseline_ranks, ranks)
            if baseline_rank is not None and baseline_rank <= 10 and (rank is None or rank > 10)
        )
    return {
        "config_name": config_name,
        "alpha": alpha,
        "beta": beta,
        "Top1": topk(ranks, 1),
        "Top5": topk(ranks, 5),
        "Top10": topk(ranks, 10),
        "MRR@10": mrr_at_10(ranks),
        "recall@50": topk(ranks, 50),
        "recall@100": topk(ranks, 100),
        "recall@200": topk(ranks, 200),
        "realistic_candidate_recall": topk(ranks, 200),
        "avg_candidates": avg_candidates,
        "Top1_gained": top1_gained,
        "Top1_lost": top1_lost,
        "gold_entered_Top10": gold_entered_top10,
        "gold_exited_Top10": gold_exited_top10,
    }


def main() -> int:
    args = build_arg_parser().parse_args()
    started = time.time()
    groups_path = Path(args.groups)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = None
    if args.device == "cuda":
        device = "cuda"
    elif args.device == "cpu":
        device = "cpu"

    groups = read_jsonl(groups_path)
    model = CrossEncoder(
        args.model_path,
        max_length=args.max_length,
        device=device,
        activation_fn=torch.nn.Identity(),
    )

    all_pairs: list[list[str]] = []
    spans: list[tuple[int, int]] = []
    for group in groups:
        start = len(all_pairs)
        query_text = group.get("query_text") or "Indizi: " + "; ".join(group["hints"])
        for candidate in group["candidates"]:
            all_pairs.append([query_text, f"Candidato: {candidate['word']}"])
        spans.append((start, len(all_pairs)))

    cross_scores = predict_scores(model, all_pairs, batch_size=args.batch_size)

    enriched_groups: list[dict] = []
    for group, (start, end) in zip(groups, spans):
        copied = dict(group)
        copied["candidates"] = [dict(candidate) for candidate in group["candidates"]]
        for candidate, score in zip(copied["candidates"], cross_scores[start:end]):
            candidate["cross_encoder_score"] = score
        enriched_groups.append(copied)

    avg_candidates = float(np.mean([len(group["candidates"]) for group in enriched_groups])) if enriched_groups else 0.0
    grid_rows: list[dict] = []
    rankings_by_config: dict[str, list[list[str]]] = {}
    ranks_by_config: dict[str, list[int | None]] = {}

    for config_name, alpha, beta in FIXED_TEST_GRID:
        ranks: list[int | None] = []
        rankings: list[list[str]] = []
        for group in enriched_groups:
            candidates = group["candidates"]
            base_norm = minmax([float(candidate.get("score", 0.0)) for candidate in candidates])
            cross_norm = minmax([float(candidate.get("cross_encoder_score", 0.0)) for candidate in candidates])
            fused = [alpha * base_score + beta * cross_score for base_score, cross_score in zip(base_norm, cross_norm)]
            ranked = [
                candidate["word"]
                for candidate, _ in sorted(zip(candidates, fused), key=lambda item: item[1], reverse=True)
            ]
            rankings.append(ranked)
            ranks.append(rank_of(group["gold"], ranked))
        rankings_by_config[config_name] = rankings
        ranks_by_config[config_name] = ranks
        grid_rows.append(metrics_from_ranks(config_name, alpha, beta, ranks, avg_candidates, ranks_by_config.get("baseline")))

    baseline = next(row for row in grid_rows if row["config_name"] == "baseline")
    fusion = next(row for row in grid_rows if row["config_name"] == "fusion_070_030")
    cross_only = next(row for row in grid_rows if row["config_name"] == "cross_only")

    with (output_dir / "test_full_top200_fusion_grid.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "config_name",
            "alpha",
            "beta",
            "Top1",
            "Top5",
            "Top10",
            "MRR@10",
            "recall@50",
            "recall@100",
            "recall@200",
            "realistic_candidate_recall",
            "avg_candidates",
            "Top1_gained",
            "Top1_lost",
            "gold_entered_Top10",
            "gold_exited_Top10",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(grid_rows)

    with (output_dir / "test_full_top200_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "example_id",
            "hints",
            "gold",
            "gold_in_top200",
            "baseline_pred",
            "cross_pred",
            "fusion_070_030_pred",
            "gold_rank_baseline",
            "gold_rank_cross",
            "gold_rank_fusion_070_030",
            "top10_baseline",
            "top10_cross",
            "top10_fusion_070_030",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for idx, group in enumerate(enriched_groups):
            baseline_ranked = rankings_by_config["baseline"][idx]
            cross_ranked = rankings_by_config["cross_only"][idx]
            fusion_ranked = rankings_by_config["fusion_070_030"][idx]
            writer.writerow(
                {
                    "example_id": group["example_id"],
                    "hints": "; ".join(group["hints"]),
                    "gold": group["gold"],
                    "gold_in_top200": group["gold_in_top200"],
                    "baseline_pred": baseline_ranked[0] if baseline_ranked else "",
                    "cross_pred": cross_ranked[0] if cross_ranked else "",
                    "fusion_070_030_pred": fusion_ranked[0] if fusion_ranked else "",
                    "gold_rank_baseline": ranks_by_config["baseline"][idx],
                    "gold_rank_cross": ranks_by_config["cross_only"][idx],
                    "gold_rank_fusion_070_030": ranks_by_config["fusion_070_030"][idx],
                    "top10_baseline": "; ".join(baseline_ranked[:10]),
                    "top10_cross": "; ".join(cross_ranked[:10]),
                    "top10_fusion_070_030": "; ".join(fusion_ranked[:10]),
                }
            )

    summary = {
        "model_path": args.model_path,
        "groups": str(groups_path),
        "output_dir": str(output_dir),
        "runtime_seconds": time.time() - started,
        "num_examples": len(enriched_groups),
        "avg_candidates": avg_candidates,
        "baseline": baseline,
        "fusion_070_030": fusion,
        "cross_only": cross_only,
        "run_type": "final_evaluation",
        "tuning_split": "validation",
        "final_eval_split": "test",
        "test_used_for_tuning": False,
        "uses_test_derived_rules": False,
        "use_hint_seed_misses": False,
        "use_ngram_seed_misses": False,
        "use_llm_candidates": False,
        "use_cross_encoder": True,
        "cross_encoder_model_path": args.model_path,
        "fusion_selected_on": "validation",
        "fusion_alpha": 0.70,
        "fusion_beta": 0.30,
        "training_done": False,
    }
    write_json(output_dir / "test_full_top200_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
