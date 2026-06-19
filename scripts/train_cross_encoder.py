from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from sentence_transformers import CrossEncoder, InputExample
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data" / "cross_encoder"
DEFAULT_OUTPUT_DIR = ROOT / "models" / "cross_encoder" / "ghigliottina_v1"


FUSION_GRID = [
    ("baseline", 1.00, 0.00),
    ("fusion_090_010", 0.90, 0.10),
    ("fusion_085_015", 0.85, 0.15),
    ("fusion_080_020", 0.80, 0.20),
    ("fusion_070_030", 0.70, 0.30),
    ("fusion_050_050", 0.50, 0.50),
    ("cross_only", 0.00, 1.00),
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune a Ghigliottina cross-encoder reranker.")
    parser.add_argument("--train-pairs", default=str(DEFAULT_DATA_DIR / "train_pairs.jsonl"))
    parser.add_argument("--validation-groups", default=str(DEFAULT_DATA_DIR / "validation_groups.jsonl"))
    parser.add_argument("--validation-pairs", default=str(DEFAULT_DATA_DIR / "validation_pairs.jsonl"))
    parser.add_argument("--model-name", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument(
        "--evaluation-steps",
        type=int,
        default=0,
        help="Internal CrossEncoder.fit evaluation steps. Default 0; validation reranking is computed after training.",
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--limit-train-pairs", type=int, default=0)
    parser.add_argument("--limit-validation-groups", type=int, default=0)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--use-amp", action="store_true")
    return parser


def read_jsonl(path: Path, limit: int = 0) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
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


def mrr_at_10(ranks: Iterable[int | None]) -> float:
    values = [0.0 if rank is None or rank > 10 else 1.0 / rank for rank in ranks]
    return float(np.mean(values)) if values else 0.0


def topk(ranks: Iterable[int | None], k: int) -> float:
    values = [1.0 if rank is not None and rank <= k else 0.0 for rank in ranks]
    return float(np.mean(values)) if values else 0.0


def rows_to_examples(rows: list[dict]) -> list[InputExample]:
    return [
        InputExample(texts=[row["query_text"], row["candidate_text"]], label=float(row["label"]))
        for row in rows
    ]


def validation_pair_lookup(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    lookup: dict[tuple[str, str], dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            lookup[(str(row["example_id"]), row["candidate"])] = row
    return lookup


def group_candidates(group: dict, pair_lookup: dict[tuple[str, str], dict], include_oracle_positive: bool) -> list[dict]:
    seen: set[str] = set()
    candidates: list[dict] = []

    def add_candidate(word: str, score: float | None, rank: int | None, is_gold: bool) -> None:
        if not word or word in seen:
            return
        seen.add(word)
        candidates.append(
            {
                "word": word,
                "score": float(score) if score is not None else None,
                "rank": rank,
                "is_gold": is_gold,
            }
        )

    positive = group["positive"]
    pair_row = pair_lookup.get((str(group["example_id"]), positive), {})
    positive_rank = group.get("positive_rank", pair_row.get("candidate_rank"))
    positive_score = group.get("positive_score", pair_row.get("candidate_score"))

    if include_oracle_positive or group.get("gold_in_top200", False):
        add_candidate(positive, positive_score, positive_rank, True)

    for negative in group.get("negatives", []):
        add_candidate(negative["word"], negative.get("score"), negative.get("rank"), False)

    return candidates


def predict_scores(model: CrossEncoder, pairs: list[list[str]], batch_size: int) -> list[float]:
    if not pairs:
        return []
    scores = model.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False,
        activation_fn=torch.nn.Identity(),
    )
    return [float(score) for score in np.asarray(scores).reshape(-1)]


def evaluate_groups(
    model: CrossEncoder,
    groups: list[dict],
    pair_lookup: dict[tuple[str, str], dict],
    batch_size: int,
    *,
    include_oracle_positive: bool,
) -> tuple[list[dict], dict[str, dict]]:
    examples: list[dict] = []
    all_pairs: list[list[str]] = []
    spans: list[tuple[int, int]] = []

    for group in groups:
        candidates = group_candidates(group, pair_lookup, include_oracle_positive=include_oracle_positive)
        start = len(all_pairs)
        for candidate in candidates:
            all_pairs.append([group["query_text"], f"Candidato: {candidate['word']}"])
        spans.append((start, len(all_pairs)))
        examples.append({"group": group, "candidates": candidates})

    cross_scores = predict_scores(model, all_pairs, batch_size=batch_size)

    for example, (start, end) in zip(examples, spans):
        for candidate, score in zip(example["candidates"], cross_scores[start:end]):
            candidate["cross_score"] = score

    metrics_by_config: dict[str, dict] = {}
    for config_name, alpha, beta in FUSION_GRID:
        ranks: list[int | None] = []
        candidate_counts: list[int] = []
        for example in examples:
            candidates = example["candidates"]
            candidate_counts.append(len(candidates))
            base_values = [candidate["score"] if candidate["score"] is not None else -1e9 for candidate in candidates]
            cross_values = [candidate["cross_score"] for candidate in candidates]
            base_norm = minmax(base_values)
            cross_norm = minmax(cross_values)
            fused = [
                alpha * base_score + beta * cross_score
                for base_score, cross_score in zip(base_norm, cross_norm)
            ]
            ranked = [
                candidate["word"]
                for candidate, _ in sorted(zip(candidates, fused), key=lambda item: item[1], reverse=True)
            ]
            ranks.append(rank_of(example["group"]["positive"], ranked))

        metrics_by_config[config_name] = {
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
            "avg_candidates": float(np.mean(candidate_counts)) if candidate_counts else 0.0,
            "notes": "oracle_with_positive" if include_oracle_positive else "realistic_top200",
        }

    return examples, metrics_by_config


def best_fusion(metrics_by_config: dict[str, dict]) -> dict:
    return max(
        metrics_by_config.values(),
        key=lambda row: (row["MRR@10"], row["Top1"], row["Top5"], row["Top10"], -row["beta"]),
    )


def write_fusion_grid(path: Path, realistic: dict[str, dict], oracle: dict[str, dict]) -> None:
    fieldnames = [
        "config_name",
        "alpha",
        "beta",
        "mode",
        "Top1",
        "Top5",
        "Top10",
        "MRR@10",
        "recall@50",
        "recall@100",
        "recall@200",
        "realistic_candidate_recall",
        "avg_candidates",
        "notes",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for mode, rows in [("realistic_top200", realistic), ("oracle_with_positive", oracle)]:
            for row in rows.values():
                payload = dict(row)
                payload["mode"] = mode
                writer.writerow(payload)


def write_predictions(
    path: Path,
    examples: list[dict],
    best_alpha: float,
    best_beta: float,
) -> None:
    fieldnames = [
        "example_id",
        "hints",
        "gold",
        "gold_in_top200",
        "baseline_pred",
        "cross_pred",
        "fused_pred",
        "gold_rank_baseline",
        "gold_rank_cross",
        "gold_rank_fused",
        "top10_fused",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for example in examples:
            group = example["group"]
            candidates = example["candidates"]
            base_values = [candidate["score"] if candidate["score"] is not None else -1e9 for candidate in candidates]
            cross_values = [candidate["cross_score"] for candidate in candidates]
            base_norm = minmax(base_values)
            cross_norm = minmax(cross_values)
            fused_values = [
                best_alpha * base_score + best_beta * cross_score
                for base_score, cross_score in zip(base_norm, cross_norm)
            ]

            baseline_ranked = [
                candidate["word"]
                for candidate in sorted(candidates, key=lambda item: item["score"] if item["score"] is not None else -1e9, reverse=True)
            ]
            cross_ranked = [
                candidate["word"]
                for candidate in sorted(candidates, key=lambda item: item["cross_score"], reverse=True)
            ]
            fused_ranked = [
                candidate["word"]
                for candidate, _ in sorted(zip(candidates, fused_values), key=lambda item: item[1], reverse=True)
            ]

            writer.writerow(
                {
                    "example_id": group["example_id"],
                    "hints": "; ".join(group["hints"]),
                    "gold": group["positive"],
                    "gold_in_top200": group.get("gold_in_top200", False),
                    "baseline_pred": baseline_ranked[0] if baseline_ranked else "",
                    "cross_pred": cross_ranked[0] if cross_ranked else "",
                    "fused_pred": fused_ranked[0] if fused_ranked else "",
                    "gold_rank_baseline": rank_of(group["positive"], baseline_ranked),
                    "gold_rank_cross": rank_of(group["positive"], cross_ranked),
                    "gold_rank_fused": rank_of(group["positive"], fused_ranked),
                    "top10_fused": "; ".join(fused_ranked[:10]),
                }
            )


def write_metrics_csv(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(payload.keys()))
        writer.writeheader()
        writer.writerow(payload)


def estimate_bce_loss(model: CrossEncoder, rows: list[dict], batch_size: int) -> float:
    if not rows:
        return 0.0
    pairs = [[row["query_text"], row["candidate_text"]] for row in rows]
    labels = np.asarray([float(row["label"]) for row in rows], dtype=np.float32)
    scores = np.asarray(predict_scores(model, pairs, batch_size=batch_size), dtype=np.float32)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor(scores),
        torch.tensor(labels),
    )
    return float(loss.item())


def main() -> int:
    args = build_arg_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train_path = Path(args.train_pairs)
    validation_groups_path = Path(args.validation_groups)
    validation_pairs_path = Path(args.validation_pairs)

    started = time.time()
    train_rows = read_jsonl(train_path, limit=args.limit_train_pairs)
    validation_groups = read_jsonl(validation_groups_path, limit=args.limit_validation_groups)
    pair_lookup = validation_pair_lookup(validation_pairs_path)

    device = None
    if args.device == "cuda":
        device = "cuda"
    elif args.device == "cpu":
        device = "cpu"

    model = CrossEncoder(
        args.model_name,
        num_labels=1,
        max_length=args.max_length,
        device=device,
        trust_remote_code=args.trust_remote_code,
        activation_fn=torch.nn.Identity(),
    )

    train_examples = rows_to_examples(train_rows)
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=args.batch_size)
    warmup_steps = int(len(train_dataloader) * args.epochs * args.warmup_ratio)

    model.fit(
        train_dataloader=train_dataloader,
        epochs=args.epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": args.learning_rate},
        evaluation_steps=args.evaluation_steps,
        output_path=str(output_dir),
        save_best_model=True,
        use_amp=args.use_amp,
        show_progress_bar=True,
    )
    model.save(str(output_dir))

    train_loss_final = estimate_bce_loss(model, train_rows, batch_size=args.batch_size)
    realistic_examples, realistic_metrics = evaluate_groups(
        model,
        validation_groups,
        pair_lookup,
        args.batch_size,
        include_oracle_positive=False,
    )
    _, oracle_metrics = evaluate_groups(
        model,
        validation_groups,
        pair_lookup,
        args.batch_size,
        include_oracle_positive=True,
    )

    best = best_fusion(realistic_metrics)
    cross_only = realistic_metrics["cross_only"]
    baseline = realistic_metrics["baseline"]
    elapsed = time.time() - started

    training_config = {
        "model_name": args.model_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "warmup_ratio": args.warmup_ratio,
        "warmup_steps": warmup_steps,
        "seed": args.seed,
        "train_pairs": str(train_path),
        "validation_groups": str(validation_groups_path),
        "validation_pairs": str(validation_pairs_path),
        "limit_train_pairs": args.limit_train_pairs,
        "limit_validation_groups": args.limit_validation_groups,
        "test_used": False,
        "use_llm": False,
        "use_seed_misses": False,
    }
    training_metrics = {
        "runtime_seconds": elapsed,
        "train_pairs_used": len(train_rows),
        "validation_groups_used": len(validation_groups),
        "train_loss_final": train_loss_final,
        "device": str(model.model.device),
        "best_fusion": best,
        "cross_only_realistic": cross_only,
        "baseline_realistic": baseline,
        "test_used": False,
    }

    write_json(output_dir / "training_config.json", training_config)
    write_json(output_dir / "training_metrics.json", training_metrics)
    write_json(
        output_dir / "validation_summary.json",
        {
            "best_fusion": best,
            "cross_only_realistic": cross_only,
            "baseline_realistic": baseline,
            "oracle_cross_only": oracle_metrics["cross_only"],
            "oracle_best_fusion": best_fusion(oracle_metrics),
            "test_used": False,
        },
    )
    write_fusion_grid(output_dir / "validation_fusion_grid.csv", realistic_metrics, oracle_metrics)
    write_metrics_csv(output_dir / "validation_rerank_metrics.csv", cross_only)
    write_predictions(output_dir / "validation_predictions.csv", realistic_examples, best["alpha"], best["beta"])

    print(json.dumps(training_metrics, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
