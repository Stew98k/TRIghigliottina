from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from candidates import train_solution_vocabulary
from corpus_retrieval import build_ngram_index_from_expressions, load_external_corpus_index
from load_data import load_examples, train_validation_split
from main import FINAL_GENERICITY_WEIGHT, FINAL_QUALITY_WEIGHT, FINAL_RANKING_MODE, apply_final_ranking_adjustment, build_solver
from mlm_candidates import DEFAULT_MLM_MODEL, MLMCandidateGenerator
from resources import build_token_index, build_word_vocabulary, expressions_from_training_examples, load_expressions


DATASET_DIR = ROOT / "data" / "raw" / "dataset"
RESOURCES_DIR = ROOT / "data" / "raw" / "lexical_resources"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Final solution evaluation with per-example runtime and 60s timeout.")
    parser.add_argument("--eval-split", choices=["validation", "test"], default="test")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--system", default="hybrid_symbolic_embeddings")
    parser.add_argument("--embedding-model", default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
    parser.add_argument("--embedding-per-hint-weight", type=float, default=0.0)
    parser.add_argument("--use-mlm", action="store_true")
    parser.add_argument("--mlm-model", default=DEFAULT_MLM_MODEL)
    parser.add_argument("--mlm-top-k", type=int, default=5)
    parser.add_argument("--mlm-expanded-patterns", action="store_true")
    parser.add_argument("--mlm-topk-strong", type=int, default=20)
    parser.add_argument("--mlm-topk-medium", type=int, default=10)
    parser.add_argument("--mlm-topk-weak", type=int, default=5)
    parser.add_argument("--mlm-score-weight", type=float, default=2.0)
    parser.add_argument("--mlm-coverage-weight", type=float, default=2.0)
    parser.add_argument("--mlm-pattern-weight", type=float, default=1.5)
    parser.add_argument("--mlm-max-boost", type=float, default=6.0)
    parser.add_argument("--use-hint-expansion", action="store_true")
    parser.add_argument("--use-corpus-ngram", action="store_true")
    parser.add_argument("--use-external-corpus-ngram", action="store_true")
    parser.add_argument("--external-corpus-index", default="")
    parser.add_argument("--external-corpus-max-results-per-hint", type=int, default=50)
    parser.add_argument("--external-corpus-max-candidates-per-example", type=int, default=100)
    parser.add_argument("--with-cross-encoder-fusion", action="store_true")
    parser.add_argument("--cross-encoder-model-path", default="models/cross_encoder/ghigliottina_v2_hardneg_from_v1")
    parser.add_argument("--fusion-alpha", type=float, default=0.70)
    parser.add_argument("--fusion-beta", type=float, default=0.30)
    parser.add_argument("--cross-encoder-batch-size", type=int, default=16)
    parser.add_argument("--cross-encoder-max-length", type=int, default=192)
    parser.add_argument("--cross-encoder-device", default="auto", choices=["auto", "cuda", "cpu"])
    return parser


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if math.isclose(lo, hi):
        return [0.0 for _ in values]
    return [(value - lo) / (hi - lo) for value in values]


def build_solver_from_args(args, train_split):
    expressions = load_expressions(RESOURCES_DIR)
    expressions.extend(expressions_from_training_examples(train_split))
    token_index = build_token_index(expressions)
    train_solutions = train_solution_vocabulary(train_split)
    word_vocabulary = build_word_vocabulary(expressions, train_solutions)
    mlm_generator = None
    if args.use_mlm:
        mlm_generator = MLMCandidateGenerator(
            model_name=args.mlm_model,
            top_k=args.mlm_top_k,
            expanded_patterns=args.mlm_expanded_patterns,
            group_top_k={"strong": args.mlm_topk_strong, "medium": args.mlm_topk_medium, "weak": args.mlm_topk_weak},
        )
    external_corpus_index_obj = None
    if args.use_external_corpus_ngram:
        external_corpus_index_obj = load_external_corpus_index(Path(args.external_corpus_index))
    solver_args = SimpleNamespace(
        embedding_model=args.embedding_model,
        mlm_score_weight=args.mlm_score_weight,
        mlm_coverage_weight=args.mlm_coverage_weight,
        mlm_pattern_weight=args.mlm_pattern_weight,
        mlm_max_boost=args.mlm_max_boost,
        use_hint_expansion=args.use_hint_expansion,
        use_hint_seed_misses=False,
        corpus_ngram_index=build_ngram_index_from_expressions(expressions) if args.use_corpus_ngram else None,
        external_corpus_index_obj=external_corpus_index_obj,
        external_corpus_max_results_per_hint=args.external_corpus_max_results_per_hint,
        external_corpus_max_candidates_per_example=args.external_corpus_max_candidates_per_example,
        llm_generator=None,
        embedding_per_hint_weight=getattr(args, "embedding_per_hint_weight", 0.0),
    )
    return build_solver(args.system, expressions, token_index, train_solutions, word_vocabulary, mlm_generator, solver_args)


def select_examples(split: str):
    train_all = load_examples(DATASET_DIR / "train.json")
    train_split, validation_split = train_validation_split(train_all)
    if split == "validation":
        return train_split, validation_split
    return train_split, load_examples(DATASET_DIR / "test.json")


def predict_cross_scores(model, query_text: str, candidates, batch_size: int) -> list[float]:
    pairs = [[query_text, f"Candidato: {candidate.candidate}"] for candidate in candidates[:200]]
    scores = model.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False,
        activation_fn=torch.nn.Identity(),
        convert_to_numpy=True,
    )
    return [float(score) for score in np.asarray(scores).reshape(-1)]


def summarize(rows: list[dict], method: str) -> dict:
    selected = [row for row in rows if row["method"] == method]
    runtimes = [float(row["runtime_seconds"]) for row in selected]
    total = len(selected)
    correct = sum(1 for row in selected if row["is_correct_raw"])
    solved = sum(1 for row in selected if row["is_solved_official"])
    over = sum(1 for row in selected if row["timeout_60s"])
    return {
        "method": method,
        "num_examples": total,
        "accuracy_raw": correct / total if total else 0.0,
        "accuracy_with_timeout": solved / total if total else 0.0,
        "avg_runtime_seconds": statistics.mean(runtimes) if runtimes else 0.0,
        "median_runtime_seconds": statistics.median(runtimes) if runtimes else 0.0,
        "max_runtime_seconds": max(runtimes) if runtimes else 0.0,
        "num_examples_over_60s": over,
        "percent_examples_over_60s": over / total if total else 0.0,
        "total_runtime_seconds": sum(runtimes),
    }


def main() -> int:
    args = build_arg_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_split, eval_examples = select_examples(args.eval_split)
    solver_setup_started = time.perf_counter()
    solver = build_solver_from_args(args, train_split)
    solver_setup_runtime = time.perf_counter() - solver_setup_started

    raw_ranked = []
    solution_runtimes: dict[int, float] = {}
    for example in eval_examples:
        started = time.perf_counter()
        predictions = solver.rank(example.normalized_hints)
        solution_runtimes[example.id] = time.perf_counter() - started
        raw_ranked.append((example, predictions))
    adjustment_started = time.perf_counter()
    ranked = apply_final_ranking_adjustment(raw_ranked)
    adjustment_runtime = time.perf_counter() - adjustment_started
    adjustment_runtime_per_example = adjustment_runtime / len(eval_examples) if eval_examples else 0.0

    cross_model = None
    cross_encoder_setup_runtime = 0.0
    if args.with_cross_encoder_fusion:
        from sentence_transformers import CrossEncoder

        device = None if args.cross_encoder_device == "auto" else args.cross_encoder_device
        cross_encoder_setup_started = time.perf_counter()
        cross_model = CrossEncoder(
            args.cross_encoder_model_path,
            max_length=args.cross_encoder_max_length,
            device=device,
            activation_fn=torch.nn.Identity(),
        )
        cross_encoder_setup_runtime = time.perf_counter() - cross_encoder_setup_started

    rows: list[dict] = []
    for example, predictions in ranked:
        base_pred = predictions[0].candidate if predictions else ""
        runtime_solution = solution_runtimes[example.id] + adjustment_runtime_per_example
        rows.append(
            {
                "method": "stable_ranking",
                "example_id": example.id,
                "split": args.eval_split,
                "hints": "; ".join(example.hints),
                "gold_solution": example.normalized_solution,
                "predicted_solution": base_pred,
                "is_correct_raw": base_pred == example.normalized_solution,
                "runtime_seconds": runtime_solution,
                "runtime_solution_seconds": runtime_solution,
                "runtime_cross_encoder_seconds": 0.0,
                "timeout_60s": runtime_solution > 60.0,
                "is_solved_official": base_pred == example.normalized_solution and runtime_solution <= 60.0,
            }
        )
        if cross_model is not None:
            query = "Indizi: " + "; ".join(example.normalized_hints)
            started = time.perf_counter()
            cross_scores = predict_cross_scores(cross_model, query, predictions, args.cross_encoder_batch_size)
            ce_runtime = time.perf_counter() - started
            top_predictions = predictions[:200]
            base_norm = minmax([float(item.score) for item in top_predictions])
            cross_norm = minmax(cross_scores)
            fused = [args.fusion_alpha * b + args.fusion_beta * c for b, c in zip(base_norm, cross_norm)]
            fused_ranked = [item.candidate for item, _score in sorted(zip(top_predictions, fused), key=lambda pair: pair[1], reverse=True)]
            pred = fused_ranked[0] if fused_ranked else ""
            total_runtime = runtime_solution + ce_runtime
            rows.append(
                {
                    "method": "cross_encoder_fusion_070_030",
                    "example_id": example.id,
                    "split": args.eval_split,
                    "hints": "; ".join(example.hints),
                    "gold_solution": example.normalized_solution,
                    "predicted_solution": pred,
                    "is_correct_raw": pred == example.normalized_solution,
                    "runtime_seconds": total_runtime,
                    "runtime_solution_seconds": runtime_solution,
                    "runtime_cross_encoder_seconds": ce_runtime,
                    "timeout_60s": total_runtime > 60.0,
                    "is_solved_official": pred == example.normalized_solution and total_runtime <= 60.0,
                }
            )

    pred_path = output_dir / "final_evaluation_runtime_predictions.csv"
    with pred_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    methods = sorted({row["method"] for row in rows})
    summary = {
        "split": args.eval_split,
        "run_type": "final_evaluation" if args.eval_split == "test" else "validation_evaluation",
        "tuning_split": "validation",
        "final_eval_split": args.eval_split if args.eval_split == "test" else None,
        "ranking_mode": FINAL_RANKING_MODE,
        "quality_weight": FINAL_QUALITY_WEIGHT,
        "genericity_weight": FINAL_GENERICITY_WEIGHT,
        "cross_encoder_model": args.cross_encoder_model_path if args.with_cross_encoder_fusion else "",
        "fusion_alpha": args.fusion_alpha if args.with_cross_encoder_fusion else None,
        "fusion_beta": args.fusion_beta if args.with_cross_encoder_fusion else None,
        "test_used_for_tuning": False,
        "uses_test_derived_rules": False,
        "use_llm_candidates": False,
        "use_cross_encoder": args.with_cross_encoder_fusion,
        "use_hint_seed_misses": False,
        "use_ngram_seed_misses": False,
        "setup_time_seconds": solver_setup_runtime + cross_encoder_setup_runtime,
        "solver_setup_time_seconds": solver_setup_runtime,
        "cross_encoder_setup_time_seconds": cross_encoder_setup_runtime,
        "final_ranking_adjustment_runtime_seconds": adjustment_runtime,
        "final_ranking_adjustment_runtime_per_example_seconds": adjustment_runtime_per_example,
        "methods": {method: summarize(rows, method) for method in methods},
    }
    (output_dir / "final_evaluation_runtime_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
