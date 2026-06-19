from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from candidates import train_solution_vocabulary
from corpus_retrieval import build_ngram_index_from_expressions, load_external_corpus_index
from load_data import load_examples, train_validation_split
from main import (
    FINAL_GENERICITY_WEIGHT,
    FINAL_QUALITY_WEIGHT,
    FINAL_RANKING_MODE,
    apply_final_ranking_adjustment,
    build_solver,
)
from mlm_candidates import DEFAULT_MLM_MODEL, MLMCandidateGenerator
from resources import (
    build_token_index,
    build_word_vocabulary,
    expressions_from_training_examples,
    load_expressions,
)


DATASET_DIR = ROOT / "data" / "raw" / "dataset"
RESOURCES_DIR = ROOT / "data" / "raw" / "lexical_resources"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "cross_encoder_v2"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export final-evaluation test Top200 groups for cross-encoder reranking.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--embedding-model", default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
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
    parser.add_argument("--external-corpus-ranking", choices=["frequency", "association"], default="frequency")
    parser.add_argument("--external-corpus-oversample-per-hint", type=int, default=300)
    return parser


def dump_jsonl(handle, payload: dict) -> None:
    handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def query_text(hints: tuple[str, ...] | list[str]) -> str:
    return "Indizi: " + "; ".join(hints)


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
            group_top_k={
                "strong": args.mlm_topk_strong,
                "medium": args.mlm_topk_medium,
                "weak": args.mlm_topk_weak,
            },
        )

    external_corpus_index_obj = None
    external_metadata = {}
    if args.use_external_corpus_ngram:
        if not args.external_corpus_index:
            raise SystemExit("--use-external-corpus-ngram requires --external-corpus-index PATH")
        external_path = Path(args.external_corpus_index)
        if not external_path.exists():
            raise SystemExit(f"External corpus index not found: {external_path}")
        external_corpus_index_obj = load_external_corpus_index(
            external_path,
            ranking=args.external_corpus_ranking,
            oversample_per_hint=args.external_corpus_oversample_per_hint,
        )
        external_metadata = external_corpus_index_obj.metadata()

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
    )
    solver = build_solver(
        "hybrid_symbolic_embeddings",
        expressions,
        token_index,
        train_solutions,
        word_vocabulary,
        mlm_generator,
        solver_args,
    )
    return solver, external_metadata


def main() -> int:
    args = build_arg_parser().parse_args()
    started = time.time()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_examples_all = load_examples(DATASET_DIR / "train.json")
    train_split, _validation_split = train_validation_split(train_examples_all)
    test_examples = load_examples(DATASET_DIR / "test.json")
    solver, external_metadata = build_solver_from_args(args, train_split)

    ranked_test = [(example, solver.rank(example.normalized_hints)) for example in test_examples]
    ranked_test = apply_final_ranking_adjustment(ranked_test)

    output_path = output_dir / "test_top200_full_groups.jsonl"
    stats = Counter()
    candidate_counts: list[int] = []
    with output_path.open("w", encoding="utf-8") as handle:
        for example, predictions in ranked_test:
            top_predictions = predictions[: args.top_k]
            gold = example.normalized_solution
            gold_in_top200 = any(prediction.candidate == gold for prediction in top_predictions)
            stats["gold_in_top200" if gold_in_top200 else "gold_missing_top200"] += 1
            candidate_counts.append(len(top_predictions))
            dump_jsonl(
                handle,
                {
                    "split": "test",
                    "example_id": example.id,
                    "hints": list(example.normalized_hints),
                    "query_text": query_text(example.normalized_hints),
                    "gold": gold,
                    "gold_in_top200": gold_in_top200,
                    "candidates": [
                        {
                            "word": prediction.candidate,
                            "rank": rank,
                            "score": prediction.score,
                            "sources": list(prediction.sources),
                        }
                        for rank, prediction in enumerate(top_predictions, start=1)
                    ],
                },
            )

    summary = {
        "output_path": str(output_path),
        "split": "test",
        "num_examples": len(ranked_test),
        "gold_in_top200_count": int(stats["gold_in_top200"]),
        "gold_missing_top200_count": int(stats["gold_missing_top200"]),
        "avg_candidates": sum(candidate_counts) / max(len(candidate_counts), 1),
        "top_k": args.top_k,
        "pipeline_config": {
            "system": "hybrid_symbolic_embeddings",
            "ranking_mode": FINAL_RANKING_MODE,
            "quality_weight": FINAL_QUALITY_WEIGHT,
            "genericity_weight": FINAL_GENERICITY_WEIGHT,
            "use_mlm": bool(args.use_mlm),
            "mlm_expanded_patterns": bool(args.mlm_expanded_patterns),
            "use_hint_expansion": bool(args.use_hint_expansion),
            "use_corpus_ngram": bool(args.use_corpus_ngram),
            "use_external_corpus_ngram": bool(args.use_external_corpus_ngram),
            "external_corpus_index": args.external_corpus_index,
            "external_corpus_metadata": external_metadata,
            "external_corpus_max_results_per_hint": args.external_corpus_max_results_per_hint,
            "external_corpus_max_candidates_per_example": args.external_corpus_max_candidates_per_example,
            "use_hint_seed_misses": False,
            "use_ngram_seed_misses": False,
            "use_llm_candidates": False,
            "use_cross_encoder": False,
        },
        "run_type": "final_evaluation_export",
        "tuning_split": "validation",
        "final_eval_split": "test",
        "test_used_for_tuning": False,
        "uses_test_derived_rules": False,
        "test_used": True,
        "runtime_seconds": time.time() - started,
    }
    with (output_dir / "test_top200_full_stats.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
