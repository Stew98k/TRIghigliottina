from pathlib import Path
import sys
from datetime import datetime
import argparse
import json
import math
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from candidates import train_solution_vocabulary
from corpus_retrieval import build_ngram_index_from_expressions, load_external_corpus_index
from cross_encoder_reranker import (
    CrossEncoderConfig,
    CrossEncoderReranker,
    DEFAULT_CROSS_ENCODER_MODEL,
    default_cross_encoder_grid,
    rerank_shortlist,
)
from evaluate import (
    build_candidate_recall_miss_summary,
    build_score_shortlist,
    DEFAULT_SHORTLIST_TUNING,
    NEW_SOURCE_NAMES,
    shortlist_scores,
    shortlist_extra_features,
    SHORTLIST_SCORE_STRATEGIES,
    write_error_analysis,
    write_full_analysis,
    write_metrics,
)
from load_data import load_examples, train_validation_split
from llm_candidate_generator import (
    DEFAULT_LLM_ENDPOINT,
    DEFAULT_LLM_MODEL,
    PROMPT_VERSION as DEFAULT_LLM_PROMPT_VERSION,
    LLMCandidateGenerator,
)
from mlm_candidates import DEFAULT_MLM_MODEL, MLMCandidateGenerator
from resources import (
    build_token_index,
    build_word_vocabulary,
    expressions_from_training_examples,
    load_expressions,
)
from solver import SymbolicGhigliottinaSolver
from solver_hybrid import HybridGhigliottinaSolver


DATASET_DIR = ROOT / "data" / "raw" / "dataset"
RESOURCES_DIR = ROOT / "data" / "raw" / "lexical_resources"
BEST_SHORTLIST_CONFIG_PATH = ROOT / "data" / "cache" / "shortlist" / "best_shortlist_config.json"
BEST_LLM_CONFIG_PATH = ROOT / "data" / "cache" / "llm_candidates" / "best_llm_candidate_config.json"
FINAL_RANKING_MODE = "final_quality_specificity"
FINAL_QUALITY_WEIGHT = 0.05
FINAL_GENERICITY_WEIGHT = 0.05


def make_run_dir() -> Path:
    timestamp = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = ROOT / "results" / timestamp
    counter = 1
    while run_dir.exists():
        run_dir = ROOT / "results" / f"{timestamp}_{counter}"
        counter += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ghigliottina NLP solver")
    parser.add_argument(
        "--system",
        choices=["symbolic", "symbolic_baseline", "hybrid", "hybrid_symbolic_embeddings", "all"],
        default="symbolic",
        help="Solver to evaluate. 'hybrid' requires requirements-dl.txt.",
    )
    parser.add_argument(
        "--eval-split",
        choices=["validation", "test", "all"],
        default="all",
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--eval-limit",
        type=int,
        default=0,
        help="Optional cap on examples per evaluated split, for controlled smoke/subset runs.",
    )
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        help="SentenceTransformer model used by the hybrid solver.",
    )
    parser.add_argument(
        "--embedding-per-hint-weight",
        type=float,
        default=0.0,
        help=(
            "Experimental blend weight for per-hint embedding stats inside the embedding "
            "component. Default 0.0 preserves the stable baseline."
        ),
    )
    parser.add_argument(
        "--candidate-type-verb-penalty",
        type=float,
        default=0.0,
        help="Experimental additive penalty for verb-like candidates. Default 0.0 preserves the stable baseline.",
    )
    parser.add_argument(
        "--candidate-type-adjective-penalty",
        type=float,
        default=0.0,
        help="Experimental additive penalty for adjective-like candidates. Default 0.0 preserves the stable baseline.",
    )
    parser.add_argument(
        "--candidate-type-function-penalty",
        type=float,
        default=0.0,
        help="Experimental additive penalty for function-word candidates. Default 0.0 preserves the stable baseline.",
    )
    parser.add_argument(
        "--use-mlm",
        action="store_true",
        help="Enable masked language model candidate generation.",
    )
    parser.add_argument(
        "--mlm-model",
        default=DEFAULT_MLM_MODEL,
        help="Masked language model used when --use-mlm is enabled.",
    )
    parser.add_argument(
        "--mlm-top-k",
        type=int,
        default=5,
        help="Number of fill-mask predictions per MLM prompt.",
    )
    parser.add_argument(
        "--mlm-expanded-patterns",
        action="store_true",
        help="Use expanded Ghigliottina-specific MLM pattern groups.",
    )
    parser.add_argument("--mlm-topk-strong", type=int, default=20)
    parser.add_argument("--mlm-topk-medium", type=int, default=10)
    parser.add_argument("--mlm-topk-weak", type=int, default=5)
    parser.add_argument(
        "--use-hint-expansion",
        action="store_true",
        help="Use morphological/manual hint expansions during candidate generation.",
    )
    parser.add_argument(
        "--use-corpus-ngram",
        action="store_true",
        help="Use the lightweight n-gram retrieval index built from current resources.",
    )
    parser.add_argument("--use-external-corpus-ngram", action="store_true")
    parser.add_argument("--external-corpus-index", default="")
    parser.add_argument("--external-corpus-max-results-per-hint", type=int, default=100)
    parser.add_argument("--external-corpus-max-candidates-per-example", type=int, default=300)
    parser.set_defaults(external_corpus_ranking="frequency", external_corpus_oversample_per_hint=300)
    parser.set_defaults(use_hint_seed_misses=False, use_ngram_seed_misses=False)
    parser.add_argument(
        "--clean-exports",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write grouped run outputs under summary/predictions/audit/misses/config.",
    )
    parser.add_argument(
        "--skip-heavy-exports",
        action="store_true",
        help="Skip audit, ablations, miss analysis and detailed prediction exports.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Fast run: compute only main metrics and shortlist recall with one rank pass.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print debugging details.")
    parser.add_argument("--quiet", action="store_true", help="Print only essential final output.")
    parser.add_argument(
        "--export-predictions",
        action="store_true",
        help="Export predictions and errors CSV files.",
    )
    parser.add_argument(
        "--export-misses",
        action="store_true",
        help="Export candidate recall misses and miss summary.",
    )
    parser.add_argument(
        "--export-source-analysis",
        action="store_true",
        help="Export source analysis.",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Export heavy audit files. Disabled by default.",
    )
    parser.set_defaults(
        export_ranking_diagnostics=False,
        diagnostic_allow_test=False,
        shortlist_grid_search=False,
        shortlist_strategy="top100_by_shortlist_score_plus_top20_mlm_extra",
        shortlist_config="auto",
    )
    parser.add_argument("--mlm-score-weight", type=float, default=2.0)
    parser.add_argument("--mlm-coverage-weight", type=float, default=2.0)
    parser.add_argument("--mlm-pattern-weight", type=float, default=1.5)
    parser.add_argument("--mlm-max-boost", type=float, default=6.0)
    parser.set_defaults(
        mlm_grid_search=False,
        use_cross_encoder=False,
        cross_encoder_model="",
        cross_encoder_batch_size=16,
        cross_encoder_device="auto",
        cross_encoder_max_length=512,
        cross_encoder_input_mode="candidate_with_evidence",
        cross_encoder_use_evidence=True,
        cross_encoder_cache=True,
        cross_encoder_cache_path="data/cache/cross_encoder/cross_encoder_scores.sqlite",
        cross_encoder_top_k=200,
        cross_encoder_grid_search=False,
        cross_encoder_config="default",
    )
    parser.add_argument("--use-llm-candidates", action="store_true")
    parser.add_argument("--llm-backend", default="llama_cpp_server")
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--llm-endpoint", default=DEFAULT_LLM_ENDPOINT)
    parser.add_argument("--llm-max-candidates", type=int, default=30)
    parser.add_argument("--llm-temperature", type=float, default=0.2)
    parser.add_argument("--llm-timeout", type=int, default=60)
    parser.add_argument("--llm-max-tokens", type=int, default=256)
    parser.add_argument("--llm-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--llm-cache-path",
        default="data/cache/llm_candidates/llm_candidates.sqlite",
    )
    parser.add_argument("--llm-prompt-version", default=DEFAULT_LLM_PROMPT_VERSION)
    parser.set_defaults(llm_validation_ablation=False)
    parser.add_argument(
        "--audit-top-k",
        type=int,
        default=100,
        help="Number of ranked candidates per example to export in candidate audit files.",
    )
    return parser


def log_info(args, msg: str) -> None:
    if not args.quiet:
        print(msg)


def log_verbose(args, msg: str) -> None:
    if args.verbose and not args.quiet:
        print(msg)


def log_warning(args, msg: str) -> None:
    if not args.quiet:
        print(msg)


def _metrics_from_ranked_examples(ranked_examples) -> dict[str, float]:
    top1 = top5 = top10 = recall50 = recall100 = recall200 = candidate_recall = 0
    reciprocal_rank_sum = 0.0
    avg_candidates = 0.0
    ranks = []
    for example, predictions in ranked_examples:
        ranked = [prediction.candidate for prediction in predictions]
        avg_candidates += len(ranked)
        gold = example.normalized_solution
        if gold not in ranked:
            continue
        candidate_recall += 1
        rank = ranked.index(gold) + 1
        ranks.append(rank)
        if rank == 1:
            top1 += 1
        if rank <= 5:
            top5 += 1
        if rank <= 10:
            top10 += 1
            reciprocal_rank_sum += 1.0 / rank
        if rank <= 50:
            recall50 += 1
        if rank <= 100:
            recall100 += 1
        if rank <= 200:
            recall200 += 1
    total = len(ranked_examples)
    sorted_ranks = sorted(ranks)
    median_rank = 0.0
    if sorted_ranks:
        middle = len(sorted_ranks) // 2
        median_rank = (
            float(sorted_ranks[middle])
            if len(sorted_ranks) % 2 == 1
            else (sorted_ranks[middle - 1] + sorted_ranks[middle]) / 2
        )
    return {
        "examples": float(total),
        "top1": top1 / total,
        "top5": top5 / total,
        "top10": top10 / total,
        "recall_at_50": recall50 / total,
        "recall_at_100": recall100 / total,
        "recall_at_200": recall200 / total,
        "candidate_recall": candidate_recall / total,
        "mrr_at_10": reciprocal_rank_sum / total,
        "avg_candidates": avg_candidates / total,
        "gold_mean_rank": sum(ranks) / len(ranks) if ranks else 0.0,
        "gold_median_rank": median_rank,
    }


def _shortlist_row_from_ranked_examples(
    ranked_examples,
    system: str,
    split: str,
    strategy: str = "top100_by_shortlist_score_plus_top20_mlm_extra",
    tuning: dict[str, float] | None = None,
) -> dict[str, str | float]:
    config = SHORTLIST_SCORE_STRATEGIES[strategy]
    hits = 0
    size_sum = 0
    for example, predictions in ranked_examples:
        shortlist = build_score_shortlist(predictions, **config, tuning=tuning)
        shortlist_names = {prediction.candidate for prediction in shortlist}
        if example.normalized_solution in shortlist_names:
            hits += 1
        size_sum += len(shortlist)
    total = len(ranked_examples)
    return {
        "system": system,
        "split": split,
        "strategy": strategy,
        "shortlist_recall": hits / total,
        "avg_shortlist_size": size_sum / total,
    }


def _load_shortlist_tuning(args) -> dict[str, float]:
    if args.shortlist_config == "default":
        return dict(DEFAULT_SHORTLIST_TUNING)
    path = BEST_SHORTLIST_CONFIG_PATH if args.shortlist_config == "auto" else Path(args.shortlist_config)
    if path.exists():
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        if data.get("tuning_split") != "validation" or data.get("test_used_for_tuning", True):
            return dict(DEFAULT_SHORTLIST_TUNING)
        if data.get("uses_test_derived_rules", True):
            return dict(DEFAULT_SHORTLIST_TUNING)
        return {**DEFAULT_SHORTLIST_TUNING, **data.get("tuning", data)}
    return dict(DEFAULT_SHORTLIST_TUNING)


def _valid_saved_shortlist_config() -> bool:
    if not BEST_SHORTLIST_CONFIG_PATH.exists():
        return False
    with BEST_SHORTLIST_CONFIG_PATH.open(encoding="utf-8") as f:
        data = json.load(f)
    return (
        data.get("tuning_split") == "validation"
        and not data.get("test_used_for_tuning", True)
        and not data.get("uses_test_derived_rules", True)
    )


def _save_best_shortlist_config(
    tuning: dict[str, float],
    strategy: str,
    uses_test_derived_rules: bool = False,
) -> None:
    BEST_SHORTLIST_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with BEST_SHORTLIST_CONFIG_PATH.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "tuning": tuning,
                "strategy": strategy,
                "tuning_split": "validation",
                "test_used_for_tuning": False,
                "uses_test_derived_rules": uses_test_derived_rules,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def _rank_all(systems, splits):
    ranked = {}
    for system_name, solver in systems:
        for split_name, examples in splits:
            ranked[(system_name, split_name)] = [
                (example, solver.rank(example.hints)) for example in examples
            ]
    return ranked


def _sources(prediction) -> str:
    return " | ".join(prediction.sources) if prediction else ""


def _evidence(prediction) -> str:
    if not prediction or not prediction.evidence:
        return ""
    return " | ".join(
        f"{hint}: {'; '.join(items[:2])}" for hint, items in prediction.evidence.items()
    )


def _score(prediction, key: str):
    if not prediction or not prediction.component_scores:
        return ""
    if key == "score":
        return prediction.score
    return prediction.component_scores.get(key, "")


def _prediction_rows_from_ranked(ranked_examples, system: str, split: str) -> list[dict]:
    rows = []
    for example, predictions in ranked_examples:
        names = [prediction.candidate for prediction in predictions]
        by_name = {prediction.candidate: prediction for prediction in predictions}
        gold = example.normalized_solution
        gold_rank = names.index(gold) + 1 if gold in names else ""
        top = predictions[0] if predictions else None
        gold_prediction = by_name.get(gold)
        rows.append(
            {
                "system": system,
                "split": split,
                "example_id": example.id,
                "hints": " | ".join(example.hints),
                "gold": example.solution,
                "pred_top1": top.candidate if top else "",
                "top5": " | ".join(names[:5]),
                "top10": " | ".join(names[:10]),
                "gold_rank": gold_rank,
                "candidate_recall": gold in names,
                "final_score": _score(top, "score") if top else "",
                "gold_final_score": _score(gold_prediction, "score"),
                "top1_sources": _sources(top),
                "gold_sources": _sources(gold_prediction),
            }
        )
    return rows


def _error_rows_from_ranked(ranked_examples, system: str, split: str) -> list[dict]:
    rows = []
    for example, predictions in ranked_examples:
        names = [prediction.candidate for prediction in predictions]
        gold = example.normalized_solution
        top = names[0] if names else ""
        if top == gold:
            continue
        rows.append(
            {
                "system": system,
                "split": split,
                "example_id": example.id,
                "hints": " | ".join(example.hints),
                "gold": example.solution,
                "pred_top1": top,
                "gold_rank": names.index(gold) + 1 if gold in names else "",
                "top_candidates": " | ".join(names[:10]),
                "reason_if_available": (
                    "gold_not_generated" if gold not in names else "gold_ranked_below_top1"
                ),
            }
        )
    return rows


def _miss_rows_from_ranked(ranked_examples, system: str, split: str) -> list[dict]:
    rows = []
    for example, predictions in ranked_examples:
        names = {prediction.candidate for prediction in predictions}
        if example.normalized_solution in names:
            continue
        rows.append(
            {
                "system": system,
                "split": split,
                "example_id": example.id,
                "hints": " | ".join(example.hints),
                "gold": example.solution,
                "gold_normalized": example.normalized_solution,
                "possible_missing_reason": "gold_not_generated",
            }
        )
    return rows


def _source_analysis_rows_from_ranked(ranked_examples, system: str, split: str) -> list[dict]:
    stats = {}
    def item(source):
        return stats.setdefault(
            source,
            {
                "candidate_count": 0,
                "gold_count": 0,
                "exclusive_gold_count": 0,
                "gold_ranks": [],
                "top1_count": 0,
                "wrong_top1_count": 0,
            },
        )

    for example, predictions in ranked_examples:
        names = [prediction.candidate for prediction in predictions]
        gold = example.normalized_solution
        gold_prediction = None
        gold_rank = None
        if gold in names:
            gold_rank = names.index(gold) + 1
            gold_prediction = predictions[gold_rank - 1]
        for prediction in predictions:
            for source in prediction.sources or ("unknown",):
                if ":" in source:
                    continue
                item(source)["candidate_count"] += 1
        if gold_prediction:
            clean = [source for source in gold_prediction.sources if ":" not in source] or ["unknown"]
            for source in clean:
                item(source)["gold_count"] += 1
                item(source)["gold_ranks"].append(float(gold_rank))
            if len(clean) == 1:
                item(clean[0])["exclusive_gold_count"] += 1
        if predictions:
            top = predictions[0]
            for source in top.sources or ("unknown",):
                if ":" in source:
                    continue
                item(source)["top1_count"] += 1
                if top.candidate != gold:
                    item(source)["wrong_top1_count"] += 1

    rows = []
    for source, data in sorted(stats.items()):
        ranks = data["gold_ranks"]
        rows.append(
            {
                "system": system,
                "split": split,
                "source": source,
                "candidate_count": float(data["candidate_count"]),
                "gold_count": float(data["gold_count"]),
                "exclusive_gold_count": float(data["exclusive_gold_count"]),
                "gold_mean_rank": sum(ranks) / len(ranks) if ranks else 0.0,
                "top1_count": float(data["top1_count"]),
                "wrong_top1_count": float(data["wrong_top1_count"]),
            }
        )
    return rows


def _source_row_from_ranked(ranked_examples, system: str, split: str, source_name: str) -> dict:
    rows = _source_analysis_rows_from_ranked(ranked_examples, system, split)
    return next((row for row in rows if row["source"] == source_name), {})


def _llm_metrics_row_from_ranked(ranked_examples, system: str, split: str) -> dict:
    source_row = _source_row_from_ranked(ranked_examples, system, split, "llm_candidate")
    examples = len(ranked_examples)
    llm_candidate_total = 0.0
    llm_evidence_total = 0.0
    llm_hint_coverage_total = 0.0
    for _, predictions in ranked_examples:
        llm_predictions = [prediction for prediction in predictions if "llm_candidate" in prediction.sources]
        llm_candidate_total += len(llm_predictions)
        if llm_predictions:
            llm_evidence_total += sum(
                float((prediction.component_scores or {}).get("llm_evidence_count", 0.0))
                for prediction in llm_predictions
            ) / len(llm_predictions)
            llm_hint_coverage_total += sum(
                float((prediction.component_scores or {}).get("llm_hint_coverage_count", 0.0))
                for prediction in llm_predictions
            ) / len(llm_predictions)
    return {
        "system": system,
        "split": split,
        "avg_llm_candidates_per_example": llm_candidate_total / examples if examples else 0.0,
        "avg_llm_evidence_count": llm_evidence_total / examples if examples else 0.0,
        "avg_llm_hint_coverage_count": llm_hint_coverage_total / examples if examples else 0.0,
        "llm_candidate_gold_count": float(source_row.get("gold_count", 0.0)),
        "llm_candidate_exclusive_gold_count": float(source_row.get("exclusive_gold_count", 0.0)),
    }


def _candidate_document_frequency(ranked_examples) -> tuple[dict[str, int], int]:
    counts: dict[str, int] = {}
    total = 0
    for _example, predictions in ranked_examples:
        total += 1
        for candidate in {prediction.candidate for prediction in predictions}:
            counts[candidate] = counts.get(candidate, 0) + 1
    return counts, total


def _minmax_values(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    min_value = min(values.values())
    max_value = max(values.values())
    if max_value == min_value:
        return {key: 0.0 for key in values}
    return {key: (value - min_value) / (max_value - min_value) for key, value in values.items()}


def _strong_coverage_count(prediction) -> float:
    if not prediction:
        return 0.0
    sources = set(prediction.sources)
    strong_sources = {
        "pattern_resource",
        "corpus_ngram",
        "external_corpus_ngram",
        "demauro",
        "demauro_poli",
        "polirematiche",
        "polirematica",
        "proverbi",
        "train_desc_phrase",
    }
    if not (sources & strong_sources):
        return 0.0
    evidence_hints = set(prediction.evidence or {})
    external_hints = {
        source.split(":", 1)[1]
        for source in sources
        if source.startswith("external_corpus_hint:")
    }
    return float(len(evidence_hints | external_hints))


def apply_final_ranking_adjustment(ranked_examples):
    candidate_df, total_examples = _candidate_document_frequency(ranked_examples)
    reranked_examples = []
    for example, predictions in ranked_examples:
        specificity_raw = {}
        genericity_raw = {}
        quality_raw = {}
        for item in predictions:
            df = candidate_df.get(item.candidate, 0)
            specificity = math.log((total_examples + 1.0) / (df + 1.0)) / math.log(total_examples + 1.0)
            specificity = max(0.0, min(1.0, specificity))
            quality = float((item.component_scores or {}).get("evidence_quality_score", 0.0))
            coverage = float((item.component_scores or {}).get("coverage", 0.0))
            penalty = 1.0 - specificity
            strong_count = _strong_coverage_count(item)
            if strong_count >= 2.0 or quality >= 0.85 or coverage >= 0.40:
                penalty *= 0.50
            specificity_raw[item.candidate] = specificity
            genericity_raw[item.candidate] = penalty
            quality_raw[item.candidate] = quality
        quality_norm = _minmax_values(quality_raw)
        genericity_norm = _minmax_values(genericity_raw)
        new_predictions = []
        for item in predictions:
            scores = dict(item.component_scores or {})
            baseline_score = float(scores.get("baseline_final", item.score))
            adjustment = (
                FINAL_QUALITY_WEIGHT * quality_norm.get(item.candidate, 0.0)
                - FINAL_GENERICITY_WEIGHT * genericity_norm.get(item.candidate, 0.0)
            )
            score = baseline_score + adjustment
            scores.update(
                {
                    "candidate_specificity_score": specificity_raw.get(item.candidate, 0.0),
                    "genericity_penalty": genericity_raw.get(item.candidate, 0.0),
                    "genericity_penalty_norm": genericity_norm.get(item.candidate, 0.0),
                    "evidence_quality_score_norm": quality_norm.get(item.candidate, 0.0),
                    "final_ranking_adjustment": adjustment,
                    "final": score,
                }
            )
            new_predictions.append(
                type(item)(
                    candidate=item.candidate,
                    score=score,
                    evidence=item.evidence,
                    sources=item.sources,
                    component_scores=scores,
                )
            )
        reranked_examples.append((example, sorted(new_predictions, key=lambda item: (-item.score, item.candidate))))
    return reranked_examples


def apply_candidate_type_penalty(ranked_examples, *, verb: float, adjective: float, function: float):
    if not any((verb, adjective, function)):
        return ranked_examples
    reranked_examples = []
    for example, predictions in ranked_examples:
        new_predictions = []
        for item in predictions:
            scores = dict(item.component_scores or {})
            penalty = (
                verb * float(scores.get("candidate_type_verbish", 0.0))
                + adjective * float(scores.get("candidate_type_adjectiveish", 0.0))
                + function * float(scores.get("candidate_type_function_word", 0.0))
            )
            score = item.score - penalty
            scores.update({"candidate_type_penalty": penalty, "final": score})
            new_predictions.append(
                type(item)(
                    candidate=item.candidate,
                    score=score,
                    evidence=item.evidence,
                    sources=item.sources,
                    component_scores=scores,
                )
            )
        reranked_examples.append((example, sorted(new_predictions, key=lambda item: (-item.score, item.candidate))))
    return reranked_examples


def _candidate_audit_rows_from_ranked(
    ranked_examples,
    system: str,
    split: str,
    top_n: int,
    tuning: dict[str, float] | None = None,
) -> list[dict]:
    rows = []
    for example, predictions in ranked_examples:
        shortlist_by_candidate = shortlist_scores(predictions, tuning=tuning)
        gold = example.normalized_solution
        for rank, prediction in enumerate(predictions[:top_n], start=1):
            rows.append(
                {
                    "system": system,
                    "split": split,
                    "example_id": example.id,
                    "candidate": prediction.candidate,
                    "rank": rank,
                    "final_score": prediction.score,
                    "shortlist_score": shortlist_by_candidate.get(prediction.candidate, 0.0),
                    "sources": _sources(prediction),
                    "evidence": _evidence(prediction),
                    "is_gold": prediction.candidate == gold,
                }
            )
    return rows


def _gold_vs_mistakes_rows_from_ranked(ranked_examples, system: str, split: str) -> list[dict]:
    rows = []
    for example, predictions in ranked_examples:
        names = [prediction.candidate for prediction in predictions]
        gold = example.normalized_solution
        if gold not in names:
            continue
        gold_rank = names.index(gold) + 1
        if gold_rank <= 10:
            continue
        gold_prediction = predictions[gold_rank - 1]
        for role, prediction in [("gold", gold_prediction)] + [
            (f"top{i}", item) for i, item in enumerate(predictions[:5], start=1)
        ]:
            rows.append(
                {
                    "system": system,
                    "split": split,
                    "example_id": example.id,
                    "hints": " | ".join(example.hints),
                    "gold": example.solution,
                    "gold_rank": gold_rank,
                    "candidate_role": role,
                    "candidate": prediction.candidate,
                    "candidate_rank": names.index(prediction.candidate) + 1,
                    "is_gold": prediction.candidate == gold,
                    "sources": _sources(prediction),
                    "final_score": prediction.score,
                }
            )
    return rows


def _score_stats_rows_from_ranked(ranked_examples, system: str, split: str, top_n: int) -> list[dict]:
    values = {}
    for _, predictions in ranked_examples:
        for prediction in predictions[:top_n]:
            values.setdefault("final_score", []).append(float(prediction.score))
            for key, value in (prediction.component_scores or {}).items():
                if isinstance(value, (int, float)):
                    values.setdefault(key, []).append(float(value))
    rows = []
    for key, items in sorted(values.items()):
        rows.append(
            {
                "system": system,
                "split": split,
                "component": key,
                "count": float(len(items)),
                "min": min(items),
                "max": max(items),
                "mean": sum(items) / len(items),
            }
        )
    return rows


def _ablation_rows_from_ranked(ranked_examples, system: str, split: str) -> list[dict]:
    row = _metrics_from_ranked_examples(ranked_examples)
    return [{"system": system, "split": split, "variant": "current_final_score", **row}]


def _shortlist_metrics_for_ranked(
    ranked_examples,
    system: str,
    split: str,
    strategy: str,
    tuning: dict[str, float],
    focus_gold: set[str] | None = None,
) -> dict[str, str | float]:
    config = SHORTLIST_SCORE_STRATEGIES[strategy]
    hits = 0
    size_sum = 0
    focus_total = 0
    focus_hits = 0
    extra_hits = 0
    base_config = {"final_k": 0, "shortlist_k": config.get("shortlist_k", 100), "mlm_k": 0}
    for example, predictions in ranked_examples:
        shortlist = build_score_shortlist(predictions, **config, tuning=tuning)
        base_shortlist = build_score_shortlist(predictions, **base_config, tuning=tuning)
        shortlist_names = {prediction.candidate for prediction in shortlist}
        base_names = {prediction.candidate for prediction in base_shortlist}
        gold = example.normalized_solution
        hit = gold in shortlist_names
        if hit:
            hits += 1
            if gold not in base_names:
                extra_hits += 1
        if focus_gold and gold in focus_gold:
            focus_total += 1
            if hit:
                focus_hits += 1
        size_sum += len(shortlist)
    total = len(ranked_examples)
    return {
        "system": system,
        "split": split,
        "strategy": strategy,
        "shortlist_recall": hits / total,
        "avg_shortlist_size": size_sum / total,
        "focus_gold_recall": focus_hits / focus_total if focus_total else 0.0,
        "gold_entered_by_extras": float(extra_hits),
    }


def _grid_configs() -> list[dict[str, float]]:
    configs = []
    candidates = [
        (0.05, 0.08, 0.02, 0.65, 0.05),
        (0.08, 0.08, 0.05, 0.65, 0.05),
        (0.08, 0.12, 0.05, 0.60, 0.08),
        (0.10, 0.12, 0.08, 0.65, 0.08),
    ]
    for (
        source_agreement_weight,
        hint_coverage_weight,
        external_corpus_weight,
        external_quality_threshold,
        weak_external_only_penalty,
    ) in candidates:
        cfg = dict(DEFAULT_SHORTLIST_TUNING)
        cfg.update(
            {
                "source_agreement_weight": source_agreement_weight,
                "hint_coverage_weight": hint_coverage_weight,
                "corpus_ngram_weight": 0.08,
                "expanded_hint_resource_weight": 0.10,
                "expanded_hint_mlm_weight": 0.05,
                "external_corpus_ngram_weight": external_corpus_weight,
                "external_quality_threshold": external_quality_threshold,
                "mlm_preposition_weight": 0.06,
                "mlm_nominal_weight": 0.05,
                "mlm_verbal_weight": 0.02,
                "generic_candidate_penalty": 0.04,
                "weak_external_only_penalty": weak_external_only_penalty,
                "weak_mlm_only_penalty": 0.08,
            }
        )
        configs.append(cfg)
    return configs


def _run_shortlist_grid_search(
    ranked_examples,
    system: str,
    split: str,
    run_dir: Path,
    args,
    uses_test_derived_rules: bool = False,
) -> tuple[dict[str, float], str, list[dict]]:
    strategies = [
        "top100_by_shortlist_score",
        "top100_by_shortlist_score_plus_top20_mlm_extra",
        "top100_by_shortlist_score_plus_top20_external_corpus_extra",
        "top80_final_plus_top80_shortlist_plus_top40_new_sources_extra",
        "top80_final_plus_top80_shortlist_plus_top40_external_corpus_extra",
        "top80_final_plus_top80_shortlist_plus_top20_external_corpus_plus_top20_source_agreement_extra",
    ]
    rows = []
    base_metrics = _metrics_from_ranked_examples(ranked_examples)
    source_rows = _source_analysis_rows_from_ranked(ranked_examples, system, split)
    external_row = next(
        (row for row in source_rows if row["source"] == "external_corpus_ngram"),
        {},
    )
    configs = _grid_configs()
    total = len(configs) * len(strategies)
    progress = 0
    for i, tuning in enumerate(configs, start=1):
        for strategy in strategies:
            progress += 1
            log_info(args, f"config {progress}/{total}: cfg_{i} / {strategy}")
            sm = _shortlist_metrics_for_ranked(ranked_examples, system, split, strategy, tuning)
            row = {
                "config_id": f"cfg_{i}",
                **{k: tuning[k] for k in sorted(tuning)},
                **sm,
                "top1": base_metrics["top1"],
                "top5": base_metrics["top5"],
                "top10": base_metrics["top10"],
                "mrr_at_10": base_metrics["mrr_at_10"],
                "candidate_recall": base_metrics["candidate_recall"],
                "recall_at_50": base_metrics["recall_at_50"],
                "recall_at_100": base_metrics["recall_at_100"],
                "recall_at_200": base_metrics["recall_at_200"],
                "avg_candidates": base_metrics["avg_candidates"],
                "external_corpus_ngram_gold_count": float(external_row.get("gold_count", 0.0)),
                "external_corpus_ngram_exclusive_gold_count": float(
                    external_row.get("exclusive_gold_count", 0.0)
                ),
            }
            rows.append(row)
    rows.sort(
        key=lambda row: (
            float(row["shortlist_recall"]),
            float(row["focus_gold_recall"]),
            -float(row["avg_shortlist_size"]),
        ),
        reverse=True,
    )
    best = rows[0]
    best_tuning = {key: float(best[key]) for key in DEFAULT_SHORTLIST_TUNING}
    best_strategy = str(best["strategy"])
    write_metrics(run_dir / "summary" / "shortlist_grid_search.csv", rows)
    write_metrics(run_dir / "summary" / "shortlist_grid_search_paisa500k.csv", rows)
    strategy_rows = [
        _shortlist_metrics_for_ranked(ranked_examples, system, split, strategy, best_tuning)
        for strategy in strategies
    ]
    write_metrics(run_dir / "summary" / "shortlist_strategy_metrics.csv", strategy_rows)
    with (run_dir / "summary" / "best_shortlist_config.json").open("w", encoding="utf-8") as f:
        best_payload = {
            "tuning": best_tuning,
            "strategy": best_strategy,
            "selected_on": "validation",
            "tuning_split": "validation",
            "test_used_for_tuning": False,
            "uses_test_derived_rules": uses_test_derived_rules,
            "use_external_corpus_ngram": True,
            "external_corpus_index": "data/cache/corpus_ngram/paisa_500k.sqlite",
            "use_hint_seed_misses": False,
            "use_ngram_seed_misses": False,
        }
        json.dump(best_payload, f, ensure_ascii=False, indent=2)
    with (run_dir / "summary" / "best_shortlist_config_paisa500k.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(best_payload, f, ensure_ascii=False, indent=2)
    _save_best_shortlist_config(best_tuning, best_strategy, uses_test_derived_rules)
    return best_tuning, best_strategy, rows


def _load_cross_encoder_config(args) -> CrossEncoderConfig:
    if args.cross_encoder_config == "default":
        return default_cross_encoder_grid()[0]
    path = (
        BEST_CROSS_ENCODER_CONFIG_PATH
        if args.cross_encoder_config == "auto"
        else Path(args.cross_encoder_config)
    )
    if not path.exists():
        return default_cross_encoder_grid()[0]
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if data.get("selected_on") != "validation" or data.get("test_used_for_tuning", True):
        return default_cross_encoder_grid()[0]
    if data.get("uses_test_derived_rules", True):
        return default_cross_encoder_grid()[0]
    return CrossEncoderConfig(
        strategy=str(data.get("rerank_strategy", data.get("strategy", "cross_encoder_only"))),
        weights={key: float(value) for key, value in data.get("weights", {}).items()},
    )


def _valid_saved_cross_encoder_config() -> bool:
    if not BEST_CROSS_ENCODER_CONFIG_PATH.exists():
        return False
    with BEST_CROSS_ENCODER_CONFIG_PATH.open(encoding="utf-8") as f:
        data = json.load(f)
    return (
        data.get("selected_on") == "validation"
        and not data.get("test_used_for_tuning", True)
        and not data.get("uses_test_derived_rules", True)
    )


def _save_best_cross_encoder_config(payload: dict) -> None:
    BEST_CROSS_ENCODER_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with BEST_CROSS_ENCODER_CONFIG_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _top_metrics_from_predictions(reranked_examples) -> dict[str, float]:
    top1 = top5 = top10 = 0
    reciprocal = 0.0
    total = len(reranked_examples)
    for example, predictions in reranked_examples:
        ranked = [prediction.candidate for prediction in predictions]
        gold = example.normalized_solution
        if ranked[:1] == [gold]:
            top1 += 1
        if gold in ranked[:5]:
            top5 += 1
        if gold in ranked[:10]:
            top10 += 1
            reciprocal += 1.0 / (ranked.index(gold) + 1)
    return {
        "top1": top1 / total if total else 0.0,
        "top5": top5 / total if total else 0.0,
        "top10": top10 / total if total else 0.0,
        "mrr_at_10": reciprocal / total if total else 0.0,
    }


def _evaluate_cross_encoder_config(
    ranked_examples,
    *,
    system: str,
    split: str,
    reranker: CrossEncoderReranker,
    ce_config: CrossEncoderConfig,
    shortlist_strategy: str,
    shortlist_tuning: dict[str, float],
    cross_encoder_top_k: int,
) -> dict:
    base_metrics = _metrics_from_ranked_examples(ranked_examples)
    shortlist_row = _shortlist_row_from_ranked_examples(
        ranked_examples,
        system,
        split,
        strategy=shortlist_strategy,
        tuning=shortlist_tuning,
    )
    reranked_examples = []
    candidate_count = 0
    started = time.perf_counter()
    shortlist_config = SHORTLIST_SCORE_STRATEGIES[shortlist_strategy]
    for example, predictions in ranked_examples:
        shortlist = build_score_shortlist(predictions, **shortlist_config, tuning=shortlist_tuning)
        shortlist = shortlist[:cross_encoder_top_k]
        candidate_count += len(shortlist)
        ce_scores = reranker.score_predictions(example.hints, shortlist)
        shortlist_score_values = shortlist_scores(predictions, tuning=shortlist_tuning)
        reranked = rerank_shortlist(
            shortlist,
            cross_encoder_scores=ce_scores,
            shortlist_score_values=shortlist_score_values,
            config=ce_config,
        )
        reranked_examples.append((example, reranked))
    ce_metrics = _top_metrics_from_predictions(reranked_examples)
    runtime = time.perf_counter() - started
    stats = reranker.cache_stats()
    total = len(ranked_examples)
    return {
        "system": system,
        "split": split,
        "rerank_strategy": ce_config.strategy,
        **{f"weight_{key}": value for key, value in sorted(ce_config.weights.items())},
        "top1": ce_metrics["top1"],
        "top5": ce_metrics["top5"],
        "top10": ce_metrics["top10"],
        "mrr_at_10": ce_metrics["mrr_at_10"],
        "candidate_recall": base_metrics["candidate_recall"],
        "recall_at_50": base_metrics["recall_at_50"],
        "recall_at_100": base_metrics["recall_at_100"],
        "recall_at_200": base_metrics["recall_at_200"],
        "shortlist_recall": shortlist_row["shortlist_recall"],
        "avg_candidates": base_metrics["avg_candidates"],
        "avg_shortlist_size": shortlist_row["avg_shortlist_size"],
        "avg_cross_encoder_candidates_per_example": candidate_count / total if total else 0.0,
        "cross_encoder_runtime": runtime,
        "cache_hits": float(stats["hits"]),
        "cache_misses": float(stats["misses"]),
        "cache_hit_rate": stats["hit_rate"],
    }


def _run_cross_encoder_grid_search(
    ranked_examples,
    *,
    system: str,
    split: str,
    run_dir: Path,
    args,
    shortlist_tuning: dict[str, float],
    shortlist_strategy: str,
    uses_test_derived_rules: bool,
) -> tuple[dict, list[dict]]:
    reranker = CrossEncoderReranker(
        model_name=args.cross_encoder_model,
        batch_size=args.cross_encoder_batch_size,
        device=args.cross_encoder_device,
        max_length=args.cross_encoder_max_length,
        input_mode=args.cross_encoder_input_mode,
        use_cache=args.cross_encoder_cache,
        cache_path=args.cross_encoder_cache_path,
    )
    rows = []
    configs = default_cross_encoder_grid()
    for index, ce_config in enumerate(configs, start=1):
        log_info(
            args,
            f"cross-encoder config {index}/{len(configs)}: {ce_config.strategy} {ce_config.weights}",
        )
        row = _evaluate_cross_encoder_config(
            ranked_examples,
            system=system,
            split=split,
            reranker=reranker,
            ce_config=ce_config,
            shortlist_strategy=shortlist_strategy,
            shortlist_tuning=shortlist_tuning,
            cross_encoder_top_k=args.cross_encoder_top_k,
        )
        row["config_id"] = f"ce_{index}"
        row["cross_encoder_model"] = args.cross_encoder_model
        row["cross_encoder_input_mode"] = args.cross_encoder_input_mode
        rows.append(row)
    rows.sort(
        key=lambda row: (
            float(row["top1"]),
            float(row["mrr_at_10"]),
            float(row["top10"]),
        ),
        reverse=True,
    )
    all_keys = sorted({key for row in rows for key in row})
    rows = [{key: row.get(key, "") for key in all_keys} for row in rows]
    best = rows[0]
    best_weights = {
        key.replace("weight_", ""): float(value)
        for key, value in best.items()
        if key.startswith("weight_") and value != ""
    }
    payload = {
        "selected_on": "validation",
        "test_used_for_tuning": False,
        "uses_test_derived_rules": uses_test_derived_rules,
        "model_name": args.cross_encoder_model,
        "input_mode": args.cross_encoder_input_mode,
        "rerank_strategy": best["rerank_strategy"],
        "weights": best_weights,
        "cross_encoder_top_k": args.cross_encoder_top_k,
        "base_shortlist_config": "loaded_validation_selection"
        if args.shortlist_config == "auto"
        else args.shortlist_config,
        "use_external_corpus_ngram": bool(args.use_external_corpus_ngram),
        "external_corpus_index": args.external_corpus_index,
        "use_hint_seed_misses": bool(args.use_hint_seed_misses),
        "use_ngram_seed_misses": bool(args.use_ngram_seed_misses),
    }
    write_metrics(run_dir / "summary" / "cross_encoder_grid_search.csv", rows)
    with (run_dir / "summary" / "best_cross_encoder_config.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    _save_best_cross_encoder_config(payload)
    stats = reranker.cache_stats()
    write_metrics(
        run_dir / "summary" / "cross_encoder_cache.csv",
        [
            {
                "model": stats["model"],
                "path": stats["path"],
                "device": stats["device"],
                "hits": float(stats["hits"]),
                "misses": float(stats["misses"]),
                "hit_rate": stats["hit_rate"],
            }
        ],
    )
    return payload, rows


def _ranking_diagnostics_rows(
    ranked_examples,
    targets: set[str],
    tuning: dict[str, float],
    strategy: str,
) -> tuple[list[dict], dict]:
    rows = []
    details = {}
    config = SHORTLIST_SCORE_STRATEGIES[strategy]
    for example, predictions in ranked_examples:
        if example.normalized_solution not in targets:
            continue
        names = [prediction.candidate for prediction in predictions]
        gold = example.normalized_solution
        if gold not in names:
            continue
        rank = names.index(gold) + 1
        prediction = predictions[rank - 1]
        scores = prediction.component_scores or {}
        shortlist_by_candidate = shortlist_scores(predictions, tuning=tuning)
        shortlist = build_score_shortlist(predictions, **config, tuning=tuning)
        extra = shortlist_extra_features(prediction, tuning)
        row = {
            "example_id": example.id,
            "hints": " | ".join(example.hints),
            "gold": example.solution,
            "gold_rank": rank,
            "final_score": prediction.score,
            "shortlist_score": shortlist_by_candidate.get(prediction.candidate, 0.0),
            "shortlist": prediction.candidate in {item.candidate for item in shortlist},
            "top100": rank <= 100,
            "top200": rank <= 200,
            "sources": _sources(prediction),
            "evidence": _evidence(prediction),
            "coverage": scores.get("coverage", 0.0),
            "source_count": scores.get("source_count", 0.0),
            "pattern_resource_score": scores.get("pattern_resource_score", 0.0),
            "train_solution_bonus": scores.get("train_solution_bonus", 0.0),
            "compound_score": scores.get("compound_score", 0.0),
            "morph_variant_score": scores.get("morph_variant_score", 0.0),
            "train_desc_phrase_score": scores.get("train_desc_phrase_score", 0.0),
            "mlm_score": scores.get("mlm_score", 0.0),
            "mlm_coverage": scores.get("mlm_coverage", 0.0),
            "mlm_pattern_count": scores.get("mlm_pattern_count", 0.0),
            "mlm_boost": scores.get("mlm_boost", 0.0),
            "embedding_score": scores.get("embedding_norm", scores.get("embedding_raw", 0.0)),
            "hint_coverage_score": extra["hint_coverage"],
            "source_agreement_score": extra["source_agreement"],
            "source_bonus": extra["source_bonus"],
            "generic_penalty": extra["generic_penalty"],
            "weak_mlm_only_penalty": extra["weak_mlm_only_penalty"],
        }
        rows.append(row)
        above = []
        for item in predictions[max(0, rank - 11) : rank - 1]:
            above.append(
                {
                    "candidate": item.candidate,
                    "rank": names.index(item.candidate) + 1,
                    "final_score": item.score,
                    "shortlist_score": shortlist_by_candidate.get(item.candidate, 0.0),
                    "sources": _sources(item),
                    "extra": shortlist_extra_features(item, tuning),
                }
            )
        details[str(example.id)] = {"gold": row, "ten_above": above}
    return rows, details


def build_solver(
    system_name: str,
    expressions,
    token_index,
    train_solutions,
    word_vocabulary,
    mlm_generator,
    args,
    mlm_score_weight: float | None = None,
    mlm_coverage_weight: float | None = None,
    mlm_pattern_weight: float | None = None,
    mlm_max_boost: float | None = None,
):
    score_weight = args.mlm_score_weight if mlm_score_weight is None else mlm_score_weight
    coverage_weight = (
        args.mlm_coverage_weight if mlm_coverage_weight is None else mlm_coverage_weight
    )
    pattern_weight = args.mlm_pattern_weight if mlm_pattern_weight is None else mlm_pattern_weight
    max_boost = args.mlm_max_boost if mlm_max_boost is None else mlm_max_boost

    common = {
        "expressions": expressions,
        "token_index": token_index,
        "train_solutions": train_solutions,
        "word_vocabulary": word_vocabulary,
        "mlm_generator": mlm_generator,
        "mlm_score_weight": score_weight,
        "mlm_coverage_weight": coverage_weight,
        "mlm_pattern_weight": pattern_weight,
        "mlm_max_boost": max_boost,
        "use_hint_expansion": args.use_hint_expansion,
        "use_hint_seed_misses": args.use_hint_seed_misses,
        "corpus_ngram_index": getattr(args, "corpus_ngram_index", None),
        "external_corpus_index": getattr(args, "external_corpus_index_obj", None),
        "external_corpus_max_results_per_hint": args.external_corpus_max_results_per_hint,
        "external_corpus_max_candidates_per_example": args.external_corpus_max_candidates_per_example,
        "llm_generator": getattr(args, "llm_generator", None),
    }
    if system_name == "symbolic_baseline":
        return SymbolicGhigliottinaSolver(**common)
    if system_name == "hybrid_symbolic_embeddings":
        return HybridGhigliottinaSolver(
            **common,
            model_name=args.embedding_model,
            embedding_per_hint_weight=getattr(args, "embedding_per_hint_weight", 0.0),
        )
    raise ValueError(f"Unknown system: {system_name}")


def _run_llm_validation_ablation(
    *,
    run_dir: Path,
    args,
    expressions,
    token_index,
    train_solutions,
    word_vocabulary,
    mlm_generator,
    validation_split,
) -> tuple[dict, list[dict]]:
    configs = [
        {"max_candidates": 20, "temperature": 0.1},
        {"max_candidates": 30, "temperature": 0.2},
        {"max_candidates": 40, "temperature": 0.3},
    ]
    rows = []
    for index, config in enumerate(configs, start=1):
        log_info(
            args,
            "llm config "
            f"{index}/{len(configs)}: max_candidates={config['max_candidates']} "
            f"temperature={config['temperature']}"
        )
        args.llm_generator = LLMCandidateGenerator(
            backend=args.llm_backend,
            model_name=args.llm_model,
            endpoint=args.llm_endpoint,
            max_candidates=int(config["max_candidates"]),
            temperature=float(config["temperature"]),
            timeout=args.llm_timeout,
            max_tokens=args.llm_max_tokens,
            cache_path=args.llm_cache_path,
            use_cache=args.llm_cache,
            prompt_version=args.llm_prompt_version,
        )
        args.llm_max_candidates = int(config["max_candidates"])
        args.llm_temperature = float(config["temperature"])
        solver = build_solver(
            "hybrid_symbolic_embeddings",
            expressions,
            token_index,
            train_solutions,
            word_vocabulary,
            mlm_generator,
            args,
        )
        started = time.perf_counter()
        ranked_examples = [(example, solver.rank(example.hints)) for example in validation_split]
        metrics = _metrics_from_ranked_examples(ranked_examples)
        shortlist_tuning = _load_shortlist_tuning(args)
        shortlist_strategy = args.shortlist_strategy
        if args.shortlist_config == "auto" and _valid_saved_shortlist_config():
            with BEST_SHORTLIST_CONFIG_PATH.open(encoding="utf-8") as f:
                saved = json.load(f)
            shortlist_strategy = saved.get("strategy", shortlist_strategy)
        shortlist_row = _shortlist_row_from_ranked_examples(
            ranked_examples,
            "hybrid_symbolic_embeddings",
            "validation",
            strategy=shortlist_strategy,
            tuning=shortlist_tuning,
        )
        llm_metrics = _llm_metrics_row_from_ranked(
            ranked_examples,
            "hybrid_symbolic_embeddings",
            "validation",
        )
        stats = args.llm_generator.cache_stats()
        rows.append(
            {
                "config_id": f"llm_{index}",
                "selected_on": "validation",
                "max_candidates": float(config["max_candidates"]),
                "temperature": float(config["temperature"]),
                "top1": metrics["top1"],
                "top5": metrics["top5"],
                "top10": metrics["top10"],
                "mrr_at_10": metrics["mrr_at_10"],
                "candidate_recall": metrics["candidate_recall"],
                "recall_at_100": metrics["recall_at_100"],
                "recall_at_200": metrics["recall_at_200"],
                "shortlist_recall": shortlist_row["shortlist_recall"],
                "avg_candidates": metrics["avg_candidates"],
                **llm_metrics,
                "parse_errors": float(stats["parse_errors"]),
                "timeout_errors": float(stats["timeout_errors"]),
                "server_errors": float(stats["server_errors"]),
                "cache_hits": float(stats["hits"]),
                "cache_misses": float(stats["misses"]),
                "cache_hit_rate": stats["hit_rate"],
                "runtime_seconds": time.perf_counter() - started,
            }
        )
    rows.sort(
        key=lambda row: (
            float(row["candidate_recall"]),
            float(row["llm_candidate_exclusive_gold_count"]),
            float(row["shortlist_recall"]),
            -float(row["avg_candidates"]),
        ),
        reverse=True,
    )
    best = rows[0]
    payload = {
        "selected_on": "validation",
        "test_used_for_tuning": False,
        "uses_test_derived_rules": False,
        "model_name": args.llm_model,
        "backend": args.llm_backend,
        "endpoint": args.llm_endpoint,
        "prompt_version": args.llm_prompt_version,
        "temperature": float(best["temperature"]),
        "max_candidates": int(float(best["max_candidates"])),
        "use_hint_seed_misses": False,
        "use_ngram_seed_misses": False,
        "use_external_corpus_ngram": bool(args.use_external_corpus_ngram),
        "external_corpus_index": args.external_corpus_index,
    }
    write_metrics(run_dir / "summary" / "llm_candidate_validation.csv", rows)
    with (run_dir / "summary" / "best_llm_candidate_config.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    BEST_LLM_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with BEST_LLM_CONFIG_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload, rows


def main() -> None:
    started_at = time.perf_counter()
    args = build_arg_parser().parse_args()
    if args.fast:
        args.skip_heavy_exports = True
    if args.shortlist_grid_search:
        args.system = "hybrid"
        args.eval_split = "validation"
    if args.cross_encoder_grid_search:
        args.use_cross_encoder = True
        args.system = "hybrid_symbolic_embeddings"
        args.eval_split = "validation"
    if args.llm_validation_ablation:
        args.use_llm_candidates = True
        args.use_cross_encoder = False
        args.system = "hybrid_symbolic_embeddings"
        args.eval_split = "validation"
    if args.mlm_grid_search:
        args.eval_split = "validation"
    if not args.cross_encoder_use_evidence:
        args.cross_encoder_input_mode = "candidate_only"
    if (
        args.export_ranking_diagnostics
        and args.eval_split in {"test", "all"}
        and not args.diagnostic_allow_test
    ):
        raise SystemExit(
            "--export-ranking-diagnostics on test is disabled by default. "
            "Use --diagnostic-allow-test only for explicit diagnostic runs."
        )

    train_examples = load_examples(DATASET_DIR / "train.json")
    test_examples = (
        load_examples(DATASET_DIR / "test.json")
        if args.eval_split in {"test", "all"} and not args.shortlist_grid_search
        else []
    )
    train_split, validation_split = train_validation_split(train_examples)

    expressions = load_expressions(RESOURCES_DIR)
    expressions.extend(expressions_from_training_examples(train_split))
    token_index = build_token_index(expressions)
    train_solutions = train_solution_vocabulary(train_split)
    word_vocabulary = build_word_vocabulary(expressions, train_solutions)
    args.corpus_ngram_index = (
        build_ngram_index_from_expressions(
            expressions,
            include_seed_misses=args.use_ngram_seed_misses,
        )
        if args.use_corpus_ngram
        else None
    )
    args.external_corpus_index_obj = None
    external_corpus_metadata = {}
    if args.use_external_corpus_ngram:
        if not args.external_corpus_index:
            raise SystemExit(
                "--use-external-corpus-ngram requires --external-corpus-index PATH. "
                "Build one with: py src/build_external_corpus_index.py PAISA_FILE "
                "--corpus-name paisa --output data/cache/corpus_ngram/paisa_ngrams.sqlite "
                "--max-sentences 50000"
            )
        index_path = Path(args.external_corpus_index)
        if not index_path.exists():
            raise SystemExit(
                f"External corpus index not found: {index_path}\n"
                "Build it first, for example:\n"
                "py src/build_external_corpus_index.py PAISA_FILE --corpus-name paisa "
                "--output data/cache/corpus_ngram/paisa_ngrams.sqlite "
                "--max-sentences 50000 --min-ngram-freq 2"
            )
        args.external_corpus_index_obj = load_external_corpus_index(
            index_path,
            ranking=args.external_corpus_ranking,
            oversample_per_hint=args.external_corpus_oversample_per_hint,
        )
        external_corpus_metadata = args.external_corpus_index_obj.metadata()
    mlm_generator = None
    if args.use_mlm:
        try:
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
        except ImportError as exc:
            log_warning(args, f"\nMLM candidate generation unavailable: {exc}")
            raise SystemExit(1) from exc
    args.llm_generator = None
    if args.use_llm_candidates:
        if args.llm_backend != "llama_cpp_server":
            raise SystemExit(f"Unsupported LLM backend: {args.llm_backend}")
        args.llm_generator = LLMCandidateGenerator(
            backend=args.llm_backend,
            model_name=args.llm_model,
            endpoint=args.llm_endpoint,
            max_candidates=args.llm_max_candidates,
            temperature=args.llm_temperature,
            timeout=args.llm_timeout,
            max_tokens=args.llm_max_tokens,
            cache_path=args.llm_cache_path,
            use_cache=args.llm_cache,
            prompt_version=args.llm_prompt_version,
        )

    if args.mlm_grid_search:
        if mlm_generator is None:
            log_warning(args, "\n--mlm-grid-search requires --use-mlm.")
            raise SystemExit(1)
        grid_rows = []
        for score_weight in [0.0, 1.0, 2.0]:
            for coverage_weight in [0.5, 1.0, 2.0, 3.0]:
                for pattern_weight in [0.0, 0.75, 1.5]:
                    for max_boost in [3.0, 6.0, 9.0]:
                        solver = build_solver(
                            "symbolic_baseline",
                            expressions,
                            token_index,
                            train_solutions,
                            word_vocabulary,
                            mlm_generator,
                            args,
                            mlm_score_weight=score_weight,
                            mlm_coverage_weight=coverage_weight,
                            mlm_pattern_weight=pattern_weight,
                            mlm_max_boost=max_boost,
                        )
                        metrics = _metrics_from_ranked_examples(
                            [(example, solver.rank(example.hints)) for example in validation_split]
                        )
                        grid_rows.append(
                            {
                                "system": "symbolic_baseline",
                                "split": "validation",
                                "mlm_score_weight": score_weight,
                                "mlm_coverage_weight": coverage_weight,
                                "mlm_pattern_weight": pattern_weight,
                                "mlm_max_boost": max_boost,
                                **metrics,
                            }
                        )
        grid_rows.sort(
            key=lambda row: (
                row["recall_at_100"],
                row["recall_at_50"],
                row["top10"],
                row["mrr_at_10"],
            ),
            reverse=True,
        )
        run_dir = make_run_dir()
        log_info(args, f"run_path: {run_dir}")
        (run_dir / "summary").mkdir(parents=True, exist_ok=True)
        write_metrics(run_dir / "summary" / "mlm_grid_search_validation.csv", grid_rows)
        log_info(args, "\nBest MLM grid rows")
        for row in grid_rows[:10]:
            log_info(
                args,
                "score={mlm_score_weight} coverage={mlm_coverage_weight} "
                "pattern={mlm_pattern_weight} max={mlm_max_boost} "
                "top1={top1:.3f} top5={top5:.3f} top10={top10:.3f} "
                "r50={recall_at_50:.3f} r100={recall_at_100:.3f} "
                "mrr={mrr_at_10:.3f}".format(**row)
            )
        stats = mlm_generator.cache_stats()
        log_info(
            args,
            "\nmlm_cache"
            f"\nmodel: {stats['model']}"
            f"\npath: {stats.get('path', '')}"
            f"\nMLM cache hits: {stats['hits']}"
            f"\nMLM cache misses: {stats['misses']}"
            f"\nMLM cache hit rate: {stats.get('hit_rate', '0.000')}"
            f"\nlegacy prompt-key hits reused: {stats.get('legacy_hits', 0)}"
        )
        return

    systems = []
    if args.system in {"symbolic", "symbolic_baseline", "all"}:
        systems.append(
            (
                "symbolic_baseline",
                build_solver(
                    "symbolic_baseline",
                    expressions,
                    token_index,
                    train_solutions,
                    word_vocabulary,
                    mlm_generator,
                    args,
                ),
            )
        )

    if args.system in {"hybrid", "hybrid_symbolic_embeddings", "all"}:
        try:
            systems.append(
                (
                    "hybrid_symbolic_embeddings",
                    build_solver(
                        "hybrid_symbolic_embeddings",
                        expressions,
                        token_index,
                        train_solutions,
                        word_vocabulary,
                        mlm_generator,
                        args,
                    ),
                )
            )
        except ImportError as exc:
            log_warning(args, f"\nHybrid solver unavailable: {exc}")
            if args.system in {"hybrid", "hybrid_symbolic_embeddings"}:
                raise SystemExit(1) from exc

    run_dir = make_run_dir()
    log_info(args, f"run_path: {run_dir}")
    (run_dir / "config").mkdir(parents=True, exist_ok=True)
    (run_dir / "summary").mkdir(parents=True, exist_ok=True)
    if args.export_predictions:
        (run_dir / "predictions").mkdir(parents=True, exist_ok=True)
    if args.export_misses:
        (run_dir / "misses").mkdir(parents=True, exist_ok=True)
    if args.audit:
        (run_dir / "audit").mkdir(parents=True, exist_ok=True)
    run_config = {
        key: value
        for key, value in vars(args).items()
        if key not in {"corpus_ngram_index", "external_corpus_index_obj", "llm_generator"}
    }
    run_config["corpus_ngram_enabled"] = bool(args.corpus_ngram_index)
    run_config["use_external_corpus_ngram"] = bool(args.use_external_corpus_ngram)
    run_config["external_corpus_index"] = args.external_corpus_index
    run_config["external_corpus_name"] = external_corpus_metadata.get("corpus_name", "")
    run_config["external_corpus_metadata"] = external_corpus_metadata
    run_config["external_corpus_max_results_per_hint"] = args.external_corpus_max_results_per_hint
    run_config["external_corpus_max_candidates_per_example"] = args.external_corpus_max_candidates_per_example
    run_config["external_corpus_ranking"] = args.external_corpus_ranking
    run_config["external_corpus_oversample_per_hint"] = args.external_corpus_oversample_per_hint
    run_config["ranking_mode"] = FINAL_RANKING_MODE
    run_config["quality_weight"] = FINAL_QUALITY_WEIGHT
    run_config["genericity_weight"] = FINAL_GENERICITY_WEIGHT
    run_config["ranking_config_selection"] = "selected_on_validation_and_confirmed_on_test"
    run_config["max_candidates_per_example"] = 1500
    run_config["use_ngram_seed_misses"] = bool(args.use_ngram_seed_misses)
    run_config["use_hint_seed_misses"] = bool(args.use_hint_seed_misses)
    run_config["uses_test_derived_rules"] = bool(
        args.use_ngram_seed_misses or args.use_hint_seed_misses
    )
    valid_saved_shortlist_config = _valid_saved_shortlist_config()
    run_config["test_used_for_tuning"] = False
    run_config["tuning_split"] = "validation" if args.shortlist_grid_search else (
        "validation" if args.shortlist_config == "auto" and valid_saved_shortlist_config else ""
    )
    run_config["final_eval_split"] = (
        "test" if args.eval_split in {"test", "all"} and not args.shortlist_grid_search else ""
    )
    run_config["shortlist_config_selection"] = (
        "selected_on_validation"
        if args.shortlist_grid_search
        else (
            "loaded_validation_selection"
            if args.shortlist_config == "auto" and valid_saved_shortlist_config
            else "manual_or_default"
        )
    )
    run_config["run_type"] = (
        "diagnostic"
        if args.shortlist_grid_search
        or args.llm_validation_ablation
        or args.export_ranking_diagnostics
        or args.use_ngram_seed_misses
        or args.use_hint_seed_misses
        else "final_evaluation"
    )
    shortlist_tuning = (
        dict(DEFAULT_SHORTLIST_TUNING)
        if args.shortlist_grid_search
        else _load_shortlist_tuning(args)
    )
    shortlist_strategy = args.shortlist_strategy
    if not args.shortlist_grid_search and args.shortlist_config == "auto" and valid_saved_shortlist_config:
        with BEST_SHORTLIST_CONFIG_PATH.open(encoding="utf-8") as f:
            saved = json.load(f)
        shortlist_strategy = saved.get("strategy", shortlist_strategy)
    run_config["shortlist_tuning"] = shortlist_tuning
    run_config["shortlist_strategy"] = shortlist_strategy
    run_config["use_cross_encoder"] = bool(args.use_cross_encoder)
    run_config["use_llm_candidates"] = bool(args.use_llm_candidates)
    run_config["llm_backend"] = args.llm_backend
    run_config["llm_endpoint"] = args.llm_endpoint
    run_config["llm_model"] = args.llm_model
    run_config["llm_prompt_version"] = args.llm_prompt_version
    run_config["llm_temperature"] = args.llm_temperature
    run_config["llm_max_candidates"] = args.llm_max_candidates
    run_config["llm_max_tokens"] = args.llm_max_tokens
    run_config["llm_cache_path"] = args.llm_cache_path
    run_config["llm_config_selection"] = "selected_on_validation" if args.llm_validation_ablation else "manual_or_default"
    run_config["cross_encoder_model"] = args.cross_encoder_model
    run_config["cross_encoder_input_mode"] = args.cross_encoder_input_mode
    run_config["cross_encoder_top_k"] = args.cross_encoder_top_k
    run_config["cross_encoder_config_selection"] = (
        "selected_on_validation"
        if args.cross_encoder_grid_search
        else (
            "loaded_validation_selection"
            if False
            else "manual_or_default"
        )
    )

    if args.eval_split == "validation":
        splits = [("validation", validation_split)]
    elif args.eval_split == "test":
        splits = [("test", test_examples)]
    else:
        splits = [("validation", validation_split), ("test", test_examples)]
    if args.eval_limit > 0:
        splits = [(split_name, examples[: args.eval_limit]) for split_name, examples in splits]
    run_config["eval_limit"] = int(args.eval_limit)

    if args.llm_validation_ablation:
        best_llm_config, llm_rows = _run_llm_validation_ablation(
            run_dir=run_dir,
            args=args,
            expressions=expressions,
            token_index=token_index,
            train_solutions=train_solutions,
            word_vocabulary=word_vocabulary,
            mlm_generator=mlm_generator,
            validation_split=validation_split,
        )
        run_config["llm_config_selection"] = "selected_on_validation"
        run_config["best_llm_candidate_config"] = best_llm_config
        runtime_seconds = time.perf_counter() - started_at
        write_metrics(
            run_dir / "summary" / "runtime.csv",
            [
                {
                    "run_path": str(run_dir),
                    "runtime_seconds": runtime_seconds,
                    "runtime_minutes": runtime_seconds / 60.0,
                }
            ],
        )
        with (run_dir / "config" / "run_config.json").open("w", encoding="utf-8") as f:
            json.dump(run_config, f, ensure_ascii=False, indent=2, sort_keys=True)
        log_info(args, f"best_llm_candidate_config: {best_llm_config}")
        log_info(args, f"best_validation_candidate_recall: {float(llm_rows[0]['candidate_recall']):.3f}")
        return

    log_verbose(args, "Ranking examples once per system/split.")
    ranked_by_system_split = _rank_all(systems, splits)
    ranked_by_system_split = {
        key: apply_final_ranking_adjustment(ranked_examples)
        for key, ranked_examples in ranked_by_system_split.items()
    }
    ranked_by_system_split = {
        key: apply_candidate_type_penalty(
            ranked_examples,
            verb=args.candidate_type_verb_penalty,
            adjective=args.candidate_type_adjective_penalty,
            function=args.candidate_type_function_penalty,
        )
        for key, ranked_examples in ranked_by_system_split.items()
    }
    shortlist_ranked_by_system_split = ranked_by_system_split
    if args.shortlist_grid_search:
        validation_system = (
            "hybrid_symbolic_embeddings"
            if ("hybrid_symbolic_embeddings", "validation") in ranked_by_system_split
            else systems[0][0]
        )
        shortlist_tuning, shortlist_strategy, grid_rows = _run_shortlist_grid_search(
            ranked_by_system_split[(validation_system, "validation")],
            validation_system,
            "validation",
            run_dir,
            args,
            uses_test_derived_rules=run_config["uses_test_derived_rules"],
        )
        run_config["shortlist_tuning"] = shortlist_tuning
        run_config["shortlist_strategy"] = shortlist_strategy
        log_info(args, f"best_shortlist_strategy: {shortlist_strategy}")
        log_info(args, f"best_validation_shortlist_recall: {float(grid_rows[0]['shortlist_recall']):.3f}")
        runtime_seconds = time.perf_counter() - started_at
        write_metrics(
            run_dir / "summary" / "runtime.csv",
            [
                {
                    "run_path": str(run_dir),
                    "runtime_seconds": runtime_seconds,
                    "runtime_minutes": runtime_seconds / 60.0,
                }
            ],
        )
        with (run_dir / "config" / "run_config.json").open("w", encoding="utf-8") as f:
            json.dump(run_config, f, ensure_ascii=False, indent=2, sort_keys=True)
        return

    if args.cross_encoder_grid_search:
        validation_system = (
            "hybrid_symbolic_embeddings"
            if ("hybrid_symbolic_embeddings", "validation") in ranked_by_system_split
            else systems[0][0]
        )
        best_ce_config, ce_rows = _run_cross_encoder_grid_search(
            ranked_by_system_split[(validation_system, "validation")],
            system=validation_system,
            split="validation",
            run_dir=run_dir,
            args=args,
            shortlist_tuning=shortlist_tuning,
            shortlist_strategy=shortlist_strategy,
            uses_test_derived_rules=run_config["uses_test_derived_rules"],
        )
        run_config["cross_encoder_config_selection"] = "selected_on_validation"
        run_config["best_cross_encoder_config"] = best_ce_config
        log_info(args, f"best_cross_encoder_strategy: {best_ce_config['rerank_strategy']}")
        log_info(args, f"best_validation_cross_encoder_top1: {float(ce_rows[0]['top1']):.3f}")
        runtime_seconds = time.perf_counter() - started_at
        write_metrics(
            run_dir / "summary" / "runtime.csv",
            [
                {
                    "run_path": str(run_dir),
                    "runtime_seconds": runtime_seconds,
                    "runtime_minutes": runtime_seconds / 60.0,
                }
            ],
        )
        with (run_dir / "config" / "run_config.json").open("w", encoding="utf-8") as f:
            json.dump(run_config, f, ensure_ascii=False, indent=2, sort_keys=True)
        return

    with (run_dir / "config" / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2, sort_keys=True)

    rows = []
    shortlist_rows = []
    prediction_rows_by_split = {"validation": [], "test": []}
    error_rows_by_split = {"validation": [], "test": []}
    miss_rows_by_split = {"validation": [], "test": []}
    miss_summary_rows = []
    source_analysis_rows = []
    audit_rows_by_split = {"validation": [], "test": []}
    gold_vs_mistakes_by_split = {"validation": [], "test": []}
    score_stats_rows = []
    ablation_rows = []
    cross_encoder_rows = []
    llm_candidate_rows = []
    cross_encoder_reranker = None
    cross_encoder_config = None
    if args.use_cross_encoder:
        cross_encoder_reranker = CrossEncoderReranker(
            model_name=args.cross_encoder_model,
            batch_size=args.cross_encoder_batch_size,
            device=args.cross_encoder_device,
            max_length=args.cross_encoder_max_length,
            input_mode=args.cross_encoder_input_mode,
            use_cache=args.cross_encoder_cache,
            cache_path=args.cross_encoder_cache_path,
        )
        cross_encoder_config = _load_cross_encoder_config(args)

    for system_name, _solver in systems:
        for split_name, examples in splits:
            ranked_examples = ranked_by_system_split[(system_name, split_name)]
            metrics = _metrics_from_ranked_examples(ranked_examples)
            shortlist_ranked_examples = shortlist_ranked_by_system_split.get(
                (system_name, split_name),
                ranked_examples,
            )
            shortlist_row = _shortlist_row_from_ranked_examples(
                shortlist_ranked_examples,
                system_name,
                split_name,
                strategy=shortlist_strategy,
                tuning=shortlist_tuning,
            )
            rows.append({"system": system_name, "split": split_name, **metrics})
            shortlist_rows.append(shortlist_row)
            if args.use_llm_candidates:
                llm_candidate_rows.append(
                    _llm_metrics_row_from_ranked(ranked_examples, system_name, split_name)
                )
            log_info(args, f"\n{system_name} / {split_name}")
            for key in [
                "top1",
                "top5",
                "top10",
                "mrr_at_10",
                "candidate_recall",
                "recall_at_50",
                "recall_at_100",
                "recall_at_200",
                "avg_candidates",
            ]:
                log_info(args, f"{key}: {metrics[key]:.3f}")
            log_info(args, f"shortlist_recall: {shortlist_row['shortlist_recall']:.3f}")

            if args.use_cross_encoder and cross_encoder_reranker is not None and cross_encoder_config is not None:
                ce_row = _evaluate_cross_encoder_config(
                    ranked_examples,
                    system=system_name,
                    split=split_name,
                    reranker=cross_encoder_reranker,
                    ce_config=cross_encoder_config,
                    shortlist_strategy=shortlist_strategy,
                    shortlist_tuning=shortlist_tuning,
                    cross_encoder_top_k=args.cross_encoder_top_k,
                )
                ce_row["cross_encoder_model"] = args.cross_encoder_model
                ce_row["cross_encoder_input_mode"] = args.cross_encoder_input_mode
                cross_encoder_rows.append(ce_row)
                log_info(args, f"cross_encoder_top1: {ce_row['top1']:.3f}")
                log_info(args, f"cross_encoder_top5: {ce_row['top5']:.3f}")
                log_info(args, f"cross_encoder_top10: {ce_row['top10']:.3f}")
                log_info(args, f"cross_encoder_mrr_at_10: {ce_row['mrr_at_10']:.3f}")

            if args.export_predictions:
                prediction_rows_by_split[split_name].extend(
                    _prediction_rows_from_ranked(ranked_examples, system_name, split_name)
                )
                error_rows_by_split[split_name].extend(
                    _error_rows_from_ranked(ranked_examples, system_name, split_name)
                )
            if args.export_misses:
                misses = _miss_rows_from_ranked(ranked_examples, system_name, split_name)
                miss_rows_by_split[split_name].extend(misses)
                miss_summary_rows.extend(
                    build_candidate_recall_miss_summary(
                        [
                            {
                                **row,
                                "gold_in_any_lexical_resource": False,
                                "gold_has_morph_variant_match": False,
                                "gold_has_synonym_or_related_hint": False,
                            }
                            for row in misses
                        ],
                        system=system_name,
                        split=split_name,
                        total_examples=len(examples),
                    )
                )
            if args.export_source_analysis:
                source_analysis_rows.extend(
                    _source_analysis_rows_from_ranked(ranked_examples, system_name, split_name)
                )
            if args.audit:
                audit_rows_by_split[split_name].extend(
                    _candidate_audit_rows_from_ranked(
                        ranked_examples,
                        system_name,
                        split_name,
                        args.audit_top_k,
                        shortlist_tuning,
                    )
                )
                gold_vs_mistakes_by_split[split_name].extend(
                    _gold_vs_mistakes_rows_from_ranked(ranked_examples, system_name, split_name)
                )
                score_stats_rows.extend(
                    _score_stats_rows_from_ranked(
                        ranked_examples, system_name, split_name, args.audit_top_k
                    )
                )
                ablation_rows.extend(
                    _ablation_rows_from_ranked(ranked_examples, system_name, split_name)
                )
            if args.export_ranking_diagnostics:
                diagnostics_rows, diagnostics = _ranking_diagnostics_rows(
                    ranked_examples,
                    {"successo", "pacco", "occhiali", "risultato"},
                    shortlist_tuning,
                    shortlist_strategy,
                )
                write_full_analysis(
                    run_dir / "summary" / f"low_rank_gold_diagnostics_{split_name}.csv",
                    diagnostics_rows,
                )
                with (run_dir / "summary" / f"ranking_diagnostics_{split_name}.json").open(
                    "w", encoding="utf-8"
                ) as f:
                    json.dump(diagnostics, f, ensure_ascii=False, indent=2)

    runtime_seconds = time.perf_counter() - started_at
    runtime_row = {
        "run_path": str(run_dir),
        "runtime_seconds": runtime_seconds,
        "runtime_minutes": runtime_seconds / 60.0,
    }
    write_metrics(run_dir / "summary" / "metrics_summary.csv", rows)
    write_metrics(run_dir / "summary" / "shortlist_metrics.csv", shortlist_rows)
    if args.use_cross_encoder:
        write_metrics(run_dir / "summary" / "cross_encoder_metrics.csv", cross_encoder_rows)
    if args.use_llm_candidates:
        write_metrics(run_dir / "summary" / "llm_candidate_metrics.csv", llm_candidate_rows)
    write_metrics(run_dir / "summary" / "runtime.csv", [runtime_row])

    if mlm_generator is not None:
        stats = mlm_generator.cache_stats()
        cache_rows = [
            {
                "model": stats["model"],
                "path": stats.get("path", ""),
                "hits": float(stats["hits"]),
                "misses": float(stats["misses"]),
                "hit_rate": stats.get("hit_rate", "0.000"),
                "legacy_hits": float(stats.get("legacy_hits", 0)),
            }
        ]
        write_metrics(run_dir / "summary" / "mlm_cache.csv", cache_rows)
        log_info(
            args,
            "\nmlm_cache"
            f"\nmodel: {stats['model']}"
            f"\npath: {stats.get('path', '')}"
            f"\nMLM cache hits: {stats['hits']}"
            f"\nMLM cache misses: {stats['misses']}"
            f"\nMLM cache hit rate: {stats.get('hit_rate', '0.000')}"
            f"\nlegacy prompt-key hits reused: {stats.get('legacy_hits', 0)}"
        )
    else:
        write_metrics(
            run_dir / "summary" / "mlm_cache.csv",
            [{"model": "", "path": "", "hits": 0.0, "misses": 0.0, "hit_rate": "0.000", "legacy_hits": 0.0}],
        )
    if args.use_cross_encoder and cross_encoder_reranker is not None:
        stats = cross_encoder_reranker.cache_stats()
        write_metrics(
            run_dir / "summary" / "cross_encoder_cache.csv",
            [
                {
                    "model": stats["model"],
                    "path": stats["path"],
                    "device": stats["device"],
                    "hits": float(stats["hits"]),
                    "misses": float(stats["misses"]),
                    "hit_rate": stats["hit_rate"],
                }
            ],
        )
        log_info(
            args,
            "\ncross_encoder_cache"
            f"\nmodel: {stats['model']}"
            f"\ndevice: {stats['device']}"
            f"\npath: {stats['path']}"
            f"\nCross-encoder cache hits: {stats['hits']}"
            f"\nCross-encoder cache misses: {stats['misses']}"
            f"\nCross-encoder cache hit rate: {stats['hit_rate']}",
        )
    if args.use_llm_candidates and args.llm_generator is not None:
        stats = args.llm_generator.cache_stats()
        write_metrics(
            run_dir / "summary" / "llm_candidate_cache.csv",
            [
                {
                    "backend": stats["backend"],
                    "model": stats["model"],
                    "endpoint": stats["endpoint"],
                    "path": stats["path"],
                    "hits": float(stats["hits"]),
                    "misses": float(stats["misses"]),
                    "hit_rate": stats["hit_rate"],
                    "parse_errors": float(stats["parse_errors"]),
                    "empty_candidates": float(stats.get("empty_candidates", 0)),
                    "timeout_errors": float(stats["timeout_errors"]),
                    "server_errors": float(stats["server_errors"]),
                }
            ],
        )
        log_info(
            args,
            "\nllm_candidate_cache"
            f"\nbackend: {stats['backend']}"
            f"\nmodel: {stats['model']}"
            f"\nendpoint: {stats['endpoint']}"
            f"\nLLM cache hits: {stats['hits']}"
            f"\nLLM cache misses: {stats['misses']}"
            f"\nLLM cache hit rate: {stats['hit_rate']}"
            f"\nLLM parse errors: {stats['parse_errors']}"
            f"\nLLM empty candidates: {stats.get('empty_candidates', 0)}"
            f"\nLLM timeout errors: {stats['timeout_errors']}"
            f"\nLLM server errors: {stats['server_errors']}",
        )

    if args.export_predictions:
        for split, error_rows in error_rows_by_split.items():
            write_error_analysis(run_dir / "predictions" / f"errors_{split}.csv", error_rows)
        for split, prediction_rows in prediction_rows_by_split.items():
            write_full_analysis(run_dir / "predictions" / f"predictions_{split}.csv", prediction_rows)
    if args.export_misses:
        write_metrics(run_dir / "misses" / "candidate_recall_miss_summary.csv", miss_summary_rows)
        for split, miss_rows in miss_rows_by_split.items():
            write_full_analysis(
                run_dir / "misses" / f"candidate_recall_misses_{split}.csv", miss_rows
            )
    if args.export_source_analysis:
        write_metrics(run_dir / "summary" / "source_analysis.csv", source_analysis_rows)
    elif args.use_external_corpus_ngram:
        external_rows = []
        for system_name, _solver in systems:
            for split_name, _examples in splits:
                rows_for_split = _source_analysis_rows_from_ranked(
                    ranked_by_system_split[(system_name, split_name)],
                    system_name,
                    split_name,
                )
                external_rows.extend(
                    row for row in rows_for_split if row["source"] == "external_corpus_ngram"
                )
        write_metrics(run_dir / "summary" / "external_corpus_source_analysis.csv", external_rows)
    if args.audit:
        write_metrics(run_dir / "audit" / "score_stats.csv", score_stats_rows)
        write_metrics(run_dir / "audit" / "ablation_metrics.csv", ablation_rows)
        for split, candidate_audit_rows in audit_rows_by_split.items():
            write_full_analysis(
                run_dir / "audit" / f"candidate_audit_{split}.csv", candidate_audit_rows
            )
        for split, gold_vs_mistakes_rows in gold_vs_mistakes_by_split.items():
            write_full_analysis(
                run_dir / "audit" / f"gold_vs_mistakes_{split}.csv", gold_vs_mistakes_rows
            )
    log_info(args, f"\nruntime_seconds: {runtime_seconds:.1f}")
    log_info(args, f"runtime_minutes: {runtime_seconds / 60.0:.2f}")


if __name__ == "__main__":
    main()
