from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, pstdev

from load_data import GhigliottinaExample
from normalize import tokenize
from solver import Prediction
from solver import SymbolicGhigliottinaSolver
from resources import Expression
from candidates import _morph_variants


AUDIT_SCORE_KEYS = [
    "symbolic",
    "symbolic_raw",
    "symbolic_norm",
    "coverage",
    "embedding_raw",
    "embedding_norm",
    "embedding_per_hint_raw",
    "embedding_per_hint_norm",
    "embedding_per_hint_weight",
    "embedding_hint_mean",
    "embedding_hint_max",
    "embedding_hint_min",
    "embedding_hint_second_worst",
    "embedding_hint_std",
    "embedding_hint_coverage_pos",
    "mlm_score",
    "mlm_coverage",
    "mlm_pattern_count",
    "mlm_boost",
    "mlm_norm",
    "compound_score",
    "morph_variant_score",
    "train_desc_phrase_score",
    "pattern_resource_score",
    "train_solution_bonus",
    "source_count",
    "candidate_type_nounish",
    "candidate_type_verbish",
    "candidate_type_adjectiveish",
    "candidate_type_function_word",
    "candidate_type_multi_token",
]

ABLATION_CONFIGS = {
    "only_symbolic": ("symbolic",),
    "symbolic_plus_coverage": ("symbolic", "coverage"),
    "symbolic_plus_mlm": ("symbolic", "mlm"),
    "symbolic_plus_mlm_plus_coverage": ("symbolic", "mlm", "coverage"),
    "symbolic_plus_embedding": ("symbolic", "embedding"),
    "symbolic_plus_embedding_plus_mlm": ("symbolic", "embedding", "mlm"),
    "symbolic_plus_embedding_plus_mlm_plus_coverage": (
        "symbolic",
        "embedding",
        "mlm",
        "coverage",
    ),
}


SHORTLIST_STRATEGIES = {
    "top100_global": {"global_k": 100, "mlm_k": 0, "fixed_size": False},
    "top100_global_plus_top10_mlm_extra": {"global_k": 100, "mlm_k": 10, "fixed_size": False},
    "top100_global_plus_top20_mlm_extra": {"global_k": 100, "mlm_k": 20, "fixed_size": False},
    "top100_global_plus_top50_mlm_extra": {"global_k": 100, "mlm_k": 50, "fixed_size": False},
    "top80_global_plus_top20_mlm": {"global_k": 80, "mlm_k": 20, "fixed_size": True},
    "top70_global_plus_top30_mlm": {"global_k": 70, "mlm_k": 30, "fixed_size": True},
}

SHORTLIST_SCORE_WEIGHTS = {
    "symbolic": 0.35,
    "embedding": 0.20,
    "coverage": 0.20,
    "mlm_coverage": 0.10,
    "mlm_pattern_count": 0.10,
    "source_count": 0.05,
}

DEFAULT_SHORTLIST_TUNING = {
    "source_agreement_weight": 0.10,
    "hint_coverage_weight": 0.15,
    "corpus_ngram_weight": 0.08,
    "expanded_hint_resource_weight": 0.08,
    "expanded_hint_mlm_weight": 0.05,
    "external_corpus_ngram_weight": 0.02,
    "llm_candidate_weight": 0.02,
    "llm_supported_weight": 0.04,
    "weak_llm_only_penalty": 0.06,
    "external_quality_threshold": 0.65,
    "mlm_preposition_weight": 0.05,
    "mlm_nominal_weight": 0.04,
    "mlm_verbal_weight": 0.02,
    "generic_candidate_penalty": 0.04,
    "weak_external_only_penalty": 0.05,
    "weak_mlm_only_penalty": 0.08,
}

NEW_SOURCE_NAMES = {
    "corpus_ngram",
    "external_corpus_ngram",
    "expanded_hint_resource",
    "expanded_hint_mlm",
    "hint_expansion",
    "llm_candidate",
}

SHORTLIST_SCORE_STRATEGIES = {
    "top100_by_final_score": {
        "final_k": 100,
        "shortlist_k": 0,
        "mlm_k": 0,
    },
    "top100_by_shortlist_score": {
        "final_k": 0,
        "shortlist_k": 100,
        "mlm_k": 0,
    },
    "top100_by_final_score_plus_top20_mlm_extra": {
        "final_k": 100,
        "shortlist_k": 0,
        "mlm_k": 20,
    },
    "top100_by_shortlist_score_plus_top20_mlm_extra": {
        "final_k": 0,
        "shortlist_k": 100,
        "mlm_k": 20,
        "new_source_k": 0,
        "source_agreement_k": 0,
    },
    "top80_final_plus_top40_shortlist_plus_top20_mlm_extra": {
        "final_k": 80,
        "shortlist_k": 40,
        "mlm_k": 20,
        "new_source_k": 0,
        "source_agreement_k": 0,
    },
    "top100_by_shortlist_score_plus_top20_new_sources_extra": {
        "final_k": 0,
        "shortlist_k": 100,
        "mlm_k": 0,
        "new_source_k": 20,
        "external_corpus_k": 0,
        "source_agreement_k": 0,
    },
    "top100_by_shortlist_score_plus_top20_external_corpus_extra": {
        "final_k": 0,
        "shortlist_k": 100,
        "mlm_k": 0,
        "new_source_k": 0,
        "external_corpus_k": 20,
        "source_agreement_k": 0,
    },
    "top80_final_plus_top80_shortlist_plus_top40_new_sources_extra": {
        "final_k": 80,
        "shortlist_k": 80,
        "mlm_k": 0,
        "new_source_k": 40,
        "external_corpus_k": 0,
        "source_agreement_k": 0,
    },
    "top80_final_plus_top80_shortlist_plus_top40_external_corpus_extra": {
        "final_k": 80,
        "shortlist_k": 80,
        "mlm_k": 0,
        "new_source_k": 0,
        "external_corpus_k": 40,
        "source_agreement_k": 0,
    },
    "top80_final_plus_top80_shortlist_plus_top20_external_corpus_plus_top20_source_agreement_extra": {
        "final_k": 80,
        "shortlist_k": 80,
        "mlm_k": 0,
        "new_source_k": 0,
        "external_corpus_k": 20,
        "source_agreement_k": 20,
    },
    "top80_final_plus_top80_shortlist_plus_top20_new_sources_plus_top20_source_agreement_extra": {
        "final_k": 80,
        "shortlist_k": 80,
        "mlm_k": 0,
        "new_source_k": 20,
        "external_corpus_k": 0,
        "source_agreement_k": 20,
    },
    "top100_by_shortlist_score_plus_top30_source_agreement_extra": {
        "final_k": 0,
        "shortlist_k": 100,
        "mlm_k": 0,
        "new_source_k": 0,
        "external_corpus_k": 0,
        "source_agreement_k": 30,
    },
}


def _is_mlm_prediction(prediction: Prediction) -> bool:
    return any("masked_lm" in source for source in prediction.sources)


def _is_helper_source(source: str) -> bool:
    return (
        source.startswith("masked_lm_hint:")
        or source.startswith("masked_lm_group:")
        or source.startswith("expanded_hint_mlm_hint:")
        or source.startswith("expanded_hint_mlm_group:")
        or source.startswith("expanded_hint:")
    )


def _mlm_sort_key(prediction: Prediction) -> tuple[float, float, float, float, float]:
    scores = prediction.component_scores or {}
    return (
        float(scores.get("mlm_coverage", 0.0)),
        float(scores.get("mlm_pattern_count", 0.0)),
        float(scores.get("mlm_boost", 0.0)),
        float(scores.get("mlm_score", 0.0)),
        prediction.score,
    )


def build_shortlist(
    predictions: list[Prediction],
    global_k: int,
    mlm_k: int,
    fixed_size: bool,
) -> list[Prediction]:
    selected = list(predictions[:global_k])
    if mlm_k <= 0:
        return selected
    selected_names = {prediction.candidate for prediction in selected}
    mlm_candidates = sorted(
        [prediction for prediction in predictions if _is_mlm_prediction(prediction)],
        key=_mlm_sort_key,
        reverse=True,
    )
    extras = []
    for prediction in mlm_candidates:
        if prediction.candidate in selected_names:
            continue
        extras.append(prediction)
        selected_names.add(prediction.candidate)
        if len(extras) >= mlm_k:
            break

    combined = selected + extras
    if fixed_size:
        target_size = global_k + mlm_k
        combined = combined[:target_size]
    return combined


def _prediction_score_value(prediction: Prediction, key: str) -> float:
    scores = prediction.component_scores or {}
    if key == "symbolic":
        return float(scores.get("symbolic_norm", scores.get("symbolic_raw", scores.get("symbolic", 0.0))))
    if key == "embedding":
        return float(scores.get("embedding_norm", 0.0))
    return float(scores.get(key, 0.0))


def _clean_sources(prediction: Prediction) -> set[str]:
    return {
        source
        for source in prediction.sources
        if not _is_helper_source(source)
    }


def _source_feature(prediction: Prediction, source: str) -> float:
    return 1.0 if source in _clean_sources(prediction) else 0.0


def _is_supported_external_prediction(
    prediction: Prediction,
    tuning: dict[str, float] | None = None,
) -> bool:
    tuning = tuning or DEFAULT_SHORTLIST_TUNING
    sources = _clean_sources(prediction)
    if "external_corpus_ngram" not in sources:
        return False
    scores = prediction.component_scores or {}
    threshold = float(tuning.get("external_quality_threshold", 0.65))
    quality = float(scores.get("external_corpus_quality_max", 0.0))
    evidence_count = float(scores.get("external_corpus_evidence_count", 0.0))
    hint_count = float(scores.get("external_corpus_hint_count", 0.0))
    return quality >= threshold or evidence_count >= 2 or hint_count >= 2 or len(sources) >= 2


def _covered_hint_count(prediction: Prediction) -> int:
    evidence_hints = set((prediction.evidence or {}).keys())
    source_hints = set()
    for source in prediction.sources:
        if source.startswith("masked_lm_hint:"):
            source_hints.add(source.split(":", 1)[1])
        elif source.startswith("expanded_hint_mlm_hint:"):
            source_hints.add(source.split(":", 1)[1])
        elif source.startswith("expanded_hint:") and "->" in source:
            source_hints.add(source.split(":", 1)[1].split("->", 1)[0])
    return len({hint for hint in evidence_hints.union(source_hints) if hint})


def shortlist_extra_features(
    prediction: Prediction,
    config: dict[str, float] | None = None,
) -> dict[str, float]:
    config = config or DEFAULT_SHORTLIST_TUNING
    sources = _clean_sources(prediction)
    source_count = len(sources)
    covered_hints = _covered_hint_count(prediction)
    hint_coverage = min(1.0, covered_hints / 5.0)
    has_resource_evidence = any(
        source in sources
        for source in (
            "pattern_resource",
            "polirematiche",
            "proverbi",
            "demauro",
            "train_pair",
            "train_desc_phrase",
            "corpus_ngram",
        "expanded_hint_resource",
        "llm_candidate",
    )
    )
    mlm_sources = {
        "masked_lm",
        "masked_lm_preposition",
        "masked_lm_nominal",
        "masked_lm_verbal",
        "expanded_hint_mlm",
        "expanded_hint_mlm_preposition",
        "expanded_hint_mlm_nominal",
        "expanded_hint_mlm_verbal",
    }
    only_weak_mlm = bool(sources) and sources.issubset(mlm_sources) and (
        sources <= {"masked_lm", "masked_lm_verbal"}
    )
    generic_penalty = 0.0
    if source_count <= 1 and covered_hints <= 1:
        generic_penalty += float(config.get("generic_candidate_penalty", 0.0))
    if not has_resource_evidence and covered_hints <= 1:
        generic_penalty += float(config.get("generic_candidate_penalty", 0.0)) * 0.5
    if "external_corpus_ngram" in sources and not _is_supported_external_prediction(prediction, config):
        generic_penalty += float(config.get("weak_external_only_penalty", 0.0))
    if sources == {"llm_candidate"}:
        generic_penalty += float(config.get("weak_llm_only_penalty", 0.0))
    weak_penalty = float(config.get("weak_mlm_only_penalty", 0.0)) if only_weak_mlm else 0.0
    source_agreement = math.log1p(source_count) / math.log(8.0)
    source_bonus = (
        float(config.get("corpus_ngram_weight", 0.0)) * _source_feature(prediction, "corpus_ngram")
        + float(config.get("expanded_hint_resource_weight", 0.0))
        * _source_feature(prediction, "expanded_hint_resource")
        + float(config.get("expanded_hint_mlm_weight", 0.0))
        * max(
            _source_feature(prediction, "expanded_hint_mlm"),
            _source_feature(prediction, "expanded_hint_mlm_preposition"),
            _source_feature(prediction, "expanded_hint_mlm_nominal"),
            _source_feature(prediction, "expanded_hint_mlm_verbal"),
        )
        + float(config.get("mlm_preposition_weight", 0.0))
        * _source_feature(prediction, "masked_lm_preposition")
        + float(config.get("mlm_nominal_weight", 0.0))
        * _source_feature(prediction, "masked_lm_nominal")
        + float(config.get("mlm_verbal_weight", 0.0))
        * _source_feature(prediction, "masked_lm_verbal")
    )
    llm_evidence_count = float((prediction.component_scores or {}).get("llm_evidence_count", 0.0))
    if "llm_candidate" in sources:
        llm_weight = float(config.get("llm_candidate_weight", 0.0))
        if source_count >= 2 or llm_evidence_count >= 2:
            llm_weight += float(config.get("llm_supported_weight", 0.0))
        source_bonus += llm_weight
    scores = prediction.component_scores or {}
    external_threshold = float(config.get("external_quality_threshold", 0.65))
    external_quality = float(scores.get("external_corpus_quality_max", 0.0))
    external_evidence_count = float(scores.get("external_corpus_evidence_count", 0.0))
    external_allowed = (
        external_quality >= external_threshold
        or covered_hints >= 2
        or external_evidence_count >= 2
        or (source_count >= 2 and "external_corpus_ngram" in sources)
    )
    if external_allowed:
        source_bonus += (
            float(config.get("external_corpus_ngram_weight", 0.0))
            * _source_feature(prediction, "external_corpus_ngram")
            * max(0.5, external_quality)
        )
    return {
        "source_agreement": source_agreement,
        "hint_coverage": hint_coverage,
        "source_bonus": source_bonus,
        "generic_penalty": generic_penalty,
        "weak_mlm_only_penalty": weak_penalty,
        "covered_hints": float(covered_hints),
        "source_count_clean": float(source_count),
    }


def _minmax_values(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    min_value = min(values.values())
    max_value = max(values.values())
    if max_value == min_value:
        return {key: 0.0 for key in values}
    return {key: (value - min_value) / (max_value - min_value) for key, value in values.items()}


def shortlist_scores(
    predictions: list[Prediction],
    weights: dict[str, float] | None = None,
    tuning: dict[str, float] | None = None,
) -> dict[str, float]:
    weights = weights or SHORTLIST_SCORE_WEIGHTS
    tuning = tuning or DEFAULT_SHORTLIST_TUNING
    normalized_components = {}
    for component in weights:
        values = {
            prediction.candidate: _prediction_score_value(prediction, component)
            for prediction in predictions
        }
        normalized_components[component] = _minmax_values(values)

    scores = {}
    for prediction in predictions:
        extra = shortlist_extra_features(prediction, tuning)
        scores[prediction.candidate] = sum(
            weight * normalized_components[component].get(prediction.candidate, 0.0)
            for component, weight in weights.items()
        ) + (
            float(tuning.get("source_agreement_weight", 0.0)) * extra["source_agreement"]
            + float(tuning.get("hint_coverage_weight", 0.0)) * extra["hint_coverage"]
            + extra["source_bonus"]
            - extra["generic_penalty"]
            - extra["weak_mlm_only_penalty"]
        )
    return scores


def _rank_by_shortlist_score(
    predictions: list[Prediction],
    tuning: dict[str, float] | None = None,
) -> list[Prediction]:
    scores = shortlist_scores(predictions, tuning=tuning)
    return sorted(predictions, key=lambda item: (-scores.get(item.candidate, 0.0), item.candidate))


def build_score_shortlist(
    predictions: list[Prediction],
    final_k: int,
    shortlist_k: int,
    mlm_k: int,
    new_source_k: int = 0,
    external_corpus_k: int = 0,
    source_agreement_k: int = 0,
    tuning: dict[str, float] | None = None,
) -> list[Prediction]:
    selected = []
    selected_names = set()

    for prediction in predictions[:final_k]:
        if prediction.candidate not in selected_names:
            selected.append(prediction)
            selected_names.add(prediction.candidate)

    added_from_shortlist = 0
    for prediction in _rank_by_shortlist_score(predictions, tuning=tuning):
        if added_from_shortlist >= shortlist_k:
            break
        if prediction.candidate in selected_names:
            continue
        selected.append(prediction)
        selected_names.add(prediction.candidate)
        added_from_shortlist += 1

    added_from_mlm = 0
    mlm_candidates = sorted(
        [prediction for prediction in predictions if _is_mlm_prediction(prediction)],
        key=_mlm_sort_key,
        reverse=True,
    )
    for prediction in mlm_candidates:
        if added_from_mlm >= mlm_k:
            break
        if prediction.candidate in selected_names:
            continue
        selected.append(prediction)
        selected_names.add(prediction.candidate)
        added_from_mlm += 1

    if new_source_k > 0:
        added_from_new_sources = 0
        scores = shortlist_scores(predictions, tuning=tuning)
        new_source_candidates = sorted(
            [
                prediction
                for prediction in predictions
                if NEW_SOURCE_NAMES.intersection(_clean_sources(prediction))
            ],
            key=lambda item: (-scores.get(item.candidate, 0.0), item.candidate),
        )
        for prediction in new_source_candidates:
            if added_from_new_sources >= new_source_k:
                break
            if prediction.candidate in selected_names:
                continue
            selected.append(prediction)
            selected_names.add(prediction.candidate)
            added_from_new_sources += 1

    if external_corpus_k > 0:
        added_from_external = 0
        scores = shortlist_scores(predictions, tuning=tuning)
        external_candidates = sorted(
            [
                prediction
                for prediction in predictions
                if _is_supported_external_prediction(prediction, tuning)
            ],
            key=lambda item: (
                -float((item.component_scores or {}).get("external_corpus_quality_max", 0.0)),
                -float((item.component_scores or {}).get("external_corpus_evidence_count", 0.0)),
                -scores.get(item.candidate, 0.0),
                item.candidate,
            ),
        )
        for prediction in external_candidates:
            if added_from_external >= external_corpus_k:
                break
            if prediction.candidate in selected_names:
                continue
            selected.append(prediction)
            selected_names.add(prediction.candidate)
            added_from_external += 1

    if source_agreement_k > 0:
        added_from_agreement = 0
        agreement_candidates = sorted(
            predictions,
            key=lambda item: (
                -shortlist_extra_features(item, tuning)["source_agreement"],
                -shortlist_extra_features(item, tuning)["hint_coverage"],
                item.candidate,
            ),
        )
        for prediction in agreement_candidates:
            if added_from_agreement >= source_agreement_k:
                break
            if prediction.candidate in selected_names:
                continue
            selected.append(prediction)
            selected_names.add(prediction.candidate)
            added_from_agreement += 1

    return selected


def evaluate(
    solver: SymbolicGhigliottinaSolver,
    examples: list[GhigliottinaExample],
    top_k: int = 10,
) -> dict[str, float]:
    top1 = 0
    top5 = 0
    top10 = 0
    reciprocal_rank_sum = 0.0
    candidate_recall = 0
    recall50 = 0
    recall100 = 0
    recall200 = 0
    avg_candidates = 0.0
    ranks = []
    mlm_exclusive_gold = 0
    mlm_gold = 0
    mlm_gold_ranks = []

    for example in examples:
        predictions = solver.rank(example.hints)
        ranked = [prediction.candidate for prediction in predictions]
        prediction_by_candidate = {prediction.candidate: prediction for prediction in predictions}
        avg_candidates += len(ranked)
        gold = example.normalized_solution
        if gold in ranked:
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
            gold_prediction = prediction_by_candidate[gold]
            if _is_mlm_prediction(gold_prediction):
                mlm_gold += 1
                mlm_gold_ranks.append(rank)
                if len(gold_prediction.sources) == 1 or all(
                    "masked_lm" in source or _is_helper_source(source)
                    for source in gold_prediction.sources
                ):
                    mlm_exclusive_gold += 1

    total = len(examples)
    sorted_ranks = sorted(ranks)
    mean_rank = sum(ranks) / len(ranks) if ranks else 0.0
    median_rank = (
        sorted_ranks[len(sorted_ranks) // 2]
        if sorted_ranks and len(sorted_ranks) % 2 == 1
        else (
            (sorted_ranks[len(sorted_ranks) // 2 - 1] + sorted_ranks[len(sorted_ranks) // 2]) / 2
            if sorted_ranks
            else 0.0
        )
    )
    mlm_mean_rank = sum(mlm_gold_ranks) / len(mlm_gold_ranks) if mlm_gold_ranks else 0.0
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
        "gold_mean_rank": mean_rank,
        "gold_median_rank": float(median_rank),
        "mlm_gold_count": float(mlm_gold),
        "mlm_exclusive_gold_count": float(mlm_exclusive_gold),
        "mlm_gold_mean_rank": mlm_mean_rank,
    }


def evaluate_shortlists(
    solver: SymbolicGhigliottinaSolver,
    examples: list[GhigliottinaExample],
    system: str,
    split: str,
) -> list[dict[str, str | float]]:
    rows = []
    accumulators = {
        name: {
            "strategy_family": "legacy",
            "shortlist_hits": 0,
            "size_sum": 0,
            "mlm_gold_hits": 0,
            "mlm_exclusive_gold_hits": 0,
            "gold_in_candidates_but_not_shortlist": 0,
            "missing_ranks": [],
        }
        for name in SHORTLIST_STRATEGIES
    }
    for name in SHORTLIST_SCORE_STRATEGIES:
        accumulators[name] = {
            "strategy_family": "shortlist_score",
            "shortlist_hits": 0,
            "size_sum": 0,
            "mlm_gold_hits": 0,
            "mlm_exclusive_gold_hits": 0,
            "gold_in_candidates_but_not_shortlist": 0,
            "missing_ranks": [],
        }

    final_top1 = 0
    final_top5 = 0
    final_top10 = 0

    for example in examples:
        predictions = solver.rank(example.hints)
        ranked = [prediction.candidate for prediction in predictions]
        prediction_by_candidate = {prediction.candidate: prediction for prediction in predictions}
        gold = example.normalized_solution
        gold_in_candidates = gold in ranked
        gold_rank = ranked.index(gold) + 1 if gold_in_candidates else None
        if gold_rank == 1:
            final_top1 += 1
        if gold_rank is not None and gold_rank <= 5:
            final_top5 += 1
        if gold_rank is not None and gold_rank <= 10:
            final_top10 += 1
        gold_prediction = prediction_by_candidate.get(gold)
        gold_from_mlm = bool(gold_prediction and _is_mlm_prediction(gold_prediction))
        gold_exclusive_mlm = bool(
            gold_prediction
            and _is_mlm_prediction(gold_prediction)
            and all(
                "masked_lm" in source or _is_helper_source(source)
                for source in gold_prediction.sources
            )
        )

        for name, config in SHORTLIST_STRATEGIES.items():
            shortlist = build_shortlist(predictions, **config)
            shortlist_names = {prediction.candidate for prediction in shortlist}
            hit = gold in shortlist_names
            acc = accumulators[name]
            acc["size_sum"] += len(shortlist)
            if hit:
                acc["shortlist_hits"] += 1
                if gold_from_mlm:
                    acc["mlm_gold_hits"] += 1
                if gold_exclusive_mlm:
                    acc["mlm_exclusive_gold_hits"] += 1
            elif gold_in_candidates:
                acc["gold_in_candidates_but_not_shortlist"] += 1
                acc["missing_ranks"].append(float(gold_rank))

        for name, config in SHORTLIST_SCORE_STRATEGIES.items():
            shortlist = build_score_shortlist(predictions, **config)
            shortlist_names = {prediction.candidate for prediction in shortlist}
            hit = gold in shortlist_names
            acc = accumulators[name]
            acc["size_sum"] += len(shortlist)
            if hit:
                acc["shortlist_hits"] += 1
                if gold_from_mlm:
                    acc["mlm_gold_hits"] += 1
                if gold_exclusive_mlm:
                    acc["mlm_exclusive_gold_hits"] += 1
            elif gold_in_candidates:
                acc["gold_in_candidates_but_not_shortlist"] += 1
                acc["missing_ranks"].append(float(gold_rank))

    total = len(examples)
    for name, acc in accumulators.items():
        missing_ranks = acc["missing_ranks"]
        rows.append(
            {
                "system": system,
                "split": split,
                "strategy": name,
                "strategy_family": acc["strategy_family"],
                "shortlist_recall": acc["shortlist_hits"] / total,
                "avg_shortlist_size": acc["size_sum"] / total,
                "gold_in_shortlist": float(acc["shortlist_hits"]),
                "mlm_gold_in_shortlist": float(acc["mlm_gold_hits"]),
                "mlm_exclusive_gold_in_shortlist": float(acc["mlm_exclusive_gold_hits"]),
                "gold_in_candidates_but_not_shortlist": float(
                    acc["gold_in_candidates_but_not_shortlist"]
                ),
                "gold_rank_if_not_shortlist_mean": (
                    sum(missing_ranks) / len(missing_ranks) if missing_ranks else 0.0
                ),
                "final_top1": final_top1 / total,
                "final_top5": final_top5 / total,
                "final_top10": final_top10 / total,
            }
        )
    return rows


def _numeric_score(prediction: Prediction | None, key: str) -> float:
    value = _score(prediction, key)
    if value == "":
        return 0.0
    return float(value)


def _component(prediction: Prediction, family: str) -> float:
    scores = prediction.component_scores or {}
    if family == "symbolic":
        return float(scores.get("symbolic_norm", scores.get("symbolic_raw", scores.get("symbolic", 0.0))))
    if family == "embedding":
        return float(scores.get("embedding_norm", 0.0))
    if family == "mlm":
        return float(scores.get("mlm_norm", scores.get("mlm_boost", 0.0)))
    if family == "coverage":
        return float(scores.get("coverage", 0.0))
    return 0.0


def _minmax_prediction_component(
    predictions: list[Prediction],
    family: str,
) -> dict[str, float]:
    raw = {prediction.candidate: _component(prediction, family) for prediction in predictions}
    if not raw:
        return {}
    min_value = min(raw.values())
    max_value = max(raw.values())
    if max_value == min_value:
        return {candidate: 0.0 for candidate in raw}
    return {
        candidate: (value - min_value) / (max_value - min_value)
        for candidate, value in raw.items()
    }


def _rank_with_ablation(predictions: list[Prediction], components: tuple[str, ...]) -> list[Prediction]:
    normalized_by_component = {
        component: _minmax_prediction_component(predictions, component)
        for component in components
    }

    def ablation_score(prediction: Prediction) -> float:
        return sum(
            normalized_by_component[component].get(prediction.candidate, 0.0)
            for component in components
        )

    return sorted(predictions, key=lambda item: (-ablation_score(item), item.candidate))


def _metric_row_from_predictions(
    predictions_by_example: list[tuple[GhigliottinaExample, list[Prediction]]],
    system: str,
    split: str,
    variant: str,
) -> dict[str, str | float]:
    top1 = top5 = top10 = recall50 = recall100 = recall200 = candidate_recall = 0
    reciprocal_rank_sum = 0.0
    avg_candidates = 0.0
    for example, predictions in predictions_by_example:
        ranked = [prediction.candidate for prediction in predictions]
        avg_candidates += len(ranked)
        gold = example.normalized_solution
        if gold not in ranked:
            continue
        candidate_recall += 1
        rank = ranked.index(gold) + 1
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
    total = len(predictions_by_example)
    return {
        "system": system,
        "split": split,
        "variant": variant,
        "examples": float(total),
        "top1": top1 / total,
        "top5": top5 / total,
        "top10": top10 / total,
        "mrr_at_10": reciprocal_rank_sum / total,
        "recall_at_50": recall50 / total,
        "recall_at_100": recall100 / total,
        "recall_at_200": recall200 / total,
        "candidate_recall": candidate_recall / total,
        "avg_candidates": avg_candidates / total,
    }


def build_ablation_rows(
    solver: SymbolicGhigliottinaSolver,
    examples: list[GhigliottinaExample],
    system: str,
    split: str,
) -> list[dict[str, str | float]]:
    base_predictions = [(example, solver.rank(example.hints)) for example in examples]
    rows = [
        _metric_row_from_predictions(base_predictions, system, split, "current_final_score")
    ]
    for variant, components in ABLATION_CONFIGS.items():
        ablated = [
            (example, _rank_with_ablation(predictions, components))
            for example, predictions in base_predictions
        ]
        rows.append(_metric_row_from_predictions(ablated, system, split, variant))
    return rows


def build_candidate_audit_rows(
    solver: SymbolicGhigliottinaSolver,
    examples: list[GhigliottinaExample],
    system: str,
    split: str,
    top_n: int = 500,
) -> list[dict[str, str | int | bool | float]]:
    rows = []
    for example in examples:
        predictions = solver.rank(example.hints)
        per_example_shortlist_scores = shortlist_scores(predictions)
        gold = example.normalized_solution
        for rank, prediction in enumerate(predictions[:top_n], start=1):
            row = {
                "system": system,
                "split": split,
                "example_id": example.id,
                "hints": " | ".join(example.hints),
                "gold": example.solution,
                "candidate": prediction.candidate,
                "rank": rank,
                "final_score": prediction.score,
                "shortlist_score": per_example_shortlist_scores.get(prediction.candidate, 0.0),
                "is_gold": prediction.candidate == gold,
                "sources": _sources(prediction),
                "evidence": " | ".join(
                    f"{hint}: {'; '.join(items[:2])}"
                    for hint, items in (prediction.evidence or {}).items()
                ),
                "source_count": len(prediction.sources),
                "symbolic_score": _numeric_score(prediction, "symbolic_raw")
                or _numeric_score(prediction, "symbolic"),
                "coverage_score": _numeric_score(prediction, "coverage"),
                "embedding_score": _numeric_score(prediction, "embedding_norm"),
                "embedding_raw": _numeric_score(prediction, "embedding_raw"),
                "mlm_score": _numeric_score(prediction, "mlm_score"),
                "mlm_coverage": _numeric_score(prediction, "mlm_coverage"),
                "mlm_pattern_count": _numeric_score(prediction, "mlm_pattern_count"),
                "mlm_boost": _numeric_score(prediction, "mlm_boost"),
                "compound_score": _numeric_score(prediction, "compound_score"),
                "morph_variant_score": _numeric_score(prediction, "morph_variant_score"),
                "train_desc_phrase_score": _numeric_score(prediction, "train_desc_phrase_score"),
                "pattern_resource_score": _numeric_score(prediction, "pattern_resource_score"),
            }
            rows.append(row)
    return rows


def build_gold_vs_mistakes_rows(
    solver: SymbolicGhigliottinaSolver,
    examples: list[GhigliottinaExample],
    system: str,
    split: str,
) -> list[dict[str, str | int | bool | float]]:
    rows = []
    for example in examples:
        predictions = solver.rank(example.hints)
        ranked = [prediction.candidate for prediction in predictions]
        gold = example.normalized_solution
        if gold not in ranked:
            continue
        gold_rank = ranked.index(gold) + 1
        if gold_rank <= 10:
            continue
        gold_prediction = predictions[gold_rank - 1]
        top_mistakes = [
            prediction for prediction in predictions[:5] if prediction.candidate != gold
        ]
        top1 = top_mistakes[0] if top_mistakes else None
        for role, prediction in [("gold", gold_prediction)] + [
            (f"top{i}", item) for i, item in enumerate(top_mistakes, start=1)
        ]:
            row = {
                "system": system,
                "split": split,
                "example_id": example.id,
                "hints": " | ".join(example.hints),
                "gold": example.solution,
                "gold_rank": gold_rank,
                "case_type": "gold_rank_gt_100" if gold_rank > 100 else "gold_rank_11_to_100",
                "candidate_role": role,
                "candidate": prediction.candidate,
                "candidate_rank": ranked.index(prediction.candidate) + 1,
                "is_gold": prediction.candidate == gold,
                "sources": _sources(prediction),
                "final_score": prediction.score,
            }
            for key in AUDIT_SCORE_KEYS:
                row[key] = _numeric_score(prediction, key)
            if top1 is not None:
                row["delta_gold_minus_top1_final"] = gold_prediction.score - top1.score
                for key in AUDIT_SCORE_KEYS:
                    row[f"delta_gold_minus_top1_{key}"] = (
                        _numeric_score(gold_prediction, key) - _numeric_score(top1, key)
                    )
            rows.append(row)
    return rows


def build_source_analysis_rows(
    solver: SymbolicGhigliottinaSolver,
    examples: list[GhigliottinaExample],
    system: str,
    split: str,
) -> list[dict[str, str | float]]:
    source_stats = defaultdict(
        lambda: {
            "candidate_count": 0,
            "gold_count": 0,
            "exclusive_gold_count": 0,
            "gold_ranks": [],
            "top1_count": 0,
            "wrong_top1_count": 0,
        }
    )
    for example in examples:
        predictions = solver.rank(example.hints)
        ranked = [prediction.candidate for prediction in predictions]
        gold = example.normalized_solution
        gold_prediction = None
        gold_rank = None
        if gold in ranked:
            gold_rank = ranked.index(gold) + 1
            gold_prediction = predictions[gold_rank - 1]

        for prediction in predictions:
            for source in prediction.sources or ("unknown",):
                if _is_helper_source(source):
                    continue
                source_stats[source]["candidate_count"] += 1

        if gold_prediction is not None:
            clean_sources = [
                source
                for source in gold_prediction.sources
                if not _is_helper_source(source)
            ] or ["unknown"]
            for source in clean_sources:
                source_stats[source]["gold_count"] += 1
                source_stats[source]["gold_ranks"].append(float(gold_rank))
            if len(clean_sources) == 1:
                source_stats[clean_sources[0]]["exclusive_gold_count"] += 1

        if predictions:
            top1 = predictions[0]
            for source in top1.sources or ("unknown",):
                if _is_helper_source(source):
                    continue
                source_stats[source]["top1_count"] += 1
                if top1.candidate != gold:
                    source_stats[source]["wrong_top1_count"] += 1

    rows = []
    for source, stats in sorted(source_stats.items()):
        gold_ranks = stats["gold_ranks"]
        rows.append(
            {
                "system": system,
                "split": split,
                "source": source,
                "candidate_count": float(stats["candidate_count"]),
                "gold_count": float(stats["gold_count"]),
                "exclusive_gold_count": float(stats["exclusive_gold_count"]),
                "gold_mean_rank": sum(gold_ranks) / len(gold_ranks) if gold_ranks else 0.0,
                "top1_count": float(stats["top1_count"]),
                "wrong_top1_count": float(stats["wrong_top1_count"]),
            }
        )
    return rows


def build_score_stats_rows(
    solver: SymbolicGhigliottinaSolver,
    examples: list[GhigliottinaExample],
    system: str,
    split: str,
    top_n: int = 500,
) -> list[dict[str, str | float]]:
    values_by_key = defaultdict(list)
    for example in examples:
        for prediction in solver.rank(example.hints)[:top_n]:
            values_by_key["final_score"].append(float(prediction.score))
            for key in AUDIT_SCORE_KEYS:
                values_by_key[key].append(_numeric_score(prediction, key))

    rows = []
    for key, values in sorted(values_by_key.items()):
        if not values:
            continue
        rows.append(
            {
                "system": system,
                "split": split,
                "component": key,
                "count": float(len(values)),
                "min": min(values),
                "max": max(values),
                "mean": mean(values),
                "median": median(values),
                "std": pstdev(values) if len(values) > 1 else 0.0,
            }
        )
    return rows


def _source_contains_gold(expressions: list[Expression], gold: str, source: str) -> bool:
    return any(expression.source == source and gold in expression.tokens for expression in expressions)


def _source_gold_hint_links(
    expressions: list[Expression],
    gold: str,
    source: str,
    hint_tokens: set[str],
) -> int:
    return sum(
        1
        for expression in expressions
        if expression.source == source
        and gold in expression.tokens
        and bool(hint_tokens.intersection(expression.tokens))
    )


def _gold_in_train_descriptions(train_examples: list[GhigliottinaExample], gold: str) -> bool:
    return any(gold in tokenize(example.description) for example in train_examples)


def _gold_has_morph_variant_link(
    expressions: list[Expression],
    gold: str,
    hint_tokens: set[str],
) -> bool:
    variants = _morph_variants(gold)
    variants.discard(gold)
    if not variants:
        return False
    return any(
        variants.intersection(expression.tokens) and hint_tokens.intersection(expression.tokens)
        for expression in expressions
    )


def _estimate_related_hint_link(
    expressions: list[Expression],
    gold: str,
    hint_tokens: set[str],
) -> bool:
    # Conservative proxy: the gold appears in resources, but never in the same expression as a hint.
    gold_expressions = [expression for expression in expressions if gold in expression.tokens]
    return bool(gold_expressions) and not any(
        hint_tokens.intersection(expression.tokens) for expression in gold_expressions
    )


def _classify_missing_reason(
    gold_in_any_resource: bool,
    linked_resource_count: int,
    gold_has_morph_variant_match: bool,
    gold_has_synonym_or_related_hint: bool,
    mlm_raw_found: bool,
    mlm_accepted_found: bool,
    removed_by_limit: bool,
    gold: str,
) -> str:
    if removed_by_limit:
        return "gold_forse_generata_da_mlm_ma_tagliata_dal_limite"
    if mlm_raw_found and not mlm_accepted_found:
        return "gold_generata_da_mlm_raw_ma_filtrata"
    if not gold_in_any_resource and not mlm_raw_found:
        if gold[:1].isupper():
            return "gold_rara_nome_proprio_titolo_o_non_coperta"
        return "gold_assente_da_tutte_le_risorse"
    if gold_has_morph_variant_match:
        return "collegabile_solo_tramite_variante_morfologica_non_gestita"
    if gold_in_any_resource and linked_resource_count == 0:
        if gold_has_synonym_or_related_hint:
            return "collegabile_solo_tramite_sinonimi_o_associazioni_indirette"
        return "gold_presente_nelle_risorse_ma_non_collegata_agli_indizi"
    if gold_in_any_resource and linked_resource_count > 0:
        return "gold_presente_e_collegabile_ma_non_estratta_dalle_regole_attuali"
    return "richiede_conoscenza_esterna_corpus_o_llm"


def build_candidate_recall_miss_rows(
    solver: SymbolicGhigliottinaSolver,
    examples: list[GhigliottinaExample],
    train_examples: list[GhigliottinaExample],
    expressions: list[Expression],
    system: str,
    split: str,
) -> list[dict[str, str | int | bool | float]]:
    rows = []
    lexical_sources = ("polirematiche", "proverbi", "demauro")
    for example in examples:
        predictions = solver.rank(example.hints)
        ranked = {prediction.candidate for prediction in predictions}
        gold = example.normalized_solution
        if gold in ranked:
            continue

        hint_tokens = {token for hint in example.hints for token in tokenize(hint)}
        gold_in_sources = {
            source: _source_contains_gold(expressions, gold, source)
            for source in lexical_sources
        }
        link_counts = {
            source: _source_gold_hint_links(expressions, gold, source, hint_tokens)
            for source in lexical_sources
        }
        linked_resource_count = sum(link_counts.values())
        mlm_diag = {}
        mlm_generator = getattr(solver, "mlm_generator", None)
        if mlm_generator is not None:
            mlm_diag = mlm_generator.diagnose_candidate(example.hints, gold)
        mlm_raw_found = bool(mlm_diag.get("raw_found", False))
        mlm_accepted_found = bool(mlm_diag.get("accepted_found", False))
        removed_by_limit = bool(mlm_accepted_found and gold not in ranked)
        gold_in_any_lexical = any(gold_in_sources.values())
        gold_has_morph_variant_match = _gold_has_morph_variant_link(expressions, gold, hint_tokens)
        gold_has_related_hint = _estimate_related_hint_link(expressions, gold, hint_tokens)

        rows.append(
            {
                "system": system,
                "split": split,
                "example_id": example.id,
                "hints": " | ".join(example.hints),
                "gold": example.solution,
                "gold_normalized": gold,
                "gold_in_train_solutions": gold in getattr(solver, "train_solutions", set()),
                "gold_in_train_descriptions": _gold_in_train_descriptions(train_examples, gold),
                "gold_in_polirematiche": gold_in_sources["polirematiche"],
                "gold_in_proverbi": gold_in_sources["proverbi"],
                "gold_in_demauro": gold_in_sources["demauro"],
                "gold_in_any_lexical_resource": gold_in_any_lexical,
                "gold_lexical_link_count": float(linked_resource_count),
                "gold_generated_by_mlm_raw_before_filtering": mlm_raw_found,
                "gold_generated_by_mlm_after_filtering": mlm_accepted_found,
                "gold_removed_by_candidate_limit": removed_by_limit,
                "gold_mlm_raw_patterns": " | ".join(mlm_diag.get("raw_patterns", ())),
                "gold_mlm_rejected_reasons": " | ".join(mlm_diag.get("rejected_reasons", ())),
                "gold_has_morph_variant_match": gold_has_morph_variant_match,
                "gold_has_synonym_or_related_hint": gold_has_related_hint,
                "possible_missing_reason": _classify_missing_reason(
                    gold_in_any_resource=gold_in_any_lexical,
                    linked_resource_count=linked_resource_count,
                    gold_has_morph_variant_match=gold_has_morph_variant_match,
                    gold_has_synonym_or_related_hint=gold_has_related_hint,
                    mlm_raw_found=mlm_raw_found,
                    mlm_accepted_found=mlm_accepted_found,
                    removed_by_limit=removed_by_limit,
                    gold=example.solution,
                ),
            }
        )
    return rows


def build_candidate_recall_miss_summary(
    miss_rows: list[dict[str, str | int | bool | float]],
    system: str,
    split: str,
    total_examples: int,
) -> list[dict[str, str | float]]:
    total_misses = len(miss_rows)
    summary = [
        {"system": system, "split": split, "metric": "total_examples", "value": float(total_examples)},
        {"system": system, "split": split, "metric": "total_misses", "value": float(total_misses)},
        {
            "system": system,
            "split": split,
            "metric": "miss_gold_present_in_any_resource",
            "value": float(sum(1 for row in miss_rows if row["gold_in_any_lexical_resource"])),
        },
        {
            "system": system,
            "split": split,
            "metric": "miss_gold_absent_from_all_resources",
            "value": float(sum(1 for row in miss_rows if not row["gold_in_any_lexical_resource"])),
        },
        {
            "system": system,
            "split": split,
            "metric": "miss_recoverable_by_morphology_or_related_hints",
            "value": float(
                sum(
                    1
                    for row in miss_rows
                    if row["gold_has_morph_variant_match"] or row["gold_has_synonym_or_related_hint"]
                )
            ),
        },
        {
            "system": system,
            "split": split,
            "metric": "miss_requires_external_corpus_or_llm_estimate",
            "value": float(
                sum(
                    1
                    for row in miss_rows
                    if row["possible_missing_reason"]
                    in {
                        "gold_assente_da_tutte_le_risorse",
                        "richiede_conoscenza_esterna_corpus_o_llm",
                        "gold_rara_nome_proprio_titolo_o_non_coperta",
                    }
                )
            ),
        },
    ]
    reason_counts = defaultdict(int)
    for row in miss_rows:
        reason_counts[str(row["possible_missing_reason"])] += 1
    for reason, count in sorted(reason_counts.items()):
        summary.append(
            {
                "system": system,
                "split": split,
                "metric": f"reason::{reason}",
                "value": float(count),
            }
        )
    return summary


def build_error_rows(
    solver: SymbolicGhigliottinaSolver,
    examples: list[GhigliottinaExample],
    system: str,
    split: str,
    top_k: int = 10,
) -> list[dict[str, str | int | bool]]:
    rows = []
    for example in examples:
        predictions = solver.rank(example.hints)
        ranked = [prediction.candidate for prediction in predictions]
        gold = example.normalized_solution
        gold_in_candidates = gold in ranked
        gold_rank = ranked.index(gold) + 1 if gold_in_candidates else ""
        top_prediction = ranked[0] if ranked else ""
        top_candidates = " | ".join(ranked[:top_k])

        if top_prediction == gold:
            continue

        rows.append(
            {
                "system": system,
                "split": split,
                "example_id": example.id,
                "hints": " | ".join(example.hints),
                "gold": example.solution,
                "pred_top1": top_prediction,
                "gold_rank": gold_rank,
                "top_candidates": top_candidates,
                "reason_if_available": (
                    "gold_not_generated" if not gold_in_candidates else "gold_ranked_below_top1"
                ),
            }
        )
    return rows


def _score(prediction: Prediction | None, key: str) -> str | float:
    if prediction is None:
        return ""
    if key == "score":
        return prediction.score
    if not prediction.component_scores:
        return ""
    return prediction.component_scores.get(key, "")


def _sources(prediction: Prediction | None) -> str:
    if prediction is None:
        return ""
    return " | ".join(prediction.sources)


def _top_candidates(predictions: list[Prediction], top_k: int) -> str:
    return " | ".join(prediction.candidate for prediction in predictions[:top_k])


def _top_candidates_with_scores(predictions: list[Prediction], top_k: int) -> str:
    return " | ".join(
        f"{prediction.candidate}:{prediction.score:.4f}" for prediction in predictions[:top_k]
    )


def _top_candidate_sources(predictions: list[Prediction], top_k: int) -> str:
    items = []
    for prediction in predictions[:top_k]:
        sources = ",".join(prediction.sources) if prediction.sources else "unknown"
        items.append(f"{prediction.candidate}[{sources}]")
    return " | ".join(items)


def build_analysis_rows(
    solver: SymbolicGhigliottinaSolver,
    examples: list[GhigliottinaExample],
    system: str,
    split: str,
    top_k: int = 10,
) -> list[dict[str, str | int | bool | float]]:
    rows = []
    for example in examples:
        predictions = solver.rank(example.hints)
        ranked = [prediction.candidate for prediction in predictions]
        prediction_by_candidate = {prediction.candidate: prediction for prediction in predictions}
        gold = example.normalized_solution
        gold_prediction = prediction_by_candidate.get(gold)
        top_prediction = predictions[0] if predictions else None
        gold_in_candidates = gold in ranked
        gold_rank = ranked.index(gold) + 1 if gold_in_candidates else ""
        per_example_shortlist_scores = shortlist_scores(predictions)

        rows.append(
            {
                "system": system,
                "split": split,
                "example_id": example.id,
                "id": example.id,
                "hints": " | ".join(example.hints),
                "hint1": example.hints[0],
                "hint2": example.hints[1],
                "hint3": example.hints[2],
                "hint4": example.hints[3],
                "hint5": example.hints[4],
                "gold": example.solution,
                "gold_solution": example.solution,
                "pred_top1": top_prediction.candidate if top_prediction else "",
                "top1_prediction": top_prediction.candidate if top_prediction else "",
                "is_top1_correct": bool(top_prediction and top_prediction.candidate == gold),
                "candidate_recall": gold_in_candidates,
                "gold_in_candidates": gold_in_candidates,
                "gold_rank": gold_rank,
                "top50_contains_gold": bool(gold_in_candidates and gold_rank <= 50),
                "top100_contains_gold": bool(gold_in_candidates and gold_rank <= 100),
                "top200_contains_gold": bool(gold_in_candidates and gold_rank <= 200),
                "num_candidates": len(predictions),
                "top5": _top_candidates(predictions, 5),
                "top10": _top_candidates(predictions, 10),
                "top10_candidates": _top_candidates(predictions, top_k),
                "top10_candidates_with_scores": _top_candidates_with_scores(predictions, top_k),
                "top10_candidate_sources": _top_candidate_sources(predictions, top_k),
                "top1_sources": _sources(top_prediction),
                "gold_sources": _sources(gold_prediction),
                "gold_from_masked_lm": bool(
                    gold_prediction and _is_mlm_prediction(gold_prediction)
                ),
                "gold_exclusive_masked_lm": bool(
                    gold_prediction
                    and _is_mlm_prediction(gold_prediction)
                    and all(
                        "masked_lm" in source or _is_helper_source(source)
                        for source in gold_prediction.sources
                    )
                ),
                "top1_final_score": _score(top_prediction, "score"),
                "gold_final_score": _score(gold_prediction, "score"),
                "final_score": _score(top_prediction, "score"),
                "shortlist_score": (
                    per_example_shortlist_scores.get(top_prediction.candidate, 0.0)
                    if top_prediction
                    else ""
                ),
                "top1_symbolic_score": _score(top_prediction, "symbolic"),
                "gold_symbolic_score": _score(gold_prediction, "symbolic"),
                "top1_symbolic_raw": _score(top_prediction, "symbolic_raw"),
                "gold_symbolic_raw": _score(gold_prediction, "symbolic_raw"),
                "top1_symbolic_norm": _score(top_prediction, "symbolic_norm"),
                "gold_symbolic_norm": _score(gold_prediction, "symbolic_norm"),
                "top1_embedding_raw": _score(top_prediction, "embedding_raw"),
                "gold_embedding_raw": _score(gold_prediction, "embedding_raw"),
                "top1_embedding_norm": _score(top_prediction, "embedding_norm"),
                "gold_embedding_norm": _score(gold_prediction, "embedding_norm"),
                "top1_coverage": _score(top_prediction, "coverage"),
                "gold_coverage": _score(gold_prediction, "coverage"),
                "top1_train_solution_bonus": _score(top_prediction, "train_solution_bonus"),
                "gold_train_solution_bonus": _score(gold_prediction, "train_solution_bonus"),
                "top1_mlm_score": _score(top_prediction, "mlm_score"),
                "gold_mlm_score": _score(gold_prediction, "mlm_score"),
                "top1_mlm_coverage": _score(top_prediction, "mlm_coverage"),
                "gold_mlm_coverage": _score(gold_prediction, "mlm_coverage"),
                "top1_mlm_pattern_count": _score(top_prediction, "mlm_pattern_count"),
                "gold_mlm_pattern_count": _score(gold_prediction, "mlm_pattern_count"),
                "top1_mlm_boost": _score(top_prediction, "mlm_boost"),
                "gold_mlm_boost": _score(gold_prediction, "mlm_boost"),
                "top1_mlm_norm": _score(top_prediction, "mlm_norm"),
                "gold_mlm_norm": _score(gold_prediction, "mlm_norm"),
            }
        )
        row = rows[-1]
        for strategy_name, config in SHORTLIST_STRATEGIES.items():
            shortlist = build_shortlist(predictions, **config)
            shortlist_names = {prediction.candidate for prediction in shortlist}
            in_shortlist = gold in shortlist_names
            row[f"{strategy_name}_contains_gold"] = bool(in_shortlist)
            row[f"{strategy_name}_size"] = len(shortlist)
            row[f"{strategy_name}_gold_rank_if_not_shortlist"] = (
                gold_rank if gold_in_candidates and not in_shortlist else ""
            )
        for strategy_name, config in SHORTLIST_SCORE_STRATEGIES.items():
            shortlist = build_score_shortlist(predictions, **config)
            shortlist_names = {prediction.candidate for prediction in shortlist}
            in_shortlist = gold in shortlist_names
            row[f"{strategy_name}_contains_gold"] = bool(in_shortlist)
            row[f"{strategy_name}_size"] = len(shortlist)
            row[f"{strategy_name}_gold_rank_if_not_shortlist"] = (
                gold_rank if gold_in_candidates and not in_shortlist else ""
            )
    return rows


def write_metrics(path: Path, rows: list[dict[str, str | float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def write_error_analysis(path: Path, rows: list[dict[str, str | int | bool]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def write_full_analysis(path: Path, rows: list[dict[str, str | int | bool | float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
