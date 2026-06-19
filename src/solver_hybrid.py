from __future__ import annotations

import math
from dataclasses import dataclass

from candidates import generate_candidates
from candidate_type_features import candidate_type_features
from llm_candidate_generator import LLMCandidateGenerator
from mlm_candidates import MLMCandidateGenerator
from resources import Expression
from scorer_embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingScorer
from scorer_symbolic import score_candidate
from solver import Prediction


@dataclass(frozen=True)
class HybridWeights:
    symbolic: float = 0.60
    embedding: float = 0.25
    coverage: float = 0.15


def _minmax(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    min_value = min(values.values())
    max_value = max(values.values())
    if max_value == min_value:
        return {key: 0.0 for key in values}
    return {key: (value - min_value) / (max_value - min_value) for key, value in values.items()}


def _source_family(source: str) -> str | None:
    if ":" in source:
        return None
    if source in {"pattern_resource", "demauro", "demauro_poli", "polirematica", "polirematiche", "proverbi"}:
        return "lexical_strong"
    if source in {"corpus_ngram"}:
        return "corpus_internal"
    if source in {"external_corpus_ngram"}:
        return "corpus_external"
    if source == "masked_lm" or source.startswith("masked_lm") or source.startswith("expanded_hint_mlm"):
        return "mlm"
    if source in {"hint_expansion", "expanded_hint_resource"}:
        return "hint_expansion"
    if source == "train_solution":
        return "train"
    if source in {"compound", "morph_variant", "train_desc_phrase"}:
        return "morphology"
    if source:
        return "lexical_other"
    return None


def _source_families(sources: tuple[str, ...]) -> set[str]:
    return {family for source in sources if (family := _source_family(source))}


def _hint_sources_from_details(sources: tuple[str, ...], hints: tuple[str, ...]) -> set[str]:
    hint_set = {str(hint) for hint in hints}
    covered: set[str] = set()
    prefixes = (
        "masked_lm_hint:",
        "expanded_hint_mlm_hint:",
        "external_corpus_hint:",
    )
    for source in sources:
        for prefix in prefixes:
            if source.startswith(prefix):
                hint = source[len(prefix):]
                if hint in hint_set:
                    covered.add(hint)
        if source.startswith("expanded_hint:"):
            payload = source[len("expanded_hint:"):]
            original = payload.split("->", 1)[0]
            if original in hint_set:
                covered.add(original)
    return covered


def _evidence_feature_values(
    *,
    hints: tuple[str, ...],
    sources: tuple[str, ...],
    matched_evidence: dict[str, list[str]],
    features: dict,
    train_solution_bonus: float,
) -> dict[str, float]:
    source_count = float(len(sources))
    families = _source_families(sources)
    source_family_count = float(len(families))
    covered_hints = set(matched_evidence)
    covered_hints.update(_hint_sources_from_details(sources, hints))
    external_hint_count = float(features.get("external_corpus_hint_count", 0.0))
    mlm_coverage = float(features.get("mlm_coverage", 0.0))
    covered_hint_count = max(float(len(covered_hints)), external_hint_count, min(mlm_coverage, float(len(hints))))
    hint_norm = min(1.0, covered_hint_count / max(float(len(hints)), 1.0))
    family_norm = min(1.0, source_family_count / 4.0)

    independent_agreement = math.sqrt(max(hint_norm, 0.0) * max(family_norm, 0.0))
    if covered_hint_count >= 3 and source_family_count >= 2:
        independent_agreement = min(1.0, independent_agreement + 0.10)
    if "mlm" in families and source_family_count == 1:
        independent_agreement *= 0.55
    if source_count >= 8 and covered_hint_count <= 1:
        independent_agreement *= 0.70

    family_weights = {
        "lexical_strong": 1.00,
        "corpus_external": 0.85,
        "corpus_internal": 0.75,
        "lexical_other": 0.65,
        "morphology": 0.55,
        "mlm": 0.45,
        "hint_expansion": 0.40,
        "train": 0.25,
    }
    family_signal = sum(family_weights.get(family, 0.30) for family in families)
    family_quality = min(1.0, family_signal / 2.60)
    external_quality = max(
        float(features.get("external_corpus_quality_mean", 0.0)),
        float(features.get("external_corpus_quality_max", 0.0)) * 0.80,
    )
    evidence_count = sum(len(items) for items in matched_evidence.values())
    evidence_density = min(1.0, math.log1p(evidence_count) / math.log1p(8.0))
    evidence_quality = (
        0.45 * family_quality
        + 0.25 * hint_norm
        + 0.20 * evidence_density
        + 0.10 * min(1.0, external_quality)
    )
    if "mlm" in families and source_family_count == 1 and covered_hint_count <= 1:
        evidence_quality *= 0.70
    if "train" in families and source_family_count == 1:
        evidence_quality *= 0.65

    mlm_pattern_count = float(features.get("mlm_pattern_count", 0.0))
    source_redundancy = 0.0
    if source_count >= 5:
        denominator = max(1.0, 2.0 * source_family_count + covered_hint_count)
        source_redundancy = min(1.0, max(0.0, (source_count - denominator) / 10.0))
    mlm_redundancy = 0.0
    if mlm_pattern_count >= 4 and covered_hint_count <= 2:
        mlm_redundancy = min(1.0, math.log1p(mlm_pattern_count - 3.0) / math.log1p(12.0))
    train_unsupported = 1.0 if train_solution_bonus > 0 and independent_agreement < 0.30 else 0.0
    redundancy_penalty = min(
        1.0,
        0.45 * source_redundancy
        + 0.40 * mlm_redundancy
        + 0.15 * train_unsupported,
    )

    return {
        "source_agreement_independent": independent_agreement,
        "evidence_quality_score": min(1.0, evidence_quality),
        "redundancy_penalty": redundancy_penalty,
        "covered_hints_distinct": covered_hint_count,
        "source_families_distinct": source_family_count,
        "evidence_count_scored": float(evidence_count),
    }


class HybridGhigliottinaSolver:
    def __init__(
        self,
        expressions: list[Expression],
        token_index: dict[str, list[int]],
        train_solutions: set[str],
        word_vocabulary: set[str] | None = None,
        mlm_generator: MLMCandidateGenerator | None = None,
        mlm_score_weight: float = 2.0,
        mlm_coverage_weight: float = 2.0,
        mlm_pattern_weight: float = 1.5,
        mlm_max_boost: float = 6.0,
        use_hint_expansion: bool = False,
        use_hint_seed_misses: bool = False,
        corpus_ngram_index: dict[str, list[str]] | None = None,
        external_corpus_index=None,
        external_corpus_max_results_per_hint: int = 100,
        external_corpus_max_candidates_per_example: int = 300,
        llm_generator: LLMCandidateGenerator | None = None,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        weights: HybridWeights | None = None,
        embedding_per_hint_weight: float = 0.0,
    ) -> None:
        self.expressions = expressions
        self.token_index = token_index
        self.train_solutions = train_solutions
        self.word_vocabulary = word_vocabulary or set()
        self.mlm_generator = mlm_generator
        self.mlm_score_weight = mlm_score_weight
        self.mlm_coverage_weight = mlm_coverage_weight
        self.mlm_pattern_weight = mlm_pattern_weight
        self.mlm_max_boost = mlm_max_boost
        self.use_hint_expansion = use_hint_expansion
        self.use_hint_seed_misses = use_hint_seed_misses
        self.corpus_ngram_index = corpus_ngram_index
        self.external_corpus_index = external_corpus_index
        self.external_corpus_max_results_per_hint = external_corpus_max_results_per_hint
        self.external_corpus_max_candidates_per_example = external_corpus_max_candidates_per_example
        self.llm_generator = llm_generator
        self.embedding_scorer = EmbeddingScorer(model_name=model_name)
        self.weights = weights or HybridWeights()
        self.embedding_per_hint_weight = max(0.0, min(1.0, embedding_per_hint_weight))

    def predict(self, hints: tuple[str, ...], top_k: int = 10) -> list[Prediction]:
        return self.rank(hints)[:top_k]

    def rank(self, hints: tuple[str, ...]) -> list[Prediction]:
        candidates, candidate_evidence, candidate_sources, candidate_features = generate_candidates(
            hints=hints,
            expressions=self.expressions,
            token_index=self.token_index,
            train_solutions=self.train_solutions,
            word_vocabulary=self.word_vocabulary,
            mlm_generator=self.mlm_generator,
            mlm_score_weight=self.mlm_score_weight,
            mlm_coverage_weight=self.mlm_coverage_weight,
            mlm_pattern_weight=self.mlm_pattern_weight,
            mlm_max_boost=self.mlm_max_boost,
            use_hint_expansion=self.use_hint_expansion,
            use_hint_seed_misses=self.use_hint_seed_misses,
            corpus_ngram_index=self.corpus_ngram_index,
            external_corpus_index=self.external_corpus_index,
            external_corpus_max_results_per_hint=self.external_corpus_max_results_per_hint,
            external_corpus_max_candidates_per_example=self.external_corpus_max_candidates_per_example,
            llm_generator=self.llm_generator,
        )

        symbolic_scores: dict[str, float] = {}
        coverage_scores: dict[str, float] = {}
        evidence_by_candidate: dict[str, dict[str, list[str]]] = {}
        train_solution_bonuses: dict[str, float] = {}
        for candidate in candidates:
            scoring_evidence = [
                item
                for item in candidate_evidence.get(candidate, [])
                if item.source not in {"external_corpus_ngram", "llm_candidate"}
            ]
            symbolic_score, matched = score_candidate(candidate, hints, scoring_evidence)
            coverage = len(matched) / max(len(hints), 1)
            train_solution_bonus = 0.0
            if candidate in self.train_solutions:
                train_solution_bonus = 0.5
                symbolic_score += train_solution_bonus
            symbolic_scores[candidate] = symbolic_score
            train_solution_bonuses[candidate] = train_solution_bonus
            coverage_scores[candidate] = coverage
            evidence_by_candidate[candidate] = matched

        embedding_scores = self.embedding_scorer.score_candidates(hints, candidates)
        per_hint_embedding_scores = self.embedding_scorer.score_candidates_per_hint(hints, candidates)

        normalized_embedding = _minmax(embedding_scores)
        per_hint_embedding_raw = {
            candidate: (
                0.50 * per_hint_embedding_scores.get(candidate, {}).get("embedding_hint_mean", 0.0)
                + 0.30 * per_hint_embedding_scores.get(candidate, {}).get(
                    "embedding_hint_second_worst", 0.0
                )
                + 0.20 * per_hint_embedding_scores.get(candidate, {}).get(
                    "embedding_hint_coverage_pos", 0.0
                )
            )
            for candidate in candidates
        }
        normalized_per_hint_embedding = _minmax(per_hint_embedding_raw)
        mlm_boosts = {
            candidate: candidate_features.get(candidate, {}).get("mlm_boost", 0.0)
            for candidate in candidates
        }
        symbolic_for_norm = symbolic_scores
        normalized_symbolic = _minmax(symbolic_scores)
        normalized_mlm = _minmax(mlm_boosts)

        predictions = []
        for candidate in candidates:
            features = candidate_features.get(candidate, {})
            sources = tuple(sorted(candidate_sources.get(candidate, ())))
            source_count = float(len(sources))
            source_count_saturated = math.log1p(min(source_count, 8.0)) / math.log1p(8.0)
            evidence_features = _evidence_feature_values(
                hints=hints,
                sources=sources,
                matched_evidence=evidence_by_candidate.get(candidate, {}),
                features=features,
                train_solution_bonus=train_solution_bonuses.get(candidate, 0.0),
            )
            final_score = (
                self.weights.symbolic * normalized_symbolic.get(candidate, 0.0)
                + self.weights.embedding
                * (
                    (1.0 - self.embedding_per_hint_weight)
                    * normalized_embedding.get(candidate, 0.0)
                    + self.embedding_per_hint_weight
                    * normalized_per_hint_embedding.get(candidate, 0.0)
                )
                + self.weights.coverage * coverage_scores.get(candidate, 0.0)
                + 0.10 * normalized_mlm.get(candidate, 0.0)
            )
            embedding_hint_features = per_hint_embedding_scores.get(candidate, {})
            type_features = candidate_type_features(candidate)
            predictions.append(
                Prediction(
                    candidate=candidate,
                    score=final_score,
                    evidence=evidence_by_candidate.get(candidate, {}),
                    sources=sources,
                    component_scores={
                        "symbolic_raw": symbolic_scores.get(candidate, 0.0),
                        "symbolic_calibrated": symbolic_for_norm.get(candidate, 0.0),
                        "symbolic_norm": normalized_symbolic.get(candidate, 0.0),
                        "embedding_raw": embedding_scores.get(candidate, 0.0),
                        "embedding_norm": normalized_embedding.get(candidate, 0.0),
                        "embedding_per_hint_raw": per_hint_embedding_raw.get(candidate, 0.0),
                        "embedding_per_hint_norm": normalized_per_hint_embedding.get(candidate, 0.0),
                        "embedding_per_hint_weight": self.embedding_per_hint_weight,
                        "embedding_hint_mean": embedding_hint_features.get("embedding_hint_mean", 0.0),
                        "embedding_hint_max": embedding_hint_features.get("embedding_hint_max", 0.0),
                        "embedding_hint_min": embedding_hint_features.get("embedding_hint_min", 0.0),
                        "embedding_hint_second_worst": embedding_hint_features.get(
                            "embedding_hint_second_worst", 0.0
                        ),
                        "embedding_hint_std": embedding_hint_features.get("embedding_hint_std", 0.0),
                        "embedding_hint_coverage_pos": embedding_hint_features.get(
                            "embedding_hint_coverage_pos", 0.0
                        ),
                        "coverage": coverage_scores.get(candidate, 0.0),
                        "mlm_score": features.get("mlm_score", 0.0),
                        "mlm_coverage": features.get("mlm_coverage", 0.0),
                        "mlm_pattern_count": features.get("mlm_pattern_count", 0.0),
                        "mlm_boost": features.get("mlm_boost", 0.0),
                        "mlm_norm": normalized_mlm.get(candidate, 0.0),
                        "source_count": source_count,
                        "source_count_saturated": source_count_saturated,
                        "generic_heavy_penalty": 0.0,
                        "compound_score": 1.0 if "compound" in sources else 0.0,
                        "morph_variant_score": 1.0 if "morph_variant" in sources else 0.0,
                        "train_desc_phrase_score": 1.0 if "train_desc_phrase" in sources else 0.0,
                        "pattern_resource_score": 1.0 if "pattern_resource" in sources else 0.0,
                        "external_corpus_score": features.get("external_corpus_score", 0.0),
                        "external_corpus_evidence_count": features.get("external_corpus_evidence_count", 0.0),
                        "external_corpus_hint_coverage": features.get("external_corpus_hint_coverage", 0.0),
                        "external_corpus_total_frequency": features.get("external_corpus_total_frequency", 0.0),
                        "external_corpus_max_ngram_frequency": features.get("external_corpus_max_ngram_frequency", 0.0),
                        "external_corpus_quality_mean": features.get("external_corpus_quality_mean", 0.0),
                        "external_corpus_quality_max": features.get("external_corpus_quality_max", 0.0),
                        "llm_candidate_score": features.get("llm_candidate_score", 0.0),
                        "llm_evidence_count": features.get("llm_evidence_count", 0.0),
                        "llm_hint_coverage_count": features.get("llm_hint_coverage_count", 0.0),
                        "llm_source_flag": features.get("llm_source_flag", 0.0),
                        "llm_candidate_count": features.get("llm_candidate_count", 0.0),
                        "train_solution_bonus": train_solution_bonuses.get(candidate, 0.0),
                        "baseline_final": final_score,
                        "final": final_score,
                        **type_features,
                        **evidence_features,
                    },
                )
            )

        predictions.sort(key=lambda item: (-item.score, item.candidate))
        return predictions

    def cache_stats(self) -> dict[str, int | str]:
        return {
            "model": self.embedding_scorer.model_name,
            "hits": self.embedding_scorer.cache_hits,
            "misses": self.embedding_scorer.cache_misses,
        }


