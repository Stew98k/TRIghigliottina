from __future__ import annotations

from dataclasses import dataclass

from candidates import generate_candidates
from candidate_type_features import candidate_type_features
from llm_candidate_generator import LLMCandidateGenerator
from mlm_candidates import MLMCandidateGenerator
from resources import Expression
from scorer_symbolic import score_candidate


@dataclass(frozen=True)
class Prediction:
    candidate: str
    score: float
    evidence: dict[str, list[str]]
    sources: tuple[str, ...] = ()
    component_scores: dict[str, float] | None = None


class SymbolicGhigliottinaSolver:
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
        predictions = []
        for candidate in candidates:
            scoring_evidence = [
                item
                for item in candidate_evidence.get(candidate, [])
                if item.source not in {"external_corpus_ngram", "llm_candidate"}
            ]
            symbolic_score, matched = score_candidate(candidate, hints, scoring_evidence)
            train_solution_bonus = 0.0
            if candidate in self.train_solutions:
                train_solution_bonus = 0.5
            features = candidate_features.get(candidate, {})
            mlm_boost = features.get("mlm_boost", 0.0)
            score = symbolic_score + train_solution_bonus + mlm_boost
            sources = tuple(sorted(candidate_sources.get(candidate, ())))
            type_features = candidate_type_features(candidate)
            predictions.append(
                Prediction(
                    candidate=candidate,
                    score=score,
                    evidence=matched,
                    sources=sources,
                    component_scores={
                        "symbolic": symbolic_score,
                        "symbolic_raw": symbolic_score,
                        "coverage": len(matched) / max(len(hints), 1),
                        "train_solution_bonus": train_solution_bonus,
                        "mlm_score": features.get("mlm_score", 0.0),
                        "mlm_coverage": features.get("mlm_coverage", 0.0),
                        "mlm_pattern_count": features.get("mlm_pattern_count", 0.0),
                        "mlm_boost": mlm_boost,
                        "source_count": float(len(sources)),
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
                        "final": score,
                        **type_features,
                    },
                )
            )
        predictions.sort(key=lambda item: (-item.score, item.candidate))
        return predictions

    def explain(self, prediction: Prediction) -> str:
        lines = [f'Soluzione proposta: "{prediction.candidate}".']
        if not prediction.evidence:
            lines.append("Non sono state trovate espressioni esplicite nelle risorse lessicali.")
            return "\n".join(lines)
        lines.append("Collegamenti trovati nelle risorse:")
        for hint, expressions in prediction.evidence.items():
            sample = "; ".join(expressions[:2])
            lines.append(f"- {hint}: {sample}")
        return "\n".join(lines)
