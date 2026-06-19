from __future__ import annotations

from collections import Counter, defaultdict
import math

from corpus_retrieval import (
    external_candidate_weight,
    external_evidence_quality,
    external_expression_to_evidence,
    extract_candidates_from_expression,
    extract_candidates_from_tokens,
    expression_to_evidence,
    is_seed_expression,
    retrieve_expressions_for_hint,
)
from hint_expansion import flatten_expanded_hints
from llm_candidate_generator import LLMCandidateGenerator
from load_data import GhigliottinaExample
from mlm_candidates import MLMCandidateGenerator
from normalize import tokenize
from resources import Expression, STOPWORDS, useful_tokens


PATTERN_PREPOSITIONS = {
    "a",
    "con",
    "d",
    "da",
    "dal",
    "dalla",
    "dalle",
    "de",
    "del",
    "dell",
    "della",
    "delle",
    "dello",
    "di",
    "in",
    "per",
}

SPECIAL_MORPH_VARIANTS = {
    "braccia": {"braccio"},
    "capelli": {"capello"},
    "dita": {"dito"},
    "freni": {"freno"},
    "occhi": {"occhio"},
    "uomini": {"uomo"},
    "uova": {"uovo"},
}


def train_solution_vocabulary(examples: list[GhigliottinaExample]) -> set[str]:
    return {example.normalized_solution for example in examples if example.normalized_solution}


def _is_candidate_token(token: str, hint_tokens: set[str]) -> bool:
    return token not in hint_tokens and token not in STOPWORDS and len(token) > 1 and not token.isdigit()


def _morph_variants(token: str, vocabulary: set[str] | None = None) -> set[str]:
    variants = {token}
    variants.update(SPECIAL_MORPH_VARIANTS.get(token, set()))

    if len(token) >= 4:
        if token.endswith("i"):
            variants.add(token[:-1] + "o")
            variants.add(token[:-1] + "e")
        if token.endswith("e"):
            variants.add(token[:-1] + "a")
            variants.add(token[:-1] + "o")
        if token.endswith("a"):
            variants.add(token[:-1] + "e")
        if token.endswith("o"):
            variants.add(token[:-1] + "i")
            variants.add(token[:-1] + "a")
        if token.endswith("chi"):
            variants.add(token[:-3] + "co")
        if token.endswith("ghi"):
            variants.add(token[:-3] + "go")
        if token.endswith("che"):
            variants.add(token[:-3] + "ca")
        if token.endswith("ghe"):
            variants.add(token[:-3] + "ga")

    if vocabulary:
        variants = {variant for variant in variants if variant == token or variant in vocabulary}
    return variants


def _expand_hint_tokens(hint_tokens: set[str], vocabulary: set[str] | None) -> dict[str, set[str]]:
    expanded: dict[str, set[str]] = {}
    for token in sorted(hint_tokens):
        if token in STOPWORDS:
            continue
        for variant in sorted(_morph_variants(token, vocabulary)):
            expanded.setdefault(variant, set()).add(token)
    return expanded


def _pattern_candidates(expression: Expression, hint_tokens: set[str]) -> set[str]:
    tokens = list(expression.tokens)
    candidates = set()

    for i, token in enumerate(tokens):
        if token not in hint_tokens:
            continue

        # Direct compounds/collocations: "tema caldo", "pacco sorpresa".
        for j in (i - 1, i + 1):
            if 0 <= j < len(tokens) and _is_candidate_token(tokens[j], hint_tokens):
                candidates.add(tokens[j])

        # Prepositional patterns:
        # hint PREP candidate -> "vita in salita", "carta da gioco"
        if i + 2 < len(tokens) and tokens[i + 1] in PATTERN_PREPOSITIONS:
            candidate = tokens[i + 2]
            if _is_candidate_token(candidate, hint_tokens):
                candidates.add(candidate)

        # candidate PREP hint -> "tema di fondo", "collo del piede"
        if i - 2 >= 0 and tokens[i - 1] in PATTERN_PREPOSITIONS:
            candidate = tokens[i - 2]
            if _is_candidate_token(candidate, hint_tokens):
                candidates.add(candidate)

    return candidates


def _add_evidence(evidence: dict[str, list[Expression]], candidate: str, expression: Expression) -> None:
    if len(evidence[candidate]) >= 10:
        return
    if any(item.text == expression.text for item in evidence[candidate]):
        return
    evidence[candidate].append(expression)


def _compound_candidates(
    hint_tokens: set[str],
    base_candidates: list[str],
    vocabulary: set[str],
) -> set[str]:
    compounds = set()
    for hint in hint_tokens:
        if len(hint) < 3:
            continue
        for candidate in base_candidates:
            if len(candidate) < 3 or candidate in hint_tokens:
                continue
            for compound in (f"{hint}{candidate}", f"{candidate}{hint}"):
                if compound in vocabulary and compound not in hint_tokens:
                    compounds.add(compound)
    return compounds


def generate_candidates(
    hints: tuple[str, ...],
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
    max_candidates: int = 1500,
) -> tuple[list[str], dict[str, list[Expression]], dict[str, set[str]], dict[str, dict[str, float]]]:
    candidate_counts: Counter[str] = Counter()
    evidence: dict[str, list[Expression]] = defaultdict(list)
    sources: dict[str, set[str]] = defaultdict(set)
    features: dict[str, dict[str, float]] = defaultdict(dict)

    hint_tokens = {token for hint in hints for token in tokenize(hint)}
    manual_expanded_hint_origins = (
        flatten_expanded_hints(
            hints,
            word_vocabulary,
            include_seed_misses=use_hint_seed_misses,
        )
        if use_hint_expansion
        else {}
    )
    all_lookup_origins = {token: token for token in hint_tokens}
    all_lookup_origins.update(manual_expanded_hint_origins)
    all_hint_tokens = set(all_lookup_origins)

    expanded_hint_tokens = _expand_hint_tokens(hint_tokens, word_vocabulary)
    for expanded_hint, original_hint in manual_expanded_hint_origins.items():
        expanded_hint_tokens.setdefault(expanded_hint, set()).add(original_hint)

    for lookup_token, original_hint_tokens in expanded_hint_tokens.items():
        is_morph_lookup = lookup_token not in hint_tokens
        is_manual_expanded_lookup = lookup_token in manual_expanded_hint_origins
        expression_ids = token_index.get(lookup_token, [])
        for expression_id in expression_ids:
            expression = expressions[expression_id]
            pattern_candidates = _pattern_candidates(expression, {lookup_token})
            for candidate in sorted(pattern_candidates):
                if candidate in all_hint_tokens:
                    continue
                candidate_counts[candidate] += 4
                sources[candidate].add("pattern_resource")
                sources[candidate].add(expression.source)
                if is_morph_lookup:
                    sources[candidate].add("morph_variant")
                if is_manual_expanded_lookup:
                    sources[candidate].add("hint_expansion")
                    if use_hint_seed_misses:
                        sources[candidate].add("hint_expansion_seed")
                    sources[candidate].add("expanded_hint_resource")
                    for original_hint in original_hint_tokens:
                        sources[candidate].add(f"expanded_hint:{original_hint}->{lookup_token}")
                _add_evidence(evidence, candidate, expression)

            for candidate in sorted(useful_tokens(expression)):
                if candidate in all_hint_tokens or candidate in STOPWORDS:
                    continue
                candidate_counts[candidate] += 1
                sources[candidate].add(expression.source)
                if is_morph_lookup:
                    sources[candidate].add("morph_variant")
                if is_manual_expanded_lookup:
                    sources[candidate].add("hint_expansion")
                    if use_hint_seed_misses:
                        sources[candidate].add("hint_expansion_seed")
                    sources[candidate].add("expanded_hint_resource")
                    for original_hint in original_hint_tokens:
                        sources[candidate].add(f"expanded_hint:{original_hint}->{lookup_token}")
                _add_evidence(evidence, candidate, expression)

    if corpus_ngram_index:
        for lookup_token, original_hint in all_lookup_origins.items():
            expressions_for_hint = retrieve_expressions_for_hint(
                lookup_token, corpus_ngram_index, max_results=100
            )
            for expression_text in expressions_for_hint:
                expression = expression_to_evidence(expression_text)
                for candidate in sorted(
                    extract_candidates_from_expression(expression_text, lookup_token)
                ):
                    if candidate in all_hint_tokens:
                        continue
                    candidate_counts[candidate] += 3
                    sources[candidate].add(
                        "corpus_ngram_seed"
                        if is_seed_expression(expression_text)
                        else "corpus_ngram"
                    )
                    if lookup_token != original_hint:
                        sources[candidate].add("hint_expansion")
                        if use_hint_seed_misses:
                            sources[candidate].add("hint_expansion_seed")
                        sources[candidate].add("expanded_hint_resource")
                        sources[candidate].add(f"expanded_hint:{original_hint}->{lookup_token}")
                    _add_evidence(evidence, candidate, expression)

    if external_corpus_index is not None:
        external_stats: dict[str, dict[str, object]] = defaultdict(
            lambda: {
                "evidence_count": 0,
                "hint_set": set(),
                "total_frequency": 0.0,
                "max_frequency": 0.0,
                "evidence": [],
                "corpus_name": getattr(external_corpus_index, "corpus_name", ""),
            }
        )
        external_candidate_scores: Counter[str] = Counter()
        external_candidate_rows: dict[str, list[tuple[str, dict[str, object], set[str]]]] = defaultdict(list)
        for lookup_token, original_hint in all_lookup_origins.items():
            rows = external_corpus_index.retrieve(
                lookup_token,
                max_results=external_corpus_max_results_per_hint,
            )
            for row in rows:
                expression = external_expression_to_evidence(row)
                frequency = float(row.get("frequency", 1.0))
                quality = external_evidence_quality(list(expression.tokens), lookup_token, frequency)
                if quality < 0.45:
                    continue
                candidate_set = extract_candidates_from_tokens(list(expression.tokens), lookup_token)
                for candidate in sorted(candidate_set):
                    if candidate in all_hint_tokens:
                        continue
                    external_candidate_scores[candidate] += external_candidate_weight(frequency) * quality
                    external_candidate_rows[candidate].append((original_hint, row, candidate_set))

        for candidate, _score in external_candidate_scores.most_common(
            external_corpus_max_candidates_per_example
        ):
            rows_for_candidate = external_candidate_rows[candidate]
            for original_hint, row, _candidate_set in rows_for_candidate:
                expression = external_expression_to_evidence(row)
                frequency = float(row.get("frequency", 1.0))
                quality = external_evidence_quality(list(expression.tokens), original_hint, frequency)
                candidate_counts[candidate] += external_candidate_weight(frequency) * quality
                sources[candidate].add("external_corpus_ngram")
                sources[candidate].add(f"external_corpus:{row.get('corpus_name', '')}")
                _add_evidence(evidence, candidate, expression)
                stats = external_stats[candidate]
                stats["evidence_count"] = int(stats["evidence_count"]) + 1
                stats["hint_set"].add(original_hint)
                stats["total_frequency"] = float(stats["total_frequency"]) + frequency
                stats["max_frequency"] = max(float(stats["max_frequency"]), frequency)
                stats["quality_sum"] = float(stats.get("quality_sum", 0.0)) + quality
                stats["max_quality"] = max(float(stats.get("max_quality", 0.0)), quality)
                if len(stats["evidence"]) < 5:
                    stats["evidence"].append(str(row.get("normalized_text", "")))
            stats = external_stats[candidate]
            hint_set = sorted(stats["hint_set"])
            features[candidate]["external_corpus_evidence_count"] = float(stats["evidence_count"])
            features[candidate]["external_corpus_hint_coverage"] = len(hint_set) / max(len(hint_tokens), 1)
            features[candidate]["external_corpus_total_frequency"] = float(stats["total_frequency"])
            features[candidate]["external_corpus_max_ngram_frequency"] = float(stats["max_frequency"])
            features[candidate]["external_corpus_score"] = float(_score)
            features[candidate]["external_corpus_hint_count"] = float(len(hint_set))
            features[candidate]["external_corpus_quality_mean"] = (
                float(stats.get("quality_sum", 0.0)) / max(float(stats["evidence_count"]), 1.0)
            )
            features[candidate]["external_corpus_quality_max"] = float(stats.get("max_quality", 0.0))
            for hint in hint_set:
                sources[candidate].add(f"external_corpus_hint:{hint}")

    for solution in sorted(train_solutions):
        if solution and solution not in hint_tokens:
            candidate_counts[solution] += 1
            sources[solution].add("train_solution")

    if word_vocabulary:
        base_candidates = [
            candidate
            for candidate, _ in candidate_counts.most_common(500)
            if _is_candidate_token(candidate, hint_tokens)
        ]
        for compound in sorted(_compound_candidates(hint_tokens, base_candidates, word_vocabulary)):
            candidate_counts[compound] += 6
            sources[compound].add("compound")

    if mlm_generator:
        mlm_candidates = mlm_generator.generate(hints)
        for candidate, mlm_candidate in sorted(mlm_candidates.items()):
            mlm_score = float(mlm_candidate.score)
            mlm_coverage = float(len(mlm_candidate.covered_hints))
            mlm_pattern_count = float(len(mlm_candidate.patterns))
            mlm_boost = min(
                mlm_max_boost,
                mlm_coverage_weight * mlm_coverage
                + mlm_pattern_weight * math.log1p(mlm_pattern_count)
                + mlm_score_weight * mlm_score,
            )
            candidate_counts[candidate] += max(0.25, mlm_score)
            sources[candidate].add("masked_lm")
            for source in mlm_candidate.sources:
                sources[candidate].add(source)
            for pattern_group in mlm_candidate.pattern_groups:
                sources[candidate].add(f"masked_lm_group:{pattern_group}")
            for hint in mlm_candidate.covered_hints:
                sources[candidate].add(f"masked_lm_hint:{hint}")
            features[candidate]["mlm_score"] = mlm_score
            features[candidate]["mlm_coverage"] = mlm_coverage
            features[candidate]["mlm_pattern_count"] = mlm_pattern_count
            features[candidate]["mlm_boost"] = mlm_boost

        if manual_expanded_hint_origins:
            expanded_mlm_candidates = mlm_generator.generate(
                tuple(sorted(manual_expanded_hint_origins)),
                hint_origins=manual_expanded_hint_origins,
                source_prefix="expanded_hint_mlm",
            )
            for candidate, mlm_candidate in sorted(expanded_mlm_candidates.items()):
                if candidate in all_hint_tokens:
                    continue
                mlm_score = float(mlm_candidate.score)
                mlm_coverage = float(len(mlm_candidate.covered_hints))
                mlm_pattern_count = float(len(mlm_candidate.patterns))
                mlm_boost = min(
                    mlm_max_boost,
                    mlm_coverage_weight * mlm_coverage
                    + mlm_pattern_weight * math.log1p(mlm_pattern_count)
                    + mlm_score_weight * mlm_score,
                )
                candidate_counts[candidate] += max(0.25, mlm_score)
                sources[candidate].add("hint_expansion")
                if use_hint_seed_misses:
                    sources[candidate].add("hint_expansion_seed")
                sources[candidate].add("expanded_hint_mlm")
                for source in mlm_candidate.sources:
                    sources[candidate].add(source)
                for pattern_group in mlm_candidate.pattern_groups:
                    sources[candidate].add(f"expanded_hint_mlm_group:{pattern_group}")
                for hint in mlm_candidate.covered_hints:
                    sources[candidate].add(f"expanded_hint_mlm_hint:{hint}")
                features[candidate]["mlm_score"] = features[candidate].get("mlm_score", 0.0) + mlm_score
                features[candidate]["mlm_coverage"] = max(
                    features[candidate].get("mlm_coverage", 0.0), mlm_coverage
                )
                features[candidate]["mlm_pattern_count"] = features[candidate].get(
                    "mlm_pattern_count", 0.0
                ) + mlm_pattern_count
                features[candidate]["mlm_boost"] = max(
                    features[candidate].get("mlm_boost", 0.0), mlm_boost
                )

    if llm_generator is not None:
        llm_candidates = llm_generator.generate(hints)
        for candidate, llm_candidate in sorted(llm_candidates.items()):
            if candidate in all_hint_tokens:
                continue
            evidence_count = len(llm_candidate.evidence)
            llm_hint_coverage_count = len(llm_candidate.covered_hints)
            candidate_counts[candidate] += 0.25 + 0.05 * evidence_count
            sources[candidate].add("llm_candidate")
            for evidence_text in llm_candidate.evidence:
                _add_evidence(evidence, candidate, Expression(
                    source="llm_candidate",
                    raw=evidence_text,
                    text=" ".join(tokenize(evidence_text)),
                    tokens=tuple(tokenize(evidence_text)),
                ))
            features[candidate]["llm_candidate_score"] = 1.0
            features[candidate]["llm_evidence_count"] = float(evidence_count)
            features[candidate]["llm_hint_coverage_count"] = float(llm_hint_coverage_count)
            features[candidate]["llm_source_flag"] = 1.0
            features[candidate]["llm_candidate_count"] = float(len(llm_candidates))

    ranked = [candidate for candidate, _ in candidate_counts.most_common(max_candidates)]
    return ranked, evidence, sources, features
