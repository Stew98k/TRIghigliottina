from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from normalize import normalize_text


COVERAGE_PENALTY_LE_1 = 0.18
COVERAGE_PENALTY_EQ_2 = 0.08
COVERAGE_BONUS_EQ_3 = 0.03
COVERAGE_BONUS_EQ_4 = 0.06
COVERAGE_BONUS_GE_5 = 0.10
CONCENTRATION_PENALTY_LE_1 = 0.07
CONCENTRATION_PENALTY_EQ_2 = 0.03

HINT_SOURCE_PREFIXES = {
    "external_corpus_hint:": "external_corpus_hint",
    "masked_lm_hint:": "masked_lm_hint",
    "expanded_hint_mlm_hint:": "expanded_hint_mlm_hint",
}


@dataclass(frozen=True)
class ConsistencyConfig:
    top_k: int = 50
    weight: float = 1.0
    min_strong_coverage: int = 3


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    return [str(value)]


def _patterns(hint: str, candidate: str) -> set[str]:
    hint = normalize_text(hint)
    candidate = normalize_text(candidate)
    preps = ["di", "del", "della", "da", "a", "e"]
    items = {f"{hint} {candidate}", f"{candidate} {hint}"}
    for prep in preps:
        items.add(f"{hint} {prep} {candidate}")
        items.add(f"{candidate} {prep} {hint}")
    return items


def compute_mwe_coverage(candidate: str, hints: list[str], evidence_by_hint: dict[str, list[str]]) -> set[str]:
    covered = set()
    for hint in hints:
        normalized_hint = normalize_text(hint)
        patterns = _patterns(normalized_hint, candidate)
        for evidence in evidence_by_hint.get(normalized_hint, []):
            normalized_evidence = normalize_text(evidence)
            if any(pattern in normalized_evidence for pattern in patterns):
                covered.add(normalized_hint)
                break
    return covered


def compute_hint_coverage(
    candidate: str,
    hints: list[str],
    *,
    sources: list[str] | tuple[str, ...] | set[str] = (),
    evidence_by_hint: dict[str, list[str]] | None = None,
) -> tuple[set[str], dict[str, list[str]], set[str]]:
    normalized_hints = [normalize_text(hint) for hint in hints]
    hint_set = set(normalized_hints)
    source_coverage_by_hint: dict[str, list[str]] = {hint: [] for hint in normalized_hints}
    evidence_by_hint = evidence_by_hint or {}

    for hint, evidence_items in evidence_by_hint.items():
        normalized_hint = normalize_text(hint)
        if normalized_hint in hint_set and evidence_items:
            source_coverage_by_hint[normalized_hint].append("lexical_evidence")

    for source in sources:
        source = str(source)
        for prefix, label in HINT_SOURCE_PREFIXES.items():
            if source.startswith(prefix):
                hint = normalize_text(source[len(prefix) :])
                if hint in hint_set:
                    source_coverage_by_hint[hint].append(label)
        if source.startswith("expanded_hint:"):
            original = source[len("expanded_hint:") :].split("->", 1)[0]
            hint = normalize_text(original)
            if hint in hint_set:
                source_coverage_by_hint[hint].append("expanded_hint_resource")

    mwe_hints = compute_mwe_coverage(candidate, normalized_hints, evidence_by_hint)
    for hint in mwe_hints:
        source_coverage_by_hint[hint].append("mwe_pattern")

    cleaned = {
        hint: sorted(set(values))
        for hint, values in source_coverage_by_hint.items()
        if values
    }
    covered = set(cleaned)
    return covered, cleaned, mwe_hints


def confidence_label(verified_hint_count: int) -> str:
    if verified_hint_count >= 4:
        return "alta"
    if verified_hint_count == 3:
        return "media"
    if verified_hint_count == 2:
        return "bassa"
    return "molto_bassa"


def compute_consistency_features(
    *,
    candidate: str,
    hints: list[str],
    fusion_score: float,
    sources: list[str] | tuple[str, ...] | set[str] = (),
    evidence_by_hint: dict[str, list[str]] | None = None,
    weight: float = 1.0,
) -> dict[str, Any]:
    normalized_hints = [normalize_text(hint) for hint in hints]
    covered, source_coverage_by_hint, mwe_hints = compute_hint_coverage(
        candidate,
        normalized_hints,
        sources=sources,
        evidence_by_hint=evidence_by_hint,
    )
    verified_hint_count = len(covered)
    uncovered_hints = [hint for hint in normalized_hints if hint not in covered]
    if verified_hint_count <= 1:
        coverage_penalty = COVERAGE_PENALTY_LE_1
    elif verified_hint_count == 2:
        coverage_penalty = COVERAGE_PENALTY_EQ_2
    else:
        coverage_penalty = 0.0

    if verified_hint_count == 3:
        coverage_bonus = COVERAGE_BONUS_EQ_3
    elif verified_hint_count == 4:
        coverage_bonus = COVERAGE_BONUS_EQ_4
    elif verified_hint_count >= 5:
        coverage_bonus = COVERAGE_BONUS_GE_5
    else:
        coverage_bonus = 0.0

    if verified_hint_count <= 1:
        concentration_penalty = CONCENTRATION_PENALTY_LE_1
    elif verified_hint_count == 2:
        concentration_penalty = CONCENTRATION_PENALTY_EQ_2
    else:
        concentration_penalty = 0.0

    consistency_adjustment = coverage_bonus - coverage_penalty - concentration_penalty
    final_score = float(fusion_score) + float(weight) * consistency_adjustment
    return {
        "candidate": candidate,
        "verified_hint_count": verified_hint_count,
        "uncovered_hint_count": len(uncovered_hints),
        "covered_hints": sorted(covered),
        "uncovered_hints": uncovered_hints,
        "mwe_hint_count": len(mwe_hints),
        "source_coverage_by_hint": source_coverage_by_hint,
        "evidence_concentration_penalty": concentration_penalty,
        "coverage_penalty": coverage_penalty,
        "coverage_bonus": coverage_bonus,
        "consistency_score": verified_hint_count / max(len(normalized_hints), 1),
        "consistency_adjustment": consistency_adjustment,
        "final_consistency_score": final_score,
        "confidence_label": confidence_label(verified_hint_count),
    }


def apply_multi_hint_consistency_rerank(
    candidates: list[dict[str, Any]],
    hints: list[str],
    *,
    top_k: int = 50,
    weight: float = 1.0,
) -> list[dict[str, Any]]:
    reranked_prefix = []
    prefix = candidates[:top_k]
    suffix = candidates[top_k:]
    for item in prefix:
        features = compute_consistency_features(
            candidate=str(item["candidate"]),
            hints=hints,
            fusion_score=float(item.get("fusion_score", item.get("score", 0.0))),
            sources=_as_list(item.get("sources", [])),
            evidence_by_hint=item.get("evidence_by_hint", {}),
            weight=weight,
        )
        enriched = dict(item)
        enriched.update(features)
        reranked_prefix.append(enriched)
    reranked_prefix.sort(key=lambda item: (-float(item["final_consistency_score"]), str(item["candidate"])))
    for idx, item in enumerate(reranked_prefix, start=1):
        item["rank"] = idx
    output = reranked_prefix + [dict(item) for item in suffix]
    for idx, item in enumerate(output, start=1):
        item.setdefault("rank", idx)
    return output
