from __future__ import annotations

from collections import defaultdict

from normalize import tokenize
from resources import Expression


PREPOSITIONS = {"di", "del", "della", "dello", "dei", "delle", "da", "in", "con", "a"}


def _phrase_score(tokens: tuple[str, ...], hint_tokens: set[str], candidate: str) -> float:
    score = 0.0
    for i, token in enumerate(tokens):
        if token not in hint_tokens:
            continue
        if i + 1 < len(tokens) and tokens[i + 1] == candidate:
            score = max(score, 5.0)
        if i > 0 and tokens[i - 1] == candidate:
            score = max(score, 5.0)
        if i + 2 < len(tokens) and tokens[i + 1] in PREPOSITIONS and tokens[i + 2] == candidate:
            score = max(score, 4.5)
        if i > 1 and tokens[i - 1] in PREPOSITIONS and tokens[i - 2] == candidate:
            score = max(score, 4.5)
        if candidate in tokens:
            score = max(score, 3.0)
    return score


def score_candidate(
    candidate: str,
    hints: tuple[str, ...],
    evidence: list[Expression],
) -> tuple[float, dict[str, list[str]]]:
    per_hint_scores = []
    matched: dict[str, list[str]] = defaultdict(list)

    for hint in hints:
        hint_tokens = set(tokenize(hint))
        best = 0.0
        for expression in evidence:
            if candidate not in expression.tokens:
                continue
            current = _phrase_score(expression.tokens, hint_tokens, candidate)
            if current > 0:
                best = max(best, current)
                if len(matched[hint]) < 3:
                    matched[hint].append(expression.raw)
        per_hint_scores.append(best)

    covered_hints = sum(1 for score in per_hint_scores if score > 0)
    score = sum(per_hint_scores) + covered_hints * 2.0

    # Capture compounds such as cassa+forte => cassaforte or capo+popolo => capopopolo.
    for hint in hints:
        for token in tokenize(hint):
            if candidate.startswith(token) or candidate.endswith(token):
                if candidate != token and abs(len(candidate) - len(token)) >= 2:
                    score += 1.5

    return score, dict(matched)
