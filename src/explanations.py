from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from corpus_evidence_index import query_pair_evidence
from normalize import normalize_text


TOKEN_RE = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class HintExplanation:
    hint: str
    candidate: str
    status: str
    sentence: str
    evidence: str
    source: str
    score: float


def _clean_text(value: str) -> str:
    text = " ".join(str(value or "").replace("\n", " ").split())
    return text.strip(" ;,.")


def _split_hints(value: str | list[str] | tuple[str, ...]) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [_clean_text(item) for item in value if _clean_text(str(item))]
    text = str(value or "")
    if ";" in text:
        return [_clean_text(item) for item in text.split(";") if _clean_text(item)]
    if "|" in text:
        return [_clean_text(item) for item in text.split("|") if _clean_text(item)]
    return [_clean_text(item) for item in text.split(",") if _clean_text(item)]


def _phrase_fallback(hint: str, candidate: str) -> str:
    hint_norm = normalize_text(hint)
    candidate_norm = normalize_text(candidate)
    if not hint_norm or not candidate_norm:
        return ""
    if hint_norm == candidate_norm:
        return f"'{hint}' coincide direttamente con la soluzione proposta"
    return f"'{hint}' puo' formare o richiamare una locuzione con '{candidate}'"


def _best_corpus_evidence(
    hint: str,
    candidate: str,
    corpus_index: str | Path | None,
    max_examples: int,
) -> tuple[str, str, float]:
    if not corpus_index:
        return "", "", 0.0
    path = Path(corpus_index)
    if not path.exists():
        return "", "", 0.0
    try:
        evidence = query_pair_evidence(hint, candidate, path, max_examples=max_examples)
    except Exception:
        return "", "", 0.0
    texts = evidence.get("evidence_texts") or []
    sources = evidence.get("evidence_sources") or []
    score = float(evidence.get("score") or 0.0)
    text = _clean_text(texts[0]) if texts else ""
    source = _clean_text(sources[0]) if sources else ""
    return text, source, score


def explain_hint_candidate(
    hint: str,
    candidate: str,
    corpus_index: str | Path | None = None,
    max_examples: int = 3,
) -> HintExplanation:
    evidence, source, score = _best_corpus_evidence(hint, candidate, corpus_index, max_examples)
    if evidence:
        sentence = f"per '{hint}' e' stata trovata evidenza lessicale/corpus: {evidence}"
        return HintExplanation(
            hint=hint,
            candidate=candidate,
            status="evidence",
            sentence=sentence,
            evidence=evidence,
            source=source,
            score=score,
        )
    fallback = _phrase_fallback(hint, candidate)
    return HintExplanation(
        hint=hint,
        candidate=candidate,
        status="fallback",
        sentence=fallback,
        evidence="",
        source="",
        score=0.0,
    )


def build_solution_explanation(
    hints: str | list[str] | tuple[str, ...],
    candidate: str,
    corpus_index: str | Path | None = None,
    max_evidence_per_hint: int = 3,
) -> dict[str, Any]:
    started = time.perf_counter()
    hint_list = _split_hints(hints)
    candidate = _clean_text(candidate)
    per_hint = [
        explain_hint_candidate(hint, candidate, corpus_index=corpus_index, max_examples=max_evidence_per_hint)
        for hint in hint_list
    ]
    evidence_items = [item for item in per_hint if item.status == "evidence"]
    fallback_items = [item for item in per_hint if item.status == "fallback" and item.sentence]

    pieces: list[str] = [f"La soluzione proposta e' '{candidate}'."]
    if evidence_items:
        linked = "; ".join(f"{item.hint}: {item.evidence}" for item in evidence_items[:5])
        pieces.append(f"I collegamenti piu' supportati sono {linked}.")
    if fallback_items and evidence_items:
        fallback_hints = ", ".join(item.hint for item in fallback_items[:5])
        pieces.append(
            "Per gli altri indizi il legame resta prudenziale e viene trattato come associazione "
            f"lessicale da verificare: {fallback_hints}."
        )
    elif fallback_items:
        fallback_hints = ", ".join(item.hint for item in fallback_items[:5])
        pieces.append(
            "Non sono state trovate evidenze corpus forti; il legame resta quindi prudenziale "
            f"e basato su possibili associazioni lessicali da verificare: {fallback_hints}."
        )
    if not evidence_items and not fallback_items:
        pieces.append("Non sono state trovate evidenze automatiche sufficienti per motivare la proposta.")

    description = " ".join(piece for piece in pieces if piece).strip()
    elapsed = time.perf_counter() - started
    return {
        "generated_description": description,
        "covered_hints": len(evidence_items),
        "fallback_hints": len(fallback_items),
        "evidence_count": len(evidence_items),
        "explanation_runtime_seconds": elapsed,
        "evidence_json": json.dumps(
            [
                {
                    "hint": item.hint,
                    "status": item.status,
                    "evidence": item.evidence,
                    "source": item.source,
                    "score": item.score,
                }
                for item in per_hint
            ],
            ensure_ascii=False,
        ),
    }


def description_token_count(text: str) -> int:
    return len(TOKEN_RE.findall(text or ""))
