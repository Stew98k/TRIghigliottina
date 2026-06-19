from __future__ import annotations

import re
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any


TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
SPACE_RE = re.compile(r"\s+")
LIGHT_PUNCT_RE = re.compile(r"[^\w\s'-]", re.UNICODE)
_CONNECTIONS: dict[str, sqlite3.Connection] = {}


def normalize_text(text: str) -> str:
    text = str(text).lower()
    text = LIGHT_PUNCT_RE.sub(" ", text)
    text = text.replace("'", " ")
    return SPACE_RE.sub(" ", text).strip()


def generate_pair_patterns(hint: str, candidate: str) -> list[str]:
    hint_norm = normalize_text(hint)
    candidate_norm = normalize_text(candidate)
    preps = ["di", "del", "della", "dello", "dei", "delle", "da", "a", "con", "e", "per"]
    patterns = [f"{candidate_norm} {hint_norm}", f"{hint_norm} {candidate_norm}"]
    for prep in preps:
        patterns.append(f"{candidate_norm} {prep} {hint_norm}")
        patterns.append(f"{hint_norm} {prep} {candidate_norm}")
    return list(dict.fromkeys(patterns))


def open_index(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    key = str(path.resolve())
    if key in _CONNECTIONS:
        return _CONNECTIONS[key]
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    _CONNECTIONS[key] = conn
    return conn


def _score_pattern(pattern: str) -> float:
    tokens = pattern.split()
    if len(tokens) >= 3 and tokens[1] == "di":
        return 1.0
    if len(tokens) >= 3 and tokens[1] in {"del", "della", "dello", "dei", "delle"}:
        return 0.9
    if len(tokens) >= 3 and tokens[1] in {"da", "a", "con", "per"}:
        return 0.8
    if len(tokens) >= 3 and tokens[1] == "e":
        return 0.7
    return 0.5


def _source_weight(corpus_name: str, evidence_kind: str = "pattern") -> float:
    corpus = str(corpus_name).lower()
    if "paisa" in corpus:
        return 1.0
    if "wiki" in corpus and "title" in corpus:
        return 1.0
    if "wiki" in corpus and "redirect" in corpus:
        return 0.95
    if "wiki" in corpus and evidence_kind == "pattern":
        return 0.85
    if "wiki" in corpus:
        return 0.55
    return 0.8


def _ngram_score(corpus_name: str) -> float:
    corpus = str(corpus_name).lower()
    if "wiki" in corpus and "title" in corpus:
        return 1.0
    if "wiki" in corpus and "redirect" in corpus:
        return 0.95
    if "wiki" in corpus:
        return 0.55
    return 0.5


def query_pair_evidence(
    hint: str,
    candidate: str,
    db_path: str | Path,
    max_examples: int = 5,
) -> dict[str, Any]:
    path = Path(db_path)
    if not path.exists():
        return {
            "paisa_score": 0.0,
            "wiki_score": 0.0,
            "wiki_title_score": 0.0,
            "wiki_text_score": 0.0,
            "wiki_redirect_score": 0.0,
            "corpus_pair_score": 0.0,
            "evidence_texts": [],
            "evidence_sources": [],
        }

    return _query_pair_evidence_cached(normalize_text(hint), normalize_text(candidate), str(path.resolve()), max_examples)


@lru_cache(maxsize=250000)
def _query_pair_evidence_cached(
    hint_norm: str,
    candidate_norm: str,
    db_path: str,
    max_examples: int,
) -> dict[str, Any]:
    path = Path(db_path)
    patterns = generate_pair_patterns(hint_norm, candidate_norm)
    evidence: list[dict[str, Any]] = []

    conn = open_index(path)
    placeholders = ",".join("?" for _ in patterns)
    if patterns:
        rows = conn.execute(
            f"""
            SELECT corpus_name, pattern_text, example_sentence, freq
            FROM pattern_edges
            WHERE pattern_text IN ({placeholders})
            ORDER BY freq DESC
            LIMIT ?
            """,
            (*patterns, max_examples),
        ).fetchall()
        for row in rows:
            score = _score_pattern(row["pattern_text"])
            evidence.append(
                    {
                        "corpus_name": row["corpus_name"],
                        "score": min(1.0, score * _source_weight(row["corpus_name"], "pattern")),
                        "source": f"{row['corpus_name']}:pattern_edges",
                        "text": row["example_sentence"] or row["pattern_text"],
                    }
            )

        rows = conn.execute(
            f"""
            SELECT corpus_name, ngram, example_sentence, freq
            FROM ngrams
            WHERE ngram IN ({placeholders})
            ORDER BY freq DESC
            LIMIT ?
            """,
            (*patterns, max_examples),
        ).fetchall()
        for row in rows:
            evidence.append(
                    {
                        "corpus_name": row["corpus_name"],
                        "score": min(1.0, _ngram_score(row["corpus_name"])),
                        "source": f"{row['corpus_name']}:ngrams",
                        "text": row["example_sentence"] or row["ngram"],
                    }
            )

    paisa_score = max((item["score"] for item in evidence if "paisa" in item["corpus_name"].lower()), default=0.0)
    wiki_score = max((item["score"] for item in evidence if "wiki" in item["corpus_name"].lower()), default=0.0)
    wiki_title_score = max((item["score"] for item in evidence if "wiki" in item["corpus_name"].lower() and "title" in item["corpus_name"].lower()), default=0.0)
    wiki_text_score = max((item["score"] for item in evidence if "wiki" in item["corpus_name"].lower() and "text" in item["corpus_name"].lower()), default=0.0)
    wiki_redirect_score = max((item["score"] for item in evidence if "wiki" in item["corpus_name"].lower() and "redirect" in item["corpus_name"].lower()), default=0.0)
    corpus_pair_score = min(1.0, max([paisa_score, wiki_score] + [float(item["score"]) for item in evidence], default=0.0))
    return {
        "paisa_score": float(paisa_score),
        "wiki_score": float(wiki_score),
        "wiki_title_score": float(wiki_title_score),
        "wiki_text_score": float(wiki_text_score),
        "wiki_redirect_score": float(wiki_redirect_score),
        "corpus_pair_score": float(corpus_pair_score),
        "evidence_texts": [str(item["text"]) for item in evidence[:max_examples]],
        "evidence_sources": [str(item["source"]) for item in evidence[:max_examples]],
    }


def compute_corpus_pair_scores(hint: str, candidate: str, db_path: str | Path) -> dict[str, Any]:
    return query_pair_evidence(hint, candidate, db_path)
