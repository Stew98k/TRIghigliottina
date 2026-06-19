from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from normalize import normalize_text as _normalize_text


SCORING_VERSION = "hint_candidate_matrix_v2_corpus"
NORMALIZATION_VERSION = "normalize_text_v1"
STRONG_SOURCES = {"demauro", "pattern_resource", "train_pair", "train_solution"}
MEDIUM_SOURCES = {"corpus_ngram", "external_corpus", "external_corpus:paisa", "external_corpus_hint", "external_corpus_ngram"}
WEAK_SOURCES = {"expanded_hint_mlm", "expanded_hint_mlm_group", "masked_lm_hint", "expanded_hint_mlm_hint"}
EVIDENCE_FIELDS = (
    "evidence",
    "evidences",
    "evidence_text",
    "evidence_texts",
    "matched_patterns",
    "source_details",
    "explanation_evidence",
)
CACHE_STATS = {"hits": 0, "misses": 0, "puts": 0}


def normalize_text(text: str) -> str:
    return _normalize_text(str(text))


def corpus_index_signature(corpus_index: str | Path | None) -> str:
    if not corpus_index:
        return "no_corpus_index"
    path = Path(corpus_index)
    if not path.exists():
        return f"missing:{path}"
    stat = path.stat()
    return f"{path.resolve()}|size={stat.st_size}|mtime_ns={stat.st_mtime_ns}"


def reset_cache_stats() -> None:
    CACHE_STATS.update({"hits": 0, "misses": 0, "puts": 0})


def get_cache_stats() -> dict[str, int]:
    return dict(CACHE_STATS)


def generate_mwe_patterns(hint: str, candidate: str) -> list[str]:
    hint_norm = normalize_text(hint)
    candidate_norm = normalize_text(candidate)
    preps = ["di", "del", "della", "da", "a", "con", "e"]
    patterns = [f"{hint_norm} {candidate_norm}", f"{candidate_norm} {hint_norm}"]
    for prep in preps:
        patterns.append(f"{hint_norm} {prep} {candidate_norm}")
        patterns.append(f"{candidate_norm} {prep} {hint_norm}")
    return list(dict.fromkeys(patterns))


def _flatten_texts(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (int, float, bool)):
        return [str(value)]
    if isinstance(value, dict):
        texts: list[str] = []
        for item in value.values():
            texts.extend(_flatten_texts(item))
        return texts
    if isinstance(value, (list, tuple, set)):
        texts = []
        for item in value:
            texts.extend(_flatten_texts(item))
        return texts
    return [str(value)]


def extract_evidence_texts(candidate_record: dict[str, Any]) -> list[str]:
    texts: list[str] = []
    for field in EVIDENCE_FIELDS:
        texts.extend(_flatten_texts(candidate_record.get(field)))
    texts.extend(str(source) for source in candidate_record.get("sources", []) if source is not None)
    return [text for text in texts if str(text).strip()]


def compute_pattern_score(hint: str, candidate: str, evidence_texts: list[str]) -> dict[str, Any]:
    patterns = generate_mwe_patterns(hint, candidate)
    normalized_evidence = [(text, normalize_text(text)) for text in evidence_texts]
    for pattern in patterns:
        pattern_re = re.compile(rf"(^|\b){re.escape(pattern)}($|\b)")
        for original, evidence in normalized_evidence:
            if pattern_re.search(evidence):
                score = 1.0 if _is_strong_evidence_text(original) else 0.7
                return {
                    "pattern_score": score,
                    "mwe_score": score,
                    "evidence_text": original,
                    "evidence_source": "mwe_pattern",
                }
    return {"pattern_score": 0.0, "mwe_score": 0.0, "evidence_text": "", "evidence_source": ""}


def _source_base(source: str) -> str:
    text = str(source)
    if text.startswith("external_corpus_hint:"):
        return "external_corpus_hint"
    if text.startswith("masked_lm_hint:"):
        return "masked_lm_hint"
    if text.startswith("expanded_hint_mlm_hint:"):
        return "expanded_hint_mlm_hint"
    if text.startswith("expanded_hint:"):
        return "expanded_hint_mlm"
    return text.split(":", 1)[0]


def _source_mentions_hint(source: str, hint_norm: str) -> bool:
    source_norm = normalize_text(source)
    if source.startswith(("external_corpus_hint:", "masked_lm_hint:", "expanded_hint_mlm_hint:")):
        explicit = source.split(":", 1)[1]
        return normalize_text(explicit) == hint_norm
    if source.startswith("expanded_hint:"):
        original = source[len("expanded_hint:") :].split("->", 1)[0]
        return normalize_text(original) == hint_norm
    return hint_norm in source_norm.split()


def _is_strong_evidence_text(text: str) -> bool:
    lowered = str(text).lower()
    return any(source in lowered for source in STRONG_SOURCES)


def compute_source_score(hint: str, candidate: str, candidate_record: dict[str, Any]) -> dict[str, Any]:
    del candidate
    hint_norm = normalize_text(hint)
    best_score = 0.0
    best_source = ""
    for source in candidate_record.get("sources", []):
        source_text = str(source)
        if not _source_mentions_hint(source_text, hint_norm):
            continue
        base = _source_base(source_text)
        if base in STRONG_SOURCES:
            score = 1.0
        elif base in MEDIUM_SOURCES:
            score = 0.6
        elif base in WEAK_SOURCES:
            score = 0.3
        else:
            score = 0.2
        if score > best_score:
            best_score = score
            best_source = source_text
    return {"source_score": best_score, "evidence_source": best_source}


def compute_train_pair_score(hint: str, candidate: str, candidate_record: dict[str, Any], evidence_texts: list[str]) -> dict[str, Any]:
    hint_norm = normalize_text(hint)
    candidate_norm = normalize_text(candidate)
    patterns = generate_mwe_patterns(hint_norm, candidate_norm)
    for text in evidence_texts:
        normalized = normalize_text(text)
        if "train_pair" in normalized and any(pattern in normalized for pattern in patterns):
            return {"train_pair_score": 1.0, "evidence_text": text, "evidence_source": "train_pair"}
    for source in candidate_record.get("sources", []):
        source_text = str(source)
        if source_text.startswith("train_pair") and _source_mentions_hint(source_text, hint_norm):
            return {"train_pair_score": 1.0, "evidence_text": source_text, "evidence_source": "train_pair"}
    return {"train_pair_score": 0.0, "evidence_text": "", "evidence_source": ""}


def compute_corpus_scores(hint: str, candidate: str, corpus_index: str | Path | None) -> dict[str, Any]:
    if not corpus_index:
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
    try:
        from corpus_evidence_index import compute_corpus_pair_scores

        return compute_corpus_pair_scores(hint, candidate, corpus_index)
    except Exception:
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


def compute_cross_pair_score(hint: str, candidate: str, cross_encoder=None) -> float:
    if cross_encoder is None:
        return 0.0
    score = cross_encoder.predict(
        [[f"Indizio della Ghigliottina: {hint}", f"Soluzione candidata: {candidate}"]],
        show_progress_bar=False,
    )
    return float(score[0])


def _cache_key(
    hint: str,
    candidate: str,
    corpus_index: str | Path | None,
    use_cross_pair_score: bool,
) -> tuple[str, str, str, int, str, str]:
    return (
        normalize_text(hint),
        normalize_text(candidate),
        corpus_index_signature(corpus_index),
        int(use_cross_pair_score),
        SCORING_VERSION,
        NORMALIZATION_VERSION,
    )


def init_cache(cache_db: str | Path | None, *, rebuild: bool = False) -> sqlite3.Connection | None:
    if not cache_db:
        return None
    path = Path(cache_db)
    path.parent.mkdir(parents=True, exist_ok=True)
    if rebuild and path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS pair_scores_v2 (
            normalized_hint TEXT NOT NULL,
            normalized_candidate TEXT NOT NULL,
            corpus_index_signature TEXT NOT NULL,
            use_cross_pair_score INTEGER NOT NULL,
            scoring_version TEXT NOT NULL,
            normalization_version TEXT NOT NULL,
            payload TEXT NOT NULL,
            created_at REAL NOT NULL,
            PRIMARY KEY (
                normalized_hint,
                normalized_candidate,
                corpus_index_signature,
                use_cross_pair_score,
                scoring_version,
                normalization_version
            )
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_pair_scores_v2_candidate
        ON pair_scores_v2(normalized_candidate)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_pair_scores_v2_signature
        ON pair_scores_v2(corpus_index_signature, scoring_version, normalization_version)
        """
    )
    return conn


def _cache_get(
    conn: sqlite3.Connection | None,
    hint: str,
    candidate: str,
    corpus_index: str | Path | None,
    use_cross_pair_score: bool,
) -> dict[str, Any] | None:
    if conn is None:
        return None
    row = conn.execute(
        """
        SELECT payload FROM pair_scores_v2
        WHERE normalized_hint = ?
          AND normalized_candidate = ?
          AND corpus_index_signature = ?
          AND use_cross_pair_score = ?
          AND scoring_version = ?
          AND normalization_version = ?
        """,
        _cache_key(hint, candidate, corpus_index, use_cross_pair_score),
    ).fetchone()
    if row:
        CACHE_STATS["hits"] += 1
        payload = json.loads(row[0])
        payload["_cache_hit"] = True
        return payload
    CACHE_STATS["misses"] += 1
    return None


def _cache_put(
    conn: sqlite3.Connection | None,
    hint: str,
    candidate: str,
    corpus_index: str | Path | None,
    use_cross_pair_score: bool,
    payload: dict[str, Any],
) -> None:
    if conn is None:
        return
    stored = {key: value for key, value in payload.items() if not str(key).startswith("_")}
    conn.execute(
        """
        INSERT OR REPLACE INTO pair_scores_v2
        (
            normalized_hint,
            normalized_candidate,
            corpus_index_signature,
            use_cross_pair_score,
            scoring_version,
            normalization_version,
            payload,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            *_cache_key(hint, candidate, corpus_index, use_cross_pair_score),
            json.dumps(stored, ensure_ascii=False, sort_keys=True),
            time.time(),
        ),
    )
    CACHE_STATS["puts"] += 1


def compute_pair_score(
    hint: str,
    candidate: str,
    candidate_record: dict[str, Any],
    corpus_index: str | Path | None = None,
    cross_encoder=None,
    use_cross_pair_score: bool = False,
    cache_conn: sqlite3.Connection | None = None,
) -> dict[str, Any]:
    cached = _cache_get(cache_conn, hint, candidate, corpus_index, use_cross_pair_score)
    if cached is not None:
        return cached

    evidence_texts = extract_evidence_texts(candidate_record)
    pattern = compute_pattern_score(hint, candidate, evidence_texts)
    source = compute_source_score(hint, candidate, candidate_record)
    train = compute_train_pair_score(hint, candidate, candidate_record, evidence_texts)
    corpus = compute_corpus_scores(hint, candidate, corpus_index)
    cross_score = compute_cross_pair_score(hint, candidate, cross_encoder) if use_cross_pair_score else 0.0

    if use_cross_pair_score:
        pair_score = (
            0.20 * float(pattern["pattern_score"])
            + 0.35 * float(corpus["corpus_pair_score"])
            + 0.15 * float(source["source_score"])
            + 0.10 * float(train["train_pair_score"])
            + 0.20 * float(cross_score)
        )
    else:
        pair_score = (
            0.25 * float(pattern["pattern_score"])
            + 0.40 * float(corpus["corpus_pair_score"])
            + 0.20 * float(source["source_score"])
            + 0.15 * float(train["train_pair_score"])
        )
    pair_score = max(0.0, min(1.0, pair_score))
    corpus_source = "; ".join(corpus.get("evidence_sources", []))
    corpus_text = "; ".join(corpus.get("evidence_texts", []))
    evidence_source = pattern.get("evidence_source") or corpus_source or train.get("evidence_source") or source.get("evidence_source") or ""
    evidence_text = pattern.get("evidence_text") or corpus_text or train.get("evidence_text") or evidence_source
    result = {
        "pattern_score": float(pattern["pattern_score"]),
        "mwe_score": float(pattern["mwe_score"]),
        "source_score": float(source["source_score"]),
        "train_pair_score": float(train["train_pair_score"]),
        "corpus_pair_score": float(corpus["corpus_pair_score"]),
        "paisa_score": float(corpus["paisa_score"]),
        "wiki_score": float(corpus["wiki_score"]),
        "wiki_title_score": float(corpus.get("wiki_title_score", 0.0)),
        "wiki_text_score": float(corpus.get("wiki_text_score", 0.0)),
        "wiki_redirect_score": float(corpus.get("wiki_redirect_score", 0.0)),
        "cross_pair_score": float(cross_score),
        "pair_score": float(pair_score),
        "evidence_text": str(evidence_text),
        "evidence_source": str(evidence_source),
    }
    result["_cache_hit"] = False
    _cache_put(cache_conn, hint, candidate, corpus_index, use_cross_pair_score, result)
    return result


def build_hint_candidate_matrix(
    hints: list[str],
    candidates: list[dict[str, Any]],
    top_k: int = 50,
    corpus_index: str | Path | None = None,
    cross_encoder=None,
    use_cross_pair_score: bool = False,
    *,
    example_id: str = "",
    gold: str = "",
    cache_conn: sqlite3.Connection | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rank, candidate_record in enumerate(candidates[:top_k], start=1):
        candidate = str(candidate_record.get("candidate") or candidate_record.get("word") or "")
        for hint in hints:
            pair = compute_pair_score(
                hint,
                candidate,
                candidate_record,
                corpus_index=corpus_index,
                cross_encoder=cross_encoder,
                use_cross_pair_score=use_cross_pair_score,
                cache_conn=cache_conn,
            )
            rows.append(
                {
                    "example_id": example_id,
                    "hint": hint,
                    "candidate": candidate,
                    "candidate_rank_fusion": rank,
                    "gold": gold,
                    "is_gold": candidate == gold,
                    **pair,
                }
            )
    if cache_conn is not None:
        cache_conn.commit()
    return rows


def aggregate_candidate_matrix_scores(matrix_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_candidate: dict[str, list[dict[str, Any]]] = {}
    for row in matrix_rows:
        by_candidate.setdefault(str(row["candidate"]), []).append(row)

    output: dict[str, dict[str, Any]] = {}
    for candidate, rows in by_candidate.items():
        scores = [float(row["pair_score"]) for row in rows]
        if not scores:
            continue
        pair_sum = sum(scores)
        pair_mean = pair_sum / len(scores)
        pair_max = max(scores)
        pair_min = min(scores)
        sorted_scores = sorted(scores)
        pair_second_worst = sorted_scores[1] if len(sorted_scores) > 1 else sorted_scores[0]
        pair_std = _std(scores)
        coverage_at_02 = sum(score >= 0.2 for score in scores)
        coverage_at_03 = sum(score >= 0.3 for score in scores)
        coverage_at_05 = sum(score >= 0.5 for score in scores)
        activation = (
            0.40 * pair_mean
            + 0.25 * (coverage_at_03 / max(len(scores), 1))
            + 0.20 * pair_second_worst
            + 0.10 * (pair_sum / max(len(scores), 1))
            - 0.05 * pair_std
        )
        activation = max(0.0, min(1.0, activation))
        output[candidate] = {
            "matrix_activation_score": float(activation),
            "pair_sum": float(pair_sum),
            "pair_mean": float(pair_mean),
            "pair_max": float(pair_max),
            "pair_min": float(pair_min),
            "pair_second_worst": float(pair_second_worst),
            "pair_std": float(pair_std),
            "coverage_at_02": int(coverage_at_02),
            "coverage_at_03": int(coverage_at_03),
            "coverage_at_05": int(coverage_at_05),
            "pair_scores_by_hint": {str(row["hint"]): float(row["pair_score"]) for row in rows},
        }
    return output


def _std(values: list[float]) -> float:
    mean = sum(values) / max(len(values), 1)
    return (sum((value - mean) ** 2 for value in values) / max(len(values), 1)) ** 0.5
