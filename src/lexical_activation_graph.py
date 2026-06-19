from __future__ import annotations

import json
import math
import sqlite3
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from corpus_evidence_index import compute_corpus_pair_scores, normalize_text


GRAPH_SCORING_VERSION = "lexical_activation_graph_v1"
NORMALIZATION_VERSION = "normalize_text_v1"
GRAPH_CACHE_STATS = {"hits": 0, "misses": 0, "puts": 0}
SOURCE_WEIGHTS = {
    "wiki_it_title": 1.00,
    "wiki_it_redirect": 0.95,
    "paisa": 0.80,
    "wiki_it_text": 0.65,
    "external": 0.50,
}
RELATION_WEIGHTS = {
    "di": 1.00,
    "del": 0.95,
    "della": 0.95,
    "dello": 0.95,
    "dei": 0.90,
    "degli": 0.90,
    "delle": 0.90,
    "con": 0.75,
    "per": 0.70,
    "da": 0.70,
    "a": 0.65,
    "e": 0.55,
    "ngram": 0.45,
    "cooc": 0.25,
}


def normalize_node(text: str) -> str:
    return normalize_text(text)


def corpus_index_signature(db_path: str | Path) -> str:
    path = Path(db_path)
    if not path.exists():
        return f"missing:{path}"
    stat = path.stat()
    return f"{path.resolve()}|size={stat.st_size}|mtime_ns={stat.st_mtime_ns}"


def hints_hash(hints: list[str]) -> str:
    import hashlib

    normalized = [normalize_node(hint) for hint in hints]
    return hashlib.sha256(json.dumps(normalized, ensure_ascii=False).encode("utf-8")).hexdigest()


def reset_graph_cache_stats() -> None:
    GRAPH_CACHE_STATS.update({"hits": 0, "misses": 0, "puts": 0})


def get_graph_cache_stats() -> dict[str, int]:
    return dict(GRAPH_CACHE_STATS)


def init_graph_cache(cache_db: str | Path | None, *, rebuild: bool = False) -> sqlite3.Connection | None:
    if not cache_db:
        return None
    path = Path(cache_db)
    path.parent.mkdir(parents=True, exist_ok=True)
    if rebuild and path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS graph_activation_scores (
            hints_hash TEXT NOT NULL,
            normalized_candidate TEXT NOT NULL,
            corpus_index_signature TEXT NOT NULL,
            max_depth INTEGER NOT NULL,
            graph_scoring_version TEXT NOT NULL,
            normalization_version TEXT NOT NULL,
            payload TEXT NOT NULL,
            created_at REAL NOT NULL,
            PRIMARY KEY (
                hints_hash,
                normalized_candidate,
                corpus_index_signature,
                max_depth,
                graph_scoring_version,
                normalization_version
            )
        )
        """
    )
    return conn


def _graph_cache_get(
    cache_conn: sqlite3.Connection | None,
    hints: list[str],
    candidate: str,
    db_path: str | Path,
    max_depth: int,
) -> dict[str, Any] | None:
    if cache_conn is None:
        return None
    row = cache_conn.execute(
        """
        SELECT payload FROM graph_activation_scores
        WHERE hints_hash = ?
          AND normalized_candidate = ?
          AND corpus_index_signature = ?
          AND max_depth = ?
          AND graph_scoring_version = ?
          AND normalization_version = ?
        """,
        (
            hints_hash(hints),
            normalize_node(candidate),
            corpus_index_signature(db_path),
            int(max_depth),
            GRAPH_SCORING_VERSION,
            NORMALIZATION_VERSION,
        ),
    ).fetchone()
    if row:
        GRAPH_CACHE_STATS["hits"] += 1
        payload = json.loads(row[0])
        payload["_graph_cache_hit"] = True
        return payload
    GRAPH_CACHE_STATS["misses"] += 1
    return None


def _graph_cache_put(
    cache_conn: sqlite3.Connection | None,
    hints: list[str],
    candidate: str,
    db_path: str | Path,
    max_depth: int,
    payload: dict[str, Any],
) -> None:
    if cache_conn is None:
        return
    stored = {key: value for key, value in payload.items() if not str(key).startswith("_")}
    cache_conn.execute(
        """
        INSERT OR REPLACE INTO graph_activation_scores
        (
            hints_hash,
            normalized_candidate,
            corpus_index_signature,
            max_depth,
            graph_scoring_version,
            normalization_version,
            payload,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            hints_hash(hints),
            normalize_node(candidate),
            corpus_index_signature(db_path),
            int(max_depth),
            GRAPH_SCORING_VERSION,
            NORMALIZATION_VERSION,
            json.dumps(stored, ensure_ascii=False, sort_keys=True),
            time.time(),
        ),
    )
    GRAPH_CACHE_STATS["puts"] += 1


def _open(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _relation_weight(relation: str) -> float:
    relation = str(relation).lower()
    return RELATION_WEIGHTS.get(relation, 0.50)


def _source_weight(corpus_name: str) -> float:
    corpus = str(corpus_name).lower()
    for key, weight in SOURCE_WEIGHTS.items():
        if key in corpus:
            return weight
    if "train" in corpus or "demauro" in corpus:
        return 1.0
    return SOURCE_WEIGHTS["external"]


def _edge_weight(row: sqlite3.Row) -> float:
    freq = max(float(row["freq"] or 1), 1.0)
    freq_weight = min(1.0, math.log1p(freq) / math.log1p(20.0))
    return max(0.0, min(1.0, _relation_weight(row["relation"]) * _source_weight(row["corpus_name"]) * freq_weight))


@lru_cache(maxsize=200000)
def _neighbors_cached(db_path: str, term: str, max_neighbors: int) -> tuple[tuple[Any, ...], ...]:
    path = Path(db_path)
    if not path.exists():
        return tuple()
    conn = _open(path)
    try:
        rows = conn.execute(
            """
            SELECT corpus_name, left_term, relation, right_term, pattern_text, freq, example_sentence
            FROM pattern_edges
            WHERE left_term = ? OR right_term = ?
            ORDER BY freq DESC
            LIMIT ?
            """,
            (term, term, max_neighbors * 2),
        ).fetchall()
    finally:
        conn.close()
    output = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        left = str(row["left_term"])
        right = str(row["right_term"])
        if left == term:
            target = right
        elif right == term:
            target = left
        else:
            continue
        key = (target, str(row["relation"]))
        if key in seen:
            continue
        seen.add(key)
        output.append(
            (
                target,
                str(row["relation"]),
                float(_edge_weight(row)),
                str(row["corpus_name"]),
                int(row["freq"] or 1),
                str(row["example_sentence"] or row["pattern_text"] or ""),
            )
        )
        if len(output) >= max_neighbors:
            break
    return tuple(output)


def get_neighbors(term: str, db_path: str | Path, max_neighbors: int = 200) -> list[dict[str, Any]]:
    term_norm = normalize_node(term)
    rows = _neighbors_cached(str(Path(db_path).resolve()), term_norm, max_neighbors)
    return [
        {
            "source": term_norm,
            "target": target,
            "relation": relation,
            "weight": weight,
            "corpus_name": corpus_name,
            "freq": freq,
            "example_sentence": example_sentence,
        }
        for target, relation, weight, corpus_name, freq, example_sentence in rows
    ]


def load_graph_neighbors_from_index(
    db_path: str | Path,
    terms: list[str],
    max_neighbors_per_term: int = 200,
) -> dict[str, list[dict[str, Any]]]:
    return {normalize_node(term): get_neighbors(term, db_path, max_neighbors=max_neighbors_per_term) for term in terms}


def compute_direct_activation(hints: list[str], candidate: str, db_path: str | Path) -> dict[str, Any]:
    scores_by_hint: dict[str, float] = {}
    paths = []
    for hint in hints:
        evidence = compute_corpus_pair_scores(hint, candidate, db_path)
        score = float(evidence.get("corpus_pair_score", 0.0))
        scores_by_hint[hint] = score
        if score > 0:
            paths.append(
                {
                    "hint": hint,
                    "path": [normalize_node(hint), normalize_node(candidate)],
                    "score": score,
                    "source": "; ".join(evidence.get("evidence_sources", [])),
                    "evidence": "; ".join(evidence.get("evidence_texts", [])),
                }
            )
    return {"scores_by_hint": scores_by_hint, "paths": paths}


def compute_two_hop_activation(
    hints: list[str],
    candidate: str,
    db_path: str | Path,
    max_intermediate_per_hint: int = 100,
) -> dict[str, Any]:
    candidate_norm = normalize_node(candidate)
    candidate_neighbors = get_neighbors(candidate_norm, db_path, max_neighbors=max_intermediate_per_hint * 2)
    candidate_by_target = {edge["target"]: edge for edge in candidate_neighbors}
    scores_by_hint: dict[str, float] = {}
    paths = []
    for hint in hints:
        best_score = 0.0
        best_path: dict[str, Any] | None = None
        hint_norm = normalize_node(hint)
        for edge1 in get_neighbors(hint_norm, db_path, max_neighbors=max_intermediate_per_hint):
            intermediate = edge1["target"]
            edge2 = candidate_by_target.get(intermediate)
            if not edge2:
                continue
            score = 0.45 * math.sqrt(float(edge1["weight"]) * float(edge2["weight"]))
            if score > best_score:
                best_score = score
                best_path = {
                    "hint": hint,
                    "path": [hint_norm, intermediate, candidate_norm],
                    "score": score,
                    "source": f"{edge1['corpus_name']}+{edge2['corpus_name']}",
                    "evidence": f"{edge1.get('example_sentence','')} | {edge2.get('example_sentence','')}",
                }
        scores_by_hint[hint] = best_score
        if best_path:
            paths.append(best_path)
    return {"scores_by_hint": scores_by_hint, "paths": paths}


def compute_graph_activation_score(
    hints: list[str],
    candidate: str,
    db_path: str | Path,
    max_depth: int = 2,
    max_neighbors_per_term: int = 100,
    max_intermediate_per_hint: int = 50,
    cache_conn: sqlite3.Connection | None = None,
) -> dict[str, Any]:
    cached = _graph_cache_get(cache_conn, hints, candidate, db_path, max_depth)
    if cached is not None:
        return cached
    del max_neighbors_per_term
    direct = compute_direct_activation(hints, candidate, db_path)
    two_hop = (
        compute_two_hop_activation(hints, candidate, db_path, max_intermediate_per_hint=max_intermediate_per_hint)
        if max_depth >= 2
        else {"scores_by_hint": {hint: 0.0 for hint in hints}, "paths": []}
    )

    scores: list[float] = []
    scores_by_hint: dict[str, float] = {}
    for hint in hints:
        score = max(float(direct["scores_by_hint"].get(hint, 0.0)), float(two_hop["scores_by_hint"].get(hint, 0.0)))
        scores_by_hint[hint] = score
        scores.append(score)

    pair_sum = sum(scores)
    pair_mean = pair_sum / max(len(scores), 1)
    sorted_scores = sorted(scores)
    second_worst = sorted_scores[1] if len(sorted_scores) >= 2 else (sorted_scores[0] if sorted_scores else 0.0)
    coverage_at_02 = sum(score >= 0.2 for score in scores)
    coverage_at_03 = sum(score >= 0.3 for score in scores)
    pair_max = max(scores) if scores else 0.0
    pair_std = (sum((score - pair_mean) ** 2 for score in scores) / max(len(scores), 1)) ** 0.5
    activation = (
        0.40 * pair_mean
        + 0.25 * (coverage_at_02 / 5.0)
        + 0.20 * second_worst
        + 0.10 * (pair_sum / 5.0)
        - 0.05 * pair_std
    )
    activation = max(0.0, min(1.0, activation))
    paths = sorted(direct["paths"] + two_hop["paths"], key=lambda item: float(item.get("score", 0.0)), reverse=True)[:20]
    result = {
        "candidate": candidate,
        "graph_activation_score": float(activation),
        "graph_direct_score": max(direct["scores_by_hint"].values(), default=0.0),
        "graph_two_hop_score": max(two_hop["scores_by_hint"].values(), default=0.0),
        "graph_covered_hints": int(sum(score > 0 for score in scores)),
        "graph_coverage_at_02": int(coverage_at_02),
        "graph_coverage_at_03": int(coverage_at_03),
        "graph_paths": paths,
        "graph_scores_by_hint": scores_by_hint,
        "graph_pair_mean": float(pair_mean),
        "graph_pair_sum": float(pair_sum),
        "graph_pair_max": float(pair_max),
        "graph_pair_std": float(pair_std),
        "graph_second_worst": float(second_worst),
    }
    result["_graph_cache_hit"] = False
    _graph_cache_put(cache_conn, hints, candidate, db_path, max_depth, result)
    return result
