from __future__ import annotations

import hashlib
import math
import pickle
import sqlite3
from pathlib import Path


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
CACHE_VERSION = "embedding_cache_v1"


def _safe_model_name(model_name: str) -> str:
    digest = hashlib.sha1(model_name.encode("utf-8")).hexdigest()[:10]
    readable = "".join(ch if ch.isalnum() else "_" for ch in model_name).strip("_")
    return f"{readable}_{digest}"


class EmbeddingCache:
    def __init__(self, model_name: str, cache_root: Path | None = None) -> None:
        cache_root = cache_root or Path("data") / "cache" / "embeddings"
        cache_root.mkdir(parents=True, exist_ok=True)
        self.path = cache_root / f"{_safe_model_name(model_name)}.sqlite"
        self.conn = sqlite3.connect(self.path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
                cache_version TEXT NOT NULL,
                model_name TEXT NOT NULL,
                text TEXT NOT NULL,
                embedding BLOB NOT NULL,
                PRIMARY KEY (cache_version, model_name, text)
            )
            """
        )
        self.conn.commit()

    def get_many(self, model_name: str, texts: list[str]) -> dict[str, object]:
        if not texts:
            return {}
        cached = {}
        query = """
            SELECT text, embedding
            FROM embeddings
            WHERE cache_version = ? AND model_name = ? AND text = ?
        """
        for text in texts:
            row = self.conn.execute(query, (CACHE_VERSION, model_name, text)).fetchone()
            if row is not None:
                cached[row[0]] = pickle.loads(row[1])
        return cached

    def set_many(self, model_name: str, embeddings: dict[str, object]) -> None:
        if not embeddings:
            return
        rows = [
            (CACHE_VERSION, model_name, text, pickle.dumps(embedding, protocol=pickle.HIGHEST_PROTOCOL))
            for text, embedding in embeddings.items()
        ]
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO embeddings(cache_version, model_name, text, embedding)
            VALUES (?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()


class EmbeddingScorer:
    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        cache_root: Path | None = None,
        use_cache: bool = True,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Missing optional dependency 'sentence-transformers'. "
                "Install deep learning requirements with: "
                "py -m pip install -r requirements-dl.txt"
            ) from exc

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.cache = EmbeddingCache(model_name, cache_root=cache_root) if use_cache else None
        self.cache_hits = 0
        self.cache_misses = 0

    def encode_texts(self, texts: list[str]):
        if not texts:
            return []

        unique_texts = list(dict.fromkeys(texts))
        cached = self.cache.get_many(self.model_name, unique_texts) if self.cache else {}
        missing_texts = [text for text in unique_texts if text not in cached]

        if missing_texts:
            computed = self.model.encode(missing_texts, normalize_embeddings=True)
            computed_by_text = {
                text: embedding for text, embedding in zip(missing_texts, computed)
            }
            if self.cache:
                self.cache.set_many(self.model_name, computed_by_text)
            cached.update(computed_by_text)

        self.cache_hits += len(unique_texts) - len(missing_texts)
        self.cache_misses += len(missing_texts)
        return [cached[text] for text in texts]

    def score_candidates(self, hints: tuple[str, ...], candidates: list[str]) -> dict[str, float]:
        if not candidates:
            return {}

        hint_text = " ; ".join(hints)
        texts = [hint_text, *candidates]
        embeddings = self.encode_texts(texts)
        hint_embedding = embeddings[0]
        candidate_embeddings = embeddings[1:]

        scores = {}
        for candidate, candidate_embedding in zip(candidates, candidate_embeddings):
            scores[candidate] = float(candidate_embedding @ hint_embedding)
        return scores

    def score_candidates_per_hint(
        self,
        hints: tuple[str, ...],
        candidates: list[str],
    ) -> dict[str, dict[str, float]]:
        """Return per-hint embedding statistics without changing ranking semantics."""
        if not candidates:
            return {}

        texts = [*hints, *candidates]
        embeddings = self.encode_texts(texts)
        hint_embeddings = embeddings[: len(hints)]
        candidate_embeddings = embeddings[len(hints) :]
        hint_count = max(len(hint_embeddings), 1)

        stats: dict[str, dict[str, float]] = {}
        for candidate, candidate_embedding in zip(candidates, candidate_embeddings):
            scores = [float(candidate_embedding @ hint_embedding) for hint_embedding in hint_embeddings]
            if not scores:
                stats[candidate] = {
                    "embedding_hint_mean": 0.0,
                    "embedding_hint_max": 0.0,
                    "embedding_hint_min": 0.0,
                    "embedding_hint_second_worst": 0.0,
                    "embedding_hint_std": 0.0,
                    "embedding_hint_coverage_pos": 0.0,
                }
                continue

            sorted_scores = sorted(scores)
            mean_score = sum(scores) / hint_count
            variance = sum((score - mean_score) ** 2 for score in scores) / hint_count
            stats[candidate] = {
                "embedding_hint_mean": mean_score,
                "embedding_hint_max": max(scores),
                "embedding_hint_min": min(scores),
                "embedding_hint_second_worst": sorted_scores[1] if len(sorted_scores) > 1 else sorted_scores[0],
                "embedding_hint_std": math.sqrt(max(variance, 0.0)),
                "embedding_hint_coverage_pos": sum(score > 0.0 for score in scores) / hint_count,
            }
        return stats
