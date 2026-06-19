from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

from normalize import normalize_text
from solver import Prediction


DEFAULT_CROSS_ENCODER_MODEL = "BAAI/bge-reranker-v2-m3"
CACHE_VERSION = "cross_encoder_v1"


@dataclass(frozen=True)
class CrossEncoderConfig:
    strategy: str
    weights: dict[str, float]


def default_cross_encoder_grid() -> list[CrossEncoderConfig]:
    return [
        CrossEncoderConfig("cross_encoder_only", {"alpha": 1.0, "beta": 0.0, "gamma": 0.0}),
        CrossEncoderConfig("linear_fusion", {"alpha": 0.80, "beta": 0.10, "gamma": 0.10}),
        CrossEncoderConfig("linear_fusion", {"alpha": 0.70, "beta": 0.20, "gamma": 0.10}),
        CrossEncoderConfig("linear_fusion", {"alpha": 0.70, "beta": 0.10, "gamma": 0.20}),
        CrossEncoderConfig("linear_fusion", {"alpha": 0.60, "beta": 0.20, "gamma": 0.20}),
        CrossEncoderConfig(
            "cross_encoder_plus_source_agreement",
            {"alpha": 0.70, "beta": 0.15, "gamma": 0.10, "delta": 0.05, "eta": 0.0},
        ),
        CrossEncoderConfig(
            "cross_encoder_plus_source_agreement",
            {"alpha": 0.65, "beta": 0.15, "gamma": 0.15, "delta": 0.05, "eta": 0.0},
        ),
        CrossEncoderConfig(
            "cross_encoder_plus_source_agreement",
            {"alpha": 0.65, "beta": 0.10, "gamma": 0.15, "delta": 0.05, "eta": 0.05},
        ),
    ]


def _minmax(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    lo = min(values.values())
    hi = max(values.values())
    if hi == lo:
        return {key: 0.0 for key in values}
    return {key: (value - lo) / (hi - lo) for key, value in values.items()}


def _query_text(hints: tuple[str, ...]) -> str:
    return "Indizi: " + ", ".join(hints)


def _evidence_items(prediction: Prediction, max_items: int = 5) -> list[str]:
    rows: list[str] = []
    seen = set()
    for hint, items in sorted((prediction.evidence or {}).items()):
        for item in items:
            text = str(item).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            rows.append(text)
            if len(rows) >= max_items:
                return rows
    return rows


def build_cross_encoder_pair(
    hints: tuple[str, ...],
    prediction: Prediction,
    input_mode: str = "candidate_with_evidence",
) -> tuple[str, str, str]:
    query = _query_text(hints)
    evidence = ""
    if input_mode == "candidate_with_evidence":
        evidence_items = _evidence_items(prediction, max_items=5)
        evidence = "; ".join(evidence_items)
    document = f"Candidato: {prediction.candidate}"
    if evidence:
        document += f"\nEvidenze: {evidence}"
    return query, document, evidence


class CrossEncoderScoreCache:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cross_encoder_scores (
                key TEXT PRIMARY KEY,
                model_name TEXT,
                input_mode TEXT,
                query_text TEXT,
                candidate TEXT,
                evidence_text TEXT,
                score REAL,
                created_at TEXT
            )
            """
        )
        self.conn.commit()

    def make_key(
        self,
        *,
        model_name: str,
        input_mode: str,
        query_text: str,
        candidate: str,
        evidence_text: str,
        max_length: int,
    ) -> str:
        payload = {
            "cache_version": CACHE_VERSION,
            "model_name": model_name,
            "input_mode": input_mode,
            "query_text": normalize_text(query_text),
            "candidate": normalize_text(candidate),
            "evidence_text": normalize_text(evidence_text),
            "max_length": int(max_length),
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> float | None:
        row = self.conn.execute(
            "SELECT score FROM cross_encoder_scores WHERE key = ?",
            (key,),
        ).fetchone()
        return None if row is None else float(row[0])

    def set(
        self,
        *,
        key: str,
        model_name: str,
        input_mode: str,
        query_text: str,
        candidate: str,
        evidence_text: str,
        score: float,
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO cross_encoder_scores
            (key, model_name, input_mode, query_text, candidate, evidence_text, score, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key,
                model_name,
                input_mode,
                query_text,
                candidate,
                evidence_text,
                float(score),
                datetime.now().isoformat(timespec="seconds"),
            ),
        )

    def commit(self) -> None:
        self.conn.commit()


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = DEFAULT_CROSS_ENCODER_MODEL,
        *,
        batch_size: int = 16,
        device: str = "auto",
        max_length: int = 512,
        input_mode: str = "candidate_with_evidence",
        use_cache: bool = True,
        cache_path: str | Path = "data/cache/cross_encoder/cross_encoder_scores.sqlite",
    ) -> None:
        self.model_name = model_name
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.input_mode = input_mode
        self.cache = CrossEncoderScoreCache(cache_path) if use_cache else None
        self.cache_hits = 0
        self.cache_misses = 0
        self._torch = None
        self._tokenizer = None
        self._model = None
        self.device = self._resolve_device(device)

    def _resolve_device(self, requested: str) -> str:
        import torch

        self._torch = torch
        if requested == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return requested

    def _load_model(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()

    def _score_uncached(self, pairs: list[tuple[str, str]]) -> list[float]:
        self._load_model()
        assert self._torch is not None
        assert self._tokenizer is not None
        assert self._model is not None
        scores: list[float] = []
        with self._torch.no_grad():
            for start in range(0, len(pairs), self.batch_size):
                batch = pairs[start : start + self.batch_size]
                encoded = self._tokenizer(
                    [left for left, _ in batch],
                    [right for _, right in batch],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                logits = self._model(**encoded).logits
                if logits.shape[-1] == 1:
                    batch_scores = logits.squeeze(-1)
                else:
                    batch_scores = logits[:, -1]
                scores.extend(float(value) for value in batch_scores.detach().cpu().tolist())
        return scores

    def score_predictions(
        self,
        hints: tuple[str, ...],
        predictions: list[Prediction],
    ) -> dict[str, float]:
        scores: dict[str, float] = {}
        uncached_pairs: list[tuple[str, str]] = []
        uncached_meta: list[tuple[str, Prediction, str, str, str]] = []
        for prediction in predictions:
            query, document, evidence = build_cross_encoder_pair(hints, prediction, self.input_mode)
            if self.cache is None:
                self.cache_misses += 1
                uncached_pairs.append((query, document))
                uncached_meta.append(("", prediction, query, evidence, document))
                continue
            key = self.cache.make_key(
                model_name=self.model_name,
                input_mode=self.input_mode,
                query_text=query,
                candidate=prediction.candidate,
                evidence_text=evidence,
                max_length=self.max_length,
            )
            cached = self.cache.get(key)
            if cached is not None:
                self.cache_hits += 1
                scores[prediction.candidate] = cached
                continue
            self.cache_misses += 1
            uncached_pairs.append((query, document))
            uncached_meta.append((key, prediction, query, evidence, document))

        if uncached_pairs:
            computed = self._score_uncached(uncached_pairs)
            for (key, prediction, query, evidence, _document), score in zip(uncached_meta, computed):
                scores[prediction.candidate] = score
                if self.cache is not None:
                    self.cache.set(
                        key=key,
                        model_name=self.model_name,
                        input_mode=self.input_mode,
                        query_text=query,
                        candidate=prediction.candidate,
                        evidence_text=evidence,
                        score=score,
                    )
            if self.cache is not None:
                self.cache.commit()
        return scores

    def cache_stats(self) -> dict[str, str | int | float]:
        total = self.cache_hits + self.cache_misses
        return {
            "model": self.model_name,
            "path": str(self.cache.path) if self.cache is not None else "",
            "device": self.device,
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "hit_rate": f"{(self.cache_hits / total) if total else 0.0:.3f}",
        }


def rerank_shortlist(
    shortlist: list[Prediction],
    *,
    cross_encoder_scores: dict[str, float],
    shortlist_score_values: dict[str, float],
    config: CrossEncoderConfig,
) -> list[Prediction]:
    ce_norm = _minmax({item.candidate: cross_encoder_scores.get(item.candidate, 0.0) for item in shortlist})
    final_norm = _minmax({item.candidate: item.score for item in shortlist})
    shortlist_norm = _minmax({item.candidate: shortlist_score_values.get(item.candidate, 0.0) for item in shortlist})
    source_agreement = _minmax(
        {
            item.candidate: math.log1p(float((item.component_scores or {}).get("source_count", len(item.sources))))
            for item in shortlist
        }
    )
    hint_coverage = _minmax(
        {item.candidate: float((item.component_scores or {}).get("coverage", 0.0)) for item in shortlist}
    )
    weights = config.weights
    reranked: list[Prediction] = []
    for item in shortlist:
        candidate = item.candidate
        score = (
            float(weights.get("alpha", 1.0)) * ce_norm.get(candidate, 0.0)
            + float(weights.get("beta", 0.0)) * final_norm.get(candidate, 0.0)
            + float(weights.get("gamma", 0.0)) * shortlist_norm.get(candidate, 0.0)
            + float(weights.get("delta", 0.0)) * source_agreement.get(candidate, 0.0)
            + float(weights.get("eta", 0.0)) * hint_coverage.get(candidate, 0.0)
        )
        components = dict(item.component_scores or {})
        components.update(
            {
                "cross_encoder_score": cross_encoder_scores.get(candidate, 0.0),
                "cross_encoder_score_norm": ce_norm.get(candidate, 0.0),
                "cross_encoder_rerank_score": score,
            }
        )
        reranked.append(
            Prediction(
                candidate=item.candidate,
                score=score,
                evidence=item.evidence,
                sources=item.sources,
                component_scores=components,
            )
        )
    return sorted(reranked, key=lambda item: (-item.score, item.candidate))
