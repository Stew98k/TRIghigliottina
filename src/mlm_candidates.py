from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from normalize import normalize_text, tokenize
from resources import STOPWORDS


DEFAULT_MLM_MODEL = "dbmdz/bert-base-italian-xxl-cased"
CACHE_VERSION = "mlm_candidates_v2"
LEGACY_CACHE_VERSIONS = ("mlm_candidates_v2", "mlm_candidates_v1")


LEGACY_MLM_PATTERNS = {
    "legacy": {
        "source": "masked_lm",
        "patterns": [
            "{hint} {mask}",
            "{mask} {hint}",
            "{hint} di {mask}",
            "{mask} di {hint}",
            "{hint} da {mask}",
            "{mask} da {hint}",
            "{hint} in {mask}",
            "{mask} in {hint}",
            "{hint} a {mask}",
            "{mask} a {hint}",
            "{hint} per {mask}",
            "{mask} per {hint}",
            "{hint} con {mask}",
            "{mask} con {hint}",
        ],
    },
    "legacy_verbal": {
        "source": "masked_lm",
        "only_hints": {"avere", "dare", "fare", "mettere", "prendere", "tirare", "uscire"},
        "patterns": [
            "{hint} {mask}",
            "{hint} un {mask}",
            "{hint} una {mask}",
        ],
    },
}


MLM_PATTERN_GROUPS = {
    "strong": {
        "top_k": 20,
        "source": "masked_lm_preposition",
        "patterns": [
            "{hint} di {mask}",
            "{mask} di {hint}",
            "{hint} da {mask}",
            "{mask} da {hint}",
            "{hint} per {mask}",
            "{mask} per {hint}",
            "{hint} con {mask}",
            "{mask} con {hint}",
        ],
    },
    "medium": {
        "top_k": 10,
        "source": "masked_lm_preposition",
        "patterns": [
            "{hint} in {mask}",
            "{mask} in {hint}",
            "{hint} a {mask}",
            "{mask} a {hint}",
            "{hint} senza {mask}",
            "{mask} senza {hint}",
            "{hint} sotto {mask}",
            "{mask} sotto {hint}",
            "{hint} sopra {mask}",
            "{mask} sopra {hint}",
            "{hint} contro {mask}",
            "{mask} contro {hint}",
            "{hint} e {mask}",
            "{mask} e {hint}",
            "fare il {mask}",
            "fare la {mask}",
            "fare un {mask}",
            "fare una {mask}",
            "avere il {mask}",
            "avere la {mask}",
            "avere un {mask}",
            "avere una {mask}",
            "dare il {mask}",
            "dare la {mask}",
            "dare un {mask}",
            "dare una {mask}",
            "prendere il {mask}",
            "prendere la {mask}",
            "prendere un {mask}",
            "prendere una {mask}",
            "mettere il {mask}",
            "mettere la {mask}",
            "mettere un {mask}",
            "mettere una {mask}",
            "tirare il {mask}",
            "tirare la {mask}",
            "tirare un {mask}",
            "tirare una {mask}",
            "andare a {mask}",
            "andare in {mask}",
            "uscire di {mask}",
            "uscire a {mask}",
            "essere in {mask}",
            "essere di {mask}",
            "{hint} il {mask}",
            "{hint} la {mask}",
            "{hint} un {mask}",
            "{hint} una {mask}",
            "il {mask} {hint}",
            "la {mask} {hint}",
            "un {mask} {hint}",
            "una {mask} {hint}",
        ],
    },
    "weak": {
        "top_k": 5,
        "source": "masked_lm_verbal",
        "patterns": [
            "fare {mask}",
            "avere {mask}",
            "dare {mask}",
            "prendere {mask}",
            "mettere {mask}",
            "tirare {mask}",
            "essere {mask}",
            "andare {mask}",
        ],
    },
}


@dataclass(frozen=True)
class MLMCandidate:
    candidate: str
    score: float
    patterns: tuple[str, ...]
    covered_hints: tuple[str, ...]
    pattern_groups: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()


def _safe_model_name(model_name: str) -> str:
    digest = hashlib.sha1(model_name.encode("utf-8")).hexdigest()[:10]
    readable = "".join(ch if ch.isalnum() else "_" for ch in model_name).strip("_")
    return f"{readable}_{digest}"


class MLMPromptCache:
    def __init__(self, model_name: str, cache_root: Path | None = None) -> None:
        cache_root = cache_root or Path("data") / "cache" / "mlm"
        cache_root.mkdir(parents=True, exist_ok=True)
        self.path = cache_root / f"{_safe_model_name(model_name)}.sqlite"
        self.conn = sqlite3.connect(self.path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prompts (
                cache_version TEXT NOT NULL,
                model_name TEXT NOT NULL,
                prompt TEXT NOT NULL,
                predictions TEXT NOT NULL,
                PRIMARY KEY (cache_version, model_name, prompt)
            )
            """
        )
        self.conn.commit()

    def get(
        self,
        model_name: str,
        prompt: str,
        cache_version: str = CACHE_VERSION,
    ) -> list[dict] | None:
        row = self.conn.execute(
            """
            SELECT predictions
            FROM prompts
            WHERE cache_version = ? AND model_name = ? AND prompt = ?
            """,
            (cache_version, model_name, prompt),
        ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def set(self, model_name: str, prompt: str, predictions: list[dict]) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO prompts(cache_version, model_name, prompt, predictions)
            VALUES (?, ?, ?, ?)
            """,
            (CACHE_VERSION, model_name, prompt, json.dumps(predictions, ensure_ascii=False)),
        )
        self.conn.commit()


def _cache_key(
    *,
    prompt: str,
    normalized_hint: str,
    pattern: str,
    pattern_group: str,
    top_k: int,
    original_hint: str | None = None,
    expanded_hint: str | None = None,
    source_prefix: str = "masked_lm",
) -> str:
    return json.dumps(
        {
            "prompt": prompt,
            "normalized_hint": normalized_hint,
            "pattern": pattern,
            "pattern_group": pattern_group,
            "top_k": int(top_k),
            "original_hint": original_hint or normalized_hint,
            "expanded_hint": expanded_hint or "",
            "source_prefix": source_prefix,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


class MLMCandidateGenerator:
    def __init__(
        self,
        model_name: str = DEFAULT_MLM_MODEL,
        top_k: int = 5,
        expanded_patterns: bool = False,
        group_top_k: dict[str, int] | None = None,
        cache_root: Path | None = None,
        use_cache: bool = True,
    ) -> None:
        try:
            from transformers import pipeline
            from transformers import logging as transformers_logging
        except ImportError as exc:
            raise ImportError(
                "Missing optional dependency 'transformers'. "
                "Install deep learning requirements with: "
                "pip install -r requirements-dl.txt"
            ) from exc

        self.model_name = model_name
        self.top_k = top_k
        self.expanded_patterns = expanded_patterns
        self.group_top_k = group_top_k or {}
        max_top_k = max([top_k, *self.group_top_k.values(), 20 if expanded_patterns else top_k])
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        transformers_logging.set_verbosity_error()
        self.fill_mask = pipeline("fill-mask", model=model_name, top_k=max_top_k)
        self.mask_token = self.fill_mask.tokenizer.mask_token
        self.cache = MLMPromptCache(model_name, cache_root=cache_root) if use_cache else None
        self.cache_hits = 0
        self.cache_misses = 0
        self.cache_legacy_hits = 0

    def generate(
        self,
        hints: tuple[str, ...],
        hint_origins: dict[str, str] | None = None,
        source_prefix: str = "masked_lm",
    ) -> dict[str, MLMCandidate]:
        by_candidate: dict[str, dict] = {}
        normalized_hints = [normalize_text(hint) for hint in hints]
        hint_tokens = {token for hint in normalized_hints for token in tokenize(hint)}
        normalized_origins = {
            normalize_text(hint): normalize_text(origin)
            for hint, origin in (hint_origins or {}).items()
        }

        for hint in normalized_hints:
            if not hint or hint in STOPWORDS:
                continue
            for pattern_info in self._patterns_for_hint(hint):
                prompt = pattern_info["prompt"]
                origin = normalized_origins.get(hint)
                predictions = self._predict(
                    prompt=str(prompt),
                    top_k=int(pattern_info["top_k"]),
                    normalized_hint=hint,
                    pattern=str(pattern_info["template"]),
                    pattern_group=str(pattern_info["group"]),
                    original_hint=origin or hint,
                    expanded_hint=hint if origin and origin != hint else None,
                    source_prefix=source_prefix,
                )
                for prediction in predictions:
                    candidate = self._clean_prediction(prediction.get("token_str", ""))
                    if not self._accept_candidate(candidate, hint_tokens):
                        continue
                    score = float(prediction.get("score", 0.0))
                    item = by_candidate.setdefault(
                        candidate,
                        {
                            "score": 0.0,
                            "patterns": set(),
                            "covered_hints": set(),
                            "pattern_groups": set(),
                            "sources": set(),
                        },
                    )
                    item["score"] += score
                    if origin and origin != hint:
                        item["patterns"].add(f"{origin}=>{hint} | {prompt} -> {candidate}")
                    else:
                        item["patterns"].add(f"{prompt} -> {candidate}")
                    item["covered_hints"].add(origin or hint)
                    item["pattern_groups"].add(str(pattern_info["group"]))
                    source = str(pattern_info["source"])
                    if source_prefix != "masked_lm":
                        source = source.replace("masked_lm", source_prefix, 1)
                    item["sources"].add(source)

        return {
            candidate: MLMCandidate(
                candidate=candidate,
                score=data["score"],
                patterns=tuple(sorted(data["patterns"])),
                covered_hints=tuple(sorted(data["covered_hints"])),
                pattern_groups=tuple(sorted(data["pattern_groups"])),
                sources=tuple(sorted(data["sources"])),
            )
            for candidate, data in by_candidate.items()
        }

    def diagnose_candidate(self, hints: tuple[str, ...], candidate: str) -> dict[str, object]:
        """Trace whether a gold candidate appears in cached/raw MLM top-k predictions."""
        target = normalize_text(candidate)
        normalized_hints = [normalize_text(hint) for hint in hints]
        hint_tokens = {token for hint in normalized_hints for token in tokenize(hint)}
        raw_patterns = []
        accepted_patterns = []
        rejected_reasons = set()

        for hint in normalized_hints:
            if not hint or hint in STOPWORDS:
                continue
            for pattern_info in self._patterns_for_hint(hint):
                prompt = pattern_info["prompt"]
                for prediction in self._predict(
                    prompt=str(prompt),
                    top_k=int(pattern_info["top_k"]),
                    normalized_hint=hint,
                    pattern=str(pattern_info["template"]),
                    pattern_group=str(pattern_info["group"]),
                ):
                    predicted = self._clean_prediction(prediction.get("token_str", ""))
                    if predicted != target:
                        continue
                    raw_patterns.append(f"{prompt} -> {predicted}")
                    reason = self._reject_reason(predicted, hint_tokens)
                    if reason:
                        rejected_reasons.add(reason)
                    else:
                        accepted_patterns.append(f"{prompt} -> {predicted}")

        return {
            "raw_found": bool(raw_patterns),
            "accepted_found": bool(accepted_patterns),
            "raw_patterns": tuple(sorted(set(raw_patterns))),
            "accepted_patterns": tuple(sorted(set(accepted_patterns))),
            "rejected_reasons": tuple(sorted(rejected_reasons)),
        }

    def cache_stats(self) -> dict[str, int | str]:
        total = self.cache_hits + self.cache_misses
        return {
            "model": self.model_name,
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "legacy_hits": self.cache_legacy_hits,
            "hit_rate": f"{(self.cache_hits / total):.3f}" if total else "0.000",
            "path": str(self.cache.path) if self.cache else "",
        }

    def _pattern_groups(self) -> dict[str, dict]:
        if not self.expanded_patterns:
            return {
                name: {**config, "top_k": self.top_k}
                for name, config in LEGACY_MLM_PATTERNS.items()
            }
        groups = {}
        for name, config in MLM_PATTERN_GROUPS.items():
            groups[name] = {**config, "top_k": self.group_top_k.get(name, config["top_k"])}
        return groups

    def _patterns_for_hint(self, hint: str) -> list[dict[str, str | int]]:
        mask = self.mask_token
        patterns = []
        seen = set()
        for group, config in self._pattern_groups().items():
            only_hints = config.get("only_hints")
            if only_hints and hint not in only_hints:
                continue
            for template in config["patterns"]:
                prompt = template.format(hint=hint, mask=mask)
                if prompt in seen:
                    continue
                seen.add(prompt)
                source = config.get("source", "masked_lm")
                if self.expanded_patterns and group == "medium" and "{hint}" not in template:
                    source = "masked_lm_verbal"
                if self.expanded_patterns and group == "medium" and any(
                    article_pattern in template
                    for article_pattern in ("{hint} il", "{hint} la", "{hint} un", "il {mask}", "la {mask}", "un {mask}", "una {mask}")
                ):
                    source = "masked_lm_nominal"
                patterns.append(
                    {
                        "prompt": prompt,
                        "template": template,
                        "group": group,
                        "source": str(source),
                        "top_k": int(config["top_k"]),
                    }
                )
        return patterns

    def _predict(
        self,
        prompt: str,
        top_k: int | None = None,
        normalized_hint: str = "",
        pattern: str = "",
        pattern_group: str = "",
        original_hint: str | None = None,
        expanded_hint: str | None = None,
        source_prefix: str = "masked_lm",
    ) -> list[dict]:
        requested_top_k = top_k or self.top_k
        key = _cache_key(
            prompt=prompt,
            normalized_hint=normalized_hint,
            pattern=pattern or prompt,
            pattern_group=pattern_group or "legacy",
            top_k=requested_top_k,
            original_hint=original_hint,
            expanded_hint=expanded_hint,
            source_prefix=source_prefix,
        )
        if self.cache:
            cached = self.cache.get(self.model_name, key)
            if cached is not None:
                self.cache_hits += 1
                return cached[:requested_top_k]

            legacy_cached = self._get_legacy_cached_predictions(prompt, requested_top_k)
            if legacy_cached is not None:
                self.cache_hits += 1
                self.cache_legacy_hits += 1
                self.cache.set(self.model_name, key, legacy_cached)
                return legacy_cached[:requested_top_k]

        predictions = self.fill_mask(prompt)
        cleaned = [
            {"token_str": item.get("token_str", ""), "score": float(item.get("score", 0.0))}
            for item in predictions
        ]
        if self.cache:
            self.cache.set(self.model_name, key, cleaned)
        self.cache_misses += 1
        return cleaned[:requested_top_k]

    def _get_legacy_cached_predictions(
        self,
        prompt: str,
        requested_top_k: int,
    ) -> list[dict] | None:
        if not self.cache:
            return None
        for version in LEGACY_CACHE_VERSIONS:
            cached = self.cache.get(self.model_name, prompt, cache_version=version)
            if cached is not None and len(cached) >= requested_top_k:
                return cached
        return None

    @staticmethod
    def _clean_prediction(token: str) -> str:
        token = token.replace("##", "")
        return normalize_text(token)

    @staticmethod
    def _accept_candidate(candidate: str, hint_tokens: set[str]) -> bool:
        return MLMCandidateGenerator._reject_reason(candidate, hint_tokens) == ""

    @staticmethod
    def _reject_reason(candidate: str, hint_tokens: set[str]) -> str:
        tokens = tokenize(candidate)
        if len(tokens) != 1:
            return "not_single_token"
        token = tokens[0]
        if token in {"unk", "unused"}:
            return "unknown_token"
        if token in hint_tokens or token in STOPWORDS:
            return "hint_or_stopword"
        if len(token) < 3 or token.isdigit():
            return "too_short_or_digit"
        if not token.isalpha():
            return "not_alpha"
        return ""
