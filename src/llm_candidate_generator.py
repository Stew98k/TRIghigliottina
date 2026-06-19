from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

from normalize import normalize_text, tokenize
from resources import STOPWORDS


DEFAULT_LLM_ENDPOINT = "http://localhost:8080/v1/chat/completions"
DEFAULT_LLM_MODEL = "local-qwen"
PROMPT_VERSION = "v4"
CACHE_VERSION = "llm_candidates_v4"
GENERIC_CANDIDATES = {
    "cosa",
    "fatto",
    "modo",
    "parte",
    "persona",
    "parola",
    "tempo",
    "tipo",
    "volta",
}


@dataclass(frozen=True)
class LLMCandidate:
    candidate: str
    evidence: tuple[str, ...]
    covered_hints: tuple[str, ...]
    raw_candidate: str
    parse_status: str


@dataclass(frozen=True)
class LLMParseResult:
    candidates: dict[str, LLMCandidate]
    status: str
    error: str = ""


def _strip_markdown_fence(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _safe_json_block(text: str) -> str:
    text = _strip_markdown_fence(text)
    if text.startswith(("{", "[")) and text.endswith(("}", "]")):
        return text
    start_candidates = [idx for idx in (text.find("{"), text.find("[")) if idx >= 0]
    if not start_candidates:
        return text
    start = min(start_candidates)
    end = max(text.rfind("}"), text.rfind("]"))
    if end > start:
        return text[start : end + 1]
    return text


def _iter_balanced_json_blocks(text: str) -> list[str]:
    text = _strip_markdown_fence(text)
    blocks: list[str] = []
    stack: list[str] = []
    start: int | None = None
    in_string = False
    escape = False
    for index, char in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char in "{[":
            if not stack:
                start = index
            stack.append(char)
            continue
        if char in "}]":
            if not stack:
                continue
            opening = stack.pop()
            if (opening, char) not in {("{", "}"), ("[", "]")}:
                stack = []
                start = None
                continue
            if not stack and start is not None:
                blocks.append(text[start : index + 1])
                start = None
    return blocks


def _candidate_objects_from_partial_json(text: str) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    pattern = re.compile(
        r'"candidate"\s*:\s*"(?P<candidate>[^"]+)".*?"evidence"\s*:\s*\[(?P<evidence>.*?)\]',
        re.DOTALL,
    )
    for match in pattern.finditer(text):
        evidence = re.findall(r'"([^"]{1,120})"', match.group("evidence"))
        objects.append({"candidate": match.group("candidate"), "evidence": evidence[:3]})
    return objects


def _candidate_items(data: Any) -> tuple[list[Any], str]:
    if isinstance(data, list):
        return data, "direct_array"
    if not isinstance(data, dict):
        return [], "root_not_object_or_array"
    for key in ("candidates", "candidate", "candidati", "risposte", "solutions", "soluzioni"):
        value = data.get(key)
        if isinstance(value, list):
            return value, key
        if isinstance(value, dict):
            return [value], key
    return [], "missing_candidates_key"


def _normalize_candidate(candidate: str) -> str:
    tokens = tokenize(candidate.strip(" \t\r\n.,;:!?()[]{}\"'`"))
    if len(tokens) != 1:
        return ""
    return tokens[0]


def _valid_candidate(candidate: str, hint_tokens: set[str]) -> bool:
    if not candidate or candidate in hint_tokens:
        return False
    if candidate in STOPWORDS or candidate in GENERIC_CANDIDATES:
        return False
    if len(candidate) < 2 or candidate.isdigit():
        return False
    return bool(re.fullmatch(r"[a-z0-9]+", candidate))


def _clean_evidence(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = [str(item) for item in value]
    else:
        items = []
    cleaned: list[str] = []
    seen = set()
    for item in items:
        text = " ".join(str(item).strip().split())
        if not text or len(text) > 120:
            continue
        normalized = normalize_text(text)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        cleaned.append(text)
        if len(cleaned) >= 3:
            break
    return tuple(cleaned)


def _clean_covered_hints(value: Any, hint_tokens: set[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        raw_items = [value]
    elif isinstance(value, list):
        raw_items = [str(item) for item in value]
    else:
        raw_items = []
    covered: list[str] = []
    seen = set()
    for item in raw_items:
        tokens = tokenize(item)
        if len(tokens) != 1:
            continue
        token = tokens[0]
        if token not in hint_tokens or token in seen:
            continue
        seen.add(token)
        covered.append(token)
        if len(covered) >= 5:
            break
    return tuple(covered)


def _build_candidates(
    items: list[Any],
    hint_tokens: set[str],
    status: str,
) -> dict[str, LLMCandidate]:
    candidates: dict[str, LLMCandidate] = {}
    for item in items:
        if not isinstance(item, dict) or "candidate" not in item:
            continue
        raw_candidate = str(item.get("candidate", ""))
        normalized = _normalize_candidate(raw_candidate)
        if not _valid_candidate(normalized, hint_tokens):
            continue
        evidence = _clean_evidence(item.get("evidence", []))
        covered_hints = _clean_covered_hints(item.get("covered_hints", []), hint_tokens)
        candidates.setdefault(
            normalized,
            LLMCandidate(
                candidate=normalized,
                evidence=evidence,
                covered_hints=covered_hints,
                raw_candidate=raw_candidate,
                parse_status=status,
            ),
        )
    return candidates


def parse_llm_response(raw_response: str, hint_tokens: set[str]) -> LLMParseResult:
    attempts = [
        ("ok", raw_response),
        ("ok_extracted_json", _safe_json_block(raw_response)),
    ]
    attempts.extend(("ok_balanced_json", block) for block in _iter_balanced_json_blocks(raw_response))

    last_error = ""
    for status, text in attempts:
        if not text.strip():
            continue
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            last_error = f"json_decode:{exc.msg}:pos={exc.pos}"
            continue
        items, root_key = _candidate_items(data)
        if not items:
            if root_key not in {"missing_candidates_key", "root_not_object_or_array"}:
                return LLMParseResult({}, "empty_candidates", root_key)
            last_error = root_key
            continue
        candidates = _build_candidates(items, hint_tokens, status)
        if candidates:
            return LLMParseResult(candidates, status, "")
        return LLMParseResult({}, "empty_candidates", "no_valid_candidates")

    partial_items = _candidate_objects_from_partial_json(raw_response)
    if partial_items:
        candidates = _build_candidates(partial_items, hint_tokens, "ok_partial_candidates")
        if candidates:
            return LLMParseResult(
                candidates,
                "ok_partial_candidates",
                "recovered_candidate_objects_from_truncated_json",
            )
    return LLMParseResult({}, "parse_error", last_error or "unparseable_response")


def build_prompt(hints: tuple[str, ...], max_candidates: int) -> str:
    hint_text = ", ".join(hints)
    return f"""Restituisci SOLO JSON valido. Nessun markdown. Nessun commento. Nessuna spiegazione.

Schema obbligatorio:
{{"candidates":[{{"candidate":"parola","covered_hints":["indizio1","indizio2"],"evidence":["breve evidenza"]}}]}}

Genera da 1 a {max_candidates} possibili parole-soluzione per un gioco di associazioni.

Indizi: {hint_text}

Regole:
- candidate deve essere UNA sola parola italiana;
- ogni candidate deve collegarsi ad almeno 2 indizi, meglio 3 o più;
- covered_hints deve contenere solo indizi presenti nella lista;
- evidence deve essere una lista di massimo 3 stringhe brevi;
- se non sei sicuro, proponi comunque candidati plausibili;
- non usare gli indizi stessi come candidate;
- non scrivere testo fuori dal JSON;
- non usare markdown;
- non scegliere una sola risposta finale;
- non inserire frasi come candidate."""


class LLMCandidateCache:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_candidate_generations (
                key TEXT PRIMARY KEY,
                model_name TEXT,
                backend TEXT,
                endpoint TEXT,
                prompt_version TEXT,
                hints_key TEXT,
                prompt TEXT,
                raw_response TEXT,
                parsed_json TEXT,
                created_at TEXT,
                temperature REAL,
                max_candidates INTEGER,
                status TEXT,
                error TEXT
            )
            """
        )
        self.conn.commit()

    def make_key(
        self,
        *,
        model_name: str,
        backend: str,
        endpoint: str,
        prompt_version: str,
        hints: tuple[str, ...],
        temperature: float,
        max_candidates: int,
        max_tokens: int,
    ) -> tuple[str, str]:
        hints_key = " | ".join(normalize_text(hint) for hint in hints)
        payload = {
            "cache_version": CACHE_VERSION,
            "model_name": model_name,
            "backend": backend,
            "endpoint": endpoint,
            "prompt_version": prompt_version,
            "hints_key": hints_key,
            "temperature": float(temperature),
            "max_candidates": int(max_candidates),
            "max_tokens": int(max_tokens),
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest(), hints_key

    def get(self, key: str) -> dict[str, str] | None:
        row = self.conn.execute(
            """
            SELECT raw_response, parsed_json, status, error
            FROM llm_candidate_generations
            WHERE key = ?
            """,
            (key,),
        ).fetchone()
        if row is None:
            return None
        return {
            "raw_response": row[0] or "",
            "parsed_json": row[1] or "",
            "status": row[2] or "",
            "error": row[3] or "",
        }

    def set(
        self,
        *,
        key: str,
        model_name: str,
        backend: str,
        endpoint: str,
        prompt_version: str,
        hints_key: str,
        prompt: str,
        raw_response: str,
        parsed_json: str,
        temperature: float,
        max_candidates: int,
        status: str,
        error: str = "",
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO llm_candidate_generations
            (key, model_name, backend, endpoint, prompt_version, hints_key, prompt,
             raw_response, parsed_json, created_at, temperature, max_candidates, status, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key,
                model_name,
                backend,
                endpoint,
                prompt_version,
                hints_key,
                prompt,
                raw_response,
                parsed_json,
                datetime.now().isoformat(timespec="seconds"),
                float(temperature),
                int(max_candidates),
                status,
                error,
            ),
        )
        self.conn.commit()


class LLMCandidateGenerator:
    def __init__(
        self,
        *,
        backend: str = "llama_cpp_server",
        model_name: str = DEFAULT_LLM_MODEL,
        endpoint: str = DEFAULT_LLM_ENDPOINT,
        max_candidates: int = 30,
        temperature: float = 0.2,
        timeout: int = 60,
        max_tokens: int = 256,
        cache_path: str | Path = "data/cache/llm_candidates/llm_candidates.sqlite",
        use_cache: bool = True,
        prompt_version: str = PROMPT_VERSION,
    ) -> None:
        self.backend = backend
        self.model_name = model_name
        self.endpoint = endpoint
        self.max_candidates = int(max_candidates)
        self.temperature = float(temperature)
        self.timeout = int(timeout)
        self.max_tokens = int(max_tokens)
        self.prompt_version = prompt_version
        self.cache = LLMCandidateCache(cache_path) if use_cache else None
        self.cache_hits = 0
        self.cache_misses = 0
        self.parse_errors = 0
        self.empty_candidates = 0
        self.timeout_errors = 0
        self.server_errors = 0

    def generate(self, hints: tuple[str, ...]) -> dict[str, LLMCandidate]:
        hint_tokens = {token for hint in hints for token in tokenize(hint)}
        prompt = build_prompt(hints, self.max_candidates)
        key = hints_key = ""
        if self.cache is not None:
            key, hints_key = self.cache.make_key(
                model_name=self.model_name,
                backend=self.backend,
                endpoint=self.endpoint,
                prompt_version=self.prompt_version,
                hints=hints,
                temperature=self.temperature,
                max_candidates=self.max_candidates,
                max_tokens=self.max_tokens,
            )
            cached = self.cache.get(key)
            if cached is not None:
                self.cache_hits += 1
                result = parse_llm_response(cached["parsed_json"] or cached["raw_response"], hint_tokens)
                if result.status == "parse_error":
                    self.parse_errors += 1
                elif result.status == "empty_candidates":
                    self.empty_candidates += 1
                return result.candidates

        self.cache_misses += 1
        raw_response = ""
        parsed_json = ""
        status = "ok"
        error = ""
        try:
            raw_response = self._request(prompt)
            result = parse_llm_response(raw_response, hint_tokens)
            parsed = result.candidates
            status = result.status
            error = result.error
            parsed_json = json.dumps(
                {
                    "candidates": [
                        {
                            "candidate": item.candidate,
                            "covered_hints": list(item.covered_hints),
                            "evidence": list(item.evidence),
                        }
                        for item in parsed.values()
                    ]
                },
                ensure_ascii=False,
            )
            if result.status == "parse_error":
                self.parse_errors += 1
            elif result.status == "empty_candidates":
                self.empty_candidates += 1
        except requests.Timeout as exc:
            parsed = {}
            status = "timeout_error"
            error = str(exc)
            self.timeout_errors += 1
        except requests.RequestException as exc:
            parsed = {}
            status = "server_error"
            error = str(exc)
            self.server_errors += 1

        if self.cache is not None:
            self.cache.set(
                key=key,
                model_name=self.model_name,
                backend=self.backend,
                endpoint=self.endpoint,
                prompt_version=self.prompt_version,
                hints_key=hints_key,
                prompt=prompt,
                raw_response=raw_response,
                parsed_json=parsed_json,
                temperature=self.temperature,
                max_candidates=self.max_candidates,
                status=status,
                error=error,
            )
        return parsed

    def _request(self, prompt: str) -> str:
        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": "Rispondi sempre e solo con un oggetto JSON valido.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "top_p": 0.9,
            "max_tokens": self.max_tokens,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        response = requests.post(self.endpoint, json=payload, timeout=self.timeout)
        if response.status_code >= 400 and "response_format" in payload:
            payload.pop("response_format", None)
            response = requests.post(self.endpoint, json=payload, timeout=self.timeout)
        response.raise_for_status()
        data = response.json()
        message = data.get("choices", [{}])[0].get("message", {})
        content = str(message.get("content") or "").strip()
        if content:
            return content
        if "content" in data:
            return str(data.get("content") or "").strip()
        return str(message.get("reasoning_content") or "").strip()

    def cache_stats(self) -> dict[str, int | str]:
        total = self.cache_hits + self.cache_misses
        hit_rate = self.cache_hits / total if total else 0.0
        return {
            "backend": self.backend,
            "model": self.model_name,
            "endpoint": self.endpoint,
            "path": str(self.cache.path) if self.cache is not None else "",
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "hit_rate": f"{hit_rate:.3f}",
            "parse_errors": self.parse_errors,
            "empty_candidates": self.empty_candidates,
            "timeout_errors": self.timeout_errors,
            "server_errors": self.server_errors,
        }
