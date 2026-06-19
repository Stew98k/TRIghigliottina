from __future__ import annotations

import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path
from string import punctuation

from normalize import normalize_text, tokenize
from resources import Expression, STOPWORDS, _make_expression


NGRAM_STOPWORDS = STOPWORDS | {
    "ad",
    "ai",
    "agli",
    "alle",
    "dei",
    "dello",
    "della",
    "delle",
    "nel",
    "nello",
    "nella",
    "nelle",
    "sul",
    "sui",
    "sull",
    "sullo",
    "sulla",
    "col",
    "coi",
    "senza",
    "l",
    "ci",
    "io",
    "loro",
    "me",
    "mi",
    "noi",
    "possa",
    "possano",
    "posso",
    "possono",
    "puo",
    "puoi",
    "se",
    "si",
    "te",
    "ti",
    "tu",
    "vi",
    "mia",
    "mio",
    "mie",
    "miei",
    "sua",
    "suo",
    "sue",
    "suoi",
    "tua",
    "tuo",
    "tue",
    "tuoi",
    "nostra",
    "nostro",
    "vostra",
    "vostro",
}
HARD_INTERNAL_STOPWORDS = {
    "che",
    "ci",
    "e",
    "ha",
    "hanno",
    "ho",
    "io",
    "la",
    "lo",
    "mia",
    "non",
    "poi",
    "possa",
    "possano",
    "posso",
    "possono",
    "si",
    "sua",
    "suo",
    "ti",
    "un",
    "una",
    "uno",
}
WEAK_CONTEXT_WORDS = {
    "caffe",
    "caffettiera",
    "fischiare",
    "hanno",
    "sentito",
    "sibilo",
    "stiano",
}
WEAK_STARTERS = {
    "funziona",
    "lasciata",
    "muovono",
    "rimuova",
    "sentito",
}
GENERIC_EVIDENCE_PATTERNS = {
    "dare vita",
    "mondo del lavoro",
    "nuova vita",
    "prima di tutto",
    "prima volta",
    "vita di tutti",
}
GENERIC_CONTEXT_TERMS = {
    "cosa",
    "mondo",
    "nuova",
    "nuove",
    "nuovi",
    "parole",
    "prima",
    "tutti",
    "tutto",
}
EDITORIAL_CLUSTER_TERMS = {
    "crisi",
    "economiche",
    "evidenziati",
    "giornali",
    "stiano",
}
USEFUL_PREPOSITIONS = {"a", "al", "alla", "allo", "con", "da", "dal", "dalla", "dalle", "de", "dei", "del", "dell", "della", "delle", "di", "per", "sul", "sulla"}
COMMON_VERBS = {"andare", "avere", "chiudere", "dare", "essere", "far", "fare", "mettere", "prendere", "quadrare", "tirare"}

EXTERNAL_CORPUS_SOURCE = "external_corpus_ngram"
PATTERN_PREPOSITIONS = {"di", "da", "per", "con"}


MANUAL_NGRAM_EXPRESSIONS = [
    "pinza per capelli",
    "pinza freno",
    "pinza dei freni",
    "pinza per spaghetti",
    "lampada a pinza",
    "tramonto della vita",
    "aspettare il tramonto",
    "luce del tramonto",
    "tramonto delle civilta",
    "chiudere il cerchio",
    "cerchio della vita",
    "occhi a cerchio",
    "metallo in lega",
    "pacco sorpresa",
    "pacco regalo",
    "pacco consegna",
    "tirare un pacco",
    "antenna a stilo",
    "antenna marconi",
    "antenna radio",
    "antenna sul tetto",
    "antenna di ingresso",
    "vecchie lire",
    "cambiare lire",
    "carta moneta",
    "carta banconota",
    "due lire",
]


def _candidate_token(token: str, hint: str) -> bool:
    return (
        token
        and token != hint
        and token not in NGRAM_STOPWORDS
        and token not in punctuation
        and len(token) > 1
        and token.isalpha()
    )


def _clean_ngram_text(text: str) -> str:
    if "\t" in text:
        _, text = text.split("\t", 1)
    return text


def build_ngram_index(corpus_paths, n_values=(2, 3, 4)) -> dict[str, list[str]]:
    expressions = []
    for path in corpus_paths:
        path = Path(path)
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                tokens = tokenize(line)
                for n in n_values:
                    for i in range(0, max(0, len(tokens) - n + 1)):
                        expressions.append(" ".join(tokens[i : i + n]))
    return _index_expressions(expressions)


def build_ngram_index_from_expressions(
    expressions: list[Expression],
    n_values=(2, 3, 4),
    include_seed_misses: bool = False,
) -> dict[str, list[str]]:
    ngrams = [
        {"text": expression, "source": "corpus_ngram_seed"}
        for expression in MANUAL_NGRAM_EXPRESSIONS
    ] if include_seed_misses else []
    for expression in expressions:
        tokens = list(expression.tokens)
        if 2 <= len(tokens) <= max(n_values):
            ngrams.append({"text": expression.text, "source": "corpus_ngram"})
        for n in n_values:
            for i in range(0, max(0, len(tokens) - n + 1)):
                ngrams.append({"text": " ".join(tokens[i : i + n]), "source": "corpus_ngram"})
    return _index_expressions(ngrams)


def _index_expressions(expressions: list[str | dict[str, str]]) -> dict[str, list[str]]:
    index: dict[str, list[str]] = defaultdict(list)
    seen_by_token: dict[str, set[str]] = defaultdict(set)
    for item in expressions:
        expression = item["text"] if isinstance(item, dict) else item
        source = item.get("source", "corpus_ngram") if isinstance(item, dict) else "corpus_ngram"
        normalized = normalize_text(expression)
        tokens = tokenize(normalized)
        if len(tokens) < 2:
            continue
        text = f"{source}\t{' '.join(tokens)}"
        for token in set(tokens):
            if token in NGRAM_STOPWORDS:
                continue
            if text in seen_by_token[token]:
                continue
            seen_by_token[token].add(text)
            index[token].append(text)
    return dict(index)


def load_ngram_index(index_path) -> dict[str, list[str]]:
    with Path(index_path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_ngram_index(index: dict[str, list[str]], index_path) -> None:
    path = Path(index_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(index, handle, ensure_ascii=False, indent=2, sort_keys=True)


def retrieve_expressions_for_hint(
    hint,
    index: dict[str, list[str]],
    max_results: int = 100,
) -> list[str]:
    return list(index.get(normalize_text(hint), []))[:max_results]


def extract_candidates_from_expression(expression, hint) -> set[str]:
    normalized_hint = normalize_text(hint)
    expression = _clean_ngram_text(expression)
    tokens = tokenize(expression)
    return extract_candidates_from_tokens(tokens, normalized_hint)


def extract_candidates_from_tokens(tokens: list[str], hint: str) -> set[str]:
    normalized_hint = normalize_text(hint)
    candidates = set()
    for i, token in enumerate(tokens):
        if token != normalized_hint:
            continue
        # X PREP hint / hint PREP X
        if i >= 2 and tokens[i - 1] in PATTERN_PREPOSITIONS:
            candidate = tokens[i - 2]
            if _candidate_token(candidate, normalized_hint):
                candidates.add(candidate)
        if i + 2 < len(tokens) and tokens[i + 1] in PATTERN_PREPOSITIONS:
            candidate = tokens[i + 2]
            if _candidate_token(candidate, normalized_hint):
                candidates.add(candidate)
        # X hint / hint X
        for j in (i - 1, i + 1):
            if 0 <= j < len(tokens):
                candidate = tokens[j]
                if _candidate_token(candidate, normalized_hint):
                    candidates.add(candidate)
    if candidates:
        return candidates
    return {
        token for token in tokens if _candidate_token(token, normalized_hint)
    }


def is_seed_expression(expression: str) -> bool:
    return expression.startswith("corpus_ngram_seed\t")


def expression_to_evidence(expression: str) -> Expression:
    if "\t" in expression:
        source, text = expression.split("\t", 1)
    else:
        source, text = "corpus_ngram", expression
    return _make_expression(source, text)


class ExternalCorpusNgramIndex:
    def __init__(
        self,
        index_path: str | Path,
        ranking: str = "frequency",
        oversample_per_hint: int = 300,
    ) -> None:
        self.path = Path(index_path)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.corpus_name = self._metadata().get("corpus_name", self.path.stem)
        self.ranking = ranking
        self.oversample_per_hint = int(oversample_per_hint)
        self._token_frequency_cache: dict[str, int] = {}

    def _metadata(self) -> dict[str, str]:
        try:
            rows = self.conn.execute("SELECT key, value FROM metadata").fetchall()
        except sqlite3.Error:
            return {}
        return {str(row["key"]): str(row["value"]) for row in rows}

    def metadata(self) -> dict[str, str]:
        data = self._metadata()
        data.setdefault("corpus_name", self.corpus_name)
        data.setdefault("index_path", str(self.path))
        return data

    def retrieve(self, hint: str, max_results: int = 100) -> list[dict[str, object]]:
        token = normalize_text(hint)
        limit = int(max_results)
        if self.ranking == "association":
            limit = max(limit, self.oversample_per_hint)
        rows = self.conn.execute(
            """
            SELECT n.id, n.ngram_text, n.normalized_text, n.n, n.frequency, n.corpus_name
            FROM token_index ti
            JOIN ngrams n ON n.id = ti.ngram_id
            WHERE ti.token = ?
            ORDER BY n.frequency DESC, n.n ASC, n.normalized_text ASC
            LIMIT ?
            """,
            (token, limit),
        ).fetchall()
        items = [dict(row) for row in rows]
        if self.ranking != "association":
            return items
        for item in items:
            tokens = tokenize(str(item.get("normalized_text") or item.get("ngram_text") or ""))
            item["external_internal_score"] = external_internal_score(
                tokens=tokens,
                hint=token,
                frequency=float(item.get("frequency", 1.0)),
                token_frequency=self.token_frequency,
            )
        items.sort(
            key=lambda item: (
                -float(item.get("external_internal_score", 0.0)),
                -float(item.get("frequency", 0.0)),
                int(item.get("n", 0)),
                str(item.get("normalized_text", "")),
            )
        )
        return items[: int(max_results)]

    def token_frequency(self, token: str) -> int:
        token = normalize_text(token)
        if token not in self._token_frequency_cache:
            row = self.conn.execute(
                "SELECT COUNT(*) AS count FROM token_index WHERE token = ?",
                (token,),
            ).fetchone()
            self._token_frequency_cache[token] = int(row["count"] if row else 0)
        return self._token_frequency_cache[token]


def load_external_corpus_index(
    index_path: str | Path,
    ranking: str = "frequency",
    oversample_per_hint: int = 300,
) -> ExternalCorpusNgramIndex:
    return ExternalCorpusNgramIndex(
        index_path,
        ranking=ranking,
        oversample_per_hint=oversample_per_hint,
    )


def external_expression_to_evidence(row: dict[str, object]) -> Expression:
    text = str(row.get("normalized_text") or row.get("ngram_text") or "")
    return _make_expression(EXTERNAL_CORPUS_SOURCE, text)


def external_candidate_weight(frequency: int | float) -> float:
    return 1.0 + min(4.0, math.log1p(float(frequency)))


def _looks_like_infinitive(token: str) -> bool:
    return token.endswith(("are", "ere", "ire"))


def _has_useful_shape(tokens: list[str], content: list[str]) -> bool:
    if any(token in USEFUL_PREPOSITIONS for token in tokens[1:-1]):
        return True
    if len(content) >= 2 and content[0] in COMMON_VERBS:
        return True
    if len(tokens) == 2 and (
        tokens[0] in COMMON_VERBS
        or tokens[0].endswith(("oso", "osa", "ivo", "iva", "ale", "ile"))
        or tokens[1].endswith(("oso", "osa", "ivo", "iva", "ale", "ile"))
    ):
        return True
    if len(tokens) == 2 and tokens[0].endswith(("e", "a", "i")) and tokens[1].endswith(("e", "a", "i")):
        return True
    return len(tokens) >= 3


def strong_pattern_score(tokens: list[str], hint: str) -> float:
    hint = normalize_text(hint)
    best = 0.0
    for i, token in enumerate(tokens):
        if token != hint:
            continue
        if i >= 2 and tokens[i - 1] in PATTERN_PREPOSITIONS:
            best = max(best, 1.0)
        if i + 2 < len(tokens) and tokens[i + 1] in PATTERN_PREPOSITIONS:
            best = max(best, 1.0)
        if i > 0 and i + 1 < len(tokens):
            best = max(best, 0.7)
        if i > 0 or i + 1 < len(tokens):
            best = max(best, 0.5)
    content = [token for token in tokens if token not in NGRAM_STOPWORDS]
    if content and content[0] in COMMON_VERBS and len(content) >= 2:
        best = max(best, 0.8)
    return best


def generic_evidence_penalty(tokens: list[str], hint: str) -> float:
    text = " ".join(tokens)
    penalty = 0.0
    if text in GENERIC_EVIDENCE_PATTERNS:
        penalty += 0.45
    content = [token for token in tokens if token not in NGRAM_STOPWORDS]
    if len(content) <= 2 and any(token in GENERIC_CONTEXT_TERMS for token in content):
        penalty += 0.20
    if hint == "carta" and any(token in EDITORIAL_CLUSTER_TERMS for token in tokens):
        penalty += 0.45
    elif any(token in {"stiano", "evidenziati"} for token in tokens):
        penalty += 0.25
    return penalty


def association_score_for_tokens(
    tokens: list[str],
    hint: str,
    frequency: float,
    token_frequency,
) -> float:
    hint = normalize_text(hint)
    candidates = extract_candidates_from_tokens(tokens, hint)
    hint_frequency = max(1, int(token_frequency(hint)))
    values = []
    for candidate in candidates:
        candidate_frequency = max(1, int(token_frequency(candidate)))
        raw = math.log1p(float(frequency)) - 0.5 * (
            math.log1p(hint_frequency) + math.log1p(candidate_frequency)
        )
        values.append(max(0.0, min(1.0, (raw + 8.0) / 8.0)))
    return max(values) if values else 0.0


def external_internal_score(
    tokens: list[str],
    hint: str,
    frequency: float,
    token_frequency,
) -> float:
    quality = external_evidence_quality(tokens, hint, frequency)
    content_count = sum(1 for token in tokens if token not in NGRAM_STOPWORDS)
    content_score = min(1.0, content_count / 4.0)
    log_frequency = min(1.0, math.log1p(float(frequency)) / 8.0)
    strong_pattern = strong_pattern_score(tokens, hint)
    association = association_score_for_tokens(tokens, hint, frequency, token_frequency)
    boundary_penalty = 0.2 if tokens and (tokens[0] in NGRAM_STOPWORDS or tokens[-1] in NGRAM_STOPWORDS) else 0.0
    return (
        0.38 * quality
        + 0.24 * association
        + 0.18 * strong_pattern
        + 0.12 * content_score
        + 0.08 * log_frequency
        - generic_evidence_penalty(tokens, hint)
        - boundary_penalty
    )


def external_evidence_quality(
    tokens: list[str],
    hint: str,
    frequency: int | float = 1.0,
) -> float:
    hint = normalize_text(hint)
    if not tokens or tokens[0] in NGRAM_STOPWORDS or tokens[-1] in NGRAM_STOPWORDS:
        return 0.0
    if any(token in HARD_INTERNAL_STOPWORDS for token in tokens[1:-1]):
        return 0.0
    content_count = sum(1 for token in tokens if token not in NGRAM_STOPWORDS)
    if content_count < 2:
        return 0.0
    content = [token for token in tokens if token not in NGRAM_STOPWORDS]
    if tokens[0] in WEAK_STARTERS:
        return 0.0
    if len(tokens) <= 3 and any(token in WEAK_CONTEXT_WORDS for token in tokens):
        return 0.0
    if len(tokens) == 2 and tokens[0].endswith("i") and _looks_like_infinitive(tokens[1]):
        return 0.0
    if not _has_useful_shape(tokens, content):
        return 0.0
    length_bonus = min(0.25, 0.05 * max(0, len(tokens) - 2))
    content_bonus = min(0.30, 0.10 * content_count)
    freq_bonus = min(0.20, math.log1p(float(frequency)) / 20.0)
    pattern_bonus = 0.0
    for i, token in enumerate(tokens):
        if token != hint:
            continue
        if i >= 2 and tokens[i - 1] in PATTERN_PREPOSITIONS:
            pattern_bonus = max(pattern_bonus, 0.30)
        if i + 2 < len(tokens) and tokens[i + 1] in PATTERN_PREPOSITIONS:
            pattern_bonus = max(pattern_bonus, 0.30)
        if i > 0 or i + 1 < len(tokens):
            pattern_bonus = max(pattern_bonus, 0.15)
    return min(1.0, 0.15 + length_bonus + content_bonus + freq_bonus + pattern_bonus)
