from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re

from normalize import normalize_text, tokenize


STOPWORDS = {
    "a",
    "ad",
    "al",
    "allo",
    "alla",
    "ai",
    "agli",
    "alle",
    "con",
    "che",
    "chi",
    "ci",
    "da",
    "dal",
    "dallo",
    "dalla",
    "dai",
    "dagli",
    "dalle",
    "de",
    "dei",
    "del",
    "dell",
    "della",
    "dello",
    "delle",
    "di",
    "e",
    "ed",
    "era",
    "fare",
    "gli",
    "gli",
    "i",
    "il",
    "in",
    "la",
    "le",
    "lo",
    "l",
    "ma",
    "mi",
    "nel",
    "nella",
    "nelle",
    "non",
    "o",
    "per",
    "piu",
    "poco",
    "puo",
    "quale",
    "quando",
    "quanto",
    "quello",
    "questa",
    "questo",
    "se",
    "si",
    "sono",
    "su",
    "sul",
    "sulla",
    "tra",
    "un",
    "una",
    "uno",
    "va",
}


DESC_SPLIT_RE = re.compile(r"(?:^|\s)-|;|\.\s+")
DESC_CUTOFF_RE = re.compile(
    r"\b(?:ovvero|ossia|cioe|cioè|indica|significa|utilizzato|usato|termine)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Expression:
    source: str
    raw: str
    text: str
    tokens: tuple[str, ...]


def _read_lines(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        return [line.strip() for line in f if line.strip()]


def _parse_polirematiche(path: Path) -> list[Expression]:
    expressions = []
    for line in _read_lines(path):
        if "\t" in line:
            _, phrase = line.split("\t", 1)
        else:
            phrase = line
        expressions.append(_make_expression("polirematiche", phrase))
    return expressions


def _parse_plain(path: Path, source: str) -> list[Expression]:
    return [_make_expression(source, line) for line in _read_lines(path)]


def _make_expression(source: str, raw: str) -> Expression:
    normalized = normalize_text(raw)
    return Expression(source=source, raw=raw, text=normalized, tokens=tuple(tokenize(raw)))


def load_expressions(resources_dir: Path) -> list[Expression]:
    expressions: list[Expression] = []
    expressions.extend(_parse_polirematiche(resources_dir / "polirematiche"))
    expressions.extend(_parse_plain(resources_dir / "proverbi", "proverbi"))
    expressions.extend(_parse_plain(resources_dir / "demauro.poli", "demauro"))
    seen = set()
    deduplicated = []
    for expression in expressions:
        if expression.text and expression.text not in seen:
            seen.add(expression.text)
            deduplicated.append(expression)
    return deduplicated


def expressions_from_training_examples(examples) -> list[Expression]:
    expressions: list[Expression] = []
    for example in examples:
        solution = example.normalized_solution
        if not solution:
            continue
        for hint in example.normalized_hints:
            if hint:
                expressions.append(_make_expression("train_pair", f"{hint} {solution}"))
        expressions.extend(_expressions_from_description(example.description, solution))
    return expressions


def _expressions_from_description(description: str, solution: str) -> list[Expression]:
    if not description:
        return []

    expressions = []
    seen = set()
    # Remove the leading "Soluzione:" label when present.
    if ":" in description:
        description = description.split(":", 1)[1]

    for part in DESC_SPLIT_RE.split(description):
        phrase = DESC_CUTOFF_RE.split(part, maxsplit=1)[0]
        phrase = phrase.strip(" .,:;–—-")
        normalized = normalize_text(phrase)
        tokens = tokenize(phrase)
        if not normalized or normalized in seen:
            continue
        if solution not in tokens:
            continue
        if not 2 <= len(tokens) <= 8:
            continue
        seen.add(normalized)
        expressions.append(_make_expression("train_desc_phrase", phrase))
    return expressions


def build_token_index(expressions: list[Expression]) -> dict[str, list[int]]:
    index: dict[str, list[int]] = defaultdict(list)
    for i, expression in enumerate(expressions):
        for token in set(expression.tokens):
            index[token].append(i)
    return dict(index)


def useful_tokens(expression: Expression) -> set[str]:
    return {
        token
        for token in expression.tokens
        if token not in STOPWORDS and len(token) > 1 and not token.isdigit()
    }


def build_word_vocabulary(expressions: list[Expression], train_solutions: set[str]) -> set[str]:
    vocabulary = set(train_solutions)
    for expression in expressions:
        vocabulary.update(useful_tokens(expression))
    return {word for word in vocabulary if len(word) >= 4}
