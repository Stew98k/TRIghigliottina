import re
import unicodedata


_NON_WORD_RE = re.compile(r"[^a-z0-9]+")


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize_text(text: str) -> str:
    text = strip_accents(text.lower())
    text = text.replace("'", " ")
    text = text.replace("’", " ")
    text = _NON_WORD_RE.sub(" ", text)
    return " ".join(text.split())


def tokenize(text: str) -> list[str]:
    normalized = normalize_text(text)
    if not normalized:
        return []
    return normalized.split()
