from __future__ import annotations

from normalize import tokenize


VERB_SUFFIXES = (
    "are",
    "ere",
    "ire",
    "arsi",
    "ersi",
    "irsi",
)

ADJECTIVE_SUFFIXES = (
    "ale",
    "ile",
    "ivo",
    "iva",
    "osi",
    "oso",
    "osa",
    "uto",
    "uta",
    "ico",
    "ica",
)

FUNCTION_WORDS = {
    "con",
    "contro",
    "da",
    "del",
    "della",
    "di",
    "in",
    "per",
    "senza",
    "sopra",
    "sotto",
    "tra",
}


def candidate_type_features(candidate: str) -> dict[str, float]:
    tokens = tokenize(candidate)
    token = tokens[0] if len(tokens) == 1 else ""
    is_multi_token = 1.0 if len(tokens) > 1 else 0.0
    is_function_word = 1.0 if token in FUNCTION_WORDS else 0.0
    is_verbish = 1.0 if token.endswith(VERB_SUFFIXES) else 0.0
    is_adjectiveish = 1.0 if token.endswith(ADJECTIVE_SUFFIXES) else 0.0
    is_nounish = 1.0
    if is_function_word or is_verbish:
        is_nounish = 0.0
    elif is_adjectiveish:
        is_nounish = 0.35

    return {
        "candidate_type_nounish": is_nounish,
        "candidate_type_verbish": is_verbish,
        "candidate_type_adjectiveish": is_adjectiveish,
        "candidate_type_function_word": is_function_word,
        "candidate_type_multi_token": is_multi_token,
    }
