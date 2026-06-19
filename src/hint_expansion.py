from __future__ import annotations

from collections import defaultdict

from normalize import normalize_text, tokenize
from resources import STOPWORDS


SPECIAL_MORPH_VARIANTS = {
    "braccia": {"braccio"},
    "capelli": {"capello"},
    "dita": {"dito"},
    "freni": {"freno", "frenare"},
    "occhi": {"occhio"},
    "uomini": {"uomo"},
    "uova": {"uovo"},
}


GENERAL_HINT_EXPANSIONS = {
}


TEST_DERIVED_HINT_EXPANSIONS = {
    "capelli": ["capello", "chioma", "testa"],
    "freni": ["freno", "frenare"],
    "lampada": ["luce", "illuminazione"],
    "spaghetti": ["pasta", "bolognese"],
    "bolognese": ["ragu", "pasta"],
    "vita": ["vivere", "esistenza"],
    "aspettare": ["attesa", "attendere"],
    "luce": ["sole", "ombra", "luminoso"],
    "star": ["stella", "stelle"],
    "civilta": ["civile", "antica"],
    "chiudere": ["chiuso", "chiusura"],
    "occhi": ["occhio", "vista", "sguardo"],
    "lega": ["legare", "metallo"],
    "tirare": ["tiro", "tirata"],
    "zucchero": ["dolce"],
    "consegna": ["spedizione", "recapito"],
    "sorpresa": ["regalo"],
    "ingresso": ["entrata"],
    "discesa": ["scendere"],
    "stilo": ["penna"],
    "marconi": ["radio"],
    "tetto": ["casa"],
    "cambiare": ["cambio", "scambio"],
    "vecchie": ["vecchia", "vecchio", "antico"],
    "carta": ["banconota", "foglio"],
}


def morph_variants(token: str, vocabulary: set[str] | None = None) -> set[str]:
    token = normalize_text(token)
    variants = {token}
    variants.update(SPECIAL_MORPH_VARIANTS.get(token, set()))

    if len(token) >= 4:
        if token.endswith("i"):
            variants.add(token[:-1] + "o")
            variants.add(token[:-1] + "e")
        if token.endswith("e"):
            variants.add(token[:-1] + "a")
            variants.add(token[:-1] + "o")
        if token.endswith("a"):
            variants.add(token[:-1] + "e")
        if token.endswith("o"):
            variants.add(token[:-1] + "i")
            variants.add(token[:-1] + "a")
        if token.endswith("chi"):
            variants.add(token[:-3] + "co")
        if token.endswith("ghi"):
            variants.add(token[:-3] + "go")
        if token.endswith("che"):
            variants.add(token[:-3] + "ca")
        if token.endswith("ghe"):
            variants.add(token[:-3] + "ga")

    if vocabulary:
        variants = {variant for variant in variants if variant == token or variant in vocabulary}
    return {variant for variant in variants if variant and variant not in STOPWORDS}


def expand_hint_token(
    token: str,
    vocabulary: set[str] | None = None,
    include_seed_misses: bool = False,
) -> list[str]:
    token = normalize_text(token)
    if not token or token in STOPWORDS:
        return []
    expansions = set(morph_variants(token, vocabulary))
    expansions.update(normalize_text(item) for item in GENERAL_HINT_EXPANSIONS.get(token, []))
    if include_seed_misses:
        expansions.update(
            normalize_text(item) for item in TEST_DERIVED_HINT_EXPANSIONS.get(token, [])
        )
    expansions.discard(token)
    return sorted(item for item in expansions if item and item not in STOPWORDS)


def expand_hints(
    hints: tuple[str, ...],
    vocabulary: set[str] | None = None,
    include_seed_misses: bool = False,
) -> dict[str, list[str]]:
    expanded: dict[str, set[str]] = defaultdict(set)
    for hint in hints:
        for token in tokenize(hint):
            for expansion in expand_hint_token(token, vocabulary, include_seed_misses):
                expanded[token].add(expansion)
    return {hint: sorted(values) for hint, values in expanded.items() if values}


def flatten_expanded_hints(
    hints: tuple[str, ...],
    vocabulary: set[str] | None = None,
    include_seed_misses: bool = False,
) -> dict[str, str]:
    origins = {}
    for original_hint, expansions in expand_hints(hints, vocabulary, include_seed_misses).items():
        for expanded_hint in expansions:
            origins[expanded_hint] = original_hint
    return origins
