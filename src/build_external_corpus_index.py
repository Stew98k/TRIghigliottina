from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sqlite3
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from normalize import normalize_text, tokenize
from resources import STOPWORDS


URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
TEXT_KEYS = ("text", "sentence", "content", "body", "phrase")
EXTRA_STOPWORDS = STOPWORDS | {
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
    "gli",
    "lo",
    "l",
    "le",
    "li",
    "ne",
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
USEFUL_PREPOSITIONS = {
    "a",
    "al",
    "alla",
    "allo",
    "con",
    "da",
    "dal",
    "dalla",
    "dalle",
    "de",
    "dei",
    "del",
    "dell",
    "della",
    "delle",
    "di",
    "per",
    "sul",
    "sulla",
}
COMMON_VERBS = {
    "andare",
    "avere",
    "chiudere",
    "dare",
    "essere",
    "far",
    "fare",
    "mettere",
    "prendere",
    "quadrare",
    "tirare",
}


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


def iter_texts(path: Path):
    suffix = path.suffix.lower()
    inner_suffix = Path(path.stem).suffix.lower() if suffix == ".gz" else suffix

    def open_text():
        if suffix == ".gz":
            return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
        return path.open("r", encoding="utf-8", errors="ignore")

    effective_suffix = inner_suffix if suffix == ".gz" else suffix
    if effective_suffix == ".jsonl":
        with open_text() as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    yield line
                    continue
                if isinstance(item, dict):
                    for key in TEXT_KEYS:
                        if key in item and item[key]:
                            yield str(item[key])
                            break
                    else:
                        yield " ".join(str(value) for value in item.values() if value)
                else:
                    yield str(item)
        return
    if effective_suffix == ".csv":
        with open_text() as handle:
            sample = handle.read(4096)
            handle.seek(0)
            dialect = csv.Sniffer().sniff(sample) if sample.strip() else csv.excel
            reader = csv.DictReader(handle, dialect=dialect)
            if reader.fieldnames:
                for row in reader:
                    for key in TEXT_KEYS:
                        if key in row and row[key]:
                            yield row[key]
                            break
                    else:
                        yield " ".join(value for value in row.values() if value)
            else:
                handle.seek(0)
                for row in csv.reader(handle, dialect=dialect):
                    yield " ".join(row)
        return
    if effective_suffix == ".conll":
        sentence = []
        with open_text() as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    if sentence:
                        yield " ".join(sentence)
                        sentence = []
                    continue
                if line.startswith("#"):
                    continue
                parts = line.split()
                if parts:
                    sentence.append(parts[0])
        if sentence:
            yield " ".join(sentence)
        return
    with open_text() as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield line


def valid_tokens(tokens: list[str]) -> bool:
    if len(tokens) < 2:
        return False
    if tokens[0] in EXTRA_STOPWORDS or tokens[-1] in EXTRA_STOPWORDS:
        return False
    if any(token in HARD_INTERNAL_STOPWORDS for token in tokens[1:-1]):
        return False
    if all(token in EXTRA_STOPWORDS for token in tokens):
        return False
    content = [token for token in tokens if token not in EXTRA_STOPWORDS]
    if len(content) < 2:
        return False
    if any(len(token) == 1 for token in content):
        return False
    if tokens[0] in WEAK_STARTERS:
        return False
    if len(tokens) <= 3 and any(token in WEAK_CONTEXT_WORDS for token in tokens):
        return False
    if len(tokens) == 2 and tokens[0].endswith("i") and _looks_like_infinitive(tokens[1]):
        return False
    if not _has_useful_shape(tokens, content):
        return False
    if sum(token.isdigit() for token in tokens) > 0:
        return False
    if not all(token.isalpha() for token in tokens):
        return False
    return True


def sentence_ngrams(text: str, min_n: int, max_n: int):
    if URL_RE.search(text):
        return
    tokens = tokenize(text)
    if not tokens:
        return
    for n in range(min_n, max_n + 1):
        for i in range(0, max(0, len(tokens) - n + 1)):
            ngram_tokens = tokens[i : i + n]
            if valid_tokens(ngram_tokens):
                yield " ".join(ngram_tokens), n


def build_index(args) -> None:
    counts: Counter[tuple[str, int]] = Counter()
    sentence_count = 0
    ngram_candidates_seen = 0
    ngram_candidates_after_filters = 0
    for input_path in args.inputs:
        path = Path(input_path)
        if not path.exists():
            raise SystemExit(f"Input not found: {path}")
        for text in iter_texts(path):
            if text.startswith("#"):
                continue
            if args.max_sentences and sentence_count >= args.max_sentences:
                break
            sentence_count += 1
            tokens = tokenize(text)
            for n in range(args.ngram_min_n, args.ngram_max_n + 1):
                ngram_candidates_seen += max(0, len(tokens) - n + 1)
            for normalized, n in sentence_ngrams(text, args.ngram_min_n, args.ngram_max_n):
                ngram_candidates_after_filters += 1
                counts[(normalized, n)] += 1
        if args.max_sentences and sentence_count >= args.max_sentences:
            break

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    conn = sqlite3.connect(output)
    conn.execute(
        """
        CREATE TABLE ngrams (
            id INTEGER PRIMARY KEY,
            ngram_text TEXT NOT NULL,
            normalized_text TEXT NOT NULL,
            n INTEGER NOT NULL,
            frequency INTEGER NOT NULL,
            corpus_name TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE TABLE token_index (token TEXT NOT NULL, ngram_id INTEGER NOT NULL)")
    conn.execute("CREATE INDEX idx_token_index_token ON token_index(token)")
    conn.execute("CREATE INDEX idx_ngrams_frequency ON ngrams(frequency)")
    conn.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

    kept = 0
    for (normalized, n), frequency in counts.items():
        if frequency < args.min_ngram_freq:
            continue
        cur = conn.execute(
            """
            INSERT INTO ngrams(ngram_text, normalized_text, n, frequency, corpus_name)
            VALUES (?, ?, ?, ?, ?)
            """,
            (normalized, normalized, n, int(frequency), args.corpus_name),
        )
        ngram_id = int(cur.lastrowid)
        for token in sorted(set(tokenize(normalized)) - EXTRA_STOPWORDS):
            conn.execute(
                "INSERT INTO token_index(token, ngram_id) VALUES (?, ?)",
                (token, ngram_id),
            )
        kept += 1
    metadata = {
        "corpus_name": args.corpus_name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "parameters": json.dumps(
            {
                "inputs": [str(Path(item)) for item in args.inputs],
                "max_sentences": args.max_sentences,
                "min_ngram_freq": args.min_ngram_freq,
                "ngram_min_n": args.ngram_min_n,
                "ngram_max_n": args.ngram_max_n,
                "sentences_seen": sentence_count,
                "ngram_candidates_seen": ngram_candidates_seen,
                "ngram_candidates_after_filters": ngram_candidates_after_filters,
                "ngrams_kept": kept,
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
    }
    conn.executemany(
        "INSERT INTO metadata(key, value) VALUES (?, ?)",
        sorted(metadata.items()),
    )
    conn.commit()
    conn.close()
    print(f"index_path: {output}")
    print(f"sentences_seen: {sentence_count}")
    print(f"ngram_candidates_seen: {ngram_candidates_seen}")
    print(f"ngram_candidates_after_filters: {ngram_candidates_after_filters}")
    print(f"ngrams_kept: {kept}")


def inspect_index(args) -> None:
    conn = sqlite3.connect(args.index)
    conn.row_factory = sqlite3.Row
    token = normalize_text(args.inspect_token)
    rows = conn.execute(
        """
        SELECT n.ngram_text, n.n, n.frequency, n.corpus_name
        FROM token_index ti
        JOIN ngrams n ON n.id = ti.ngram_id
        WHERE ti.token = ?
        ORDER BY n.frequency DESC, n.n ASC, n.normalized_text ASC
        LIMIT ?
        """,
        (token, args.limit),
    ).fetchall()
    for row in rows:
        print(f"{row['frequency']}\t{row['n']}\t{row['corpus_name']}\t{row['ngram_text']}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build an external Italian n-gram index.")
    parser.add_argument("inputs", nargs="*", help="Input .txt/.conll/.csv/.jsonl files.")
    parser.add_argument("--corpus-name", default="paisa")
    parser.add_argument("--output", default="data/cache/corpus_ngram/paisa_ngrams.sqlite")
    parser.add_argument("--max-sentences", type=int, default=0)
    parser.add_argument("--min-ngram-freq", type=int, default=2)
    parser.add_argument("--ngram-min-n", type=int, default=2)
    parser.add_argument("--ngram-max-n", type=int, default=5)
    parser.add_argument("--inspect-token")
    parser.add_argument("--index")
    parser.add_argument("--limit", type=int, default=20)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.inspect_token:
        if not args.index:
            raise SystemExit("--inspect-token requires --index")
        inspect_index(args)
        return
    if not args.inputs:
        raise SystemExit("Provide at least one input file, or use --inspect-token with --index.")
    build_index(args)


if __name__ == "__main__":
    main()
