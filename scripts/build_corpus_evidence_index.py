from __future__ import annotations

import argparse
import bz2
import gzip
import json
import re
import sqlite3
import time
import zipfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
import sys

sys.path.insert(0, str(SRC))

from corpus_evidence_index import normalize_text


RELATIONS = ["di", "del", "della", "dello", "dei", "delle", "da", "a", "con", "e", "per"]
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
TAG_RE = re.compile(r"<[^>]+>")
SUPPORTED_SUFFIXES = {".txt", ".xml", ".json", ".jsonl", ".csv", ".gz", ".zip", ".bz2", ".sqlite", ".db"}


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build an SQLite evidence index from local PAISA/Wikipedia text corpora.")
    parser.add_argument("--paisa-path", default="data/corpora/paisa")
    parser.add_argument("--wiki-path", default="data/corpora/wiki_it")
    parser.add_argument("--output", default="data/corpus_indices/corpus_evidence.sqlite")
    parser.add_argument("--max-files-per-corpus", type=int, default=0, help="Optional debug cap; 0 means all files.")
    parser.add_argument("--max-lines-per-file", type=int, default=0, help="Optional debug cap; 0 means all lines.")
    parser.add_argument(
        "--max-wiki-text-sentences",
        type=int,
        default=250000,
        help="Safety cap for wiki_it text sentences; titles/redirects are still fully indexed. 0 means unlimited.",
    )
    parser.add_argument(
        "--max-wiki-text-tokens",
        type=int,
        default=80,
        help="Skip very long Wikipedia text sentences to keep the experimental index compact.",
    )
    parser.add_argument("--index-wiki-text-ngrams", action="store_true", help="Also index 2-5grams from Wikipedia text; off by default.")
    return parser


def text_files(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return [
        item
        for item in path.rglob("*")
        if item.is_file()
        and item.suffix.lower() in SUPPORTED_SUFFIXES
        and not (item.name.startswith("itwiki-") and item.name.endswith(".xml.bz2"))
        and not item.name.endswith("_sample.jsonl")
    ]


@contextmanager
def open_text_file(file_path: Path):
    suffix = file_path.suffix.lower()
    if suffix == ".gz":
        handle = gzip.open(file_path, "rt", encoding="utf-8", errors="ignore")
    elif suffix == ".bz2":
        handle = bz2.open(file_path, "rt", encoding="utf-8", errors="ignore")
    else:
        handle = file_path.open("r", encoding="utf-8", errors="ignore")
    try:
        yield handle
    finally:
        handle.close()


def clean_text(text: str, *, xml_like: bool = False) -> str:
    stripped = str(text).strip()
    if xml_like or stripped.startswith("<"):
        stripped = TAG_RE.sub(" ", stripped)
    return stripped


def parse_json_payload(line: str) -> dict | None:
    try:
        payload = json.loads(line)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def clean_line(line: str, file_path: Path) -> str:
    stripped = line.strip()
    if not stripped:
        return ""
    suffixes = "".join(file_path.suffixes).lower()
    if file_path.suffix.lower() in {".json", ".jsonl"}:
        try:
            payload = json.loads(stripped)
            if isinstance(payload, dict):
                stripped = str(payload.get("text") or payload.get("content") or payload.get("title") or "")
        except json.JSONDecodeError:
            pass
    if ".xml" in suffixes or stripped.startswith("<"):
        stripped = TAG_RE.sub(" ", stripped)
    return stripped


def emit_text_records(text: str, source_kind: str):
    for sentence in SENTENCE_SPLIT_RE.split(text):
        normalized = normalize_text(sentence)
        tokens = normalized.split()
        if len(tokens) >= 2:
            yield normalized, tokens, source_kind


def iter_sentences_from_handle(handle, file_path: Path, max_lines: int = 0):
    suffixes = "".join(file_path.suffixes).lower()
    json_like = file_path.suffix.lower() in {".json", ".jsonl"} or file_path.name.startswith("wiki_")
    xml_like = ".xml" in suffixes
    for idx, line in enumerate(handle, start=1):
        if max_lines and idx > max_lines:
            break
        raw = line.strip()
        if not raw:
            continue
        if json_like:
            payload = parse_json_payload(raw)
            if payload:
                title = clean_text(payload.get("title", ""))
                if title:
                    yield from emit_text_records(title, "title")
                for key in ("redirect", "redirects"):
                    redirects = payload.get(key)
                    if isinstance(redirects, str):
                        yield from emit_text_records(redirects, "redirect")
                    elif isinstance(redirects, list):
                        for redirect in redirects:
                            yield from emit_text_records(str(redirect), "redirect")
                text = clean_text(payload.get("text") or payload.get("content") or "", xml_like=False)
                if text:
                    yield from emit_text_records(text, "text")
                continue
        line = clean_text(raw, xml_like=xml_like)
        if not line:
            continue
        yield from emit_text_records(line, "text")


def iter_sentences(file_path: Path, max_lines: int = 0):
    if file_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(file_path) as archive:
            for name in archive.namelist():
                if name.endswith("/"):
                    continue
                inner_suffix = Path(name).suffix.lower()
                if inner_suffix not in SUPPORTED_SUFFIXES - {".zip"}:
                    continue
                with archive.open(name) as raw:
                    import io

                    handle = io.TextIOWrapper(raw, encoding="utf-8", errors="ignore")
                    fake_path = Path(name)
                    yield from iter_sentences_from_handle(handle, fake_path, max_lines)
        return
    with open_text_file(file_path) as handle:
        yield from iter_sentences_from_handle(handle, file_path, max_lines)


def extract_pattern_edges(tokens: list[str]) -> list[tuple[str, str, str, str]]:
    edges = []
    for idx in range(1, len(tokens) - 1):
        relation = tokens[idx]
        if relation not in RELATIONS:
            continue
        left = tokens[idx - 1]
        right = tokens[idx + 1]
        if len(left) < 2 or len(right) < 2:
            continue
        pattern = f"{left} {relation} {right}"
        edges.append((left, relation, right, pattern))
    return edges


def extract_ngrams(tokens: list[str]) -> list[str]:
    output = []
    for n in range(2, 6):
        for idx in range(0, max(len(tokens) - n + 1, 0)):
            output.append(" ".join(tokens[idx : idx + n]))
    return output


def init_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    for stale_path in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
        if stale_path.exists():
            stale_path.unlink()
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT)")
    conn.execute(
        """
        CREATE TABLE ngrams(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            corpus_name TEXT,
            ngram TEXT,
            freq INTEGER,
            example_sentence TEXT,
            UNIQUE(corpus_name, ngram)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE pattern_edges(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            corpus_name TEXT,
            left_term TEXT,
            relation TEXT,
            right_term TEXT,
            pattern_text TEXT,
            freq INTEGER,
            example_sentence TEXT,
            UNIQUE(corpus_name, left_term, relation, right_term, pattern_text)
        )
        """
    )
    return conn


def flush_ngram_counts(
    conn: sqlite3.Connection,
    ngram_counts: Counter[tuple[str, str]],
    ngram_examples: dict[tuple[str, str], str],
) -> int:
    if not ngram_counts:
        return 0
    rows = [
        (source_corpus, ngram, freq, ngram_examples.get((source_corpus, ngram), ""))
        for (source_corpus, ngram), freq in ngram_counts.items()
    ]
    conn.executemany(
        """
        INSERT INTO ngrams(corpus_name, ngram, freq, example_sentence)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(corpus_name, ngram) DO UPDATE SET
            freq = ngrams.freq + excluded.freq,
            example_sentence = CASE
                WHEN ngrams.example_sentence = '' THEN excluded.example_sentence
                ELSE ngrams.example_sentence
            END
        """,
        rows,
    )
    flushed = len(rows)
    ngram_counts.clear()
    ngram_examples.clear()
    return flushed


def flush_edge_counts(
    conn: sqlite3.Connection,
    edge_counts: Counter[tuple[str, str, str, str, str]],
    edge_examples: dict[tuple[str, str, str, str, str], str],
) -> int:
    if not edge_counts:
        return 0
    rows = [
        (source_corpus, left, relation, right, pattern, freq, edge_examples.get((source_corpus, left, relation, right, pattern), ""))
        for (source_corpus, left, relation, right, pattern), freq in edge_counts.items()
    ]
    conn.executemany(
        """
        INSERT INTO pattern_edges(corpus_name, left_term, relation, right_term, pattern_text, freq, example_sentence)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(corpus_name, left_term, relation, right_term, pattern_text) DO UPDATE SET
            freq = pattern_edges.freq + excluded.freq,
            example_sentence = CASE
                WHEN pattern_edges.example_sentence = '' THEN excluded.example_sentence
                ELSE pattern_edges.example_sentence
            END
        """,
        rows,
    )
    flushed = len(rows)
    edge_counts.clear()
    edge_examples.clear()
    return flushed


def index_corpus(
    conn: sqlite3.Connection,
    corpus_name: str,
    files: list[Path],
    max_lines_per_file: int = 0,
    *,
    max_wiki_text_sentences: int = 250000,
    max_wiki_text_tokens: int = 80,
    index_wiki_text_ngrams: bool = False,
) -> dict[str, int]:
    ngram_counts: Counter[tuple[str, str]] = Counter()
    ngram_examples: dict[tuple[str, str], str] = {}
    edge_counts: Counter[tuple[str, str, str, str, str]] = Counter()
    edge_examples: dict[tuple[str, str, str, str, str], str] = {}
    sentence_count = 0
    skipped_sentences = 0
    wiki_text_sentences = 0
    flushed_ngrams = 0
    flushed_edges = 0
    flush_every_sentences = 25000
    for file_path in files:
        for sentence, tokens, source_kind in iter_sentences(file_path, max_lines_per_file):
            is_wiki_text = corpus_name.startswith("wiki") and source_kind == "text"
            if is_wiki_text:
                if max_wiki_text_sentences and wiki_text_sentences >= max_wiki_text_sentences:
                    skipped_sentences += 1
                    continue
                if max_wiki_text_tokens and len(tokens) > max_wiki_text_tokens:
                    skipped_sentences += 1
                    continue
                wiki_text_sentences += 1
            sentence_count += 1
            source_corpus = f"{corpus_name}_{source_kind}" if corpus_name.startswith("wiki") else corpus_name
            index_full_ngrams = index_wiki_text_ngrams or not is_wiki_text
            if index_full_ngrams:
                for ngram in extract_ngrams(tokens):
                    key = (source_corpus, ngram)
                    ngram_counts[key] += 1
                    ngram_examples.setdefault(key, sentence)
            for edge in extract_pattern_edges(tokens):
                left, relation, right, pattern = edge
                key = (source_corpus, left, relation, right, pattern)
                edge_counts[key] += 1
                edge_examples.setdefault(key, sentence)
            if sentence_count % flush_every_sentences == 0:
                flushed_ngrams += flush_ngram_counts(conn, ngram_counts, ngram_examples)
                flushed_edges += flush_edge_counts(conn, edge_counts, edge_examples)
                conn.commit()
                print(f"{corpus_name}: indexed_sentences={sentence_count}", flush=True)

    flushed_ngrams += flush_ngram_counts(conn, ngram_counts, ngram_examples)
    flushed_edges += flush_edge_counts(conn, edge_counts, edge_examples)
    conn.commit()
    return {
        "files": len(files),
        "sentences": sentence_count,
        "wiki_text_sentences": wiki_text_sentences if corpus_name.startswith("wiki") else 0,
        "skipped_sentences": skipped_sentences,
        "ngrams": flushed_ngrams,
        "pattern_edges": flushed_edges,
    }


def import_ngram_sqlite(conn: sqlite3.Connection, corpus_name: str, sqlite_path: Path) -> dict[str, int]:
    source = sqlite3.connect(sqlite_path)
    source.row_factory = sqlite3.Row
    tables = {row[0] for row in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "ngrams" not in tables:
        source.close()
        return {"files": 1, "sentences": 0, "ngrams": 0, "pattern_edges": 0}

    columns = {row[1] for row in source.execute("PRAGMA table_info(ngrams)")}
    text_col = "normalized_text" if "normalized_text" in columns else "ngram"
    freq_col = "frequency" if "frequency" in columns else "freq"
    query = f"SELECT {text_col} AS ngram, {freq_col} AS freq FROM ngrams"

    ngram_counts: Counter[tuple[str, str]] = Counter()
    ngram_examples: dict[tuple[str, str], str] = {}
    edge_counts: Counter[tuple[str, str, str, str, str]] = Counter()
    edge_examples: dict[tuple[str, str, str, str, str], str] = {}
    ngram_count = 0
    edge_flush_count = 0
    for row in source.execute(query):
        ngram = normalize_text(row["ngram"])
        if not ngram:
            continue
        freq = int(row["freq"] or 1)
        key = (corpus_name, ngram)
        ngram_counts[key] += freq
        ngram_examples.setdefault(key, ngram)
        ngram_count += 1
        tokens = ngram.split()
        for edge in extract_pattern_edges(tokens):
            left, relation, right, pattern = edge
            edge_key = (corpus_name, left, relation, right, pattern)
            edge_counts[edge_key] += freq
            edge_examples.setdefault(edge_key, ngram)
        if len(ngram_counts) >= 50000:
            flush_ngram_counts(conn, ngram_counts, ngram_examples)
            edge_flush_count += flush_edge_counts(conn, edge_counts, edge_examples)
            conn.commit()
    flush_ngram_counts(conn, ngram_counts, ngram_examples)
    edge_flush_count += flush_edge_counts(conn, edge_counts, edge_examples)
    conn.commit()
    source.close()
    return {"files": 1, "sentences": 0, "ngrams": ngram_count, "pattern_edges": edge_flush_count}


def main() -> int:
    args = build_arg_parser().parse_args()
    started = time.time()
    paisa_path = resolve_path(args.paisa_path)
    wiki_path = resolve_path(args.wiki_path)
    output_path = resolve_path(args.output)

    corpora = []
    for corpus_name, path in [("paisa", paisa_path), ("wiki_it", wiki_path)]:
        files = text_files(path)
        if args.max_files_per_corpus:
            files = files[: args.max_files_per_corpus]
        if not files:
            print(f"warning: {corpus_name} not found, skipping: {path}")
            continue
        corpora.append((corpus_name, files))

    if not corpora:
        print("No local corpus files found. Prepare PAISA and/or Wikipedia IT first.")
        return 1

    conn = init_db(output_path)
    stats = {}
    for corpus_name, files in corpora:
        print(f"Indexing {corpus_name}: {len(files)} files")
        sqlite_files = [file for file in files if file.suffix.lower() in {".sqlite", ".db"}]
        text_like_files = [file for file in files if file.suffix.lower() not in {".sqlite", ".db"}]
        stats[corpus_name] = {
            "files": 0,
            "sentences": 0,
            "wiki_text_sentences": 0,
            "skipped_sentences": 0,
            "ngrams": 0,
            "pattern_edges": 0,
        }
        for sqlite_file in sqlite_files:
            imported = import_ngram_sqlite(conn, corpus_name, sqlite_file)
            for key, value in imported.items():
                stats[corpus_name][key] += value
        if text_like_files:
            indexed = index_corpus(
                conn,
                corpus_name,
                text_like_files,
                args.max_lines_per_file,
                max_wiki_text_sentences=args.max_wiki_text_sentences,
                max_wiki_text_tokens=args.max_wiki_text_tokens,
                index_wiki_text_ngrams=args.index_wiki_text_ngrams,
            )
            for key, value in indexed.items():
                stats[corpus_name][key] += value
        conn.commit()

    conn.execute("CREATE INDEX IF NOT EXISTS idx_ngrams_ngram ON ngrams(ngram)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pattern_left_right ON pattern_edges(left_term, right_term)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pattern_right_left ON pattern_edges(right_term, left_term)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pattern_relation ON pattern_edges(relation)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pattern_corpus ON pattern_edges(corpus_name)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pattern_text ON pattern_edges(pattern_text)")
    conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", ("build_runtime_seconds", f"{time.time() - started:.3f}"))
    conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", ("corpora", ",".join(stats.keys())))
    conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", ("paisa_used", str("paisa" in stats).lower()))
    conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", ("wiki_used", str("wiki_it" in stats).lower()))
    ngram_count = conn.execute("SELECT COUNT(*) FROM ngrams").fetchone()[0]
    pattern_edge_count = conn.execute("SELECT COUNT(*) FROM pattern_edges").fetchone()[0]
    conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", ("ngram_count", str(ngram_count)))
    conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", ("pattern_edge_count", str(pattern_edge_count)))
    conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", ("max_wiki_text_sentences", str(args.max_wiki_text_sentences)))
    conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", ("max_wiki_text_tokens", str(args.max_wiki_text_tokens)))
    conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", ("index_wiki_text_ngrams", str(args.index_wiki_text_ngrams).lower()))
    conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", ("stats_json", json.dumps(stats, ensure_ascii=False, sort_keys=True)))
    conn.commit()
    conn.close()

    print(f"Created {output_path}")
    print(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
