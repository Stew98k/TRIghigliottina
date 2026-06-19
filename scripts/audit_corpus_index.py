#!/usr/bin/env python3
"""Lightweight audit for the experimental corpus evidence SQLite index.

Run this only after the build process has finished. The queries intentionally
avoid GROUP BY over large tables.
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit corpus_evidence.sqlite without heavy aggregate queries.")
    parser.add_argument("--db", default="data/corpus_indices/corpus_evidence.sqlite")
    parser.add_argument("--sample-limit", type=int, default=10)
    return parser.parse_args()


def print_rows(title: str, rows) -> None:
    print(f"\n{title}")
    for row in rows:
        print(tuple(row))


def sample_patterns(cur: sqlite3.Cursor, corpus_name: str, limit: int) -> None:
    print(f"\nSAMPLE {corpus_name} PATTERNS")
    try:
        rows = cur.execute(
            """
            SELECT corpus_name, pattern_text, freq, example_sentence
            FROM pattern_edges
            WHERE corpus_name = ?
            LIMIT ?
            """,
            (corpus_name, limit),
        ).fetchall()
        for row in rows:
            print(tuple(row))
    except Exception as exc:  # pragma: no cover - audit should keep going
        print(f"ERROR: {exc!r}")


def main() -> int:
    args = parse_args()
    db = Path(args.db)
    print("exists:", db.exists())
    if not db.exists():
        return 1
    print("size_gb:", round(db.stat().st_size / 1024 / 1024 / 1024, 3))

    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    print_rows("TABLES", cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall())

    print("\nMETADATA")
    try:
        for row in cur.execute("SELECT key, value FROM metadata ORDER BY key"):
            print(tuple(row))
    except Exception as exc:
        print("metadata error:", repr(exc))

    print("\nCOUNTS")
    for table in ["ngrams", "pattern_edges"]:
        try:
            cur.execute(f"SELECT COUNT(*) FROM {table}")
            print(table, cur.fetchone()[0])
        except Exception as exc:
            print(table, "ERROR", repr(exc))

    print("\nDISTINCT CORPUS NAMES, lightweight samples")
    for table in ["ngrams", "pattern_edges"]:
        try:
            rows = cur.execute(f"SELECT DISTINCT corpus_name FROM {table} LIMIT 20").fetchall()
            print(table, [tuple(row) for row in rows])
        except Exception as exc:
            print(table, "ERROR", repr(exc))

    print_rows(
        "INDEXES",
        cur.execute("SELECT name, tbl_name, sql FROM sqlite_master WHERE type='index' ORDER BY tbl_name, name").fetchall(),
    )

    sample_patterns(cur, "wiki_it_title", args.sample_limit)
    sample_patterns(cur, "wiki_it_text", args.sample_limit)
    sample_patterns(cur, "paisa", args.sample_limit)

    print("\nINTEGRITY")
    try:
        cur.execute("PRAGMA integrity_check;")
        print(cur.fetchone()[0])
    except Exception as exc:
        print("integrity error:", repr(exc))

    con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
