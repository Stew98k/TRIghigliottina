#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
from pathlib import Path
from typing import Any


RESOURCE_FILES = {
    "wikidata_aliases_it": "wikidata_aliases_it.tsv",
    "dbpedia_labels_it": "dbpedia_labels_it.tsv",
    "wiktionary_it_terms": "wiktionary_it_terms.jsonl",
    "italian_collocations": "italian_collocations.tsv",
    "idioms_it": "idioms_it.tsv",
}

RESOURCE_WEIGHTS = {
    "wikidata_aliases_it": 0.85,
    "dbpedia_labels_it": 0.85,
    "wiktionary_it_terms": 0.80,
    "italian_collocations": 0.95,
    "idioms_it": 1.00,
}

NORMALIZE_RE = re.compile(r"[^\w\s'àèéìòóùç-]", re.UNICODE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inventory and index manually supplied high-precision lexical resources.")
    parser.add_argument("--resources-dir", default="data/lexical_resources")
    parser.add_argument("--output", default="data/lexical_resources/lexical_resources.sqlite")
    parser.add_argument("--report", default="diagnostics/lexical_resources_inventory.json")
    return parser.parse_args()


def normalize_text(text: str) -> str:
    text = NORMALIZE_RE.sub(" ", str(text).lower())
    return re.sub(r"\s+", " ", text).strip()


def connect_output(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    cur = con.cursor()
    cur.execute("DROP TABLE IF EXISTS lexical_edges")
    cur.execute("DROP TABLE IF EXISTS lexical_aliases")
    cur.execute("DROP TABLE IF EXISTS metadata")
    cur.execute(
        """
        CREATE TABLE lexical_edges(
          source TEXT,
          left_term TEXT,
          relation TEXT,
          right_term TEXT,
          weight REAL,
          evidence TEXT
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE lexical_aliases(
          source TEXT,
          term TEXT,
          alias TEXT,
          weight REAL
        )
        """
    )
    cur.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_lexical_edges_left_right ON lexical_edges(left_term, right_term)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_lexical_edges_right_left ON lexical_edges(right_term, left_term)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_lexical_aliases_term ON lexical_aliases(term)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_lexical_aliases_alias ON lexical_aliases(alias)")
    return con


def split_tsv_row(row: list[str]) -> list[str]:
    return [cell.strip() for cell in row if cell and cell.strip()]


def insert_alias(cur: sqlite3.Cursor, source: str, term: str, alias: str, weight: float) -> bool:
    term_norm = normalize_text(term)
    alias_norm = normalize_text(alias)
    if not term_norm or not alias_norm or term_norm == alias_norm:
        return False
    cur.execute(
        "INSERT INTO lexical_aliases(source, term, alias, weight) VALUES (?, ?, ?, ?)",
        (source, term_norm, alias_norm, weight),
    )
    cur.execute(
        "INSERT INTO lexical_edges(source, left_term, relation, right_term, weight, evidence) VALUES (?, ?, ?, ?, ?, ?)",
        (source, term_norm, "alias", alias_norm, weight, f"{term} -> {alias}"),
    )
    return True


def insert_edge(cur: sqlite3.Cursor, source: str, left: str, relation: str, right: str, weight: float, evidence: str) -> bool:
    left_norm = normalize_text(left)
    right_norm = normalize_text(right)
    relation_norm = normalize_text(relation) or "related"
    if not left_norm or not right_norm or left_norm == right_norm:
        return False
    cur.execute(
        "INSERT INTO lexical_edges(source, left_term, relation, right_term, weight, evidence) VALUES (?, ?, ?, ?, ?, ?)",
        (source, left_norm, relation_norm, right_norm, weight, evidence),
    )
    return True


def load_alias_tsv(cur: sqlite3.Cursor, path: Path, source: str) -> tuple[int, int]:
    aliases = 0
    edges = 0
    weight = RESOURCE_WEIGHTS[source]
    with path.open("r", encoding="utf-8", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        delimiter = "\t" if "\t" in sample else ","
        reader = csv.reader(handle, delimiter=delimiter)
        for row in reader:
            cells = split_tsv_row(row)
            if len(cells) < 2 or cells[0].lower() in {"term", "label", "source", "left_term"}:
                continue
            if insert_alias(cur, source, cells[0], cells[1], weight):
                aliases += 1
                edges += 1
            for extra_alias in cells[2:]:
                if insert_alias(cur, source, cells[0], extra_alias, weight):
                    aliases += 1
                    edges += 1
    return aliases, edges


def load_relation_tsv(cur: sqlite3.Cursor, path: Path, source: str) -> tuple[int, int]:
    edges = 0
    weight = RESOURCE_WEIGHTS[source]
    with path.open("r", encoding="utf-8", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        delimiter = "\t" if "\t" in sample else ","
        reader = csv.reader(handle, delimiter=delimiter)
        for row in reader:
            cells = split_tsv_row(row)
            if not cells or cells[0].lower() in {"term", "phrase", "left_term"}:
                continue
            if len(cells) >= 3:
                ok = insert_edge(cur, source, cells[0], cells[1], cells[2], weight, " | ".join(cells))
            elif len(cells) == 2:
                ok = insert_edge(cur, source, cells[0], "collocation", cells[1], weight, " | ".join(cells))
            else:
                tokens = normalize_text(cells[0]).split()
                ok = len(tokens) >= 2 and insert_edge(cur, source, tokens[0], "phrase", " ".join(tokens[1:]), weight, cells[0])
            edges += int(bool(ok))
    return 0, edges


def load_wiktionary_jsonl(cur: sqlite3.Cursor, path: Path) -> tuple[int, int]:
    aliases = 0
    edges = 0
    weight = RESOURCE_WEIGHTS["wiktionary_it_terms"]
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row: dict[str, Any] = json.loads(line)
            except json.JSONDecodeError:
                continue
            term = row.get("term") or row.get("word") or row.get("title") or ""
            for alias in row.get("aliases", []) or row.get("forms", []) or []:
                if insert_alias(cur, "wiktionary_it_terms", str(term), str(alias), weight):
                    aliases += 1
                    edges += 1
            for relation_key in ["synonyms", "related", "hypernyms", "hyponyms"]:
                for target in row.get(relation_key, []) or []:
                    if insert_edge(cur, "wiktionary_it_terms", str(term), relation_key, str(target), weight, json.dumps(row, ensure_ascii=False)[:500]):
                        edges += 1
    return aliases, edges


def main() -> int:
    args = parse_args()
    resources_dir = Path(args.resources_dir)
    output = Path(args.output)
    report = Path(args.report)
    resources_dir.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)

    con = connect_output(output)
    cur = con.cursor()
    available: list[str] = []
    missing: list[str] = []
    aliases_total = 0
    edges_total = 0
    per_resource: dict[str, dict[str, Any]] = {}

    for source, filename in RESOURCE_FILES.items():
        path = resources_dir / filename
        if not path.exists():
            missing.append(source)
            per_resource[source] = {"status": "missing", "path": str(path), "aliases": 0, "edges": 0}
            continue
        available.append(source)
        if source in {"wikidata_aliases_it", "dbpedia_labels_it"}:
            aliases, edges = load_alias_tsv(cur, path, source)
        elif source == "wiktionary_it_terms":
            aliases, edges = load_wiktionary_jsonl(cur, path)
        else:
            aliases, edges = load_relation_tsv(cur, path, source)
        aliases_total += aliases
        edges_total += edges
        per_resource[source] = {"status": "available", "path": str(path), "aliases": aliases, "edges": edges}

    metadata = {
        "available_resources": ",".join(available),
        "missing_resources": ",".join(missing),
        "num_aliases": str(aliases_total),
        "num_edges": str(edges_total),
        "notes": "Only high-precision lexical resources should be integrated. No automatic downloads were performed.",
    }
    for key, value in metadata.items():
        cur.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", (key, value))
    con.commit()
    con.close()

    recommended = "wikidata_aliases_it.tsv"
    if "wikidata_aliases_it" in available and "italian_collocations" in missing:
        recommended = "italian_collocations.tsv"
    payload = {
        "available_resources": available,
        "missing_resources": missing,
        "num_aliases": aliases_total,
        "num_edges": edges_total,
        "resources": per_resource,
        "output": str(output),
        "recommended_next_resource": recommended,
        "notes": "No automatic download performed. Add high-precision Italian aliases/collocations manually, then rerun this script.",
    }
    report.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
