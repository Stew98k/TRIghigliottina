#!/usr/bin/env python3
"""Check whether heavy artifacts required for full TRIghigliottina are present."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FOR_FULL = [
    "models/cross_encoder/ghigliottina_v2_hardneg_from_v1",
    "data/cache/corpus_ngram/paisa_500k.sqlite",
    "data/corpus_indices/corpus_evidence.sqlite",
    "data/cross_encoder_v2/test_top200_full_groups.jsonl",
    "data/cross_encoder_v2/validation_top200_full_groups.jsonl",
    "cache/cross_encoder_scores.sqlite",
    "cache/matrix_pair_scores.sqlite",
    "cache/graph_activation.sqlite",
]

OPTIONAL = [
    "cache/qwen_rag_explanations_test_trifusion_fresh.json",
    "data/cache/mlm",
    "data/cache/embeddings",
    "data/corpora/wiki_it",
    "data/external_corpora",
]


def describe(path: str) -> dict[str, object]:
    target = ROOT / path
    exists = target.exists()
    size = 0
    if exists:
        if target.is_file():
            size = target.stat().st_size
        else:
            size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    return {
        "path": path,
        "exists": exists,
        "type": "directory" if target.is_dir() else "file" if target.is_file() else "missing",
        "size_mb": round(size / 1024 / 1024, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args()

    required = [describe(path) for path in REQUIRED_FOR_FULL]
    optional = [describe(path) for path in OPTIONAL]
    missing_required = [item for item in required if not item["exists"]]

    summary = {
        "project_root": str(ROOT),
        "full_mode_ready": not missing_required,
        "missing_required_count": len(missing_required),
        "required": required,
        "optional": optional,
    }

    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print("TRIghigliottina artifact check")
        print(f"Project root: {ROOT}")
        print(f"Full mode ready: {summary['full_mode_ready']}")
        print()
        print("Required artifacts:")
        for item in required:
            status = "OK" if item["exists"] else "MISSING"
            print(f"  [{status}] {item['path']} ({item['type']}, {item['size_mb']} MB)")
        print()
        print("Optional artifacts:")
        for item in optional:
            status = "OK" if item["exists"] else "missing"
            print(f"  [{status}] {item['path']} ({item['type']}, {item['size_mb']} MB)")

    return 0 if not missing_required else 1


if __name__ == "__main__":
    raise SystemExit(main())

