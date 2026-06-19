from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hint_candidate_matrix import (
    aggregate_candidate_matrix_scores,
    build_hint_candidate_matrix,
    get_cache_stats,
    init_cache,
    reset_cache_stats,
)


DEFAULT_ALPHA = 0.70
DEFAULT_BETA = 0.30
GRID_TOP_K = [20, 50, 100]
GRID_GAMMAS = [0.03, 0.05, 0.07, 0.10, 0.15, 0.20]
PROMISING_TOP_K = [50, 75, 100, 150]
PROMISING_GAMMAS = [0.05, 0.07, 0.09, 0.11, 0.13, 0.15, 0.17]
PROMISING_EXTRA_TOP_K = [100, 150]
PROMISING_EXTRA_GAMMAS = [0.03, 0.04, 0.05]
SAFE_TOP_K = [50, 75, 100, 150]
SAFE_GAMMAS = [0.05, 0.07, 0.10, 0.13, 0.15]
SAFE_THRESHOLDS = [0.15, 0.20, 0.25]
SAFE_MIN_COVERAGES = [2, 3]
CLOSE_TOP_K = [50, 100]
CLOSE_GAMMAS = [0.05, 0.07, 0.10, 0.13, 0.15]
CLOSE_MARGINS = [0.02, 0.03, 0.05]
FUNCTION_CANDIDATES = {
    "di",
    "del",
    "dello",
    "della",
    "dei",
    "degli",
    "delle",
    "da",
    "dal",
    "dallo",
    "dalla",
    "dai",
    "dagli",
    "dalle",
    "a",
    "al",
    "allo",
    "alla",
    "ai",
    "agli",
    "alle",
    "il",
    "lo",
    "la",
    "i",
    "gli",
    "le",
    "un",
    "uno",
    "una",
    "che",
    "chi",
    "cui",
    "quale",
    "quali",
    "e",
    "o",
    "ma",
    "se",
    "non",
    "essere",
    "avere",
    "fare",
    "dire",
    "dare",
    "andare",
    "stare",
    "prendere",
}
FUNCTION_NORMALIZE_RE = re.compile(r"[^\w\s'-]", re.UNICODE)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validation-only evaluation for the Hint-Candidate Matrix experiment.")
    parser.add_argument("--groups", default="data/cross_encoder_v2/validation_top200_full_groups.jsonl")
    parser.add_argument("--model-path", default="models/cross_encoder/ghigliottina_v2_hardneg_from_v1")
    parser.add_argument("--matrix-top-k", type=int, default=50)
    parser.add_argument("--gamma", type=float, default=0.05)
    parser.add_argument("--corpus-index", default="data/corpus_indices/corpus_evidence.sqlite")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--use-cross-pair-score", action="store_true")
    parser.add_argument("--use-matrix-cache", action="store_true")
    parser.add_argument("--matrix-cache-db", default="cache/matrix_pair_scores.sqlite")
    parser.add_argument("--rebuild-matrix-cache", action="store_true")
    parser.add_argument("--matrix-feature-cache", default="")
    parser.add_argument("--cross-score-cache", default="cache/cross_encoder_scores.sqlite")
    parser.add_argument("--use-cross-score-cache", action="store_true")
    parser.add_argument("--rebuild-cross-score-cache", action="store_true")
    parser.add_argument("--gamma-grid", default="")
    parser.add_argument("--grid-search", action="store_true")
    parser.add_argument("--promising-grid", action="store_true")
    parser.add_argument("--safe-grid", action="store_true")
    parser.add_argument("--close-only-grid", action="store_true")
    parser.add_argument("--matrix-bonus-mode", choices=["linear", "safe", "close_only"], default="linear")
    parser.add_argument("--activation-threshold", type=float, default=0.20)
    parser.add_argument("--min-matrix-coverage", type=int, default=2)
    parser.add_argument("--close-score-margin", type=float, default=0.03)
    parser.add_argument(
        "--suppress-function-candidate-bonus",
        action="store_true",
        help="Experimental: set matrix bonus to zero for Italian function/generic verb candidates.",
    )
    parser.add_argument("--cache-db", default="")
    parser.add_argument("--profile-runtime", action="store_true")
    parser.add_argument("--output-summary", default="diagnostics/hint_candidate_matrix_validation_summary.json")
    parser.add_argument("--output-cases", default="diagnostics/hint_candidate_matrix_validation_cases.csv")
    parser.add_argument("--output-predictions", default="diagnostics/hint_candidate_matrix_validation_predictions.csv")
    parser.add_argument("--output-matrix", default="diagnostics/hint_candidate_matrix_validation_matrix.csv")
    parser.add_argument("--output-grid", default="diagnostics/hint_candidate_matrix_grid_validation.csv")
    parser.add_argument("--output-promising-grid", default="diagnostics/hint_candidate_matrix_promising_grid_validation.csv")
    parser.add_argument("--output-safe-grid", default="diagnostics/hint_candidate_matrix_safe_grid_validation.csv")
    parser.add_argument("--output-close-grid", default="diagnostics/hint_candidate_matrix_close_only_grid_validation.csv")
    return parser


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_signature(path: Path | str) -> str:
    resolved = resolve_path(str(path))
    if not resolved.exists():
        return f"missing:{resolved}"
    if resolved.is_dir():
        candidates = [resolved / "model.safetensors", resolved / "pytorch_model.bin", resolved / "config.json"]
        parts = [str(resolved)]
        for candidate in candidates:
            if candidate.exists():
                stat = candidate.stat()
                parts.append(f"{candidate.name}:{stat.st_size}:{stat.st_mtime_ns}")
        if len(parts) == 1:
            stat = resolved.stat()
            parts.append(f"dir:{stat.st_mtime_ns}")
        return "|".join(parts)
    stat = resolved.stat()
    return f"{resolved}|size={stat.st_size}|mtime_ns={stat.st_mtime_ns}"


def init_cross_score_cache(cache_db: Path | None, *, rebuild: bool = False) -> sqlite3.Connection | None:
    if not cache_db:
        return None
    cache_db.parent.mkdir(parents=True, exist_ok=True)
    if rebuild and cache_db.exists():
        cache_db.unlink()
    conn = sqlite3.connect(cache_db)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cross_scores (
            model_signature TEXT NOT NULL,
            groups_signature TEXT NOT NULL,
            example_id TEXT NOT NULL,
            candidate TEXT NOT NULL,
            hints_hash TEXT NOT NULL,
            score REAL NOT NULL,
            created_at REAL NOT NULL,
            PRIMARY KEY (model_signature, groups_signature, example_id, candidate, hints_hash)
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_cross_scores_example ON cross_scores(example_id)")
    return conn


def predict_scores_with_cache(
    model: CrossEncoder,
    groups: list[dict[str, Any]],
    batch_size: int,
    *,
    model_path: Path,
    groups_path: Path,
    cache_conn: sqlite3.Connection | None,
) -> tuple[list[list[float]], dict[str, int]]:
    if cache_conn is None:
        return predict_scores(model, groups, batch_size), {"hits": 0, "misses": 0, "puts": 0}

    model_sig = file_signature(model_path)
    groups_sig = file_signature(groups_path)
    hits = misses = puts = 0
    grouped: list[list[float | None]] = []
    missing_pairs: list[list[str]] = []
    missing_meta: list[tuple[int, int, str, str, str]] = []
    for group_idx, group in enumerate(groups):
        query = group.get("query_text") or "Indizi: " + "; ".join(group["hints"])
        hints_hash = stable_hash(group["hints"])
        example_id = str(group["example_id"])
        scores: list[float | None] = []
        for cand_idx, candidate in enumerate(group["candidates"]):
            word = str(candidate["word"])
            row = cache_conn.execute(
                """
                SELECT score FROM cross_scores
                WHERE model_signature = ?
                  AND groups_signature = ?
                  AND example_id = ?
                  AND candidate = ?
                  AND hints_hash = ?
                """,
                (model_sig, groups_sig, example_id, word, hints_hash),
            ).fetchone()
            if row:
                scores.append(float(row[0]))
                hits += 1
            else:
                scores.append(None)
                missing_pairs.append([query, f"Candidato: {word}"])
                missing_meta.append((group_idx, cand_idx, example_id, word, hints_hash))
                misses += 1
        grouped.append(scores)

    if missing_pairs:
        raw_scores = model.predict(
            missing_pairs,
            batch_size=batch_size,
            show_progress_bar=True,
            activation_fn=torch.nn.Identity(),
            convert_to_numpy=True,
        )
        flat = [float(score) for score in np.asarray(raw_scores).reshape(-1)]
        now = time.time()
        for score, (group_idx, cand_idx, example_id, word, hints_hash) in zip(flat, missing_meta):
            grouped[group_idx][cand_idx] = score
            cache_conn.execute(
                """
                INSERT OR REPLACE INTO cross_scores
                (model_signature, groups_signature, example_id, candidate, hints_hash, score, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (model_sig, groups_sig, example_id, word, hints_hash, score, now),
            )
            puts += 1
        cache_conn.commit()
    return [[float(score) for score in group_scores] for group_scores in grouped], {"hits": hits, "misses": misses, "puts": puts}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if lo == hi:
        return [0.0 for _ in values]
    return [(value - lo) / (hi - lo) for value in values]


def normalize_function_candidate(text: str) -> str:
    normalized = FUNCTION_NORMALIZE_RE.sub(" ", str(text).lower())
    normalized = normalized.replace("'", " ")
    return " ".join(normalized.split())


def is_function_candidate(candidate: str) -> bool:
    return normalize_function_candidate(candidate) in FUNCTION_CANDIDATES


def rank_of(gold: str, ranked: list[str]) -> int | None:
    for idx, candidate in enumerate(ranked, start=1):
        if candidate == gold:
            return idx
    return None


def hit(ranks: list[int | None], k: int) -> float:
    return float(np.mean([rank is not None and rank <= k for rank in ranks])) if ranks else 0.0


def mrr_at_10(ranks: list[int | None]) -> float:
    return float(np.mean([0.0 if rank is None or rank > 10 else 1.0 / rank for rank in ranks])) if ranks else 0.0


def metrics(ranks: list[int | None], avg_candidates: float) -> dict[str, float]:
    return {
        "top1": hit(ranks, 1),
        "top5": hit(ranks, 5),
        "top10": hit(ranks, 10),
        "mrr_at_10": mrr_at_10(ranks),
        "r_at_50": hit(ranks, 50),
        "r_at_100": hit(ranks, 100),
        "r_at_200": hit(ranks, 200),
        "candidate_recall": hit(ranks, 200),
        "avg_candidates": avg_candidates,
    }


def events_vs(baseline_ranks: list[int | None], new_ranks: list[int | None]) -> dict[str, int]:
    return {
        "top1_gained": sum(1 for b, n in zip(baseline_ranks, new_ranks) if b != 1 and n == 1),
        "top1_lost": sum(1 for b, n in zip(baseline_ranks, new_ranks) if b == 1 and n != 1),
        "gold_entered_top10": sum(
            1 for b, n in zip(baseline_ranks, new_ranks) if (b is None or b > 10) and n is not None and n <= 10
        ),
        "gold_exited_top10": sum(
            1 for b, n in zip(baseline_ranks, new_ranks) if b is not None and b <= 10 and (n is None or n > 10)
        ),
    }


def predict_scores(model: CrossEncoder, groups: list[dict[str, Any]], batch_size: int) -> list[list[float]]:
    pairs: list[list[str]] = []
    spans: list[tuple[int, int]] = []
    for group in groups:
        start = len(pairs)
        query = group.get("query_text") or "Indizi: " + "; ".join(group["hints"])
        for candidate in group["candidates"]:
            pairs.append([query, f"Candidato: {candidate['word']}"])
        spans.append((start, len(pairs)))
    scores = model.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=True,
        activation_fn=torch.nn.Identity(),
        convert_to_numpy=True,
    )
    flat = [float(score) for score in np.asarray(scores).reshape(-1)]
    return [flat[start:end] for start, end in spans]


def build_fused_items(group: dict[str, Any], cross_scores: list[float], *, alpha: float, beta: float) -> list[dict[str, Any]]:
    candidates = group["candidates"]
    base_norm = minmax([float(candidate.get("score", 0.0)) for candidate in candidates])
    cross_norm = minmax(cross_scores)
    items = []
    for candidate, cross_score, base_score_norm, cross_score_norm in zip(candidates, cross_scores, base_norm, cross_norm):
        fusion_score = alpha * base_score_norm + beta * cross_score_norm
        item = dict(candidate)
        item.update(
            {
                "candidate": candidate["word"],
                "stable_score": float(candidate.get("score", 0.0)),
                "stable_score_norm": float(base_score_norm),
                "cross_encoder_score": float(cross_score),
                "cross_encoder_score_norm": float(cross_score_norm),
                "fusion_score": float(fusion_score),
            }
        )
        items.append(item)
    items.sort(key=lambda item: (-float(item["fusion_score"]), str(item["candidate"])))
    for rank, item in enumerate(items, start=1):
        item["candidate_rank_fusion"] = rank
    return items


def ranked_words(items: list[dict[str, Any]]) -> list[str]:
    return [str(item["candidate"]) for item in items]


def enrich_with_matrix(
    group: dict[str, Any],
    fused_items: list[dict[str, Any]],
    *,
    matrix_top_k: int,
    corpus_index: Path | None,
    use_cross_pair_score: bool,
    cache_conn,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    matrix_rows = build_hint_candidate_matrix(
        group["hints"],
        fused_items,
        top_k=matrix_top_k,
        corpus_index=corpus_index,
        cross_encoder=None,
        use_cross_pair_score=use_cross_pair_score,
        example_id=str(group["example_id"]),
        gold=str(group["gold"]),
        cache_conn=cache_conn,
    )
    aggregates = aggregate_candidate_matrix_scores(matrix_rows)
    output = []
    for item in fused_items:
        enriched = dict(item)
        aggregate = aggregates.get(str(item["candidate"]))
        if aggregate:
            enriched.update(aggregate)
        else:
            enriched.update(empty_matrix_aggregate())
        output.append(enriched)
    return output, matrix_rows


def empty_matrix_aggregate() -> dict[str, Any]:
    return {
        "matrix_activation_score": 0.0,
        "pair_sum": 0.0,
        "pair_mean": 0.0,
        "pair_max": 0.0,
        "pair_min": 0.0,
        "pair_second_worst": 0.0,
        "pair_std": 0.0,
        "coverage_at_02": 0,
        "coverage_at_03": 0,
        "coverage_at_05": 0,
        "pair_scores_by_hint": {},
    }


def load_matrix_feature_cache(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    metadata = {row["key"]: row["value"] for row in conn.execute("SELECT key, value FROM metadata")}
    rows = conn.execute(
        """
        SELECT *
        FROM matrix_features
        ORDER BY example_id, candidate_rank_fusion
        """
    ).fetchall()
    conn.close()
    by_example: dict[str, dict[str, Any]] = {}
    for row in rows:
        example_id = str(row["example_id"])
        group = by_example.setdefault(
            example_id,
            {
                "example_id": example_id,
                "hints": json.loads(row["hints_json"]),
                "gold": str(row["gold"]),
                "candidates": [],
            },
        )
        item = {
            "candidate": str(row["candidate"]),
            "word": str(row["candidate"]),
            "stable_score": float(row["stable_score"]),
            "cross_encoder_score": float(row["cross_encoder_score"]),
            "fusion_score": float(row["fusion_score"]),
            "candidate_rank_fusion": int(row["candidate_rank_fusion"]),
            "matrix_activation_score": float(row["matrix_activation_score"] or 0.0),
            "pair_sum": float(row["pair_sum"] or 0.0),
            "pair_mean": float(row["pair_mean"] or 0.0),
            "pair_max": float(row["pair_max"] or 0.0),
            "pair_min": float(row["pair_min"] or 0.0),
            "pair_second_worst": float(row["pair_second_worst"] or 0.0),
            "pair_std": float(row["pair_std"] or 0.0),
            "coverage_at_02": int(row["coverage_at_02"] or 0),
            "coverage_at_03": int(row["coverage_at_03"] or 0),
            "coverage_at_05": int(row["coverage_at_05"] or 0),
            "pair_scores_by_hint": json.loads(row["pair_scores_by_hint"] or "{}"),
            "evidence_texts": json.loads(row["evidence_texts"] or "[]"),
            "evidence_sources": json.loads(row["evidence_sources"] or "[]"),
        }
        group["candidates"].append(item)
    feature_groups = list(by_example.values())
    for group in feature_groups:
        group["candidates"].sort(key=lambda item: int(item["candidate_rank_fusion"]))
    return feature_groups, metadata


def evaluate_feature_groups(
    feature_groups: list[dict[str, Any]],
    *,
    matrix_top_k: int,
    gamma: float,
    bonus_mode: str,
    activation_threshold: float,
    min_matrix_coverage: int,
    close_score_margin: float,
    suppress_function_candidate_bonus: bool,
    collect_outputs: bool = False,
) -> dict[str, Any]:
    fusion_ranks: list[int | None] = []
    matrix_only_ranks: list[int | None] = []
    fusion_matrix_ranks: list[int | None] = []
    cases: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    for group in feature_groups:
        gold = str(group["gold"])
        items = [dict(item) for item in group["candidates"]]
        fusion_ranked = ranked_words(items)
        matrix_only_items = rank_matrix_only(items, matrix_top_k)
        matrix_only_ranked = ranked_words(matrix_only_items)
        fusion_matrix_items = rank_fusion_matrix(
            items,
            matrix_top_k,
            gamma,
            bonus_mode=bonus_mode,
            activation_threshold=activation_threshold,
            min_matrix_coverage=min_matrix_coverage,
            close_score_margin=close_score_margin,
            suppress_function_candidate_bonus=suppress_function_candidate_bonus,
        )
        fusion_matrix_ranked = ranked_words(fusion_matrix_items)
        fusion_rank = rank_of(gold, fusion_ranked)
        matrix_only_rank = rank_of(gold, matrix_only_ranked)
        fusion_matrix_rank = rank_of(gold, fusion_matrix_ranked)
        fusion_ranks.append(fusion_rank)
        matrix_only_ranks.append(matrix_only_rank)
        fusion_matrix_ranks.append(fusion_matrix_rank)
        if collect_outputs:
            fusion_top1 = items[0] if items else {}
            matrix_only_top1 = matrix_only_items[0] if matrix_only_items else {}
            fusion_matrix_top1 = fusion_matrix_items[0] if fusion_matrix_items else {}
            gold_item = next((item for item in items if item["candidate"] == gold), {})
            cases.append(
                {
                    "example_id": group["example_id"],
                    "hints": "; ".join(group["hints"]),
                    "gold": gold,
                    "fusion_top1": fusion_top1.get("candidate", ""),
                    "fusion_gold_rank": fusion_rank or "",
                    "matrix_only_top1": matrix_only_top1.get("candidate", ""),
                    "matrix_only_gold_rank": matrix_only_rank or "",
                    "fusion_matrix_top1": fusion_matrix_top1.get("candidate", ""),
                    "fusion_matrix_gold_rank": fusion_matrix_rank or "",
                    "top1_gained_vs_fusion": fusion_rank != 1 and fusion_matrix_rank == 1,
                    "top1_lost_vs_fusion": fusion_rank == 1 and fusion_matrix_rank != 1,
                    "gold_entered_top10_vs_fusion": (fusion_rank is None or fusion_rank > 10)
                    and (fusion_matrix_rank is not None and fusion_matrix_rank <= 10),
                    "gold_exited_top10_vs_fusion": (fusion_rank is not None and fusion_rank <= 10)
                    and (fusion_matrix_rank is None or fusion_matrix_rank > 10),
                    "gold_matrix_activation_score": gold_item.get("matrix_activation_score", ""),
                    "fusion_top1_matrix_activation_score": fusion_top1.get("matrix_activation_score", ""),
                    "fusion_matrix_top1_matrix_activation_score": fusion_matrix_top1.get("matrix_activation_score", ""),
                }
            )
            baseline_rank_map = {candidate: rank for rank, candidate in enumerate(fusion_ranked, start=1)}
            write_prediction_rows(predictions, "fusion_baseline", items[:10], gold, baseline_rank_map, fusion_ranked, group["example_id"])
            write_prediction_rows(predictions, "matrix_only", matrix_only_items[:10], gold, baseline_rank_map, matrix_only_ranked, group["example_id"])
            write_prediction_rows(
                predictions,
                f"fusion_matrix_gamma_{gamma:g}",
                fusion_matrix_items[:10],
                gold,
                baseline_rank_map,
                fusion_matrix_ranked,
                group["example_id"],
            )
    avg_candidates = float(np.mean([len(group["candidates"]) for group in feature_groups])) if feature_groups else 0.0
    fusion_metrics = metrics(fusion_ranks, avg_candidates)
    matrix_only_metrics = metrics(matrix_only_ranks, avg_candidates)
    fusion_matrix_metrics = metrics(fusion_matrix_ranks, avg_candidates)
    return {
        "fusion_ranks": fusion_ranks,
        "matrix_only_ranks": matrix_only_ranks,
        "fusion_matrix_ranks": fusion_matrix_ranks,
        "fusion_metrics": fusion_metrics,
        "matrix_only_metrics": matrix_only_metrics,
        "fusion_matrix_metrics": fusion_matrix_metrics,
        "matrix_only_events": events_vs(fusion_ranks, matrix_only_ranks),
        "fusion_matrix_events": events_vs(fusion_ranks, fusion_matrix_ranks),
        "cases": cases,
        "predictions": predictions,
        "matrix_rows": [],
        "runtime_matrix_seconds": 0.0,
    }


def feature_grid_rows(
    feature_groups: list[dict[str, Any]],
    gammas: list[float],
    *,
    matrix_top_k: int,
    bonus_mode: str,
    activation_threshold: float,
    min_matrix_coverage: int,
    close_score_margin: float,
    suppress_function_candidate_bonus: bool,
) -> list[dict[str, Any]]:
    started = time.perf_counter()
    baseline = evaluate_feature_groups(
        feature_groups,
        matrix_top_k=matrix_top_k,
        gamma=0.0,
        bonus_mode="linear",
        activation_threshold=activation_threshold,
        min_matrix_coverage=min_matrix_coverage,
        close_score_margin=close_score_margin,
        suppress_function_candidate_bonus=False,
    )["fusion_metrics"]
    rows = []
    for gamma in gammas:
        result = evaluate_feature_groups(
            feature_groups,
            matrix_top_k=matrix_top_k,
            gamma=gamma,
            bonus_mode=bonus_mode,
            activation_threshold=activation_threshold,
            min_matrix_coverage=min_matrix_coverage,
            close_score_margin=close_score_margin,
            suppress_function_candidate_bonus=suppress_function_candidate_bonus,
        )
        matrix = result["fusion_matrix_metrics"]
        events = result["fusion_matrix_events"]
        rows.append(
            {
                "matrix_top_k": matrix_top_k,
                "gamma": gamma,
                "bonus_mode": bonus_mode,
                "activation_threshold": activation_threshold,
                "min_matrix_coverage": min_matrix_coverage,
                "close_score_margin": close_score_margin,
                "use_cross_pair_score": False,
                "suppress_function_candidate_bonus": suppress_function_candidate_bonus,
                "method": "fusion_plus_matrix_activation",
                "top1": matrix["top1"],
                "top5": matrix["top5"],
                "top10": matrix["top10"],
                "mrr_at_10": matrix["mrr_at_10"],
                "r_at_50": matrix["r_at_50"],
                "r_at_100": matrix["r_at_100"],
                "r_at_200": matrix["r_at_200"],
                "delta_top1_vs_fusion": matrix["top1"] - baseline["top1"],
                "delta_top5_vs_fusion": matrix["top5"] - baseline["top5"],
                "delta_top10_vs_fusion": matrix["top10"] - baseline["top10"],
                "delta_mrr_vs_fusion": matrix["mrr_at_10"] - baseline["mrr_at_10"],
                "top1_gained": events["top1_gained"],
                "top1_lost": events["top1_lost"],
                "gold_entered_top10": events["gold_entered_top10"],
                "gold_exited_top10": events["gold_exited_top10"],
                "runtime_total_seconds": time.perf_counter() - started,
                "runtime_matrix_seconds": 0.0,
                "runtime_corpus_query_seconds": 0.0,
            }
        )
    return rows


def rank_matrix_only(items: list[dict[str, Any]], matrix_top_k: int) -> list[dict[str, Any]]:
    prefix = items[:matrix_top_k]
    suffix = items[matrix_top_k:]
    ranked_prefix = sorted(
        prefix,
        key=lambda item: (-float(item["matrix_activation_score"]), -float(item["fusion_score"]), str(item["candidate"])),
    )
    return ranked_prefix + suffix


def rank_fusion_matrix(
    items: list[dict[str, Any]],
    matrix_top_k: int,
    gamma: float,
    *,
    bonus_mode: str = "linear",
    activation_threshold: float = 0.20,
    min_matrix_coverage: int = 2,
    close_score_margin: float = 0.03,
    suppress_function_candidate_bonus: bool = False,
) -> list[dict[str, Any]]:
    prefix = items[:matrix_top_k]
    suffix = [dict(item) for item in items[matrix_top_k:]]
    activation_norm = minmax([float(item["matrix_activation_score"]) for item in prefix])
    top_fusion_score = float(prefix[0]["fusion_score"]) if prefix else 0.0
    scored_prefix = []
    for item, activation in zip(prefix, activation_norm):
        enriched = dict(item)
        function_candidate = is_function_candidate(str(item.get("candidate", "")))
        function_bonus_suppressed = bool(suppress_function_candidate_bonus and function_candidate)
        allow_bonus = True
        if bonus_mode == "safe":
            allow_bonus = (
                int(item.get("coverage_at_03", 0)) >= min_matrix_coverage
                and float(item.get("matrix_activation_score", 0.0)) >= activation_threshold
            )
        elif bonus_mode == "close_only":
            allow_bonus = abs(float(item["fusion_score"]) - top_fusion_score) <= close_score_margin
        if function_bonus_suppressed:
            allow_bonus = False
        matrix_bonus = gamma * activation if allow_bonus else 0.0
        enriched["final_matrix_score"] = float(item["fusion_score"]) + matrix_bonus
        enriched["matrix_bonus_applied"] = bool(allow_bonus)
        enriched["matrix_bonus"] = float(matrix_bonus)
        enriched["is_function_candidate"] = bool(function_candidate)
        enriched["function_candidate_bonus_suppressed"] = bool(function_bonus_suppressed)
        scored_prefix.append(enriched)
    for item in suffix:
        item["final_matrix_score"] = item.get("fusion_score", 0.0)
        item["matrix_bonus"] = 0.0
        item["is_function_candidate"] = is_function_candidate(str(item.get("candidate", "")))
        item["function_candidate_bonus_suppressed"] = False
    return sorted(scored_prefix, key=lambda item: (-float(item["final_matrix_score"]), str(item["candidate"]))) + suffix


def evaluate(
    groups: list[dict[str, Any]],
    cross_by_group: list[list[float]],
    *,
    alpha: float,
    beta: float,
    matrix_top_k: int,
    gamma: float,
    corpus_index: Path | None,
    use_cross_pair_score: bool,
    bonus_mode: str = "linear",
    activation_threshold: float = 0.20,
    min_matrix_coverage: int = 2,
    close_score_margin: float = 0.03,
    suppress_function_candidate_bonus: bool = False,
    cache_conn=None,
    collect_outputs: bool = False,
) -> dict[str, Any]:
    fusion_ranks: list[int | None] = []
    matrix_only_ranks: list[int | None] = []
    fusion_matrix_ranks: list[int | None] = []
    cases: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    matrix_rows_all: list[dict[str, Any]] = []
    runtime_matrix_seconds = 0.0

    for group, cross_scores in zip(groups, cross_by_group):
        gold = str(group["gold"])
        fused_items = build_fused_items(group, cross_scores, alpha=alpha, beta=beta)
        matrix_started = time.perf_counter()
        items, matrix_rows = enrich_with_matrix(
            group,
            fused_items,
            matrix_top_k=matrix_top_k,
            corpus_index=corpus_index,
            use_cross_pair_score=use_cross_pair_score,
            cache_conn=cache_conn,
        )
        runtime_matrix_seconds += time.perf_counter() - matrix_started
        fusion_ranked = ranked_words(items)
        matrix_only_items = rank_matrix_only(items, matrix_top_k)
        matrix_only_ranked = ranked_words(matrix_only_items)
        fusion_matrix_items = rank_fusion_matrix(
            items,
            matrix_top_k,
            gamma,
            bonus_mode=bonus_mode,
            activation_threshold=activation_threshold,
            min_matrix_coverage=min_matrix_coverage,
            close_score_margin=close_score_margin,
            suppress_function_candidate_bonus=suppress_function_candidate_bonus,
        )
        fusion_matrix_ranked = ranked_words(fusion_matrix_items)
        fusion_rank = rank_of(gold, fusion_ranked)
        matrix_only_rank = rank_of(gold, matrix_only_ranked)
        fusion_matrix_rank = rank_of(gold, fusion_matrix_ranked)
        fusion_ranks.append(fusion_rank)
        matrix_only_ranks.append(matrix_only_rank)
        fusion_matrix_ranks.append(fusion_matrix_rank)

        if not collect_outputs:
            continue

        matrix_rows_all.extend(matrix_rows)
        fusion_top1 = items[0] if items else {}
        matrix_only_top1 = matrix_only_items[0] if matrix_only_items else {}
        fusion_matrix_top1 = fusion_matrix_items[0] if fusion_matrix_items else {}
        gold_item = next((item for item in items if item["candidate"] == gold), {})
        cases.append(
            {
                "example_id": group["example_id"],
                "hints": "; ".join(group["hints"]),
                "gold": gold,
                "fusion_top1": fusion_top1.get("candidate", ""),
                "fusion_gold_rank": fusion_rank or "",
                "matrix_only_top1": matrix_only_top1.get("candidate", ""),
                "matrix_only_gold_rank": matrix_only_rank or "",
                "fusion_matrix_top1": fusion_matrix_top1.get("candidate", ""),
                "fusion_matrix_gold_rank": fusion_matrix_rank or "",
                "top1_gained_vs_fusion": fusion_rank != 1 and fusion_matrix_rank == 1,
                "top1_lost_vs_fusion": fusion_rank == 1 and fusion_matrix_rank != 1,
                "gold_entered_top10_vs_fusion": (fusion_rank is None or fusion_rank > 10)
                and (fusion_matrix_rank is not None and fusion_matrix_rank <= 10),
                "gold_exited_top10_vs_fusion": (fusion_rank is not None and fusion_rank <= 10)
                and (fusion_matrix_rank is None or fusion_matrix_rank > 10),
                "gold_matrix_activation_score": gold_item.get("matrix_activation_score", ""),
                "fusion_top1_matrix_activation_score": fusion_top1.get("matrix_activation_score", ""),
                "fusion_matrix_top1_matrix_activation_score": fusion_matrix_top1.get("matrix_activation_score", ""),
            }
        )
        baseline_rank_map = {candidate: rank for rank, candidate in enumerate(fusion_ranked, start=1)}
        write_prediction_rows(predictions, "fusion_baseline", items[:10], gold, baseline_rank_map, fusion_ranked, group["example_id"])
        write_prediction_rows(
            predictions,
            "matrix_only",
            matrix_only_items[:10],
            gold,
            baseline_rank_map,
            matrix_only_ranked,
            group["example_id"],
        )
        write_prediction_rows(
            predictions,
            f"fusion_matrix_gamma_{gamma:g}",
            fusion_matrix_items[:10],
            gold,
            baseline_rank_map,
            fusion_matrix_ranked,
            group["example_id"],
        )

    avg_candidates = float(np.mean([len(group["candidates"]) for group in groups])) if groups else 0.0
    fusion_metrics = metrics(fusion_ranks, avg_candidates)
    matrix_only_metrics = metrics(matrix_only_ranks, avg_candidates)
    fusion_matrix_metrics = metrics(fusion_matrix_ranks, avg_candidates)
    return {
        "fusion_ranks": fusion_ranks,
        "matrix_only_ranks": matrix_only_ranks,
        "fusion_matrix_ranks": fusion_matrix_ranks,
        "fusion_metrics": fusion_metrics,
        "matrix_only_metrics": matrix_only_metrics,
        "fusion_matrix_metrics": fusion_matrix_metrics,
        "matrix_only_events": events_vs(fusion_ranks, matrix_only_ranks),
        "fusion_matrix_events": events_vs(fusion_ranks, fusion_matrix_ranks),
        "cases": cases,
        "predictions": predictions,
        "matrix_rows": matrix_rows_all,
        "runtime_matrix_seconds": runtime_matrix_seconds,
    }


def write_prediction_rows(
    output: list[dict[str, Any]],
    method: str,
    items: list[dict[str, Any]],
    gold: str,
    baseline_rank_map: dict[str, int],
    method_ranked: list[str],
    example_id: str,
) -> None:
    method_rank_map = {candidate: rank for rank, candidate in enumerate(method_ranked, start=1)}
    for rank, item in enumerate(items, start=1):
        candidate = str(item["candidate"])
        baseline_rank = baseline_rank_map.get(candidate)
        matrix_rank = method_rank_map.get(candidate)
        output.append(
            {
                "example_id": example_id,
                "method": method,
                "rank": rank,
                "candidate": candidate,
                "gold": gold,
                "is_gold": candidate == gold,
                "fusion_score": item.get("fusion_score", ""),
                "matrix_activation_score": item.get("matrix_activation_score", ""),
                "matrix_bonus": item.get("matrix_bonus", ""),
                "final_matrix_score": item.get("final_matrix_score", item.get("fusion_score", "")),
                "matrix_bonus_applied": item.get("matrix_bonus_applied", ""),
                "is_function_candidate": item.get("is_function_candidate", ""),
                "function_candidate_bonus_suppressed": item.get("function_candidate_bonus_suppressed", ""),
                "pair_mean": item.get("pair_mean", ""),
                "coverage_at_02": item.get("coverage_at_02", ""),
                "coverage_at_03": item.get("coverage_at_03", ""),
                "coverage_at_05": item.get("coverage_at_05", ""),
                "pair_scores_by_hint": json.dumps(item.get("pair_scores_by_hint", {}), ensure_ascii=False, sort_keys=True),
                "baseline_rank": baseline_rank or "",
                "matrix_rank": matrix_rank or "",
                "rank_delta": (baseline_rank - matrix_rank) if baseline_rank is not None and matrix_rank is not None else "",
            }
        )


def grid_rows(
    groups: list[dict[str, Any]],
    cross_by_group: list[list[float]],
    *,
    alpha: float,
    beta: float,
    use_cross_pair_score: bool,
    corpus_index: Path | None,
    configs: list[dict[str, Any]],
    cache_conn=None,
    suppress_function_candidate_bonus: bool = False,
) -> list[dict[str, Any]]:
    grid_started = time.perf_counter()
    max_top_k = max(int(config["matrix_top_k"]) for config in configs)
    matrix_runtime = 0.0
    prepared = []
    fusion_ranks: list[int | None] = []
    for group, cross_scores in zip(groups, cross_by_group):
        gold = str(group["gold"])
        fused_items = build_fused_items(group, cross_scores, alpha=alpha, beta=beta)
        matrix_started = time.perf_counter()
        items, _ = enrich_with_matrix(
            group,
            fused_items,
            matrix_top_k=max_top_k,
            corpus_index=corpus_index,
            use_cross_pair_score=use_cross_pair_score,
            cache_conn=cache_conn,
        )
        matrix_runtime += time.perf_counter() - matrix_started
        fusion_ranked = ranked_words(items)
        fusion_ranks.append(rank_of(gold, fusion_ranked))
        prepared.append((gold, items))

    avg_candidates = float(np.mean([len(group["candidates"]) for group in groups])) if groups else 0.0
    fusion = metrics(fusion_ranks, avg_candidates)
    rows = []
    for config in configs:
        top_k = int(config["matrix_top_k"])
        gamma = float(config["gamma"])
        matrix_ranks: list[int | None] = []
        for gold, items in prepared:
            ranked = ranked_words(
                rank_fusion_matrix(
                    items,
                    top_k,
                    gamma,
                    bonus_mode=str(config.get("bonus_mode", "linear")),
                    activation_threshold=float(config.get("activation_threshold", 0.20)),
                    min_matrix_coverage=int(config.get("min_matrix_coverage", 2)),
                    close_score_margin=float(config.get("close_score_margin", 0.03)),
                    suppress_function_candidate_bonus=suppress_function_candidate_bonus
                    or bool(config.get("suppress_function_candidate_bonus", False)),
                )
            )
            matrix_ranks.append(rank_of(gold, ranked))
        matrix = metrics(matrix_ranks, avg_candidates)
        events = events_vs(fusion_ranks, matrix_ranks)
        rows.append(
            {
                "matrix_top_k": top_k,
                "gamma": gamma,
                "bonus_mode": config.get("bonus_mode", "linear"),
                "activation_threshold": config.get("activation_threshold", ""),
                "min_matrix_coverage": config.get("min_matrix_coverage", ""),
                "close_score_margin": config.get("close_score_margin", ""),
                "use_cross_pair_score": use_cross_pair_score,
                "suppress_function_candidate_bonus": suppress_function_candidate_bonus
                or bool(config.get("suppress_function_candidate_bonus", False)),
                "method": "fusion_plus_matrix_activation",
                "top1": matrix["top1"],
                "top5": matrix["top5"],
                "top10": matrix["top10"],
                "mrr_at_10": matrix["mrr_at_10"],
                "r_at_50": matrix["r_at_50"],
                "r_at_100": matrix["r_at_100"],
                "r_at_200": matrix["r_at_200"],
                "delta_top1_vs_fusion": matrix["top1"] - fusion["top1"],
                "delta_top5_vs_fusion": matrix["top5"] - fusion["top5"],
                "delta_top10_vs_fusion": matrix["top10"] - fusion["top10"],
                "delta_mrr_vs_fusion": matrix["mrr_at_10"] - fusion["mrr_at_10"],
                "top1_gained": events["top1_gained"],
                "top1_lost": events["top1_lost"],
                "gold_entered_top10": events["gold_entered_top10"],
                "gold_exited_top10": events["gold_exited_top10"],
                "runtime_total_seconds": time.perf_counter() - grid_started,
                "runtime_matrix_seconds": matrix_runtime,
                "runtime_corpus_query_seconds": matrix_runtime if corpus_index else 0.0,
            }
        )
    return rows


def print_summary(result: dict[str, Any], gamma: float, saved: list[Path]) -> None:
    fusion = result["fusion_metrics"]
    matrix = result["matrix_only_metrics"]
    fusion_matrix = result["fusion_matrix_metrics"]
    events = result["fusion_matrix_events"]
    print("\nHINT-CANDIDATE MATRIX VALIDATION\n")
    print("Fusion baseline:")
    print(f"Top1 {fusion['top1']:.6f}  Top5 {fusion['top5']:.6f}  Top10 {fusion['top10']:.6f}  MRR@10 {fusion['mrr_at_10']:.6f}")
    print("\nMatrix-only:")
    print(f"Top1 {matrix['top1']:.6f}  Top5 {matrix['top5']:.6f}  Top10 {matrix['top10']:.6f}  MRR@10 {matrix['mrr_at_10']:.6f}")
    print(f"\nFusion + matrix gamma={gamma:g}:")
    print(
        f"Top1 {fusion_matrix['top1']:.6f}  Top5 {fusion_matrix['top5']:.6f}  "
        f"Top10 {fusion_matrix['top10']:.6f}  MRR@10 {fusion_matrix['mrr_at_10']:.6f}"
    )
    print("\nEvents vs fusion:")
    print(f"Top1 gained/lost {events['top1_gained']} / {events['top1_lost']}")
    print(f"Gold entered/exited Top10 {events['gold_entered_top10']} / {events['gold_exited_top10']}")
    print("\nSaved:")
    for path in saved:
        print(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def full_grid_configs() -> list[dict[str, Any]]:
    return [{"matrix_top_k": top_k, "gamma": gamma, "bonus_mode": "linear"} for top_k in GRID_TOP_K for gamma in GRID_GAMMAS]


def promising_grid_configs() -> list[dict[str, Any]]:
    configs = [
        {"matrix_top_k": top_k, "gamma": gamma, "bonus_mode": "linear"}
        for top_k in PROMISING_TOP_K
        for gamma in PROMISING_GAMMAS
    ]
    configs.extend(
        {"matrix_top_k": top_k, "gamma": gamma, "bonus_mode": "linear"}
        for top_k in PROMISING_EXTRA_TOP_K
        for gamma in PROMISING_EXTRA_GAMMAS
    )
    seen = set()
    unique = []
    for config in configs:
        key = (config["matrix_top_k"], config["gamma"], config["bonus_mode"])
        if key not in seen:
            seen.add(key)
            unique.append(config)
    return unique


def safe_grid_configs() -> list[dict[str, Any]]:
    return [
        {
            "matrix_top_k": top_k,
            "gamma": gamma,
            "bonus_mode": "safe",
            "activation_threshold": threshold,
            "min_matrix_coverage": coverage,
        }
        for top_k in SAFE_TOP_K
        for gamma in SAFE_GAMMAS
        for threshold in SAFE_THRESHOLDS
        for coverage in SAFE_MIN_COVERAGES
    ]


def close_grid_configs() -> list[dict[str, Any]]:
    return [
        {
            "matrix_top_k": top_k,
            "gamma": gamma,
            "bonus_mode": "close_only",
            "close_score_margin": margin,
        }
        for top_k in CLOSE_TOP_K
        for gamma in CLOSE_GAMMAS
        for margin in CLOSE_MARGINS
    ]


def main() -> int:
    args = build_arg_parser().parse_args()
    started = time.time()
    summary_path = resolve_path(args.output_summary)
    cases_path = resolve_path(args.output_cases)
    predictions_path = resolve_path(args.output_predictions)
    matrix_path = resolve_path(args.output_matrix)
    grid_path = resolve_path(args.output_grid)
    promising_grid_path = resolve_path(args.output_promising_grid)
    safe_grid_path = resolve_path(args.output_safe_grid)
    close_grid_path = resolve_path(args.output_close_grid)

    if args.matrix_feature_cache:
        feature_cache_path = resolve_path(args.matrix_feature_cache)
        feature_groups, feature_metadata = load_matrix_feature_cache(feature_cache_path)
        result = evaluate_feature_groups(
            feature_groups,
            matrix_top_k=args.matrix_top_k,
            gamma=args.gamma,
            bonus_mode=args.matrix_bonus_mode,
            activation_threshold=args.activation_threshold,
            min_matrix_coverage=args.min_matrix_coverage,
            close_score_margin=args.close_score_margin,
            suppress_function_candidate_bonus=args.suppress_function_candidate_bonus,
            collect_outputs=True,
        )
        summary = {
            "split": "validation",
            "test_used": False,
            "test_json_loaded": False,
            "candidate_generation_modified": False,
            "stable_ranking_modified": False,
            "cross_encoder_modified": False,
            "training_done": False,
            "matrix_feature_cache_used": True,
            "matrix_feature_cache": args.matrix_feature_cache,
            "matrix_feature_cache_metadata": feature_metadata,
            "cache_used": True,
            "pair_score_cache_hits": None,
            "pair_score_cache_misses": None,
            "cross_score_cache_hits": None,
            "cross_score_cache_misses": None,
            "matrix_top_k": args.matrix_top_k,
            "gamma": args.gamma,
            "matrix_bonus_mode": args.matrix_bonus_mode,
            "suppress_function_candidate_bonus": args.suppress_function_candidate_bonus,
            "fusion_baseline": result["fusion_metrics"],
            "matrix_only": result["matrix_only_metrics"],
            "fusion_plus_matrix_activation": result["fusion_matrix_metrics"],
            "matrix_only_events_vs_fusion": result["matrix_only_events"],
            "fusion_matrix_events_vs_fusion": result["fusion_matrix_events"],
            "runtime_total_seconds": time.time() - started,
            "runtime_matrix_seconds": 0.0,
            "runtime_corpus_query_seconds": 0.0,
            "runtime_without_cache_estimate": feature_metadata.get("runtime_total_seconds"),
            "notes": "Experimental hint-candidate matrix evaluated validation-only from matrix feature cache.",
        }
        write_json(summary_path, summary)
        write_csv(cases_path, result["cases"], CASE_FIELDS)
        write_csv(predictions_path, result["predictions"], PREDICTION_FIELDS)
        write_csv(matrix_path, [], MATRIX_FIELDS)
        saved = [summary_path, cases_path, predictions_path, matrix_path]
        if args.gamma_grid:
            gammas = [float(value) for value in args.gamma_grid.split(",") if value.strip()]
            rows = feature_grid_rows(
                feature_groups,
                gammas,
                matrix_top_k=args.matrix_top_k,
                bonus_mode=args.matrix_bonus_mode,
                activation_threshold=args.activation_threshold,
                min_matrix_coverage=args.min_matrix_coverage,
                close_score_margin=args.close_score_margin,
                suppress_function_candidate_bonus=args.suppress_function_candidate_bonus,
            )
            write_csv(grid_path, rows, GRID_FIELDS)
            saved.append(grid_path)
        print_summary(result, args.gamma, saved)
        return 0

    groups_path = resolve_path(args.groups)
    model_path = resolve_path(args.model_path)
    corpus_index_path = resolve_path(args.corpus_index) if args.corpus_index else None
    corpus_index_used = bool(corpus_index_path and corpus_index_path.exists())
    if corpus_index_path and not corpus_index_path.exists():
        print(f"warning: corpus index not found, continuing without corpus evidence: {corpus_index_path}", file=sys.stderr)
        corpus_index_path = None
    groups = read_jsonl(groups_path)
    if any(group.get("split") == "test" for group in groups):
        raise ValueError("This script is validation-only; refusing to evaluate groups with split='test'.")

    device = None if args.device == "auto" else args.device
    model = CrossEncoder(str(model_path), max_length=args.max_length, device=device, activation_fn=torch.nn.Identity())
    cross_cache_conn = (
        init_cross_score_cache(resolve_path(args.cross_score_cache), rebuild=args.rebuild_cross_score_cache)
        if args.use_cross_score_cache
        else None
    )
    cross_by_group, cross_cache_stats = predict_scores_with_cache(
        model,
        groups,
        args.batch_size,
        model_path=model_path,
        groups_path=groups_path,
        cache_conn=cross_cache_conn,
    )
    if cross_cache_conn is not None:
        cross_cache_conn.close()
    cache_path = args.matrix_cache_db if args.use_matrix_cache else args.cache_db
    reset_cache_stats()
    cache_conn = init_cache(resolve_path(cache_path), rebuild=args.rebuild_matrix_cache) if cache_path else None

    result = evaluate(
        groups,
        cross_by_group,
        alpha=args.alpha,
        beta=args.beta,
        matrix_top_k=args.matrix_top_k,
        gamma=args.gamma,
        corpus_index=corpus_index_path,
        use_cross_pair_score=args.use_cross_pair_score,
        bonus_mode=args.matrix_bonus_mode,
        activation_threshold=args.activation_threshold,
        min_matrix_coverage=args.min_matrix_coverage,
        close_score_margin=args.close_score_margin,
        suppress_function_candidate_bonus=args.suppress_function_candidate_bonus,
        cache_conn=cache_conn,
        collect_outputs=True,
    )
    matrix_cache_stats = get_cache_stats()
    summary = {
        "split": "validation",
        "test_used": False,
        "test_json_loaded": False,
        "candidate_generation_modified": False,
        "stable_ranking_modified": False,
        "cross_encoder_modified": False,
        "cross_pair_score_default": False,
        "training_done": False,
        "groups_file": args.groups,
        "model_path": args.model_path,
        "alpha": args.alpha,
        "beta": args.beta,
        "matrix_top_k": args.matrix_top_k,
        "gamma": args.gamma,
        "matrix_bonus_mode": args.matrix_bonus_mode,
        "activation_threshold": args.activation_threshold,
        "min_matrix_coverage": args.min_matrix_coverage,
        "close_score_margin": args.close_score_margin,
        "suppress_function_candidate_bonus": args.suppress_function_candidate_bonus,
        "corpus_index": args.corpus_index,
        "corpus_index_used": corpus_index_used,
        "use_cross_pair_score": args.use_cross_pair_score,
        "cache_used": bool(args.use_matrix_cache or args.use_cross_score_cache),
        "matrix_feature_cache_used": False,
        "matrix_cache_db": cache_path,
        "pair_score_cache_hits": matrix_cache_stats["hits"],
        "pair_score_cache_misses": matrix_cache_stats["misses"],
        "cross_score_cache_hits": cross_cache_stats["hits"],
        "cross_score_cache_misses": cross_cache_stats["misses"],
        "cross_score_cache_puts": cross_cache_stats["puts"],
        "fusion_baseline": result["fusion_metrics"],
        "matrix_only": result["matrix_only_metrics"],
        "fusion_plus_matrix_activation": result["fusion_matrix_metrics"],
        "matrix_only_events_vs_fusion": result["matrix_only_events"],
        "fusion_matrix_events_vs_fusion": result["fusion_matrix_events"],
        "runtime_total_seconds": time.time() - started,
        "runtime_matrix_seconds": result["runtime_matrix_seconds"],
        "runtime_corpus_query_seconds": result["runtime_matrix_seconds"] if corpus_index_used else 0.0,
        "runtime_grid_seconds": None,
        "notes": "Experimental hint-candidate matrix evaluated validation-only.",
    }
    write_json(summary_path, summary)
    write_csv(cases_path, result["cases"], CASE_FIELDS)
    write_csv(predictions_path, result["predictions"], PREDICTION_FIELDS)
    write_csv(matrix_path, result["matrix_rows"], MATRIX_FIELDS)
    saved = [summary_path, cases_path, predictions_path, matrix_path]

    if args.grid_search:
        grid_started = time.perf_counter()
        rows = grid_rows(
            groups,
            cross_by_group,
            alpha=args.alpha,
            beta=args.beta,
            use_cross_pair_score=args.use_cross_pair_score,
            corpus_index=corpus_index_path,
            configs=full_grid_configs(),
            cache_conn=cache_conn,
            suppress_function_candidate_bonus=args.suppress_function_candidate_bonus,
        )
        write_csv(grid_path, rows, GRID_FIELDS)
        summary["runtime_grid_seconds"] = time.perf_counter() - grid_started
        write_json(summary_path, summary)
        saved.append(grid_path)
    if args.promising_grid:
        grid_started = time.perf_counter()
        rows = grid_rows(
            groups,
            cross_by_group,
            alpha=args.alpha,
            beta=args.beta,
            use_cross_pair_score=args.use_cross_pair_score,
            corpus_index=corpus_index_path,
            configs=promising_grid_configs(),
            cache_conn=cache_conn,
            suppress_function_candidate_bonus=args.suppress_function_candidate_bonus,
        )
        write_csv(promising_grid_path, rows, GRID_FIELDS)
        summary["runtime_promising_grid_seconds"] = time.perf_counter() - grid_started
        write_json(summary_path, summary)
        saved.append(promising_grid_path)
    if args.safe_grid:
        grid_started = time.perf_counter()
        rows = grid_rows(
            groups,
            cross_by_group,
            alpha=args.alpha,
            beta=args.beta,
            use_cross_pair_score=args.use_cross_pair_score,
            corpus_index=corpus_index_path,
            configs=safe_grid_configs(),
            cache_conn=cache_conn,
            suppress_function_candidate_bonus=args.suppress_function_candidate_bonus,
        )
        write_csv(safe_grid_path, rows, GRID_FIELDS)
        summary["runtime_safe_grid_seconds"] = time.perf_counter() - grid_started
        write_json(summary_path, summary)
        saved.append(safe_grid_path)
    if args.close_only_grid:
        grid_started = time.perf_counter()
        rows = grid_rows(
            groups,
            cross_by_group,
            alpha=args.alpha,
            beta=args.beta,
            use_cross_pair_score=args.use_cross_pair_score,
            corpus_index=corpus_index_path,
            configs=close_grid_configs(),
            cache_conn=cache_conn,
            suppress_function_candidate_bonus=args.suppress_function_candidate_bonus,
        )
        write_csv(close_grid_path, rows, GRID_FIELDS)
        summary["runtime_close_grid_seconds"] = time.perf_counter() - grid_started
        write_json(summary_path, summary)
        saved.append(close_grid_path)
    if cache_conn is not None:
        cache_conn.close()

    print_summary(result, args.gamma, saved)
    return 0


CASE_FIELDS = [
    "example_id",
    "hints",
    "gold",
    "fusion_top1",
    "fusion_gold_rank",
    "matrix_only_top1",
    "matrix_only_gold_rank",
    "fusion_matrix_top1",
    "fusion_matrix_gold_rank",
    "top1_gained_vs_fusion",
    "top1_lost_vs_fusion",
    "gold_entered_top10_vs_fusion",
    "gold_exited_top10_vs_fusion",
    "gold_matrix_activation_score",
    "fusion_top1_matrix_activation_score",
    "fusion_matrix_top1_matrix_activation_score",
]
PREDICTION_FIELDS = [
    "example_id",
    "method",
    "rank",
    "candidate",
    "gold",
    "is_gold",
    "fusion_score",
    "matrix_activation_score",
    "matrix_bonus",
    "final_matrix_score",
    "matrix_bonus_applied",
    "is_function_candidate",
    "function_candidate_bonus_suppressed",
    "pair_mean",
    "coverage_at_02",
    "coverage_at_03",
    "coverage_at_05",
    "pair_scores_by_hint",
    "baseline_rank",
    "matrix_rank",
    "rank_delta",
]
MATRIX_FIELDS = [
    "example_id",
    "hint",
    "candidate",
    "gold",
    "is_gold",
    "candidate_rank_fusion",
    "pattern_score",
    "mwe_score",
    "source_score",
    "train_pair_score",
    "corpus_pair_score",
    "paisa_score",
    "wiki_score",
    "wiki_title_score",
    "wiki_text_score",
    "wiki_redirect_score",
    "cross_pair_score",
    "pair_score",
    "_cache_hit",
    "evidence_source",
    "evidence_text",
]
GRID_FIELDS = [
    "matrix_top_k",
    "gamma",
    "bonus_mode",
    "activation_threshold",
    "min_matrix_coverage",
    "close_score_margin",
    "use_cross_pair_score",
    "suppress_function_candidate_bonus",
    "method",
    "top1",
    "top5",
    "top10",
    "mrr_at_10",
    "r_at_50",
    "r_at_100",
    "r_at_200",
    "delta_top1_vs_fusion",
    "delta_top5_vs_fusion",
    "delta_top10_vs_fusion",
    "delta_mrr_vs_fusion",
    "top1_gained",
    "top1_lost",
    "gold_entered_top10",
    "gold_exited_top10",
    "runtime_total_seconds",
    "runtime_matrix_seconds",
    "runtime_corpus_query_seconds",
]


if __name__ == "__main__":
    raise SystemExit(main())
