from __future__ import annotations

import csv
import random
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from evaluate_final_runtime import build_solver_from_args
from load_data import GhigliottinaExample, load_examples, train_validation_split
from main import apply_final_ranking_adjustment


STABLE_ARGS = {
    "system": "hybrid_symbolic_embeddings",
    "embedding_model": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "embedding_per_hint_weight": 0.0,
    "use_mlm": True,
    "mlm_model": "dbmdz/bert-base-italian-xxl-cased",
    "mlm_top_k": 5,
    "mlm_expanded_patterns": True,
    "mlm_topk_strong": 20,
    "mlm_topk_medium": 10,
    "mlm_topk_weak": 5,
    "mlm_score_weight": 2.0,
    "mlm_coverage_weight": 2.0,
    "mlm_pattern_weight": 1.5,
    "mlm_max_boost": 6.0,
    "use_hint_expansion": True,
    "use_corpus_ngram": True,
    "use_external_corpus_ngram": True,
    "external_corpus_index": "data/cache/corpus_ngram/paisa_500k.sqlite",
    "external_corpus_max_results_per_hint": 50,
    "external_corpus_max_candidates_per_example": 100,
}


def stable_args(**overrides) -> SimpleNamespace:
    payload = dict(STABLE_ARGS)
    payload.update(overrides)
    return SimpleNamespace(**payload)


def load_validation() -> tuple[list[GhigliottinaExample], list[GhigliottinaExample]]:
    train_all = load_examples(ROOT / "data" / "raw" / "dataset" / "train.json")
    return train_validation_split(train_all)


def select_split(split: str) -> tuple[list[GhigliottinaExample], list[GhigliottinaExample]]:
    train_split, validation_split = load_validation()
    if split == "train_internal":
        return train_split, train_split
    if split == "validation":
        return train_split, validation_split
    raise ValueError(f"Unsupported experimental split: {split}")


def rank_validation(args: SimpleNamespace, limit: int = 0, apply_final: bool = True):
    train_split, validation = load_validation()
    if limit:
        validation = validation[:limit]
    solver = build_solver_from_args(args, train_split)
    ranked = [(example, solver.rank(example.normalized_hints)) for example in validation]
    return apply_final_ranking_adjustment(ranked) if apply_final else ranked


def rank_split(split: str, args: SimpleNamespace, limit: int = 0, apply_final: bool = True):
    train_split, examples = select_split(split)
    if limit:
        examples = examples[:limit]
    solver = build_solver_from_args(args, train_split)
    ranked = [(example, solver.rank(example.normalized_hints)) for example in examples]
    return apply_final_ranking_adjustment(ranked) if apply_final else ranked


def rank_examples_with_training(
    train_examples: list[GhigliottinaExample],
    examples: list[GhigliottinaExample],
    args: SimpleNamespace,
):
    solver = build_solver_from_args(args, train_examples)
    return [(example, solver.rank(example.normalized_hints)) for example in examples]


def rank_train_out_of_fold(
    args: SimpleNamespace,
    folds: int = 5,
    seed: int = 42,
    limit: int = 0,
    apply_final: bool = True,
):
    train_split, _validation = load_validation()
    if limit:
        train_split = train_split[:limit]
    shuffled = list(train_split)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    fold_count = max(2, folds)
    fold_buckets = [shuffled[index::fold_count] for index in range(fold_count)]
    ranked = []
    all_ids = {example.id for example in train_split}
    for fold_examples in fold_buckets:
        fold_ids = {example.id for example in fold_examples}
        train_examples = [example for example in train_split if example.id in all_ids - fold_ids]
        ranked.extend(rank_examples_with_training(train_examples, fold_examples, args))
    ranked.sort(key=lambda item: item[0].id)
    return apply_final_ranking_adjustment(ranked) if apply_final else ranked


def rank_of_gold(example: GhigliottinaExample, predictions) -> int:
    ranked = [prediction.candidate for prediction in predictions]
    try:
        return ranked.index(example.normalized_solution) + 1
    except ValueError:
        return 0


def metric_summary(ranked_examples) -> dict[str, float]:
    n = len(ranked_examples)
    top1 = top5 = top10 = recall50 = recall100 = recall200 = candidate_recall = 0
    mrr = 0.0
    for example, predictions in ranked_examples:
        rank = rank_of_gold(example, predictions)
        if not rank:
            continue
        candidate_recall += 1
        top1 += int(rank == 1)
        top5 += int(rank <= 5)
        top10 += int(rank <= 10)
        recall50 += int(rank <= 50)
        recall100 += int(rank <= 100)
        recall200 += int(rank <= 200)
        if rank <= 10:
            mrr += 1.0 / rank
    return {
        "examples": float(n),
        "top1": top1 / n,
        "top5": top5 / n,
        "top10": top10 / n,
        "mrr_at_10": mrr / n,
        "recall_at_50": recall50 / n,
        "recall_at_100": recall100 / n,
        "recall_at_200": recall200 / n,
        "candidate_recall": candidate_recall / n,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
