from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path


TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate generated Ghigliottina explanations.")
    parser.add_argument("--generated", default="results/final_explanations/generated_explanations.csv")
    parser.add_argument("--output-dir", default="results/final_explanations")
    parser.add_argument("--bertscore-model", default="bert-base-multilingual-cased")
    parser.add_argument("--bertscore-device", default=None)
    parser.add_argument("--bertscore-batch-size", type=int, default=16)
    parser.add_argument("--skip-bertscore", action="store_true")
    return parser


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text or "")]


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[idx : idx + n]) for idx in range(max(0, len(tokens) - n + 1))]


def f_score(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def rouge_n(reference: str, candidate: str, n: int) -> float:
    ref = Counter(ngrams(tokenize(reference), n))
    cand = Counter(ngrams(tokenize(candidate), n))
    if not ref or not cand:
        return 0.0
    overlap = sum((ref & cand).values())
    return f_score(overlap / sum(cand.values()), overlap / sum(ref.values()))


def lcs_len(a: list[str], b: list[str]) -> int:
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for idx_b, token_b in enumerate(b, start=1):
            if token_a == token_b:
                current.append(previous[idx_b - 1] + 1)
            else:
                current.append(max(previous[idx_b], current[-1]))
        previous = current
    return previous[-1]


def rouge_l(reference: str, candidate: str) -> float:
    ref_tokens = tokenize(reference)
    cand_tokens = tokenize(candidate)
    if not ref_tokens or not cand_tokens:
        return 0.0
    lcs = lcs_len(ref_tokens, cand_tokens)
    return f_score(lcs / len(cand_tokens), lcs / len(ref_tokens))


def sentence_bleu(reference: str, candidate: str, max_n: int = 4) -> float:
    ref_tokens = tokenize(reference)
    cand_tokens = tokenize(candidate)
    if not ref_tokens or not cand_tokens:
        return 0.0
    logs: list[float] = []
    for n in range(1, max_n + 1):
        ref_counts = Counter(ngrams(ref_tokens, n))
        cand_counts = Counter(ngrams(cand_tokens, n))
        overlap = sum((ref_counts & cand_counts).values())
        total = sum(cand_counts.values())
        precision = (overlap + 1.0) / (total + 1.0) if total else 1e-9
        logs.append(math.log(precision))
    brevity_penalty = 1.0
    if len(cand_tokens) < len(ref_tokens):
        brevity_penalty = math.exp(1.0 - len(ref_tokens) / max(len(cand_tokens), 1))
    return brevity_penalty * math.exp(sum(logs) / max_n)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row.get("gold_description", "").strip() and row.get("generated_description", "").strip()
        ]


def try_bertscore(
    rows: list[dict[str, str]],
    model_type: str,
    batch_size: int,
    device: str | None,
) -> tuple[list[float], list[float], list[float], str]:
    try:
        from bert_score import score
    except ImportError:
        return [], [], [], "bert_score package not installed"
    candidates = [row["generated_description"] for row in rows]
    references = [row["gold_description"] for row in rows]
    kwargs = {
        "model_type": model_type,
        "lang": "it",
        "rescale_with_baseline": False,
        "batch_size": batch_size,
        "verbose": False,
    }
    if device:
        kwargs["device"] = device
    precision, recall, f1 = score(candidates, references, **kwargs)
    return precision.tolist(), recall.tolist(), f1.tolist(), ""


def main() -> int:
    args = build_arg_parser().parse_args()
    generated_path = Path(args.generated)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(generated_path)

    bert_precision: list[float] = []
    bert_recall: list[float] = []
    bert_f1: list[float] = []
    bertscore_status = "skipped"
    if rows and not args.skip_bertscore:
        bert_precision, bert_recall, bert_f1, bertscore_status = try_bertscore(
            rows,
            args.bertscore_model,
            args.bertscore_batch_size,
            args.bertscore_device,
        )
        if not bertscore_status:
            bertscore_status = "computed"

    per_example: list[dict[str, object]] = []
    for idx, row in enumerate(rows):
        reference = row["gold_description"]
        candidate = row["generated_description"]
        per_example.append(
            {
                "example_id": row.get("example_id", ""),
                "split": row.get("split", ""),
                "method": row.get("method", ""),
                "gold_solution": row.get("gold_solution", ""),
                "predicted_solution": row.get("predicted_solution", ""),
                "rouge1": rouge_n(reference, candidate, 1),
                "rouge2": rouge_n(reference, candidate, 2),
                "rougeL": rouge_l(reference, candidate),
                "bleu": sentence_bleu(reference, candidate),
                "bertscore_precision": bert_precision[idx] if bert_precision else "",
                "bertscore_recall": bert_recall[idx] if bert_recall else "",
                "bertscore_f1": bert_f1[idx] if bert_f1 else "",
            }
        )

    per_path = output_dir / "description_evaluation_per_example.csv"
    if per_example:
        with per_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(per_example[0].keys()))
            writer.writeheader()
            writer.writerows(per_example)
    else:
        per_path.write_text("", encoding="utf-8")

    summary = {
        "generated": str(generated_path),
        "num_examples_with_gold_description": len(per_example),
        "avg_rouge1": mean([float(row["rouge1"]) for row in per_example]),
        "avg_rouge2": mean([float(row["rouge2"]) for row in per_example]),
        "avg_rougeL": mean([float(row["rougeL"]) for row in per_example]),
        "avg_bleu": mean([float(row["bleu"]) for row in per_example]),
        "bertscore_status": bertscore_status,
        "bertscore_model": args.bertscore_model,
        "avg_bertscore_precision": mean([float(v) for v in bert_precision]),
        "avg_bertscore_recall": mean([float(v) for v in bert_recall]),
        "avg_bertscore_f1": mean([float(v) for v in bert_f1]),
        "per_example_csv": str(per_path),
        "note": "BERTScore should be computed with a multilingual BERT model for final reporting.",
    }
    summary_path = output_dir / "description_evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
