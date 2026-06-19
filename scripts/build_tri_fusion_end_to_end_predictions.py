from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build final_evaluation_runtime-style predictions for the exploratory tri-fusion test run."
    )
    parser.add_argument("--stable-runtime-predictions", default="results/final_end_to_end_stable/final_evaluation_runtime_predictions.csv")
    parser.add_argument("--tri-cases", default="results/tri_fusion_test_exploratory/tri_fusion_test_cases.csv")
    parser.add_argument("--tri-summary", default="results/tri_fusion_test_exploratory/tri_fusion_test_summary.json")
    parser.add_argument("--output-dir", default="results/final_end_to_end_trifusion")
    return parser


def read_csv_by_id(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {row["example_id"]: row for row in csv.DictReader(handle)}


def parse_bool(value: str) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def main() -> int:
    args = build_arg_parser().parse_args()
    stable_rows = read_csv_by_id(Path(args.stable_runtime_predictions))
    tri_rows = read_csv_by_id(Path(args.tri_cases))
    tri_summary = json.loads(Path(args.tri_summary).read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rerank_runtime_per_example = float(tri_summary["runtime_total_seconds"]) / max(len(tri_rows), 1)
    rows: list[dict[str, object]] = []
    for example_id, tri_row in sorted(tri_rows.items(), key=lambda item: int(item[0])):
        stable = stable_rows.get(example_id, {})
        stable_runtime = float(stable.get("runtime_seconds") or 0.0)
        total_runtime = stable_runtime + rerank_runtime_per_example
        pred = tri_row["tri_fusion_top1"]
        gold = tri_row["gold"]
        rows.append(
            {
                "method": "tri_fusion_promoted",
                "example_id": example_id,
                "split": "test",
                "hints": tri_row["hints"],
                "gold_solution": gold,
                "predicted_solution": pred,
                "is_correct_raw": pred == gold,
                "runtime_seconds": total_runtime,
                "runtime_solution_seconds": stable_runtime,
                "runtime_tri_fusion_rerank_seconds": rerank_runtime_per_example,
                "timeout_60s": total_runtime > 60.0,
                "is_solved_official": pred == gold and total_runtime <= 60.0,
            }
        )

    pred_path = output_dir / "final_evaluation_runtime_predictions.csv"
    with pred_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    correct = sum(1 for row in rows if parse_bool(str(row["is_correct_raw"])))
    solved = sum(1 for row in rows if parse_bool(str(row["is_solved_official"])))
    over = sum(1 for row in rows if parse_bool(str(row["timeout_60s"])))
    summary = {
        "methodology": (
            "Tri-fusion promoted end-to-end test summary. Stable candidate/ranking runtime is measured per example; "
            "tri-fusion reranking runtime is averaged from the batched exploratory tri-fusion run."
        ),
        "split": "test",
        "method": "tri_fusion_promoted",
        "num_examples": total,
        "accuracy_raw": correct / total if total else 0.0,
        "accuracy_with_timeout": solved / total if total else 0.0,
        "num_examples_over_60s": over,
        "avg_stable_runtime_seconds": sum(float(row["runtime_solution_seconds"]) for row in rows) / total if total else 0.0,
        "avg_tri_fusion_rerank_seconds": rerank_runtime_per_example,
        "avg_runtime_seconds": sum(float(row["runtime_seconds"]) for row in rows) / total if total else 0.0,
        "max_runtime_seconds": max(float(row["runtime_seconds"]) for row in rows) if rows else 0.0,
        "tri_fusion_metrics": tri_summary["methods"]["tri_fusion"],
        "fusion_baseline_metrics": tri_summary["methods"]["fusion_baseline"],
        "events_vs_fusion": tri_summary["events_vs_fusion"],
        "predictions_csv": str(pred_path),
    }
    summary_path = output_dir / "final_evaluation_runtime_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
