from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment_utils import metric_summary, rank_validation, stable_args


def rerank_with_type_penalty(ranked_examples, verb: float, adjective: float, function: float):
    reranked = []
    for example, predictions in ranked_examples:
        adjusted = []
        for item in predictions:
            scores = dict(item.component_scores or {})
            penalty = (
                verb * float(scores.get("candidate_type_verbish", 0.0))
                + adjective * float(scores.get("candidate_type_adjectiveish", 0.0))
                + function * float(scores.get("candidate_type_function_word", 0.0))
            )
            scores["candidate_type_penalty"] = penalty
            scores["final"] = item.score - penalty
            adjusted.append(
                type(item)(
                    candidate=item.candidate,
                    score=item.score - penalty,
                    evidence=item.evidence,
                    sources=item.sources,
                    component_scores=scores,
                )
            )
        reranked.append((example, sorted(adjusted, key=lambda prediction: (-prediction.score, prediction.candidate))))
    return reranked


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate heuristic candidate type penalties on validation.")
    parser.add_argument("--output", default="diagnostics/experimental/candidate_type_penalty_summary.json")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--grid",
        default="0.00:0.00:0.00,0.02:0.01:0.04,0.05:0.02:0.10,0.08:0.04:0.15,0.10:0.05:0.20",
        help="Comma-separated verb:adjective:function additive penalties.",
    )
    return parser


def parse_grid(raw_grid: str) -> list[tuple[float, float, float]]:
    grid = []
    for item in raw_grid.split(","):
        verb, adjective, function = item.split(":")
        grid.append((float(verb), float(adjective), float(function)))
    return grid


def main() -> None:
    args = build_arg_parser().parse_args()
    baseline = rank_validation(stable_args(), limit=args.limit)
    summary = {"baseline": metric_summary(baseline), "grid": {}}
    for verb, adjective, function in parse_grid(args.grid):
        key = f"verb={verb:g},adjective={adjective:g},function={function:g}"
        candidate = rerank_with_type_penalty(baseline, verb=verb, adjective=adjective, function=function)
        summary["grid"][key] = metric_summary(candidate)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
