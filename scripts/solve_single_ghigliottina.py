from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


DEFAULT_PROJECT_ROOT = Path("/home/stefano/projects/GHIGLIOTTINA")
DEFAULT_CROSS_ENCODER = "models/cross_encoder/ghigliottina_v2_hardneg_from_v1"


@dataclass
class SolverState:
    project_root: Path
    solver: object
    cross_encoder_model: object
    cross_encoder_model_path: Path
    cross_encoder_max_length: int
    cross_encoder_device: str
    setup_runtime_seconds: float


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Solve a single Ghigliottina game with the final project pipeline.")
    parser.add_argument("--hints", required=True, help='Five clues separated by semicolons, e.g. "a; b; c; d; e".')
    parser.add_argument("--project-root", default=str(DEFAULT_PROJECT_ROOT))
    parser.add_argument("--top-k-output", type=int, default=10)
    parser.add_argument("--cross-encoder-model", default=DEFAULT_CROSS_ENCODER)
    parser.add_argument("--cross-encoder-top-k", type=int, default=200)
    parser.add_argument("--fusion-alpha", type=float, default=0.70)
    parser.add_argument("--fusion-beta", type=float, default=0.30)
    parser.add_argument("--multi-hint-consistency-rerank", action="store_true")
    parser.add_argument("--consistency-top-k", type=int, default=50)
    parser.add_argument("--consistency-weight", type=float, default=1.0)
    parser.add_argument("--min-strong-coverage", type=int, default=3)
    parser.add_argument("--matrix-rerank", action="store_true")
    parser.add_argument("--corpus-index", default="data/corpus_indices/corpus_evidence.sqlite")
    parser.add_argument("--matrix-top-k", type=int, default=20)
    parser.add_argument("--gamma", type=float, default=0.05)
    parser.add_argument("--profile-runtime", action="store_true")
    parser.add_argument("--cross-encoder-batch-size", type=int, default=16)
    parser.add_argument("--cross-encoder-max-length", type=int, default=192)
    parser.add_argument("--cross-encoder-device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--llm-endpoint", default="http://localhost:8080/v1/chat/completions")
    parser.add_argument("--llm-model", default="Qwen3.5-4B-Q5_K_M.gguf")
    parser.add_argument("--llm-temperature", type=float, default=0.2)
    parser.add_argument("--llm-max-tokens", type=int, default=120)
    parser.add_argument("--llm-timeout", type=float, default=120.0)
    parser.add_argument("--explanation-mode", choices=["evidence_grounded_explanation"], default="evidence_grounded_explanation")
    parser.add_argument("--explanation-output-policy", choices=["template_preferred"], default="template_preferred")
    parser.add_argument("--output-json", default="")
    return parser


def parse_hints(value: str) -> list[str]:
    hints = [item.strip() for item in value.split(";")]
    if len(hints) != 5 or any(not item for item in hints):
        raise SystemExit("Provide exactly five non-empty hints separated by semicolons.")
    return hints


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if math.isclose(lo, hi):
        return [0.0 for _ in values]
    return [(value - lo) / (hi - lo) for value in values]


def load_project_modules(project_root: Path) -> None:
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(project_root / "src"))
    sys.path.insert(0, str(project_root / "scripts"))


def build_stable_solver(project_root: Path):
    from evaluate_final_runtime import build_solver_from_args
    from load_data import load_examples, train_validation_split

    train_all = load_examples(project_root / "data" / "raw" / "dataset" / "train.json")
    train_split, _validation_split = train_validation_split(train_all)
    args = SimpleNamespace(
        system="hybrid_symbolic_embeddings",
        embedding_model="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        use_mlm=True,
        mlm_model="dbmdz/bert-base-italian-xxl-cased",
        mlm_top_k=5,
        mlm_expanded_patterns=True,
        mlm_topk_strong=20,
        mlm_topk_medium=10,
        mlm_topk_weak=5,
        mlm_score_weight=2.0,
        mlm_coverage_weight=2.0,
        mlm_pattern_weight=1.5,
        mlm_max_boost=6.0,
        use_hint_expansion=True,
        use_corpus_ngram=True,
        use_external_corpus_ngram=True,
        external_corpus_index=str(project_root / "data" / "cache" / "corpus_ngram" / "paisa_500k.sqlite"),
        external_corpus_max_results_per_hint=50,
        external_corpus_max_candidates_per_example=100,
        embedding_per_hint_weight=0.0,
    )
    return build_solver_from_args(args, train_split)


def load_cross_encoder_model(args: argparse.Namespace, project_root: Path):
    model_path = Path(args.cross_encoder_model)
    if not model_path.is_absolute():
        model_path = project_root / model_path
    if not model_path.exists():
        raise SystemExit(f"Cross-encoder model not found: {model_path}")
    from sentence_transformers import CrossEncoder

    device = None if args.cross_encoder_device == "auto" else args.cross_encoder_device
    model = CrossEncoder(
        str(model_path),
        max_length=args.cross_encoder_max_length,
        device=device,
        activation_fn=torch.nn.Identity(),
    )
    return model, model_path


def build_solver_state(args: argparse.Namespace) -> SolverState:
    started = time.perf_counter()
    project_root = Path(args.project_root).resolve()
    load_project_modules(project_root)
    solver = build_stable_solver(project_root)
    cross_model, model_path = load_cross_encoder_model(args, project_root)
    return SolverState(
        project_root=project_root,
        solver=solver,
        cross_encoder_model=cross_model,
        cross_encoder_model_path=model_path,
        cross_encoder_max_length=args.cross_encoder_max_length,
        cross_encoder_device=args.cross_encoder_device,
        setup_runtime_seconds=time.perf_counter() - started,
    )


def cross_encoder_scores(model, query_text: str, predictions, batch_size: int) -> tuple[list[float], float]:
    started = time.perf_counter()
    pairs = [[query_text, f"Candidato: {item.candidate}"] for item in predictions]
    scores = model.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False,
        activation_fn=torch.nn.Identity(),
        convert_to_numpy=True,
    )
    return [float(score) for score in np.asarray(scores).reshape(-1)], time.perf_counter() - started


def solve_single(args: argparse.Namespace, state: SolverState | None = None) -> dict:
    started = time.perf_counter()
    if state is None:
        state = build_solver_state(args)
    else:
        load_project_modules(state.project_root)

    from generate_solution_descriptions import (
        build_grounded_prompt,
        call_llm,
        collect_grounding_evidence,
        select_final_description,
        template_from_evidence,
    )
    from main import FINAL_GENERICITY_WEIGHT, FINAL_QUALITY_WEIGHT, FINAL_RANKING_MODE, apply_final_ranking_adjustment
    from multi_hint_consistency import apply_multi_hint_consistency_rerank
    from normalize import normalize_text

    hints = parse_hints(args.hints)
    normalized_hints = tuple(normalize_text(item) for item in hints)
    example = SimpleNamespace(id=0, hints=tuple(hints), normalized_hints=normalized_hints)

    solver = state.solver
    stable_predictions_raw = solver.rank(normalized_hints)
    stable_predictions = apply_final_ranking_adjustment([(example, stable_predictions_raw)])[0][1]
    top_for_cross = stable_predictions[: args.cross_encoder_top_k]

    query_text = "Indizi: " + "; ".join(normalized_hints)
    cross_scores, cross_runtime = cross_encoder_scores(
        state.cross_encoder_model,
        query_text,
        top_for_cross,
        args.cross_encoder_batch_size,
    )
    stable_norm = minmax([float(item.score) for item in top_for_cross])
    cross_norm = minmax(cross_scores)
    fusion_scores = [
        args.fusion_alpha * stable_score + args.fusion_beta * cross_score
        for stable_score, cross_score in zip(stable_norm, cross_norm)
    ]
    fused_items = []
    for item, cross_score, fusion_score in zip(top_for_cross, cross_scores, fusion_scores):
        fused_items.append(
            {
                "candidate": item.candidate,
                "prediction": item,
                "stable_score": item.score,
                "cross_encoder_score": cross_score,
                "fusion_score": fusion_score,
                "sources": list(item.sources),
                "evidence_by_hint": {hint: list(values) for hint, values in (item.evidence or {}).items()},
            }
        )
    fused_items.sort(key=lambda item: (-float(item["fusion_score"]), str(item["candidate"])))
    for idx, item in enumerate(fused_items, start=1):
        item["rank"] = idx

    matrix_runtime = 0.0
    corpus_index_path = Path(args.corpus_index)
    if not corpus_index_path.is_absolute():
        corpus_index_path = state.project_root / corpus_index_path
    corpus_index_used = bool(args.matrix_rerank and corpus_index_path.exists())
    if args.matrix_rerank:
        from hint_candidate_matrix import aggregate_candidate_matrix_scores, build_hint_candidate_matrix

        matrix_started = time.perf_counter()
        matrix_rows = build_hint_candidate_matrix(
            list(normalized_hints),
            fused_items,
            top_k=args.matrix_top_k,
            corpus_index=corpus_index_path if corpus_index_used else None,
            example_id="single",
            gold="",
        )
        aggregates = aggregate_candidate_matrix_scores(matrix_rows)
        prefix = []
        suffix = []
        activation_values = []
        for item in fused_items[: args.matrix_top_k]:
            enriched = dict(item)
            aggregate = aggregates.get(str(item["candidate"]), {})
            enriched.update(aggregate)
            activation_values.append(float(enriched.get("matrix_activation_score", 0.0)))
            prefix.append(enriched)
        activation_norm = minmax(activation_values)
        for item, activation in zip(prefix, activation_norm):
            item["final_matrix_score"] = float(item["fusion_score"]) + args.gamma * activation
        for item in fused_items[args.matrix_top_k :]:
            copied = dict(item)
            copied["final_matrix_score"] = copied["fusion_score"]
            suffix.append(copied)
        fused_items = sorted(prefix, key=lambda item: (-float(item["final_matrix_score"]), str(item["candidate"]))) + suffix
        for idx, item in enumerate(fused_items, start=1):
            item["rank"] = idx
        matrix_runtime = time.perf_counter() - matrix_started
    else:
        for item in fused_items:
            item.update(
                {
                    "matrix_activation_score": None,
                    "final_matrix_score": item["fusion_score"],
                    "pair_mean": None,
                    "coverage_at_02": None,
                    "coverage_at_03": None,
                    "coverage_at_05": None,
                    "pair_scores_by_hint": {},
                }
            )

    if args.multi_hint_consistency_rerank:
        ranked_items = apply_multi_hint_consistency_rerank(
            fused_items,
            list(normalized_hints),
            top_k=args.consistency_top_k,
            weight=args.consistency_weight,
        )
    else:
        ranked_items = []
        for item in fused_items:
            copied = dict(item)
            copied.update(
                {
                    "final_consistency_score": item["fusion_score"],
                    "consistency_adjustment": 0.0,
                    "verified_hint_count": None,
                    "uncovered_hint_count": None,
                    "covered_hints": [],
                    "uncovered_hints": [],
                    "source_coverage_by_hint": {},
                    "confidence_label": "",
                    "coverage_penalty": 0.0,
                    "coverage_bonus": 0.0,
                    "evidence_concentration_penalty": 0.0,
                }
            )
            ranked_items.append(copied)

    predicted_solution = ranked_items[0]["candidate"] if ranked_items else ""
    predicted_consistency = ranked_items[0] if ranked_items else {}

    grounding_args = SimpleNamespace(
        explanation_mode=args.explanation_mode,
        explanation_output_policy=args.explanation_output_policy,
        grounding_max_candidates=1500,
        max_evidence_per_hint=3,
        llm_endpoint=args.llm_endpoint,
        llm_model=args.llm_model,
        temperature=args.llm_temperature,
        max_tokens=args.llm_max_tokens,
        request_timeout=args.llm_timeout,
        allow_thinking=False,
    )
    grounding = collect_grounding_evidence(
        example,
        predicted_solution,
        {"solver": solver},
        grounding_args,
    )
    template_description = template_from_evidence(predicted_solution, grounding)
    generated_grounded = ""
    llm_error = ""
    llm_status_code = ""
    llm_finish_reason = ""
    llm_runtime = 0.0
    llm_failed = False
    llm_used = bool(grounding["evidence_items"])
    if llm_used:
        prompt = build_grounded_prompt(
            "; ".join(hints),
            predicted_solution,
            grounding["evidence_items"],
            grounding["missing_hints"],
            False,
        )
        generated_grounded, llm_runtime, llm_error, llm_status_code, _raw_response, llm_finish_reason = call_llm(
            grounding_args,
            prompt,
        )
        if not generated_grounded:
            llm_failed = True
            generated_grounded = template_description
    else:
        generated_grounded = template_description

    if llm_failed:
        final_description = template_description
        final_source = "template_fallback_after_llm_error"
        llm_rejected = True
        rejection_reason = llm_error or "empty_grounded_llm_response"
    else:
        final_description, final_source, llm_rejected, rejection_reason = select_final_description(
            args=grounding_args,
            generated_grounded=generated_grounded,
            template_description=template_description,
            grounding=grounding,
        )
    if not final_description:
        final_description = template_description or f'Non sono disponibili evidenze sufficienti per "{predicted_solution}".'
    if args.multi_hint_consistency_rerank and predicted_consistency:
        verified_count = predicted_consistency.get("verified_hint_count")
        confidence = predicted_consistency.get("confidence_label", "")
        uncovered = predicted_consistency.get("uncovered_hints", [])
        covered = predicted_consistency.get("covered_hints", [])
        if isinstance(verified_count, int) and verified_count < args.min_strong_coverage:
            final_description = (
                f'La soluzione predetta e\' "{predicted_solution}", ma la confidenza e\' {confidence}: '
                f"le evidenze verificate coprono {verified_count} indizi su 5"
                + (f" ({', '.join(covered)})" if covered else "")
                + (f"; non sono state trovate evidenze sufficienti per {', '.join(uncovered)}. " if uncovered else ". ")
                + final_description
            )
        elif isinstance(verified_count, int):
            final_description = (
                f"La soluzione e' supportata da evidenze distribuite su {verified_count} indizi su 5. "
                + final_description
            )

    top_candidates = []
    for rank, item in enumerate(ranked_items[: args.top_k_output], start=1):
        prediction = item["prediction"]
        top_candidates.append(
            {
                "rank": rank,
                "candidate": item["candidate"],
                "stable_score": item["stable_score"],
                "cross_encoder_score": item["cross_encoder_score"],
                "fusion_score": item["fusion_score"],
                "matrix_activation_score": item.get("matrix_activation_score"),
                "final_matrix_score": item.get("final_matrix_score"),
                "pair_mean": item.get("pair_mean"),
                "coverage_at_02": item.get("coverage_at_02"),
                "coverage_at_03": item.get("coverage_at_03"),
                "coverage_at_05": item.get("coverage_at_05"),
                "pair_scores_by_hint": item.get("pair_scores_by_hint", {}),
                "final_consistency_score": item["final_consistency_score"],
                "consistency_adjustment": item["consistency_adjustment"],
                "verified_hint_count": item["verified_hint_count"],
                "uncovered_hint_count": item["uncovered_hint_count"],
                "covered_hints": item["covered_hints"],
                "uncovered_hints": item["uncovered_hints"],
                "source_coverage_by_hint": item["source_coverage_by_hint"],
                "confidence_label": item["confidence_label"],
                "sources": list(prediction.sources),
            }
        )

    return {
        "hints": hints,
        "normalized_hints": list(normalized_hints),
        "predicted_solution": predicted_solution,
        "top_candidates": top_candidates,
        "evidence": grounding["evidence_items"],
        "covered_hints": grounding["covered_hints"],
        "missing_hints": grounding["missing_hints"],
        "template_description": template_description,
        "generated_description_grounded": generated_grounded,
        "final_description": final_description,
        "final_description_source": final_source,
        "grounded_llm_rejected": llm_rejected,
        "grounded_llm_rejection_reason": rejection_reason,
        "llm_used_for_explanation": llm_used,
        "llm_error": llm_error,
        "llm_status_code": llm_status_code,
        "llm_finish_reason": llm_finish_reason,
        "cross_encoder_used": True,
        "multi_hint_consistency_rerank": bool(args.multi_hint_consistency_rerank),
        "matrix_rerank": bool(args.matrix_rerank),
        "matrix_top_k": args.matrix_top_k,
        "gamma": args.gamma,
        "corpus_index": str(corpus_index_path),
        "corpus_index_used": corpus_index_used,
        "consistency_top_k": args.consistency_top_k,
        "consistency_weight": args.consistency_weight,
        "min_strong_coverage": args.min_strong_coverage,
        "cross_encoder_model": str(state.cross_encoder_model_path),
        "fusion_alpha": args.fusion_alpha,
        "fusion_beta": args.fusion_beta,
        "ranking_mode": FINAL_RANKING_MODE,
        "quality_weight": FINAL_QUALITY_WEIGHT,
        "genericity_weight": FINAL_GENERICITY_WEIGHT,
        "runtime_seconds": time.perf_counter() - started,
        "setup_runtime_seconds": state.setup_runtime_seconds,
        "cross_encoder_runtime_seconds": cross_runtime,
        "matrix_runtime_seconds": matrix_runtime,
        "llm_runtime_seconds": llm_runtime,
    }


def main() -> int:
    args = build_arg_parser().parse_args()
    result = solve_single(args)
    payload = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
