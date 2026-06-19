from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from explanations import build_solution_explanation, description_token_count
from load_data import load_examples, train_validation_split


DATASET_DIR = ROOT / "data" / "raw" / "dataset"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate evidence-grounded Ghigliottina answer explanations for prediction CSV files."
    )
    parser.add_argument("--predictions", default="results/final_evaluation_runtime_predictions.csv")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--method", default="")
    parser.add_argument("--output-csv", default="results/final_explanations/generated_explanations.csv")
    parser.add_argument("--output-jsonl", default="results/final_explanations/generated_explanations.jsonl")
    parser.add_argument("--summary-output", default="results/final_explanations/generated_explanations_summary.json")
    parser.add_argument("--corpus-index", default="data/corpus_indices/corpus_evidence.sqlite")
    parser.add_argument("--max-evidence-per-hint", type=int, default=3)
    parser.add_argument("--generator", choices=["template", "qwen_rag"], default="template")
    parser.add_argument("--llm-endpoint", default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--llm-model", default="Qwen3.5-4B")
    parser.add_argument("--llm-temperature", type=float, default=0.1)
    parser.add_argument("--llm-max-tokens", type=int, default=180)
    parser.add_argument("--llm-timeout", type=float, default=45.0)
    parser.add_argument("--llm-cache", default="cache/qwen_rag_explanations.json")
    parser.add_argument("--limit", type=int, default=None)
    return parser


def load_reference_examples(split: str) -> dict[int, object]:
    if split == "validation":
        examples = load_examples(DATASET_DIR / "train.json")
        _, validation = train_validation_split(examples)
        return {example.id: example for example in validation}
    return {example.id: example for example in load_examples(DATASET_DIR / "test.json")}


def read_prediction_rows(path: Path, split: str, method: str, limit: int | None) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if split and row.get("split") != split:
                continue
            if method and row.get("method") != method:
                continue
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def parse_bool(value: str) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def load_llm_cache(path: Path) -> dict[str, dict[str, object]]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def save_llm_cache(path: Path, cache: dict[str, dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def parse_evidence_items(evidence_json: str) -> list[dict[str, object]]:
    try:
        items = json.loads(evidence_json or "[]")
    except json.JSONDecodeError:
        return []
    return items if isinstance(items, list) else []


def build_qwen_rag_prompt(hints: str, candidate: str, evidence_json: str) -> str:
    evidence_items = parse_evidence_items(evidence_json)
    lines: list[str] = []
    for item in evidence_items:
        hint = str(item.get("hint", "")).strip()
        status = str(item.get("status", "")).strip()
        evidence = str(item.get("evidence", "")).strip()
        if status == "evidence" and evidence:
            lines.append(f"- {hint}: evidenza trovata = \"{evidence}\"")
        else:
            lines.append(f"- {hint}: nessuna evidenza forte trovata")
    evidence_block = "\n".join(lines) if lines else "- nessuna evidenza disponibile"
    return (
        "Scrivi una spiegazione breve in italiano per il gioco della Ghigliottina.\n"
        "La soluzione e' gia' stata scelta da un sistema esterno: non cambiarla.\n\n"
        f"Indizi: {hints}\n"
        f"Soluzione proposta: {candidate}\n\n"
        "Evidenze recuperate automaticamente:\n"
        f"{evidence_block}\n\n"
        "Regole obbligatorie:\n"
        "- usa solo le evidenze disponibili;\n"
        "- non inventare collegamenti non presenti nelle evidenze;\n"
        "- se un indizio non ha evidenza forte, dillo in modo prudente;\n"
        "- non proporre una soluzione alternativa;\n"
        "- massimo 4 frasi oppure 5 punti elenco brevi;\n"
        "- rispondi solo con la descrizione finale.\n"
        "/no_think"
    )


def extract_llm_content(payload: dict[str, object]) -> str:
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return str(message["content"]).strip()
            if isinstance(first.get("text"), str):
                return str(first["text"]).strip()
    if isinstance(payload.get("content"), str):
        return str(payload["content"]).strip()
    return ""


def call_qwen_rag(
    *,
    endpoint: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
) -> tuple[str, float, str]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
        elapsed = time.perf_counter() - started
        payload = json.loads(raw)
        content = extract_llm_content(payload)
        if not content:
            return "", elapsed, "empty_llm_response"
        return content, elapsed, ""
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return "", time.perf_counter() - started, f"{type(exc).__name__}: {exc}"


def maybe_generate_qwen_rag(
    args: argparse.Namespace,
    cache: dict[str, dict[str, object]],
    hints: str,
    candidate: str,
    template_explanation: dict[str, object],
) -> tuple[str, float, str, str]:
    prompt = build_qwen_rag_prompt(hints, candidate, str(template_explanation["evidence_json"]))
    key_payload = {
        "generator": "qwen_rag",
        "model": args.llm_model,
        "prompt": prompt,
        "temperature": args.llm_temperature,
        "max_tokens": args.llm_max_tokens,
    }
    key = hashlib.sha256(json.dumps(key_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    cached = cache.get(key)
    if cached:
        return (
            str(cached.get("generated_description") or template_explanation["generated_description"]),
            0.0,
            str(cached.get("status") or "cache_hit"),
            str(cached.get("error") or ""),
        )
    content, elapsed, error = call_qwen_rag(
        endpoint=args.llm_endpoint,
        model=args.llm_model,
        prompt=prompt,
        temperature=args.llm_temperature,
        max_tokens=args.llm_max_tokens,
        timeout=args.llm_timeout,
    )
    if error or not content:
        content = str(template_explanation["generated_description"])
        status = "fallback_template"
    else:
        status = "llm_generated"
    cache[key] = {
        "generated_description": content,
        "status": status,
        "error": error,
    }
    return content, elapsed, status, error


def main() -> int:
    args = build_arg_parser().parse_args()
    prediction_path = ROOT / args.predictions
    output_csv = ROOT / args.output_csv
    output_jsonl = ROOT / args.output_jsonl
    summary_output = ROOT / args.summary_output
    corpus_index = ROOT / args.corpus_index if args.corpus_index else None
    llm_cache_path = ROOT / args.llm_cache

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)

    examples_by_id = load_reference_examples(args.split)
    prediction_rows = read_prediction_rows(prediction_path, args.split, args.method, args.limit)
    llm_cache = load_llm_cache(llm_cache_path) if args.generator == "qwen_rag" else {}

    output_rows: list[dict[str, object]] = []
    llm_status_counts: dict[str, int] = {}
    for row in prediction_rows:
        example_id = int(row["example_id"])
        example = examples_by_id.get(example_id)
        hints = row.get("hints") or ("; ".join(example.hints) if example else "")
        predicted = row.get("predicted_solution", "")
        explanation = build_solution_explanation(
            hints,
            predicted,
            corpus_index=corpus_index,
            max_evidence_per_hint=args.max_evidence_per_hint,
        )
        generator_status = "template"
        generator_error = ""
        llm_runtime = 0.0
        generated_description = str(explanation["generated_description"])
        if args.generator == "qwen_rag":
            generated_description, llm_runtime, generator_status, generator_error = maybe_generate_qwen_rag(
                args,
                llm_cache,
                hints,
                predicted,
                explanation,
            )
        llm_status_counts[generator_status] = llm_status_counts.get(generator_status, 0) + 1
        runtime_seconds = float(row.get("runtime_seconds") or 0.0)
        explanation_runtime = float(explanation["explanation_runtime_seconds"]) + llm_runtime
        total_runtime = runtime_seconds + explanation_runtime
        output_rows.append(
            {
                "method": row.get("method", ""),
                "example_id": example_id,
                "split": row.get("split", args.split),
                "hints": hints,
                "gold_solution": row.get("gold_solution") or (example.solution if example else ""),
                "predicted_solution": predicted,
                "is_correct_raw": row.get("is_correct_raw", ""),
                "ranking_runtime_seconds": runtime_seconds,
                "explanation_runtime_seconds": explanation_runtime,
                "total_runtime_with_explanation_seconds": total_runtime,
                "timeout_60s_with_explanation": total_runtime > 60.0,
                "is_solved_official_with_explanation": parse_bool(row.get("is_correct_raw", "")) and total_runtime <= 60.0,
                "explanation_generator": args.generator,
                "explanation_generator_status": generator_status,
                "explanation_generator_error": generator_error,
                "generated_description": generated_description,
                "generated_description_tokens": description_token_count(generated_description),
                "gold_description": example.description if example else "",
                "covered_hints": explanation["covered_hints"],
                "fallback_hints": explanation["fallback_hints"],
                "evidence_count": explanation["evidence_count"],
                "evidence_json": explanation["evidence_json"],
            }
        )

    fieldnames = list(output_rows[0].keys()) if output_rows else [
        "method",
        "example_id",
        "split",
        "hints",
        "gold_solution",
        "predicted_solution",
        "generated_description",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
    with output_jsonl.open("w", encoding="utf-8") as handle:
        for item in output_rows:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    if args.generator == "qwen_rag":
        save_llm_cache(llm_cache_path, llm_cache)

    official_solved = sum(1 for item in output_rows if item.get("is_solved_official_with_explanation") is True)
    timeout_count = sum(1 for item in output_rows if item.get("timeout_60s_with_explanation") is True)
    summary = {
        "methodology": "Post-ranking deterministic explanation phase. No test tuning; ranking scores are not modified.",
        "generator": args.generator,
        "llm_endpoint": args.llm_endpoint if args.generator == "qwen_rag" else "",
        "llm_model": args.llm_model if args.generator == "qwen_rag" else "",
        "llm_status_counts": llm_status_counts,
        "predictions": str(prediction_path),
        "split": args.split,
        "method_filter": args.method,
        "examples": len(output_rows),
        "official_solved_with_explanation": official_solved,
        "official_accuracy_with_explanation": official_solved / len(output_rows) if output_rows else 0.0,
        "timeouts_60s_with_explanation": timeout_count,
        "avg_ranking_runtime_seconds": sum(float(item["ranking_runtime_seconds"]) for item in output_rows) / len(output_rows)
        if output_rows
        else 0.0,
        "avg_explanation_runtime_seconds": sum(float(item["explanation_runtime_seconds"]) for item in output_rows) / len(output_rows)
        if output_rows
        else 0.0,
        "avg_total_runtime_with_explanation_seconds": sum(float(item["total_runtime_with_explanation_seconds"]) for item in output_rows)
        / len(output_rows)
        if output_rows
        else 0.0,
        "avg_covered_hints": sum(int(item["covered_hints"]) for item in output_rows) / len(output_rows) if output_rows else 0.0,
        "avg_generated_description_tokens": sum(int(item["generated_description_tokens"]) for item in output_rows) / len(output_rows)
        if output_rows
        else 0.0,
        "output_csv": str(output_csv),
        "output_jsonl": str(output_jsonl),
    }
    summary_output.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
