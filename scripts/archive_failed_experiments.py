from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_ROOT = ROOT / "archive" / "failed_experiments"


PROTECTED = {
    "main.py",
    "src",
    "data/raw",
    "data/cache/corpus_ngram",
    "data/cache/shortlist",
    "data/corpus_indices",
    "data/lexical_resources",
    "cache/cross_encoder_scores.sqlite",
    "cache/matrix_pair_scores.sqlite",
    "cache/graph_activation.sqlite",
    "models/cross_encoder/ghigliottina_v2_hardneg_from_v1",
    "results/final_baseline",
    "docs/FROZEN_BASELINE_GHIGLIOTTINA_1.md",
    "docs/PIPELINE_PHASES_GHIGLIOTTINA_1.md",
    "dist/GHIGLIOTTINA_1_CLEAN_FINAL_PACK.tar.gz",
}


GROUPS: dict[str, list[str]] = {
    "qwen_lora_failed": [
        "data/qwen_lora",
        "data/qwen_lora_choose",
        "data/qwen_lora_override",
        "data/qwen_lora_override_grid",
        "data/qwen_lora_pairwise_balanced",
        "data/qwen_lora_pointwise_score",
        "models/qwen_lora",
        "dist/qwen_lora_kaggle",
        "dist/qwen_lora_choose_kaggle",
        "dist/qwen_lora_override_kaggle",
        "dist/qwen_lora_override_grid_kaggle",
        "dist/qwen_lora_pairwise_balanced_kaggle",
        "dist/qwen_next_experiments_kaggle",
        "dist/qwen_pointwise_on_trifusion_kaggle",
        "dist/ghigliottina_qwen_pointwise_trifusion_colab_pack",
        "dist/qwen_lora_kaggle_pack.tar.gz",
        "dist/qwen_lora_kaggle_pack.zip",
        "dist/qwen_lora_choose_kaggle_pack.zip",
        "dist/qwen_lora_override_kaggle_pack.zip",
        "dist/qwen_lora_override_grid_kaggle_pack.zip",
        "dist/qwen_lora_pairwise_balanced_kaggle_pack.zip",
        "dist/qwen_next_experiments_kaggle_pack.zip",
        "dist/qwen_pointwise_on_trifusion_kaggle_pack.zip",
        "dist/ghigliottina_qwen_pointwise_trifusion_colab_pack.zip",
        "qwen_lora_results.zip",
        "qwen_lora_results.zip:Zone.Identifier",
        "logs/llama-server-debug-one.log",
        "logs/llama-server-debug-thinking.log",
        "logs/llama-server-debug-two.log",
        "logs/llama-server-qwen-top10-rerank.log",
        "logs/llama-server-qwen-top20.log",
        "docs/QWEN_LORA_KAGGLE.md",
        "docs/QWEN_NEXT_EXPERIMENTS_KAGGLE.md",
        "docs/QWEN_PAIRWISE_BALANCED_KAGGLE.md",
        "docs/QWEN_POINTWISE_TRIFUSION_COLAB.md",
        "scripts/build_qwen_lora_dataset.py",
        "scripts/build_qwen_lora_choose_dataset.py",
        "scripts/build_qwen_lora_override_dataset.py",
        "scripts/build_qwen_lora_override_grid_dataset.py",
        "scripts/build_qwen_lora_pairwise_balanced_dataset.py",
        "scripts/build_qwen_lora_pointwise_score_dataset.py",
        "scripts/evaluate_qwen_lora_adapter.py",
        "scripts/evaluate_qwen_lora_choose_adapter.py",
        "scripts/evaluate_qwen_lora_override_adapter.py",
        "scripts/evaluate_qwen_lora_override_grid_adapter.py",
        "scripts/evaluate_qwen_lora_pairwise_balanced_adapter.py",
        "scripts/evaluate_qwen_lora_pointwise_score_adapter.py",
        "scripts/evaluate_qwen_pointwise_on_trifusion.py",
        "scripts/blend_reranker_with_trifusion.py",
        "scripts/train_qwen_lora_reranker.py",
        "scripts/run_qwen_lora_kaggle.sh",
        "scripts/run_qwen_lora_choose_kaggle.sh",
        "scripts/run_qwen_lora_override_kaggle.sh",
        "scripts/run_qwen_lora_override_grid_kaggle.sh",
        "scripts/run_qwen_lora_pairwise_balanced_kaggle.sh",
        "scripts/run_qwen_lora_pairwise_sym_eval_kaggle.sh",
        "scripts/run_qwen_lora_pointwise_score_kaggle.sh",
        "scripts/run_qwen_pointwise_trifusion_colab.sh",
    ],
    "lambdarank_failed": [
        "models/lambdarank",
        "models/ltr",
        "dist/ghigliottina_rich_ltr_colab_pack.zip",
        "dist/ghigliottina_rich_ltr_colab_pack.zip.sha256",
        "dist/ghigliottina_rich_ltr_colab_pack_manifest.txt",
        "docs/LAMBDARANK_DIAGNOSIS.md",
        "docs/RICH_LAMBDARANK_STATUS.md",
        "docs/RICH_LTR_COLAB_PACK_README.md",
        "docs/RICH_LTR_TRAIN_SIGNALS_NEXT.md",
        "requirements-rich-ltr-colab.txt",
        "scripts/training/build_rich_ltr_dataset.py",
        "scripts/training/export_rich_signals_from_groups.py",
        "scripts/training/run_rich_ltr_with_train_signals.sh",
        "scripts/training/train_rich_lambdarank.py",
        "scripts/training/train_lambdarank.py",
        "scripts/training/train_lambdarank_v2.py",
        "scripts/training/evaluate_lambdarank_blend_v2.py",
        "scripts/training/join_features_with_trifusion.py",
        "scripts/train_ltr_reranker.py",
        "scripts/evaluate_ltr_blend.py",
        "scripts/export_ltr_features.py",
        "diagnostics/experimental/ltr_features_train_internal.csv",
        "diagnostics/experimental/ltr_features_train_oof.csv",
        "diagnostics/experimental/ltr_features_validation.csv",
        "diagnostics/experimental/ltr_features_validation_joined.csv",
        "diagnostics/experimental/ltr_hgb_blend_summary.json",
        "diagnostics/experimental/ltr_hgb_oof_summary.json",
        "diagnostics/experimental/ltr_hgb_oof_validation_predictions.csv",
        "diagnostics/experimental/ltr_hgb_summary.json",
        "diagnostics/experimental/ltr_hgb_validation_predictions.csv",
        "diagnostics/experimental/ltr_logreg_blend_summary.json",
        "diagnostics/experimental/ltr_logreg_oof_summary.json",
        "diagnostics/experimental/ltr_logreg_oof_validation_predictions.csv",
        "diagnostics/experimental/ltr_logreg_summary.json",
        "diagnostics/experimental/ltr_logreg_validation_predictions.csv",
        "diagnostics/experimental/ltr_blend_check.json",
        "diagnostics/experimental/rich_lambdarank_summary.json",
        "diagnostics/experimental/rich_lambdarank_validation_predictions.csv",
        "diagnostics/experimental/rich_ltr_dataset_summary.json",
        "diagnostics/experimental/rich_ltr_train_oof.csv",
        "diagnostics/experimental/rich_ltr_validation.csv",
        "diagnostics/experimental/rich_signals_validation_smoke.csv",
        "diagnostics/experimental/rich_signals_validation_smoke_summary.json",
        "diagnostics/experimental/rich_signals_validation_top200.csv",
        "diagnostics/experimental/rich_signals_validation_top200_summary.json",
    ],
    "other_failed_or_stale_experiments": [
        "src/ghigliottina_plus",
        "configs/enhanced_pipeline.yaml",
        "configs/enhanced_pipeline_minimal.yaml",
        "configs/enhanced_pipeline_all_on.yaml",
        "configs/enhanced_pipeline_safe.yaml",
        "docs/IMPROVEMENTS.md",
        "docs/QUICKSTART_ENHANCED.md",
        "scripts/run/ablate_enhanced_features.py",
        "scripts/run/debug_llm_one.py",
        "scripts/run/dump_baseline_ranked.py",
        "scripts/run/rerank_predictions_csv.py",
        "scripts/run/rerank_top10_with_llm.py",
        "scripts/run/run_pipeline_enhanced.py",
        "scripts/smoke_test_enhanced.py",
        "experiments/enhanced",
        "diagnostics/experimental/enhanced_ablation_check",
        "diagnostics/experimental/enhanced_off_check",
        "diagnostics/experimental/enhanced_safe_check",
        "diagnostics/experimental/embedding_per_hint_gained_lost_validation.csv",
        "diagnostics/experimental/embedding_per_hint_summary_validation.json",
        "diagnostics/experimental/llm_top20_reranker_summary_validation.json",
        "diagnostics/experimental/llm_top20_reranker_validation.csv",
        "diagnostics/experimental/wiki_window_1k_minc2.sqlite",
        "diagnostics/experimental/wiki_window_1k_minc2_rerank_summary.json",
        "diagnostics/experimental/wiki_window_5k.log",
        "diagnostics/experimental/wiki_window_5k.sqlite",
        "diagnostics/experimental/wiki_window_smoke.sqlite",
        "diagnostics/experimental/wiki_window_smoke_rerank_summary.json",
        "scripts/build_wiki_window_index.py",
        "scripts/evaluate_wiki_window_rerank.py",
        "scripts/evaluate_llm_top20_reranker.py",
        "scripts/compare_embedding_per_hint.py",
        "scripts/diagnose_genericity_normalization.py",
        "scripts/diagnose_recall_misses.py",
        "diagnostics/experimental/qwen_lora_eval",
        "diagnostics/experimental/qwen_lora_smoke_data",
        "results/enhanced",
        "experiments/safe_validation_checks",
        "kaggle_top800_validation_experiment",
        "data/cross_encoder_v3_hardneg_tri_fusion",
        "models/cross_encoder_v3",
        "scripts/training",
        "diagnostics/experimental/candidate_recall_misses_validation.csv",
        "diagnostics/experimental/candidate_type_penalty_summary.json",
        "diagnostics/experimental/genericity_normalization_cases_validation.csv",
        "diagnostics/experimental/genericity_normalization_summary_validation.json",
    ],
}


def is_protected(rel: str) -> bool:
    rel = rel.strip("/").replace("\\", "/")
    for protected in PROTECTED:
        protected = protected.strip("/").replace("\\", "/")
        if rel == protected or rel.startswith(protected + "/") or protected.startswith(rel + "/"):
            return True
    return False


def collect_ops() -> list[dict[str, str]]:
    ops = []
    for group, paths in GROUPS.items():
        for rel in paths:
            rel = rel.replace("\\", "/").strip("/")
            src = ROOT / rel
            if is_protected(rel):
                ops.append({"group": group, "src": rel, "dst": "", "status": "protected_skip"})
                continue
            if not src.exists():
                ops.append({"group": group, "src": rel, "dst": "", "status": "missing_skip"})
                continue
            dst = ARCHIVE_ROOT / group / rel
            ops.append({"group": group, "src": rel, "dst": str(dst.relative_to(ROOT)), "status": "move"})
    return ops


def validate(ops: list[dict[str, str]]) -> dict[str, object]:
    moves = [op for op in ops if op["status"] == "move"]
    destinations = [op["dst"] for op in moves]
    duplicate_destinations = sorted({dst for dst in destinations if destinations.count(dst) > 1})
    existing_destinations = sorted(op["dst"] for op in moves if (ROOT / op["dst"]).exists())
    return {
        "moves": len(moves),
        "missing_skips": sum(1 for op in ops if op["status"] == "missing_skip"),
        "protected_skips": sum(1 for op in ops if op["status"] == "protected_skip"),
        "duplicate_destinations": duplicate_destinations,
        "existing_destinations": existing_destinations,
        "fatal": bool(duplicate_destinations or existing_destinations),
    }


def write_report(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Archive failed GHIGLIOTTINA 1 experimental branches.")
    parser.add_argument("--apply", action="store_true", help="Actually move files. Default is dry-run.")
    parser.add_argument("--report", default="diagnostics/project_cleanup/failed_experiments_archive_report.json")
    args = parser.parse_args()

    ops = collect_ops()
    validation = validate(ops)
    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "apply" if args.apply else "dry-run",
        "archive_root": str(ARCHIVE_ROOT.relative_to(ROOT)),
        "validation": validation,
        "operations": ops,
    }
    write_report(ROOT / args.report, report)

    print("ARCHIVE FAILED EXPERIMENTS", "(APPLY)" if args.apply else "(DRY-RUN)")
    print(f"  moves: {validation['moves']}")
    print(f"  missing skips: {validation['missing_skips']}")
    print(f"  protected skips: {validation['protected_skips']}")
    print(f"  duplicate destinations: {len(validation['duplicate_destinations'])}")
    print(f"  existing destinations: {len(validation['existing_destinations'])}")
    print(f"  report: {args.report}")

    if validation["fatal"]:
        raise SystemExit("Fatal validation error; no files moved.")

    if args.apply:
        for op in ops:
            if op["status"] != "move":
                continue
            src = ROOT / op["src"]
            dst = ROOT / op["dst"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            print(f"  moved {op['src']} -> {op['dst']}")
    else:
        for op in [op for op in ops if op["status"] == "move"][:40]:
            print(f"  would move {op['src']} -> {op['dst']}")
        if validation["moves"] > 40:
            print(f"  ... {validation['moves'] - 40} more")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
