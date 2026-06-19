"""
Crea il pack pulito e presentabile della pipeline GHIGLIOTTINA 1.
Output: dist/GHIGLIOTTINA_1_CLEAN_FINAL_PACK.tar.gz

Uso:
    python scripts/make_clean_final_pack.py [--skip-model] [--skip-corpus]

Opzioni:
    --skip-model    Esclude il modello CE (2.1 GB) per pack leggero
    --skip-corpus   Esclude corpus e corpora grandi
"""

import os
import csv
import json
import tarfile
import argparse
from pathlib import Path
from datetime import datetime

BASE = Path(__file__).parent.parent
DIST = BASE / "dist"
DIST.mkdir(parents=True, exist_ok=True)

PACK_NAME = "GHIGLIOTTINA_1_CLEAN_FINAL_PACK"
PACK_NOTES_PATH = DIST / "PACK_NOTES.md"

# ──────────────────────────────────────────────────────────────────
# File da includere nel pack (path relativi alla root del progetto)
# ──────────────────────────────────────────────────────────────────

INCLUDE_PATTERNS = [
    # Core source — TUTTO
    "src/",
    # Entry points principali
    "main.py",
    "requirements.txt",
    "requirements-dl.txt",
    "README.md",
    ".gitignore",
    # Script essenziali
    "scripts/evaluate_final_runtime.py",
    "scripts/solve_single_ghigliottina.py",
    "scripts/export_cross_encoder_test_top200.py",
    "scripts/evaluate_cross_encoder_test_top200.py",
    "scripts/train_cross_encoder.py",
    "scripts/prepare_lexical_resources.py",
    "scripts/prepare_external_corpora.py",
    "scripts/build_corpus_evidence_index.py",
    "scripts/audit_corpus_index.py",
    "scripts/evaluate_hint_candidate_matrix.py",
    "scripts/evaluate_graph_activation.py",
    "scripts/evaluate_multi_hint_consistency.py",
    "scripts/audit_project_files.py",
    "scripts/verify_final_pipeline.py",
    "scripts/apply_safe_cleanup.py",
    "scripts/make_clean_final_pack.py",
    # Dataset raw
    "data/raw/dataset/train.json",
    "data/raw/dataset/test.json",
    "data/raw/lexical_resources/demauro.poli",
    "data/raw/lexical_resources/polirematiche",
    "data/raw/lexical_resources/proverbi",
    # Validation/test data per CE
    "data/cross_encoder_v2/validation_top200_full_groups.jsonl",
    "data/cross_encoder_v2/test_top200_full_groups.jsonl",
    # Config CE
    "data/cache/cross_encoder/best_cross_encoder_config.json",
    "data/cache/shortlist/best_shortlist_config.json",
    # Risorse lessicali
    "data/lexical_resources/lexical_resources.sqlite",
    # Cache essenziali (costose da rigenerare)
    "cache/cross_encoder_scores.sqlite",
    "cache/graph_activation.sqlite",
    "cache/matrix_pair_scores.sqlite",
    "data/cache/corpus_ngram/paisa_500k.sqlite",
    # Documentazione
    "docs/",
    "docs/FROZEN_BASELINE_GHIGLIOTTINA_1.md",
    # Risultati finali
    "results/final_baseline/",
    "results/final_evaluation_runtime_predictions.csv",
    "results/final_evaluation_runtime_summary.json",
    "results/final_evaluation_runtime_predictions_test_cross_encoder.csv",
    "results/final_evaluation_runtime_summary_test_cross_encoder.json",
    "results/final_evaluation_runtime_predictions_validation_cross_encoder.csv",
    "results/final_evaluation_runtime_summary_validation_cross_encoder.json",
    # Diagnostics finali
    "diagnostics/project_cleanup/",
    "diagnostics/final_pipeline_verification/",
    "diagnostics/final_validation_tri_fusion_summary_top150_gm017_gg006_depth1_linear.json",
    "diagnostics/final_validation_tri_fusion_predictions_top150_gm017_gg006_depth1_linear.csv",
]

# File pesanti opzionali
INCLUDE_MODEL = [
    "models/cross_encoder/ghigliottina_v2_hardneg_from_v1/model.safetensors",
    "models/cross_encoder/ghigliottina_v2_hardneg_from_v1/tokenizer.json",
    "models/cross_encoder/ghigliottina_v2_hardneg_from_v1/tokenizer_config.json",
    "models/cross_encoder/ghigliottina_v2_hardneg_from_v1/config.json",
    "models/cross_encoder/ghigliottina_v2_hardneg_from_v1/training_config.json",
    "models/cross_encoder/ghigliottina_v2_hardneg_from_v1/training_metrics.json",
    "models/cross_encoder/ghigliottina_v2_hardneg_from_v1/README.md",
]

INCLUDE_CORPUS = [
    "data/corpus_indices/corpus_evidence.sqlite",
    "data/external_corpora/paisa.raw.utf8.gz",
]

# Sempre esclusi
ALWAYS_EXCLUDE = {
    ".venv",
    "__pycache__",
    ".ipynb_checkpoints",
    ".pyc",
    ".DS_Store",
    ".pid",
}


def should_exclude(path: Path) -> bool:
    for part in path.parts:
        if part in ALWAYS_EXCLUDE:
            return True
    return any(str(path).endswith(ext) for ext in {".pyc", ".DS_Store", ".pid"})


def collect_files(patterns: list[str]) -> list[Path]:
    """Raccoglie file effettivi da un elenco di pattern (file o directory)."""
    collected = []
    seen = set()
    for pat in patterns:
        p = BASE / pat
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and not should_exclude(f) and f not in seen:
                    collected.append(f)
                    seen.add(f)
        elif p.is_file():
            if not should_exclude(p) and p not in seen:
                collected.append(p)
                seen.add(p)
        # file non trovato: skip silenzioso
    return collected


def write_pack_notes(include_model: bool, include_corpus: bool) -> Path:
    model_note = (
        "Full pack: cross-encoder model files are included, so CE fusion and "
        "tri-fusion validation runs can use the bundled model."
        if include_model
        else (
            "Light pack: cross-encoder model omitted. CE fusion and tri-fusion "
            "cannot be reproduced unless models/cross_encoder/"
            "ghigliottina_v2_hardneg_from_v1/ is restored."
        )
    )
    corpus_note = (
        "Corpus sources/indexes requested for the full pack are included."
        if include_corpus
        else "Corpus sources requested via INCLUDE_CORPUS were omitted by --skip-corpus."
    )
    PACK_NOTES_PATH.write_text(
        "\n".join(
            [
                "# GHIGLIOTTINA 1 Pack Notes",
                "",
                model_note,
                "",
                corpus_note,
                "",
                "The pack intentionally excludes .venv, Python bytecode, old run directories,",
                "legacy zip outputs, and transient cache artifacts not listed as required.",
                "",
                "Methodological levels:",
                "- Stable final test baseline: final_quality_specificity.",
                "- Optional CE test branch: 0.70 stable ranking + 0.30 cross-encoder.",
                "- Tri-fusion branch: validation-best experimental configuration, not a final test pipeline.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return PACK_NOTES_PATH


def main():
    parser = argparse.ArgumentParser(description="Crea pack finale GHIGLIOTTINA 1")
    parser.add_argument("--skip-model", action="store_true", help="Escludi modello CE (2.1 GB)")
    parser.add_argument("--skip-corpus", action="store_true", help="Escludi corpus grandi")
    args = parser.parse_args()

    patterns = list(INCLUDE_PATTERNS)
    if not args.skip_model:
        patterns.extend(INCLUDE_MODEL)
    if not args.skip_corpus:
        patterns.extend(INCLUDE_CORPUS)

    files = collect_files(patterns)
    notes_path = write_pack_notes(include_model=not args.skip_model, include_corpus=not args.skip_corpus)
    if notes_path not in files:
        files.append(notes_path)

    # ── Manifesto ─────────────────────────────────────────────────
    manifest_rows = []
    total_bytes = 0
    for f in files:
        size = f.stat().st_size
        total_bytes += size
        rel = str(f.relative_to(BASE))
        manifest_rows.append({
            "path": rel,
            "size_kb": round(size / 1024, 1),
            "size_mb": round(size / 1024 / 1024, 2),
        })

    with open(DIST / "pack_manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "size_kb", "size_mb"])
        writer.writeheader()
        writer.writerows(sorted(manifest_rows, key=lambda r: r["path"]))

    # ── Summary ────────────────────────────────────────────────────
    summary = {
        "pack_name": PACK_NAME,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "include_model": not args.skip_model,
        "include_corpus": not args.skip_corpus,
        "reproducibility_note": (
            "complete_pack_includes_cross_encoder_model"
            if not args.skip_model
            else "light_pack_omits_cross_encoder_model_ce_fusion_and_trifusion_require_restored_model"
        ),
        "excludes": [".venv", "__pycache__", "*.pyc", ".DS_Store", "*.pid", "old run directories", "legacy zip outputs"],
        "total_files": len(files),
        "total_size_mb": round(total_bytes / 1024 / 1024, 1),
        "total_size_gb": round(total_bytes / 1024 / 1024 / 1024, 2),
    }

    # ── Tar.gz ────────────────────────────────────────────────────
    pack_path = DIST / f"{PACK_NAME}.tar.gz"
    print(f"Creazione {pack_path} ...")
    print(f"  File da includere: {len(files)}")
    print(f"  Dimensione totale: {total_bytes / 1024 / 1024:.0f} MB")
    print()

    with tarfile.open(pack_path, "w:gz") as tar:
        for fpath in files:
            rel = str(fpath.relative_to(BASE))
            arcname = f"{PACK_NAME}/{rel}"
            print(f"  + {rel}")
            tar.add(str(fpath), arcname=arcname)

    pack_size_mb = pack_path.stat().st_size / 1024 / 1024
    summary["pack_size_mb"] = round(pack_size_mb, 1)
    summary["pack_size_gb"] = round(pack_size_mb / 1024, 2)

    with open(DIST / "pack_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print()
    print("=" * 60)
    print(f"PACK CREATO: {pack_path}")
    print(f"  Dimensione compressa: {pack_size_mb:.0f} MB")
    print(f"  File inclusi: {len(files)}")
    print(f"  Manifesto: {DIST/'pack_manifest.csv'}")
    print(f"  Summary:   {DIST/'pack_summary.json'}")


if __name__ == "__main__":
    main()
