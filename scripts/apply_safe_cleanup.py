"""
Applica il cleanup sicuro della cartella GHIGLIOTTINA 1.
Default: --dry-run (nessuna modifica reale).
Usa --apply per eseguire davvero gli spostamenti.

Operazioni:
  - Cancella cache rigenerabili (__pycache__, *.pyc, .DS_Store, .pid)
  - Sposta script diagnostici → scripts/archive/
  - Sposta diagnostics sperimentali → diagnostics/archive/
  - Sposta results run vecchie → results/archive/
  - NON tocca file essenziali

Uso:
    python scripts/apply_safe_cleanup.py           # dry-run (default)
    python scripts/apply_safe_cleanup.py --dry-run # esplicito
    python scripts/apply_safe_cleanup.py --apply   # APPLICA DAVVERO
"""

import os
import shutil
import csv
import json
import argparse
from collections import Counter
from pathlib import Path
from datetime import datetime

BASE = Path(__file__).parent.parent
AUDIT_CSV = BASE / "diagnostics" / "project_cleanup" / "proposed_moves.csv"


# ──────────────────────────────────────────────────────────────────
# File e cartelle che NON VENGONO MAI TOCCATE indipendentemente
# dal CSV di audit
# ──────────────────────────────────────────────────────────────────
HARD_PROTECTED = {
    "src",
    "main.py",
    "requirements.txt",
    "requirements-dl.txt",
    "README.md",
    ".gitignore",
    "data/raw",
    "data/cache/corpus_ngram",
    "data/cache/cross_encoder",
    "data/cache/embeddings",
    "data/cache/mlm",
    "data/cache/shortlist",
    "data/corpus_indices",
    "data/lexical_resources",
    "data/cross_encoder_v2/validation_top200_full_groups.jsonl",
    "data/cross_encoder_v2/test_top200_full_groups.jsonl",
    "cache/cross_encoder_scores.sqlite",
    "cache/graph_activation.sqlite",
    "cache/matrix_pair_scores.sqlite",
    "models/cross_encoder/ghigliottina_v2_hardneg_from_v1/model.safetensors",
    "models/cross_encoder/ghigliottina_v2_hardneg_from_v1/tokenizer.json",
    "models/cross_encoder/ghigliottina_v2_hardneg_from_v1/config.json",
    "models/cross_encoder/ghigliottina_v2_hardneg_from_v1/training_config.json",
    "models/cross_encoder/ghigliottina_v2_hardneg_from_v1/training_metrics.json",
    "docs",
    "Risorse",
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
    "results/final_evaluation_runtime_predictions.csv",
    "results/final_evaluation_runtime_summary.json",
    "results/final_evaluation_runtime_predictions_test_cross_encoder.csv",
    "results/final_evaluation_runtime_summary_test_cross_encoder.json",
    "results/final_evaluation_runtime_predictions_validation_cross_encoder.csv",
    "results/final_evaluation_runtime_summary_validation_cross_encoder.json",
    "results/final_baseline",
    "results/final_end_to_end_trifusion",
    "results/final",
    "diagnostics/project_cleanup",
    "diagnostics/final_pipeline_verification",
    "dist",
}


def is_protected(rel_path: str) -> bool:
    p = rel_path.replace("\\", "/")
    for protected in HARD_PROTECTED:
        prot = protected.replace("\\", "/")
        if p == prot or p.startswith(prot + "/"):
            return True
    return False


def load_moves():
    if not AUDIT_CSV.exists():
        print(f"ERRORE: {AUDIT_CSV} non trovato.")
        print("Esegui prima: python scripts/audit_project_files.py")
        raise SystemExit(1)
    rows = []
    with open(AUDIT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def delete_cache_files(dry_run: bool) -> list[dict]:
    """Cancella __pycache__, *.pyc, .DS_Store, .pid rigenerabili."""
    ops = []
    patterns = ["__pycache__", ".pyc", ".DS_Store", ".pid", ".ipynb_checkpoints"]
    for root, dirs, files in os.walk(BASE):
        # non scendere in .venv
        dirs[:] = [d for d in dirs if d not in {".venv"}]
        root_p = Path(root)
        # directory pycache / ipynb_checkpoints
        for d in list(dirs):
            if d in {"__pycache__", ".ipynb_checkpoints"}:
                full = root_p / d
                rel = str(full.relative_to(BASE))
                if is_protected(rel):
                    continue
                size = sum(f.stat().st_size for f in full.rglob("*") if f.is_file())
                ops.append({"op": "delete_dir", "path": rel, "size_kb": round(size/1024,1)})
                if not dry_run:
                    shutil.rmtree(full, ignore_errors=True)
                    print(f"  [DELETE DIR] {rel}")
        # file .pyc, .DS_Store, .pid
        for fname in files:
            if any(fname.endswith(pat) or fname == pat.lstrip(".") for pat in [".pyc", ".DS_Store", ".pid"]):
                full = root_p / fname
                rel = str(full.relative_to(BASE))
                if is_protected(rel):
                    continue
                size = full.stat().st_size
                ops.append({"op": "delete_file", "path": rel, "size_kb": round(size/1024,1)})
                if not dry_run:
                    full.unlink(missing_ok=True)
                    print(f"  [DELETE]     {rel}")
    return ops


def make_archive_ops(rows: list[dict]) -> list[dict]:
    """Prepara lista di operazioni di spostamento (senza eseguire)."""
    ops = []
    for row in rows:
        action = row["action"]
        old_rel = row["old_path"].replace("\\", "/")
        if action in ("do_not_touch", "keep"):
            continue
        if action == "delete_cache":
            continue  # gestito separatamente
        if is_protected(old_rel):
            continue
        old_full = BASE / old_rel
        if not old_full.exists():
            continue
        # Determina destinazione preservando il path relativo originale.
        # Questo evita collisioni tra file omonimi di run diverse, ad esempio
        # results/run_.../summary/runtime.csv.
        if action == "move_to_scripts_archive":
            new_rel = archive_destination("scripts/archive", old_rel, "scripts")
        elif action == "move_to_diagnostics_archive":
            new_rel = archive_destination("diagnostics/archive", old_rel, "diagnostics")
        elif action == "move_to_results_archive":
            new_rel = archive_destination("results/archive", old_rel, "results")
        elif action == "move_to_archive":
            new_rel = "archive/" + old_rel
        else:
            continue
        ops.append({"old_rel": old_rel, "new_rel": new_rel, "action": action})
    return ops


def archive_destination(base_archive: str, old_rel: str, strip_prefix: str) -> str:
    old_rel = old_rel.replace("\\", "/")
    if old_rel.startswith("logs/"):
        suffix = old_rel[len("logs/"):]
        if old_rel.endswith((".py", ".sh")):
            return f"scripts/archive/from_logs/{suffix}"
        return f"diagnostics/archive/logs/{suffix}"
    prefix = strip_prefix.rstrip("/") + "/"
    suffix = old_rel[len(prefix):] if old_rel.startswith(prefix) else old_rel
    return f"{base_archive.rstrip('/')}/{suffix}"


def validate_move_ops(ops: list[dict], dry_run: bool) -> dict:
    """Fail fast before any real move can partially mutate the workspace."""
    destination_counts = Counter(op["new_rel"] for op in ops)
    duplicate_destinations = sorted(
        dest for dest, count in destination_counts.items() if count > 1
    )
    existing_destinations = sorted(
        op["new_rel"]
        for op in ops
        if (BASE / op["new_rel"]).exists() and (BASE / op["new_rel"]) != (BASE / op["old_rel"])
    )
    missing_sources = sorted(op["old_rel"] for op in ops if not (BASE / op["old_rel"]).exists())

    print("Validazione destinazioni:")
    print(f"  collisioni destinazione: {len(duplicate_destinations)}")
    print(f"  destinazioni gia esistenti: {len(existing_destinations)}")
    print(f"  sorgenti mancanti: {len(missing_sources)}")

    if duplicate_destinations:
        print("  Esempi collisioni:")
        for dest in duplicate_destinations[:10]:
            print(f"    {dest}")
    if existing_destinations:
        print("  Esempi destinazioni esistenti:")
        for dest in existing_destinations[:10]:
            print(f"    {dest}")
    if missing_sources:
        print("  Esempi sorgenti mancanti:")
        for src in missing_sources[:10]:
            print(f"    {src}")

    fatal = bool(duplicate_destinations or existing_destinations or missing_sources)
    if fatal and not dry_run:
        raise SystemExit(
            "ERRORE: cleanup non applicato. Risolvi collisioni/destinazioni esistenti "
            "prima di usare --apply."
        )
    return {
        "duplicate_destinations": duplicate_destinations,
        "existing_destinations": existing_destinations,
        "missing_sources": missing_sources,
        "fatal": fatal,
    }


def apply_moves(ops: list[dict], dry_run: bool) -> list[dict]:
    done = []
    for op in ops:
        old_full = BASE / op["old_rel"]
        new_full = BASE / op["new_rel"]
        if not old_full.exists():
            continue
        label = "[DRY-RUN MOVE]" if dry_run else "[MOVE]"
        print(f"  {label} {op['old_rel']}")
        print(f"         → {op['new_rel']}")
        if not dry_run:
            new_full.parent.mkdir(parents=True, exist_ok=True)
            if new_full.exists():
                raise SystemExit(f"ERRORE: destinazione gia esistente: {op['new_rel']}")
            shutil.move(str(old_full), str(new_full))
        done.append(op)
    return done


def main():
    parser = argparse.ArgumentParser(description="Cleanup sicuro GHIGLIOTTINA 1")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", default=True,
                       help="Mostra cosa verrebbe fatto (default)")
    group.add_argument("--apply", action="store_true", default=False,
                       help="APPLICA DAVVERO gli spostamenti")
    args = parser.parse_args()
    dry_run = not args.apply

    print("=" * 60)
    if dry_run:
        print("CLEANUP DRY-RUN (nessuna modifica)")
    else:
        print("CLEANUP APPLY — ATTENZIONE: modifiche reali!")
    print("=" * 60)
    print()

    # 1. Carica il CSV di audit
    rows = load_moves()

    # 2. Cancellazione cache
    print("Fase 1: Cancellazione cache (__pycache__, .pyc, ...)")
    cache_ops = delete_cache_files(dry_run=dry_run)
    cache_kb = sum(op.get("size_kb", 0) for op in cache_ops)
    print(f"  → {len(cache_ops)} operazioni, ~{cache_kb:.0f} KB liberate")
    print()

    # 3. Spostamenti
    print("Fase 2: Spostamenti in archive")
    move_ops = make_archive_ops(rows)
    validation = validate_move_ops(move_ops, dry_run=dry_run)
    done_ops = apply_moves(move_ops, dry_run=dry_run)
    print(f"  → {len(done_ops)} file/cartelle {'da spostare' if dry_run else 'spostati'}")
    print()

    # 4. Report
    report = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "mode": "dry_run" if dry_run else "apply",
        "cache_deletions": len(cache_ops),
        "cache_freed_kb": round(cache_kb, 1),
        "archive_moves": len(done_ops),
        "destination_collisions": len(validation["duplicate_destinations"]),
        "existing_destinations": len(validation["existing_destinations"]),
        "missing_sources": len(validation["missing_sources"]),
        "details_cache": cache_ops[:50],  # primi 50
        "details_moves": done_ops,
    }
    report_path = BASE / "diagnostics" / "project_cleanup" / "cleanup_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    if dry_run:
        print("Per applicare davvero:")
        print("  python scripts/apply_safe_cleanup.py --apply")
    else:
        print("Cleanup completato.")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
