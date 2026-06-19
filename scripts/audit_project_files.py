"""
Audit di tutti i file del progetto GHIGLIOTTINA 1.
Classifica ogni file per categoria e propone azione (keep/archive/delete_cache).
Produce output in diagnostics/project_cleanup/.

Uso:
    python scripts/audit_project_files.py
"""

import os
import csv
import json
from pathlib import Path
from datetime import datetime

BASE = Path(__file__).parent.parent
OUT = BASE / "diagnostics" / "project_cleanup"
OUT.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────────
# Regole di classificazione — ordinate per specificità decrescente
# La prima regola che fa match vince.
# ──────────────────────────────────────────────────────────────

SKIP_DIRS = {".venv"}  # directory escluse completamente dall'audit

# Formato: (path_prefix_or_exact, category, action, reason)
# path è relativo alla root del progetto
RULES = [
    # ── SEMPRE ESCLUDI DALLA LISTA (non dal progetto) ──────────────
    ("__pycache__",         "cache",          "delete_cache",         "Python bytecode cache, rigenerabile"),
    (".ipynb_checkpoints",  "cache",          "delete_cache",         "Jupyter checkpoint, rigenerabile"),
    (".pyc",                "cache",          "delete_cache",         "Python bytecode compilato"),
    (".DS_Store",           "temporary",      "delete_cache",         "Artifact macOS"),
    (".pid",                "temporary",      "delete_cache",         "PID file di processo terminato"),
    # ── CORE SOURCE — non toccare ──────────────────────────────────
    ("src/",                "core_source",    "do_not_touch",         "Moduli core della pipeline"),
    ("main.py",             "pipeline_script","do_not_touch",         "Entry point principale"),
    ("requirements.txt",    "documentation",  "do_not_touch",         "Dipendenze runtime"),
    ("requirements-dl.txt", "documentation",  "do_not_touch",         "Dipendenze DL"),
    ("README.md",           "documentation",  "do_not_touch",         "Documentazione principale"),
    (".gitignore",          "documentation",  "do_not_touch",         "Configurazione git"),
    # ── DATASET RAW — non toccare ─────────────────────────────────
    ("data/raw/",           "dataset",        "do_not_touch",         "Dataset e risorse raw originali"),
    # ── MODELLO CROSS-ENCODER — non toccare ───────────────────────
    ("models/cross_encoder/ghigliottina_v2_hardneg_from_v1/model.safetensors",
                            "model_checkpoint","do_not_touch",        "Modello CE v2 hardneg (2.1 GB) — unico modello allenato"),
    ("models/cross_encoder/ghigliottina_v2_hardneg_from_v1/tokenizer",
                            "model_checkpoint","do_not_touch",        "Tokenizer del modello CE"),
    ("models/cross_encoder/ghigliottina_v2_hardneg_from_v1/config.json",
                            "model_checkpoint","do_not_touch",        "Config modello HF"),
    ("models/cross_encoder/ghigliottina_v2_hardneg_from_v1/training_config.json",
                            "model_checkpoint","do_not_touch",        "Config allenamento"),
    ("models/cross_encoder/ghigliottina_v2_hardneg_from_v1/training_metrics.json",
                            "model_checkpoint","do_not_touch",        "Metriche allenamento"),
    ("models/cross_encoder/ghigliottina_v2_hardneg_from_v1/README.md",
                            "documentation",  "do_not_touch",         "Documentazione modello"),
    # Result files del modello → archive
    ("models/cross_encoder/",
                            "result_output",  "move_to_results_archive","Output diagnostici del modello CE"),
    # ── CACHE — rigenerabili ma costose ───────────────────────────
    ("cache/cross_encoder_scores.sqlite",
                            "cache",          "do_not_touch",         "Cache CE scores (71 MB) — costosa da rigenerare"),
    ("cache/graph_activation.sqlite",
                            "cache",          "do_not_touch",         "Cache graph activation (142 MB) — costosa"),
    ("cache/matrix_pair_scores.sqlite",
                            "cache",          "do_not_touch",         "Cache matrix scores (218 MB) — costosa"),
    ("data/cache/corpus_ngram/paisa_500k.sqlite",
                            "cache",          "do_not_touch",         "Cache PAISA 500k (183 MB) — usata dalla pipeline finale"),
    ("data/cache/cross_encoder/best_cross_encoder_config.json",
                            "cache",          "do_not_touch",         "Config CE scelta su validation"),
    ("data/cache/cross_encoder/cross_encoder_scores.sqlite",
                            "cache",          "do_not_touch",         "Cache CE (28 MB) — backup"),
    ("data/cache/embeddings/",
                            "optional_cache", "keep",                 "KEEP_OPTIONAL_CACHE: cache embeddings rigenerabile ma utile per runtime/offline"),
    ("data/cache/mlm/",     "optional_cache", "keep",                 "KEEP_OPTIONAL_CACHE: cache MLM BERT rigenerabile ma costosa e utile per runtime/offline"),
    ("data/cache/llm_candidates/",
                            "cache",          "move_to_archive",      "Cache LLM candidates — componente sperimentale"),
    ("data/cache/shortlist/",
                            "cache",          "do_not_touch",         "Config shortlist scelta su validation"),
    # ── CORPUS INDICES — costosi ───────────────────────────────────
    ("data/corpus_indices/corpus_evidence.sqlite",
                            "dataset",        "do_not_touch",         "Indice corpus PAISA+Wiki (1.3 GB) — molto costoso da ricostruire"),
    ("data/lexical_resources/lexical_resources.sqlite",
                            "dataset",        "do_not_touch",         "Risorse lessicali SQLite"),
    # ── CROSS ENCODER V2 SPLITS — parzialmente essenziali ─────────
    ("data/cross_encoder_v2/validation_top200_full_groups.jsonl",
                            "dataset",        "do_not_touch",         "Input chiave per valutazione CE su validation"),
    ("data/cross_encoder_v2/test_top200_full_groups.jsonl",
                            "dataset",        "do_not_touch",         "Input per valutazione CE su test"),
    ("data/cross_encoder_v2/",
                            "dataset",        "move_to_archive",      "Dati training CE v2 — usati, non più necessari per la pipeline finale"),
    # ── CROSS ENCODER V3 — sperimentale ───────────────────────────
    ("data/cross_encoder_v3_hardneg_tri_fusion/",
                            "dataset",        "move_to_archive",      "Dati training CE v3 hardneg tri-fusion — sperimentale, non promosso"),
    # ── CORPORA GRANDI — flag size ─────────────────────────────────
    ("data/corpora/wiki_it/itwiki-latest-pages-articles-multistream.xml.bz2",
                            "dataset",        "do_not_touch",         "Wikipedia IT dump (4.1 GB) — sorgente per corpus index"),
    ("data/corpora/wiki_it/extracted/wiki_minimal.jsonl",
                            "dataset",        "do_not_touch",         "Wikipedia estratta (5.1 GB) — usata dal corpus index"),
    ("data/corpora/wiki_it/",
                            "dataset",        "do_not_touch",         "Corpus Wikipedia IT — componente del corpus index"),
    ("data/corpora/paisa/",
                            "dataset",        "do_not_touch",         "Corpus PAISA locale"),
    ("data/external_corpora/paisa.raw.utf8.gz",
                            "dataset",        "do_not_touch",         "PAISA raw (521 MB) — sorgente originale"),
    # ── SCRIPTS FINALI — essenziali ───────────────────────────────
    ("scripts/evaluate_final_runtime.py",
                            "evaluation_script","do_not_touch",       "Script di valutazione finale con runtime"),
    ("scripts/solve_single_ghigliottina.py",
                            "pipeline_script","do_not_touch",         "Solver per singola partita"),
    ("scripts/export_cross_encoder_test_top200.py",
                            "pipeline_script","do_not_touch",         "Export Top200 per CE su test"),
    ("scripts/evaluate_cross_encoder_test_top200.py",
                            "evaluation_script","do_not_touch",       "Valutazione CE su test"),
    ("scripts/train_cross_encoder.py",
                            "training_script","do_not_touch",         "Training CE — sperimentale ma documentato"),
    ("scripts/prepare_lexical_resources.py",
                            "pipeline_script","do_not_touch",         "Preparazione risorse lessicali"),
    ("scripts/prepare_external_corpora.py",
                            "pipeline_script","do_not_touch",         "Preparazione corpora esterni"),
    ("scripts/build_corpus_evidence_index.py",
                            "pipeline_script","do_not_touch",         "Build corpus index SQLite"),
    ("scripts/audit_corpus_index.py",
                            "diagnostic_script","do_not_touch",       "Audit corpus index"),
    ("scripts/evaluate_hint_candidate_matrix.py",
                            "evaluation_script","do_not_touch",       "Valutazione branch matrix (tri-fusion)"),
    ("scripts/evaluate_graph_activation.py",
                            "evaluation_script","do_not_touch",       "Valutazione branch graph (tri-fusion)"),
    ("scripts/evaluate_multi_hint_consistency.py",
                            "evaluation_script","do_not_touch",       "Valutazione multi-hint consistency"),
    # ── SCRIPTS DIAGNOSTICI — archivio ────────────────────────────
    ("scripts/ablate_multi_hint_consistency.py",
                            "diagnostic_script","move_to_scripts_archive","Script ablation — completato"),
    ("scripts/analyze_graph_augmented_recall.py",
                            "diagnostic_script","move_to_scripts_archive","Analisi grafo — completata"),
    ("scripts/analyze_matrix_gained_lost.py",
                            "diagnostic_script","move_to_scripts_archive","Analisi matrix gained/lost — completata"),
    ("scripts/analyze_tri_fusion_gained_lost.py",
                            "diagnostic_script","move_to_scripts_archive","Analisi tri-fusion — completata"),
    ("scripts/build_cross_encoder_v3_hardneg_dataset.py",
                            "training_script","move_to_scripts_archive","Build dataset CE v3 — sperimentale non promosso"),
    ("scripts/build_matrix_feature_cache.py",
                            "diagnostic_script","move_to_scripts_archive","Build matrix cache — diagnostico"),
    ("scripts/compare_matrix_runs.py",
                            "diagnostic_script","move_to_scripts_archive","Confronto run matrix — diagnostico"),
    ("scripts/evaluate_graph_augmented_tri_fusion.py",
                            "diagnostic_script","move_to_scripts_archive","Valutazione grafo augmented — diagnostica"),
    ("scripts/evaluate_graph_candidate_generation.py",
                            "diagnostic_script","move_to_scripts_archive","Valutazione generazione candidati grafo — diagnostica"),
    ("scripts/export_cross_encoder_train_top200.py",
                            "diagnostic_script","move_to_scripts_archive","Export train per CE — non necessario"),
    ("scripts/extract_wikipedia_minimal.py",
                            "diagnostic_script","move_to_scripts_archive","Estrazione Wikipedia — eseguito una volta"),
    ("scripts/generate_solution_descriptions.py",
                            "diagnostic_script","move_to_scripts_archive","LLM descriptions — sperimentale"),
    ("scripts/evaluate_solution_descriptions.py",
                            "diagnostic_script","move_to_scripts_archive","Eval LLM descriptions — sperimentale"),
    ("scripts/monitor_corpus_build.py",
                            "diagnostic_script","move_to_scripts_archive","Monitor build — eseguito una volta"),
    ("scripts/archive_diagnostics/",
                            "diagnostic_script","move_to_scripts_archive","Già archiviato — già in archive"),
    ("scripts/archive_experiments/",
                            "diagnostic_script","move_to_scripts_archive","Già archiviato — già in archive"),
    # Nuovi script generati in questa fase
    ("scripts/audit_project_files.py",
                            "diagnostic_script","do_not_touch",       "Script di audit (questo file)"),
    ("scripts/verify_final_pipeline.py",
                            "diagnostic_script","do_not_touch",       "Script verifica pipeline finale"),
    ("scripts/apply_safe_cleanup.py",
                            "pipeline_script","do_not_touch",         "Script cleanup sicuro"),
    ("scripts/make_clean_final_pack.py",
                            "pipeline_script","do_not_touch",         "Script creazione pack finale"),
    # ── LOGS — archivio ───────────────────────────────────────────
    ("logs/",               "diagnostic_script","move_to_diagnostics_archive","Log e script diagnostici da sessioni passate"),
    # ── DIAGNOSTICS — archivio ────────────────────────────────────
    ("diagnostics/archive_cross_encoder/",
                            "diagnostic_script","move_to_diagnostics_archive","Diagnostica CE — già parzialmente archiviata"),
    ("diagnostics/archive_ranking/",
                            "diagnostic_script","move_to_diagnostics_archive","Diagnostica ranking — già parzialmente archiviata"),
    ("diagnostics/project_cleanup/",
                            "diagnostic_script","do_not_touch",       "Output di questo audit"),
    ("diagnostics/final_pipeline_verification/",
                            "diagnostic_script","do_not_touch",       "Output verifica pipeline"),
    ("diagnostics/",        "diagnostic_script","move_to_diagnostics_archive","Output diagnostici esperimenti"),
    # ── RESULTS — archivio ────────────────────────────────────────
    ("results/final/",      "result_output",  "do_not_touch",         "Risultati finali congelati"),
    ("results/final_baseline/",
                            "result_output",  "do_not_touch",         "Baseline finale congelata"),
    ("results/final_evaluation_runtime_predictions.csv",
                            "result_output",  "do_not_touch",         "Predizioni finali runtime test"),
    ("results/final_evaluation_runtime_summary.json",
                            "result_output",  "do_not_touch",         "Summary finale runtime test"),
    ("results/final_evaluation_runtime_predictions_test_cross_encoder.csv",
                            "result_output",  "do_not_touch",         "Predizioni CE su test"),
    ("results/final_evaluation_runtime_summary_test_cross_encoder.json",
                            "result_output",  "do_not_touch",         "Summary CE su test"),
    ("results/final_evaluation_runtime_predictions_validation_cross_encoder.csv",
                            "result_output",  "do_not_touch",         "Predizioni CE su validation"),
    ("results/final_evaluation_runtime_summary_validation_cross_encoder.json",
                            "result_output",  "do_not_touch",         "Summary CE su validation"),
    ("results/",            "result_output",  "move_to_results_archive","Run sperimentali — archivio"),
    # ── EXPERIMENTS — archivio ────────────────────────────────────
    ("experiments/",        "diagnostic_script","move_to_diagnostics_archive","Cartella esperimenti"),
    # ── KAGGLE EXPERIMENT ─────────────────────────────────────────
    ("kaggle_top800_validation_experiment/",
                            "diagnostic_script","move_to_diagnostics_archive","Esperimento Kaggle top800 — completato"),
    # ── DOCS ──────────────────────────────────────────────────────
    ("docs/",               "documentation",  "do_not_touch",         "Documentazione progetto"),
    # ── RISORSE ZIP ───────────────────────────────────────────────
    ("Risorse/",            "dataset",        "do_not_touch",         "Archivio zip risorse originali"),
    # ── PACK ZIP COMPLIANCE ───────────────────────────────────────
    ("final_task_compliance_test_outputs.zip",
                            "result_output",  "move_to_results_archive","Output compliance task — archivio"),
    ("task_compliance_outputs.zip",
                            "result_output",  "move_to_results_archive","Output compliance task — archivio"),
    # ── DIST ──────────────────────────────────────────────────────
    ("dist/",               "result_output",  "do_not_touch",         "Pack finale generato"),
]

LARGE_FILE_THRESHOLD_MB = 50


def classify(rel_path: str) -> tuple[str, str, str]:
    """Ritorna (category, action, reason) per un path relativo."""
    p = rel_path.replace("\\", "/")
    for prefix, cat, action, reason in RULES:
        pref = prefix.replace("\\", "/")
        if pref.endswith(".py") or pref.endswith(".json") or pref.endswith(".csv") or \
           pref.endswith(".sqlite") or pref.endswith(".safetensors") or \
           pref.endswith(".gz") or pref.endswith(".bz2") or pref.endswith(".zip") or \
           pref.endswith(".md") or pref.endswith(".gitignore") or \
           pref.endswith(".txt") or pref.endswith(".pyc") or \
           pref.endswith(".DS_Store") or pref.endswith(".pid") or pref.endswith(".poli"):
            # exact suffix match
            if p == pref or p.endswith("/" + pref):
                return cat, action, reason
        if pref.endswith("/"):
            if pref[:-1] in p.split("/") or p.startswith(pref) or ("/" + pref) in p:
                return cat, action, reason
        # plain suffix (e.g. __pycache__, .pyc)
        if not pref.endswith("/") and (p.endswith(pref) or pref in p):
            return cat, action, reason
    return "unknown", "keep", "Nessuna regola applicata"


def main():
    rows = []
    for root, dirs, files in os.walk(BASE):
        # skip excluded dirs
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and d != ".venv"]
        for fname in files:
            fpath = Path(root) / fname
            rel = str(fpath.relative_to(BASE))
            size_bytes = fpath.stat().st_size
            size_mb = size_bytes / (1024 * 1024)
            mtime = datetime.fromtimestamp(fpath.stat().st_mtime).strftime("%Y-%m-%d")
            ext = fpath.suffix
            cat, action, reason = classify(rel)
            rows.append({
                "path": rel,
                "size_kb": round(size_bytes / 1024, 1),
                "size_mb": round(size_mb, 2),
                "extension": ext,
                "last_modified": mtime,
                "category": cat,
                "action": action,
                "reason": reason,
            })

    # ── Scrivi CSV ─────────────────────────────────────────────────
    csv_path = OUT / "file_audit.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path","size_kb","size_mb","extension","last_modified","category","action","reason"])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["path"]))

    # ── Summary JSON ───────────────────────────────────────────────
    from collections import Counter, defaultdict
    cat_counts = Counter(r["category"] for r in rows)
    action_counts = Counter(r["action"] for r in rows)
    size_by_action = defaultdict(float)
    for r in rows:
        size_by_action[r["action"]] += r["size_mb"]

    total_mb = sum(r["size_mb"] for r in rows)
    summary = {
        "total_files": len(rows),
        "total_size_mb": round(total_mb, 1),
        "total_size_gb": round(total_mb / 1024, 2),
        "by_category": dict(cat_counts),
        "by_action": dict(action_counts),
        "size_mb_by_action": {k: round(v, 1) for k, v in size_by_action.items()},
    }
    with open(OUT / "file_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # ── Essential files ────────────────────────────────────────────
    essential = [r["path"] for r in rows if r["action"] == "do_not_touch"]
    with open(OUT / "essential_files.txt", "w", encoding="utf-8") as f:
        f.write("# File essenziali — DO NOT TOUCH\n")
        f.write(f"# Generato: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        for p in sorted(essential):
            f.write(p + "\n")

    # ── Archive candidates ─────────────────────────────────────────
    archive = [r for r in rows if "archive" in r["action"]]
    with open(OUT / "archive_candidates.txt", "w", encoding="utf-8") as f:
        f.write("# Candidati all'archiviazione\n")
        f.write(f"# Generato: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        for r in sorted(archive, key=lambda x: x["path"]):
            f.write(f"{r['action']:35s}  {r['size_kb']:>10.1f} KB  {r['path']}\n")

    # ── Delete candidates ──────────────────────────────────────────
    to_del = [r for r in rows if r["action"] == "delete_cache"]
    with open(OUT / "delete_candidates.txt", "w", encoding="utf-8") as f:
        f.write("# Candidati alla cancellazione (solo cache/temp)\n")
        f.write(f"# Generato: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        for r in sorted(to_del, key=lambda x: x["path"]):
            f.write(f"{r['size_kb']:>10.1f} KB  {r['path']}\n")

    # ── Large files ────────────────────────────────────────────────
    large = [r for r in rows if r["size_mb"] >= LARGE_FILE_THRESHOLD_MB]
    with open(OUT / "large_files.txt", "w", encoding="utf-8") as f:
        f.write(f"# File grandi (>= {LARGE_FILE_THRESHOLD_MB} MB)\n")
        f.write(f"# Generato: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        for r in sorted(large, key=lambda x: -x["size_mb"]):
            f.write(f"{r['size_mb']:>8.1f} MB  [{r['action']:35s}]  {r['path']}\n")

    # ── Proposed moves (per apply_safe_cleanup) ────────────────────
    moves_path = OUT / "proposed_moves.csv"
    with open(moves_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["old_path","new_path","action","reason","risk_level"])
        writer.writeheader()
        for r in sorted(rows, key=lambda x: x["path"]):
            action = r["action"]
            if action == "do_not_touch" or action == "keep":
                new_path = r["path"]
                risk = "none"
            elif action == "delete_cache":
                new_path = "(delete)"
                risk = "low"
            elif action == "move_to_archive":
                new_path = "archive/" + r["path"]
                risk = "low"
            elif action == "move_to_diagnostics_archive":
                new_path = "diagnostics/archive/" + Path(r["path"]).name
                risk = "medium"
            elif action == "move_to_results_archive":
                new_path = "results/archive/" + Path(r["path"]).name
                risk = "low"
            elif action == "move_to_scripts_archive":
                new_path = "scripts/archive/" + Path(r["path"]).name
                risk = "low"
            else:
                new_path = r["path"]
                risk = "unknown"
            writer.writerow({
                "old_path": r["path"],
                "new_path": new_path,
                "action": action,
                "reason": r["reason"],
                "risk_level": risk,
            })

    # ── Report finale ─────────────────────────────────────────────
    print("=" * 60)
    print("AUDIT COMPLETATO")
    print("=" * 60)
    print(f"  Totale file analizzati : {len(rows)}")
    print(f"  Dimensione totale      : {total_mb/1024:.1f} GB")
    print()
    print("  Per azione:")
    for action, count in sorted(action_counts.items()):
        mb = size_by_action[action]
        print(f"    {action:35s}: {count:4d} file  ({mb/1024:.2f} GB)")
    print()
    print("  Output:")
    for p in [csv_path, OUT/"file_audit_summary.json", OUT/"essential_files.txt",
              OUT/"archive_candidates.txt", OUT/"delete_candidates.txt",
              OUT/"large_files.txt", OUT/"proposed_moves.csv"]:
        print(f"    {p}")


if __name__ == "__main__":
    main()
