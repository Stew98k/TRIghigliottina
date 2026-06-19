"""
Verifica leggera dei file critici GHIGLIOTTINA 1.
Controlla che tutti i file necessari siano presenti e produce un report.
NON riavvia la pipeline — solo verifica file e config.

Uso:
    python scripts/verify_final_pipeline.py
"""

import os
import csv
import json
from pathlib import Path
from datetime import datetime

BASE = Path(__file__).parent.parent
OUT = BASE / "diagnostics" / "final_pipeline_verification"
OUT.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────────────
# Definizione dei file richiesti dalla baseline stabile e dai branch opzionali
# ──────────────────────────────────────────────────────────────────

REQUIRED_FILES = [
    # category, path, description, is_critical
    ("core_source",   "src/candidates.py",              "Candidate generation",              True),
    ("core_source",   "src/corpus_evidence_index.py",   "Corpus evidence index",             True),
    ("core_source",   "src/corpus_retrieval.py",        "Corpus retrieval",                  True),
    ("core_source",   "src/cross_encoder_reranker.py",  "Cross-encoder reranker",            True),
    ("core_source",   "src/evaluate.py",                "Evaluation logic",                  True),
    ("core_source",   "src/hint_candidate_matrix.py",   "Hint-candidate matrix",             True),
    ("core_source",   "src/hint_expansion.py",          "Hint expansion",                    True),
    ("core_source",   "src/lexical_activation_graph.py","Lexical activation graph",          True),
    ("core_source",   "src/load_data.py",               "Data loading",                      True),
    ("core_source",   "src/mlm_candidates.py",          "MLM candidate generation",          True),
    ("core_source",   "src/multi_hint_consistency.py",  "Multi-hint consistency",            True),
    ("core_source",   "src/normalize.py",               "Normalizzazione",                   True),
    ("core_source",   "src/resources.py",               "Risorse lessicali",                 True),
    ("core_source",   "src/scorer_embeddings.py",       "Scorer embeddings",                 True),
    ("core_source",   "src/scorer_symbolic.py",         "Scorer simbolico",                  True),
    ("core_source",   "src/solver.py",                  "Solver principale",                 True),
    ("core_source",   "src/solver_hybrid.py",           "Solver ibrido",                     True),
    # Pipeline entry point
    ("pipeline",      "main.py",                        "Entry point pipeline principale",   True),
    # Script finali
    ("pipeline",      "scripts/evaluate_final_runtime.py",
                                                        "Evaluation con runtime ufficiale",  True),
    ("pipeline",      "scripts/solve_single_ghigliottina.py",
                                                        "Solver singola partita",            True),
    ("pipeline",      "scripts/export_cross_encoder_test_top200.py",
                                                        "Export Top200 per CE",              True),
    ("pipeline",      "scripts/evaluate_cross_encoder_test_top200.py",
                                                        "Evaluation CE su test",             True),
    ("pipeline",      "scripts/evaluate_hint_candidate_matrix.py",
                                                        "Evaluation branch matrix",          True),
    ("pipeline",      "scripts/evaluate_graph_activation.py",
                                                        "Evaluation branch graph",           True),
    # Dataset
    ("dataset",       "data/raw/dataset/train.json",    "Dataset train",                     True),
    ("dataset",       "data/raw/dataset/test.json",     "Dataset test",                      True),
    ("dataset",       "data/raw/lexical_resources/demauro.poli",
                                                        "Risorsa DeMauro-Poli",              True),
    ("dataset",       "data/raw/lexical_resources/polirematiche",
                                                        "Polirematiche",                     True),
    ("dataset",       "data/raw/lexical_resources/proverbi",
                                                        "Proverbi",                          True),
    # Validation data per CE
    ("dataset",       "data/cross_encoder_v2/validation_top200_full_groups.jsonl",
                                                        "Top200 validation per CE",          True),
    ("dataset",       "data/cross_encoder_v2/test_top200_full_groups.jsonl",
                                                        "Top200 test per CE",                True),
    # Cache (costose ma rigenerabili)
    ("cache",         "cache/cross_encoder_scores.sqlite",
                                                        "Cache CE scores validation",        True),
    ("cache",         "cache/graph_activation.sqlite",
                                                        "Cache graph activation",            True),
    ("cache",         "cache/matrix_pair_scores.sqlite",
                                                        "Cache matrix pair scores",          True),
    ("cache",         "data/cache/corpus_ngram/paisa_500k.sqlite",
                                                        "Cache PAISA 500k",                  True),
    ("cache",         "data/cache/cross_encoder/best_cross_encoder_config.json",
                                                        "Config CE ottimale",                True),
    # Corpus index
    ("dataset",       "data/corpus_indices/corpus_evidence.sqlite",
                                                        "Indice corpus PAISA+Wiki",          True),
    ("dataset",       "data/lexical_resources/lexical_resources.sqlite",
                                                        "Risorse lessicali SQLite",          True),
    # Modello CE
    ("model",         "models/cross_encoder/ghigliottina_v2_hardneg_from_v1/model.safetensors",
                                                        "Modello CE v2 hardneg (2.1 GB)",    True),
    ("model",         "models/cross_encoder/ghigliottina_v2_hardneg_from_v1/tokenizer.json",
                                                        "Tokenizer CE",                      True),
    ("model",         "models/cross_encoder/ghigliottina_v2_hardneg_from_v1/config.json",
                                                        "Config modello CE",                 True),
    # Documentazione
    ("docs",          "README.md",                      "README principale",                 False),
    ("docs",          "requirements.txt",               "Dipendenze",                        True),
    ("docs",          "requirements-dl.txt",            "Dipendenze DL",                     True),
    # Frozen baseline (opzionali — possono non esistere ancora)
    ("result",        "results/final_baseline/final_validation_summary.json",
                                                        "Baseline validation congelata",     False),
    ("result",        "docs/FROZEN_BASELINE_GHIGLIOTTINA_1.md",
                                                        "Documento baseline congelata",      False),
]

# ──────────────────────────────────────────────────────────────────
# Configurazioni note:
# - baseline stabile testata su test
# - branch CE opzionale testato su test
# - branch tri-fusion validation-best/promosso dopo test esplorativo
# ──────────────────────────────────────────────────────────────────

FINAL_CONFIG = {
    "pipeline_name": "GHIGLIOTTINA_1_VERIFICATION",
    "version": "1.x_final",
    "description": "Verifica file per baseline stabile, branch CE e pipeline promossa tri-fusion",
    "stages": {
        "stable_test_baseline": {
            "script": "main.py",
            "system": "hybrid_symbolic_embeddings",
            "flags": [
                "--use-mlm",
                "--mlm-expanded-patterns",
                "--use-hint-expansion",
                "--use-corpus-ngram",
                "--use-external-corpus-ngram",
                "--external-corpus-index data/cache/corpus_ngram/paisa_500k.sqlite",
                "--external-corpus-max-results-per-hint 50",
                "--external-corpus-max-candidates-per-example 100",
            ],
            "ranking": "final_quality_specificity",
            "quality_weight": 0.05,
            "genericity_weight": 0.05,
            "status": "final_tested_stable_baseline",
        },
        "optional_cross_encoder_test_branch": {
            "script": "scripts/evaluate_cross_encoder_test_top200.py",
            "model": "models/cross_encoder/ghigliottina_v2_hardneg_from_v1",
            "alpha": 0.70,
            "beta": 0.30,
            "status": "optional_experimental_tested_branch",
            "description": "Fusion CE v2 hardneg (0.70*ranking_stabile + 0.30*ce_score). Migliora Top5/MRR, non Top1.",
        },
        "promoted_tri_fusion_branch": {
            "script": "scripts/evaluate_hint_candidate_matrix.py",
            "gamma_matrix": 0.17,
            "gamma_graph": 0.06,
            "matrix_top_k": 150,
            "max_depth": 1,
            "bonus_mode": "linear",
            "suppress_function_candidate_bonus": True,
            "status": "promoted_after_test_check",
            "description": "Tri-fusion: CE fusion + matrix evidence (gamma=0.17) + graph evidence (gamma=0.06)",
            "note": "Scelta su validation e poi applicata con parametri congelati al test Top200 completo.",
        },
    },
    "stable_test_baseline_metrics": {
        "config": "stable final_quality_specificity",
        "Top1": 0.300,
        "Top5": 0.420,
        "Top10": 0.490,
        "MRR_at_10": 0.352,
        "split": "test",
        "test_used_for_tuning": False,
        "final_test_config": True,
    },
    "optional_cross_encoder_test_metrics": {
        "config": "CE fusion 0.70/0.30",
        "Top1": 0.300,
        "Top5": 0.470,
        "Top10": 0.490,
        "MRR_at_10": 0.3707,
        "split": "test",
        "test_used_for_tuning": False,
        "final_test_config": False,
    },
    "validation_best_tri_fusion_metrics": {
        "config": "tri_fusion (stage 1+2+3)",
        "Top1": 0.321244,
        "Top5": 0.445596,
        "Top10": 0.492228,
        "MRR_at_10": 0.370797,
        "R_at_200": 0.746114,
        "R_at_100": 0.683938,
        "R_at_50": 0.632124,
        "split": "validation",
        "test_used_for_tuning": False,
        "final_test_config": False,
        "status": "validation_best_experimental",
        "n_examples": 193,
    },
    "promoted_tri_fusion_test_metrics": {
        "config": "tri_fusion promoted (stable + CE + matrix + graph)",
        "Top1": 0.330,
        "Top5": 0.510,
        "Top10": 0.570,
        "MRR_at_10": 0.415139,
        "R_at_200": 0.730,
        "R_at_100": 0.720,
        "R_at_50": 0.700,
        "split": "test",
        "test_used_for_tuning": False,
        "final_test_config": True,
        "status": "promoted_best_pipeline",
        "n_examples": 100,
    },
    "final_metrics_fusion_only_validation": {
        "config": "fusion baseline (stage 1+2 only)",
        "Top1": 0.269430,
        "Top5": 0.404145,
        "Top10": 0.450777,
        "MRR_at_10": 0.324443,
        "R_at_200": 0.746114,
    },
    "key_files": {
        "main_pipeline": "main.py",
        "evaluation": "scripts/evaluate_final_runtime.py",
        "ce_model": "models/cross_encoder/ghigliottina_v2_hardneg_from_v1",
        "ce_cache": "cache/cross_encoder_scores.sqlite",
        "matrix_cache": "cache/matrix_pair_scores.sqlite",
        "graph_cache": "cache/graph_activation.sqlite",
        "corpus_cache": "data/cache/corpus_ngram/paisa_500k.sqlite",
        "corpus_index": "data/corpus_indices/corpus_evidence.sqlite",
        "validation_groups": "data/cross_encoder_v2/validation_top200_full_groups.jsonl",
        "test_groups": "data/cross_encoder_v2/test_top200_full_groups.jsonl",
    },
}


def main():
    rows = []
    missing_critical = []
    missing_optional = []

    for category, rel_path, description, is_critical in REQUIRED_FILES:
        full_path = BASE / rel_path
        exists = full_path.exists()
        size_mb = full_path.stat().st_size / (1024 * 1024) if exists else 0.0
        status = "OK" if exists else ("MISSING_CRITICAL" if is_critical else "MISSING_OPTIONAL")
        rows.append({
            "category": category,
            "path": rel_path,
            "description": description,
            "is_critical": is_critical,
            "exists": exists,
            "size_mb": round(size_mb, 2),
            "status": status,
        })
        if not exists:
            if is_critical:
                missing_critical.append(rel_path)
            else:
                missing_optional.append(rel_path)

    # ── CSV ────────────────────────────────────────────────────────
    with open(OUT / "required_files_check.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["category","path","description","is_critical","exists","size_mb","status"])
        writer.writeheader()
        writer.writerows(rows)

    # ── Final config JSON ──────────────────────────────────────────
    with open(OUT / "final_config_detected.json", "w", encoding="utf-8") as f:
        json.dump(FINAL_CONFIG, f, indent=2, ensure_ascii=False)

    # ── Summary ────────────────────────────────────────────────────
    n_ok = sum(1 for r in rows if r["exists"])
    n_total = len(rows)
    pipeline_ok = len(missing_critical) == 0
    summary = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "pipeline_ready": pipeline_ok,
        "files_found": n_ok,
        "files_total": n_total,
        "missing_critical": missing_critical,
        "missing_optional": missing_optional,
        "total_size_gb": round(sum(r["size_mb"] for r in rows) / 1024, 2),
        "stable_test_baseline_metrics": FINAL_CONFIG["stable_test_baseline_metrics"],
        "optional_cross_encoder_test_metrics": FINAL_CONFIG["optional_cross_encoder_test_metrics"],
        "validation_best_tri_fusion_metrics": FINAL_CONFIG["validation_best_tri_fusion_metrics"],
        "promoted_tri_fusion_test_metrics": FINAL_CONFIG["promoted_tri_fusion_test_metrics"],
        "commands": {
            "validation_full_pipeline": (
                "python main.py "
                "--system hybrid_symbolic_embeddings "
                "--eval-split validation "
                "--use-mlm --mlm-expanded-patterns --use-hint-expansion "
                "--use-corpus-ngram --use-external-corpus-ngram "
                "--external-corpus-index data/cache/corpus_ngram/paisa_500k.sqlite "
                "--external-corpus-max-results-per-hint 50 "
                "--external-corpus-max-candidates-per-example 100 --fast"
            ),
            "test_runtime_evaluation": (
                "python scripts/evaluate_final_runtime.py "
                "--eval-split test "
                "--system hybrid_symbolic_embeddings "
                "--use-mlm --mlm-expanded-patterns --use-hint-expansion "
                "--use-corpus-ngram --use-external-corpus-ngram "
                "--external-corpus-index data/cache/corpus_ngram/paisa_500k.sqlite "
                "--external-corpus-max-results-per-hint 50 "
                "--external-corpus-max-candidates-per-example 100 "
                "--with-cross-encoder-fusion "
                "--cross-encoder-model-path models/cross_encoder/ghigliottina_v2_hardneg_from_v1 "
                "--fusion-alpha 0.70 --fusion-beta 0.30"
            ),
            "tri_fusion_validation": (
                ".venv/bin/python scripts/evaluate_hint_candidate_matrix.py "
                "--groups data/cross_encoder_v2/validation_top200_full_groups.jsonl "
                "--model-path models/cross_encoder/ghigliottina_v2_hardneg_from_v1 "
                "--corpus-index data/corpus_indices/corpus_evidence.sqlite "
                "--matrix-top-k 150 --gamma 0.17 "
                "--gamma-graph 0.06 --max-depth 1 "
                "--suppress-function-candidate-bonus --profile-runtime"
            ),
            "solve_single_game": (
                ".venv/bin/python scripts/solve_single_ghigliottina.py "
                '--hints "indizio1; indizio2; indizio3; indizio4; indizio5"'
            ),
        },
    }
    with open(OUT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # ── Report ─────────────────────────────────────────────────────
    print("=" * 60)
    print("VERIFICA FILE CRITICI GHIGLIOTTINA 1")
    print("=" * 60)
    if pipeline_ok:
        print("  STATUS: PIPELINE PRONTA")
    else:
        print("  STATUS: ATTENZIONE — FILE CRITICI MANCANTI")
    print(f"  File trovati: {n_ok}/{n_total}")
    print()
    if missing_critical:
        print("  FILE CRITICI MANCANTI:")
        for p in missing_critical:
            print(f"    ✗ {p}")
        print()
    if missing_optional:
        print("  File opzionali mancanti:")
        for p in missing_optional:
            print(f"    - {p}")
        print()
    print("  Baseline stabile testata su test:")
    m = FINAL_CONFIG["stable_test_baseline_metrics"]
    print(f"    Top1  = {m['Top1']:.3f}")
    print(f"    Top5  = {m['Top5']:.3f}")
    print(f"    Top10 = {m['Top10']:.3f}")
    print(f"    MRR   = {m['MRR_at_10']:.3f}")
    print()
    print("  Cross-encoder v2 opzionale testato su test:")
    m = FINAL_CONFIG["optional_cross_encoder_test_metrics"]
    print(f"    Top1  = {m['Top1']:.3f}")
    print(f"    Top5  = {m['Top5']:.3f}")
    print(f"    Top10 = {m['Top10']:.3f}")
    print(f"    MRR   = {m['MRR_at_10']:.4f}")
    print("    Nota: migliora Top5/MRR, non Top1.")
    print()
    print("  Tri-fusion promossa dopo test check:")
    m = FINAL_CONFIG["promoted_tri_fusion_test_metrics"]
    print(f"    Top1  = {m['Top1']:.3f}")
    print(f"    Top5  = {m['Top5']:.3f}")
    print(f"    Top10 = {m['Top10']:.3f}")
    print(f"    MRR   = {m['MRR_at_10']:.4f}")
    print(f"    R@200 = {m['R_at_200']:.3f}")
    print("    Nota: baseline storica conservata come confronto; tri-fusion e' la best pipeline promossa.")
    print()
    print("  Tri-fusion validation-best originaria:")
    m = FINAL_CONFIG["validation_best_tri_fusion_metrics"]
    print(f"    Top1  = {m['Top1']:.6f}")
    print(f"    Top5  = {m['Top5']:.6f}")
    print(f"    Top10 = {m['Top10']:.6f}")
    print(f"    MRR   = {m['MRR_at_10']:.6f}")
    print(f"    R@200 = {m['R_at_200']:.6f}")
    print()
    print("  Output:")
    for p in [OUT/"summary.json", OUT/"required_files_check.csv", OUT/"final_config_detected.json"]:
        print(f"    {p}")


if __name__ == "__main__":
    main()
