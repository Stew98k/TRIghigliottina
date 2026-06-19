# Ghigliottina NLP - GHIGLIOTTINA 1

Sistema NLP per risolvere il gioco italiano "La Ghigliottina": dati 5 indizi, genera e ordina candidate fino a trovare la parola soluzione.

Questo repository conserva **GHIGLIOTTINA 1** come baseline stabile, presentabile e riproducibile. I rami Qwen, LambdaRank ricco, LTR vecchi e altri esperimenti non promossi sono archiviati in `archive/failed_experiments/`.

## Stato Finale

Pipeline stabile testata su test:

| Top1 | Top5 | Top10 | MRR@10 |
|---:|---:|---:|---:|
| 0.300 | 0.420 | 0.490 | 0.352 |

Pipeline promossa dopo verifica tri-fusion su test:

| Top1 | Top5 | Top10 | MRR@10 | Runtime medio end-to-end | BERTScore F1 |
|---:|---:|---:|---:|---:|---:|
| 0.330 | 0.510 | 0.570 | 0.4151 | 7.23s | 0.6416 |

La pipeline promossa usa ranking stabile + cross-encoder v2 fusion + matrix evidence + graph activation + Qwen RAG per la sola spiegazione. La baseline stabile resta il confronto storico pulito.

Cross-encoder v2 opzionale testato su test:

| Top1 | Top5 | Top10 | MRR@10 |
|---:|---:|---:|---:|
| 0.300 | 0.470 | 0.490 | 0.3707 |

Tri-fusion validation-best, non test finale:

| Top1 | Top5 | Top10 | MRR | R@200 |
|---:|---:|---:|---:|---:|
| 0.321244 | 0.445596 | 0.492228 | 0.370797 | 0.746114 |

## Struttura Per Fasi

La mappa completa e aggiornata e in:

- `docs/PIPELINE_PHASES_GHIGLIOTTINA_1.md`
- `configs/pipeline_phases/`

Sintesi:

```text
Fase 0 - Dati e risorse
  data/raw/
  data/cache/corpus_ngram/
  data/corpus_indices/
  data/lexical_resources/
  scripts/prepare_*.py

Fase 1 - Candidate generation
  src/candidates.py
  src/hint_expansion.py
  src/mlm_candidates.py
  src/corpus_retrieval.py
  src/corpus_evidence_index.py

Fase 2 - Ranking stabile finale
  main.py
  src/solver.py
  src/solver_hybrid.py
  src/scorer_symbolic.py
  src/scorer_embeddings.py
  results/final_baseline/

Fase 3 - Cross-encoder opzionale
  models/cross_encoder/ghigliottina_v2_hardneg_from_v1/
  src/cross_encoder_reranker.py
  scripts/export_cross_encoder_test_top200.py
  scripts/evaluate_cross_encoder_test_top200.py

Fase 4 - Tri-fusion validation-only
  scripts/evaluate_hint_candidate_matrix.py
  scripts/evaluate_graph_activation.py
  src/hint_candidate_matrix.py
  src/lexical_activation_graph.py

Fase 5 - Verifica, pack, demo
  scripts/verify_final_pipeline.py
  scripts/audit_project_files.py
  scripts/apply_safe_cleanup.py
  scripts/make_clean_final_pack.py
  scripts/solve_single_ghigliottina.py

Fase 6 - Spiegazione e metriche testuali
  src/explanations.py
  scripts/generate_solution_explanations.py
  scripts/evaluate_solution_explanations.py
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dl.txt
```

## Comandi Essenziali

Verifica integrita progetto:

```bash
python3 -m py_compile main.py src/*.py
python3 scripts/verify_final_pipeline.py
```

Esecuzione validation stabile:

```bash
python3 main.py \
  --system hybrid_symbolic_embeddings \
  --eval-split validation \
  --use-mlm \
  --mlm-expanded-patterns \
  --use-hint-expansion \
  --use-corpus-ngram \
  --use-external-corpus-ngram \
  --external-corpus-index data/cache/corpus_ngram/paisa_500k.sqlite \
  --external-corpus-max-results-per-hint 50 \
  --external-corpus-max-candidates-per-example 100 \
  --fast
```

Solver singola partita:

```bash
.venv/bin/python scripts/solve_single_ghigliottina.py \
  --hints "benevento; cocco; cervello; legno; castagna"
```

Cross-encoder v2 opzionale:

```bash
python3 scripts/evaluate_final_runtime.py \
  --eval-split validation \
  --system hybrid_symbolic_embeddings \
  --use-mlm --mlm-expanded-patterns \
  --use-hint-expansion --use-corpus-ngram --use-external-corpus-ngram \
  --external-corpus-index data/cache/corpus_ngram/paisa_500k.sqlite \
  --external-corpus-max-results-per-hint 50 \
  --external-corpus-max-candidates-per-example 100 \
  --with-cross-encoder-fusion \
  --cross-encoder-model-path models/cross_encoder/ghigliottina_v2_hardneg_from_v1 \
  --fusion-alpha 0.70 \
  --fusion-beta 0.30
```

Pack finale leggero:

```bash
python3 scripts/make_clean_final_pack.py --skip-model
```

Output:

```text
dist/GHIGLIOTTINA_1_CLEAN_FINAL_PACK.tar.gz
```

Generazione spiegazioni per output gia' valutati:

```bash
python3 scripts/generate_solution_explanations.py \
  --predictions results/final_evaluation_runtime_predictions.csv \
  --split test \
  --method stable_ranking \
  --output-csv results/final_explanations/generated_explanations_test_stable.csv \
  --output-jsonl results/final_explanations/generated_explanations_test_stable.jsonl \
  --summary-output results/final_explanations/generated_explanations_test_stable_summary.json
```

Valutazione spiegazioni:

```bash
python3 scripts/evaluate_solution_explanations.py \
  --generated results/final_explanations/generated_explanations_test_stable.csv \
  --output-dir results/final_explanations \
  --skip-bertscore
```

Per il report finale, rieseguire senza `--skip-bertscore` dopo aver installato `bert-score`, usando il modello multilingue default `bert-base-multilingual-cased`.

## Archivi

Rami falliti o non promossi:

```text
archive/failed_experiments/qwen_lora_failed/
archive/failed_experiments/lambdarank_failed/
archive/failed_experiments/other_failed_or_stale_experiments/
```

Vecchie run:

```text
results/archive/
```

Non cancellare gli archivi se vuoi conservare tracciabilita storica. Non sono necessari per eseguire la pipeline stabile.

## Manutenzione

Audit:

```bash
python3 scripts/audit_project_files.py
```

Cleanup sicuro:

```bash
python3 scripts/apply_safe_cleanup.py --dry-run
python3 scripts/apply_safe_cleanup.py --apply
```

Archiviazione mirata esperimenti falliti:

```bash
python3 scripts/archive_failed_experiments.py
python3 scripts/archive_failed_experiments.py --apply
```

## Metodo

- `validation` serve per sviluppo e confronto.
- `test` non va usato per tuning.
- Le linee guida del task richiedono tempo medio, timeout a 60 secondi e spiegazione della risposta.
- La baseline stabile non va modificata senza decisione esplicita.
- Cross-encoder v2 e tri-fusion sono rami opzionali/sperimentali.
- Qwen/LambdaRank ricco sono stati testati e archiviati come non promossi.

Per dettagli completi:

- `docs/FROZEN_BASELINE_GHIGLIOTTINA_1.md`
- `docs/PIPELINE_PHASES_GHIGLIOTTINA_1.md`
- `results/final_end_to_end_trifusion/FINAL_PROMOTED_TRIFUSION_QWEN_RAG_REPORT.md`
