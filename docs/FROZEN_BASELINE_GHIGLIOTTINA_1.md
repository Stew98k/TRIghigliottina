# FROZEN BASELINE — GHIGLIOTTINA 1

Documento di riferimento della baseline stabile GHIGLIOTTINA 1 e dei branch
opzionali/validation-best collegati.
**Non modificare metriche o configurazioni senza nuova validazione pulita.**

---

## Livelli metodologici congelati

GHIGLIOTTINA 1 distingue tre livelli, che non devono essere confusi:

- **A. Pipeline stabile finale testata su test**: `main.py`,
  `hybrid_symbolic_embeddings`, ranking `final_quality_specificity`.
- **B. Cross-encoder v2 opzionale testato su test**: fusion fissa
  `0.70 * ranking_stabile_norm + 0.30 * cross_encoder_score_norm`.
- **C. Tri-fusion validation-best**: configurazione avanzata scelta su
  validation, non documentata come final test pipeline.

### A — Pipeline stabile finale

```bash
python main.py \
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

Formula ranking:
```
score_final = baseline_score
            + 0.05 * minmax(evidence_quality_score)
            - 0.05 * minmax(genericity_penalty)

genericity_penalty = 1 - candidate_specificity_score
```

Pesi congelati:

| Peso | Valore |
|---|---:|
| quality_weight | 0.05 |
| genericity_weight | 0.05 |

### B — Cross-encoder v2 opzionale

Modello: `models/cross_encoder/ghigliottina_v2_hardneg_from_v1` (2.1 GB)
Training: BinaryCrossEntropyLoss, hard-negative mining v2, 31652 campioni

```
score_fused = 0.70 * ranking_stabile_norm + 0.30 * cross_encoder_score_norm
```

Cache: `cache/cross_encoder_scores.sqlite`

Questo branch migliora Top5/MRR@10 su test, ma non migliora Top1. Resta
opzionale/experimental e non e' richiesto per eseguire la pipeline stabile.

### C — Tri-fusion validation-best (matrix + graph)

Parametri congelati su validation:

| Parametro | Valore |
|---|---|
| gamma_matrix | 0.17 |
| gamma_graph | 0.06 |
| matrix_top_k | 150 |
| max_depth | 1 |
| bonus_mode | linear |
| suppress_function_candidate_bonus | true |

```
score_trifusion = fusion_score
                + 0.17 * matrix_activation_score
                + 0.06 * graph_activation_score
```

---

## Metriche test finali

Split: test (100 esempi)
Test NON usato per scelta parametri.

| Configurazione | Top1 | Top5 | Top10 | MRR@10 |
|---|---:|---:|---:|---:|
| Pipeline stabile `final_quality_specificity` | 0.300 | 0.420 | 0.490 | 0.352 |
| CE fusion opzionale 0.70/0.30 | 0.300 | 0.470 | 0.490 | 0.3707 |

Fonte CE: `results/final_baseline/final_test_summary_cross_encoder.json`.
La CE fusion migliora Top5/MRR@10 ma non Top1.

---

## Metriche validation

Split: validation (193 esempi, IDs dal dataset 1.x)
Test usato per tuning: **NO**

| Configurazione | Top1 | Top5 | Top10 | MRR | R@200 |
|---|---:|---:|---:|---:|---:|
| Ranking stabile solo | 0.2124 | 0.3679 | 0.4249 | 0.2779 | 0.7461 |
| + CE fusion | 0.2694 | 0.4041 | 0.4508 | 0.3244 | 0.7461 |
| + Tri-fusion validation-best | **0.321244** | **0.445596** | **0.492228** | **0.370797** | **0.746114** |

La tri-fusion e' una configurazione validation-best sperimentale/avanzata.
Non e' stata promossa a pipeline finale testata su test.

---

## File da non toccare

```
src/                                           # Sorgenti core
main.py                                        # Entry point
models/cross_encoder/ghigliottina_v2_hardneg_from_v1/model.safetensors
cache/cross_encoder_scores.sqlite
cache/graph_activation.sqlite
cache/matrix_pair_scores.sqlite
data/cache/corpus_ngram/paisa_500k.sqlite
data/corpus_indices/corpus_evidence.sqlite
data/cross_encoder_v2/validation_top200_full_groups.jsonl
data/cross_encoder_v2/test_top200_full_groups.jsonl
data/raw/
results/final_baseline/
```

---

## Come riprodurre la validation

**Step 1** — Genera Top200 e ranking stabile su validation:
```bash
python main.py \
  --system hybrid_symbolic_embeddings --eval-split validation \
  --use-mlm --mlm-expanded-patterns --use-hint-expansion \
  --use-corpus-ngram --use-external-corpus-ngram \
  --external-corpus-index data/cache/corpus_ngram/paisa_500k.sqlite \
  --external-corpus-max-results-per-hint 50 \
  --external-corpus-max-candidates-per-example 100 --fast
```

**Step 2** — Valutazione CE fusion su Top200 validation:
```bash
.venv/bin/python scripts/evaluate_cross_encoder_test_top200.py \
  --groups data/cross_encoder_v2/validation_top200_full_groups.jsonl \
  --model-path models/cross_encoder/ghigliottina_v2_hardneg_from_v1
```

**Step 3** — Tri-fusion validation (parametri congelati):
```bash
.venv/bin/python scripts/evaluate_hint_candidate_matrix.py \
  --groups data/cross_encoder_v2/validation_top200_full_groups.jsonl \
  --model-path models/cross_encoder/ghigliottina_v2_hardneg_from_v1 \
  --corpus-index data/corpus_indices/corpus_evidence.sqlite \
  --matrix-top-k 150 --gamma 0.17 \
  --gamma-graph 0.06 --max-depth 1 \
  --suppress-function-candidate-bonus
```

**Atteso**: Top1=0.3212, MRR=0.3708, R@200=0.7461

---

## Come usare la pipeline

Partita singola:
```bash
.venv/bin/python scripts/solve_single_ghigliottina.py \
  --hints "indizio1; indizio2; indizio3; indizio4; indizio5"
```

Valutazione runtime ufficiale su test:
```bash
python scripts/evaluate_final_runtime.py \
  --eval-split test \
  --system hybrid_symbolic_embeddings \
  --use-mlm --mlm-expanded-patterns --use-hint-expansion \
  --use-corpus-ngram --use-external-corpus-ngram \
  --external-corpus-index data/cache/corpus_ngram/paisa_500k.sqlite \
  --external-corpus-max-results-per-hint 50 \
  --external-corpus-max-candidates-per-example 100 \
  --with-cross-encoder-fusion \
  --cross-encoder-model-path models/cross_encoder/ghigliottina_v2_hardneg_from_v1 \
  --fusion-alpha 0.70 --fusion-beta 0.30
```

---

## GHIGLIOTTINA 2.0

GHIGLIOTTINA 2.0 è un ramo sperimentale con architettura recall-first a più sorgenti.
Al 2026-05-25, i risultati di ranking su Top1/Top5/Top10 sono significativamente
inferiori alla pipeline 1.x e non è stata promossa.

Metriche v2 (validation): Top1=0.155, Top5=0.259, Top10=0.295, MRR=0.192
Metriche v1 (validation): Top1=0.321, Top5=0.446, Top10=0.492, MRR=0.371

La v2 ha R@200=0.772 (vs 0.746 della v1), ma il ranking non riesce a sfruttare
la recall aggiuntiva. Resta un ramo di ricerca in `GHIGLIOTTINA_v2/`.
