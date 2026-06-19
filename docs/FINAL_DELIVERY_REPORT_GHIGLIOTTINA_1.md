# GHIGLIOTTINA 1 - Final Delivery Report

## Stato del progetto

GHIGLIOTTINA 1 e' ora la pipeline ufficiale da consegna. GHIGLIOTTINA 2 e gli esperimenti non promossi restano fuori dalla pipeline finale.

Verifica finale eseguita il 2026-06-19:

- file critici trovati: 46/46
- pipeline pronta: si
- `test.json` non usato per tuning
- cleanup applicato senza collisioni, destinazioni esistenti o sorgenti mancanti

## Pipeline ufficiale promossa

La pipeline promossa e' la tri-fusion:

1. candidate generation e ranking stabile GHIGLIOTTINA 1
2. cross-encoder v2 hard-negative in fusion conservativa
3. matrix evidence
4. graph activation
5. generazione spiegazione post-ranking con Qwen RAG, senza modificare il ranking

Configurazione tri-fusion:

- ranking stabile: `final_quality_specificity`
- cross-encoder: `models/cross_encoder/ghigliottina_v2_hardneg_from_v1`
- fusion cross-encoder: `alpha=0.70`, `beta=0.30`
- `matrix_top_k=150`
- `gamma_matrix=0.17`
- `gamma_graph=0.06`
- `max_depth=1`
- `bonus_mode=linear`
- `suppress_function_candidate_bonus=true`

## Risultati finali su test

Baseline stabile storica:

- Top1: 0.300
- Top5: 0.420
- Top10: 0.490
- MRR@10: 0.352

Cross-encoder v2 opzionale:

- Top1: 0.300
- Top5: 0.470
- Top10: 0.490
- MRR@10: 0.3707

Tri-fusion promossa:

- Top1: 0.330
- Top5: 0.510
- Top10: 0.570
- MRR@10: 0.415139
- R@50: 0.700
- R@100: 0.720
- R@200: 0.730

Eventi tri-fusion vs fusion baseline:

- Top1 gained: 4
- Top1 lost: 1
- gold entered Top10: 8
- gold exited Top10: 0

## Runtime finale

Runtime ranking tri-fusion su test:

- runtime medio ranking: 3.3136 secondi/esempio
- runtime medio ranking stabile: 0.4603 secondi/esempio
- runtime medio reranking tri-fusion: 2.8534 secondi/esempio
- runtime massimo: 8.2030 secondi
- esempi oltre 60 secondi: 0

Runtime con spiegazione Qwen RAG:

- runtime medio spiegazione: 3.9156 secondi/esempio
- runtime medio totale ranking + spiegazione: 7.2293 secondi/esempio
- esempi oltre 60 secondi: 0
- accuracy ufficiale invariata con spiegazione: 0.330

La spiegazione e' post-ranking: non cambia il punteggio ne' l'ordine delle candidate.

## Ultimo test graph-depth

E' stato eseguito un ultimo controllo validation-only per capire se aumentare la profondita' del grafo da `max_depth=1` a `max_depth=2` potesse migliorare il Top1.

Best depth 1:

- Top1: 0.321244
- Top5: 0.450777
- Top10: 0.481865
- MRR@10: 0.374149
- gamma_graph: 0.05
- bonus_mode: safe

Best depth 2:

- Top1: 0.321244
- Top5: 0.445596
- Top10: 0.487047
- MRR@10: 0.372969
- gamma_graph: 0.05
- bonus_mode: safe

Conclusione:

- `max_depth=2` non aumenta Top1
- `max_depth=2` peggiora leggermente Top5 e MRR
- la pipeline finale resta con `max_depth=1`

Output del test:

- `diagnostics/final_graph_depth_check/tri_depth_grid.csv`
- `diagnostics/final_graph_depth_check/tri_depth_summary.json`
- `diagnostics/final_graph_depth_check/graph_depth_summary.json`

## Cleanup applicato

Cleanup applicato il 2026-06-19:

- cache Python rigenerabili rimosse
- cache LLM candidate sperimentali archiviate
- output stable end-to-end storico archiviato
- output spiegazioni intermedi/smoke archiviati
- output tri-fusion exploratory archiviato
- residui estranei al progetto GHIGLIOTTINA rimossi

Il cleanup ha avuto:

- collisioni destinazione: 0
- destinazioni gia' esistenti: 0
- sorgenti mancanti: 0
- file/cartelle archiviate: 51

Report cleanup:

- `diagnostics/project_cleanup/cleanup_report.json`

## File e cartelle da non cancellare

Non cancellare:

- `main.py`
- `src/`
- `scripts/`
- `data/raw/`
- `data/cache/corpus_ngram/paisa_500k.sqlite`
- `data/corpus_indices/corpus_evidence.sqlite`
- `data/cross_encoder_v2/`
- `cache/cross_encoder_scores.sqlite`
- `cache/matrix_pair_scores.sqlite`
- `cache/graph_activation.sqlite`
- `models/cross_encoder/ghigliottina_v2_hardneg_from_v1/`
- `results/final_baseline/`
- `results/final_end_to_end_trifusion/`
- `docs/`

## File principali per consegna

Documentazione:

- `README.md`
- `docs/FROZEN_BASELINE_GHIGLIOTTINA_1.md`
- `docs/PIPELINE_PHASES_GHIGLIOTTINA_1.md`
- `docs/TRI_FUSION_CROSS_ENCODER_MATRIX_GRAPH.md`
- `docs/QWEN_RAG_EXPLANATIONS.md`
- `docs/FINAL_DELIVERY_REPORT_GHIGLIOTTINA_1.md`

Output finali:

- `results/final_end_to_end_trifusion/FINAL_PROMOTED_TRIFUSION_QWEN_RAG_REPORT.md`
- `results/final_end_to_end_trifusion/final_evaluation_runtime_summary.json`
- `results/final_end_to_end_trifusion/final_evaluation_runtime_predictions.csv`
- `results/final_end_to_end_trifusion/generated_explanations_test_qwen_rag_fresh_summary.json`
- `results/final_end_to_end_trifusion/generated_explanations_test_qwen_rag_fresh.csv`
- `results/final_end_to_end_trifusion/qwen_rag_description_eval_fresh_bertscore/description_evaluation_summary.json`

Pack:

- `dist/GHIGLIOTTINA_1_CLEAN_FINAL_PACK.tar.gz`
- `dist/pack_manifest.csv`
- `dist/pack_summary.json`

## Comandi di verifica

Verifica file critici:

```bash
python3 scripts/verify_final_pipeline.py
```

Verifica sintassi:

```bash
python3 -m py_compile main.py src/*.py scripts/*.py
```

Dry-run cleanup:

```bash
python3 scripts/apply_safe_cleanup.py --dry-run
```

Soluzione singola:

```bash
python3 scripts/solve_single_ghigliottina.py --hints "indizio1; indizio2; indizio3; indizio4; indizio5"
```

## Decisione finale

La pipeline da consegna e' GHIGLIOTTINA 1 tri-fusion con `max_depth=1`.

Non conviene promuovere `max_depth=2`, perche' non migliora Top1 in validation e peggiora lievemente metriche secondarie.

Il progetto e' pronto per report finale e consegna.
