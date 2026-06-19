# GHIGLIOTTINA 1 - Mappa pipeline e cartelle

Stato: baseline stabile congelata + rami sperimentali archiviabili.

## Regole

- Non usare `data/raw/test.json` per tuning.
- Non modificare i default della pipeline stabile.
- Ogni esperimento resta validation-only e spento di default.
- Cross-encoder e tri-fusion restano opzionali/sperimentali, non sostituiscono la baseline stabile.

## Fase 0 - Dati e risorse

Input essenziali:

- `data/raw/train.json`
- `data/raw/test.json`
- `data/cache/corpus_ngram/paisa_500k.sqlite`
- `data/cache/shortlist/best_shortlist_config.json`
- `data/corpus_indices/corpus_evidence.sqlite`
- `data/lexical_resources/`
- `Risorse/`

Script:

- `scripts/prepare_lexical_resources.py`
- `scripts/prepare_external_corpora.py`
- `scripts/build_corpus_evidence_index.py`
- `scripts/audit_corpus_index.py`

## Fase 1 - Candidate generation

Codice core:

- `src/candidates.py`
- `src/hint_expansion.py`
- `src/mlm_candidates.py`
- `src/corpus_retrieval.py`
- `src/corpus_evidence_index.py`
- `src/resources.py`
- `src/normalize.py`

Cache utili:

- `data/cache/mlm/`
- `data/cache/embeddings/`

Nota: queste cache sono rigenerabili ma costose; non eliminarle alla cieca.

## Fase 2 - Ranking stabile finale

Entry point:

- `main.py`

Codice core:

- `src/solver.py`
- `src/solver_hybrid.py`
- `src/scorer_symbolic.py`
- `src/scorer_embeddings.py`
- `src/evaluate.py`
- `src/candidate_type_features.py`

Config stabile:

- `ranking_mode = final_quality_specificity`
- `quality_weight = 0.05`
- `genericity_weight = 0.05`

Metriche test congelate:

- Top1 `0.300`
- Top5 `0.420`
- Top10 `0.490`
- MRR@10 `0.352`

Output congelati:

- `results/final_baseline/final_config.json`
- `results/final_baseline/final_validation_summary.json`
- `results/final_baseline/final_test_summary_cross_encoder.json`
- `docs/FROZEN_BASELINE_GHIGLIOTTINA_1.md`

## Fase 3 - Cross-encoder opzionale

Modello:

- `models/cross_encoder/ghigliottina_v2_hardneg_from_v1/`

Dati essenziali:

- `data/cross_encoder_v2/validation_top200_full_groups.jsonl`
- `data/cross_encoder_v2/test_top200_full_groups.jsonl`

Cache:

- `cache/cross_encoder_scores.sqlite`

Script:

- `scripts/export_cross_encoder_test_top200.py`
- `scripts/evaluate_cross_encoder_test_top200.py`
- `scripts/train_cross_encoder.py`

Config testata:

- fusion `alpha=0.70`, `beta=0.30`

Metriche test:

- Top1 `0.300`
- Top5 `0.470`
- Top10 `0.490`
- MRR@10 `0.3707`

Nota: opzionale, migliora Top5/MRR ma non Top1.

## Fase 4 - Tri-fusion reranking

Script:

- `scripts/evaluate_hint_candidate_matrix.py`
- `scripts/evaluate_graph_activation.py`
- `scripts/evaluate_multi_hint_consistency.py`

Codice core:

- `src/hint_candidate_matrix.py`
- `src/lexical_activation_graph.py`
- `src/multi_hint_consistency.py`

Cache:

- `cache/matrix_pair_scores.sqlite`
- `cache/graph_activation.sqlite`

Config validation-best:

- `matrix_top_k = 150`
- `gamma_matrix = 0.17`
- `gamma_graph = 0.06`
- `max_depth = 1`
- `bonus_mode = linear`
- `suppress_function_candidate_bonus = true`

Metriche validation:

- Top1 `0.321244`
- Top5 `0.445596`
- Top10 `0.492228`
- MRR `0.370797`
- R@200 `0.746114`

Test esplorativo/promozione finale:

- Top1 `0.330`
- Top5 `0.510`
- Top10 `0.570`
- MRR `0.415139`
- R@200 `0.730`

Nota metodologica: la tri-fusion nasce come configurazione scelta su validation. E' stata poi applicata con parametri congelati al test completo Top200 e ha migliorato le metriche principali. Nel report va descritta come pipeline promossa dopo confronto, mantenendo la baseline stabile come confronto storico pulito.

## Fase 5 - Verifica, pack e demo

Script:

- `scripts/verify_final_pipeline.py`
- `scripts/audit_project_files.py`
- `scripts/apply_safe_cleanup.py`
- `scripts/make_clean_final_pack.py`
- `scripts/solve_single_ghigliottina.py`
- `scripts/evaluate_final_runtime.py`

Pack:

- `dist/GHIGLIOTTINA_1_CLEAN_FINAL_PACK.tar.gz`

## Fase 6 - Spiegazione della risposta e vincolo tempo

Le linee guida del task richiedono anche:

- tempo medio di esecuzione;
- partite oltre 60 secondi considerate non risolte;
- descrizione/spiegazione della soluzione;
- valutazione della descrizione con ROUGE, BLEU e BERTScore multilingual.

Questa fase e' post-ranking: non cambia candidate generation, ranking stabile, cross-encoder o tri-fusion.

Codice:

- `src/explanations.py`

Script:

- `scripts/evaluate_final_runtime.py`
- `scripts/generate_solution_explanations.py`
- `scripts/evaluate_solution_explanations.py`

Generatori:

- `template`: default deterministico, no LLM;
- `qwen_rag`: opzionale, usa Qwen solo per riscrivere evidenze recuperate, non per decidere la soluzione.

Output consigliati:

- `results/final_explanations/generated_explanations.csv`
- `results/final_explanations/generated_explanations.jsonl`
- `results/final_explanations/generated_explanations_summary.json`
- `results/final_explanations/description_evaluation_summary.json`

Output finale promosso:

- `results/final_end_to_end_trifusion/final_evaluation_runtime_predictions.csv`
- `results/final_end_to_end_trifusion/generated_explanations_test_qwen_rag_fresh.csv`
- `results/final_end_to_end_trifusion/qwen_rag_description_eval_fresh/description_evaluation_summary.json`
- `results/final_end_to_end_trifusion/FINAL_PROMOTED_TRIFUSION_QWEN_RAG_REPORT.md`

Note:

- la generazione default e' deterministica/evidence-grounded;
- `qwen_rag` resta sperimentale e va scelto su validation, non su test;
- il runtime totale ufficiale e' `ranking_runtime_seconds + explanation_runtime_seconds`;
- BERTScore finale va calcolato con un modello BERT multilingue, per esempio `bert-base-multilingual-cased`;
- se `bert_score` non e' installato, lo script produce comunque ROUGE/BLEU e segnala che BERTScore e' da calcolare.

## Rami sperimentali falliti/archiviabili

Questi rami non vanno promossi:

- Qwen LoRA reranking/pointwise/pairwise
- LambdaRank ricco in-sample
- vecchi LTR blend
- `embedding_per_hint_weight` manuale
- Wiki window diretto come rerank manuale
- safe preset GHIGLIOTTINA+

Destinazione consigliata:

- `archive/failed_experiments/`

## Comandi minimi di salute

```bash
python3 -m py_compile main.py src/*.py
python3 scripts/verify_final_pipeline.py
python3 scripts/apply_safe_cleanup.py --dry-run
```
