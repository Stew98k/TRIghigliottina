# Diagnostica cleanup codice Ghigliottina NLP

Data: 2026-05-20

Scope: diagnostica statica del codice. Nessuna run lunga, nessun test finale, nessuna modifica al comportamento della pipeline stabile.

## 1. Pipeline stabile attuale

Configurazione stabile di riferimento:

```bash
py main.py --system hybrid_symbolic_embeddings --eval-split validation --use-mlm --mlm-expanded-patterns --use-hint-expansion --use-corpus-ngram --use-external-corpus-ngram --external-corpus-index data/cache/corpus_ngram/paisa_500k.sqlite --external-corpus-max-results-per-hint 50 --external-corpus-max-candidates-per-example 100 --fast
```

Moduli usati dalla pipeline stabile:

| Modulo/file | Ruolo nella pipeline stabile |
| --- | --- |
| `main.py` | Entry point CLI, caricamento dati/risorse, costruzione solver, gestione run directory, metriche, config metodologica. |
| `src/load_data.py` | Lettura dataset e split deterministico train/validation. |
| `src/normalize.py` | Normalizzazione e tokenizzazione condivisa. |
| `src/resources.py` | Caricamento polirematiche, proverbi, `demauro.poli`, stopword e vocabolario. |
| `src/candidates.py` | Candidate generation simbolica, hint expansion pulita, corpus n-gram interno, PAISA esterno, MLM. |
| `src/hint_expansion.py` | Varianti morfologiche e hint expansion pulita. Seed test-derived presenti ma disattivi di default. |
| `src/mlm_candidates.py` | Generazione candidati MLM, pattern expanded, gruppi strong/medium/weak, cache SQLite. |
| `src/corpus_retrieval.py` | Corpus n-gram interno, retriever PAISA SQLite, scoring qualita evidence, extraction candidati. |
| `src/scorer_symbolic.py` | Scoring simbolico basato su evidenze. |
| `src/scorer_embeddings.py` | Embedding score e cache. |
| `src/solver_hybrid.py` | Ranking principale `hybrid_symbolic_embeddings`; include modalita opzionale `ranking_calibration`. |
| `src/evaluate.py` | Metriche, shortlist score, shortlist strategy, export controllati. |
| `data/cache/shortlist/best_shortlist_config.json` | Config shortlist scelta su validation. |
| `data/cache/corpus_ngram/paisa_500k.sqlite` | Indice PAISA stabile usato come external candidate/evidence source. |

Nota metodologica: in `main.py` il caricamento di `test.json` e' condizionato da `args.eval_split in {"test", "all"}` e non avviene con `--eval-split validation`. Le grid principali forzano validation prima del caricamento.

## 2. Componenti essenziali da mantenere

| Componente | File/funzioni/flag | Motivo |
| --- | --- | --- |
| Sistema ibrido stabile | `HybridGhigliottinaSolver`, `--system hybrid_symbolic_embeddings` | Sistema principale. |
| Candidate generation simbolica | `generate_candidates`, `_pattern_candidates`, risorse lessicali | Base non neurale e fonte di evidenze interpretabili. |
| Risorse lessicali | `load_expressions`, `build_token_index`, `useful_tokens` | Polirematiche/proverbi/demauro sono sorgenti stabili. |
| MLM expanded patterns | `MLMCandidateGenerator`, `--use-mlm`, `--mlm-expanded-patterns`, top-k gruppi | Migliora recall; cache gia integrata. |
| Hint expansion pulita | `--use-hint-expansion`, `SPECIAL_MORPH_VARIANTS`, `GENERAL_HINT_EXPANSIONS` | Utile se resta separata dai seed test-derived. |
| Corpus n-gram interno | `--use-corpus-ngram`, `build_ngram_index_from_expressions` senza seed | Sorgente leggera da risorse generali. |
| PAISA 500k | `--use-external-corpus-ngram`, `paisa_500k.sqlite`, max 50/100 | Aumenta recall in modo pulito. |
| Shortlist validation config | `BEST_SHORTLIST_CONFIG_PATH`, `_load_shortlist_tuning` | Scelta su validation, essenziale per shortlist_recall. |
| Metriche minime | `metrics_summary.csv`, `shortlist_metrics.csv`, `runtime.csv`, `mlm_cache.csv`, `run_config.json` | Output stabile e leggibile. |
| Run config metodologico | campi `test_used_for_tuning`, `uses_test_derived_rules`, seed flags, external config | Audit metodologico indispensabile. |

## 3. Componenti diagnostici da mantenere ma isolare

| Componente | File/flag | Quando usarlo | Perche non default |
| --- | --- | --- | --- |
| Source analysis | `--export-source-analysis`, `_source_analysis_rows_from_ranked` | Capire quali source recuperano gold/esclusive. | Puo rallentare e produrre CSV non necessari nelle run normali. |
| Miss analysis | `--export-misses`, `build_candidate_recall_miss_summary` | Analizzare candidate recall miss. | Non serve a ogni run e puo invitare tuning sul test se usato male. |
| Predictions/errors | `--export-predictions` | Debug ranking e review manuale. | Output voluminoso. |
| Audit pesante | `--audit`, `candidate_audit`, `gold_vs_mistakes`, `score_stats`, `ablation_metrics` | Indagini mirate. | Non deve entrare in run fast. |
| Ranking diagnostics | `--export-ranking-diagnostics` | Analisi casi specifici gold basse. | Attualmente mirato a casi hard-coded e solo test: da generalizzare prima di tenerlo. |
| Shortlist grid | `--shortlist-grid-search` | Tuning validation-only. | Deve essere esplicitamente separato da test/final evaluation. |
| MLM grid | `--mlm-grid-search` | Tuning leggero validation-only. | Output ancora fuori struttura `summary/`; da sistemare. |
| External corpus inspect/build | `src/build_external_corpus_index.py` | Costruzione/inspect PAISA e altri corpus. | Deve restare offline e separato dalla run principale. |
| Cache stats | `mlm_cache.csv`, embedding cache stats, cross/LLM cache stats se attivi | Diagnosi runtime/cache. | Solo le cache attive dovrebbero esportare file propri. |

## 4. Componenti sperimentali da mantenere ma non default

| Componente | Stato | Azione consigliata |
| --- | --- | --- |
| Cross-encoder zero-shot | Implementato in `src/cross_encoder_reranker.py`, integrato via `--use-cross-encoder`. | Tenere come `experimental`. Non caricare o usare nel flusso stabile. |
| LLM candidate generator locale | Implementato in `src/llm_candidate_generator.py`, integrato via `--use-llm-candidates`. | Tenere come `experimental`. Non usare in validation/test stabile finche non produce exclusive gold su validation. |
| PAISA 2M baseline | Indice utile per esperimenti futuri ma non migliore del 500k. | Tenere cache fuori git; non default. |
| PAISA 2M association | Flag `--external-corpus-ranking association`. | Tenere opzionale ma marcare experimental; default deve restare `frequency`. |
| `ranking_calibration conservative_v1` | Opzionale e non default. | Tenere per grid validation mirata; non sostituire ranking stabile finche non migliora Top1/MRR. |

## 5. Componenti obsoleti o candidati alla rimozione

| Componente | Evidenza | Azione consigliata |
| --- | --- | --- |
| `README.md` | Descrive ancora baseline iniziale e vecchi export flat (`experiments.csv`, `analysis_*`). | Aggiornare o sostituire con configurazione stabile moderna. |
| `src/evaluate.py::SHORTLIST_STRATEGIES` e `build_shortlist` | Vecchio sistema shortlist globale/MLM; ora esiste `SHORTLIST_SCORE_STRATEGIES`. Ancora usato in funzioni di analisi legacy. | Tenere finche audit legacy esiste; poi rimuovere in cleanup export legacy. |
| Export `mlm_grid_search_validation.csv` | In `main.py` viene scritto alla root della run, non in `summary/`. | Spostare in `summary/` o rimuovere se non usato. |
| `summary/llm_candidate_cache.csv` quando LLM e' disattivo | `main.py` lo scrive anche con `--use-llm-candidates` falso. | Non produrlo di default se LLM off. |
| `summary/external_corpus_source_analysis.csv` prodotto automaticamente | Viene prodotto con external corpus attivo anche senza `--export-source-analysis`. | Decidere: tenerlo come metrica compatta oppure richiederlo con flag. |
| Script in `logs/*.py` e `logs/*.sh` | Script ad hoc non importati da flussi principali. | Spostare in `scripts/diagnostics/` o archiviare/eliminare dopo salvataggio report. |
| `__pycache__/` e `src/__pycache__/` nel workspace | File generati presenti e non ignorati da `.gitignore`. | Eliminare e aggiungere `__pycache__/`, `*.pyc` a `.gitignore`. |
| Vecchie run pre-audit in `results/` | Contengono export legacy e molti file ridondanti. | Non sono codice; archiviare o cancellare fuori dalla baseline riproducibile. |
| `Risorse/*.zip` | Archivi sorgenti originali non usati in runtime se `data/raw` esiste. | Tenere come raw archive o spostare in `data/raw_archives/`; non toccare senza policy dati. |

## 6. Componenti metodologicamente pericolosi

| Componente | File/flag | Stato attuale | Azione consigliata |
| --- | --- | --- | --- |
| Hint seed da miss test | `TEST_DERIVED_HINT_EXPANSIONS`, `--use-hint-seed-misses`, source `hint_expansion_seed` | Disattivo di default. `run_config` marca `uses_test_derived_rules`. | Tenere solo per diagnostic, oppure spostare in file `diagnostic_test_seeds.py` con warning esplicito. |
| N-gram seed da miss test | `MANUAL_NGRAM_EXPRESSIONS`, `--use-ngram-seed-misses`, source `corpus_ngram_seed` | Disattivo di default. | Stessa protezione dei seed hint; non usare nei risultati principali. |
| Tuning che carica test | `main.py` | Grid principali forzano validation prima del load. `eval_split=validation` non carica test. | Aggiungere guardia esplicita: se grid/tuning e `eval_split != validation`, fallire o forzare validation con warning. |
| `--system all` per grid | Possibile runtime e confronto non necessario. | Shortlist/cross/LLM grid gia forzano hybrid in parte. | Bloccare grid con sistemi multipli salvo flag esplicito. |
| Ranking diagnostics hard-coded su test | `--export-ranking-diagnostics` usa target specifici e split `test`. | Metodologicamente rischioso. | Cambiare a validation-only o richiedere `--diagnostic-allow-test`. |
| PAISA association | `--external-corpus-ranking association` | Peggiora validation e non default. | Lasciare disattivo; documentare experimental. |

## 7. Piano di cleanup sicuro

### Fase 1: stampe/log rumorosi

- Sostituire `print` diretti in grid con `log_info(args, ...)`:
  - `_run_shortlist_grid_search`
  - `_run_cross_encoder_grid_search`
  - `_run_llm_validation_ablation`
- Lasciare `print` in `build_external_corpus_index.py`, perche e' script standalone.
- Mantenere output normale minimale: run path, config essenziale, metriche, cache stats, runtime.

Verifica: `py -m py_compile main.py src/*.py`.

### Fase 2: export inutili

- Non scrivere `summary/llm_candidate_cache.csv` quando LLM e' off.
- Spostare `mlm_grid_search_validation.csv` in `summary/`.
- Valutare se `external_corpus_source_analysis.csv` debba richiedere `--export-source-analysis` o restare come metrica compatta.
- Aggiornare README con struttura export moderna.

Verifica: smoke validation `--eval-limit 5 --fast`, controllando solo file prodotti.

### Fase 3: isolamento experimental

- Creare sezione esplicita in README o `docs/experimental.md`:
  - cross-encoder
  - LLM candidate generator
  - PAISA 2M / association
  - ranking calibration
- Eventualmente raggruppare funzioni grid/experimental in moduli dedicati (`src/experiments.py`) senza cambiare CLI.

Verifica: import e run fast stabile invariati.

### Fase 4: rimozione codice morto

- Dopo aver aggiornato export/audit, rimuovere `SHORTLIST_STRATEGIES` e `build_shortlist` se non piu usati.
- Archiviare/eliminare script ad hoc in `logs/`.
- Rimuovere `__pycache__` e aggiornare `.gitignore`.

Verifica: `rg` sui simboli rimossi e smoke validation breve.

### Fase 5: controllo finale

- Smoke validation breve:

```bash
py main.py --system hybrid_symbolic_embeddings --eval-split validation --eval-limit 5 --use-mlm --mlm-expanded-patterns --use-hint-expansion --use-corpus-ngram --use-external-corpus-ngram --external-corpus-index data/cache/corpus_ngram/paisa_500k.sqlite --external-corpus-max-results-per-hint 50 --external-corpus-max-candidates-per-example 100 --fast
```

- Non usare test in cleanup.
- Confrontare solo che il comando completi e che `run_config.json` mantenga `test_used_for_tuning=false`, `uses_test_derived_rules=false`.

## 8. Patch consigliate

| Patch | File | Modifica | Rischio | Verifica |
| --- | --- | --- | --- | --- |
| Centralizzare progress grid | `main.py` | Convertire `print` diretti in `log_info` o `log_verbose`. | Basso. | `py -m py_compile`; grid mini con `--eval-limit`. |
| Non esportare cache LLM se off | `main.py` | Rimuovere ramo che scrive `llm_candidate_cache.csv` con valori zero quando LLM non attivo. | Basso. | Run fast e lista file summary. |
| Spostare MLM grid output | `main.py` | Scrivere `summary/mlm_grid_search_validation.csv`. | Basso. | Eseguire solo `--mlm-grid-search` validation breve se necessario. |
| Proteggere ranking diagnostics test | `main.py` | Farlo funzionare su validation o richiedere flag esplicito per test. | Medio, perche cambia UX diagnostica. | Diagnostica validation con target passati da flag. |
| Aggiornare `.gitignore` | `.gitignore` | Aggiungere `__pycache__/`, `*.pyc`, opzionalmente `results/` se non si vogliono versionare run. | Basso, ma decidere policy risultati. | `git status` pulito dai generati. |
| Isolare seed test-derived | `src/hint_expansion.py`, `src/corpus_retrieval.py` | Spostare dizionari seed in modulo/file diagnostic con nome esplicito. | Medio, attenzione import/source. | Run stabile senza seed deve restare identica. |
| Aggiornare README | `README.md` | Documentare pipeline stabile e comandi moderni. | Nessun rischio runtime. | Review manuale. |

## Analisi flag CLI

| Flag | Stato | Default consigliato | Azione | Motivazione |
| --- | --- | --- | --- | --- |
| `--system hybrid_symbolic_embeddings` | stable | non default attuale, ma consigliato per esperimenti | Tenere | Sistema principale. |
| `--eval-split validation/test/all` | stable/metodologico | `validation` sarebbe piu sicuro; attuale `all` richiede attenzione | Tenere, valutare default validation | Evita caricamento test accidentale. |
| `--eval-limit` | diagnostic | 0 | Tenere | Smoke/subset controllati. |
| `--embedding-model` | stable | attuale | Tenere | Config embedding. |
| `--use-mlm` | stable | off per compat, on nel comando stabile | Tenere | Source essenziale ma opzionale. |
| `--mlm-model` | stable | attuale | Tenere | Riproducibilita. |
| `--mlm-expanded-patterns` | stable | off per compat, on nel comando stabile | Tenere | Pattern utili. |
| `--mlm-top-k`, `--mlm-topk-*` | stable/diagnostic | attuali | Tenere | Controllo recall/runtime. |
| `--use-hint-expansion` | stable | off per compat, on nel comando stabile | Tenere | Pulito se seed off. |
| `--use-hint-seed-misses` | dangerous/diagnostic | false | Isolare | Test-derived. |
| `--use-corpus-ngram` | stable | off per compat, on nel comando stabile | Tenere | Source interna. |
| `--use-ngram-seed-misses` | dangerous/diagnostic | false | Isolare | Test-derived. |
| `--use-external-corpus-ngram` | stable | off per compat, on nel comando stabile | Tenere | PAISA 500k. |
| `--external-corpus-index` | stable | vuoto | Tenere | Indice esterno esplicito. |
| `--external-corpus-max-results-per-hint` | stable | 100, stabile usa 50 | Tenere | Anti-rumore. |
| `--external-corpus-max-candidates-per-example` | stable | 300, stabile usa 100 | Tenere | Anti-rumore. |
| `--external-corpus-ranking` | experimental | `frequency` | Tenere ma documentare | `association` non default e peggiore. |
| `--external-corpus-oversample-per-hint` | experimental | 300 | Tenere solo per association | Inutile in frequency. |
| `--ranking-calibration` | experimental/diagnostic | `none` | Tenere | `conservative_v1` da tarare su validation. |
| `--fast` | stable | false | Tenere | Run pulita. |
| `--verbose`, `--quiet` | stable | false | Tenere | Controllo log. |
| `--export-predictions` | diagnostic | false | Tenere | Debug ranking. |
| `--export-misses` | diagnostic | false | Tenere | Miss analysis. |
| `--export-source-analysis` | diagnostic | false | Tenere | Audit source. |
| `--audit` | diagnostic | false | Tenere | Audit pesante solo esplicito. |
| `--export-ranking-diagnostics` | deprecated/dangerous | false | Rifattorizzare | Ora hard-coded e test-oriented. |
| `--shortlist-grid-search` | diagnostic | false | Tenere | Validation tuning. |
| `--shortlist-strategy`, `--shortlist-config` | stable/diagnostic | auto | Tenere | Config shortlist scelta su validation. |
| `--mlm-grid-search` | diagnostic | false | Tenere ma pulire export | Validation-only. |
| `--use-cross-encoder` e relativi flag | experimental | false | Tenere isolati | Esperimento reranking, non stabile. |
| `--use-llm-candidates` e relativi flag | experimental | false | Tenere isolati | Esperimento candidate generator, non stabile. |
| `--llm-validation-ablation` | experimental | false | Tenere isolato | Validation-only, non stabile. |
| `--audit-top-k` | diagnostic | 100 | Tenere | Limita audit. |
| `--clean-exports`, `--skip-heavy-exports` | deprecated/parziale | clean true | Valutare rimozione | La logica attuale usa gia flag espliciti; `skip-heavy-exports` sembra ridondante. |

## Analisi export

| Export | Quando prodotto | Utilita | Default si/no | Solo flag si/no | Rimuovere si/no |
| --- | --- | --- | --- | --- | --- |
| `summary/metrics_summary.csv` | sempre | Metriche principali | Si | No | No |
| `summary/shortlist_metrics.csv` | sempre | Shortlist recall/size | Si | No | No |
| `summary/runtime.csv` | sempre | Runtime/run path | Si | No | No |
| `summary/mlm_cache.csv` | sempre, anche MLM off con zeri | Cache MLM | Si se MLM attivo | No | No |
| `config/run_config.json` | sempre | Audit metodologico | Si | No | No |
| `summary/external_corpus_source_analysis.csv` | external corpus attivo | Gold/esclusive external | Discutibile | Preferibile con flag o come compatto | No |
| `summary/source_analysis.csv` | `--export-source-analysis` | Analisi completa source | No | Si | No |
| `predictions/predictions_*.csv` | `--export-predictions` | Debug ranking | No | Si | No |
| `predictions/errors_*.csv` | `--export-predictions` | Error analysis | No | Si | No |
| `misses/candidate_recall_misses_*.csv` | `--export-misses` | Miss analysis | No | Si | No |
| `misses/candidate_recall_miss_summary.csv` | `--export-misses` | Sintesi miss | No | Si | No |
| `audit/candidate_audit_*.csv` | `--audit` | Audit dettagliato | No | Si | No |
| `audit/gold_vs_mistakes_*.csv` | `--audit` | Diagnosi top1 vs gold | No | Si | No |
| `audit/score_stats.csv` | `--audit` | Distribuzioni score | No | Si | No |
| `audit/ablation_metrics.csv` | `--audit` | Ablation metriche | No | Si | No |
| `summary/cross_encoder_*` | cross-encoder/grid | Esperimenti CE | No | Si | No |
| `summary/llm_candidate_*` | LLM/ablation, ma cache zeri scritta anche off | Esperimenti LLM | No | Si | No, ma non scrivere se off |
| `mlm_grid_search_validation.csv` root run | `--mlm-grid-search` | Tuning MLM | No | Si | Spostare in `summary/` |
| Vecchi `experiments.csv`, `analysis_*`, `errors_*` flat | run pre-audit | Storico | No | No | Non generare piu; archiviare vecchie run |

## Analisi moduli

| File/modulo | Usato stabile | Categoria | Azione consigliata |
| --- | --- | --- | --- |
| `main.py` | Si | stable + orchestration + experiments | Tenere; valutare split in moduli `cli`, `exports`, `experiments`. |
| `src/candidates.py` | Si | stable | Tenere; isolare LLM/seed in sezioni o moduli. |
| `src/solver_hybrid.py` | Si | stable/experimental calibration | Tenere; `conservative_v1` non default. |
| `src/solver.py` | No per stable principale, si per baseline | diagnostic/baseline | Tenere per baseline sanity. |
| `src/evaluate.py` | Si | stable + legacy diagnostics | Tenere; rimuovere legacy shortlist quando non usata. |
| `src/mlm_candidates.py` | Si | stable | Tenere. |
| `src/hint_expansion.py` | Si | stable + dangerous seed | Tenere; spostare seed test-derived. |
| `src/corpus_retrieval.py` | Si | stable + experimental association + dangerous seed | Tenere; marcare association/seed. |
| `src/build_external_corpus_index.py` | No nella run principale | diagnostic/offline tool | Tenere come script. |
| `src/scorer_embeddings.py` | Si | stable | Tenere. |
| `src/scorer_symbolic.py` | Si | stable | Tenere. |
| `src/resources.py` | Si | stable | Tenere. |
| `src/normalize.py` | Si | stable | Tenere. |
| `src/load_data.py` | Si | stable | Tenere. |
| `src/cross_encoder_reranker.py` | No | experimental | Tenere isolato. |
| `src/llm_candidate_generator.py` | No | experimental | Tenere isolato. |
| `logs/*.py`, `logs/*.sh` | No | ad hoc diagnostics | Spostare/archiviare/eliminare. |
| `notebooks/` | No file rilevati | vuoto/non usato | Rimuovere se resta vuoto. |
| `README.md` | Documentazione obsoleta | docs | Aggiornare. |

## Conclusione

La pipeline stabile e metodologicamente pulita e' identificabile, ma il codice contiene nello stesso entrypoint molte modalita sperimentali e diagnostiche. Il cleanup piu sicuro non e' rimuovere subito i moduli, ma:

1. rendere gli export ancora piu espliciti;
2. isolare seed/test-derived e moduli experimental;
3. aggiornare documentazione e `.gitignore`;
4. rimuovere solo dopo i percorsi legacy non piu richiamati.

Non sono state eseguite run di test e non sono state modificate metriche o logica della pipeline.
