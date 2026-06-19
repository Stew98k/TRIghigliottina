# Inventario directory progetto GHIGLIOTTINA

Documento creato per pulizia del progetto. Fotografia rilevata nella root WSL:

```text
/home/stefano/projects/GHIGLIOTTINA
```

La copia Windows visibile da Esplora file punta allo stesso progetto WSL tramite:

```text
\\wsl.localhost\Ubuntu\home\stefano\projects\GHIGLIOTTINA
```

## Sintesi rapida

| Percorso | Dimensione indicativa | Ruolo | Azione consigliata |
| --- | ---: | --- | --- |
| `main.py` | 88K | Pipeline stabile principale | Tenere |
| `src/` | 496K | Moduli core NLP | Tenere |
| `scripts/` | 476K | Script finali + archivi esperimenti | Tenere, ripulire `__pycache__` |
| `data/raw/` | 6.5M | Dataset e risorse lessicali originali | Tenere |
| `data/cache/` | 2.1G | Cache e indici generati | Tenere solo cache utili |
| `data/cross_encoder_v2/` | 60M | Dataset finale hard negative v2 | Tenere |
| `models/cross_encoder/ghigliottina_v2_hardneg_from_v1/` | 2.2G | Modello cross-encoder finale | Tenere |
| `results/` | 444M | Run storiche + output finali | Archiviare/ripulire run vecchie |
| `diagnostics/` | 1.5M | Diagnostiche archiviate | Tenere come documentazione o archiviare fuori repo |
| `logs/` | 2.5M | Log e script temporanei storici | Archiviare o eliminare se non servono |
| `.venv/` | 5.5G | Ambiente virtuale locale | Non versionare; eliminabile e ricreabile |
| `ghigliottina_cross_encoder_*.zip` | 3.9G totali | Checkpoint scaricati da Kaggle | Spostare fuori progetto o eliminare se estratti |
| `__pycache__/`, `src/__pycache__/`, `scripts/__pycache__/` | ~344K | Bytecode Python | Eliminare |

## Root del progetto

File principali nella root:

| File | Contenuto | Azione |
| --- | --- | --- |
| `.gitignore` | Regole per ignorare cache/output locali | Tenere e aggiornare se serve |
| `README.md` | Documentazione della pipeline finale, cross-encoder, timeout, descrizioni | Tenere |
| `main.py` | Entrypoint della pipeline stabile: candidate generation, ranking `final_quality_specificity`, evaluation standard | Tenere |
| `requirements.txt` | Dipendenze base progetto | Tenere |
| `requirements-dl.txt` | Dipendenze deep learning / cross-encoder | Tenere |
| `ghigliottina_cross_encoder_finetuned_checkpoint.zip` | Checkpoint v1 Kaggle scaricato, gia estratto in `models/` | Spostare fuori progetto o eliminare se non serve backup locale |
| `ghigliottina_cross_encoder_v2_hardneg_checkpoint.zip` | Checkpoint v2 hard negative scaricato, gia estratto in `models/` | Spostare fuori progetto o eliminare se non serve backup locale |
| `*.zip:Zone.Identifier` | Metadati Windows dei file scaricati | Eliminare |

Directory principali nella root:

```text
.venv/
__pycache__/
checkpoints/
data/
diagnostics/
docs/
experiments/
logs/
models/
notebooks/
results/
Risorse/
scripts/
src/
```

## `.venv/`

Contiene l'ambiente virtuale Python locale:

```text
.venv/bin/
.venv/etc/
.venv/include/
.venv/lib/
.venv/lib64 -> link
.venv/share/
.venv/pyvenv.cfg
```

Ruolo: necessario solo per eseguire il progetto su questa macchina.

Azione: non va versionato. Si puo eliminare per liberare spazio e ricreare con `python -m venv .venv` + install requirements. Occupa circa 5.5G.

## `src/`

Moduli core della pipeline. Questi sono parte del progetto finale.

| File | Ruolo | Azione |
| --- | --- | --- |
| `src/build_external_corpus_index.py` | Builder indici PAISA / external corpus n-gram | Tenere, utile per ricostruire PAISA 500k |
| `src/candidates.py` | Candidate generation simbolica e vocabolari | Tenere |
| `src/corpus_retrieval.py` | Retrieval corpus n-gram interno/esterno | Tenere |
| `src/cross_encoder_reranker.py` | Supporto cross-encoder experimental/opzionale | Tenere se si mantiene ramo cross-encoder |
| `src/evaluate.py` | Metriche solution/ranking | Tenere |
| `src/hint_expansion.py` | Hint expansion pulita | Tenere |
| `src/llm_candidate_generator.py` | LLM candidate generator experimental | Tenere disattivato di default |
| `src/load_data.py` | Caricamento dataset JSONL e split train/validation | Tenere |
| `src/mlm_candidates.py` | Masked LM candidate generation | Tenere |
| `src/normalize.py` | Normalizzazione testo/candidati | Tenere |
| `src/resources.py` | Caricamento risorse lessicali | Tenere |
| `src/scorer_embeddings.py` | Scoring embedding | Tenere |
| `src/scorer_symbolic.py` | Scoring simbolico | Tenere |
| `src/solver.py` | Solver base | Tenere |
| `src/solver_hybrid.py` | Solver ibrido simbolico/embedding finale | Tenere |
| `src/__pycache__/` | Bytecode Python generato | Eliminare |

## `scripts/`

Script finali attivi nella fase corrente:

| File | Contenuto | Azione |
| --- | --- | --- |
| `scripts/export_cross_encoder_test_top200.py` | Esporta Top200 usando pipeline stabile | Tenere |
| `scripts/evaluate_cross_encoder_test_top200.py` | Valuta cross-encoder v2 con fusion fissa 0.70/0.30 | Tenere |
| `scripts/evaluate_final_runtime.py` | Valuta accuracy raw/timeout 60s per ranking stabile e cross-encoder | Tenere |
| `scripts/generate_solution_descriptions.py` | Genera explanation con LLM dopo soluzione gia predetta | Tenere |
| `scripts/evaluate_solution_descriptions.py` | Valuta explanation con ROUGE/BLEU/BERTScore multilingual | Tenere |
| `scripts/train_cross_encoder.py` | Training cross-encoder experimental | Tenere come experimental, non flusso stabile |

Archivi diagnostici:

| Directory/file | Contenuto | Azione |
| --- | --- | --- |
| `scripts/archive_diagnostics/diagnose_cross_encoder_v2_gained_lost.py` | Diagnostica casi guadagnati/persi cross-encoder v2 | Archiviato |
| `scripts/archive_diagnostics/evaluate_cross_encoder_conditional_fusion.py` | Esperimento fusion condizionale scartato | Archiviato |
| `scripts/archive_experiments/build_cross_encoder_dataset.py` | Builder dataset cross-encoder v1 | Archiviato |
| `scripts/archive_experiments/build_cross_encoder_hardneg_v2.py` | Builder hard negatives v2 | Archiviato, utile se si ricostruisce dataset v2 |
| `scripts/archive_experiments/build_cross_encoder_v3_balanced_hardneg.py` | Builder dataset v3 scartato | Archiviato |
| `scripts/archive_experiments/create_kaggle_cross_encoder_zip.sh` | Packaging Kaggle | Archiviato |
| `scripts/archive_experiments/evaluate_cross_encoder_top200.py` | Evaluation Top200 generica usata in sviluppo | Archiviato |
| `scripts/archive_experiments/kaggle_run_cross_encoder.sh` | Comandi training Kaggle | Archiviato |
| `scripts/__pycache__/` | Bytecode Python generato | Eliminare |

## `data/`

Directory dati e cache.

### `data/raw/`

Risorse originali leggere da tenere.

| File/directory | Contenuto | Azione |
| --- | --- | --- |
| `data/raw/dataset/train.json` | Dataset train JSONL, include `desc` | Tenere |
| `data/raw/dataset/test.json` | Dataset test JSONL, usato solo final evaluation | Tenere |
| `data/raw/lexical_resources/demauro.poli` | Risorse De Mauro | Tenere |
| `data/raw/lexical_resources/polirematiche` | Polirematiche | Tenere |
| `data/raw/lexical_resources/proverbi` | Proverbi | Tenere |
| `data/raw/papers/` | Papers/documenti del task | Tenere o archiviare in `docs/` |

### `data/cache/`

Cache generate. Pesano circa 2.1G.

| File/directory | Contenuto | Azione |
| --- | --- | --- |
| `data/cache/corpus_ngram/paisa_500k.sqlite` | Indice PAISA 500k stabile finale | Tenere |
| `data/cache/corpus_ngram/paisa_2M.sqlite` | Indice PAISA 2M sperimentale, non default | Archiviare o eliminare se non serve replicare esperimenti |
| `data/cache/corpus_ngram/paisa_200k.sqlite` | Indice intermedio | Eliminabile se non serve |
| `data/cache/corpus_ngram/paisa_50k*.sqlite` | Indici smoke/esperimenti piccoli | Eliminabili o archiviare |
| `data/cache/corpus_ngram/smoke_ngrams.sqlite` | Cache smoke | Eliminabile |
| `data/cache/embeddings/*.sqlite` | Cache embedding modello `paraphrase-multilingual-mpnet` | Tenere per velocizzare run |
| `data/cache/mlm/*.sqlite` | Cache MLM modello italiano | Tenere per velocizzare run |
| `data/cache/shortlist/best_shortlist_config.json` | Config shortlist scelta su validation | Tenere |
| `data/cache/cross_encoder/*` | Cache/config cross-encoder vecchi | Archiviare se non usati dal flusso finale |
| `data/cache/llm_candidates/*` | Cache LLM experimental | Tenere solo se si vuole riprendere ramo LLM, altrimenti archiviare |

### `data/cross_encoder/`

Dataset cross-encoder v1.

File:

```text
dataset_stats.json
train_groups.jsonl
train_pairs.jsonl
validation_groups.jsonl
validation_pairs.jsonl
validation_top200_full_groups.jsonl
validation_top200_full_stats.json
```

Ruolo: dataset v1 storico. Azione: archiviare se si mantiene solo v2.

### `data/cross_encoder_v2/`

Dataset finale hard negative v2. Da tenere se si vuole riprodurre il cross-encoder finale.

File:

```text
dataset_stats.json
hard_negative_mining_report.csv
hard_negative_mining_summary.json
test_top200_full_groups.jsonl
test_top200_full_stats.json
train_groups.jsonl
train_pairs.jsonl
validation_groups.jsonl
validation_pairs.jsonl
validation_top200_full_groups.jsonl
```

Ruolo: dataset finale per `ghigliottina_v2_hardneg_from_v1`. Azione: tenere.

### `data/cross_encoder_v3/`

Dataset v3 balanced hard negative, esperimento non promosso.

File:

```text
dataset_stats.json
train_groups.jsonl
train_pairs.jsonl
v3_mining_report.csv
v3_mining_summary.json
validation_groups.jsonl
validation_pairs.jsonl
validation_top200_full_groups.jsonl
```

Azione: archiviare o eliminare se non si vuole documentare l'esperimento v3.

### `data/external_corpora/`

File:

```text
paisa.raw.utf8.gz
```

Ruolo: corpus PAISA originale compresso. Serve per ricostruire indici. Azione: tenere se si vuole riproducibilita completa; altrimenti spostare fuori progetto per liberare circa 522M.

### `data/processed/`

Vuota/quasi vuota. Azione: eliminabile se non usata.

## `models/`

Modelli cross-encoder salvati. Peso totale circa 6.4G.

### `models/cross_encoder/ghigliottina_v2_hardneg_from_v1/`

Modello finale opzionale/experimental maturo. Da tenere.

File principali:

```text
README.md
config.json
model.safetensors
tokenizer.json
tokenizer_config.json
training_config.json
training_metrics.json
full_top200_validation_fusion_grid.csv
full_top200_validation_predictions.csv
full_top200_validation_summary.json
test_full_top200_fusion_grid.csv
test_full_top200_predictions.csv
test_full_top200_summary.json
validation_fusion_grid.csv
validation_predictions.csv
validation_rerank_metrics.csv
validation_summary.json
conditional_fusion_grid.csv
conditional_fusion_predictions.csv
conditional_fusion_summary.json
```

Nota: i file `conditional_fusion_*` sono diagnostica scartata; si possono archiviare, ma non sono pericolosi.

### `models/cross_encoder/ghigliottina_v1_kaggle/`

Modello v1 fine-tuned. Non finale.

File principali:

```text
README.md
config.json
model.safetensors
tokenizer.json
tokenizer_config.json
training_config.json
training_metrics.json
full_top200_validation_*.csv/json
validation_*.csv/json
```

Azione: archiviare fuori progetto o eliminare se non serve confronto storico.

### `models/cross_encoder/ghigliottina_v1_smoke/`

Smoke model di prova. Non finale.

Azione: eliminabile se non serve debug.

## `results/`

Output delle run. Peso circa 444M.

File nella root di `results/`:

```text
additional_ranking_features_grid_validation.csv
best_additional_ranking_features_config.json
evidence_ranking_grid_validation.csv
evidence_specificity_grid_validation.csv
evidence_specificity_tight_grid_validation.csv
final_evaluation_runtime_predictions.csv
final_evaluation_runtime_summary.json
ranking_calibration_grid_validation.csv
```

Directory:

```text
run_YYYYMMDD_HHMMSS/
```

Queste sono run storiche. Alcune contengono audit pesanti (`candidate_audit_*`, `source_analysis.csv`, `score_stats.csv`, `errors_*`, `analysis_*`). Le run finali/recenti da considerare piu importanti:

```text
results/run_20260521_025525/
```

Possibile pulizia:

- tenere `final_evaluation_runtime_*`;
- tenere 1-3 run finali documentate;
- spostare tutte le run storiche in archivio zip esterno;
- eliminare grid CSV sperimentali se gia riassunti nel README/docs.

## `diagnostics/`

Diagnostiche archiviate, non necessarie al runtime.

Directory/file:

```text
diagnostics/archive_cross_encoder/
diagnostics/archive_ranking/
```

Contenuti principali:

```text
cross_encoder_v2_gained_lost_analysis.csv
cross_encoder_v2_gained_lost_summary.json
cross_encoder_v2_representatives.md
embedding_gold_vs_pred_*.csv
evidence_ranking_baseline_vs_best_*.csv
evidence_specificity_baseline_vs_best_*.csv
independent_v2_quality_specificity_*.csv/md
new_ranking_features_*.csv
ranking_baseline_vs_soft_e_*.csv
symbolic_evidence_gap_*.csv
```

Ruolo: documentazione delle decisioni sperimentali. Azione: tenere se vuoi tracciabilita; altrimenti comprimere fuori progetto.

## `logs/`

Log e script temporanei di sviluppo.

File principali:

```text
build_paisa_2M.log
inspect_paisa_2M.*
diagnose_*.py
diagnose_*.log
llama-server-*.log
llama-server-*.pid
llm_*.py/log
q5_*.py/log
ranking_grid_*.log
run_llm_subset50*.sh
run_ranking_calibration_grid.sh
validation_paisa_2M*.log
validation_paisa500k_conservative_v1.log
```

Ruolo: storico esperimenti LLM, PAISA 2M, ranking grid, smoke. Non usati dalla pipeline finale.

Azione consigliata: archiviare o eliminare dopo aver salvato le conclusioni importanti in `docs/`.

## `docs/`

Documentazione progetto.

File:

```text
code_cleanup_diagnostic.md
project_directory_inventory.md
```

Azione: tenere. Questo e' il posto giusto per documenti di pulizia, metodologia e report finali.

## `experiments/`

Contiene:

```text
experiments/archive/
```

Ruolo: archivio esperimenti. Attualmente leggero. Azione: tenere come contenitore o eliminare se vuoto.

## `checkpoints/`

Contiene:

```text
checkpoints/model/
```

Sembra vuoto o non usato nel flusso finale. Azione: verificare; se vuoto, eliminabile.

## `notebooks/`

Attualmente vuoto. Azione: eliminabile se non si usano notebook.

## `Risorse/`

Zip originali/supporto:

```text
dataset_ghigliottina.zip
papers.zip
polirematiche_proverbi.zip
```

Ruolo: sorgenti/backup iniziali. Azione: tenere per consegna/riproducibilita oppure spostare in archivio esterno.

## `__pycache__/`

Directory bytecode:

```text
__pycache__/
src/__pycache__/
scripts/__pycache__/
```

Azione: eliminare sempre. Si rigenerano automaticamente.

## Priorita pulizia spazio

1. Spostare/eliminare gli zip checkpoint gia estratti:
   - `ghigliottina_cross_encoder_finetuned_checkpoint.zip` circa 1.7G.
   - `ghigliottina_cross_encoder_v2_hardneg_checkpoint.zip` circa 2.2G.
2. Eliminare `.venv/` solo se sei pronto a ricreare ambiente: circa 5.5G.
3. Eliminare modello smoke/non finale:
   - `models/cross_encoder/ghigliottina_v1_smoke/` circa 2.2G.
4. Archiviare modello v1 non finale:
   - `models/cross_encoder/ghigliottina_v1_kaggle/` circa 2.2G.
5. Tenere modello finale:
   - `models/cross_encoder/ghigliottina_v2_hardneg_from_v1/`.
6. Archiviare run storiche in `results/run_*`: circa 444M.
7. Eliminare cache non finali:
   - `data/cache/corpus_ngram/paisa_2M.sqlite`, `paisa_200k.sqlite`, `paisa_50k*.sqlite`, `smoke_ngrams.sqlite`.
8. Tenere cache finali utili:
   - `data/cache/corpus_ngram/paisa_500k.sqlite`.
   - `data/cache/mlm/*.sqlite`.
   - `data/cache/embeddings/*.sqlite`.
   - `data/cache/shortlist/best_shortlist_config.json`.
9. Archiviare `data/cross_encoder/` v1 e `data/cross_encoder_v3/` se non servono.
10. Eliminare `*.Zone.Identifier` e `__pycache__/`.

## Cosa non eliminare senza backup

Questi file/cartelle servono alla pipeline finale o alla riproducibilita:

```text
main.py
README.md
requirements.txt
requirements-dl.txt
src/
scripts/evaluate_final_runtime.py
scripts/generate_solution_descriptions.py
scripts/evaluate_solution_descriptions.py
scripts/export_cross_encoder_test_top200.py
scripts/evaluate_cross_encoder_test_top200.py
scripts/train_cross_encoder.py
data/raw/dataset/train.json
data/raw/dataset/test.json
data/raw/lexical_resources/
data/cache/corpus_ngram/paisa_500k.sqlite
data/cache/shortlist/best_shortlist_config.json
models/cross_encoder/ghigliottina_v2_hardneg_from_v1/
data/cross_encoder_v2/
```

## Cosa puoi eliminare con rischio basso

```text
__pycache__/
src/__pycache__/
scripts/__pycache__/
*.Zone.Identifier
checkpoints/ se vuota
notebooks/ se vuota
data/processed/ se vuota
models/cross_encoder/ghigliottina_v1_smoke/
logs/ dopo aver archiviato cio che vuoi conservare
```

## Cosa archiviare invece di eliminare subito

```text
results/run_*/
diagnostics/archive_*/
scripts/archive_*/
data/cross_encoder/
data/cross_encoder_v3/
models/cross_encoder/ghigliottina_v1_kaggle/
ghigliottina_cross_encoder_finetuned_checkpoint.zip
ghigliottina_cross_encoder_v2_hardneg_checkpoint.zip
Risorse/*.zip
```

## Pipeline finale in breve

Pipeline stabile:

```text
main.py
src/*
data/raw/*
data/cache/corpus_ngram/paisa_500k.sqlite
data/cache/mlm/*
data/cache/embeddings/*
```

Cross-encoder opzionale finale:

```text
models/cross_encoder/ghigliottina_v2_hardneg_from_v1/
data/cross_encoder_v2/
scripts/export_cross_encoder_test_top200.py
scripts/evaluate_cross_encoder_test_top200.py
```

Task-compliance finale:

```text
scripts/evaluate_final_runtime.py
scripts/generate_solution_descriptions.py
scripts/evaluate_solution_descriptions.py
```
