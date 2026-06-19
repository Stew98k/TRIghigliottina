# Evidence-grounded explanation generation

Modalita aggiunta a:

```text
scripts/generate_solution_descriptions.py
```

Nome modalita:

```text
evidence_grounded_explanation
```

## Scopo

Generare spiegazioni piu fedeli per il gioco della Ghigliottina usando solo evidenze linguistiche reali tra indizi e soluzione gia predetta.

L'LLM non sceglie la soluzione e non modifica ranking, candidate generation, cross-encoder o pesi.

## Evidenze usate

Prima della chiamata LLM lo script ricalcola in sola lettura le evidenze prodotte dalla pipeline stabile per la soluzione predetta.

Sono considerate affidabili le evidenze da:

```text
pattern_resource
demauro
demauro_poli
polirematiche
proverbi
corpus_ngram
external_corpus_ngram
train_desc_phrase
```

Sono escluse come ground truth esplicita le evidenze deboli o generative, per esempio MLM puro o LLM candidate.

## Prompt

Il prompt passa al modello:

- indizi;
- soluzione predetta;
- lista strutturata `hint -> evidence -> type -> score`;
- indizi senza evidenza.

Regole principali:

- usare solo evidenze verificate;
- non inventare collegamenti;
- non citare fatti storici/culturali non presenti nelle evidenze;
- non parlare della ghigliottina come strumento fisico;
- non spiegare indizi senza evidenza.

## Fallback template-based

Se il server LLM non e disponibile, o se le evidenze sono insufficienti, lo script produce comunque una descrizione deterministica prudente.

Esempio:

```text
Le evidenze disponibili collegano la soluzione "presa" solo ad alcuni indizi:
aria: presa d'aria; dare: dare presa.
Per gli altri indizi non ci sono evidenze verificate sufficienti.
```

## Nuove colonne output

```text
generated_description_old
generated_description_grounded
template_description
evidence_count
covered_hints_count
covered_hints
missing_hints
explanation_mode
explanation_evidence_json
llm_used_for_explanation
```

La colonna `generated_description` resta presente per compatibilita e contiene la descrizione grounded quando questa modalita e attiva.

## Comando validation

```bash
.venv/bin/python scripts/generate_solution_descriptions.py \
  --predictions results/final_evaluation_runtime_predictions_validation_cross_encoder.csv \
  --split validation \
  --method cross_encoder_fusion_070_030 \
  --llm-endpoint http://localhost:8080/v1/chat/completions \
  --llm-model Qwen3.5-4B-Q5_K_M.gguf \
  --explanation-mode evidence_grounded_explanation \
  --old-descriptions results/generated_descriptions_validation_cross_encoder.csv \
  --output-prefix generated_descriptions_validation_cross_encoder_grounded
```

## Policy finale consigliata

Per ottenere una colonna finale piu affidabile usare:

```text
--explanation-output-policy template_preferred
```

Questa policy mantiene per confronto:

```text
generated_description_old
generated_description_grounded
template_description
```

e aggiunge:

```text
final_description
final_description_source
grounded_llm_rejected
grounded_llm_rejection_reason
```

Il testo LLM viene scartato se:

- contiene riferimenti alla ghigliottina fisica/storica;
- menziona indizi senza evidenza come se fossero spiegati;
- dichiara di coprire tutti o cinque gli indizi quando la copertura e parziale;
- introduce troppi concetti non presenti nelle evidenze.

Comando full validation finale:

```bash
.venv/bin/python scripts/generate_solution_descriptions.py \
  --predictions results/final_evaluation_runtime_predictions_validation_cross_encoder.csv \
  --split validation \
  --method cross_encoder_fusion_070_030 \
  --llm-endpoint http://localhost:8080/v1/chat/completions \
  --llm-model Qwen3.5-4B-Q5_K_M.gguf \
  --explanation-mode evidence_grounded_explanation \
  --explanation-output-policy template_preferred \
  --old-descriptions results/generated_descriptions_validation_cross_encoder.csv \
  --output-prefix generated_descriptions_validation_cross_encoder_grounded_final
```

## Smoke test

```bash
.venv/bin/python scripts/generate_solution_descriptions.py \
  --predictions results/final_evaluation_runtime_predictions_validation_cross_encoder.csv \
  --split validation \
  --method cross_encoder_fusion_070_030 \
  --llm-endpoint http://localhost:8080/v1/chat/completions \
  --llm-model Qwen3.5-4B-Q5_K_M.gguf \
  --explanation-mode evidence_grounded_explanation \
  --old-descriptions results/generated_descriptions_validation_cross_encoder.csv \
  --output-prefix generated_descriptions_validation_cross_encoder_grounded_smoke10 \
  --limit 10
```
