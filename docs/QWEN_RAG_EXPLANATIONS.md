# Qwen RAG explanations - GHIGLIOTTINA 1

Questa fase serve a migliorare la descrizione della risposta senza cambiare la soluzione predetta.

## Idea

La pipeline stabile sceglie una soluzione. La fase spiegazioni recupera evidenze per ogni coppia:

```text
indizio -> soluzione predetta
```

Poi ci sono due generatori:

- `template`: default deterministico, veloce, senza LLM;
- `qwen_rag`: Qwen riceve indizi, soluzione predetta ed evidenze recuperate, poi riscrive una spiegazione piu' naturale.

Qwen non decide la soluzione e non reranka i candidati. Deve solo verbalizzare evidenze gia' recuperate.

## Regole metodologiche

- Non usare test per scegliere prompt, temperatura o template.
- Scegliere eventuali parametri solo su validation.
- Tenere `template` come default riproducibile.
- Usare `qwen_rag` come ramo opzionale.
- Se Qwen non risponde, lo script torna automaticamente al template.
- Il runtime ufficiale e' ranking + spiegazione; oltre 60 secondi l'esempio e' unsolved.

## Comando template

```bash
python3 scripts/generate_solution_explanations.py \
  --predictions results/final_evaluation_runtime_predictions.csv \
  --split test \
  --method stable_ranking \
  --generator template \
  --output-csv results/final_explanations/generated_explanations_test_stable.csv \
  --output-jsonl results/final_explanations/generated_explanations_test_stable.jsonl \
  --summary-output results/final_explanations/generated_explanations_test_stable_summary.json
```

## Comando Qwen RAG validation

Prima avviare un server OpenAI-compatible, per esempio su:

```text
http://127.0.0.1:8080/v1/chat/completions
```

Poi:

```bash
python3 scripts/generate_solution_explanations.py \
  --predictions results/final_evaluation_runtime_predictions_validation.csv \
  --split validation \
  --method stable_ranking \
  --generator qwen_rag \
  --llm-endpoint http://127.0.0.1:8080/v1/chat/completions \
  --llm-model Qwen3.5-4B \
  --llm-cache cache/qwen_rag_explanations_validation.json \
  --output-csv results/final_explanations/generated_explanations_validation_qwen_rag.csv \
  --output-jsonl results/final_explanations/generated_explanations_validation_qwen_rag.jsonl \
  --summary-output results/final_explanations/generated_explanations_validation_qwen_rag_summary.json
```

## Valutazione

```bash
python3 scripts/evaluate_solution_explanations.py \
  --generated results/final_explanations/generated_explanations_validation_qwen_rag.csv \
  --output-dir results/final_explanations/qwen_rag_validation \
  --skip-bertscore
```

Per il report finale, calcolare anche BERTScore con `bert-base-multilingual-cased`.

## Decisione

Promuovere `qwen_rag` solo se su validation migliora ROUGE/BLEU/BERTScore e resta sotto i 60 secondi medi/per esempio. In caso contrario mantenere il template.
