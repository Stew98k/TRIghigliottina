# TRIghigliottina - Drive Artifacts

The following files and directories are intentionally not stored in Git because
they are too large or are generated caches. They should be uploaded to Drive or
another external storage location if full reproduction of the final pipeline is
required.

## Required for Full Tri-fusion Reproduction

Cross-encoder model:

- `models/cross_encoder/ghigliottina_v2_hardneg_from_v1/`

Corpus and evidence indices:

- `data/cache/corpus_ngram/paisa_500k.sqlite`
- `data/corpus_indices/corpus_evidence.sqlite`
- `data/lexical_resources/lexical_resources.sqlite` if not committed

Cross-encoder and tri-fusion candidate groups:

- `data/cross_encoder_v2/test_top200_full_groups.jsonl`
- `data/cross_encoder_v2/validation_top200_full_groups.jsonl`

Raw reference papers and bundled task material:

- `data/raw/papers/`

Runtime caches useful for faster reproduction:

- `cache/cross_encoder_scores.sqlite`
- `cache/matrix_pair_scores.sqlite`
- `cache/graph_activation.sqlite`
- `data/cache/cross_encoder/cross_encoder_scores.sqlite`

Optional Qwen explanation caches:

- `cache/qwen_rag_explanations_test_trifusion_fresh.json`
- other `cache/qwen_rag_*.json` files if exact cached explanation reuse is desired

Optional Qwen model for regenerating explanations:

- local GGUF model used by the Qwen server, for example
  `Qwen3.5-4B-Q5_K_M.gguf`
- alternatively, provide instructions for starting an OpenAI-compatible local
  server at `http://127.0.0.1:8080/v1/chat/completions`

## Optional / Not Required for Basic Evaluation

Large corpora:

- `data/corpora/wiki_it/`
- `data/external_corpora/`
- `data/cache/mlm/`
- `data/cache/embeddings/`

Release packs:

- `dist/GHIGLIOTTINA_1_CLEAN_FINAL_PACK.tar.gz`

Raw bundled resources:

- `Risorse/`

## Suggested Drive Layout

```text
TRIghigliottina_artifacts/
  models/
    cross_encoder/
      ghigliottina_v2_hardneg_from_v1/
  data/
    cache/
      corpus_ngram/
        paisa_500k.sqlite
      cross_encoder/
        cross_encoder_scores.sqlite
    corpus_indices/
      corpus_evidence.sqlite
    cross_encoder_v2/
      test_top200_full_groups.jsonl
      validation_top200_full_groups.jsonl
  cache/
    cross_encoder_scores.sqlite
    matrix_pair_scores.sqlite
    graph_activation.sqlite
    qwen_rag_explanations_test_trifusion_fresh.json
```

After downloading the artifact pack, copy its contents into the repository root
so that the relative paths match the project structure.
