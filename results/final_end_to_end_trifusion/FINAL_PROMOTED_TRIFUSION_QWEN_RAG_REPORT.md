# GHIGLIOTTINA 1 - Promoted tri-fusion + Qwen RAG end-to-end report

Status: promoted best pipeline after exploratory test check.

## Pipeline

```text
candidate generation
-> stable ranking final_quality_specificity
-> cross-encoder v2 fusion alpha=0.70 beta=0.30
-> matrix evidence bonus gamma_matrix=0.17
-> graph activation bonus gamma_graph=0.06
-> tri-fusion Top1 prediction
-> evidence retrieval for predicted solution
-> Qwen RAG explanation
```

The Qwen component generates only the textual explanation. It does not choose, replace, or rerank the predicted solution.

## Tri-fusion configuration

```text
base ranking: final_quality_specificity
cross-encoder model: models/cross_encoder/ghigliottina_v2_hardneg_from_v1
cross-encoder fusion: alpha=0.70, beta=0.30
matrix_top_k: 150
gamma_matrix: 0.17
gamma_graph: 0.06
max_depth: 1
bonus_mode: linear
suppress_function_candidate_bonus: true
```

## Test prediction results

| Method | Top1 | Top5 | Top10 | MRR@10 | R@50 | R@100 | R@200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| stable ranking historical baseline | 0.300 | 0.420 | 0.490 | 0.3520 | - | - | - |
| cross-encoder fusion baseline | 0.300 | 0.470 | 0.490 | 0.3707 | 0.630 | 0.690 | 0.730 |
| promoted tri-fusion | 0.330 | 0.510 | 0.570 | 0.4151 | 0.700 | 0.720 | 0.730 |

Tri-fusion vs cross-encoder fusion:

```text
Top1:  +0.030
Top5:  +0.040
Top10: +0.080
MRR:   +0.0445
R@50:  +0.070
R@100: +0.030
R@200: +0.000
```

Events:

```text
Top1 gained: 4
Top1 lost: 1
gold entered Top10: 8
gold exited Top10: 0
```

## End-to-end runtime with explanation

The measured runtime includes:

```text
stable candidate/ranking runtime + averaged tri-fusion reranking runtime + Qwen RAG explanation runtime
```

The tri-fusion reranking runtime is averaged from the batched tri-fusion run.

```text
examples: 100
official_solved_with_explanation: 33
official_accuracy_with_explanation: 0.330
timeouts_60s_with_explanation: 0
avg_stable_runtime_seconds: 0.4603
avg_tri_fusion_rerank_seconds: 2.8534
avg_qwen_rag_explanation_seconds: 3.9156
avg_total_runtime_with_explanation_seconds: 7.2293
```

All test examples remain below the 60-second task limit.

## Explanation metrics

Qwen RAG:

```text
llm_generated: 100/100
avg_generated_description_tokens: 58.22
avg_covered_hints: 2.34
```

Text generation metrics:

```text
BLEU:    0.02757
ROUGE-1: 0.21204
ROUGE-2: 0.02543
ROUGE-L: 0.12606
BERTScore Precision: 0.64560
BERTScore Recall:    0.63782
BERTScore F1:        0.64159
```

BERTScore was computed with `bert-base-multilingual-cased`.

## Output files

```text
results/final_end_to_end_trifusion/final_evaluation_runtime_predictions.csv
results/final_end_to_end_trifusion/final_evaluation_runtime_summary.json
results/final_end_to_end_trifusion/generated_explanations_test_qwen_rag_fresh.csv
results/final_end_to_end_trifusion/generated_explanations_test_qwen_rag_fresh.jsonl
results/final_end_to_end_trifusion/generated_explanations_test_qwen_rag_fresh_summary.json
results/final_end_to_end_trifusion/qwen_rag_description_eval_fresh/description_evaluation_summary.json
results/final_end_to_end_trifusion/qwen_rag_description_eval_fresh/description_evaluation_per_example.csv
results/final_end_to_end_trifusion/qwen_rag_description_eval_fresh_bertscore/description_evaluation_summary.json
results/final_end_to_end_trifusion/qwen_rag_description_eval_fresh_bertscore/description_evaluation_per_example.csv
```

## Methodological note

The original frozen baseline remains useful as a clean comparison point. Tri-fusion was initially treated as validation-best experimental. After applying the frozen validation-best parameters to the complete test Top200 set, it improved all main ranking metrics and is now the best promoted pipeline candidate.

In the final report, describe the chronology clearly:

```text
1. stable baseline: robust original system;
2. cross-encoder fusion: improves Top5/MRR;
3. tri-fusion: validation-selected reranking configuration, later evaluated on test and promoted as best final pipeline.
```
