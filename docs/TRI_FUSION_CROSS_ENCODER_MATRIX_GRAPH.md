# Tri-fusion: cross-encoder + matrix evidence + graph activation

## Purpose

Tri-fusion is a final reranking layer. It does not generate new candidates. It takes the Top200 candidate list already produced by GHIGLIOTTINA 1 and reorders it using three complementary signals:

```text
stable ranking score
cross-encoder score
matrix evidence score
graph activation score
```

## Step 1 - Stable ranking

The stable baseline ranks candidates with:

```text
ranking_mode = final_quality_specificity
quality_weight = 0.05
genericity_weight = 0.05
```

This is the original robust baseline.

## Step 2 - Cross-encoder fusion

The cross-encoder v2 scores each pair:

```text
Indizi: h1; h2; h3; h4; h5
Candidato: c
```

The score is fused conservatively with the stable score:

```text
fusion_score = 0.70 * stable_score_norm + 0.30 * cross_encoder_score_norm
```

Cross-only is not used because it is too noisy.

## Step 3 - Matrix evidence

Matrix evidence builds hint-candidate pair scores for the TopK candidates.

Conceptually:

```text
5 hints x candidate
```

For each pair it checks corpus/pattern evidence such as:

```text
hint + candidate
candidate + hint
hint di candidate
candidate di hint
```

Then candidate-level evidence is aggregated into `matrix_activation_score`.

Final promoted config:

```text
matrix_top_k = 150
gamma_matrix = 0.17
```

## Step 4 - Graph activation

Graph activation uses lexical/corpus links to estimate whether a candidate is connected to multiple hints.

Final promoted config:

```text
gamma_graph = 0.06
max_depth = 1
```

With `max_depth=1`, only direct graph activation is used. Two-hop paths are not part of the promoted final config.

## Step 5 - Tri-fusion score

The final score is:

```text
tri_fusion_score =
    fusion_score
    + 0.17 * matrix_activation_norm
    + 0.06 * graph_activation_norm
```

Function/generic candidates are protected against undesired bonuses:

```text
suppress_function_candidate_bonus = true
```

## Final promoted metrics

On the complete test Top200 groups:

| Method | Top1 | Top5 | Top10 | MRR@10 | R@200 |
|---|---:|---:|---:|---:|---:|
| cross-encoder fusion | 0.300 | 0.470 | 0.490 | 0.3707 | 0.730 |
| tri-fusion | 0.330 | 0.510 | 0.570 | 0.4151 | 0.730 |

Events:

```text
Top1 gained: 4
Top1 lost: 1
gold entered Top10: 8
gold exited Top10: 0
```

## Methodological note

Tri-fusion was originally selected on validation. It was later applied to the complete test Top200 set with frozen parameters and improved the main ranking metrics. The report should preserve the chronology:

```text
stable baseline -> optional cross-encoder -> promoted tri-fusion
```

The stable baseline remains useful as a clean comparison point.
