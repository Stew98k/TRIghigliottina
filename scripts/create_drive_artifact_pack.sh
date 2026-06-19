#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/dist/TRIghigliottina_artifacts.tar.gz}"

cd "$ROOT"
mkdir -p "$(dirname "$OUT")"

echo "[artifact-pack] output: $OUT"
echo "[artifact-pack] checking expected paths..."

paths=(
  "models/cross_encoder/ghigliottina_v2_hardneg_from_v1"
  "data/cache/corpus_ngram/paisa_500k.sqlite"
  "data/corpus_indices/corpus_evidence.sqlite"
  "data/cross_encoder_v2/test_top200_full_groups.jsonl"
  "data/cross_encoder_v2/validation_top200_full_groups.jsonl"
  "cache/cross_encoder_scores.sqlite"
  "cache/matrix_pair_scores.sqlite"
  "cache/graph_activation.sqlite"
  "cache/qwen_rag_explanations_test_trifusion_fresh.json"
)

existing=()
for path in "${paths[@]}"; do
  if [[ -e "$path" ]]; then
    existing+=("$path")
    echo "  OK      $path"
  else
    echo "  missing $path"
  fi
done

if [[ "${#existing[@]}" -eq 0 ]]; then
  echo "[artifact-pack] no artifacts found; aborting" >&2
  exit 1
fi

tar -czf "$OUT" "${existing[@]}"
ls -lh "$OUT"

echo "[artifact-pack] done"

