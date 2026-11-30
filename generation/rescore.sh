#!/bin/bash
# Re-score finished runs with the current scorer, without regenerating.
#
#   ./rescore.sh RUN_DIR [RUN_DIR...]
#   ./rescore.sh /ist-flash/users/krongk_intern/ifeval/runs/Qwen3-*/greedy_r*
#
# Existing eval_results_*.jsonl and score.log are moved to
# RUN_DIR/superseded_scores/<sha256 of the instructions.py that is replacing
# them, first 12 chars>/ before re-scoring, and SCORER_VERSION.txt records the
# sha256 of every scorer file used. Runs without responses.jsonl are skipped.
set -euo pipefail

IFEVAL_ROOT=${IFEVAL_ROOT:-/ist-flash/users/krongk_intern/ifeval}
PY=${IFEVAL_ENV:-$IFEVAL_ROOT/env}/bin/python
export NLTK_DATA=${NLTK_DATA:-/ist-nas/users/krongk_intern/nltk_data}
SRC=$IFEVAL_ROOT/instruction_following_eval
SCORER_FILES="evaluation_lib.py evaluation_main.py instructions.py instructions_registry.py instructions_util.py"
NEW_SHA=$(sha256sum "$SRC/instructions.py" | cut -c1-12)

for d in "$@"; do
  d=${d%/}
  [ -f "$d/responses.jsonl" ] || { echo "skip (no responses.jsonl): $d"; continue; }
  if [ -f "$d/eval_results_strict.jsonl" ]; then
    old=$d/superseded_scores/before_$NEW_SHA
    mkdir -p "$old"
    mv "$d"/eval_results_*.jsonl "$old"/
    [ -f "$d/score.log" ] && mv "$d/score.log" "$old"/
    [ -f "$d/SCORER_VERSION.txt" ] && mv "$d/SCORER_VERSION.txt" "$old"/
  fi
  (cd "$IFEVAL_ROOT" && $PY -m instruction_following_eval.evaluation_main \
      --input_data "$d/input_data_used.jsonl" \
      --input_response_data "$d/responses.jsonl" \
      --output_dir "$d" > "$d/score.log" 2>&1)
  { echo "scored: $(date -Iseconds) on $(hostname)"
    (cd "$SRC" && sha256sum $SCORER_FILES); } > "$d/SCORER_VERSION.txt"
  echo "$d: $(grep -A2 'strict.jsonl Accuracy' "$d/score.log" | grep -o '[0-9.]*$' | tr '\n' ' ')"
done
