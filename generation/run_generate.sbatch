#!/bin/bash
#SBATCH --partition=gpu-cluster
#SBATCH --account=scads
#SBATCH --nodes=1                # device_map="auto" only sees GPUs on its own node
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --job-name=ifeval-gen
#SBATCH --output=%x-%j.out
#
# Generate IFEval responses for one model, then score them.
# Use submit.sh rather than calling this directly: it fills in the pinned
# commit and the GPU count for each model size.
#
# Required env: MODEL, REVISION, OUT_DIR. Optional: GEN_ARGS (extra flags
# for generate.py), IFEVAL_ROOT, IFEVAL_ENV, HF_HUB_CACHE.
set -euo pipefail

IFEVAL_ROOT=${IFEVAL_ROOT:-/ist-flash/users/krongk_intern/ifeval}
IFEVAL_ENV=${IFEVAL_ENV:-$IFEVAL_ROOT/env}
export HF_HUB_CACHE=${HF_HUB_CACHE:-/ist-flash/users/krongk_intern/ifeval_models/hf_cache}
export HF_HUB_OFFLINE=1          # weights must already be in the cache at REVISION
export TOKENIZERS_PARALLELISM=false
# Thinking runs (8192 new tokens) OOM'd at batch 16 with ~12 GB reserved but
# unallocated, i.e. fragmentation. This changes allocation only, not numerics.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# nltk >= 3.10 refuses data dirs with a world-writable ancestor (/ist-flash is
# 777) and $HOME is over quota, so the punkt data lives on /ist-nas.
export NLTK_DATA=${NLTK_DATA:-/ist-nas/users/krongk_intern/nltk_data}

PY=$IFEVAL_ENV/bin/python
cd "$IFEVAL_ROOT"
mkdir -p "$OUT_DIR"

echo "host=$(hostname) job=${SLURM_JOB_ID:-none} model=$MODEL revision=$REVISION"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
cp instruction_following_eval/generation/SOURCE_VERSION.txt "$OUT_DIR/" 2>/dev/null || true
$PY -m pip freeze > "$OUT_DIR/pip_freeze.txt"

# shellcheck disable=SC2086
$PY instruction_following_eval/generation/generate.py \
  --model "$MODEL" --revision "$REVISION" \
  --input_data instruction_following_eval/data/input_data.jsonl \
  --output_dir "$OUT_DIR" ${GEN_ARGS:-}

$PY -m instruction_following_eval.evaluation_main \
  --input_data "$OUT_DIR/input_data_used.jsonl" \
  --input_response_data "$OUT_DIR/responses.jsonl" \
  --output_dir "$OUT_DIR" 2>&1 | tee "$OUT_DIR/score.log" | grep -E "level|Accuracy Scores"
