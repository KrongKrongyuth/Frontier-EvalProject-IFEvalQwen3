#!/bin/bash
# Submit one IFEval generation + scoring job for a Qwen3 size.
#
#   ./submit.sh SIZE RUN_NAME [extra generate.py flags...]
#   ./submit.sh 0.6B smoke --limit 20
#   ./submit.sh 8B   greedy_r1
#   ./submit.sh 4B   thinking --enable_thinking --max_new_tokens 8192
#
# Results go to $IFEVAL_ROOT/runs/Qwen3-SIZE/RUN_NAME/.
set -euo pipefail
cd "$(dirname "$0")"

SIZE=${1:?size, e.g. 0.6B}
RUN=${2:?run name}
shift 2

# size  commit (pinned)                            GPUs  batch
TABLE="
0.6B  c1899de289a04d12100db370d81485cdf75e47ca  1  32
1.7B  70d244cc86ccca08cf5af4e1e306ecf908b1ad5e  1  32
4B    1cfa9a7208912126459214e8b04321603b3df60c  1  16
8B    b968826d9c46dd6066d109eabc6255188de91218  1  16
14B   40c069824f4251a91eefaf281ebe4c544efd3e18  2  8
32B   9216db5781bf21249d130ec9da846c4624c16137  4  8
"
read -r _ REVISION GPUS BATCH <<<"$(echo "$TABLE" | awk -v s="$SIZE" '$1==s')" || true
[ -n "${REVISION:-}" ] || { echo "unknown size $SIZE"; exit 1; }

IFEVAL_ROOT=${IFEVAL_ROOT:-/ist-flash/users/krongk_intern/ifeval}
OUT_DIR=$IFEVAL_ROOT/runs/Qwen3-$SIZE/$RUN
mkdir -p "$OUT_DIR"

# --batch_size given later on the command line overrides the table value.
GEN_ARGS="--batch_size $BATCH $*"

# Optional: DEPENDENCY=afterany:<jobid> ./submit.sh ...  (SBATCH_DEPENDENCY is
# not honoured by this cluster's sbatch, so pass it as a flag.)
DEP_ARGS=()
[ -n "${DEPENDENCY:-}" ] && DEP_ARGS=(--dependency="$DEPENDENCY")

sbatch ${DEP_ARGS[@]+"${DEP_ARGS[@]}"} --gpus="$GPUS" --job-name="ifeval-$SIZE-$RUN" --output="$OUT_DIR/slurm-%j.out" \
  --export=ALL,MODEL="Qwen/Qwen3-$SIZE",REVISION="$REVISION",OUT_DIR="$OUT_DIR",GEN_ARGS="$GEN_ARGS",IFEVAL_ROOT="$IFEVAL_ROOT" \
  run_generate.sbatch
echo "output: $OUT_DIR"
