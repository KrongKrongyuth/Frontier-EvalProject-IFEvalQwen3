"""Summarize IFEval runs produced by submit.sh.

  python summarize_runs.py [RUNS_DIR] [RUN_NAME]

Prints the four IFEval metrics, truncation / empty-response counts, mean
generated tokens, GPU-hours and the loaded commit per model size, then a
per-instruction-type strict accuracy table.
"""

import collections
import json
import os
import sys

SIZES = ["0.6B", "1.7B", "4B", "8B", "14B", "32B"]


def main():
  runs = sys.argv[1] if len(sys.argv) > 1 else "/ist-flash/users/krongk_intern/ifeval/runs"
  name = sys.argv[2] if len(sys.argv) > 2 else "greedy_r1"
  sizes = [s for s in SIZES if os.path.exists(f"{runs}/Qwen3-{s}/{name}/run_config.json")]

  print(f"{'size':5} {'P-strict':>8} {'I-strict':>8} {'P-loose':>8} {'I-loose':>8} "
        f"{'trunc':>5} {'empty':>5} {'meanTok':>7} {'GPU-h':>6} {'GPUs':>4} commit")
  per_type = {}
  for s in sizes:
    d = f"{runs}/Qwen3-{s}/{name}"
    metrics = {}
    for mode in ("strict", "loose"):
      with open(f"{d}/eval_results_{mode}.jsonl") as f:
        rows = [json.loads(line) for line in f]
      prompt = sum(r["follow_all_instructions"] for r in rows) / len(rows)
      inst = (sum(sum(r["follow_instruction_list"]) for r in rows)
              / sum(len(r["follow_instruction_list"]) for r in rows))
      metrics[mode] = (prompt, inst)
      if mode == "strict":
        counts = collections.defaultdict(lambda: [0, 0])
        for r in rows:
          for i, ok in zip(r["instruction_id_list"], r["follow_instruction_list"]):
            counts[i][0] += ok
            counts[i][1] += 1
        per_type[s] = counts
    with open(f"{d}/run_config.json") as f:
      cfg = json.load(f)
    sm = cfg["summary"]
    gpu_h = sum(x["gpu_hours"] for x in cfg["sessions"])
    commit = (cfg.get("resolved_commit") or "?")[:8]
    print(f"{s:5} {metrics['strict'][0]:8.1%} {metrics['strict'][1]:8.1%} "
          f"{metrics['loose'][0]:8.1%} {metrics['loose'][1]:8.1%} "
          f"{sm['truncated_at_max_new_tokens']:5} {sm['empty_response']:5} "
          f"{sm['mean_new_tokens']:7} {gpu_h:6.2f} {cfg['sessions'][-1]['num_gpus']:4} {commit}")

  print("\nper-instruction-type strict accuracy:")
  print(f"{'instruction':48} {'n':>3} " + " ".join(f"{s:>5}" for s in sizes))
  for i in sorted(per_type[sizes[0]]):
    n = per_type[sizes[0]][i][1]
    print(f"{i:48} {n:3} " + " ".join(f"{per_type[s][i][0] / n:5.0%}" for s in sizes))


if __name__ == "__main__":
  main()
