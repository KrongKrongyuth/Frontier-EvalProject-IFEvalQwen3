"""Summarize repeated IFEval scorer runs: min/max of the four metrics and
items whose verdict changes between runs.

Usage (from anywhere):
  python3 summarize.py [RESULTS_DIR]
RESULTS_DIR defaults to this file's directory and must contain
`original/`, `fixed/` and `seeded/` run folders with eval_results_{strict,loose}.jsonl.
"""

import glob
import json
import os
import sys


def load(path):
  with open(path) as f:
    return [json.loads(line) for line in f]


def summarize(root, tag, mode):
  runs = [load(p) for p in sorted(
      glob.glob(os.path.join(root, tag, "run*", f"eval_results_{mode}.jsonl")))]
  prompt = [sum(x["follow_all_instructions"] for x in r) / len(r) for r in runs]
  inst = [
      sum(sum(x["follow_instruction_list"]) for x in r)
      / sum(len(x["follow_instruction_list"]) for x in r)
      for r in runs
  ]
  flips = []
  for rows in zip(*runs):
    if len({tuple(x["follow_instruction_list"]) for x in rows}) > 1:
      ids = rows[0]["instruction_id_list"]
      flips.append([
          ids[k] for k in range(len(ids))
          if len({x["follow_instruction_list"][k] for x in rows}) > 1
      ])
  print(f"{mode:6} {tag:8} n={len(runs):2} | "
        f"prompt-level {min(prompt):.4%} - {max(prompt):.4%} | "
        f"instruction-level {min(inst):.4%} - {max(inst):.4%} | "
        f"items with changing verdicts: {len(flips)} {flips}")


def main():
  root = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(
      os.path.abspath(__file__))
  for mode in ("strict", "loose"):
    for tag in ("original", "fixed", "seeded"):
      summarize(root, tag, mode)


if __name__ == "__main__":
  main()
