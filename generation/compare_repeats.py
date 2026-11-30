"""Compare repeated runs of one configuration (e.g. greedy_r1..r3).

  python compare_repeats.py [RUNS_DIR] [RUN_PREFIX]

Per model size: how many items produced byte-identical outputs across all
repeats, how many items changed their strict verdict, and the min-max range of
the four IFEval metrics.
"""

import glob
import json
import os
import sys

SIZES = ["0.6B", "1.7B", "4B", "8B", "14B", "32B"]


def load(path):
  with open(path) as f:
    return [json.loads(line) for line in f if line.strip()]


def metrics(rows):
  prompt = sum(r["follow_all_instructions"] for r in rows) / len(rows)
  inst = (sum(sum(r["follow_instruction_list"]) for r in rows)
          / sum(len(r["follow_instruction_list"]) for r in rows))
  return prompt, inst


def main():
  runs = sys.argv[1] if len(sys.argv) > 1 else "/ist-flash/users/krongk_intern/ifeval/runs"
  prefix = sys.argv[2] if len(sys.argv) > 2 else "greedy_r"
  print(f"{'size':5} {'n':>2} {'identical':>9} {'verdict-flips':>13}   "
        f"{'P-strict':>15} {'I-strict':>15} {'P-loose':>15} {'I-loose':>15}")
  for s in SIZES:
    dirs = sorted(d for d in glob.glob(f"{runs}/Qwen3-{s}/{prefix}*")
                  if os.path.exists(f"{d}/eval_results_loose.jsonl"))
    if len(dirs) < 2:
      continue
    gens = [{g["key"]: g["raw_output"] for g in load(f"{d}/generations.jsonl")} for d in dirs]
    keys = gens[0].keys()
    identical = sum(len({g[k] for g in gens}) == 1 for k in keys)
    cols = []
    for mode in ("strict", "loose"):
      res = [load(f"{d}/eval_results_{mode}.jsonl") for d in dirs]
      ms = [metrics(r) for r in res]
      for j in (0, 1):
        vals = [m[j] for m in ms]
        cols.append(f"{min(vals):6.1%}-{max(vals):6.1%}")
      if mode == "strict":
        flips = sum(len({tuple(r[i]["follow_instruction_list"]) for r in res}) > 1
                    for i in range(len(res[0])))
    print(f"{s:5} {len(dirs):2} {identical:5}/{len(keys):3} {flips:13}   " + " ".join(f"{c:>15}" for c in cols))
    print("      runs: " + ", ".join(os.path.basename(d) for d in dirs))


if __name__ == "__main__":
  main()
