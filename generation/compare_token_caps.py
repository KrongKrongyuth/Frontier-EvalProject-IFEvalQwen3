"""Thinking-mode accuracy at different max_new_tokens caps, per Qwen3 size.

  python compare_token_caps.py [RUNS_DIR] [OUT_PREFIX]

Runs compared at each size (all greedy, same batches):
  plain    greedy_r1                     (thinking off, cap 2048)
  2048     thinking_greedy_r1_cap2048_sim (simulate_token_caps.py)
  4096     thinking_greedy_r1_cap4096_sim
  8192     thinking_greedy_r1             (the real run)

Reports the four IFEval metrics, how many responses are empty (generation
stopped inside <think>), and paired t-tests on prompt-level strict against the
8192 run and against plain. The p-values are descriptive: this is an
exploratory follow-up, with no multiplicity correction.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paired_tests import METRICS, SIZES, load_run, paired_t  # noqa: E402

RUNS = [("plain", "greedy_r1"), ("2048", "thinking_greedy_r1_cap2048_sim"),
        ("4096", "thinking_greedy_r1_cap4096_sim"), ("8192", "thinking_greedy_r1")]


def acc(run, mode, level):
  rows = run[mode]
  if level == "prompt":
    return 100 * sum(r["follow_all_instructions"] for r in rows) / len(rows)
  return 100 * (sum(sum(r["follow_instruction_list"]) for r in rows) /
                sum(len(r["follow_instruction_list"]) for r in rows))


def ps(run):
  return [int(r["follow_all_instructions"]) for r in run["strict"]]


def main():
  runs_dir = sys.argv[1] if len(sys.argv) > 1 else "/ist-flash/users/krongk_intern/ifeval/runs"
  out_prefix = sys.argv[2] if len(sys.argv) > 2 else "token_caps"
  lines = ["| size | run | P-strict | I-strict | P-loose | I-loose | empty | "
           "Δ vs 8192 (p) | Δ vs plain (p) |", "|---|---|---|---|---|---|---|---|---|"]
  out = []
  for size in SIZES:
    if not all(os.path.exists(os.path.join(runs_dir, f"Qwen3-{size}", r, "eval_results_strict.jsonl"))
               for _, r in RUNS):
      continue
    loaded = {name: load_run(runs_dir, size, r) for name, r in RUNS}
    for name, r in RUNS:
      run = loaded[name]
      empty = sum(not x["response"].strip() for x in run["strict"])
      row = {"size": size, "run": name, "empty": empty}
      row.update({f"{lvl}-{m}": acc(run, m, lvl) for m, lvl in METRICS})
      for ref in ("8192", "plain"):
        if name != ref:
          t = paired_t([x - y for x, y in zip(ps(run), ps(loaded[ref]))], 1.0)
          row[f"vs_{ref}"] = t
      out.append(row)
      cell = lambda k: (f"{row[k]['delta']:+.1f} ({row[k]['p']:.2g})" if k in row else "–")
      lines.append(f"| {size} | {name} | {row['prompt-strict']:.1f} | {row['instruction-strict']:.1f} | "
                   f"{row['prompt-loose']:.1f} | {row['instruction-loose']:.1f} | {empty} | "
                   f"{cell('vs_8192')} | {cell('vs_plain')} |")
  lines.append("\nΔ in prompt-strict points; p from a paired t-test over 541 prompts "
               "(df = 540), unadjusted. 2048 and 4096 are derived from the 8192 run by "
               "truncating at the cap (simulate_token_caps.py).")
  text = "\n".join(lines)
  print(text)
  with open(out_prefix + ".md", "w") as f:
    f.write(text + "\n")
  with open(out_prefix + ".json", "w") as f:
    json.dump(out, f, indent=1)


if __name__ == "__main__":
  main()
