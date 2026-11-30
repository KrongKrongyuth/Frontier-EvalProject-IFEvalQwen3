"""95% bootstrap confidence intervals for the four IFEval metrics of every run.

  python bootstrap_ci.py [RUNS_DIR] [OUT_PREFIX] [B]

Resampling unit: the prompt (541 prompts, drawn with replacement, B = 10000
by default). Instruction-level accuracy is recomputed on each resample as
followed / total over the drawn prompts, so instructions that share a response
stay together. Percentile intervals (2.5th and 97.5th). The same resampled
prompt sets are used for every run (fixed seed), so the intervals are
reproducible and comparable.

What the interval covers: uncertainty from which prompts happen to be in the
benchmark, i.e. how far the score could move on another set of IFEval-like
prompts. Greedy decoding is deterministic here (r1, r2, r3 are byte-identical),
so there is no decoding noise to add for greedy runs. For sampling, each seed
gets its own row, plus a "3-seed mean" row in which every resample averages the
three seeds; with only three seeds the seed-to-seed spread is reported
separately (compare_sampling.py) rather than folded into the interval.

Runs whose scores are identical to another run (greedy_r2/r3) are left out.
Runs that are not scored yet are skipped, so rerunning after the sampling runs
finish fills them in.
"""

import json
import os
import sys

import numpy as np

SIZES = ["0.6B", "1.7B", "4B", "8B", "14B", "32B"]
GROUPS = [  # (label, [run names]); a group of several runs is averaged
    ("plain, greedy", ["greedy_r1"]),
    ("plain, sampling s0", ["plain_sample_s0"]),
    ("plain, sampling s1", ["plain_sample_s1"]),
    ("plain, sampling s2", ["plain_sample_s2"]),
    ("plain, sampling 3-seed mean", ["plain_sample_s0", "plain_sample_s1", "plain_sample_s2"]),
    ("thinking, greedy, 2048 cap (simulated)", ["thinking_greedy_r1_cap2048_sim"]),
    ("thinking, greedy, 2048 cap (real run)", ["thinking_greedy_cap2048"]),
    ("thinking, greedy, 4096 cap (simulated)", ["thinking_greedy_r1_cap4096_sim"]),
    ("thinking, greedy, 8192 cap", ["thinking_greedy_r1"]),
    ("thinking, sampling s0", ["thinking_sample_s0"]),
    ("thinking, sampling s1", ["thinking_sample_s1"]),
    ("thinking, sampling s2", ["thinking_sample_s2"]),
    ("thinking, sampling 3-seed mean",
     ["thinking_sample_s0", "thinking_sample_s1", "thinking_sample_s2"]),
]
METRICS = [("prompt", "strict"), ("instruction", "strict"),
           ("prompt", "loose"), ("instruction", "loose")]


def load(runs_dir, size, run, mode):
  path = os.path.join(runs_dir, f"Qwen3-{size}", run, f"eval_results_{mode}.jsonl")
  with open(path) as f:
    rows = [json.loads(line) for line in f]
  return (np.array([r["follow_all_instructions"] for r in rows], dtype=float),
          np.array([sum(r["follow_instruction_list"]) for r in rows], dtype=float),
          np.array([len(r["follow_instruction_list"]) for r in rows], dtype=float),
          [r["prompt"] for r in rows])


def main():
  runs_dir = sys.argv[1] if len(sys.argv) > 1 else "/ist-flash/users/krongk_intern/ifeval/runs"
  out_prefix = sys.argv[2] if len(sys.argv) > 2 else "bootstrap_ci"
  n_boot = int(sys.argv[3]) if len(sys.argv) > 3 else 10000

  idx, prompts_ref, out = None, None, []
  for size in SIZES:
    for label, runs in GROUPS:
      scored = lambda r: os.path.exists(os.path.join(runs_dir, f"Qwen3-{size}", r,
                                                     "eval_results_loose.jsonl"))
      if not all(scored(r) for r in runs):
        continue
      row = {"size": size, "group": label, "runs": runs}
      for level, mode in METRICS:
        data = [load(runs_dir, size, r, mode) for r in runs]
        if prompts_ref is None:
          prompts_ref = data[0][3]
          n = len(prompts_ref)
          idx = np.random.default_rng(0).integers(0, n, size=(n_boot, n))
        assert all(d[3] == prompts_ref for d in data), f"prompt order differs: {size} {runs}"
        if level == "prompt":
          point = np.mean([d[0].mean() for d in data])
          boot = np.mean([d[0][idx].mean(axis=1) for d in data], axis=0)
        else:
          point = np.mean([d[1].sum() / d[2].sum() for d in data])
          boot = np.mean([d[1][idx].sum(axis=1) / d[2][idx].sum(axis=1) for d in data], axis=0)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        row[f"{level}-{mode}"] = {"acc": 100 * point, "ci_low": 100 * lo, "ci_high": 100 * hi,
                                  "se": 100 * boot.std(ddof=1)}
      out.append(row)

  keys = [f"{l}-{m}" for l, m in METRICS]
  lines = [f"95% percentile bootstrap CIs, B = {n_boot}, resampling the 541 prompts "
           "(seed 0). Accuracy in %.\n",
           "| size | run | P-strict | I-strict | P-loose | I-loose |", "|---|---|---|---|---|---|"]
  for r in out:
    cells = [f"{r[k]['acc']:.1f} [{r[k]['ci_low']:.1f}, {r[k]['ci_high']:.1f}]" for k in keys]
    lines.append(f"| {r['size']} | {r['group']} | " + " | ".join(cells) + " |")
  lines.append("\nThe interval reflects which prompts are in the benchmark, not decoding noise: "
               "greedy runs are deterministic (r1 = r2 = r3, so r2/r3 are omitted). Sampling "
               "\"3-seed mean\" rows average the seeds within each resample. Intervals of two "
               "runs overlapping does not mean their difference is non-significant: the runs "
               "share prompts, so compare them with the paired tests instead.")
  text = "\n".join(lines)
  print(text)
  with open(out_prefix + ".md", "w") as f:
    f.write(text + "\n")
  with open(out_prefix + ".json", "w") as f:
    json.dump({"n_boot": n_boot, "seed": 0, "rows": out}, f, indent=1)


if __name__ == "__main__":
  main()
