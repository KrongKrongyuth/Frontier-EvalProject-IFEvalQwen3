"""Sampling (Qwen3-recommended settings, 3 seeds) vs greedy, per size and mode.

  python compare_sampling.py [RUNS_DIR] [OUT_PREFIX]

Runs per size:
  greedy    greedy_r1 (plain), thinking_greedy_r1 (thinking)
  sampling  plain_sample_s{0,1,2} (T=0.7 top_p=0.8 top_k=20),
            thinking_sample_s{0,1,2} (T=0.6 top_p=0.95 top_k=20); same caps as greedy

Per mode and size: the four metrics for greedy and for each seed, the seed
mean and SD (seed-to-seed spread), empty responses, responses that hit the
token cap, and GPU-hours.

Tests (prompt-level strict, paired over the 541 prompts, df = 540):
  sampling vs greedy   d_i = mean over seeds of pass_i  -  greedy pass_i
  thinking vs plain    under sampling, d_i = seed-mean thinking - seed-mean plain
Averaging over seeds first makes the prompt the unit, so the three seeds are
not counted as independent observations of the same prompt. Holm within each
family of five sizes. These runs are a follow-up added after the main results
were seen; report them as exploratory.
"""

import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paired_tests import METRICS, holm, load_run, paired_t  # noqa: E402

SIZES = ["0.6B", "1.7B", "4B", "8B", "14B"]
SEEDS = [0, 1, 2]
MODES = {"plain": ("greedy_r1", "plain_sample_s{}"),
         "thinking": ("thinking_greedy_r1", "thinking_sample_s{}")}


def metric(run, mode, level):
  rows = run[mode]
  if level == "prompt":
    return 100 * sum(r["follow_all_instructions"] for r in rows) / len(rows)
  return 100 * (sum(sum(r["follow_instruction_list"]) for r in rows) /
                sum(len(r["follow_instruction_list"]) for r in rows))


def passes(run):
  return [int(r["follow_all_instructions"]) for r in run["strict"]]


def run_info(runs_dir, size, name):
  d = os.path.join(runs_dir, f"Qwen3-{size}", name)
  cfg = json.load(open(os.path.join(d, "run_config.json")))
  return {"gpu_h": sum(s["gpu_hours"] for s in cfg["sessions"]),
          "empty": cfg["summary"]["empty_response"],
          "at_cap": cfg["summary"]["truncated_at_max_new_tokens"],
          "mean_tokens": cfg["summary"]["mean_new_tokens"]}


def main():
  runs_dir = sys.argv[1] if len(sys.argv) > 1 else "/ist-flash/users/krongk_intern/ifeval/runs"
  out_prefix = sys.argv[2] if len(sys.argv) > 2 else "sampling_vs_greedy"
  table, tests = [], {"sampling_vs_greedy_plain": [], "sampling_vs_greedy_thinking": [],
                      "thinking_vs_plain_sampling": []}
  seed_mean = {}
  for size in SIZES:
    for mode, (greedy_name, sample_fmt) in MODES.items():
      names = [greedy_name] + [sample_fmt.format(s) for s in SEEDS]
      if not all(os.path.exists(os.path.join(runs_dir, f"Qwen3-{size}", n, "eval_results_loose.jsonl"))
                 for n in names):
        print(f"skip {size} {mode}: not all runs scored")
        continue
      runs = {n: load_run(runs_dir, size, n) for n in names}
      for n in names:
        row = {"size": size, "mode": mode, "run": n, **run_info(runs_dir, size, n)}
        row.update({f"{lvl}-{m}": metric(runs[n], m, lvl) for m, lvl in METRICS})
        table.append(row)
      samp = [passes(runs[n]) for n in names[1:]]
      seed_mean[(size, mode)] = [sum(x) / len(x) for x in zip(*samp)]
      t = paired_t([m - g for m, g in zip(seed_mean[(size, mode)], passes(runs[greedy_name]))], 1.0)
      t.update(size=size, mode=mode)
      tests[f"sampling_vs_greedy_{mode}"].append(t)
    if (size, "plain") in seed_mean and (size, "thinking") in seed_mean:
      t = paired_t([a - b for a, b in zip(seed_mean[(size, "thinking")], seed_mean[(size, "plain")])], 1.0)
      t.update(size=size)
      tests["thinking_vs_plain_sampling"].append(t)
  for fam in tests.values():
    for t, p in zip(fam, holm([t["p"] for t in fam])):
      t["p_holm"] = p

  keys = ["prompt-strict", "instruction-strict", "prompt-loose", "instruction-loose"]
  lines = ["## Scores\n",
           "Sampling rows: mean ± SD over 3 seeds (per-seed values in the JSON). Empty / at-cap / "
           "tokens / GPU-h for sampling are per-seed means.\n",
           "| size | mode | decoding | P-strict | I-strict | P-loose | I-loose | empty | at cap | "
           "mean tokens | GPU-h |", "|---|---|---|---|---|---|---|---|---|---|---|"]
  for size in SIZES:
    for mode in MODES:
      rows = [r for r in table if r["size"] == size and r["mode"] == mode]
      if not rows:
        continue
      g, s = rows[0], rows[1:]
      lines.append(f"| {size} | {mode} | greedy | " + " | ".join(f"{g[k]:.1f}" for k in keys) +
                   f" | {g['empty']} | {g['at_cap']} | {g['mean_tokens']:.0f} | {g['gpu_h']:.1f} |")
      cell = lambda k: f"{statistics.mean(r[k] for r in s):.1f} ± {statistics.stdev(r[k] for r in s):.1f}"
      avg = lambda k: statistics.mean(r[k] for r in s)
      lines.append(f"| {size} | {mode} | sampling | " + " | ".join(cell(k) for k in keys) +
                   f" | {avg('empty'):.1f} | {avg('at_cap'):.1f} | {avg('mean_tokens'):.0f} | "
                   f"{avg('gpu_h'):.1f} |")
  titles = {"sampling_vs_greedy_plain": "Sampling minus greedy, non-thinking",
            "sampling_vs_greedy_thinking": "Sampling minus greedy, thinking",
            "thinking_vs_plain_sampling": "Thinking minus non-thinking, both sampled"}
  for fam, title in titles.items():
    lines += [f"\n## {title} (prompt-strict, Holm over {len(tests[fam])} sizes)\n",
              "| size | Δ (pts) | 95% CI | t | p | p (Holm) |", "|---|---|---|---|---|---|"]
    for t in tests[fam]:
      lines.append(f"| {t['size']} | {t['delta']:+.1f} | [{t['ci_low']:+.1f}, {t['ci_high']:+.1f}] | "
                   f"{t['t']:.2f} | {t['p']:.3g} | {t['p_holm']:.3g}{' *' if t['p_holm'] < 0.05 else ''} |")
  lines.append("\nPaired t-test over 541 prompts on the seed-averaged pass rate. `*` = p < 0.05 "
               "after Holm. Exploratory follow-up, added after the greedy results were seen.")
  text = "\n".join(lines)
  print(text)
  with open(out_prefix + ".md", "w") as f:
    f.write(text + "\n")
  with open(out_prefix + ".json", "w") as f:
    json.dump({"runs": table, "tests": tests}, f, indent=1)


if __name__ == "__main__":
  main()
