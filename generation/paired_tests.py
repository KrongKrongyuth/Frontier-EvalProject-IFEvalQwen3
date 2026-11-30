"""Paired t-tests between IFEval runs, on the same 541 prompts.

  python paired_tests.py [RUNS_DIR] [OUT_PREFIX]

Two families of comparisons:
  size      adjacent Qwen3 sizes, non-thinking greedy (greedy_r1):
            0.6B vs 1.7B, 1.7B vs 4B, 4B vs 8B, 8B vs 14B, 14B vs 32B
  thinking  thinking_greedy_r1 vs greedy_r1 at each size that has both

For every pair and each of the four IFEval metrics the unit is the prompt:
  prompt-level       d_i = pass_A(i) - pass_B(i)                 in {-1, 0, 1}
  instruction-level  d_i = #followed_A(i) - #followed_B(i)
                     (sum d_i / #instructions is exactly the change in
                     instruction-level accuracy; using the prompt as the unit
                     keeps instructions that share a response together)
H0: E[d] = 0, two-sided paired t-test with n - 1 degrees of freedom.
Delta and its 95% CI are reported in accuracy points.

Primary metric: prompt-level strict (the paper's headline number). Only the
primary tests are used for significance claims, Holm-adjusted within each
family (one test per pair: 5 for size, 5 for thinking). The other three
metrics are reported as secondary / descriptive, with unadjusted p-values.
The choice of primary metric was made after the first, all-metrics analysis
had been seen (see results/stats/paired_tests_all_metrics.md); state that
when reporting.

For prompt-level, McNemar's exact test on the discordant prompts is reported
alongside as a check that does not rely on the normal approximation.

Pure Python on purpose (the generation env has no scipy): the t distribution
is computed from the regularized incomplete beta function.
"""

import json
import math
import os
import sys

SIZES = ["0.6B", "1.7B", "4B", "8B", "14B", "32B"]
METRICS = [("strict", "prompt"), ("strict", "instruction"),
           ("loose", "prompt"), ("loose", "instruction")]
PRIMARY = "prompt-strict"


# ---------------------------------------------------------------- statistics

def _betacf(a, b, x, max_iter=500, eps=3e-16):
  """Continued fraction for the incomplete beta function (Lentz)."""
  tiny = 1e-300
  qab, qap, qam = a + b, a + 1.0, a - 1.0
  c, d = 1.0, 1.0 - qab * x / qap
  d = 1.0 / (d if abs(d) > tiny else tiny)
  h = d
  for m in range(1, max_iter + 1):
    m2 = 2 * m
    aa = m * (b - m) * x / ((qam + m2) * (a + m2))
    d = 1.0 + aa * d
    d = 1.0 / (d if abs(d) > tiny else tiny)
    c = 1.0 + aa / c
    c = c if abs(c) > tiny else tiny
    h *= d * c
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
    d = 1.0 + aa * d
    d = 1.0 / (d if abs(d) > tiny else tiny)
    c = 1.0 + aa / c
    c = c if abs(c) > tiny else tiny
    delta = d * c
    h *= delta
    if abs(delta - 1.0) < eps:
      break
  return h


def betainc(a, b, x):
  """Regularized incomplete beta I_x(a, b)."""
  if x <= 0.0:
    return 0.0
  if x >= 1.0:
    return 1.0
  lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
  front = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
  if x < (a + 1.0) / (a + b + 2.0):
    return front * _betacf(a, b, x) / a
  return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t, df):
  return betainc(df / 2.0, 0.5, df / (df + t * t))


def t_ppf_975(df):
  """t such that P(T <= t) = 0.975, by bisection on the two-sided p."""
  lo, hi = 0.0, 50.0
  for _ in range(200):
    mid = (lo + hi) / 2
    if t_two_sided_p(mid, df) > 0.05:
      lo = mid
    else:
      hi = mid
  return (lo + hi) / 2


def mcnemar_exact(n_ab, n_ba):
  n, k = n_ab + n_ba, min(n_ab, n_ba)
  if n == 0:
    return 1.0
  tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
  return min(1.0, 2 * tail)


def holm(pvals):
  order = sorted(range(len(pvals)), key=lambda i: pvals[i])
  adj, running = [0.0] * len(pvals), 0.0
  for rank, i in enumerate(order):
    running = max(running, (len(pvals) - rank) * pvals[i])
    adj[i] = min(1.0, running)
  return adj


def paired_t(d, scale):
  """Paired t-test of mean(d) = 0. scale converts mean(d) to accuracy."""
  n = len(d)
  mean = sum(d) / n
  var = sum((x - mean) ** 2 for x in d) / (n - 1)
  se = math.sqrt(var / n)
  df = n - 1
  t = mean / se if se > 0 else 0.0
  p = t_two_sided_p(t, df) if se > 0 else 1.0
  half = t_ppf_975(df) * se
  return {"n": n, "df": df, "t": t, "p": p, "delta": 100 * mean * scale,
          "ci_low": 100 * (mean - half) * scale,
          "ci_high": 100 * (mean + half) * scale}


# ---------------------------------------------------------------- data

def load_run(runs, size, run):
  out = {}
  for mode in ("strict", "loose"):
    path = os.path.join(runs, f"Qwen3-{size}", run, f"eval_results_{mode}.jsonl")
    with open(path) as f:
      out[mode] = [json.loads(line) for line in f]
  return out


def compare(a, b, label_a, label_b):
  rows = []
  for mode, level in METRICS:
    ra, rb = a[mode], b[mode]
    assert [r["prompt"] for r in ra] == [r["prompt"] for r in rb], "prompt order differs"
    if level == "prompt":
      xa = [int(r["follow_all_instructions"]) for r in ra]
      xb = [int(r["follow_all_instructions"]) for r in rb]
      scale = 1.0
    else:
      xa = [sum(r["follow_instruction_list"]) for r in ra]
      xb = [sum(r["follow_instruction_list"]) for r in rb]
      scale = len(ra) / sum(len(r["follow_instruction_list"]) for r in ra)
    d = [x - y for x, y in zip(xa, xb)]
    res = paired_t(d, scale)
    total = len(ra) if level == "prompt" else sum(len(r["follow_instruction_list"]) for r in ra)
    res.update(a_label=label_a, b_label=label_b, metric=f"{level}-{mode}",
               acc_a=100 * sum(xa) / total, acc_b=100 * sum(xb) / total,
               a_only=sum(x > 0 for x in d), b_only=sum(x < 0 for x in d))
    if level == "prompt":
      res["mcnemar_p"] = mcnemar_exact(res["a_only"], res["b_only"])
    rows.append(res)
  return rows


def main():
  runs = sys.argv[1] if len(sys.argv) > 1 else "/ist-flash/users/krongk_intern/ifeval/runs"
  out_prefix = sys.argv[2] if len(sys.argv) > 2 else "paired_tests"
  have = lambda s, r: os.path.exists(os.path.join(runs, f"Qwen3-{s}", r, "eval_results_strict.jsonl"))

  families = {"size": [], "thinking": []}
  greedy = [s for s in SIZES if have(s, "greedy_r1")]
  for s_small, s_big in zip(greedy, greedy[1:]):
    families["size"] += compare(load_run(runs, s_big, "greedy_r1"), load_run(runs, s_small, "greedy_r1"),
                                s_big, s_small)
  for s in SIZES:
    if have(s, "greedy_r1") and have(s, "thinking_greedy_r1"):
      families["thinking"] += compare(load_run(runs, s, "thinking_greedy_r1"), load_run(runs, s, "greedy_r1"),
                                      f"{s} think", f"{s} plain")

  for fam, rows in families.items():
    primary = [r for r in rows if r["metric"] == PRIMARY]
    for r, p_adj in zip(primary, holm([r["p"] for r in primary])):
      r["p_holm"] = p_adj
    for r in rows:
      r["family"] = fam
      r["role"] = "primary" if r["metric"] == PRIMARY else "secondary"

  def row(r, with_holm):
    mc = f"{r['mcnemar_p']:.3g}" if "mcnemar_p" in r else ""
    holm_col = ""
    if with_holm:
      holm_col = f" {r['p_holm']:.3g}{' *' if r['p_holm'] < 0.05 else ''} |"
    return (f"| {r['a_label']} vs {r['b_label']} | {r['metric']} | {r['acc_a']:.1f} | {r['acc_b']:.1f} | "
            f"{r['delta']:+.1f} | [{r['ci_low']:+.1f}, {r['ci_high']:+.1f}] | {r['t']:.2f} | "
            f"{r['p']:.3g} |{holm_col} {r['a_only']} / {r['b_only']} | {mc} |")

  lines = [f"Primary metric: **{PRIMARY}**. Paired t-test over n = 541 prompts (df = 540).\n"]
  for fam, title in (("size", "Size: larger minus next smaller (non-thinking, greedy_r1)"),
                     ("thinking", "Thinking minus non-thinking, same size")):
    primary = [r for r in families[fam] if r["role"] == "primary"]
    lines.append(f"## {title}\n")
    lines.append(f"### Primary ({PRIMARY}), Holm over the {len(primary)} tests in this family\n")
    lines.append("| A vs B | metric | A % | B % | Δ (pts) | 95% CI | t | p | p (Holm) | A-only / B-only | McNemar p |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    lines += [row(r, True) for r in primary]
    lines.append("\n### Secondary (descriptive, unadjusted p; not used for significance claims)\n")
    lines.append("| A vs B | metric | A % | B % | Δ (pts) | 95% CI | t | p | A-only / B-only | McNemar p |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    lines += [row(r, False) for r in families[fam] if r["role"] == "secondary"]
    lines.append("")
  lines.append("`*` = significant at 0.05 after Holm. A-only / B-only: prompts where only A (only B) "
               "is better (for instruction-level: follows more instructions). The primary metric was "
               "fixed after an earlier all-metrics analysis had been seen.")
  text = "\n".join(lines)
  print(text)
  with open(out_prefix + ".md", "w") as f:
    f.write(text + "\n")
  with open(out_prefix + ".json", "w") as f:
    json.dump([r for rows in families.values() for r in rows], f, indent=1)


if __name__ == "__main__":
  main()
