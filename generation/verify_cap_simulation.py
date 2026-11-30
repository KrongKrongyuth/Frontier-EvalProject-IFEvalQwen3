"""Check simulate_token_caps.py against a real run generated at the lower cap.

  python verify_cap_simulation.py REAL_RUN_DIR SIM_RUN_DIR

Compares, per prompt key, the raw output (including <think>), the scored
response, and the strict/loose verdicts.
"""

import json
import os
import sys


def by_key(path):
  return {r["key"]: r for r in map(json.loads, open(path))}


def verdicts(d, mode):
  return [r["follow_all_instructions"] for r in map(json.loads, open(
      os.path.join(d, f"eval_results_{mode}.jsonl")))]


def main():
  real_dir, sim_dir = sys.argv[1], sys.argv[2]
  real = by_key(os.path.join(real_dir, "generations.jsonl"))
  sim = by_key(os.path.join(sim_dir, "generations.jsonl"))
  assert real.keys() == sim.keys()
  raw_same = sum(real[k]["raw_output"] == sim[k]["raw_output"] for k in real)
  resp_same = sum(real[k]["response"] == sim[k]["response"] for k in real)
  print(f"raw_output identical: {raw_same}/{len(real)}")
  print(f"scored response identical: {resp_same}/{len(real)}")
  for k in real:
    if real[k]["response"] != sim[k]["response"]:
      a, b = real[k]["response"], sim[k]["response"]
      i = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
      print(f"  key {k}: real {len(a)} chars, sim {len(b)} chars, first diff at char {i}: "
            f"real={a[i:i + 40]!r} sim={b[i:i + 40]!r}")
  for mode in ("strict", "loose"):
    vr, vs = verdicts(real_dir, mode), verdicts(sim_dir, mode)
    print(f"{mode}: prompt-level real {100 * sum(vr) / len(vr):.2f} sim {100 * sum(vs) / len(vs):.2f}, "
          f"verdicts differ on {sum(x != y for x, y in zip(vr, vs))} prompts")


if __name__ == "__main__":
  main()
