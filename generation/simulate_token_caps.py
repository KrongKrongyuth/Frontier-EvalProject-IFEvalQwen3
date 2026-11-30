"""Derive lower max_new_tokens runs from an existing greedy run, without a GPU.

  python simulate_token_caps.py RUN_DIR CAP [CAP...]
  e.g. python simulate_token_caps.py runs/Qwen3-4B/thinking_greedy_r1 2048 4096

Why this is exact (up to re-tokenization, see below): with greedy decoding the
token chosen at step t depends only on the prompt and tokens 1..t-1 of the same
batch, never on max_new_tokens. Same model, same batch composition and order
(generate.py sorts longest-first, so a fresh, un-resumed run always forms the
same batches), same kernels => the first CAP tokens of the 8192-token run are
exactly what a CAP-token run would have produced. Generation then stops at CAP,
so a response that had not closed </think> by then is empty, and one that had
closed it gets a cut-off answer.

The 8192 run stores decoded text, not token ids, so raw_output is re-tokenized
to find the CAP boundary. Re-tokenizing decoded text can differ from the
generated ids by a few tokens; the script reports how often the re-tokenized
length differs from the recorded num_new_tokens. Only outputs longer than CAP
are affected, and only if </think> falls within those few tokens of CAP.
Verify against one real run at a lower cap (see NOTES.txt in the output).

Writes RUN_DIR_capCAP_sim/ with generations.jsonl, responses.jsonl,
input_data_used.jsonl and run_config.json; score it with rescore.sh.
"""

import json
import os
import sys

from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate import postprocess  # noqa: E402  same think-stripping as the real run


def main():
  src = sys.argv[1].rstrip("/")
  caps = [int(c) for c in sys.argv[2:]]
  cfg = json.load(open(os.path.join(src, "run_config.json")))
  a = cfg["args"]
  assert len(cfg["sessions"]) == 1, "resumed run: batch composition may differ"
  tok = AutoTokenizer.from_pretrained(a["model"], revision=a["revision"])
  gens = [json.loads(l) for l in open(os.path.join(src, "generations.jsonl"))]

  ids = {g["key"]: tok(g["raw_output"], add_special_tokens=False).input_ids for g in gens}
  mismatch = sum(len(ids[g["key"]]) != g["num_new_tokens"] for g in gens)
  print(f"{src}: re-tokenized length != num_new_tokens for {mismatch}/{len(gens)}")

  inputs = [json.loads(l) for l in open(os.path.join(src, "input_data_used.jsonl"))]
  for cap in caps:
    assert cap < a["max_new_tokens"], "can only lower the cap"
    dst = f"{src}_cap{cap}_sim"
    os.makedirs(dst, exist_ok=True)
    by_key, cut = {}, 0
    for g in gens:
      g = dict(g)
      if g["num_new_tokens"] > cap:
        cut += 1
        raw = tok.decode(ids[g["key"]][:cap], skip_special_tokens=True)
        resp, had, unclosed = postprocess(raw)
        g.update(raw_output=raw, response=resp, num_new_tokens=cap, finish_reason="length",
                 removed_think_block=had, unclosed_think=unclosed)
      by_key[g["key"]] = g
    with open(os.path.join(dst, "generations.jsonl"), "w") as f:
      for g in gens:
        f.write(json.dumps(by_key[g["key"]], ensure_ascii=False) + "\n")
    with open(os.path.join(dst, "responses.jsonl"), "w") as f:
      for r in inputs:
        f.write(json.dumps({"prompt": r["prompt"], "response": by_key[r["key"]]["response"]},
                           ensure_ascii=False) + "\n")
    with open(os.path.join(dst, "input_data_used.jsonl"), "w") as f:
      for r in inputs:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
    vals = list(by_key.values())
    summary = {"simulated_from": os.path.abspath(src), "cap": cap, "cut_at_cap": cut,
               "empty_response": sum(not g["response"] for g in vals),
               "unclosed_think": sum(g["unclosed_think"] for g in vals),
               "retokenize_mismatch": mismatch}
    json.dump({"args": dict(a, max_new_tokens=cap), "simulation": summary}, open(
        os.path.join(dst, "run_config.json"), "w"), indent=1)
    print(f"  cap {cap}: {summary}")


if __name__ == "__main__":
  main()
