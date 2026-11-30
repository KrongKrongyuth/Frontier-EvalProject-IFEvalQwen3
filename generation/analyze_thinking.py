"""Why thinking vs non-thinking is not significantly different: fixes/breaks,
empty (looping) thinking outputs, power, per-type flips on finished prompts.
Run from the runs/ directory:  python analyze_thinking.py
"""
import json, math, zlib, statistics as st, collections
SIZES=["0.6B","1.7B","4B","8B","14B"]
def L(p): return [json.loads(l) for l in open(p)]
type_flip=collections.defaultdict(lambda:[0,0])  # instruction-level: [think better, plain better] on finished prompts
print("size | plain fail | think fixes (of fails) | plain pass | think breaks (of passes) | empty | empty that plain passed | P-strict think | if empties scored as plain | finished-only think/plain | SE pts | MDE80 pts")
for s in SIZES:
  g=L(f"Qwen3-{s}/greedy_r1/eval_results_strict.jsonl"); t=L(f"Qwen3-{s}/thinking_greedy_r1/eval_results_strict.jsonl")
  tg={x["prompt"]:x for x in L(f"Qwen3-{s}/thinking_greedy_r1/generations.jsonl")}
  pg={x["prompt"]:x for x in L(f"Qwen3-{s}/greedy_r1/generations.jsonl")}
  n=len(g); P=[r["follow_all_instructions"] for r in g]; T=[r["follow_all_instructions"] for r in t]
  empty=[not tg[r["prompt"]]["response"] for r in t]
  fixes=sum(T[i] and not P[i] for i in range(n)); breaks=sum(P[i] and not T[i] for i in range(n))
  e_plainpass=sum(empty[i] and P[i] for i in range(n))
  alt=sum((P[i] if empty[i] else T[i]) for i in range(n))/n
  ok=[i for i in range(n) if not empty[i]]
  d=[T[i]-P[i] for i in range(n)]; m=sum(d)/n; se=math.sqrt(sum((x-m)**2 for x in d)/(n-1)/n)
  print(f"{s} | {n-sum(P)} | {fixes} ({fixes/(n-sum(P)):.0%}) | {sum(P)} | {breaks} ({breaks/sum(P):.0%}) | {sum(empty)} | {e_plainpass} | {sum(T)/n:.1%} | {alt:.1%} | {sum(T[i] for i in ok)/len(ok):.1%}/{sum(P[i] for i in ok)/len(ok):.1%} | {100*se:.2f} | {100*2.8*se:.1f}")
  # breaks decomposition
  b_empty=sum(P[i] and not T[i] and empty[i] for i in range(n))
  # loops among empties: compressibility of last 4000 chars of raw output
  loops=sum(1 for i in range(n) if empty[i] and len(tg[t[i]["prompt"]]["raw_output"])>2000 and len(zlib.compress(tg[t[i]["prompt"]]["raw_output"][-4000:].encode()))/len(tg[t[i]["prompt"]]["raw_output"][-4000:].encode())<0.15)
  # response length (final answer words)
  wl=lambda x: len(x.split())
  tw=[wl(tg[r["prompt"]]["response"]) for i,r in enumerate(t) if not empty[i]]; pw=[wl(pg[r["prompt"]]["response"]) for i,r in enumerate(g) if not empty[i]]
  think_tok_win=[tg[t[i]["prompt"]]["num_new_tokens"] for i in range(n) if T[i] and not P[i]]
  think_tok_loss=[tg[t[i]["prompt"]]["num_new_tokens"] for i in range(n) if P[i] and not T[i] and not empty[i]]
  print(f"     breaks caused by empty: {b_empty}/{breaks}; empties that are repetition loops: {loops}/{sum(empty)}; median answer words think {st.median(tw)} vs plain {st.median(pw)}; median gen tokens on fixes {st.median(think_tok_win) if think_tok_win else '-'} vs non-empty breaks {st.median(think_tok_loss) if think_tok_loss else '-'}")
  for i in ok:
    for iid,a,b in zip(t[i]["instruction_id_list"],t[i]["follow_instruction_list"],g[i]["follow_instruction_list"]):
      if a and not b: type_flip[iid][0]+=1
      if b and not a: type_flip[iid][1]+=1
print("\ninstruction-level flips on finished prompts, summed over 5 sizes: type | think better | plain better | net")
for k,(a,b) in sorted(type_flip.items(), key=lambda kv: kv[1][0]-kv[1][1]):
  if a+b>=6: print(f"{k} | {a} | {b} | {a-b:+d}")
