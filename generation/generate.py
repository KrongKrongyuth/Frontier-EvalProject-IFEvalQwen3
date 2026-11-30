"""Generate IFEval responses with a Hugging Face causal LM (built for Qwen3 on V100).

Every run writes, into --output_dir:
  responses.jsonl    {"prompt", "response"} in input order -> evaluation_main
  generations.jsonl  per item: exact model input string, raw output, response
                     after post-processing, token counts, finish reason
  run_config.json    arguments, resolved model commit, library versions, GPUs,
                     effective generation settings, timing / GPU-hours

Defaults follow the project rules: fp16 (V100 has no bf16), SDPA attention (no
FlashAttention-2 on Volta), greedy decoding, Qwen3 thinking mode off.
--do_sample with explicit --temperature/--top_p/--top_k/--min_p switches to
sampling (used for the Qwen-recommended-settings follow-up, not the main runs).

The run is resumable: finished items are appended to generations.jsonl as each
batch completes, and a restart with the same --output_dir skips them.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def parse_args():
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--model", required=True, help="Hub repo id, e.g. Qwen/Qwen3-0.6B")
  p.add_argument("--revision", required=True,
                 help="Full commit hash to load. Required so every run is pinned.")
  p.add_argument("--input_data", required=True, help="IFEval input_data.jsonl")
  p.add_argument("--output_dir", required=True)
  p.add_argument("--dtype", default="float16", choices=["float16", "float32"],
                 help="bfloat16 is deliberately not offered: V100 has no bf16.")
  p.add_argument("--attn_implementation", default="sdpa", choices=["sdpa", "eager"])
  p.add_argument("--enable_thinking", action="store_true",
                 help="Qwen3 thinking mode. Off by default; if on, <think> blocks "
                      "are removed from the scored response but kept in raw_output.")
  p.add_argument("--max_new_tokens", type=int, default=2048)
  p.add_argument("--batch_size", type=int, default=16)
  p.add_argument("--system_prompt", default=None,
                 help="Optional system message. Default: none (paper setting).")
  p.add_argument("--seed", type=int, default=0,
                 help="With --do_sample, each batch is seeded from (seed, keys in the "
                      "batch), so a resumed run draws the same random numbers.")
  p.add_argument("--do_sample", action="store_true",
                 help="Sample instead of greedy. Qwen3's recommended settings: thinking "
                      "T=0.6 top_p=0.95 top_k=20 min_p=0; non-thinking T=0.7 top_p=0.8 "
                      "top_k=20 min_p=0.")
  p.add_argument("--temperature", type=float, default=None)
  p.add_argument("--top_p", type=float, default=None)
  p.add_argument("--top_k", type=int, default=None)
  p.add_argument("--min_p", type=float, default=None)
  p.add_argument("--limit", type=int, default=None,
                 help="Only the first N prompts (smoke tests).")
  return p.parse_args()


def read_inputs(path, limit):
  with open(path) as f:
    rows = [json.loads(line) for line in f if line.strip()]
  return rows[:limit] if limit else rows


def build_chat_input(tokenizer, prompt, args):
  messages = []
  if args.system_prompt is not None:
    messages.append({"role": "system", "content": args.system_prompt})
  messages.append({"role": "user", "content": prompt})
  return tokenizer.apply_chat_template(
      messages, tokenize=False, add_generation_prompt=True,
      enable_thinking=args.enable_thinking)


def postprocess(raw):
  """Text that gets scored. Removes complete <think> blocks; an unclosed one
  (generation stopped while thinking) leaves nothing to score."""
  text = _THINK_RE.sub("", raw)
  had_think = text != raw
  unclosed = "<think>" in text
  if unclosed:
    text = text.split("<think>", 1)[0]
  return text.strip(), had_think, unclosed


def gpu_info():
  if not torch.cuda.is_available():
    return []
  return [{"index": i, "name": torch.cuda.get_device_name(i),
           "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1),
           "capability": ".".join(map(str, torch.cuda.get_device_capability(i)))}
          for i in range(torch.cuda.device_count())]


def driver_version():
  try:
    return subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True).stdout.split()[0]
  except Exception:  # pylint: disable=broad-except
    return None


def resolved_commit(model):
  """Commit the weights were actually loaded from, as transformers records it."""
  commit = getattr(model.config, "_commit_hash", None)
  if commit:
    return commit
  m = re.search(r"snapshots/([0-9a-f]{40})", getattr(model.config, "_name_or_path", "") or "")
  return m.group(1) if m else None


def load_done(path):
  done = {}
  if os.path.exists(path):
    with open(path) as f:
      for line in f:
        if line.strip():
          row = json.loads(line)
          done[row["key"]] = row
  return done


def fp16_sanity_check(model, tokenizer, text):
  """Fail fast if the model overflows in the chosen dtype (NaN/inf logits)."""
  enc = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
  with torch.no_grad():
    logits = model(**enc).logits
  if not torch.isfinite(logits).all():
    raise RuntimeError(
        f"Non-finite logits in {model.dtype}: this checkpoint overflows; "
        "try --dtype float32 and report it as a precision change.")


def main():
  args = parse_args()
  os.makedirs(args.output_dir, exist_ok=True)
  gen_path = os.path.join(args.output_dir, "generations.jsonl")
  cfg_path = os.path.join(args.output_dir, "run_config.json")

  if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
    sys.exit("--revision must be a full 40-character commit hash")

  torch.manual_seed(args.seed)
  dtype = getattr(torch, args.dtype)

  tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
  tokenizer.padding_side = "left"
  if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

  model = AutoModelForCausalLM.from_pretrained(
      args.model, revision=args.revision, torch_dtype=dtype,
      attn_implementation=args.attn_implementation, device_map="auto")
  model.eval()

  # Greedy, with the checkpoint's sampling defaults (Qwen3 ships temperature /
  # top_p / top_k for sampling) explicitly neutralised so nothing is implicit.
  # With --do_sample, only the values given on the command line are used.
  gen_cfg = model.generation_config
  gen_kwargs = dict(do_sample=False, temperature=None, top_p=None, top_k=None,
                    min_p=None, max_new_tokens=args.max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id)
  if args.do_sample:
    if args.temperature is None:
      sys.exit("--do_sample needs an explicit --temperature")
    gen_kwargs.update(do_sample=True, temperature=args.temperature, top_p=args.top_p,
                      top_k=args.top_k, min_p=args.min_p)
  elif any(v is not None for v in (args.temperature, args.top_p, args.top_k, args.min_p)):
    sys.exit("--temperature/--top_p/--top_k/--min_p only apply with --do_sample")
  eos_ids = gen_cfg.eos_token_id
  eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])

  rows = read_inputs(args.input_data, args.limit)
  # The exact items this run covers; score against this file, not the full set.
  with open(os.path.join(args.output_dir, "input_data_used.jsonl"), "w") as f:
    for r in rows:
      f.write(json.dumps(r, ensure_ascii=False) + "\n")
  for r in rows:
    r["chat_input"] = build_chat_input(tokenizer, r["prompt"], args)
  fp16_sanity_check(model, tokenizer, rows[0]["chat_input"])

  print("=== Exact model input for the first prompt ===")
  print(rows[0]["chat_input"])
  print("=== end ===", flush=True)

  done = load_done(gen_path)
  todo = [r for r in rows if r["key"] not in done]
  # Longest first: batches pad less, and an out-of-memory error shows up at once.
  todo.sort(key=lambda r: len(tokenizer(r["chat_input"], add_special_tokens=False).input_ids),
            reverse=True)
  print(f"{len(rows)} prompts, {len(done)} already done, {len(todo)} to generate",
        flush=True)

  t0 = time.time()
  with open(gen_path, "a") as out:
    for b in range(0, len(todo), args.batch_size):
      batch = todo[b:b + args.batch_size]
      enc = tokenizer([r["chat_input"] for r in batch], return_tensors="pt",
                      padding=True, add_special_tokens=False).to(model.device)
      if args.do_sample:
        batch_id = f"{args.seed}:" + ",".join(str(r["key"]) for r in batch)
        torch.manual_seed(int(hashlib.sha256(batch_id.encode()).hexdigest()[:15], 16))
      with torch.no_grad():
        seqs = model.generate(**enc, **gen_kwargs)
      new = seqs[:, enc.input_ids.shape[1]:]
      for r, ids, mask in zip(batch, new, enc.attention_mask):
        ids = ids.tolist()
        stop = next((i for i, t in enumerate(ids) if t in eos_ids), None)
        gen_ids = ids if stop is None else ids[:stop]
        gen_ids = [t for t in gen_ids if t != tokenizer.pad_token_id]
        raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
        response, had_think, unclosed = postprocess(raw)
        out.write(json.dumps({
            "key": r["key"], "prompt": r["prompt"], "chat_input": r["chat_input"],
            "raw_output": raw, "response": response,
            "num_prompt_tokens": int(mask.sum()),
            "num_new_tokens": len(gen_ids),
            "finish_reason": "eos" if stop is not None else "length",
            "removed_think_block": had_think, "unclosed_think": unclosed,
        }, ensure_ascii=False) + "\n")
      out.flush()
      print(f"[{datetime.datetime.now():%H:%M:%S}] {min(b + args.batch_size, len(todo))}"
            f"/{len(todo)} done, {time.time() - t0:.0f}s", flush=True)
  wall = time.time() - t0

  done = load_done(gen_path)
  with open(os.path.join(args.output_dir, "responses.jsonl"), "w") as f:
    for r in rows:
      f.write(json.dumps({"prompt": r["prompt"], "response": done[r["key"]]["response"]},
                         ensure_ascii=False) + "\n")

  items = [done[r["key"]] for r in rows]
  n_gpu = max(torch.cuda.device_count(), 1)
  previous_sessions = []
  if os.path.exists(cfg_path):
    with open(cfg_path) as f:
      previous_sessions = json.load(f).get("sessions", [])
  config = {
      "args": vars(args),
      "resolved_commit": resolved_commit(model),
      "tokenizer_class": type(tokenizer).__name__,
      "chat_template_sha256": (hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
                               if tokenizer.chat_template else None),
      "generation": {k: v for k, v in gen_kwargs.items()},
      "checkpoint_generation_config": gen_cfg.to_dict(),
      "eos_token_ids": sorted(eos_ids),
      "device_map": getattr(model, "hf_device_map", None),
      "versions": {"python": platform.python_version(), "torch": torch.__version__,
                   "cuda": torch.version.cuda, "transformers": transformers.__version__,
                   "nvidia_driver": driver_version()},
      "gpus": gpu_info(),
      "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
      "host": platform.node(),
      "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
      # One entry per invocation, so resumed runs keep the earlier timings.
      "sessions": previous_sessions + [{
          "generated": len(todo), "wall_seconds": round(wall, 1),
          "gpu_hours": round(wall * n_gpu / 3600, 3), "num_gpus": n_gpu,
          "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
          "finished_at": datetime.datetime.now().isoformat(timespec="seconds")}],
      "summary": {
          "num_items": len(items),
          "truncated_at_max_new_tokens": sum(i["finish_reason"] == "length" for i in items),
          "removed_think_block": sum(i["removed_think_block"] for i in items),
          "unclosed_think": sum(i["unclosed_think"] for i in items),
          "empty_response": sum(not i["response"] for i in items),
          "mean_new_tokens": round(sum(i["num_new_tokens"] for i in items) / len(items), 1),
          "max_new_tokens_seen": max(i["num_new_tokens"] for i in items),
      },
  }
  with open(cfg_path, "w") as f:
    json.dump(config, f, indent=2, default=str)
  print(json.dumps(config["summary"], indent=2))
  print(json.dumps(config["sessions"][-1], indent=2))
  total_gpu_hours = sum(s["gpu_hours"] for s in config["sessions"])
  print(f"total GPU-hours over {len(config['sessions'])} session(s): {total_gpu_hours:.3f}")


if __name__ == "__main__":
  main()
