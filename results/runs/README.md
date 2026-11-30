# Raw runs

One folder per run: `Qwen3-<size>/<run>/`, copied from the cluster on 2026-11-30.
The `*.jsonl` files are gzipped (`zcat` or `gzip -d` to read them). Smoke-test runs are not included.

## Files in a run folder

| File | What it is |
|---|---|
| `input_data_used.jsonl.gz` | The 541 IFEval prompts exactly as fed to the run |
| `generations.jsonl.gz` | One row per prompt: `prompt`, `chat_input` (the exact final string the model saw, after the chat template), `raw_output` (including any `<think>` block), `response` (what was scored), `num_new_tokens`, `finish_reason` |
| `responses.jsonl.gz` | `{prompt, response}` pairs passed to the IFEval scorer |
| `eval_results_strict.jsonl.gz`, `eval_results_loose.jsonl.gz` | Scorer output per prompt |
| `run_config.json` | Model id and pinned revision, dtype, decoding settings, batch size, GPU, per-session GPU-hours, and a summary (empty responses, truncation, mean tokens) |
| `SOURCE_VERSION.txt`, `SCORER_VERSION.txt`, `pip_freeze.txt` | Code and library versions used to generate and to score |
| `slurm-*.out`, `score.log` | Job and scorer logs |
| `superseded_scores/` | Scores from before the scorer fixes, kept for comparison |

## Runs

| Run name | Meaning |
|---|---|
| `greedy_r1..r3` | Plain mode (thinking off), greedy, max 2048 new tokens, repeated 3 times |
| `thinking_greedy_r1` | Thinking on, greedy, max 8192 new tokens |
| `thinking_greedy_r1_cap2048_sim`, `_cap4096_sim` | The 8192 run truncated to 2048 / 4096 tokens (`generation/simulate_token_caps.py`) |
| `thinking_greedy_cap2048` (0.6B) | A real run at a 2048 cap, used to check the simulation |
| `thinking_b16_partial` | Partial thinking run at batch 16, used to measure the batch-size effect |
| `plain_sample_s0..s2`, `thinking_sample_s0..s2` | Qwen's recommended sampling settings, seeds 0–2 |

Summary statistics computed from these folders are in `../stats/`.
