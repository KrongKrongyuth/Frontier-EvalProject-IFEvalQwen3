# Scorer validation: IFEval on the bundled GPT-4 responses

Goal: confirm the local scorer reproduces the paper's GPT-4 numbers before
scoring any new model, and measure how much the scorer itself varies.

## Contents

| Path | What it is |
|---|---|
| `gpt4_aligned.jsonl` | `data/input_response_data_gpt4_20231107_145030.jsonl` with one prompt replaced (see below); responses unchanged |
| `original/run01..run12/` | 12 scorer runs with the **original** `instructions.py` (git HEAD below) |
| `fixed/run01..run12/` | 12 scorer runs with the `LetterFrequencyChecker` fix (`fix.patch`) |
| `seeded/run01..run12/` | 12 scorer runs with `fix.patch` + `seed.patch` (langdetect seeded), made on the cluster env (Python 3.11, see `requirements-lock.txt` in `generation/`) |
| `fix.patch` | The diff applied to `instructions.py` for the `fixed` runs |
| `seed.patch` | The further diff for the `seeded` runs: `langdetect.DetectorFactory.seed = 0` |
| `environment.txt` | Python version, `pip freeze` of the scoring venv, git HEAD |
| `summarize.py` | Recomputes the table below from the run folders |

Each run folder has `eval_results_strict.jsonl`, `eval_results_loose.jsonl`
and the scorer's `log.txt` (log paths point to the scratch directory the runs
were made in).

## Results

| Metric | Original, 12 runs (min - max) | Fixed, 12 runs | Seeded, 12 runs | Paper (GPT-4) |
|---|---|---|---|---|
| Prompt-level strict | 76.89 - 77.08% | 77.08% | 77.08% | 76.89% |
| Instruction-level strict | 83.57 - 83.69% | 83.69% | 83.69% | 83.57% |
| Prompt-level loose | 79.30 - 79.67% | 79.67% | 79.67% | 79.30% |
| Instruction-level loose | 85.37 - 85.61% | 85.61% | 85.61% | 85.37% |
| Items whose verdict changes between runs | 2 | 0 | 0 | |

All 12 `fixed` runs produce byte-identical output files, and so do all 12
`seeded` runs; `seeded` is byte-identical to `fixed` on GPT-4, so the seed
changes no GPT-4 verdict.

## Issues found

1. **`requirements.txt` names `absl`**, which does not exist on PyPI; the
   package is `absl-py`. nltk's `punkt` / `punkt_tab` data must be downloaded
   separately.
2. **Prompt mismatch, key 2785.** `input_data.jsonl` asks for "at least 3
   placeholders" (`num_placeholders: 3`); the GPT-4 responses were generated
   for an older wording, "at least one placeholder", so `evaluation_main` fails
   with `KeyError`. `gpt4_aligned.jsonl` uses the current prompt text with
   GPT-4's original response, so this item is scored against a requirement
   (3 placeholders) GPT-4 was never given.
3. **Non-deterministic `keywords:letter_frequency`.** Keys 1122 (`letter: '#'`)
   and 1129 (`letter: '!'`) give a symbol, not a-z. The original checker
   silently replaced it with `random.choice(string.ascii_letters)` on every
   run, so it counted a random letter. Counting the intended symbol, GPT-4
   passes both (4 `#`, need >= 4; 10 `!`, need >= 6). The paper's numbers
   equal the run where both items happened to fail.

4. **Non-deterministic language detection.** `change_case:english_capital`,
   `change_case:english_lowercase` and `language:response_language` call
   `langdetect.detect()`, which samples n-grams at random and is unseeded.
   GPT-4's responses are long enough that this never showed up above, but
   short Qwen3 answers did: across byte-identical greedy repeats, 0-2 items
   per model size changed verdict. Unseeded, `"seaside haven properties"` is
   detected as Spanish 170 / 200 times and English 30 / 200; `"inscriptions"`
   is French 199 / 200. `seed.patch` fixes the seed so each text always maps
   to the same language (tests in `instructions_test.py`). It does not make
   langdetect *right* on one- or three-word answers: such items are still
   judged by a coin the seed has fixed, which is a validity limit of these
   instruction types worth naming in the findings.

## Reproduce

From the parent of `instruction_following_eval/` (the `google-research` repo
root), with `absl-py langdetect nltk immutabledict` installed and nltk `punkt`
data available:

```bash
python3 -m instruction_following_eval.evaluation_main --input_data=./instruction_following_eval/data/input_data.jsonl --input_response_data=./instruction_following_eval/results/scorer_validation/gpt4_aligned.jsonl --output_dir=/path/to/out
```

Run with and without `fix.patch` applied to `instructions.py`, then:

```bash
python3 instruction_following_eval/results/scorer_validation/summarize.py
```
