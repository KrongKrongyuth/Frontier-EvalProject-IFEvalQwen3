# IFEval on Qwen3 (0.6B–32B) on V100 GPUs

A class project that measures how well six sizes of Qwen3 follow verifiable
instructions on [IFEval](https://arxiv.org/abs/2311.07911) (Zhou et al., 2023),
with thinking mode off and on, on V100 32 GB GPUs.

**Report (slides):** [`report/Qwen3_IFEval_Report.pdf`](report/Qwen3_IFEval_Report.pdf)

The repository contains the IFEval code from
[google-research/google-research](https://github.com/google-research/google-research/tree/master/instruction_following_eval)
(first commit, unchanged; its README is now [`IFEVAL_README.md`](IFEVAL_README.md)),
plus everything needed to re-run or re-check our numbers:

- two scorer fixes, with tests
- a generation harness that pins every setting
- the raw output of every run
- the scripts that produce every table in the report

## Headline results

Prompt-level strict accuracy (%, the primary metric), 541 prompts, greedy
decoding, fp16. Brackets give the 95% bootstrap CI. Greedy runs were repeated
3 times and were byte-identical each time.

| Model | Thinking off | Thinking on (cap 8192) |
|---|---|---|
| Qwen3-0.6B | 59.3 [55.1, 63.4] | 58.2 [54.0, 62.3] |
| Qwen3-1.7B | 68.8 [64.9, 72.6] | 70.4 [66.5, 74.3] |
| Qwen3-4B | 79.5 [76.0, 82.8] | 81.0 [77.6, 84.1] |
| Qwen3-8B | 82.8 [79.7, 86.0] | 82.4 [79.1, 85.6] |
| Qwen3-14B | 86.5 [83.7, 89.3] | 86.7 [83.7, 89.5] |
| Qwen3-32B | 84.1 [81.0, 87.1] | not run |
| *Paper: GPT-4* | *76.89* | |
| *Paper: PaLM 2 S* | *43.07* | |

- **Size:** adjacent sizes differ significantly only from 0.6B to 1.7B and from 1.7B to 4B (paired t-test, Holm-corrected).
- **Thinking under greedy decoding:** no significant difference from thinking off at any size. Thinking costs 5–11× the GPU-hours, and 11–32 prompts per size loop until the token cap and return nothing.
- **Thinking under Qwen's recommended sampling** (3 seeds, an exploratory follow-up): thinking leads by 1–4 points, significant at 0.6B (+4.1) and 4B (+3.3).
- **Comparison with the paper:** the difference from the paper's GPT-4 is confounded with model family and training era, scale, precision, chat template, decoding and scorer version. It should not be read as an effect of size alone.

All four metrics, per-instruction-type results and the statistical tests are
in [`results/stats/`](results/stats).

## Repository layout

| Path | What it is |
|---|---|
| `instructions.py`, `evaluation_*.py`, `data/` | IFEval scorer and prompts (upstream), with two fixes in `instructions.py` (see below) |
| `generation/generate.py` | Generates responses for one model: pinned revision, fp16, SDPA, greedy by default, Qwen chat template without a system prompt |
| `generation/submit.sh` | **One-command entry point** on Slurm: generates and then scores one run |
| `generation/run_generate.sbatch` | The Slurm job that `submit.sh` submits |
| `generation/rescore.sh` | Re-scores finished runs without regenerating them |
| `generation/*.py` (other) | Analysis: summaries, repeats, paired tests, bootstrap CIs, token-cap simulation, sampling vs greedy |
| `generation/requirements-lock.txt` | Exact package versions used (Python 3.11) |
| `results/runs/` | Raw output of all 67 runs (see [`results/runs/README.md`](results/runs/README.md)) |
| `results/stats/` | Summary tables used in the report |
| `results/scorer_validation/` | Scorer checked against the paper's GPT-4 responses |
| `report/Qwen3_IFEval_Report.pdf` | The project report (slides) |

## What is pinned

| Setting | Value |
|---|---|
| Models | `Qwen/Qwen3-{0.6B,1.7B,4B,8B,14B,32B}`, the post-trained chat models (not `-Base`), at the commits in `generation/submit.sh` |
| Precision / attention | fp16 (V100 has no bf16), SDPA |
| Prompt | `tokenizer.apply_chat_template` with the IFEval prompt as the only user turn, no system prompt, `enable_thinking` on or off. The exact final string of every prompt is saved as `chat_input` in `generations.jsonl` |
| Decoding | Greedy. Max new tokens: 2048 with thinking off, 8192 with thinking on |
| Batch size | Plain: 32 / 32 / 16 / 16 / 8 / 8 (0.6B → 32B). Thinking: 8, except 6 for 8B |
| GPUs | 1× V100 32 GB up to 8B, 2× for 14B, 4× for 32B |
| Scoring | The IFEval scorer in this repo. Each run records the sha256 of every scorer file in `SCORER_VERSION.txt` |

Batch size can change greedy output slightly (padding changes the numerics).
To reproduce a run byte for byte, use the batch size recorded in its
`run_config.json`.

## Reproduce

### 1. Re-check the numbers from the stored runs (no GPU, about a minute)

```bash
git clone https://github.com/KrongKrongyuth/Frontier-EvalProject-IFEvalQwen3.git instruction_following_eval
cd instruction_following_eval
python -m venv .venv && . .venv/bin/activate
pip install numpy==1.26.4 absl-py==2.5.1 langdetect==1.0.9 nltk==3.10.4 immutabledict==4.3.1   # no torch needed
cp -r results/runs /tmp/ifeval_runs && gunzip -r /tmp/ifeval_runs

python generation/summarize_runs.py /tmp/ifeval_runs greedy_r1        # 4 metrics, truncation, GPU-h, per-type table
python generation/compare_repeats.py /tmp/ifeval_runs greedy_r        # are r1, r2, r3 identical?
python generation/bootstrap_ci.py /tmp/ifeval_runs /tmp/bootstrap_ci  # 95% CIs for all runs
python generation/paired_tests.py /tmp/ifeval_runs /tmp/paired_tests  # size and thinking-vs-plain tests
python generation/compare_sampling.py /tmp/ifeval_runs /tmp/sampling  # sampling vs greedy
python generation/compare_token_caps.py /tmp/ifeval_runs /tmp/caps    # 2048 / 4096 / 8192 caps
```

Compare the outputs with `results/stats/`. The first command should print
59.3, 68.8, 79.5, 82.8, 86.5 and 84.1 for prompt-level strict.

To re-score the stored responses with the scorer (this needs the nltk
`punkt` data: `python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"`),
run this from the folder **above** the repo:

```bash
python -m instruction_following_eval.evaluation_main \
  --input_data /tmp/ifeval_runs/Qwen3-4B/greedy_r1/input_data_used.jsonl \
  --input_response_data /tmp/ifeval_runs/Qwen3-4B/greedy_r1/responses.jsonl \
  --output_dir /tmp/rescored_4b
```

### 2. Regenerate on a Slurm cluster (one command per run)

`run_generate.sbatch` runs the scorer as `python -m instruction_following_eval...`,
so the repo must be cloned into a folder named `instruction_following_eval`
inside `$IFEVAL_ROOT`.

```bash
export IFEVAL_ROOT=/path/to/ifeval            # holds runs/, env/ and the clone
cd $IFEVAL_ROOT
git clone https://github.com/KrongKrongyuth/Frontier-EvalProject-IFEvalQwen3.git instruction_following_eval
python3.11 -m venv env && env/bin/pip install --extra-index-url https://download.pytorch.org/whl/cu121 \
  -r instruction_following_eval/generation/requirements-lock.txt     # torch 2.5.1+cu121
# Download each model at its pinned commit into $HF_HUB_CACHE (jobs run with HF_HUB_OFFLINE=1):
env/bin/huggingface-cli download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
```

Edit the `#SBATCH --partition` / `--account` lines in
`generation/run_generate.sbatch` for your cluster, then set `HF_HUB_CACHE`
and `NLTK_DATA` if the defaults there don't apply. Each command below is
one full run (generate, then score):

```bash
cd instruction_following_eval/generation
./submit.sh 4B greedy_r1                                                  # thinking off, greedy
./submit.sh 4B thinking_greedy_r1 --enable_thinking --max_new_tokens 8192 --batch_size 8
./submit.sh 4B thinking_sample_s0 --enable_thinking --max_new_tokens 8192 --batch_size 8 \
  --do_sample --temperature 0.6 --top_p 0.95 --top_k 20 --min_p 0 --seed 0
./submit.sh 4B plain_sample_s0 --do_sample --temperature 0.7 --top_p 0.8 --top_k 20 --min_p 0 --seed 0
./submit.sh 0.6B smoke --limit 20                                         # quick test on 20 prompts
```

Output goes to `$IFEVAL_ROOT/runs/Qwen3-<size>/<run>/`. `generate.py`
resumes an interrupted run. Sampling reseeds each batch from the seed and the
prompt keys in that batch, so a resumed run draws the same random numbers.

### 3. Without Slurm

```bash
python generation/generate.py --model Qwen/Qwen3-4B \
  --revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --input_data data/input_data.jsonl --output_dir /tmp/run_4b --batch_size 16
```

Then score as in step 1, using `/tmp/run_4b`.

## Changes to the IFEval scorer

Both changes are in `instructions.py`, with tests in `instructions_test.py`.

1. **`LetterFrequencyChecker`:** when an instruction asks to count a symbol
   such as `#` or `!`, the original code counted a randomly chosen letter
   instead.
2. **`langdetect` seeded** (`DetectorFactory.seed = 0`): without a seed, the
   same response could get a different language verdict on each run. This
   changed 0–2 prompts per model size.

Validation is in `results/scorer_validation/`, run on the paper's own GPT-4
responses. The original scorer gives 76.89–77.08% prompt-level strict across
12 runs. The fixed scorer gives 77.08% every time. The paper reports 76.89%.
The letter_frequency fix accounts for the whole difference.

## Known limitations

- **Greedy decoding:** used for the main runs as the project requires, though
  Qwen recommends sampling for thinking mode. The sampling follow-up shows
  greedy understates thinking.
- **Numerics:** fp16 rather than bf16. Batch size differs between modes and
  can change greedy output.
- **Language checker:** when `langdetect` cannot decide, the check counts as
  passed.
- **Primary metric:** prompt-level strict was chosen after the first results
  were seen. All four metrics are reported.
- **Not done:** no rewording (paraphrase) robustness test, no contamination
  test, and 32B thinking was not run.
