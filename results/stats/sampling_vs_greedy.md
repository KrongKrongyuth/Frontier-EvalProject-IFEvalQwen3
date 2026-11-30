## Scores

Sampling rows: mean ± SD over 3 seeds (per-seed values in the JSON). Empty / at-cap / tokens / GPU-h for sampling are per-seed means.

| size | mode | decoding | P-strict | I-strict | P-loose | I-loose | empty | at cap | mean tokens | GPU-h |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.6B | plain | greedy | 59.3 | 68.7 | 63.6 | 72.5 | 0 | 25 | 250 | 0.6 |
| 0.6B | plain | sampling | 55.8 ± 1.0 | 66.9 ± 0.4 | 60.9 ± 0.4 | 71.0 ± 0.5 | 0.0 | 15.7 | 216 | 0.5 |
| 0.6B | thinking | greedy | 58.2 | 66.4 | 60.4 | 69.1 | 26 | 43 | 1190 | 4.9 |
| 0.6B | thinking | sampling | 60.0 ± 0.6 | 69.7 ± 0.6 | 63.6 ± 0.2 | 72.9 ± 0.2 | 2.7 | 13.7 | 787 | 2.6 |
| 1.7B | plain | greedy | 68.8 | 76.5 | 73.0 | 79.9 | 0 | 29 | 365 | 0.6 |
| 1.7B | plain | sampling | 68.6 ± 0.6 | 76.8 ± 0.3 | 72.2 ± 0.8 | 79.9 ± 0.2 | 0.0 | 25.3 | 361 | 0.6 |
| 1.7B | thinking | greedy | 70.4 | 76.1 | 73.4 | 78.9 | 32 | 53 | 1697 | 6.1 |
| 1.7B | thinking | sampling | 70.4 ± 1.4 | 77.1 ± 0.9 | 74.1 ± 1.8 | 80.4 ± 1.5 | 10.3 | 27.0 | 1417 | 4.9 |
| 4B | plain | greedy | 79.5 | 85.5 | 82.6 | 87.8 | 0 | 15 | 370 | 0.9 |
| 4B | plain | sampling | 80.3 ± 1.0 | 86.1 ± 0.7 | 84.0 ± 0.8 | 88.5 ± 0.7 | 0.0 | 10.3 | 356 | 0.9 |
| 4B | thinking | greedy | 81.0 | 85.1 | 83.7 | 87.1 | 32 | 39 | 1503 | 10.3 |
| 4B | thinking | sampling | 83.6 ± 1.3 | 88.4 ± 1.1 | 86.6 ± 1.4 | 90.4 ± 1.1 | 3.7 | 9.0 | 1138 | 5.0 |
| 8B | plain | greedy | 82.8 | 88.4 | 86.0 | 90.4 | 0 | 18 | 378 | 1.2 |
| 8B | plain | sampling | 83.4 ± 0.5 | 88.7 ± 0.1 | 86.5 ± 0.8 | 90.8 ± 0.5 | 0.0 | 14.0 | 371 | 1.1 |
| 8B | thinking | greedy | 82.4 | 86.1 | 85.0 | 87.8 | 24 | 26 | 1241 | 6.9 |
| 8B | thinking | sampling | 85.2 ± 0.3 | 89.1 ± 0.2 | 87.9 ± 0.9 | 91.0 ± 0.6 | 8.7 | 13.0 | 1121 | 5.4 |
| 14B | plain | greedy | 86.5 | 90.9 | 89.6 | 92.9 | 0 | 8 | 347 | 3.2 |
| 14B | plain | sampling | 85.3 ± 0.3 | 90.0 ± 0.2 | 88.3 ± 0.5 | 92.0 ± 0.3 | 0.0 | 5.7 | 346 | 3.1 |
| 14B | thinking | greedy | 86.7 | 89.9 | 89.1 | 91.5 | 11 | 14 | 1010 | 16.5 |
| 14B | thinking | sampling | 86.4 ± 1.1 | 90.6 ± 0.8 | 88.9 ± 0.7 | 92.3 ± 0.4 | 5.0 | 6.7 | 906 | 11.5 |

## Sampling minus greedy, non-thinking (prompt-strict, Holm over 5 sizes)

| size | Δ (pts) | 95% CI | t | p | p (Holm) |
|---|---|---|---|---|---|
| 0.6B | -3.5 | [-6.2, -0.8] | -2.59 | 0.00997 | 0.0499 * |
| 1.7B | -0.2 | [-2.3, +2.0] | -0.17 | 0.866 | 1 |
| 4B | +0.9 | [-1.1, +2.8] | 0.86 | 0.388 | 1 |
| 8B | +0.6 | [-1.3, +2.5] | 0.63 | 0.529 | 1 |
| 14B | -1.2 | [-2.6, +0.2] | -1.66 | 0.0969 | 0.388 |

## Sampling minus greedy, thinking (prompt-strict, Holm over 5 sizes)

| size | Δ (pts) | 95% CI | t | p | p (Holm) |
|---|---|---|---|---|---|
| 0.6B | +1.7 | [-1.2, +4.7] | 1.15 | 0.25 | 0.751 |
| 1.7B | -0.1 | [-2.7, +2.6] | -0.05 | 0.963 | 1 |
| 4B | +2.6 | [+0.3, +5.0] | 2.20 | 0.0283 | 0.141 |
| 8B | +2.7 | [+0.3, +5.1] | 2.20 | 0.0285 | 0.141 |
| 14B | -0.3 | [-2.1, +1.5] | -0.34 | 0.731 | 1 |

## Thinking minus non-thinking, both sampled (prompt-strict, Holm over 5 sizes)

| size | Δ (pts) | 95% CI | t | p | p (Holm) |
|---|---|---|---|---|---|
| 0.6B | +4.1 | [+1.2, +7.0] | 2.78 | 0.00558 | 0.0279 * |
| 1.7B | +1.8 | [-1.2, +4.8] | 1.18 | 0.24 | 0.479 |
| 4B | +3.3 | [+0.9, +5.6] | 2.73 | 0.00651 | 0.0279 * |
| 8B | +1.7 | [-0.3, +3.8] | 1.65 | 0.1 | 0.301 |
| 14B | +1.0 | [-0.9, +3.0] | 1.05 | 0.293 | 0.479 |

Paired t-test over 541 prompts on the seed-averaged pass rate. `*` = p < 0.05 after Holm. Exploratory follow-up, added after the greedy results were seen.
