Primary metric: **prompt-strict**. Paired t-test over n = 541 prompts (df = 540).

## Size: larger minus next smaller (non-thinking, greedy_r1)

### Primary (prompt-strict), Holm over the 5 tests in this family

| A vs B | metric | A % | B % | Δ (pts) | 95% CI | t | p | p (Holm) | A-only / B-only | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.7B vs 0.6B | prompt-strict | 68.8 | 59.3 | +9.4 | [+5.2, +13.7] | 4.37 | 1.52e-05 | 6.07e-05 * | 96 / 45 | 2.1e-05 |
| 4B vs 1.7B | prompt-strict | 79.5 | 68.8 | +10.7 | [+6.8, +14.7] | 5.34 | 1.38e-07 | 6.88e-07 * | 91 / 33 | 1.86e-07 |
| 8B vs 4B | prompt-strict | 82.8 | 79.5 | +3.3 | [+0.3, +6.4] | 2.13 | 0.0338 | 0.0675 | 45 / 27 | 0.0444 |
| 14B vs 8B | prompt-strict | 86.5 | 82.8 | +3.7 | [+0.7, +6.7] | 2.40 | 0.0167 | 0.0501 | 45 / 25 | 0.0225 |
| 32B vs 14B | prompt-strict | 84.1 | 86.5 | -2.4 | [-5.1, +0.3] | -1.73 | 0.0851 | 0.0851 | 22 / 35 | 0.111 |

### Secondary (descriptive, unadjusted p; not used for significance claims)

| A vs B | metric | A % | B % | Δ (pts) | 95% CI | t | p | A-only / B-only | McNemar p |
|---|---|---|---|---|---|---|---|---|---|
| 1.7B vs 0.6B | instruction-strict | 76.5 | 68.7 | +7.8 | [+4.6, +11.0] | 4.72 | 2.99e-06 | 116 / 54 |  |
| 1.7B vs 0.6B | prompt-loose | 73.0 | 63.6 | +9.4 | [+5.3, +13.5] | 4.50 | 8.32e-06 | 92 / 41 | 1.15e-05 |
| 1.7B vs 0.6B | instruction-loose | 79.9 | 72.5 | +7.3 | [+4.2, +10.4] | 4.67 | 3.76e-06 | 107 / 49 |  |
| 4B vs 1.7B | instruction-strict | 85.5 | 76.5 | +9.0 | [+5.9, +12.1] | 5.67 | 2.32e-08 | 99 / 34 |  |
| 4B vs 1.7B | prompt-loose | 82.6 | 73.0 | +9.6 | [+5.7, +13.5] | 4.84 | 1.66e-06 | 86 / 34 | 2.28e-06 |
| 4B vs 1.7B | instruction-loose | 87.8 | 79.9 | +7.9 | [+4.8, +11.0] | 5.00 | 7.78e-07 | 94 / 36 |  |
| 8B vs 4B | instruction-strict | 88.4 | 85.5 | +2.9 | [+0.7, +5.1] | 2.60 | 0.00953 | 53 / 30 |  |
| 8B vs 4B | prompt-loose | 86.0 | 82.6 | +3.3 | [+0.5, +6.2] | 2.29 | 0.0221 | 40 / 22 | 0.03 |
| 8B vs 4B | instruction-loose | 90.4 | 87.8 | +2.6 | [+0.6, +4.7] | 2.54 | 0.0115 | 45 / 25 |  |
| 14B vs 8B | instruction-strict | 90.9 | 88.4 | +2.5 | [+0.4, +4.6] | 2.34 | 0.0195 | 45 / 27 |  |
| 14B vs 8B | prompt-loose | 89.6 | 86.0 | +3.7 | [+0.9, +6.5] | 2.60 | 0.0097 | 40 / 20 | 0.0135 |
| 14B vs 8B | instruction-loose | 92.9 | 90.4 | +2.5 | [+0.5, +4.5] | 2.50 | 0.0126 | 40 / 22 |  |
| 32B vs 14B | instruction-strict | 89.0 | 90.9 | -1.9 | [-3.8, -0.0] | -1.97 | 0.0488 | 24 / 39 |  |
| 32B vs 14B | prompt-loose | 87.8 | 89.6 | -1.8 | [-4.4, +0.7] | -1.44 | 0.149 | 19 / 29 | 0.193 |
| 32B vs 14B | instruction-loose | 91.6 | 92.9 | -1.3 | [-3.1, +0.4] | -1.48 | 0.138 | 21 / 31 |  |

## Thinking minus non-thinking, same size

### Primary (prompt-strict), Holm over the 5 tests in this family

| A vs B | metric | A % | B % | Δ (pts) | 95% CI | t | p | p (Holm) | A-only / B-only | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.6B think vs 0.6B plain | prompt-strict | 58.2 | 59.3 | -1.1 | [-5.1, +2.9] | -0.54 | 0.587 | 1 | 58 / 64 | 0.651 |
| 1.7B think vs 1.7B plain | prompt-strict | 70.4 | 68.8 | +1.7 | [-2.2, +5.5] | 0.85 | 0.398 | 1 | 61 / 52 | 0.452 |
| 4B think vs 4B plain | prompt-strict | 81.0 | 79.5 | +1.5 | [-1.7, +4.7] | 0.91 | 0.366 | 1 | 43 / 35 | 0.428 |
| 8B think vs 8B plain | prompt-strict | 82.4 | 82.8 | -0.4 | [-3.5, +2.8] | -0.23 | 0.819 | 1 | 37 / 39 | 0.909 |
| 14B think vs 14B plain | prompt-strict | 86.7 | 86.5 | +0.2 | [-2.4, +2.7] | 0.14 | 0.887 | 1 | 25 / 24 | 1 |

### Secondary (descriptive, unadjusted p; not used for significance claims)

| A vs B | metric | A % | B % | Δ (pts) | 95% CI | t | p | A-only / B-only | McNemar p |
|---|---|---|---|---|---|---|---|---|---|
| 0.6B think vs 0.6B plain | instruction-strict | 66.4 | 68.7 | -2.3 | [-5.5, +1.0] | -1.37 | 0.172 | 72 / 88 |  |
| 0.6B think vs 0.6B plain | prompt-loose | 60.4 | 63.6 | -3.1 | [-7.1, +0.8] | -1.57 | 0.116 | 50 / 67 | 0.139 |
| 0.6B think vs 0.6B plain | instruction-loose | 69.1 | 72.5 | -3.5 | [-6.7, -0.3] | -2.14 | 0.0329 | 59 / 87 |  |
| 1.7B think vs 1.7B plain | instruction-strict | 76.1 | 76.5 | -0.4 | [-3.6, +2.8] | -0.22 | 0.826 | 67 / 66 |  |
| 1.7B think vs 1.7B plain | prompt-loose | 73.4 | 73.0 | +0.4 | [-3.6, +4.3] | 0.18 | 0.854 | 60 / 58 | 0.927 |
| 1.7B think vs 1.7B plain | instruction-loose | 78.9 | 79.9 | -1.0 | [-4.3, +2.3] | -0.57 | 0.568 | 66 / 66 |  |
| 4B think vs 4B plain | instruction-strict | 85.1 | 85.5 | -0.4 | [-2.9, +2.2] | -0.28 | 0.782 | 45 / 42 |  |
| 4B think vs 4B plain | prompt-loose | 83.7 | 82.6 | +1.1 | [-1.9, +4.1] | 0.72 | 0.474 | 38 / 32 | 0.55 |
| 4B think vs 4B plain | instruction-loose | 87.1 | 87.8 | -0.7 | [-3.2, +1.8] | -0.57 | 0.571 | 40 / 39 |  |
| 8B think vs 8B plain | instruction-strict | 86.1 | 88.4 | -2.3 | [-5.0, +0.4] | -1.65 | 0.0995 | 37 / 47 |  |
| 8B think vs 8B plain | prompt-loose | 85.0 | 86.0 | -0.9 | [-4.0, +2.1] | -0.59 | 0.553 | 33 / 38 | 0.635 |
| 8B think vs 8B plain | instruction-loose | 87.8 | 90.4 | -2.6 | [-5.3, +0.0] | -1.93 | 0.0536 | 33 / 45 |  |
| 14B think vs 14B plain | instruction-strict | 89.9 | 90.9 | -1.0 | [-3.1, +1.2] | -0.88 | 0.377 | 25 / 28 |  |
| 14B think vs 14B plain | prompt-loose | 89.1 | 89.6 | -0.6 | [-3.0, +1.9] | -0.44 | 0.662 | 22 / 25 | 0.771 |
| 14B think vs 14B plain | instruction-loose | 91.5 | 92.9 | -1.4 | [-3.5, +0.7] | -1.34 | 0.18 | 22 / 29 |  |

`*` = significant at 0.05 after Holm. A-only / B-only: prompts where only A (only B) is better (for instruction-level: follows more instructions). The primary metric was fixed after an earlier all-metrics analysis had been seen.
