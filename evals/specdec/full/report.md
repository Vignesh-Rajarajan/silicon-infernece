# Speculative decoding results

270 generations. Sample sizes are tiny: read these as directions, not measurements.

## Speed and acceptance

`a8` drafts up to 8 tokens adaptively. Tokens per round counts drafting rounds only, so it is
not meaningful for `a8`, which also takes plain steps.

| Workload | k | n | tok/s | vs baseline | 95% interval | accepted / drafted | tokens per round | draft s | verify s | rollback s |
|---|---|---|---|---|---|---|---|---|---|---|
| code | 0 | 15 | 3.05 | 1.00x | - | - | - | 0.0 | 1110.2 | 0.0 |
| code | 2 | 15 | 3.15 | 1.03x | 1.01-1.06 | 2221/2374 (94%) | 2.87 | 57.2 | 1016.8 | 1.1 |
| code | 4 | 15 | 4.42 | 1.45x | 1.39-1.50 | 2667/2997 (89%) | 4.56 | 57.4 | 707.2 | 1.4 |
| code | 6 | 15 | 5.58 | 1.83x | 1.74-1.94 | 2861/3374 (85%) | 6.08 | 59.8 | 544.1 | 1.6 |
| code | 8 | 15 | 6.56 | 2.15x | 2.01-2.31 | 2979/3688 (81%) | 7.45 | 62.2 | 450.6 | 1.7 |
| code | a8 | 15 | 6.16 | 2.02x | 1.88-2.17 | 2798/3389 (83%) | 7.60 | 61.0 | 484.9 | 1.5 |
| creative | 0 | 15 | 3.15 | 1.00x | - | - | - | 0.0 | 912.5 | 0.0 |
| creative | 2 | 15 | 2.02 | 0.64x | 0.62-0.66 | 1343/3080 (44%) | 1.87 | 52.2 | 1373.2 | 12.0 |
| creative | 4 | 15 | 2.13 | 0.68x | 0.65-0.71 | 1543/5335 (29%) | 2.15 | 74.2 | 1267.4 | 14.4 |
| creative | 6 | 15 | 2.06 | 0.65x | 0.62-0.69 | 1543/7798 (20%) | 2.17 | 104.5 | 1274.7 | 15.5 |
| creative | 8 | 15 | 2.04 | 0.65x | 0.61-0.69 | 1589/10231 (16%) | 2.22 | 136.7 | 1267.7 | 15.7 |
| creative | a8 | 15 | 2.82 | 0.90x | 0.89-0.90 | 27/176 (15%) | 2.23 | 41.6 | 987.4 | 0.3 |
| factual | 0 | 15 | 3.09 | 1.00x | - | - | - | 0.0 | 378.8 | 0.0 |
| factual | 2 | 15 | 2.25 | 0.73x | 0.69-0.77 | 614/1148 (53%) | 2.07 | 19.6 | 496.9 | 3.6 |
| factual | 4 | 15 | 2.46 | 0.80x | 0.71-0.91 | 733/1874 (39%) | 2.56 | 26.5 | 445.0 | 4.6 |
| factual | 6 | 15 | 2.44 | 0.79x | 0.70-0.91 | 777/2618 (30%) | 2.78 | 35.8 | 439.3 | 5.0 |
| factual | 8 | 15 | 2.56 | 0.83x | 0.75-0.93 | 798/3359 (24%) | 2.90 | 43.5 | 409.1 | 5.0 |
| factual | a8 | 15 | 2.82 | 0.91x | 0.88-0.96 | 163/592 (28%) | 3.20 | 20.3 | 393.2 | 0.9 |

## Acceptance by draft position

Accepted / checked. A position is checked only if every earlier one was accepted.

- code, k=2: 95%, 96%
- code, k=4: 94%, 96%, 96%, 97%
- code, k=6: 94%, 95%, 96%, 96%, 97%, 97%
- code, k=8: 93%, 95%, 96%, 96%, 97%, 97%, 97%, 99%
- code, k=a8: 94%, 95%, 96%, 97%, 96%, 97%, 96%, 99%
- creative, k=2: 56%, 56%
- creative, k=4: 55%, 58%, 57%, 53%
- creative, k=6: 57%, 52%, 53%, 53%, 46%, 62%
- creative, k=8: 57%, 55%, 54%, 52%, 51%, 67%, 47%, 56%
- creative, k=a8: 50%, 64%, 71%, 40%, 50%, 100%, 0%, -
- factual, k=2: 63%, 69%
- factual, k=4: 63%, 67%, 71%, 69%
- factual, k=6: 62%, 67%, 72%, 67%, 74%, 73%
- factual, k=8: 62%, 67%, 71%, 67%, 76%, 68%, 72%, 65%
- factual, k=a8: 65%, 67%, 75%, 75%, 78%, 86%, 75%, 67%

## Quality

| Workload | k | score | perplexity of its output (target) |
|---|---|---|---|
| code | 0 | 11/15 tests passed | 1.024 |
| code | 2 | 11/15 tests passed | 1.024 |
| code | 4 | 11/15 tests passed | 1.024 |
| code | 6 | 11/15 tests passed | 1.024 |
| code | 8 | 11/15 tests passed | 1.024 |
| code | a8 | 11/15 tests passed | 1.024 |
| creative | 0 | MTLD 87, 192 tokens | 1.987 |
| creative | 2 | MTLD 84, 194 tokens | 2.023 |
| creative | 4 | MTLD 99, 194 tokens | 1.943 |
| creative | 6 | MTLD 80, 192 tokens | 1.957 |
| creative | 8 | MTLD 106, 194 tokens, judge prefers it over baseline 50% of 30 | 1.981 |
| creative | a8 | MTLD 82, 194 tokens, judge prefers it over baseline 50% of 30 | 1.970 |
| factual | 0 | 9/15 answers matched | 1.449 |
| factual | 2 | 9/15 answers matched | 1.449 |
| factual | 4 | 9/15 answers matched | 1.449 |
| factual | 6 | 9/15 answers matched | 1.449 |
| factual | 8 | 9/15 answers matched | 1.449 |
| factual | a8 | 9/15 answers matched | 1.449 |

## Perplexity on fixed reference text

| Workload | tokens | target | draft |
|---|---|---|---|
| code | 8073 | 2.79 | 3.51 |
| creative | 825 | 39.78 | 86.68 |
| factual | 785 | 15.41 | 30.81 |

## Greedy runs that differ from the baseline

Margin is the gap between the top two target logits where they first differ. A small gap points to rounding between batched and single-token kernels, a large one to a bug.

0 of 150 greedy speculative runs differ.

