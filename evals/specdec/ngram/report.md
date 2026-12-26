# Speculative decoding results

75 generations. Sample sizes are tiny: read these as directions, not measurements.

## Speed and acceptance

`a8` drafts up to 8 tokens adaptively. Tokens per round counts drafting rounds only, so it is
not meaningful for `a8`, which also takes plain steps.

| Workload | k | n | tok/s | vs baseline | 95% interval | accepted / drafted | tokens per round | draft s | verify s | rollback s |
|---|---|---|---|---|---|---|---|---|---|---|
| code | 0 | 5 | 3.06 | 1.00x | - | - | - | 0.0 | 391.2 | 0.0 |
| code | 7 | 5 | 7.25 | 2.37x | 2.04-2.82 | 1016/1322 (77%) | 6.38 | 22.1 | 140.4 | 0.8 |
| code | a7 | 5 | 6.92 | 2.26x | 1.89-2.76 | 981/1257 (78%) | 6.45 | 21.7 | 148.9 | 0.7 |
| code | h7 | 5 | 6.41 | 2.09x | 1.96-2.28 | 963/1404 (69%) | 5.79 | 18.5 | 165.5 | 1.2 |
| code | n7 | 5 | 3.75 | 1.22x | 1.15-1.28 | 351/588 (60%) | 5.18 | 0.0 | 318.6 | 0.6 |
| creative | 0 | 5 | 3.07 | 1.00x | - | - | - | 0.0 | 287.6 | 0.0 |
| creative | 7 | 5 | 2.53 | 0.83x | 0.77-0.88 | 486/2765 (18%) | 2.21 | 37.4 | 305.3 | 4.8 |
| creative | a7 | 5 | 2.90 | 0.95x | 0.87-1.07 | 21/210 (10%) | 1.70 | 14.5 | 301.6 | 0.3 |
| creative | h7 | 5 | 2.94 | 0.96x | 0.91-1.02 | 24/237 (10%) | 1.71 | 14.6 | 297.1 | 0.4 |
| creative | n7 | 5 | 3.20 | 1.04x | 0.98-1.14 | 2/19 (11%) | 1.67 | 0.0 | 275.3 | 0.0 |
| factual | 0 | 5 | 3.18 | 1.00x | - | - | - | 0.0 | 136.4 | 0.0 |
| factual | 7 | 5 | 3.56 | 1.12x | 1.02-1.28 | 299/1058 (28%) | 2.97 | 13.6 | 106.0 | 1.6 |
| factual | a7 | 5 | 3.27 | 1.03x | 0.96-1.12 | 157/532 (30%) | 3.07 | 9.9 | 121.7 | 0.9 |
| factual | h7 | 5 | 3.32 | 1.04x | 0.97-1.16 | 155/539 (29%) | 3.01 | 9.6 | 120.0 | 0.9 |
| factual | n7 | 5 | 3.06 | 0.96x | 0.94-0.99 | 2/28 (7%) | 1.50 | 0.0 | 142.0 | 0.0 |

## Acceptance by draft position

Accepted / checked. A position is checked only if every earlier one was accepted.

- code, k=7: 87%, 96%, 95%, 96%, 97%, 94%, 96%
- code, k=a7: 89%, 96%, 95%, 95%, 95%, 95%, 96%
- code, k=h7: 87%, 94%, 90%, 91%, 93%, 91%, 92%
- code, k=n7: 85%, 89%, 89%, 95%, 79%, 88%, 78%
- creative, k=7: 56%, 52%, 61%, 59%, 49%, 55%, 64%
- creative, k=a7: 47%, 14%, 50%, 100%, 100%, 100%, 100%
- creative, k=h7: 47%, 19%, 33%, 100%, 100%, 100%, 100%
- creative, k=n7: 67%, 0%, -, -, -, -, -
- factual, k=7: 61%, 67%, 75%, 76%, 77%, 74%, 80%
- factual, k=a7: 67%, 71%, 67%, 71%, 71%, 83%, 70%
- factual, k=h7: 66%, 67%, 71%, 71%, 71%, 83%, 70%
- factual, k=n7: 50%, 0%, -, -, -, -, -

## Quality

| Workload | k | score | perplexity of its output (target) |
|---|---|---|---|
| code | 0 | 4/5 tests passed | 1.033 |
| code | 7 | 4/5 tests passed | 1.033 |
| code | a7 | 4/5 tests passed | 1.033 |
| code | h7 | 4/5 tests passed | 1.033 |
| code | n7 | 4/5 tests passed | 1.033 |
| creative | 0 | MTLD 95, 177 tokens | 2.023 |
| creative | 7 | MTLD 88, 178 tokens | 1.960 |
| creative | a7 | MTLD 94, 184 tokens | 2.081 |
| creative | h7 | MTLD 98, 184 tokens | 2.057 |
| creative | n7 | MTLD 94, 177 tokens | 2.017 |
| factual | 0 | 3/5 answers matched | 1.487 |
| factual | 7 | 3/5 answers matched | 1.487 |
| factual | a7 | 3/5 answers matched | 1.486 |
| factual | h7 | 3/5 answers matched | 1.486 |
| factual | n7 | 3/5 answers matched | 1.486 |

## Perplexity on fixed reference text

| Workload | tokens | target | draft |
|---|---|---|---|
| code | 1491 | 2.68 | 3.49 |
| creative | 163 | 14.45 | 43.93 |
| factual | 137 | 18.93 | 39.08 |

## Greedy runs that differ from the baseline

Margin is the gap between the top two target logits where they first differ. A small gap points to rounding between batched and single-token kernels, a large one to a bug.

0 of 40 greedy speculative runs differ.

