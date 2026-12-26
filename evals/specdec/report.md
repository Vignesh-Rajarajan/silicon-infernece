# Speculative decoding results

54 generations. Sample sizes are tiny: read these as directions, not measurements.

## Speed and acceptance

`a8` drafts up to 8 tokens adaptively. Tokens per round counts drafting rounds only, so it is
not meaningful for `a8`, which also takes plain steps.

| Workload | k | n | tok/s | vs baseline | 95% interval | accepted / drafted | tokens per round | draft s | verify s | rollback s |
|---|---|---|---|---|---|---|---|---|---|---|
| code | 0 | 3 | 3.16 | 1.00x | - | - | - | 0.0 | 214.1 | 0.0 |
| code | 1 | 3 | 2.35 | 0.74x | 0.69-0.81 | 331/351 (94%) | 1.94 | 13.9 | 273.4 | 0.2 |
| code | 2 | 3 | 2.93 | 0.93x | 0.87-1.00 | 442/484 (91%) | 2.83 | 12.9 | 217.9 | 0.6 |
| code | 4 | 3 | 3.76 | 1.19x | 1.10-1.26 | 534/620 (86%) | 4.45 | 14.7 | 164.8 | 0.4 |
| code | 6 | 3 | 4.61 | 1.46x | 1.38-1.55 | 569/696 (82%) | 5.91 | 14.3 | 131.7 | 0.4 |
| code | 8 | 3 | 5.23 | 1.65x | 1.58-1.75 | 593/776 (76%) | 7.11 | 15.3 | 113.1 | 0.7 |
| creative | 0 | 3 | 3.81 | 1.00x | - | - | - | 0.0 | 126.7 | 0.0 |
| creative | 1 | 3 | 2.24 | 0.59x | 0.55-0.66 | 168/312 (54%) | 1.54 | 6.9 | 206.8 | 1.4 |
| creative | 2 | 3 | 2.24 | 0.59x | 0.56-0.62 | 230/549 (42%) | 1.84 | 8.4 | 214.7 | 2.2 |
| creative | 4 | 3 | 2.09 | 0.55x | 0.48-0.66 | 245/1022 (24%) | 1.95 | 13.5 | 223.6 | 2.8 |
| creative | 6 | 3 | 2.14 | 0.56x | 0.48-0.64 | 246/1380 (18%) | 2.06 | 18.1 | 202.7 | 2.7 |
| creative | 8 | 3 | 2.17 | 0.57x | 0.47-0.65 | 276/1818 (15%) | 2.20 | 23.6 | 205.5 | 2.7 |
| factual | 0 | 3 | 3.43 | 1.00x | - | - | - | 0.0 | 75.4 | 0.0 |
| factual | 1 | 3 | 2.07 | 0.60x | 0.52-0.74 | 103/157 (66%) | 1.66 | 4.8 | 119.8 | 0.5 |
| factual | 2 | 3 | 2.13 | 0.62x | 0.59-0.66 | 133/254 (52%) | 2.05 | 4.8 | 115.4 | 1.3 |
| factual | 4 | 3 | 2.46 | 0.72x | 0.66-0.78 | 163/404 (40%) | 2.61 | 6.1 | 98.3 | 1.1 |
| factual | 6 | 3 | 2.59 | 0.76x | 0.69-0.86 | 167/564 (30%) | 2.78 | 8.6 | 89.6 | 1.6 |
| factual | 8 | 3 | 2.56 | 0.75x | 0.68-0.86 | 169/752 (22%) | 2.80 | 13.4 | 84.9 | 2.4 |

## Acceptance by draft position

Accepted / checked. A position is checked only if every earlier one was accepted.

- code, k=1: 94%
- code, k=2: 93%, 96%
- code, k=4: 91%, 96%, 97%, 95%
- code, k=6: 90%, 96%, 97%, 95%, 98%, 96%
- code, k=8: 91%, 94%, 95%, 96%, 95%, 94%, 94%, 98%
- creative, k=1: 54%
- creative, k=2: 57%, 46%
- creative, k=4: 52%, 46%, 53%, 45%
- creative, k=6: 58%, 50%, 34%, 52%, 64%, 43%
- creative, k=8: 59%, 59%, 48%, 42%, 50%, 0%, -, -
- factual, k=1: 66%
- factual, k=2: 65%, 60%
- factual, k=4: 64%, 66%, 77%, 67%
- factual, k=6: 67%, 67%, 74%, 58%, 44%, 62%
- factual, k=8: 66%, 63%, 74%, 62%, 44%, 62%, 80%, 100%

## Quality

| Workload | k | score | perplexity of its output (target) |
|---|---|---|---|
| code | 0 | 3/3 tests passed | 1.031 |
| code | 1 | 3/3 tests passed | 1.031 |
| code | 2 | 3/3 tests passed | 1.031 |
| code | 4 | 3/3 tests passed | 1.031 |
| code | 6 | 3/3 tests passed | 1.031 |
| code | 8 | 3/3 tests passed | 1.031 |
| creative | 0 | MTLD 104, 162 tokens | 2.055 |
| creative | 1 | MTLD 98, 161 tokens | 2.120 |
| creative | 2 | MTLD 95, 169 tokens | 2.125 |
| creative | 4 | MTLD 110, 168 tokens | 2.044 |
| creative | 6 | MTLD 82, 160 tokens | 2.113 |
| creative | 8 | MTLD 115, 168 tokens | 2.109 |
| factual | 0 | 3/3 answers matched | 1.518 |
| factual | 1 | 3/3 answers matched | 1.516 |
| factual | 2 | 3/3 answers matched | 1.516 |
| factual | 4 | 3/3 answers matched | 1.516 |
| factual | 6 | 3/3 answers matched | 1.516 |
| factual | 8 | 3/3 answers matched | 1.516 |

## Perplexity on fixed reference text

| Workload | tokens | target | draft |
|---|---|---|---|
| code | 864 | 2.58 | 3.24 |
| creative | 96 | 18.31 | 69.22 |
| factual | 72 | 21.85 | 38.82 |

## Greedy runs that differ from the baseline

Margin is the gap between the top two target logits where they first differ. A small gap points to rounding between batched and single-token kernels, a large one to a bug.

5 of 30 greedy speculative runs differ.

- sfq_26206 k=1: token 50, margin 0.006
- sfq_26206 k=2: token 50, margin 0.006
- sfq_26206 k=4: token 50, margin 0.000
- sfq_26206 k=6: token 50, margin 0.000
- sfq_26206 k=8: token 50, margin 0.000
