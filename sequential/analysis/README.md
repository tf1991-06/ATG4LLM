# Three-value sequential learning on Qwen3.5-0.8B

Run the statistical analysis in this directory with Python 3.10+ and NumPy.
The reference run used Python 3.12 and NumPy 2.3.5.

```sh
python -m pip install numpy==2.3.5
python reproduce.py
```

The script works offline with NumPy installed. It reads item-level correctness
bits, repeats paired resampling, and checks every column in the three reference
tables to within 0.000001. No model download or GPU is needed. This analysis
starts after inference and probe scoring. It cannot retrain the model, refit a
probe or test a different scoring rule.

## What is compared

A–E are the five previous conditions. F and G share their stage-one checkpoints.
Each replayed input has three FP32 targets per layer. This costs 9,216 bytes
for 32 inputs and 24 MLP output projections, excluding input IDs, shared bases,
weights and working memory.

| Method | Three targets |
|---|---|
| A | Three fixed random projections |
| B | Three fixed principal component projections |
| C | Code logits B, C and D relative to A |
| D | Three edge lengths of the triangle of normalized centered Gram matrices |
| E | Semiperimeter, area and hidden-state participation ratio |
| F | Gold margin, triangle area and format margin |
| G | Gold margin, gold logit and format margin |

The gold margin compares the gold code with its strongest legal rival.
The format margin compares the best legal token with the best outside token.
F and G encode the class ID in the integer part of their first target.
A–E have the same byte budget and do not store this label. F uses eight
positions for its area, and G uses the final position for its gold logit.
Their contrast tests how to spend one of the three slots.

## Data and estimands

The three tasks are **S** (SST-2), **N** (AG News) and **Q** (four TREC
categories, DESC, HUM, LOC and NUM). Each of three disjoint training draws
uses 64 examples per task. Each draw is crossed with SNQ, NQS and QSN.
The same evaluation items recur across draws and methods.

`scores.csv` contains one row per order, draw, method and metric. Decode
`bits_hex` with `np.unpackbits` in big-bit order, then reshape in row-major
order. A one marks a correct prediction. The last axis indexes items and
class is the index modulo 2 for S or 4 for N and Q. This file contains no
text, model parameters or example IDs. The optional `pack.py` documents
the export from nine scored NPZ files in the original experiment archive.

| Metric | Shape | Snapshot |
|---|---|---|
| `new_full`, `new_choice` | 2 × 128 | Tasks two and three immediately after learning each |
| `before`, `after` | 3 × 192 | First task at stages one and three, fixed ridge probes at layers 8, 16 and 23 |
| `full0`, `full1`, `choice0`, `choice1` | 192 | First task at stages one and three, model output |

Full scoring takes the first token over the whole vocabulary. Choice scoring
selects the highest-scoring legal code. Each probe was fitted on 128 separate
first-task items at stage one, frozen and excluded from training.

* `summary.csv` reports percentages. **ret** is the fraction of initially
  correct probe decisions still correct at the end, computed separately by
  path and layer and averaged equally over 27 cells. **before** and **after**
  are raw probe accuracies. **ret_full** and **ret_choice** use conditional
  model retention averaged over nine paths.
* `acquisition.csv` checks both scoring modes for each of 21 method pairs.
  The 90% paired percentile interval and its finite-convolution cross-check
  must both lie inside ±1 percentage point for each mode. The mismatch column
  counts individual correctness differences out of 2,304 repeated decisions.
* `primary.csv` gives F minus G, C, D and E in percentage points. Inference
  requires both acquisition checks. The four 98.75% two-sided percentile
  intervals use a Bonferroni correction. Wins, ties and losses compare
  path means. Discordant counts pool repeated decisions across paths and
  layers, so their denominators differ from the equal-weight estimand.

Resampling uses 10,000 draws with seed 22122603. It resamples training draws
as shared blocks and items within class and task, keeping the pairing across
methods, layers and repeated uses of the same test sets. Intervals condition
on the selected tasks, orders and probe fits. Three training draws provide
limited information about variation across training samples.
