# Seven replay targets for three sequential tasks

Section 9 and Table 10 of the [paper](../paper/ATG4LLM.pdf) test whether a signed class margin and an answer-format margin work better with an eight-position triangle area (F) or the final-position gold logit (G). The readout used for the main comparison is a frozen classifier excluded from adaptation. Only the down projection of the MLP in each of 24 text blocks changes. This experiment uses Qwen3.5-0.8B and a single answer token. The earlier five-token SST-2 experiments and the optional multi-size GPU workflow have different protocols.

## Reproduction options

Run the following commands from the repository root. See the linked guides for dependencies.

| Goal | Command | Guide |
|---|---|---|
| Recompute Table 10 and paired uncertainty from item correctness | `python sequential/analysis/reproduce.py` | [Offline analysis with NumPy](analysis/) |
| Check the F/G update, including a small three-task example | `python sequential/method/check.py` | [Standalone PyTorch implementation](method/) |
| Test the exact training code on synthetic activations | `bash sequential/train/run.sh test` | [CPU runner](train/) |
| Rebuild public inputs and refit every condition | `bash sequential/train/run.sh fit` | [CPU runner](train/) |

The statistical analysis works independently of the model and the training code. The standalone example exposes the F/G algorithm with an interchangeable decoder callback. The complete CPU runner uses the study code in [train](train/). It runs locally and uses the existing input loader in the repository. It does not dispatch a cloud job. Training downloads the third-party inputs separately. The repository contains no raw passages, activation caches or fitted weights from this study.

## Design and interpretation

I reused 45 paths from the [five-condition protocol](train/PLAN.md). I specified [four comparisons](train/SEMANTIC_PLAN.md) before training 18 additional paths. These are local planning records. The plan's original path `budget3/PLAN.md` refers to the copy now in `train/PLAN.md`. Training draws, orders, evaluation examples and initial checkpoints are shared across conditions.

All 21 pairs met the acquisition criterion in both scoring modes. The table gives the difference in first-task retention for initially correct probe predictions, averaged equally over the 27 layer and path combinations. Each row is F minus its comparator in percentage points.

| Comparator | Difference | Bonferroni-adjusted 98.75% interval |
|---|---:|---:|
| G · Same margins and correct-code logit | −0.05 | [−0.34, +0.30] |
| C · Three relative code logits | −0.56 | [−1.29, −0.06] |
| D · Three triangle edges | +0.54 | [−0.23, +1.33] |
| E · Semiperimeter, area and participation ratio | +0.53 | [−0.22, +1.27] |

The first comparison isolates the choice of a third stored target at fixed size. Replacing the logit with area also changes the number of observed prompt positions. Only F and G use old labels in their stored targets. The other three comparisons change several features at once. New tasks, other orders and a larger correction limit could give different results.

## Diagnostics

- [Correction limits](diagnostics/training.csv) summarize 432 layer updates per method. The cap is 3% of the proposed update norm in blocks 1–23 and 0.3% in block 24. The count at the cap uses a relative tolerance of 0.01%.
- [Per-layer errors](diagnostics/within_layer.csv) compare local deviations immediately before and after correction. Layer 0 pools all 24 layers. The auxiliary value is area for F and the correct-code logit for G.
- [Weight differences](diagnostics/weight_diff.csv) report per-path cosines and the norm of the F–G difference as a percentage of the change from the base model under F. The nine paired paths differ by 0.94% on average.

Only the CPU refit regenerates the weight and local correction diagnostics. The offline analysis verifies the predictions and inference summaries from the stored correctness indicators.
