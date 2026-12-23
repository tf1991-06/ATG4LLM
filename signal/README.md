# Geometry and frozen-classifier failures

[Paper, Section 10](../paper/ATG4LLM.pdf#page=14) · [Offline numerical check](analysis/) · [CPU evaluation](forward/) · [Reference tables](reference/)

I re-evaluated the [sequential study](../sequential/) on 768 additional inputs, with 256 each from SST-2, AG News and the four-class TREC subset. The panel has balanced classes and excludes previous examples by normalized text and visible token prefix. The body contains 5–14 tokens. These are custom held-out examples from the training pools. The same inputs recur across training draws and layers.

## Main results

I chose two [primary comparisons](forward/plans/PLAN.md) after exploration on earlier data and before examining the new results. Each interval below is a paired 97.5% percentile interval from 10,000 resamples of the training draws and examples within task and class. Support, tasks, orders and trained weights remain fixed. The other analyses are exploratory.

| Question | Method | Comparison | Difference and interval |
|---|---:|---:|---:|
| Which initially correct probe decisions become errors under G? | Anchored half-perimeter 0.759 AUROC | Centroid cosine shift 0.741 | +0.018 [−0.003, +0.038] |
| Which of three task updates should handle the input? | Within-text half-perimeter × log participation 68.40% | Log participation 55.21% | +13.19 pp [+8.20, +18.14] |

For the first question, a batch-standardized combination of centroid shift and rival margin reached 0.764. For the second, the half-perimeter alone gave 72.87%, a single random axis gave 89.50% and a single principal axis gave 89.54%. The selector requires a separate pass through the base model and three stored single-task updates. It measures retrieval of an appropriate model.

## What changed during training?

F and G preserve the same two margins. F stores within-text triangle area as a third target, while G stores the correct-code logit. They use the same 9 KiB of replay targets across 24 blocks and 32 inputs. The [original acquisition records](reference/fg_acquisition.csv) agree on all 2,304 correctness decisions in each scoring mode. Only first-task evaluation examples changed in this follow-up.

On the new panel, F reduced the mean displacement of the class-anchored Gram matrix from 0.269063 to 0.268395. Frozen-probe retention was 55.23% under F and 55.12% under G. The paired difference was +0.11 pp [−0.18, +0.42]. A small shift in the representation did not establish a benefit in retained accuracy. See the [paired summaries](reference/fg_summary.csv) and [discordant counts](reference/fg_counts.csv).

## What can a monitor detect?

I compared each query's old and new relations to fixed class centroids and an idealized class template. The half-perimeter uses both snapshots. The query label and the frozen probe only enter evaluation.

Under G, the same legal model answer accompanied 603 lost probe predictions among 2,141 initially correct probe decisions. These are repeated decisions. On this subset, the triangle's AUROC was 0.720 versus 0.599 for output Jensen–Shannon divergence and 0.723 for the shift and margin combination. This analysis weights cells by the number of within-cell lost–retained pairs. The primary analysis gives the 27 cells equal weight.

![AUROC for detecting probe errors among unchanged legal answers](detection.png)

I also used a triangle score with its initial template distance subtracted to select 51 of 256 revisited inputs for readout correction. It retained 63.95% of initially correct probe predictions versus 59.31% for random selection and 64.19% for confidence-weighted cosine drop. It needs stored coordinates for those inputs. Correcting previously unseen inputs with a shared translation gave much less consistent benefits. Neither correction changes model weights.

## Reproduce

From the repository root, with NumPy installed, run the following command.

```sh
python signal/analysis/reproduce.py --csv comparisons.csv
```

The [analysis guide](analysis/) describes the compact per-item arrays and numerical precision. The [forward guide](forward/) covers running the model, reconstructing the data and rebuilding those arrays. Run `python signal/figure.py` with Matplotlib installed to regenerate Figure 4 and the preview above.

### Table guide

| Files in [reference](reference/) | Scope |
|---|---|
| `fg_*` | Direct F versus G contrast, groups, counts and acquisition |
| `risk*`, `audit_20` | Equal-cell AUROC and selection of 51 inputs per cell |
| `output_*` | Agreement subsets and pair-weighted AUROC |
| `outcomes`, `readout_contrasts`, `buffer*` | Repeated queries, novel queries and sensitivity to replay sets |
| `router*`, `tasks`, `length_control` | Task identification and a check at 14 visible tokens |
| `joint*`, `operating_points` | Joint task and code accuracy, validation thresholds and retrospective matching |

The files `risk.csv` and `output_risk.csv` give each listed score minus the half-perimeter. Section 10 expresses the corresponding contrasts in the opposite direction. Matched task selection uses the true answers on the newest task to set a retrospective threshold. Use the fixed-threshold or unadjusted results for a rule that needs no test labels.
