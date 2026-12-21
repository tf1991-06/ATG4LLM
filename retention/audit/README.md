# Post hoc analysis of the 2B, 4B and 9B experiments

This analysis reuses the fixed-scale predictions from the [larger-model study](../../scale/README.md). All inferences are conditional on those fits. The study used one training sample per size. Comparisons of already-scored positions do not establish effects on new training draws or tasks.

## Recompute from local predictions

Follow the [scale instructions](../../scale/README.md) for all three sizes. The audit reads the local `scale/run/{2B,4B,9B}/` directories. Each must contain `cases.json`, `groups.json` and the NPZ files produced by the scale runner for training, development, SST-2, WikiText, AG News and the original-model text probes. The public CSVs contain only aggregates.

Run from the repository root with Python 3.12 and assertions enabled.

```bash
python -m pip install numpy==2.3.5 scipy==1.17.0
python retention/audit/diagnostic.py --run scale/run
```

The command regenerates all four tables in `scale/run/audit/`. Use `--out PATH` to select a separate output directory. The audit requires no further model inference. Hardware and software differences in a fresh model run can change scores.

## Read the tables

All differences are right minus left. A lower NLL favors the right arm. Higher retention favors the right arm. In the protection arms, `guard` uses uniform weights, `guard_geom` uses the half-perimeter, `guard_rank` uses clipped log participation, and `guard_atg` uses their product. The same terms without the prefix refer to column selection. The selection baseline is `no`.

| Table | Contents |
| --- | --- |
| [cell_deltas.csv](reference/cell_deltas.csv) | 72 comparisons from six contrasts, three sizes, two corpora and two metrics. NLL uses all scored positions. Retention uses the originally correct subset in percentage points. Check training counts and `same_fit` before attributing a difference to geometry. |
| [equal_weight.csv](reference/equal_weight.csv) | 12 averages, giving equal weight to the six size-by-corpus cells for each contrast and metric. |
| [diagnostic.csv](reference/diagnostic.csv) | 180 additional comparisons across the three protection contrasts. The ten outcomes are three functions of loss change on each of three subsets plus NLL outside the original-model slice. |
| [extended_holm.csv](reference/extended_holm.csv) | All 264 comparisons. Use `p_holm_extended` for the full post hoc family. The first two tables also show bounds and adjustments for the initial 84 comparisons. |

Let d be the adapted model's true-token NLL minus the original model's NLL at one position. The reported means are d for `change_nll`, max(0, d) for `damage`, and |d| for `abs_change`. The three subsets are all positions scored by the original model, its correct positions, and its incorrect positions. The other positions have adapted-model NLL only.

At 9B on WikiText, `guard_rank` and `guard_atg` each gave 481 training, 182 development and 831 validation exact matches. The mean positive part of the loss increase fell from 0.050500 to 0.048238 nats per token across 2,048 positions in 45 articles. The exploratory adjusted p-value was 0.0182. Restricting the analysis to originally correct positions yielded 0.214. The analogous full-slice interval for AG News included zero. This metric was chosen after inspecting other results and includes originally incorrect predictions.

## Inference

The paired percentile intervals use 10,000 resamples of WikiText articles or news rows with seed 22528. They are pointwise 95% intervals. The leave-one-out columns remove one cluster or one model size at a time. The two-sided approximate t-tests use the cluster contributions to each ratio estimate with a finite-sample correction and degrees of freedom equal to the cluster count minus one. For equal-weight means, cluster contributions sharing corpus and cluster ID are summed across overlapping model samples before computing the standard error, using the minimum cell degrees of freedom.

A blank p-value denotes too few clusters with nonzero differences or negligible estimated dispersion. These rows count as p = 1 in the adjustment. Holm adjustment covers the specified comparisons only. It cannot account for all decisions that led to the choice of outcomes.
