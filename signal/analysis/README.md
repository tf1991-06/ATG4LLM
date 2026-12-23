# Reproduce the numerical comparisons

I provide the paired item outcomes and score orderings for the Qwen3.5-0.8B signal study. Python 3.10+ and NumPy 1.24+ suffice. The analysis runs offline on a CPU. It starts from the measured outcomes, so it does not retrain the model or fit the probes.

```sh
python signal/analysis/reproduce.py
python signal/analysis/reproduce.py --csv comparisons.csv
```

These examples assume the repository root. An absolute path to the script works from any directory. The first command shows selected contrasts. The second also saves the complete table. The **difference is method minus reference**. Accuracy and retention are percentages, their differences are percentage points, and AUROC and geometric distances use their original units. Each CSV row includes the two estimates, their intervals, and the interval computed directly from the paired differences.

## Numerical checks

| Endpoint | Method | Reference | Difference | Paired 97.5% interval |
|---|---|---|---:|---:|
| Equal-cell AUROC | Anchored semiperimeter | Centroid shift | +0.01791 | [−0.00327, +0.03849] |
| Same-choice pair-weighted AUROC | Anchored semiperimeter | Jensen–Shannon divergence | +0.12113 | [+0.05978, +0.18826] |
| Frozen probe retention | F | G | +0.1105 | [−0.1779, +0.4165] |
| Anchored Gram motion | F | G | −0.000667 | [−0.001480, −0.000107] |
| Repeated-query repair retention | Oriented excess | Uniform random | +4.6429 | [+3.0727, +6.3216] |
| Repeated-query repair retention | Oriented excess | Confidence drop | −0.2383 | [−1.1857, +0.7296] |
| Task identification | Product | Rank | +13.1944 | [+8.2031, +18.1424] |
| Task identification | Product | PC1 | −21.1372 | [−25.1302, −17.3172] |

I treated the equal-cell comparison against centroid shift and task identification against rank as the two primary contrasts. The other comparisons are descriptive. The monitor signals require both snapshots. Successful detection or post-hoc repair of lost decisions does not establish that training preserved them.

## What the script computes

- **Sampling.** I used 256 queries per task. The three cyclic orders start with SST-2, AG News and TREC4, respectively. The first task has two classes, the others have four. Class is item position modulo class count. Each of 10,000 replicates resamples the three training draws as blocks and the items within task and class. It shares weights across methods, draws for each item, and layers. The seed is 23122026. Tasks and supports stay fixed. The intervals are percentile intervals conditional on this panel design, with only three draws.
- **Forgetting.** The event is an initially correct frozen probe becoming incorrect after two later tasks under G. Within each draw, task and layer (8, 16, 23), I compare every lost item with every retained item and give ties half credit. The primary AUROC averages 27 cell AUROCs equally. The separate output analysis weights cells by the resampled number of pairs. Under `same_choice`, the winning legal answer stays unchanged. There are 603 losses in 2,141 eligible probe judgments and 33,451 within-cell pairs. The Jensen–Shannon score uses the legal-answer distribution.
- **Checkpoints.** F uses a within-text area constraint where G uses the gold score. Both share margin and format constraints. `retention` conditions on initial correctness, whereas `after` uses all queries. The later-task acquisition rows reuse the original two 128-item evaluations per path and use 90% intervals for a ±1 point equivalence check. The class-anchored geometry measured here differs from the geometry in the F objective.
- **Repair.** I split the 128 support items into 64 for anchors and 64 for an independent probe. Each limited repair corrects the subspace coordinates of 51 of 256 revisited items. Random is the exact expectation over uniform subsets of 51. I keep each measured selection fixed during resampling. The separate buffer results average six fixed replay sets of 32 earlier examples.
- **Routing.** I count a wrong task as a wrong joint answer. The 23 methods include semiperimeter alone, rank alone, their product, and projected features. Eight also include fixed calibration and a retrospective operating curve. For `roc_ret`, the latest-task cutoff targets the floor of 90% of the latest expert's correct legal choices and is recomputed in every replicate. This uses evaluation outcomes and cannot serve as a deployment rule. `fixed_ret` uses an earlier calibration set.

## Compact data and regeneration

Both NumPy archives load with `allow_pickle=False`. The leading axes are task/order and draw. Layered arrays add the layer before the item axis. No input text, token IDs, model parameters or hidden states are required.

| Archive | Contents |
|---|---|
| `panel.npz` | Correctness masks, within-cell score ranks preserving ties, output agreement flags, repair and replay decisions, routing correctness, and margin orderings. The latter compare first and latest tasks on one common scale. A negative rank marks an impossible first-task route. |
| `drift.npz` | Per-item F and G semiperimeter and Gram motion in float64. The shared initial template distance and centroid terms use float32. The runner recovers the third edge from the semiperimeter and computes area by Heron's formula. |

To rebuild the archives after a full forward run, use a fresh destination directory. The input directory must contain `results/{audit,fg,output,routes,buffers}.npz` and `cache/verify.npz`.

```sh
python signal/analysis/pack.py /path/to/run /path/to/compact
python signal/analysis/reproduce.py --data /path/to/compact --csv comparisons.csv
```
