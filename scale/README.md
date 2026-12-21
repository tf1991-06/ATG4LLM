# Qwen3.5 experiments at 2B, 4B and 9B

The [paper](../paper/ATG4LLM.pdf) tests whether a forward-only weight update can produce a specified answer and whether the optional geometric cost helps retain prior predictions. The first question concerns strict output formatting as well as sentiment. The second calls for comparisons at the same training count and update magnitude.

## Check the reported numbers offline

From the repository root, run the following with Python 3.12. Only the standard library is needed.

```bash
python scale/verify.py
```

This recomputes group rankings, retention fractions, perplexities, paired point estimates and exact two-sided McNemar tests, then checks the match criteria. It uses the following aggregate records.

| File | Contents |
| --- | --- |
| [base.csv](reference/base.csv) | Original-model denominators, prefix counts, format diagnostics, rank sensitivity and numerical checks |
| [fits.csv](reference/fits.csv) | One row for each of 47 distinct fitted conditions across sizes, including the common update at each size |
| [arms.csv](reference/arms.csv) | Mapping from each named comparison to a model-specific fit ID, gain multiplier and selected column groups |
| [comparisons.csv](reference/comparisons.csv) | Right minus left, paired intervals and discordant EM5 counts |
| [scores.csv](reference/scores.csv) | Mean development gain, synthetic control KL, half-perimeter and participation ratio for all 216 pilot groups |

Fit IDs are local to a size. Multiple comparisons can reuse the same fit. The counts represent one training split per size. The pointwise 95% bootstrap bounds in the CSVs require the local observations to regenerate. The full procedure below recomputes those observations. The repository distributes source and aggregates only.

## Read the comparisons

- **classic_match** pairs unpenalized group selection with the product of half-perimeter and clipped log participation at equal training EM5.
- **classic_same** also fixes the Frobenius norm of the final additional increment. On 9B, **classic_near** has 484 versus 485 correct at equal multiplier 13.195. The exact 484/484 comparison uses 13.195 and 13.055.
- **protect** holds the unpenalized columns fixed. It compares uniform weights with geometric weights on the same 64 extra guard sequences. **rehearsal_match** instead measures the effect of adding uniform guards.
- **fixed** evaluates each ablation at the corresponding family's controlled multiplier. **unit** uses multiplier one. The multiplier is relative to the all-column ridge increment at that size.

Each comparison first searches multipliers 0.100 to 2.000 in steps of 0.005. The 2B pilot reached only 8/512 common training successes under the previous ceiling. Before test scoring we extended the search to 16 when the old range gave no match at or above 410/512. This was an exploratory change. For exact matches we maximize the shared count, then minimize development-count difference, multiplier difference and multiplier sum. If no high-accuracy equal-scale match exists, we separately label the closest count pair at a common multiplier.

### Which examples enter each metric?

| Size | Layers | SST-2 validation | Wiki prefixes | News prefixes | Base prefixes per corpus |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2B | 24 | 872 | 1,664 | 1,664 | 512 |
| 4B | 32 | 872 | 512 | 512 | 256 |
| 9B | 32 | 872 | 256 | 256 | 128 |

SST-2 training and development sets use 512 and 192 class-balanced examples from GLUE train. Evaluation reuses the public validation split. A separate 128-example slice has original-model measurements. EM4 requires the four tokens of the specified sentence, including polarity. EM5 also requires the chat end token. All vocabulary items compete at each prefix. Once a token leaves the two permitted answer paths, exact match is impossible and tracing stops. The two-label probe supplies the common answer stem. A post-hoc diagnostic allowed a leading double newline in the original model. It stops at an unexpected token, including a thinking tag, so it cannot score later natural answers.

Each non-heading WikiText-2 Raw or AG News prefix contributes the first 16 next-token targets. News labels balance sampling only. The WikiText sample excludes the earlier 256 prefixes. Guard contexts come from 32 WikiText validation articles and 32 AG News training examples, screened for token-window overlap with evaluation data. The samples are nested across sizes.

**Retention** divides the number of still-correct targets by the originally correct targets in each base slice. Use the columns ending in `_sub` to compare fitted perplexity or accuracy with the original. Unqualified PPL, loss (nats) and top-one accuracy use all evaluation prefixes at that size. These are short-context diagnostic values. Rate differences are in percentage points. Intervals use 10,000 paired draws by WikiText article, news row or SST-2 example. They are conditional on the fit, without multiplicity correction.

## Reproduce from the original inputs

Use Linux x86-64 with AVX2, FMA, GCC, OpenMP, Python 3.12 and network access. Run from the repository root, choosing a single size at a time. The original checkpoint files alone occupy approximately 4.55, 9.32 and 19.31 GB. Allow additional space for intermediate states. Check upstream licensing and access conditions before downloading.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r scale/code/requirements.txt
bash scale/code/build.sh
python scale/code/threshold.py
python scale/code/vocab.py
python scale/code/pilot.py

python scale/code/download.py 2B
bash scale/code/run.sh 2B
python scale/export.py 2B
python scale/verify.py scale/run/tables
```

Substitute 4B or 9B in the last three size-specific commands. After running all sizes, `python scale/export.py 2B 4B 9B` builds a combined table set. The runner writes local artifacts under `scale/run/<size>/` and overwrites that size on a rerun. The reference tables are separate. The input scripts pin model revisions and verify model shard and data hashes. The three sizes share the same tokenizer file.

The runner converts original BF16 weights to FP32 layer by layer, disables autograd and fits existing text tensors. Only the last MLP's additional update varies between arms. The 9B input and output tables have separate updates. Vision and auxiliary prediction branches are outside the evaluated path. The runner uses eight CPU threads except for the 2B calibration stage, which uses three. Floating-point ties and hardware differences can change near-boundary predictions. The original 2B and 4B whitespace checks ran in separate passes. The runner now batches those inputs with the other original-model probes while keeping the sequences independent.

Local reruns generate the common factors and final increments. See [weights.py](code/weights.py) for an iterator over merged FP32 text weights. Preserve FP32 precision when checking results because small increments can disappear when rounded back to BF16.
