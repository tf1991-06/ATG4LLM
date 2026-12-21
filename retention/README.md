# Retention after a forward-only Qwen3.5-0.8B update

This follow-up holds the common local update fixed and changes the final MLP weight correction. The main comparison asks whether multiplying log participation by a Gram half-perimeter helps protect predictions at the same training exact-match count and last-update norm. A lower true-token loss can coexist with a loss of previously correct top predictions. The two outcomes are reported separately.

## Check the published results

From the repository root run `python retention/verify.py` with the Python 3.12 standard library. This recomputes point differences and domain averages from [the published summaries](reference/summary.csv) and checks them against [the paired tables](reference/pairs.csv). It also checks the ranking against 19 shuffles for each of the two permutation controls. Confidence intervals require the per-position results produced by the runner. The [audit](audit/README.md) covers the separate analysis of previously stored 2B, 4B and 9B predictions.

To compare a complete rerun, use `python retention/verify.py --run retention/runs/run.XXXXXXXX` with the path printed by the runner. The verifier expects the same row order and numeric values within a relative or absolute tolerance of 1e-6. To export a fresh pair of consolidated tables into a new directory, specify `--export NEW_DIRECTORY` as well.

## Run from the repository root

Use a clean Python 3.12 environment on Linux x86-64 with GCC, OpenMP, AVX2 and FMA. Allow roughly 10 GiB of RAM and several GiB of free space per run. Keep Python assertions enabled.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r retention/requirements.txt
bash retention/run.sh
```

The runner creates a private `retention/runs/run.XXXXXXXX/` directory, stages the relevant code from [experiment](../experiment/) and [scale/code](../scale/code/), checks the pinned inputs and compiles the CPU kernels. It rebuilds the shared update, pilot scores and caches, then runs all four analyses. Each invocation uses a fresh directory. Keep these directories private because they contain checkpoint files, model-derived states and corpus token IDs.

- `bash retention/run.sh --check` stops after checking dependencies, hashes, native kernels and imports. This also stages and verifies the inputs.
- `bash retention/run.sh --reuse` uses your trusted, completed original 0.8B run. It copies `experiment/results/{plain_local.safetensors,plain_cache.pt,pilot.npz}` and `experiment/state/{ptb_base.pt,test.pt}` into the new workspace.
- The default workflow downloads missing inputs. For offline operation stage the five checkpoint files specified in [bootstrap.py](../experiment/bootstrap.py) under `experiment/model/`, `SST-2.zip` and `ptb.test.txt` under `experiment/nlp/`, and `{wiki_test,wiki_validation,ag_news_test,ag_news_train}.parquet` under `scale/data/`. The tokenizer is shared with the pinned 0.8B model. URLs and digests are in [corpora.py](../scale/code/corpora.py), [protection.py](../scale/code/protection.py), [SST-2](../experiment/nlp/data.py) and [PTB](../experiment/retention.py).

## Read the results

Each directory below contains `summary.csv` for the individual arms and `paired.csv` for treatment minus control. In each comparison, `match` identifies the chosen scale. Check the training and development counts directly because auxiliary arms can have different counts at that scale. The published local plans and their hashes preserve the original order of decisions. There was no external preregistration. The multiplier in the second plan is 1.015, chosen separately from B's 1.895. The two use the same reference norm before applying their respective multipliers.

| Output | Plan | Question |
| --- | --- | --- |
| `out/` | [A, B, C](follow/PLAN.md) | Does geometry help when used to weight protection passages, groups of 128 columns, or individual columns? The 24,576 evaluated positions are split equally across AG News, WikiText and PTB. |
| `extension/` | [H](follow/PLAN2.md) | How does the half-perimeter alone compare to uniform, single-edge and shuffled penalties? The 16,208 additional positions come from AG News and WikiText. |
| `guard/` | [A0 to A5](follow/PLAN3.md) | Does A transfer to the same additional windows with the original 64 passages or five overlapping 48-passage subsets? |
| `shuffle/` | [S](follow/PLAN4.md) | What happens when the half-perimeters are permuted within each source while participation stays attached to the original passage? This post-hoc check reuses the initial windows. |

NLL is in nats per token. R is the percentage of the original model's correct predictions still correct after adaptation. D averages the positive part of the per-token loss increase. Macro results weight corpora equally. Each interval uses 10,000 paired resamples of articles or rows within each corpus. The Bonferroni correction applies to the three primary macro NLL comparisons in `out/`. The later checks reuse the SST-2 examples and fitted common model.

The SST-2 score counts exact five-token greedy matches on 872 validation examples. The two-path evaluator can stop scoring a match at the first divergence. Tokens after a divergence in the cached paths are placeholders. The `greedy.csv` files record 32 direct generations per primary arm, and the run checks their match flags against the two-path evaluator. The six-dimensional factors stored in each local `fit.pt` describe one matrix correction, merged as `a @ bs[fit]` into the existing final down projection. Floating-point reductions can vary across machines. The runner checks the selected counts and conditions before continuing to the exploratory fits.

To recalculate just the summaries from a local run, set `ATG_RETENTION_RUN` to the printed absolute directory and use the four commands below.

```bash
export OPENBLAS_NUM_THREADS=1
python retention/follow/analyze.py
python retention/follow/analyze.py --ext
python retention/follow/analyze.py --guard
python retention/follow/analyze.py --shuffle
```
