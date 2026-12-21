# Reproducing the text experiment

Run the commands below from `experiment/`. Use Python 3.12 with assertions enabled throughout.

## 1. Check the published numbers offline

Only NumPy is required for this step. It can be run without the model, a compiler, or the benchmark files.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5
python reanalyze.py
```

The script reads compact tables in [reference/](reference/). For each of three pairs it recomputes the 5,000-draw, paired percentile intervals from the original order of examples. It checks point estimates, interval endpoints and the count of comparisons that favor each method. The entries in `sst_hits.csv` are exact-match flags. Each row of a model's block in `ptb_counts.csv` aggregates 16 predictions from one line. There are no benchmark strings, vocabulary IDs or checkpoint tensors in these tables.

The PTB statistics here count **all** tokens, including pieces of the literal placeholder `<unk>`. See the repository's separate diagnostics before interpreting a difference as retention of linguistic knowledge. These are short-context, Qwen-token figures. Standard word-level PTB scores use a different protocol.

## 2. Refit and evaluate from the original inputs

The CPU runner was developed on Linux x86-64 with Python 3.12, PyTorch 2.8.0+cpu, Bash and GCC with OpenMP. The native kernels require AVX2 and FMA. Use the virtual environment above. Allow roughly 8–10 GiB RAM and 6 GiB free disk for the environment, model, inputs and run files. The runner stages execute sequentially.

```bash
python -m pip install -r requirements.txt
bash reproduce.sh
```

The script expects a clean working directory without `results/` or `state/`. To repeat a run, first preserve those directories under other names. Every step is also listed in [reproduce.sh](reproduce.sh) so that a failed stage can be resumed manually. Reuse cached activations only with exactly the same inputs and common fit. Recheck the downloaded model with `python bootstrap.py --check-only`. The runner's reference values are regression checks. Hardware, threading and numerical libraries can affect close argmax decisions. If checks fail, compare `results/comparison_plan.csv` and `reference/comparison_plan.csv` before using IDs from the table below.

| Input | Acquisition and local cache |
|---|---|
| [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) | [bootstrap.py](bootstrap.py) downloads five files pinned by revision, byte count and SHA-256 into `model/`. The single weights shard is renamed to `model.safetensors`. |
| [GLUE SST-2](https://dl.fbaipublicfiles.com/glue/data/SST-2.zip) | [nlp/data.py](nlp/data.py) verifies `nlp/SST-2.zip`, normalizes duplicates, excludes evaluation text and conflicting labels and uses deterministic hash ordering. Train and development use 256 and 128 balanced records from train.tsv. The evaluation set comprises all 872 rows of dev.tsv. |
| [Processed Penn Treebank](https://github.com/wojzaremba/lstm/blob/master/data/ptb.test.txt) | [retention.py](retention.py) verifies `nlp/ptb.test.txt`. [make_states.py](make_states.py) reconstructs a previously used 256-line sample and a disjoint 256-line sample in deterministic order. The latter is the main sample. |
| Synthetic controls | [anchors.txt](anchors.txt) and [probes.txt](probes.txt) contain 104 and 16 short prompts in English and Japanese. [anchors.py](anchors.py) selects 988 ridge constraints and 127 separate scoring positions. |

Downloads are checked against pinned SHA-256 digests. If a host is unavailable, stage the matching files in the paths above before running. Original models and benchmark files remain subject to their respective source terms. Keep local run outputs private, since they include token sequences and model-dependent tensors.

## 3. What the runner computes

1. [train.py](train.py) interleaves both labels, collects causal activations at five answer positions and forms the common update from the original model. [fit.py](fit.py) implements local contrast, groupwise regularized whitening, channel statistics, convolution updates and tied embeddings. Both conditions use this single fit across 24 layers. Nonzero steps that round away in FP32 move to the adjacent representable value in the direction of the step. A changed scalar need not have a measurable effect. The code covers all 320 text tensors. Image processing and auxiliary multi-token prediction are outside the text path.
2. [matched.py](matched.py) computes normalized, centered Gram distances, effective rank and the two scores through [directions.py](directions.py). The candidate groups partition the **input columns of the last MLP down projection** into 28 contiguous blocks of width 128. Each pilot has half the norm of a reference all-column solve. After a single ranking, the four selected groups are fitted jointly by regularized least squares. The score uses development gain minus probe KL, divided by one plus the optional normalized geometric cost. All scores use the full vocabulary.
3. A grid of 381 multipliers spans 0.100 through 2.000 at spacing 0.005. [threshold.c](threshold.c) intersects correct-token margin intervals for all competitors. The shared positive RMS denominator cancels for argmax. The selected weights are then checked directly. Training count has priority, followed by the development-count gap, the multiplier gap and the sum of multipliers. An additional comparison requires the same multiplier.
4. [eval_new.py](eval_new.py) computes unrestricted greedy exact match from causal states on both answer branches and next-token loss on the PTB prefixes. Exact match requires all five pieces, including the termination marker. It verifies the six main settings by direct generation from 40 prompts each. [direct_ptb.py](direct_ptb.py) independently applies the merged matrices to check the 4,096 main PTB positions for eight models and compute KL from the original model. [sweep_new.py](sweep_new.py) evaluates the matched nonzero training counts at identical multipliers.
5. [aggregate.py](aggregate.py), [retained.py](retained.py) and [reanalyze.py](reanalyze.py) summarize the run. The compact tables appear in `results/summary/`. Raw token-level files remain in `results/` for separate diagnostics. The 40 scales reuse the same two directions. Seeds 3511–3515 subsample the development and protection sets while keeping the training data fixed. Neither procedure estimates variation across independent training runs.

**Endpoint correction.** The original exploratory calibration used strict inequalities on already tie-adjusted inclusive endpoints. The public runner uses inclusive FP32 bounds. On the saved intervals only multiplier 2.000 changes, giving 230 and 232 training matches. All selected pairs and the 40 same-norm matched points are unchanged.

**Memory.** Linux peak process resident sizes in the original run were 1,190 MiB for the common pass, 2,171 MiB for ranking, 1,710 MiB for calibration and 3,986 MiB for the merged generation check. The public common-pass script removes an unused parallel candidate and reproduced all 507 stored update components exactly in a check at 1,049 MiB. The 507 components materialize updates to 320 existing tensors. These measurements are per process and platform-specific. They provide no matched comparison to backpropagation.

## 4. Generate with the fitted weights

The factor files store increments to the existing text matrices. The demo materializes them inside the original operations and decodes greedily, without adding modules or restricting the vocabulary.

```bash
source env.sh
export STREAM=1 FAST_DELTA=1
python demo.py --recipe w01_168 --text 'a film of remarkable beauty .'
python demo.py --recipe w00_168 --text 'a film of remarkable beauty .'
```

| Reference pair | No cost penalty | With cost penalty |
|---|---|---|
| Highest common training count, 232 | w00_167 | w01_338 |
| Same count and norm, 231 | w00_168 | w01_168 |
| Common training and development counts, 230 and 116 | w00_353 | w01_148 |

The last three digits encode the multiplier times 200. The model label `base` uses the original weights. The demo also runs with `FAST=0 FAST_DELTA=0` to avoid native kernels. To compare the default and accelerated decoders on mixed sequence lengths after building, run `python -m fast.check`. The build script includes numerical tests for vocabulary scans, tie handling, tail columns and non-contiguous tensors.
