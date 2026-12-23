# Forward evaluation of the sequential models

The model-backed study uses frozen Qwen3.5-0.8B weights, nine first-task fits and eighteen final fits from [the sequential study](../../sequential/train/). It measures changes in a fixed classifier, readout corrections, and task identification with separate single-task models. No update to a decoder weight occurs in this runner.

## 1. Prepare the prior fits

Use Linux x86-64 with AVX2 and FMA, Python 3.12, GCC, OpenMP, curl, Bash and GNU coreutils. Run from a full checkout. Use disk-backed temporary storage with room for the model, prior fits, temporary inputs and features. Keep assertions enabled. The original environment used CPU PyTorch 2.8.0, NumPy 2.3.5, DuckDB 1.4.3, tokenizers 0.22.2 and safetensors 0.8.0.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r experiment/requirements.txt duckdb==1.4.3
mkdir -p "$HOME/atg-runs"
export TMPDIR="$HOME/atg-runs"
bash sequential/train/run.sh fit
```

Use the `Working directory` printed by that command for `prior` below. An existing run can be reused. The runner accepts the working directory or its `study/` child. A separate archive with the same four directories also works.

| Folder inside the prior study | Required files |
|---|---|
| `base/` | `axes.npz` and nine `d*_start.pt` files |
| `models/` | Nine F and nine G final updates in safetensors format |
| `evaldata/` | Nine first-task support and evaluation archives |
| `results/` | The matching eighteen F and G per-path NPZ files |

Use the same model and splits for all stages. F stores two signed margins and a triangle area. G exchanges the area for the gold-code logit. Each old input has three FP32 targets per layer during sequential training.

## 2. Run the forward study

```bash
prior=/path/to/prior-working-directory
bash signal/forward/run.sh "$prior/study" prepare
bash signal/forward/run.sh "$prior/study"
```

The optional `prepare` command checks the archive, model hashes, compiled kernel, input digests and imports, then exits before model inference. The default command runs these checks and all evaluations. Each invocation creates a new directory and prints it. Retain this directory for its `results/` and `cache/`, and keep the prior study accessible.

The runner uses the original run's `model/` and `public_data/` directories when available. Set `ATG_MODEL` and `ATG_DATA` to use other existing copies. The model directory must contain the five files checked by [bootstrap.py](../../experiment/bootstrap.py). The input folder holds the six files downloaded by [public_inputs.py](../../sequential/train/inputs/public_inputs.py). Without a local model the runner downloads the pinned revision. Missing public inputs are retrieved and verified. The runner reuses the decoder and CPU kernels in `experiment/` and the evaluation utilities in `sequential/train/`.

[novel.py](novel.py) rebuilds the original input ordering and checks disjointness from the 1,680 original classification prompts. A fixed hash order selects examples from the same training pools. Duplicate full normalized texts, exact visible token sequences and normalized decoded prefixes are excluded. The first 256 new items per task give 768 verification items. Class order cycles through the two SST-2 codes or the four AG News and TREC codes. The codes correspond to the column order in the prior study. Bodies contain 5–14 tokenizer IDs. These are internal held-out measurements. The original benchmarks have different evaluation sets.

The output directory includes the generated `novel_manifest.json` with source row indices and hashes. The digest of the complete new token dictionary, computed by `panels.py`, is `fdc65e6b5f0dcfb705bbd75f574ec205c0b267fdda7a8940e86edf0161a52744`. New panel generation never uses model predictions. For each fitted model the decoder checks first-token agreement and relative feature/logit errors below 0.001 on eight earlier inputs. The F/G comparison checks the original downstream acquisition decisions against a fixed digest. Close decisions may be sensitive to CPU and numerical library versions.

## 3. Repeat the analysis from cached representations

For a completed forward run, set `work` to the directory from step 2. This mode needs only NumPy, the saved cache and prior `evaldata/` and `results/`. It recomputes routing, probes, corrections and paired statistics in a fresh directory. It reads 27 paired model captures plus the three neutral-pass feature archives.

```bash
work=/path/to/forward-working-directory
ATG_CACHE="$work/cache" bash signal/forward/run.sh "$prior/study" cached
```

For the separate [compact analysis](../analysis/), export into a new directory and check the compact files using its own implementation.

```bash
python signal/analysis/pack.py "$work" "$work/compact"
python signal/analysis/reproduce.py --data "$work/compact"
```

## Outcomes and checks

- `risk.csv` contains equal-cell AUROCs over paths and layers. A positive difference there favors the listed score over the semiperimeter. `audit_20.csv` covers selecting 51 of 256 examples. `output_risk.csv` uses the count of within-cell forgotten/retained pairs for weighting and includes agreement subsets.
- `router.csv` compares 23 task identifiers. `length_control.csv` restricts evaluation to 14 visible body tokens, with equal weights for draws and tasks. `joint.csv` and `operating_points.csv` treat incorrect task selection as failure. The matched-acquisition operating points depend on test labels and describe a retrospective curve.
- `outcomes.csv`, `readout_contrasts.csv` and `buffers.csv` assess later readout adjustments. A repeated query can use its own stored features. An unseen query can use only the offset estimated from other replay examples. These readouts leave the fitted weights unchanged.
- `fg_summary.csv`, `fg_groups.csv`, `fg_counts.csv` and `fg_acquisition.csv` compare F and G on the new first-task panel with previously measured acquisition. Differences are F minus G. `verify_results.py` independently checks the counts, rankings and matched operating points.

The [original plan](plans/PLAN.md) specifies two primary comparisons. Its paired bootstrap resamples examples within task and class and resamples training draws as shared blocks. The [readout](plans/REPAIR_PLAN.md), [F replication](plans/F_REPLICATION.md), [output](plans/OUTPUT_AUDIT.md) and [buffer](plans/BUFFER_CHECK.md) notes document subsequent analyses. The length control is retrospective. The checksum file covers the unchanged planning records and original scripts identified there. The later `diagnostic.py` includes an additional comparison that standardizes scores across the unlabeled evaluation batch. The plans were local records.

Exploratory utilities remain separate from the default pipeline. From the working directory, `python study/router.py` and `python study/cv.py` use prior inputs for model selection checks. `repair_scout.py`, `cal_scout.py`, `patch_explore.py` and `patch2.py` explore earlier replay examples. The optional `diagnostic.py`, `uncertainty.py` and `support_split.py` accept a prior study directory as their argument. The first also needs A–E results. Keep generated input caches, model weights and hidden-state files local.
