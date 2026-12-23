# Refit the seven retention conditions on a CPU

Run these commands from the root of a complete checkout. Use Python 3.12 on Linux x86-64 with AVX2, FMA, GCC, OpenMP and curl. Use a disk-backed workspace with several GB free for the checkpoint, teacher caches and outputs. The local runner uses the [input loader](inputs/public_inputs.py) and [split indices](inputs/split.json) included here.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r experiment/requirements.txt duckdb==1.4.3
bash sequential/train/run.sh test
mkdir -p "$HOME/atg-runs"
export TMPDIR="$HOME/atg-runs"
bash sequential/train/run.sh fit
```

Each invocation creates a fresh working directory and prints its path. Keep the output directory if you need the generated weights and arrays. The runner copies the CPU kernels from `experiment/` and the study scripts, classifier, geometry code and input definitions from this directory.

- `test` runs synthetic checks of the target encoding, legal-vocabulary masks, Jacobians, correction constraints and class swap. No checkpoint or network connection is required.
- `prepare` also compiles the recurrence kernel, retrieves and verifies the Qwen3.5-0.8B checkpoint and public corpora, rebuilds 1,680 balanced classification prompts and 128 WikiText inputs, and checks their joint digest. It stops before fitting.
- `fit` includes both checks and runs the full study. For cached inputs, set `ATG_MODEL` to the directory with the five verified files from `experiment/bootstrap.py` and `ATG_DATA` to a directory with the six files used by `sequential/train/inputs/public_inputs.py`. Missing corpus files are downloaded. A configured checkpoint directory must already be complete. The scripts require ordinary Python assertions to be enabled.

## Reproduction stages

1. `core24.py` creates a standalone model for each task and training draw. `before.py` and `prepare.py` record the initial evaluation features, the current-task calibration states and the shared axes. These fits update the down projection in every text block.
2. `seed3.py` and `fit3.py` fit A through E. `semantic_stream.py` calls the F/G implementation in `semantic_fit.py` and `semantic.py`, reading one decoder layer at a time. The original F/G runs used the same computations with 16 paths loaded in memory and two streamed. H is an unused diagnostic in the source. The runner fits exactly seven conditions, each with three training draws and three cyclic orders.
3. `semantic_verify.py` merges the final F/G updates into the base weights and checks eight prompts per path against the factorized decoder. The audit, gap and weight scripts measure constraint errors and score changes. `semantic_stats.py` fits each frozen classifier on the initial features and evaluates the 63 paths. Training never reads the fitted classifiers.

The working directory contains `study/results/` for per-path observations, `study/models/` for learned updates, and `study/semantic_stats/` for summaries. Start with `comparison.txt`, `summary.csv`, `acquisition.csv` and the rows with `primary=1` in `contrasts.csv`. Training and evaluation inputs are fixed. Arithmetic differences across CPUs and math libraries can change close decisions.

The 9 KiB limit counts the per-example protection targets only. Input IDs, common bases, the current-task teacher, model weights and temporary activations consume additional space. Only F and G encode a class label in the first scalar.
