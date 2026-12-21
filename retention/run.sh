#!/usr/bin/env bash
# Run from any directory. Only the private run directory receives outputs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
mode="${1:-}"
if [[ $# -gt 1 || ( -n "$mode" && "$mode" != --reuse && "$mode" != --check ) ]]; then
  echo 'Usage: bash retention/run.sh [--reuse | --check]' >&2
  exit 2
fi
command -v gcc >/dev/null
python - <<'PY'
import sys
import duckdb, numpy, safetensors, tokenizers, torch
if sys.flags.optimize:
    sys.exit("Remove -O or PYTHONOPTIMIZE. This workflow needs assertions.")
print("Versions", torch.__version__, numpy.__version__, duckdb.__version__)
PY
(cd "$here" && sha256sum -c follow/plan*hash.txt)
mkdir -p "$here/runs"
work=$(mktemp -d "$here/runs/run.XXXXXXXX")
echo "Run directory $work"
mkdir -p "$work"/{experiment/{fast,nlp,results,state},scale/{code,data}}
cp "$root"/experiment/{*.py,*.c,*.sh,anchors.txt,probes.txt} "$work/experiment/"
cp "$root"/experiment/fast/{__init__.py,delta.c} "$work/experiment/fast/"
cp "$root/experiment/nlp/data.py" "$work/experiment/nlp/"
cp "$root"/scale/code/{corpora,protection}.py "$work/scale/code/"

# Offline use is possible by staging the hash-pinned files first.
for rel in experiment/model/{config.json,tokenizer_config.json,tokenizer.json,model.safetensors.index.json,model.safetensors} \
           experiment/nlp/{ptb.test.txt,SST-2.zip} \
           scale/data/{wiki_validation.parquet,ag_news_train.parquet,wiki_test.parquet,ag_news_test.parquet}; do
  if [[ -f "$root/$rel" ]]; then
    mkdir -p "$work/$(dirname "$rel")"
    cp "$root/$rel" "$work/$rel"
  fi
done
if [[ "$mode" == --reuse ]]; then
  # Use only locally generated, trusted artifacts from the original 0.8B run.
  cp "$root"/experiment/results/{plain_local.safetensors,plain_cache.pt,pilot.npz} "$work/experiment/results/"
  cp "$root"/experiment/state/{ptb_base.pt,test.pt} "$work/experiment/state/"
fi
cd "$work/experiment"
source env.sh
unset PTB_FILE
export FAST_DELTA=1 STREAM=1 RAYON_NUM_THREADS=1
export PYTHONPATH="$PWD:$work/scale/code:$here/follow" ATG_RETENTION_RUN="$work"
python bootstrap.py --direct
python nlp/data.py
cp model/tokenizer.json ../scale/data/
bash build.sh
python - <<'PY'
import corpora, protection, retention
import getdata, getguard, measure, second, verify_free, guard_shuffle, guard_repeat
assert len(retention.sample()[0]) == 256
assert len(protection.protection()) == 64
assert len(corpora.news()) >= 2688
print("Native kernels, imports, checkpoint files and corpus digests verified.")
PY
if [[ "$mode" == --check ]]; then exit 0; fi

if [[ "$mode" != --reuse ]]; then
  CORES=5 python -u train.py
  CORES=5 python -u make_states.py learn
  CORES=5 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 python -u matched.py score
  for split in base test; do
    CORES=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u make_states.py "$split"
  done
fi
src="$here/follow"
python -u "$src/getguard.py"
export STREAM=0
python -u "$src/design.py"
python -u "$src/getdata.py"
CORES=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u "$src/measure.py" compare
python -u "$src/measure.py" base
python -u "$src/analyze.py"
python -u "$src/verify_free.py"

python -u "$src/second.py" fit
python -u "$src/newwindows.py"
export CORES=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
python -u "$src/second.py" evaluate
python -u "$src/second.py" base
python -u "$src/analyze.py" --ext
python -u "$src/second.py" free
python -u "$src/guard_repeat.py"
python -u "$src/analyze.py" --guard

export CORES=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
python -u "$src/guard_shuffle.py"
python -u "$src/analyze.py" --shuffle
echo "Complete. See {out,extension,guard,shuffle}/{summary,paired}.csv under $work"
