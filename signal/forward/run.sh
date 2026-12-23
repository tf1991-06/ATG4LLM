#!/usr/bin/env bash
# Refit the small readouts and evaluate the existing CPU-trained models.
set -euo pipefail
usage() {
  echo "usage: bash run.sh PRIOR_STUDY [all|prepare|cached]" >&2
  exit 2
}
[[ $# -eq 1 || $# -eq 2 ]] || usage
stage="${2:-all}"
case "$stage" in all|prepare|cached) ;; *) usage ;; esac
here="$(cd "$(dirname "$0")" && pwd)"
root="$(realpath "${ATG_REPO:-$here/../..}")"
prior="$(realpath "$1")"
if [[ -d "$prior/study/evaldata" ]]; then prior="$prior/study"; fi
archive="$(realpath "$prior/evaldata/..")"
need() { [[ -e "$1" ]] || { echo "Missing input: $1" >&2; exit 1; }; }
need "$archive/evaldata"
need "$archive/results"
if [[ "$stage" == cached ]]; then
  : "${ATG_CACHE:?Set ATG_CACHE to a previous forward cache directory}"
  cache="$(realpath "$ATG_CACHE")"
  for stem in base pilot verify; do need "$cache/$stem.npz"; done
else
  need "$prior/models"
  need "$prior/base/axes.npz"
  if [[ -z "${ATG_MODEL:-}" && -d "$prior/../model" ]]; then ATG_MODEL="$prior/../model"; fi
  if [[ -z "${ATG_DATA:-}" && -d "$prior/../public_data" ]]; then ATG_DATA="$prior/../public_data"; fi
  if [[ -n "${ATG_MODEL:-}" ]]; then ATG_MODEL="$(realpath "$ATG_MODEL")"; fi
  if [[ -n "${ATG_DATA:-}" ]]; then export ATG_DATA="$(realpath "$ATG_DATA")"; fi
fi
for d in 0 1 2; do
  for o in SNQ NQS QSN; do
    t="${o:0:1}"
    need "$archive/evaldata/d${d}_$t.npz"
    if [[ "$stage" == cached ]]; then
      need "$cache/verify_${d}_${t}_init.npz"
    else
      need "$prior/base/d${d}_${t}_start.pt"
    fi
    for method in F G; do
      need "$archive/results/d${d}_${o}_$method.npz"
      if [[ "$stage" == cached ]]; then
        need "$cache/verify_${d}_${t}_$method.npz"
      else
        need "$prior/models/d${d}_${o}_$method.safetensors"
      fi
    done
  done
done
(cd "$here" && sha256sum -c plans/original.sha256)
work="$(mktemp -d "$(realpath "${TMPDIR:-/tmp}")/atg-signal.XXXXXXXX")"
echo "Working directory: $work"
mkdir -p "$work"/{study,results}
cp "$here"/study/*.py "$work/study/"
ln -s "$archive/evaldata" "$work/study/evaldata"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CORES=8 MALLOC_ARENA_MAX=2
export KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE RAYON_NUM_THREADS=1
export PYTHONPATH="$work/study:$work${PYTHONPATH:+:$PYTHONPATH}"
cd "$work"
python -c 'import sys; sys.exit(0 if __debug__ else "Enable Python assertions")'
if [[ "$stage" == cached ]]; then
  ln -s "$cache" cache
else
  mkdir -p cache fast
  cp "$root/experiment"/{engine,decode_cached,layers}.py study/
  cp "$root/experiment/bootstrap.py" .
  cp "$root/experiment/fast"/{__init__.py,delta.c} fast/
  cp "$root/sequential/train"/{core24,infra,sample,feature3,semantic,semantic_fit,semantic_stream,tri_geom}.py study/
  cp "$root/sequential/train/inputs"/{public_inputs.py,corpora.json,split.json} .
  cp "$here/novel.py" .
  ln -s "$prior/models" study/models
  ln -s "$prior/base" study/base
  gcc -O3 -mavx2 -mfma -ffp-contract=fast -fopenmp -shared -fPIC fast/delta.c -lm -o fast/delta.so
  if [[ -n "${ATG_MODEL:-}" ]]; then
    ln -s "$ATG_MODEL" model
    python bootstrap.py --check-only
  else
    python bootstrap.py --direct
  fi
  python public_inputs.py
  python novel.py
  python - <<'PY'
import forward, replicate, make_features, sample, panels, handoff, diagnose
assert len(sample.inputs()['wiki']) == 128
for split, size in [('base',192),('pilot',176),('verify',256)]:
    rows = panels.cases(split)
    assert len(rows) == 3*size
    assert all(5 <= len(panels.body(row, t)) <= 14 for t, row in rows)
print('Reference, pilot and verification inputs ready')
PY
  if [[ "$stage" == prepare ]]; then exit 0; fi
  python -u study/make_features.py base pilot verify
  python -u study/forward.py verify
  python -u study/replicate.py
fi
python study/handoff.py
python study/diagnose.py
python study/summarize_router.py
python study/length_control.py
python study/summarize_audit.py
python study/output_audit.py --extract
python study/buffers.py --extract
python study/compare_fg.py --extract
python study/verify_results.py
echo "Results: $work/results"
