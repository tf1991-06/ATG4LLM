#!/usr/bin/env bash
# Local Linux CPU runner. It never dispatches a workflow or creates a VM.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
case "${1:-fit}" in test|prepare|fit) ;; *) echo "usage: bash run.sh [test|prepare|fit]" >&2; exit 2;; esac
run="$(mktemp -d "${TMPDIR:-/tmp}/atg-sequential.XXXXXXXX")"
echo "Working directory: $run"
mkdir -p "$run"/{study,fast}
cp "$here"/*.py "$run/study/"
cp "$root"/experiment/{engine,decode_cached,layers}.py "$run/study/"
cp "$root"/experiment/bootstrap.py "$run/"
cp "$root"/experiment/fast/{__init__.py,delta.c} "$run/fast/"
cp "$root"/gcp/worker/{public_inputs.py,fetch_size.py,corpora.json,split.json} "$run/"
cp "$root"/gcp/worker/{tri_geom,score_probes}.py "$run/study/"
export PYTHONPATH="$run/study:$run${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CORES=8 MALLOC_ARENA_MAX=2
export KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE RAYON_NUM_THREADS=1
if [[ -n "${ATG_DATA:-}" ]]; then export ATG_DATA="$(realpath "$ATG_DATA")"; fi
if [[ -n "${ATG_MODEL:-}" ]]; then ln -s "$(realpath "$ATG_MODEL")" "$run/model"; fi
cd "$run"
python -m compileall -q study
python study/semantic_test.py
if [[ "${1:-fit}" == test ]]; then exit 0; fi
gcc -O3 -mavx2 -mfma -ffp-contract=fast -fopenmp -shared -fPIC fast/delta.c -lm -o fast/delta.so
if [[ -n "${ATG_MODEL:-}" ]]; then
    python bootstrap.py --check-only
else
    python bootstrap.py --direct
fi
python public_inputs.py
python - <<'PY'
import sample, infra, semantic_stream, semantic_stats
assert sum(map(len,sample.load().values())) == 1680
assert all(len(v)==192 for v in infra.items().values())
print('Inputs verified')
PY
if [[ "${1:-fit}" == prepare ]]; then exit 0; fi
python -u study/core24.py 0 1 2
python -u study/before.py
python -u study/prepare.py
python study/unit3.py
python -u study/seed3.py
python -u study/fit3.py 0,1,2 SNQ,NQS,QSN ABCDE --keep
python -u study/semantic_stream.py 0,1,2 SNQ,NQS,QSN FG --keep
python -u study/semantic_verify.py FG 3
python study/semantic_audit.py
python study/semantic_gaps.py
python study/semantic_weights.py
python study/semantic_stats.py
echo "Results: $run/study/semantic_stats"
