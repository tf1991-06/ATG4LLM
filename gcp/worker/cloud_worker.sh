#!/usr/bin/env bash
# Each model has one writer. Only the parent process scores and exports the runs.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
count=$1
[[ "$count" == 1 || "$count" == 2 ]] || exit 2
on_exit() {
  local result=$?
  trap - EXIT
  python3 export_partial.py || result=3
  exit "$result"
}
trap on_exit EXIT
sha256sum -c PLAN.sha256

# Allow the guest agent and driver to finish initializing in parallel with boot.
ready=false
for _ in {1..30}; do
  if timeout 10s nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; then
    ready=true
    break
  fi
  sleep 5
done
[[ "$ready" == true ]] || exit 20

# Locate the CUDA-enabled Python on the pinned DLVM image.
ready=false
for v in /opt/conda/bin /opt/pytorch/bin /opt/venv/bin /opt/conda/envs/*/bin \
         /opt/*/venv/bin /opt/*/bin /usr/local/bin /usr/bin; do
  if [[ -x "$v/python3" ]] && timeout 45s "$v/python3" -c \
      'import sys; assert sys.version_info[:2] == (3,12); import torch; assert torch.cuda.device_count() >= int(sys.argv[1])' "$count" 2>/dev/null; then
    export PATH="$v:$PATH"
    ready=true
    break
  fi
done
[[ "$ready" == true ]] || exit 21
# shellcheck source=gpu_env.sh
source ./gpu_env.sh

train() {
  export CUDA_VISIBLE_DEVICES="$1"
  shift
  local size
  for size in "$@"; do
    echo "Starting ${size}B"
    (python3 -u fetch_size.py "$size" && python3 -u run_cuda.py "$size" --batch 1) \
        > "m$size/execution.log" 2>&1 || { echo "Failed ${size}B"; return 1; }
    echo "$size" >> trained.txt
  done
}

if [[ "$count" == 2 ]]; then
  train 0 9 & p1=$!
  train 1 0.8 2 4 & p2=$!
else
  train 0 0.8 2 4 9 & p1=$!
fi
# Snapshot only committed route outputs. The supervisor uploads every 20 min.
while kill -0 "$p1" 2>/dev/null || { [[ "$count" == 2 ]] && kill -0 "$p2" 2>/dev/null; }; do
  sleep 30
  python3 export_partial.py
done
code=0
wait "$p1" || code=1
if [[ "$count" == 2 ]]; then wait "$p2" || code=1; fi
if [[ -s trained.txt ]]; then
  mapfile -t sizes < trained.txt
  python3 validate_sizes.py "${sizes[@]}"
  python3 stats_sizes.py --old m0.8
fi
[[ "$code" == 0 && $(wc -l < trained.txt) == 4 ]] || exit 1
cp trained.txt completed.txt
