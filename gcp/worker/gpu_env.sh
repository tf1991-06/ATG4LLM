#!/usr/bin/env bash
# Sourced by cloud_worker.sh in a fresh directory.
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 CORES=4
export ATG_DEVICE=cuda ATG_BLOCK_TOKENS=4096
export PYTHONPATH="$PWD/.cuda_packages${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
# The image provides PyTorch and CUDA. Do not run source builds or remote model code.
timeout 5m python3 -m pip install --isolated --disable-pip-version-check \
  --no-cache-dir --only-binary=:all: --no-deps --require-hashes \
  --target .cuda_packages -r requirements-gpu.txt
python3 - <<'PY'
import sys, torch, numpy, tokenizers, duckdb, safetensors
assert torch.cuda.is_available(), "CUDA is not available"
assert (numpy.__version__, tokenizers.__version__, duckdb.__version__,
        safetensors.__version__) == ("2.3.5", "0.22.2", "1.4.3", "0.8.0")
gpu = torch.cuda.get_device_properties(0)
print("Using", gpu.name, gpu.total_memory / 2**30, "GiB", torch.__version__, sys.version)
PY
timeout 10m python3 public_inputs.py
