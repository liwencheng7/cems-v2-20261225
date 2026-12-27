#!/bin/bash
set -euo pipefail
MODEL_PATH="$1"
PORT="${2:-18255}"
EXTRA_ARGS="${3:-}"
ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
export VLLM_USE_FLASHINFER_SAMPLER=0
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
if [ -n "${VLLM_BIN_DIR:-}" ]; then
    export PATH="${VLLM_BIN_DIR}:$PATH"
fi
echo $$ > "${ROOT_DIR}/vllm.pid"
exec vllm serve "$MODEL_PATH" \
  --host 127.0.0.1 --port "$PORT" --served-model-name cems-scorer \
  --gpu-memory-utilization 0.88 --max-model-len 4096 \
  --max-num-seqs 64 --max-num-batched-tokens 4096 \
  --enforce-eager --no-enable-log-requests --tokenizer-mode hf $EXTRA_ARGS
