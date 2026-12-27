#!/bin/bash
set -euo pipefail
ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
MODEL_DIR="${MODEL_DIR:?Please set MODEL_DIR to your local Qwen3-14B-AWQ path}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PORT="${PORT:-18255}"
cd "${ROOT_DIR}"

VLLM_PID=""
stop_vllm() {
    if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" 2>/dev/null; then
        echo "[cleanup] Stopping vLLM process group/pid ${VLLM_PID}"
        pkill -TERM -P "${VLLM_PID}" 2>/dev/null || true
        kill -TERM "${VLLM_PID}" 2>/dev/null || true
        for _ in $(seq 1 15); do
            if ! kill -0 "${VLLM_PID}" 2>/dev/null; then break; fi
            sleep 1
        done
        pkill -KILL -P "${VLLM_PID}" 2>/dev/null || true
        kill -KILL "${VLLM_PID}" 2>/dev/null || true
    fi
    pkill -TERM -f "vllm.*--port ${PORT}" 2>/dev/null || true
    sleep 2
    VLLM_PID=""
}
trap stop_vllm EXIT

echo "=== COGMED_RERUN_START $(date -Is) ==="
bash "${ROOT_DIR}/scripts/serve_gpu1.sh" "${MODEL_DIR}" "${PORT}" \
    "--structured-outputs-config.backend xgrammar --structured-outputs-config.disable_any_whitespace true" \
    > "${ROOT_DIR}/vllm_qwen14_rerun.log" 2>&1 &
VLLM_PID=$!
echo "[start] vLLM PID=${VLLM_PID}"

READY=0
for i in $(seq 1 150); do
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
        echo "[error] vLLM exited early!"
        tail -n 40 "${ROOT_DIR}/vllm_qwen14_rerun.log"
        exit 1
    fi
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
        echo "[ready] vLLM healthy after $((i*2))s"
        READY=1
        break
    fi
    sleep 2
done
if [ "${READY}" -ne 1 ]; then
    echo "[error] vLLM failed to become ready in 300s"
    tail -n 40 "${ROOT_DIR}/vllm_qwen14_rerun.log"
    exit 1
fi

echo "[run] Starting evidence_v2_clean.py (qwen14_clean_rerun / cogmed) at $(date -Is)"
"${PYTHON_BIN}" "${ROOT_DIR}/src/evidence_v2_clean.py" \
    --root "${ROOT_DIR}" \
    --model-dir "${MODEL_DIR}" \
    --model-identity Qwen3-14B-AWQ \
    --scorer-tag qwen14_clean_rerun \
    --url "http://127.0.0.1:${PORT}/v1" \
    --model cems-scorer \
    --mode full \
    --workers 24 \
    --is-qwen3 \
    cogmed

echo "[gpu] Stopping vLLM before CPU evaluation at $(date -Is)"
stop_vllm
sleep 3
echo "[gpu] Post-release nvidia-smi:"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader

echo "[eval] Running evaluate_v2.py at $(date -Is)"
"${PYTHON_BIN}" "${ROOT_DIR}/src/evaluate_v2.py" \
    --root "${ROOT_DIR}" \
    --scorer-tag qwen14_clean_rerun \
    cogmed

echo "=== COGMED_RERUN_DONE $(date -Is) ==="
