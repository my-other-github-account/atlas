#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/dnola/atlas-dflash-spark1}"
ATLAS_DIR="${ATLAS_DIR:-$ROOT/atlas}"
MODEL_DIR="${MODEL_DIR:-/home/dnola/models/spark6-Qwen3.5-27B-NVFP4}"
DRAFT_MODEL_DIR="${DRAFT_MODEL_DIR:-$ROOT/drafters/qwen35-dflash}"
PORT="${PORT:-9362}"
MODEL_NAME="${MODEL_NAME:-qwen35-nvfp4-dflash-full72-ssmprefillm128-r1}"
LOG="${LOG:-$ROOT/artifacts/logs/dflash_server_q35_nvfp4_full72_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1.log}"
PID_FILE="${PID_FILE:-$ROOT/artifacts/logs/dflash_server_q35_nvfp4_full72_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1.pid}"

mkdir -p "$(dirname "$LOG")"

if [[ ! -x "$ATLAS_DIR/target/release/spark" ]]; then
  echo "missing spark binary: $ATLAS_DIR/target/release/spark" >&2
  exit 1
fi
if [[ ! -d "$MODEL_DIR" ]]; then
  echo "missing model dir: $MODEL_DIR" >&2
  exit 1
fi
if [[ ! -d "$DRAFT_MODEL_DIR" ]]; then
  echo "missing drafter dir: $DRAFT_MODEL_DIR" >&2
  exit 1
fi
if ss -ltn | grep -q ":${PORT}\b"; then
  echo "port $PORT already in use" >&2
  exit 1
fi

cd "$ATLAS_DIR"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$CUDA_HOME/bin:$PATH"

# Retained 27.97569834038817 tok/s env stack.
export ATLAS_DFLASH_BATCH4=1
export ATLAS_DFLASH_PROPOSER_GRAPH=1
export ATLAS_DFLASH_DISABLE_VERIFY_BATCH_ARGMAX=1
export ATLAS_DFLASH_FORCE_CHUNKED_VERIFY=1
export ATLAS_DFLASH_INLINE_REPROPOSE=1
export ATLAS_DFLASH_QUANTIZATION=all
export ATLAS_FORCE_FULL_VOCAB=1
export ATLAS_MTP_ALLOW_MULTI_SEQ=1
export ATLAS_SSM_ENABLE_F32_DECODE=1
export ATLAS_SSM_DISABLE_F32_DECODE=0
export ATLAS_DFLASH_DEFER_DRAFT_READBACK=1
export ATLAS_DFLASH_DEVICE_ACCEPT_COMPARE=1
export ATLAS_DFLASH_FFN_PREFILL_T=1
export ATLAS_DFLASH_FFN_PREFILL_M128=1
export ATLAS_DFLASH_FFN_PREFILL_M128_MIN_TOKENS=33
export ATLAS_DFLASH_SSM_PREFILL_M128=1
export ATLAS_DFLASH_SSM_PREFILL_M128_MIN_TOKENS=33

"$ATLAS_DIR/target/release/spark" serve \
  --model-from-path "$MODEL_DIR" \
  --model-name "$MODEL_NAME" \
  --port "$PORT" \
  --max-seq-len 512 \
  --kv-cache-dtype nvfp4 \
  --gpu-memory-utilization 0.80 \
  --max-num-seqs 1 \
  --max-batch-size 1 \
  --kv-high-precision-layers 0 \
  --disable-thinking \
  --dflash \
  --draft-model "$DRAFT_MODEL_DIR" \
  --dflash-gamma 4 \
  --dflash-window-size 4096 \
  >"$LOG" 2>&1 &

pid=$!
echo "$pid" > "$PID_FILE"
echo "server pid=$pid log=$LOG"

for _ in $(seq 1 180); do
  if curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "ready: http://127.0.0.1:${PORT}"
    exit 0
  fi
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "server exited early; tail of log:" >&2
    tail -80 "$LOG" >&2 || true
    exit 1
  fi
  sleep 1
done

echo "server did not become ready; pid=$pid log=$LOG" >&2
exit 1
