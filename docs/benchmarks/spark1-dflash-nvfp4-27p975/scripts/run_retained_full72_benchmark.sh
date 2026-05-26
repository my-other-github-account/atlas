#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/dnola/atlas-dflash-spark1}"
PORT="${PORT:-9362}"
LABEL="q35_nvfp4_full72_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1"
MODEL_ID="${MODEL_ID:-qwen35-nvfp4-dflash-full72-ssmprefillm128-r1}"
PROMPTS="${PROMPTS:-$ROOT/prompts/atlas_diverse_72.jsonl}"
OUTPUT="${OUTPUT:-$ROOT/artifacts/dflash/dflash_benchmark_${LABEL}.json}"

cd "$ROOT"
mkdir -p "$(dirname "$OUTPUT")"

curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null

python3 scripts/bench_atlas.py \
  --base-url "http://127.0.0.1:${PORT}" \
  --prompts "$PROMPTS" \
  --output "$OUTPUT" \
  --label "$LABEL" \
  --mode dflash \
  --max-tokens 160 \
  --temperature 0.0 \
  --concurrency 1 \
  --timeout 300 \
  --min-prompts 72 \
  --model-id "$MODEL_ID"

python3 - <<'PY' "$OUTPUT"
import json, sys
p=sys.argv[1]
d=json.load(open(p))
s=d['summary']
print(json.dumps({
  'output': p,
  'prompt_count': s['prompt_count'],
  'success_count': s['success_count'],
  'completion_tokens_total': s['completion_tokens_total'],
  'wall_seconds': s['wall_seconds'],
  'aggregate_output_tps': s['aggregate_output_tps'],
}, indent=2))
PY
