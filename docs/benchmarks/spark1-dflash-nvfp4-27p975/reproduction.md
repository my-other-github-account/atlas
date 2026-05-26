# Atlas DFlash NVFP4 Spark-1 retained-result reproduction guide

Audience: engineer reproducing @banana_baeee's retained Atlas DFlash NVFP4 Spark-1 result from public Atlas plus model assets.

Status of the retained result, 2026-05-26T14:25Z:

- Retained DFlash output throughput: `27.97569834038817 tok/s`.
- This is a valid retained full72 result, not a 30 tok/s closure.
- 30.0 tok/s overlay still fails: deficit `2.0243 tok/s` / `6.75%`.
- Exactness: PASS, LuceBox-equivalent gate.
- Fair baseline: true.
- Quality spotcheck: true.
- Prompt contract: `prompt_count=72`, `max_tokens=160`, `temperature=0.0`, `concurrency=1`.
- DFlash artifact:
  `/Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/dflash/dflash_benchmark_q35_nvfp4_full72_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1.json`
- Summary receipt:
  `/Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/nvfp4_final_summary.json`
- Atlas base commit recorded in the summary: `87b7bb3279c33b130cf98ced6f13d79d5cde013c`.
- Retained Spark binary sha256: `d9b9e2b09e3cac4e8a71d7a6041a03983fd3652c4babc7e929d7a0931794cd15`.

## Public repo and patch base

Public Atlas remote discovered from the source tree:

```bash
git remote -v
# origin https://github.com/Avarok-Cybersecurity/atlas
```

Use this base:

```bash
git clone https://github.com/Avarok-Cybersecurity/atlas atlas
cd atlas
git checkout 87b7bb3279c33b130cf98ced6f13d79d5cde013c
```

Apply the reproduction patch bundle generated from the working result tree:

```bash
# From /home/dnola/atlas-dflash-spark1, after copying this repro/ directory there:
cd /home/dnola/atlas-dflash-spark1/atlas

git apply --index ../repro/patches/0001-atlas-dflash-nvfp4-retained-27_975.patch
```

If the patch is regenerated locally, run:

```bash
cd /Users/macmini/codex-goals/atlas-dflash-spark1
bash repro/make_patch_bundle.sh
```

Patch scope / PR plan:

1. PR 1: Atlas DFlash correctness/runtime path.
   Include the DFlash verifier path changes, chunked gamma4 path, secondary-stream overlap, proposer graph, verifier row-argmax, deferred draft readback / device accept compare, full-vocab and NVFP4 quantization support needed by DFlash, plus tests/docs that make the path auditable.
2. PR 2: GB10/Qwen3.5-27B NVFP4 prefill-performance path.
   Include transposed dense-FFN prefill, dense-FFN m128 thresholding, dense-SSM prefill m128 knobs, and the associated kernel/weight-loader changes. Keep all performance features env-gated and default-off unless upstream wants a different public API.

The retained command stack uses env-gated switches; the PRs should not pretend 30 tok/s is closed.

## Required assets

On Spark-1 in the verified environment:

```text
Workspace:       /home/dnola/atlas-dflash-spark1
Atlas checkout:  /home/dnola/atlas-dflash-spark1/atlas
Model:           /home/dnola/models/spark6-Qwen3.5-27B-NVFP4
Drafter:         /home/dnola/atlas-dflash-spark1/drafters/qwen35-dflash
Prompts:         /home/dnola/atlas-dflash-spark1/prompts/atlas_diverse_72.jsonl
```

The model is stock/base NVFP4. Do not substitute fine-tuned, abliterated, distilled, uncensored, or heretic quant variants.

No secrets are needed in the commands below. If model download requires Hugging Face auth, source a local secret file outside the repo; do not commit or publish tokens.

## Hardware and access assumptions

- Runtime host: Spark-1 / GB10 / `sm_121`, 119.7 GB GPU memory observed in the retained server log.
- Spark-1 remote access from the local controller:

```bash
ssh -J spark-6-ts dnola@192.168.201.1
```

Spark-6 is only the jump host. Do not run the workload there.

Before benchmarking, keep Spark-1 otherwise idle. The full72 retained run was concurrency=1 and should not share VRAM/SMs with sibling runs.

## Build on Spark-1

```bash
ssh -J spark-6-ts dnola@192.168.201.1
cd /home/dnola/atlas-dflash-spark1/atlas

source ~/.cargo/env
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$HOME/.cargo/bin:$CUDA_HOME/bin:$PATH"
export ATLAS_TARGET_MODEL=qwen3.5-27b

cargo build --release -p spark-server --bin spark --no-default-features --features cuda
sha256sum target/release/spark
# expected retained binary sha256:
# d9b9e2b09e3cac4e8a71d7a6041a03983fd3652c4babc7e929d7a0931794cd15  target/release/spark
```

If the sha differs, do not compare numbers as the retained result; record it as a new binary line.

## Server launch command

Preferred: use the helper script in this directory after copying `repro/` to the Spark-1 workspace.

```bash
cd /home/dnola/atlas-dflash-spark1
bash repro/launch_retained_dflash_server.sh
```

Equivalent explicit command:

```bash
cd /home/dnola/atlas-dflash-spark1/atlas

export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"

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

exec target/release/spark serve \
  --model-from-path /home/dnola/models/spark6-Qwen3.5-27B-NVFP4 \
  --model-name qwen35-nvfp4-dflash-full72-ssmprefillm128-r1 \
  --port 9362 \
  --max-seq-len 512 \
  --kv-cache-dtype nvfp4 \
  --gpu-memory-utilization 0.80 \
  --max-num-seqs 1 \
  --max-batch-size 1 \
  --kv-high-precision-layers 0 \
  --disable-thinking \
  --dflash \
  --draft-model /home/dnola/atlas-dflash-spark1/drafters/qwen35-dflash \
  --dflash-gamma 4 \
  --dflash-window-size 4096
```

Server log receipts from the retained run:

- Port: `9362`.
- Model path: `/home/dnola/models/spark6-Qwen3.5-27B-NVFP4`.
- Drafter path: `/home/dnola/atlas-dflash-spark1/drafters/qwen35-dflash`.
- Selected kernel target: `(sm_121, qwen3.5-27b, nvfp4)`.
- Scheduler: `max_batch=1`, `num_drafts=3`, `chunked_prefill=true`, `max_prefill_tokens=512`.
- DFlash installed as active proposer, `gamma=4`.

## Benchmark command

Run from another SSH session after `/v1/models` is reachable:

```bash
cd /home/dnola/atlas-dflash-spark1

python3 scripts/bench_atlas.py \
  --base-url http://127.0.0.1:9362 \
  --prompts /home/dnola/atlas-dflash-spark1/prompts/atlas_diverse_72.jsonl \
  --output /home/dnola/atlas-dflash-spark1/artifacts/dflash/dflash_benchmark_q35_nvfp4_full72_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1.json \
  --label q35_nvfp4_full72_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1 \
  --mode dflash \
  --max-tokens 160 \
  --temperature 0.0 \
  --concurrency 1 \
  --timeout 300 \
  --min-prompts 72 \
  --model-id qwen35-nvfp4-dflash-full72-ssmprefillm128-r1
```

Expected retained benchmark summary fields:

```json
{
  "prompt_count": 72,
  "success_count": 72,
  "failure_count": 0,
  "max_tokens": 160,
  "temperature": 0.0,
  "concurrency": 1,
  "wall_seconds": 348.26655197143555,
  "prompt_tokens_total": 4370,
  "completion_tokens_total": 9743,
  "aggregate_output_tps": 27.97569834038817
}
```

Small run-to-run noise is possible. For publication, label anything with a different binary sha or env stack as a new result, not the retained result.

## Verification command and expected output

After copying the DFlash artifact and server log back to the local control workspace and updating `artifacts/nvfp4_final_summary.json`, run:

```bash
cd /Users/macmini/codex-goals/atlas-dflash-spark1
bash ./scripts/verify.sh; echo EXIT=$?
```

Expected retained-line behavior:

```text
--- Atlas DFlash exactness gate ---
PASS exactness_gate: lucebox-equivalent
NVFP4 fine-grained speedup evidence present: artifacts/nvfp4_fine_grained_dflash_speedup/.../speedup_instrumentation_summary.json
PASS nvfp4_dflash_speedup_with_fair_baseline
...
NVFP4 DFlash output tok/s below new 30.0 gate: 27.97569834038817
EXIT=1
```

Interpretation:

- Exactness PASS.
- Fair-baseline / speedup PASS (`speedup=2.1283861849197974`, AR `13.144712755655855 tok/s`, DFlash `27.97569834038817 tok/s`).
- 30 tok/s overlay FAIL is expected for this retained result.

## Audit receipts to preserve

Keep these with any public/private handoff:

```text
artifacts/nvfp4_final_summary.json
artifacts/dflash/dflash_benchmark_q35_nvfp4_full72_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1.json
artifacts/logs/dflash_server_q35_nvfp4_full72_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1.log
artifacts/ar/ar_benchmark_q35_nvfp4_full72_c1_mn1_mb1_s512_f32_nvfp4kv_fullvocab_current.json
artifacts/exactness_gate_result.json
```

Quality receipt in the retained summary:

- New artifact response text is byte-identical to the prior retained full72 on 72/72 prompts.
- Completion token total is unchanged at 9743.
- 3-gram repeated >=5-consecutive scan: 0/72 in the new artifact and 0/72 in the archived prior retained baseline.

## Troubleshooting

Stale server / port in use:

```bash
ssh -J spark-6-ts dnola@192.168.201.1
ss -ltnp | grep ':9362' || true
pgrep -af 'target/release/spark|spark serve|atlas-dflash-spark1' || true
```

Kill only exact stale Atlas/Spark-1 processes from this workspace. Do not kill unrelated Spark-1 jobs.

VRAM not clean:

```bash
nvidia-smi
```

The retained run saw about 115 GB free before load. If a sibling run is consuming VRAM, wait or use a new uncontended slot.

Dirty tree / binary mismatch:

```bash
cd /home/dnola/atlas-dflash-spark1/atlas
git status --short
git rev-parse HEAD
sha256sum target/release/spark
```

If `sha256sum` does not equal `d9b9e2b09e3cac4e8a71d7a6041a03983fd3652c4babc7e929d7a0931794cd15`, record the new sha in the artifact summary and do not call it the retained line.

Label/source audit:

- Check `artifacts/nvfp4_final_summary.json` `dflash_artifact` matches the benchmark JSON being cited.
- Check `atlas_commit` is `87b7bb3279c33b130cf98ced6f13d79d5cde013c` plus the patch bundle.
- Check `model_format` is `nvfp4`.
- Check `fair_baseline=true` and `quality_spotcheck_pass=true`.
- Check prompt count is 72 and benchmark uses `--min-prompts 72`.
- Do not silently redact technical knobs. Redact only credentials/secrets.

## Files in this repro directory

```text
README.md                                  this guide
launch_retained_dflash_server.sh           server launcher for the retained env stack
run_retained_full72_benchmark.sh           benchmark launcher
make_patch_bundle.sh                       regenerates repro/patches/0001... from local source tree
patches/0001-atlas-dflash-nvfp4-retained-27_975.patch  generated patch bundle
```
