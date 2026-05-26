# Atlas DFlash NVFP4 Spark-1 fork staging checklist

Generated: 2026-05-26T14:30:59Z
Owner/attribution for public-facing work: @banana_baeee
Status: staging plan only. DO NOT push, open PRs, or post upstream without explicit approval.

## 0. Current retained receipt

This plan stages the current retained Spark-1 NVFP4 DFlash result, not the still-open 30 tok/s target.

Retained result:
- DFlash output tok/s: 27.97569834038817
- AR output tok/s: 13.144712755655855
- Speedup: 2.1283861849197974x
- Prompt contract: 72 prompts, max_tokens=160, temperature=0.0, concurrency=1
- Exactness/quality: lucebox-equivalent PASS, fair_baseline=true, quality_spotcheck_pass=true
- Full72 DFlash artifact: /Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/dflash/dflash_benchmark_q35_nvfp4_full72_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1.json
- Summary: /Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/nvfp4_final_summary.json
- Public Atlas base commit in summary: 87b7bb3279c33b130cf98ced6f13d79d5cde013c
- Spark-1 binary path: /home/dnola/atlas-dflash-spark1/atlas/target/release/spark
- Retained binary sha256: d9b9e2b09e3cac4e8a71d7a6041a03983fd3652c4babc7e929d7a0931794cd15
- DFlash reference commit: 94e4abc5e0c31b67bc1a9d30f1cc34ece28a8756

Meaning of the number:
- It is the best retained legal full72 run in this workspace as of 2026-05-26T14:25Z.
- It preserves byte-identical response_text for 72/72 prompts against the prior lucebox-equivalent retained line, with completion_tokens_total=9743.
- It does NOT close the 30.0 tok/s overlay; the remaining deficit is 2.0243 tok/s (~6.75%).

## 1. Repos and remotes

Local control workspace:

```bash
cd /Users/macmini/codex-goals/atlas-dflash-spark1
```

Local Atlas submodule/source tree:

```bash
cd /Users/macmini/codex-goals/atlas-dflash-spark1/srcdeps/atlas
git remote -v
# observed:
# origin https://github.com/Avarok-Cybersecurity/atlas
# fork   https://github.com/my-other-github-account/atlas.git   # DO NOT use for publication unless owner is explicitly confirmed
```

Remote Spark-1 workspace:

```bash
ssh -J spark-6-ts dnola@192.168.201.1
cd /home/dnola/atlas-dflash-spark1
```

Important ownership rule:
- Use only a user-owned fork for pushing staging branches.
- Do not use the existing `fork` remote blindly; its owner is `my-other-github-account`, not verified as @banana_baeee.
- Do not open an upstream PR without explicit confirmation after the exact branch, diff, and PR body are shown.

## 2. Clean branch from public Atlas/base

Use a fresh clone or a clean worktree. Do not stage from the current dirty tree directly; it has many unrelated/falsified wave artifacts.

```bash
# local dry-run staging area
cd /Users/macmini/codex-goals/atlas-dflash-spark1
mkdir -p staging
cd staging

git clone https://github.com/Avarok-Cybersecurity/atlas atlas-dflash-public-stage
cd atlas-dflash-public-stage
git fetch origin
git checkout -B banana/dflash-nvfp4-spark1-27p975-base 87b7bb3279c33b130cf98ced6f13d79d5cde013c

git status --short
# must be empty before applying patches
```

Alternative using the existing submodule as source, but still staging into a clean worktree:

```bash
cd /Users/macmini/codex-goals/atlas-dflash-spark1/srcdeps/atlas
git fetch origin
git worktree add /Users/macmini/codex-goals/atlas-dflash-spark1/staging/atlas-dflash-public-stage 87b7bb3279c33b130cf98ced6f13d79d5cde013c
cd /Users/macmini/codex-goals/atlas-dflash-spark1/staging/atlas-dflash-public-stage
git checkout -B banana/dflash-nvfp4-spark1-27p975-base
```

## 3. Patch inputs and dependencies

Patch-report dependency:
- Required upstream task: t_13e13296, expected output:
  /Users/macmini/codex-goals/atlas-dflash-spark1/reports/atlas_dflash_nvfp4_patch_report_and_pr_plan.md
- That report should define the final minimal patch inventory and <=2 PR split.
- Until that report lands, the patch filenames below are staging placeholders with concrete generation commands.

Current source-diff facts from local Atlas tree vs base 87b7bb3:
- HEAD commit in dirty source tree: f118b7265e499ac19914c522682b80524afe6b2f
- Base commit: 87b7bb3279c33b130cf98ced6f13d79d5cde013c
- Aggregate tracked diff currently spans ~108 files, ~16964 insertions, ~2082 deletions.
- Untracked source files include:
  - kernels/gb10/common/dflash_accept_compare.cu
  - kernels/gb10/common/inferspark_prefill_paged_h128_dflash_graph.cu
- This aggregate diff is too broad for a public PR as-is. It must be split and audited to remove telemetry-only, falsified, and dirty-wave changes.

Staging patch file names to produce after t_13e13296 audit:

```text
reports/patches/0001-dflash-verifier-proposer-plumbing-env-gated.patch
reports/patches/0002-dflash-nvfp4-prefill-performance-env-gated.patch
reports/patches/0003-dflash-repro-docs-and-benchmark-receipts.patch  # optional docs-only if not folded into PR2
```

Dry-run commands to generate candidate patches from the current local tree, for audit only:

```bash
cd /Users/macmini/codex-goals/atlas-dflash-spark1
mkdir -p reports/patches
cd srcdeps/atlas

# Aggregate source candidate; audit/split before using.
git diff --binary 87b7bb3279c33b130cf98ced6f13d79d5cde013c -- . \
  > /Users/macmini/codex-goals/atlas-dflash-spark1/reports/patches/0000-current-dirty-aggregate-DO-NOT-APPLY-WITHOUT-AUDIT.patch

# Inventory snapshots for the patch report.
git diff --stat 87b7bb3279c33b130cf98ced6f13d79d5cde013c -- . \
  > /Users/macmini/codex-goals/atlas-dflash-spark1/reports/patches/current-dirty-diffstat.txt
git diff --name-status 87b7bb3279c33b130cf98ced6f13d79d5cde013c -- . \
  > /Users/macmini/codex-goals/atlas-dflash-spark1/reports/patches/current-dirty-name-status.txt
git ls-files --others --exclude-standard \
  > /Users/macmini/codex-goals/atlas-dflash-spark1/reports/patches/current-untracked-files.txt
```

Recommended <=2 PR split:

PR1: verifier/proposer correctness infrastructure, all default-off/env-gated
- DFlash chunked verifier plumbing required by the retained gamma4 path.
- Secondary stream overlap / sec_stream path.
- Proposer graph plumbing.
- Verifier row-argmax / disable verify batch argmax behavior.
- Deferred draft readback and device accept compare machinery.
- Any correctness tests proving deferred drafts resolve and exact-count canaries remain exact.

PR2: NVFP4 prefill performance path + reproducibility docs, all default-off/env-gated
- Prefill sample fast path.
- Dense-FFN transposed prefill: ATLAS_DFLASH_FFN_PREFILL_T=1.
- Dense-FFN m128 prefill: ATLAS_DFLASH_FFN_PREFILL_M128=1 and ATLAS_DFLASH_FFN_PREFILL_M128_MIN_TOKENS=33 for the retained run.
- Dense-SSM m128 prefill: ATLAS_DFLASH_SSM_PREFILL_M128=1 and ATLAS_DFLASH_SSM_PREFILL_M128_MIN_TOKENS=33 for the retained run.
- Weight-loader changes for transposed dense-FFN prefill.
- Benchmark/repro docs and scripts.

Known false/noise families to exclude unless the patch report explicitly says otherwise:
- W48-SAFE / persistent accept-results buffer variants: exactness-broken repeated-token output.
- MIN_TOKENS below 33 for m128: exactness or factual-prompt regression.
- SSM K64 fallback and SSM-only min25 lowering: slower on first honest factual prompt.
- WY32 SSM prefill: CUDA illegal address / canary regression lineage.
- MoE short-prefill routes on this checkpoint: unreachable; live target is dense Qwen3.5.
- Prefill unchunked/skip metadata/fused short-prefill count-only mirages.
- Adaptive K2/K3 and other falsified kgamma scheduler experiments.

## 4. Apply audited patches to the clean branch

After the patch report finalizes the exact patches:

```bash
cd /Users/macmini/codex-goals/atlas-dflash-spark1/staging/atlas-dflash-public-stage

git status --short  # must be clean

git apply --check /Users/macmini/codex-goals/atlas-dflash-spark1/reports/patches/0001-dflash-verifier-proposer-plumbing-env-gated.patch
git apply       /Users/macmini/codex-goals/atlas-dflash-spark1/reports/patches/0001-dflash-verifier-proposer-plumbing-env-gated.patch

git add -A
git commit -m "perf(dflash): add env-gated verifier/proposer plumbing"

git apply --check /Users/macmini/codex-goals/atlas-dflash-spark1/reports/patches/0002-dflash-nvfp4-prefill-performance-env-gated.patch
git apply       /Users/macmini/codex-goals/atlas-dflash-spark1/reports/patches/0002-dflash-nvfp4-prefill-performance-env-gated.patch

git add -A
git commit -m "perf(nvfp4): stage env-gated DFlash prefill paths"

# Optional docs-only commit if patch report keeps docs separate.
if [ -f /Users/macmini/codex-goals/atlas-dflash-spark1/reports/patches/0003-dflash-repro-docs-and-benchmark-receipts.patch ]; then
  git apply --check /Users/macmini/codex-goals/atlas-dflash-spark1/reports/patches/0003-dflash-repro-docs-and-benchmark-receipts.patch
  git apply /Users/macmini/codex-goals/atlas-dflash-spark1/reports/patches/0003-dflash-repro-docs-and-benchmark-receipts.patch
  git add -A
  git commit -m "docs(dflash): add Spark-1 NVFP4 reproduction guide"
fi
```

After each commit:

```bash
git diff --check HEAD~1..HEAD
git status --short
git log --oneline --decorate -5
```

## 5. Local build/check dry-run commands

Run on macOS control host first. These are cheap checks; they do not prove Spark-1 CUDA performance.

```bash
cd /Users/macmini/codex-goals/atlas-dflash-spark1/staging/atlas-dflash-public-stage

# Rust formatting/lint-ish checks.
cargo +1.93.1-aarch64-apple-darwin fmt --all -- --check

# Model crate check, no default features.
cargo +1.93.1-aarch64-apple-darwin check \
  -p spark-model \
  --lib \
  --no-default-features

# Server binary check using local Metal feature set.
cargo +1.93.1-aarch64-apple-darwin check \
  -p spark-server \
  --bin spark \
  --no-default-features \
  --features metal

# Known relevant scheduler correctness test if present after PR1.
cargo +1.93.1-aarch64-apple-darwin test \
  -p spark-server \
  chunked_dflash_resolves_deferred_drafts_when_enabled \
  --no-default-features \
  --features metal \
  -- --nocapture
```

If the local toolchain differs, record the installed toolchain and do not silently change commands:

```bash
rustup toolchain list
cargo --version
```

## 6. Remote Spark-1 build dry-run commands

Do not run workloads on Spark-6; it is only the jump host. Run build and benchmark on Spark-1.

Sync only the clean staging tree or push/pull the staging branch to Spark-1. Avoid rsyncing dirty local state.

```bash
# From local control host, after clean staging branch is committed locally:
cd /Users/macmini/codex-goals/atlas-dflash-spark1/staging/atlas-dflash-public-stage

git bundle create /tmp/atlas-dflash-staging.bundle HEAD ^87b7bb3279c33b130cf98ced6f13d79d5cde013c
scp -J spark-6-ts /tmp/atlas-dflash-staging.bundle dnola@192.168.201.1:/tmp/atlas-dflash-staging.bundle
```

On Spark-1:

```bash
ssh -J spark-6-ts dnola@192.168.201.1
cd /home/dnola/atlas-dflash-spark1/atlas

git fetch /tmp/atlas-dflash-staging.bundle HEAD:refs/heads/banana/dflash-nvfp4-spark1-27p975-stage
git checkout banana/dflash-nvfp4-spark1-27p975-stage
git status --short

source ~/.cargo/env
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$HOME/.cargo/bin:$CUDA_HOME/bin:$PATH"
export ATLAS_TARGET_MODEL=qwen3.5-27b

cargo build --release \
  -p spark-server \
  --bin spark \
  --no-default-features \
  --features cuda

sha256sum target/release/spark
# expected for retained source lineage: d9b9e2b09e3cac4e8a71d7a6041a03983fd3652c4babc7e929d7a0931794cd15
# if sha differs, do not fail immediately; compare source/patch-report provenance and rerun canaries/full72.
```

Pre-flight GPU/port checks before any server launch:

```bash
nvidia-smi
ps -eo pid,cmd | grep -E 'target/release/spark serve|bench_atlas.py' | grep -v grep || true
ss -ltnp | grep -E ':93[0-9][0-9]|:9001' || true
```

## 7. Retained run env stack

Use the summary's env stack, with explicit min-token values filled from the retained artifact/provenance. Keep knobs default-off in code; enable them only for reproduction.

```bash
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
```

Model assets used in the retained run:

```text
MODEL_DIR=/home/dnola/models/spark6-Qwen3.5-27B-NVFP4
DRAFT_MODEL_DIR=/home/dnola/atlas-dflash-spark1/drafters/qwen35-dflash
PROMPT_FILE=/home/dnola/atlas-dflash-spark1/prompts/atlas_diverse_72.jsonl
```

## 8. Cheap canaries

Use canaries before full72. These catch exactness/quality failures faster than subset/full72.

Common canary env:

```bash
cd /home/dnola/atlas-dflash-spark1
source ~/.cargo/env
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$HOME/.cargo/bin:$CUDA_HOME/bin:$PATH"

export MODEL_DIR=/home/dnola/models/spark6-Qwen3.5-27B-NVFP4
export DRAFT_MODEL_DIR=/home/dnola/atlas-dflash-spark1/drafters/qwen35-dflash
export KV_CACHE_DTYPE=nvfp4
export DFLASH_GAMMA=4
export MAX_SEQ_LEN=512
export GPU_MEMORY_UTILIZATION=0.60
export MAX_NUM_SEQS=1
export MAX_BATCH_SIZE=1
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
```

Canary 1: exact-count prompt. Expected text is exact 1..20, finish_reason=stop. Any repeated-token garbage is a hard fail.

```bash
PORT=9360 \
MODEL_NAME=q35_nvfp4_dflash_count_gamma4_ffnprefilltm128min33_ssmprefillm128 \
PROMPT='Count from 1 to 20 separated by single spaces, then stop.' \
OUTPUT=artifacts/dflash/probe_q35_nvfp4_count_gamma4_ffnprefilltm128min33_ssmprefillm128_stage.json \
TRACE_JSON=logs/q35_nvfp4_count_gamma4_ffnprefilltm128min33_ssmprefillm128_stage_trace.jsonl \
SERVER_LOG=logs/dflash_server_q35_nvfp4_count_gamma4_ffnprefilltm128min33_ssmprefillm128_stage.log \
bash scripts/run_qwen35_fp8_dflash_probe.sh
```

Canary 2: dialogue/support prompt. Expected: clean dialogue response; no 3-gram repeated >=5 consecutive, no finish_reason=length pathology.

```bash
PORT=9361 \
MODEL_NAME=q35_nvfp4_dflash_dialogue001_gamma4_ffnprefilltm128min33_ssmprefillm128 \
PROMPT='Support dialogue canary: answer briefly and naturally.' \
OUTPUT=artifacts/dflash/probe_q35_nvfp4_dialogue001_gamma4_ffnprefilltm128min33_ssmprefillm128_stage.json \
TRACE_JSON=logs/q35_nvfp4_dialogue001_gamma4_ffnprefilltm128min33_ssmprefillm128_stage_trace.jsonl \
SERVER_LOG=logs/dflash_server_q35_nvfp4_dialogue001_gamma4_ffnprefilltm128min33_ssmprefillm128_stage.log \
bash scripts/run_qwen35_fp8_dflash_probe.sh
```

Canary 3: first short factual prompt where threshold changes matter. Expected: quality-clean and not materially below the retained factual row.

```bash
PORT=9362 \
MODEL_NAME=q35_nvfp4_dflash_factual001_gamma4_ffnprefilltm128min33_ssmprefillm128 \
PROMPT='Who wrote Romeo and Juliet? Answer in one sentence.' \
OUTPUT=artifacts/dflash/probe_q35_nvfp4_factual001_gamma4_ffnprefilltm128min33_ssmprefillm128_stage.json \
TRACE_JSON=logs/q35_nvfp4_factual001_gamma4_ffnprefilltm128min33_ssmprefillm128_stage_trace.jsonl \
SERVER_LOG=logs/dflash_server_q35_nvfp4_factual001_gamma4_ffnprefilltm128min33_ssmprefillm128_stage.log \
bash scripts/run_qwen35_fp8_dflash_probe.sh
```

Canary acceptance rule:
- All canaries must be HTTP success.
- No repeated-token pathology.
- Count prompt must be exact.
- Dialogue/factual should be byte-identical or manually quality-clean relative to retained references.
- If any fail, stop; do not spend subset12/full72.

## 9. Subset12 and full72 reproduction

Subset12 first:

```bash
cd /home/dnola/atlas-dflash-spark1
PORT=9363
LABEL=q35_nvfp4_subset12_c1_gamma4_ffnprefilltm128min33_ssmprefillm128_stage
ARTIFACT=artifacts/dflash/dflash_benchmark_${LABEL}.json
TRACE=logs/${LABEL}_trace.jsonl
SERVER_LOG=logs/dflash_server_${LABEL}.log

# Start server in one shell/screen/tmux after exporting the env stack from section 7.
cd /home/dnola/atlas-dflash-spark1/atlas
ATLAS_DFLASH_TRACE_JSON=/home/dnola/atlas-dflash-spark1/$TRACE \
target/release/spark serve \
  --model-from-path /home/dnola/models/spark6-Qwen3.5-27B-NVFP4 \
  --model-name "$LABEL" \
  --port "$PORT" \
  --max-seq-len 512 \
  --kv-cache-dtype nvfp4 \
  --gpu-memory-utilization 0.60 \
  --max-num-seqs 1 \
  --max-batch-size 1 \
  --disable-thinking \
  --dflash \
  --draft-model /home/dnola/atlas-dflash-spark1/drafters/qwen35-dflash \
  --dflash-gamma 4 \
  --dflash-window-size 4096 \
  > /home/dnola/atlas-dflash-spark1/$SERVER_LOG 2>&1

# In a second shell, after /v1/models responds:
cd /home/dnola/atlas-dflash-spark1
python3 scripts/bench_atlas.py \
  --base-url http://127.0.0.1:${PORT} \
  --prompts prompts/atlas_diverse_12.jsonl \
  --output "$ARTIFACT" \
  --label "$LABEL" \
  --mode dflash \
  --max-tokens 160 \
  --temperature 0.0 \
  --concurrency 1 \
  --min-prompts 12
```

Expected subset12 reference from retained lineage:
- artifact: /Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/dflash/dflash_benchmark_q35_nvfp4_subset12_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1.json
- output tok/s: 28.62794061853619
- prompt_count=12, completion_tokens_total=1660, 12/12 success

Full72 command:

```bash
cd /home/dnola/atlas-dflash-spark1
PORT=9364
LABEL=q35_nvfp4_full72_c1_gamma4_ffnprefilltm128min33_ssmprefillm128_stage
ARTIFACT=artifacts/dflash/dflash_benchmark_${LABEL}.json
TRACE=logs/${LABEL}_trace.jsonl
SERVER_LOG=logs/dflash_server_${LABEL}.log

# Start server in one shell/screen/tmux after exporting section 7 env stack.
cd /home/dnola/atlas-dflash-spark1/atlas
ATLAS_DFLASH_TRACE_JSON=/home/dnola/atlas-dflash-spark1/$TRACE \
target/release/spark serve \
  --model-from-path /home/dnola/models/spark6-Qwen3.5-27B-NVFP4 \
  --model-name "$LABEL" \
  --port "$PORT" \
  --max-seq-len 512 \
  --kv-cache-dtype nvfp4 \
  --gpu-memory-utilization 0.60 \
  --max-num-seqs 1 \
  --max-batch-size 1 \
  --disable-thinking \
  --dflash \
  --draft-model /home/dnola/atlas-dflash-spark1/drafters/qwen35-dflash \
  --dflash-gamma 4 \
  --dflash-window-size 4096 \
  > /home/dnola/atlas-dflash-spark1/$SERVER_LOG 2>&1

# In a second shell, after /v1/models responds:
cd /home/dnola/atlas-dflash-spark1
python3 scripts/bench_atlas.py \
  --base-url http://127.0.0.1:${PORT} \
  --prompts prompts/atlas_diverse_72.jsonl \
  --output "$ARTIFACT" \
  --label "$LABEL" \
  --mode dflash \
  --max-tokens 160 \
  --temperature 0.0 \
  --concurrency 1 \
  --timeout 900 \
  --min-prompts 72
```

Expected full72 reference:
- artifact: /Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/dflash/dflash_benchmark_q35_nvfp4_full72_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1.json
- output tok/s: 27.97569834038817
- prompt_count=72, completion_tokens_total=9743, 72/72 success

## 10. Verification

Run from the control workspace after copying back the new full72 artifact and updating only a staging summary copy.

```bash
cd /Users/macmini/codex-goals/atlas-dflash-spark1
bash ./scripts/verify.sh
```

Expected current behavior for the retained line:
- exactness gate: PASS / lucebox-equivalent carries forward
- fair_baseline: true
- quality_spotcheck_pass: true
- speedup gate vs AR: PASS
- 30.0 tok/s overlay: FAIL while output_tps remains 27.97569834038817; this is expected unless the new run exceeds 30.

Do not mark the 30 tok/s goal closed unless verify.sh and the full72 artifact both show >=30.0 tok/s on the same fair contract.

## 11. GitHub fork/push commands — DO NOT RUN WITHOUT APPROVAL

These commands are prepared for after local/remote dry-run checks pass and the user explicitly approves pushing to a user-owned fork.

Auth/identity preflight:

```bash
# DO NOT RUN WITHOUT APPROVAL
gh auth status
gh repo view Avarok-Cybersecurity/atlas --json nameWithOwner,isPrivate

git config user.name
git config user.email
# Set an approved public/noreply identity before committing/amending if needed.
```

Create or verify a true user-owned fork:

```bash
# DO NOT RUN WITHOUT APPROVAL
# Replace USER with the approved GitHub owner for @banana_baeee.
USER=<approved-user-owned-fork-owner>
REPO=atlas
UPSTREAM=Avarok-Cybersecurity/atlas

gh repo view "$USER/$REPO" --json nameWithOwner,isFork,parent,isPrivate --jq .
# isFork must be true and parent.nameWithOwner must be Avarok-Cybersecurity/atlas.

# If no true fork exists and user approves creating one:
gh repo fork "$UPSTREAM" --fork-name "$REPO" --default-branch-only
```

Push staging branch to the user-owned fork:

```bash
# DO NOT RUN WITHOUT APPROVAL
cd /Users/macmini/codex-goals/atlas-dflash-spark1/staging/atlas-dflash-public-stage
USER=<approved-user-owned-fork-owner>
BRANCH=banana/dflash-nvfp4-spark1-27p975

git remote add userfork "https://github.com/$USER/atlas.git" 2>/dev/null || \
  git remote set-url userfork "https://github.com/$USER/atlas.git"

git push userfork HEAD:refs/heads/$BRANCH --force-with-lease
```

Open draft PR(s) only after explicit approval of exact text:

```bash
# DO NOT RUN WITHOUT APPROVAL
# PR1
gh pr create \
  --repo Avarok-Cybersecurity/atlas \
  --head "$USER:$BRANCH" \
  --base main \
  --draft \
  --title "perf(dflash): env-gated verifier/proposer plumbing for NVFP4" \
  --body-file /Users/macmini/codex-goals/atlas-dflash-spark1/reports/pr1_body_draft.md

# PR2 if split as a follow-up branch stacked on PR1 or after PR1 lands.
gh pr create \
  --repo Avarok-Cybersecurity/atlas \
  --head "$USER:banana/dflash-nvfp4-spark1-prefill-27p975" \
  --base main \
  --draft \
  --title "perf(nvfp4): add env-gated DFlash prefill fast paths" \
  --body-file /Users/macmini/codex-goals/atlas-dflash-spark1/reports/pr2_body_draft.md
```

Post-push/PR privacy scan before sharing any link:

```bash
# DO NOT RUN WITHOUT APPROVAL / after push only
curl -L "https://github.com/Avarok-Cybersecurity/atlas/pull/<PR>.patch" -o /tmp/atlas-pr.patch
grep -En '/Users/|/home/dnola|spark-[0-9]|spark-6-ts|192\.168\.|my-other-github-account|LOCALMAXXING|TOKEN|SECRET|KEY=' /tmp/atlas-pr.patch && exit 2 || true
```

## 12. Draft PR body skeletons

PR1 draft body:

```markdown
## Summary
- Adds default-off DFlash verifier/proposer plumbing used by the Spark-1 NVFP4 reproduction path.
- Keeps experimental paths env-gated; no default behavior change expected.
- Stages chunked gamma4 verifier/proposer flow for the follow-up prefill performance patch.

## Reproduction contract
- Base: Avarok-Cybersecurity/atlas @ 87b7bb3279c33b130cf98ced6f13d79d5cde013c
- Hardware: Spark-1 / GB10, Qwen3.5-27B NVFP4, DFlash drafter
- Contract: 72 prompts, max_tokens=160, temperature=0.0, concurrency=1

## Test plan
- [ ] cargo fmt --all -- --check
- [ ] cargo check -p spark-model --lib --no-default-features
- [ ] cargo check -p spark-server --bin spark --no-default-features --features metal
- [ ] Spark-1 CUDA release build
- [ ] exact-count canary
- [ ] dialogue/factual canaries
```

PR2 draft body:

```markdown
## Summary
- Adds default-off NVFP4 DFlash prefill fast paths used by the retained Spark-1 reproduction.
- Includes dense-FFN transposed/m128 prefill and SSM m128 prefill knobs.
- Documents the retained 27.97569834038817 tok/s full72 reproduction path.

## Retained Spark-1 result
- DFlash output tok/s: 27.97569834038817
- AR output tok/s: 13.144712755655855
- Speedup: 2.1283861849197974x
- Quality: lucebox-equivalent PASS, fair_baseline=true, quality_spotcheck_pass=true
- Note: 30.0 tok/s overlay remains open; this PR does not claim the 30 tok/s goal is closed.

## Test plan
- [ ] local cargo checks from PR1
- [ ] Spark-1 CUDA release build
- [ ] exact-count/dialogue/factual canaries
- [ ] subset12 reproduction
- [ ] full72 reproduction: 72/72 success, completion_tokens_total=9743
- [ ] verify.sh passes exactness/speedup and fails only the 30.0 overlay if still below 30
```

## 13. Public/private redaction notes

Keep in private reports/checklists:
- local artifact paths under /Users/macmini/codex-goals/atlas-dflash-spark1
- Spark-1 paths under /home/dnola/atlas-dflash-spark1
- Spark-1 access route and IP
- internal kanban task ids

Remove or rewrite before public PR/docs:
- private hostnames/IPs: spark-1, spark-6-ts, 192.168.*
- local usernames/paths: /Users/macmini, /home/dnola
- unrelated fork remote owner: my-other-github-account
- exact SSH commands
- any secret/token envs (none are needed for the repro env stack)

Public-safe wording should describe hardware generically as "GB10/Spark-class host" unless the user approves naming the machine.

## 14. Ready-to-push checklist

Do not push until every item is checked:

Patch/audit readiness:
- [ ] t_13e13296 patch report exists and identifies final minimal patch set.
- [ ] Current aggregate dirty diff has been split into <=2 PR-sized patches.
- [ ] Falsified/noise experiments are excluded.
- [ ] Every new env knob is documented and default-off.
- [ ] Branch starts from public Atlas base 87b7bb3279c33b130cf98ced6f13d79d5cde013c.

Build/test readiness:
- [ ] Local `cargo fmt --all -- --check` passes.
- [ ] Local `cargo check -p spark-model --lib --no-default-features` passes.
- [ ] Local `cargo check -p spark-server --bin spark --no-default-features --features metal` passes.
- [ ] Remote Spark-1 CUDA build passes.
- [ ] Remote binary sha recorded. Retained reference sha is d9b9e2b09e3cac4e8a71d7a6041a03983fd3652c4babc7e929d7a0931794cd15.
- [ ] exact-count canary passes.
- [ ] dialogue/factual canaries are quality-clean.
- [ ] subset12 reproduction passes.
- [ ] full72 reproduction passes or is explicitly marked pending.
- [ ] verify.sh expected result recorded: exactness PASS, speedup PASS, 30 overlay fail unless >=30.

Receipts to include in private handoff:
- [ ] /Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/nvfp4_final_summary.json
- [ ] /Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/dflash/dflash_benchmark_q35_nvfp4_full72_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1.json
- [ ] /Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/ar/ar_benchmark_q35_nvfp4_full72_c1_mn1_mb1_s512_f32_nvfp4kv_fullvocab_current.json
- [ ] subset12/canary artifacts from the staged clean branch, not old dirty-tree siblings.
- [ ] final patch report and reproduction guide.

Publication readiness:
- [ ] User-owned fork owner confirmed.
- [ ] Branch name approved.
- [ ] Commit author/committer approved.
- [ ] PR body draft shown to user and explicitly approved.
- [ ] No upstream PR, issue comment, Discord/Twitter post, or leaderboard note is created without approval.
- [ ] Public diff/readback scanned for local paths, hostnames, IPs, secrets, and wrong fork owner.

## 15. Current blockers / dependencies

- The patch report task t_13e13296 was still running when this checklist was written. This checklist therefore names the exact patch outputs to use, but the final minimal file/function inventory must come from that report before anyone pushes.
- The existing local `srcdeps/atlas` tree is dirty and too broad for publication. Treat it as a source of candidate diffs/receipts only, not as a branch to push directly.
- The 30 tok/s target remains open. Any PR or public summary must say 27.9757 retained, not 30 closed.
