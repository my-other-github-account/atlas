# Atlas DFlash NVFP4 Spark-1 27.975 repro/report/PR package

Public-facing attribution: @banana_baeee

Status: retained/reproducible package for the current best Spark-1 Atlas DFlash NVFP4 result. This is NOT a 30 tok/s closure.

## 0. Retained result receipt

Current retained result as of 2026-05-26T14:25Z:

```text
DFlash output TPS:      27.97569834038817 tok/s
AR baseline TPS:       13.144712755655855 tok/s
Speedup:               2.1283861849197974x
30 tok/s overlay:      FAIL; deficit 2.02430165961183 tok/s (~6.75%)
Prompt contract:       prompt_count=72, max_tokens=160, temperature=0.0, concurrency=1
Exactness gate:        PASS, LuceBox-equivalent
Fair baseline:         true
Quality spotcheck:     true
Completion tokens:     9743
Wall seconds:          348.26655197143555
Public Atlas base:     87b7bb3279c33b130cf98ced6f13d79d5cde013c
Retained binary sha:   d9b9e2b09e3cac4e8a71d7a6041a03983fd3652c4babc7e929d7a0931794cd15
DFlash ref commit:     94e4abc5e0c31b67bc1a9d30f1cc34ece28a8756
```

Authoritative receipt files:

- Summary receipt: `/Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/nvfp4_final_summary.json`
- DFlash full72 artifact: `/Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/dflash/dflash_benchmark_q35_nvfp4_full72_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1.json`
- AR full72 baseline artifact: `/Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/ar/ar_benchmark_q35_nvfp4_full72_c1_mn1_mb1_s512_f32_nvfp4kv_fullvocab_current.json`
- Exactness gate receipt: `/Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/exactness_gate_result.json`
- Retained server log listed by repro guide: `/Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/logs/dflash_server_q35_nvfp4_full72_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1.log`

Quality receipt: the promoted SSM-prefill-M128 artifact is byte-identical in `response_text` for 72/72 prompts versus the prior retained FFN-prefill-T+M128-min33 line; both have `completion_tokens_total=9743`; repeated 3-gram pathology scan is 0/72. LuceBox-equivalent quality carries forward from that prior retained line.

## 1. Package map

Read in this order:

1. Reproduction guide
   - `/Users/macmini/codex-goals/atlas-dflash-spark1/repro/README.md`
   - Purpose: exact public-Atlas-to-retained-result procedure, Spark-1 build command, retained env stack, server launch, benchmark command, expected JSON fields, verification behavior, troubleshooting.

2. Repro helper scripts and raw retained patch bundle
   - `/Users/macmini/codex-goals/atlas-dflash-spark1/repro/launch_retained_dflash_server.sh`
   - `/Users/macmini/codex-goals/atlas-dflash-spark1/repro/run_retained_full72_benchmark.sh`
   - `/Users/macmini/codex-goals/atlas-dflash-spark1/repro/make_patch_bundle.sh`
   - `/Users/macmini/codex-goals/atlas-dflash-spark1/repro/patches/0001-atlas-dflash-nvfp4-retained-27_975.patch`
   - Purpose: convenience launchers plus a generated patch bundle that applies from public Atlas base `87b7bb3279c33b130cf98ced6f13d79d5cde013c`. Treat the patch bundle as a repro/audit input, not a polished upstream PR diff.

3. Patch report and <=2 PR plan
   - `/Users/macmini/codex-goals/atlas-dflash-spark1/reports/atlas_dflash_nvfp4_patch_report_and_pr_plan.md`
   - Purpose: public/private patch inventory, source provenance, required files/functions, env knobs, noise to exclude, test plan, draft PR titles/bodies, and recommended split into no more than two PRs.

4. Fork staging checklist
   - `/Users/macmini/codex-goals/atlas-dflash-spark1/reports/atlas_fork_staging_checklist.md`
   - Purpose: clean branch creation from public Atlas, dry-run apply/build/canary/full72 steps, user-owned fork/auth checks, DO-NOT-RUN push/PR commands, redaction scan, ready-to-push checklist.

5. Gate checkpoint / remaining performance map
   - `/Users/macmini/codex-goals/atlas-dflash-spark1/reports/t_d8f6461e_atlas_dflash_gate_checkpoint.md`
   - Purpose: current retained-gate state, landed/falsified levers, why 30 tok/s remains open, next technical paths that are still worth reopening.

This file is the final package index:

- `/Users/macmini/codex-goals/atlas-dflash-spark1/reports/README_27p975_repro_pr_package.md`

## 2. How to reproduce the retained 27.9757 line

Canonical short path:

```bash
# Spark-1 only; Spark-6 is a jump host, not a workload host.
ssh -J spark-6-ts dnola@192.168.201.1
cd /home/dnola/atlas-dflash-spark1/atlas

source ~/.cargo/env
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$HOME/.cargo/bin:$CUDA_HOME/bin:$PATH"
export ATLAS_TARGET_MODEL=qwen3.5-27b

# From public Atlas base plus retained repro patch bundle.
cargo build --release -p spark-server --bin spark --no-default-features --features cuda
sha256sum target/release/spark
# retained reference: d9b9e2b09e3cac4e8a71d7a6041a03983fd3652c4babc7e929d7a0931794cd15
```

Then launch the retained DFlash server and run full72:

```bash
cd /home/dnola/atlas-dflash-spark1
bash repro/launch_retained_dflash_server.sh

# second shell after /v1/models responds:
bash repro/run_retained_full72_benchmark.sh
```

Equivalent explicit commands, expected fields, and troubleshooting are in `/Users/macmini/codex-goals/atlas-dflash-spark1/repro/README.md`.

Expected retained benchmark core:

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

Verification from the control workspace:

```bash
cd /Users/macmini/codex-goals/atlas-dflash-spark1
bash ./scripts/verify.sh; echo EXIT=$?
```

Expected retained-line behavior:

- `PASS exactness_gate: lucebox-equivalent`
- `PASS nvfp4_dflash_speedup_with_fair_baseline`
- `NVFP4 DFlash output tok/s below new 30.0 gate: 27.97569834038817`
- exit code is nonzero only because the 30.0 overlay is not closed.

## 3. Retained env stack

The summary's `env_stack` is authoritative. Redact secrets only; do not redact technical knobs.

Retained technical knobs:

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

Runtime assets used in the retained run:

```text
MODEL_DIR=/home/dnola/models/spark6-Qwen3.5-27B-NVFP4
DRAFT_MODEL_DIR=/home/dnola/atlas-dflash-spark1/drafters/qwen35-dflash
PROMPT_FILE=/home/dnola/atlas-dflash-spark1/prompts/atlas_diverse_72.jsonl
KV cache dtype=nvfp4
DFlash gamma=4
max_seq_len=512
max_num_seqs=1
max_batch_size=1
```

The model must be stock/base NVFP4. Do not substitute fine-tuned, abliterated, distilled, uncensored, heretic, or other non-stock quants for benchmark claims.

## 4. What changed technically

Retained DFlash path:

- chunked gamma4 verifier
- secondary-stream overlap path
- verifier row-argmax path
- deferred draft readback
- optional device accept compare
- DFlash proposer/cache plumbing
- full-vocab serving for fair verifier comparison
- NVFP4/quantized DFlash support
- transposed dense-FFN prefill
- dense-FFN M128 prefill with min-token threshold
- dense-SSM M128 prefill family

Important caveats from the gate checkpoint:

- SSM-prefill-M128 is valid but tiny: +0.02024 tok/s over the prior retained line. It should be included because it is source-legitimate and quality-clean, but it is not the main win.
- The largest recent lift came from the FFN-prefill-T family, not SSM-prefill-M128.
- `ATLAS_DFLASH_PROPOSER_GRAPH=1` appears in the retained env stack but current retained traces showed proposer graph inactive under row-argmax; do not over-credit it.
- W48/persistent accept-results families were exactness-broken in observed implementations. Do not revive them without a clean source base, strings proof, and canary gates.
- Prefill-only and outside-step overhead reductions are not large enough to close the remaining ~2.024 tok/s deficit by themselves.

## 5. PR package plan: no more than two PRs

Do not push or open external PRs without explicit approval.

Recommended split from the patch report:

### PR1: DFlash verifier/proposer correctness plumbing for Qwen3.5 NVFP4

Scope:

- DFlash proposer cache sync and capture-layer validation.
- Full-vocab DFlash serving switch.
- Scheduler MTP/DFlash route behind env guard.
- Chunked gamma verifier with row-argmax fallback.
- Deferred draft readback and optional device accept compare/fallback.
- Unit tests for K2/K3/K4 accept/reject/deferred cases.
- Default-off/env-gated runtime paths unless `--dflash` already requires the behavior.

Why first:

- Isolates correctness and API surface from perf-kernel churn.
- Gives reviewers a contained verifier story with tests and recovery switches.
- Can land even if PR2 perf kernels need rework.

Draft title from patch report:

```text
DFlash: add env-gated chunked verifier and proposer plumbing
```

### PR2: Spark-1 NVFP4 DFlash prefill performance path + benchmark recipe

Scope:

- Dense FFN transposed prefill / M128 path.
- SSM prefill M128 QKVZ/out path.
- w4a16/prefill kernels and fast-weight/transposed metadata needed by these paths.
- Benchmark docs/scripts for retained full72 run and fair AR baseline.
- Retained result note: 27.97569834038817 tok/s, exactness PASS, fair baseline true, quality pass, 30 tok/s still open.

Why second:

- Broader, perf-sensitive, and hardware-specific.
- Depends on PR1's verifier/proposer correctness path.
- Avoids mixing speculative correctness with kernel fast paths in one review.

Draft title from patch report:

```text
NVFP4 DFlash: add Spark-1 prefill fast paths and retained benchmark recipe
```

Branch sequence from the patch report:

```bash
cd /Users/macmini/codex-goals/atlas-dflash-spark1/srcdeps/atlas

git fetch origin
git fetch fork

git switch --detach 87b7bb3279c33b130cf98ced6f13d79d5cde013c

git switch -c banana/dflash-nvfp4-pr1-verifier-plumbing
# Apply only PR1 files from remote dirty tree / local audit tree.
# Commit: dflash: add env-gated verifier and proposer plumbing

git switch -c banana/dflash-nvfp4-pr2-prefill-bench banana/dflash-nvfp4-pr1-verifier-plumbing
# Apply PR2 perf files and docs/bench recipe.
# Commit(s): dflash: add nvfp4 prefill fast paths
#            docs: add spark1 dflash nvfp4 retained benchmark recipe
```

## 6. Fork staging checklist summary

Use `/Users/macmini/codex-goals/atlas-dflash-spark1/reports/atlas_fork_staging_checklist.md` as the operating checklist.

Minimum ready-to-push gates:

- Branch starts from public Atlas base `87b7bb3279c33b130cf98ced6f13d79d5cde013c`.
- Dirty aggregate tree has been split into <=2 reviewable PR-sized patches.
- Falsified/noise experiments are excluded.
- Every new env knob is documented and default-off.
- Local cargo fmt/checks pass where applicable.
- Spark-1 CUDA release build passes.
- Exact-count, dialogue, and factual canaries pass.
- Subset12 passes before full72.
- Full72 reproduction passes or is explicitly marked pending.
- `verify.sh` result is recorded, including the expected 30 overlay fail if still below 30.
- User-owned fork owner is confirmed; do not use the observed `my-other-github-account` remote blindly.
- PR text and branch names are approved before any push/PR.
- Public diff/readback is scanned for local paths, hostnames/IPs, tokens/secrets, and wrong fork owner.

## 7. Public/private redaction notes

Keep in the private handoff:

- local control paths under `/Users/macmini/codex-goals/atlas-dflash-spark1`
- Spark-1 workspace paths under `/home/dnola/atlas-dflash-spark1`
- SSH route and private IPs
- internal kanban task IDs
- raw dirty-tree/probe artifacts

Rewrite before public PR/docs:

- hardware as "GB10/Spark-class host" unless the user approves naming Spark-1
- local paths as generic workspace paths
- model/drafter paths as placeholders
- no private hostnames/IPs, no `spark-6-ts`, no `192.168.*`
- no wrong fork owner
- no secrets/tokens; none are needed for the repro env stack

Do not redact technical env knobs. The knobs are part of the reproducibility contract.

## 8. Remaining TODOs / open work

Publication staging:

- Create clean public-stage branch from `87b7bb3279c33b130cf98ced6f13d79d5cde013c`.
- Split the retained repro patch into the PR1/PR2 scopes above.
- Rebuild on Spark-1 from the clean staged branch and record the new binary sha.
- Run canaries, subset12, full72, and `verify.sh` from the staged branch.
- Prepare public-safe PR body files from the patch report drafts.
- Confirm user-owned fork and author/committer identity.
- Only after explicit approval, push/open draft PR(s).

30 tok/s technical gap:

- Current retained result remains 27.9757 tok/s; 30 tok/s is still open.
- Remaining deficit is ~2.0243 tok/s.
- Most promising remaining axis is verify-side compute/work-shape reduction that preserves token identity.
- Exactness-safe accept-results allocator slab may be useful cleanup/composition but is not a solo gate closer.
- Do not spend more full72 runs on pure FFN/SSM threshold sweeps unless a new source-structural reason exists.

## 9. Telegram-ready summary

Atlas DFlash NVFP4 Spark-1 handoff package is staged. Current retained line is 27.97569834038817 tok/s on full72 (72 prompts, max_tokens=160, temp=0, c=1), exactness PASS / LuceBox-equivalent, fair_baseline=true, quality_spotcheck_pass=true, AR baseline 13.1447 tok/s, speedup 2.128x. This does NOT close 30 tok/s; remaining deficit is ~2.0243 tok/s.

Package index: `/Users/macmini/codex-goals/atlas-dflash-spark1/reports/README_27p975_repro_pr_package.md`

Key files:
- repro guide/scripts/patch: `/Users/macmini/codex-goals/atlas-dflash-spark1/repro/README.md`
- patch report + <=2 PR plan: `/Users/macmini/codex-goals/atlas-dflash-spark1/reports/atlas_dflash_nvfp4_patch_report_and_pr_plan.md`
- fork staging checklist: `/Users/macmini/codex-goals/atlas-dflash-spark1/reports/atlas_fork_staging_checklist.md`
- gate checkpoint/open 30-gap map: `/Users/macmini/codex-goals/atlas-dflash-spark1/reports/t_d8f6461e_atlas_dflash_gate_checkpoint.md`
- retained summary/artifact: `/Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/nvfp4_final_summary.json` and `/Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/dflash/dflash_benchmark_q35_nvfp4_full72_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1.json`

Recommended PR split: PR1 verifier/proposer correctness plumbing; PR2 NVFP4 prefill perf path + benchmark recipe. No push/PR/public post done; needs clean branch, staged rebuild/canaries/full72, public redaction scan, and explicit approval.
