# Atlas DFlash NVFP4 Spark-1 patch report + <=2 PR plan

Author/attribution for public handoff: @banana_baeee

Status: retained, not final 30 tok/s close.

Retained result

- DFlash output TPS: 27.97569834038817 tok/s
- AR baseline TPS: 13.144712755655855 tok/s
- Speedup: 2.1283861849197974x
- 30 tok/s overlay: FAIL; deficit 2.02430165961183 tok/s (6.75%)
- Prompt set: /home/dnola/atlas-dflash-spark1/prompts/atlas_diverse_72.jsonl
- prompt_count=72, max_tokens=160, temperature=0.0, concurrency=1
- Exactness gate: PASS, LuceBox-equivalent; not strict token equality to AR.
- Fair baseline: true
- Quality spotcheck: true
- Base public Atlas commit: 87b7bb3279c33b130cf98ced6f13d79d5cde013c
- Retained binary sha256: d9b9e2b09e3cac4e8a71d7a6041a03983fd3652c4babc7e929d7a0931794cd15
- Retained binary path on Spark-1: /home/dnola/atlas-dflash-spark1/atlas/target/release/spark
- DFlash artifact: /Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/dflash/dflash_benchmark_q35_nvfp4_full72_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1.json
- Summary artifact: /Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/nvfp4_final_summary.json
- Verification log from this audit: /tmp/atlas_dflash_verify_report_task.log

Verifier result from this audit

```text
scripts/verify.sh => rc=1
PASS exactness_gate: lucebox-equivalent
PASS nvfp4_dflash_speedup_with_fair_baseline
NVFP4 DFlash output tok/s below new 30.0 gate: 27.97569834038817
```

Important provenance notes

- The retained binary was built from Spark-1's remote tree at public base commit 87b7bb3279c33b130cf98ced6f13d79d5cde013c plus dirty source changes. Remote status confirms HEAD is still the base commit and target/release/spark hashes to d9b9e2b0.
- Local control tree /Users/macmini/codex-goals/atlas-dflash-spark1/srcdeps/atlas is not a clean PR branch. It is at f118b7265e499ac19914c522682b80524afe6b2f with additional dirty work. Use it as an audit mirror, not as the direct PR branch.
- Local `git diff 87b7bb3..working` shows ~100 tracked changed files plus a few untracked source files. This report groups the minimal retained patch by feature and separates experiment/noise below.
- The retained line came from Wave-62: prior ffnprefillt+m128min33 binary 04ca2436 at 27.95546248420299 tok/s; retained d9b9e2b0 adds SSM_PREFILL_M128 and measured 27.97569834038817 tok/s. The SSM_PREFILL_M128 lift alone was tiny (+0.0202358561852 tok/s, -0.2521s wall over full72) but byte-identical to the prior retained line, so quality carried forward.

Reproduce retained number from public Atlas

Start from public Atlas commit 87b7bb3279c33b130cf98ced6f13d79d5cde013c, apply the patch groups below, build release on Spark-1, and run the retained stack:

```bash
cd /home/dnola/atlas-dflash-spark1/atlas
source ~/.cargo/env >/dev/null 2>&1 || true
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$HOME/.cargo/bin:$CUDA_HOME/bin:$PATH"

# Runtime env: keep technical knobs; redact only secrets. These values are from nvfp4_final_summary.json.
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
export ATLAS_DFLASH_FFN_PREFILL_M128_MIN_TOKENS=<retained threshold from private run>
export ATLAS_DFLASH_SSM_PREFILL_M128=1
export ATLAS_DFLASH_SSM_PREFILL_M128_MIN_TOKENS=<retained threshold from private run>

# Launch server. The retained artifact used equivalent args; port/model name may vary.
target/release/spark serve \
  --model-from-path /home/dnola/models/spark6-Qwen3.5-27B-NVFP4 \
  --model-name qwen35-nvfp4-dflash-full72-ssmprefillm128-r1 \
  --port 9362 \
  --max-seq-len 512 \
  --kv-cache-dtype nvfp4 \
  --gpu-memory-utilization 0.60 \
  --max-num-seqs 1 \
  --max-batch-size 1 \
  --disable-thinking \
  --dflash \
  --draft-model /home/dnola/atlas-dflash-spark1/drafters/qwen35-dflash \
  --dflash-gamma 4 \
  --dflash-window-size 4096

python3 scripts/bench_atlas.py \
  --base-url http://127.0.0.1:9362 \
  --prompts /home/dnola/atlas-dflash-spark1/prompts/atlas_diverse_72.jsonl \
  --output artifacts/dflash/dflash_benchmark_q35_nvfp4_full72_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1.json \
  --label q35_nvfp4_full72_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1 \
  --mode dflash \
  --max-tokens 160 \
  --concurrency 1 \
  --min-prompts 64
```

Expected retained summary:

```text
prompt_count=72
success_count=72
completion_tokens_total=9743
wall_seconds=348.26655197143555
aggregate_output_tps=27.97569834038817
quality: byte-identical response_text 72/72 vs previous retained ffnprefillt+m128min33 line; 0/72 repeated 3-gram canary failures
```

Minimal patch inventory by feature/lever

1. DFlash proposer/cache infrastructure and full-vocab/drafter plumbing

Required files/functions:

- crates/spark-model/src/factory/build.rs
  - Align drafter capture layer IDs; add target capture offset/disable diagnostics; respect skip-LM-head-requant path.
- crates/spark-model/src/layers/dflash_head.rs
  - DFlash state/cached-prefix bookkeeping; preserve scheduler position semantics.
- crates/spark-model/src/layers/dflash_head/cache.rs (new)
  - `BlockDiffusionDraftHead::sync_ctx_prefix_to_cache` for chunked context staging, row upload, trace points, and ctx-window handling.
- crates/spark-model/src/layers/dflash_head/from_weights.rs
  - `ATLAS_DFLASH_QUANTIZATION={bf16,mlp,all}` selection; load quantized DFlash/drafter weights where legal.
- crates/spark-model/src/layers/dflash_head/forward_block.rs
  - gamma4/batch4 proposer forward path; sec_stream overlap; optional proposer CUDA graph; deferred draft readback; row-argmax fallback.
- crates/spark-model/src/layers/dflash_head/forward_block_layer.rs
  - layer-level DFlash forward, batch4 handling, timing trace.
- crates/spark-model/src/layers/dflash_head/propose.rs
  - proposal cap semantics; fallback when captured ctx is incomplete; proposal traces/top-k dump helpers.
- crates/spark-model/src/model/trait_impl/speculative.rs, crates/spark-model/src/model/trait_impl/mod.rs, crates/spark-model/src/traits/model.rs
  - `run_mtp_propose_multi` and deferred draft-token readback hooks used by the scheduler.
- crates/spark-server/src/main_modules/serve.rs
  - `ATLAS_FORCE_FULL_VOCAB=1` or `--dflash` retains the full vocabulary head; required for fair AR/DFlash comparison and verifier correctness.
- crates/spark-server/src/scheduler/mod.rs, crates/spark-server/src/scheduler/mtp_step.rs
  - DFlash/MTP scheduling path; `ATLAS_MTP_ALLOW_MULTI_SEQ=1` gates multi-seq step_mtp path; bootstrap/fallback safety.

Productionizable vs env-gated:

- Productionizable: DFlash cache module split, capture-layer validation, trait plumbing, full-vocab handling when DFlash is on, explicit fallback paths.
- Env-gated/experimental: `ATLAS_DFLASH_QUANTIZATION=all`, `ATLAS_DFLASH_BATCH4`, `ATLAS_DFLASH_PROPOSER_GRAPH`, `ATLAS_MTP_ALLOW_MULTI_SEQ`, debug trace/dump knobs.

2. Chunked verifier, row-argmax, deferred readback, device accept compare

Required files/functions:

- crates/spark-server/src/scheduler/verify_dflash_step.rs
  - `step_verify_dflash` chooses generic vs chunked. Precedence: generic wins if both generic/chunked are set.
  - `step_verify_dflash_chunked` implements gamma-chunk verify, accept/reject commit semantics, continue-context append handling, repropose policy, optional device accept compare, optional early partial repropose.
  - `dflash_accept_compare_host` and `synthesize_verified_from_device_compare` provide host/device acceptance semantics.
  - `defer_dflash_repropose` defaults on for K>=4 unless explicitly disabled; overridden by `ATLAS_DFLASH_INLINE_REPROPOSE=1` in retained run.
  - Unit tests cover reject/partial/full accept cases for K2/K3/K4 and deferred draft readback.
- crates/spark-model/src/model/trait_impl/verify_a.rs, verify_b.rs, verify_c.rs, verify_c2.rs, verify_d.rs
  - verifier graph dispatch for K2/K3/K4/Kgamma, force row-argmax via `ATLAS_DFLASH_DISABLE_VERIFY_BATCH_ARGMAX=1`, deferred draft readback path (`decode_verify_graphed_device_from_drafts`).
- crates/spark-model/src/model/trait_impl/meta.rs
  - batch-argmax disabled helper / capability checks.
- crates/spark-server/src/scheduler/types.rs
  - DFlash accept-results buffers allocated on demand.
- kernels/gb10/common/dflash_accept_compare.cu (untracked in current trees; required for production PR if device compare stays)
  - Device-side compare of verifier tokens vs draft rows, eliminating host draft readback on the hot path.
- kernels/gb10/common/argmax_bf16.cu and kernels/metal/common/argmax_bf16.metal
  - row/batch argmax changes used by verifier/proposer ablations.

Productionizable vs env-gated:

- Productionizable: chunked verifier acceptance semantics and tests; explicit path selection; safe fallback to host compare/readback; row-argmax capability switches.
- Env-gated/experimental: `ATLAS_DFLASH_FORCE_CHUNKED_VERIFY`, `ATLAS_DFLASH_DEVICE_ACCEPT_COMPARE`, `ATLAS_DFLASH_DEFER_DRAFT_READBACK`, `ATLAS_DFLASH_INLINE_REPROPOSE`, `ATLAS_DFLASH_KGAMMA_*`, compare/probe/debug knobs.

3. Dense-FFN transposed prefill + M128 path

Required files/functions:

- crates/spark-model/src/layers/dense_ffn.rs
  - `set_transposed_weights`, `supports_k4_batched`, `forward_k4`, and transposed prefill branch.
  - Env gates: `ATLAS_DFLASH_FFN_PREFILL_T=1`, `ATLAS_DFLASH_FFN_PREFILL_M128=1`, `ATLAS_DFLASH_FFN_PREFILL_M128_MIN_TOKENS=<threshold>`, optional gate/up/down subknobs.
- crates/spark-model/src/weight_loader/qwen35_dense.rs
  - Loads/stores transposed dense FFN weights (`gate_t`, `up_t`, `down_t`) used by prefill and K4 decode paths.
- crates/spark-model/src/layers/mod.rs, qwen3_attention/trait_impl/multi_seq/{mod.rs,ffn.rs,qkv.rs,attn.rs}, qwen3_attention/prefill_inner.rs
  - Routes full-attention prefill/multi-seq through batched/K4 FFN where supported.
- kernels/gb10/common/w4a16_gemv.cu, w4a16_gemv_fused.cu, prefill_paged_compute.cuh
  - w4a16 batch3/batch4/K16 and transposed prefill kernels.

Productionizable vs env-gated:

- Productionizable: transposed weight loading and capability detection; safe BF16/w4a16 fallback when transposed weights or kernels are unavailable.
- Env-gated/experimental: all `ATLAS_DFLASH_FFN_*` knobs should remain default-off until perf parity/quality is validated beyond Spark-1 NVFP4.

4. Dense-SSM prefill M128 path

Required files/functions:

- crates/spark-model/src/layers/qwen3_ssm/mod.rs
  - `dflash_ssm_prefill_m128_enabled`, `_qkvz_enabled`, `_out_enabled`, `_min_tokens` env gates.
- crates/spark-model/src/layers/qwen3_ssm/trait_prefill.rs
  - QKVZ prefill and output branch selection for M128 path.
- crates/spark-model/src/layers/qwen3_ssm/trait_prefill_helper.rs
  - SSM output projection branch selection for M128 path.
- crates/spark-model/src/layers/qwen3_ssm/trait_prefill_phase1.rs
  - phase1 QKVZ branch; source signature cited in summary as strings-confirmed in d9b9e2b0.
- crates/spark-model/src/layers/qwen3_ssm/trait_prefill_phase3.rs, trait_decode_batched.rs
  - decode-batched/prefill shared compound changes.
- kernels/gb10/common/w4a16_gemv.cu and related GDN kernels
  - backing kernels for SSM QKVZ/out branch.

Productionizable vs env-gated:

- Productionizable: env helpers, shape checks, fallback path, line-item tracing.
- Env-gated/experimental: `ATLAS_DFLASH_SSM_PREFILL_M128`, `_QKVZ`, `_OUT`, `_MIN_TOKENS=25 in retained run`; keep default-off. Measured full72 lift was only +0.0202 tok/s over prior retained, so do not sell it as the main win.

5. NVFP4/quant/runtime support used by this result

Required files/functions:

- crates/atlas-core/src/config/parsers/quantization.rs, methods.rs, tests.rs
  - compressed-tensors / NVFP4 detection and tests.
- crates/spark-model/src/weight_map/{nvfp4_detect.rs, quant_helpers.rs, fp8_lut.rs, model_a.rs, ssm_qwen35.rs}
  - NVFP4/block-scaled map handling and helpers.
- crates/spark-runtime/src/fast_weights/{header.rs,mod.rs}, weights.rs, weights/loader/load_fns.rs, tests/fast_weights_parity.rs
  - fast-weight header/loading changes needed for transposed/quantized weights.
- crates/spark-model/src/weight_loader/{dflash_loader.rs,qwen35_dense.rs,mod.rs}
  - Qwen3.5 dense loader path for NVFP4 + DFlash drafter/proposer.
- crates/spark-model/src/layers/ops/{quant_dispatch.rs,sampling.rs,prefill_attn_main_a.rs}
  - quant dispatch, sampling argmax, prefill attention kernel routing.

Productionizable vs env-gated:

- Productionizable: format parsing, loader correctness, parity tests, fast-weight metadata.
- Env-gated/experimental: predequant/quantized-DFlash fast paths until cross-model CI and canaries exist.

Env knobs: keep, rename, default-off

Keep as public PR knobs (but default-off unless noted):

- `ATLAS_DFLASH_FORCE_CHUNKED_VERIFY`: keep; good explicit path selector. Default-off until DFlash enables it by config.
- `ATLAS_DFLASH_FORCE_GENERIC_VERIFY`: keep as recovery override. Default-off.
- `ATLAS_DFLASH_BATCH4`: keep as perf gate. Default-off.
- `ATLAS_DFLASH_PROPOSER_GRAPH`: keep. Default-off.
- `ATLAS_DFLASH_DISABLE_VERIFY_BATCH_ARGMAX`: keep initially, but rename later to a positive knob.
- `ATLAS_DFLASH_DEFER_DRAFT_READBACK`: keep. Default-off.
- `ATLAS_DFLASH_DEVICE_ACCEPT_COMPARE`: keep. Default-off.
- `ATLAS_DFLASH_FFN_PREFILL_T`, `ATLAS_DFLASH_FFN_PREFILL_M128`, `ATLAS_DFLASH_FFN_PREFILL_M128_MIN_TOKENS`: keep. Default-off; document as Spark-1 NVFP4 experimental.
- `ATLAS_DFLASH_SSM_PREFILL_M128`, `_QKVZ`, `_OUT`, `_MIN_TOKENS=25 in retained run`: keep. Default-off; document as tiny lift in current retained result.
- `ATLAS_DFLASH_QUANTIZATION`: keep but formalize allowed values `bf16|mlp|all`; invalid values warn and fall back to BF16.
- `ATLAS_FORCE_FULL_VOCAB`: keep or replace with config-level `--force-full-vocab`. For DFlash it should effectively default-on because fair verifier output requires it.
- `ATLAS_MTP_ALLOW_MULTI_SEQ`: keep as hidden/default-off guard until scheduler multi-seq path is production-ready.
- `ATLAS_SSM_ENABLE_F32_DECODE` / `ATLAS_SSM_DISABLE_F32_DECODE`: keep but reduce to one positive/negative override in follow-up cleanup; retained run used enable=1 disable=0.

Rename before public PR if practical:

- `ATLAS_DFLASH_DISABLE_VERIFY_BATCH_ARGMAX` -> `ATLAS_DFLASH_VERIFY_ROW_ARGMAX=1` or `ATLAS_DFLASH_VERIFY_ARGMAX_MODE=row`.
- `ATLAS_DFLASH_INLINE_REPROPOSE` / `ATLAS_DFLASH_DEFER_REPROPOSE` -> a single `ATLAS_DFLASH_REPROPOSE_MODE=inline|defer|auto`.
- `ATLAS_DFLASH_BATCH4` -> `ATLAS_DFLASH_PROPOSER_BATCH=4` or `ATLAS_DFLASH_GAMMA_BATCH=4`.
- `ATLAS_DFLASH_QUANTIZATION=all` -> `ATLAS_DFLASH_DRAFTER_QUANTIZATION=all` if the scope is only drafter/proposer weights.
- `ATLAS_FORCE_FULL_VOCAB` -> CLI/config flag if expected to survive beyond this bring-up.

Do not expose / keep internal only:

- `ATLAS_DFLASH_DEBUG_*`, `ATLAS_DFLASH_COMPARE_*`, `ATLAS_DFLASH_TRACE_*`, `ATLAS_DFLASH_FINE_TRACE_SYNC`, `ATLAS_DFLASH_POSITION_DIAG`, `ATLAS_DFLASH_KGAMMA_*`, `ATLAS_DFLASH_SKIP_*`, crash/probe/dump toggles. These are useful for development but should not appear as advertised public API.

Noise / not ready for PR

Explicitly do not include without re-audit:

- Untracked remote/local scratch files: `.atlas_build.lock`, `.bench.lock`, `PLACEHOLDER/`, `gpu.rs`, `speculative.rs`, `verify_d.rs`, `srcdeps/`, `tmp_chunk4_sync/`, `tmp_codex_sync_*`, `crates/spark-model/src/layers/from_weights.rs`, `crates/spark-model/src/model/verify_d.rs`.
- Untracked local artifacts under `srcdeps/atlas/artifacts/` and logs. They are benchmark/probe output, not source.
- Probe-only scripts/artifacts whose labels include `devonlyverify`, `dacpinned`, `count`, `probe`, or failed wave names.
- Any change whose only use is debug dump/trace unless it is behind a clearly private diagnostic section.
- Local control tree commits f118b7265... and current dirty diff should not be pushed directly. Make fresh branches from public base and cherry-pick/minimize.

Test plan per patch group

PR1: infrastructure/correctness + env-gated DFlash verifier/proposer plumbing

Unit/static:

```bash
cargo fmt --all -- --check
ATLAS_SKIP_BUILD=1 cargo clippy --workspace --tests --all-features -- -Dwarnings
bash scripts/check-license-headers.sh
typo/typos if installed per Atlas CONTRIBUTING
```

Targeted Rust tests:

```bash
ATLAS_SKIP_BUILD=1 cargo test -p spark-server scheduler::verify_dflash_step -- --nocapture
ATLAS_SKIP_BUILD=1 cargo test -p spark-model dflash -- --nocapture
ATLAS_SKIP_BUILD=1 cargo test -p spark-model speculative -- --nocapture
```

Build:

```bash
CUDA_HOME=/usr/local/cuda-13.0 ATLAS_TARGET_HW=gb10 ATLAS_TARGET_MODEL=qwen3.5-27b ATLAS_TARGET_QUANT=nvfp4 cargo build --release -p spark
sha256sum target/release/spark
```

Canary:

- AR baseline: qwen35 NVFP4, c=1, max_tokens=160, full vocab, no DFlash.
- DFlash canary: 12-prompt subset across coding/dialogue/factual/long with gamma4, chunked verifier, row argmax, proposer graph, deferred draft readback, device accept compare.
- Acceptance: 12/12 HTTP success; no repeated 3-gram >=5 canary failures; outputs byte-identical to current retained line or LuceBox-equivalent audit passes.

Subset/full:

- subset12 first; then full72.
- Full72 expected for PR1 alone may be below 27.9757 if PR2 perf path is not included. Correctness gates matter more than TPS in PR1.

PR2: prefill/FFN/SSM perf path + benchmark docs

Unit/static:

```bash
cargo fmt --all -- --check
ATLAS_SKIP_BUILD=1 cargo clippy --workspace --tests --all-features -- -Dwarnings
ATLAS_SKIP_BUILD=1 cargo test -p spark-runtime fast_weights -- --nocapture
ATLAS_SKIP_BUILD=1 cargo test -p spark-model qwen35_dense -- --nocapture
```

Build:

```bash
CUDA_HOME=/usr/local/cuda-13.0 ATLAS_TARGET_HW=gb10 ATLAS_TARGET_MODEL=qwen3.5-27b ATLAS_TARGET_QUANT=nvfp4 cargo build --release -p spark
```

Canary matrix:

- Baseline PR1 env only.
- + `ATLAS_DFLASH_FFN_PREFILL_T=1`.
- + `ATLAS_DFLASH_FFN_PREFILL_M128=1` and retained min-tokens threshold (FFN=33, SSM=25).
- + `ATLAS_DFLASH_SSM_PREFILL_M128=1` and retained min-tokens threshold (FFN=33, SSM=25).
- Each canary must preserve byte-identical response_text vs previous retained or pass LuceBox-equivalent gate; no quality canary failures.

Full72:

- Run full72 retained command.
- Required for claiming retained reproduction: `aggregate_output_tps >= 27.9`, prompt_count=72, success_count=72, fair_baseline=true, quality_spotcheck_pass=true.
- Do not claim 30 tok/s until a run actually clears >=30.0 under the same fair contract.

Proposed PR split (max two PRs)

PR1: DFlash verifier/proposer correctness plumbing for Qwen3.5 NVFP4

Scope:

- DFlash proposer cache sync and capture-layer validation.
- Full-vocab DFlash serving switch.
- Scheduler MTP/DFlash route behind env guard.
- Chunked verifier path with row-argmax fallback, deferred draft readback, device accept compare fallback, and Rust tests.
- Keep all perf knobs default-off. Include docs for exact env required to enable the retained path.

Why PR1 first:

- It isolates correctness and API surface from perf-kernel churn.
- It gives reviewers a contained verifier story with tests and recovery switches.
- It can land even if PR2 perf kernels need rework.

PR2: Spark-1 NVFP4 DFlash prefill performance path + benchmark recipe

Scope:

- Dense FFN transposed prefill / M128 path.
- SSM prefill M128 QKVZ/out path.
- w4a16/prefill kernels and fast-weight/transposed metadata needed by these paths.
- Benchmark docs/scripts for retained full72 run and fair AR baseline.
- Include the retained result and clear note that 30 tok/s remains open.

Why PR2 second:

- It is perf-sensitive, broader, and more hardware-specific.
- It depends on PR1's verifier/proposer correctness path.
- It avoids mixing speculative correctness with kernel fast paths in one review.

Draft PR1 title

DFlash: add env-gated chunked verifier and proposer plumbing

Draft PR1 body

```markdown
## Summary

Adds the DFlash correctness/plumbing layer used for the Spark-1 Qwen3.5 NVFP4 retained run:

- DFlash proposer cache sync + capture-layer validation
- full-vocab DFlash serving path
- env-gated multi-draft MTP scheduler route
- chunked gamma verifier with row-argmax fallback
- deferred draft readback + optional device accept compare
- unit coverage for K2/K3/K4 accept/reject cases

All new runtime paths are default-off/env-gated unless `--dflash` already requires the behavior.

## Repro / validation

Base: public Atlas 87b7bb3279c33b130cf98ced6f13d79d5cde013c
Target: Spark-1 / Qwen3.5-27B NVFP4 / gamma=4 / c=1

Run checks:

```bash
cargo fmt --all -- --check
ATLAS_SKIP_BUILD=1 cargo clippy --workspace --tests --all-features -- -Dwarnings
ATLAS_SKIP_BUILD=1 cargo test -p spark-server scheduler::verify_dflash_step -- --nocapture
CUDA_HOME=/usr/local/cuda-13.0 ATLAS_TARGET_HW=gb10 ATLAS_TARGET_MODEL=qwen3.5-27b ATLAS_TARGET_QUANT=nvfp4 cargo build --release -p spark
```

DFlash canary env:

```bash
ATLAS_DFLASH_BATCH4=1 \
ATLAS_DFLASH_PROPOSER_GRAPH=1 \
ATLAS_DFLASH_DISABLE_VERIFY_BATCH_ARGMAX=1 \
ATLAS_DFLASH_FORCE_CHUNKED_VERIFY=1 \
ATLAS_DFLASH_INLINE_REPROPOSE=1 \
ATLAS_DFLASH_DEFER_DRAFT_READBACK=1 \
ATLAS_DFLASH_DEVICE_ACCEPT_COMPARE=1 \
ATLAS_FORCE_FULL_VOCAB=1 \
ATLAS_MTP_ALLOW_MULTI_SEQ=1 \
ATLAS_SSM_ENABLE_F32_DECODE=1 \
ATLAS_SSM_DISABLE_F32_DECODE=0
```

Expected: subset12 canary 12/12 success, no repeated 3-gram failures, LuceBox-equivalent exactness gate passes.

## Notes

This PR is correctness/plumbing only. It does not claim the retained 27.9757 tok/s number by itself; the prefill/kernel perf path is split to PR2.
```

Draft PR2 title

NVFP4 DFlash: add Spark-1 prefill fast paths and retained benchmark recipe

Draft PR2 body

```markdown
## Summary

Adds the perf path used by the retained Spark-1 Qwen3.5 NVFP4 DFlash run:

- dense FFN transposed prefill
- dense FFN M128 thresholded prefill path
- SSM prefill M128 QKVZ/out path
- w4a16/prefill kernel support
- benchmark recipe and retained artifacts summary

All perf paths are env-gated/default-off.

## Retained result

Public base: 87b7bb3279c33b130cf98ced6f13d79d5cde013c
Binary sha256 from retained Spark-1 run: d9b9e2b09e3cac4e8a71d7a6041a03983fd3652c4babc7e929d7a0931794cd15

```text
prompt_count=72
max_tokens=160
temperature=0.0
concurrency=1
AR output TPS=13.144712755655855
DFlash output TPS=27.97569834038817
speedup=2.1283861849197974x
fair_baseline=true
quality_spotcheck_pass=true
exactness gate=PASS, LuceBox-equivalent
30 tok/s overlay=FAIL, deficit 2.0243 tok/s
```

## Repro env

```bash
ATLAS_DFLASH_BATCH4=1 \
ATLAS_DFLASH_PROPOSER_GRAPH=1 \
ATLAS_DFLASH_DISABLE_VERIFY_BATCH_ARGMAX=1 \
ATLAS_DFLASH_FORCE_CHUNKED_VERIFY=1 \
ATLAS_DFLASH_INLINE_REPROPOSE=1 \
ATLAS_DFLASH_QUANTIZATION=all \
ATLAS_FORCE_FULL_VOCAB=1 \
ATLAS_MTP_ALLOW_MULTI_SEQ=1 \
ATLAS_SSM_ENABLE_F32_DECODE=1 \
ATLAS_SSM_DISABLE_F32_DECODE=0 \
ATLAS_DFLASH_DEFER_DRAFT_READBACK=1 \
ATLAS_DFLASH_DEVICE_ACCEPT_COMPARE=1 \
ATLAS_DFLASH_FFN_PREFILL_T=1 \
ATLAS_DFLASH_FFN_PREFILL_M128=1 \
ATLAS_DFLASH_FFN_PREFILL_M128_MIN_TOKENS=<retained threshold> \
ATLAS_DFLASH_SSM_PREFILL_M128=1 \
ATLAS_DFLASH_SSM_PREFILL_M128_MIN_TOKENS=<retained threshold>
```

Run full72 with qwen35 NVFP4, c=1, gamma=4, max_tokens=160, `--kv-cache-dtype nvfp4`, `--max-num-seqs 1`, `--max-batch-size 1`, `--disable-thinking`, `--dflash`, and the qwen35-dflash drafter.

## Validation

- build release on Spark-1
- subset12 canary: dialogue/coding/factual/long, 12/12 success
- full72 retained run: 72/72 success, 9743 completion tokens, 27.97569834038817 tok/s
- quality: byte-identical response_text 72/72 vs previous retained ffnprefillt+m128min33 line; 0/72 repeated 3-gram failures

## Caveat

This does not close the 30 tok/s target. Keep that as a follow-up performance issue.
```

Branch plan for user's Atlas fork

Do not push/open external PRs without explicit approval.

Recommended local-only branch sequence:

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

Suggested patch extraction approach:

1. On Spark-1, create a raw required patch from the dirty base tree:

```bash
ssh -J spark-6-ts dnola@192.168.201.1 'cd /home/dnola/atlas-dflash-spark1/atlas && git diff --binary 87b7bb3279c33b130cf98ced6f13d79d5cde013c -- crates/spark-model crates/spark-server crates/spark-runtime crates/atlas-core kernels/gb10/common Cargo.lock Cargo.toml' > /tmp/atlas-dflash-raw-required.patch
```

2. Split the raw patch by the PR1/PR2 file lists above.
3. Drop noise/untracked scratch before commit.
4. Rebuild and rerun subset12/full72 on Spark-1.
5. Only after approval: push to `fork` branches and open PRs from the user's fork.

Audit receipts

- Remote Spark-1 source tree checked by ssh through Spark-6: `/home/dnola/atlas-dflash-spark1/atlas` HEAD is 87b7bb3279c33b130cf98ced6f13d79d5cde013c with dirty source changes; target/release/spark sha256 is d9b9e2b09e3cac4e8a71d7a6041a03983fd3652c4babc7e929d7a0931794cd15.
- Binary strings on Spark-1 include retained knobs: `ATLAS_DFLASH_SSM_PREFILL_M128`, `_MIN_TOKENS`, `_OUT`, `_QKVZ`, `ATLAS_DFLASH_FFN_PREFILL_M128`, `ATLAS_DFLASH_DEVICE_ACCEPT_COMPARE`, `ATLAS_DFLASH_PROPOSER_GRAPH`, `ATLAS_DFLASH_DEFER_DRAFT_READBACK`, `ATLAS_FORCE_FULL_VOCAB`, `ATLAS_MTP_ALLOW_MULTI_SEQ`.
- Local `scripts/verify.sh` passed exactness and fair-baseline speedup but failed only the new 30 tok/s gate.
- Local/remote dirty tree contains unrelated artifacts and scratch files; do not push the tree wholesale.
