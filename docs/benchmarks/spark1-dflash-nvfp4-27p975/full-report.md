# Atlas DFlash full72 gate checkpoint — task t_d8f6461e

Generated: 2026-05-26
Scope: checkpoint/synthesis only. No source mutation, no benchmark launch, no artifact promotion.

## 1. Current retained best and gate status

Current retained summary:
- `/Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/nvfp4_final_summary.json`

Current retained DFlash full72 artifact:
- `/Users/macmini/codex-goals/atlas-dflash-spark1/artifacts/dflash/dflash_benchmark_q35_nvfp4_full72_c1_gamma4_overlapstream_deviceaccept_propgraph_verifyrowtrue_prefillsamplefast_ffnprefilltm128min33_ssmprefillm128_r1.json`

Retained full72 contract:
- `prompt_count=72`
- `max_tokens=160`
- `temperature=0.0`
- `concurrency=1`
- `success_count=72/72`
- `completion_tokens_total=9743`
- `wall_seconds=348.26655197143555`

Retained metrics:
- DFlash output throughput: `27.97569834038817` output tok/s
- AR baseline throughput: `13.144712755655855` output tok/s
- Speedup: `2.1283861849197976`
- Gate target: `>=30.0` output tok/s
- Remaining deficit: `~2.0243` tok/s (`~6.75%`)

Verify status:
- `scripts/verify.sh` passes exactness / fair-baseline / quality checks for the retained artifact.
- It fails only the absolute throughput overlay because `27.97569834038817 < 30.0`.
- Do not claim the gate is closed until `scripts/verify.sh` passes with a legal retained full72 artifact at or above 30.0 tok/s.

Retained binary/source provenance:
- Spark binary path: `/home/dnola/atlas-dflash-spark1/atlas/target/release/spark`
- Spark binary SHA256: `d9b9e2b09e3cac4e8a71d7a6041a03983fd3652c4babc7e929d7a0931794cd15`
- Binary label: `d9b9e2b0`
- Atlas commit recorded in retained summary: `87b7bb3279c33b130cf98ced6f13d79d5cde013c`
- DFlash reference commit recorded in retained summary: `94e4abc5e0c31b67bc1a9d30f1cc34ece28a8756`

## 2. Retained artifact quality / exactness status

Retained SSM-prefill-M128 artifact quality evidence from the Wave-65 audit:
- New retained SSM-prefill-M128 full72 output is byte-identical on `response_text` for 72/72 prompts versus the prior retained FFN-prefill-T+M128-min33 artifact.
- New retained and prior retained both have `completion_tokens_total=9743`.
- 3-gram repetition scan found `0/72` degenerate outputs.
- `fair_baseline=true` and `quality_spotcheck_pass=true` in the retained summary.
- The benchmark succeeded on all 72 prompts with HTTP 200s.

Implication:
- Quality carries forward by byte-identical emitted streams versus the previous retained line.
- Speed alone is insufficient; any future promotion must preserve token/text identity or pass an explicit equivalent quality scan.

## 3. Landed / tied / falsified levers

### 3.1 Landed retained line: FFN-prefill-T + M128-min33 + SSM-prefill-M128

Current retained env stack includes:
- `ATLAS_DFLASH_BATCH4=1`
- `ATLAS_DFLASH_PROPOSER_GRAPH=1`
- `ATLAS_DFLASH_DISABLE_VERIFY_BATCH_ARGMAX=1`
- `ATLAS_DFLASH_FORCE_CHUNKED_VERIFY=1`
- `ATLAS_DFLASH_INLINE_REPROPOSE=1`
- `ATLAS_DFLASH_QUANTIZATION=all`
- `ATLAS_FORCE_FULL_VOCAB=1`
- `ATLAS_MTP_ALLOW_MULTI_SEQ=1`
- `ATLAS_SSM_ENABLE_F32_DECODE=1`
- `ATLAS_SSM_DISABLE_F32_DECODE=0`
- `ATLAS_DFLASH_DEFER_DRAFT_READBACK=1`
- `ATLAS_DFLASH_DEVICE_ACCEPT_COMPARE=1`
- `ATLAS_DFLASH_FFN_PREFILL_T=1`
- `ATLAS_DFLASH_FFN_PREFILL_M128=1`
- `ATLAS_DFLASH_FFN_PREFILL_M128_MIN_TOKENS=[REDACTED]`
- `ATLAS_DFLASH_SSM_PREFILL_M128=1`
- `ATLAS_DFLASH_SSM_PREFILL_M128_MIN_TOKENS=[REDACTED]`

SSM-prefill-M128 result:
- Full72 measured `27.97569834038817` tok/s.
- Prior retained was about `27.95546248420299` tok/s.
- Lift: `+0.02024` tok/s (`+0.072%`).
- This is source-legitimate and quality-clean, so retaining it is valid.
- It is a plateau / sub-gate-closing knob, not a gate closer.

Wave-65 source/binary marker audit:
- SSM-prefill-M128 markers present in binary:
  - `ATLAS_DFLASH_SSM_PREFILL_M128`
  - `ATLAS_DFLASH_SSM_PREFILL_M128_MIN_TOKENS`
  - `ATLAS_DFLASH_SSM_PREFILL_M128_OUT`
  - `ATLAS_DFLASH_SSM_PREFILL_M128_QKVZ`
- W48-safe persistent-buffer markers absent:
  - no `accept_results_persistent`
  - no `persist_accept_results`
  - no `active_seq_accept_results`

### 3.2 Major prior landed lift: FFN-prefill-T family

Wave-54 candidate `ATLAS_DFLASH_FFN_PREFILL_T=1` full72 measured:
- `27.87292314221096` tok/s
- This was the largest single-step session lift versus the older `25.132` retained line.
- It halved the gate deficit but did not close the 30.0 tok/s overlay.

FFN M128/min-token family:
- M128/min17/min25/min33 and projection split variants were knob tuning around the FFN-prefill-T line.
- Best retained descendant is the current SSM-prefill-M128 composition at `27.97570`.
- Family is confirmed sub-gate-closing; do not spend another full72 unless there is a new full72-safe structural reason, not another threshold sweep.

### 3.3 W48-safe / persistent accept-results family

State is nuanced and easy to misread:
- Naive `ATLAS_DFLASH_PERSIST_ACCEPT_RESULTS=1` and `_acceptbuf_*` implementations broke exactness with repeated-token / drafter-leakage pathology.
- W48-SAFE ActiveSeq implementation was twice falsified in observed sibling attempts:
  - canaries showed repeated-token loops;
  - subset12 outputs were degenerate;
  - throughput numbers from broken outputs are not trustworthy.
- Wave-62 concluded W48-SAFE-ActiveSeq should be considered closed for respawn in that implementation family.
- Wave-65 adds an important base-ref diagnostic: the W48 surface does not exist on clean main `87b7bb3`; it exists on the Codex lane around `de4dad8`. Any renewed W48 work must start from a source base where the symbols actually exist.

Do not do this again:
- Do not reimplement naive per-sequence `accept_results` lifetime extension.
- Do not co-hoist `device_drafts_dev`, `resolved_drafts_storage`, or proposer trim state.
- Do not trust labels such as `persistbuf` without `strings`/source audit proving the persistent buffer path is live.

Possible exactness-safe replacement:
- Per-stream allocator-pool/slab for `accept_results`:
  - fixed small slots, allocated once at server start or stream init;
  - per-step semantic lifetime preserved;
  - avoids extending verifier state across step boundaries.
- Forecast band from the ledger is only `0.0–0.6` tok/s, so it is not a solo gate closer. Treat it as cleanup/composition, not primary gate plan.

### 3.4 D2H-coalesce

D2H-coalesce landed in one dirty binary line and was quality-safe on probes, but full72 showed it is not a standalone gate closer:
- Full72 artifact labeled `persistbuf_t_f307b3a9` measured `27.84729` tok/s, slightly below the then-retained `27.87292` line.
- Environment audit showed no true persistent accept-results path despite the label.
- D2H-coalesce-alone is perf-neutral/noise at the gate contract and should not be credited as closing the gap.

### 3.5 Proposer graph

`ATLAS_DFLASH_PROPOSER_GRAPH=1` is a label-only no-op in the retained env stack:
- Trace showed `proposer_graph_enabled=false` on all retained-run `forward_block` events.
- Gate condition requires `use_batch_argmax=true`.
- Retained stack has `ATLAS_DFLASH_DISABLE_VERIFY_BATCH_ARGMAX=1`, forcing row argmax, so propose graph does not activate.
- Flipping batch argmax back on is blocked by prior wave evidence: batched argmax at full vocab is far slower than row argmax.

Conclusion:
- Do not credit proposer graph in current retained performance.
- A future row-argmax-compatible proposer graph would be a new implementation, not already banked savings.

### 3.6 Device-side accept compare

V1 `ATLAS_DFLASH_DEVICE_ACCEPT_COMPARE=1` alone was falsified at full72 in an earlier line:
- Full72 measured about `24.1849` vs retained `24.2845` at that time.
- Later retained env includes `ATLAS_DFLASH_DEVICE_ACCEPT_COMPARE=1` as part of larger stacks, but do not treat V1 alone as a gate closer.

### 3.7 Prefill/sample-token/outside-step levers

Important corrections:
- Python bench harness dispatch is not material overhead; inter-prompt client gaps summed to about `0.004s` over 71 transitions.
- Prefix caching cannot help `atlas_diverse_72`: prompt prefixes are unique by construction; expected hit rate is 0/72.
- Sample-token device-side argmax with EOS masking is directionally positive but the original `+1.96 tps` forecast was falsified; corrected lift is roughly `+0.07–0.21 tps`.
- Prefill-side attacks alone cannot close the gate. Even zeroing all prefill cost was forecast below 30.0 on older retained lines.

### 3.8 Drafter acceptance / K / chunk-packing / adaptive-K

Closed or downgraded:
- Uniform drafter acceptance-rate lift up to realistic magnitudes is insufficient alone.
- Slow-tail-only arithmetic that ignored fixed prefill cost was corrected; drafter-only gate closure requires far larger lift than originally stated.
- Chunk-packing is structurally unavailable at the current gamma=4 contract because there is exactly one verify chunk per non-bootstrap step.
- Position-wise K=4 early exit was falsified: verify window cost is invariant across accept-count classes.
- Adaptive-K K=2/K=3 selection is durably falsified/sub-gate in the current dispatch shape.

## 4. Unfalsified or worth-reopening paths

### 4.1 Clean-tree verification / rebuild discipline

The live `srcdeps/atlas` tree is very dirty and not a safe basis for making claims:
- `git rev-parse HEAD` in local `srcdeps/atlas`: `f118b7265e499ac19914c522682b80524afe6b2f`
- `git status --short` shows 60+ modified files plus untracked artifacts/kernels.
- `git diff --stat` shows `63 files changed, 7882 insertions(+), 1205 deletions(-)`.

Recommendation:
- Future implementation should use an isolated clean worktree, not the dirty shared tree.
- If pursuing W48-derived symbols, base from the Codex lane/tag around `de4dad8`, not clean main `87b7bb3`, because Wave-65 found the W48 surface is absent from main.
- If pursuing retained-line reproducibility, first rederive the current `27.97570` SSM-prefill-M128 baseline on the selected clean base before adding any new lever.

### 4.2 Verify-only compute reduction

The ledger repeatedly converges on decode/verify-side work as the only remaining large enough axis:
- Full72 gate deficit is now about `2.0243` tok/s.
- Prefill/outside-step levers are too small after corrections.
- The K=4 verifier/forward wall remains the dominant decode-side cost.

Candidate families mentioned but not legally landed:
- verify-only attention precision reduction;
- verifier work-shape reduction that preserves token identity;
- per-layer verify-only NVFP4/attention precision branch with strict canary gate.

Required canary screen before subset12/full72:
- token-id AR-vs-DFlash comparison on dialogue001, factual_qa001, count, and coding001;
- repeated-token / 3-gram scan clean;
- chunks-with-any-zero <= 1%;
- identical-chunk-runs >=3 must be 0;
- no coding001 regression.

### 4.3 Exactness-safe accept-results allocator slab

Worth doing only as a small composition/cleanup:
- Replace per-step alloc/free overhead with allocator reuse while preserving per-step semantics.
- Do not persist verifier state contents across steps.
- Expected lift is not enough alone (`0.0–0.6` tok/s), but it may be a safe additive component.

### 4.4 Secondary-stream / overlap work

Initial secondary-stream/propose overlap already delivered earlier gains, but post-verify repropose overlap was bounded sub-gate:
- Perfectly hiding all measured post-verify repropose wall on the older retained line still did not reach 30.0.
- Realistic partial overlap is smaller and does not lift the slow tail enough.

Use this only as composition cleanup after a true verify-side reduction lands.

## 5. Reproduction / promotion checklist for future full72 claims

Before promotion:
1. Confirm Spark-1 GPU is not contended and acquire the appropriate lock/flock if doing a run.
2. Record source base and binary SHA before benchmark.
3. Run a canary set before subset/full:
   - dialogue001;
   - factual_qa001;
   - count;
   - coding001.
4. Require exactness/quality checks:
   - token/text identity versus retained where expected, or explicit LuceBox-equivalent quality scan;
   - 3-gram repeated-degeneration scan clean;
   - no repeated-token pathology.
5. Run legal full72 only under the retained contract:
   - 72 prompts;
   - `max_tokens=160`;
   - `temperature=0.0`;
   - `concurrency=1`;
   - fair AR baseline.
6. If the new full72 is strictly better and quality-valid:
   - archive prior `artifacts/nvfp4_final_summary.json` first;
   - update summary with new artifact path, AR baseline path, binary SHA, source commit, env stack with secrets redacted;
   - run `./scripts/verify.sh`.
7. Only claim gate closure if verify passes the absolute `>=30.0` overlay.

Never promote:
- subset12-only artifacts;
- canary-only artifacts;
- artifacts with broken/repeated output even if throughput is high;
- artifacts whose label implies a lever that `strings`/source audit cannot confirm.

## 6. Suggested next PR / patch plan

Primary plan: clean, reviewable implementation branch rather than further dirty-tree knob sweeps.

### Option A — exactness-safe allocator slab

Purpose:
- Reduce `accept_results` allocation/free overhead without preserving stale verifier state across steps.

Patch shape:
- Add a small fixed-size per-stream/per-model allocator pool for DFlash accept-results buffers.
- Allocate fixed slots sized for `2 + DFLASH_MAX_GAMMA` u32s.
- On each verify step, lease a slot, write it fully through the existing copy/kernel path, read it, then release it.
- Do not store `accept_results` on `ActiveSeq` as persistent semantic state.
- Add debug assertions or trace counters proving no cross-step state contents are consumed.

Expected effect:
- Small (`0.0–0.6` tok/s), exactness-safe replacement for the twice-broken W48 ActiveSeq family.
- Not a solo gate closer.

Validation:
- cargo check/build on Spark-1.
- canaries: dialogue001, factual_qa001, count, coding001.
- degeneration and chunk-run screens.
- subset12 only if all canaries clean.
- full72 only if subset12 is clean and speed-positive.

### Option B — verify-only precision/work-shape reduction

Purpose:
- Attack the remaining ~2.024 tok/s deficit on the only axis large enough to matter.

Patch shape:
- Start from clean worktree and current retained baseline reproduction.
- Isolate to verifier-only path; no drafter sampler or output-token semantics changes.
- Add env-gated implementation so AR baseline and DFlash variants can be compared cleanly.
- Keep implementation small enough for review and binary marker audit.

Validation gates:
- token-id AR-vs-DFlash canary comparison first;
- no repeated-token pathology;
- subset12 only after canaries;
- full72 only after subset12;
- verify after any promotion.

### Option C — W48 re-open only with correct base-ref

Only do this if there is a compelling reason to revisit W48:
- Create an explicit `w48safe-base-de4dad8` worktree/tag because Wave-65 found the W48 surface exists on the Codex lane, not on clean main `87b7bb3`.
- Re-locate source sites by symbol, not by stale line numbers.
- Require strings-grep proof before benchmark that the structural marker is in the binary.
- Do not reuse the broken ActiveSeq persistence implementation.

## 7. Task output / artifacts

This checkpoint report is the task artifact:
- `/Users/macmini/codex-goals/atlas-dflash-spark1/reports/t_d8f6461e_atlas_dflash_gate_checkpoint.md`

No source files were changed for this task.
No benchmarks were launched for this task.
No retained artifacts were modified.
