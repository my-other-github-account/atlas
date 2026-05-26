# Spark-1 Atlas DFlash NVFP4 retained result package (27.9757 tok/s)

Author/attribution: @banana_baeee

This is a documentation/reproduction package for the retained Spark-1 Atlas DFlash NVFP4 result. It is **not** a claim that the 30 tok/s gate is closed.

## Current retained result

- DFlash throughput: `27.97569834038817` output tok/s
- AR baseline: `13.144712755655855` output tok/s
- Speedup: `2.1283861849197974x`
- 30 tok/s overlay: **not closed**; deficit `2.0243 tok/s` (`~6.75%`)
- Prompt contract: `72` prompts, `max_tokens=160`, `temperature=0.0`, `concurrency=1`
- Exactness: **PASS**, LuceBox-equivalent
- Fair baseline: `true`
- Quality spotcheck: `true`
- Retained binary sha256: `d9b9e2b09e3cac4e8a71d7a6041a03983fd3652c4babc7e929d7a0931794cd15`
- Public Atlas base commit recorded in the summary: `87b7bb3279c33b130cf98ced6f13d79d5cde013c`

## Files

- `full-report.md` — receipt audit, landed/falsified levers, exactness/quality status, next paths.
- `reproduction.md` — copy-paste reproduction path from public Atlas/base commit to the retained result.
- `patch-report-and-pr-plan.md` — source inventory, default-off/env-gated patch groups, <=2 PR split, draft PR bodies.
- `fork-staging-checklist.md` — clean branch/fork staging and dry-run checklist.
- `retained-summary.public.json` — scrubbed public subset of `artifacts/nvfp4_final_summary.json`.
- `scripts/` — helper scripts copied from the repro package.
- `patches/0001-atlas-dflash-nvfp4-retained-27_975.patch` — current aggregate patch bundle from the retained working tree. Treat as **audit input**, not a polished upstream PR.

## PR plan

Keep it to at most two PRs:

1. **DFlash verifier/proposer correctness plumbing**, env-gated/default-off.
2. **NVFP4 prefill performance path + reproduction docs**, env-gated/default-off.

Do not push the dirty aggregate patch directly as an upstream PR. Split and audit it first; the patch bundle here exists so reviewers have the complete current working diff and can reproduce the retained line.

## Verification posture

`verify.sh` on the retained summary:

```text
PASS exactness_gate: lucebox-equivalent
PASS nvfp4_dflash_speedup_with_fair_baseline
NVFP4 DFlash output tok/s below new 30.0 gate: 27.97569834038817
```

So: exactness and fair-baseline speedup are valid; 30 tok/s remains open.
