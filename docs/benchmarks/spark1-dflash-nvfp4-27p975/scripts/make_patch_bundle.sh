#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/Users/macmini/codex-goals/atlas-dflash-spark1}"
ATLAS_DIR="$ROOT/srcdeps/atlas"
BASE_COMMIT="${BASE_COMMIT:-87b7bb3279c33b130cf98ced6f13d79d5cde013c}"
OUT_DIR="$ROOT/repro/patches"
OUT="$OUT_DIR/0001-atlas-dflash-nvfp4-retained-27_975.patch"

mkdir -p "$OUT_DIR"
cd "$ATLAS_DIR"

{
  echo "# Atlas DFlash NVFP4 retained 27.97569834038817 tok/s patch bundle"
  echo "# Base commit: $BASE_COMMIT"
  echo "# Generated from: $(pwd)"
  echo "# Generated at UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo
  git diff --binary "$BASE_COMMIT"

  # Include known untracked kernel files if present. This keeps the bundle usable
  # even before the local Atlas tree has been cleaned up into commits.
  for f in \
    kernels/gb10/common/dflash_accept_compare.cu \
    kernels/gb10/common/inferspark_prefill_paged_h128_dflash_graph.cu
  do
    if [[ -f "$f" ]]; then
      git diff --binary --no-index -- /dev/null "$f" || true
    fi
  done
} > "$OUT"

printf '%s\n' "$OUT"
