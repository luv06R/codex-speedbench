#!/usr/bin/env bash
set -euo pipefail

# Run `codex-speedbench models --backend codex-sdk` first, then replace IDs.
codex-speedbench run \
  --backend codex-sdk \
  --models MODEL_A MODEL_B MODEL_C \
  --suite balanced \
  --warmups 1 \
  --runs 10 \
  --effort low \
  --output-dir ./benchmarks/codex-sdk-balanced
