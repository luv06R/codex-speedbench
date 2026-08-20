#!/usr/bin/env bash
set -euo pipefail

: "${OPENAI_API_KEY:?Set OPENAI_API_KEY first}"

codex-speedbench run \
  --backend responses \
  --models MODEL_A MODEL_B \
  --suite quick \
  --warmups 1 \
  --runs 10 \
  --effort low \
  --output-dir ./benchmarks/responses-quick
