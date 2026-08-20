# Optional Codex OpenTelemetry diagnostic run

Use this only when the ordinary report is not enough—for example, a tool-heavy
turn that makes several upstream model requests. Keep this separate from the
primary benchmark because telemetry export and detailed console logging add
measurement overhead.

## 1. Start a local collector

```bash
cd examples/otel
docker compose up -d
docker compose logs -f collector | tee codex-otel.log
```

The compose file defaults to OpenTelemetry Collector Contrib `0.158.0`. Override
it without editing the file when needed:

```bash
OTEL_COLLECTOR_VERSION=<collector-version> docker compose up -d
```

## 2. Enable Codex export

Merge `codex-config-snippet.toml` into `~/.codex/config.toml`. It sends logs to
the loopback-only collector endpoint and keeps user prompt bodies redacted.
Telemetry can still contain operational metadata and tool-result snippets, so
treat the captured log as sensitive.

## 3. Run a diagnostic benchmark

The isolated `codex-cli` backend normally passes `--ignore-user-config`, which
would disable the `[otel]` block. Opt into your Codex configuration for this
separate run:

```bash
codex-speedbench run \
  --backend codex-cli \
  --models MODEL_A MODEL_B \
  --suite quick \
  --warmups 0 \
  --runs 2 \
  --inherit-codex-config \
  --output-dir ./benchmarks/otel-diagnostic
```

The SDK backend already starts with normal user-level Codex configuration, so
no `--inherit-codex-config` switch is needed there.

Search the collector output for `codex.sse_event`, `response.completed`,
`ttft_ms`, `codex.api_request`, and the reported model/service tier. A single
Codex turn can have several upstream responses separated by tools; this is the
main reason to inspect per-request telemetry instead of treating one turn-level
TTFT as the whole story.

## 4. Stop the collector

```bash
docker compose down
```
