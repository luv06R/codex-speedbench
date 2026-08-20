# codex-speedbench

> Unofficial, independent benchmark harness. This is not an OpenAI product.

A small, auditable benchmark harness for answering three different questions that are often mixed together:

1. **How fast does a model feel inside a warm Codex agent session?** Use `codex-sdk`.
2. **How fast is a complete one-shot `codex exec` invocation, including CLI startup?** Use `codex-cli`.
3. **How fast does the underlying model stream through the OpenAI Responses API?** Use `responses`.

The backends deliberately produce separate results. A direct API TTFT and a full Codex turn are not the same metric.

## Quick start

Install the backend you want, verify the environment, then run the small built-in suite:

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[codex]"
codex login
codex-speedbench doctor
codex-speedbench run --backend codex-sdk --models MODEL_A MODEL_B --suite quick --warmups 1 --runs 7
```

Use `codex-speedbench models --backend codex-sdk` to replace `MODEL_A` and
`MODEL_B` with models available to your account. Results are written under
`benchmarks/`, which is intentionally excluded from Git because run artifacts
may contain local paths, prompts, metadata, or stored output.

## Why this is better than `time codex exec ...`

A single wall-clock number hides startup, auth/catalog refresh, model latency, tools, retries, output length, and failures. This harness adds:

- warm and cold Codex measurements as separate backends;
- exact first-visible-text timing for Responses streaming;
- first-text timing for Responses and the streaming Codex SDK; CLI JSONL has no text-delta timing;
- warmups excluded from summaries;
- seeded blocked Latin rotation so model position is balanced within each task, reducing time/order bias;
- p50, p95, and p99 instead of one average;
- matched task/repetition comparisons with candidate/baseline geometric-mean ratios and bootstrap 95% intervals;
- final token usage, cached tokens, reasoning tokens, and visible character throughput;
- structured output validation—exact/regex, word count, line count, integer sequences, and Python syntax—so a truncated or malformed answer does not win;
- raw JSONL plus CSV, JSON, and Markdown reports;
- no automatic retry in the direct API backend;
- fresh ephemeral Codex thread per trial;
- optional prompt-prefix cache busting;
- tool, command, file-change, web-search, and reroute diagnostics when exposed.

SSE chunks are **not assumed to be tokens**. The raw `stream_chunk_gap_*` fields are chunk timing, not inter-token latency.

## Installation

Python 3.10 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[all]"
```

Install only what you need:

```bash
pip install -e ".[codex]"             # Codex Python SDK backend
pip install -e ".[api]"               # direct Responses backend
```

The `codex-cli` backend needs the `codex` executable on `PATH`, but no Python SDK dependency.

## Authenticate

### Codex SDK or CLI with ChatGPT sign-in

```bash
codex login
codex login status
```

Both Codex backends reuse the existing Codex authentication state. They can therefore benchmark models available through your ChatGPT/Codex account.

### Direct Responses API

```bash
export OPENAI_API_KEY="..."
```

The Responses backend uses API-key authentication and Platform billing. A ChatGPT OAuth login is not an API credential for direct Responses requests.

Never copy or publish `~/.codex/auth.json`; treat it as a password.

## Check the setup

```bash
codex-speedbench doctor
codex-speedbench suites
```

Discover models through the supported Codex SDK catalog:

```bash
codex-speedbench models --backend codex-sdk
```

Or inspect API-key-visible models:

```bash
codex-speedbench models --backend responses --filter gpt
```

`models --backend codex-cli` attempts Codex's experimental `debug models` command. Prefer the SDK catalog when available.

## Command reference

| Command | Purpose |
|---|---|
| `codex-speedbench doctor` | Check local prerequisites without making a model request. |
| `codex-speedbench models` | List models visible to a selected backend. |
| `codex-speedbench suites` | List the built-in benchmark suites. |
| `codex-speedbench run` | Run a benchmark and write raw data plus reports. |
| `codex-speedbench study` | Run or resume the staged SDK model study. |

Every command supports `--help`, for example `codex-speedbench run --help`.

## Recommended benchmark

Start with 1 warmup and 7 measured repetitions per model/task:

```bash
codex-speedbench run \
  --backend codex-sdk \
  --models MODEL_A MODEL_B MODEL_C \
  --suite quick \
  --warmups 1 \
  --runs 7 \
  --effort low
```

For stronger conclusions, use 15–30 measured repetitions and the balanced suite. With only a handful of samples, treat p95/p99 and bootstrap intervals as exploratory; a p99 based on fewer than 100 observations is necessarily dominated by the extreme tail:

```bash
codex-speedbench run \
  --backend codex-sdk \
  --models MODEL_A MODEL_B MODEL_C \
  --suite balanced \
  --warmups 2 \
  --runs 20 \
  --effort low \
  --bootstrap-samples 2000 \
  --output-dir ./benchmarks/codex-balanced
```

This makes one fresh ephemeral Codex thread per trial while keeping one SDK/app-server process warm across the run. Unless `--workdir` is supplied, the harness uses a clean workspace inside the report directory so repository files and `AGENTS.md` do not contaminate the prompts. The SDK still starts with the account's normal user-level Codex configuration; use the isolated `codex-cli` backend when you need to exclude user config and rules explicitly.

## Staged all-model study

The SDK-only study keeps stable measurements separate from descriptive same-chat
model and reasoning-effort switches. Previewing discovers the catalog but starts no
model turns:

```bash
codex-speedbench study --models all --baseline-runs 3 \
  --anchor-model gpt-5.6-luna \
  --effort-models gpt-5.6-luna gpt-5.6-sol gpt-5.4-mini \
  --probe-only gpt-5.3-codex-spark --call-budget 76 --dry-run
```

Remove `--dry-run` and add `--output-dir ./benchmarks/all-model-study` to run it.
Use the identical command with `--resume` after interruption; completed stage IDs
are never retried. The report includes stable latency/throughput, cache coverage,
and one-sample model/effort transition timelines. Probe-only failures do not make
the study fail.

## Measure cold `codex exec`

```bash
codex-speedbench run \
  --backend codex-cli \
  --models MODEL_A MODEL_B \
  --suite quick \
  --warmups 1 \
  --runs 7
```

Each trial launches a new process. `startup_ms` is time from process creation to the first JSONL event, while `e2e_ms` is the complete invocation.

By default the CLI backend adds `--ignore-user-config --ignore-rules` so MCP servers, project policy, and local instructions do not silently skew one run. To benchmark your normal configured experience instead:

```bash
codex-speedbench run \
  --backend codex-cli \
  --models MODEL_A MODEL_B \
  --inherit-codex-config
```

## Measure model-only streaming through Responses

```bash
export OPENAI_API_KEY="..."

codex-speedbench run \
  --backend responses \
  --models MODEL_A MODEL_B \
  --suite quick \
  --warmups 1 \
  --runs 10 \
  --effort low
```

This backend records first non-empty `response.output_text.delta` as exact client-observed first-visible-text latency. It sets SDK retries to zero so hidden retry/backoff does not make a slow request look like one ordinary sample.

For an OpenAI-compatible proxy that implements the Responses endpoint:

```bash
codex-speedbench run \
  --backend responses \
  --api-base-url http://localhost:8000/v1 \
  --models my-model
```

## Cache policy

Normal production behavior usually includes prompt caching, so `--cache-mode allow` is the default.

To vary the beginning of every user prompt with a fixed-length nonce:

```bash
codex-speedbench run ... --cache-mode bust
```

This defeats reuse of the user-prompt prefix, but it cannot guarantee that hidden system/developer prefixes are uncached. Compare `cached_input_tokens` and `cached_input_ratio` in the report rather than assuming cache state.

To measure a growing SDK conversation, reuse one ephemeral thread per model:

```bash
codex-speedbench run --backend codex-sdk --models gpt-5.6-luna --thread-mode continued
```

`fresh` remains the default. In `continued` mode warmups also stay in the conversation, and each record includes its turn index and reuse status. Per-turn usage comes from `tokenUsage.last`; reports show cache-hit coverage, cached-input ratio, and cache-write tokens when exposed. This mode is SDK-only and should be compared with fresh-thread results descriptively because its input context grows on every turn.

## Service tiers

Set the same requested tier across all models:

```bash
codex-speedbench run ... --service-tier priority
```

Direct Responses results record the tier returned in `response.completed`. Codex surfaces may validate, translate, omit, or be downgraded from a requested tier depending on model, auth mode, entitlement, and current backend behavior. Treat a requested Codex tier as unverified unless the run exposes a reported tier or your OpenTelemetry/account diagnostics confirm it.

## Output

A run writes:

```text
runs.jsonl       one full record per trial
summary.csv      aggregate by model
summary.json     aggregate by model
by-task.csv      aggregate by model and task
comparisons.csv  matched candidate/baseline comparisons
comparisons.json same comparisons in structured JSON
report.md        human-readable interpretation
metadata.json    environment, methodology, and recorded user-config policy
```

Full model output is excluded by default. Each record still stores character count and SHA-256. Use `--store-output` only when the prompts and outputs are safe to retain.

Console and Markdown reports lead with per-task results; pooled model rows are diagnostic only. Model labels are requested/unverified unless an individual run records `model_reported`.
First-text and visible-character throughput columns show their available samples over successful trials.
A non-interrupted run exits `2` when it has no measured trials or any measured trial is unsuccessful; `report.md` lists those failures and their reasons.

## Main metrics

| Metric | Meaning |
|---|---|
| `e2e_ms` | Client/process start through terminal completion. |
| `startup_ms` | Persistent SDK startup, client construction, or cold CLI time to first JSON event, depending on backend. |
| `first_text_ms` | Exact first visible text for Responses; agent-text proxy for Codex SDK; unavailable for completed-message CLI JSONL. |
| `first_model_event_ms` | First reasoning/agent event visible at that integration layer. |
| `server_duration_ms` | Server/turn duration if the backend exposes it. |
| `reported_turn_ttft_ms` | Codex-reported turn-level TTFT when exposed. This can point to a tool call or reasoning event, not necessarily visible assistant text. |
| `reported_nonreasoning_output_tps` | SDK/Responses estimate: `(output_tokens - reasoning_tokens - 1) / text_stream_span_s`. Requires a successful validated throughput task, at least two text deltas, complete usage, and no tools/reroutes; unavailable for CLI JSONL. It is a proxy because callbacks can batch tokens and usage may include non-visible framing. |
| `approximate_visible_tps` | Backward-compatible Responses-only alias for the reported non-reasoning estimate. |
| `visible_chars_per_s` | Output characters divided by the first-to-last text-delta span. Reported only for tasks tagged `throughput` with at least two text deltas; unavailable for CLI JSONL. |
| `stream_chunk_gap_p50_ms` | Gap between text SSE/event chunks. Never presented as token latency. |
| `cached_input_tokens` | Input tokens read from cache for that turn. |
| `cache_write_input_tokens` | Input tokens written to cache for that turn, when exposed. |
| `success` | Terminal completion **and** suite validation passed. |

Percentiles use successful, validated, measured trials only. Warmups and failures remain in `runs.jsonl` for auditability.
Only tasks tagged `throughput` receive a throughput metric, so short latency checks such as `PONG` do not produce a misleading rate.

## Matched comparisons

The report also pairs each model on the same backend, task, and measured repetition. Rows remain separate per task rather than pooling different tasks, and retain missing or all-invalid E2E slots as audit rows. For each pair it reports:

- the geometric mean of `candidate / baseline` latency ratios;
- a deterministic percentile-bootstrap 95% interval over paired log-ratios;
- the fraction of matched trials where the candidate was faster;
- paired coverage and success asymmetry, so missing or invalid answers are visible.

Models are oriented in the order supplied to `--models`: the earlier model is the baseline and the later model is the candidate. A ratio below `1.0` means the candidate was faster; a positive `candidate_savings_pct_geomean` means lower latency. These are uncertainty intervals for the observed sample, not guarantees about future traffic or model builds. Use `--bootstrap-samples 0` to skip resampling.

## Fair-comparison checklist

Keep these fixed within one comparison:

- backend and authentication mode;
- reasoning effort and verbosity;
- service tier;
- benchmark suite and output constraints;
- cache mode;
- thread mode;
- network/location/VPN;
- Codex CLI or SDK version;
- user configuration policy;
- concurrency (this harness is serial by design);
- time window, with models interleaved rather than run in long model-by-model batches.

Speed is only one objective. Pair latency with task success or a separate quality/eval suite before choosing a coding model.

For larger real-repository coding evaluations, use this latency harness alongside a verifier-driven agent benchmark rather than stretching the built-in synthetic suites beyond their purpose. `docs/research.md` summarizes the Codex and inference benchmark projects reviewed and explains where this package differs.

## Custom suites

Pass a JSON file:

```json
{
  "name": "my-suite",
  "description": "My controlled prompts",
  "tasks": [
    {
      "id": "exact-ok",
      "name": "Minimal reply",
      "prompt": "Do not use tools. Reply exactly OK.",
      "validation": {
        "min_chars": 2,
        "max_chars": 3,
        "regex": "^OK[.]?$"
      },
      "tags": ["short"]
    }
  ]
}
```

Then:

```bash
codex-speedbench run --backend codex-sdk --models MODEL_A MODEL_B --suite ./my-suite.json
```

Validation supports `min_chars`, `max_chars`, `exact`, and `regex`, plus structured checks:

```json
{
  "validation": {
    "word_count": {"min": 280, "max": 320},
    "nonblank_lines": {"min": 90, "max": 140},
    "python_syntax": true,
    "integer_sequence": {"start": 1, "end": 150, "separator": " "}
  }
}
```

Only include checks that fit a task. Built-in suites use exact sequence validation for deterministic throughput, word counts for controlled prose, and syntax/line checks for Python generation. Validation runs locally after each response.

## Advanced: exact Codex transport telemetry

For tool-free turns, the SDK's first agent-text delta is usually the most useful user-visible latency proxy. For tool-heavy turns, one Codex turn can contain several upstream model requests separated by tools. No single turn-level first-text number describes every sampling request.

Codex can export OpenTelemetry logs/metrics. Current Codex telemetry includes turn E2E/TTFT/first-model-output metrics and transport/inference timing metrics; per-request `response.completed` telemetry can also carry `ttft_ms`. Use an OTLP collector when you need transport-level diagnosis or per-upstream-request timing. Keep it as a separate observability run because enabling exporters and retaining detailed telemetry changes the measurement setup and data-handling requirements.

See `examples/otel/README.md` for a loopback-only local collector setup.

## Privacy and repository hygiene

- Keep `benchmarks/`, `.codex/`, `.env*`, authentication files, telemetry logs,
  and local caches out of source control.
- Output text is excluded by default. Enable `--store-output` only for prompts
  and responses that are safe to retain locally.
- Review report directories before sharing them: metadata can contain absolute
  working-directory paths, model names, timing data, and conversation labels.
- Never publish `~/.codex/auth.json` or `OPENAI_API_KEY`.

## Troubleshooting

**`codex-speedbench` is not found:** activate the virtual environment and rerun
`pip install -e ".[codex]"` or the appropriate optional dependency group.

**A backend is unavailable:** run `codex-speedbench doctor`, then install the
missing optional dependency. The CLI backend also requires `codex` on `PATH`.

**No models appear:** confirm authentication with `codex login status` for Codex
or set `OPENAI_API_KEY` for the Responses backend.

**A run exits with status 2:** inspect `report.md` and `runs.jsonl`. The command
returns 2 when there are no measured trials or any measured trial fails or
produces invalid output.

**Results vary between runs:** keep backend, effort, service tier, cache mode,
network, versions, and time window fixed. Increase measured repetitions before
interpreting tail percentiles.

## Tests

The package has dependency-free unit tests for scheduling, matched statistics, validation, usage normalization, SDK/CLI/Responses stream parsing, timeout handling, and report generation:

```bash
python -m unittest discover -s tests -v
python -m compileall -q src tests
```

Live API/Codex calls are intentionally not part of unit tests because they require your account, network, and can incur usage.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow and
[SECURITY.md](SECURITY.md) for reporting vulnerabilities and handling private
benchmark artifacts.
