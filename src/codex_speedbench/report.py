from __future__ import annotations

import csv
import json
import platform
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .helpers import failure_reason, json_dumps, utc_now_iso
from .models import RunRecord
from .stats import aggregate_records, pairwise_comparisons


def environment_metadata() -> dict[str, Any]:
    return {
        "generated_at_utc": utc_now_iso(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }


def write_reports(
    output_dir: Path,
    records: Sequence[RunRecord],
    metadata: Mapping[str, Any],
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = aggregate_records(records)
    by_task = aggregate_records(records, by_task=True)
    model_order_value = metadata.get("models")
    model_order = (
        [str(value) for value in model_order_value]
        if isinstance(model_order_value, (list, tuple))
        else None
    )
    bootstrap_samples = _int_or_default(metadata.get("pairwise_bootstrap_samples"), 2_000)
    bootstrap_seed = _int_or_default(metadata.get("seed"), 0)
    comparisons = pairwise_comparisons(
        records,
        model_order=model_order,
        bootstrap_samples=bootstrap_samples,
        seed=bootstrap_seed,
    )

    paths = {
        "raw_jsonl": output_dir / "runs.jsonl",
        "summary_csv": output_dir / "summary.csv",
        "summary_json": output_dir / "summary.json",
        "by_task_csv": output_dir / "by-task.csv",
        "comparisons_csv": output_dir / "comparisons.csv",
        "comparisons_json": output_dir / "comparisons.json",
        "report_md": output_dir / "report.md",
        "metadata_json": output_dir / "metadata.json",
    }

    raw_temp_path = paths["raw_jsonl"].with_suffix(".jsonl.tmp")
    try:
        with raw_temp_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json_dumps(record.to_dict()) + "\n")
        raw_temp_path.replace(paths["raw_jsonl"])
    except Exception:
        raw_temp_path.unlink(missing_ok=True)
        raise

    _write_csv(paths["summary_csv"], summary)
    _write_csv(paths["by_task_csv"], by_task)
    _write_csv(paths["comparisons_csv"], comparisons)
    paths["summary_json"].write_text(json_dumps(summary, pretty=True) + "\n", encoding="utf-8")
    paths["comparisons_json"].write_text(
        json_dumps(comparisons, pretty=True) + "\n", encoding="utf-8"
    )

    full_metadata = dict(metadata)
    full_metadata["environment"] = environment_metadata()
    full_metadata["record_count"] = len(records)
    full_metadata["measured_record_count"] = sum(not r.warmup for r in records)
    full_metadata["successful_measured_record_count"] = sum(
        r.success and not r.warmup for r in records
    )
    measured_failures = [
        {
            "backend": record.backend,
            "model": record.model_requested,
            "task_id": record.task_id,
            "repetition": record.repetition,
            "reason": failure_reason(record),
        }
        for record in records
        if not record.warmup and not record.success
    ]
    paths["metadata_json"].write_text(
        json_dumps(full_metadata, pretty=True) + "\n", encoding="utf-8"
    )
    paths["report_md"].write_text(
        render_markdown_report(
            summary,
            by_task,
            full_metadata,
            comparisons,
            measured_failures,
        ),
        encoding="utf-8",
    )
    return paths


def append_record(path: Path, record: RunRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json_dumps(record.to_dict()) + "\n")
        handle.flush()


def render_markdown_report(
    summary: Sequence[Mapping[str, Any]],
    by_task: Sequence[Mapping[str, Any]],
    metadata: Mapping[str, Any],
    comparisons: Sequence[Mapping[str, Any]] | None = None,
    measured_failures: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    title = str(metadata.get("benchmark_id", "Codex speed benchmark"))
    lines = [
        f"# Benchmark report: {title}",
        "",
        (
            "Generated: `"
            + str(
                metadata.get("generated_at_utc")
                or metadata.get("environment", {}).get("generated_at_utc", "")
            )
            + "`"
        ),
        "",
        "## Per-task results",
        "",
    ]
    lines.extend(_summary_table(by_task, include_task=True))
    lines.extend(
        [
            "",
            "## Pooled results (diagnostic only)",
            "",
        ]
    )
    lines.extend(_summary_table(summary))
    lines.extend(
        [
            "",
            "## Matched pairwise comparisons",
            "",
        ]
    )
    lines.extend(_pairwise_table(comparisons or []))
    lines.extend(["", "## Measured failures", ""])
    lines.extend(_failure_table(measured_failures or []))
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            (
                "- Model labels are requested/unverified unless an individual record "
                "supplies `model_reported`."
            ),
            "- `E2E` is request/process start through terminal completion.",
            (
                "- `first text` is exact for the direct Responses backend, a streamed "
                "agent-text proxy for the Codex SDK, and unavailable for `codex exec "
                "--json` because its JSONL has no text deltas."
            ),
            (
                "- `visible chars/s` uses output characters divided by the first-to-last "
                "text-delta span for throughput-tagged tasks. It is unavailable for "
                "`codex exec --json` because it has no text deltas."
            ),
            (
                "- SSE event chunks are not assumed to be tokens. Chunk-gap metrics in "
                "raw output are deliberately named `stream_chunk_gap`, not inter-token "
                "latency."
            ),
            (
                "- Only successful, validated, non-warmup trials feed latency and "
                "throughput percentiles."
            ),
            (
                "- Pairwise rows match models on the same task and repetition. Ratios "
                "are candidate / baseline, so a ratio below 1 means the candidate was "
                "faster."
            ),
            (
                "- Pairwise 95% intervals are percentile bootstraps over matched "
                "log-ratios. With few paired samples, both these intervals and tail "
                "percentiles are unstable."
            ),
            (
                "- Do not compare different backends as though they measure the same "
                "layer. Compare models within one backend/configuration."
            ),
            "",
            "## Run configuration",
            "",
            "```json",
            json.dumps(dict(metadata), ensure_ascii=False, sort_keys=True, indent=2),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def print_console_summary(rows: Sequence[Mapping[str, Any]]) -> None:
    headers = [
        "model",
        "task id",
        "ok",
        "E2E p50",
        "E2E p95",
        "first text p50",
        "first text n",
        "visible chars/s",
        "visible chars/s n",
        "input p50",
        "cache hits",
        "cached input",
        "cache-write p50",
    ]
    data: list[list[str]] = []
    for row in rows:
        data.append(
            [
                str(row.get("model", "")),
                str(row.get("task_id", "")),
                f"{int(row.get('successes', 0))}/{int(row.get('samples', 0))}",
                _fmt_ms(row.get("e2e_p50")),
                _fmt_ms(row.get("e2e_p95")),
                _fmt_ms(row.get("first_text_p50")),
                _fmt_coverage(row.get("first_text_n"), row.get("successes")),
                _fmt_number(row.get("visible_chars_per_s_p50")),
                _fmt_coverage(row.get("visible_chars_per_s_n"), row.get("successes")),
                _fmt_number(row.get("input_tokens_p50")),
                _fmt_coverage(row.get("cache_hits"), row.get("cache_usage_n")),
                _fmt_rate(row.get("cached_input_ratio")),
                _fmt_number(row.get("cache_write_input_tokens_p50")),
            ]
        )
    widths = [len(header) for header in headers]
    for row in data:
        widths = [max(width, len(cell)) for width, cell in zip(widths, row, strict=True)]
    print("  ".join(header.ljust(width) for header, width in zip(headers, widths, strict=True)))
    print("  ".join("-" * width for width in widths))
    for row in data:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)))


def _summary_table(rows: Sequence[Mapping[str, Any]], *, include_task: bool = False) -> list[str]:
    if not rows:
        return ["No measured results."]
    headers = ["Backend", "Model"]
    if include_task:
        headers.append("Task")
    headers += [
        "Success",
        "E2E p50",
        "E2E p95",
        "First text p50",
        "First text n",
        "Visible chars/s p50",
        "Visible chars/s n",
        "Input p50",
        "Cache hits",
        "Cached input",
        "Cache-write p50",
    ]
    result = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        values = [str(row.get("backend", "")), str(row.get("model", ""))]
        if include_task:
            values.append(str(row.get("task_id", "")))
        values += [
            f"{int(row.get('successes', 0))}/{int(row.get('samples', 0))}",
            _fmt_ms(row.get("e2e_p50")),
            _fmt_ms(row.get("e2e_p95")),
            _fmt_ms(row.get("first_text_p50")),
            _fmt_coverage(row.get("first_text_n"), row.get("successes")),
            _fmt_number(row.get("visible_chars_per_s_p50")),
            _fmt_coverage(row.get("visible_chars_per_s_n"), row.get("successes")),
            _fmt_number(row.get("input_tokens_p50")),
            _fmt_coverage(row.get("cache_hits"), row.get("cache_usage_n")),
            _fmt_rate(row.get("cached_input_ratio")),
            _fmt_number(row.get("cache_write_input_tokens_p50")),
        ]
        result.append("| " + " | ".join(_escape_md(v) for v in values) + " |")
    return result


def _pairwise_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    if not rows:
        return ["No matched model pairs."]
    headers = [
        "Backend",
        "Task",
        "Baseline",
        "Candidate",
        "Metric",
        "Paired n",
        "Candidate / baseline (95% CI)",
        "Candidate savings",
        "Candidate faster",
        "Both valid",
        "Missing B/C",
    ]
    result = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        ratio = row.get("candidate_over_baseline_geomean")
        low = row.get("candidate_over_baseline_ci95_low")
        high = row.get("candidate_over_baseline_ci95_high")
        if ratio is None:
            ratio_text = "—"
        elif low is None or high is None:
            ratio_text = f"{float(ratio):.3f}"
        else:
            ratio_text = f"{float(ratio):.3f} ({float(low):.3f}–{float(high):.3f})"
        values = [
            str(row.get("backend", "")),
            str(row.get("task_id", "")),
            str(row.get("baseline_model", "")),
            str(row.get("candidate_model", "")),
            str(row.get("metric", "")),
            str(int(row.get("paired_samples", 0))),
            ratio_text,
            _fmt_percent(row.get("candidate_savings_pct_geomean")),
            _fmt_rate(row.get("candidate_faster_rate")),
            f"{int(row.get('both_success', 0))}/{int(row.get('trial_slots', 0))}",
            f"{int(row.get('baseline_missing', 0))}/{int(row.get('candidate_missing', 0))}",
        ]
        result.append("| " + " | ".join(_escape_md(value) for value in values) + " |")
    return result


def _failure_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    if not rows:
        return ["No measured failures."]
    result = [
        "| Backend | Model | Task | Repetition | Reason |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        values = [
            str(row.get("backend", "")),
            str(row.get("model", "")),
            str(row.get("task_id", "")),
            str(row.get("repetition", "")),
            str(row.get("reason", "")),
        ]
        result.append("| " + " | ".join(_escape_md(value) for value in values) + " |")
    return result


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fmt_ms(value: Any) -> str:
    return "—" if value is None else f"{float(value):,.1f} ms"


def _fmt_number(value: Any) -> str:
    return "—" if value is None else f"{float(value):,.2f}"


def _fmt_coverage(value: Any, successes: Any) -> str:
    return f"{int(value or 0)}/{int(successes or 0)}"


def _fmt_percent(value: Any) -> str:
    return "—" if value is None else f"{float(value):+.1f}%"


def _fmt_rate(value: Any) -> str:
    return "—" if value is None else f"{float(value) * 100:.1f}%"


def _int_or_default(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _escape_md(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")
