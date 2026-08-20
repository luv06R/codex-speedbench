from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from .helpers import json_dumps
from .models import RunRecord, RunSettings, TrialSpec
from .report import append_record
from .runners import create_runner
from .schedule import make_schedule
from .stats import aggregate_records
from .suite import load_suite


@dataclass(slots=True)
class StudyExecutionResult:
    attempted_calls: int
    skipped_stages: list[dict[str, str]]


def build_study_manifest(
    catalog: list[dict[str, Any]],
    *,
    models: str | list[str],
    baseline_runs: int,
    anchor_model: str,
    probe_only: set[str],
    effort_models: tuple[str, ...],
    seed: int,
    call_budget: int,
) -> dict[str, Any]:
    _, tasks, task_metadata = load_suite("quick")
    available = [str(row["model"]) for row in catalog]
    selected = available if models == "all" else list(models)
    unknown = set(selected) - set(available)
    if unknown:
        raise ValueError(f"unknown models: {', '.join(sorted(unknown))}")
    measured = [model for model in selected if model not in probe_only]
    if anchor_model not in measured:
        raise ValueError("anchor model must be measured")

    stages: list[dict[str, Any]] = []
    schedule = make_schedule(measured, tasks, runs=baseline_runs, warmups=1, seed=seed)
    for spec in schedule:
        _add_stage(
            stages,
            phase="stable_baseline",
            model=spec.model,
            effort="low",
            task_id=spec.task.id,
            repetition=spec.repetition,
            warmup=spec.warmup,
            nonce=spec.nonce,
        )

    pong = next(task for task in tasks if task.id == "pong")
    sequence = next(task for task in tasks if task.id == "sequence-150")
    for model in selected:
        if model in probe_only:
            _add_stage(
                stages,
                phase="availability",
                model=model,
                effort="low",
                task_id=pong.id,
                repetition=0,
                warmup=False,
            )

    for target in measured:
        if target == anchor_model:
            continue
        conversation = f"model-switch-{target}"
        for turn, model in enumerate((anchor_model, target, target)):
            _add_stage(
                stages,
                phase="model_switch",
                model=model,
                effort="low",
                task_id=sequence.id,
                repetition=turn,
                warmup=False,
                conversation_id=conversation,
                target_model=target,
                previous_model=anchor_model if turn == 1 else (target if turn == 2 else None),
                previous_effort="low" if turn else None,
                transition_type=(
                    "initial" if turn == 0 else "model_change" if turn == 1 else "repeat"
                ),
            )

    effort_by_model = {
        str(row["model"]): set(row.get("supported_reasoning_efforts", [])) for row in catalog
    }
    for model in effort_models:
        if model not in measured or not {"low", "high"}.issubset(effort_by_model.get(model, set())):
            continue
        conversation = f"effort-switch-{model}"
        for turn, effort in enumerate(("low", "high", "high", "low")):
            previous = ("low", "high", "high")[turn - 1] if turn else None
            _add_stage(
                stages,
                phase="effort_switch",
                model=model,
                effort=effort,
                task_id=sequence.id,
                repetition=turn,
                warmup=False,
                conversation_id=conversation,
                previous_model=model if turn else None,
                previous_effort=previous,
                transition_type=(
                    "initial" if turn == 0 else "repeat" if effort == previous else "effort_change"
                ),
                return_to_prior=turn == 3,
            )

    if len(stages) > call_budget:
        raise ValueError(f"study needs {len(stages)} calls, exceeding call budget {call_budget}")
    identity = json_dumps({"models": selected, "seed": seed, "stages": stages})
    study_id = "study-" + hashlib.sha256(identity.encode()).hexdigest()[:12]
    for stage in stages:
        stage["study_id"] = study_id
    return {
        "study_id": study_id,
        "seed": seed,
        "call_budget": call_budget,
        "models": selected,
        "probe_only": sorted(probe_only),
        "catalog": catalog,
        "suite": task_metadata,
        "stages": stages,
    }


def _add_stage(
    stages: list[dict[str, Any]],
    *,
    phase: str,
    model: str,
    effort: str,
    task_id: str,
    repetition: int,
    warmup: bool,
    nonce: str = "",
    conversation_id: str | None = None,
    target_model: str | None = None,
    previous_model: str | None = None,
    previous_effort: str | None = None,
    transition_type: str = "initial",
    return_to_prior: bool = False,
) -> None:
    stages.append(
        {
            "stage_id": f"{phase}-{len(stages):03d}",
            "phase": phase,
            "model": model,
            "effort": effort,
            "task_id": task_id,
            "repetition": repetition,
            "warmup": warmup,
            "sequence_index": len(stages),
            "nonce": nonce,
            "conversation_id": conversation_id,
            "target_model": target_model,
            "previous_model_requested": previous_model,
            "previous_reasoning_effort": previous_effort,
            "transition_type": transition_type,
            "return_to_prior_condition": return_to_prior,
        }
    )


def study_call_count(manifest: dict[str, Any]) -> int:
    return len(manifest["stages"])


def read_study_records(path: Path) -> list[RunRecord]:
    if not path.exists():
        return []
    valid = {field.name for field in fields(RunRecord)}
    records = [
        RunRecord(**{key: value for key, value in json.loads(line).items() if key in valid})
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids = [record.stage_id for record in records]
    if any(stage_id is None for stage_id in ids) or len(ids) != len(set(ids)):
        raise ValueError("study journal has missing or duplicate stage IDs")
    return records


def execute_study(
    manifest: dict[str, Any],
    output_dir: Path,
    *,
    runner_factory: Callable[[RunSettings], Any] = create_runner,
    resume: bool = False,
    timeout_s: float = 300.0,
    quiet: bool = False,
) -> StudyExecutionResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    journal_path = output_dir / "runs.jsonl"
    if manifest_path.exists() and not resume:
        raise FileExistsError(f"study output already exists: {output_dir}")
    if manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing_manifest != manifest:
            raise ValueError("resume manifest does not match existing study")
    else:
        temp = manifest_path.with_suffix(".json.tmp")
        temp.write_text(json_dumps(manifest, pretty=True) + "\n", encoding="utf-8")
        temp.replace(manifest_path)

    records = read_study_records(journal_path)
    completed = {record.stage_id for record in records}
    model_success = {record.model_requested for record in records if record.success}
    blocked = {
        record.model_requested
        for record in records
        if not record.success and record.model_requested not in model_success
    }
    conversations = {record.conversation_id for record in records if record.conversation_id}
    skipped: list[dict[str, str]] = []
    _, tasks, _ = load_suite("quick")
    task_by_id = {task.id: task for task in tasks}
    settings = RunSettings(
        backend="codex-sdk", effort="low", timeout_s=timeout_s, workdir=output_dir
    )

    with runner_factory(settings) as runner:
        for stage in manifest["stages"]:
            if stage["stage_id"] in completed:
                continue
            target = stage.get("target_model")
            if stage["model"] in blocked or target in blocked:
                skipped.append({"stage_id": stage["stage_id"], "reason": "model_unavailable"})
                continue
            if resume and stage["conversation_id"] in conversations:
                skipped.append(
                    {"stage_id": stage["stage_id"], "reason": "conversation_not_resumable"}
                )
                continue
            spec = TrialSpec(
                model=stage["model"],
                task=task_by_id[stage["task_id"]],
                repetition=stage["repetition"],
                warmup=stage["warmup"],
                sequence_index=stage["sequence_index"],
                nonce=stage["nonce"],
                reasoning_effort=stage["effort"],
                conversation_id=stage["conversation_id"],
                study_id=manifest["study_id"],
                study_phase=stage["phase"],
                stage_id=stage["stage_id"],
                previous_model_requested=stage["previous_model_requested"],
                previous_reasoning_effort=stage["previous_reasoning_effort"],
                transition_type=stage["transition_type"],
                return_to_prior_condition=stage["return_to_prior_condition"],
            )
            if not quiet:
                print(
                    f"[{len(records) + 1:>2}/{study_call_count(manifest)}] "
                    f"{stage['phase']} model={stage['model']} "
                    f"effort={stage['effort']} task={stage['task_id']}",
                    flush=True,
                )
            record = runner.run_trial(
                benchmark_id=manifest["study_id"], spec=spec, prompt=spec.task.prompt
            )
            append_record(journal_path, record)
            records.append(record)
            completed.add(record.stage_id)
            if not record.success and record.model_requested not in model_success:
                blocked.add(record.model_requested)
            elif record.success:
                model_success.add(record.model_requested)
    return StudyExecutionResult(len(records), skipped)


def stable_study_rows(records: list[RunRecord]) -> list[dict[str, Any]]:
    stable = [r for r in records if r.study_phase == "stable_baseline"]
    rows: list[dict[str, Any]] = []
    conditions = sorted({(r.model_requested, r.reasoning_effort, r.task_id) for r in stable})
    for model, effort, task_id in conditions:
        group = [
            r
            for r in stable
            if (r.model_requested, r.reasoning_effort, r.task_id) == (model, effort, task_id)
        ]
        summary = aggregate_records(group, by_task=True)
        if summary:
            summary[0]["reasoning_effort"] = effort
            rows.append(summary[0])
    return rows


def transition_rows(records: list[RunRecord]) -> list[dict[str, Any]]:
    return [
        {
            "stage_id": r.stage_id,
            "phase": r.study_phase,
            "conversation_id": r.conversation_id,
            "turn_index": r.conversation_turn_index,
            "from_model": r.previous_model_requested,
            "to_model": r.model_requested,
            "from_effort": r.previous_reasoning_effort,
            "to_effort": r.reasoning_effort,
            "transition_type": r.transition_type,
            "return_to_prior_condition": r.return_to_prior_condition,
            "success": r.success,
            "first_text_ms": r.first_text_ms,
            "e2e_ms": r.e2e_ms,
            "input_tokens": r.input_tokens,
            "cached_input_tokens": r.cached_input_tokens,
            "cache_read_ratio": (
                r.cached_input_tokens / r.input_tokens
                if r.cached_input_tokens is not None and r.input_tokens
                else None
            ),
            "output_tokens": r.output_tokens,
            "reasoning_tokens": r.reasoning_tokens,
            "reported_nonreasoning_output_tps": r.reported_nonreasoning_output_tps,
        }
        for r in records
        if r.study_phase in {"model_switch", "effort_switch"}
    ]


def write_study_reports(
    output_dir: Path,
    manifest: dict[str, Any],
    records: list[RunRecord],
    skipped: list[dict[str, str]],
) -> dict[str, Path]:
    stable = stable_study_rows(records)
    transitions = transition_rows(records)
    paths = {
        "stable_json": output_dir / "stable.json",
        "stable_csv": output_dir / "stable.csv",
        "transitions_json": output_dir / "transitions.json",
        "transitions_csv": output_dir / "transitions.csv",
        "metadata_json": output_dir / "metadata.json",
        "report_md": output_dir / "report.md",
    }
    paths["stable_json"].write_text(json_dumps(stable, pretty=True) + "\n", encoding="utf-8")
    paths["transitions_json"].write_text(
        json_dumps(transitions, pretty=True) + "\n", encoding="utf-8"
    )
    _write_rows(paths["stable_csv"], stable)
    _write_rows(paths["transitions_csv"], transitions)
    metadata = {
        "study_id": manifest["study_id"],
        "planned_calls": study_call_count(manifest),
        "attempted_calls": len(records),
        "successful_calls": sum(r.success for r in records),
        "skipped_stages": skipped,
    }
    paths["metadata_json"].write_text(json_dumps(metadata, pretty=True) + "\n", encoding="utf-8")
    paths["report_md"].write_text(
        render_study_markdown(manifest, records, stable, transitions, skipped),
        encoding="utf-8",
    )
    return paths


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render_study_markdown(
    manifest: dict[str, Any],
    records: list[RunRecord],
    stable: list[dict[str, Any]],
    transitions: list[dict[str, Any]],
    skipped: list[dict[str, str]],
) -> str:
    lines = [
        f"# Staged model study: {manifest['study_id']}",
        "",
        "## Catalog availability",
        "",
        "| Model | Role | Attempted | Successful |",
        "|---|---:|---:|---:|",
    ]
    probes = set(manifest["probe_only"])
    for model in manifest["models"]:
        rows = [r for r in records if r.model_requested == model]
        lines.append(
            f"| {model} | {'probe-only' if model in probes else 'measured'} | "
            f"{len(rows)} | {sum(r.success for r in rows)} |"
        )
    lines += ["", "## Stable PONG latency", ""]
    lines += _stable_table([r for r in stable if r["task_id"] == "pong"], "first_text_p50")
    lines += [
        "",
        "## Stable sequence throughput",
        "",
        "Estimated reported non-reasoning tok/s uses "
        "`(output_tokens - reasoning_tokens - 1) / text_stream_span_s`.",
        "",
    ]
    lines += _stable_table(
        [r for r in stable if r["task_id"] == "sequence-150"],
        "nonreasoning_tps_p50",
    )
    lines += [
        "",
        "## Cache coverage",
        "",
        "Cache read coverage and cache write coverage preserve unknown values; "
        "missing telemetry is not zero.",
        "",
        "## Same-chat model switches",
        "",
    ]
    lines += _transition_table([r for r in transitions if r["phase"] == "model_switch"])
    lines += ["", "## Same-chat reasoning-effort switches", ""]
    lines += _transition_table([r for r in transitions if r["phase"] == "effort_switch"])
    lines += [
        "",
        "## Methodology and caveats",
        "",
        "Requested/unverified model identity is shown when the SDK does not report "
        "an effective model.",
        "Transition probes are descriptive (`n=1`), not causal. Stream callbacks "
        "may batch tokens, model tokenizers can differ, and cache changes are observational.",
        f"Skipped stages: {len(skipped)}.",
        "",
    ]
    return "\n".join(lines)


def _stable_table(rows: list[dict[str, Any]], metric: str) -> list[str]:
    result = [
        "| Model | Success | Metric p50 | Chars/s p50 | Read n | Write n |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        value = row.get(metric)
        result.append(
            f"| {row['model']} | {row['successes']}/{row['samples']} | "
            f"{value:.2f} | {row.get('visible_chars_per_s_p50') or 0:.2f} | "
            f"{row['cache_read_n']} | {row['cache_write_n']} |"
            if value is not None
            else f"| {row['model']} | {row['successes']}/{row['samples']} | n/a | n/a | "
            f"{row['cache_read_n']} | {row['cache_write_n']} |"
        )
    return result


def _transition_table(rows: list[dict[str, Any]]) -> list[str]:
    result = [
        "| From | To | Change | Success | Cache read | First text ms | E2E ms |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        result.append(
            f"| {row['from_model'] or 'start'} / {row['from_effort'] or '-'} | "
            f"{row['to_model']} / {row['to_effort']} | {row['transition_type']} | "
            f"{row['success']} | {_fmt(row['cache_read_ratio'])} | "
            f"{_fmt(row['first_text_ms'])} | {_fmt(row['e2e_ms'])} |"
        )
    return result


def _fmt(value: Any) -> str:
    return "n/a" if value is None else f"{value:.2f}"
