from __future__ import annotations

import json
import re
from importlib.resources import files
from pathlib import Path
from typing import Any

from .helpers import task_from_dict
from .models import BenchmarkTask


class SuiteError(ValueError):
    pass


def built_in_suites() -> list[str]:
    root = files("codex_speedbench").joinpath("suites")
    return sorted(
        item.name.removesuffix(".json") for item in root.iterdir() if item.name.endswith(".json")
    )


def load_suite(name_or_path: str) -> tuple[str, list[BenchmarkTask], dict[str, Any]]:
    path = Path(name_or_path).expanduser()
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        source = str(path.resolve())
    else:
        resource_name = name_or_path if name_or_path.endswith(".json") else f"{name_or_path}.json"
        resource = files("codex_speedbench").joinpath("suites", resource_name)
        if not resource.is_file():
            choices = ", ".join(built_in_suites())
            raise SuiteError(
                f"Unknown suite {name_or_path!r}. Built-ins: {choices}; or pass a JSON file path."
            )
        raw = json.loads(resource.read_text(encoding="utf-8"))
        source = f"built-in:{resource_name}"

    if not isinstance(raw, dict):
        raise SuiteError("suite root must be a JSON object")
    tasks_raw = raw.get("tasks")
    if not isinstance(tasks_raw, list) or not tasks_raw:
        raise SuiteError("suite must contain a non-empty `tasks` array")
    tasks: list[BenchmarkTask] = []
    for index, task_raw in enumerate(tasks_raw):
        if not isinstance(task_raw, dict):
            raise SuiteError(f"suite task at index {index} must be a JSON object")
        try:
            tasks.append(task_from_dict(task_raw))
        except (KeyError, TypeError, ValueError) as exc:
            raise SuiteError(f"suite task at index {index} is invalid: {exc}") from exc
    ids = [task.id for task in tasks]
    if len(ids) != len(set(ids)):
        raise SuiteError("task IDs must be unique")
    for task in tasks:
        if not task.id.strip() or not task.prompt.strip():
            raise SuiteError("task id and prompt must be non-empty")
        _validate_task(task)

    name = str(raw.get("name") or Path(name_or_path).stem)
    metadata = {
        "name": name,
        "description": raw.get("description"),
        "source": source,
        "task_count": len(tasks),
        "tasks": [
            {
                "id": task.id,
                "name": task.name,
                "tags": list(task.tags),
                "prompt_chars": len(task.prompt),
            }
            for task in tasks
        ],
    }
    return name, tasks, metadata


def _validate_task(task: BenchmarkTask) -> None:
    rule = task.validation
    _validate_range(task.id, "characters", rule.min_chars, rule.max_chars)
    _validate_range(task.id, "words", rule.min_words, rule.max_words)
    _validate_range(
        task.id,
        "nonblank lines",
        rule.min_nonblank_lines,
        rule.max_nonblank_lines,
    )

    if rule.regex is not None:
        try:
            re.compile(rule.regex)
        except re.error as exc:
            raise SuiteError(f"task {task.id!r} has invalid validation regex: {exc}") from exc

    has_sequence_start = rule.integer_sequence_start is not None
    has_sequence_end = rule.integer_sequence_end is not None
    if has_sequence_start != has_sequence_end:
        raise SuiteError(f"task {task.id!r} integer_sequence requires both start and end")
    if (
        rule.integer_sequence_start is not None
        and rule.integer_sequence_end is not None
        and rule.integer_sequence_end < rule.integer_sequence_start
    ):
        raise SuiteError(f"task {task.id!r} integer_sequence end is before start")


def _validate_range(
    task_id: str,
    label: str,
    minimum: int | None,
    maximum: int | None,
) -> None:
    if minimum is not None and minimum < 0:
        raise SuiteError(f"task {task_id!r} minimum {label} cannot be negative")
    if maximum is not None and maximum < 0:
        raise SuiteError(f"task {task_id!r} maximum {label} cannot be negative")
    if minimum is not None and maximum is not None and maximum < minimum:
        raise SuiteError(f"task {task_id!r} maximum {label} is smaller than its minimum")
