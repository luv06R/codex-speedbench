from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import threading
from time import perf_counter
from typing import Any

from ..helpers import extract_usage, first_path, utc_now_iso
from ..models import RunRecord, RunSettings, TrialSpec
from .base import BenchmarkRunner, elapsed_ms

_SENTINEL = object()


class CodexCliRunner(BenchmarkRunner):
    """Cold-process benchmark of the user-visible `codex exec` path."""

    backend_name = "codex-cli"

    def __init__(self, settings: RunSettings) -> None:
        super().__init__(settings)
        self._path: str | None = None
        self._cli_version: str | None = None

    def __enter__(self) -> CodexCliRunner:
        self._path = shutil.which(self.settings.executable)
        if self._path is None:
            raise RuntimeError(
                f"Could not find {self.settings.executable!r} on PATH. Install Codex CLI "
                "or pass --codex-bin /path/to/codex."
            )
        try:
            proc = subprocess.run(
                [self._path, "--version"],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
                timeout=20,
                check=False,
            )
            self._cli_version = proc.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            self._cli_version = None
        return self

    def list_models(self) -> list[dict[str, Any]]:
        self._require_started()
        commands = [
            [self._path, "debug", "models", "--json"],
            [self._path, "debug", "models"],
        ]
        last_error = ""
        for command in commands:
            proc = subprocess.run(
                command,
                text=True,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.settings.timeout_s,
                check=False,
                cwd=self.settings.workdir,
            )
            if proc.returncode != 0:
                last_error = proc.stderr.strip() or proc.stdout.strip()
                continue
            parsed = _parse_model_catalog(proc.stdout)
            if parsed:
                return parsed
        raise RuntimeError(
            "Codex's experimental model-catalog command could not be parsed. "
            "Use `codex-speedbench models --backend codex-sdk` for the supported "
            f"SDK catalog. Last output: {last_error[:500]}"
        )

    def run_trial(
        self,
        *,
        benchmark_id: str,
        spec: TrialSpec,
        prompt: str,
    ) -> RunRecord:
        self._require_started()
        self._active_spec = spec
        record = RunRecord(
            benchmark_id=benchmark_id,
            backend=self.backend_name,
            model_requested=spec.model,
            service_tier_requested=self.settings.service_tier,
            reasoning_effort=self.settings.effort,
            verbosity=self.settings.verbosity,
            task_id=spec.task.id,
            task_name=spec.task.name,
            repetition=spec.repetition,
            sequence_index=spec.sequence_index,
            warmup=spec.warmup,
            cache_mode=self.settings.cache_mode,
            started_at_utc=utc_now_iso(),
            cli_version=self._cli_version,
            ttft_method="unavailable_cli_jsonl_no_text_deltas",
        )

        command = self._build_command(spec.model, prompt)
        stdout_queue: queue.Queue[object] = queue.Queue()
        stderr_lines: list[str] = []
        completed_messages: list[str] = []
        hard_error = False
        timed_out = False
        started = perf_counter()

        try:
            proc = subprocess.Popen(
                command,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=self.settings.workdir,
                env=os.environ.copy(),
            )
        except Exception as exc:  # noqa: BLE001
            record.e2e_ms = elapsed_ms(started)
            record.status = "spawn_exception"
            record.error_type = type(exc).__name__
            record.error_message = str(exc)
            return self._finalize(record, output="", hard_error=True)

        stdout_thread = threading.Thread(
            target=_drain_stdout,
            args=(proc.stdout, stdout_queue),
            daemon=True,
        )
        stderr_thread = threading.Thread(
            target=_drain_stderr,
            args=(proc.stderr, stderr_lines),
            daemon=True,
        )
        stdout_thread.start()
        stderr_thread.start()

        deadline = started + self.settings.timeout_s
        try:
            while True:
                remaining = deadline - perf_counter()
                if remaining <= 0:
                    timed_out = True
                    proc.kill()
                    break
                try:
                    queued = stdout_queue.get(timeout=min(remaining, 0.25))
                except queue.Empty:
                    if proc.poll() is not None and not stdout_thread.is_alive():
                        break
                    continue
                if queued is _SENTINEL:
                    break

                timestamp, line = queued  # type: ignore[misc]
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    record.notes.append(f"non-JSON stdout line: {line.rstrip()[:500]}")
                    continue

                record.event_count += 1
                if record.first_event_ms is None:
                    record.first_event_ms = elapsed_ms(started, timestamp)
                    # For a cold CLI run this includes process startup, auth/model
                    # catalog work, and time until the first JSONL record.
                    record.startup_ms = record.first_event_ms

                event_type = str(event.get("type", ""))
                if event_type == "turn.started":
                    record.turn_started_ms = elapsed_ms(started, timestamp)
                    continue

                if event_type.startswith("item.") and record.first_model_event_ms is None:
                    item = event.get("item") or {}
                    item_type = _canonical_item_type(str(item.get("type", "")))
                    if item_type in {"reasoning", "agentmessage"}:
                        record.first_model_event_ms = elapsed_ms(started, timestamp)

                if event_type == "item.completed":
                    item = event.get("item") or {}
                    item_type = _canonical_item_type(str(item.get("type", "")))
                    self._count_item(record, item_type)
                    if item_type == "agentmessage":
                        text = item.get("text") or item.get("content") or ""
                        if text:
                            completed_messages.append(str(text))
                            record.text_chunk_count += 1
                    continue

                if event_type == "turn.completed":
                    record.completed = True
                    record.status = "completed"
                    _apply_usage(record, event.get("usage") or event)
                    record.model_reported = first_path(
                        event, ["model", "turn.model", "model_id", "modelId"]
                    )
                    record.service_tier_reported = first_path(
                        event,
                        [
                            "service_tier",
                            "serviceTier",
                            "turn.service_tier",
                            "turn.serviceTier",
                        ],
                    )
                    record.server_duration_ms = _float_or_none(
                        first_path(
                            event,
                            ["duration_ms", "durationMs", "turn.duration_ms", "turn.durationMs"],
                        )
                    )
                    record.reported_turn_ttft_ms = _float_or_none(
                        first_path(
                            event,
                            [
                                "time_to_first_token_ms",
                                "timeToFirstTokenMs",
                                "turn.time_to_first_token_ms",
                                "turn.timeToFirstTokenMs",
                            ],
                        )
                    )
                    continue

                if event_type == "turn.failed":
                    record.status = "failed"
                    record.error_type = "turn_failed"
                    record.error_message = str(
                        first_path(event, ["error.message", "message", "error"], event)
                    )
                    hard_error = True
                    continue

                if event_type == "error":
                    # A JSONL error can be recoverable; retain it without failing a
                    # later successful turn.completed event.
                    record.notes.append(f"error event: {event}")

            try:
                remaining = max(0.0, deadline - perf_counter())
                record.exit_code = proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                timed_out = True
                proc.kill()
                record.exit_code = proc.wait(timeout=10)
        finally:
            stdout_thread.join(timeout=1)
            stderr_thread.join(timeout=1)
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()
            record.e2e_ms = elapsed_ms(started)

        if timed_out:
            record.status = "timeout"
            record.error_type = "TimeoutError"
            record.error_message = f"codex exec exceeded {self.settings.timeout_s:g} seconds"
            hard_error = True
        elif record.exit_code not in (0, None):
            record.status = record.status or "nonzero_exit"
            record.error_type = record.error_type or "CodexCliError"
            record.error_message = record.error_message or _tail(stderr_lines, 4000)
            hard_error = True
        elif not record.completed:
            record.status = record.status or "stream_ended_without_turn_completed"
            record.error_type = record.error_type or "incomplete_stream"
            record.error_message = record.error_message or _tail(stderr_lines, 4000)
            hard_error = True

        if stderr_lines:
            record.notes.append("stderr tail: " + _tail(stderr_lines, 1500))

        output = completed_messages[-1] if completed_messages else ""
        return self._finalize(record, output=output, hard_error=hard_error)

    def _build_command(self, model: str, prompt: str) -> list[str]:
        assert self._path is not None
        command = [
            self._path,
            "exec",
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--model",
            model,
        ]
        if self.settings.isolate_codex_config:
            command.extend(["--ignore-user-config", "--ignore-rules"])
        if self.settings.effort:
            command.extend(["-c", f'model_reasoning_effort="{_escape_toml(self.settings.effort)}"'])
        if self.settings.verbosity:
            command.extend(["-c", f'model_verbosity="{_escape_toml(self.settings.verbosity)}"'])
        if self.settings.service_tier:
            command.extend(["-c", f'service_tier="{_escape_toml(self.settings.service_tier)}"'])
        command.append(prompt)
        return command

    def _require_started(self) -> None:
        if self._path is None:
            raise RuntimeError("CodexCliRunner must be used as a context manager")

    @staticmethod
    def _count_item(record: RunRecord, item_type: str) -> None:
        if item_type == "commandexecution":
            record.command_count += 1
            record.tool_call_count += 1
        elif item_type == "filechange":
            record.file_change_count += 1
            record.tool_call_count += 1
        elif item_type in {"mcptoolcall", "dynamictoolcall", "collabagenttoolcall"}:
            record.tool_call_count += 1
        elif item_type == "websearch":
            record.web_search_count += 1
            record.tool_call_count += 1


def _drain_stdout(stream: Any, output_queue: queue.Queue[object]) -> None:
    try:
        if stream is not None:
            for line in stream:
                output_queue.put((perf_counter(), line))
    finally:
        output_queue.put(_SENTINEL)


def _drain_stderr(stream: Any, lines: list[str]) -> None:
    if stream is None:
        return
    for line in stream:
        lines.append(line.rstrip("\n"))
        if len(lines) > 1000:
            del lines[:200]


def _tail(lines: list[str], max_chars: int) -> str:
    return "\n".join(lines)[-max_chars:]


def _canonical_item_type(value: str) -> str:
    return "".join(ch for ch in value.lower() if ch.isalnum())


def _escape_toml(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _apply_usage(record: RunRecord, value: Any) -> None:
    usage = extract_usage(value)
    if not usage:
        return
    record.input_tokens = usage.get("input_tokens")
    record.cached_input_tokens = usage.get("cached_input_tokens")
    record.cache_write_input_tokens = usage.get("cache_write_input_tokens")
    record.output_tokens = usage.get("output_tokens")
    record.reasoning_tokens = usage.get("reasoning_tokens")
    record.total_tokens = usage.get("total_tokens")
    record.raw_usage = usage.get("raw")


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _parse_model_catalog(text: str) -> list[dict[str, Any]]:
    text = text.strip()
    if not text:
        return []
    candidates: list[Any] = []
    try:
        candidates.append(json.loads(text))
    except json.JSONDecodeError:
        for line in text.splitlines():
            try:
                candidates.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        data = candidate.get("data", candidate) if isinstance(candidate, dict) else candidate
        if isinstance(data, dict):
            data = data.get("models", [])
        if not isinstance(data, list):
            continue
        for item in data:
            if isinstance(item, str):
                rows.append({"id": item, "model": item})
            elif isinstance(item, dict):
                model_id = first_path(item, ["id", "model", "slug"])
                if model_id:
                    row = dict(item)
                    row.setdefault("id", model_id)
                    row.setdefault("model", first_path(item, ["model", "id", "slug"], model_id))
                    rows.append(row)
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        unique[str(row["id"])] = row
    return list(unique.values())
