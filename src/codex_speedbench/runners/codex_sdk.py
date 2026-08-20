from __future__ import annotations

import queue
import threading
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter
from typing import Any

from ..helpers import extract_usage, first_path, get_path, to_plain, utc_now_iso
from ..models import RunRecord, RunSettings, TrialSpec
from .base import BenchmarkRunner, elapsed_ms

_STREAM_SENTINEL = object()


class _StreamFailure:
    def __init__(self, error: BaseException) -> None:
        self.error = error


class CodexSdkRunner(BenchmarkRunner):
    """Warm, persistent Codex app-server benchmark using existing Codex auth."""

    backend_name = "codex-sdk"

    def __init__(self, settings: RunSettings) -> None:
        super().__init__(settings)
        self._codex: Any = None
        self._Codex: Any = None
        self._Sandbox: Any = None
        self._ReasoningEffort: Any = None
        self._threads: dict[str, Any] = {}
        self._thread_turn_counts: dict[str, int] = {}
        self._sdk_version = _package_version("openai-codex")

    def __enter__(self) -> CodexSdkRunner:
        try:
            from openai_codex import Codex, Sandbox
            from openai_codex.types import ReasoningEffort
        except ImportError as exc:
            raise RuntimeError(
                "The codex-sdk backend requires `pip install openai-codex` "
                "or `pip install -e '.[codex]'`."
            ) from exc

        self._Codex = Codex
        self._Sandbox = Sandbox
        self._ReasoningEffort = ReasoningEffort
        self._start_codex()
        return self

    def close(self) -> None:
        self._threads.clear()
        self._thread_turn_counts.clear()
        codex = self._codex
        self._codex = None
        if codex is not None:
            codex.__exit__(None, None, None)

    def list_models(self) -> list[dict[str, Any]]:
        self._require_started()
        response = self._codex.models()
        rows: list[dict[str, Any]] = []
        for model in response.data:
            plain = to_plain(model)
            efforts = first_path(
                plain,
                ["supported_reasoning_efforts", "supportedReasoningEfforts"],
                [],
            )
            normalized_efforts: list[str] = []
            for effort in efforts or []:
                value = first_path(
                    effort,
                    ["reasoning_effort", "reasoningEffort", "value"],
                    effort if isinstance(effort, str) else None,
                )
                if value is not None:
                    normalized_efforts.append(str(value))
            rows.append(
                {
                    "id": str(first_path(plain, ["id", "model"], "")),
                    "model": str(first_path(plain, ["model", "id"], "")),
                    "display_name": first_path(plain, ["display_name", "displayName"]),
                    "description": get_path(plain, "description"),
                    "hidden": bool(get_path(plain, "hidden", False)),
                    "default_reasoning_effort": first_path(
                        plain,
                        ["default_reasoning_effort", "defaultReasoningEffort"],
                    ),
                    "supported_reasoning_efforts": normalized_efforts,
                }
            )
        return rows

    def run_trial(
        self,
        *,
        benchmark_id: str,
        spec: TrialSpec,
        prompt: str,
    ) -> RunRecord:
        self._require_started()
        self._active_spec = spec
        effort = (
            spec.reasoning_effort if spec.reasoning_effort is not None else self.settings.effort
        )
        reuse_thread = self.settings.thread_mode == "continued" or spec.conversation_id is not None
        thread_key = spec.conversation_id or spec.model
        record = RunRecord(
            benchmark_id=benchmark_id,
            backend=self.backend_name,
            model_requested=spec.model,
            service_tier_requested=self.settings.service_tier,
            reasoning_effort=effort,
            verbosity=self.settings.verbosity,
            task_id=spec.task.id,
            task_name=spec.task.name,
            repetition=spec.repetition,
            sequence_index=spec.sequence_index,
            warmup=spec.warmup,
            cache_mode=self.settings.cache_mode,
            thread_mode="continued" if spec.conversation_id else self.settings.thread_mode,
            started_at_utc=utc_now_iso(),
            study_id=spec.study_id,
            study_phase=spec.study_phase,
            stage_id=spec.stage_id,
            conversation_id=spec.conversation_id,
            previous_model_requested=spec.previous_model_requested,
            previous_reasoning_effort=spec.previous_reasoning_effort,
            transition_type=spec.transition_type,
            return_to_prior_condition=spec.return_to_prior_condition,
            startup_ms=self.runner_startup_ms,
            sdk_version=self._sdk_version,
            ttft_method="codex_agent_first_text_proxy",
        )

        output_deltas: list[str] = []
        completed_messages: list[str] = []
        text_chunk_times: list[float] = []
        latest_turn_usage: Any = None
        raw_response_usages: list[dict[str, Any]] = []
        completion_payload: Any = None
        hard_error = False
        timed_out = False
        output = ""
        started = perf_counter()

        try:
            config: dict[str, Any] = {}
            if effort:
                config["model_reasoning_effort"] = effort
            if self.settings.verbosity:
                config["model_verbosity"] = self.settings.verbosity

            thread = self._threads.get(thread_key) if reuse_thread else None
            record.thread_reused = thread is not None
            if thread is None:
                thread = self._codex.thread_start(
                    model=spec.model,
                    cwd=str(self.settings.workdir),
                    ephemeral=True,
                    sandbox=self._Sandbox.read_only,
                    config=config or None,
                    service_tier=self.settings.service_tier,
                )
                if reuse_thread:
                    self._threads[thread_key] = thread
            record.conversation_turn_index = self._thread_turn_counts.get(thread_key, 0)
            if reuse_thread:
                self._thread_turn_counts[thread_key] = record.conversation_turn_index + 1

            turn_kwargs: dict[str, Any] = {
                "model": spec.model,
                "sandbox": self._Sandbox.read_only,
            }
            if effort:
                turn_kwargs["effort"] = self._ReasoningEffort(effort)
            if self.settings.service_tier:
                # The SDK exposes service_tier on both thread/start and turn/start.
                # We still treat the requested value as unverified unless Codex
                # reports an effective tier elsewhere.
                turn_kwargs["service_tier"] = self.settings.service_tier

            handle = thread.turn(prompt, **turn_kwargs)
            event_queue: queue.Queue[object] = queue.Queue()
            stream_thread = threading.Thread(
                target=_drain_stream,
                args=(handle, event_queue),
                daemon=True,
            )
            stream_thread.start()
            deadline = started + self.settings.timeout_s

            while True:
                remaining = deadline - perf_counter()
                if remaining <= 0:
                    timed_out = True
                    break
                try:
                    queued = event_queue.get(timeout=min(remaining, 0.25))
                except queue.Empty:
                    if not stream_thread.is_alive():
                        break
                    continue

                if queued is _STREAM_SENTINEL:
                    break
                if isinstance(queued, _StreamFailure):
                    raise queued.error

                now, event = queued  # type: ignore[misc]
                record.event_count += 1
                if record.first_event_ms is None:
                    record.first_event_ms = elapsed_ms(started, now)

                method = str(getattr(event, "method", ""))
                payload = getattr(event, "payload", None)
                plain = to_plain(payload)

                if method == "turn/started":
                    record.turn_started_ms = elapsed_ms(started, now)
                    continue

                if (
                    method
                    in {
                        "item/reasoning/summaryTextDelta",
                        "item/reasoning/textDelta",
                        "item/agentMessage/delta",
                    }
                    and record.first_model_event_ms is None
                ):
                    record.first_model_event_ms = elapsed_ms(started, now)

                if method == "item/agentMessage/delta":
                    delta = first_path(plain, ["delta"], "")
                    if delta:
                        if record.first_text_ms is None:
                            record.first_text_ms = elapsed_ms(started, now)
                        output_deltas.append(str(delta))
                        text_chunk_times.append(now)
                        record.text_chunk_count += 1
                    continue

                if method == "item/completed":
                    item = first_path(plain, ["item.root", "item"], {})
                    item_type = str(first_path(item, ["type"], ""))
                    self._count_item(record, item_type)
                    if _canonical_item_type(item_type) == "agentmessage":
                        text = first_path(item, ["text", "content"], "")
                        if text:
                            if record.first_text_ms is None:
                                record.first_text_ms = elapsed_ms(started, now)
                                record.notes.append(
                                    "first_text_ms used the completed agent-message fallback"
                                )
                            completed_messages.append(str(text))
                    continue

                if method == "thread/tokenUsage/updated":
                    # This event is cumulative at the thread/turn level and is
                    # therefore preferable to a single raw upstream response.
                    latest_turn_usage = plain
                    continue

                if method == "rawResponse/completed":
                    record.upstream_response_count = (record.upstream_response_count or 0) + 1
                    exact_usage = get_path(plain, "usage")
                    if exact_usage:
                        normalized = extract_usage(exact_usage)
                        if normalized:
                            raw_response_usages.append(normalized)
                    continue

                if method == "model/rerouted":
                    record.reroute_count += 1
                    if isinstance(plain, dict):
                        record.reroute_details.append(plain)
                    continue

                if method == "turn/completed":
                    completion_payload = plain
                    record.status = str(first_path(plain, ["turn.status", "status"], "completed"))
                    record.completed = record.status.lower() == "completed"
                    record.model_reported = first_path(
                        plain, ["turn.model", "model", "turn.model_id", "turn.modelId"]
                    )
                    record.service_tier_reported = first_path(
                        plain,
                        ["turn.service_tier", "turn.serviceTier", "service_tier", "serviceTier"],
                    )
                    record.server_duration_ms = _float_or_none(
                        first_path(
                            plain,
                            ["turn.duration_ms", "turn.durationMs", "duration_ms", "durationMs"],
                        )
                    )
                    record.reported_turn_ttft_ms = _float_or_none(
                        first_path(
                            plain,
                            [
                                "turn.time_to_first_token_ms",
                                "turn.timeToFirstTokenMs",
                                "time_to_first_token_ms",
                                "timeToFirstTokenMs",
                            ],
                        )
                    )
                    turn_error = first_path(plain, ["turn.error", "error"])
                    if turn_error:
                        record.error_type = "turn_error"
                        record.error_message = str(
                            first_path(turn_error, ["message"], to_plain(turn_error))
                        )
                        hard_error = not record.completed
                    continue

                if method == "error":
                    # App-server can emit recoverable error notifications. Keep
                    # them as notes; final turn status determines success.
                    record.notes.append(f"nonterminal error event: {plain}")

            if timed_out:
                record.e2e_ms = elapsed_ms(started)
                record.status = "timeout"
                record.error_type = "TimeoutError"
                record.error_message = (
                    f"Codex SDK turn exceeded {self.settings.timeout_s:g} seconds"
                )
                hard_error = True
                try:
                    handle.interrupt()
                except Exception as exc:  # noqa: BLE001 - cleanup is best effort
                    record.notes.append(
                        f"turn interrupt after timeout failed: {type(exc).__name__}: {exc}"
                    )
                stream_thread.join(timeout=2.0)
                if stream_thread.is_alive():
                    record.notes.append(
                        "stream did not stop within 2 seconds after interrupt; "
                        "restarting the persistent Codex app-server"
                    )
                    try:
                        self._restart_codex()
                    except Exception as exc:  # noqa: BLE001 - preserve timeout record
                        record.notes.append(f"Codex restart failed: {type(exc).__name__}: {exc}")
                    stream_thread.join(timeout=2.0)
            else:
                stream_thread.join(timeout=1.0)
                record.e2e_ms = elapsed_ms(started)

            if latest_turn_usage is not None:
                _apply_usage(
                    record,
                    first_path(
                        latest_turn_usage,
                        ["token_usage.last", "tokenUsage.last", "last"],
                        latest_turn_usage,
                    ),
                )
            elif completion_payload is not None:
                completion_usage = extract_usage(completion_payload)
                if completion_usage:
                    _apply_normalized_usage(record, completion_usage)
                elif raw_response_usages:
                    _apply_normalized_usage(
                        record,
                        _sum_normalized_usages(raw_response_usages),
                    )
            elif raw_response_usages:
                _apply_normalized_usage(
                    record,
                    _sum_normalized_usages(raw_response_usages),
                )

            output = completed_messages[-1] if completed_messages else "".join(output_deltas)
            if not timed_out and not record.completed and record.status is None:
                record.status = "stream_ended_without_turn_completed"
                record.error_type = "incomplete_stream"
                record.error_message = "Codex stream ended without turn/completed"
                hard_error = True
        except Exception as exc:  # noqa: BLE001 - benchmark must record failures
            record.e2e_ms = elapsed_ms(started)
            record.status = "exception"
            record.error_type = type(exc).__name__
            record.error_message = str(exc)
            output = completed_messages[-1] if completed_messages else "".join(output_deltas)
            hard_error = True

        return self._finalize(
            record,
            output=output,
            text_chunk_times=text_chunk_times,
            hard_error=hard_error,
        )

    def _start_codex(self) -> None:
        if self._Codex is None:
            raise RuntimeError("Codex SDK class has not been loaded")
        started = perf_counter()
        codex = self._Codex()
        codex.__enter__()
        self._codex = codex
        self.runner_startup_ms = elapsed_ms(started)

    def _restart_codex(self) -> None:
        self.close()
        self._start_codex()

    def _require_started(self) -> None:
        if self._codex is None:
            raise RuntimeError("CodexSdkRunner must be used as a context manager")

    @staticmethod
    def _count_item(record: RunRecord, item_type: str) -> None:
        canonical = _canonical_item_type(item_type)
        if canonical == "commandexecution":
            record.command_count += 1
            record.tool_call_count += 1
        elif canonical == "filechange":
            record.file_change_count += 1
            record.tool_call_count += 1
        elif canonical in {"mcptoolcall", "dynamictoolcall", "collabagenttoolcall"}:
            record.tool_call_count += 1
        elif canonical == "websearch":
            record.web_search_count += 1
            record.tool_call_count += 1


def _drain_stream(handle: Any, output_queue: queue.Queue[object]) -> None:
    try:
        for event in handle.stream():
            output_queue.put((perf_counter(), event))
    except BaseException as exc:  # propagated on the benchmark thread
        output_queue.put(_StreamFailure(exc))
    finally:
        output_queue.put(_STREAM_SENTINEL)


def _canonical_item_type(value: str) -> str:
    return "".join(ch for ch in value.lower() if ch.isalnum())


def _apply_usage(record: RunRecord, value: Any) -> None:
    usage = extract_usage(value)
    if not usage:
        return
    _apply_normalized_usage(record, usage)


def _apply_normalized_usage(record: RunRecord, usage: dict[str, Any]) -> None:
    record.input_tokens = usage.get("input_tokens")
    record.cached_input_tokens = usage.get("cached_input_tokens")
    record.cache_write_input_tokens = usage.get("cache_write_input_tokens")
    record.output_tokens = usage.get("output_tokens")
    record.reasoning_tokens = usage.get("reasoning_tokens")
    record.total_tokens = usage.get("total_tokens")
    record.raw_usage = usage.get("raw")


def _sum_normalized_usages(usages: list[dict[str, Any]]) -> dict[str, Any]:
    fields = (
        "input_tokens",
        "cached_input_tokens",
        "cache_write_input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "total_tokens",
    )
    combined: dict[str, Any] = {
        "raw": {"upstream_responses": [usage.get("raw") for usage in usages]}
    }
    for field in fields:
        values = [usage.get(field) for usage in usages if usage.get(field) is not None]
        combined[field] = sum(int(value) for value in values) if values else None
    if combined["total_tokens"] is None:
        input_tokens = combined.get("input_tokens")
        output_tokens = combined.get("output_tokens")
        if input_tokens is not None or output_tokens is not None:
            combined["total_tokens"] = int(input_tokens or 0) + int(output_tokens or 0)
    return combined


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None
