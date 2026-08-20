from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from time import perf_counter
from typing import Any

from ..helpers import extract_usage, first_path, to_plain, utc_now_iso
from ..models import RunRecord, RunSettings, TrialSpec
from .base import BenchmarkRunner, elapsed_ms


class ResponsesRunner(BenchmarkRunner):
    """Direct Responses API streaming benchmark (API-key auth only)."""

    backend_name = "responses"

    def __init__(self, settings: RunSettings) -> None:
        super().__init__(settings)
        self._client: Any = None
        self._sdk_version = _package_version("openai")

    def __enter__(self) -> ResponsesRunner:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The responses backend requires `pip install openai` or `pip install -e '.[api]'`."
            ) from exc

        kwargs: dict[str, Any] = {
            "max_retries": 0,
            "timeout": self.settings.timeout_s,
        }
        if self.settings.api_base_url:
            kwargs["base_url"] = self.settings.api_base_url
        started = perf_counter()
        self._client = OpenAI(**kwargs)
        self.runner_startup_ms = elapsed_ms(started)
        return self

    def close(self) -> None:
        if self._client is not None:
            close = getattr(self._client, "close", None)
            if callable(close):
                close()
            self._client = None

    def list_models(self) -> list[dict[str, Any]]:
        self._require_started()
        response = self._client.models.list()
        return [
            {
                "id": str(getattr(model, "id", "")),
                "created": getattr(model, "created", None),
                "owned_by": getattr(model, "owned_by", None),
            }
            for model in response.data
        ]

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
            startup_ms=self.runner_startup_ms,
            sdk_version=self._sdk_version,
            ttft_method="responses_first_output_text_delta",
        )

        chunks: list[str] = []
        text_chunk_times: list[float] = []
        completed_response: Any = None
        hard_error = False
        started = perf_counter()

        params: dict[str, Any] = {
            "model": spec.model,
            "input": prompt,
            "stream": True,
            "store": False,
            # Disabling event padding improves measurement fidelity on a trusted
            # network. Omit this field in a fork if traffic-size obfuscation is
            # part of the system you intend to benchmark.
            "stream_options": {"include_obfuscation": False},
        }
        if self.settings.max_output_tokens is not None:
            params["max_output_tokens"] = self.settings.max_output_tokens
        if self.settings.effort:
            params["reasoning"] = {"effort": self.settings.effort}
        if self.settings.verbosity:
            params["text"] = {"verbosity": self.settings.verbosity}
        if self.settings.service_tier:
            params["service_tier"] = self.settings.service_tier

        try:
            stream = self._client.responses.create(**params)
            for event in stream:
                now = perf_counter()
                record.event_count += 1
                if record.first_event_ms is None:
                    record.first_event_ms = elapsed_ms(started, now)

                event_type = str(getattr(event, "type", ""))
                if (
                    event_type
                    not in {
                        "response.created",
                        "response.in_progress",
                        "response.queued",
                    }
                    and record.first_model_event_ms is None
                ):
                    record.first_model_event_ms = elapsed_ms(started, now)

                if event_type == "response.output_text.delta":
                    delta = getattr(event, "delta", "") or ""
                    if delta:
                        if record.first_text_ms is None:
                            record.first_text_ms = elapsed_ms(started, now)
                        chunks.append(str(delta))
                        text_chunk_times.append(now)
                        record.text_chunk_count += 1
                    continue

                if event_type == "response.completed":
                    completed_response = getattr(event, "response", None)
                    plain = to_plain(completed_response)
                    record.completed = True
                    record.status = str(first_path(plain, ["status"], "completed"))
                    record.model_reported = first_path(plain, ["model"])
                    record.service_tier_reported = first_path(
                        plain, ["service_tier", "serviceTier"]
                    )
                    _apply_usage(record, first_path(plain, ["usage"], plain))
                    continue

                if event_type in {"response.failed", "response.incomplete", "error"}:
                    plain = to_plain(event)
                    record.status = event_type
                    record.error_type = event_type
                    record.error_message = str(
                        first_path(
                            plain,
                            ["error.message", "response.error.message", "message"],
                            plain,
                        )
                    )
                    hard_error = True

            record.e2e_ms = elapsed_ms(started)
            if completed_response is None and not hard_error:
                record.status = "stream_ended_without_response_completed"
                record.error_type = "incomplete_stream"
                record.error_message = "Responses stream ended without response.completed"
                hard_error = True
        except Exception as exc:  # noqa: BLE001 - failures are benchmark data
            record.e2e_ms = elapsed_ms(started)
            record.status = "exception"
            record.error_type = type(exc).__name__
            record.error_message = str(exc)
            hard_error = True

        return self._finalize(
            record,
            output="".join(chunks),
            text_chunk_times=text_chunk_times,
            hard_error=hard_error,
        )

    def _require_started(self) -> None:
        if self._client is None:
            raise RuntimeError("ResponsesRunner must be used as a context manager")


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


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None
