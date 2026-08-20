from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from time import perf_counter
from typing import Any

from ..helpers import sha256_text, validate_output
from ..models import RunRecord, RunSettings, TrialSpec
from ..stats import percentile


class BenchmarkRunner(ABC):
    backend_name: str

    def __init__(self, settings: RunSettings) -> None:
        self.settings = settings
        self.runner_startup_ms: float | None = None

    def __enter__(self) -> BenchmarkRunner:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        return None

    @abstractmethod
    def list_models(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def run_trial(
        self,
        *,
        benchmark_id: str,
        spec: TrialSpec,
        prompt: str,
    ) -> RunRecord:
        raise NotImplementedError

    def _finalize(
        self,
        record: RunRecord,
        *,
        output: str,
        text_chunk_times: Sequence[float] = (),
        hard_error: bool = False,
    ) -> RunRecord:
        record.output_chars = len(output)
        record.output_sha256 = sha256_text(output)
        if self.settings.store_output:
            record.output_text = output

        valid, message = validate_output(output, spec_rule(record, self._active_spec))
        record.validated = valid
        record.validation_message = message

        stream_span_s = None
        if len(text_chunk_times) >= 2:
            span_s = text_chunk_times[-1] - text_chunk_times[0]
            if span_s > 0:
                stream_span_s = span_s
                record.text_stream_span_ms = span_s * 1000.0

        record.completed = bool(record.completed)
        record.success = record.completed and valid and not hard_error

        if "throughput" in self._active_spec.task.tags:
            generation_s = stream_span_s
            if generation_s is not None and generation_s > 0:
                record.visible_chars_per_s = len(output) / generation_s
                if (
                    record.success
                    and record.output_tokens is not None
                    and record.reasoning_tokens is not None
                    and record.tool_call_count == 0
                    and record.command_count == 0
                    and record.file_change_count == 0
                    and record.web_search_count == 0
                    and record.reroute_count == 0
                    and not (
                        record.backend == "codex-sdk"
                        and record.upstream_response_count is not None
                        and record.upstream_response_count > 1
                    )
                ):
                    nonreasoning = record.output_tokens - record.reasoning_tokens
                    if nonreasoning >= 2:
                        rate = (nonreasoning - 1) / generation_s
                        record.reported_nonreasoning_output_tokens = nonreasoning
                        record.reported_nonreasoning_output_tps = rate
                        record.throughput_method = "reported_nonreasoning_tokens_over_text_span"
                        if record.backend == "responses":
                            record.approximate_visible_tps = rate

        if len(text_chunk_times) >= 2:
            gaps_ms = [
                (later - earlier) * 1000.0
                for earlier, later in zip(text_chunk_times, text_chunk_times[1:], strict=False)
                if later >= earlier
            ]
            record.stream_chunk_gap_p50_ms = percentile(gaps_ms, 50)
            record.stream_chunk_gap_p95_ms = percentile(gaps_ms, 95)

        return record

    @property
    def _active_spec(self) -> TrialSpec:
        spec = getattr(self, "_active_trial_spec", None)
        if spec is None:
            raise RuntimeError("runner has no active trial")
        return spec

    @_active_spec.setter
    def _active_spec(self, spec: TrialSpec) -> None:
        self._active_trial_spec = spec


def spec_rule(record: RunRecord, spec: TrialSpec):
    # `record` is accepted to make accidental task/spec mismatches easier to spot
    # in a debugger without changing the public record schema.
    if record.task_id != spec.task.id:
        raise RuntimeError("run record task does not match active trial")
    return spec.task.validation


def elapsed_ms(start: float, end: float | None = None) -> float:
    return ((perf_counter() if end is None else end) - start) * 1000.0
