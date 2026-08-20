from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Backend = Literal["codex-sdk", "codex-cli", "responses"]
CacheMode = Literal["allow", "bust"]
ThreadMode = Literal["fresh", "continued"]


@dataclass(frozen=True, slots=True)
class ValidationRule:
    """Simple output checks that make speed-only wins less misleading."""

    min_chars: int = 1
    max_chars: int | None = None
    regex: str | None = None
    exact: str | None = None
    min_words: int | None = None
    max_words: int | None = None
    min_nonblank_lines: int | None = None
    max_nonblank_lines: int | None = None
    python_syntax: bool = False
    integer_sequence_start: int | None = None
    integer_sequence_end: int | None = None
    integer_sequence_separator: str = " "


@dataclass(frozen=True, slots=True)
class BenchmarkTask:
    id: str
    name: str
    prompt: str
    validation: ValidationRule = field(default_factory=ValidationRule)
    tags: tuple[str, ...] = ()


@dataclass(slots=True)
class RunSettings:
    backend: Backend
    effort: str | None = "low"
    service_tier: str | None = None
    verbosity: str | None = None
    max_output_tokens: int | None = None
    timeout_s: float = 300.0
    workdir: Path = field(default_factory=Path.cwd)
    cache_mode: CacheMode = "allow"
    thread_mode: ThreadMode = "fresh"
    store_output: bool = False
    isolate_codex_config: bool = True
    executable: str = "codex"
    api_base_url: str | None = None

    def __post_init__(self) -> None:
        if self.thread_mode == "continued" and self.backend != "codex-sdk":
            raise ValueError("--thread-mode continued is only supported by codex-sdk")
        if self.backend != "codex-cli":
            self.isolate_codex_config = False


@dataclass(slots=True)
class TrialSpec:
    model: str
    task: BenchmarkTask
    repetition: int
    warmup: bool
    sequence_index: int
    nonce: str
    reasoning_effort: str | None = None
    conversation_id: str | None = None
    study_id: str | None = None
    study_phase: str | None = None
    stage_id: str | None = None
    previous_model_requested: str | None = None
    previous_reasoning_effort: str | None = None
    transition_type: str | None = None
    return_to_prior_condition: bool = False


@dataclass(slots=True)
class RunRecord:
    schema_version: int = 1
    benchmark_id: str = ""
    backend: str = ""
    model_requested: str = ""
    model_reported: str | None = None
    service_tier_requested: str | None = None
    service_tier_reported: str | None = None
    reasoning_effort: str | None = None
    verbosity: str | None = None
    task_id: str = ""
    task_name: str = ""
    repetition: int = 0
    sequence_index: int = 0
    warmup: bool = False
    cache_mode: str = "allow"
    thread_mode: str = "fresh"
    conversation_turn_index: int = 0
    thread_reused: bool = False
    started_at_utc: str = ""
    study_id: str | None = None
    study_phase: str | None = None
    stage_id: str | None = None
    conversation_id: str | None = None
    previous_model_requested: str | None = None
    previous_reasoning_effort: str | None = None
    transition_type: str | None = None
    return_to_prior_condition: bool = False

    success: bool = False
    completed: bool = False
    validated: bool = False
    status: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    exit_code: int | None = None

    # Clock-based measurements from this client process.
    e2e_ms: float | None = None
    startup_ms: float | None = None
    turn_started_ms: float | None = None
    first_event_ms: float | None = None
    first_model_event_ms: float | None = None
    first_text_ms: float | None = None
    server_duration_ms: float | None = None
    reported_turn_ttft_ms: float | None = None
    ttft_method: str | None = None

    # Token and output measurements.
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    cache_write_input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    approximate_visible_tps: float | None = None
    text_stream_span_ms: float | None = None
    reported_nonreasoning_output_tokens: int | None = None
    reported_nonreasoning_output_tps: float | None = None
    throughput_method: str | None = None
    visible_chars_per_s: float | None = None
    stream_chunk_gap_p50_ms: float | None = None
    stream_chunk_gap_p95_ms: float | None = None
    output_chars: int = 0
    output_sha256: str | None = None
    output_text: str | None = None

    # Agent-specific diagnostics.
    event_count: int = 0
    text_chunk_count: int = 0
    command_count: int = 0
    file_change_count: int = 0
    tool_call_count: int = 0
    web_search_count: int = 0
    upstream_response_count: int | None = None
    reroute_count: int = 0
    reroute_details: list[dict[str, Any]] = field(default_factory=list)

    # Validation and implementation metadata.
    validation_message: str | None = None
    sdk_version: str | None = None
    cli_version: str | None = None
    raw_usage: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
