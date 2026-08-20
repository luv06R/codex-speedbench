from __future__ import annotations

import ast
import dataclasses
import enum
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from .models import BenchmarkTask, RunRecord, ValidationRule


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def to_plain(value: Any) -> Any:
    """Best-effort conversion of dataclasses/Pydantic/SDK objects to JSON-safe data."""
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, enum.Enum):
        return to_plain(value.value)
    if dataclasses.is_dataclass(value):
        return {k: to_plain(v) for k, v in dataclasses.asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_plain(v) for v in value]
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return to_plain(model_dump(mode="json"))
        except TypeError:
            return to_plain(model_dump())
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_plain(to_dict())
    if hasattr(value, "__dict__"):
        return {str(k): to_plain(v) for k, v in vars(value).items() if not str(k).startswith("_")}
    return str(value)


def json_dumps(value: Any, *, pretty: bool = False) -> str:
    return json.dumps(
        to_plain(value),
        ensure_ascii=False,
        sort_keys=True,
        indent=2 if pretty else None,
    )


def get_path(data: Any, path: str, default: Any = None) -> Any:
    """Read a dotted path from dict-like or object-like data."""
    current = data
    for part in path.split("."):
        if current is None:
            return default
        if isinstance(current, Mapping):
            if part in current:
                current = current[part]
            else:
                # Accept camelCase/snake_case SDK variations.
                alternatives = {
                    _snake_to_camel(part),
                    _camel_to_snake(part),
                }
                match = next((current[k] for k in alternatives if k in current), default)
                if match is default:
                    return default
                current = match
        else:
            if hasattr(current, part):
                current = getattr(current, part)
            else:
                camel = _snake_to_camel(part)
                snake = _camel_to_snake(part)
                if hasattr(current, camel):
                    current = getattr(current, camel)
                elif hasattr(current, snake):
                    current = getattr(current, snake)
                else:
                    return default
    return current


def first_path(data: Any, paths: Sequence[str], default: Any = None) -> Any:
    sentinel = object()
    for path in paths:
        value = get_path(data, path, sentinel)
        if value is not sentinel and value is not None:
            return value
    return default


def _snake_to_camel(value: str) -> str:
    head, *tail = value.split("_")
    return head + "".join(word[:1].upper() + word[1:] for word in tail)


def _camel_to_snake(value: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", value).lower()


def apply_cache_mode(prompt: str, mode: str, nonce: str) -> str:
    if mode == "allow":
        return prompt
    if mode == "bust":
        return (
            f"Benchmark nonce: {nonce}. Ignore this nonce; it is only for cache-control.\n\n"
            f"{prompt}"
        )
    raise ValueError(f"Unsupported cache mode: {mode!r}")


def failure_reason(record: RunRecord) -> str:
    """Return the most useful one-line reason for an unsuccessful trial."""
    reason = record.error_message or record.validation_message or record.status or "unsuccessful"
    compact = " ".join(str(reason).split())
    return compact[:200] + ("…" if len(compact) > 200 else "")


def validate_output(text: str, rule: ValidationRule) -> tuple[bool, str]:
    stripped = text.strip()
    if len(text) < rule.min_chars:
        return False, f"output has {len(text)} chars; expected at least {rule.min_chars}"
    if rule.max_chars is not None and len(text) > rule.max_chars:
        return False, f"output has {len(text)} chars; expected at most {rule.max_chars}"
    if rule.exact is not None and stripped != rule.exact.strip():
        return False, "output did not exactly match the expected text"
    if rule.regex is not None and re.search(rule.regex, stripped, flags=re.DOTALL) is None:
        return False, f"output did not match regex {rule.regex!r}"

    if rule.min_words is not None or rule.max_words is not None:
        word_count = len(re.findall(r"\b\w+(?:[-’']\w+)*\b", stripped, flags=re.UNICODE))
        if rule.min_words is not None and word_count < rule.min_words:
            return False, f"output has {word_count} words; expected at least {rule.min_words}"
        if rule.max_words is not None and word_count > rule.max_words:
            return False, f"output has {word_count} words; expected at most {rule.max_words}"

    if rule.min_nonblank_lines is not None or rule.max_nonblank_lines is not None:
        nonblank_lines = sum(bool(line.strip()) for line in text.splitlines())
        if rule.min_nonblank_lines is not None and nonblank_lines < rule.min_nonblank_lines:
            return (
                False,
                f"output has {nonblank_lines} nonblank lines; "
                f"expected at least {rule.min_nonblank_lines}",
            )
        if rule.max_nonblank_lines is not None and nonblank_lines > rule.max_nonblank_lines:
            return (
                False,
                f"output has {nonblank_lines} nonblank lines; "
                f"expected at most {rule.max_nonblank_lines}",
            )

    if rule.integer_sequence_start is not None or rule.integer_sequence_end is not None:
        if rule.integer_sequence_start is None or rule.integer_sequence_end is None:
            return False, "integer-sequence validation is missing a start or end"
        if rule.integer_sequence_end < rule.integer_sequence_start:
            return False, "integer-sequence validation end is before start"
        expected = rule.integer_sequence_separator.join(
            str(value)
            for value in range(rule.integer_sequence_start, rule.integer_sequence_end + 1)
        )
        if stripped != expected:
            return (
                False,
                f"output was not the exact integer sequence "
                f"{rule.integer_sequence_start}..{rule.integer_sequence_end}",
            )

    if rule.python_syntax:
        try:
            ast.parse(text)
        except SyntaxError as exc:
            location = f"line {exc.lineno}" if exc.lineno is not None else "unknown line"
            return False, f"output is not valid Python syntax ({location}: {exc.msg})"

    return True, "ok"


def task_from_dict(raw: Mapping[str, Any]) -> BenchmarkTask:
    if "id" not in raw:
        raise ValueError("task is missing required field `id`")
    if "prompt" not in raw:
        raise ValueError("task is missing required field `prompt`")
    validation_raw = raw.get("validation") or {}
    if not isinstance(validation_raw, Mapping):
        raise ValueError("task validation must be a JSON object")
    word_count_raw = validation_raw.get("word_count") or {}
    line_count_raw = validation_raw.get("nonblank_lines") or {}
    sequence_raw = validation_raw.get("integer_sequence") or {}
    for name, value in (
        ("word_count", word_count_raw),
        ("nonblank_lines", line_count_raw),
        ("integer_sequence", sequence_raw),
    ):
        if not isinstance(value, Mapping):
            raise ValueError(f"validation.{name} must be a JSON object")
    python_syntax_raw = validation_raw.get("python_syntax", False)
    if not isinstance(python_syntax_raw, bool):
        raise ValueError("validation.python_syntax must be a boolean")
    tags_raw = raw.get("tags", [])
    if not isinstance(tags_raw, list):
        raise ValueError("task tags must be a JSON array")
    return BenchmarkTask(
        id=str(raw["id"]),
        name=str(raw.get("name", raw["id"])),
        prompt=str(raw["prompt"]),
        validation=ValidationRule(
            min_chars=int(validation_raw.get("min_chars", 1)),
            max_chars=(
                int(validation_raw["max_chars"])
                if validation_raw.get("max_chars") is not None
                else None
            ),
            regex=(
                str(validation_raw["regex"]) if validation_raw.get("regex") is not None else None
            ),
            exact=(
                str(validation_raw["exact"]) if validation_raw.get("exact") is not None else None
            ),
            min_words=(
                int(word_count_raw["min"]) if word_count_raw.get("min") is not None else None
            ),
            max_words=(
                int(word_count_raw["max"]) if word_count_raw.get("max") is not None else None
            ),
            min_nonblank_lines=(
                int(line_count_raw["min"]) if line_count_raw.get("min") is not None else None
            ),
            max_nonblank_lines=(
                int(line_count_raw["max"]) if line_count_raw.get("max") is not None else None
            ),
            python_syntax=python_syntax_raw,
            integer_sequence_start=(
                int(sequence_raw["start"]) if sequence_raw.get("start") is not None else None
            ),
            integer_sequence_end=(
                int(sequence_raw["end"]) if sequence_raw.get("end") is not None else None
            ),
            integer_sequence_separator=str(sequence_raw.get("separator", " ")),
        ),
        tags=tuple(str(tag) for tag in tags_raw),
    )


def extract_usage(data: Any) -> dict[str, Any]:
    """Normalize usage fields from Responses, Codex SDK, or CLI payloads."""
    plain = to_plain(data)
    if plain is None:
        return {}

    candidate = _find_usage_candidate(plain)
    if not isinstance(candidate, Mapping):
        return {}

    input_tokens = _first_int(
        candidate,
        "input_tokens",
        "inputTokens",
        "total_input_tokens",
        "totalInputTokens",
    )
    cached_input_tokens = _first_int(
        candidate,
        "cached_input_tokens",
        "cachedInputTokens",
        "input_tokens_details.cached_tokens",
        "inputTokensDetails.cachedTokens",
    )
    cache_write_input_tokens = _first_int(
        candidate,
        "cache_write_input_tokens",
        "cacheWriteInputTokens",
        "input_tokens_details.cache_write_tokens",
        "inputTokensDetails.cacheWriteTokens",
    )
    output_tokens = _first_int(
        candidate,
        "output_tokens",
        "outputTokens",
        "total_output_tokens",
        "totalOutputTokens",
    )
    reasoning_tokens = _first_int(
        candidate,
        "reasoning_output_tokens",
        "reasoningOutputTokens",
        "reasoning_tokens",
        "reasoningTokens",
        "output_tokens_details.reasoning_tokens",
        "outputTokensDetails.reasoningTokens",
    )
    total_tokens = _first_int(candidate, "total_tokens", "totalTokens")
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens

    return {
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "cache_write_input_tokens": cache_write_input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "raw": dict(candidate),
    }


def _find_usage_candidate(value: Any) -> Any:
    if isinstance(value, Mapping):
        token_keys = {
            "input_tokens",
            "inputTokens",
            "output_tokens",
            "outputTokens",
            "total_input_tokens",
            "totalInputTokens",
            "total_output_tokens",
            "totalOutputTokens",
        }
        if token_keys.intersection(value.keys()):
            return value
        for key in ("usage", "token_usage", "tokenUsage", "total", "last"):
            if key in value:
                found = _find_usage_candidate(value[key])
                if found:
                    return found
        for child in value.values():
            found = _find_usage_candidate(child)
            if found:
                return found
    elif isinstance(value, list):
        for child in reversed(value):
            found = _find_usage_candidate(child)
            if found:
                return found
    return None


def _first_int(data: Mapping[str, Any], *paths: str) -> int | None:
    for path in paths:
        value = get_path(data, path)
        if value is not None and not isinstance(value, bool):
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
    return None
