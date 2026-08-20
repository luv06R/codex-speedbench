from __future__ import annotations

from ..models import RunSettings
from .base import BenchmarkRunner


def create_runner(settings: RunSettings) -> BenchmarkRunner:
    if settings.backend == "codex-sdk":
        from .codex_sdk import CodexSdkRunner

        return CodexSdkRunner(settings)
    if settings.backend == "codex-cli":
        from .codex_cli import CodexCliRunner

        return CodexCliRunner(settings)
    if settings.backend == "responses":
        from .responses import ResponsesRunner

        return ResponsesRunner(settings)
    raise ValueError(f"Unsupported backend: {settings.backend!r}")


__all__ = ["BenchmarkRunner", "create_runner"]
