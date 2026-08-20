from __future__ import annotations

import unittest

from codex_speedbench.models import BenchmarkTask, RunRecord, RunSettings, TrialSpec, ValidationRule
from codex_speedbench.runners.base import BenchmarkRunner


class _Runner(BenchmarkRunner):
    backend_name = "test"

    def list_models(self):
        return []

    def run_trial(self, *, benchmark_id: str, spec: TrialSpec, prompt: str) -> RunRecord:
        raise NotImplementedError


def _spec(*, backend: str, tags: tuple[str, ...] = ()) -> TrialSpec:
    return TrialSpec(
        model="model",
        task=BenchmarkTask(
            id="task",
            name="Task",
            prompt="reply",
            validation=ValidationRule(exact="PONG", min_chars=4),
            tags=tags,
        ),
        repetition=0,
        warmup=False,
        sequence_index=0,
        nonce="n",
    )


class BenchmarkRunnerFinalizeTests(unittest.TestCase):
    def _finalize(
        self,
        *,
        backend: str,
        tags: tuple[str, ...] = (),
        text_chunk_times: tuple[float, ...] = (),
        output_tokens: int | None = 10,
        reasoning_tokens: int | None = 2,
        tool_calls: int = 0,
        reroutes: int = 0,
        upstream_responses: int | None = None,
    ) -> RunRecord:
        runner = _Runner(RunSettings(backend=backend))
        spec = _spec(backend=backend, tags=tags)
        runner._active_spec = spec
        return runner._finalize(
            RunRecord(
                backend=backend,
                task_id=spec.task.id,
                completed=True,
                e2e_ms=9_000,
                first_text_ms=1_000,
                output_tokens=output_tokens,
                reasoning_tokens=reasoning_tokens,
                tool_call_count=tool_calls,
                reroute_count=reroutes,
                upstream_response_count=upstream_responses,
            ),
            output="PONG",
            text_chunk_times=text_chunk_times,
        )

    def test_sdk_throughput_reports_auditable_nonreasoning_token_rate(self) -> None:
        record = self._finalize(
            backend="codex-sdk",
            tags=("throughput",),
            text_chunk_times=(10.0, 12.0),
        )

        self.assertEqual(record.visible_chars_per_s, 2.0)
        self.assertIsNone(record.approximate_visible_tps)
        self.assertEqual(record.text_stream_span_ms, 2_000.0)
        self.assertEqual(record.reported_nonreasoning_output_tokens, 8)
        self.assertEqual(record.reported_nonreasoning_output_tps, 3.5)
        self.assertEqual(
            record.throughput_method,
            "reported_nonreasoning_tokens_over_text_span",
        )

    def test_latency_task_has_no_throughput_metrics(self) -> None:
        record = self._finalize(
            backend="codex-sdk",
            text_chunk_times=(10.0, 12.0),
        )

        self.assertIsNone(record.visible_chars_per_s)
        self.assertIsNone(record.approximate_visible_tps)

    def test_responses_token_rate_uses_stream_span_when_available(self) -> None:
        record = self._finalize(
            backend="responses",
            tags=("throughput",),
            text_chunk_times=(10.0, 12.0),
        )

        self.assertEqual(record.visible_chars_per_s, 2.0)
        self.assertEqual(record.approximate_visible_tps, 3.5)
        self.assertEqual(record.reported_nonreasoning_output_tps, 3.5)

    def test_responses_throughput_requires_two_text_deltas(self) -> None:
        record = self._finalize(
            backend="responses",
            tags=("throughput",),
            text_chunk_times=(10.0,),
        )

        self.assertIsNone(record.visible_chars_per_s)
        self.assertIsNone(record.approximate_visible_tps)

    def test_reported_token_rate_rejects_ineligible_turns(self) -> None:
        cases = [
            {"tags": ()},
            {"text_chunk_times": (10.0,)},
            {"text_chunk_times": (10.0, 10.0)},
            {"output_tokens": None},
            {"reasoning_tokens": None},
            {"output_tokens": 3, "reasoning_tokens": 2},
            {"tool_calls": 1},
            {"reroutes": 1},
            {"upstream_responses": 2},
        ]
        for overrides in cases:
            kwargs = {
                "backend": "codex-sdk",
                "tags": ("throughput",),
                "text_chunk_times": (10.0, 12.0),
                **overrides,
            }
            with self.subTest(overrides=overrides):
                record = self._finalize(**kwargs)
                self.assertIsNone(record.reported_nonreasoning_output_tps)


if __name__ == "__main__":
    unittest.main()
