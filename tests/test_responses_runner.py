from __future__ import annotations

import unittest
from types import SimpleNamespace

from codex_speedbench.models import BenchmarkTask, RunSettings, TrialSpec, ValidationRule
from codex_speedbench.runners.responses import ResponsesRunner


class FakeResponses:
    def create(self, **kwargs):
        self.kwargs = kwargs
        usage = SimpleNamespace(
            input_tokens=10,
            input_tokens_details=SimpleNamespace(cached_tokens=3, cache_write_tokens=2),
            output_tokens=8,
            output_tokens_details=SimpleNamespace(reasoning_tokens=2),
            total_tokens=18,
        )
        response = SimpleNamespace(
            status="completed",
            model="reported-model",
            service_tier="default",
            usage=usage,
        )
        return iter(
            [
                SimpleNamespace(type="response.created"),
                SimpleNamespace(type="response.output_text.delta", delta="P"),
                SimpleNamespace(type="response.output_text.delta", delta="ONG"),
                SimpleNamespace(type="response.completed", response=response),
            ]
        )


class FakeClient:
    def __init__(self) -> None:
        self.responses = FakeResponses()


class ResponsesRunnerTests(unittest.TestCase):
    def test_stream_parsing(self) -> None:
        settings = RunSettings(backend="responses", effort="low")
        runner = ResponsesRunner(settings)
        runner._client = FakeClient()
        task = BenchmarkTask(
            id="pong",
            name="Pong",
            prompt="reply",
            validation=ValidationRule(exact="PONG", min_chars=4),
        )
        spec = TrialSpec(
            model="requested-model",
            task=task,
            repetition=0,
            warmup=False,
            sequence_index=0,
            nonce="n",
        )
        record = runner.run_trial(benchmark_id="b", spec=spec, prompt=task.prompt)
        self.assertTrue(record.success)
        self.assertEqual(record.model_reported, "reported-model")
        self.assertEqual(record.output_tokens, 8)
        self.assertEqual(record.reasoning_tokens, 2)
        self.assertEqual(record.cached_input_tokens, 3)
        self.assertEqual(record.cache_write_input_tokens, 2)
        self.assertEqual(record.output_chars, 4)
        self.assertEqual(record.text_chunk_count, 2)
        self.assertIsNotNone(record.first_text_ms)
        self.assertEqual(runner._client.responses.kwargs["stream"], True)


if __name__ == "__main__":
    unittest.main()
