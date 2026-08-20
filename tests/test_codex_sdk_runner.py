from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace

from codex_speedbench.models import BenchmarkTask, RunSettings, TrialSpec, ValidationRule
from codex_speedbench.runners.codex_sdk import CodexSdkRunner


class FakeHandle:
    def __init__(self, events) -> None:
        self.events = list(events)
        self.interrupted = False

    def stream(self):
        yield from self.events

    def interrupt(self):
        self.interrupted = True
        return SimpleNamespace()


class BlockingHandle:
    def __init__(self) -> None:
        self.stop = threading.Event()
        self.interrupted = False

    def stream(self):
        self.stop.wait()
        if False:  # make this a generator while producing no completion event
            yield None

    def interrupt(self):
        self.interrupted = True
        self.stop.set()
        return SimpleNamespace()


class FakeThread:
    def __init__(self, handle) -> None:
        self.handle = handle
        self.turn_kwargs = None
        self.turn_calls = []

    def turn(self, prompt, **kwargs):
        self.prompt = prompt
        self.turn_kwargs = kwargs
        self.turn_calls.append(kwargs)
        return self.handle


class FakeCodex:
    def __init__(self, thread) -> None:
        self.thread = thread
        self.thread_kwargs = None
        self.thread_start_count = 0

    def thread_start(self, **kwargs):
        self.thread_start_count += 1
        self.thread_kwargs = kwargs
        return self.thread


class CodexSdkRunnerTests(unittest.TestCase):
    @staticmethod
    def _spec(
        *,
        repetition: int = 0,
        model: str = "requested-model",
        effort: str | None = None,
        conversation_id: str | None = None,
    ) -> TrialSpec:
        task = BenchmarkTask(
            id="pong",
            name="Pong",
            prompt="reply",
            validation=ValidationRule(exact="PONG", min_chars=4),
        )
        return TrialSpec(
            model=model,
            task=task,
            repetition=repetition,
            warmup=False,
            sequence_index=0,
            nonce="n",
            reasoning_effort=effort,
            conversation_id=conversation_id,
        )

    @staticmethod
    def _runner(settings: RunSettings, handle):
        runner = CodexSdkRunner(settings)
        thread = FakeThread(handle)
        runner._codex = FakeCodex(thread)
        runner._Sandbox = SimpleNamespace(read_only="read-only")
        runner._ReasoningEffort = lambda value: value
        runner.runner_startup_ms = 3.0
        return runner, thread

    def test_stream_parsing_and_reported_turn_ttft(self) -> None:
        events = [
            SimpleNamespace(method="turn/started", payload={}),
            SimpleNamespace(method="item/agentMessage/delta", payload={"delta": "P"}),
            SimpleNamespace(method="item/agentMessage/delta", payload={"delta": "ONG"}),
            SimpleNamespace(
                method="item/completed",
                payload={"item": {"root": {"type": "agentMessage", "text": "PONG"}}},
            ),
            SimpleNamespace(
                method="thread/tokenUsage/updated",
                payload={
                    "input_tokens": 10,
                    "cached_input_tokens": 3,
                    "output_tokens": 8,
                    "reasoning_output_tokens": 2,
                    "total_tokens": 18,
                },
            ),
            SimpleNamespace(
                method="turn/completed",
                payload={
                    "turn": {"status": "completed", "model": "reported-model"},
                    "duration_ms": 123.5,
                    "time_to_first_token_ms": 44.25,
                    "service_tier": "priority",
                },
            ),
        ]
        handle = FakeHandle(events)
        settings = RunSettings(
            backend="codex-sdk",
            effort="low",
            service_tier="priority",
            timeout_s=1.0,
        )
        runner, thread = self._runner(settings, handle)
        spec = self._spec()

        record = runner.run_trial(benchmark_id="b", spec=spec, prompt=spec.task.prompt)

        self.assertTrue(record.success)
        self.assertEqual(record.model_reported, "reported-model")
        self.assertEqual(record.service_tier_reported, "priority")
        self.assertEqual(record.reported_turn_ttft_ms, 44.25)
        self.assertEqual(record.server_duration_ms, 123.5)
        self.assertEqual(record.output_tokens, 8)
        self.assertEqual(record.reasoning_tokens, 2)
        self.assertEqual(record.cached_input_tokens, 3)
        self.assertEqual(record.output_chars, 4)
        self.assertEqual(record.text_chunk_count, 2)
        self.assertEqual(thread.turn_kwargs["service_tier"], "priority")
        self.assertEqual(runner._codex.thread_kwargs["service_tier"], "priority")

    def test_timeout_interrupts_stream(self) -> None:
        handle = BlockingHandle()
        settings = RunSettings(
            backend="codex-sdk",
            effort="low",
            timeout_s=0.05,
        )
        runner, _thread = self._runner(settings, handle)
        spec = self._spec()

        record = runner.run_trial(benchmark_id="b", spec=spec, prompt=spec.task.prompt)

        self.assertFalse(record.success)
        self.assertEqual(record.status, "timeout")
        self.assertEqual(record.error_type, "TimeoutError")
        self.assertTrue(handle.interrupted)
        self.assertIsNotNone(record.e2e_ms)
        self.assertGreaterEqual(record.e2e_ms, 40.0)

    def test_raw_upstream_usage_is_summed_without_cumulative_event(self) -> None:
        events = [
            SimpleNamespace(method="item/agentMessage/delta", payload={"delta": "PONG"}),
            SimpleNamespace(
                method="rawResponse/completed",
                payload={
                    "usage": {
                        "input_tokens": 10,
                        "cached_input_tokens": 2,
                        "output_tokens": 4,
                        "reasoning_output_tokens": 1,
                        "total_tokens": 14,
                    }
                },
            ),
            SimpleNamespace(
                method="rawResponse/completed",
                payload={
                    "usage": {
                        "input_tokens": 20,
                        "cached_input_tokens": 5,
                        "output_tokens": 6,
                        "reasoning_output_tokens": 2,
                        "total_tokens": 26,
                    }
                },
            ),
            SimpleNamespace(
                method="turn/completed",
                payload={"turn": {"status": "completed"}},
            ),
        ]
        handle = FakeHandle(events)
        settings = RunSettings(backend="codex-sdk", effort="low", timeout_s=1.0)
        runner, _thread = self._runner(settings, handle)
        spec = self._spec()

        record = runner.run_trial(benchmark_id="b", spec=spec, prompt=spec.task.prompt)

        self.assertTrue(record.success)
        self.assertEqual(record.upstream_response_count, 2)
        self.assertEqual(record.input_tokens, 30)
        self.assertEqual(record.cached_input_tokens, 7)
        self.assertEqual(record.output_tokens, 10)
        self.assertEqual(record.reasoning_tokens, 3)
        self.assertEqual(record.total_tokens, 40)

    def test_continued_mode_reuses_one_thread_per_model(self) -> None:
        events = [
            SimpleNamespace(method="item/agentMessage/delta", payload={"delta": "PONG"}),
            SimpleNamespace(
                method="turn/completed",
                payload={"turn": {"status": "completed"}},
            ),
        ]
        settings = RunSettings(
            backend="codex-sdk",
            effort="low",
            timeout_s=1.0,
            thread_mode="continued",
        )
        runner, _thread = self._runner(settings, FakeHandle(events))

        first = runner.run_trial(benchmark_id="b", spec=self._spec(), prompt="first")
        second = runner.run_trial(
            benchmark_id="b",
            spec=self._spec(repetition=1),
            prompt="second",
        )

        self.assertEqual(runner._codex.thread_start_count, 1)
        self.assertEqual(first.conversation_turn_index, 0)
        self.assertFalse(first.thread_reused)
        self.assertEqual(second.conversation_turn_index, 1)
        self.assertTrue(second.thread_reused)

    def test_continued_mode_uses_last_turn_usage_not_thread_total(self) -> None:
        events = [
            SimpleNamespace(method="item/agentMessage/delta", payload={"delta": "PONG"}),
            SimpleNamespace(
                method="thread/tokenUsage/updated",
                payload={
                    "tokenUsage": {
                        "last": {
                            "inputTokens": 10,
                            "cachedInputTokens": 8,
                            "cacheWriteInputTokens": 2,
                            "outputTokens": 6,
                            "reasoningOutputTokens": 0,
                            "totalTokens": 16,
                        },
                        "total": {
                            "inputTokens": 110,
                            "cachedInputTokens": 80,
                            "cacheWriteInputTokens": 20,
                            "outputTokens": 60,
                            "reasoningOutputTokens": 0,
                            "totalTokens": 170,
                        },
                    }
                },
            ),
            SimpleNamespace(
                method="turn/completed",
                payload={"turn": {"status": "completed"}},
            ),
        ]
        settings = RunSettings(
            backend="codex-sdk",
            timeout_s=1.0,
            thread_mode="continued",
        )
        runner, _thread = self._runner(settings, FakeHandle(events))

        record = runner.run_trial(benchmark_id="b", spec=self._spec(), prompt="first")

        self.assertEqual(record.input_tokens, 10)
        self.assertEqual(record.cached_input_tokens, 8)
        self.assertEqual(record.cache_write_input_tokens, 2)

    def test_conversation_id_reuses_thread_across_model_and_effort_change(self) -> None:
        events = [
            SimpleNamespace(method="item/agentMessage/delta", payload={"delta": "PONG"}),
            SimpleNamespace(method="turn/completed", payload={"turn": {"status": "completed"}}),
        ]
        settings = RunSettings(backend="codex-sdk", effort="low", timeout_s=1.0)
        runner, thread = self._runner(settings, FakeHandle(events))

        first = runner.run_trial(
            benchmark_id="b",
            spec=self._spec(model="gpt-5.6-luna", effort="low", conversation_id="chat-a"),
            prompt="first",
        )
        second = runner.run_trial(
            benchmark_id="b",
            spec=self._spec(
                repetition=1,
                model="gpt-5.4-mini",
                effort="high",
                conversation_id="chat-a",
            ),
            prompt="second",
        )

        self.assertEqual(runner._codex.thread_start_count, 1)
        self.assertEqual(
            [call["model"] for call in thread.turn_calls], ["gpt-5.6-luna", "gpt-5.4-mini"]
        )
        self.assertEqual([call["effort"] for call in thread.turn_calls], ["low", "high"])
        self.assertEqual([first.conversation_turn_index, second.conversation_turn_index], [0, 1])

    def test_different_conversation_ids_do_not_share_threads(self) -> None:
        events = [
            SimpleNamespace(method="item/agentMessage/delta", payload={"delta": "PONG"}),
            SimpleNamespace(method="turn/completed", payload={"turn": {"status": "completed"}}),
        ]
        runner, _thread = self._runner(
            RunSettings(backend="codex-sdk", timeout_s=1.0), FakeHandle(events)
        )

        for conversation_id in ("chat-a", "chat-b"):
            runner.run_trial(
                benchmark_id="b",
                spec=self._spec(conversation_id=conversation_id),
                prompt=conversation_id,
            )

        self.assertEqual(runner._codex.thread_start_count, 2)


if __name__ == "__main__":
    unittest.main()
