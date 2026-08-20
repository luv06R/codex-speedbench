from __future__ import annotations

import os
import tempfile
import textwrap
import unittest
from pathlib import Path

from codex_speedbench.models import BenchmarkTask, RunSettings, TrialSpec, ValidationRule
from codex_speedbench.runners.codex_cli import CodexCliRunner

_FAKE_CODEX = r"""#!/usr/bin/env python3
import json
import sys
import time

if "--version" in sys.argv:
    print("codex-cli 9.9.9-test")
    raise SystemExit(0)

if len(sys.argv) >= 2 and sys.argv[1] == "exec":
    events = [
        {"type": "thread.started", "thread_id": "t"},
        {"type": "turn.started"},
        {"type": "item.completed", "item": {"type": "reasoning", "text": "r"}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "PONG"}},
        {
            "type": "turn.completed",
            "model": "reported-model",
            "service_tier": "priority",
            "duration_ms": 88.5,
            "time_to_first_token_ms": 33.25,
            "usage": {
                "input_tokens": 11,
                "cached_input_tokens": 4,
                "cache_write_input_tokens": 3,
                "output_tokens": 7,
                "reasoning_output_tokens": 2,
                "total_tokens": 18
            }
        }
    ]
    for event in events:
        print(json.dumps(event), flush=True)
        time.sleep(0.002)
    raise SystemExit(0)

print("unsupported", file=sys.stderr)
raise SystemExit(2)
"""


class CodexCliRunnerTests(unittest.TestCase):
    def test_subprocess_jsonl_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "fake-codex.py"
            script.write_text(textwrap.dedent(_FAKE_CODEX), encoding="utf-8")
            if os.name == "nt":
                executable = root / "fake-codex.cmd"
                executable.write_text('@python "%~dp0fake-codex.py" %*\n', encoding="utf-8")
            else:
                executable = script
                executable.chmod(executable.stat().st_mode | 0o111)

            settings = RunSettings(
                backend="codex-cli",
                executable=str(executable),
                workdir=root,
                effort="low",
                service_tier="priority",
                timeout_s=5.0,
            )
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

            with CodexCliRunner(settings) as runner:
                record = runner.run_trial(
                    benchmark_id="b",
                    spec=spec,
                    prompt=task.prompt,
                )

            self.assertTrue(record.success)
            self.assertEqual(record.cli_version, "codex-cli 9.9.9-test")
            self.assertEqual(record.model_reported, "reported-model")
            self.assertEqual(record.service_tier_reported, "priority")
            self.assertEqual(record.reported_turn_ttft_ms, 33.25)
            self.assertEqual(record.server_duration_ms, 88.5)
            self.assertEqual(record.output_tokens, 7)
            self.assertEqual(record.reasoning_tokens, 2)
            self.assertEqual(record.cache_write_input_tokens, 3)
            self.assertEqual(record.output_chars, 4)
            self.assertEqual(record.text_chunk_count, 1)
            self.assertIsNotNone(record.first_event_ms)
            self.assertEqual(record.startup_ms, record.first_event_ms)
            self.assertIsNone(record.first_text_ms)
            self.assertIsNone(record.approximate_visible_tps)
            self.assertIsNone(record.visible_chars_per_s)
            self.assertEqual(record.ttft_method, "unavailable_cli_jsonl_no_text_deltas")
            self.assertTrue(record.validated)
            self.assertIsNotNone(record.e2e_ms)


if __name__ == "__main__":
    unittest.main()
