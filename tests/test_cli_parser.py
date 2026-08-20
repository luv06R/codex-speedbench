from __future__ import annotations

import unittest

from codex_speedbench.cli import (
    _parse_models,
    _run_exit_code,
    _user_config_policy,
    build_parser,
)
from codex_speedbench.models import RunRecord, RunSettings
from codex_speedbench.runners.codex_cli import _parse_model_catalog


class CliParserTests(unittest.TestCase):
    def test_parse_models(self) -> None:
        self.assertEqual(_parse_models(["a,b", "b", "c"]), ["a", "b", "c"])

    def test_build_parser(self) -> None:
        args = build_parser().parse_args(
            ["run", "--backend", "responses", "--models", "a", "b", "--runs", "3"]
        )
        self.assertEqual(args.backend, "responses")
        self.assertEqual(args.models, ["a", "b"])
        self.assertEqual(args.bootstrap_samples, 2_000)
        self.assertEqual(args.thread_mode, "fresh")

        continued = build_parser().parse_args(
            [
                "run",
                "--backend",
                "codex-sdk",
                "--models",
                "a",
                "--thread-mode",
                "continued",
            ]
        )
        self.assertEqual(continued.thread_mode, "continued")

    def test_model_catalog(self) -> None:
        text = '{"data":[{"id":"m1","model":"m1"},{"slug":"m2"}]}'
        rows = _parse_model_catalog(text)
        self.assertEqual({row["id"] for row in rows}, {"m1", "m2"})

    def test_run_exit_code_requires_every_measured_trial_to_succeed(self) -> None:
        successful = RunRecord(success=True, warmup=False)
        failed = RunRecord(success=False, warmup=False)

        self.assertEqual(_run_exit_code([], interrupted=False), 2)
        self.assertEqual(_run_exit_code([successful, failed], interrupted=False), 2)
        self.assertEqual(_run_exit_code([successful], interrupted=False), 0)
        self.assertEqual(_run_exit_code([failed], interrupted=True), 130)

    def test_user_config_policy_only_isolates_default_cli(self) -> None:
        self.assertEqual(_user_config_policy("codex-cli", inherit_codex_config=False), "isolated")
        self.assertEqual(_user_config_policy("codex-cli", inherit_codex_config=True), "inherited")
        self.assertEqual(_user_config_policy("codex-sdk", inherit_codex_config=False), "inherited")
        self.assertEqual(_user_config_policy("responses", inherit_codex_config=False), "inherited")
        self.assertTrue(RunSettings(backend="codex-cli").isolate_codex_config)
        self.assertFalse(
            RunSettings(backend="codex-cli", isolate_codex_config=False).isolate_codex_config
        )
        self.assertFalse(RunSettings(backend="responses").isolate_codex_config)
        self.assertFalse(
            RunSettings(backend="codex-sdk", isolate_codex_config=True).isolate_codex_config
        )

    def test_continued_threads_are_sdk_only(self) -> None:
        settings = RunSettings(backend="codex-sdk", thread_mode="continued")
        self.assertEqual(settings.thread_mode, "continued")

        with self.assertRaisesRegex(ValueError, "codex-sdk"):
            RunSettings(backend="codex-cli", thread_mode="continued")


if __name__ == "__main__":
    unittest.main()
