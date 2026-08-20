from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from codex_speedbench.models import RunRecord
from codex_speedbench.study import (
    build_study_manifest,
    execute_study,
    read_study_records,
    study_call_count,
)

CATALOG = [
    {"model": "gpt-5.6-sol", "supported_reasoning_efforts": ["low", "high"]},
    {"model": "gpt-5.6-terra", "supported_reasoning_efforts": ["low", "high"]},
    {"model": "gpt-5.6-luna", "supported_reasoning_efforts": ["low", "high"]},
    {"model": "gpt-5.5", "supported_reasoning_efforts": ["low", "high"]},
    {"model": "gpt-5.4", "supported_reasoning_efforts": ["low", "high"]},
    {"model": "gpt-5.4-mini", "supported_reasoning_efforts": ["low", "high"]},
    {"model": "gpt-5.3-codex-spark", "supported_reasoning_efforts": ["low", "high"]},
]


def _manifest(call_budget: int = 76):
    return build_study_manifest(
        CATALOG,
        models="all",
        baseline_runs=3,
        anchor_model="gpt-5.6-luna",
        probe_only={"gpt-5.3-codex-spark"},
        effort_models=("gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.4-mini"),
        seed=20260820,
        call_budget=call_budget,
    )


class FakeRunner:
    def __init__(self, settings, calls, fail_model=None):
        self.settings = settings
        self.calls = calls
        self.fail_model = fail_model

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def run_trial(self, *, benchmark_id, spec, prompt):
        self.calls.append(spec.stage_id)
        success = spec.model != self.fail_model
        return RunRecord(
            benchmark_id=benchmark_id,
            backend="codex-sdk",
            model_requested=spec.model,
            reasoning_effort=spec.reasoning_effort,
            task_id=spec.task.id,
            task_name=spec.task.name,
            repetition=spec.repetition,
            warmup=spec.warmup,
            success=success,
            completed=success,
            validated=success,
            status="completed" if success else "failed",
            error_type=None if success else "quota",
            error_message=None if success else "quota exhausted",
            study_id=spec.study_id,
            study_phase=spec.study_phase,
            stage_id=spec.stage_id,
            conversation_id=spec.conversation_id,
            previous_model_requested=spec.previous_model_requested,
            previous_reasoning_effort=spec.previous_reasoning_effort,
            transition_type=spec.transition_type,
            return_to_prior_condition=spec.return_to_prior_condition,
        )


class StudyTests(unittest.TestCase):
    def test_manifest_has_exact_staged_budget(self):
        manifest = _manifest()
        stages = manifest["stages"]

        self.assertEqual(study_call_count(manifest), 76)
        self.assertEqual(len({stage["stage_id"] for stage in stages}), 76)
        self.assertEqual(sum(s["phase"] == "stable_baseline" for s in stages), 48)
        self.assertEqual(sum(s["phase"] == "availability" for s in stages), 1)
        self.assertEqual(sum(s["phase"] == "model_switch" for s in stages), 15)
        self.assertEqual(sum(s["phase"] == "effort_switch" for s in stages), 12)

        conversations = {}
        for stage in stages:
            if stage["conversation_id"]:
                conversations.setdefault(stage["conversation_id"], []).append(stage)
        model_switches = [v for v in conversations.values() if v[0]["phase"] == "model_switch"]
        effort_switches = [v for v in conversations.values() if v[0]["phase"] == "effort_switch"]
        self.assertTrue(
            all(
                [s["model"] for s in rows] == ["gpt-5.6-luna", rows[1]["model"], rows[1]["model"]]
                for rows in model_switches
            )
        )
        self.assertTrue(
            all(
                [s["effort"] for s in rows] == ["low", "high", "high", "low"]
                for rows in effort_switches
            )
        )

    def test_manifest_rejects_too_small_budget(self):
        with self.assertRaisesRegex(ValueError, "call budget"):
            _manifest(call_budget=75)

    def test_execute_and_resume_do_not_duplicate_calls(self):
        manifest = _manifest()
        calls = []

        def factory(settings):
            return FakeRunner(settings, calls)

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            first = execute_study(manifest, output, runner_factory=factory)
            second = execute_study(manifest, output, runner_factory=factory, resume=True)

            self.assertEqual(first.attempted_calls, 76)
            self.assertEqual(second.attempted_calls, 76)
            self.assertEqual(len(calls), 76)
            self.assertEqual(len(read_study_records(output / "runs.jsonl")), 76)

    def test_failed_model_is_pruned_after_first_attempt(self):
        manifest = _manifest()
        calls = []

        def factory(settings):
            return FakeRunner(settings, calls, fail_model="gpt-5.6-terra")

        with tempfile.TemporaryDirectory() as temp:
            result = execute_study(manifest, Path(temp), runner_factory=factory)

        terra_calls = [
            stage
            for stage in manifest["stages"]
            if stage["stage_id"] in calls and stage["model"] == "gpt-5.6-terra"
        ]
        self.assertEqual(len(terra_calls), 1)
        self.assertTrue(any(s["reason"] == "model_unavailable" for s in result.skipped_stages))


if __name__ == "__main__":
    unittest.main()
