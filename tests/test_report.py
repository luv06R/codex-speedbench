from __future__ import annotations

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from codex_speedbench import report
from codex_speedbench.models import RunRecord
from codex_speedbench.report import print_console_summary, render_markdown_report, write_reports


class ReportTests(unittest.TestCase):
    def test_write_reports(self) -> None:
        records = [
            RunRecord(
                benchmark_id="b",
                backend="responses",
                model_requested="m",
                task_id="t",
                task_name="Task",
                success=True,
                completed=True,
                validated=True,
                e2e_ms=100,
                first_text_ms=25,
                approximate_visible_tps=75,
            )
        ]
        with tempfile.TemporaryDirectory() as temp:
            paths = write_reports(Path(temp), records, {"benchmark_id": "b"})
            for path in paths.values():
                self.assertTrue(path.exists())
            text = paths["report_md"].read_text(encoding="utf-8")
            self.assertIn("responses", text)
            with paths["summary_csv"].open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["model"], "m")

    def test_write_pairwise_comparisons(self) -> None:
        records = [
            RunRecord(
                benchmark_id="b",
                backend="responses",
                model_requested="base",
                task_id="t",
                task_name="Task",
                repetition=0,
                success=True,
                completed=True,
                validated=True,
                e2e_ms=100,
                first_text_ms=40,
            ),
            RunRecord(
                benchmark_id="b",
                backend="responses",
                model_requested="candidate",
                task_id="t",
                task_name="Task",
                repetition=0,
                success=True,
                completed=True,
                validated=True,
                e2e_ms=70,
                first_text_ms=20,
            ),
        ]
        metadata = {
            "benchmark_id": "b",
            "models": ["base", "candidate"],
            "pairwise_bootstrap_samples": 10,
        }
        with tempfile.TemporaryDirectory() as temp:
            paths = write_reports(Path(temp), records, metadata)
            with paths["comparisons_csv"].open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            e2e = next(row for row in rows if row["metric"] == "e2e")
            self.assertEqual(e2e["baseline_model"], "base")
            self.assertEqual(e2e["candidate_model"], "candidate")
            self.assertEqual(e2e["task_id"], "t")
            self.assertAlmostEqual(float(e2e["candidate_over_baseline_geomean"]), 0.7)
            report = paths["report_md"].read_text(encoding="utf-8")
            self.assertIn("Matched pairwise comparisons", report)
            self.assertIn("| Backend | Task | Baseline | Candidate |", report)
            self.assertIn("candidate", report)

    def test_markdown_no_results(self) -> None:
        report = render_markdown_report([], [], {"benchmark_id": "empty"})
        self.assertIn("No measured results", report)
        self.assertIn("No measured failures.", report)

    def test_markdown_reports_measured_failure_reason(self) -> None:
        records = [
            RunRecord(
                backend="responses",
                model_requested="m",
                task_id="task",
                repetition=2,
                success=False,
                error_message="request timed out\nafter 30 seconds",
            )
        ]
        with tempfile.TemporaryDirectory() as temp:
            paths = write_reports(Path(temp), records, {"benchmark_id": "b"})
            report = paths["report_md"].read_text(encoding="utf-8")

        self.assertIn("## Measured failures", report)
        self.assertIn("request timed out after 30 seconds", report)
        self.assertIn("| responses | m | task | 2 |", report)

    def test_write_reports_preserves_raw_journal_when_serialization_fails(self) -> None:
        record = RunRecord(backend="responses", model_requested="m", task_id="task")
        original_json_dumps = report.json_dumps

        def fail_record_serialization(value, **kwargs):
            if isinstance(value, dict) and value.get("schema_version") == 1:
                raise RuntimeError("serialization failed")
            return original_json_dumps(value, **kwargs)

        with tempfile.TemporaryDirectory() as temp:
            output_dir = Path(temp)
            raw_path = output_dir / "runs.jsonl"
            raw_path.write_text('{"existing":true}\n', encoding="utf-8")

            with (
                patch("codex_speedbench.report.json_dumps", side_effect=fail_record_serialization),
                self.assertRaisesRegex(RuntimeError, "serialization failed"),
            ):
                write_reports(output_dir, [record], {"benchmark_id": "b"})

            self.assertEqual(raw_path.read_text(encoding="utf-8"), '{"existing":true}\n')
            self.assertFalse((output_dir / "runs.jsonl.tmp").exists())

    def test_interpretation_marks_cli_streaming_metrics_unavailable(self) -> None:
        report = render_markdown_report([], [], {"benchmark_id": "empty"})
        self.assertIn(
            "unavailable for `codex exec --json` because its JSONL has no text deltas",
            report,
        )
        self.assertIn(
            "visible chars/s` uses output characters divided by the first-to-last text-delta span",
            report,
        )
        self.assertNotIn("first-completed-agent-message proxy", report)

    def test_markdown_leads_with_per_task_visible_character_results(self) -> None:
        rows = [
            {
                "backend": "codex-sdk",
                "model": "requested-model",
                "task_id": "sequence",
                "samples": 2,
                "successes": 2,
                "e2e_p50": 100.0,
                "e2e_p95": 100.0,
                "first_text_p50": 25.0,
                "first_text_n": 1,
                "visible_chars_per_s_p50": 20.0,
                "visible_chars_per_s_n": 1,
                "input_tokens_p50": 100.0,
                "cache_hits": 1,
                "cache_usage_n": 2,
                "cached_input_ratio": 0.4,
                "cache_write_input_tokens_p50": 12.0,
            }
        ]
        report = render_markdown_report(rows, rows, {"benchmark_id": "b"})

        self.assertIn("## Pooled results", report)
        self.assertLess(report.index("## Per-task results"), report.index("## Pooled results"))
        self.assertIn("Visible chars/s p50", report)
        self.assertIn("First text n", report)
        self.assertIn("Visible chars/s n", report)
        self.assertIn("Cache hits", report)
        self.assertIn("Cached input", report)
        self.assertIn("Cache-write p50", report)
        self.assertNotIn("Visible tok/s p50", report)
        self.assertIn("requested/unverified", report)

    def test_console_summary_includes_task_ids_and_visible_characters_per_second(self) -> None:
        output = io.StringIO()
        rows = [
            {
                "model": "m",
                "task_id": "sequence",
                "samples": 2,
                "successes": 2,
                "e2e_p50": 100.0,
                "e2e_p95": 100.0,
                "first_text_p50": 25.0,
                "first_text_n": 1,
                "visible_chars_per_s_p50": 20.0,
                "visible_chars_per_s_n": 1,
                "input_tokens_p50": 100.0,
                "cache_hits": 1,
                "cache_usage_n": 2,
                "cached_input_ratio": 0.4,
                "cache_write_input_tokens_p50": 12.0,
            }
        ]

        with redirect_stdout(output):
            print_console_summary(rows)

        self.assertIn("task", output.getvalue())
        self.assertIn("sequence", output.getvalue())
        self.assertIn("visible chars/s", output.getvalue())
        self.assertIn("first text n", output.getvalue())
        self.assertIn("visible chars/s n", output.getvalue())
        self.assertIn("1/2", output.getvalue())
        self.assertIn("cache hits", output.getvalue())
        self.assertIn("cached input", output.getvalue())
        self.assertIn("cache-write", output.getvalue())


if __name__ == "__main__":
    unittest.main()
