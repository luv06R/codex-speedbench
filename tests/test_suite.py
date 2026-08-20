from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from codex_speedbench.suite import built_in_suites, load_suite


class SuiteTests(unittest.TestCase):
    def test_built_ins(self) -> None:
        self.assertIn("quick", built_in_suites())
        name, tasks, metadata = load_suite("quick")
        self.assertEqual(name, "quick")
        self.assertGreaterEqual(len(tasks), 2)
        self.assertEqual(metadata["task_count"], len(tasks))
        sequence = next(task for task in tasks if task.id == "sequence-150")
        self.assertEqual(sequence.validation.integer_sequence_end, 150)

    def test_custom_file(self) -> None:
        raw = {
            "name": "custom",
            "tasks": [{"id": "x", "prompt": "hello", "validation": {"min_chars": 1}}],
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "suite.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            name, tasks, _ = load_suite(str(path))
        self.assertEqual(name, "custom")
        self.assertEqual(tasks[0].id, "x")

    def test_invalid_validation_is_rejected(self) -> None:
        raw = {
            "name": "invalid",
            "tasks": [
                {
                    "id": "x",
                    "prompt": "hello",
                    "validation": {"word_count": {"min": 5, "max": 2}},
                }
            ],
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "suite.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_suite(str(path))

    def test_non_object_task_is_rejected(self) -> None:
        raw = {"name": "invalid", "tasks": ["not-an-object"]}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "suite.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON object"):
                load_suite(str(path))

    def test_missing_required_task_field_is_rejected_cleanly(self) -> None:
        raw = {"name": "invalid", "tasks": [{"id": "x"}]}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "suite.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing required field `prompt`"):
                load_suite(str(path))

    def test_python_syntax_must_be_boolean(self) -> None:
        raw = {
            "name": "invalid",
            "tasks": [
                {
                    "id": "x",
                    "prompt": "hello",
                    "validation": {"python_syntax": "false"},
                }
            ],
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "suite.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must be a boolean"):
                load_suite(str(path))


if __name__ == "__main__":
    unittest.main()
