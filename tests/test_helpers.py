from __future__ import annotations

import unittest
from dataclasses import dataclass

from codex_speedbench.helpers import (
    apply_cache_mode,
    extract_usage,
    get_path,
    to_plain,
    validate_output,
)
from codex_speedbench.models import ValidationRule


class HelpersTests(unittest.TestCase):
    def test_validate_output(self) -> None:
        rule = ValidationRule(min_chars=4, max_chars=6, regex=r"^PONG[.]?$")
        self.assertEqual(validate_output("PONG", rule), (True, "ok"))
        self.assertFalse(validate_output("PO", rule)[0])
        self.assertFalse(validate_output("PONG extra", rule)[0])

    def test_structured_validation_rules(self) -> None:
        sequence_rule = ValidationRule(
            integer_sequence_start=1,
            integer_sequence_end=4,
            integer_sequence_separator=" ",
        )
        self.assertTrue(validate_output("1 2 3 4", sequence_rule)[0])
        self.assertFalse(validate_output("1 2 4", sequence_rule)[0])

        prose_rule = ValidationRule(min_words=3, max_words=4)
        self.assertTrue(validate_output("alpha beta gamma", prose_rule)[0])
        self.assertFalse(validate_output("alpha beta", prose_rule)[0])

        code_rule = ValidationRule(
            min_nonblank_lines=2,
            max_nonblank_lines=3,
            python_syntax=True,
        )
        self.assertTrue(validate_output("x = 1\ny = 2\n", code_rule)[0])
        self.assertFalse(validate_output("x =\ny = 2\n", code_rule)[0])
        self.assertFalse(validate_output("x = 1\n", code_rule)[0])

    def test_cache_bust_is_fixed_length_and_unique(self) -> None:
        prompt = "Hello"
        first = apply_cache_mode(prompt, "bust", "a" * 32)
        second = apply_cache_mode(prompt, "bust", "b" * 32)
        self.assertNotEqual(first, second)
        self.assertEqual(len(first), len(second))
        self.assertTrue(first.endswith(prompt))
        self.assertEqual(apply_cache_mode(prompt, "allow", "x"), prompt)

    def test_extract_responses_usage(self) -> None:
        data = {
            "usage": {
                "input_tokens": 100,
                "input_tokens_details": {
                    "cached_tokens": 80,
                    "cache_write_tokens": 12,
                },
                "output_tokens": 50,
                "output_tokens_details": {"reasoning_tokens": 20},
                "total_tokens": 150,
            }
        }
        usage = extract_usage(data)
        self.assertEqual(usage["input_tokens"], 100)
        self.assertEqual(usage["cached_input_tokens"], 80)
        self.assertEqual(usage["cache_write_input_tokens"], 12)
        self.assertEqual(usage["output_tokens"], 50)
        self.assertEqual(usage["reasoning_tokens"], 20)
        self.assertEqual(usage["total_tokens"], 150)

    def test_extract_codex_usage(self) -> None:
        data = {
            "tokenUsage": {
                "total": {
                    "inputTokens": 25,
                    "cachedInputTokens": 10,
                    "outputTokens": 9,
                    "reasoningOutputTokens": 3,
                }
            }
        }
        usage = extract_usage(data)
        self.assertEqual(usage["input_tokens"], 25)
        self.assertEqual(usage["cached_input_tokens"], 10)
        self.assertEqual(usage["output_tokens"], 9)
        self.assertEqual(usage["reasoning_tokens"], 3)
        self.assertEqual(usage["total_tokens"], 34)

    def test_get_path_accepts_case_styles(self) -> None:
        data = {"outerValue": {"inner_value": 42}}
        self.assertEqual(get_path(data, "outer_value.innerValue"), 42)

    def test_to_plain_dataclass(self) -> None:
        @dataclass
        class Example:
            value: int

        self.assertEqual(to_plain(Example(3)), {"value": 3})


if __name__ == "__main__":
    unittest.main()
