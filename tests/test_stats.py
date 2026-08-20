from __future__ import annotations

import unittest

from codex_speedbench.models import RunRecord
from codex_speedbench.stats import (
    aggregate_records,
    pairwise_comparisons,
    percentile,
    summarize_values,
)


class StatsTests(unittest.TestCase):
    def test_percentile(self) -> None:
        values = [1, 2, 3, 4]
        self.assertEqual(percentile(values, 0), 1)
        self.assertEqual(percentile(values, 50), 2.5)
        self.assertEqual(percentile(values, 100), 4)
        self.assertIsNone(percentile([], 50))

    def test_summarize_values(self) -> None:
        result = summarize_values([1, 2, None, 3])
        self.assertEqual(result["n"], 3)
        self.assertEqual(result["mean"], 2)
        self.assertEqual(result["p50"], 2)

    def test_aggregate_excludes_warmups_and_failed_metrics(self) -> None:
        records = [
            RunRecord(
                backend="responses",
                model_requested="m1",
                task_id="t",
                success=True,
                completed=True,
                e2e_ms=100,
                first_text_ms=30,
                approximate_visible_tps=50,
                visible_chars_per_s=25,
                input_tokens=100,
                cached_input_tokens=80,
                cache_write_input_tokens=10,
            ),
            RunRecord(
                backend="responses",
                model_requested="m1",
                task_id="t",
                success=False,
                completed=False,
                e2e_ms=9999,
            ),
            RunRecord(
                backend="responses",
                model_requested="m1",
                task_id="t",
                success=True,
                completed=True,
                warmup=True,
                e2e_ms=1,
            ),
        ]
        row = aggregate_records(records)[0]
        self.assertEqual(row["samples"], 2)
        self.assertEqual(row["successes"], 1)
        self.assertEqual(row["e2e_p50"], 100)
        self.assertEqual(row["e2e_n"], 1)
        self.assertEqual(row["first_text_n"], 1)
        self.assertEqual(row["visible_tps_n"], 1)
        self.assertEqual(row["visible_chars_per_s_n"], 1)
        self.assertEqual(row["input_tokens_n"], 1)
        self.assertEqual(row["cache_write_input_tokens_n"], 1)
        self.assertEqual(row["cache_hits"], 1)
        self.assertEqual(row["cache_usage_n"], 1)
        self.assertEqual(row["cache_hit_rate"], 1.0)
        self.assertEqual(row["cached_input_ratio"], 0.8)
        self.assertEqual(row["cache_write_input_ratio"], 0.1)

    def test_pairwise_comparisons_match_task_and_repetition(self) -> None:
        records = [
            RunRecord(
                backend="responses",
                model_requested="base",
                task_id="t",
                repetition=0,
                success=True,
                e2e_ms=100,
                first_text_ms=40,
            ),
            RunRecord(
                backend="responses",
                model_requested="candidate",
                task_id="t",
                repetition=0,
                success=True,
                e2e_ms=50,
                first_text_ms=20,
            ),
            RunRecord(
                backend="responses",
                model_requested="base",
                task_id="t",
                repetition=1,
                success=True,
                e2e_ms=200,
                first_text_ms=80,
            ),
            RunRecord(
                backend="responses",
                model_requested="candidate",
                task_id="t",
                repetition=1,
                success=True,
                e2e_ms=100,
                first_text_ms=40,
            ),
            RunRecord(
                backend="responses",
                model_requested="base",
                task_id="t",
                repetition=2,
                success=True,
                e2e_ms=300,
            ),
            RunRecord(
                backend="responses",
                model_requested="candidate",
                task_id="t",
                repetition=2,
                success=False,
                e2e_ms=1,
            ),
            RunRecord(
                backend="responses",
                model_requested="base",
                task_id="t",
                repetition=0,
                warmup=True,
                success=True,
                e2e_ms=1,
            ),
        ]
        rows = pairwise_comparisons(
            records,
            model_order=["base", "candidate"],
            bootstrap_samples=100,
            seed=7,
        )
        e2e = next(row for row in rows if row["metric"] == "e2e")
        self.assertEqual(e2e["baseline_model"], "base")
        self.assertEqual(e2e["candidate_model"], "candidate")
        self.assertEqual(e2e["task_id"], "t")
        self.assertEqual(e2e["shared_trials"], 3)
        self.assertEqual(e2e["both_success"], 2)
        self.assertEqual(e2e["baseline_only_success"], 1)
        self.assertEqual(e2e["paired_samples"], 2)
        self.assertAlmostEqual(e2e["candidate_over_baseline_geomean"], 0.5)
        self.assertAlmostEqual(e2e["candidate_savings_pct_geomean"], 50.0)
        self.assertAlmostEqual(e2e["candidate_faster_rate"], 1.0)
        self.assertAlmostEqual(e2e["candidate_over_baseline_ci95_low"], 0.5)
        self.assertAlmostEqual(e2e["candidate_over_baseline_ci95_high"], 0.5)

    def test_pairwise_bootstrap_is_deterministic(self) -> None:
        records = []
        for repetition, (base, candidate) in enumerate([(100, 70), (100, 90), (100, 120)]):
            records.extend(
                [
                    RunRecord(
                        backend="responses",
                        model_requested="a",
                        task_id="t",
                        repetition=repetition,
                        success=True,
                        e2e_ms=base,
                    ),
                    RunRecord(
                        backend="responses",
                        model_requested="b",
                        task_id="t",
                        repetition=repetition,
                        success=True,
                        e2e_ms=candidate,
                    ),
                ]
            )
        first = pairwise_comparisons(records, bootstrap_samples=200, seed=11)
        second = pairwise_comparisons(records, bootstrap_samples=200, seed=11)
        self.assertEqual(first, second)

    def test_pairwise_comparisons_do_not_pool_tasks(self) -> None:
        records = []
        for task_id, candidate_e2e in (("fast", 50), ("slow", 200)):
            records.extend(
                [
                    RunRecord(
                        backend="responses",
                        model_requested="base",
                        task_id=task_id,
                        repetition=0,
                        success=True,
                        e2e_ms=100,
                    ),
                    RunRecord(
                        backend="responses",
                        model_requested="candidate",
                        task_id=task_id,
                        repetition=0,
                        success=True,
                        e2e_ms=candidate_e2e,
                    ),
                ]
            )

        rows = pairwise_comparisons(records, bootstrap_samples=0, seed=11)
        e2e = {row["task_id"]: row for row in rows if row["metric"] == "e2e"}

        self.assertEqual(set(e2e), {"fast", "slow"})
        self.assertAlmostEqual(e2e["fast"]["candidate_over_baseline_geomean"], 0.5)
        self.assertAlmostEqual(e2e["slow"]["candidate_over_baseline_geomean"], 2.0)

    def test_pairwise_keeps_all_failed_e2e_row(self) -> None:
        records = [
            RunRecord(
                backend="responses",
                model_requested="base",
                task_id="task",
                repetition=0,
                success=False,
            ),
            RunRecord(
                backend="responses",
                model_requested="candidate",
                task_id="task",
                repetition=0,
                success=False,
            ),
        ]

        rows = pairwise_comparisons(records, bootstrap_samples=0)
        e2e = next(row for row in rows if row["metric"] == "e2e")

        self.assertEqual(e2e["trial_slots"], 1)
        self.assertEqual(e2e["shared_trials"], 1)
        self.assertEqual(e2e["neither_success"], 1)
        self.assertEqual(e2e["paired_samples"], 0)
        self.assertEqual(e2e["paired_coverage"], 0)
        self.assertIsNone(e2e["candidate_over_baseline_geomean"])

    def test_pairwise_counts_missing_repetitions(self) -> None:
        records = [
            RunRecord(
                backend="responses",
                model_requested="base",
                task_id="task",
                repetition=0,
                success=True,
                e2e_ms=100,
            ),
            RunRecord(
                backend="responses",
                model_requested="candidate",
                task_id="task",
                repetition=1,
                success=True,
                e2e_ms=100,
            ),
        ]

        rows = pairwise_comparisons(records, bootstrap_samples=0)
        e2e = next(row for row in rows if row["metric"] == "e2e")

        self.assertEqual(e2e["trial_slots"], 2)
        self.assertEqual(e2e["shared_trials"], 0)
        self.assertEqual(e2e["baseline_missing"], 1)
        self.assertEqual(e2e["candidate_missing"], 1)
        self.assertEqual(e2e["baseline_only_success"], 1)
        self.assertEqual(e2e["candidate_only_success"], 1)
        self.assertEqual(e2e["neither_success"], 0)

    def test_pairwise_keeps_requested_but_unobserved_model(self) -> None:
        records = [
            RunRecord(
                backend="responses",
                model_requested="base",
                task_id="task",
                repetition=0,
                success=True,
                e2e_ms=100,
            )
        ]

        rows = pairwise_comparisons(
            records,
            model_order=["base", "candidate"],
            bootstrap_samples=0,
        )
        e2e = next(row for row in rows if row["metric"] == "e2e")

        self.assertEqual(e2e["baseline_model"], "base")
        self.assertEqual(e2e["candidate_model"], "candidate")
        self.assertEqual(e2e["candidate_missing"], 1)
        self.assertEqual(e2e["baseline_only_success"], 1)

    def test_pairwise_rejects_negative_bootstrap_count(self) -> None:
        with self.assertRaises(ValueError):
            pairwise_comparisons([], bootstrap_samples=-1)


if __name__ == "__main__":
    unittest.main()
