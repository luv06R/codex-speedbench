from __future__ import annotations

import unittest

from codex_speedbench.models import BenchmarkTask
from codex_speedbench.schedule import make_schedule


class ScheduleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.models = ["a", "b", "c"]
        self.tasks = [
            BenchmarkTask(id="one", name="One", prompt="1"),
            BenchmarkTask(id="two", name="Two", prompt="2"),
        ]

    def test_count_and_flags(self) -> None:
        schedule = make_schedule(self.models, self.tasks, runs=3, warmups=1, seed=7)
        self.assertEqual(len(schedule), 3 * 2 * 4)
        self.assertEqual(sum(item.warmup for item in schedule), 3 * 2)
        self.assertEqual([item.sequence_index for item in schedule], list(range(len(schedule))))

    def test_reproducible(self) -> None:
        first = make_schedule(self.models, self.tasks, runs=2, warmups=1, seed=99)
        second = make_schedule(self.models, self.tasks, runs=2, warmups=1, seed=99)

        def key(item):
            return item.model, item.task.id, item.repetition, item.warmup, item.nonce

        self.assertEqual([key(x) for x in first], [key(x) for x in second])

    def test_model_positions_are_balanced(self) -> None:
        schedule = make_schedule(self.models, self.tasks, runs=8, warmups=1, seed=17)
        for task in self.tasks:
            measured = [item for item in schedule if item.task.id == task.id and not item.warmup]
            position_counts = {model: [0] * len(self.models) for model in self.models}
            for start in range(0, len(measured), len(self.models)):
                block = measured[start : start + len(self.models)]
                for position, item in enumerate(block):
                    position_counts[item.model][position] += 1
            for counts in position_counts.values():
                self.assertLessEqual(max(counts) - min(counts), 1)

    def test_warmups_do_not_shift_measured_model_positions(self) -> None:
        models = [f"model-{index}" for index in range(7)]
        task = BenchmarkTask(id="seven-model", name="Seven model", prompt="prompt")
        schedule = make_schedule(models, [task], runs=7, warmups=1, seed=23)
        measured = [item for item in schedule if not item.warmup]
        positions = {model: [] for model in models}
        for start in range(0, len(measured), len(models)):
            for position, item in enumerate(measured[start : start + len(models)]):
                positions[item.model].append(position)

        for model in models:
            self.assertEqual(sorted(positions[model]), list(range(len(models))))

    def test_each_block_has_each_model(self) -> None:
        schedule = make_schedule(self.models, self.tasks, runs=2, warmups=0, seed=2)
        for start in range(0, len(schedule), len(self.models)):
            block = schedule[start : start + len(self.models)]
            self.assertEqual({item.model for item in block}, set(self.models))
            self.assertEqual(len({item.task.id for item in block}), 1)


if __name__ == "__main__":
    unittest.main()
