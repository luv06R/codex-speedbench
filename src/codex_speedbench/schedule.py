from __future__ import annotations

import random
import uuid
from collections.abc import Sequence

from .models import BenchmarkTask, TrialSpec


def make_schedule(
    models: Sequence[str],
    tasks: Sequence[BenchmarkTask],
    *,
    runs: int,
    warmups: int,
    seed: int,
) -> list[TrialSpec]:
    """Create blocked, interleaved trials with position-balanced model order.

    Each task gets a seeded random base permutation. Consecutive rounds rotate
    that permutation, so over every complete cycle each model appears exactly
    once in every within-block position. The base order is reversed between
    cycles to reduce repeated carryover patterns while preserving balance.
    """
    if runs < 1:
        raise ValueError("runs must be at least 1")
    if warmups < 0:
        raise ValueError("warmups cannot be negative")
    if not models:
        raise ValueError("at least one model is required")
    if not tasks:
        raise ValueError("at least one task is required")

    rng = random.Random(seed)
    model_bases: dict[str, list[str]] = {}
    task_offsets: dict[str, int] = {}
    for task in tasks:
        base = list(models)
        rng.shuffle(base)
        model_bases[task.id] = base
        task_offsets[task.id] = rng.randrange(len(base))

    result: list[TrialSpec] = []
    total_rounds = warmups + runs

    for round_index in range(total_rounds):
        warmup = round_index < warmups
        repetition = round_index if warmup else round_index - warmups
        task_order = list(tasks)
        rng.shuffle(task_order)

        for task in task_order:
            base = model_bases[task.id]
            cycle = repetition // len(base)
            oriented = list(reversed(base)) if cycle % 2 else list(base)
            shift = (repetition + task_offsets[task.id]) % len(oriented)
            model_order = oriented[shift:] + oriented[:shift]

            for model in model_order:
                result.append(
                    TrialSpec(
                        model=model,
                        task=task,
                        repetition=repetition,
                        warmup=warmup,
                        sequence_index=len(result),
                        nonce=uuid.UUID(int=rng.getrandbits(128)).hex,
                    )
                )
    return result
