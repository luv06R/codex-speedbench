from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import combinations
from statistics import fmean, pstdev
from typing import Any

from .models import RunRecord


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile, where q is between 0 and 100."""
    clean = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not clean:
        return None
    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    if len(clean) == 1:
        return clean[0]
    position = (len(clean) - 1) * (q / 100.0)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return clean[lower]
    fraction = position - lower
    return clean[lower] + (clean[upper] - clean[lower]) * fraction


def summarize_values(values: Iterable[float | int | None]) -> dict[str, float | int | None]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    return {
        "n": len(clean),
        "mean": fmean(clean),
        "std": pstdev(clean) if len(clean) > 1 else 0.0,
        "min": min(clean),
        "p50": percentile(clean, 50),
        "p95": percentile(clean, 95),
        "p99": percentile(clean, 99),
        "max": max(clean),
    }


def aggregate_records(
    records: Sequence[RunRecord],
    *,
    by_task: bool = False,
    include_warmups: bool = False,
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[RunRecord]] = defaultdict(list)
    for record in records:
        if record.warmup and not include_warmups:
            continue
        key = (record.backend, record.model_requested)
        if by_task:
            key += (record.task_id,)
        groups[key].append(record)

    rows: list[dict[str, Any]] = []
    for key, group in sorted(groups.items()):
        successes = [r for r in group if r.success]
        completed = [r for r in group if r.completed]
        row: dict[str, Any] = {
            "backend": key[0],
            "model": key[1],
            "task_id": key[2] if by_task else None,
            "samples": len(group),
            "completed": len(completed),
            "successes": len(successes),
            "success_rate": len(successes) / len(group) if group else 0.0,
        }
        metric_fields = {
            "e2e_ms": "e2e",
            "startup_ms": "startup",
            "first_text_ms": "first_text",
            "server_duration_ms": "server_duration",
            "reported_turn_ttft_ms": "reported_turn_ttft",
            "approximate_visible_tps": "visible_tps",
            "reported_nonreasoning_output_tps": "nonreasoning_tps",
            "visible_chars_per_s": "visible_chars_per_s",
            "input_tokens": "input_tokens",
            "cached_input_tokens": "cached_input_tokens",
            "cache_write_input_tokens": "cache_write_input_tokens",
            "output_tokens": "output_tokens",
            "reasoning_tokens": "reasoning_tokens",
        }
        # Latency/throughput only use successful, validated runs. Token counts can
        # still be useful on completed runs, but keeping one population makes the
        # comparison easier to audit.
        for field_name, prefix in metric_fields.items():
            summary = summarize_values(getattr(r, field_name) for r in successes)
            for stat, value in summary.items():
                row[f"{prefix}_{stat}"] = value
        read_records = [
            r for r in successes if r.input_tokens is not None and r.cached_input_tokens is not None
        ]
        write_records = [
            r
            for r in successes
            if r.input_tokens is not None and r.cache_write_input_tokens is not None
        ]
        cached = sum(r.cached_input_tokens for r in read_records)
        cache_writes = sum(r.cache_write_input_tokens for r in write_records)
        read_input = sum(r.input_tokens for r in read_records)
        write_input = sum(r.input_tokens for r in write_records)
        row["cache_usage_n"] = len(read_records)
        row["cache_read_n"] = len(read_records)
        row["cache_write_n"] = len(write_records)
        row["cache_hits"] = sum(r.cached_input_tokens > 0 for r in read_records)
        row["cache_hit_rate"] = row["cache_hits"] / len(read_records) if read_records else None
        row["cached_input_ratio"] = cached / read_input if read_input else None
        row["cache_write_input_ratio"] = cache_writes / write_input if write_input else None
        rows.append(row)
    return rows


_PAIRWISE_METRICS: tuple[tuple[str, str], ...] = (
    ("e2e_ms", "e2e"),
    ("first_text_ms", "first_text"),
    ("server_duration_ms", "server_duration"),
    ("reported_turn_ttft_ms", "reported_turn_ttft"),
)


def pairwise_comparisons(
    records: Sequence[RunRecord],
    *,
    model_order: Sequence[str] | None = None,
    bootstrap_samples: int = 2_000,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Return matched model comparisons using task/repetition pairs.

    Every candidate trial is paired with the baseline trial for the same
    backend, task, and measured repetition. Ratios are candidate / baseline,
    so values below 1.0 mean the candidate was faster. Confidence intervals
    are a deterministic percentile bootstrap over paired log-ratios.

    These intervals describe uncertainty in the observed benchmark sample;
    they do not account for future changes in routing, load, or model builds.
    """
    if bootstrap_samples < 0:
        raise ValueError("bootstrap_samples cannot be negative")

    measured = [record for record in records if not record.warmup]
    backends = sorted({record.backend for record in measured})
    rows: list[dict[str, Any]] = []

    for backend in backends:
        backend_records = [record for record in measured if record.backend == backend]
        observed_models = _ordered_unique(record.model_requested for record in backend_records)
        ordered_models = _merge_model_order(model_order, observed_models)
        indexes: dict[str, dict[str, dict[int, RunRecord]]] = {}
        for record in backend_records:
            indexes.setdefault(record.model_requested, {}).setdefault(record.task_id, {})[
                record.repetition
            ] = record

        for baseline_model, candidate_model in combinations(ordered_models, 2):
            baseline_tasks = indexes.get(baseline_model, {})
            candidate_tasks = indexes.get(candidate_model, {})
            for task_id in sorted(set(baseline_tasks) | set(candidate_tasks)):
                baseline_index = baseline_tasks.get(task_id, {})
                candidate_index = candidate_tasks.get(task_id, {})
                repetitions = sorted(set(baseline_index) | set(candidate_index))
                if not repetitions:
                    continue

                pairs = [
                    (baseline_index.get(repetition), candidate_index.get(repetition))
                    for repetition in repetitions
                ]
                both_success = sum(
                    base is not None
                    and candidate is not None
                    and base.success
                    and candidate.success
                    for base, candidate in pairs
                )
                baseline_only_success = sum(
                    base is not None
                    and base.success
                    and (candidate is None or not candidate.success)
                    for base, candidate in pairs
                )
                candidate_only_success = sum(
                    candidate is not None
                    and candidate.success
                    and (base is None or not base.success)
                    for base, candidate in pairs
                )
                neither_success = len(pairs) - (
                    both_success + baseline_only_success + candidate_only_success
                )

                for field_name, metric_name in _PAIRWISE_METRICS:
                    paired_values: list[tuple[float, float]] = []
                    for baseline_record, candidate_record in pairs:
                        if (
                            baseline_record is None
                            or candidate_record is None
                            or not baseline_record.success
                            or not candidate_record.success
                        ):
                            continue
                        baseline_value = _positive_finite(getattr(baseline_record, field_name))
                        candidate_value = _positive_finite(getattr(candidate_record, field_name))
                        if baseline_value is None or candidate_value is None:
                            continue
                        paired_values.append((baseline_value, candidate_value))

                    if not paired_values and metric_name != "e2e":
                        continue

                    ratios = [candidate / baseline for baseline, candidate in paired_values]
                    log_ratios = [math.log(ratio) for ratio in ratios]
                    deltas = [candidate - baseline for baseline, candidate in paired_values]
                    geometric_mean_ratio = math.exp(fmean(log_ratios)) if log_ratios else None
                    ci_low, ci_high = _bootstrap_geometric_mean_ci(
                        log_ratios,
                        samples=bootstrap_samples,
                        seed=_stable_seed(
                            seed,
                            backend,
                            task_id,
                            baseline_model,
                            candidate_model,
                            metric_name,
                        ),
                    )
                    faster = sum(candidate < baseline for baseline, candidate in paired_values)
                    ties = sum(candidate == baseline for baseline, candidate in paired_values)
                    paired_count = len(paired_values)

                    rows.append(
                        {
                            "backend": backend,
                            "task_id": task_id,
                            "baseline_model": baseline_model,
                            "candidate_model": candidate_model,
                            "metric": metric_name,
                            "trial_slots": len(pairs),
                            "shared_trials": sum(
                                base is not None and candidate is not None
                                for base, candidate in pairs
                            ),
                            "baseline_missing": sum(base is None for base, _ in pairs),
                            "candidate_missing": sum(candidate is None for _, candidate in pairs),
                            "both_success": both_success,
                            "baseline_only_success": baseline_only_success,
                            "candidate_only_success": candidate_only_success,
                            "neither_success": neither_success,
                            "paired_samples": paired_count,
                            "paired_coverage": paired_count / len(pairs),
                            "candidate_over_baseline_geomean": geometric_mean_ratio,
                            "candidate_over_baseline_ci95_low": ci_low,
                            "candidate_over_baseline_ci95_high": ci_high,
                            "candidate_savings_pct_geomean": (
                                (1.0 - geometric_mean_ratio) * 100.0
                                if geometric_mean_ratio is not None
                                else None
                            ),
                            "candidate_over_baseline_p50": percentile(ratios, 50),
                            "candidate_faster_rate": (
                                faster / paired_count if paired_count else None
                            ),
                            "tie_rate": ties / paired_count if paired_count else None,
                            "median_delta": percentile(deltas, 50),
                            "bootstrap_samples": bootstrap_samples,
                        }
                    )

    return rows


def _bootstrap_geometric_mean_ci(
    log_ratios: Sequence[float],
    *,
    samples: int,
    seed: int,
) -> tuple[float | None, float | None]:
    if not log_ratios:
        return None, None
    if len(log_ratios) < 2 or samples == 0:
        return None, None

    rng = random.Random(seed)
    count = len(log_ratios)
    estimates: list[float] = []
    for _ in range(samples):
        mean_log = sum(log_ratios[rng.randrange(count)] for _ in range(count)) / count
        estimates.append(math.exp(mean_log))
    return percentile(estimates, 2.5), percentile(estimates, 97.5)


def _stable_seed(seed: int, *parts: str) -> int:
    material = "\x1f".join([str(seed), *parts]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def _positive_finite(value: float | int | None) -> float | None:
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        return None
    return result


def _ordered_unique(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _merge_model_order(
    requested: Sequence[str] | None,
    observed: Sequence[str],
) -> list[str]:
    if requested is None:
        return list(observed)
    ordered = _ordered_unique(requested)
    ordered.extend(model for model in observed if model not in ordered)
    return ordered
