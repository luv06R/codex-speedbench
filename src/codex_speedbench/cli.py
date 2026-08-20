from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .helpers import apply_cache_mode, failure_reason, json_dumps
from .models import RunRecord, RunSettings
from .report import append_record, print_console_summary, write_reports
from .runners import create_runner
from .schedule import make_schedule
from .stats import aggregate_records
from .study import (
    build_study_manifest,
    execute_study,
    read_study_records,
    study_call_count,
    write_study_reports,
)
from .suite import built_in_suites, load_suite


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="codex-speedbench",
        description=(
            "Benchmark Codex agent latency (SDK or CLI) and direct OpenAI Responses "
            "streaming with reproducible schedules and percentile reports."
        ),
    )
    parser.add_argument("--version", action="version", version=_tool_version())
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="run a benchmark suite")
    run_parser.add_argument(
        "--backend",
        required=True,
        choices=["codex-sdk", "codex-cli", "responses"],
        help="measurement layer to exercise",
    )
    run_parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        metavar="MODEL",
        help="one or more model IDs; comma-separated values are also accepted",
    )
    run_parser.add_argument(
        "--suite",
        default="quick",
        help=f"built-in suite ({', '.join(built_in_suites())}) or JSON path",
    )
    run_parser.add_argument(
        "--runs", type=int, default=7, help="measured repetitions per model/task"
    )
    run_parser.add_argument(
        "--warmups", type=int, default=1, help="discarded warmups per model/task"
    )
    run_parser.add_argument(
        "--seed", type=int, default=20260819, help="schedule randomization seed"
    )
    run_parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=2_000,
        help="resamples for matched pairwise 95%% intervals; use 0 to disable",
    )
    run_parser.add_argument(
        "--effort",
        choices=["none", "minimal", "low", "medium", "high", "xhigh"],
        default="low",
        help="reasoning effort (default: low)",
    )
    run_parser.add_argument(
        "--no-effort",
        action="store_true",
        help="omit the reasoning-effort parameter entirely",
    )
    run_parser.add_argument("--service-tier", default=None, help="requested service tier")
    run_parser.add_argument(
        "--verbosity",
        choices=["low", "medium", "high"],
        default=None,
        help="model text verbosity where supported",
    )
    run_parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help="maximum generated tokens (Responses backend only)",
    )
    run_parser.add_argument("--timeout", type=float, default=300.0, metavar="SECONDS")
    run_parser.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="workspace to expose to Codex; default is a clean directory inside --output-dir",
    )
    run_parser.add_argument(
        "--cache-mode",
        choices=["allow", "bust"],
        default="allow",
        help="allow normal prompt caching or vary the user prompt prefix per trial",
    )
    run_parser.add_argument(
        "--thread-mode",
        choices=["fresh", "continued"],
        default="fresh",
        help="start each SDK trial fresh or continue one thread per model",
    )
    run_parser.add_argument(
        "--store-output",
        action="store_true",
        help="store full model text in runs.jsonl (hash and character count are always stored)",
    )
    run_parser.add_argument(
        "--inherit-codex-config",
        action="store_true",
        help="for codex-cli, load normal user config/rules instead of isolating them",
    )
    run_parser.add_argument("--codex-bin", default="codex", help="Codex executable path/name")
    run_parser.add_argument(
        "--api-base-url",
        default=None,
        help="Responses-compatible base URL (responses backend only)",
    )
    run_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="report directory; defaults to ./benchmarks/<UTC timestamp>-<backend>",
    )
    run_parser.add_argument("--quiet", action="store_true", help="suppress per-trial progress")
    run_parser.set_defaults(func=command_run)

    models_parser = subparsers.add_parser("models", help="list models visible to a backend")
    models_parser.add_argument(
        "--backend", required=True, choices=["codex-sdk", "codex-cli", "responses"]
    )
    models_parser.add_argument("--filter", default=None, help="case-insensitive ID filter")
    models_parser.add_argument("--json", action="store_true", help="print full JSON")
    models_parser.add_argument("--timeout", type=float, default=120.0)
    models_parser.add_argument("--workdir", type=Path, default=Path.cwd())
    models_parser.add_argument("--codex-bin", default="codex")
    models_parser.add_argument("--api-base-url", default=None)
    models_parser.set_defaults(func=command_models)

    suites_parser = subparsers.add_parser("suites", help="list built-in benchmark suites")
    suites_parser.set_defaults(func=command_suites)

    doctor_parser = subparsers.add_parser(
        "doctor", help="check local prerequisites without making a model request"
    )
    doctor_parser.add_argument("--codex-bin", default="codex")
    doctor_parser.add_argument("--json", action="store_true")
    doctor_parser.set_defaults(func=command_doctor)

    study_parser = subparsers.add_parser("study", help="run the staged all-model SDK study")
    study_parser.add_argument("--models", nargs="+", default=["all"])
    study_parser.add_argument("--baseline-runs", type=int, default=3)
    study_parser.add_argument("--anchor-model", default="gpt-5.6-luna")
    study_parser.add_argument(
        "--effort-models",
        nargs="+",
        default=["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.4-mini"],
    )
    study_parser.add_argument("--probe-only", action="append", default=[])
    study_parser.add_argument("--seed", type=int, default=20260820)
    study_parser.add_argument("--call-budget", type=int, default=76)
    study_parser.add_argument("--timeout", type=float, default=300.0)
    study_parser.add_argument("--dry-run", action="store_true")
    study_parser.add_argument("--resume", action="store_true")
    study_parser.add_argument("--output-dir", type=Path)
    study_parser.add_argument("--quiet", action="store_true")
    study_parser.set_defaults(func=command_study)

    return parser


def command_run(args: argparse.Namespace) -> int:
    models = _parse_models(args.models)
    if not models:
        raise ValueError("--models did not contain any model IDs")
    if args.runs < 1 or args.warmups < 0:
        raise ValueError("--runs must be >= 1 and --warmups must be >= 0")
    if args.timeout <= 0:
        raise ValueError("--timeout must be positive")
    if args.bootstrap_samples < 0:
        raise ValueError("--bootstrap-samples must be >= 0")
    if args.max_output_tokens is not None and args.max_output_tokens < 1:
        raise ValueError("--max-output-tokens must be positive")
    if args.max_output_tokens is not None and args.backend != "responses":
        raise ValueError("--max-output-tokens is only supported by the responses backend")

    suite_name, tasks, suite_metadata = load_suite(args.suite)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else (Path.cwd() / "benchmarks" / f"{timestamp}-{args.backend}").resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.workdir is None:
        workdir = output_dir / "workspace"
        workdir.mkdir(parents=True, exist_ok=True)
    else:
        workdir = args.workdir.expanduser().resolve()
        if not workdir.is_dir():
            raise ValueError(f"workdir does not exist or is not a directory: {workdir}")

    user_config_policy = _user_config_policy(
        args.backend,
        inherit_codex_config=args.inherit_codex_config,
    )
    settings = RunSettings(
        backend=args.backend,
        effort=None if args.no_effort else args.effort,
        service_tier=args.service_tier,
        verbosity=args.verbosity,
        max_output_tokens=args.max_output_tokens,
        timeout_s=args.timeout,
        workdir=workdir,
        cache_mode=args.cache_mode,
        thread_mode=args.thread_mode,
        store_output=args.store_output,
        isolate_codex_config=user_config_policy == "isolated",
        executable=args.codex_bin,
        api_base_url=args.api_base_url,
    )

    raw_path = output_dir / "runs.jsonl"
    raw_path.write_text("", encoding="utf-8")

    benchmark_id = f"{timestamp}-{uuid.uuid4().hex[:8]}"
    schedule = make_schedule(
        models,
        tasks,
        runs=args.runs,
        warmups=args.warmups,
        seed=args.seed,
    )
    metadata: dict[str, Any] = {
        "benchmark_id": benchmark_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backend": args.backend,
        "models": models,
        "suite": suite_metadata,
        "runs_per_model_task": args.runs,
        "warmups_per_model_task": args.warmups,
        "seed": args.seed,
        "pairwise_bootstrap_samples": args.bootstrap_samples,
        "settings": {
            "effort": settings.effort,
            "service_tier": settings.service_tier,
            "verbosity": settings.verbosity,
            "max_output_tokens": settings.max_output_tokens,
            "timeout_s": settings.timeout_s,
            "workdir": str(settings.workdir),
            "cache_mode": settings.cache_mode,
            "thread_mode": settings.thread_mode,
            "store_output": settings.store_output,
            "isolate_codex_config": settings.isolate_codex_config,
            "user_config_policy": user_config_policy,
            "executable": settings.executable,
            "api_base_url": settings.api_base_url,
        },
        "methodology": {
            "model_order": "seeded blocked Latin rotation; position-balanced within task",
            "fresh_thread_per_trial": args.backend == "codex-cli"
            or (args.backend == "codex-sdk" and settings.thread_mode == "fresh"),
            "warmups_excluded_from_summary": True,
            "matched_pairwise_comparisons": (
                "same backend/task/repetition; candidate/baseline log-ratio bootstrap"
            ),
            "pairwise_bootstrap_samples": args.bootstrap_samples,
            "automatic_api_retries": False if args.backend == "responses" else "backend-controlled",
            "cache_bust_scope": (
                "unique fixed-length nonce prepended to user prompt; "
                "hidden/system-prefix caching may remain"
                if settings.cache_mode == "bust"
                else "normal backend caching allowed"
            ),
        },
    }

    records: list[RunRecord] = []
    interrupted = False
    try:
        with create_runner(settings) as runner:
            total = len(schedule)
            for index, spec in enumerate(schedule, 1):
                phase = "warmup" if spec.warmup else "measure"
                if not args.quiet:
                    print(
                        f"[{index:>3}/{total}] {phase:<7} model={spec.model} task={spec.task.id}",
                        flush=True,
                    )
                prompt = apply_cache_mode(spec.task.prompt, settings.cache_mode, spec.nonce)
                record = runner.run_trial(
                    benchmark_id=benchmark_id,
                    spec=spec,
                    prompt=prompt,
                )
                records.append(record)
                append_record(raw_path, record)
                if not args.quiet:
                    outcome = "ok" if record.success else "FAIL"
                    e2e = f"{record.e2e_ms:.1f} ms" if record.e2e_ms is not None else "n/a"
                    first = (
                        f"{record.first_text_ms:.1f} ms"
                        if record.first_text_ms is not None
                        else "n/a"
                    )
                    reason = f" reason={failure_reason(record)}" if not record.success else ""
                    print(
                        f"          {outcome:<4} e2e={e2e} first_text={first}{reason}",
                        flush=True,
                    )
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted; writing reports for completed trials.", file=sys.stderr)
    finally:
        metadata["interrupted"] = interrupted
        paths = write_reports(output_dir, records, metadata)

    rows = aggregate_records(records, by_task=True)
    print()
    print_console_summary(rows)
    print(f"\nReport: {paths['report_md']}")
    print(f"Raw runs: {paths['raw_jsonl']}")

    return _run_exit_code(records, interrupted=interrupted)


def command_models(args: argparse.Namespace) -> int:
    settings = RunSettings(
        backend=args.backend,
        timeout_s=args.timeout,
        workdir=args.workdir.expanduser().resolve(),
        executable=args.codex_bin,
        api_base_url=args.api_base_url,
    )
    with create_runner(settings) as runner:
        rows = runner.list_models()
    if args.filter:
        needle = args.filter.casefold()
        rows = [
            row
            for row in rows
            if needle in str(row.get("id", "")).casefold()
            or needle in str(row.get("model", "")).casefold()
        ]
    if args.json:
        print(json_dumps(rows, pretty=True))
    else:
        for row in rows:
            model_id = row.get("model") or row.get("id")
            suffix = ""
            efforts = row.get("supported_reasoning_efforts")
            if efforts:
                suffix = "  efforts=" + ",".join(str(v) for v in efforts)
            print(f"{model_id}{suffix}")
    return 0


def command_suites(args: argparse.Namespace) -> int:
    del args
    for name in built_in_suites():
        suite_name, tasks, metadata = load_suite(name)
        description = metadata.get("description") or ""
        print(f"{suite_name:<12} {len(tasks)} tasks  {description}")
    return 0


def command_study(args: argparse.Namespace) -> int:
    if args.baseline_runs < 1 or args.call_budget < 1 or args.timeout <= 0:
        raise ValueError("baseline runs, call budget, and timeout must be positive")
    if not args.dry_run and args.output_dir is None:
        raise ValueError("--output-dir is required unless --dry-run is used")

    output_dir = args.output_dir.expanduser().resolve() if args.output_dir else None
    if args.resume:
        if output_dir is None or not (output_dir / "manifest.json").exists():
            raise ValueError("--resume requires an existing study manifest")
        manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    else:
        settings = RunSettings(backend="codex-sdk", timeout_s=args.timeout, workdir=Path.cwd())
        with create_runner(settings) as runner:
            catalog = runner.list_models()
        requested: str | list[str] = "all" if args.models == ["all"] else _parse_models(args.models)
        manifest = build_study_manifest(
            catalog,
            models=requested,
            baseline_runs=args.baseline_runs,
            anchor_model=args.anchor_model,
            probe_only=set(args.probe_only),
            effort_models=tuple(args.effort_models),
            seed=args.seed,
            call_budget=args.call_budget,
        )

    counts = {
        phase: sum(stage["phase"] == phase for stage in manifest["stages"])
        for phase in ("stable_baseline", "availability", "model_switch", "effort_switch")
    }
    print(f"Study {manifest['study_id']}: {study_call_count(manifest)} planned calls")
    print("  " + ", ".join(f"{phase}={count}" for phase, count in counts.items()))
    if args.dry_run:
        return 0

    result = execute_study(
        manifest,
        output_dir,
        resume=args.resume,
        timeout_s=args.timeout,
        quiet=args.quiet,
    )
    (output_dir / "catalog.json").write_text(
        json_dumps(manifest["catalog"], pretty=True) + "\n", encoding="utf-8"
    )
    paths = write_study_reports(
        output_dir, manifest, read_study_records(output_dir / "runs.jsonl"), result.skipped_stages
    )
    print(f"Attempted: {result.attempted_calls}/{manifest['call_budget']}")
    print(f"Report: {paths['report_md']}")
    records = read_study_records(output_dir / "runs.jsonl")
    probes = set(manifest["probe_only"])
    return 2 if any(not r.success and r.model_requested not in probes for r in records) else 0


def command_doctor(args: argparse.Namespace) -> int:
    codex_path = shutil.which(args.codex_bin)
    codex_version = None
    codex_login_status = None
    if codex_path:
        codex_version = _subprocess_text([codex_path, "--version"], timeout=20)
        codex_login_status = _subprocess_text([codex_path, "login", "status"], timeout=30)

    result = {
        "python": {
            "version": sys.version.split()[0],
            "supported": sys.version_info >= (3, 10),
            "executable": sys.executable,
        },
        "packages": {
            "codex-speedbench": _package_version("codex-speedbench"),
            "openai-codex": _package_version("openai-codex"),
            "openai": _package_version("openai"),
        },
        "codex": {
            "path": codex_path,
            "version": codex_version,
            "login_status": codex_login_status,
        },
        "environment": {
            "OPENAI_API_KEY_set": bool(os.environ.get("OPENAI_API_KEY")),
            "CODEX_API_KEY_set": bool(os.environ.get("CODEX_API_KEY")),
        },
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        supported = "yes" if result["python"]["supported"] else "NO"
        print(f"Python >=3.10: {supported} ({result['python']['version']})")
        print(f"openai-codex: {result['packages']['openai-codex'] or 'not installed'}")
        print(f"openai:       {result['packages']['openai'] or 'not installed'}")
        print(f"Codex CLI:    {codex_version or 'not found'}")
        print(f"Codex auth:   {codex_login_status or 'unknown'}")
        print(
            "OPENAI_API_KEY: "
            + ("set" if result["environment"]["OPENAI_API_KEY_set"] else "not set")
        )
    problems = []
    if not result["python"]["supported"]:
        problems.append("python")
    if (
        not codex_path
        and not result["packages"]["openai"]
        and not result["packages"]["openai-codex"]
    ):
        problems.append("no backend dependency")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _parse_models(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        for piece in value.split(","):
            model = piece.strip()
            if model and model not in seen:
                seen.add(model)
                result.append(model)
    return result


def _user_config_policy(backend: str, *, inherit_codex_config: bool) -> str:
    if backend == "codex-cli" and not inherit_codex_config:
        return "isolated"
    return "inherited"


def _run_exit_code(records: list[RunRecord], *, interrupted: bool) -> int:
    if interrupted:
        return 130
    measured = [record for record in records if not record.warmup]
    return 0 if measured and all(record.success for record in measured) else 2


def _subprocess_text(command: list[str], *, timeout: float) -> str | None:
    try:
        proc = subprocess.run(
            command,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
        text = proc.stdout.strip()
        return text or None
    except (OSError, subprocess.SubprocessError):
        return None


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _tool_version() -> str:
    installed = _package_version("codex-speedbench")
    if installed:
        return installed
    try:
        from . import __version__

        return __version__
    except ImportError:
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
