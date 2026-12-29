#!/usr/bin/env python3
"""Synchronize two hypervec_eval processes and aggregate their v2 reports.

Both children load inputs and warm up independently.  The runner creates their
shared start gate only after both ready files exist, waits for both done files
and successful exits, then validates and aggregates the two JSON reports.

``aggregate_reports`` performs no file, clock, or process operations, so its
measurement arithmetic and rejection rules can be tested with synthetic data.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

REPORT_FORMAT = "hypervec-eval-report-v2"
DEFAULT_MIN_OVERLAP_FRACTION = 0.5
POLL_INTERVAL_SECONDS = 0.02
TERMINATE_GRACE_SECONDS = 5.0


class AggregationError(ValueError):
    """Two reports cannot be aggregated without inventing or losing data."""


class RunnerError(RuntimeError):
    """Process synchronization, child execution, or report I/O failed."""


def _object(value: Any, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise AggregationError(f"{location} must be a JSON object")
    return value


def _field(mapping: dict[str, Any], key: str, location: str) -> Any:
    if key not in mapping:
        raise AggregationError(f"{location}.{key} is required")
    return mapping[key]


def _integer(value: Any, location: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AggregationError(f"{location} must be an integer, got {value!r}")
    if value < minimum:
        raise AggregationError(f"{location} must be >= {minimum}, got {value}")
    return value


def _number(value: Any, location: str, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AggregationError(f"{location} must be a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise AggregationError(f"{location} must be finite, got {value!r}")
    if result < minimum:
        raise AggregationError(f"{location} must be >= {minimum}, got {value}")
    return result


def _section(report: dict[str, Any], name: str, prefix: str) -> dict[str, Any]:
    return _object(_field(report, name, prefix), f"{prefix}.{name}")


def _nearest_rank(samples: Sequence[float], percentile: float) -> float:
    """Return nearest rank ceil(percentile * N), matching hypervec_eval."""
    if not samples:
        raise AggregationError("cannot calculate a percentile of zero samples")
    ordered = sorted(samples)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return ordered[rank - 1]


def _extract_report(value: Any, index: int) -> dict[str, Any]:
    prefix = f"process {index}"
    report = _object(value, f"{prefix} report")
    if report.get("format") != REPORT_FORMAT:
        raise AggregationError(
            f"{prefix}.format must be {REPORT_FORMAT!r}, got {report.get('format')!r}"
        )
    if "search_sweep" in report:
        raise AggregationError(
            f"{prefix} contains search_sweep; barriers require one non-sweep parameter point"
        )

    workload = _section(report, "workload", prefix)
    execution = _section(report, "execution", prefix)
    metrics = _section(report, "metrics", prefix)
    artifacts = _section(report, "artifacts", prefix)
    resources = _section(report, "resources", prefix)
    rerank = _section(report, "rerank", prefix)

    query_count = _integer(
        _field(workload, "query_count", f"{prefix}.workload"),
        f"{prefix}.workload.query_count", 1,
    )
    k = _integer(
        _field(workload, "k", f"{prefix}.workload"),
        f"{prefix}.workload.k", 1,
    )
    metric = _field(workload, "semantic_metric", f"{prefix}.workload")
    if not isinstance(metric, str) or not metric:
        raise AggregationError(f"{prefix}.workload.semantic_metric must be a non-empty string")
    measured_runs = _integer(
        _field(execution, "measured_runs", f"{prefix}.execution"),
        f"{prefix}.execution.measured_runs", 1,
    )
    concurrency = _integer(
        _field(execution, "concurrency", f"{prefix}.execution"),
        f"{prefix}.execution.concurrency", 1,
    )
    parameters = _field(execution, "search_parameters", f"{prefix}.execution")
    if not isinstance(parameters, list) or not all(isinstance(p, str) for p in parameters):
        raise AggregationError(f"{prefix}.execution.search_parameters must be an array of strings")

    recall = _number(
        _field(metrics, "recall_at_k", f"{prefix}.metrics"),
        f"{prefix}.metrics.recall_at_k",
    )
    if recall > 1.0:
        raise AggregationError(f"{prefix}.metrics.recall_at_k must be <= 1, got {recall}")
    qps = _number(
        _field(metrics, "queries_per_second", f"{prefix}.metrics"),
        f"{prefix}.metrics.queries_per_second",
    )
    start_ns = _integer(
        _field(metrics, "measured_start_unix_ns", f"{prefix}.metrics"),
        f"{prefix}.metrics.measured_start_unix_ns",
    )
    end_ns = _integer(
        _field(metrics, "measured_end_unix_ns", f"{prefix}.metrics"),
        f"{prefix}.metrics.measured_end_unix_ns",
    )
    if end_ns <= start_ns:
        raise AggregationError(
            f"{prefix} measurement window needs end > start, got [{start_ns}, {end_ns}]"
        )

    if "latency_samples_ms" not in metrics:
        raise AggregationError(
            f"{prefix}.metrics.latency_samples_ms is required; run hypervec_eval "
            "with --latency-samples"
        )
    raw_samples = metrics["latency_samples_ms"]
    if not isinstance(raw_samples, list):
        raise AggregationError(f"{prefix}.metrics.latency_samples_ms must be an array")
    if not raw_samples:
        raise AggregationError(f"{prefix}.metrics.latency_samples_ms must not be empty")
    samples = [
        _number(sample, f"{prefix}.metrics.latency_samples_ms[{position}]")
        for position, sample in enumerate(raw_samples)
    ]

    batch = _object(
        _field(metrics, "batch_latency_ms", f"{prefix}.metrics"),
        f"{prefix}.metrics.batch_latency_ms",
    )
    batch_location = f"{prefix}.metrics.batch_latency_ms"
    batch_size = _integer(
        _field(batch, "query_batch_size", batch_location),
        f"{batch_location}.query_batch_size", 1,
    )
    sample_count = _integer(
        _field(batch, "sample_count", batch_location),
        f"{batch_location}.sample_count", 1,
    )
    if sample_count != len(samples):
        raise AggregationError(
            f"{batch_location}.sample_count is {sample_count}, but "
            f"{prefix}.metrics.latency_samples_ms contains {len(samples)} samples"
        )
    for name in ("p50", "p95", "p99"):
        _number(_field(batch, name, batch_location), f"{batch_location}.{name}")

    hashes = {}
    for name in ("index", "queries", "ground_truth"):
        location = f"{prefix}.artifacts.{name}"
        artifact = _object(_field(artifacts, name, f"{prefix}.artifacts"), location)
        sha256 = _field(artifact, "sha256", location)
        if not isinstance(sha256, str) or not sha256:
            raise AggregationError(f"{location}.sha256 must be a non-empty string")
        hashes[name] = sha256

    enabled = _field(rerank, "enabled", f"{prefix}.rerank")
    if not isinstance(enabled, bool):
        raise AggregationError(f"{prefix}.rerank.enabled must be a boolean")
    candidates = _integer(
        _field(rerank, "candidates", f"{prefix}.rerank"),
        f"{prefix}.rerank.candidates",
    )
    rerank_sha256 = None
    if enabled:
        location = f"{prefix}.rerank.exact_base"
        exact_base = _object(_field(rerank, "exact_base", f"{prefix}.rerank"), location)
        rerank_sha256 = _field(exact_base, "sha256", location)
        if not isinstance(rerank_sha256, str) or not rerank_sha256:
            raise AggregationError(f"{location}.sha256 must be a non-empty string")

    index_rss = _integer(
        _field(resources, "index_load_rss_delta_bytes", f"{prefix}.resources"),
        f"{prefix}.resources.index_load_rss_delta_bytes",
    )
    peak_rss = _integer(
        _field(resources, "peak_rss_bytes", f"{prefix}.resources"),
        f"{prefix}.resources.peak_rss_bytes",
    )
    return {
        "report": report, "query_count": query_count, "k": k, "metric": metric,
        "measured_runs": measured_runs, "concurrency": concurrency,
        "parameters": tuple(parameters), "recall": recall, "qps": qps,
        "start_ns": start_ns, "end_ns": end_ns, "samples": samples,
        "batch": batch, "batch_size": batch_size, "hashes": hashes,
        "rerank_enabled": enabled, "rerank_candidates": candidates,
        "rerank_sha256": rerank_sha256, "index_rss": index_rss,
        "peak_rss": peak_rss, "resources": resources,
    }

def _require_same(first: Any, second: Any, field: str) -> None:
    if first != second:
        raise AggregationError(
            f"process reports disagree on {field}: {first!r} != {second!r}"
        )


def aggregate_reports(
    reports: Sequence[dict[str, Any]],
    *,
    min_overlap_fraction: float = DEFAULT_MIN_OVERLAP_FRACTION,
) -> dict[str, Any]:
    """Validate and aggregate exactly two single-point eval v2 reports.

    The aggregate window is ``max(end) - min(start)``.  Overlap is a separate
    validity requirement: the positive intersection must cover at least
    ``min_overlap_fraction`` of the longer individual window.  Aggregate QPS
    divides total measured queries by the aggregate window; child QPS values
    are retained in ``process_metrics`` and are never added together.
    """
    if isinstance(min_overlap_fraction, bool) or not isinstance(
        min_overlap_fraction, (int, float)
    ):
        raise AggregationError("min_overlap_fraction must be a number")
    if not math.isfinite(min_overlap_fraction) or not 0 <= min_overlap_fraction <= 1:
        raise AggregationError("min_overlap_fraction must be between 0 and 1")
    if len(reports) != 2:
        raise AggregationError(f"exactly two reports are required, got {len(reports)}")

    processes = [_extract_report(report, index) for index, report in enumerate(reports)]
    first, second = processes
    for key, field in (
        ("query_count", "workload.query_count"),
        ("k", "workload.k"),
        ("metric", "workload.semantic_metric"),
        ("measured_runs", "execution.measured_runs"),
        ("parameters", "execution.search_parameters"),
        ("batch_size", "metrics.batch_latency_ms.query_batch_size"),
        ("rerank_enabled", "rerank.enabled"),
        ("rerank_candidates", "rerank.candidates"),
        ("rerank_sha256", "rerank.exact_base.sha256"),
    ):
        _require_same(first[key], second[key], field)
    for artifact in ("index", "queries", "ground_truth"):
        _require_same(
            first["hashes"][artifact], second["hashes"][artifact],
            f"artifacts.{artifact}.sha256",
        )

    common_start = min(process["start_ns"] for process in processes)
    common_end = max(process["end_ns"] for process in processes)
    overlap_ns = min(process["end_ns"] for process in processes) - max(
        process["start_ns"] for process in processes
    )
    longest_ns = max(process["end_ns"] - process["start_ns"] for process in processes)
    overlap_fraction = overlap_ns / longest_ns
    if overlap_ns <= 0 or overlap_fraction < min_overlap_fraction:
        windows = [[p["start_ns"], p["end_ns"]] for p in processes]
        raise AggregationError(
            "measurement windows have insufficient overlap: "
            f"overlap_ns={overlap_ns}, longest_window_ns={longest_ns}, "
            f"fraction={overlap_fraction:.6f}, required>={min_overlap_fraction:.6f}, "
            f"windows={windows}"
        )

    elapsed_seconds = (common_end - common_start) / 1_000_000_000.0
    measured_queries = [p["query_count"] * p["measured_runs"] for p in processes]
    total_queries = sum(measured_queries)
    samples = first["samples"] + second["samples"]

    result = copy.deepcopy(first["report"])
    execution = result["execution"]
    execution["concurrency"] = sum(p["concurrency"] for p in processes)
    execution["processes"] = 2
    execution["process_threads"] = [p["concurrency"] for p in processes]

    metrics = result["metrics"]
    metrics["recall_at_k"] = sum(
        process["recall"] * count for process, count in zip(processes, measured_queries)
    ) / total_queries
    metrics["elapsed_seconds"] = elapsed_seconds
    metrics["mean_latency_ms"] = elapsed_seconds * 1000.0 / total_queries
    metrics["queries_per_second"] = total_queries / elapsed_seconds
    metrics["measured_start_unix_ns"] = common_start
    metrics["measured_end_unix_ns"] = common_end
    metrics["latency_samples_ms"] = samples
    metrics["batch_latency_ms"] = {
        "query_batch_size": first["batch_size"],
        "sample_count": len(samples),
        "percentile_method": "nearest-rank",
        "p50": _nearest_rank(samples, 0.50),
        "p95": _nearest_rank(samples, 0.95),
        "p99": _nearest_rank(samples, 0.99),
    }

    resources = result["resources"]
    resources["memory_scope"] = "process_sum"
    resources["index_load_rss_delta_bytes"] = sum(p["index_rss"] for p in processes)
    resources["peak_rss_bytes"] = sum(p["peak_rss"] for p in processes)

    result["process_metrics"] = []
    for index, process in enumerate(processes):
        result["process_metrics"].append({
            "process_index": index,
            "query_count": process["query_count"],
            "measured_runs": process["measured_runs"],
            "measured_query_count": measured_queries[index],
            "concurrency": process["concurrency"],
            "recall_at_k": process["recall"],
            "queries_per_second": process["qps"],
            "elapsed_seconds": (process["end_ns"] - process["start_ns"]) / 1e9,
            "measured_start_unix_ns": process["start_ns"],
            "measured_end_unix_ns": process["end_ns"],
            "batch_latency_ms": copy.deepcopy(process["batch"]),
            "resources": copy.deepcopy(process["resources"]),
        })
    return result


def _positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return parsed


def _nonnegative_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from error
    if parsed < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {value!r}")
    return parsed


def _overlap_fraction(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}") from error
    if not math.isfinite(parsed) or not 0 <= parsed <= 1:
        raise argparse.ArgumentTypeError("expected a finite number between 0 and 1")
    return parsed


def _command_prefix(value: str) -> tuple[str, ...]:
    try:
        arguments = tuple(shlex.split(value))
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid command prefix: {error}") from error
    if not arguments:
        raise argparse.ArgumentTypeError("command prefix must not be empty")
    return arguments

def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run two hypervec_eval processes on one index and one parameter point, "
            "synchronize measured runs, and write one aggregate eval v2 report. "
            "--latency-samples and --assume-read-only are always passed to children."
        ),
        epilog=(
            "--sweep is intentionally not supported.\n"
            "CPU/NUMA prefixes are split with shlex and executed without a shell:\n"
            "  --process-0-prefix \"numactl --physcpubind=0-31 --membind=0\" "
            "--process-1-prefix \"numactl --physcpubind=32-63 --membind=1\""
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--eval", "--eval-path", dest="eval_path", required=True, metavar="PATH",
        help="path to the hypervec_eval executable",
    )
    parser.add_argument("--index", required=True, metavar="PATH")
    parser.add_argument("--queries", required=True, metavar="PATH")
    parser.add_argument("--ground-truth", required=True, metavar="PATH")
    parser.add_argument(
        "--metric", required=True, choices=("l2", "inner_product", "cosine")
    )
    parser.add_argument("--k", type=_positive_integer, default=10, metavar="N")
    parser.add_argument("--warmup-runs", type=_nonnegative_integer, default=1, metavar="N")
    parser.add_argument("--measured-runs", type=_positive_integer, default=3, metavar="N")
    parser.add_argument("--label", help="label stored in child and aggregate reports")
    parser.add_argument(
        "--search-param", action="append", default=[], metavar="NAME=VALUE",
        help="runtime search parameter; repeat for multiple parameters",
    )
    parser.add_argument("--rerank-base", metavar="PATH")
    parser.add_argument("--rerank-candidates", type=_positive_integer, metavar="N")
    parser.add_argument(
        "--output", "--json-output", dest="output", required=True, metavar="PATH",
        help="aggregate JSON output path",
    )
    parser.add_argument(
        "--working-directory", metavar="PATH",
        help="child working directory; all passed paths are made absolute",
    )
    concurrency = parser.add_mutually_exclusive_group()
    concurrency.add_argument(
        "--concurrency", type=_positive_integer, default=32, metavar="N",
        help="query threads in each process (default: 32)",
    )
    concurrency.add_argument(
        "--process-threads", nargs=2, type=_positive_integer,
        metavar=("PROCESS_0", "PROCESS_1"),
        help="independent query-thread counts for the two processes",
    )
    parser.add_argument(
        "--gate-timeout-seconds", type=_positive_integer, default=120, metavar="N",
        help="child gate timeout and timeout for each runner wait phase (default: 120)",
    )
    parser.add_argument(
        "--min-overlap-fraction", type=_overlap_fraction,
        default=DEFAULT_MIN_OVERLAP_FRACTION, metavar="FRACTION",
        help="minimum intersection/longer-window ratio (default: 0.5)",
    )
    parser.add_argument(
        "--process-0-prefix", type=_command_prefix, default=(), metavar="COMMAND",
        help='process 0 prefix, e.g. "numactl --cpunodebind=0 --membind=0"',
    )
    parser.add_argument(
        "--process-1-prefix", type=_command_prefix, default=(), metavar="COMMAND",
        help="independent process 1 command prefix",
    )
    return parser


def _absolute_path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def _log_tail(path: Path, limit: int = 4000) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[-limit:]
    except OSError as error:
        return f"<cannot read log {path}: {error}>"


def _child_failure(
    index: int,
    process: subprocess.Popen,
    context: str,
    stderr_path: Path,
    stdout_path: Path,
) -> RunnerError:
    return RunnerError(
        f"process {index} exited with code {process.returncode} {context}\n"
        f"process {index} stderr (last 4000 characters):\n{_log_tail(stderr_path)}\n"
        f"process {index} stdout (last 4000 characters):\n{_log_tail(stdout_path)}"
    )


def _wait_for_files(
    paths: Sequence[Path],
    processes: Sequence[subprocess.Popen],
    stderr_paths: Sequence[Path],
    stdout_paths: Sequence[Path],
    timeout_seconds: int,
    description: str,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while True:
        if all(path.is_file() for path in paths):
            return
        for index, process in enumerate(processes):
            # A child may legitimately exit after writing its own done file
            # while the other child is still measuring.  Only an exit with its
            # own expected file missing is an early synchronization failure.
            if not paths[index].is_file() and process.poll() is not None:
                raise _child_failure(
                    index, process, f"while waiting for {description}",
                    stderr_paths[index], stdout_paths[index],
                )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            missing = [
                f"process {index}: {path}"
                for index, path in enumerate(paths) if not path.is_file()
            ]
            raise RunnerError(
                f"timed out after {timeout_seconds}s waiting for {description}; "
                f"missing files: {', '.join(missing)}"
            )
        time.sleep(min(POLL_INTERVAL_SECONDS, remaining))


def _wait_for_successful_exits(
    processes: Sequence[subprocess.Popen],
    stderr_paths: Sequence[Path],
    stdout_paths: Sequence[Path],
    timeout_seconds: int,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while True:
        for index, process in enumerate(processes):
            code = process.poll()
            if code is not None and code != 0:
                raise _child_failure(
                    index, process, "after measurement",
                    stderr_paths[index], stdout_paths[index],
                )
        if all(process.poll() is not None for process in processes):
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            running = [str(i) for i, p in enumerate(processes) if p.poll() is None]
            raise RunnerError(
                f"timed out after {timeout_seconds}s waiting for exits after done "
                f"files; still running: {', '.join(running)}"
            )
        time.sleep(min(POLL_INTERVAL_SECONDS, remaining))


def _terminate_processes(processes: Sequence[subprocess.Popen]) -> None:
    running = [process for process in processes if process.poll() is None]
    for process in running:
        with contextlib.suppress(OSError):
            process.terminate()
    deadline = time.monotonic() + TERMINATE_GRACE_SECONDS
    for process in running:
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                process.kill()
    for process in running:
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            process.wait(timeout=1.0)


def _load_report(path: Path, index: int) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as source:
            report = json.load(source)
    except FileNotFoundError as error:
        raise RunnerError(
            f"process {index} exited successfully but did not write JSON report {path}"
        ) from error
    except json.JSONDecodeError as error:
        raise RunnerError(f"process {index} wrote invalid JSON report {path}: {error}") from error
    except OSError as error:
        raise RunnerError(f"cannot read process {index} JSON report {path}: {error}") from error
    if not isinstance(report, dict):
        raise RunnerError(f"process {index} JSON report {path} must contain an object")
    return report

def run_dual_process(options: argparse.Namespace) -> dict[str, Any]:
    """Execute the configured dual-process run and write its aggregate report."""
    eval_path = _absolute_path(options.eval_path)
    if not eval_path.is_file():
        raise RunnerError(f"eval executable does not exist or is not a file: {eval_path}")
    input_paths = {
        "--index": _absolute_path(options.index),
        "--queries": _absolute_path(options.queries),
        "--ground-truth": _absolute_path(options.ground_truth),
    }
    for option, path in input_paths.items():
        if not path.is_file():
            raise RunnerError(f"{option} does not exist or is not a file: {path}")

    rerank_base = (
        _absolute_path(options.rerank_base) if options.rerank_base is not None else None
    )
    if (rerank_base is None) != (options.rerank_candidates is None):
        raise RunnerError("rerank requires both --rerank-base and --rerank-candidates")
    if rerank_base is not None:
        if not rerank_base.is_file():
            raise RunnerError(f"--rerank-base does not exist or is not a file: {rerank_base}")
        if options.rerank_candidates < options.k:
            raise RunnerError("--rerank-candidates must be >= --k")

    output_path = _absolute_path(options.output)
    if not output_path.parent.is_dir():
        raise RunnerError(f"output directory does not exist: {output_path.parent}")
    protected = set(input_paths.values())
    if rerank_base is not None:
        protected.add(rerank_base)
    if output_path in protected:
        raise RunnerError("aggregate JSON output must differ from all evaluation inputs")

    working_directory = (
        _absolute_path(options.working_directory)
        if options.working_directory is not None else Path.cwd().resolve()
    )
    if not working_directory.is_dir():
        raise RunnerError(f"working directory does not exist: {working_directory}")
    thread_counts = options.process_threads or [options.concurrency, options.concurrency]
    prefixes = (options.process_0_prefix, options.process_1_prefix)

    try:
        with tempfile.TemporaryDirectory(prefix="hypervec-dual-process-") as temporary:
            temp = Path(temporary)
            ready_paths = [temp / f"process-{index}.ready" for index in range(2)]
            done_paths = [temp / f"process-{index}.done" for index in range(2)]
            report_paths = [temp / f"process-{index}.json" for index in range(2)]
            stdout_paths = [temp / f"process-{index}.stdout" for index in range(2)]
            stderr_paths = [temp / f"process-{index}.stderr" for index in range(2)]
            gate_path = temp / "start.gate"
            processes: list[subprocess.Popen] = []

            with contextlib.ExitStack() as stack:
                try:
                    for index in range(2):
                        stdout_log = stack.enter_context(stdout_paths[index].open("wb"))
                        stderr_log = stack.enter_context(stderr_paths[index].open("wb"))
                        command = [
                            *prefixes[index], str(eval_path),
                            "--index", str(input_paths["--index"]),
                            "--queries", str(input_paths["--queries"]),
                            "--ground-truth", str(input_paths["--ground-truth"]),
                            "--metric", options.metric,
                            "--k", str(options.k),
                            "--warmup-runs", str(options.warmup_runs),
                            "--measured-runs", str(options.measured_runs),
                            # One query per call: the merged samples are then true
                            # single-query latencies, comparable with the main curve's
                            # p50/p95/p99 rather than whole-batch durations.
                            "--query-batch-size", "1",
                            "--concurrency", str(thread_counts[index]),
                            "--assume-read-only",
                            "--ready-file", str(ready_paths[index]),
                            "--start-gate", str(gate_path),
                            "--done-file", str(done_paths[index]),
                            "--gate-timeout-seconds", str(options.gate_timeout_seconds),
                            "--latency-samples",
                            "--json-output", str(report_paths[index]),
                        ]
                        if options.label is not None:
                            command.extend(("--label", options.label))
                        for parameter in options.search_param:
                            command.extend(("--search-param", parameter))
                        if rerank_base is not None:
                            command.extend((
                                "--rerank-base", str(rerank_base),
                                "--rerank-candidates", str(options.rerank_candidates),
                            ))
                        try:
                            processes.append(subprocess.Popen(
                                command, cwd=working_directory,
                                stdin=subprocess.DEVNULL,
                                stdout=stdout_log, stderr=stderr_log,
                            ))
                        except OSError as error:
                            raise RunnerError(
                                f"cannot start process {index} with command {command!r}: {error}"
                            ) from error

                    _wait_for_files(
                        ready_paths, processes, stderr_paths, stdout_paths,
                        options.gate_timeout_seconds, "both ready files",
                    )
                    try:
                        with gate_path.open("x", encoding="utf-8") as gate:
                            gate.write(f"{time.time_ns()}\n")
                    except FileExistsError as error:
                        raise RunnerError(f"start gate already exists: {gate_path}") from error
                    except OSError as error:
                        raise RunnerError(f"cannot create start gate {gate_path}: {error}") from error

                    _wait_for_files(
                        done_paths, processes, stderr_paths, stdout_paths,
                        options.gate_timeout_seconds, "both done files",
                    )
                    _wait_for_successful_exits(
                        processes, stderr_paths, stdout_paths, options.gate_timeout_seconds
                    )
                    reports = [_load_report(report_paths[i], i) for i in range(2)]
                    aggregate = aggregate_reports(
                        reports, min_overlap_fraction=options.min_overlap_fraction
                    )
                except BaseException:
                    _terminate_processes(processes)
                    raise

        try:
            output_path.write_text(
                json.dumps(aggregate, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        except OSError as error:
            raise RunnerError(f"cannot write aggregate JSON report {output_path}: {error}") from error
        return aggregate
    except AggregationError as error:
        raise RunnerError(f"cannot aggregate child reports: {error}") from error


def main(argv: Sequence[str] | None = None) -> int:
    options = build_argument_parser().parse_args(argv)
    try:
        aggregate = run_dual_process(options)
    except KeyboardInterrupt:
        print("dual_process_runner: interrupted; child processes were terminated", file=sys.stderr)
        return 130
    except RunnerError as error:
        print(f"dual_process_runner: error: {error}", file=sys.stderr)
        return 1

    metrics = aggregate["metrics"]
    print(f"json_output={_absolute_path(options.output)}")
    print(f"recall_at_k={metrics['recall_at_k']:.12g}")
    print(f"queries_per_second={metrics['queries_per_second']:.12g}")
    print(f"elapsed_seconds={metrics['elapsed_seconds']:.12g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
