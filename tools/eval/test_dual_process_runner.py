#!/usr/bin/env python3
"""Synthetic unit and end-to-end tests for dual_process_runner.py.

No test in this file measures or claims real HyperVec performance.  The fake
eval executable exists only to exercise files, process synchronization, and
JSON aggregation.
"""

import copy
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest


sys.dont_write_bytecode = True

import dual_process_runner as runner


SCRIPT = Path(__file__).with_name("dual_process_runner.py")
NS = 1_000_000_000


def synthetic_report(process_index):
    """Return one internally consistent, deliberately synthetic v2 report."""
    samples = [float(value) for value in range(1 + 10 * process_index, 11 + 10 * process_index)]
    recalls = (0.75, 0.5)
    index_rss = (1000, 3000)[process_index]
    peak_rss = (2000, 5000)[process_index]
    start_ns = (1 + process_index) * NS
    end_ns = (4 + process_index) * NS
    measured_queries = 200
    elapsed_seconds = 3.0
    return {
        "format": "hypervec-eval-report-v2",
        "library_version": "synthetic-test-data",
        "label": "synthetic-dual",
        "index": {
            "format_name": "SyntheticIndex",
            "parameter_family": "synthetic",
        },
        "rerank": {
            "enabled": False,
            "candidates": 0,
            "exact_base": None,
        },
        "workload": {
            "query_count": 100,
            "k": 10,
            "semantic_metric": "l2",
        },
        "execution": {
            "warmup_runs": 1,
            "measured_runs": 2,
            "search_parameters": ["ef_search=64"],
            "concurrency": 32,
            "environment": {
                "omp_max_threads": 32,
                "hardware_concurrency": 64,
            },
        },
        "artifacts": {
            "index": {"sha256": "1" * 64},
            "queries": {"sha256": "2" * 64},
            "ground_truth": {"sha256": "3" * 64},
        },
        "resources": {
            "memory_scope": "process",
            "index_load_rss_delta_bytes": index_rss,
            "peak_rss_bytes": peak_rss,
        },
        "metrics": {
            "recall_at_k": recalls[process_index],
            "elapsed_seconds": elapsed_seconds,
            "mean_latency_ms": elapsed_seconds * 1000.0 / measured_queries,
            "queries_per_second": measured_queries / elapsed_seconds,
            "measured_start_unix_ns": start_ns,
            "measured_end_unix_ns": end_ns,
            "latency_samples_ms": samples,
            "batch_latency_ms": {
                "query_batch_size": 20,
                "sample_count": len(samples),
                "percentile_method": "nearest-rank",
                "p50": samples[4],
                "p95": samples[9],
                "p99": samples[9],
            },
        },
    }


class AggregateReportsTest(unittest.TestCase):
    def setUp(self):
        self.reports = [synthetic_report(0), synthetic_report(1)]

    def assert_rejected(self, field, mutate):
        reports = copy.deepcopy(self.reports)
        mutate(reports)
        with self.assertRaisesRegex(runner.AggregationError, re.escape(field)):
            runner.aggregate_reports(reports)

    def test_exact_window_qps_recall_percentiles_and_memory(self):
        original = copy.deepcopy(self.reports)
        aggregate = runner.aggregate_reports(self.reports)

        # Inputs are not modified by the pure aggregation function.
        self.assertEqual(self.reports, original)
        self.assertEqual(aggregate["format"], "hypervec-eval-report-v2")
        self.assertEqual(aggregate["label"], "synthetic-dual")

        metrics = aggregate["metrics"]
        # Windows are [1s, 4s] and [2s, 5s]: intersection=2s, union=4s.
        self.assertEqual(metrics["measured_start_unix_ns"], 1 * NS)
        self.assertEqual(metrics["measured_end_unix_ns"], 5 * NS)
        self.assertEqual(metrics["elapsed_seconds"], 4.0)
        # Each process measures 100 queries * 2 runs; QPS is 400 / 4 seconds.
        self.assertEqual(metrics["queries_per_second"], 100.0)
        self.assertNotEqual(
            metrics["queries_per_second"],
            sum(report["metrics"]["queries_per_second"] for report in self.reports),
        )
        self.assertEqual(metrics["mean_latency_ms"], 10.0)
        self.assertEqual(metrics["recall_at_k"], 0.625)
        self.assertEqual(
            metrics["latency_samples_ms"], [float(value) for value in range(1, 21)]
        )
        self.assertEqual(
            metrics["batch_latency_ms"],
            {
                "query_batch_size": 20,
                "sample_count": 20,
                "percentile_method": "nearest-rank",
                # Nearest ranks in sorted samples 1..20 are 10, 19, and 20.
                "p50": 10.0,
                "p95": 19.0,
                "p99": 20.0,
            },
        )

        self.assertEqual(aggregate["resources"]["memory_scope"], "process_sum")
        self.assertEqual(aggregate["resources"]["index_load_rss_delta_bytes"], 4000)
        self.assertEqual(aggregate["resources"]["peak_rss_bytes"], 7000)
        self.assertEqual(aggregate["execution"]["concurrency"], 64)
        self.assertEqual(aggregate["execution"]["processes"], 2)
        self.assertEqual(aggregate["execution"]["process_threads"], [32, 32])
        self.assertEqual(aggregate["execution"]["measured_runs"], 2)

        process_metrics = aggregate["process_metrics"]
        self.assertEqual(len(process_metrics), 2)
        for index, process in enumerate(process_metrics):
            self.assertEqual(process["process_index"], index)
            self.assertEqual(process["measured_query_count"], 200)
            self.assertEqual(process["queries_per_second"], 200.0 / 3.0)
            self.assertEqual(process["recall_at_k"], (0.75, 0.5)[index])
            self.assertEqual(process["measured_start_unix_ns"], (1 + index) * NS)
            self.assertEqual(process["measured_end_unix_ns"], (4 + index) * NS)
            self.assertEqual(process["elapsed_seconds"], 3.0)
            self.assertEqual(process["batch_latency_ms"]["p50"], (5.0, 15.0)[index])
            self.assertEqual(process["batch_latency_ms"]["p95"], (10.0, 20.0)[index])
            self.assertEqual(process["batch_latency_ms"]["p99"], (10.0, 20.0)[index])
            self.assertEqual(
                process["resources"]["index_load_rss_delta_bytes"],
                (1000, 3000)[index],
            )
            self.assertEqual(process["resources"]["peak_rss_bytes"], (2000, 5000)[index])

    def test_rejects_every_artifact_fingerprint_mismatch(self):
        for artifact in ("index", "queries", "ground_truth"):
            with self.subTest(artifact=artifact):
                self.assert_rejected(
                    f"artifacts.{artifact}.sha256",
                    lambda reports, name=artifact: reports[1]["artifacts"][name].update(
                        sha256="f" * 64
                    ),
                )

    def test_rejects_incompatible_workload_execution_and_rerank(self):
        cases = (
            ("workload.query_count", lambda r: r[1]["workload"].update(query_count=101)),
            ("workload.k", lambda r: r[1]["workload"].update(k=11)),
            (
                "workload.semantic_metric",
                lambda r: r[1]["workload"].update(semantic_metric="cosine"),
            ),
            (
                "execution.search_parameters",
                lambda r: r[1]["execution"].update(search_parameters=["ef_search=65"]),
            ),
            ("execution.measured_runs", lambda r: r[1]["execution"].update(measured_runs=3)),
            (
                "rerank.enabled",
                lambda r: r[1]["rerank"].update(
                    enabled=True, candidates=20, exact_base={"sha256": "4" * 64}
                ),
            ),
            ("rerank.candidates", lambda r: r[1]["rerank"].update(candidates=20)),
        )
        for field, mutate in cases:
            with self.subTest(field=field):
                self.assert_rejected(field, mutate)

        def enable_rerank(reports):
            for report in reports:
                report["rerank"] = {
                    "enabled": True,
                    "candidates": 20,
                    "exact_base": {"sha256": "4" * 64},
                }
            reports[1]["rerank"]["exact_base"]["sha256"] = "5" * 64

        self.assert_rejected("rerank.exact_base.sha256", enable_rerank)

    def test_rejects_missing_empty_or_inconsistent_raw_samples(self):
        self.assert_rejected(
            "--latency-samples",
            lambda reports: reports[1]["metrics"].pop("latency_samples_ms"),
        )
        self.assert_rejected(
            "must not be empty",
            lambda reports: reports[1]["metrics"].update(latency_samples_ms=[]),
        )
        self.assert_rejected(
            "sample_count",
            lambda reports: reports[1]["metrics"]["latency_samples_ms"].pop(),
        )

    def test_rejects_insufficient_overlap_and_honors_configured_threshold(self):
        def small_overlap(reports):
            # Intersection is 0.4s; each individual window is 3s (13.33%).
            reports[1]["metrics"]["measured_start_unix_ns"] = 3_600_000_000
            reports[1]["metrics"]["measured_end_unix_ns"] = 6_600_000_000

        self.assert_rejected("insufficient overlap", small_overlap)
        reports = copy.deepcopy(self.reports)
        small_overlap(reports)
        aggregate = runner.aggregate_reports(reports, min_overlap_fraction=0.1)
        self.assertEqual(aggregate["metrics"]["elapsed_seconds"], 5.6)

        reports = copy.deepcopy(self.reports)
        reports[1]["metrics"]["measured_start_unix_ns"] = 5 * NS
        reports[1]["metrics"]["measured_end_unix_ns"] = 6 * NS
        with self.assertRaisesRegex(runner.AggregationError, "insufficient overlap"):
            runner.aggregate_reports(reports, min_overlap_fraction=0.0)

    def test_accepts_exactly_fifty_percent_overlap(self):
        reports = copy.deepcopy(self.reports)
        reports[1]["metrics"]["measured_start_unix_ns"] = 2_500_000_000
        reports[1]["metrics"]["measured_end_unix_ns"] = 5_500_000_000
        aggregate = runner.aggregate_reports(reports)
        self.assertEqual(aggregate["metrics"]["elapsed_seconds"], 4.5)

    def test_rejects_sweep_and_wrong_process_count(self):
        self.assert_rejected(
            "non-sweep", lambda reports: reports[0].update(search_sweep={"points": []})
        )
        with self.assertRaisesRegex(runner.AggregationError, "exactly two"):
            runner.aggregate_reports([self.reports[0]])


FAKE_EVAL_SOURCE = r'''#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--index", required=True)
parser.add_argument("--queries", required=True)
parser.add_argument("--ground-truth", required=True)
parser.add_argument("--metric", required=True)
parser.add_argument("--k", type=int, required=True)
parser.add_argument("--warmup-runs", type=int, required=True)
parser.add_argument("--measured-runs", type=int, required=True)
parser.add_argument("--query-batch-size", type=int, required=True)
parser.add_argument("--concurrency", type=int, required=True)
parser.add_argument("--assume-read-only", action="store_true")
parser.add_argument("--ready-file", required=True)
parser.add_argument("--start-gate", required=True)
parser.add_argument("--done-file", required=True)
parser.add_argument("--gate-timeout-seconds", type=int, required=True)
parser.add_argument("--latency-samples", action="store_true")
parser.add_argument("--json-output", required=True)
parser.add_argument("--label")
parser.add_argument("--search-param", action="append", default=[])
parser.add_argument("--rerank-base")
parser.add_argument("--rerank-candidates", type=int)
args = parser.parse_args()

ready_path = Path(args.ready_file)
gate_path = Path(args.start_gate)
process_index = 0 if ready_path.stem == "process-0" else 1
trace_path = Path(os.environ["FAKE_EVAL_TRACE_DIR"]) / f"trace-{process_index}.json"

# Make process 1 ready later. Process 0 must remain before its measured window.
if process_index == 1:
    time.sleep(0.20)
ready_path.write_text("ready\n", encoding="utf-8")
ready_ns = time.time_ns()
gate_present_at_ready = gate_path.exists()

deadline = time.monotonic() + args.gate_timeout_seconds
while not gate_path.exists():
    if time.monotonic() >= deadline:
        print("fake eval: start gate timeout", file=sys.stderr)
        raise SystemExit(3)
    time.sleep(0.002)
gate_open_ns = time.time_ns()
start_ns = time.time_ns()
time.sleep(0.20 if process_index == 0 else 0.25)
end_ns = time.time_ns()
Path(args.done_file).write_text("done\n", encoding="utf-8")

query_count = 4
measured_queries = query_count * args.measured_runs
elapsed_seconds = (end_ns - start_ns) / 1_000_000_000.0
samples = [float(process_index * 10 + value) for value in range(1, 9)]

def artifact(path):
    path = Path(path)
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }

def percentile(values, fraction):
    return sorted(values)[max(1, math.ceil(fraction * len(values))) - 1]

report = {
    "format": "hypervec-eval-report-v2",
    "library_version": "fake-eval-not-a-benchmark",
    "label": args.label,
    "index": {"format_name": "Fake", "parameter_family": "fake"},
    "rerank": {
        "enabled": args.rerank_base is not None,
        "candidates": args.rerank_candidates or 0,
        "exact_base": artifact(args.rerank_base) if args.rerank_base else None,
    },
    "workload": {
        "query_count": query_count,
        "k": args.k,
        "semantic_metric": args.metric,
    },
    "execution": {
        "warmup_runs": args.warmup_runs,
        "measured_runs": args.measured_runs,
        "search_parameters": args.search_param,
        "concurrency": args.concurrency,
        "environment": {"omp_max_threads": args.concurrency, "hardware_concurrency": 64},
    },
    "artifacts": {
        "index": artifact(args.index),
        "queries": artifact(args.queries),
        "ground_truth": artifact(args.ground_truth),
    },
    "resources": {
        "memory_scope": "process",
        "index_load_rss_delta_bytes": (100, 300)[process_index],
        "peak_rss_bytes": (200, 400)[process_index],
    },
    "metrics": {
        "recall_at_k": (0.75, 0.5)[process_index],
        "elapsed_seconds": elapsed_seconds,
        "mean_latency_ms": elapsed_seconds * 1000.0 / measured_queries,
        "queries_per_second": measured_queries / elapsed_seconds,
        "measured_start_unix_ns": start_ns,
        "measured_end_unix_ns": end_ns,
        "latency_samples_ms": samples,
        "batch_latency_ms": {
            "query_batch_size": args.query_batch_size,
            "sample_count": len(samples),
            "percentile_method": "nearest-rank",
            "p50": percentile(samples, 0.50),
            "p95": percentile(samples, 0.95),
            "p99": percentile(samples, 0.99),
        },
    },
}
Path(args.json_output).write_text(json.dumps(report), encoding="utf-8")
trace_path.write_text(
    json.dumps(
        {
            "ready_unix_ns": ready_ns,
            "gate_present_at_ready": gate_present_at_ready,
            "gate_open_unix_ns": gate_open_ns,
            "measured_start_unix_ns": start_ns,
            "measured_end_unix_ns": end_ns,
        }
    ),
    encoding="utf-8",
)
'''


def subprocess_environment():
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return environment


class CommandLineTest(unittest.TestCase):
    def test_help_exposes_dual_process_interface(self):
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "--help"],
            text=True,
            capture_output=True,
            env=subprocess_environment(),
            timeout=10,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for option in (
            "--eval",
            "--ground-truth",
            "--search-param",
            "--process-threads",
            "--process-0-prefix",
            "--process-1-prefix",
            "--gate-timeout-seconds",
            "--min-overlap-fraction",
            "--working-directory",
        ):
            self.assertIn(option, completed.stdout)
        self.assertIn("--sweep is intentionally not supported", completed.stdout)

    def test_fake_eval_end_to_end_waits_for_gate_and_aggregates(self):
        with tempfile.TemporaryDirectory(prefix="dual-process-test-") as temporary:
            root = Path(temporary)
            fake_eval = root / "fake_eval.py"
            fake_eval.write_text(textwrap.dedent(FAKE_EVAL_SOURCE), encoding="utf-8")
            fake_eval.chmod(0o755)
            trace_dir = root / "traces"
            trace_dir.mkdir()
            inputs = {}
            for name in ("index", "queries", "ground_truth"):
                path = root / f"{name}.bin"
                path.write_bytes(f"synthetic {name} input\n".encode("utf-8"))
                inputs[name] = path
            output = root / "aggregate.json"
            environment = subprocess_environment()
            environment["FAKE_EVAL_TRACE_DIR"] = str(trace_dir)

            completed = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--eval",
                    str(fake_eval),
                    "--index",
                    str(inputs["index"]),
                    "--queries",
                    str(inputs["queries"]),
                    "--ground-truth",
                    str(inputs["ground_truth"]),
                    "--metric",
                    "l2",
                    "--k",
                    "10",
                    "--process-threads",
                    "2",
                    "3",
                    "--warmup-runs",
                    "0",
                    "--measured-runs",
                    "2",
                    "--label",
                    "synthetic-gate-test",
                    "--search-param",
                    "ef_search=64",
                    "--working-directory",
                    str(root),
                    "--gate-timeout-seconds",
                    "10",
                    "--output",
                    str(output),
                ],
                text=True,
                capture_output=True,
                env=environment,
                timeout=20,
            )
            self.assertEqual(
                completed.returncode, 0, f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
            )
            aggregate = json.loads(output.read_text(encoding="utf-8"))
            traces = [
                json.loads((trace_dir / f"trace-{index}.json").read_text(encoding="utf-8"))
                for index in range(2)
            ]

            # The gate cannot open before both ready files have been created.
            latest_ready_ns = max(trace["ready_unix_ns"] for trace in traces)
            for trace in traces:
                self.assertGreaterEqual(trace["gate_open_unix_ns"], latest_ready_ns)
                self.assertGreaterEqual(trace["measured_start_unix_ns"], trace["gate_open_unix_ns"])
            self.assertFalse(traces[0]["gate_present_at_ready"])
            self.assertGreaterEqual(
                traces[0]["gate_open_unix_ns"] - traces[0]["ready_unix_ns"],
                100_000_000,
                "process 0 did not observably wait for delayed process 1",
            )

            execution = aggregate["execution"]
            self.assertEqual(execution["processes"], 2)
            self.assertEqual(execution["process_threads"], [2, 3])
            self.assertEqual(execution["concurrency"], 5)
            self.assertEqual(execution["search_parameters"], ["ef_search=64"])

            metrics = aggregate["metrics"]
            expected_start = min(trace["measured_start_unix_ns"] for trace in traces)
            expected_end = max(trace["measured_end_unix_ns"] for trace in traces)
            expected_elapsed = (expected_end - expected_start) / 1_000_000_000.0
            self.assertEqual(metrics["measured_start_unix_ns"], expected_start)
            self.assertEqual(metrics["measured_end_unix_ns"], expected_end)
            self.assertEqual(metrics["elapsed_seconds"], expected_elapsed)
            # Two processes * four queries * two measured runs = 16 queries.
            self.assertEqual(metrics["queries_per_second"], 16.0 / expected_elapsed)
            self.assertEqual(metrics["mean_latency_ms"], expected_elapsed * 1000.0 / 16.0)
            self.assertEqual(metrics["recall_at_k"], 0.625)
            self.assertEqual(metrics["batch_latency_ms"]["sample_count"], 16)
            self.assertEqual(metrics["batch_latency_ms"]["p50"], 8.0)
            self.assertEqual(metrics["batch_latency_ms"]["p95"], 18.0)
            self.assertEqual(metrics["batch_latency_ms"]["p99"], 18.0)
            self.assertEqual(aggregate["resources"]["index_load_rss_delta_bytes"], 400)
            self.assertEqual(aggregate["resources"]["peak_rss_bytes"], 600)
            self.assertIn("json_output=", completed.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
