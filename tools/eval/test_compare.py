#!/usr/bin/env python3
"""Functional tests for multi-configuration comparison and its offline UI."""

import copy
import json
import math
from html.parser import HTMLParser
from pathlib import Path
import subprocess
import sys
import tempfile


QUERY_SHA = "q" * 64
TRUTH_SHA = "g" * 64
LOW_LABEL = "low</script><script>alert(1)</script>&\u2028"


def point(recall, qps, mean, p50, p95, p99, batch_size=1, parameters=None):
    result = {
        "recall_at_k": recall,
        "queries_per_second": qps,
        "mean_latency_ms": mean,
    }
    if parameters is not None:
        result["parameters"] = parameters
    if p99 is not None:
        result["batch_latency_ms"] = {
            "query_batch_size": batch_size,
            "p50": p50,
            "p95": p95,
            "p99": p99,
        }
    return result


def report(label, index_sha, points, **overrides):
    result = {
        "format": "hypervec-eval-report-v2",
        "label": label,
        "index": {
            "format_name": overrides.get("format_name", "HNSW"),
            "parameter_family": overrides.get("parameter_family", "test"),
        },
        "workload": {
            "query_count": overrides.get("query_count", 100),
            "k": overrides.get("k", 10),
            "semantic_metric": overrides.get("semantic_metric", "l2"),
        },
        "execution": {
            "concurrency": overrides.get("concurrency", 1),
            "measured_runs": overrides.get("measured_runs", 3),
            "processes": overrides.get("processes", 1),
            "process_threads": overrides.get(
                "process_threads", [overrides.get("concurrency", 1)]
            ),
            "search_parameters": overrides.get("search_parameters", []),
            "environment": {
                "omp_max_threads": overrides.get("omp_max_threads", 8),
                "hardware_concurrency": overrides.get("hardware_concurrency", 16),
            },
        },
        "rerank": {
            "enabled": overrides.get("rerank_enabled", False),
            "candidates": overrides.get("rerank_candidates", 0),
        },
        "artifacts": {
            "index": {"sha256": index_sha},
            "queries": {"sha256": overrides.get("query_sha256", QUERY_SHA)},
            "ground_truth": {
                "sha256": overrides.get("ground_truth_sha256", TRUTH_SHA)
            },
        },
        "resources": {
            "index_load_rss_delta_bytes": overrides.get("rss_bytes", 1000),
            "peak_rss_bytes": overrides.get("peak_rss_bytes", 2000),
        },
        "metrics": points[-1],
    }
    if len(points) > 1:
        result["search_sweep"] = {"axis": "ef", "points": points}
    for key in overrides.get("remove", []):
        section, _, member = key.partition(".")
        if member:
            del result[section][member]
        else:
            del result[section]
    return result


def manifest(index_sha, seconds):
    return {
        "format": "hypervec-build-report-v1",
        "timing": {"build_seconds": seconds},
        "artifacts": {"index": {"sha256": index_sha}},
    }


def run(compare, *arguments, expected=0):
    completed = subprocess.run(
        [str(compare), *(str(argument) for argument in arguments)],
        text=True,
        capture_output=True,
    )
    assert completed.returncode == expected, (
        completed.returncode,
        completed.stdout,
        completed.stderr,
    )
    return completed


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


class DashboardParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.in_report = False
        self.report_text = []
        self.external_resources = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "script" and attributes.get("type") == "application/json":
            self.in_report = True
        for key in ("src", "href"):
            value = attributes.get(key, "")
            if value.startswith(("http:", "https:", "//")):
                self.external_resources.append(value)

    def handle_endtag(self, tag):
        if tag == "script" and self.in_report:
            self.in_report = False

    def handle_data(self, data):
        if self.in_report:
            self.report_text.append(data)


def parse_dashboard(path):
    parser = DashboardParser()
    parser.feed(path.read_text(encoding="utf-8"))
    assert not parser.external_resources, parser.external_resources
    assert parser.report_text, "missing embedded comparison JSON"
    return json.loads("".join(parser.report_text))


def standard_inputs(directory):
    a = report(
        "A",
        "a" * 64,
        [
            point(0.80, 1000, 10, 8, 14, 20),
            point(0.90, 800, 12, 10, 18, 25),
            point(0.95, 500, 16, 14, 24, 35),
        ],
        rss_bytes=1000,
    )
    b = report(
        "B",
        "b" * 64,
        [
            point(0.80, 1200, 11, 9, 16, 24),
            point(0.90, 900, 13, 11, 20, 30),
            point(0.96, 600, 15, 13, 23, 36),
        ],
        format_name="NSG",
        rss_bytes=800,
    )
    low = report(
        LOW_LABEL,
        "c" * 64,
        [
            point(0.70, 2000, 4, 3, 6, 8),
            point(0.85, 1800, 5, 4, 7, 9),
        ],
        format_name="IVF",
        rss_bytes=100,
    )
    paths = [
        write_json(directory / f"{name}.json", value)
        for name, value in (("a", a), ("b", b), ("low", low))
    ]
    manifests = [
        write_json(directory / f"build-{name}.json", manifest(sha, seconds))
        for name, sha, seconds in (
            ("a", "a" * 64, 10),
            ("b", "b" * 64, 20),
            ("low", "c" * 64, 1),
        )
    ]
    return paths, manifests, (a, b, low)


def test_standard_comparison(compare, directory):
    paths, manifests, _ = standard_inputs(directory)
    json_output = directory / "comparison.json"
    html_output = directory / "comparison.html"
    completed = run(
        compare,
        *(item for path in paths for item in ("--result", path)),
        *(item for path in manifests for item in ("--build-manifest", path)),
        "--recall-targets",
        "0.75,0.85,0.90,0.97",
        "--scenario-recall",
        "0.90",
        "--json-output",
        json_output,
        "--html-output",
        html_output,
    )
    assert "Single-query p99 latency" in completed.stdout
    result = json.loads(json_output.read_text(encoding="utf-8"))
    assert result["format"] == "hypervec-compare-report-v1"
    assert result["comparability"] == {
        "status": "comparable",
        "issues": [],
        "warnings": [],
    }
    assert len(result["configurations"]) == 3
    assert len(result["configurations"][0]["curve"]) == 3
    assert result["configurations"][0]["curve"][1]["p99_latency_us"] == 25000

    grids = {entry["recall"]: entry for entry in result["grid"]}
    assert grids[0.75]["throughput"]["A"] is None
    assert grids[0.75]["throughput"]["B"] is None
    assert math.isclose(
        grids[0.75]["throughput"][LOW_LABEL],
        2000 + (1800 - 2000) * (0.75 - 0.70) / (0.85 - 0.70),
    )
    assert math.isclose(grids[0.85]["throughput"]["A"], 900)
    assert math.isclose(grids[0.85]["latency_us"]["A"], 11000)
    assert math.isclose(grids[0.85]["p50_latency_us"]["A"], 9000)
    assert math.isclose(grids[0.85]["p95_latency_us"]["A"], 16000)
    assert math.isclose(grids[0.85]["p99_latency_us"]["A"], 22500)
    assert all(value is None for value in grids[0.97]["throughput"].values())

    scenarios = result["scenarios"]
    assert len(scenarios) == 7
    assert scenarios["concurrent_p99_latency"]["winner"] is None
    assert scenarios["batch_throughput"]["winner"] == "B"
    assert scenarios["batch_throughput"]["winner_value"] == 900
    assert scenarios["online_latency"]["winner"] == "A"
    assert scenarios["online_latency"]["winner_value"] == 12000
    assert scenarios["online_p99_latency"]["winner"] == "A"
    assert scenarios["online_p99_latency"]["winner_value"] == 25000
    assert scenarios["memory_footprint"]["winner"] == "B"
    assert scenarios["memory_footprint"]["scores"][LOW_LABEL] is None
    assert "scenario recall" in scenarios["memory_footprint"]["ineligible_reasons"][LOW_LABEL]
    assert scenarios["build_cost"]["winner"] == "A"
    assert scenarios["build_cost"]["scores"][LOW_LABEL] is None
    assert scenarios["accuracy_ceiling"]["winner"] == "B"
    assert scenarios["accuracy_ceiling"]["winner_value"] == 0.96
    assert scenarios["online_p99_latency"]["higher_is_better"] is False

    embedded = parse_dashboard(html_output)
    assert embedded == result
    html = html_output.read_text(encoding="utf-8")
    assert "</script><script>alert(1)</script>" not in html
    assert "\\u003c/script\\u003e" in html
    assert "\\u0026" in html
    assert "\\u2028" in html
    assert "HyperVec" in html
    assert "不替代目标硬件" not in html
    assert "Times New Roman" in html
    assert "Noto Serif CJK SC" in html
    assert "STIXGeneral" not in html
    assert "Inter" not in html
    assert "#C05A4E" in html
    assert "function logScale" in html


def test_manifest_reuse_and_conflict(compare, directory):
    paths, manifests, (a, _, _) = standard_inputs(directory)
    a2 = copy.deepcopy(a)
    a2["label"] = "A2"
    a2_path = write_json(directory / "a2.json", a2)
    output = directory / "reuse.json"
    run(
        compare,
        "--result",
        paths[0],
        "--result",
        a2_path,
        "--build-manifest",
        manifests[0],
        "--json-output",
        output,
    )
    result = json.loads(output.read_text(encoding="utf-8"))
    assert [item["build_seconds"] for item in result["configurations"]] == [10, 10]

    conflict = write_json(directory / "conflict.json", manifest("a" * 64, 99))
    failed = run(
        compare,
        "--result",
        paths[0],
        "--result",
        a2_path,
        "--build-manifest",
        manifests[0],
        "--build-manifest",
        conflict,
        expected=1,
    )
    assert "conflicting build times" in failed.stderr


def test_missing_p99_and_concurrency(compare, directory):
    a = report("A", "a" * 64, [point(0.9, 800, 12, 10, 18, 25)])
    old = report(
        "old",
        "d" * 64,
        [point(0.9, 700, 20, None, None, None)],
        rss_bytes=900,
    )
    concurrent = report(
        "concurrent",
        "e" * 64,
        [point(0.9, 1500, 1, 0.8, 1.5, 2)],
        concurrency=4,
        omp_max_threads=4,
        hardware_concurrency=32,
    )
    paths = [
        write_json(directory / f"{item['label']}.json", item)
        for item in (a, old, concurrent)
    ]
    output = directory / "partial.json"
    completed = run(
        compare,
        *(item for path in paths for item in ("--result", path)),
        "--json-output",
        output,
    )
    assert "warning: concurrency differs" in completed.stdout
    assert "omp_max_threads differs" in completed.stdout
    assert "hardware_concurrency differs" in completed.stdout
    result = json.loads(output.read_text(encoding="utf-8"))
    scenarios = result["scenarios"]
    assert scenarios["online_latency"]["winner"] == "A"
    assert scenarios["online_p99_latency"]["winner"] == "A"
    assert scenarios["online_p99_latency"]["scores"]["old"] is None
    assert "p99" in scenarios["online_p99_latency"]["ineligible_reasons"]["old"]
    for label in ("old", "concurrent"):
        assert scenarios["online_latency"]["scores"][label] != 1000
    assert scenarios["online_latency"]["scores"]["concurrent"] is None
    assert "concurrency=1" in scenarios["online_latency"]["ineligible_reasons"]["concurrent"]
    assert scenarios["batch_throughput"]["winner"] == "concurrent"


def test_batch_size_gating(compare, directory):
    single = report("single", "1" * 64, [point(0.9, 800, 12, 10, 18, 25)])
    batched = report(
        "batched",
        "2" * 64,
        [point(0.9, 900, 13, 11, 20, 30, batch_size=100)],
    )
    paths = [
        write_json(directory / f"{name}.json", value)
        for name, value in (("single", single), ("batched", batched))
    ]
    output = directory / "batch.json"
    completed = run(
        compare,
        "--result",
        paths[0],
        "--result",
        paths[1],
        "--recall-targets",
        "0.9",
        "--json-output",
        output,
        "--html-output",
        directory / "batch.html",
    )
    assert "query_batch_size differs" in completed.stdout
    result = json.loads(output.read_text(encoding="utf-8"))
    grid = result["grid"][0]
    assert grid["p99_latency_us"]["single"] == 25000
    assert grid["p99_latency_us"]["batched"] is None
    # Mean latency stays valid in batch mode; percentiles are the part gated.
    assert grid["latency_us"]["batched"] == 13000
    scenario = result["scenarios"]["online_p99_latency"]
    assert scenario["winner"] == "single"
    assert scenario["scores"]["batched"] is None
    assert "query_batch_size=1" in scenario["ineligible_reasons"]["batched"]
    embedded = parse_dashboard(directory / "batch.html")
    assert embedded["configurations"][1]["query_batch_size"] == 100


def test_sparse_and_duplicate_points(compare, directory):
    # Middle point has no batch_latency_ms block: percentile grid at 0.85 must
    # interpolate between 0.80 and 0.90 rather than return n/a.
    sparse = report(
        "sparse",
        "3" * 64,
        [
            point(0.80, 1000, 10, 8, 14, 20),
            point(0.85, 900, 11, None, None, None),
            point(0.90, 800, 12, 10, 18, 25),
        ],
    )
    duplicate = report(
        "duplicate",
        "4" * 64,
        [
            point(0.90, 700, 14, 12, 22, 30),
            point(0.90, 950, 12, 10, 20, 28),
            point(0.95, 750, 15, 13, 24, 32),
        ],
    )
    paths = [
        write_json(directory / f"{name}.json", value)
        for name, value in (("sparse", sparse), ("duplicate", duplicate))
    ]
    output = directory / "sparse-comparison.json"
    run(
        compare,
        "--result",
        paths[0],
        "--result",
        paths[1],
        "--recall-targets",
        "0.85,0.90,0.925",
        "--scenario-recall",
        "0.90",
        "--json-output",
        output,
    )
    result = json.loads(output.read_text(encoding="utf-8"))
    sparse85, at90, interpolated = result["grid"]
    assert math.isclose(sparse85["p99_latency_us"]["sparse"], 22500)
    assert math.isclose(sparse85["p50_latency_us"]["sparse"], 9000)
    assert math.isclose(sparse85["p95_latency_us"]["sparse"], 16000)
    assert at90["throughput"]["duplicate"] == 950
    assert at90["latency_us"]["duplicate"] == 12000
    assert at90["p99_latency_us"]["duplicate"] == 28000
    assert math.isclose(interpolated["throughput"]["duplicate"], 850)
    assert math.isclose(interpolated["latency_us"]["duplicate"], 13500)
    assert math.isclose(interpolated["p99_latency_us"]["duplicate"], 30000)


def test_incompatible_inputs(compare, directory):
    paths, _, (a, b, _) = standard_inputs(directory)
    cases = (
        ("k", {"k": 20}),
        ("query-count", {"query_count": 50}),
        ("metric", {"semantic_metric": "ip"}),
        ("query-sha", {"query_sha256": "x" * 64}),
        ("truth-sha", {"ground_truth_sha256": "x" * 64}),
        ("missing-sha", {"remove": ["artifacts.ground_truth"]}),
    )
    for name, override in cases:
        changed = copy.deepcopy(b)
        changed["label"] = f"changed-{name}"
        if "k" in override:
            changed["workload"]["k"] = override["k"]
        if "query_count" in override:
            changed["workload"]["query_count"] = override["query_count"]
        if "semantic_metric" in override:
            changed["workload"]["semantic_metric"] = override["semantic_metric"]
        if "query_sha256" in override:
            changed["artifacts"]["queries"]["sha256"] = override["query_sha256"]
        if "ground_truth_sha256" in override:
            changed["artifacts"]["ground_truth"]["sha256"] = override["ground_truth_sha256"]
        for key in override.get("remove", []):
            section, member = key.split(".")
            del changed[section][member]
        changed_path = write_json(directory / f"{name}.json", changed)
        forbidden_output = directory / f"forbidden-{name}.json"
        failed = run(
            compare,
            "--result",
            paths[0],
            "--result",
            changed_path,
            "--json-output",
            forbidden_output,
            expected=1,
        )
        assert "not comparable" in failed.stderr
        assert "--allow-incompatible" in failed.stderr
        assert not forbidden_output.exists()

    changed = copy.deepcopy(b)
    changed["workload"]["k"] = 20
    changed_path = write_json(directory / "allowed.json", changed)
    json_output = directory / "incompatible.json"
    html_output = directory / "incompatible.html"
    completed = run(
        compare,
        "--result",
        paths[0],
        "--result",
        changed_path,
        "--allow-incompatible",
        "--json-output",
        json_output,
        "--html-output",
        html_output,
    )
    assert "scenario rankings and grid best values are disabled" in completed.stdout
    result = json.loads(json_output.read_text(encoding="utf-8"))
    assert result["comparability"]["status"] == "incompatible"
    assert result["grid"]
    for scenario in result["scenarios"].values():
        assert scenario["winner"] is None
        assert scenario["winner_value"] is None
        assert all(value is None for value in scenario["scores"].values())
    assert all(
        "incompatible" in item["summary"] for item in result["qualitative"]
    )
    assert parse_dashboard(html_output) == result


def test_input_validation(compare, directory):
    paths, _, (_, b, _) = standard_inputs(directory)
    invalid = copy.deepcopy(b)
    invalid["label"] = "negative-rss"
    invalid["resources"]["index_load_rss_delta_bytes"] = -1
    invalid_path = write_json(directory / "negative-rss.json", invalid)
    failed = run(
        compare,
        "--result",
        paths[0],
        "--result",
        invalid_path,
        expected=1,
    )
    assert "non-negative" in failed.stderr

    invalid = copy.deepcopy(b)
    invalid["label"] = "bad-recall"
    invalid["metrics"]["recall_at_k"] = 1.2
    invalid_path = write_json(directory / "bad-recall.json", invalid)
    failed = run(
        compare,
        "--result",
        paths[0],
        "--result",
        invalid_path,
        expected=1,
    )
    assert "recall_at_k" in failed.stderr


def test_output_validation(compare, directory):
    paths, _, _ = standard_inputs(directory)
    same = directory / "same.out"
    failed = run(
        compare,
        "--result",
        paths[0],
        "--result",
        paths[1],
        "--json-output",
        same,
        "--html-output",
        same,
        expected=1,
    )
    assert "must differ" in failed.stderr

    alias = str(directory) + "/./same.out"
    failed = run(
        compare,
        "--result",
        paths[0],
        "--result",
        paths[1],
        "--json-output",
        same,
        "--html-output",
        alias,
        expected=1,
    )
    assert "must differ" in failed.stderr

    original = paths[0].read_bytes()
    failed = run(
        compare,
        "--result",
        paths[0],
        "--result",
        paths[1],
        "--json-output",
        paths[0],
        expected=1,
    )
    assert "must not overwrite input report" in failed.stderr
    assert paths[0].read_bytes() == original

    html_only = directory / "only.html"
    run(
        compare,
        "--result",
        paths[0],
        "--result",
        paths[1],
        "--html-output",
        html_only,
    )
    embedded = parse_dashboard(html_only)
    assert len(embedded["configurations"]) == 2


def test_concurrent_percentiles(compare, directory):
    serial = report("serial", "a" * 64, [point(0.9, 800, 12, 10, 18, 25)])
    concurrent = report(
        "concurrent",
        "b" * 64,
        [point(0.9, 5000, 0.2, 0.4, 0.6, 1.5)],
        concurrency=64,
        process_threads=[64],
    )
    batched = report(
        "batched",
        "c" * 64,
        [point(0.9, 6000, 0.2, 4, 6, 9, batch_size=32)],
        concurrency=64,
    )
    paths = [
        write_json(directory / f"{item['label']}.json", item)
        for item in (serial, concurrent, batched)
    ]
    output = directory / "concurrent-comparison.json"
    run(compare, *(item for p in paths for item in ("--result", p)),
        "--recall-targets", "0.9", "--json-output", output)
    result = json.loads(output.read_text(encoding="utf-8"))
    grid = result["grid"][0]
    assert grid["p99_latency_us"]["concurrent"] == 1500
    assert grid["p99_latency_us"]["batched"] is None
    assert grid["latency_us"]["concurrent"] is None
    scenario = result["scenarios"]["concurrent_p99_latency"]
    assert scenario["winner"] == "concurrent"
    assert scenario["winner_value"] == 1500
    assert scenario["scores"]["serial"] is None
    assert scenario["scores"]["batched"] is None
    assert result["scenarios"]["online_p99_latency"]["winner"] == "serial"
    threads = {
        item["label"]: item["process_threads"]
        for item in result["configurations"]
    }
    # Array-valued execution.process_threads collapses to a per-process scalar.
    assert threads["concurrent"] == 64


def test_pareto_targets_and_findings(compare, directory):
    a = report("A", "a" * 64, [
        point(0.80, 1000, 10, 8, 14, 20),
        point(0.90, 800, 12, 10, 18, 25),
        point(0.95, 500, 16, 14, 24, 35),
    ], rss_bytes=5000)
    b = report("B", "b" * 64, [
        point(0.80, 1200, 11, 9, 16, 24),
        point(0.90, 900, 13, 11, 20, 30),
        point(0.96, 600, 15, 13, 23, 36),
    ], format_name="NSG", rss_bytes=1000)
    paths = [write_json(directory / f"{name}.json", value)
             for name, value in (("a", a), ("b", b))]
    output = directory / "pareto.json"
    run(compare, "--result", paths[0], "--result", paths[1],
        "--recall-targets", "0.85,0.90", "--scenario-recall", "0.90",
        "--json-output", output)
    result = json.loads(output.read_text(encoding="utf-8"))
    curves = {item["label"]: item["curve"] for item in result["configurations"]}
    # B dominates every A point on both recall and QPS.
    assert all(point["pareto"] is False for point in curves["A"])
    assert curves["A"][0]["dominated_by"] == "B"
    assert all(point["pareto"] for point in curves["B"])
    front_labels = {item["label"] for item in result["pareto_front"]}
    assert front_labels == {"B"}
    summaries = {item["recall"]: item for item in result["target_summary"]}
    leaders = summaries[0.90]["leaders"]
    assert [item["label"] for item in leaders] == ["B", "A"]
    assert math.isclose(summaries[0.90]["qps_gap_pct"], 100 / 9)
    assert math.isclose(summaries[0.90]["qps_ratio"], 900 / 800)
    kinds = {item["kind"] for item in result["findings"]}
    assert "scenario_throughput_gap" in kinds or kinds
    assert any(item["kind"] == "lowest_memory_at_recall" and
               item["labels"] == ["B"] for item in result["findings"])


def test_rerank_pairing(compare, directory):
    sha = "a" * 64
    base = report("IVF-PQ", sha, [
        point(0.50, 9000, 0.2, 0.1, 0.3, 0.5, parameters="nprobe=16"),
        point(0.60, 6000, 0.3, 0.2, 0.4, 0.6, parameters="nprobe=32"),
    ], format_name="ivf_pq", concurrency=64)
    reranked = report("IVF-PQ + RR200", sha, [
        point(0.80, 4000, 0.5, 0.3, 0.6, 0.9, parameters="nprobe=16"),
        point(0.85, 3000, 0.6, 0.4, 0.7, 1.0, parameters="nprobe=32"),
    ], format_name="ivf_pq", concurrency=64, rerank_enabled=True,
        rerank_candidates=200)
    paths = [write_json(directory / "base.json", base),
             write_json(directory / "rr.json", reranked)]
    output = directory / "rerank.json"
    run(compare, "--result", paths[0], "--result", paths[1],
        "--recall-targets", "0.80", "--json-output", output)
    result = json.loads(output.read_text(encoding="utf-8"))
    pairs = result["rerank_analysis"]
    assert len(pairs) == 2
    first = pairs[0]
    assert first["parameters"] == "nprobe=16"
    assert first["candidates"] == 200
    assert math.isclose(first["recall_gain"], 0.30)
    assert math.isclose(first["qps_ratio"], 4000 / 9000)
    assert first["baseline_qps"] == 9000
    assert first["rerank_qps"] == 4000


def test_deployment_pairing(compare, directory):
    sha = "a" * 64
    single = report("HNSW · 1x64", sha, [
        point(0.90, 10000, 0.6, 0.3, 0.5, 1.0, parameters="ef_search=128"),
    ], concurrency=64, processes=1, process_threads=[64], rss_bytes=1000)
    dual = report("HNSW · 2x32", sha, [
        point(0.90, 12000, 0.5, 0.3, 0.5, 1.2, parameters="ef_search=128"),
    ], concurrency=64, processes=2, process_threads=[32, 32], rss_bytes=1800)
    other = report("NSG · 1x64", "b" * 64, [
        point(0.90, 8000, 0.7, 0.4, 0.6, 1.1, parameters="ef_search=128"),
    ], concurrency=64, processes=1, process_threads=[64])
    paths = [write_json(directory / name, value) for name, value in (
        ("single.json", single), ("dual.json", dual), ("other.json", other))]
    output = directory / "deployment.json"
    run(compare, *(item for p in paths for item in ("--result", p)),
        "--recall-targets", "0.90", "--scenario-recall", "0.90",
        "--json-output", output)
    result = json.loads(output.read_text(encoding="utf-8"))
    # Dual-process aggregates never enter the main configuration list.
    assert {item["label"] for item in result["configurations"]} == {
        "HNSW · 1x64", "NSG · 1x64"}
    assert [item["label"] for item in result["deployment_configurations"]] == [
        "HNSW · 2x32"]
    assert result["scenarios"]["batch_throughput"]["winner"] == "HNSW · 1x64"
    assert len(result["deployment_analysis"]) == 1
    pair = result["deployment_analysis"][0]
    assert math.isclose(pair["qps_ratio"], 1.2)
    assert math.isclose(pair["rss_ratio"], 1.8)
    assert pair["single"]["topology"] == "1x64"
    assert pair["dual"]["topology"] == "2x32"
    assert pair["single"]["p99_us"] == 1000
    assert pair["dual"]["p99_us"] == 1200
    assert any(item["kind"] == "deployment_qps_scaling"
               for item in result["findings"])


def test_st_and_deployment_reference(compare, directory):
    sha = "a" * 64
    main = report("HNSW MT64", sha, [
        point(0.90, 200000, 0.05, 40, 45, 50,
              batch_size=10000, parameters="ef_search=64"),
    ], concurrency=1, process_threads=[1], measured_runs=3)
    other = report("NSG MT64", "b" * 64, [
        point(0.90, 180000, 0.06, 45, 50, 55,
              batch_size=10000, parameters="ef_search=64"),
    ], concurrency=1, process_threads=[1], measured_runs=3)
    reference = report("HNSW reference", sha, [
        point(0.90, 10000, 0.6, 0.3, 0.5, 1.0, parameters="ef_search=64"),
    ], concurrency=64, process_threads=[64], measured_runs=3)
    dual = report("HNSW 2x32", sha, [
        point(0.90, 12000, 0.5, 0.3, 0.5, 1.2, parameters="ef_search=64"),
    ], concurrency=64, processes=2, process_threads=[32, 32], measured_runs=3)
    st = report("HNSW ST", sha, [
        point(0.90, 1000, 0.10, 0.08, 0.15, 0.25, parameters="ef_search=64"),
    ], concurrency=1, process_threads=[1], measured_runs=1)
    paths = {name: write_json(directory / f"{name}.json", value)
             for name, value in (("main", main), ("other", other),
                                 ("reference", reference), ("dual", dual),
                                 ("st", st))}
    output = directory / "st-comparison.json"
    run(compare,
        "--result", paths["main"], "--result", paths["other"],
        "--result", paths["dual"],
        "--deployment-reference", paths["reference"],
        "--st-result", paths["st"],
        "--recall-targets", "0.90", "--scenario-recall", "0.90",
        "--json-output", output)
    result = json.loads(output.read_text(encoding="utf-8"))
    assert {item["label"] for item in result["configurations"]} == {
        "HNSW MT64", "NSG MT64"}
    assert result["comparability"]["warnings"] == []
    assert len(result["deployment_analysis"]) == 1
    assert math.isclose(result["deployment_analysis"][0]["qps_ratio"], 1.2)
    latency = result["single_thread_latency"]
    assert len(latency) == 1
    assert latency[0]["label"] == "HNSW ST"
    assert latency[0]["parameters"] == "ef_search=64"
    assert latency[0]["mean_latency_us"] == 100
    assert latency[0]["p50_latency_us"] == 80
    assert latency[0]["p95_latency_us"] == 150
    assert latency[0]["p99_latency_us"] == 250
    assert latency[0]["sample_count"] == 100
    assert latency[0]["measured_runs"] == 1

    invalid = copy.deepcopy(st)
    invalid["execution"]["concurrency"] = 64
    invalid_path = write_json(directory / "invalid-st.json", invalid)
    failed = run(compare,
                 "--result", paths["main"], "--result", paths["other"],
                 "--st-result", invalid_path, expected=1)
    assert "--st-result requires" in failed.stderr


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_compare.py /path/to/hypervec_compare")
    compare = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="hypervec-compare-test-") as temporary:
        root = Path(temporary)
        tests = (
            test_standard_comparison,
            test_manifest_reuse_and_conflict,
            test_missing_p99_and_concurrency,
            test_batch_size_gating,
            test_sparse_and_duplicate_points,
            test_incompatible_inputs,
            test_input_validation,
            test_output_validation,
            test_concurrent_percentiles,
            test_pareto_targets_and_findings,
            test_rerank_pairing,
            test_deployment_pairing,
            test_st_and_deployment_reference,
        )
        for test in tests:
            directory = root / test.__name__
            directory.mkdir()
            test(compare, directory)
            print(f"PASS {test.__name__}")
    print("All hypervec_compare functional tests passed")


if __name__ == "__main__":
    main()
