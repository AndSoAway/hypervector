#!/usr/bin/env python3
"""Reproducible SIFT-1M build, concurrency-precheck and dense-sweep driver.

The script only orchestrates the file-based HyperVec tools. Every measurement
comes from hypervec_eval; no curve points are synthesised or interpolated here.
Existing index/manifest/result files are reused so an interrupted run can resume.
"""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

GRAPH_VALUES = [
    16, 24, 32, 48, 64, 80, 96, 128, 160,
    192, 256, 320, 384, 512, 640, 768, 896, 1024,
]
IVF_VALUES = [
    1, 2, 4, 8, 12, 16, 24, 32, 48, 64,
    96, 128, 160, 192, 256, 320, 384, 448, 512,
]

INDEXES = [
    {
        "name": "hnsw", "label": "HNSW-Flat", "type": "hnsw_flat",
        "axis": "ef_search", "values": GRAPH_VALUES,
        "params": ["m_hnsw=int:32", "ef_construction=int:200", "build_threads=int:64"],
        "probe": 128,
    },
    {
        "name": "nsg", "label": "NSG-Flat", "type": "nsg_flat",
        "axis": "ef_search", "values": GRAPH_VALUES,
        "params": [
            "max_degree=int:48", "knn_degree=int:64", "candidate_pool_size=int:100",
            "build_search_width=int:64", "nn_descent_iterations=int:20",
            "build_threads=int:64",
        ],
        "probe": 128,
    },
    {
        "name": "nsw", "label": "NSW-Flat", "type": "nsw_flat",
        "axis": "ef_search", "values": GRAPH_VALUES,
        "params": ["max_degree=int:32", "ef_construction=int:200", "build_threads=int:64"],
        "probe": 128,
    },
    {
        "name": "vamana", "label": "Vamana-Flat", "type": "vamana_flat",
        "axis": "search_width", "values": GRAPH_VALUES,
        "params": [
            "max_degree=int:32", "candidate_pool_size=int:128", "alpha=double:1.2",
            "build_passes=int:2", "build_search_width=int:64", "build_threads=int:64",
        ],
        "probe": 128,
    },
    {
        "name": "nndescent", "label": "NN-Descent-Flat", "type": "nn_descent_flat",
        "axis": "ef_search", "values": GRAPH_VALUES,
        "params": ["max_degree=int:32", "nn_descent_iterations=int:10", "build_threads=int:64"],
        "probe": 128,
    },
    {
        "name": "diskann", "label": "DiskANN", "type": "diskann",
        "axis": "search_width", "values": GRAPH_VALUES,
        # The default 1024 pages (4 MB) cannot hold the 1.16 GB node file, so 64
        # concurrent queries thrash the LRU and serialise on the page-cache lock.
        # 300,000 pages covers the whole node file, measuring the index instead
        # of cache eviction.
        "params": [
            "max_degree=int:32", "candidate_pool_size=int:128", "alpha=double:1.2",
            "build_passes=int:2", "build_search_width=int:64", "build_threads=int:64",
            "page_size=int:4096", "cache_capacity_pages=int:300000",
        ],
        "probe": 128,
    },
    {
        "name": "ivf_flat", "label": "IVF-Flat", "type": "ivf_flat",
        "axis": "nprobe", "values": IVF_VALUES,
        "params": ["nlist=int:4096"], "probe": 16,
    },
    {
        "name": "ivf_pq", "label": "IVF-PQ", "type": "ivf_pq",
        "axis": "nprobe", "values": IVF_VALUES,
        "params": ["nlist=int:4096", "m_pq=int:16", "nbits=int:8"],
        "probe": 16, "rerank": True,
    },
    {
        "name": "ivf_rabitq", "label": "IVF-RaBitQ", "type": "ivf_rabitq",
        "axis": "nprobe", "values": IVF_VALUES,
        "params": ["nlist=int:4096", "random_seed=int:1", "rotation_rounds=int:1"],
        "probe": 16, "rerank": True,
    },
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stages", default="build,precheck,sweep,mt,st,deploy,report")
    parser.add_argument("--only", default="", help="Comma-separated index names")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--batch-queries", type=int, default=10000)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--measured-runs", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def run_logged(command, log_path, env=None):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    printable = shlex.join(str(part) for part in command)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(printable + "\n")
        log.flush()
        started = time.monotonic()
        completed = subprocess.run(
            [str(part) for part in command], stdout=log,
            stderr=subprocess.STDOUT, env=env, check=False,
        )
        log.write(f"\nwall_seconds={time.monotonic() - started:.6f}\n")
        log.write(f"exit_code={completed.returncode}\n")
    if completed.returncode != 0:
        raise RuntimeError(f"command failed ({completed.returncode}); see {log_path}")


def environment(omp_threads):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_DYNAMIC"] = "FALSE"
    return env


def bound_command(command, cpus, interleave):
    if not shutil_which("numactl"):
        return [str(part) for part in command]
    result = ["numactl", f"--physcpubind={cpus}"]
    result.append("--interleave=all" if interleave else "--membind=0")
    return result + [str(part) for part in command]


def shutil_which(name):
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        candidate = Path(directory) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def variants(spec):
    yield {"suffix": "", "label": spec["label"], "rerank": 0}
    if spec.get("rerank"):
        yield {"suffix": "-rr200", "label": spec["label"] + " + RR200", "rerank": 200}


def choose_point(report_path, target_recall):
    """Pick the measured point whose recall is closest to the target."""
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    points = report["search_sweep"]["points"]
    best = min(points, key=lambda p: abs(p["recall_at_k"] - target_recall))
    return int(best["value"]), float(best["recall_at_k"])


def main():
    args = parse_args()
    tools = args.tools_dir.resolve()
    data = args.dataset_dir.resolve()
    output = args.output_dir.resolve()
    base = data / "base.fvecs"
    queries = data / "queries.fvecs"
    truth = data / "ground-truth.ivecs"
    for required in [base, queries, truth]:
        if not required.is_file():
            raise FileNotFoundError(required)
    stages = set(args.stages.split(","))
    selected = set(filter(None, args.only.split(",")))
    specs = [spec for spec in INDEXES if not selected or spec["name"] in selected]
    if selected and len(specs) != len(selected):
        known = {spec["name"] for spec in INDEXES}
        raise ValueError(f"unknown index names: {sorted(selected - known)}")

    indexes = output / "indexes"
    results = output / "results"
    mt_results = output / "mt-results"
    st_results = output / "st-results"
    logs = output / "logs"
    prechecks = output / "prechecks"
    for directory in [indexes, results, mt_results, st_results, logs, prechecks]:
        directory.mkdir(parents=True, exist_ok=True)

    if "build" in stages:
        for spec in specs:
            index = indexes / f"{spec['name']}.index"
            manifest = indexes / f"{spec['name']}-build.json"
            if index.is_file() and manifest.is_file() and not args.force:
                print(f"BUILD skip {spec['name']}", flush=True)
                continue
            command = [
                tools / "hypervec_build", "--input", base,
                "--index-type", spec["type"], "--metric", "l2",
                "--output", index, "--json-output", manifest,
            ]
            for parameter in spec["params"]:
                command.extend(["--index-param", parameter])
            print(f"BUILD start {spec['name']}", flush=True)
            run_logged(command, logs / f"{spec['name']}-build.log", environment(64))
            print(f"BUILD done {spec['name']}", flush=True)

    passed = {}
    if "precheck" in stages:
        for spec in specs:
            for variant in variants(spec):
                key = spec["name"] + variant["suffix"]
                index = indexes / f"{spec['name']}.index"
                summaries = {}
                for concurrency in [1, args.concurrency]:
                    report = prechecks / f"{key}-c{concurrency}.json"
                    if not report.is_file() or args.force:
                        command = [
                            tools / "hypervec_eval", "--index", index,
                            "--queries", queries, "--ground-truth", truth,
                            "--metric", "l2", "--k", 10,
                            "--query-batch-size", 1,
                            "--concurrency", concurrency,
                            "--warmup-runs", 0, "--measured-runs", 1,
                            "--search-param", f"{spec['axis']}={spec['probe']}",
                            "--label", variant["label"], "--json-output", report,
                        ]
                        if concurrency > 1:
                            command.append("--assume-read-only")
                        if variant["rerank"]:
                            command.extend([
                                "--rerank-base", base,
                                "--rerank-candidates", variant["rerank"],
                            ])
                        cpus = "0" if concurrency == 1 else f"0-{args.concurrency - 1}"
                        command = bound_command(command, cpus, concurrency > 1)
                        print(f"PRECHECK start {key} c={concurrency}", flush=True)
                        run_logged(command, logs / f"precheck-{key}-c{concurrency}.log",
                                   environment(1))
                    summaries[str(concurrency)] = json.loads(report.read_text(encoding="utf-8"))
                serial = summaries["1"]["metrics"]["recall_at_k"]
                concurrent = summaries[str(args.concurrency)]["metrics"]["recall_at_k"]
                delta = abs(serial - concurrent)
                summaries["serial_recall"] = serial
                summaries["concurrent_recall"] = concurrent
                summaries["abs_delta"] = delta
                summaries["passed"] = delta <= 1e-12
                passed[key] = summaries
                status = "PASS" if summaries["passed"] else "FAIL"
                print(f"PRECHECK {status} {key} serial={serial:.12f} "
                      f"concurrent={concurrent:.12f}", flush=True)
        (prechecks / "summary.json").write_text(
            json.dumps(passed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        failed = [key for key, value in passed.items() if not value["passed"]]
        if failed:
            raise RuntimeError("concurrent recall mismatch: " + ", ".join(failed))

    if "sweep" in stages:
        for spec in specs:
            for variant in variants(spec):
                key = spec["name"] + variant["suffix"]
                report = results / f"{key}-1x{args.concurrency}.json"
                if report.is_file() and not args.force:
                    print(f"SWEEP skip {key}", flush=True)
                    continue
                command = [
                    tools / "hypervec_eval", "--index", indexes / f"{spec['name']}.index",
                    "--queries", queries, "--ground-truth", truth,
                    "--metric", "l2", "--k", 10, "--query-batch-size", 1,
                    "--concurrency", args.concurrency, "--assume-read-only",
                    "--warmup-runs", args.warmup_runs,
                    "--measured-runs", args.measured_runs,
                    "--sweep", f"{spec['axis']}={','.join(map(str, spec['values']))}",
                    "--label", variant["label"] + f" · 1×{args.concurrency}",
                    "--json-output", report,
                ]
                if variant["rerank"]:
                    command.extend([
                        "--rerank-base", base,
                        "--rerank-candidates", variant["rerank"],
                    ])
                command = bound_command(command, f"0-{args.concurrency - 1}", True)
                print(f"SWEEP start {key} points={len(spec['values'])}", flush=True)
                run_logged(command, logs / f"sweep-{key}.log", environment(1))
                parsed = json.loads(report.read_text(encoding="utf-8"))
                points = parsed["search_sweep"]["points"]
                if len(points) != len(spec["values"]):
                    raise RuntimeError(f"{key}: incomplete sweep")
                print(f"SWEEP done {key} points={len(points)}", flush=True)

    if "mt" in stages:
        for spec in specs:
            for variant in variants(spec):
                key = spec["name"] + variant["suffix"]
                report = mt_results / f"{key}-mt{args.concurrency}.json"
                if report.is_file() and not args.force:
                    print(f"MT skip {key}", flush=True)
                    continue
                command = [
                    tools / "hypervec_eval", "--index", indexes / f"{spec['name']}.index",
                    "--queries", queries, "--ground-truth", truth,
                    "--metric", "l2", "--k", 10,
                    "--query-batch-size", args.batch_queries,
                    "--concurrency", 1,
                    "--warmup-runs", args.warmup_runs,
                    "--measured-runs", args.measured_runs,
                    "--sweep", f"{spec['axis']}={','.join(map(str, spec['values']))}",
                    "--label", variant["label"] + f" · MT{args.concurrency}",
                    "--json-output", report,
                ]
                if variant["rerank"]:
                    command.extend([
                        "--rerank-base", base,
                        "--rerank-candidates", variant["rerank"],
                    ])
                command = bound_command(command, f"0-{args.concurrency - 1}", True)
                print(f"MT start {key} points={len(spec['values'])}", flush=True)
                run_logged(command, logs / f"mt-{key}.log", environment(args.concurrency))
                parsed = json.loads(report.read_text(encoding="utf-8"))
                points = parsed["search_sweep"]["points"]
                if len(points) != len(spec["values"]):
                    raise RuntimeError(f"{key}: incomplete MT sweep")
                print(f"MT done {key} points={len(points)}", flush=True)

    if "st" in stages:
        for spec in specs:
            for variant in variants(spec):
                key = spec["name"] + variant["suffix"]
                source = mt_results / f"{key}-mt{args.concurrency}.json"
                if not source.is_file():
                    raise FileNotFoundError(f"missing MT curve for ST: {source}")
                value, recall = choose_point(source, 0.90)
                report = st_results / f"{key}-{spec['axis']}{value}-st.json"
                if report.is_file() and not args.force:
                    print(f"ST skip {report.name}", flush=True)
                    continue
                command = [
                    tools / "hypervec_eval", "--index", indexes / f"{spec['name']}.index",
                    "--queries", queries, "--ground-truth", truth,
                    "--metric", "l2", "--k", 10,
                    "--query-batch-size", 1, "--concurrency", 1,
                    "--warmup-runs", 0, "--measured-runs", 1,
                    "--search-param", f"{spec['axis']}={value}",
                    "--label", variant["label"] + " · ST",
                    "--json-output", report,
                ]
                if variant["rerank"]:
                    command.extend([
                        "--rerank-base", base,
                        "--rerank-candidates", variant["rerank"],
                    ])
                command = bound_command(command, "0", False)
                print(f"ST start {report.name} recall={recall:.6f}", flush=True)
                run_logged(command, logs / f"st-{report.stem}.log", environment(1))
                print(f"ST done {report.name}", flush=True)

    if "deploy" in stages:
        runner = Path(__file__).resolve().with_name("dual_process_runner.py")
        deployment_specs = [
            ("hnsw", "ef_search"),
            ("nsg", "ef_search"),
            ("ivf_flat", "nprobe"),
            ("ivf_rabitq-rr200", "nprobe"),
        ]
        for key, axis in deployment_specs:
            spec = next(item for item in INDEXES if item["name"] == key.split("-")[0])
            source = results / f"{key}-1x{args.concurrency}.json"
            if not source.is_file():
                raise FileNotFoundError(f"missing main curve for deployment: {source}")
            for target in (0.90, 0.95):
                value, recall = choose_point(source, target)
                half = args.concurrency // 2
                # Two memory-placement policies are measured so the process
                # split can be separated from the NUMA-locality gain: the
                # main curve interleaves memory across both nodes.
                policies = {
                    "numa": (
                        f"numactl --physcpubind=0-{half - 1} --membind=0",
                        f"numactl --physcpubind={half}-{args.concurrency - 1} --membind=1",
                    ),
                    "interleave": (
                        f"numactl --physcpubind=0-{half - 1} --interleave=all",
                        f"numactl --physcpubind={half}-{args.concurrency - 1} --interleave=all",
                    ),
                }
                for policy, prefixes in policies.items():
                    report = results / f"{key}-{axis}{value}-2x{half}-{policy}.json"
                    if report.is_file() and not args.force:
                        print(f"DEPLOY skip {report.name}", flush=True)
                        continue
                    command = [
                        sys.executable, runner,
                        "--eval", tools / "hypervec_eval",
                        "--index", indexes / f"{spec['name']}.index",
                        "--queries", queries, "--ground-truth", truth,
                        "--metric", "l2", "--k", 10,
                        "--process-threads", half, half,
                        "--warmup-runs", args.warmup_runs,
                        "--measured-runs", args.measured_runs,
                        "--search-param", f"{axis}={value}",
                        "--gate-timeout-seconds", 600,
                        # The parameter is part of the label: without it two
                        # sweep points of one index collide and the comparer
                        # has to append an occurrence suffix.
                        "--label", f"{key} {axis}={value} · 2×{half} {policy}",
                        "--output", report,
                    ]
                    if key.endswith("-rr200"):
                        command.extend([
                            "--rerank-base", base, "--rerank-candidates", 200,
                        ])
                    if shutil_which("numactl"):
                        command.extend([
                            "--process-0-prefix", prefixes[0],
                            "--process-1-prefix", prefixes[1],
                        ])
                    print(f"DEPLOY start {report.name} recall={recall:.6f}", flush=True)
                    run_logged(command, logs / f"deploy-{report.stem}.log",
                               environment(1))
                    print(f"DEPLOY done {report.name}", flush=True)

    if "report" in stages:
        report_dir = output / "report"
        report_dir.mkdir(parents=True, exist_ok=True)
        command = [tools / "hypervec_compare"]
        for path in sorted(mt_results.glob("*.json")):
            command.extend(["--result", path])
        for path in sorted(results.glob("*-2x*.json")):
            command.extend(["--result", path])
        for path in sorted(results.glob("*-1x*.json")):
            command.extend(["--deployment-reference", path])
        for path in sorted(st_results.glob("*.json")):
            command.extend(["--st-result", path])
        for path in sorted(indexes.glob("*-build.json")):
            command.extend(["--build-manifest", path])
        command.extend([
            "--dataset", "SIFT-1M（1,000,000 × 128，L2）",
            "--recall-targets", "0.80,0.85,0.90,0.95,0.98",
            "--scenario-recall", "0.90",
            "--json-output", report_dir / "comparison.json",
            "--html-output", report_dir / "index.html",
        ])
        print("REPORT start", flush=True)
        run_logged(command, logs / "report.log")
        print(f"REPORT done {report_dir / 'index.html'}", flush=True)

    print("Benchmark stages completed.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"bench_sift1m: {error}", file=sys.stderr)
        sys.exit(1)
