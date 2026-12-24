# HyperVec evaluation tools

Five executables form a file-based pipeline and its comparison layer; every
artifact is SHA-256 fingerprinted so a mismatch is detectable rather than
silently scored.

| Stage | Tool | Input | Output |
| --- | --- | --- | --- |
| 1. Prepare | `hypervec_dataset prepare` | source `.fvecs` | disjoint `base.fvecs`, `queries.fvecs`, metadata |
| 1'. Import | `hypervec_convert_hdf5` | ANN `.hdf5` | the same three plus `ground-truth.ivecs` |
| 2. Ground truth | `hypervec_ground_truth` | base, queries | exact `.ivecs`, optional `--provenance` |
| 3. Build | `hypervec_build` | base | persisted index, manifest, optional `--provenance` |
| 4. Evaluate | `hypervec_eval` | index, queries, ground truth | recall, latency, QPS, memory |
| 5. Compare | `hypervec_compare` | eval JSON reports, optional build manifests | aligned grids, scenario verdicts, qualitative suitability |
Stages 1 and 1' are alternatives: `prepare` holds query rows out of the base so a
query cannot match itself; importing keeps the source's split and neighbours. Give
stage 2 and 3 `--provenance`, then pass both records to stage 4
with `--build-provenance` and `--ground-truth-provenance` to reject an index that
is not the one stage 3 built, or a ground truth computed from a base other than
the indexed one. `--sweep NAME=v1,v2,...` evaluates one runtime parameter over
several values with the index loaded once. `--label TEXT` stores a
human-readable configuration identifier in the JSON report so `hypervec_compare`
can name each configuration; untagged reports fall back to the file name.
`--concurrency` above one shares one
index across threads, so `--assume-read-only` must assert `Search` mutates
nothing; there is no read-only load mode. `--k` must not exceed the stored vector
count.

## Optional exact reranking

Retrieve a wider candidate set approximately, then score those candidates
exactly against the original float32 base:

```sh
hypervec_eval --index compressed.index --queries query.fvecs \
  --ground-truth truth.ivecs --metric l2 --k 10 \
  --rerank-base base.fvecs --rerank-candidates 128 \
  --json-output reranked.json
```

The base must contain exactly the vectors used to build the index, **in index
label order**. The tool checks dimensions and row count and records path, size
and SHA-256, but cannot independently prove ID order. Keep the base available
across index save/load: raw vectors are *not* written to compressed index files.
Only squared L2 and inner product are supported and candidates must be at least
`k`. Reranking is refused for `id_map` indexes, whose labels are external IDs
rather than base rows. Useful for PQ, OPQ-PQ, LVQ and IVF-RaBitQ when
approximate distances misorder candidates; it cannot recover a true neighbour
the index never returned. Exact-storage graph/IVF indexes and DiskANN already
hold or rerank raw vectors. The base adds roughly `n * d * 4` bytes.

`peak_rss_bytes` is a whole-process high-water mark that also covers queries,
ground truth and rerank base, so it is not comparable across algorithms;
`index_load_rss_delta_bytes` is the closer estimate of index footprint.

## Comparing configurations and scenario suitability

`hypervec_compare` reads two or more `--result` JSON reports (plus optional
`--build-manifest` records, matched to results by the index SHA-256) and
aligns every measured curve at the requested `--recall-targets`:

```sh
hypervec_eval --index hnsw.index --label "HNSW(m=32)" --json-output hnsw.json ...
hypervec_eval --index nsg.index --label "NSG(deg=48)" --json-output nsg.json ...

hypervec_compare --result hnsw.json --result nsg.json \
  --build-manifest hnsw-build.json --build-manifest nsg-build.json \
  --scenario-recall 0.90 \
  --json-output comparison.json --html-output comparison.html
```

Open `comparison.html` directly in a browser. It is a self-contained offline
report styled as a compact technical paper, with serif figure typography,
low-saturation series colors and no CDN or server dependency. It contains
compact scenario verdicts, log-scaled Recall–QPS and single-query Recall–p99
curves with per-series markers and a scenario-recall reference line, a
recall-target selector for the core metric table, memory/build bars and
per-configuration suitability summaries. Use the print button to archive it
through the browser's PDF printer.

The CLI prints throughput, mean-latency and p99-latency grids interpolated at
each recall target, a static profile (queries, `k`, concurrency, index RSS,
build time when a manifest matched, top recall), per-scenario winners and a
qualitative suitability paragraph for every configuration. Built-in scenarios:
batch throughput, single-query mean latency and single-query p99 latency at
`--scenario-recall` (latency only scores `concurrency=1` reports), loaded-index
memory, build time when manifests are supplied, and the recall ceiling. Memory
and build rankings only include configurations with a measured point reaching
the scenario recall. One build manifest is attached to every result with the
same index SHA-256, so multiple search-parameter reports can share it.

Interpolation is defined only between measured points. A target below or above
the measured recall range is `n/a`; values are never clamped or extrapolated.
Reports must have the same query count, `k`, semantic metric, query SHA-256 and
ground-truth SHA-256. Missing fingerprints or a mismatch rejects the comparison
by default. `--allow-incompatible` retains raw curves and grids for inspection,
but disables grid best values, all scenario winners and qualitative advantages.
Concurrency and available execution-environment differences are printed as
warnings; use the same host and settings for performance rankings.

For per-query percentiles, run `hypervec_eval --query-batch-size 1`. Percentiles
describe individual `Search` calls and are never divided by batch size. Batch
percentiles (`query_batch_size > 1`) are dropped from per-query grids and p99
scenarios, including concurrent runs. Concurrent runs with `query_batch_size 1`
keep their percentiles and feed the `concurrent_p99_latency` scenario; the
single-query online scenarios still require `concurrency=1`. Concurrent wall
time per query is an inverse-throughput figure, so mean latency grids and the
online mean-latency scenario remain restricted to `concurrency=1`. Reports
without single-query percentiles remain usable for the other metrics and
scenarios.

The report also contains a global Recall–QPS `pareto_front`, per-target
`target_summary` leaders, `rerank_analysis` for quantized-versus-exact-rerank
pairs sharing one index SHA-256 and parameter record, and data-derived
`findings`. Targets outside the measured recall range stay `n/a`; no value is
extrapolated.

Unlabelled reports fall back to the file name; duplicate labels get an
occurrence suffix. The JSON retains the original
`hypervec-compare-report-v1` fields and adds `comparability`, raw `curve`
points, p50/p95/p99 grids, scenario directions and ineligibility reasons. The
HTML embeds exactly the same JSON. When every report shares one index structure
the header notes that the verdicts rank parameter configurations rather than
structures.

## Single-thread latency and MT/ST report inputs

`--st-result FILE` adds a single-process, single-thread, single-query-batch
measurement to the top-level `single_thread_latency` array. It must contain one
point measured with `OMP_NUM_THREADS=1`, `--concurrency 1` and
`--query-batch-size 1`; the report exposes the measured mean and p50/p95/p99
without ranking it. ST records do not enter the main Recall–QPS curves, Pareto
front, metric grids, scenarios or deployment pairing.

`--deployment-reference FILE` supplies the single-process reference for a
multi-process aggregate when the main curves use a different measurement
protocol. Without this option, deployment pairs continue to use the main
single-process configurations. ST and deployment-reference reports still have
their query, ground-truth, `k` and metric fingerprints checked, but their
intentional concurrency and batch-size differences do not create environment
warnings for the MT curves. `--dataset TEXT` optionally names the dataset in the
report header.

The simplified HTML keeps throughput, memory, build-cost and recall-ceiling
scenarios, one Recall–QPS figure, Pareto and rerank analyses, and a separate ST
mean/p50/p95/p99 table. Online mean-latency and concurrent-p99 scenarios,
scenario ineligibility notes, the deployment section and the per-vector RSS
chart are not displayed. Deployment records and all other existing JSON fields
remain available for other consumers.

## Comparing single-process and dual-process deployments

`hypervec_dual_process` (source: `dual_process_runner.py`) measures the same
index and runtime point with two processes instead of one. Each process loads
its own index copy, completes warmup, signals `--ready-file`, and waits on a
shared `--start-gate`; both enter the timed region together. The runner records
absolute per-process windows, so aggregate QPS is computed from the common wall
clock rather than by adding two independent QPS values:

```sh
hypervec_dual_process --eval hypervec_eval --index hnsw.index \
  --queries queries.fvecs --ground-truth truth.ivecs --metric l2 --k 10 \
  --search-param ef_search=64 --process-threads 32 32 \
  --warmup-runs 1 --measured-runs 3 \
  --process-0-prefix "numactl --physcpubind=0-31 --membind=0" \
  --process-1-prefix "numactl --physcpubind=32-63 --membind=1" \
  --label "HNSW ef=64 · 2x32 numa" --output hnsw-2x32.json
```

Each child always uses `--query-batch-size 1`, so merged raw samples give true
single-query p50/p95/p99. Aggregation rejects mismatched fingerprints,
workloads, search parameters, rerank settings or measured-run counts, and it
also rejects measurement windows with insufficient overlap (default: at least
50% of the longer window). The resulting eval-v2-compatible report records
`execution.processes=2`, `process_threads`, summed index-load RSS, and the
original per-process metrics. Pass it to `hypervec_compare` together with the
single-process curves: reports with `processes>1` are emitted in
`deployment_configurations` and paired with their single-process reference in
`deployment_analysis`. They never enter the main Recall–QPS curves, Pareto
front, metric grids or scenario winners.

Memory placement is part of the deployment being measured. If the single
process uses `--interleave=all` and the dual processes use NUMA-local
`--membind`, their QPS ratio mixes the process split with NUMA locality. Run an
additional `--interleave=all` dual-process variant when the two effects must be
separated. Index-load RSS is summed across processes, so the duplicated index
memory remains visible beside any throughput gain.

`hypervec_eval` exposes the underlying synchronization directly for other
orchestrators: `--ready-file`, `--start-gate`, `--done-file` and
`--gate-timeout-seconds` are required together and only support single-point
(non-sweep) runs. `--latency-samples` includes the sorted raw call latencies in
the JSON and is likewise restricted to single-point runs.

## Reproducing the SIFT-1M benchmark

`hypervec_bench_sift1m` (source: `bench_sift1m.py`) builds nine index families,
checks serial/concurrent recall equality, runs query-concurrent reference sweeps
and full-batch MT curves, measures representative ST points, performs 2×32
comparisons, and writes the offline report:

```sh
hypervec_bench_sift1m --tools-dir /path/to/eval-binaries \
  --dataset-dir /path/to/sift1m --output-dir /path/to/results \
  --stages build,precheck,sweep,mt,st,deploy,report
```

MT uses one 10,000-query Search call with `OMP_NUM_THREADS=64`, warmup 1 and
three measured runs. ST uses `OMP_NUM_THREADS=1`, one query per Search call,
warmup 0 and one measured run, choosing the measured point closest to Recall
0.90 for each of the 11 configurations. The query-concurrent `sweep` stage is
retained solely as the reference for the independent dual-process comparison.

Stages are independently resumable and existing artifacts are reused. Use
`--only hnsw,ivf_pq` for a subset or `--force` to regenerate. The DiskANN
configuration uses `cache_capacity_pages=300000`, because the default 1024
pages (4 MiB) cannot hold the 1.16 GB node file and causes eviction churn under
concurrent queries. No curve point is synthesized; every point comes from a
real `hypervec_eval` measurement.

LVQ now uses mean-centered, per-vector scalar quantization: `nbits` (1–8)
applies **to each dimension**, and `nlocal` is no longer a valid parameter.
LVQ-8 on 300 dimensions uses 308 bytes per vector. The old whole-vector codebook
format is incompatible; rebuild previously saved LVQ, IVF-LVQ and HNSW-LVQ
indexes from the original vectors.
