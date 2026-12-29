/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>  // NOLINT(build/c++17): the project requires C++20.
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "eval/compare_html.h"
#include "eval/json_util.h"
#include "eval/json_value.h"

namespace {

using hypervec::eval_cli::JsonValue;

enum class Metric {
  kRecall,
  kQueriesPerSecond,
  kMeanLatencyMs,
  kP50LatencyMs,
  kP95LatencyMs,
  kP99LatencyMs
};

struct CommandLine {
  std::vector<std::string> result_paths;
  std::vector<std::string> manifest_paths;
  std::vector<std::string> st_result_paths;
  std::vector<std::string> deployment_reference_paths;
  std::vector<double> recall_targets;
  double scenario_recall = 0.90;
  std::string json_output_path;
  std::string html_output_path;
  std::string dataset_name;
  bool allow_incompatible = false;
  bool show_help = false;
};

void PrintUsage(std::ostream& output) {
  output << "Usage: hypervec_compare --result R1.json --result R2.json [...] "
            "[options]\n"
         << "Options:\n"
         << "  --result FILE.json          Repeatable; a hypervec_eval JSON "
            "report\n"
         << "  --build-manifest FILE.json  Repeatable; a hypervec_build "
            "manifest,\n"
         << "                              matched to results by the index "
            "SHA-256\n"
         << "  --st-result FILE.json       Repeatable single-thread per-query "
            "latency report\n"
         << "  --deployment-reference FILE.json  Single-process reference used "
            "only for deployment pairing\n"
         << "  --recall-targets LIST       Comma-separated recall targets "
            "(default:\n"
         << "                              0.80,0.85,0.90,0.95,0.98)\n"
         << "  --scenario-recall T         Recall used to gate and score "
            "scenarios "
            "(default: 0.90)\n"
         << "  --json-output FILE          Optional machine-readable "
            "comparison report\n"
         << "  --html-output FILE          Optional self-contained offline "
            "dashboard\n"
         << "  --allow-incompatible        Display incompatible inputs without "
            "scenario rankings\n"
         << "  --help                      Show this message\n";
}

std::string_view RequireValue(int argc, char** argv, int* position,
                              std::string_view option) {
  if (*position + 1 >= argc) {
    throw std::runtime_error("missing value for " + std::string(option));
  }
  ++*position;
  return argv[*position];
}

double ParseFraction(std::string_view token, const char* option) {
  const std::string text(token);
  errno = 0;
  char* end = nullptr;
  const double value = std::strtod(text.c_str(), &end);
  if (end == nullptr || *end != '\0' || end == text.c_str() || !(value > 0.0) ||
      value > 1.0) {
    throw std::runtime_error(std::string(option) +
                             " must be a fraction in (0, 1]");
  }
  return value;
}

std::vector<double> ParseRecallTargets(std::string_view list) {
  std::vector<double> targets;
  size_t start = 0;
  while (start <= list.size()) {
    const size_t comma = list.find(',', start);
    const std::string_view token = list.substr(
        start, (comma == std::string_view::npos ? list.size() : comma) - start);
    if (token.empty()) {
      throw std::runtime_error("--recall-targets contains an empty value");
    }
    targets.push_back(ParseFraction(token, "--recall-targets"));
    if (comma == std::string_view::npos) {
      break;
    }
    start = comma + 1;
  }
  if (targets.empty()) {
    throw std::runtime_error("--recall-targets must not be empty");
  }
  return targets;
}

CommandLine ParseCommandLine(int argc, char** argv) {
  CommandLine command;
  for (int position = 1; position < argc; ++position) {
    const std::string_view argument = argv[position];
    if (argument == "--help") {
      command.show_help = true;
    } else if (argument == "--result") {
      command.result_paths.emplace_back(
          RequireValue(argc, argv, &position, argument));
    } else if (argument == "--build-manifest") {
      command.manifest_paths.emplace_back(
          RequireValue(argc, argv, &position, argument));
    } else if (argument == "--st-result") {
      command.st_result_paths.emplace_back(
          RequireValue(argc, argv, &position, argument));
    } else if (argument == "--deployment-reference") {
      command.deployment_reference_paths.emplace_back(
          RequireValue(argc, argv, &position, argument));
    } else if (argument == "--recall-targets") {
      command.recall_targets =
          ParseRecallTargets(RequireValue(argc, argv, &position, argument));
    } else if (argument == "--scenario-recall") {
      command.scenario_recall = ParseFraction(
          RequireValue(argc, argv, &position, argument), "--scenario-recall");
    } else if (argument == "--json-output") {
      command.json_output_path =
          std::string(RequireValue(argc, argv, &position, argument));
    } else if (argument == "--html-output") {
      command.html_output_path =
          std::string(RequireValue(argc, argv, &position, argument));
    } else if (argument == "--dataset") {
      command.dataset_name = RequireValue(argc, argv, &position, argument);
    } else if (argument == "--allow-incompatible") {
      command.allow_incompatible = true;
    } else {
      throw std::runtime_error("unknown option: " + std::string(argument));
    }
  }
  return command;
}

/** One measured runtime point. Percentiles remain optional for old reports. */
struct Measurement {
  double recall = 0.0;
  double queries_per_second = 0.0;
  double mean_latency_ms = 0.0;
  int64_t query_batch_size = -1;
  std::string parameters;
  std::optional<double> p50_latency_ms;
  std::optional<double> p95_latency_ms;
  std::optional<double> p99_latency_ms;
};

struct Configuration {
  std::string label;
  std::string format_name;
  std::string parameter_family;
  std::string source_file;
  std::string semantic_metric;
  std::string index_sha256;
  std::string query_sha256;
  std::string ground_truth_sha256;
  int64_t query_count = 0;
  int64_t k = 0;
  int64_t concurrency = 1;
  int64_t query_batch_size = -1;
  int64_t omp_max_threads = -1;
  int64_t hardware_concurrency = -1;
  bool rerank_enabled = false;
  int64_t rerank_candidates = 0;
  int64_t processes = 1;
  int64_t process_threads = -1;
  int64_t measured_runs = -1;
  std::string query_path;
  std::vector<std::string> search_parameters;
  std::optional<double> index_rss_delta_bytes;
  std::optional<double> peak_rss_bytes;
  std::optional<double> build_seconds;
  std::vector<Measurement> curve;  // ascending recall
};

struct Comparability {
  std::vector<std::string> issues;
  std::vector<std::string> warnings;

  bool IsComparable() const { return issues.empty(); }
};

const JsonValue* FindObject(const JsonValue& parent, const char* key) {
  const JsonValue* found = parent.Find(key);
  if (found == nullptr || !found->IsObject()) {
    return nullptr;
  }
  return found;
}

std::optional<double> ReadFinite(const JsonValue& node, const char* key) {
  const std::optional<double> value = node.FindNumber(key);
  if (!value.has_value() || !std::isfinite(*value)) {
    return std::nullopt;
  }
  return value;
}

std::optional<double> ReadNonNegative(const JsonValue& node, const char* key,
                                      const std::string& origin) {
  const std::optional<double> value = node.FindNumber(key);
  if (value.has_value() && (!std::isfinite(*value) || *value < 0.0)) {
    throw std::runtime_error(origin + ": " + key +
                             " must be finite and non-negative");
  }
  return value;
}

std::optional<int64_t> ReadInteger(const JsonValue& node, const char* key,
                                   int64_t minimum,
                                   const std::string& origin) {
  const std::optional<double> value = ReadFinite(node, key);
  if (!value.has_value()) {
    return std::nullopt;
  }
  if (*value < static_cast<double>(minimum) || std::floor(*value) != *value) {
    throw std::runtime_error(origin + ": " + key +
                             " must be an integer greater than or equal to " +
                             std::to_string(minimum));
  }
  return static_cast<int64_t>(*value);
}

std::vector<std::string> ReadSearchParameters(const JsonValue& execution,
                                              const std::string& origin) {
  const JsonValue* parameters = execution.Find("search_parameters");
  if (parameters == nullptr) {
    return {};
  }
  if (!parameters->IsArray()) {
    throw std::runtime_error(origin +
                             ": execution.search_parameters must be an array");
  }
  std::vector<std::string> result;
  for (const JsonValue& parameter : parameters->AsArray()) {
    if (parameter.type() != JsonValue::Type::kString) {
      throw std::runtime_error(
          origin + ": execution.search_parameters entries must be strings");
    }
    result.push_back(parameter.AsString());
  }
  std::sort(result.begin(), result.end());
  return result;
}

std::optional<int64_t> ReadProcessThreads(const JsonValue& execution,
                                          const std::string& origin) {
  const JsonValue* value = execution.Find("process_threads");
  if (value == nullptr || value->IsNull()) {
    return std::nullopt;
  }
  const auto read_one = [&](const JsonValue& item, size_t position) {
    if (item.type() != JsonValue::Type::kNumber ||
        !std::isfinite(item.AsNumber()) || item.AsNumber() < 1 ||
        std::floor(item.AsNumber()) != item.AsNumber()) {
      throw std::runtime_error(
          origin + ": execution.process_threads entries must be positive "
                   "integers (entry " + std::to_string(position) + ")");
    }
    return static_cast<int64_t>(item.AsNumber());
  };
  if (value->type() == JsonValue::Type::kNumber) {
    return read_one(*value, 0);
  }
  if (!value->IsArray() || value->AsArray().empty()) {
    throw std::runtime_error(
        origin + ": execution.process_threads must be a positive integer or a "
                 "non-empty array of per-process thread counts");
  }
  const int64_t first = read_one(value->AsArray().front(), 0);
  for (size_t offset = 1; offset < value->AsArray().size(); ++offset) {
    if (read_one(value->AsArray()[offset], offset) != first) {
      // execution.concurrency already records their sum. A single scalar
      // process_threads is retained only for the usual symmetric deployment.
      return -1;
    }
  }
  return first;
}

Measurement ReadMeasurement(const JsonValue& node, const std::string& origin) {
  const std::optional<double> recall = ReadFinite(node, "recall_at_k");
  const std::optional<double> throughput =
      ReadFinite(node, "queries_per_second");
  const std::optional<double> latency = ReadFinite(node, "mean_latency_ms");
  if (!recall.has_value() || !throughput.has_value() || !latency.has_value()) {
    throw std::runtime_error(
        origin +
        ": measurement point lacks recall_at_k, queries_per_second or "
        "mean_latency_ms");
  }
  if (*recall < 0.0 || *recall > 1.0 || *throughput < 0.0 || *latency < 0.0) {
    throw std::runtime_error(origin +
                             ": measurement values must be non-negative and "
                             "recall_at_k must not exceed 1");
  }
  Measurement point;
  point.recall = *recall;
  point.queries_per_second = *throughput;
  point.mean_latency_ms = *latency;
  if (const JsonValue* parameters = node.Find("parameters");
      parameters != nullptr) {
    if (parameters->type() != JsonValue::Type::kString) {
      throw std::runtime_error(origin +
                               ": measurement parameters must be a string");
    }
    point.parameters = parameters->AsString();
  }
  if (const JsonValue* percentiles = FindObject(node, "batch_latency_ms")) {
    const std::optional<double> batch_size =
        ReadFinite(*percentiles, "query_batch_size");
    if (batch_size.has_value()) {
      if (*batch_size < 1.0 || std::floor(*batch_size) != *batch_size) {
        throw std::runtime_error(
            origin + ": query_batch_size must be a positive integer");
      }
      point.query_batch_size = static_cast<int64_t>(*batch_size);
    }
    // Percentiles describe individual Search calls. Only a batch size of one
    // makes them per-query latency; never divide a batch percentile by count.
    if (point.query_batch_size == 1) {
      point.p50_latency_ms = ReadNonNegative(*percentiles, "p50", origin);
      point.p95_latency_ms = ReadNonNegative(*percentiles, "p95", origin);
      point.p99_latency_ms = ReadNonNegative(*percentiles, "p99", origin);
    }
  }
  return point;
}

Configuration LoadResult(const std::string& path_text) {
  const std::filesystem::path path(path_text);
  const JsonValue root = JsonValue::ParseFile(path);
  const std::string format = root.FindStringOr("format", "");
  if (format.rfind("hypervec-eval-report", 0) != 0) {
    throw std::runtime_error(path.string() +
                             ": unsupported report format: " + format);
  }
  Configuration config;
  config.source_file = path_text;
  config.label = root.FindStringOr("label", path.stem().string());
  if (config.label.empty()) {
    config.label = path.filename().string();
  }
  const JsonValue* index = FindObject(root, "index");
  if (index == nullptr) {
    throw std::runtime_error(path.string() + ": report has no index object");
  }
  config.format_name = index->FindStringOr("format_name", "unknown");
  config.parameter_family = index->FindStringOr("parameter_family", "");
  if (const JsonValue* workload = FindObject(root, "workload")) {
    const std::optional<double> queries = workload->FindNumber("query_count");
    if (queries.has_value()) {
      config.query_count = static_cast<int64_t>(*queries);
    }
    const std::optional<double> k = workload->FindNumber("k");
    if (k.has_value()) {
      config.k = static_cast<int64_t>(*k);
    }
    config.semantic_metric = workload->FindStringOr("semantic_metric", "");
    config.query_path = workload->FindStringOr("queries", "");
  }
  if (const JsonValue* execution = FindObject(root, "execution")) {
    const std::optional<double> concurrency =
        execution->FindNumber("concurrency");
    if (concurrency.has_value()) {
      config.concurrency = static_cast<int64_t>(*concurrency);
    }
    if (const std::optional<int64_t> measured_runs =
            ReadInteger(*execution, "measured_runs", 1, path.string());
        measured_runs.has_value()) {
      config.measured_runs = *measured_runs;
    }
    if (const std::optional<int64_t> processes =
            ReadInteger(*execution, "processes", 1, path.string());
        processes.has_value()) {
      config.processes = *processes;
    }
    if (const std::optional<int64_t> process_threads =
            ReadProcessThreads(*execution, path.string());
        process_threads.has_value()) {
      config.process_threads = *process_threads;
    }
    config.search_parameters =
        ReadSearchParameters(*execution, path.string());
    if (const JsonValue* environment = FindObject(*execution, "environment")) {
      const std::optional<double> omp_threads =
          environment->FindNumber("omp_max_threads");
      if (omp_threads.has_value()) {
        config.omp_max_threads = static_cast<int64_t>(*omp_threads);
      }
      const std::optional<double> hardware_threads =
          environment->FindNumber("hardware_concurrency");
      if (hardware_threads.has_value()) {
        config.hardware_concurrency = static_cast<int64_t>(*hardware_threads);
      }
    }
  }
  if (const JsonValue* rerank = FindObject(root, "rerank")) {
    if (const JsonValue* enabled = rerank->Find("enabled");
        enabled != nullptr) {
      if (enabled->type() != JsonValue::Type::kBool) {
        throw std::runtime_error(path.string() +
                                 ": rerank.enabled must be boolean");
      }
      config.rerank_enabled = enabled->AsBool();
    }
    if (const std::optional<int64_t> candidates =
            ReadInteger(*rerank, "candidates", 0, path.string());
        candidates.has_value()) {
      config.rerank_candidates = *candidates;
    }
  }
  if (const JsonValue* resources = FindObject(root, "resources")) {
    config.index_rss_delta_bytes = ReadNonNegative(
        *resources, "index_load_rss_delta_bytes", path.string());
    config.peak_rss_bytes =
        ReadNonNegative(*resources, "peak_rss_bytes", path.string());
  }
  if (const JsonValue* artifacts = FindObject(root, "artifacts")) {
    if (const JsonValue* artifact = FindObject(*artifacts, "index")) {
      config.index_sha256 = artifact->FindStringOr("sha256", "");
    }
    if (const JsonValue* artifact = FindObject(*artifacts, "queries")) {
      config.query_sha256 = artifact->FindStringOr("sha256", "");
    }
    if (const JsonValue* artifact = FindObject(*artifacts, "ground_truth")) {
      config.ground_truth_sha256 = artifact->FindStringOr("sha256", "");
    }
  }
  std::vector<Measurement> curve;
  if (const JsonValue* sweep = FindObject(root, "search_sweep")) {
    const JsonValue* points = sweep->Find("points");
    if (points != nullptr && points->IsArray()) {
      for (const JsonValue& point : points->AsArray()) {
        Measurement measurement = ReadMeasurement(point, path.string());
        if (const JsonValue* parameters = point.Find("parameters");
            parameters != nullptr) {
          if (parameters->type() != JsonValue::Type::kString) {
            throw std::runtime_error(
                path.string() + ": sweep point parameters must be a string");
          }
          measurement.parameters = parameters->AsString();
        }
        curve.push_back(std::move(measurement));
      }
    }
  }
  if (curve.empty()) {
    if (const JsonValue* metrics = FindObject(root, "metrics")) {
      Measurement measurement = ReadMeasurement(*metrics, path.string());
      if (measurement.parameters.empty() && !config.search_parameters.empty()) {
        // A single-point evaluation has no sweep records; its runtime options
        // live in execution.search_parameters. Join them so rerank and
        // deployment pairing can match the sweep-point parameter strings.
        std::string joined;
        for (const std::string& parameter : config.search_parameters) {
          if (!joined.empty()) {
            joined += ",";
          }
          joined += parameter;
        }
        measurement.parameters = std::move(joined);
      }
      curve.push_back(std::move(measurement));
    }
  }
  if (curve.empty()) {
    throw std::runtime_error(path.string() + ": report has no measurements");
  }
  config.query_batch_size = curve.front().query_batch_size;
  for (Measurement& point : curve) {
    if (point.query_batch_size != config.query_batch_size) {
      config.query_batch_size = -1;
    }
    if (point.query_batch_size != 1) {
      point.p50_latency_ms.reset();
      point.p95_latency_ms.reset();
      point.p99_latency_ms.reset();
    }
  }
  std::sort(curve.begin(), curve.end(),
            [](const Measurement& lhs, const Measurement& rhs) {
              return lhs.recall < rhs.recall;
            });
  config.curve = std::move(curve);
  return config;
}

struct Manifest {
  std::string path;
  double build_seconds = 0.0;
  std::string index_sha256;
};

Manifest LoadManifest(const std::string& path_text) {
  const std::filesystem::path path(path_text);
  const JsonValue root = JsonValue::ParseFile(path);
  const std::string format = root.FindStringOr("format", "");
  if (format.rfind("hypervec-build-report", 0) != 0) {
    throw std::runtime_error(path.string() +
                             ": unsupported manifest format: " + format);
  }
  const JsonValue* timing = FindObject(root, "timing");
  const std::optional<double> build_seconds =
      timing == nullptr
          ? std::nullopt
          : ReadNonNegative(*timing, "build_seconds", path.string());
  if (!build_seconds.has_value()) {
    throw std::runtime_error(path.string() +
                             ": manifest lacks timing.build_seconds");
  }
  const JsonValue* artifacts = FindObject(root, "artifacts");
  const JsonValue* artifact =
      artifacts == nullptr ? nullptr : FindObject(*artifacts, "index");
  const std::string sha256 =
      artifact == nullptr ? "" : artifact->FindStringOr("sha256", "");
  if (sha256.empty()) {
    throw std::runtime_error(path.string() +
                             ": manifest index artifact has no SHA-256");
  }
  Manifest manifest;
  manifest.path = path_text;
  manifest.build_seconds = *build_seconds;
  manifest.index_sha256 = sha256;
  return manifest;
}

void AttachManifests(std::vector<Configuration>* configurations,
                     const std::vector<Manifest>& manifests) {
  for (const Manifest& manifest : manifests) {
    bool matched = false;
    for (Configuration& config : *configurations) {
      if (config.index_sha256.empty() ||
          config.index_sha256 != manifest.index_sha256) {
        continue;
      }
      matched = true;
      if (config.build_seconds.has_value() &&
          *config.build_seconds != manifest.build_seconds) {
        throw std::runtime_error("conflicting build times for index SHA-256 " +
                                 manifest.index_sha256 + " from " +
                                 manifest.path);
      }
      config.build_seconds = manifest.build_seconds;
    }
    if (!matched) {
      throw std::runtime_error("cannot match build manifest " + manifest.path +
                               " to any result by index SHA-256 fingerprint");
    }
  }
}

/** Same-label reports are disambiguated with an occurrence suffix so table
 * columns and JSON members stay addressable. */
void DeduplicateLabels(std::vector<Configuration>* configurations) {
  std::map<std::string, size_t> shared_counts;
  for (const Configuration& config : *configurations) {
    ++shared_counts[config.label];
  }
  std::map<std::string, size_t> next_occurrence;
  std::set<std::string> taken;
  for (Configuration& config : *configurations) {
    if (shared_counts[config.label] > 1) {
      const size_t occurrence = ++next_occurrence[config.label];
      config.label += " (" + std::to_string(occurrence) + ")";
    }
    while (taken.count(config.label) != 0) {
      config.label += "'";
    }
    taken.insert(config.label);
  }
}

Comparability CheckComparability(const std::vector<Configuration>& configs) {
  Comparability result;
  for (const Configuration& config : configs) {
    if (config.query_count <= 0 || config.k <= 0 ||
        config.semantic_metric.empty()) {
      result.issues.push_back(config.label +
                              ": missing query_count, k or semantic_metric");
    }
    if (config.query_sha256.empty() || config.ground_truth_sha256.empty()) {
      result.issues.push_back(
          config.label + ": missing query or ground-truth SHA-256 fingerprint");
    }
  }
  const Configuration& baseline = configs.front();
  for (size_t offset = 1; offset < configs.size(); ++offset) {
    const Configuration& config = configs[offset];
    const auto compare = [&](bool different, const char* field) {
      if (different) {
        result.issues.push_back(std::string(field) + " differs between " +
                                baseline.label + " and " + config.label);
      }
    };
    compare(config.k != baseline.k, "k");
    compare(config.query_count != baseline.query_count, "query_count");
    compare(config.semantic_metric != baseline.semantic_metric,
            "semantic_metric");
    compare(config.query_sha256 != baseline.query_sha256, "query SHA-256");
    compare(config.ground_truth_sha256 != baseline.ground_truth_sha256,
            "ground-truth SHA-256");
  }
  for (size_t offset = 0; offset < configs.size(); ++offset) {
    const Configuration& config = configs[offset];
    if (offset > 0 && config.concurrency != baseline.concurrency) {
      result.warnings.push_back(
          "concurrency differs between " + baseline.label + " and " +
          config.label + "; compare execution settings before ranking QPS");
    }
    if (offset > 0 && config.omp_max_threads >= 0 &&
        baseline.omp_max_threads >= 0 &&
        config.omp_max_threads != baseline.omp_max_threads) {
      result.warnings.push_back("omp_max_threads differs between " +
                                baseline.label + " and " + config.label);
    }
    if (offset > 0 && config.hardware_concurrency >= 0 &&
        baseline.hardware_concurrency >= 0 &&
        config.hardware_concurrency != baseline.hardware_concurrency) {
      result.warnings.push_back("hardware_concurrency differs between " +
                                baseline.label + " and " + config.label +
                                "; verify that the test environment matches");
    }
    if (offset > 0 && config.query_batch_size > 0 &&
        baseline.query_batch_size > 0 &&
        config.query_batch_size != baseline.query_batch_size) {
      result.warnings.push_back(
          "query_batch_size differs between " + baseline.label + " and " +
          config.label + "; QPS reflects different Search call batching");
    }
  }
  return result;
}

/** Interpolates only between points that measured the requested metric. */
std::optional<double> InterpolateAt(const std::vector<Measurement>& curve,
                                    double target_recall, Metric metric) {
  const auto value_of =
      [metric](const Measurement& point) -> std::optional<double> {
    switch (metric) {
      case Metric::kRecall:
        return point.recall;
      case Metric::kQueriesPerSecond:
        return point.queries_per_second;
      case Metric::kMeanLatencyMs:
        return point.mean_latency_ms;
      case Metric::kP50LatencyMs:
        return point.p50_latency_ms;
      case Metric::kP95LatencyMs:
        return point.p95_latency_ms;
      case Metric::kP99LatencyMs:
        return point.p99_latency_ms;
    }
    return std::nullopt;
  };
  const bool higher_is_better =
      metric != Metric::kMeanLatencyMs && metric != Metric::kP50LatencyMs &&
      metric != Metric::kP95LatencyMs && metric != Metric::kP99LatencyMs;
  std::vector<std::pair<double, double>> samples;
  for (const Measurement& point : curve) {
    const std::optional<double> value = value_of(point);
    if (!value.has_value() || !std::isfinite(*value)) {
      continue;
    }
    // Collapse equal-recall sweep points before interpolation so neither exact
    // lookups nor interval boundaries depend on sort stability or input order.
    if (!samples.empty() && samples.back().first == point.recall) {
      if (higher_is_better ? *value > samples.back().second
                           : *value < samples.back().second) {
        samples.back().second = *value;
      }
    } else {
      samples.emplace_back(point.recall, *value);
    }
  }
  if (samples.empty() || target_recall < samples.front().first ||
      target_recall > samples.back().first) {
    return std::nullopt;
  }
  for (const auto& [recall, value] : samples) {
    if (target_recall == recall) {
      return value;
    }
  }
  for (size_t offset = 0; offset + 1 < samples.size(); ++offset) {
    const auto& [lower_recall, lower_value] = samples[offset];
    const auto& [upper_recall, upper_value] = samples[offset + 1];
    if (target_recall > lower_recall && target_recall < upper_recall) {
      const double fraction =
          (target_recall - lower_recall) / (upper_recall - lower_recall);
      return lower_value + fraction * (upper_value - lower_value);
    }
  }
  return std::nullopt;
}

bool IsLatencyMetric(Metric metric) {
  return metric == Metric::kMeanLatencyMs || metric == Metric::kP50LatencyMs ||
         metric == Metric::kP95LatencyMs || metric == Metric::kP99LatencyMs;
}

std::optional<double> InterpolateForConfiguration(const Configuration& config,
                                                  double target,
                                                  Metric metric) {
  // Mean latency in a concurrent run is amortized wall time, not an online
  // request latency. Percentiles from batch-size-one calls remain per-query
  // measurements and are therefore valid for both serial and concurrent runs.
  if (config.concurrency != 1 && metric == Metric::kMeanLatencyMs) {
    return std::nullopt;
  }
  return InterpolateAt(config.curve, target, metric);
}

std::string FormatRounded(double value, int decimals) {
  std::ostringstream text;
  text << std::fixed << std::setprecision(decimals) << value;
  return text.str();
}

std::string FormatThroughput(double queries_per_second) {
  if (queries_per_second >= 10000.0) {
    return FormatRounded(queries_per_second / 1000.0, 1) + "k";
  }
  return FormatRounded(queries_per_second, 0);
}

std::string FormatUs(double milliseconds) {
  return FormatRounded(milliseconds * 1000.0, 1);
}

std::string FormatBytes(double bytes) {
  constexpr double kMebi = 1024.0 * 1024.0;
  constexpr double kGibi = 1024.0 * 1024.0 * 1024.0;
  if (bytes >= kGibi) {
    return FormatRounded(bytes / kGibi, 2) + " GiB";
  }
  if (bytes >= kMebi) {
    return FormatRounded(bytes / kMebi, 1) + " MiB";
  }
  return FormatRounded(bytes, 0) + " B";
}

std::string FormatRecall(double recall) { return FormatRounded(recall, 3); }

enum class Scenario {
  kBatchThroughput,
  kOnlineLatency,
  kOnlineP99Latency,
  kConcurrentP99Latency,
  kMemoryFootprint,
  kBuildCost,
  kAccuracyCeiling
};

bool IsLatencyScenario(Scenario scenario) {
  return scenario == Scenario::kOnlineLatency ||
         scenario == Scenario::kOnlineP99Latency ||
         scenario == Scenario::kConcurrentP99Latency;
}

struct Verdict {
  Scenario scenario;
  std::string display;
  std::string unit;
  bool higher_is_better = true;
  std::optional<std::string> winner;
  std::optional<double> winner_value;
  std::vector<std::pair<std::string, std::optional<double>>> scores;
  std::vector<std::pair<std::string, std::string>> ineligible_reasons;
  std::string note;
};

struct Participation {
  bool participates = false;
  double value = 0.0;
  std::string reason;
};

Participation EvaluateForScenario(const Configuration& config,
                                  Scenario scenario, double scenario_recall) {
  Participation outcome;
  const auto measured_value = [&](Metric metric) {
    return InterpolateAt(config.curve, scenario_recall, metric);
  };
  const auto accept = [&](const std::optional<double>& value,
                          const char* missing_reason) {
    if (value.has_value()) {
      outcome.participates = true;
      outcome.value = *value;
    } else {
      outcome.reason = missing_reason;
    }
  };
  switch (scenario) {
    case Scenario::kBatchThroughput:
      accept(measured_value(Metric::kQueriesPerSecond),
             "scenario recall is outside the measured recall range");
      return outcome;
    case Scenario::kOnlineLatency:
    case Scenario::kOnlineP99Latency:
    case Scenario::kConcurrentP99Latency: {
      const bool concurrent = scenario == Scenario::kConcurrentP99Latency;
      if (concurrent && config.concurrency <= 1) {
        outcome.reason = "concurrent p99 requires concurrency>1";
        return outcome;
      }
      if (!concurrent && config.concurrency != 1) {
        outcome.reason = "online latency requires concurrency=1";
        return outcome;
      }
      const bool p99 = scenario != Scenario::kOnlineLatency;
      if (p99 && config.query_batch_size != 1) {
        outcome.reason =
            "p99 requires query_batch_size=1; batch percentiles are not "
            "per-query latency";
        return outcome;
      }
      const std::optional<double> value =
          measured_value(p99 ? Metric::kP99LatencyMs : Metric::kMeanLatencyMs);
      if (value.has_value()) {
        outcome.participates = true;
        outcome.value = *value;
      } else {
        outcome.reason =
            p99 ? "single-query p99 is unavailable at the scenario recall; use "
                  "--query-batch-size 1"
                : "scenario recall is outside the measured recall range";
      }
      return outcome;
    }
    case Scenario::kMemoryFootprint:
    case Scenario::kBuildCost: {
      if (config.curve.back().recall < scenario_recall) {
        outcome.reason = "no measured point reaches the scenario recall";
        return outcome;
      }
      const bool memory = scenario == Scenario::kMemoryFootprint;
      const std::optional<double>& value =
          memory ? config.index_rss_delta_bytes : config.build_seconds;
      accept(value, memory ? "index load RSS delta is unavailable"
                           : "no matching build manifest was provided");
      return outcome;
    }
    case Scenario::kAccuracyCeiling:
      outcome.participates = true;
      outcome.value = config.curve.back().recall;
      return outcome;
  }
  return outcome;
}

std::string ScenarioDisplay(Scenario scenario, double scenario_recall) {
  switch (scenario) {
    case Scenario::kBatchThroughput:
      return "batch throughput @ recall " + FormatRecall(scenario_recall);
    case Scenario::kOnlineLatency:
      return "mean query latency @ recall " + FormatRecall(scenario_recall);
    case Scenario::kOnlineP99Latency:
      return "single-query p99 latency @ recall " +
             FormatRecall(scenario_recall);
    case Scenario::kConcurrentP99Latency:
      return "concurrent single-query p99 latency @ recall " +
             FormatRecall(scenario_recall);
    case Scenario::kMemoryFootprint:
      return "loaded-index memory";
    case Scenario::kBuildCost:
      return "build time";
    case Scenario::kAccuracyCeiling:
      return "recall ceiling";
  }
  return "";
}

const char* ScenarioKey(Scenario scenario) {
  switch (scenario) {
    case Scenario::kBatchThroughput:
      return "batch_throughput";
    case Scenario::kOnlineLatency:
      return "online_latency";
    case Scenario::kOnlineP99Latency:
      return "online_p99_latency";
    case Scenario::kConcurrentP99Latency:
      return "concurrent_p99_latency";
    case Scenario::kMemoryFootprint:
      return "memory_footprint";
    case Scenario::kBuildCost:
      return "build_cost";
    case Scenario::kAccuracyCeiling:
      return "accuracy_ceiling";
  }
  return "";
}

const char* ScenarioUnit(Scenario scenario) {
  switch (scenario) {
    case Scenario::kBatchThroughput:
      return "qps";
    case Scenario::kOnlineLatency:
    case Scenario::kOnlineP99Latency:
    case Scenario::kConcurrentP99Latency:
      return "us";
    case Scenario::kMemoryFootprint:
      return "bytes";
    case Scenario::kBuildCost:
      return "s";
    case Scenario::kAccuracyCeiling:
      return "recall";
  }
  return "";
}

std::string FormatScenarioValue(Scenario scenario, double value) {
  switch (scenario) {
    case Scenario::kBatchThroughput:
      return FormatThroughput(value) + " qps";
    case Scenario::kOnlineLatency:
    case Scenario::kOnlineP99Latency:
    case Scenario::kConcurrentP99Latency:
      return FormatUs(value) + " us";
    case Scenario::kMemoryFootprint:
      return FormatBytes(value);
    case Scenario::kBuildCost:
      return FormatRounded(value, 1) + " s";
    case Scenario::kAccuracyCeiling:
      return FormatRecall(value);
  }
  return "";
}

std::string WinnerClause(Scenario scenario, double value,
                         double scenario_recall) {
  switch (scenario) {
    case Scenario::kBatchThroughput:
      return "highest batch throughput (" + FormatThroughput(value) +
             " qps at recall " + FormatRecall(scenario_recall) + ")";
    case Scenario::kOnlineLatency:
    case Scenario::kOnlineP99Latency:
    case Scenario::kConcurrentP99Latency:
      return std::string("lowest ") +
             (scenario == Scenario::kOnlineLatency ? "mean" : "p99") +
             (scenario == Scenario::kConcurrentP99Latency
                  ? " concurrent single-query latency ("
                  : " query latency (") +
             FormatUs(value) + " us at recall " +
             FormatRecall(scenario_recall) + ")";
    case Scenario::kMemoryFootprint:
      return "smallest loaded-index footprint (" + FormatBytes(value) + ")";
    case Scenario::kBuildCost:
      return "fastest index build (" + FormatRounded(value, 1) + " s)";
    case Scenario::kAccuracyCeiling:
      return "highest recall ceiling (" + FormatRecall(value) + ")";
  }
  return "";
}

std::string CompetitiveClause(Scenario scenario) {
  switch (scenario) {
    case Scenario::kBatchThroughput:
      return "batch throughput within 10% of the best";
    case Scenario::kOnlineLatency:
    case Scenario::kOnlineP99Latency:
    case Scenario::kConcurrentP99Latency:
      return std::string(scenario == Scenario::kOnlineLatency ? "mean"
                                                              : "p99") +
             (scenario == Scenario::kConcurrentP99Latency
                  ? " concurrent single-query latency within 10% of the best"
                  : " query latency within 10% of the best");
    case Scenario::kMemoryFootprint:
      return "index footprint within 10% of the best";
    case Scenario::kBuildCost:
      return "build time within 10% of the best";
    case Scenario::kAccuracyCeiling:
      return "recall ceiling within 10% of the best";
  }
  return "";
}

std::vector<Verdict> BuildVerdicts(const std::vector<Configuration>& configs,
                                   double scenario_recall,
                                   bool rankings_enabled) {
  std::vector<Verdict> verdicts;
  const Scenario scenarios[] = {
      Scenario::kBatchThroughput,   Scenario::kOnlineLatency,
      Scenario::kOnlineP99Latency,  Scenario::kConcurrentP99Latency,
      Scenario::kMemoryFootprint,   Scenario::kBuildCost,
      Scenario::kAccuracyCeiling};
  for (const Scenario kind : scenarios) {
    Verdict verdict;
    verdict.scenario = kind;
    verdict.display = ScenarioDisplay(kind, scenario_recall);
    verdict.unit = ScenarioUnit(kind);
    verdict.higher_is_better = !IsLatencyScenario(kind) &&
                               kind != Scenario::kMemoryFootprint &&
                               kind != Scenario::kBuildCost;
    for (const Configuration& config : configs) {
      if (!rankings_enabled) {
        verdict.scores.emplace_back(config.label, std::nullopt);
        verdict.ineligible_reasons.emplace_back(
            config.label, "scenario rankings disabled for incompatible inputs");
        continue;
      }
      const Participation outcome =
          EvaluateForScenario(config, kind, scenario_recall);
      verdict.scores.emplace_back(config.label,
                                  outcome.participates
                                      ? std::optional<double>(outcome.value)
                                      : std::nullopt);
      if (!outcome.participates) {
        verdict.ineligible_reasons.emplace_back(config.label, outcome.reason);
        continue;
      }
      if (!verdict.winner_value.has_value() ||
          (verdict.higher_is_better && outcome.value > *verdict.winner_value) ||
          (!verdict.higher_is_better &&
           outcome.value < *verdict.winner_value)) {
        verdict.winner = config.label;
        verdict.winner_value = outcome.value;
      }
    }
    if (!rankings_enabled) {
      verdict.note = "scenario rankings disabled for incompatible inputs";
    } else if (!verdict.winner.has_value()) {
      verdict.note = "no eligible configuration; see ineligible_reasons";
    }
    verdicts.push_back(std::move(verdict));
  }
  return verdicts;
}

std::optional<double> LookupScore(const Verdict& verdict,
                                  const std::string& label) {
  for (const auto& [entry_label, value] : verdict.scores) {
    if (entry_label == label) {
      return value;
    }
  }
  return std::nullopt;
}

struct QualitativeEntry {
  std::string label;
  std::string summary;
};

std::vector<QualitativeEntry> BuildQualitative(
    const std::vector<Configuration>& configs,
    const std::vector<Verdict>& verdicts, double scenario_recall,
    bool rankings_enabled) {
  std::vector<QualitativeEntry> entries;
  for (const Configuration& config : configs) {
    QualitativeEntry entry;
    entry.label = config.label;
    if (!rankings_enabled) {
      entry.summary =
          "scenario suitability unavailable because inputs are incompatible";
      entries.push_back(std::move(entry));
      continue;
    }
    std::vector<std::string> clauses;
    bool participates_anywhere = false;
    for (const Verdict& verdict : verdicts) {
      const std::optional<double> mine = LookupScore(verdict, config.label);
      if (!mine.has_value()) {
        continue;
      }
      participates_anywhere = true;
      if (verdict.winner == config.label) {
        clauses.push_back(WinnerClause(verdict.scenario, *verdict.winner_value,
                                       scenario_recall));
        continue;
      }
      if (!verdict.winner_value.has_value()) {
        continue;
      }
      const double best = *verdict.winner_value;
      const bool close = verdict.higher_is_better ? *mine >= 0.90 * best
                                                  : *mine <= 1.10 * best;
      if (close) {
        clauses.push_back(CompetitiveClause(verdict.scenario));
      }
    }
    if (!participates_anywhere) {
      clauses.push_back("no scenario participation in this comparison set");
    } else if (clauses.empty()) {
      clauses.push_back("no scenario advantage in this comparison set");
    }
    for (size_t offset = 0; offset < clauses.size(); ++offset) {
      if (offset != 0) {
        entry.summary += "; ";
      }
      entry.summary += clauses[offset];
    }
    entries.push_back(std::move(entry));
  }
  return entries;
}

void PrintGrid(std::ostream& out, const std::vector<Configuration>& configs,
               const std::vector<double>& recall_targets, Metric metric,
               const std::string& title, bool rankings_enabled) {
  const size_t recall_width = 9;
  std::vector<size_t> column_widths;
  for (const Configuration& config : configs) {
    column_widths.push_back(std::max<size_t>(10, config.label.size() + 2));
  }
  size_t best_width = 10;
  for (const Configuration& config : configs) {
    best_width = std::max(best_width, config.label.size() + 2);
  }
  out << "\n--- " << title << " ---\n";
  out << std::left << std::setw(static_cast<int>(recall_width)) << "recall";
  for (size_t offset = 0; offset < configs.size(); ++offset) {
    out << std::setw(static_cast<int>(column_widths[offset]))
        << configs[offset].label;
  }
  out << " best\n";
  out << std::string(recall_width, '-');
  for (const size_t width : column_widths) {
    out << std::string(width, '-');
  }
  out << std::string(best_width, '-') << "\n";
  const bool higher_is_better = metric == Metric::kQueriesPerSecond;
  for (const double target : recall_targets) {
    std::optional<std::string> best_label;
    std::optional<double> best_value;
    out << std::left << std::setw(static_cast<int>(recall_width))
        << FormatRecall(target);
    for (size_t offset = 0; offset < configs.size(); ++offset) {
      const std::optional<double> value =
          InterpolateForConfiguration(configs[offset], target, metric);
      std::string cell = "n/a";
      if (value.has_value()) {
        cell = metric == Metric::kQueriesPerSecond ? FormatThroughput(*value)
                                                   : FormatUs(*value);
        if (rankings_enabled && (!best_value.has_value() ||
                                 (higher_is_better && *value > *best_value) ||
                                 (!higher_is_better && *value < *best_value))) {
          best_value = value;
          best_label = configs[offset].label;
        }
      }
      out << std::setw(static_cast<int>(column_widths[offset])) << cell;
    }
    out << ' ' << (best_label.has_value() ? *best_label : "-") << '\n';
  }
}

void PrintProfile(std::ostream& out,
                  const std::vector<Configuration>& configs) {
  size_t label_width = 12;
  for (const Configuration& config : configs) {
    label_width = std::max(label_width, config.label.size() + 2);
  }
  std::vector<std::string> headers = {"queries", "k",         "concur",
                                      "batch",   "points",    "index RSS",
                                      "build",   "top recall"};
  std::vector<size_t> widths;
  for (const std::string& header : headers) {
    widths.push_back(std::max<size_t>(header.size() + 2, 9));
  }
  out << "\n--- Static profile ---\n";
  out << std::left << std::setw(static_cast<int>(label_width))
      << "configuration";
  for (size_t offset = 0; offset < headers.size(); ++offset) {
    out << std::setw(static_cast<int>(widths[offset])) << headers[offset];
  }
  out << '\n' << std::string(label_width, '-');
  for (const size_t width : widths) {
    out << std::string(width, '-');
  }
  out << '\n';
  for (const Configuration& config : configs) {
    out << std::left << std::setw(static_cast<int>(label_width))
        << config.label;
    std::vector<std::string> cells = {
        std::to_string(config.query_count),
        std::to_string(config.k),
        std::to_string(config.concurrency),
        config.query_batch_size > 0 ? std::to_string(config.query_batch_size)
                                    : "n/a",
        std::to_string(config.curve.size()),
        config.index_rss_delta_bytes.has_value()
            ? FormatBytes(*config.index_rss_delta_bytes)
            : "n/a",
        config.build_seconds.has_value()
            ? (FormatRounded(*config.build_seconds, 1) + " s")
            : "n/a",
        FormatRecall(config.curve.back().recall)};
    for (size_t offset = 0; offset < cells.size(); ++offset) {
      out << std::setw(static_cast<int>(widths[offset])) << cells[offset];
    }
    out << '\n';
  }
}

void PrintVerdicts(std::ostream& out, const std::vector<Verdict>& verdicts) {
  out << "\n--- Scenario fit ---\n";
  for (const Verdict& verdict : verdicts) {
    out << '[' << verdict.display << "]  ";
    if (verdict.winner.has_value() && verdict.winner_value.has_value()) {
      out << "winner: " << *verdict.winner << " - "
          << FormatScenarioValue(verdict.scenario, *verdict.winner_value);
    } else {
      out << "no winner";
      if (!verdict.note.empty()) {
        out << " (" << verdict.note << ")";
      }
    }
    out << '\n';
  }
}

void PrintQualitative(std::ostream& out,
                      const std::vector<QualitativeEntry>& entries) {
  out << "\n--- Qualitative suitability ---\n";
  for (const QualitativeEntry& entry : entries) {
    out << "  " << entry.label << ": " << entry.summary << ".\n";
  }
}

std::optional<double> Scale(std::optional<double> value, double factor) {
  if (value.has_value()) {
    return *value * factor;
  }
  return std::nullopt;
}

/** Cross-configuration dominance in the (recall, QPS) plane. Points within
 * one configuration never dominate each other; ties across configurations are
 * both kept on the front. */
struct ParetoMark {
  bool pareto = false;
  std::optional<std::string> dominated_by;
};

std::vector<std::vector<ParetoMark>> ComputeParetoMarks(
    const std::vector<Configuration>& configs, bool enabled) {
  std::vector<std::vector<ParetoMark>> marks(configs.size());
  for (size_t offset = 0; offset < configs.size(); ++offset) {
    marks[offset].resize(configs[offset].curve.size());
  }
  if (!enabled) {
    // Dominance across configurations is only meaningful when the workload
    // fingerprints match, so incomparable inputs claim no front point at all.
    return marks;
  }
  for (size_t offset = 0; offset < configs.size(); ++offset) {
    for (size_t point_offset = 0; point_offset < configs[offset].curve.size();
         ++point_offset) {
      const Measurement& point = configs[offset].curve[point_offset];
      const Configuration* best_dominator = nullptr;
      const Measurement* best_dominating_point = nullptr;
      for (size_t other = 0; other < configs.size(); ++other) {
        if (other == offset) {
          continue;
        }
        for (const Measurement& candidate : configs[other].curve) {
          const bool dominates =
              candidate.recall >= point.recall &&
              candidate.queries_per_second >= point.queries_per_second &&
              (candidate.recall > point.recall ||
               candidate.queries_per_second > point.queries_per_second);
          if (!dominates) {
            continue;
          }
          if (best_dominating_point == nullptr ||
              candidate.queries_per_second >
                  best_dominating_point->queries_per_second ||
              (candidate.queries_per_second ==
                   best_dominating_point->queries_per_second &&
               (candidate.recall > best_dominating_point->recall ||
                (candidate.recall == best_dominating_point->recall &&
                 configs[other].label < best_dominator->label)))) {
            best_dominator = &configs[other];
            best_dominating_point = &candidate;
          }
        }
      }
      ParetoMark& mark = marks[offset][point_offset];
      mark.pareto = best_dominating_point == nullptr;
      if (best_dominator != nullptr) {
        mark.dominated_by = best_dominator->label;
      }
    }
  }
  return marks;
}

struct TargetLeader {
  std::string label;
  double queries_per_second = 0.0;
};

struct TargetSummary {
  double recall = 0.0;
  std::vector<TargetLeader> leaders;  // at most two, descending QPS
  std::optional<double> qps_gap_pct;  // (first - second) / first * 100
  std::optional<double> qps_ratio;    // first / second
};

std::vector<TargetSummary> BuildTargetSummaries(
    const std::vector<Configuration>& configs,
    const std::vector<double>& recall_targets, bool rankings_enabled) {
  std::vector<TargetSummary> summaries;
  for (const double target : recall_targets) {
    TargetSummary summary;
    summary.recall = target;
    std::vector<TargetLeader> ranked;
    for (const Configuration& config : configs) {
      const std::optional<double> qps = InterpolateForConfiguration(
          config, target, Metric::kQueriesPerSecond);
      if (qps.has_value()) {
        ranked.push_back({config.label, *qps});
      }
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const TargetLeader& lhs, const TargetLeader& rhs) {
                if (lhs.queries_per_second != rhs.queries_per_second) {
                  return lhs.queries_per_second > rhs.queries_per_second;
                }
                return lhs.label < rhs.label;
              });
    if (rankings_enabled && !ranked.empty()) {
      summary.leaders.assign(
          ranked.begin(), ranked.begin() + std::min<size_t>(2, ranked.size()));
      if (summary.leaders.size() == 2) {
        const double first = summary.leaders[0].queries_per_second;
        const double second = summary.leaders[1].queries_per_second;
        if (first > 0.0) {
          summary.qps_gap_pct = (first - second) / first * 100.0;
        }
        if (second > 0.0) {
          summary.qps_ratio = first / second;
        }
      }
    }
    summaries.push_back(std::move(summary));
  }
  return summaries;
}

struct RerankPair {
  std::string label;
  std::string baseline_label;
  std::string index_sha256;
  std::string parameters;
  int64_t candidates = 0;
  double baseline_recall = 0.0;
  double baseline_queries_per_second = 0.0;
  double rerank_recall = 0.0;
  double rerank_queries_per_second = 0.0;
  double recall_gain = 0.0;
  std::optional<double> qps_ratio;
};

std::vector<RerankPair> BuildRerankAnalysis(
    const std::vector<Configuration>& configs, Comparability* comparability) {
  std::vector<RerankPair> pairs;
  for (const Configuration& reranked : configs) {
    if (!reranked.rerank_enabled || reranked.index_sha256.empty()) {
      continue;
    }
    std::vector<const Configuration*> baselines;
    for (const Configuration& candidate : configs) {
      if (!candidate.rerank_enabled &&
          candidate.index_sha256 == reranked.index_sha256) {
        baselines.push_back(&candidate);
      }
    }
    if (baselines.empty()) {
      continue;
    }
    if (baselines.size() > 1) {
      comparability->warnings.push_back(
          "rerank pairing skipped for " + reranked.label +
          ": multiple baseline reports share index SHA-256 " +
          reranked.index_sha256);
      continue;
    }
    const Configuration& baseline = *baselines.front();
    for (const Measurement& point : reranked.curve) {
      if (point.parameters.empty()) {
        continue;
      }
      std::vector<const Measurement*> matches;
      for (const Measurement& candidate : baseline.curve) {
        if (candidate.parameters == point.parameters) {
          matches.push_back(&candidate);
        }
      }
      if (matches.empty()) {
        continue;
      }
      if (matches.size() > 1) {
        comparability->warnings.push_back(
            "rerank pairing skipped for " + reranked.label + " at parameters " +
            point.parameters + ": duplicate baseline parameter records");
        continue;
      }
      const Measurement& raw = *matches.front();
      RerankPair pair;
      pair.label = reranked.label;
      pair.baseline_label = baseline.label;
      pair.index_sha256 = reranked.index_sha256;
      pair.parameters = point.parameters;
      pair.candidates = reranked.rerank_candidates;
      pair.baseline_recall = raw.recall;
      pair.baseline_queries_per_second = raw.queries_per_second;
      pair.rerank_recall = point.recall;
      pair.rerank_queries_per_second = point.queries_per_second;
      pair.recall_gain = point.recall - raw.recall;
      if (raw.queries_per_second > 0.0) {
        pair.qps_ratio = point.queries_per_second / raw.queries_per_second;
      }
      pairs.push_back(std::move(pair));
    }
  }
  return pairs;
}

int64_t TotalQueryThreads(const Configuration& config) {
  if (config.processes > 1) {
    return config.process_threads > 0
               ? config.processes * config.process_threads
               : -1;
  }
  if (config.query_batch_size > 1 && config.omp_max_threads > 0) {
    return config.omp_max_threads;
  }
  return config.concurrency;
}

struct DeploymentPair {
  std::string label;
  std::string baseline_label;
  std::string parameters;
  int64_t candidates = 0;
  int64_t single_threads = 0;
  int64_t dual_processes = 0;
  int64_t dual_threads = 0;
  double single_queries_per_second = 0.0;
  double dual_queries_per_second = 0.0;
  std::optional<double> single_p99_us;
  std::optional<double> dual_p99_us;
  std::optional<double> single_rss_bytes;
  std::optional<double> dual_rss_bytes;
  double single_recall = 0.0;
  double dual_recall = 0.0;
  std::optional<double> qps_ratio;
  std::optional<double> rss_ratio;
  double recall_delta = 0.0;
};

std::vector<DeploymentPair> BuildDeploymentAnalysis(
    const std::vector<Configuration>& configs,
    const std::vector<Configuration>& deployment_configs,
    Comparability* comparability) {
  std::vector<DeploymentPair> pairs;
  for (const Configuration& dual : deployment_configs) {
    if (dual.index_sha256.empty() || dual.process_threads <= 0) {
      continue;
    }
    const int64_t total_threads = TotalQueryThreads(dual);
    for (const Measurement& point : dual.curve) {
      if (point.parameters.empty()) {
        continue;
      }
      std::vector<std::pair<const Configuration*, const Measurement*>> matches;
      for (const Configuration& single : configs) {
        if (single.index_sha256 != dual.index_sha256 ||
            single.rerank_candidates != dual.rerank_candidates ||
            single.rerank_enabled != dual.rerank_enabled ||
            TotalQueryThreads(single) != total_threads) {
          continue;
        }
        for (const Measurement& candidate : single.curve) {
          if (candidate.parameters == point.parameters) {
            matches.emplace_back(&single, &candidate);
          }
        }
      }
      if (matches.empty()) {
        continue;
      }
      if (matches.size() > 1) {
        comparability->warnings.push_back(
            "deployment pairing skipped for " + dual.label + " at parameters " +
            point.parameters +
            ": multiple single-process references match index SHA-256, "
            "parameters, rerank candidates and total concurrency " +
            std::to_string(total_threads));
        continue;
      }
      const Configuration& single = *matches.front().first;
      const Measurement& reference = *matches.front().second;
      DeploymentPair pair;
      pair.label = dual.label;
      pair.baseline_label = single.label;
      pair.parameters = point.parameters;
      pair.candidates = dual.rerank_candidates;
      pair.single_threads = TotalQueryThreads(single);
      pair.dual_processes = dual.processes;
      pair.dual_threads = dual.process_threads;
      pair.single_queries_per_second = reference.queries_per_second;
      pair.dual_queries_per_second = point.queries_per_second;
      pair.single_p99_us = Scale(reference.p99_latency_ms, 1000.0);
      pair.dual_p99_us = Scale(point.p99_latency_ms, 1000.0);
      pair.single_rss_bytes = single.index_rss_delta_bytes;
      pair.dual_rss_bytes = dual.index_rss_delta_bytes;
      pair.single_recall = reference.recall;
      pair.dual_recall = point.recall;
      pair.recall_delta = point.recall - reference.recall;
      if (reference.queries_per_second > 0.0) {
        pair.qps_ratio =
            point.queries_per_second / reference.queries_per_second;
      }
      if (single.index_rss_delta_bytes.has_value() &&
          dual.index_rss_delta_bytes.has_value() &&
          *single.index_rss_delta_bytes > 0.0) {
        pair.rss_ratio =
            *dual.index_rss_delta_bytes / *single.index_rss_delta_bytes;
      }
      pairs.push_back(std::move(pair));
    }
  }
  return pairs;
}

struct Finding {
  std::string kind;
  std::vector<std::string> labels;
  std::vector<std::pair<std::string, std::optional<double>>> values;
  std::string direction;
  std::string text;
};

std::vector<Finding> BuildFindings(
    const std::vector<Configuration>& configs,
    const std::vector<RerankPair>& rerank_pairs,
    const std::vector<DeploymentPair>& deployment_pairs, double scenario_recall,
    bool rankings_enabled) {
  std::vector<Finding> findings;
  if (!rankings_enabled) {
    return findings;
  }
  std::vector<TargetLeader> ranked;
  for (const Configuration& config : configs) {
    const std::optional<double> qps = InterpolateForConfiguration(
        config, scenario_recall, Metric::kQueriesPerSecond);
    if (qps.has_value()) {
      ranked.push_back({config.label, *qps});
    }
  }
  std::sort(ranked.begin(), ranked.end(),
            [](const TargetLeader& lhs, const TargetLeader& rhs) {
              if (lhs.queries_per_second != rhs.queries_per_second) {
                return lhs.queries_per_second > rhs.queries_per_second;
              }
              return lhs.label < rhs.label;
            });
  if (ranked.size() >= 2 && ranked[0].queries_per_second > 0.0) {
    const double first = ranked[0].queries_per_second;
    const double second = ranked[1].queries_per_second;
    const double gap_pct = (first - second) / first * 100.0;
    Finding finding;
    finding.kind = "scenario_throughput_top_two";
    finding.labels = {ranked[0].label, ranked[1].label};
    finding.values = {{"recall", scenario_recall},
                      {"qps", first},
                      {"second_qps", second},
                      {"qps_gap_pct", gap_pct}};
    finding.direction = "higher_is_better";
    finding.text = "召回 " + FormatRecall(scenario_recall) + " 时，" +
                   ranked[0].label + " 吞吐第一（" + FormatThroughput(first) +
                   " QPS），第二名 " + ranked[1].label + " 为 " +
                   FormatThroughput(second) + " QPS，差距 " +
                   FormatRounded(gap_pct, 1) + "%";
    findings.push_back(std::move(finding));
  }
  const RerankPair* best_rerank = nullptr;
  for (const RerankPair& pair : rerank_pairs) {
    if (best_rerank == nullptr || pair.recall_gain > best_rerank->recall_gain ||
        (pair.recall_gain == best_rerank->recall_gain &&
         pair.label < best_rerank->label)) {
      best_rerank = &pair;
    }
  }
  if (best_rerank != nullptr) {
    Finding finding;
    finding.kind = "rerank_recall_gain";
    finding.labels = {best_rerank->label, best_rerank->baseline_label};
    finding.values = {{"recall_gain", best_rerank->recall_gain},
                      {"candidates",
                       static_cast<double>(best_rerank->candidates)},
                      {"qps_ratio", best_rerank->qps_ratio}};
    finding.direction = "higher_is_better";
    finding.text =
        best_rerank->label + " 在参数 " + best_rerank->parameters +
        " 下精排召回增益最大（+" + FormatRounded(best_rerank->recall_gain, 4) +
        "），QPS 保留率 " +
        (best_rerank->qps_ratio.has_value()
             ? FormatRounded(*best_rerank->qps_ratio * 100.0, 1) + "%"
             : std::string("n/a"));
    findings.push_back(std::move(finding));
  }
  const DeploymentPair* best_deployment = nullptr;
  for (const DeploymentPair& pair : deployment_pairs) {
    if (!pair.qps_ratio.has_value()) {
      continue;
    }
    if (best_deployment == nullptr ||
        *pair.qps_ratio > *best_deployment->qps_ratio ||
        (*pair.qps_ratio == *best_deployment->qps_ratio &&
         pair.label < best_deployment->label)) {
      best_deployment = &pair;
    }
  }
  if (best_deployment != nullptr) {
    Finding finding;
    finding.kind = "deployment_qps_scaling";
    finding.labels = {best_deployment->label, best_deployment->baseline_label};
    finding.values = {{"qps_ratio", best_deployment->qps_ratio},
                      {"rss_ratio", best_deployment->rss_ratio},
                      {"recall_delta", best_deployment->recall_delta}};
    finding.direction = "higher_is_better";
    finding.text = best_deployment->label + " 相对 " +
                   best_deployment->baseline_label + " 的最大 QPS 比值为 " +
                   FormatRounded(*best_deployment->qps_ratio, 3) +
                   "x，RSS 比值 " +
                   (best_deployment->rss_ratio.has_value()
                        ? FormatRounded(*best_deployment->rss_ratio, 3) + "x"
                        : std::string("n/a"));
    findings.push_back(std::move(finding));
  }
  const Configuration* lowest_memory = nullptr;
  for (const Configuration& config : configs) {
    if (config.curve.back().recall < scenario_recall ||
        !config.index_rss_delta_bytes.has_value()) {
      continue;
    }
    if (lowest_memory == nullptr ||
        *config.index_rss_delta_bytes <
            *lowest_memory->index_rss_delta_bytes) {
      lowest_memory = &config;
    }
  }
  if (lowest_memory != nullptr) {
    Finding finding;
    finding.kind = "lowest_memory_at_recall";
    finding.labels = {lowest_memory->label};
    finding.values = {{"recall", scenario_recall},
                      {"index_load_rss_delta_bytes",
                       lowest_memory->index_rss_delta_bytes}};
    finding.direction = "lower_is_better";
    finding.text = "达到召回 " + FormatRecall(scenario_recall) + " 的配置中，" +
                   lowest_memory->label + " 的索引加载内存最低（" +
                   FormatBytes(*lowest_memory->index_rss_delta_bytes) + "）";
    findings.push_back(std::move(finding));
  }
  return findings;
}

void WriteJsonString(std::ostream& out, const std::string& raw) {
  out << '"' << hypervec::eval_cli::JsonEscape(raw) << '"';
}

void WriteJsonNumber(std::ostream& out, const std::optional<double>& value) {
  if (value.has_value() && std::isfinite(*value)) {
    out << *value;
  } else {
    out << "null";
  }
}

void WriteJsonStringArray(std::ostream& out,
                          const std::vector<std::string>& values) {
  out << '[';
  for (size_t offset = 0; offset < values.size(); ++offset) {
    out << (offset == 0 ? "" : ", ");
    WriteJsonString(out, values[offset]);
  }
  out << ']';
}

void WriteMetricMap(std::ostream& out,
                    const std::vector<Configuration>& configs, double target,
                    Metric metric, double scale = 1.0) {
  out << '{';
  for (size_t offset = 0; offset < configs.size(); ++offset) {
    out << (offset == 0 ? "" : ", ");
    WriteJsonString(out, configs[offset].label);
    out << ": ";
    WriteJsonNumber(
        out, Scale(InterpolateForConfiguration(configs[offset], target, metric),
                   scale));
  }
  out << '}';
}

void WriteNullableJsonString(std::ostream& out,
                             const std::optional<std::string>& value) {
  if (value.has_value()) {
    WriteJsonString(out, *value);
  } else {
    out << "null";
  }
}

void WriteConfigurationJson(std::ostream& out, const Configuration& config,
                            const std::vector<ParetoMark>* marks) {
  out << "    {\"label\": ";
  WriteJsonString(out, config.label);
  out << ", \"format_name\": ";
  WriteJsonString(out, config.format_name);
  out << ", \"parameter_family\": ";
  WriteJsonString(out, config.parameter_family);
  out << ", \"source_file\": ";
  WriteJsonString(out, config.source_file);
  out << ", \"semantic_metric\": ";
  WriteJsonString(out, config.semantic_metric);
  out << ", \"index_sha256\": ";
  WriteJsonString(out, config.index_sha256);
  out << ", \"query_count\": " << config.query_count
      << ", \"k\": " << config.k << ", \"concurrency\": " << config.concurrency
      << ", \"query_batch_size\": " << config.query_batch_size
      << ", \"omp_max_threads\": " << config.omp_max_threads
      << ", \"hardware_concurrency\": " << config.hardware_concurrency
      << ", \"processes\": " << config.processes
      << ", \"process_threads\": " << config.process_threads
      << ", \"total_query_threads\": " << TotalQueryThreads(config)
      << ", \"rerank\": {\"enabled\": "
      << (config.rerank_enabled ? "true" : "false")
      << ", \"candidates\": " << config.rerank_candidates << "}"
      << ", \"search_parameters\": ";
  WriteJsonStringArray(out, config.search_parameters);
  out << ", \"index_load_rss_delta_bytes\": ";
  WriteJsonNumber(out, config.index_rss_delta_bytes);
  out << ", \"peak_rss_bytes\": ";
  WriteJsonNumber(out, config.peak_rss_bytes);
  out << ", \"build_seconds\": ";
  WriteJsonNumber(out, config.build_seconds);
  out << ", \"max_recall\": " << config.curve.back().recall
      << ", \"measured_points\": " << config.curve.size() << ", \"curve\": [\n";
  for (size_t point_offset = 0; point_offset < config.curve.size();
       ++point_offset) {
    const Measurement& point = config.curve[point_offset];
    out << "      {\"recall\": " << point.recall
        << ", \"queries_per_second\": " << point.queries_per_second
        << ", \"parameters\": ";
    if (point.parameters.empty()) {
      out << "null";
    } else {
      WriteJsonString(out, point.parameters);
    }
    out << ", \"mean_latency_us\": ";
    WriteJsonNumber(out, point.mean_latency_ms * 1000.0);
    out << ", \"p50_latency_us\": ";
    WriteJsonNumber(out, Scale(point.p50_latency_ms, 1000.0));
    out << ", \"p95_latency_us\": ";
    WriteJsonNumber(out, Scale(point.p95_latency_ms, 1000.0));
    out << ", \"p99_latency_us\": ";
    WriteJsonNumber(out, Scale(point.p99_latency_ms, 1000.0));
    if (marks != nullptr) {
      const ParetoMark& mark = (*marks)[point_offset];
      out << ", \"pareto\": " << (mark.pareto ? "true" : "false")
          << ", \"dominated_by\": ";
      WriteNullableJsonString(out, mark.dominated_by);
    }
    out << '}';
    out << (point_offset + 1 == config.curve.size() ? "\n" : ",\n");
  }
  out << "    ]}";
}

std::string BuildJsonReport(
    const CommandLine& command, const std::vector<Configuration>& configs,
    const std::vector<Configuration>& deployment_configs,
    const std::vector<Configuration>& st_configs,
    const Comparability& comparability,
    const std::vector<Verdict>& verdicts,
    const std::vector<QualitativeEntry>& qualitative,
    const std::vector<std::vector<ParetoMark>>& pareto_marks,
    const std::vector<TargetSummary>& target_summaries,
    const std::vector<RerankPair>& rerank_pairs,
    const std::vector<DeploymentPair>& deployment_pairs,
    const std::vector<Finding>& findings) {
  std::ostringstream out;
  out << std::setprecision(17);
  out << "{\n"
      << "  \"format\": \"hypervec-compare-report-v1\",\n"
      << "  \"recall_targets\": [";
  for (size_t offset = 0; offset < command.recall_targets.size(); ++offset) {
    out << (offset == 0 ? "" : ", ") << command.recall_targets[offset];
  }
  out << "],\n"
      << "  \"scenario_recall\": " << command.scenario_recall << ",\n";
  if (!command.dataset_name.empty()) {
    out << "  \"dataset_name\": ";
    WriteJsonString(out, command.dataset_name);
    out << ",\n";
  }
  out << "  \"comparability\": {\"status\": ";
  WriteJsonString(out,
                  comparability.IsComparable() ? "comparable" : "incompatible");
  out << ", \"issues\": ";
  WriteJsonStringArray(out, comparability.issues);
  out << ", \"warnings\": ";
  WriteJsonStringArray(out, comparability.warnings);
  out << "},\n";
  if (!configs.empty()) {
    out << "  \"workload\": {\"query_count\": " << configs.front().query_count
        << ", \"k\": " << configs.front().k;
    const int64_t runs = configs.front().measured_runs;
    const bool same_runs = std::all_of(
        configs.begin(), configs.end(), [runs](const Configuration& config) {
          return config.measured_runs == runs;
        });
    if (same_runs && runs > 0) {
      out << ", \"measured_runs\": " << runs;
    }
    out << "},\n";
  }
  out << "  \"configurations\": [\n";
  for (size_t offset = 0; offset < configs.size(); ++offset) {
    WriteConfigurationJson(out, configs[offset], &pareto_marks[offset]);
    out << (offset + 1 == configs.size() ? "\n" : ",\n");
  }
  out << "  ],\n  \"deployment_configurations\": [\n";
  for (size_t offset = 0; offset < deployment_configs.size(); ++offset) {
    WriteConfigurationJson(out, deployment_configs[offset], nullptr);
    out << (offset + 1 == deployment_configs.size() ? "\n" : ",\n");
  }
  out << "  ],\n  \"single_thread_latency\": [\n";
  for (size_t offset = 0; offset < st_configs.size(); ++offset) {
    const Configuration& config = st_configs[offset];
    const Measurement& point = config.curve.front();
    out << "    {\"label\": ";
    WriteJsonString(out, config.label);
    out << ", \"format_name\": ";
    WriteJsonString(out, config.format_name);
    out << ", \"parameters\": ";
    if (point.parameters.empty()) {
      out << "null";
    } else {
      WriteJsonString(out, point.parameters);
    }
    out << ", \"recall\": " << point.recall
        << ", \"mean_latency_us\": " << point.mean_latency_ms * 1000.0
        << ", \"p50_latency_us\": ";
    WriteJsonNumber(out, Scale(point.p50_latency_ms, 1000.0));
    out << ", \"p95_latency_us\": ";
    WriteJsonNumber(out, Scale(point.p95_latency_ms, 1000.0));
    out << ", \"p99_latency_us\": ";
    WriteJsonNumber(out, Scale(point.p99_latency_ms, 1000.0));
    out << ", \"query_count\": " << config.query_count
        << ", \"measured_runs\": ";
    WriteJsonNumber(out, config.measured_runs > 0
                             ? std::optional<double>(config.measured_runs)
                             : std::nullopt);
    out << ", \"sample_count\": ";
    WriteJsonNumber(out,
                    config.measured_runs > 0
                        ? std::optional<double>(config.query_count *
                                                config.measured_runs)
                        : std::nullopt);
    out << '}';
    out << (offset + 1 == st_configs.size() ? "\n" : ",\n");
  }
  out << "  ],\n  \"pareto_front\": [\n";
  {
    bool first = true;
    for (size_t offset = 0; offset < configs.size(); ++offset) {
      for (size_t point_offset = 0; point_offset < configs[offset].curve.size();
           ++point_offset) {
        if (!pareto_marks[offset][point_offset].pareto) {
          continue;
        }
        const Measurement& point = configs[offset].curve[point_offset];
        out << (first ? "    {" : ",\n    {");
        first = false;
        out << "\"label\": ";
        WriteJsonString(out, configs[offset].label);
        out << ", \"recall\": " << point.recall
            << ", \"queries_per_second\": " << point.queries_per_second
            << ", \"parameters\": ";
        if (point.parameters.empty()) {
          out << "null";
        } else {
          WriteJsonString(out, point.parameters);
        }
        out << '}';
      }
    }
    if (!first) {
      out << '\n';
    }
  }
  out << "  ],\n  \"target_summary\": [\n";
  for (size_t offset = 0; offset < target_summaries.size(); ++offset) {
    const TargetSummary& summary = target_summaries[offset];
    out << "    {\"recall\": " << summary.recall << ", \"leaders\": [";
    for (size_t leader = 0; leader < summary.leaders.size(); ++leader) {
      out << (leader == 0 ? "" : ", ") << "{\"rank\": " << (leader + 1)
          << ", \"label\": ";
      WriteJsonString(out, summary.leaders[leader].label);
      out << ", \"qps\": " << summary.leaders[leader].queries_per_second << '}';
    }
    out << "], \"qps_gap_pct\": ";
    WriteJsonNumber(out, summary.qps_gap_pct);
    out << ", \"qps_ratio\": ";
    WriteJsonNumber(out, summary.qps_ratio);
    out << '}';
    out << (offset + 1 == target_summaries.size() ? "\n" : ",\n");
  }
  out << "  ],\n  \"rerank_analysis\": [\n";
  for (size_t offset = 0; offset < rerank_pairs.size(); ++offset) {
    const RerankPair& pair = rerank_pairs[offset];
    out << "    {\"label\": ";
    WriteJsonString(out, pair.label);
    out << ", \"baseline_label\": ";
    WriteJsonString(out, pair.baseline_label);
    out << ", \"index_sha256\": ";
    WriteJsonString(out, pair.index_sha256);
    out << ", \"parameters\": ";
    WriteJsonString(out, pair.parameters);
    out << ", \"candidates\": " << pair.candidates
        << ", \"baseline_recall\": " << pair.baseline_recall
        << ", \"baseline_qps\": " << pair.baseline_queries_per_second
        << ", \"rerank_recall\": " << pair.rerank_recall
        << ", \"rerank_qps\": " << pair.rerank_queries_per_second
        << ", \"recall_gain\": " << pair.recall_gain << ", \"qps_ratio\": ";
    WriteJsonNumber(out, pair.qps_ratio);
    out << '}';
    out << (offset + 1 == rerank_pairs.size() ? "\n" : ",\n");
  }
  out << "  ],\n  \"deployment_analysis\": [\n";
  for (size_t offset = 0; offset < deployment_pairs.size(); ++offset) {
    const DeploymentPair& pair = deployment_pairs[offset];
    out << "    {\"label\": ";
    WriteJsonString(out, pair.label);
    out << ", \"baseline_label\": ";
    WriteJsonString(out, pair.baseline_label);
    out << ", \"parameters\": ";
    WriteJsonString(out, pair.parameters);
    out << ", \"candidates\": " << pair.candidates << ", \"single\": {";
    WriteJsonString(out, "label");
    out << ": ";
    WriteJsonString(out, pair.baseline_label);
    out << ", \"topology\": ";
    WriteJsonString(out, "1x" + std::to_string(pair.single_threads));
    out << ", \"qps\": " << pair.single_queries_per_second << ", \"p99_us\": ";
    WriteJsonNumber(out, pair.single_p99_us);
    out << ", \"index_load_rss_delta_bytes\": ";
    WriteJsonNumber(out, pair.single_rss_bytes);
    out << ", \"recall\": " << pair.single_recall << "}, \"dual\": {";
    WriteJsonString(out, "label");
    out << ": ";
    WriteJsonString(out, pair.label);
    out << ", \"topology\": ";
    WriteJsonString(out, std::to_string(pair.dual_processes) + "x" +
                             std::to_string(pair.dual_threads));
    out << ", \"qps\": " << pair.dual_queries_per_second << ", \"p99_us\": ";
    WriteJsonNumber(out, pair.dual_p99_us);
    out << ", \"index_load_rss_delta_bytes\": ";
    WriteJsonNumber(out, pair.dual_rss_bytes);
    out << ", \"recall\": " << pair.dual_recall << "}, \"qps_ratio\": ";
    WriteJsonNumber(out, pair.qps_ratio);
    out << ", \"rss_ratio\": ";
    WriteJsonNumber(out, pair.rss_ratio);
    out << ", \"recall_delta\": " << pair.recall_delta << '}';
    out << (offset + 1 == deployment_pairs.size() ? "\n" : ",\n");
  }
  out << "  ],\n  \"findings\": [\n";
  for (size_t offset = 0; offset < findings.size(); ++offset) {
    const Finding& finding = findings[offset];
    out << "    {\"kind\": ";
    WriteJsonString(out, finding.kind);
    out << ", \"labels\": ";
    WriteJsonStringArray(out, finding.labels);
    out << ", \"values\": {";
    for (size_t value = 0; value < finding.values.size(); ++value) {
      out << (value == 0 ? "" : ", ");
      WriteJsonString(out, finding.values[value].first);
      out << ": ";
      WriteJsonNumber(out, finding.values[value].second);
    }
    out << "}, \"direction\": ";
    WriteJsonString(out, finding.direction);
    out << ", \"text\": ";
    WriteJsonString(out, finding.text);
    out << '}';
    out << (offset + 1 == findings.size() ? "\n" : ",\n");
  }
  out << "  ],\n  \"grid\": [\n";
  for (size_t offset = 0; offset < command.recall_targets.size(); ++offset) {
    const double target = command.recall_targets[offset];
    out << "    {\"recall\": " << target << ", \"throughput\": ";
    WriteMetricMap(out, configs, target, Metric::kQueriesPerSecond);
    out << ", \"latency_us\": ";
    WriteMetricMap(out, configs, target, Metric::kMeanLatencyMs, 1000.0);
    out << ", \"p50_latency_us\": ";
    WriteMetricMap(out, configs, target, Metric::kP50LatencyMs, 1000.0);
    out << ", \"p95_latency_us\": ";
    WriteMetricMap(out, configs, target, Metric::kP95LatencyMs, 1000.0);
    out << ", \"p99_latency_us\": ";
    WriteMetricMap(out, configs, target, Metric::kP99LatencyMs, 1000.0);
    out << '}';
    out << (offset + 1 == command.recall_targets.size() ? "\n" : ",\n");
  }
  out << "  ],\n"
      << "  \"scenarios\": {\n";
  for (size_t offset = 0; offset < verdicts.size(); ++offset) {
    const Verdict& verdict = verdicts[offset];
    out << "    \"" << ScenarioKey(verdict.scenario) << "\": {\"display\": ";
    WriteJsonString(out, verdict.display);
    out << ", \"unit\": \"" << verdict.unit << "\", \"winner\": ";
    if (verdict.winner.has_value()) {
      WriteJsonString(out, *verdict.winner);
    } else {
      out << "null";
    }
    out << ", \"winner_value\": ";
    WriteJsonNumber(out, IsLatencyScenario(verdict.scenario)
                             ? Scale(verdict.winner_value, 1000.0)
                             : verdict.winner_value);
    out << ", \"higher_is_better\": "
        << (verdict.higher_is_better ? "true" : "false") << ", \"note\": ";
    WriteJsonString(out, verdict.note);
    out << ", \"scores\": {";
    for (size_t score_offset = 0; score_offset < verdict.scores.size();
         ++score_offset) {
      const auto& [entry_label, value] = verdict.scores[score_offset];
      out << (score_offset == 0 ? "" : ", ");
      WriteJsonString(out, entry_label);
      out << ": ";
      WriteJsonNumber(out, IsLatencyScenario(verdict.scenario)
                               ? Scale(value, 1000.0)
                               : value);
    }
    out << "}, \"ineligible_reasons\": {";
    for (size_t reason_offset = 0;
         reason_offset < verdict.ineligible_reasons.size(); ++reason_offset) {
      const auto& [entry_label, reason] =
          verdict.ineligible_reasons[reason_offset];
      out << (reason_offset == 0 ? "" : ", ");
      WriteJsonString(out, entry_label);
      out << ": ";
      WriteJsonString(out, reason);
    }
    out << "}}";
    out << (offset + 1 == verdicts.size() ? "\n" : ",\n");
  }
  out << "  },\n"
      << "  \"qualitative\": [\n";
  for (size_t offset = 0; offset < qualitative.size(); ++offset) {
    out << "    {\"label\": ";
    WriteJsonString(out, qualitative[offset].label);
    out << ", \"summary\": ";
    WriteJsonString(out, qualitative[offset].summary);
    out << '}';
    out << (offset + 1 == qualitative.size() ? "\n" : ",\n");
  }
  out << "  ]\n"
      << "}\n";
  return out.str();
}

void WriteJsonReportFile(const std::string& path, std::string_view contents) {
  std::ofstream out(path, std::ios::out | std::ios::trunc);
  if (!out.is_open()) {
    throw std::runtime_error("cannot open JSON output: " + path);
  }
  out << contents;
  out.close();
  if (out.fail()) {
    throw std::runtime_error("cannot write JSON output: " + path);
  }
}

std::filesystem::path NormalizedPath(const std::string& path) {
  return std::filesystem::weakly_canonical(std::filesystem::absolute(path));
}

void ValidateOutputPaths(const CommandLine& command) {
  const std::vector<std::string> outputs = {command.json_output_path,
                                            command.html_output_path};
  if (!command.json_output_path.empty() && !command.html_output_path.empty() &&
      NormalizedPath(command.json_output_path) ==
          NormalizedPath(command.html_output_path)) {
    throw std::runtime_error("--json-output and --html-output must differ");
  }
  for (const std::string& output : outputs) {
    if (output.empty()) {
      continue;
    }
    for (const auto* inputs : {&command.result_paths, &command.st_result_paths,
                               &command.deployment_reference_paths}) {
      for (const std::string& input : *inputs) {
        if (NormalizedPath(output) == NormalizedPath(input)) {
          throw std::runtime_error("output must not overwrite input report: " +
                                   input);
        }
      }
    }
    for (const std::string& input : command.manifest_paths) {
      if (NormalizedPath(output) == NormalizedPath(input)) {
        throw std::runtime_error("output must not overwrite build manifest: " +
                                 input);
      }
    }
  }
}

void PrintComparabilityNotes(std::ostream& out,
                             const Comparability& comparability) {
  for (const std::string& issue : comparability.issues) {
    out << "incompatible: " << issue << '\n';
  }
  for (const std::string& warning : comparability.warnings) {
    out << "warning: " << warning << '\n';
  }
  if (!comparability.IsComparable()) {
    out << "scenario rankings and grid best values are disabled\n";
  }
}

int Run(int argc, char** argv) {
  CommandLine command = ParseCommandLine(argc, argv);
  if (command.show_help) {
    PrintUsage(std::cout);
    return 0;
  }
  if (command.result_paths.size() < 2) {
    throw std::runtime_error("at least two --result reports are required");
  }
  ValidateOutputPaths(command);
  if (command.recall_targets.empty()) {
    command.recall_targets = {0.80, 0.85, 0.90, 0.95, 0.98};
  }

  std::vector<Configuration> all_configs;
  all_configs.reserve(command.result_paths.size());
  for (const std::string& path : command.result_paths) {
    all_configs.push_back(LoadResult(path));
  }
  std::vector<Configuration> st_configs;
  for (const std::string& path : command.st_result_paths) {
    Configuration config = LoadResult(path);
    if (config.processes != 1 || config.concurrency != 1 ||
        config.query_batch_size != 1 || config.curve.size() != 1) {
      throw std::runtime_error(
          path + ": --st-result requires one single-process, single-thread, "
                 "single-query-batch measurement point");
    }
    st_configs.push_back(config);
    all_configs.push_back(std::move(config));
  }
  std::vector<Configuration> deployment_references;
  for (const std::string& path : command.deployment_reference_paths) {
    Configuration config = LoadResult(path);
    if (config.processes != 1) {
      throw std::runtime_error(
          path + ": --deployment-reference must be a single-process report");
    }
    deployment_references.push_back(config);
    all_configs.push_back(std::move(config));
  }
  DeduplicateLabels(&all_configs);
  DeduplicateLabels(&st_configs);
  DeduplicateLabels(&deployment_references);
  Comparability comparability = CheckComparability(all_configs);
  if (!comparability.IsComparable() && !command.allow_incompatible) {
    std::ostringstream message;
    message << "input reports are not comparable";
    for (const std::string& issue : comparability.issues) {
      message << "\n  " << issue;
    }
    message << "\nuse --allow-incompatible to display raw values without "
               "scenario rankings";
    throw std::runtime_error(message.str());
  }

  std::vector<Manifest> manifests;
  manifests.reserve(command.manifest_paths.size());
  for (const std::string& path : command.manifest_paths) {
    manifests.push_back(LoadManifest(path));
  }
  AttachManifests(&all_configs, manifests);

  std::vector<Configuration> configs;
  std::vector<Configuration> deployment_configs;
  for (size_t index = 0; index < command.result_paths.size(); ++index) {
    Configuration& config = all_configs[index];
    if (config.processes > 1) {
      deployment_configs.push_back(std::move(config));
    } else {
      configs.push_back(std::move(config));
    }
  }
  if (configs.empty()) {
    throw std::runtime_error(
        "at least one single-process result is required; deployment-only "
        "aggregates supplement, rather than replace, the main comparison");
  }
  // ST and deployment references intentionally use different execution modes.
  // Their workload fingerprints are still checked above, but their concurrency
  // and batching must not produce spurious environment warnings for MT.
  const Comparability main_comparability = CheckComparability(configs);
  comparability.warnings = main_comparability.warnings;

  const bool rankings_enabled = comparability.IsComparable();
  const std::vector<std::vector<ParetoMark>> pareto_marks =
      ComputeParetoMarks(configs, rankings_enabled);
  const std::vector<TargetSummary> target_summaries =
      BuildTargetSummaries(configs, command.recall_targets, rankings_enabled);
  const std::vector<RerankPair> rerank_pairs =
      BuildRerankAnalysis(configs, &comparability);
  const std::vector<Configuration>& reference_configs =
      deployment_references.empty() ? configs : deployment_references;
  const std::vector<DeploymentPair> deployment_pairs =
      BuildDeploymentAnalysis(reference_configs, deployment_configs,
                              &comparability);
  const std::vector<Finding> findings =
      BuildFindings(configs, rerank_pairs, deployment_pairs,
                    command.scenario_recall, rankings_enabled);

  std::ostream& out = std::cout;
  out << "hypervec_compare: " << configs.size() << " configurations";
  if (!deployment_configs.empty()) {
    out << " plus " << deployment_configs.size()
        << " deployment-only configurations";
  }
  out << '\n';
  for (const Configuration& config : configs) {
    out << "  " << config.label << ": " << config.format_name;
    if (!config.parameter_family.empty()) {
      out << " (" << config.parameter_family << ")";
    }
    out << " [" << config.source_file << "]\n";
  }
  std::string structure;
  bool single_structure = true;
  for (const Configuration& config : configs) {
    if (structure.empty()) {
      structure = config.format_name;
    } else if (structure != config.format_name) {
      single_structure = false;
      break;
    }
  }
  if (single_structure) {
    out << "note: all configurations share the " << structure
        << " structure; scenario verdicts rank parameter configurations\n";
  }
  PrintComparabilityNotes(out, comparability);

  PrintGrid(out, configs, command.recall_targets, Metric::kQueriesPerSecond,
            "Throughput at target recall (queries_per_second, higher better)",
            rankings_enabled);
  PrintGrid(out, configs, command.recall_targets, Metric::kMeanLatencyMs,
            "Mean query latency at target recall (us, lower better)",
            rankings_enabled);
  PrintGrid(out, configs, command.recall_targets, Metric::kP99LatencyMs,
            "Single-query p99 latency at target recall (us, lower better)",
            rankings_enabled);
  PrintProfile(out, configs);
  const std::vector<Verdict> verdicts =
      BuildVerdicts(configs, command.scenario_recall, rankings_enabled);
  PrintVerdicts(out, verdicts);
  const std::vector<QualitativeEntry> qualitative = BuildQualitative(
      configs, verdicts, command.scenario_recall, rankings_enabled);
  PrintQualitative(out, qualitative);
  if (!deployment_pairs.empty()) {
    out << "\n--- Deployment scaling (separate from main rankings) ---\n";
    for (const DeploymentPair& pair : deployment_pairs) {
      out << pair.label << " vs " << pair.baseline_label << " @ "
          << pair.parameters << ": QPS "
          << pair.dual_queries_per_second << " / "
          << pair.single_queries_per_second;
      if (pair.qps_ratio.has_value()) {
        out << " = " << *pair.qps_ratio << "x";
      }
      if (pair.rss_ratio.has_value()) {
        out << ", RSS ratio " << *pair.rss_ratio << "x";
      }
      out << '\n';
    }
  }

  if (!command.json_output_path.empty() || !command.html_output_path.empty()) {
    const std::string report = BuildJsonReport(
        command, configs, deployment_configs, st_configs, comparability,
        verdicts, qualitative, pareto_marks, target_summaries, rerank_pairs,
        deployment_pairs, findings);
    if (!command.json_output_path.empty()) {
      WriteJsonReportFile(command.json_output_path, report);
      out << "json_output=" << command.json_output_path << '\n';
    }
    if (!command.html_output_path.empty()) {
      hypervec::eval_cli::WriteComparisonHtmlFile(command.html_output_path,
                                                  report);
      out << "html_output=" << command.html_output_path << '\n';
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "hypervec_compare: " << error.what() << '\n';
    return 1;
  }
}
