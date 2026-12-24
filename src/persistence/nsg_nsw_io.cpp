/* Copyright (c) 2024 HyperVec Authors. Licensed under Mulan PSL v2. */
#include <index/graph/graph_validation.h>
#include <index/nsg/index_nsg.h>
#include <index/nsw/index_nsw.h>
#include <persistence/index_io.h>
#include <persistence/io.h>
#include <persistence/io_macros.h>
#include <utils/log/assert.h>

#include <algorithm>
#include <limits>
#include <vector>

namespace hypervec {
namespace {

bool read_bool(IOReader* f, const char* context) {
  uint8_t value;
  READ1(value);
  HYPERVEC_THROW_IF_NOT_FMT(value <= 1, "%s: invalid boolean", context);
  return value != 0;
}

template <class T>
void ReadVectorExact(std::vector<T>& values, size_t expected, IOReader* f,
                     const char* context) {
  size_t count;
  READ1(count);
  HYPERVEC_THROW_IF_NOT_FMT(count == expected, "%s: unexpected vector length",
                            context);
  HYPERVEC_THROW_IF_NOT_FMT(
      count <= get_deserialization_vector_byte_limit() / sizeof(T),
      "%s: exceeds vector byte limit", context);
  values.resize(count);
  READANDCHECK(values.data(), count);
}

void ValidateGraphForWrite(const GraphStorage& graph, GraphId entry_point,
                           bool require_reachable, const char* context) {
  const GraphValidationReport report = ValidateGraph(graph, entry_point);
  HYPERVEC_THROW_IF_NOT_FMT(report.IsStructurallyValid(),
                            "%s: graph structure is invalid", context);
  HYPERVEC_THROW_IF_NOT_FMT(
      !require_reachable ||
          report.reachable_nodes == static_cast<size_t>(graph.NodeCount()),
      "%s: graph is invalid or unreachable", context);
}

}  // namespace

uint32_t IndexNSW::fourcc() const {
  HYPERVEC_THROW_MSG("IndexNSW: persistence requires IndexNSWFlat");
}
void IndexNSW::write_body(IOWriter*) const {
  HYPERVEC_THROW_MSG("IndexNSW: persistence requires IndexNSWFlat");
}

uint32_t IndexNSG::fourcc() const {
  HYPERVEC_THROW_MSG("IndexNSG: persistence requires IndexNSGFlat");
}
void IndexNSG::write_body(IOWriter*) const {
  HYPERVEC_THROW_MSG("IndexNSG: persistence requires IndexNSGFlat");
}

uint32_t IndexNSWFlat::fourcc() const { return hypervec::fourcc("INSf"); }

void IndexNSWFlat::write_body(IOWriter* f) const {
  HYPERVEC_THROW_IF_NOT_MSG(
      CodeStore().Size() == n_total &&
          Graph().NodeCount() == static_cast<size_t>(n_total),
      "IndexNSWFlat serialize: stored counts do not match n_total");
  HYPERVEC_THROW_IF_NOT_MSG(
      QuantizerModel().Dimension() == d &&
          QuantizerModel().Metric() == metric_type &&
          QuantizerModel().IsTrained() == is_trained,
      "IndexNSWFlat serialize: quantizer metadata does not match the index");
  ValidateGraphForWrite(Graph(), EntryPoint(), false, "IndexNSWFlat serialize");
  const NSWIndexOptions& options = Options();
  WRITE1(options.max_degree);
  WRITE1(options.ef_construction);
  WRITE1(options.ef_search);
  const uint8_t check = options.check_relative_distance;
  const uint8_t fill = options.fill_to_max_degree;
  WRITE1(check);
  WRITE1(fill);
  const GraphId entry_point = EntryPoint();
  WRITE1(entry_point);
  const size_t code_bytes =
      mul_no_overflow(static_cast<size_t>(n_total), CodeStore().CodeSize(),
                      "IndexNSWFlat codes");
  WRITE1(code_bytes);
  WRITEANDCHECK(CodeStore().Data(), code_bytes);
  const CsrGraph graph(Graph());
  WRITEVECTOR(graph.Offsets());
  WRITEVECTOR(graph.Edges());
}

std::unique_ptr<Index> ReadNSWFlatBody(const Index& header, IOReader* f) {
  constexpr size_t kGraphCapacity =
      static_cast<size_t>((std::numeric_limits<GraphId>::max)()) + 1;
  const uint64_t total_u64 = static_cast<uint64_t>(header.n_total);
  HYPERVEC_THROW_IF_NOT_MSG(total_u64 <= std::numeric_limits<size_t>::max(),
                            "IndexNSWFlat deserialize: n_total too large");
  const size_t total = static_cast<size_t>(total_u64);
  HYPERVEC_THROW_IF_NOT_MSG(total <= kGraphCapacity,
                            "IndexNSWFlat deserialize: n_total exceeds graph ID capacity");
  HYPERVEC_THROW_IF_NOT_MSG(
      get_deserialization_loop_limit() == 0 ||
          total <= get_deserialization_loop_limit(),
      "IndexNSWFlat deserialize: n_total exceeds loop limit");
  NSWIndexOptions options;
  READ1(options.max_degree);
  READ1(options.ef_construction);
  READ1(options.ef_search);
  options.check_relative_distance =
      read_bool(f, "IndexNSWFlat check_relative_distance");
  options.fill_to_max_degree =
      read_bool(f, "IndexNSWFlat fill_to_max_degree");
  GraphId entry_point;
  READ1(entry_point);
  HYPERVEC_THROW_IF_NOT_MSG(
      (total == 0 && entry_point == kInvalidGraphId) ||
          (total > 0 && entry_point >= 0 &&
           static_cast<size_t>(entry_point) < total),
      "IndexNSWFlat deserialize: entry point is inconsistent with n_total");
  auto index = std::make_unique<IndexNSWFlat>(header.d, header.metric_type,
                                              options, header.metric_arg);
  HYPERVEC_THROW_IF_NOT_MSG(
      header.is_trained == index->is_trained,
      "IndexNSWFlat deserialize: training state does not match flat storage");
  const size_t code_count = mul_no_overflow(
      total, index->CodeStore().CodeSize(), "IndexNSWFlat codes");
  std::vector<uint8_t> codes;
  ReadVectorExact(codes, code_count, f, "IndexNSWFlat codes");
  const size_t offset_count = add_no_overflow(total, size_t{1}, "IndexNSWFlat offsets");
  std::vector<size_t> offsets;
  ReadVectorExact(offsets, offset_count, f, "IndexNSWFlat offsets");
  HYPERVEC_THROW_IF_NOT_MSG(offsets.front() == 0,
                            "IndexNSWFlat offsets must start at zero");
  for (size_t node = 0; node < total; ++node) {
    HYPERVEC_THROW_IF_NOT_MSG(
        offsets[node] <= offsets[node + 1] &&
            offsets[node + 1] - offsets[node] <= options.max_degree,
        "IndexNSWFlat offsets contain an invalid neighbor span");
  }
  const size_t max_edges = mul_no_overflow(total, options.max_degree,
                                           "IndexNSWFlat maximum edge count");
  HYPERVEC_THROW_IF_NOT_MSG(offsets.back() <= max_edges,
                            "IndexNSWFlat edge count exceeds degree bound");
  std::vector<GraphId> edges;
  ReadVectorExact(edges, offsets.back(), f, "IndexNSWFlat edges");
  MutableBoundedGraph graph(total, options.max_degree);
  for (size_t node = 0; node < total; ++node) {
    const size_t degree = offsets[node + 1] - offsets[node];
    const GraphId* neighbors = degree == 0 ? nullptr : edges.data() + offsets[node];
    graph.SetNeighbors(static_cast<GraphId>(node),
                       GraphNeighborView(neighbors, degree));
  }
  InMemoryCodeStore code_store(index->CodeStore().CodeSize());
  code_store.Append(header.n_total, codes.data());
  index->RestoreState(std::move(code_store), std::move(graph), entry_point);
  return index;
}

uint32_t IndexNSGFlat::fourcc() const { return hypervec::fourcc("INGf"); }

void IndexNSGFlat::write_body(IOWriter* f) const {
  HYPERVEC_THROW_IF_NOT_MSG(
      CodeStore().Size() == n_total &&
          Graph().NodeCount() == static_cast<size_t>(n_total),
      "IndexNSGFlat serialize: stored counts do not match n_total");
  HYPERVEC_THROW_IF_NOT_MSG(
      QuantizerModel().Dimension() == d &&
          QuantizerModel().Metric() == metric_type &&
          QuantizerModel().IsTrained() == is_trained,
      "IndexNSGFlat serialize: quantizer metadata does not match the index");
  ValidateGraphForWrite(Graph(), EntryPoint(), true, "IndexNSGFlat serialize");
  const NSGIndexOptions& options = Options();
  WRITE1(options.knn_degree);
  WRITE1(options.nn_descent_iterations);
  WRITE1(options.nn_descent_convergence_threshold);
  WRITE1(options.random_seed);
  WRITE1(options.max_degree);
  WRITE1(options.build_search_width);
  WRITE1(options.candidate_pool_size);
  WRITE1(options.ef_search);
  const uint8_t check = options.check_relative_distance;
  WRITE1(check);
  const GraphId entry_point = EntryPoint();
  WRITE1(entry_point);
  const size_t code_bytes =
      mul_no_overflow(static_cast<size_t>(n_total), CodeStore().CodeSize(),
                      "IndexNSGFlat codes");
  WRITE1(code_bytes);
  WRITEANDCHECK(CodeStore().Data(), code_bytes);
  const CsrGraph graph(Graph());
  WRITEVECTOR(graph.Offsets());
  WRITEVECTOR(graph.Edges());
}

std::unique_ptr<Index> ReadNSGFlatBody(const Index& header, IOReader* f) {
  constexpr size_t kGraphCapacity =
      static_cast<size_t>((std::numeric_limits<GraphId>::max)()) + 1;
  const uint64_t total_u64 = static_cast<uint64_t>(header.n_total);
  HYPERVEC_THROW_IF_NOT_MSG(total_u64 <= std::numeric_limits<size_t>::max(),
                            "IndexNSGFlat deserialize: n_total too large");
  const size_t total = static_cast<size_t>(total_u64);
  HYPERVEC_THROW_IF_NOT_MSG(total <= kGraphCapacity,
                            "IndexNSGFlat deserialize: n_total exceeds graph ID capacity");
  HYPERVEC_THROW_IF_NOT_MSG(
      get_deserialization_loop_limit() == 0 ||
          total <= get_deserialization_loop_limit(),
      "IndexNSGFlat deserialize: n_total exceeds loop limit");
  NSGIndexOptions options;
  READ1(options.knn_degree);
  READ1(options.nn_descent_iterations);
  READ1(options.nn_descent_convergence_threshold);
  READ1(options.random_seed);
  READ1(options.max_degree);
  READ1(options.build_search_width);
  READ1(options.candidate_pool_size);
  READ1(options.ef_search);
  options.check_relative_distance =
      read_bool(f, "IndexNSGFlat check_relative_distance");
  const size_t configured_capacity = add_no_overflow(
      options.max_degree, size_t{1}, "IndexNSGFlat graph capacity");
  const size_t graph_capacity =
      total == 0 ? configured_capacity
                 : (total == 1 ? size_t{1}
                               : std::min(total - 1, configured_capacity));
  GraphId entry_point;
  READ1(entry_point);
  HYPERVEC_THROW_IF_NOT_MSG(
      (total == 0 && entry_point == kInvalidGraphId) ||
          (total > 0 && entry_point >= 0 &&
           static_cast<size_t>(entry_point) < total),
      "IndexNSGFlat deserialize: entry point is inconsistent with n_total");
  auto index = std::make_unique<IndexNSGFlat>(header.d, header.metric_type,
                                              options, header.metric_arg);
  HYPERVEC_THROW_IF_NOT_MSG(
      header.is_trained == index->is_trained,
      "IndexNSGFlat deserialize: training state does not match flat storage");
  const size_t code_count = mul_no_overflow(
      total, index->CodeStore().CodeSize(), "IndexNSGFlat codes");
  std::vector<uint8_t> codes;
  ReadVectorExact(codes, code_count, f, "IndexNSGFlat codes");
  const size_t offset_count = add_no_overflow(total, size_t{1}, "IndexNSGFlat offsets");
  std::vector<size_t> offsets;
  ReadVectorExact(offsets, offset_count, f, "IndexNSGFlat offsets");
  HYPERVEC_THROW_IF_NOT_MSG(offsets.front() == 0,
                            "IndexNSGFlat offsets must start at zero");
  for (size_t node = 0; node < total; ++node) {
    HYPERVEC_THROW_IF_NOT_MSG(
        offsets[node] <= offsets[node + 1] &&
            offsets[node + 1] - offsets[node] <= graph_capacity,
        "IndexNSGFlat offsets contain an invalid neighbor span");
  }
  const size_t max_edges =
      mul_no_overflow(total, graph_capacity, "IndexNSGFlat maximum edge count");
  HYPERVEC_THROW_IF_NOT_MSG(offsets.back() <= max_edges,
                            "IndexNSGFlat edge count exceeds degree bound");
  std::vector<GraphId> edges;
  ReadVectorExact(edges, offsets.back(), f, "IndexNSGFlat edges");
  MutableBoundedGraph graph(total, graph_capacity);
  for (size_t node = 0; node < total; ++node) {
    const size_t degree = offsets[node + 1] - offsets[node];
    const GraphId* neighbors = degree == 0 ? nullptr : edges.data() + offsets[node];
    graph.SetNeighbors(static_cast<GraphId>(node),
                       GraphNeighborView(neighbors, degree));
  }
  InMemoryCodeStore code_store(index->CodeStore().CodeSize());
  code_store.Append(header.n_total, codes.data());
  index->RestoreState(std::move(code_store), std::move(graph), entry_point);
  return index;
}

}  // namespace hypervec
