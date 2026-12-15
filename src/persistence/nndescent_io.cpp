/* Copyright (c) 2024 HyperVec Authors. Licensed under Mulan PSL v2. */
#include <index/nndescent/index_nndescent.h>
#include <index/graph/graph_validation.h>
#include <persistence/index_io.h>
#include <persistence/io.h>
#include <persistence/io_macros.h>
#include <utils/log/assert.h>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <limits>
namespace hypervec {
namespace {
bool read_bool(IOReader* f, const char* context) {
  uint8_t value;
  READ1(value);
  HYPERVEC_THROW_IF_NOT_FMT(value <= 1, "%s: invalid boolean", context);
  return value != 0;
}
template <class T>
void ReadVectorExact(std::vector<T>& values, size_t expected, IOReader* f, const char* context) {
  size_t count;
  READ1(count);
  HYPERVEC_THROW_IF_NOT_FMT(count == expected, "%s: unexpected vector length", context);
  HYPERVEC_THROW_IF_NOT_FMT(count <= get_deserialization_vector_byte_limit() / sizeof(T),
                            "%s: exceeds vector byte limit", context);
  values.resize(count);
  READANDCHECK(values.data(), count);
}
} // namespace
uint32_t IndexNNDescent::fourcc() const {
  HYPERVEC_THROW_MSG("IndexNNDescent: persistence requires IndexNNDescentFlat");
}
void IndexNNDescent::write_body(IOWriter*) const {
  HYPERVEC_THROW_MSG("IndexNNDescent: persistence requires IndexNNDescentFlat");
}
uint32_t IndexNNDescentFlat::fourcc() const { return hypervec::fourcc("INNf"); }
static void ValidateNNDescentFlatForWrite(const Index& index, int io_flags) {
  (void)io_flags;
  const auto& nnd = static_cast<const IndexNNDescentFlat&>(index);
  HYPERVEC_THROW_IF_NOT_MSG(
      nnd.CodeStore().Size() == nnd.n_total &&
          nnd.Graph().NodeCount() == static_cast<size_t>(nnd.n_total),
      "IndexNNDescentFlat serialize: stored counts do not match n_total");
  HYPERVEC_THROW_IF_NOT_MSG(
      nnd.QuantizerModel().Dimension() == nnd.d &&
          nnd.QuantizerModel().Metric() == nnd.metric_type &&
          nnd.QuantizerModel().IsTrained() == nnd.is_trained,
      "IndexNNDescentFlat serialize: quantizer metadata does not match the "
      "index");
  const GraphValidationReport report =
      ValidateGraph(nnd.Graph(), nnd.EntryPoint());
  HYPERVEC_THROW_IF_NOT_MSG(
      report.IsStructurallyValid(),
      "IndexNNDescentFlat serialize: graph structure is invalid");
  // Experimental: tolerate partial entry-point reachability instead of
  // refusing to write; unreachable nodes simply never surface in search.
  if (report.reachable_nodes != static_cast<size_t>(nnd.n_total)) {
    std::fprintf(
        stderr,
        "WARNING: IndexNNDescentFlat serialize: reachable %zu / %zu nodes "
        "(ratio %.6f), weakly_connected_components %zu; writing anyway\n",
        report.reachable_nodes, report.node_count, report.ReachableRatio(),
        report.weakly_connected_components);
  }
}

void IndexNNDescentFlat::write_body(IOWriter* f) const {
  ValidateNNDescentFlatForWrite(*this, 0);
  const auto& nnd = *this;
  const NNDescentIndexOptions& options = nnd.Options();
  WRITE1(options.max_degree);
  WRITE1(options.nn_descent_iterations);
  WRITE1(options.nn_descent_convergence_threshold);
  WRITE1(options.random_seed);
  WRITE1(options.ef_search);
  WRITE1(options.graph_min_in_degree);
  WRITE1(options.graph_prune_alpha);
  const uint8_t check_relative_distance = options.check_relative_distance;
  WRITE1(check_relative_distance);
  const GraphId entry_point = nnd.EntryPoint();
  WRITE1(entry_point);
  const size_t code_bytes =
      mul_no_overflow(static_cast<size_t>(nnd.n_total),
                      nnd.CodeStore().CodeSize(), "IndexNNDescentFlat codes");
  WRITE1(code_bytes);
  WRITEANDCHECK(nnd.CodeStore().Data(), code_bytes);
  const CsrGraph nnd_graph(nnd.Graph());
  WRITEVECTOR(nnd_graph.Offsets());
  WRITEVECTOR(nnd_graph.Edges());
}

std::unique_ptr<Index> ReadNNDescentBody(const Index& header, IOReader* f) {
  constexpr size_t kGraphCapacity =
      static_cast<size_t>((std::numeric_limits<GraphId>::max)()) + 1;
  const uint64_t total_u64 = static_cast<uint64_t>(header.n_total);
  HYPERVEC_THROW_IF_NOT_MSG(
      total_u64 <= std::numeric_limits<size_t>::max(),
      "IndexNNDescentFlat deserialize: n_total does not fit in size_t");
  const size_t total = static_cast<size_t>(total_u64);
  HYPERVEC_THROW_IF_NOT_MSG(
      total <= kGraphCapacity,
      "IndexNNDescentFlat deserialize: n_total exceeds graph ID capacity");
  HYPERVEC_THROW_IF_NOT_FMT(
      get_deserialization_loop_limit() == 0 || total <= get_deserialization_loop_limit(),
      "IndexNNDescentFlat deserialize: n_total exceeds loop limit (%zu > %zu)",
      total, get_deserialization_loop_limit());

  NNDescentIndexOptions options;
  READ1(options.max_degree);
  READ1(options.nn_descent_iterations);
  READ1(options.nn_descent_convergence_threshold);
  READ1(options.random_seed);
  READ1(options.ef_search);
  READ1(options.graph_min_in_degree);
  READ1(options.graph_prune_alpha);
  options.check_relative_distance =
      read_bool(f, "IndexNNDescentFlat check_relative_distance");
  const size_t configured_capacity =
      std::max<size_t>(options.max_degree, size_t{1});
  const size_t graph_capacity =
      total == 0
          ? configured_capacity
          : (total == 1 ? size_t{1} : std::min(total - 1, configured_capacity));
  GraphId entry_point;
  READ1(entry_point);
  HYPERVEC_THROW_IF_NOT_MSG(
      (total == 0 && entry_point == kInvalidGraphId) ||
          (total > 0 && entry_point >= 0 &&
           static_cast<size_t>(entry_point) < total),
      "IndexNNDescentFlat deserialize: entry point is inconsistent with "
      "n_total");

  auto index = std::make_unique<IndexNNDescentFlat>(
      header.d, header.metric_type, options, header.metric_arg);
  HYPERVEC_THROW_IF_NOT_MSG(
      header.is_trained == index->is_trained,
      "IndexNNDescentFlat deserialize: training state does not match flat "
      "storage");

  const size_t code_count = mul_no_overflow(
      total, index->CodeStore().CodeSize(), "IndexNNDescentFlat codes");
  std::vector<uint8_t> codes;
  ReadVectorExact(codes, code_count, f, "IndexNNDescentFlat codes");

  const size_t offset_count =
      add_no_overflow(total, size_t{1}, "IndexNNDescentFlat offsets");
  std::vector<size_t> offsets;
  ReadVectorExact(offsets, offset_count, f, "IndexNNDescentFlat offsets");
  HYPERVEC_THROW_IF_NOT_MSG(offsets.front() == 0,
                            "IndexNNDescentFlat offsets must start at zero");
  for (size_t node = 0; node < total; ++node) {
    HYPERVEC_THROW_IF_NOT_MSG(
        offsets[node] <= offsets[node + 1] &&
            offsets[node + 1] - offsets[node] <= graph_capacity,
        "IndexNNDescentFlat offsets contain an invalid neighbor span");
  }
  const size_t max_edges = mul_no_overflow(
      total, graph_capacity, "IndexNNDescentFlat maximum edge count");
  HYPERVEC_THROW_IF_NOT_MSG(
      offsets.back() <= max_edges,
      "IndexNNDescentFlat edge count exceeds the configured degree bound");
  std::vector<GraphId> edges;
  ReadVectorExact(edges, offsets.back(), f, "IndexNNDescentFlat edges");

  MutableBoundedGraph graph(total, graph_capacity);
  for (size_t node = 0; node < total; ++node) {
    const size_t degree = offsets[node + 1] - offsets[node];
    const GraphId* neighbors =
        degree == 0 ? nullptr : edges.data() + offsets[node];
    graph.SetNeighbors(static_cast<GraphId>(node),
                       GraphNeighborView(neighbors, degree));
  }
  InMemoryCodeStore code_store(index->CodeStore().CodeSize());
  code_store.Append(header.n_total, codes.data());
  index->RestoreState(std::move(code_store), std::move(graph), entry_point);
  return index;
}


} // namespace hypervec
