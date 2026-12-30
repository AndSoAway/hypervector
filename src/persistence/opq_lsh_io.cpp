/* Copyright (c) 2024 HyperVec Authors. Licensed under Mulan PSL v2. */
#include <index/lsh/index_lsh.h>
#include <index/opq/index_opq.h>
#include <index/opq/opq_matrix.h>
#include <index/pretransform/index_pre_transform.h>
#include <persistence/index_io.h>
#include <persistence/io.h>
#include <persistence/io_macros.h>
#include <utils/log/assert.h>
#include <cstring>
#include <cinttypes>
#include <limits>
namespace hypervec {
static void write_linear_transform(const LinearTransform& transform,
                                   IOWriter* f) {
  HYPERVEC_THROW_IF_NOT_MSG(
      transform.is_trained,
      "LinearTransform serialize: transform must be trained");
  HYPERVEC_THROW_IF_NOT_MSG(
      transform.d_in > 0 && transform.d_out > 0,
      "LinearTransform serialize: dimensions must be positive");
  const size_t matrix_size = mul_no_overflow(
      static_cast<size_t>(transform.d_in), static_cast<size_t>(transform.d_out),
      "LinearTransform matrix");
  HYPERVEC_THROW_IF_NOT_MSG(
      transform.matrix.size() == matrix_size,
      "LinearTransform serialize: matrix size does not match dimensions");
  HYPERVEC_THROW_IF_NOT_MSG(
      transform.bias.empty() ||
          transform.bias.size() == static_cast<size_t>(transform.d_out),
      "LinearTransform serialize: bias size does not match output dimension");
  LinearTransform validated(transform.d_in, transform.d_out);
  validated.SetTransform(transform.matrix, transform.bias,
                         transform.is_orthonormal);

  WRITE1(transform.d_in);
  WRITE1(transform.d_out);
  const uint8_t is_orthonormal = transform.is_orthonormal;
  const uint8_t has_bias = !transform.bias.empty();
  WRITE1(is_orthonormal);
  WRITE1(has_bias);
  WRITEVECTOR(transform.matrix);
  if (has_bias) {
    WRITEVECTOR(transform.bias);
  }
}

static void write_transform(const VectorTransform& transform, IOWriter* f) {
  const auto* opq = dynamic_cast<const OPQMatrix*>(&transform);
  if (opq) {
    HYPERVEC_THROW_IF_NOT_MSG(
        opq->parameters.iterations > 0 &&
            opq->parameters.pq_parameters.niter > 0 &&
            opq->parameters.pq_parameters.nredo > 0 &&
            opq->parameters.max_training_rows >= 0 &&
            opq->parameters.pq_parameters.max_points_per_centroid >= 0,
        "OPQMatrix serialize: training parameters must be valid");
    HYPERVEC_THROW_IF_NOT_MSG(
        opq->d_in == opq->d_out && opq->is_orthonormal && opq->bias.empty(),
        "OPQMatrix serialize: transform must be an unbiased orthogonal "
        "rotation");
    uint32_t h = fourcc("OPQt");
    WRITE1(h);
    WRITE1(opq->subquantizer_count);
    WRITE1(opq->nbits);
    WRITE1(opq->parameters.iterations);
    WRITE1(opq->parameters.pq_parameters.niter);
    WRITE1(opq->parameters.pq_parameters.seed);
    WRITE1(opq->parameters.pq_parameters.nredo);
    const uint8_t verbose = opq->parameters.pq_parameters.verbose;
    WRITE1(verbose);
    WRITE1(opq->parameters.max_training_rows);
    WRITE1(opq->parameters.pq_parameters.max_points_per_centroid);
    write_linear_transform(*opq, f);
    return;
  }

  const auto* linear = dynamic_cast<const LinearTransform*>(&transform);
  if (linear) {
    uint32_t h = fourcc("LiTr");
    WRITE1(h);
    write_linear_transform(*linear, f);
    return;
  }

  HYPERVEC_THROW_MSG("unsupported vector transform type for writing");
}

static void ValidateLSHForWrite(const Index& index, int io_flags) {
  (void)io_flags;
  const auto& lsh = static_cast<const IndexLSH&>(index);
  const size_t expected_code_size = mul_no_overflow(
      static_cast<size_t>(lsh.d), sizeof(float), "IndexLSH code size");
  const size_t expected_hyperplanes = mul_no_overflow(
      mul_no_overflow(lsh.Options().table_count, lsh.Options().bits_per_table,
                      "IndexLSH hyperplane count"),
      static_cast<size_t>(lsh.d), "IndexLSH hyperplane elements");
  HYPERVEC_THROW_IF_NOT_MSG(
      lsh.is_trained && lsh.metric_type == kMetricInnerProduct &&
          lsh.CodeStore().CodeSize() == expected_code_size &&
          lsh.CodeStore().Size() == lsh.n_total,
      "IndexLSH serialize: index metadata does not match stored vectors");
  HYPERVEC_THROW_IF_NOT_MSG(
      lsh.Hyperplanes().size() == expected_hyperplanes,
      "IndexLSH serialize: hyperplane count does not match the options");
}

void IndexLSH::write_body(IOWriter* f) const {
  ValidateLSHForWrite(*this, 0);
  const auto& lsh = *this;
  const LSHIndexOptions& options = lsh.Options();
  WRITE1(options.table_count);
  WRITE1(options.bits_per_table);
  WRITE1(options.probe_count);
  WRITE1(options.candidate_limit);
  WRITE1(options.random_seed);
  WRITEVECTOR(lsh.Hyperplanes());
  const size_t code_bytes =
      mul_no_overflow(static_cast<size_t>(lsh.n_total),
                      lsh.CodeStore().CodeSize(), "IndexLSH codes");
  WRITE1(code_bytes);
  WRITEANDCHECK(lsh.CodeStore().Data(), code_bytes);
}


uint32_t IndexLSH::fourcc() const { return hypervec::fourcc("ILSh"); }
uint32_t IndexPreTransform::fourcc() const { return hypervec::fourcc("IPTr"); }
void IndexPreTransform::write_body(IOWriter* f) const {
  ValidateReady("IndexPreTransform serialize");
  HYPERVEC_THROW_IF_NOT_MSG(d == transform->d_in && index->d == transform->d_out &&
      metric_type == index->metric_type && metric_arg == index->metric_arg,
      "IndexPreTransform serialize: inconsistent dimensions or metric");
  write_transform(*transform, f);
  WriteIndex(index.get(), f);
}

uint32_t IndexOPQ::fourcc() const { return hypervec::fourcc("IOPQ"); }

void IndexOPQ::write_body(IOWriter* f) const {
  ValidateComponents();
  IndexPreTransform::write_body(f);
  WRITE1(options_.nlist);
  WRITE1(options_.m_pq);
  WRITE1(options_.nbits);
  WRITE1(options_.opq_iterations);
  WRITE1(options_.opq_training_rows);
  WRITE1(options_.pq_parameters.niter);
  WRITE1(options_.pq_parameters.seed);
  WRITE1(options_.pq_parameters.nredo);
  WRITE1(options_.pq_parameters.max_points_per_centroid);
  const uint8_t verbose = options_.pq_parameters.verbose ? 1 : 0;
  WRITE1(verbose);
}
namespace {
template<class T> void ReadExactVector(std::vector<T>& values, size_t expected, IOReader* f) {
  size_t count;
  READ1(count);
  HYPERVEC_THROW_IF_NOT_MSG(count == expected, "OPQ/LSH deserialize: unexpected vector length");
  HYPERVEC_THROW_IF_NOT_MSG(count <= get_deserialization_vector_byte_limit() / sizeof(T),
                           "OPQ/LSH deserialize: vector exceeds byte limit");
  values.resize(count);
  READANDCHECK(values.data(), count);
}
bool ReadBool(IOReader* f) {
  uint8_t value;
  READ1(value);
  HYPERVEC_THROW_IF_NOT_MSG(value <= 1, "OPQ/LSH deserialize: invalid boolean");
  return value != 0;
}
std::unique_ptr<VectorTransform> ReadTransform(IOReader* f) {
  uint32_t tag;
  READ1(tag);
  HYPERVEC_THROW_IF_NOT_MSG(tag == hypervec::fourcc("OPQt") || tag == hypervec::fourcc("LiTr"),
                           "OPQ deserialize: unsupported transform");
  idx_t m = 0; int bits = 0;
  OPQParameters parameters;
  if (tag == hypervec::fourcc("OPQt")) {
    READ1(m); READ1(bits);
    READ1(parameters.iterations);
    READ1(parameters.pq_parameters.niter);
    READ1(parameters.pq_parameters.seed);
    READ1(parameters.pq_parameters.nredo);
    parameters.pq_parameters.verbose = ReadBool(f);
    READ1(parameters.max_training_rows);
    READ1(parameters.pq_parameters.max_points_per_centroid);
    HYPERVEC_THROW_IF_NOT_MSG(parameters.iterations > 0 && parameters.pq_parameters.niter > 0 &&
                             parameters.pq_parameters.nredo > 0 &&
                             parameters.max_training_rows >= 0 &&
                             parameters.pq_parameters.max_points_per_centroid >= 0,
                             "OPQ deserialize: invalid training parameters");
  }
  idx_t in, out;
  READ1(in); READ1(out);
  HYPERVEC_THROW_IF_NOT_MSG(in > 0 && out > 0 && in <= (1 << 20) && out <= (1 << 20),
                           "OPQ deserialize: invalid dimensions");
  bool orthonormal = ReadBool(f), has_bias = ReadBool(f);
  std::vector<float> matrix, bias;
  ReadExactVector(matrix, mul_no_overflow(size_t(in), size_t(out), "OPQ matrix"), f);
  if (has_bias) ReadExactVector(bias, size_t(out), f);
  std::unique_ptr<LinearTransform> transform;
  if (tag == hypervec::fourcc("OPQt")) {
    HYPERVEC_THROW_IF_NOT_MSG(in == out && orthonormal && !has_bias,
                             "OPQ deserialize: expected unbiased orthogonal rotation");
    auto opq = std::make_unique<OPQMatrix>(in, m, bits);
    opq->parameters = parameters;
    transform = std::move(opq);
  } else {
    transform = std::make_unique<LinearTransform>(in, out);
  }
  transform->SetTransform(std::move(matrix), std::move(bias), orthonormal);
  return transform;
}
}
std::unique_ptr<Index> ReadLSHBody(const Index& header, IOReader* f) {
  LSHIndexOptions options;
  READ1(options.table_count); READ1(options.bits_per_table);
  READ1(options.probe_count); READ1(options.candidate_limit); READ1(options.random_seed);
  HYPERVEC_THROW_IF_NOT_MSG(header.is_trained && header.d > 0 && header.metric_type == kMetricInnerProduct,
                           "LSH deserialize: invalid header");
  const size_t loop_limit = get_deserialization_loop_limit();
  HYPERVEC_THROW_IF_NOT_MSG(!loop_limit || (options.table_count <= loop_limit && size_t(header.n_total) <= loop_limit),
                           "LSH deserialize: exceeds loop limit");
  const size_t plane_count = mul_no_overflow(mul_no_overflow(options.table_count, options.bits_per_table,
      "LSH plane count"), size_t(header.d), "LSH planes");
  HYPERVEC_THROW_IF_NOT_MSG(plane_count <= get_deserialization_vector_byte_limit() / sizeof(float),
                           "LSH deserialize: hyperplanes exceed byte limit");
  auto lsh = std::make_unique<IndexLSH>(header.d, header.metric_type, options);
  std::vector<float> planes;
  std::vector<uint8_t> codes;
  ReadExactVector(planes, plane_count, f);
  ReadExactVector(codes, mul_no_overflow(size_t(header.n_total), lsh->CodeStore().CodeSize(), "LSH codes"), f);
  InMemoryCodeStore store(lsh->CodeStore().CodeSize());
  store.Append(header.n_total, codes.data());
  lsh->RestoreState(std::move(store), std::move(planes));
  return lsh;
}

std::unique_ptr<Index> ReadPreTransformBody(const Index& header, IOReader* f, int io_flags) {
  static thread_local size_t depth = 0;
  const size_t configured_limit = get_deserialization_loop_limit();
  HYPERVEC_THROW_IF_NOT_MSG(depth < (configured_limit ? configured_limit : 64),
                           "OPQ deserialize: nested transform limit exceeded");
  struct Guard { size_t& depth; Guard(size_t& d):depth(d) { ++depth; } ~Guard() { --depth; } } guard(depth);
  auto transform = ReadTransform(f);
  std::unique_ptr<Index> inner(ReadIndex(f, io_flags));
  HYPERVEC_THROW_IF_NOT_MSG(header.is_trained && inner->is_trained && header.d == transform->d_in &&
      inner->d == transform->d_out && header.n_total == inner->n_total &&
      header.metric_type == inner->metric_type && header.metric_arg == inner->metric_arg,
      "OPQ deserialize: inconsistent wrapper metadata");
  return std::make_unique<IndexPreTransform>(std::move(transform), std::move(inner));
}

std::unique_ptr<Index> ReadOPQBody(const Index& header, IOReader* f,
                                   int io_flags) {
  std::unique_ptr<Index> raw_wrapper =
      ReadPreTransformBody(header, f, io_flags);
  auto* wrapper = dynamic_cast<IndexPreTransform*>(raw_wrapper.get());
  HYPERVEC_THROW_IF_NOT_MSG(
      wrapper != nullptr,
      "opq deserialize: expected an IndexPreTransform wrapper");
  OPQIndexOptions options;
  READ1(options.nlist);
  READ1(options.m_pq);
  READ1(options.nbits);
  READ1(options.opq_iterations);
  READ1(options.opq_training_rows);
  READ1(options.pq_parameters.niter);
  READ1(options.pq_parameters.seed);
  READ1(options.pq_parameters.nredo);
  READ1(options.pq_parameters.max_points_per_centroid);
  uint8_t verbose = 0;
  READ1(verbose);
  HYPERVEC_THROW_IF_NOT_MSG(verbose <= 1,
                            "opq deserialize: invalid verbose flag");
  options.pq_parameters.verbose = verbose != 0;

  auto* rotation = dynamic_cast<OPQMatrix*>(wrapper->transform.get());
  auto* ivf = dynamic_cast<IndexIVFPQ*>(wrapper->index.get());
  HYPERVEC_THROW_IF_NOT_MSG(
      rotation != nullptr && ivf != nullptr,
      "opq deserialize: expected OPQMatrix and IndexIVFPQ components");
  HYPERVEC_THROW_IF_NOT_MSG(
      rotation->parameters.iterations == options.opq_iterations &&
          rotation->parameters.max_training_rows ==
              options.opq_training_rows &&
          rotation->parameters.pq_parameters.niter ==
              options.pq_parameters.niter &&
          rotation->parameters.pq_parameters.seed ==
              options.pq_parameters.seed &&
          rotation->parameters.pq_parameters.nredo ==
              options.pq_parameters.nredo &&
          rotation->parameters.pq_parameters.max_points_per_centroid ==
              options.pq_parameters.max_points_per_centroid &&
          rotation->parameters.pq_parameters.verbose ==
              options.pq_parameters.verbose,
      "opq deserialize: persisted OPQ options do not match the rotation");
  ivf->pq_parameters = options.pq_parameters;

  wrapper->transform.release();
  wrapper->index.release();
  std::unique_ptr<OPQMatrix> rotation_owner(rotation);
  std::unique_ptr<IndexIVFPQ> ivf_owner(ivf);
  return std::make_unique<IndexOPQ>(std::move(rotation_owner),
                                    std::move(ivf_owner), options);
}
} // namespace hypervec
