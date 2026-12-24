/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 *
 * HNSW-only index read implementation
 */

#include <quantization/rabitq/index_ivf_rabitq.h>
#include <index/diskann/index_diskann.h>
#include <index/nsg/index_nsg.h>
#include <index/nsw/index_nsw.h>
#include <chrono>
#include <cmath>
#include <cstring>


#include <utils/log/assert.h>
#include <utils/log/logger.h>
#include <index/flat/index_flat.h>
#include <index/hnsw/index_hnsw.h>
#include <index/hnsw/index_hnsw_lvq.h>
#include <index/hnsw/index_hnsw_pq.h>
#include <index/ivf/index_ivf_flat.h>
#include <index/kdtree/index_kdtree.h>
#include <index/refine/index_refine.h>
#include <invlists/inverted_lists.h>
#include <persistence/index_io.h>
#include <persistence/io.h>
#include <persistence/io_macros.h>
#include <persistence/mapped_io.h>
#include <quantization/lvq/index_ivflvq.h>
#include <quantization/lvq/index_lvq.h>
#include <quantization/lvq/lvq.h>
#include <quantization/pq/index_ivfpq.h>
#include <quantization/pq/index_pq.h>
#include <quantization/pq/pq.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>

namespace hypervec {
std::unique_ptr<Index> ReadNNDescentBody(const Index&, IOReader*);
std::unique_ptr<Index> ReadNSWFlatBody(const Index&, IOReader*);
std::unique_ptr<Index> ReadNSGFlatBody(const Index&, IOReader*);
std::unique_ptr<Index> ReadLSHBody(const Index&, IOReader*);
std::unique_ptr<Index> ReadPreTransformBody(const Index&, IOReader*, int);
std::unique_ptr<Index> ReadOPQBody(const Index&, IOReader*, int);

namespace {
size_t deserialization_loop_limit_ = 0;
size_t deserialization_vector_byte_limit_ = uint64_t{1} << 40;  // 1 TB
}  // namespace

size_t get_deserialization_loop_limit() {
  return deserialization_loop_limit_;
}

void set_deserialization_loop_limit(size_t value) {
  deserialization_loop_limit_ = value;
}

size_t get_deserialization_vector_byte_limit() {
  return deserialization_vector_byte_limit_;
}

void set_deserialization_vector_byte_limit(size_t value) {
  deserialization_vector_byte_limit_ = value;
}

static void read_index_header(Index& idx, IOReader* f) {
  READ1(idx.d);
  READ1(idx.n_total);
  HYPERVEC_CHECK_RANGE(idx.d, 0, (1 << 20) + 1);
  HYPERVEC_THROW_IF_NOT_FMT(idx.n_total >= 0,
                            "invalid n_total %" PRId64 " read from index",
                            (int64_t)idx.n_total);
  idx_t dummy;
  READ1(dummy);
  READ1(dummy);
  READ1(idx.is_trained);
  int metric_type_int;
  READ1(metric_type_int);
  idx.metric_type = MetricTypeFromInt(metric_type_int);
  if (idx.metric_type > 1) {
    READ1(idx.metric_arg);
  }
  idx.verbose = false;
}

static void read_pq(ProductQuantizer& pq, IOReader* f) {
  READ1(pq.d);
  READ1(pq.M);
  READ1(pq.nbits);
  pq.SetDerivedValues();
  READVECTOR(pq.centroids);
  pq.is_trained = true;
}

static void read_lvq(LocalVectorQuantizer& lvq, IOReader* f) {
  READ1(lvq.d);
  READ1(lvq.nlocal);
  READ1(lvq.nbits);
  lvq.SetDerivedValues();
  READVECTOR(lvq.local_centroids);
  READVECTOR(lvq.residual_codebooks);
  lvq.BuildDecodedCodebooks();
  lvq.is_trained = true;
}

static void read_HNSW(HNSW& hnsw, IOReader* f) {
  int M;
  READ1(M);
  hnsw.SetDefaultProbas(M, 1.0f / log(M));
  READ1(hnsw.ef_construction);
  READ1(hnsw.max_level);
  READ1(hnsw.entry_point);
  int nb_levels;
  READ1(nb_levels);
  (void)nb_levels;
  READVECTOR(hnsw.cum_nneighbor_per_level);
  READVECTOR(hnsw.levels);
  READVECTOR(hnsw.neighbors);
  READVECTOR(hnsw.offsets);
}

static Index* ReadIndexImpl(IOReader* f, int io_flags) {
  (void)io_flags;

  uint32_t h;
  READ1(h);

  if (h == fourcc("IDAf")) {
    IndexFlatL2 header;
    read_index_header(header, f);
    HYPERVEC_THROW_IF_NOT(header.d > 0 && header.n_total >= 0 && header.is_trained && header.metric_type == kMetricL2);
    HYPERVEC_THROW_IF_NOT(get_deserialization_loop_limit() == 0 || static_cast<size_t>(header.n_total) <= get_deserialization_loop_limit());
    DiskAnnIndexOptions options;
    READ1(options.max_degree); READ1(options.build_search_width);
    READ1(options.candidate_pool_size); READ1(options.alpha);
    READ1(options.build_passes); READ1(options.random_seed);
    READ1(options.search_width); READ1(options.check_relative_distance);
    READ1(options.page_size); READ1(options.cache_capacity_pages);
    GraphId entry; READ1(entry);
    auto idx = std::make_unique<IndexDiskANNFlat>(header.d, header.metric_type, options);
    std::vector<uint8_t> codes, nodes;
    READVECTOR(codes); READVECTOR(nodes);
    HYPERVEC_THROW_IF_NOT(codes.size() == mul_no_overflow(static_cast<size_t>(header.n_total), idx->CodeStore().CodeSize(), "DiskANN codes"));
    DiskAnnNodeLayout layout(static_cast<size_t>(header.n_total), header.d, options.max_degree, options.page_size);
    HYPERVEC_THROW_IF_NOT(nodes.size() == layout.StorageSize());
    for (size_t node = 0; node < static_cast<size_t>(header.n_total); ++node) {
      const auto location = layout.Locate(static_cast<GraphId>(node));
      const size_t offset = static_cast<size_t>(location.page_id) * layout.PageSize() + location.offset;
      HYPERVEC_THROW_IF_NOT(std::memcmp(nodes.data()+offset, codes.data()+node*layout.VectorBytes(), layout.VectorBytes()) == 0);
      for (size_t dim = 0; dim < static_cast<size_t>(header.d); ++dim) {
        float value; std::memcpy(&value, nodes.data()+offset+dim*sizeof(float), sizeof(float));
        HYPERVEC_THROW_IF_NOT(std::isfinite(value));
      }
    }
    InMemoryCodeStore store(idx->CodeStore().CodeSize()); store.Append(header.n_total, codes.data());
    std::shared_ptr<RandomAccessReader> reader;
    if (header.n_total) reader = std::make_shared<VectorRandomAccessReader>(std::move(nodes));
    idx->RestoreState(std::move(store), std::move(reader), entry);
    return idx.release();
  }

  if (h == fourcc("INNf")) {
    IndexFlat header;
    read_index_header(header, f);
    return ReadNNDescentBody(header, f).release();
  }
  if (h == fourcc("INSf")) {
    IndexFlat header;
    read_index_header(header, f);
    return ReadNSWFlatBody(header, f).release();
  }

  if (h == fourcc("INGf")) {
    IndexFlat header;
    read_index_header(header, f);
    return ReadNSGFlatBody(header, f).release();
  }


  if (h == fourcc("ILSh") || h == fourcc("IPTr")) {
    IndexFlat header;
    read_index_header(header, f);
    return (h == fourcc("ILSh") ? ReadLSHBody(header, f) :
            ReadPreTransformBody(header, f, io_flags)).release();
  }

  if (h == fourcc("IOPQ")) {
    IndexFlat header;
    read_index_header(header, f);
    return ReadOPQBody(header, f, io_flags).release();
  }

  if (h == fourcc("IHNf")) {
    auto idxhnsw = std::make_unique<IndexHNSWFlat>();
    read_index_header(*idxhnsw, f);
    read_HNSW(idxhnsw->hnsw, f);
    idxhnsw->storage = ReadIndex(f, 0);
    HYPERVEC_THROW_IF_NOT_MSG(
      dynamic_cast<IndexFlat*>(idxhnsw->storage) != nullptr,
      "IndexHNSWFlat deserialize: inner storage is not an IndexFlat");
    HYPERVEC_THROW_IF_NOT_MSG(
      idxhnsw->storage->is_trained,
      "IndexHNSWFlat deserialize: inner IndexFlat is not trained");
    idxhnsw->own_fields = true;
    idxhnsw->is_trained = true;
    return idxhnsw.release();
  }

  if (h == fourcc("IHNp")) {
    auto idxhnsw = std::make_unique<IndexHNSWPQ>();
    read_index_header(*idxhnsw, f);
    read_HNSW(idxhnsw->hnsw, f);
    idxhnsw->storage = ReadIndex(f, 0);
    HYPERVEC_THROW_IF_NOT_MSG(
      dynamic_cast<IndexPQ*>(idxhnsw->storage) != nullptr,
      "IndexHNSWPQ deserialize: inner storage is not an IndexPQ");
    HYPERVEC_THROW_IF_NOT_MSG(
      idxhnsw->storage->is_trained,
      "IndexHNSWPQ deserialize: inner IndexPQ is not trained");
    idxhnsw->own_fields = true;
    return idxhnsw.release();
  }

  if (h == fourcc("IHNl")) {
    auto idxhnsw = std::make_unique<IndexHNSWLVQ>();
    read_index_header(*idxhnsw, f);
    read_HNSW(idxhnsw->hnsw, f);
    idxhnsw->storage = ReadIndex(f, 0);
    HYPERVEC_THROW_IF_NOT_MSG(
      dynamic_cast<IndexLVQ*>(idxhnsw->storage) != nullptr,
      "IndexHNSWLVQ deserialize: inner storage is not an IndexLVQ");
    HYPERVEC_THROW_IF_NOT_MSG(
      idxhnsw->storage->is_trained,
      "IndexHNSWLVQ deserialize: inner IndexLVQ is not trained");
    idxhnsw->own_fields = true;
    return idxhnsw.release();
  }

  if (h == fourcc("IFlm") || h == fourcc("IFll")) {
    auto idx = std::make_unique<IndexFlatL2>();
    read_index_header(*idx, f);
    idx->code_size = sizeof(float) * idx->d;
    READVECTOR(idx->codes);
    return idx.release();
  }

  if (h == fourcc("IFlp")) {
    auto idx = std::make_unique<IndexFlatIP>();
    read_index_header(*idx, f);
    idx->code_size = sizeof(float) * idx->d;
    READVECTOR(idx->codes);
    return idx.release();
  }

  if (h == fourcc("IKDr")) {
    auto idx = std::make_unique<IndexKDTree>();
    read_index_header(*idx, f);
    int leaf_size_i;
    int num_trees_i;
    READ1(leaf_size_i);
    READ1(num_trees_i);
    idx->leaf_size = leaf_size_i;
    idx->num_trees = num_trees_i;
    READVECTOR(idx->xb);
    idx->trees.resize(num_trees_i);
    idx->tree_point_ids.resize(num_trees_i);
    for (int t = 0; t < num_trees_i; t++) {
      READVECTOR(idx->trees[t]);
      READVECTOR(idx->tree_point_ids[t]);
    }
    idx->tree_built = true;
    return idx.release();
  }

  if (h == fourcc("IVFf")) {
    auto idx = std::make_unique<IndexIVFFlat>();
    read_index_header(*idx, f);
    READ1(idx->nlist);
    READ1(idx->nprobe);
    READVECTOR(idx->centroids);

    const size_t code_size = static_cast<size_t>(idx->d) * sizeof(float);
    delete idx->invlists;
    idx->invlists = new ArrayInvertedLists(static_cast<size_t>(idx->nlist),
                                           code_size);
    idx->own_invlists = true;

    for (size_t list_no = 0; list_no < static_cast<size_t>(idx->nlist);
         list_no++) {
      size_t sz;
      READ1(sz);
      if (sz == 0) {
        continue;
      }
      const size_t byte_limit = get_deserialization_vector_byte_limit();
      HYPERVEC_THROW_IF_NOT(sz < byte_limit / sizeof(idx_t));
      HYPERVEC_THROW_IF_NOT(code_size > 0 && sz < byte_limit / code_size);
      std::vector<idx_t> ids(sz);
      std::vector<uint8_t> codes(sz * code_size);
      READANDCHECK(ids.data(), sz);
      READANDCHECK(codes.data(), sz * code_size);
      idx->invlists->add_entries(list_no, sz, ids.data(), codes.data());
    }
    return idx.release();
  }

  if (h == fourcc("IPQ8")) {
    auto idx = std::make_unique<IndexPQ>();
    read_index_header(*idx, f);
    read_pq(idx->pq, f);
    HYPERVEC_THROW_IF_NOT_FMT(
      idx->pq.d == idx->d,
      "IndexPQ deserialize: pq.d (%lld) != index.d (%lld)",
      static_cast<long long>(idx->pq.d), static_cast<long long>(idx->d));
    READVECTOR(idx->codes);
    return idx.release();
  }

  if (h == fourcc("ILVQ")) {
    auto idx = std::make_unique<IndexLVQ>();
    read_index_header(*idx, f);
    read_lvq(idx->lvq, f);
    HYPERVEC_THROW_IF_NOT_FMT(
      idx->lvq.d == idx->d,
      "IndexLVQ deserialize: lvq.d (%lld) != index.d (%lld)",
      static_cast<long long>(idx->lvq.d), static_cast<long long>(idx->d));
    READVECTOR(idx->codes);
    return idx.release();
  }

  if (h == fourcc("IVPQ")) {
    auto idx = std::make_unique<IndexIVFPQ>();
    read_index_header(*idx, f);
    READ1(idx->nlist);
    READ1(idx->nprobe);
    READVECTOR(idx->centroids);
    int8_t by_residual_raw;
    int upt;
    READ1(by_residual_raw);
    READ1(upt);
    idx->by_residual = (by_residual_raw != 0);
    idx->use_precomputed_table = upt;
    read_pq(idx->pq, f);
    HYPERVEC_THROW_IF_NOT_FMT(
      idx->pq.d == idx->d,
      "IndexIVFPQ deserialize: pq.d (%lld) != index.d (%lld)",
      static_cast<long long>(idx->pq.d), static_cast<long long>(idx->d));
    READVECTOR(idx->precomputed_table);

    delete idx->invlists;
    idx->invlists = new ArrayInvertedLists(static_cast<size_t>(idx->nlist),
                                           idx->pq.code_size);
    idx->own_invlists = true;

    for (size_t list_no = 0; list_no < static_cast<size_t>(idx->nlist);
         list_no++) {
      size_t sz;
      READ1(sz);
      if (sz == 0) {
        continue;
      }
      HYPERVEC_THROW_IF_NOT(sz < (get_deserialization_vector_byte_limit() /
                                  sizeof(idx_t)));
      std::vector<idx_t> ids(sz);
      std::vector<uint8_t> codes(sz * idx->pq.code_size);
      READANDCHECK(ids.data(), sz);
      READANDCHECK(codes.data(), sz * idx->pq.code_size);
      idx->invlists->add_entries(list_no, sz, ids.data(), codes.data());
    }
    return idx.release();
  }

  if (h == fourcc("IVRQ")) {
    auto idx = std::make_unique<IndexIVFRaBitQ>();
    read_index_header(*idx, f);
    READ1(idx->nlist);
    READ1(idx->nprobe);
    HYPERVEC_THROW_IF_NOT(idx->d > 0 && idx->nlist > 0 && idx->nprobe > 0 &&
                          idx->n_total >= 0 && idx->is_trained && idx->metric_type == kMetricL2);
    const size_t expected = mul_no_overflow(static_cast<size_t>(idx->nlist),
                                            static_cast<size_t>(idx->d), "RaBitQ centroids");
    HYPERVEC_THROW_IF_NOT(expected < get_deserialization_vector_byte_limit() / sizeof(float));
    READVECTOR(idx->centroids);
    HYPERVEC_THROW_IF_NOT(idx->centroids.size() == expected);
    for (float value : idx->centroids) HYPERVEC_THROW_IF_NOT(std::isfinite(value));
    uint8_t residual;
    uint64_t seed;
    int rounds;
    READ1(residual);
    HYPERVEC_THROW_IF_NOT(residual <= 1);
    READ1(seed);
    READ1(rounds);
    idx->by_residual = residual != 0;
    idx->rabitq = std::make_unique<RaBitQQuantizer>(idx->d, seed, rounds);
    const size_t code_size = idx->rabitq->CodeSize();
    delete idx->invlists;
    idx->invlists = nullptr;
    idx->invlists = new ArrayInvertedLists(static_cast<size_t>(idx->nlist), code_size);
    size_t total = 0;
    for (size_t list = 0; list < static_cast<size_t>(idx->nlist); ++list) {
      size_t count;
      READ1(count);
      HYPERVEC_THROW_IF_NOT(count <= static_cast<size_t>(idx->n_total) - total);
      HYPERVEC_THROW_IF_NOT(count < get_deserialization_vector_byte_limit() / sizeof(idx_t));
      const size_t bytes = mul_no_overflow(count, code_size, "RaBitQ list codes");
      HYPERVEC_THROW_IF_NOT(bytes < get_deserialization_vector_byte_limit());
      std::vector<idx_t> ids(count);
      std::vector<uint8_t> codes(bytes);
      READANDCHECK(ids.data(), count);
      READANDCHECK(codes.data(), bytes);
      for (size_t row = 0; row < count; ++row) {
        float norm, scale;
        const uint8_t* factors = codes.data() + row * code_size + idx->rabitq->BitBytes();
        std::memcpy(&norm, factors, sizeof(float));
        std::memcpy(&scale, factors + sizeof(float), sizeof(float));
        HYPERVEC_THROW_IF_NOT(std::isfinite(norm) && norm >= 0 && std::isfinite(scale) && scale >= 0);
      }
      if (count) idx->invlists->add_entries(list, count, ids.data(), codes.data());
      total += count;
    }
    HYPERVEC_THROW_IF_NOT(total == static_cast<size_t>(idx->n_total));
    return idx.release();
  }

  if (h == fourcc("IVLQ")) {
    auto idx = std::make_unique<IndexIVFLVQ>();
    read_index_header(*idx, f);
    READ1(idx->nlist);
    READ1(idx->nprobe);
    READVECTOR(idx->centroids);
    int8_t by_residual_raw;
    READ1(by_residual_raw);
    idx->by_residual = (by_residual_raw != 0);
    read_lvq(idx->lvq, f);
    HYPERVEC_THROW_IF_NOT_FMT(
      idx->lvq.d == idx->d,
      "IndexIVFLVQ deserialize: lvq.d (%lld) != index.d (%lld)",
      static_cast<long long>(idx->lvq.d), static_cast<long long>(idx->d));

    delete idx->invlists;
    idx->invlists = new ArrayInvertedLists(static_cast<size_t>(idx->nlist),
                                           idx->lvq.code_size);
    idx->own_invlists = true;

    for (size_t list_no = 0; list_no < static_cast<size_t>(idx->nlist);
         list_no++) {
      size_t sz;
      READ1(sz);
      if (sz == 0) {
        continue;
      }
      HYPERVEC_THROW_IF_NOT(sz < (get_deserialization_vector_byte_limit() /
                                  sizeof(idx_t)));
      std::vector<idx_t> ids(sz);
      std::vector<uint8_t> codes(sz * idx->lvq.code_size);
      READANDCHECK(ids.data(), sz);
      READANDCHECK(codes.data(), sz * idx->lvq.code_size);
      idx->invlists->add_entries(list_no, sz, ids.data(), codes.data());
    }
    return idx.release();
  }

  if (h == fourcc("IRFf")) {
    auto idx = std::make_unique<IndexRefineFlat>();
    read_index_header(*idx, f);
    idx->base = ReadIndex(f, 0);
    Index* inner = ReadIndex(f, 0);
    idx->refine = dynamic_cast<IndexFlat*>(inner);
    HYPERVEC_THROW_IF_NOT_MSG(
      idx->refine != nullptr,
      "IndexRefineFlat deserialize: refine store is not an IndexFlat");
    READ1(idx->k_factor);
    idx->own_fields = true;
    idx->is_trained = idx->base->is_trained;
    return idx.release();
  }

  HYPERVEC_THROW_MSG("unknown index type");
}

Index* ReadIndex(IOReader* f, int io_flags) {
  thread_local int log_depth = 0;
  const bool log_outermost = (log_depth == 0);
  ++log_depth;
  struct DepthReset {
    int* depth;
    ~DepthReset() { --*depth; }
  } depth_reset{&log_depth};
  const auto start = std::chrono::steady_clock::now();
  const std::string source =
      (f != nullptr && !f->name.empty()) ? f->name : std::string("-");
  try {
    Index* loaded = ReadIndexImpl(f, io_flags);
    if (log_outermost && loaded != nullptr) {
      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - start)
              .count();
      HYPERVEC_LOG_INFO(
          "event=index_load status=success type=%s path=%s dimension=%d "
          "vectors=%lld metric=%s io_flags=0x%x elapsed_ms=%.3f",
          IndexTypeName(*loaded).c_str(), source.c_str(), loaded->d,
          static_cast<long long>(loaded->n_total),
          MetricTypeName(loaded->metric_type), io_flags, elapsed_ms);
    }
    return loaded;
  } catch (const std::exception& error) {
    if (log_outermost) {
      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - start)
              .count();
      HYPERVEC_LOG_ERROR(
          "event=index_load status=failure path=%s io_flags=0x%x code=%s "
          "reason=%s elapsed_ms=%.3f",
          source.c_str(), io_flags, ClassifyErrorCode(error.what()),
          error.what(), elapsed_ms);
    }
    throw;
  }
}

ProductQuantizer* read_ProductQuantizer(IOReader* f) {
  uint32_t h;
  READ1(h);
  HYPERVEC_THROW_IF_NOT_MSG(h == fourcc("PqPq"),
                            "read_ProductQuantizer: bad magic");
  auto pq = std::make_unique<ProductQuantizer>();
  read_pq(*pq, f);
  return pq.release();
}

ProductQuantizer* read_ProductQuantizer(const char* fname) {
  std::unique_ptr<IOReader> f(new FileIOReader(fname));
  return read_ProductQuantizer(f.get());
}

std::unique_ptr<ProductQuantizer> read_ProductQuantizer_up(IOReader* f) {
  return std::unique_ptr<ProductQuantizer>(read_ProductQuantizer(f));
}

std::unique_ptr<ProductQuantizer> read_ProductQuantizer_up(const char* fname) {
  return std::unique_ptr<ProductQuantizer>(read_ProductQuantizer(fname));
}

LocalVectorQuantizer* read_LocalVectorQuantizer(IOReader* f) {
  uint32_t h;
  READ1(h);
  HYPERVEC_THROW_IF_NOT_MSG(h == fourcc("LvQq"),
                            "read_LocalVectorQuantizer: bad magic");
  auto lvq = std::make_unique<LocalVectorQuantizer>();
  read_lvq(*lvq, f);
  return lvq.release();
}

LocalVectorQuantizer* read_LocalVectorQuantizer(const char* fname) {
  std::unique_ptr<IOReader> f(new FileIOReader(fname));
  return read_LocalVectorQuantizer(f.get());
}

std::unique_ptr<LocalVectorQuantizer> read_LocalVectorQuantizer_up(
  IOReader* f) {
  return std::unique_ptr<LocalVectorQuantizer>(read_LocalVectorQuantizer(f));
}

std::unique_ptr<LocalVectorQuantizer> read_LocalVectorQuantizer_up(
  const char* fname) {
  return std::unique_ptr<LocalVectorQuantizer>(
    read_LocalVectorQuantizer(fname));
}

Index* ReadIndex(FILE* f, int io_flags) {
  FileIOReader reader(f);
  return ReadIndex(&reader, io_flags);
}

Index* ReadIndex(const char* fname, int io_flags) {
  const auto start = std::chrono::steady_clock::now();
  std::unique_ptr<IOReader> reader;
  try {
    reader = std::unique_ptr<IOReader>(new FileIOReader(fname));
  } catch (const std::exception& error) {
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start)
            .count();
    HYPERVEC_LOG_ERROR(
        "event=index_load status=failure path=%s io_flags=0x%x code=%s "
        "reason=%s elapsed_ms=%.3f",
        fname != nullptr ? fname : "-", io_flags,
        ClassifyErrorCode(error.what()), error.what(), elapsed_ms);
    throw;
  }
  return ReadIndex(reader.get(), io_flags);
}

std::unique_ptr<Index> ReadIndexUp(IOReader* reader, int io_flags) {
  return std::unique_ptr<Index>(ReadIndex(reader, io_flags));
}

std::unique_ptr<Index> ReadIndexUp(FILE* f, int io_flags) {
  return std::unique_ptr<Index>(ReadIndex(f, io_flags));
}

std::unique_ptr<Index> ReadIndexUp(const char* fname, int io_flags) {
  return std::unique_ptr<Index>(ReadIndex(fname, io_flags));
}

}  // namespace hypervec
