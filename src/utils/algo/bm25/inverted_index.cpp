/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <utils/algo/bm25/inverted_index.h>

#include <utils/algo/bm25/bm25.h>
#include <utils/algo/bm25/text_to_sparse.h>
#include <persistence/io.h>
#include <persistence/io_macros.h>
#include <utils/log/assert.h>

#include <cerrno>
#include <cmath>
#include <cstring>

#include <algorithm>
#include <limits>
#include <unordered_map>
#include <vector>

namespace hypervec {

void BM25InvertedIndex::Add(idx_t n, const SparseRow* rows, idx_t /*dim*/) {
  const idx_t base = static_cast<idx_t>(doc_lengths_.size());
  doc_lengths_.reserve(doc_lengths_.size() + static_cast<size_t>(n));

  for (idx_t i = 0; i < n; ++i) {
    const SparseRow& row = rows[i];
    const idx_t doc_id = base + i;
    const float doc_len = row.row_sum();

    for (size_t j = 0; j < row.nnz(); ++j) {
      const uint32_t term_id = row.index_at(j);
      const float tf = row.value_at(j);
      posting_[term_id].push_back({doc_id, tf, doc_len});

      const idx_t next_dim = static_cast<idx_t>(term_id) + 1;
      if (next_dim > dim_) dim_ = next_dim;
    }
    doc_lengths_.push_back(doc_len);
  }
}

void BM25InvertedIndex::Search(const SparseRow& query, idx_t k,
                                float* distances, idx_t* labels,
                                const SparseSearchParameters* params) const {
  static const SparseSearchParameters kDefaultParams{};
  const BM25Params& bm25 = params ? params->bm25 : kDefaultParams.bm25;

  // TAAT: for each query term, walk its posting list and accumulate the
  // per-term BM25 contribution into each document's running score.
  std::unordered_map<idx_t, float> scores;
  for (size_t qi = 0; qi < query.nnz(); ++qi) {
    const uint32_t term_id = query.index_at(qi);
    const float idf = query.value_at(qi);

    const auto it = posting_.find(term_id);
    if (it == posting_.end()) continue;

    for (const Posting& p : it->second) {
      scores[p.doc_id] += bm25_term_score(idf, p.tf, p.doc_len, bm25);
    }
  }

  // Top-k by descending score.
  std::vector<std::pair<float, idx_t>> scored;
  scored.reserve(scores.size());
  for (const auto& kv : scores) scored.push_back({kv.second, kv.first});

  const size_t result_count = std::min(static_cast<size_t>(k), scored.size());
  std::partial_sort(scored.begin(),
                    scored.begin() + static_cast<ptrdiff_t>(result_count),
                    scored.end(),
                    [](const auto& a, const auto& b) {
                      return a.first > b.first;
                    });

  for (idx_t i = 0; i < k; ++i) {
    if (static_cast<size_t>(i) < result_count) {
      distances[i] = scored[static_cast<size_t>(i)].first;
      labels[i]    = scored[static_cast<size_t>(i)].second;
    } else {
      distances[i] = std::numeric_limits<float>::infinity();
      labels[i]    = -1;
    }
  }
}

void BM25InvertedIndex::Save(const char* path, const TextToSparse* text) const {
  FileIOWriter writer(path);
  Save(&writer, text);
  HYPERVEC_THROW_IF_NOT_FMT(std::fflush(writer.f) == 0,
                            "BM25 Save: flush failed for %s", path);
}

void BM25InvertedIndex::Save(IOWriter* f, const TextToSparse* text) const {
  HYPERVEC_THROW_IF_NOT(f != nullptr);
  const uint32_t magic = fourcc("Bm25");
  const uint32_t version = 1;
  const uint8_t has_text = text != nullptr;
  WRITE1(magic);
  WRITE1(version);
  WRITE1(has_text);
  const uint64_t dim = static_cast<uint64_t>(dim_);
  const uint64_t num_docs = doc_lengths_.size();
  WRITE1(dim);
  WRITE1(num_docs);
  WRITEANDCHECK(doc_lengths_.data(), doc_lengths_.size());

  // Sort terms to make snapshots reproducible despite unordered_map order.
  std::vector<uint32_t> terms;
  terms.reserve(posting_.size());
  for (const auto& entry : posting_) terms.push_back(entry.first);
  std::sort(terms.begin(), terms.end());
  const uint64_t num_terms = terms.size();
  WRITE1(num_terms);
  for (uint32_t term : terms) {
    WRITE1(term);
    const auto& postings = posting_.at(term);
    const uint64_t count = postings.size();
    WRITE1(count);
    for (const auto& p : postings) {
      const uint64_t doc_id = static_cast<uint64_t>(p.doc_id);
      WRITE1(doc_id);
      WRITE1(p.tf);
      WRITE1(p.doc_len);
    }
  }
  if (text) text->Save(f);
}

void BM25InvertedIndex::Load(const char* path, TextToSparse* text) {
  FileIOReader reader(path);
  Load(&reader, text);
}

void BM25InvertedIndex::Load(IOReader* f, TextToSparse* text) {
  HYPERVEC_THROW_IF_NOT(f != nullptr);
  uint32_t magic = 0, version = 0;
  uint8_t has_text = 0;
  READ1(magic);
  READ1(version);
  READ1(has_text);
  HYPERVEC_THROW_IF_NOT_FMT(magic == fourcc("Bm25") && version == 1,
                            "%s", "BM25 Load: invalid format or unsupported version");
  HYPERVEC_THROW_IF_NOT(has_text <= 1);
  HYPERVEC_THROW_IF_NOT_FMT(!text || has_text,
                            "%s", "BM25 Load: snapshot contains no text state");

  BM25InvertedIndex loaded;
  uint64_t dim = 0, num_docs = 0;
  READ1(dim);
  READ1(num_docs);
  HYPERVEC_THROW_IF_NOT(dim <= uint64_t(std::numeric_limits<uint32_t>::max()) + 1);
  HYPERVEC_THROW_IF_NOT(dim <= uint64_t(std::numeric_limits<idx_t>::max()));
  HYPERVEC_THROW_IF_NOT(num_docs <= uint64_t(std::numeric_limits<idx_t>::max()));
  size_t remaining = get_deserialization_vector_byte_limit();
  HYPERVEC_THROW_IF_NOT(num_docs <= remaining / sizeof(float));
  remaining -= static_cast<size_t>(num_docs) * sizeof(float);
  loaded.doc_lengths_.resize(static_cast<size_t>(num_docs));
  READANDCHECK(loaded.doc_lengths_.data(), loaded.doc_lengths_.size());
  for (float len : loaded.doc_lengths_) {
    HYPERVEC_THROW_IF_NOT(std::isfinite(len) && len >= 0);
  }

  uint64_t num_terms = 0;
  READ1(num_terms);
  HYPERVEC_THROW_IF_NOT(num_terms <= dim);
  // Account for map entries and the aggregate posting allocation.
  constexpr size_t entry_bytes = sizeof(uint32_t) + sizeof(std::vector<Posting>)
                                + 3 * sizeof(void*);
  HYPERVEC_THROW_IF_NOT(num_terms <= remaining / entry_bytes);
  remaining -= static_cast<size_t>(num_terms) * entry_bytes;
  uint32_t previous_term = 0;
  for (uint64_t i = 0; i < num_terms; ++i) {
    uint32_t term = 0;
    uint64_t count = 0;
    READ1(term);
    READ1(count);
    HYPERVEC_THROW_IF_NOT(uint64_t(term) < dim);
    HYPERVEC_THROW_IF_NOT(i == 0 || term > previous_term);
    previous_term = term;
    HYPERVEC_THROW_IF_NOT(count > 0 && count <= num_docs);
    HYPERVEC_THROW_IF_NOT(count <= remaining / sizeof(Posting));
    remaining -= static_cast<size_t>(count) * sizeof(Posting);
    auto& postings = loaded.posting_[term];
    postings.reserve(static_cast<size_t>(count));
    uint64_t previous_doc = 0;
    for (uint64_t j = 0; j < count; ++j) {
      uint64_t doc_id = 0;
      float tf = 0, doc_len = 0;
      READ1(doc_id);
      READ1(tf);
      READ1(doc_len);
      HYPERVEC_THROW_IF_NOT(doc_id < num_docs && (j == 0 || doc_id > previous_doc));
      HYPERVEC_THROW_IF_NOT(std::isfinite(tf) && tf > 0);
      HYPERVEC_THROW_IF_NOT(doc_len == loaded.doc_lengths_[doc_id]);
      HYPERVEC_THROW_IF_NOT(tf <= doc_len);
      previous_doc = doc_id;
      postings.push_back({static_cast<idx_t>(doc_id), tf, doc_len});
    }
  }
  HYPERVEC_THROW_IF_NOT(dim == (num_terms ? uint64_t(previous_term) + 1 : 0));
  loaded.dim_ = static_cast<idx_t>(dim);

  TextToSparse loaded_text;
  if (has_text) {
    loaded_text.Load(f);
    HYPERVEC_THROW_IF_NOT(dim <= loaded_text.Dict().size());
  }
  // No live state changes until both sections have been read successfully.
  if (text) text->SwapState(loaded_text);
  posting_.swap(loaded.posting_);
  doc_lengths_.swap(loaded.doc_lengths_);
  std::swap(dim_, loaded.dim_);
}

float BM25InvertedIndex::RowSum(idx_t row) const {
  return doc_lengths_.at(static_cast<size_t>(row));
}

idx_t BM25InvertedIndex::Dim() const {
  return dim_;
}

idx_t BM25InvertedIndex::DocFreq(uint32_t term_id) const {
  const auto it = posting_.find(term_id);
  if (it == posting_.end()) return 0;
  return static_cast<idx_t>(it->second.size());
}

float BM25InvertedIndex::Avgdl() const {
  if (doc_lengths_.empty()) return 0.0f;
  float total = 0.0f;
  for (float len : doc_lengths_) total += len;
  return total / static_cast<float>(doc_lengths_.size());
}

}  // namespace hypervec
