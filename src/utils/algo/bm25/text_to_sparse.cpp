/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <utils/algo/bm25/text_to_sparse.h>
#include <persistence/io.h>
#include <persistence/io_macros.h>
#include <utils/log/assert.h>

#include <cerrno>
#include <cstring>
#include <limits>

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>

namespace hypervec {

SparseRow TextToSparse::AddDocument(const std::vector<std::string>& tokens) {
  if (tokens.empty()) return SparseRow{};

  std::unordered_map<uint32_t, float> tf_map;
  tf_map.reserve(tokens.size());

  std::lock_guard<std::mutex> lock(mu_);
  for (const auto& tok : tokens) {
    tf_map[dict_.get_or_add(tok)] += 1.0f;
  }

  for (const auto& kv : tf_map) {
    df_[kv.first] += 1;
  }
  ++num_docs_;
  total_tokens_ += static_cast<uint64_t>(tokens.size());

  std::vector<uint32_t> indices;
  std::vector<float> values;
  indices.reserve(tf_map.size());
  values.reserve(tf_map.size());
  for (const auto& kv : tf_map) {
    indices.push_back(kv.first);
    values.push_back(kv.second);
  }
  return SparseRow(std::move(indices), std::move(values));
}

SparseRow TextToSparse::QueryToSparse(
    const std::vector<std::string>& tokens) const {
  if (tokens.empty()) return SparseRow{};

  std::lock_guard<std::mutex> lock(mu_);
  const double N = static_cast<double>(num_docs_);

  std::unordered_map<uint32_t, float> idf_map;
  idf_map.reserve(tokens.size());

  for (const auto& tok : tokens) {
    if (!dict_.contains(tok)) continue;  // unseen term — scores 0, skip
    const uint32_t id = dict_.id_of(tok);
    if (idf_map.count(id)) continue;  // deduplicate repeated query tokens

    double df_val = 0.0;
    const auto it = df_.find(id);
    if (it != df_.end()) df_val = static_cast<double>(it->second);

    idf_map[id] = static_cast<float>(
        std::log(1.0 + (N - df_val + 0.5) / (df_val + 0.5)));
  }

  std::vector<uint32_t> indices;
  std::vector<float> values;
  indices.reserve(idf_map.size());
  values.reserve(idf_map.size());
  for (const auto& kv : idf_map) {
    indices.push_back(kv.first);
    values.push_back(kv.second);
  }
  return SparseRow(std::move(indices), std::move(values));
}

void TextToSparse::Save(const char* path) const {
  FileIOWriter writer(path);
  Save(&writer);
  HYPERVEC_THROW_IF_NOT_FMT(std::fflush(writer.f) == 0,
                            "TextToSparse Save: flush failed for %s", path);
}

void TextToSparse::Save(IOWriter* f) const {
  HYPERVEC_THROW_IF_NOT(f != nullptr);
  std::lock_guard<std::mutex> lock(mu_);
  const uint32_t magic = fourcc("TxSp");
  const uint32_t version = 1;
  WRITE1(magic);
  WRITE1(version);
  HYPERVEC_THROW_IF_NOT(dict_.size() <= std::numeric_limits<uint32_t>::max());
  write_term_dictionary(dict_, f);
  WRITE1(num_docs_);
  WRITE1(total_tokens_);
  // Dictionary entries and DF values share ascending term-id order.
  for (size_t id = 0; id < dict_.size(); ++id) {
    const uint64_t df = df_.at(static_cast<uint32_t>(id));
    WRITE1(df);
  }
}

void TextToSparse::Load(const char* path) {
  FileIOReader reader(path);
  Load(&reader);
}

void TextToSparse::Load(IOReader* f) {
  HYPERVEC_THROW_IF_NOT(f != nullptr);
  uint32_t magic = 0, version = 0;
  READ1(magic);
  READ1(version);
  HYPERVEC_THROW_IF_NOT_FMT(magic == fourcc("TxSp") && version == 1,
                            "%s", "TextToSparse Load: invalid format or unsupported version");
  TextToSparse loaded;
  loaded.dict_ = read_term_dictionary(f);
  READ1(loaded.num_docs_);
  READ1(loaded.total_tokens_);
  HYPERVEC_THROW_IF_NOT(loaded.total_tokens_ >= loaded.num_docs_);
  HYPERVEC_THROW_IF_NOT(loaded.num_docs_ != 0 ||
                        (loaded.total_tokens_ == 0 && loaded.dict_.size() == 0));
  constexpr size_t entry_bytes = sizeof(uint32_t) + sizeof(uint64_t)
                                + 3 * sizeof(void*);
  HYPERVEC_THROW_IF_NOT(loaded.dict_.size() <=
                        get_deserialization_vector_byte_limit() / entry_bytes);
  for (size_t id = 0; id < loaded.dict_.size(); ++id) {
    uint64_t df = 0;
    READ1(df);
    HYPERVEC_THROW_IF_NOT(df > 0 && df <= loaded.num_docs_);
    loaded.df_.emplace(static_cast<uint32_t>(id), df);
  }
  SwapState(loaded);
}

void TextToSparse::SwapState(TextToSparse& other) {
  std::scoped_lock lock(mu_, other.mu_);
  dict_.term_to_id_.swap(other.dict_.term_to_id_);
  dict_.id_to_term_.swap(other.dict_.id_to_term_);
  df_.swap(other.df_);
  std::swap(num_docs_, other.num_docs_);
  std::swap(total_tokens_, other.total_tokens_);
}

float TextToSparse::Avgdl() const {
  std::lock_guard<std::mutex> lock(mu_);
  if (num_docs_ == 0) return 0.0f;
  return static_cast<float>(total_tokens_) / static_cast<float>(num_docs_);
}

uint64_t TextToSparse::NumDocs() const {
  std::lock_guard<std::mutex> lock(mu_);
  return num_docs_;
}

}  // namespace hypervec
