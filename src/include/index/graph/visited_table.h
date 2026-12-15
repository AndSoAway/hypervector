/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#pragma once

#include <utils/common/platform_macros.h>
#include <utils/structures/prefetch.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_set>
#include <vector>

namespace hypervec {

HYPERVEC_API extern size_t graph_visited_table_hashset_threshold;

/** Reusable visited-node state shared by graph search algorithms. */
class GraphVisitedTable {
 public:
  /** Selects a vector or hash set automatically unless explicitly provided. */
  explicit GraphVisitedTable(size_t size,
                        std::optional<bool> use_hashset = std::nullopt);

  // Intended for int32 graph IDs and sparse traversals of very large graphs.
  void UseCompactTable();

  size_t Size() const noexcept { return size_; }

  /** Mark a node and return true only on the first visit in this epoch. */
  bool set(size_t node) {
    if (!compact_.empty()) {
      const auto key = static_cast<uint32_t>(node);
      size_t slot = CompactSlot(key);
      if (compact_[slot] == key) {
        return false;
      }
      if (compact_used_ == compact_.size() / 2) {
        GrowCompactTable();
        slot = CompactSlot(key);
      }
      compact_[slot] = key;
      ++compact_used_;
      return true;
    }
    if (visno == 0) {
      return visited_set.insert(node).second;
    }
    if (visited[node] == visno) {
      return false;
    }
    visited[node] = visno;
    return true;
  }

  bool get(size_t node) const {
    if (!compact_.empty()) {
      const auto key = static_cast<uint32_t>(node);
      return compact_[CompactSlot(key)] == key;
    }
    if (visno == 0) {
      return visited_set.count(node) != 0;
    }
    return visited[node] == visno;
  }

  void prefetch(size_t node) const {
    if (!compact_.empty()) {
      prefetch_L2(&compact_[CompactHash(static_cast<uint32_t>(node))]);
    } else if (visno != 0) {
      prefetch_L2(&visited[node]);
    }
  }

  /** Start a fresh epoch without clearing the vector on the common path. */
  void advance();

  // Kept public for compatibility with the existing HNSW implementation.
  std::vector<uint8_t> visited;
  std::unordered_set<size_t> visited_set;
  uint8_t visno;

 private:
  static constexpr uint32_t kEmptyCompactSlot = UINT32_MAX;

  size_t CompactHash(uint32_t key) const {
    const uint32_t product = key * 0x9e3779b1u;
    return (product ^ (product >> 16)) & (compact_.size() - 1);
  }

  size_t CompactSlot(uint32_t key) const {
    size_t slot = CompactHash(key);
    while (compact_[slot] != key && compact_[slot] != kEmptyCompactSlot) {
      slot = (slot + 1) & (compact_.size() - 1);
    }
    return slot;
  }

  void GrowCompactTable();

  size_t size_;
  size_t compact_used_ = 0;
  std::vector<uint32_t> compact_;
};

}  // namespace hypervec
