/* Copyright (c) 2024 HyperVec Authors. Licensed under Mulan PSL v2. */
#pragma once

#if __has_include(<span>)
#include <span>
#endif
#include <cstddef>
#include <type_traits>
#include <utility>

namespace hypervec {
#if defined(__cpp_lib_span) && __cpp_lib_span >= 202002L
template <class T> using Span = std::span<T>;
#else
// Read-only graph views for existing toolchains whose C++20 library lacks
// std::span. Modern builds use the standard type without a separate adapter.
template <class T> class Span {
 public:
  using iterator = T*;
  Span() noexcept = default;
  Span(T* data, size_t size) noexcept : data_(data), size_(size) {}
  template <class Range, typename = std::enable_if_t<
      std::is_convertible_v<decltype(std::declval<const Range&>().data()), T*>>>
  Span(const Range& range) noexcept : data_(range.data()), size_(range.size()) {}
  T* data() const noexcept { return data_; }
  size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }
  iterator begin() const noexcept { return data_; }
  iterator end() const noexcept { return size_ == 0 ? data_ : data_ + size_; }
  T& operator[](size_t index) const noexcept { return data_[index]; }
 private:
  T* data_ = nullptr;
  size_t size_ = 0;
};
#endif
} // namespace hypervec
