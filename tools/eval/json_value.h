/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hypervec::eval_cli {

namespace detail {
class Parser;
}

/** Minimal JSON document model with the accessor surface the eval tooling
 * needs. Objects preserve insertion order; duplicate keys are rejected. */
class JsonValue {
 public:
  enum class Type { kNull, kBool, kNumber, kString, kArray, kObject };

  /** Parses one complete JSON document. Throws std::runtime_error with
   * file, line and column information when the document is malformed. */
  static JsonValue ParseFile(const std::filesystem::path& path);

  Type type() const { return type_; }
  bool IsNull() const { return type_ == Type::kNull; }
  bool IsObject() const { return type_ == Type::kObject; }
  bool IsArray() const { return type_ == Type::kArray; }

  bool AsBool() const;
  double AsNumber() const;
  const std::string& AsString() const;
  const std::vector<JsonValue>& AsArray() const;

  const JsonValue* Find(std::string_view key) const;
  const JsonValue& At(std::string_view key) const;
  bool Has(std::string_view key) const;
  const std::vector<std::pair<std::string, JsonValue>>& Entries() const;

  /** Numeric member lookup: absent, null and non-number members yield
   * std::nullopt so nullable report fields are easy to consume. */
  std::optional<double> FindNumber(std::string_view key) const;
  std::string FindStringOr(std::string_view key,
                           std::string fallback) const;

 private:
  JsonValue() = default;
  explicit JsonValue(Type type);
  explicit JsonValue(bool value);
  explicit JsonValue(double value);
  explicit JsonValue(std::string value);

  friend class detail::Parser;

  Type type_ = Type::kNull;
  bool bool_value_ = false;
  double number_value_ = 0.0;
  std::string string_value_;
  std::vector<JsonValue> array_value_;
  std::vector<std::pair<std::string, JsonValue>> object_value_;
};

}  // namespace hypervec::eval_cli
