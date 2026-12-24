/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include "json_value.h"

#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace hypervec::eval_cli {
namespace detail {

/* Single-pass recursive descent parser. It only needs to read documents the
 * eval tooling writes itself, but it accepts any well-formed JSON so external
 * reports can also be fed in. */
class Parser {
 public:
  Parser(std::string text, std::filesystem::path origin)
      : text_(std::move(text)), origin_(std::move(origin)) {}

  JsonValue Parse() {
    JsonValue value = ParseValue();
    SkipWhitespace();
    if (position_ != text_.size()) {
      throw std::runtime_error(Failure("trailing characters after value"));
    }
    return value;
  }

 private:
  [[noreturn]] void Fail(const std::string& message) {
    throw std::runtime_error(Failure(message));
  }

  std::string Failure(const std::string& message) const {
    size_t line = 1;
    size_t line_start = 0;
    for (size_t index = 0; index < position_ && index < text_.size();
         ++index) {
      if (text_[index] == '\n') {
        ++line;
        line_start = index + 1;
      }
    }
    const size_t column = position_ >= line_start ? position_ - line_start + 1
                                                  : 1;
    return origin_.string() + ":" + std::to_string(line) + ":" +
           std::to_string(column) + ": " + message;
  }

  void SkipWhitespace() {
    while (position_ < text_.size()) {
      const char character = text_[position_];
      if (character != ' ' && character != '\t' && character != '\n' &&
          character != '\r') {
        break;
      }
      ++position_;
    }
  }

  bool Consume(char expected) {
    if (position_ < text_.size() && text_[position_] == expected) {
      ++position_;
      return true;
    }
    return false;
  }

  void Expect(char expected, const char* context) {
    if (!Consume(expected)) {
      Fail(std::string("expected '") + expected + "' " + context);
    }
  }

  JsonValue ParseValue() {
    SkipWhitespace();
    if (position_ >= text_.size()) {
      Fail("unexpected end of document");
    }
    switch (text_[position_]) {
      case '{':
        return ParseObject();
      case '[':
        return ParseArray();
      case '"':
        return ParseStringValue();
      case 't':
        ExpectLiteral("true");
        return JsonValue(true);
      case 'f':
        ExpectLiteral("false");
        return JsonValue(false);
      case 'n':
        ExpectLiteral("null");
        return JsonValue();
      default:
        return ParseNumber();
    }
  }

  void ExpectLiteral(std::string_view literal) {
    if (text_.compare(position_, literal.size(), literal) != 0) {
      Fail("invalid literal");
    }
    position_ += literal.size();
  }

  JsonValue ParseObject() {
    Expect('{', "at object start");
    JsonValue object(JsonValue::Type::kObject);
    SkipWhitespace();
    if (Consume('}')) {
      return object;
    }
    while (true) {
      SkipWhitespace();
      if (!Consume('"')) {
        Fail("expected object key string");
      }
      const std::string key = ParseStringBody();
      SkipWhitespace();
      Expect(':', "after object key");
      JsonValue value = ParseValue();
      for (const auto& [existing, ignored] : object.object_value_) {
        if (existing == key) {
          Fail("duplicate object key: " + key);
        }
      }
      object.object_value_.emplace_back(key, std::move(value));
      SkipWhitespace();
      if (Consume(',')) {
        continue;
      }
      Expect('}', "at object end");
      return object;
    }
  }

  JsonValue ParseArray() {
    Expect('[', "at array start");
    JsonValue array(JsonValue::Type::kArray);
    SkipWhitespace();
    if (Consume(']')) {
      return array;
    }
    while (true) {
      array.array_value_.push_back(ParseValue());
      SkipWhitespace();
      if (Consume(',')) {
        continue;
      }
      Expect(']', "at array end");
      return array;
    }
  }

  JsonValue ParseStringValue() {
    Expect('"', "at string start");
    return JsonValue(ParseStringBody());
  }

  std::string ParseStringBody() {
    std::string value;
    while (true) {
      if (position_ >= text_.size()) {
        Fail("unterminated string");
      }
      const char character = text_[position_];
      if (character == '"') {
        ++position_;
        return value;
      }
      if (character == '\\') {
        ++position_;
        if (position_ >= text_.size()) {
          Fail("unterminated escape");
        }
        AppendEscape(&value);
        continue;
      }
      if (static_cast<unsigned char>(character) < 0x20U) {
        Fail("unescaped control character in string");
      }
      value.push_back(character);
      ++position_;
    }
  }

  void AppendEscape(std::string* value) {
    const char escape = text_[position_++];
    switch (escape) {
      case '"':
        value->push_back('"');
        return;
      case '\\':
        value->push_back('\\');
        return;
      case '/':
        value->push_back('/');
        return;
      case 'b':
        value->push_back('\b');
        return;
      case 'f':
        value->push_back('\f');
        return;
      case 'n':
        value->push_back('\n');
        return;
      case 'r':
        value->push_back('\r');
        return;
      case 't':
        value->push_back('\t');
        return;
      case 'u':
        break;
      default:
        Fail("invalid escape sequence");
    }
    const uint32_t first = ParseHex4();
    if (first >= 0xD800U && first <= 0xDBFFU) {
      if (position_ + 1 >= text_.size() || text_[position_] != '\\' ||
          text_[position_ + 1] != 'u') {
        Fail("unpaired leading surrogate");
      }
      position_ += 2;
      const uint32_t second = ParseHex4();
      if (second < 0xDC00U || second > 0xDFFFU) {
        Fail("unpaired leading surrogate");
      }
      AppendUtf8(((first - 0xD800U) << 10U) + (second - 0xDC00U) + 0x10000U,
                 value);
      return;
    }
    if (first >= 0xDC00U && first <= 0xDFFFU) {
      Fail("unpaired trailing surrogate");
    }
    AppendUtf8(first, value);
  }

  uint32_t ParseHex4() {
    if (position_ + 4 > text_.size()) {
      Fail("truncated \\u escape");
    }
    uint32_t code = 0;
    for (int digit = 0; digit < 4; ++digit) {
      const unsigned char character =
          static_cast<unsigned char>(text_[position_++]);
      uint32_t value;
      if (character >= '0' && character <= '9') {
        value = static_cast<uint32_t>(character - '0');
      } else if (character >= 'a' && character <= 'f') {
        value = static_cast<uint32_t>(character - 'a' + 10);
      } else if (character >= 'A' && character <= 'F') {
        value = static_cast<uint32_t>(character - 'A' + 10);
      } else {
        Fail("invalid hex digit in \\u escape");
        return 0;
      }
      code = (code << 4U) | value;
    }
    return code;
  }

  static void AppendUtf8(uint32_t code, std::string* value) {
    if (code <= 0x7FU) {
      value->push_back(static_cast<char>(code));
    } else if (code <= 0x7FFU) {
      value->push_back(static_cast<char>(0xC0U | (code >> 6U)));
      value->push_back(static_cast<char>(0x80U | (code & 0x3FU)));
    } else if (code <= 0xFFFFU) {
      value->push_back(static_cast<char>(0xE0U | (code >> 12U)));
      value->push_back(static_cast<char>(0x80U | ((code >> 6U) & 0x3FU)));
      value->push_back(static_cast<char>(0x80U | (code & 0x3FU)));
    } else {
      value->push_back(static_cast<char>(0xF0U | (code >> 18U)));
      value->push_back(static_cast<char>(0x80U | ((code >> 12U) & 0x3FU)));
      value->push_back(static_cast<char>(0x80U | ((code >> 6U) & 0x3FU)));
      value->push_back(static_cast<char>(0x80U | (code & 0x3FU)));
    }
  }

  JsonValue ParseNumber() {
    const size_t start = position_;
    if (Consume('-')) {
    }
    size_t integer_digits = 0;
    while (position_ < text_.size() && std::isdigit(
               static_cast<unsigned char>(text_[position_]))) {
      ++position_;
      ++integer_digits;
    }
    if (integer_digits == 0) {
      Fail("invalid number");
    }
    if (Consume('.')) {
      size_t fraction_digits = 0;
      while (position_ < text_.size() && std::isdigit(
                 static_cast<unsigned char>(text_[position_]))) {
        ++position_;
        ++fraction_digits;
      }
      if (fraction_digits == 0) {
        Fail("invalid number fraction");
      }
    }
    if (Consume('e') || Consume('E')) {
      Consume('+') || Consume('-');
      size_t exponent_digits = 0;
      while (position_ < text_.size() && std::isdigit(
                 static_cast<unsigned char>(text_[position_]))) {
        ++position_;
        ++exponent_digits;
      }
      if (exponent_digits == 0) {
        Fail("invalid number exponent");
      }
    }
    errno = 0;
    const std::string token = text_.substr(start, position_ - start);
    char* end = nullptr;
    const double number = std::strtod(token.c_str(), &end);
    if (end == nullptr || *end != '\0' || end == token.c_str() ||
        errno == ERANGE) {
      Fail("cannot parse number: " + token);
    }
    return JsonValue(number);
  }

  std::string text_;
  std::filesystem::path origin_;
  size_t position_ = 0;
};

}  // namespace detail

JsonValue::JsonValue(Type type) : type_(type) {}
JsonValue::JsonValue(bool value) : type_(Type::kBool), bool_value_(value) {}
JsonValue::JsonValue(double value)
    : type_(Type::kNumber), number_value_(value) {}
JsonValue::JsonValue(std::string value)
    : type_(Type::kString), string_value_(std::move(value)) {}

JsonValue JsonValue::ParseFile(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::in | std::ios::binary);
  if (!input) {
    throw std::runtime_error("cannot open JSON document: " + path.string());
  }
  const std::string text{std::istreambuf_iterator<char>(input),
                         std::istreambuf_iterator<char>()};
  if (input.bad()) {
    throw std::runtime_error("cannot read JSON document: " + path.string());
  }
  return detail::Parser(text, path).Parse();
}

bool JsonValue::AsBool() const {
  if (type_ != Type::kBool) {
    throw std::runtime_error("JSON value is not a boolean");
  }
  return bool_value_;
}

double JsonValue::AsNumber() const {
  if (type_ != Type::kNumber) {
    throw std::runtime_error("JSON value is not a number");
  }
  return number_value_;
}

const std::string& JsonValue::AsString() const {
  if (type_ != Type::kString) {
    throw std::runtime_error("JSON value is not a string");
  }
  return string_value_;
}

const std::vector<JsonValue>& JsonValue::AsArray() const {
  if (type_ != Type::kArray) {
    throw std::runtime_error("JSON value is not an array");
  }
  return array_value_;
}

const JsonValue* JsonValue::Find(std::string_view key) const {
  if (type_ != Type::kObject) {
    return nullptr;
  }
  for (const auto& [member, value] : object_value_) {
    if (member == key) {
      return &value;
    }
  }
  return nullptr;
}

const JsonValue& JsonValue::At(std::string_view key) const {
  const JsonValue* found = Find(key);
  if (found == nullptr) {
    throw std::runtime_error("JSON object has no member: " +
                             std::string(key));
  }
  return *found;
}

bool JsonValue::Has(std::string_view key) const { return Find(key) != nullptr; }

const std::vector<std::pair<std::string, JsonValue>>& JsonValue::Entries()
    const {
  if (type_ != Type::kObject) {
    throw std::runtime_error("JSON value is not an object");
  }
  return object_value_;
}

std::optional<double> JsonValue::FindNumber(std::string_view key) const {
  const JsonValue* found = Find(key);
  if (found == nullptr || found->type_ != Type::kNumber) {
    return std::nullopt;
  }
  return found->number_value_;
}

std::string JsonValue::FindStringOr(std::string_view key,
                                    std::string fallback) const {
  const JsonValue* found = Find(key);
  if (found == nullptr || found->type_ != Type::kString) {
    return fallback;
  }
  return found->string_value_;
}

}  // namespace hypervec::eval_cli
