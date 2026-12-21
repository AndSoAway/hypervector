/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <utils/log/logger.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <vector>

namespace hypervec {

namespace {

struct LogState {
  std::atomic<int> level{static_cast<int>(LogLevel::kWarn)};
  std::mutex mutex;
  LogHandler handler = nullptr;
  void* user_data = nullptr;
  std::FILE* file = nullptr;
  bool file_checked = false;
};

bool ParseLevelName(const char* name, LogLevel* level) {
  if (name == nullptr || level == nullptr) {
    return false;
  }
  std::string normalized(name);
  normalized.erase(std::remove_if(normalized.begin(), normalized.end(),
                                  [](unsigned char character) {
                                    return std::isspace(character) != 0;
                                  }),
                   normalized.end());
  std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                 [](unsigned char character) {
                   return static_cast<char>(std::tolower(character));
                 });
  if (normalized == "off" || normalized == "none" || normalized == "0") {
    *level = LogLevel::kOff;
  } else if (normalized == "error") {
    *level = LogLevel::kError;
  } else if (normalized == "warn" || normalized == "warning") {
    *level = LogLevel::kWarn;
  } else if (normalized == "info") {
    *level = LogLevel::kInfo;
  } else if (normalized == "debug") {
    *level = LogLevel::kDebug;
  } else {
    return false;
  }
  return true;
}

/** Intentionally leaked so logging stays safe from static destructors. */
LogState& GetState() {
  static LogState* state = [] {
    auto* created = new LogState();
    const char* environment_level = std::getenv("HYPERVEC_LOG_LEVEL");
    LogLevel parsed = LogLevel::kWarn;
    if (ParseLevelName(environment_level, &parsed)) {
      created->level.store(static_cast<int>(parsed));
    }
    return created;
  }();
  return *state;
}

void FormatTimestamp(char* buffer, size_t size) {
  using namespace std::chrono;
  const auto now = system_clock::now();
  const auto millis =
      duration_cast<milliseconds>(now.time_since_epoch()).count() % 1000;
  const time_t seconds = system_clock::to_time_t(now);
  std::tm local_time{};
#if defined(_WIN32)
  localtime_s(&local_time, &seconds);
#else
  localtime_r(&seconds, &local_time);
#endif
  std::snprintf(buffer, size, "%04d-%02d-%02d %02d:%02d:%02d.%03d",
                local_time.tm_year + 1900, local_time.tm_mon + 1,
                local_time.tm_mday, local_time.tm_hour, local_time.tm_min,
                local_time.tm_sec, static_cast<int>(millis));
}

std::string SanitizeMessage(const char* message) {
  std::string sanitized;
  if (message == nullptr) {
    return sanitized;
  }
  sanitized.reserve(std::strlen(message));
  for (const char* cursor = message; *cursor != '\0'; ++cursor) {
    if (*cursor == '\n') {
      sanitized += "\\n";
    } else if (*cursor == '\r') {
      continue;
    } else {
      sanitized.push_back(*cursor);
    }
  }
  return sanitized;
}

std::string FormatLine(LogLevel level, const char* message) {
  char timestamp[48] = {};
  FormatTimestamp(timestamp, sizeof(timestamp));
  std::string line;
  line.reserve(64 + std::strlen(message));
  line += "[";
  line += timestamp;
  line += "] [";
  line += LogLevelName(level);
  line += "] [hypervec] ";
  line += SanitizeMessage(message);
  line.push_back('\n');
  return line;
}

std::FILE* OpenLogFileLocked(LogState& state) {
  if (state.file_checked) {
    return state.file;
  }
  state.file_checked = true;
  const char* path = std::getenv("HYPERVEC_LOG_FILE");
  if (path != nullptr && path[0] != '\0') {
    state.file = std::fopen(path, "a");
  }
  return state.file;
}

}  // namespace

bool ParseLogLevel(const char* name, LogLevel* level) {
  return ParseLevelName(name, level);
}

LogLevel GetLogLevel() {
  return static_cast<LogLevel>(GetState().level.load());
}

void SetLogLevel(LogLevel level) {
  GetState().level.store(static_cast<int>(level));
}

const char* LogLevelName(LogLevel level) {
  switch (level) {
    case LogLevel::kOff:
      return "off";
    case LogLevel::kError:
      return "error";
    case LogLevel::kWarn:
      return "warn";
    case LogLevel::kInfo:
      return "info";
    case LogLevel::kDebug:
      return "debug";
  }
  return "unknown";
}

void SetLogHandler(LogHandler handler, void* user_data) {
  LogState& state = GetState();
  std::lock_guard<std::mutex> lock(state.mutex);
  state.handler = handler;
  state.user_data = user_data;
}

bool IsLogLevelEnabled(LogLevel level) {
  if (level == LogLevel::kOff) {
    return false;
  }
  return static_cast<int>(level) <= GetState().level.load();
}

void LogWrite(LogLevel level, const char* format, ...) noexcept {
  if (level == LogLevel::kOff || !IsLogLevelEnabled(level) ||
      format == nullptr) {
    return;
  }
  try {
    std::vector<char> buffer(512);
    va_list arguments;
    va_start(arguments, format);
    va_list arguments_copy;
    va_copy(arguments_copy, arguments);
    int needed =
        std::vsnprintf(buffer.data(), buffer.size(), format, arguments);
    va_end(arguments);
    if (needed < 0) {
      va_end(arguments_copy);
      return;
    }
    if (static_cast<size_t>(needed) >= buffer.size()) {
      buffer.resize(static_cast<size_t>(needed) + 1);
      std::vsnprintf(buffer.data(), buffer.size(), format, arguments_copy);
    }
    va_end(arguments_copy);

    const std::string line = FormatLine(
        level, std::string(buffer.data(), static_cast<size_t>(needed)).c_str());

    LogState& state = GetState();
    LogHandler handler = nullptr;
    void* user_data = nullptr;
    {
      std::lock_guard<std::mutex> lock(state.mutex);
      handler = state.handler;
      user_data = state.user_data;
      if (handler == nullptr) {
        std::FILE* destination = OpenLogFileLocked(state);
        if (destination == nullptr) {
          destination = stderr;
        }
        std::fwrite(line.data(), 1, line.size(), destination);
        std::fflush(destination);
      }
    }
    if (handler != nullptr) {
      handler(level, line.c_str(), user_data);
    }
  } catch (...) {
    // Logging must never disturb index operations or destructors.
  }
}

const char* ClassifyErrorCode(const char* message) {
  if (message == nullptr) {
    return "internal_error";
  }
  const std::string text(message);
  const auto contains = [&text](const char* needle) {
    return text.find(needle) != std::string::npos;
  };
  if (contains("not trained") || contains("untrained") ||
      contains("is not trained")) {
    return "not_trained";
  }
  if (contains("dimension")) {
    return "dimension_mismatch";
  }
  if (contains("unknown parameter")) {
    return "unknown_parameter";
  }
  if (contains("unknown index type")) {
    return "unknown_index_type";
  }
  if (contains("unknown index persistence tag") || contains("bad magic") ||
      contains("corrupt") || contains("structure")) {
    return "corrupt_index";
  }
  if (contains("read error") || contains("write error") ||
      contains("could not open") || contains("cannot open") ||
      contains("failed to open") || contains("file")) {
    return "io_error";
  }
  if (contains("not supported") || contains("unsupported") ||
      contains("not implemented")) {
    return "unsupported";
  }
  if (contains("must be") || contains("must not be") || contains("invalid") ||
      contains("out of range")) {
    return "invalid_argument";
  }
  return "internal_error";
}

}  // namespace hypervec
