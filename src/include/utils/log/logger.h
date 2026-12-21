/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#pragma once

namespace hypervec {

/** Severity of a lifecycle or error log event.
 *
 * Logging is silent at kOff and defaults to kWarn. INFO emits one line per
 * index lifecycle operation (create, build, load, search summary, save,
 * release), never per candidate or per query inside a search loop.
 */
enum class LogLevel : int {
  kOff = 0,
  kError = 1,
  kWarn = 2,
  kInfo = 3,
  kDebug = 4,
};

/** Optional sink replacing the default stderr/file writer.
 *
 * The handler receives one complete, newline-terminated log line. It is
 * invoked without the logger mutex held, so it may call back into the library.
 */
using LogHandler = void (*)(LogLevel level, const char* line, void* user_data);

/** Active log level. The initial value comes from HYPERVEC_LOG_LEVEL, or kWarn
 * when the variable is unset or invalid. */
LogLevel GetLogLevel();

/** Override the active log level for this process. */
void SetLogLevel(LogLevel level);

/** Parse "off", "error", "warn", "info", or "debug" (case-insensitive).
 * Returns false and leaves *level untouched for an invalid name. */
bool ParseLogLevel(const char* name, LogLevel* level);

/** Stable lowercase name for a level ("off", "error", "warn", "info",
 * "debug"). */
const char* LogLevelName(LogLevel level);

/** Install a custom log sink, or pass nullptr to restore the default writer.
 * The default writer emits to stderr, or appends to HYPERVEC_LOG_FILE when that
 * environment variable is set to a non-empty path. */
void SetLogHandler(LogHandler handler, void* user_data);

/** True when a message at `level` would currently be emitted. */
bool IsLogLevelEnabled(LogLevel level);

/** Emit one formatted log line. Thread-safe and non-throwing. */
void LogWrite(LogLevel level, const char* format, ...) noexcept;

/** Coarse, stable classification of an error message for logs, (for example
 * "dimension_mismatch", "not_trained", "io_error"). This is intentionally a
 * log-side category and does not replace the typed exception message. */
const char* ClassifyErrorCode(const char* message);

}  // namespace hypervec

#define HYPERVEC_LOG_ERROR(...) \
  ::hypervec::LogWrite(::hypervec::LogLevel::kError, __VA_ARGS__)
#define HYPERVEC_LOG_WARN(...) \
  ::hypervec::LogWrite(::hypervec::LogLevel::kWarn, __VA_ARGS__)
#define HYPERVEC_LOG_INFO(...) \
  ::hypervec::LogWrite(::hypervec::LogLevel::kInfo, __VA_ARGS__)
#define HYPERVEC_LOG_DEBUG(...) \
  ::hypervec::LogWrite(::hypervec::LogLevel::kDebug, __VA_ARGS__)
