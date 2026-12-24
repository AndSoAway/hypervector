/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include <gtest/gtest.h>
#include <index/flat/index_flat.h>
#include <index/index.h>
#include <persistence/index_io.h>
#include <utils/log/logger.h>

#include <cstdio>
#include <unistd.h>

#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Capture {
  std::mutex mutex;
  std::vector<std::string> lines;
};

void CaptureHandler(hypervec::LogLevel /*level*/, const char* line,
                    void* user_data) {
  auto* capture = static_cast<Capture*>(user_data);
  std::lock_guard<std::mutex> lock(capture->mutex);
  capture->lines.emplace_back(line);
}

class LoggerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    previous_level_ = hypervec::GetLogLevel();
    hypervec::SetLogHandler(nullptr, nullptr);
  }

  void TearDown() override {
    hypervec::SetLogHandler(nullptr, nullptr);
    hypervec::SetLogLevel(previous_level_);
  }

  hypervec::LogLevel previous_level_ = hypervec::LogLevel::kWarn;
};

}  // namespace

TEST_F(LoggerTest, ParsesLevelNames) {
  hypervec::LogLevel level = hypervec::LogLevel::kWarn;
  EXPECT_TRUE(hypervec::ParseLogLevel("off", &level));
  EXPECT_EQ(level, hypervec::LogLevel::kOff);
  EXPECT_TRUE(hypervec::ParseLogLevel("ERROR", &level));
  EXPECT_EQ(level, hypervec::LogLevel::kError);
  EXPECT_TRUE(hypervec::ParseLogLevel(" warning ", &level));
  EXPECT_EQ(level, hypervec::LogLevel::kWarn);
  EXPECT_TRUE(hypervec::ParseLogLevel("Info", &level));
  EXPECT_EQ(level, hypervec::LogLevel::kInfo);
  EXPECT_TRUE(hypervec::ParseLogLevel("debug", &level));
  EXPECT_EQ(level, hypervec::LogLevel::kDebug);
  EXPECT_FALSE(hypervec::ParseLogLevel("verbose", &level));
  EXPECT_FALSE(hypervec::ParseLogLevel(nullptr, &level));
  EXPECT_STREQ(hypervec::LogLevelName(hypervec::LogLevel::kInfo), "info");
}

TEST_F(LoggerTest, FiltersMessagesByLevel) {
  Capture capture;
  hypervec::SetLogLevel(hypervec::LogLevel::kInfo);
  hypervec::SetLogHandler(&CaptureHandler, &capture);

  HYPERVEC_LOG_DEBUG("event=dropped");
  HYPERVEC_LOG_INFO("event=index_load status=success vectors=3");
  HYPERVEC_LOG_WARN("event=warning_detail");
  hypervec::LogWrite(hypervec::LogLevel::kError,
                     "event=index_search status=failure");

  hypervec::SetLogHandler(nullptr, nullptr);
  ASSERT_EQ(capture.lines.size(), 3U);
  EXPECT_NE(capture.lines[0].find("[info] [hypervec] event=index_load"),
            std::string::npos);
  EXPECT_NE(capture.lines[1].find("[warn] [hypervec] event=warning_detail"),
            std::string::npos);
  EXPECT_NE(capture.lines[2].find("[error] [hypervec] event=index_search"),
            std::string::npos);
  EXPECT_EQ(capture.lines[0].back(), '\n');
}

TEST_F(LoggerTest, DisablesAllOutputAtOff) {
  Capture capture;
  hypervec::SetLogLevel(hypervec::LogLevel::kOff);
  hypervec::SetLogHandler(&CaptureHandler, &capture);
  HYPERVEC_LOG_ERROR("event=should_not_appear");
  EXPECT_FALSE(hypervec::IsLogLevelEnabled(hypervec::LogLevel::kError));
  hypervec::SetLogHandler(nullptr, nullptr);
  EXPECT_TRUE(capture.lines.empty());
}

TEST_F(LoggerTest, KeepsOneLinePerMessage) {
  Capture capture;
  hypervec::SetLogLevel(hypervec::LogLevel::kInfo);
  hypervec::SetLogHandler(&CaptureHandler, &capture);
  HYPERVEC_LOG_ERROR("event=index_load status=failure\r\nreason=a\nb");
  hypervec::SetLogHandler(nullptr, nullptr);
  ASSERT_EQ(capture.lines.size(), 1U);
  EXPECT_NE(capture.lines[0].find("reason=a\\nb"), std::string::npos);
  // Sanitized newlines must not create a second physical log record.
  size_t newlines = 0;
  for (const char character : capture.lines[0]) {
    if (character == '\n') {
      ++newlines;
    }
  }
  EXPECT_EQ(newlines, 1U);
}

TEST_F(LoggerTest, HandlesConcurrentWriters) {
  Capture capture;
  hypervec::SetLogLevel(hypervec::LogLevel::kInfo);
  hypervec::SetLogHandler(&CaptureHandler, &capture);
  constexpr int kThreads = 4;
  constexpr int kMessages = 50;
  std::vector<std::thread> threads;
  for (int thread = 0; thread < kThreads; ++thread) {
    threads.emplace_back([thread] {
      for (int message = 0; message < kMessages; ++message) {
        HYPERVEC_LOG_INFO("event=worker thread=%d message=%d", thread, message);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  hypervec::SetLogHandler(nullptr, nullptr);
  EXPECT_EQ(capture.lines.size(), kThreads * kMessages);
  for (const std::string& line : capture.lines) {
    ASSERT_FALSE(line.empty());
    EXPECT_EQ(line.front(), '[');
    EXPECT_EQ(line.back(), '\n');
  }
}

TEST_F(LoggerTest, ClassifiesCommonErrors) {
  EXPECT_STREQ(hypervec::ClassifyErrorCode("query dimension does not match"),
               "dimension_mismatch");
  EXPECT_STREQ(hypervec::ClassifyErrorCode("IndexSearch: index is not trained"),
               "not_trained");
  EXPECT_STREQ(hypervec::ClassifyErrorCode("unknown parameter 'foo'"),
               "unknown_parameter");
  EXPECT_STREQ(hypervec::ClassifyErrorCode("read error in /tmp/x"), "io_error");
  EXPECT_STREQ(hypervec::ClassifyErrorCode("unknown index persistence tag"),
               "corrupt_index");
  EXPECT_STREQ(hypervec::ClassifyErrorCode("unsupported metric"),
               "unsupported");
  EXPECT_STREQ(hypervec::ClassifyErrorCode("k must be positive"),
               "invalid_argument");
  EXPECT_STREQ(hypervec::ClassifyErrorCode(nullptr), "internal_error");
}

TEST_F(LoggerTest, DemanglesIndexTypeNames) {
  hypervec::IndexFlatL2 index(4);
  EXPECT_EQ(hypervec::IndexTypeName(index), "IndexFlatL2");
}


TEST_F(LoggerTest, LogsLoadSaveAndReleaseLifecycleEvents) {
  Capture capture;
  hypervec::SetLogLevel(hypervec::LogLevel::kInfo);
  hypervec::SetLogHandler(&CaptureHandler, &capture);
  const std::string path =
      "/tmp/hypervec_logger_test_" + std::to_string(::getpid()) + ".index";
  {
    hypervec::IndexFlatL2 index(4);
    index.Add(2, std::vector<float>{0, 0, 0, 0, 1, 0, 0, 0}.data());
    hypervec::WriteIndex(&index, path.c_str());
  }
  {
    auto restored = hypervec::ReadIndexUp(path.c_str());
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(restored->n_total, 2);
  }
  std::remove(path.c_str());
  hypervec::SetLogHandler(nullptr, nullptr);

  const auto contains = [&capture](const std::string& needle) {
    for (const auto& line : capture.lines) {
      if (line.find(needle) != std::string::npos) return true;
    }
    return false;
  };
  EXPECT_TRUE(contains("event=index_save status=success type=IndexFlatL2"));
  EXPECT_TRUE(contains("event=index_load status=success type=IndexFlatL2"));
  EXPECT_TRUE(contains("event=index_release status=success type=index"));
  for (const auto& line : capture.lines) {
    EXPECT_EQ(line.front(), '[');
    EXPECT_EQ(line.back(), '\n');
  }
}
