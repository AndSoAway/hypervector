/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#pragma once

#include <filesystem>  // NOLINT(build/c++17): the project requires C++20.
#include <string_view>

namespace hypervec::eval_cli {

/** Writes a self-contained offline dashboard embedding the comparison JSON. */
void WriteComparisonHtmlFile(const std::filesystem::path& path,
                             std::string_view report_json);

}  // namespace hypervec::eval_cli
