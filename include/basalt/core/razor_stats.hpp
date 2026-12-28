// include/basalt/core/razor_stats.hpp - shared RAZOR refill telemetry writer and --expert-mask parser.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

struct RazorStatsMeta {
    std::string arch;
    std::string model_path;
    std::string basalt_version;
    std::string basalt_revision;
    std::string reason = "exit";
    int64_t completed_requests = 0;
    int64_t n_layers = 0;
    int64_t n_experts = 0;
    int64_t n_experts_used = 0;
    int64_t prefill_tokens = 0;
};

/// Atomically writes a RAZOR refill telemetry JSON file (`schema_version = 1`) from per-(layer, expert)
/// activation counts, normalized routing weight sums, and squared refill damage sums.
bool write_razor_stats(const std::string& path, const RazorStatsMeta& meta, const std::vector<uint64_t>& counts,
                       const std::vector<double>& wsums, const std::vector<double>& sqsums, std::string& err);

/// Parses an `--expert-mask` JSON file (`schema_version = 1`) into a flat `[expect_layers * expect_experts]`
/// eligibility byte table (1 = retained, 0 = masked out).
bool parse_expert_mask(const std::string& text, int64_t expect_layers, int64_t expect_experts, int64_t min_kept,
                       std::vector<uint8_t>& eligible, int& retained, std::string& err);

/// Reads and parses an `--expert-mask` JSON file from disk.
bool load_expert_mask_file(const std::string& path, int64_t expect_layers, int64_t expect_experts, int64_t min_kept,
                           std::vector<uint8_t>& eligible, int& retained, std::string& err);

}  // namespace basalt::core
