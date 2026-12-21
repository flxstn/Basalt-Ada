// src/models/qwen4exp/serve/tier_profile.cpp - tier profile operations.
#include "basalt_version.h"
#include "basalt_git.h"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "engine.hpp"
#include "session.hpp"
#include "tier_profile.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <functional>

namespace basalt::models::qwen4exp::serve {

void Session::between_requests() {
    if (!profile_save_due(!e_.heat.empty(), e_.o.expert_profile_save_min, e_.profile_saved_at, Clock::now())) return;
    e_.ba_join();   // the last adaptive round may still be updating the placement and routing counts
    e_.save_profile("periodic");
}

// write the learned profile (between requests and at QUIT).  A swap or async loan return still in flight counts as
// done - its expert is resident once the copy lands.  `why`: for the log.
void Engine::save_profile(const char* why) {
    if (heat.empty()) return;
    const std::vector<uint8_t> resident =
        profile_residency(g.n_expert, host_res, pending, xq_stage, xq, xq_copy_ok,
                          loan_return_.state.entries, loan_return_.state.published);
    std::string e;
    const auto ranked = basalt::core::rank_learned_profile(g.n_layers, g.n_expert, resident, heat,
                                                           profile_loaded);
    if (basalt::core::write_expert_profile(o.expert_profile_save, g.n_layers, g.n_expert, ranked, e))
        basalt::log::info("basalt serve", "expert profile saved to %s (%s)", o.expert_profile_save.c_str(),
                     why);
    else
        basalt::log::warn("basalt serve", "the expert profile was not saved: %s", e.c_str());
    profile_saved_at = Clock::now();
}

namespace {
std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", (unsigned) c);
                    out += buf;
                } else {
                    out.push_back((char) c);
                }
        }
    }
    return out;
}

void write_u64_matrix(std::ostream& os, const std::vector<uint64_t>& v, int64_t n_layers, int64_t n_experts) {
    os << "[";
    for (int64_t l = 0; l < n_layers; ++l) {
        if (l > 0) os << ",";
        os << "\n      [";
        const size_t base = (size_t) l * (size_t) n_experts;
        for (int64_t e = 0; e < n_experts; ++e) {
            if (e > 0) os << ",";
            os << v[base + (size_t) e];
        }
        os << "]";
    }
    os << "\n    ]";
}

void write_f64_matrix(std::ostream& os, const std::vector<double>& v, int64_t n_layers, int64_t n_experts) {
    os << "[";
    char buf[48];
    for (int64_t l = 0; l < n_layers; ++l) {
        if (l > 0) os << ",";
        os << "\n      [";
        const size_t base = (size_t) l * (size_t) n_experts;
        for (int64_t e = 0; e < n_experts; ++e) {
            if (e > 0) os << ",";
            std::snprintf(buf, sizeof buf, "%.12g", v[base + (size_t) e]);
            os << buf;
        }
        os << "]";
    }
    os << "\n    ]";
}
}  // namespace

void Engine::save_expert_stats(const char* why) {
    if (o.expert_stats_save.empty()) return;
    const size_t total = (size_t) g.n_layers * (size_t) g.n_expert;
    std::vector<uint64_t> pre_cnt(total, 0ULL), dec_cnt(total, 0ULL);
    std::vector<double> pre_wsum(total, 0.0), dec_wsum(total, 0.0);
    int64_t pre_rows = 0, dec_rows = 0;

    if (!sp.expert_stats_read(pre_cnt, pre_wsum, pre_rows)) {
        basalt::log::warn("basalt serve", "expert telemetry: failed to read prefill counters (%s)", why);
        return;
    }
    {
        std::vector<uint64_t> vp_cnt(total, 0ULL), vd_cnt(total, 0ULL);
        std::vector<double> vp_wsum(total, 0.0), vd_wsum(total, 0.0);
        int64_t vp_rows = 0, vd_rows = 0;
        if (!ver.read_expert_stats(vp_cnt, vp_wsum, vp_rows, vd_cnt, vd_wsum, vd_rows)) {
            basalt::log::warn("basalt serve", "expert telemetry: failed to read verifier counters (%s)", why);
            return;
        }
        for (size_t i = 0; i < total; ++i) {
            pre_cnt[i] += vp_cnt[i];
            pre_wsum[i] += vp_wsum[i];
            dec_cnt[i] += vd_cnt[i];
            dec_wsum[i] += vd_wsum[i];
        }
        pre_rows += vp_rows;
        dec_rows += vd_rows;
    }

    const std::filesystem::path out_path(o.expert_stats_save);
    std::error_code ec;
    if (out_path.has_parent_path()) std::filesystem::create_directories(out_path.parent_path(), ec);
    const std::filesystem::path tmp_path = out_path.string() + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::out | std::ios::trunc);
    if (!ofs) {
        basalt::log::warn("basalt serve", "expert telemetry: could not open %s for writing", tmp_path.c_str());
        return;
    }

    const std::string model_name = std::filesystem::path(o.model).filename().string();
    ofs << "{\n"
        << "  \"schema_version\": 1,\n"
        << "  \"model\": \"" << json_escape(model_name) << "\",\n"
        << "  \"model_path\": \"" << json_escape(o.model) << "\",\n"
        << "  \"basalt_version\": \"" << json_escape(BASALT_VERSION) << "\",\n"
        << "  \"basalt_revision\": \"" << BASALT_BENCH_GIT << (BASALT_BENCH_DIRTY ? "-dirty" : "") << "\",\n"
        << "  \"completed_requests\": " << stats_completed_requests << ",\n"
        << "  \"snapshot_type\": \"cumulative\",\n"
        << "  \"reason\": \"" << json_escape(why) << "\",\n"
        << "  \"n_layers\": " << g.n_layers << ",\n"
        << "  \"n_experts\": " << g.n_expert << ",\n"
        << "  \"n_experts_used\": " << g.n_expert_used << ",\n"
        << "  \"config\": {\n"
        << "    \"adapt_every\": " << o.adapt_every << ",\n"
        << "    \"adapt_swaps\": " << o.adapt_swaps << ",\n"
        << "    \"spec\": " << o.spec << ",\n"
        << "    \"suffix_draft\": " << o.suffix_draft << ",\n"
        << "    \"prompt_cache\": " << o.prompt_cache << ",\n"
        << "    \"short_read\": " << o.short_read << ",\n"
        << "    \"route_tail_skip\": " << o.route.tail_skip << ",\n"
        << "    \"route_prior\": " << o.route.prior << ",\n"
        << "    \"max_context\": " << o.max_context << "\n"
        << "  },\n"
        << "  \"prefill\": {\n"
        << "    \"processed_rows\": " << pre_rows << ",\n"
        << "    \"activation_counts\": ";
    write_u64_matrix(ofs, pre_cnt, g.n_layers, g.n_expert);
    ofs << ",\n    \"routing_weight_sums\": ";
    write_f64_matrix(ofs, pre_wsum, g.n_layers, g.n_expert);
    ofs << "\n  },\n"
        << "  \"decode\": {\n"
        << "    \"processed_rows\": " << dec_rows << ",\n"
        << "    \"activation_counts\": ";
    write_u64_matrix(ofs, dec_cnt, g.n_layers, g.n_expert);
    ofs << ",\n    \"routing_weight_sums\": ";
    write_f64_matrix(ofs, dec_wsum, g.n_layers, g.n_expert);
    ofs << "\n  }\n"
        << "}\n";
    ofs.flush();
    if (!ofs.good()) {
        basalt::log::warn("basalt serve", "expert telemetry: write failed for %s", tmp_path.c_str());
        return;
    }
    ofs.close();
    std::filesystem::rename(tmp_path, out_path, ec);
    if (ec) {
        basalt::log::warn("basalt serve", "expert telemetry: rename failed for %s: %s",
                          o.expert_stats_save.c_str(), ec.message().c_str());
        return;
    }
    basalt::log::info("basalt serve",
                      "expert telemetry saved to %s (%s; prefill_rows=%lld, decode_rows=%lld)",
                      o.expert_stats_save.c_str(), why, (long long) pre_rows, (long long) dec_rows);
}


void Engine::save_razor_stats(const char* why) {
    if (o.razor_stats_save.empty()) return;
    const size_t total = (size_t) g.n_layers * (size_t) g.n_expert;
    std::vector<uint64_t> cnt(total, 0ULL);
    std::vector<double> wsum(total, 0.0), sqsum(total, 0.0);
    int64_t rows = 0;
    if (!sp.razor_stats_read(cnt, wsum, sqsum, rows)) {
        basalt::log::warn("basalt serve", "RAZOR telemetry: failed to read prefill counters (%s)", why);
        return;
    }
    std::vector<double> scores(total, 0.0);
    for (size_t i = 0; i < total; ++i) {
        const double denom = cnt[i] > 0ULL ? (double) cnt[i] : 1.0;
        scores[i] = std::sqrt(std::max(0.0, sqsum[i] / denom));
    }

    const std::filesystem::path out_path(o.razor_stats_save);
    std::error_code ec;
    if (out_path.has_parent_path()) std::filesystem::create_directories(out_path.parent_path(), ec);
    const std::filesystem::path tmp_path = out_path.string() + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::out | std::ios::trunc);
    if (!ofs) {
        basalt::log::warn("basalt serve", "RAZOR telemetry: could not open %s for writing", tmp_path.c_str());
        return;
    }

    const std::string model_name = std::filesystem::path(o.model).filename().string();
    ofs << "{\n"
        << "  \"schema_version\": 1,\n"
        << "  \"criterion\": \"refill\",\n"
        << "  \"aggregation\": \"conditional_rms\",\n"
        << "  \"scope\": \"prefill_only\",\n"
        << "  \"model\": \"" << json_escape(model_name) << "\",\n"
        << "  \"model_path\": \"" << json_escape(o.model) << "\",\n"
        << "  \"basalt_version\": \"" << json_escape(BASALT_VERSION) << "\",\n"
        << "  \"basalt_revision\": \"" << BASALT_BENCH_GIT << (BASALT_BENCH_DIRTY ? "-dirty" : "") << "\",\n"
        << "  \"completed_requests\": " << stats_completed_requests << ",\n"
        << "  \"reason\": \"" << json_escape(why) << "\",\n"
        << "  \"n_layers\": " << g.n_layers << ",\n"
        << "  \"n_experts\": " << g.n_expert << ",\n"
        << "  \"n_experts_used\": " << g.n_expert_used << ",\n"
        << "  \"prefill_tokens\": " << rows << ",\n"
        << "  \"activation_counts\": ";
    write_u64_matrix(ofs, cnt, g.n_layers, g.n_expert);
    ofs << ",\n  \"routing_weight_sums\": ";
    write_f64_matrix(ofs, wsum, g.n_layers, g.n_expert);
    ofs << ",\n  \"razor_damage_sq_sums\": ";
    write_f64_matrix(ofs, sqsum, g.n_layers, g.n_expert);
    ofs << ",\n  \"razor_scores\": ";
    write_f64_matrix(ofs, scores, g.n_layers, g.n_expert);
    ofs << "\n}\n";
    ofs.flush();
    if (!ofs.good()) {
        basalt::log::warn("basalt serve", "RAZOR telemetry: write failed for %s", tmp_path.c_str());
        return;
    }
    ofs.close();
    std::filesystem::rename(tmp_path, out_path, ec);
    if (ec) {
        basalt::log::warn("basalt serve", "RAZOR telemetry: rename failed for %s: %s",
                          o.razor_stats_save.c_str(), ec.message().c_str());
        return;
    }
    basalt::log::info("basalt serve",
                      "RAZOR refill telemetry saved to %s (%s; prefill_tokens=%lld)",
                      o.razor_stats_save.c_str(), why, (long long) rows);
}

}  // namespace basalt::models::qwen4exp::serve
