// src/core/razor_stats.cpp - shared RAZOR refill telemetry writer and --expert-mask parser.
#include "basalt/core/razor_stats.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace basalt::core {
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

void write_u64_matrix(std::ostream& os, const std::vector<uint64_t>& v, int64_t rows, int64_t cols) {
    os << "[";
    for (int64_t r = 0; r < rows; ++r) {
        if (r > 0) os << ",";
        os << "\n    [";
        for (int64_t c = 0; c < cols; ++c) {
            if (c > 0) os << ",";
            os << v[(size_t) (r * cols + c)];
        }
        os << "]";
    }
    os << "\n  ]";
}

void write_f64_matrix(std::ostream& os, const std::vector<double>& v, int64_t rows, int64_t cols) {
    os << "[";
    for (int64_t r = 0; r < rows; ++r) {
        if (r > 0) os << ",";
        os << "\n    [";
        for (int64_t c = 0; c < cols; ++c) {
            if (c > 0) os << ",";
            os << std::setprecision(12) << v[(size_t) (r * cols + c)];
        }
        os << "]";
    }
    os << "\n  ]";
}

struct MaskParser {
    const std::string& s;
    size_t i = 0;
    std::string err;

    void skip() {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    }
    bool fail(const std::string& why) { err = why; return false; }
    bool eat(char c) {
        skip();
        if (i >= s.size() || s[i] != c) return fail(std::string("expected '") + c + "'");
        ++i;
        return true;
    }
    bool integer(long long& out) {
        skip();
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return fail("expected an integer");
        long long v = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            v = v * 10 + (s[i] - '0');
            ++i;
        }
        out = v;
        return true;
    }
};

}  // namespace

bool write_razor_stats(const std::string& path, const RazorStatsMeta& meta, const std::vector<uint64_t>& counts,
                       const std::vector<double>& wsums, const std::vector<double>& sqsums, std::string& err) {
    if (meta.n_layers <= 0 || meta.n_experts <= 0) {
        err = "invalid RAZOR stats dimensions";
        return false;
    }
    const size_t total = (size_t) meta.n_layers * (size_t) meta.n_experts;
    if (counts.size() != total || wsums.size() != total || sqsums.size() != total) {
        err = "RAZOR stats buffer size mismatch";
        return false;
    }
    std::vector<double> scores(total, 0.0);
    for (size_t i = 0; i < total; ++i) {
        const double denom = counts[i] > 0ULL ? (double) counts[i] : 1.0;
        scores[i] = std::sqrt(std::max(0.0, sqsums[i] / denom));
    }

    const std::filesystem::path out_path(path);
    std::error_code ec;
    if (out_path.has_parent_path()) std::filesystem::create_directories(out_path.parent_path(), ec);
    const std::filesystem::path tmp_path = out_path.string() + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::out | std::ios::trunc);
    if (!ofs) {
        err = "could not open " + tmp_path.string() + " for writing";
        return false;
    }

    const std::string model_name = std::filesystem::path(meta.model_path).filename().string();
    ofs << "{\n"
        << "  \"schema_version\": 1,\n"
        << "  \"criterion\": \"refill\",\n"
        << "  \"aggregation\": \"conditional_rms\",\n"
        << "  \"scope\": \"prefill_only\",\n";
    if (!meta.arch.empty()) ofs << "  \"arch\": \"" << json_escape(meta.arch) << "\",\n";
    ofs << "  \"model\": \"" << json_escape(model_name) << "\",\n"
        << "  \"model_path\": \"" << json_escape(meta.model_path) << "\",\n";
    if (!meta.basalt_version.empty()) ofs << "  \"basalt_version\": \"" << json_escape(meta.basalt_version) << "\",\n";
    if (!meta.basalt_revision.empty()) ofs << "  \"basalt_revision\": \"" << json_escape(meta.basalt_revision) << "\",\n";
    ofs << "  \"completed_requests\": " << meta.completed_requests << ",\n"
        << "  \"reason\": \"" << json_escape(meta.reason) << "\",\n"
        << "  \"n_layers\": " << meta.n_layers << ",\n"
        << "  \"n_experts\": " << meta.n_experts << ",\n"
        << "  \"n_experts_used\": " << meta.n_experts_used << ",\n"
        << "  \"prefill_tokens\": " << meta.prefill_tokens << ",\n"
        << "  \"activation_counts\": ";
    write_u64_matrix(ofs, counts, meta.n_layers, meta.n_experts);
    ofs << ",\n  \"routing_weight_sums\": ";
    write_f64_matrix(ofs, wsums, meta.n_layers, meta.n_experts);
    ofs << ",\n  \"razor_damage_sq_sums\": ";
    write_f64_matrix(ofs, sqsums, meta.n_layers, meta.n_experts);
    ofs << ",\n  \"razor_scores\": ";
    write_f64_matrix(ofs, scores, meta.n_layers, meta.n_experts);
    ofs << "\n}\n";
    ofs.flush();
    if (!ofs.good()) {
        err = "write failed for " + tmp_path.string();
        return false;
    }
    ofs.close();
    std::filesystem::rename(tmp_path, out_path, ec);
    if (ec) {
        err = "rename failed for " + path + ": " + ec.message();
        return false;
    }
    return true;
}

bool parse_expert_mask(const std::string& text, int64_t expect_layers, int64_t expect_experts, int64_t min_kept,
                       std::vector<uint8_t>& eligible, int& retained, std::string& err) {
    MaskParser p{text, 0, {}};
    auto bad = [&](const std::string& why) { err = why; return false; };
    if (!p.eat('{')) return bad(p.err);
    long long schema = -1, n_layers = -1, n_experts = -1, retained_per = -1;
    bool saw_experts = false;
    while (true) {
        p.skip();
        if (p.i < text.size() && text[p.i] == '}') { ++p.i; break; }
        p.skip();
        if (!p.eat('"')) return bad(p.err);
        const size_t key_at = p.i;
        while (p.i < text.size() && text[p.i] != '"') ++p.i;
        if (p.i >= text.size()) return bad("unterminated key");
        const std::string key = text.substr(key_at, p.i - key_at);
        ++p.i;
        if (!p.eat(':')) return bad(p.err);
        if (key == "schema_version") {
            if (!p.integer(schema)) return bad(p.err);
        } else if (key == "n_layers") {
            if (!p.integer(n_layers)) return bad(p.err);
        } else if (key == "n_experts") {
            if (!p.integer(n_experts)) return bad(p.err);
        } else if (key == "retained_per_layer") {
            if (!p.integer(retained_per)) return bad(p.err);
        } else if (key == "experts") {
            if (!p.eat('[')) return bad(p.err);
            eligible.assign((size_t) expect_layers * (size_t) expect_experts, 0);
            int layer = 0;
            int row_count = -1;
            while (true) {
                p.skip();
                if (p.i < text.size() && text[p.i] == ']') { ++p.i; break; }
                if (layer >= expect_layers) return bad("expert-mask has more layers than the model");
                if (!p.eat('[')) return bad(p.err);
                std::vector<char> seen((size_t) expect_experts, 0);
                int count = 0;
                while (true) {
                    p.skip();
                    if (p.i < text.size() && text[p.i] == ']') { ++p.i; break; }
                    long long id = 0;
                    if (!p.integer(id)) return bad(p.err);
                    if (id < 0 || id >= expect_experts) return bad("expert-mask id out of range");
                    if (seen[(size_t) id]) return bad("expert-mask repeats an expert in a layer");
                    seen[(size_t) id] = 1;
                    eligible[(size_t) layer * (size_t) expect_experts + (size_t) id] = 1;
                    ++count;
                    p.skip();
                    if (p.i < text.size() && text[p.i] == ',') ++p.i;
                }
                if (count < min_kept) return bad("expert-mask keeps fewer experts than the router selects");
                if (row_count < 0) row_count = count;
                else if (count != row_count) return bad("expert-mask rows do not keep the same number of experts");
                ++layer;
                p.skip();
                if (p.i < text.size() && text[p.i] == ',') ++p.i;
            }
            if (layer != expect_layers) return bad("expert-mask layer count does not match the model");
            saw_experts = true;
        } else {
            return bad("unexpected expert-mask key " + key);
        }
        p.skip();
        if (p.i < text.size() && text[p.i] == ',') ++p.i;
    }
    p.skip();
    if (p.i != text.size()) return bad("trailing data after the expert mask");
    if (schema != 1) return bad("expert-mask schema_version must be 1");
    if (n_layers != expect_layers || n_experts != expect_experts)
        return bad("expert-mask dimensions do not match the loaded model");
    if (!saw_experts) return bad("expert-mask is missing experts");
    if (retained_per < 0) return bad("expert-mask is missing retained_per_layer");
    int kept = 0;
    for (int e = 0; e < expect_experts; ++e) kept += eligible[(size_t) e] ? 1 : 0;
    if (kept != retained_per) return bad("expert-mask row length does not match retained_per_layer");
    retained = (int) retained_per;
    return true;
}

bool load_expert_mask_file(const std::string& path, int64_t expect_layers, int64_t expect_experts, int64_t min_kept,
                           std::vector<uint8_t>& eligible, int& retained, std::string& err) {
    std::ifstream in(path);
    if (!in) {
        err = "cannot read " + path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return parse_expert_mask(ss.str(), expect_layers, expect_experts, min_kept, eligible, retained, err);
}

}  // namespace basalt::core
