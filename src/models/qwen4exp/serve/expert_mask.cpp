// src/models/qwen4exp/serve/expert_mask.cpp - load a static routed-expert mask.
#include "qfn_engine.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cctype>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::serve {
namespace {

struct Parser {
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

bool parse_mask(const std::string& text, int64_t expect_layers, int64_t expect_experts, int64_t min_kept,
                std::vector<uint8_t>& eligible, int& retained, std::string& err) {
    Parser p{text, 0, {}};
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

}  // namespace

int QfnEngine::load_expert_mask() {
    if (o.expert_mask.empty()) return 0;
    if (n_stages > 1 || pipe_on || g.dense() || !stages.empty()) {
        basalt::log::error("basalt serve",
                           "expert-mask is implemented for one GPU and one verifier; layer split and pipelined windows are refused");
        return 1;
    }
    std::ifstream in(o.expert_mask);
    if (!in) {
        basalt::log::error("basalt serve", "expert-mask: cannot read %s", o.expert_mask.c_str());
        return 1;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    std::vector<uint8_t> host;
    int retained = 0;
    std::string err;
    if (!parse_mask(ss.str(), g.n_layers, g.n_expert, g.n_expert_used, host, retained, err)) {
        basalt::log::error("basalt serve", "expert-mask: %s", err.c_str());
        return 1;
    }
    if (retained == g.n_expert) return 0;
    {
        const basalt::core::OnDevice on(0);
        if (cudaMalloc(&expert_mask_device, host.size()) != cudaSuccess ||
            cudaMemcpy(expert_mask_device, host.data(), host.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            basalt::log::error("basalt serve", "expert-mask: device upload failed");
            return 1;
        }
    }
    ver.set_expert_mask(expert_mask_device);
    sp.set_expert_mask(expert_mask_device);
    const long long per_expert = 3LL * g.n_embd * g.n_ff;
    basalt::log::info("basalt serve",
                      "expert mask %s: %d/%lld experts per layer, n_embd=%lld n_ff=%lld params_per_routed_expert=%lld",
                      o.expert_mask.c_str(), retained, (long long) g.n_expert, (long long) g.n_embd,
                      (long long) g.n_ff, per_expert);
    return 0;
}

}  // namespace basalt::models::qwen4exp::serve
