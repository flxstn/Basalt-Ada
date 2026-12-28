// src/models/qwen4exp/serve/expert_mask.cpp - load a static routed-expert mask.
#include "engine.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/razor_stats.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <string>
#include <vector>

namespace basalt::models::qwen4exp::serve {

int Engine::load_expert_mask() {
    if (o.expert_mask.empty()) return 0;
    if (n_stages > 1 || g.dense() || !stages.empty()) {
        basalt::log::error("basalt serve",
                           "expert-mask is implemented for one GPU and one verifier; layer split and pipelined windows are refused");
        return 1;
    }
    std::vector<uint8_t> host;
    int retained = 0;
    std::string err;
    if (!basalt::core::load_expert_mask_file(o.expert_mask, g.n_layers, g.n_expert, g.n_expert_used, host, retained, err)) {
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
