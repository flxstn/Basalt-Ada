#include "basalt/core/device_copy.hpp"
#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <vector>

namespace basalt::prefill {
using namespace detail;

void Prefill::set_expert_mask(const uint8_t* mask) { impl_->expert_mask = mask; }

bool Prefill::expert_stats_enable() {
    Impl& m = *impl_;
    if (m.g == nullptr) return false;
    {
        const core::OnDevice od(m.device);
        const int64_t total = m.g->n_layers * m.g->n_expert;
        if (m.stats_cnt == nullptr) {
            if (cudaMalloc((void**) &m.stats_cnt, (size_t) total * sizeof(uint64_t)) != cudaSuccess) {
                m.stats_cnt = nullptr;
                m.stats_on = false;
                return false;
            }
            m.owned.push_back(m.stats_cnt);
        }
        if (m.stats_wsum == nullptr) {
            if (cudaMalloc((void**) &m.stats_wsum, (size_t) total * sizeof(double)) != cudaSuccess) {
                m.stats_wsum = nullptr;
                m.stats_on = false;
                return false;
            }
            m.owned.push_back(m.stats_wsum);
        }
        cudaStreamSynchronize(m.cs);
        cudaMemset(m.stats_cnt, 0, (size_t) total * sizeof(uint64_t));
        cudaMemset(m.stats_wsum, 0, (size_t) total * sizeof(double));
        m.stats_n = total;
        m.stats_rows = 0;
        m.stats_on = true;
    }
    if (next_ != nullptr && !next_->expert_stats_enable()) return false;
    return true;
}

bool Prefill::expert_stats_read(std::vector<uint64_t>& counts, std::vector<double>& wsums, int64_t& rows) const {
    const Impl& m = *impl_;
    if (!m.stats_on || m.stats_cnt == nullptr || m.stats_wsum == nullptr) return false;
    {
        const core::OnDevice od(m.device);
        cudaStreamSynchronize(m.cs);
        std::vector<uint64_t> hc((size_t) m.stats_n);
        std::vector<double> hw((size_t) m.stats_n);
        if (basalt::core::device_copy(hc.data(), m.stats_cnt, (size_t) m.stats_n * sizeof(uint64_t),
                                      cudaMemcpyDeviceToHost) != cudaSuccess ||
            basalt::core::device_copy(hw.data(), m.stats_wsum, (size_t) m.stats_n * sizeof(double),
                                      cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        if (counts.size() != hc.size()) counts.assign(hc.size(), 0ULL);
        if (wsums.size() != hw.size()) wsums.assign(hw.size(), 0.0);
        for (size_t i = 0; i < hc.size(); ++i) {
            counts[i] += hc[i];
            wsums[i] += hw[i];
        }
        rows = std::max(rows, m.stats_rows);
    }
    if (next_ != nullptr && !next_->expert_stats_read(counts, wsums, rows)) return false;
    return true;
}

bool Prefill::razor_stats_enable() {
    Impl& m = *impl_;
    if (m.g == nullptr || !razor_refill_mode()) return false;
    {
        const core::OnDevice od(m.device);
        const int64_t total = m.g->n_layers * m.g->n_expert;
        auto alloc_buf = [&](auto*& ptr, size_t bytes) -> bool {
            if (ptr != nullptr) return true;
            if (cudaMalloc((void**) &ptr, bytes) != cudaSuccess) {
                ptr = nullptr;
                m.razor_on = false;
                return false;
            }
            m.owned.push_back(ptr);
            return true;
        };
        if (!alloc_buf(m.razor_cnt, (size_t) total * sizeof(uint64_t)) ||
            !alloc_buf(m.razor_wsum, (size_t) total * sizeof(double)) ||
            !alloc_buf(m.razor_sq, (size_t) total * sizeof(double)))
            return false;
        cudaStreamSynchronize(m.cs);
        cudaMemset(m.razor_cnt, 0, (size_t) total * sizeof(uint64_t));
        cudaMemset(m.razor_wsum, 0, (size_t) total * sizeof(double));
        cudaMemset(m.razor_sq, 0, (size_t) total * sizeof(double));
        m.razor_n = total;
        m.razor_rows = 0;
        m.razor_on = true;
    }
    if (next_ != nullptr && !next_->razor_stats_enable()) return false;
    return true;
}

bool Prefill::razor_stats_read(std::vector<uint64_t>& counts, std::vector<double>& wsums,
                               std::vector<double>& sqsums, int64_t& rows) const {
    const Impl& m = *impl_;
    if (!m.razor_on || m.razor_cnt == nullptr || m.razor_wsum == nullptr || m.razor_sq == nullptr) return false;
    {
        const core::OnDevice od(m.device);
        cudaStreamSynchronize(m.cs);
        std::vector<uint64_t> hc((size_t) m.razor_n);
        std::vector<double> hw((size_t) m.razor_n), hq((size_t) m.razor_n);
        if (basalt::core::device_copy(hc.data(), m.razor_cnt, (size_t) m.razor_n * sizeof(uint64_t),
                                      cudaMemcpyDeviceToHost) != cudaSuccess ||
            basalt::core::device_copy(hw.data(), m.razor_wsum, (size_t) m.razor_n * sizeof(double),
                                      cudaMemcpyDeviceToHost) != cudaSuccess ||
            basalt::core::device_copy(hq.data(), m.razor_sq, (size_t) m.razor_n * sizeof(double),
                                      cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        if (counts.size() != hc.size()) counts.assign(hc.size(), 0ULL);
        if (wsums.size() != hw.size()) wsums.assign(hw.size(), 0.0);
        if (sqsums.size() != hq.size()) sqsums.assign(hq.size(), 0.0);
        for (size_t i = 0; i < hc.size(); ++i) {
            counts[i] += hc[i];
            wsums[i] += hw[i];
            sqsums[i] += hq[i];
        }
        rows = std::max(rows, m.razor_rows);
    }
    if (next_ != nullptr && !next_->razor_stats_read(counts, wsums, sqsums, rows)) return false;
    return true;
}

void Prefill::set_ple_warm(const int64_t* tokens, int64_t run_pos0, int64_t from, int64_t to) {
    Impl& m = *impl_;
    if (m.warm.fut.valid()) m.warm.fut.wait();
    m.warm.pending = false;
    if (m.ss == nullptr || !m.ss->ple.ready() || m.ss->ple.table == nullptr || from < 2) return;
    const int64_t cap = (int64_t) (m.ss->ple.table->cache_rows() / (2 * basalt::kernels::PLE_N_HEADS));
    to = std::min(to, from + cap);
    if (to <= from) return;
    m.warm.tok.assign(tokens + from - 2, tokens + to);
    m.warm.run_pos0 = run_pos0;
    m.warm.to = to;
    m.warm.pending = true;
}

void Prefill::route_hist_reset() {
    Impl& m = *impl_;
    if (m.g == nullptr) return;
    {
        const core::OnDevice od(m.device);
        if (m.hist == nullptr) {
            m.hist_n = m.g->n_layers * m.g->n_expert;
            if (cudaMalloc((void**) &m.hist, (size_t) m.hist_n * 4) != cudaSuccess) { m.hist = nullptr; m.hist_on = false; }
            else m.owned.push_back(m.hist);
        }
        if (m.hist != nullptr) {
            cudaStreamSynchronize(m.cs);
            cudaMemset(m.hist, 0, (size_t) m.hist_n * 4);
        }
        m.hist_tokens = 0;
        m.hist_on = m.hist != nullptr;
    }
    if (next_ != nullptr) next_->route_hist_reset();
}

bool Prefill::route_hist_take(std::vector<uint32_t>& out, int64_t& tokens) {
    Impl& m = *impl_;
    if (!m.hist_on) return false;
    m.hist_on = false;
    {
        const core::OnDevice od(m.device);
        cudaStreamSynchronize(m.cs);
        std::vector<uint32_t> h((size_t) m.hist_n);
        if (basalt::core::device_copy(h.data(), m.hist, (size_t) m.hist_n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        if (out.size() != h.size()) out.assign(h.size(), 0u);
        for (size_t i = 0; i < h.size(); ++i) out[i] += h[i];
        tokens = std::max(tokens, m.hist_tokens);
    }
    if (next_ != nullptr) next_->route_hist_take(out, tokens);
    return true;
}

void Prefill::set_ple_warm(const int64_t* tokens, int64_t run_pos0, int64_t from, int64_t to) {
    Impl& m = *impl_;
    m.warm.stop.store(true, std::memory_order_release);
    if (m.warm.fut.valid()) m.warm.fut.wait();
    m.warm.stop.store(false, std::memory_order_relaxed);
    m.warm.pending = false;
    if (m.ss == nullptr || !m.ss->ple.ready() || m.ss->ple.table == nullptr || from < 2) return;
    const int64_t cap = (int64_t) (m.ss->ple.table->cache_rows() / (2 * basalt::kernels::PLE_N_HEADS));
    to = std::min(to, from + cap);
    if (to <= from) return;
    m.warm.tok.assign(tokens + from - 2, tokens + to);
    m.warm.run_pos0 = run_pos0;
    m.warm.to = to;
    m.warm.pending = true;
}

}  // namespace basalt::prefill
