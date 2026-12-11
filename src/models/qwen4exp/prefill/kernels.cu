// src/models/qwen4exp/prefill/kernels.cu - see include/basalt/models/qwen4exp/prefill/kernels.hpp.
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/models/qwen4exp/kernels/router_top10.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/prefill/i8_rows.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"
#include "basalt/prefill/i8_rows.cuh"
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "basalt/prefill/moe_fp4.hpp"

#include "basalt/models/qwen4exp/shape.hpp"

namespace basalt::prefill {
using models::qwen4exp::kFlash;
using models::qwen4exp::kMoe;
using models::qwen4exp::kMoeShape;
using models::qwen4exp::kA3b;
using models::qwen4exp::kA3bShape;
using models::qwen4exp::kShapeCount;
using models::qwen4exp::shape_index;
static_assert(kShapeCount == 3, "each shape has its own copy of this file's code below and a case in each entry point");

// the kernels, once for each shape: Flash-Next's copy is the code it always had, the others have their own widths
#define Q4_NS prefill_flash
#define Q4_SHAPE kFlash
#include "kernels_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS prefill_moe
#define Q4_SHAPE kMoe
#include "kernels_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS prefill_a3b
#define Q4_SHAPE kA3b
#include "kernels_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

// the entry points, to the active shape's copy
void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size, uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, void* stream, const basalt::kernels::KvHostPools* host, const basalt::kernels::KvHostPools* stage) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage); break;
        case kA3bShape: prefill_a3b::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage); break;
        default: prefill_flash::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage);
    }
}
void kv_append(const uint16_t* K, const uint16_t* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size, uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, void* stream, const basalt::kernels::KvHostPools* host, const basalt::kernels::KvHostPools* stage) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage); break;
        case kA3bShape: prefill_a3b::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage); break;
        default: prefill_flash::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage);
    }
}
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::to_f16(x, y, n, stream); break;
        case kA3bShape: prefill_a3b::to_f16(x, y, n, stream); break;
        default: prefill_flash::to_f16(x, y, n, stream);
    }
}
void round_f16(const float* x, float* y, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::round_f16(x, y, n, stream); break;
        case kA3bShape: prefill_a3b::round_f16(x, y, n, stream); break;
        default: prefill_flash::round_f16(x, y, n, stream);
    }
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::to_bf16(x, y, n, stream, ylo); break;
        case kA3bShape: prefill_a3b::to_bf16(x, y, n, stream, ylo); break;
        default: prefill_flash::to_bf16(x, y, n, stream, ylo);
    }
}
void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_norm(R, w_norm, eps, xn, xn16, T, stream, xn16_lo); break;
        case kA3bShape: prefill_a3b::gr_norm(R, w_norm, eps, xn, xn16, T, stream, xn16_lo); break;
        default: prefill_flash::gr_norm(R, w_norm, eps, xn, xn16, T, stream, xn16_lo);
    }
}
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_norm_rs(R, w_norm, eps, rs, xn16, T, stream, xn16_lo); break;
        case kA3bShape: prefill_a3b::gr_norm_rs(R, w_norm, eps, rs, xn16, T, stream, xn16_lo); break;
        default: prefill_flash::gr_norm_rs(R, w_norm, eps, rs, xn16, T, stream, xn16_lo);
    }
}
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); break;
        case kA3bShape: prefill_a3b::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); break;
        default: prefill_flash::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    }
}
bool gr_up_mix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    switch (shape_index()) {
        case kMoeShape: return prefill_moe::gr_up_mix(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
        case kA3bShape: return prefill_a3b::gr_up_mix(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
        default: return prefill_flash::gr_up_mix(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    }
}
void gr_up_mix_q(const float* lo, int8_t* lq, float* ls, const int8_t* wq, const float* ws, const uint16_t* R, const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_up_mix_q(lo, lq, ls, wq, ws, R, rs, w_norm, mixed, mixed16, mixed_h, T, stream); break;
        case kA3bShape: prefill_a3b::gr_up_mix_q(lo, lq, ls, wq, ws, R, rs, w_norm, mixed, mixed16, mixed_h, T, stream); break;
        default: prefill_flash::gr_up_mix_q(lo, lq, ls, wq, ws, R, rs, w_norm, mixed, mixed16, mixed_h, T, stream);
    }
}
void hc_read(uint16_t* R, const uint16_t* bo, float* inj, const float* w_norm, const uint16_t* w_inj, float eps, float* rs, uint16_t* xn16, int8_t* xq, float* xs, int64_t T, void* stream, const HcCombine* cb) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::hc_read(R, bo, inj, w_norm, w_inj, eps, rs, xn16, xq, xs, T, stream, cb); break;
        case kA3bShape: prefill_a3b::hc_read(R, bo, inj, w_norm, w_inj, eps, rs, xn16, xq, xs, T, stream, cb); break;
        default: prefill_flash::hc_read(R, bo, inj, w_norm, w_inj, eps, rs, xn16, xq, xs, T, stream, cb);
    }
}
// the FP8 forms: the 2048-wide shape's (its packs' hc_fp8 section)
void gr_up_mix_f8(const float* lo, uint8_t* lq, float* ls, const uint8_t* wq, const uint16_t* ws, const uint16_t* R, const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    prefill_a3b::gr_up_mix_f8(lo, lq, ls, wq, ws, R, rs, w_norm, mixed, mixed16, mixed_h, T, stream);
}
void hc_read_f8(uint16_t* R, const uint16_t* bo, float* inj, const float* w_norm, const uint16_t* w_inj, float eps, float* rs, uint8_t* xq, float* xs, int64_t T, void* stream, const HcCombine* cb) {
    prefill_a3b::hc_read_f8(R, bo, inj, w_norm, w_inj, eps, rs, xq, xs, T, stream, cb);
}
void r_widen(uint16_t* R, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::r_widen(R, n, stream); break;
        case kA3bShape: prefill_a3b::r_widen(R, n, stream); break;
        default: prefill_flash::r_widen(R, n, stream);
    }
}
void r_narrow(uint16_t* R, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::r_narrow(R, n, stream); break;
        case kA3bShape: prefill_a3b::r_narrow(R, n, stream); break;
        default: prefill_flash::r_narrow(R, n, stream);
    }
}
void gr_mix_r(const uint16_t* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); break;
        case kA3bShape: prefill_a3b::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); break;
        default: prefill_flash::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    }
}
bool gr_up_mix(const uint16_t* lo16, const uint16_t* w_up, const uint16_t* R, const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    switch (shape_index()) {
        case kMoeShape: return prefill_moe::gr_up_mix(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
        case kA3bShape: return prefill_a3b::gr_up_mix(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
        default: return prefill_flash::gr_up_mix(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    }
}
namespace {
__global__ void h_to_f_kernel(const uint16_t* __restrict__ x, float* __restrict__ y, int64_t n) {
    const int64_t i = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i + 8 <= n) {
        const uint4 u = *reinterpret_cast<const uint4*>(x + i);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
        float f[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w[q]));
            f[2 * q] = v.x; f[2 * q + 1] = v.y;
        }
        *reinterpret_cast<float4*>(y + i) = make_float4(f[0], f[1], f[2], f[3]);
        *reinterpret_cast<float4*>(y + i + 4) = make_float4(f[4], f[5], f[6], f[7]);
    } else {
        for (int64_t j = i; j < n; ++j) y[j] = __half2float(__ushort_as_half(x[j]));
    }
}
}  // namespace
void h_to_f(const uint16_t* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    h_to_f_kernel<<<(unsigned) ((n + 8 * 256 - 1) / (8 * 256)), 256, 0, (cudaStream_t) stream>>>(x, y, n);
}
void warm_prompt_kernels() {

    cudaFuncAttributes a;
    (void) cudaFuncGetAttributes(&a, prefill_a3b::gr_broadcast_kernel);   // this file's kernels, every shape's copy
    (void) cudaGetLastError();
    basalt::kernels::gdn_prompt_warm();
    basalt::kernels::native_qsa_indexer_warm();
    basalt::kernels::qsa_prompt_union_warm();
    fp4::warm();
}
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_silu(lo, lo16, T, stream, lo16_lo); break;
        case kA3bShape: prefill_a3b::gr_silu(lo, lo16, T, stream, lo16_lo); break;
        default: prefill_flash::gr_silu(lo, lo16, T, stream, lo16_lo);
    }
}
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_mix(xn, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); break;
        case kA3bShape: prefill_a3b::gr_mix(xn, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); break;
        default: prefill_flash::gr_mix(xn, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    }
}
void gr_write(uint16_t* R, const uint16_t* bo, const float* inj, int64_t T, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_write(R, bo, inj, T, stream); break;
        case kA3bShape: prefill_a3b::gr_write(R, bo, inj, T, stream); break;
        default: prefill_flash::gr_write(R, bo, inj, T, stream);
    }
}
void gr_broadcast(const float* e, uint16_t* R, int64_t T, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_broadcast(e, R, T, stream); break;
        case kA3bShape: prefill_a3b::gr_broadcast(e, R, T, stream); break;
        default: prefill_flash::gr_broadcast(e, R, T, stream);
    }
}
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, int64_t k, void* stream, bool norm) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::route(logits, ids, weights, T, n_expert, k, stream, norm); break;
        case kA3bShape: prefill_a3b::route(logits, ids, weights, T, n_expert, k, stream, norm); break;
        default: prefill_flash::route(logits, ids, weights, T, n_expert, k, stream, norm);
    }
}
namespace {
__global__ void route_stats_add_kernel(const int32_t* __restrict__ ids, const float* __restrict__ weights,
                                       int64_t n, unsigned long long* __restrict__ counts,
                                       double* __restrict__ wsums, int n_expert) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int32_t e = ids[i];
    if (e >= 0 && e < n_expert) {
        atomicAdd(counts + e, 1ULL);
        atomicAdd(wsums + e, (double) weights[i]);
    }
}

__global__ void route_stats_add_window_kernel(const int32_t* __restrict__ win_ids, const float* __restrict__ win_w,
                                              int n_layers, int max_t, int k, int row_begin, int row_end,
                                              unsigned long long* __restrict__ counts, double* __restrict__ wsums,
                                              int n_expert) {
    const int n_rows = row_end - row_begin;
    const int64_t total = (int64_t) n_layers * n_rows * k;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int j = (int) (idx % k);
    const int64_t tmp = idx / k;
    const int r = (int) (tmp % n_rows);
    const int l = (int) (tmp / n_rows);
    const int t = row_begin + r;
    const int64_t off = ((int64_t) l * max_t + t) * k + j;
    const int32_t e = win_ids[off];
    if (e >= 0 && e < n_expert) {
        const int64_t out_off = (int64_t) l * n_expert + e;
        atomicAdd(counts + out_off, 1ULL);
        atomicAdd(wsums + out_off, (double) win_w[off]);
    }
}
}  // namespace

void route_stats_add(const int32_t* ids, const float* weights, int64_t n, uint64_t* counts, double* wsums,
                     int n_expert, void* stream) {
    if (n <= 0 || !ids || !weights || !counts || !wsums || n_expert <= 0) return;
    static_assert(sizeof(uint64_t) == sizeof(unsigned long long));
    route_stats_add_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        ids, weights, n, reinterpret_cast<unsigned long long*>(counts), wsums, n_expert);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
        basalt::log::error("basalt prefill", "route_stats_add: %s", cudaGetErrorString(status));
        std::exit(1);
    }
}

void route_stats_add_window(const int32_t* win_ids, const float* win_w, int n_layers, int max_t, int k,
                            int row_begin, int row_end, uint64_t* counts, double* wsums, int n_expert,
                            void* stream) {
    const int n_rows = row_end - row_begin;
    if (n_layers <= 0 || n_rows <= 0 || k <= 0 || !win_ids || !win_w || !counts || !wsums || n_expert <= 0) return;
    static_assert(sizeof(uint64_t) == sizeof(unsigned long long));
    const int64_t total = (int64_t) n_layers * n_rows * k;
    route_stats_add_window_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        win_ids, win_w, n_layers, max_t, k, row_begin, row_end,
        reinterpret_cast<unsigned long long*>(counts), wsums, n_expert);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
        basalt::log::error("basalt prefill", "route_stats_add_window: %s", cudaGetErrorString(status));
        std::exit(1);
    }
}

namespace {

__device__ float refill_warp_sum(float v) {
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

__device__ float refill_warp_max(float v) {
    for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    return v;
}

template <int REG, int TOPK>
__global__ void route_refill_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                    float* __restrict__ wout, float* __restrict__ refill_w, int64_t T) {
    constexpr int STRIDE = TOPK + 1;
    const int64_t t = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const float* lg = logits + t * (REG * 32);
    float v[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) v[i] = lg[lane + i * 32];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) mx = fmaxf(mx, v[i]);
    mx = refill_warp_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] = expf(v[i] - mx); sum += v[i]; }
    const float rcp = 1.0f / refill_warp_sum(sum);
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] *= rcp; if (isnan(v[i])) v[i] = -FLT_MAX; }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < TOPK; ++rank) {
        float best = v[0];
        int ex = lane;
#pragma unroll
        for (int i = 1; i < REG; ++i) if (v[i] > best) { best = v[i]; ex = lane + i * 32; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m);
            const int oi = __shfl_xor_sync(0xffffffffu, ex, m);
            if (ob > best || (ob == best && oi < ex)) { best = ob; ex = oi; }
        }
        if ((ex & 31) == lane) { v[ex / 32] = -INFINITY; selected_sum += best; }
        if (lane == 0) ids[t * STRIDE + rank] = ex;
        if (rank == lane) selected = best;
    }
    float r_best = v[0];
    int r_ex = lane;
#pragma unroll
    for (int i = 1; i < REG; ++i) if (v[i] > r_best) { r_best = v[i]; r_ex = lane + i * 32; }
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, r_best, m);
        const int oi = __shfl_xor_sync(0xffffffffu, r_ex, m);
        if (ob > r_best || (ob == r_best && oi < r_ex)) { r_best = ob; r_ex = oi; }
    }
    selected_sum = fmaxf(refill_warp_sum(selected_sum), 6.103515625e-5f);
    if (lane < TOPK) wout[t * STRIDE + lane] = selected / selected_sum;
    if (lane == 0) {
        ids[t * STRIDE + TOPK] = r_ex;
        wout[t * STRIDE + TOPK] = 0.0f;
        if (refill_w != nullptr) refill_w[t] = r_best / selected_sum;
    }
}

__global__ void razor_refill_stats_add_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                              const int32_t* __restrict__ ids, const float* __restrict__ weights,
                                              const float* __restrict__ refill_w, int64_t T, int N, int K,
                                              int k_stride, int n_expert, unsigned long long* __restrict__ counts,
                                              double* __restrict__ wsums, double* __restrict__ sqsums) {
    const int64_t t = (int64_t) blockIdx.x;
    if (t >= T) return;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ int32_t sh_slot[11];
    __shared__ int32_t sh_id[11];
    __shared__ double sh_w[10];
    __shared__ double sh_wr;
    __shared__ double sh_warp[8][10];

    if (tid <= K) {
        sh_slot[tid] = slot[t * k_stride + tid];
        sh_id[tid] = ids[t * k_stride + tid];
    }
    if (tid < K) sh_w[tid] = (double) weights[t * k_stride + tid];
    if (tid == 0) sh_wr = (double) refill_w[t];
    __syncthreads();

    double acc[10];
    for (int k = 0; k < K; ++k) acc[k] = 0.0;
    for (int d = tid; d < N; d += 256) {
        double f[10];
        double c = 0.0;
        for (int k = 0; k < K; ++k) {
            const double fk = (double) Dm[(int64_t) sh_slot[k] * N + d];
            f[k] = fk;
            c += sh_w[k] * fk;
        }
        const double fr = (double) Dm[(int64_t) sh_slot[K] * N + d];
        const double wr_rr = sh_wr * (fr - c);
        for (int k = 0; k < K; ++k) {
            const double diff = sh_w[k] * (f[k] - c) - wr_rr;
            acc[k] += diff * diff;
        }
    }
    for (int k = 0; k < K; ++k) {
        double v = acc[k];
#pragma unroll
        for (int m = 16; m; m >>= 1) v += __shfl_down_sync(0xffffffffu, v, m);
        if (lane == 0) sh_warp[warp][k] = v;
    }
    __syncthreads();

    if (tid < K) {
        double sum_sq = 0.0;
        for (int w = 0; w < 8; ++w) sum_sq += sh_warp[w][tid];
        const double denom = 1.0 - sh_w[tid] + sh_wr;
        const double delta_sq = denom > 1e-12 ? (sum_sq / (denom * denom)) : 0.0;
        const int e = sh_id[tid];
        if (e >= 0 && e < n_expert) {
            atomicAdd(counts + e, 1ULL);
            atomicAdd(wsums + e, sh_w[tid]);
            atomicAdd(sqsums + e, delta_sq);
        }
    }
}

}  // namespace

void route_refill(const float* logits, int32_t* ids, float* weights, float* refill_w, int64_t T, int64_t n_expert, int K,
                  void* stream) {
    if (n_expert == 256 && K == 8)
        route_refill_kernel<8, 8><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            logits, ids, weights, refill_w, T);
    else if (n_expert == 512 && K == 10)
        route_refill_kernel<16, 10><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            logits, ids, weights, refill_w, T);
    else if (n_expert == 256 && K == 10)
        route_refill_kernel<8, 10><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            logits, ids, weights, refill_w, T);
    else if (n_expert == 512 && K == 8)
        route_refill_kernel<16, 8><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            logits, ids, weights, refill_w, T);
    else {
        basalt::log::error("basalt", "prefill route_refill: unsupported n_expert=%lld K=%d",
                           (long long) n_expert, K);
        std::exit(1);
    }
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
        basalt::log::error("basalt prefill", "route_refill: %s", cudaGetErrorString(status));
        std::exit(1);
    }
}

void razor_refill_stats_add(const float* D, const int32_t* slot, const int32_t* ids, const float* weights,
                            const float* refill_w, int64_t T, int N, int K, int k_stride, int n_expert,
                            uint64_t* counts, double* wsums, double* sqsums, void* stream) {
    if (T <= 0 || N <= 0 || K <= 0 || K > 10 || k_stride != K + 1 || !D || !slot || !ids || !weights || !refill_w ||
        !counts || !wsums || !sqsums || n_expert <= 0)
        return;
    static_assert(sizeof(uint64_t) == sizeof(unsigned long long));
    razor_refill_stats_add_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        D, slot, ids, weights, refill_w, T, N, K, k_stride, n_expert,
        reinterpret_cast<unsigned long long*>(counts), wsums, sqsums);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
        basalt::log::error("basalt prefill", "razor_refill_stats_add: %s", cudaGetErrorString(status));
        std::exit(1);
    }
}

void route_count(const int32_t* ids, int64_t n, uint32_t* hist, int n_expert, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::route_count(ids, n, hist, n_expert, stream); break;
        case kA3bShape: prefill_a3b::route_count(ids, n, hist, n_expert, stream); break;
        default: prefill_flash::route_count(ids, n, hist, n_expert, stream);
    }
}
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::blob_dequant(blob, gu16, down16, stream); break;
        case kA3bShape: prefill_a3b::blob_dequant(blob, gu16, down16, stream); break;
        default: prefill_flash::blob_dequant(blob, gu16, down16, stream);
    }
}
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::blob_dequant_f16(blob, gu16, down16, stream); break;
        case kA3bShape: prefill_a3b::blob_dequant_f16(blob, gu16, down16, stream); break;
        default: prefill_flash::blob_dequant_f16(blob, gu16, down16, stream);
    }
}
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::swiglu_interleaved(gu, h16, n, stream); break;
        case kA3bShape: prefill_a3b::swiglu_interleaved(gu, h16, n, stream); break;
        default: prefill_flash::swiglu_interleaved(gu, h16, n, stream);
    }
}
void swiglu_pair_i8(const uint16_t* g, const uint16_t* u, void* plane, int64_t n, void* stream, int64_t width) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::swiglu_pair_i8(g, u, plane, n, stream, width); break;
        case kA3bShape: prefill_a3b::swiglu_pair_i8(g, u, plane, n, stream, width); break;
        default: prefill_flash::swiglu_pair_i8(g, u, plane, n, stream, width);
    }
}
void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::copy_f32_wide(dst, src, n, stream); break;
        case kA3bShape: prefill_a3b::copy_f32_wide(dst, src, n, stream); break;
        default: prefill_flash::copy_f32_wide(dst, src, n, stream);
    }
}
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::copy_i32(dst, src, n, stream); break;
        case kA3bShape: prefill_a3b::copy_i32(dst, src, n, stream); break;
        default: prefill_flash::copy_i32(dst, src, n, stream);
    }
}
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gather_rows16(x16, src, dst16, n, width, stream); break;
        case kA3bShape: prefill_a3b::gather_rows16(x16, src, dst16, n, width, stream); break;
        default: prefill_flash::gather_rows16(x16, src, dst16, n, width, stream);
    }
}
void moe_combine(const float* Dm, const int32_t* slot, const float* w, const uint16_t* shared, const float* sg, uint16_t* bo, int64_t T, int64_t k, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::moe_combine(Dm, slot, w, shared, sg, bo, T, k, stream); break;
        case kA3bShape: prefill_a3b::moe_combine(Dm, slot, w, shared, sg, bo, T, k, stream); break;
        default: prefill_flash::moe_combine(Dm, slot, w, shared, sg, bo, T, k, stream);
    }
}
void moe_combine16(const uint16_t* Dm, const int32_t* slot, const float* w, const uint16_t* shared, const float* sg, uint16_t* bo, int64_t T, int64_t k, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::moe_combine16(Dm, slot, w, shared, sg, bo, T, k, stream); break;
        case kA3bShape: prefill_a3b::moe_combine16(Dm, slot, w, shared, sg, bo, T, k, stream); break;
        default: prefill_flash::moe_combine16(Dm, slot, w, shared, sg, bo, T, k, stream);
    }
}
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::rms_rows(x, w, rows, cols, ld, eps, stream); break;
        case kA3bShape: prefill_a3b::rms_rows(x, w, rows, cols, ld, eps, stream); break;
        default: prefill_flash::rms_rows(x, w, rows, cols, ld, eps, stream);
    }
}
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0, const basalt::kernels::RopeScaling& scaling, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::rope(x, T, heads, dim, ld, pos0, scaling, stream); break;
        case kA3bShape: prefill_a3b::rope(x, T, heads, dim, ld, pos0, scaling, stream); break;
        default: prefill_flash::rope(x, T, heads, dim, ld, pos0, scaling, stream);
    }
}
void norm_rope(const float* src, int64_t s_ld, int64_t s_hs, float* dst, int64_t d_ld, int64_t d_hs, const float* w,
               int64_t T, int64_t heads, int64_t dim, float eps, int64_t pos0, const basalt::kernels::RopeScaling& scaling,
               void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::norm_rope(src, s_ld, s_hs, dst, d_ld, d_hs, w, T, heads, dim, eps, pos0, scaling, stream); break;
        case kA3bShape: prefill_a3b::norm_rope(src, s_ld, s_hs, dst, d_ld, d_hs, w, T, heads, dim, eps, pos0, scaling, stream); break;
        default: prefill_flash::norm_rope(src, s_ld, s_hs, dst, d_ld, d_hs, w, T, heads, dim, eps, pos0, scaling, stream);
    }
}
void norm_rope(const uint16_t* src, int64_t s_ld, int64_t s_hs, uint16_t* dst, int64_t d_ld, int64_t d_hs, const float* w,
               int64_t T, int64_t heads, int64_t dim, float eps, int64_t pos0, const basalt::kernels::RopeScaling& scaling,
               void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::norm_rope(src, s_ld, s_hs, dst, d_ld, d_hs, w, T, heads, dim, eps, pos0, scaling, stream); break;
        case kA3bShape: prefill_a3b::norm_rope(src, s_ld, s_hs, dst, d_ld, d_hs, w, T, heads, dim, eps, pos0, scaling, stream); break;
        default: prefill_flash::norm_rope(src, s_ld, s_hs, dst, d_ld, d_hs, w, T, heads, dim, eps, pos0, scaling, stream);
    }
}
void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::split_q(q_full, q, T, stream); break;
        case kA3bShape: prefill_a3b::split_q(q_full, q, T, stream); break;
        default: prefill_flash::split_q(q_full, q, T, stream);
    }
}
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gate_attn(attn, q_full, out16, T, stream); break;
        case kA3bShape: prefill_a3b::gate_attn(attn, q_full, out16, T, stream); break;
        default: prefill_flash::gate_attn(attn, q_full, out16, T, stream);
    }
}

}  // namespace basalt::prefill
