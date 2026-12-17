// AVX1 CPU backend for the ik_llama.cpp matrix interface.
// Adapts the row mapping, routing and DeltaNet equations in iqk_mul_mat.cpp.
// Copyright (C) 2024 Iwan Kawrakow
// SPDX-License-Identifier: MIT

#include "iqk_mul_mat.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <numeric>

#if !defined(__AVX__) || defined(__AVX2__) || defined(__FMA__) || defined(__F16C__) || defined(__BMI__) || defined(__BMI2__) || defined(__AVX512F__)
#error Incorrect instruction set for the Sandy Bridge backend
#endif

namespace {
// The row kernels in ggml-quants.c consume ordinary, non-interleaved Q8
// rows. Never invoke an IQK-only vec_dot which can call back into iqk_mul_mat.
ggml_vec_dot_t select_dot(int a, int b) {
    switch (a) {
        case GGML_TYPE_F32:  case GGML_TYPE_F16:  case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: {
            const auto t = ggml_internal_get_type_traits(ggml_type(a));
            return t.vec_dot_type == b ? t.vec_dot : nullptr;
        }
        default: return nullptr;
    }
}

inline const char * bytes(const void * p) { return static_cast<const char *>(p); }

// Reuse a weight row over a small group of prompt tokens before advancing.
// Four 2048-element Q8_K inputs plus a K-quant row fit in a 32 KiB L1.
template<bool gated>
void tile(ggml_vec_dot_t dot, long lo, long hi, int n, const void * a, const void * gate,
          long sa, const char ** inputs, float ** outputs, int count,
          const float * ub = nullptr, const float * gb = nullptr, int op = 0,
          float limit = 0, float beta = 0, float linear = 0) {
    for (long x = lo; x < hi; ++x) {
        for (int j = 0; j < count; ++j) {
            float u;
            dot(n, &u, 0, bytes(a) + x*sa, 0, inputs[j], 0, 1);
            if constexpr (gated) {
                float g;
                dot(n, &g, 0, bytes(gate) + x*sa, 0, inputs[j], 0, 1);
                if (ub) u += ub[x];
                if (gb) g += gb[x];
                switch (op) {
                    case GGML_UNARY_OP_SILU: g /= 1.f + std::exp(-g); break;
                    case GGML_UNARY_OP_GELU: g *= 0.5f*(1.f + std::tanh(0.79788456f*g*(1.f+0.044715f*g*g))); break;
                    case GGML_UNARY_OP_RELU: g = std::max(0.f, g); break;
                    case GGML_UNARY_OP_SITU_GLU:
                        g = beta*std::tanh(g/beta)/(1.f + std::exp(-g));
                        if (linear > 0) u = linear*std::tanh(u/linear);
                        break;
                    case GGML_UNARY_OP_SWIGLU_OAI:
                        g = std::min(g, 7.f);
                        g /= 1.f + std::exp(-1.702f*g);
                        u = 1.f + std::clamp(u, -7.f, 7.f);
                        break;
                    default: GGML_ABORT("unsupported AVX1 gate operation %d", op);
                }
                if (op != GGML_UNARY_OP_SITU_GLU && limit > 1.e-6f) {
                    g = std::min(g, limit);
                    if (op != GGML_UNARY_OP_SWIGLU_OAI) u = std::clamp(u, -limit, limit);
                }
                u *= g;
            }
            outputs[j][x] = u;
        }
    }
}

template<bool gated>
bool rows(long nx, long ny, long n, int ne11, int ta, const void * a, const void * gate, long sa,
          int tb, const void * b, long sb, float * c, long nb1, long nb2,
          const void * mapping, int ith, int nth, const char * ub = nullptr, const char * gb = nullptr,
          int op = 0, float limit = 0, float beta = 0, float linear = 0) {
    const auto dot = select_dot(ta, tb);
    if (!dot || (gated && !gate)) return false;
    for (long base = 0; base < ny; base += 4) {
        const int count = std::min(4L, ny - base);
        const char * inputs[4];
        float * outputs[4];
        for (int j = 0; j < count; ++j) {
            long y = base+j;
            long off = y*nb1;
            if (mapping) {
                // ggml.c passes pairs {expert slot, token}. Read by value to
                // avoid aliasing its private mmid_row_mapping struct.
                int32_t id[2];
                std::memcpy(id, bytes(mapping) + y*sizeof(id), sizeof(id));
                off = id[0]*nb1 + id[1]*nb2;
                y = id[0]%ne11 + long(id[1])*ne11;
            }
            inputs[j] = bytes(b) + y*sb;
            outputs[j] = reinterpret_cast<float *>(reinterpret_cast<char *>(c) + off);
        }
        tile<gated>(dot, nx*ith/nth, nx*(ith+1)/nth, n, a, gate, sa, inputs, outputs, count,
                    reinterpret_cast<const float *>(ub), reinterpret_cast<const float *>(gb),
                    op, limit, beta, linear);
    }
    return true;
}
} // namespace

bool iqk_mul_mat(long nx, long ny, long n, int ta, const void * a, long sa,
        int tb, const void * b, long sb, float * c, long sc, int ith, int nth) {
    return rows<false>(nx, ny, n, 1, ta, a, nullptr, sa, tb, b, sb, c, sc*sizeof(float), 0, nullptr, ith, nth);
}

bool iqk_mul_mat_4d(long nx, long ny, long n, long a2, long a3, long b2, long b3,
        long sa2, long sa3, long sb2, long sb3, long sc2, long sc3,
        int ta, const void * a, long sa, int tb, const void * b, long sb,
        float * c, long sc, int ith, int nth, const iqk_exact_cols * exact) {
    if (exact || !select_dot(ta, tb)) return false;
    // GGML supplies input strides in bytes and output strides in floats.
    for (long z = 0; z < b3; ++z) {
        for (long h = 0; h < b2; ++h) {
            const char * wa = bytes(a) + z/(b3/a3)*sa3 + h/(b2/a2)*sa2;
            const char * in = bytes(b) + z*sb3 + h*sb2;
            if (!iqk_mul_mat(nx, ny, n, ta, wa, sa, tb, in, sb, c+z*sc3+h*sc2, sc, ith, nth)) return false;
        }
    }
    return true;
}

bool iqk_mul_mat_moe(long nx, long ny, long n, int ne11, int ta, const void * a, long sa,
        int tb, const void * b, long sb, float * c, long nb1, long nb2,
        const void * mapping, int ith, int nth) {
    return rows<false>(nx, ny, n, ne11, ta, a, nullptr, sa, tb, b, sb, c, nb1, nb2, mapping, ith, nth);
}

bool iqk_moe_fused_up_gate(long nx, long ny, long n, int ne11, int op,
        int ta, const void * up, const void * gate, long sa, int tb, const void * b, long sb,
        const char * ub, const char * gb, float * c, long nb1, long nb2, const void * mapping,
        float limit, float beta, float linear, int ith, int nth,
        const iqk_exact_cols * eu, const iqk_exact_cols * eg) {
    if (eu || eg) return false;
    return rows<true>(nx, ny, n, ne11, ta, up, gate, sa, tb, b, sb, c, nb1, nb2,
                      mapping, ith, nth, ub, gb, op, limit, beta, linear);
}

void iqk_topk_moe(int experts, int k, int nr, const float * logits, float * weights,
                  int32_t * ids, int ith, int nth) {
    for (int r = ith; r < nr; r += nth) {
        const float * x = logits + r*experts;
        int32_t * order = ids + r*experts;
        std::iota(order, order+experts, 0);
        std::partial_sort(order, order+k, order+experts, [x](int i, int j) {
            return x[i] == x[j] ? i < j : x[i] > x[j];
        });
        float sum = 0;
        for (int j = 0; j < experts; ++j) {
            const float p = std::exp(x[order[j]] - x[order[0]]);
            if (j < k) weights[r*k+j] = p;
            sum += p;
        }
        for (int j = 0; j < k; ++j) weights[r*k+j] /= sum;
    }
}

// The model builds the unfused indexer graph for this target.
bool iqk_indexer_topk(ggml_tensor *, void *, barrier_t, void *, int, int) { return false; }
size_t iqk_idx_topk_work_buffer_size(const ggml_tensor *, int) { return 0; }

// Q/K are already normalized by the graph. V can be a strided view, and
// g/beta are token-major. Process 16 independent state rows at a time to
// keep both projections in registers and access contiguous cache lines.
bool iqk_fused_delta_net(int d, int heads, int ratio, int repeat, int tokens, int seqs,
        size_t v1, size_t v2, size_t v3, const float * q, const float * k, const float * v,
        const float * g, const float * beta, const float * initial, float * out,
        float * state, float * saved, int step, int ith, int nth) {
    if (d != 64 && d != 128) return false;
    const float scale = 1.f/std::sqrt(float(d));
    for (int i = ith; i < seqs*heads; i += nth) {
        const int seq = i/heads, h = i%heads;
        const int kh = repeat ? h%(heads/ratio) : h/ratio;
        const size_t off = size_t(i)*d*d;
        float * s = state + off;
        if (state != initial) std::memcpy(s, initial + off, d*d*sizeof(float));
        for (int t = 0; t < tokens; ++t) {
            const size_t qi = ((size_t(seq)*heads/ratio + kh)*tokens + t)*d;
            const size_t gi = (size_t(seq)*tokens + t)*heads + h;
            const float * value = v + seq*v3 + h*v2 + t*v1;
            const float decay = std::exp(std::min(g[gi], 50.f));
            const __m256 decay8 = _mm256_set1_ps(decay);
            const __m256 beta8 = _mm256_set1_ps(1.f/(1.f + std::exp(-beta[gi])));
            float kq = 0;
            for (int col = 0; col < d; ++col) kq += k[qi+col]*q[qi+col];
            const __m256 score = _mm256_set1_ps(kq*scale);
            for (int r = 0; r < d; r += 16) {
                __m256 vk[2] = {}, vq[2] = {}, delta[2];
                for (int col = 0; col < d; ++col) {
                    const __m256 kc = _mm256_set1_ps(k[qi+col]);
                    const __m256 qc = _mm256_set1_ps(q[qi+col]);
                    for (int j = 0; j < 2; ++j) {
                        const __m256 a = _mm256_loadu_ps(s + col*d + r + j*8);
                        vk[j] = _mm256_add_ps(vk[j], _mm256_mul_ps(a, kc));
                        vq[j] = _mm256_add_ps(vq[j], _mm256_mul_ps(a, qc));
                    }
                }
                for (int j = 0; j < 2; ++j) {
                    const __m256 u = _mm256_loadu_ps(value + r + j*8);
                    delta[j] = _mm256_sub_ps(_mm256_mul_ps(u, beta8),
                                            _mm256_mul_ps(_mm256_mul_ps(vk[j], beta8), decay8));
                    const __m256 prior = _mm256_mul_ps(_mm256_mul_ps(vq[j], decay8), _mm256_set1_ps(scale));
                    _mm256_storeu_ps(out + gi*d + r + j*8, _mm256_add_ps(prior, _mm256_mul_ps(delta[j], score)));
                }
                for (int col = 0; col < d; ++col) {
                    const __m256 kc = _mm256_set1_ps(k[qi+col]);
                    for (int j = 0; j < 2; ++j) {
                        float * p = s + col*d + r + j*8;
                        __m256 a = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(p), decay8), _mm256_mul_ps(delta[j], kc));
                        a = _mm256_max_ps(_mm256_set1_ps(-1.e6f), a);
                        _mm256_storeu_ps(p, _mm256_min_ps(_mm256_set1_ps(1.e6f), a));
                    }
                }
            }
            if (saved && t+1 < tokens) std::memcpy(saved + size_t(t)*step + off, s, d*d*sizeof(float));
        }
    }
    return true;
}
