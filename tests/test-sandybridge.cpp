// SPDX-License-Identifier: MIT
// Offline numeric tests. Do not rely on assert: the deployment build is Release.
#include "ggml.h"
#include "ggml-quants.h"
#include "iqk/iqk_mul_mat.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {
using floats = std::vector<float>;
std::mt19937 rng(2667);

void require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}
void check(float got, double expected, const char * what, double tol = 2e-5) {
    if (!(std::abs(got-expected) <= tol*(1+std::abs(expected)))) {
        std::fprintf(stderr, "%s: got %.9g, expected %.12g\n", what, got, expected);
        std::exit(1);
    }
}
floats input(int n) {
    floats a(n);
    for (float & x : a) x = (int(rng()%2001)-1000)*0.001f;
    return a;
}
double dot(const float * a, const float * b, int n) {
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += double(a[i])*b[i];
    return sum;
}

void quant(ggml_type type, int n) {
    const bool k = type >= GGML_TYPE_Q2_K && type <= GGML_TYPE_Q6_K;
    const auto w = ggml_internal_get_type_traits(type);
    const auto act = k ? GGML_TYPE_Q8_K : GGML_TYPE_Q8_0;
    require(w.vec_dot_type == act, w.type_name);
    const auto a = ggml_internal_get_type_traits(act);
    const int rows = 11, ny = 5;
    const int sx = ggml_row_size(type, n), sy = ggml_row_size(act, n);
    std::vector<uint8_t> x(sx*rows), y(sy*ny, 0xaa);
    floats wx(n*rows), ay(n*ny);
    for (int i = 0; i < rows; ++i) {
        auto row = input(n);
        w.from_float_ref(row.data(), x.data()+i*sx, n);
        w.to_float(x.data()+i*sx, wx.data()+i*n, n);
    }
    for (int j = 0; j < ny; ++j) {
        auto row = input(n);
        if (j == 0) std::fill(row.begin(), row.end(), 0.f);
        if (j == 1) for (int l = 0; l < n; ++l) row[l] = l%2 ? 1 : -1;
        if (j == 2) row[23] = -14.f;
        a.from_float(row.data(), y.data()+j*sy, n);
        if (k) {
            const auto * p = reinterpret_cast<const block_q8_K *>(y.data()+j*sy);
            std::vector<block_q8_K> ref(n/QK_K);
            quantize_row_q8_K_ref(row.data(), ref.data(), n);
            for (int l = 0; l < n/QK_K; ++l) {
                require(p[l].d == ref[l].d && !std::memcmp(p[l].qs, ref[l].qs, QK_K), "Q8_K scale or quants");
                int total = 0;
                for (int b = 0; b < 16; ++b) {
                    const auto * q = p[l].qs + b*16;
                    int sum = std::accumulate(q, q+16, 0);
                    require(p[l].bsums[b] == sum, "Q8_K subsum");
                    total += sum;
                }
                check(p[l].sum, total*p[l].d, "Q8_K total");
            }
            dequantize_row_q8_K(p, ay.data()+j*n, n);
        } else a.to_float(y.data()+j*sy, ay.data()+j*n, n);
    }
    constexpr int stride = rows+3;
    floats out(stride*ny, -12345.f);
    for (int t = 0; t < 3; ++t) {
        require(iqk_mul_mat(rows, ny, n, type, x.data(), sx, act, y.data(), sy, out.data(), stride, t, 3), "matmul dispatch");
    }
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < rows; ++i) {
            check(out[j*stride+i], dot(wx.data()+i*n, ay.data()+j*n, n), w.type_name, 5.e-5);
        }
        require(out[j*stride+rows] == -12345.f, "matmul stride");
    }
    // Non-monotonic token order, broadcast and multiple selected experts.
    const int ids[][2] = {{2,3},{0,1},{1,4},{2,0},{1,2}};
    floats result(3*stride*ny, -12345.f);
    for (int t = 0; t < 4; ++t) {
        require(iqk_mul_mat_moe(rows, ny, n, 1, type, x.data(), sx, act, y.data(), sy, result.data(),
            4*stride, 12*stride, ids, t, 4), "routed matmul");
    }
    for (auto & id : ids) {
        for (int i = 0; i < rows; ++i) check(result[(id[0]+3*id[1])*stride+i], out[id[1]*stride+i], "MoE");
    }
    floats up = input(rows), gate = input(rows);
    for (int t = 0; t < 3; ++t) {
        require(iqk_moe_fused_up_gate(rows-1, ny, n, 1, GGML_UNARY_OP_SILU, type, x.data(), x.data()+sx, sx,
            act, y.data(), sy, (const char *)up.data(), (const char *)gate.data(), result.data(),
            4*stride, 12*stride, ids, 0, 0, 0, t, 3, nullptr, nullptr), "fused MoE");
    }
    for (auto & id : ids) {
        for (int i = 0; i < rows-1; ++i) {
            const double u = out[id[1]*stride+i]+up[i], g = out[id[1]*stride+i+1]+gate[i];
            check(result[(id[0]+3*id[1])*stride+i], u*g/(1+std::exp(-g)), "gate reference");
        }
    }
}

void delta(int d, int repeat) {
    const int heads = 4, ratio = 2, seqs = 2, tokens = 3;
    const int seqsize = heads*tokens, step = seqs*heads*d*d;
    const int v2 = d+3, v1 = v2*heads, v3 = v1*tokens;
    auto q = input(seqs*seqsize*d/ratio), k = input(q.size()), v = input(v3*seqs);
    for (auto * a : {&q, &k}) for (auto & x : *a) x *= 0.1f;
    auto g = input(seqsize*seqs), b = input(g.size()), initial = input(step);
    floats out(g.size()*d), state(step), saved(step*(tokens-1));
    floats ref(initial), z(d);
    for (int t = 0; t < 3; ++t) {
        require(iqk_fused_delta_net(d, heads, ratio, repeat, tokens, seqs, v1, v2, v3,
            q.data(), k.data(), v.data(), g.data(), b.data(), initial.data(), out.data(),
            state.data(), saved.data(), step, t, 3), "DeltaNet dispatch");
    }
    for (int t = 0; t < tokens; ++t) {
        for (int s = 0; s < seqs; ++s) for (int h = 0; h < heads; ++h) {
            const int kh = repeat ? h%2 : h/2;
            const int idx = (s*tokens+t)*heads+h;
            const auto * key = k.data()+((s*2+kh)*tokens+t)*d;
            const auto * query = q.data()+((s*2+kh)*tokens+t)*d;
            auto * mem = ref.data()+(s*heads+h)*d*d;
            for (int i = 0; i < d*d; ++i) mem[i] *= std::exp(g[idx]);
            for (int r = 0; r < d; ++r) {
                double projected = 0;
                for (int c = 0; c < d; ++c) projected += mem[c*d+r]*key[c];
                z[r] = (v[s*v3+t*v1+h*v2+r]-projected)/(1+std::exp(-b[idx]));
            }
            for (int r = 0; r < d; ++r) {
                double projected = 0;
                for (int c = 0; c < d; ++c) {
                    mem[c*d+r] += key[c]*z[r];
                    projected += mem[c*d+r]*query[c];
                }
                check(out[idx*d+r], projected/std::sqrt(double(d)), "DeltaNet output");
            }
        }
        auto * got = t+1 == tokens ? state.data() : saved.data()+t*step;
        for (int i = 0; i < step; ++i) check(got[i], ref[i], "DeltaNet state");
    }
}

void graph(ggml_context * ctx) {
    auto * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 19);
    auto * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 19);
    auto * sig = ggml_sigmoid(ctx, a);
    auto * mul = ggml_fused_mul_unary(ctx, a, b, GGML_UNARY_OP_SIGMOID);
    auto * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, sig);
    ggml_build_forward_expand(gf, mul);
    for (int i = 0; i < 19; ++i) {
        ((float *)a->data)[i] = i-9;
        ((float *)b->data)[i] = 0.5f*i;
    }
    require(ggml_graph_compute_with_ctx(ctx, gf, 3) == GGML_STATUS_SUCCESS, "graph");
    for (int i = 0; i < 19; ++i) {
        const double ref = 1/(1+std::exp(9.-i));
        check(((float *)sig->data)[i], ref, "sigmoid");
        check(((float *)mul->data)[i], ref*(0.5*i), "sigmoid multiply");
    }
}
} // namespace

int main() {
    auto * ctx = ggml_init({16u << 20, nullptr, false});
    require(ctx && ggml_cpu_has_avx() && !ggml_cpu_has_avx2() && !ggml_cpu_has_f16c() &&
            !ggml_cpu_has_fma() && !ggml_cpu_has_avx512(), "Sandy Bridge feature flags");
    for (auto type : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
                      GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        for (int n : {256, 768, 2048}) quant(type, n);
        std::printf("%s: dense, routed and fused passed\n", ggml_type_name(type));
    }
    for (int d : {64, 128}) for (int repeat : {0, 1}) delta(d, repeat);
    graph(ctx);
    ggml_free(ctx);
    std::puts("DeltaNet and sigmoid passed");
}
