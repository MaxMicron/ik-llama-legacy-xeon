// SPDX-License-Identifier: MIT
// Offline numeric tests. Do not rely on assert: the deployment build is Release.
#include "ggml.h"
#include "ggml-quants.h"
#include "iqk/iqk_mul_mat.h"
#include "iqk/iqk_sandybridge.h"
#include "iqk/iqk_quantize.h"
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
    const bool affine = type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_1;
    const auto w = ggml_internal_get_type_traits(type);
    const auto act = !w.is_quantized ? type : k ? GGML_TYPE_Q8_K : affine ? GGML_TYPE_Q8_1 : GGML_TYPE_Q8_0;
    require(iqk_snb_weight_supported(type), "weight layout");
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
        } else if (affine) {
            auto p = reinterpret_cast<const block_q8_1 *>(y.data()+j*sy);
            for (int l = 0; l < n; ++l) {
                ay[j*n+l] = ggml_fp16_to_fp32(p[l/32].d) * p[l/32].qs[l%32];
            }
        } else a.to_float(y.data()+j*sy, ay.data()+j*n, n);
    }
    constexpr int stride = rows+3;
    floats out(stride*ny, -12345.f);
    for (int t = 0; t < 3; ++t) {
        require(iqk_mul_mat(rows, ny, n, type, x.data(), sx, act, y.data(), sy, out.data(), stride, t, 3), "matmul dispatch");
    }
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < rows; ++i) {
            double expected = dot(wx.data()+i*n, ay.data()+j*n, n);
            if (affine) {
                // The offset term uses Q8_1's separately rounded FP16 sum.
                const auto p = reinterpret_cast<const block_q8_1 *>(y.data()+j*sy);
                for (int b = 0; b < n/32; ++b) {
                    const auto row = x.data()+i*sx;
                    const auto m = type == GGML_TYPE_Q4_1 ? ((const block_q4_1 *)row)[b].m
                                                         : ((const block_q5_1 *)row)[b].m;
                    auto first = ay.data()+j*n+b*32;
                    expected += ggml_fp16_to_fp32(m) *
                            (ggml_fp16_to_fp32(p[b].s) - std::accumulate(first, first+32, 0.0));
                }
            }
            check(out[j*stride+i], expected, w.type_name, 5.e-5);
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

void short_blocks() {
    for (int n : {32, 64, 128, 224, 288, 480}) {
        const int tail = n%QK_K;
        const int full = n-tail;
        auto x = input(n);
        std::vector<uint8_t> bytes(ggml_row_size(GGML_TYPE_Q8_K, n));
        quantize_row_q8_K(x.data(), bytes.data(), n);
        float padded[QK_K] = {};
        std::copy(x.begin()+full, x.end(), padded);
        block_q8_K ref = {};
        quantize_row_q8_K_ref(padded, &ref, QK_K);
        auto p = bytes.data() + full/QK_K*sizeof(block_q8_K);
        require(!std::memcmp(p, &ref.d, 4), "tail scale");
        require(!std::memcmp(p+8, ref.qs, tail), "tail quants");
        require(!std::memcmp(p+8+tail, ref.bsums, tail/16*sizeof(int16_t)), "tail subsums");
        float sum;
        std::memcpy(&sum, p+4, sizeof(sum));
        check(sum, ref.d*std::accumulate(ref.qs, ref.qs+tail, 0), "tail sum");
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

// Exercise the real graph scheduler and its chunk counter, including
// the gate/up tensor layout and per-slot down projection of a sparse MoE.
void moe_graph(ggml_context * ctx) {
    const int n = 256, nx = 96, nt = 7, experts = 5, slots = 2;
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, slots, nt);
    auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, n, 2*nx, experts);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, 1, nt);
    auto * y = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, slots, nt);
    auto * down = ggml_mul_mat_id(ctx, w, y, ids);
    auto * fused = ggml_moe_up_gate(ctx, w, nullptr, x, ids, GGML_UNARY_OP_SILU);
    auto * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, down);
    ggml_build_forward_expand(gf, fused);
    auto a = input(n*nx*2*experts), b = input(n*nt), c = input(n*nt*slots);
    auto * table = static_cast<int32_t *>(ids->data);
    for (int i = 0; i < nt*slots; ++i) table[i] = (i*3+1)%experts;
    quantize_row_q4_K_ref(a.data(), (block_q4_K *)w->data, a.size());
    dequantize_row_q4_K((block_q4_K *)w->data, a.data(), a.size());
    std::memcpy(x->data, b.data(), ggml_nbytes(x));
    std::memcpy(y->data, c.data(), ggml_nbytes(y));
    for (auto * v : {&b, &c}) {
        std::vector<block_q8_K> tmp(v->size()/n);
        quantize_row_q8_K_ref(v->data(), tmp.data(), v->size());
        dequantize_row_q8_K(tmp.data(), v->data(), v->size());
    }
    for (int workers : {1, 4}) {
        require(ggml_graph_compute_with_ctx(ctx, gf, workers) == GGML_STATUS_SUCCESS, "expert graph");
        for (int i = 0; i < nt*slots; ++i) {
            const float * block = a.data()+table[i]*2*nx*n;
            for (int j = 0; j < 2*nx; ++j) {
                check(((float *)down->data)[i*2*nx+j], dot(block+j*n, c.data()+i*n, n), "expert slot", 5.e-5);
            }
            for (int j = 0; j < nx; ++j) {
                const auto * act = b.data()+i/slots*n;
                const double g = dot(block+j*n, act, n);
                const double u = dot(block+(j+nx)*n, act, n);
                check(((float *)fused->data)[i*nx+j], u*g/(1+std::exp(-g)), "merged up/gate", 1.e-4);
            }
        }
    }
    // Top-k uses the full softmax denominator, with the lower ID first on ties.
    float logits[] = {0, 2, 2, -1, 1, 0, 3, 4}, weights[4];
    int32_t order[8];
    for (int t = 0; t < 3; ++t) iqk_topk_moe(4, 2, 2, logits, weights, order, t, 3);
    require(order[0] == 1 && order[1] == 2 && order[4] == 3 && order[5] == 2, "expert order");
    check(weights[0], 1./(2+std::exp(-2.)+std::exp(-3.)), "routing probability");
    check(weights[2], 1./(1+std::exp(-1.)+std::exp(-3.)+std::exp(-4.)), "routing probability");
    std::puts("MoE graph and routing passed");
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

// Compare identical cached rows on the same core, independent of model I/O.
// Retain both medians. Ratios alone can obscure a slow or noisy run.
void benchmark() {
    constexpr int n = 2048, rows = 16, rounds = 9, iters = 16384;
    auto in = input(n*rows);
    std::vector<block_q4_K> x(n*rows/QK_K);
    std::vector<block_q8_K> y(n*rows/QK_K);
    quantize_row_q4_K_ref(in.data(), x.data(), n*rows);
    quantize_row_q8_K(in.data(), y.data(), n*rows);
    const auto q4 = ggml_internal_get_type_traits(GGML_TYPE_Q4_K).vec_dot;
    require(q4 == ggml_vec_dot_q4_K_snb, "run --bench on the optimized build");
    std::vector<block_q8_0> q8(n*rows/QK8_0);
    quantize_row_q8_0_ref(in.data(), q8.data(), n*rows);
    float sum = 0;
    auto timed = [&](auto op) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) op(i%rows);
        const auto end = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::nano>(end-start).count()/iters;
    };
    std::array<double, rounds> a, b, c, e, f0, f1;
    const auto vec8 = [&](ggml_vec_dot_t f, int i) {
        float s;
        f(n, &s, 0, q8.data()+i*(n/QK8_0), 0, q8.data(), 0, 1);
        sum += s;
    };
    const auto vec = [&](ggml_vec_dot_t f, int i) {
        float s;
        f(n, &s, 0, x.data()+i*(n/QK_K), 0, y.data()+i*(n/QK_K), 0, 1);
        sum += s;
    };
    for (int r = -1; r < rounds; ++r) {
        const int j = std::max(0, r);
        for (int t = 0; t < 2; ++t) {
            if ((r+t)%2 == 0) {
                a[j] = timed([&](int i) { iqk_quantize_row_q8_K(in.data()+i*n, y.data()+i*(n/QK_K), n); });
                c[j] = timed([&](int i) { vec(ggml_vec_dot_q4_K_q8_K, i); });
                f0[j] = timed([&](int i) { vec8(ggml_vec_dot_q8_0_q8_0, i); });
            } else {
                b[j] = timed([&](int i) { quantize_row_q8_K(in.data()+i*n, y.data()+i*(n/QK_K), n); });
                e[j] = timed([&](int i) { vec(q4, i); });
                f1[j] = timed([&](int i) { vec8(ggml_vec_dot_q8_0_snb, i); });
            }
        }
    }
    for (auto * set : {&a, &b, &c, &e, &f0, &f1}) std::sort(set->begin(), set->end());
    const int m = rounds/2;
    std::printf("single-thread, %d values, %d rows, median of %d x %d calls, checksum %g\n", n, rows, rounds, iters, sum);
    std::printf("Q8_K quant ns/row: scalar %.2f, AVX1 %.2f, ratio %.3f\n", a[m], b[m], a[m]/b[m]);
    std::printf("Q4_K x Q8_K ns/row: original AVX %.2f, AVX1 %.2f, ratio %.3f\n", c[m], e[m], c[m]/e[m]);
    std::printf("Q8_0 x Q8_0 ns/row: original AVX %.2f, AVX1 %.2f, ratio %.3f\n", f0[m], f1[m], f0[m]/f1[m]);
}
} // namespace

int main(int argc, char ** argv) {
    auto * ctx = ggml_init({16u << 20, nullptr, false});
    require(ctx && ggml_cpu_has_avx() && !ggml_cpu_has_avx2() && !ggml_cpu_has_f16c() &&
            !ggml_cpu_has_fma() && !ggml_cpu_has_avx512(), "Sandy Bridge feature flags");
    require(!iqk_snb_weight_supported(GGML_TYPE_IQ4_KT) &&
            !iqk_snb_weight_supported(GGML_TYPE_Q4_K_R4), "unsupported weight layout");
    short_blocks();
    require(ggml_snb_loader_cpu(0) == -1 && ggml_snb_loader_cpu(2) == -1, "no NUMA policy");
    for (auto type : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
                      GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_F16,
                      GGML_TYPE_BF16, GGML_TYPE_IQ4_NL, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1}) {
        for (int n : {256, 768, 2048}) quant(type, n);
        if (type == GGML_TYPE_IQ4_NL) quant(type, 128);
        if (type == GGML_TYPE_Q8_0) quant(type, 96);
        if (type == GGML_TYPE_BF16) quant(type, 8192);
        std::printf("%s: dense, routed and fused passed\n", ggml_type_name(type));
    }
    for (int d : {64, 128}) for (int repeat : {0, 1}) delta(d, repeat);
    graph(ctx);
    moe_graph(ctx);
    if (argc == 2 && !std::strcmp(argv[1], "--bench")) benchmark();
    ggml_free(ctx);
    std::puts("DeltaNet and sigmoid passed");
}
