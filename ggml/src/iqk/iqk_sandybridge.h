// SPDX-License-Identifier: MIT
#pragma once
#include "ggml.h"

#ifdef __cplusplus
extern "C"
#endif
GGML_API int ggml_snb_loader_cpu(int node);

// Only advertise layouts with an ordinary row dot. Some other vec_dot
// pointers are IQK trampolines that cannot run on AVX1.
static inline bool iqk_snb_weight_supported(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  case GGML_TYPE_F16:  case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0: case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: return true;
        default: return false;
    }
}
