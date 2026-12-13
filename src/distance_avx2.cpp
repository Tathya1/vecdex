// AVX2 + FMA kernels. Built with -mavx2 -mfma; only reached when CPUID reports both.
#include <immintrin.h>

#include <cstdint>

#include "distance_impl.hpp"

namespace vecdex::detail {
namespace {

inline float hsum(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

}  // namespace

// Two independent accumulators hide the FMA latency (4 cycles, 2 per cycle on most cores).
float l2_avx2(const float* a, const float* b, std::size_t dim) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    }
    if (i + 8 <= dim) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        acc0 = _mm256_fmadd_ps(d, d, acc0);
        i += 8;
    }
    float sum = hsum(_mm256_add_ps(acc0, acc1));
    for (; i < dim; ++i) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

float dot_avx2(const float* a, const float* b, std::size_t dim) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    if (i + 8 <= dim) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        i += 8;
    }
    float sum = hsum(_mm256_add_ps(acc0, acc1));
    for (; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}

}  // namespace vecdex::detail

// ---- asymmetric float-query vs uint8-code kernels (quantizer.hpp) ----

namespace vecdex::detail {
namespace {

inline __m256 load8_u8(const std::uint8_t* p) noexcept {
    // 8 bytes -> 8 int32 -> 8 float
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
}

inline float hsum8(__m256 v) noexcept {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
    return _mm_cvtss_f32(lo);
}

}  // namespace

float l2_u8_avx2(const float* qprime, const float* scale, const std::uint8_t* code, std::size_t dim) noexcept {
    __m256 acc = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        // diff = q' - scale * c
        __m256 d = _mm256_fnmadd_ps(_mm256_loadu_ps(scale + i), load8_u8(code + i), _mm256_loadu_ps(qprime + i));
        acc = _mm256_fmadd_ps(d, d, acc);
    }
    float sum = hsum8(acc);
    for (; i < dim; ++i) {
        const float d = qprime[i] - scale[i] * static_cast<float>(code[i]);
        sum += d * d;
    }
    return sum;
}

float dot_u8_avx2(const float* w, const std::uint8_t* code, std::size_t dim) noexcept {
    __m256 acc = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= dim; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), load8_u8(code + i), acc);
    float sum = hsum8(acc);
    for (; i < dim; ++i) sum += w[i] * static_cast<float>(code[i]);
    return sum;
}

}  // namespace vecdex::detail
