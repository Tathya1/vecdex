// AVX-512F kernels. Built with -mavx512f; only reached when CPUID reports AVX-512F.
// The tail uses a masked load, so there is no scalar remainder loop.
#include <immintrin.h>

#include "distance_impl.hpp"

namespace vecdex::detail {

float l2_avx512(const float* a, const float* b, std::size_t dim) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);
    }
    for (; i < dim; i += 16) {
        const std::size_t left = dim - i;
        const __mmask16 m = left >= 16 ? __mmask16(0xFFFF) : __mmask16((1u << left) - 1u);
        __m512 d = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i));
        acc0 = _mm512_fmadd_ps(d, d, acc0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

float dot_avx512(const float* a, const float* b, std::size_t dim) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    for (; i < dim; i += 16) {
        const std::size_t left = dim - i;
        const __mmask16 m = left >= 16 ? __mmask16(0xFFFF) : __mmask16((1u << left) - 1u);
        acc0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i), acc0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

}  // namespace vecdex::detail

// ---- asymmetric float-query vs uint8-code kernels (quantizer.hpp) ----

#include <cstring>

namespace vecdex::detail {
namespace {

inline __m512 load16_u8(const std::uint8_t* p) noexcept {
    return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))));
}

// The last partial block of codes, copied into a zeroed buffer: a masked byte load would need
// AVX-512BW, which plain AVX-512F CPUs do not have. Reading past the end is not an option.
inline __m512 load_tail_u8(const std::uint8_t* p, std::size_t n) noexcept {
    alignas(16) std::uint8_t buf[16] = {};
    std::memcpy(buf, p, n);
    return load16_u8(buf);
}

inline __mmask16 tail_mask(std::size_t n) noexcept { return static_cast<__mmask16>((1u << n) - 1u); }

}  // namespace

float l2_u8_avx512(const float* qprime, const float* scale, const std::uint8_t* code, std::size_t dim) noexcept {
    __m512 acc = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m512 d = _mm512_fnmadd_ps(_mm512_loadu_ps(scale + i), load16_u8(code + i), _mm512_loadu_ps(qprime + i));
        acc = _mm512_fmadd_ps(d, d, acc);
    }
    if (i < dim) {
        const std::size_t n = dim - i;
        const __mmask16 m = tail_mask(n);
        __m512 d = _mm512_fnmadd_ps(_mm512_maskz_loadu_ps(m, scale + i), load_tail_u8(code + i, n),
                                    _mm512_maskz_loadu_ps(m, qprime + i));
        acc = _mm512_fmadd_ps(d, d, acc);
    }
    return _mm512_reduce_add_ps(acc);
}

float dot_u8_avx512(const float* w, const std::uint8_t* code, std::size_t dim) noexcept {
    __m512 acc = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= dim; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(w + i), load16_u8(code + i), acc);
    if (i < dim) {
        const std::size_t n = dim - i;
        acc = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(tail_mask(n), w + i), load_tail_u8(code + i, n), acc);
    }
    return _mm512_reduce_add_ps(acc);
}

}  // namespace vecdex::detail
