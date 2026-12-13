#include "vecdex/quantizer.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "distance_impl.hpp"

namespace vecdex {

float l2_u8_scalar(const float* qprime, const float* scale, const std::uint8_t* code, std::size_t dim) noexcept {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        const float d = qprime[i] - scale[i] * static_cast<float>(code[i]);
        sum += d * d;
    }
    return sum;
}

float dot_u8_scalar(const float* w, const std::uint8_t* code, std::size_t dim) noexcept {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) sum += w[i] * static_cast<float>(code[i]);
    return sum;
}

L2U8Fn l2_u8_fn(Isa isa) noexcept {
    const Isa resolved = kernels(isa).isa;  // falls back to scalar when unsupported
#if VECDEX_X86
    if (resolved == Isa::kAvx512) return &detail::l2_u8_avx512;
    if (resolved == Isa::kAvx2) return &detail::l2_u8_avx2;
#endif
    (void)resolved;
    return &l2_u8_scalar;
}

DotU8Fn dot_u8_fn(Isa isa) noexcept {
    const Isa resolved = kernels(isa).isa;
#if VECDEX_X86
    if (resolved == Isa::kAvx512) return &detail::dot_u8_avx512;
    if (resolved == Isa::kAvx2) return &detail::dot_u8_avx2;
#endif
    (void)resolved;
    return &dot_u8_scalar;
}

ScalarQuantizer::ScalarQuantizer(const Matrix& sample) : ScalarQuantizer(sample.data(), sample.rows(), sample.dim()) {}

ScalarQuantizer::ScalarQuantizer(const float* rows, std::size_t n, std::size_t dim) {
    if (n == 0 || dim == 0) throw std::invalid_argument("cannot train a quantizer on no data");
    std::vector<float> hi(dim);
    lo_.assign(rows, rows + dim);
    hi.assign(rows, rows + dim);
    for (std::size_t r = 1; r < n; ++r) {
        const float* v = rows + r * dim;
        for (std::size_t i = 0; i < dim; ++i) {
            lo_[i] = std::min(lo_[i], v[i]);
            hi[i] = std::max(hi[i], v[i]);
        }
    }
    scale_.resize(dim);
    inv_scale_.resize(dim);
    for (std::size_t i = 0; i < dim; ++i) {
        const float range = hi[i] - lo_[i];
        // A constant dimension gets scale 0 (every code decodes to lo) and is never divided by.
        scale_[i] = range > 0.0f ? range / 255.0f : 0.0f;
        inv_scale_[i] = range > 0.0f ? 255.0f / range : 0.0f;
    }
}

ScalarQuantizer::ScalarQuantizer(std::vector<float> lo, std::vector<float> scale, std::vector<float> inv_scale)
    : lo_(std::move(lo)), scale_(std::move(scale)), inv_scale_(std::move(inv_scale)) {
    if (scale_.size() != lo_.size() || inv_scale_.size() != lo_.size())
        throw std::invalid_argument("quantizer parameters of different lengths");
}

void ScalarQuantizer::encode(const float* v, std::uint8_t* code) const noexcept {
    for (std::size_t i = 0; i < lo_.size(); ++i) {
        const float x = std::nearbyint((v[i] - lo_[i]) * inv_scale_[i]);
        code[i] = static_cast<std::uint8_t>(std::clamp(x, 0.0f, 255.0f));  // outside the trained range: clamp
    }
}

void ScalarQuantizer::decode(const std::uint8_t* code, float* out) const noexcept {
    for (std::size_t i = 0; i < lo_.size(); ++i) out[i] = lo_[i] + scale_[i] * static_cast<float>(code[i]);
}

ScalarQuantizer::Query ScalarQuantizer::prepare(const float* q, Metric metric) const {
    Query p;
    p.metric = metric;
    p.a.resize(lo_.size());
    if (metric == Metric::kL2) {
        for (std::size_t i = 0; i < lo_.size(); ++i) p.a[i] = q[i] - lo_[i];
    } else {
        for (std::size_t i = 0; i < lo_.size(); ++i) {
            p.a[i] = q[i] * scale_[i];
            p.bias += q[i] * lo_[i];
        }
    }
    return p;
}

float ScalarQuantizer::distance(const Query& q, const std::uint8_t* code) const noexcept {
    static const L2U8Fn l2 = l2_u8_fn();
    static const DotU8Fn dot = dot_u8_fn();
    if (q.metric == Metric::kL2) return l2(q.a.data(), scale_.data(), code, lo_.size());
    return 1.0f - (q.bias + dot(q.a.data(), code, lo_.size()));
}

}  // namespace vecdex
