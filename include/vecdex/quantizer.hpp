// 8-bit scalar quantization: each component is stored as one byte, a 4x memory reduction.
//
// Training records each dimension's range [lo, hi] over a sample; a component x is stored as
// code = round((x - lo) / scale), scale = (hi - lo) / 255, clamped to 0..255. Distances are
// computed asymmetrically: the query stays in float and is compared with the codes directly, so
// only the base vectors lose precision, not the query.
//
//   L2:  sum (q - lo - scale*c)^2  = sum (q' - scale*c)^2      with q' = q - lo, per query
//   dot: sum q * (lo + scale*c)    = sum(q*lo) + sum (q*scale)*c   bias + weights, per query
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "vecdex/distance.hpp"
#include "vecdex/matrix.hpp"

namespace vecdex {

class ScalarQuantizer {
public:
    ScalarQuantizer() = default;
    // Learns per-dimension min/max from the rows of `sample` (all of them).
    explicit ScalarQuantizer(const Matrix& sample);
    // The same from `n` contiguous rows of `dim` floats (no copy).
    ScalarQuantizer(const float* rows, std::size_t n, std::size_t dim);
    // Restores a trained quantizer (snapshots). The three vectors must have the same length.
    ScalarQuantizer(std::vector<float> lo, std::vector<float> scale, std::vector<float> inv_scale);

    std::size_t dim() const noexcept { return lo_.size(); }
    void encode(const float* v, std::uint8_t* code) const noexcept;
    void decode(const std::uint8_t* code, float* out) const noexcept;
    // Largest possible reconstruction error of one component (half a quantization step).
    float max_error(std::size_t i) const noexcept { return scale_[i] * 0.5f; }

    // A query prepared for asymmetric distances against codes. Prepare once, compare many times.
    struct Query {
        Metric metric = Metric::kL2;
        std::vector<float> a;  // L2: q - lo;  inner product/cosine: q * scale
        float bias = 0.0f;     // inner product/cosine: sum(q * lo)
    };
    Query prepare(const float* q, Metric metric) const;
    // Distance with the same convention as distance_fn(metric): squared L2, or 1 - dot.
    float distance(const Query& q, const std::uint8_t* code) const noexcept;

    const std::vector<float>& lo() const noexcept { return lo_; }
    const std::vector<float>& scale() const noexcept { return scale_; }
    const std::vector<float>& inv_scale() const noexcept { return inv_scale_; }

private:
    std::vector<float> lo_, scale_, inv_scale_;
};

// Kernels (scalar reference + dispatch); exposed for tests and benchmarks.
float l2_u8_scalar(const float* qprime, const float* scale, const std::uint8_t* code, std::size_t dim) noexcept;
float dot_u8_scalar(const float* w, const std::uint8_t* code, std::size_t dim) noexcept;
using L2U8Fn = float (*)(const float*, const float*, const std::uint8_t*, std::size_t) noexcept;
using DotU8Fn = float (*)(const float*, const std::uint8_t*, std::size_t) noexcept;
L2U8Fn l2_u8_fn(Isa isa = Isa::kAuto) noexcept;
DotU8Fn dot_u8_fn(Isa isa = Isa::kAuto) noexcept;

}  // namespace vecdex
