#include "vecdex/distance.hpp"

#include <cmath>

#include "distance_impl.hpp"

namespace vecdex {

float l2_scalar(const float* a, const float* b, std::size_t dim) noexcept {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

float dot_scalar(const float* a, const float* b, std::size_t dim) noexcept {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}

namespace {

template <DistanceFn Dot>
float one_minus(const float* a, const float* b, std::size_t dim) noexcept {
    return 1.0f - Dot(a, b, dim);
}

constexpr Kernels kScalar{&l2_scalar, &dot_scalar, &one_minus<&dot_scalar>, Isa::kScalar};
#if VECDEX_X86
constexpr Kernels kAvx2{&detail::l2_avx2, &detail::dot_avx2, &one_minus<&detail::dot_avx2>, Isa::kAvx2};
constexpr Kernels kAvx512{&detail::l2_avx512, &detail::dot_avx512, &one_minus<&detail::dot_avx512>, Isa::kAvx512};
#endif

Isa detect() noexcept {
#if VECDEX_X86
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f")) return Isa::kAvx512;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return Isa::kAvx2;
#endif
    return Isa::kScalar;
}

}  // namespace

bool isa_supported(Isa isa) noexcept {
    static const Isa best = detect();
    switch (isa) {
        case Isa::kScalar:
        case Isa::kAuto:
            return true;
        case Isa::kAvx2:
            return best == Isa::kAvx2 || best == Isa::kAvx512;
        case Isa::kAvx512:
            return best == Isa::kAvx512;
    }
    return false;
}

const Kernels& kernels(Isa isa) noexcept {
    static const Isa best = detect();
    if (isa == Isa::kAuto) isa = best;
    if (!isa_supported(isa)) isa = Isa::kScalar;
#if VECDEX_X86
    if (isa == Isa::kAvx512) return kAvx512;
    if (isa == Isa::kAvx2) return kAvx2;
#endif
    return kScalar;
}

DistanceFn distance_fn(Metric metric, Isa isa) noexcept {
    const Kernels& k = kernels(isa);
    return metric == Metric::kL2 ? k.l2 : k.ip_dist;
}

void normalize(float* v, std::size_t dim) noexcept {
    const float norm = std::sqrt(dot_scalar(v, v, dim));
    if (norm == 0.0f) return;
    const float inv = 1.0f / norm;
    for (std::size_t i = 0; i < dim; ++i) v[i] *= inv;
}

std::string_view isa_name(Isa isa) noexcept {
    switch (isa) {
        case Isa::kScalar: return "scalar";
        case Isa::kAvx2: return "avx2";
        case Isa::kAvx512: return "avx512";
        case Isa::kAuto: return isa_name(kernels().isa);
    }
    return "?";
}

std::string_view metric_name(Metric metric) noexcept {
    switch (metric) {
        case Metric::kL2: return "l2";
        case Metric::kInnerProduct: return "ip";
        case Metric::kCosine: return "cosine";
    }
    return "?";
}

bool parse_metric(std::string_view name, Metric& out) noexcept {
    if (name == "l2" || name == "euclidean") out = Metric::kL2;
    else if (name == "ip" || name == "dot") out = Metric::kInnerProduct;
    else if (name == "cosine" || name == "angular") out = Metric::kCosine;
    else return false;
    return true;
}

}  // namespace vecdex
