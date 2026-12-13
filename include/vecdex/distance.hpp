// Distance kernels with runtime CPU dispatch.
//
// Every metric is expressed as a distance where smaller means closer, so the search code never
// branches on the metric:
//   kL2            squared Euclidean distance (the square root never changes the ranking)
//   kInnerProduct  1 - <a, b>              (the convention hnswlib uses)
//   kCosine        1 - <a, b> on vectors normalised to unit length when they enter the index
#pragma once

#include <cstddef>
#include <string_view>

namespace vecdex {

enum class Metric { kL2, kInnerProduct, kCosine };

// Instruction sets a kernel can be built for. kAuto picks the best one this CPU supports.
enum class Isa { kScalar, kAvx2, kAvx512, kAuto };

using DistanceFn = float (*)(const float* a, const float* b, std::size_t dim) noexcept;

struct Kernels {
    DistanceFn l2;       // squared L2
    DistanceFn dot;      // <a, b>
    DistanceFn ip_dist;  // 1 - <a, b>
    Isa isa;
};

// Kernels for `isa`. kAuto resolves once, from CPUID, to the widest supported set. Requesting an
// instruction set the CPU (or this build) does not support returns the scalar kernels.
const Kernels& kernels(Isa isa = Isa::kAuto) noexcept;
bool isa_supported(Isa isa) noexcept;
std::string_view isa_name(Isa isa) noexcept;

// The distance function the index uses for `metric` (for kInnerProduct/kCosine, 1 - dot).
DistanceFn distance_fn(Metric metric, Isa isa = Isa::kAuto) noexcept;

float l2_scalar(const float* a, const float* b, std::size_t dim) noexcept;
float dot_scalar(const float* a, const float* b, std::size_t dim) noexcept;

// Scales v to unit length in place (left unchanged if it is all zeros).
void normalize(float* v, std::size_t dim) noexcept;

std::string_view metric_name(Metric metric) noexcept;
bool parse_metric(std::string_view name, Metric& out) noexcept;

}  // namespace vecdex
