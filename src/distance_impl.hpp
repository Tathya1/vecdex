// Per-ISA kernel entry points (internal). Each is defined in a translation unit compiled with that
// ISA's flags, and only called after CPUID says the CPU supports it.
#pragma once

#include <cstddef>

namespace vecdex::detail {

float l2_avx2(const float* a, const float* b, std::size_t dim) noexcept;
float dot_avx2(const float* a, const float* b, std::size_t dim) noexcept;
float l2_avx512(const float* a, const float* b, std::size_t dim) noexcept;
float dot_avx512(const float* a, const float* b, std::size_t dim) noexcept;

}  // namespace vecdex::detail
