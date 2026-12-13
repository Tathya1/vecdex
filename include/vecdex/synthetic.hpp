// Deterministic synthetic data for tests and quick benchmarks: Gaussian clusters around random
// centres, which is closer to real embeddings than uniform noise (uniform data in high dimension
// makes every point almost equally far from every other, so ANN recall says little).
//
// The generator is self-contained (splitmix64 + Box-Muller) because std::normal_distribution is
// implementation-defined: the same seed must give the same data with gcc and clang.
#pragma once

#include <cstddef>
#include <cstdint>

#include "vecdex/matrix.hpp"

namespace vecdex {

struct ClusterSpec {
    std::size_t rows = 10000;
    std::size_t dim = 128;
    std::size_t clusters = 64;
    float spread = 0.25f;  // standard deviation around a centre; centres are N(0, 1)
    std::uint64_t seed = 42;
};

Matrix clustered_gaussian(const ClusterSpec& spec);

class Rng {
public:
    explicit Rng(std::uint64_t seed) noexcept : state_(seed) {}
    std::uint64_t next() noexcept {
        std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uniform() noexcept { return static_cast<double>(next() >> 11) * 0x1.0p-53; }  // [0, 1)
    float normal() noexcept;

private:
    std::uint64_t state_;
    bool has_spare_ = false;
    double spare_ = 0.0;
};

}  // namespace vecdex
