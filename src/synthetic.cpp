#include "vecdex/synthetic.hpp"

#include <cmath>
#include <numbers>
#include <vector>

namespace vecdex {

float Rng::normal() noexcept {
    if (has_spare_) {
        has_spare_ = false;
        return static_cast<float>(spare_);
    }
    double u1 = uniform();
    while (u1 <= 0.0) u1 = uniform();
    const double u2 = uniform();
    const double r = std::sqrt(-2.0 * std::log(u1));
    spare_ = r * std::sin(2.0 * std::numbers::pi * u2);
    has_spare_ = true;
    return static_cast<float>(r * std::cos(2.0 * std::numbers::pi * u2));
}

Matrix clustered_gaussian(const ClusterSpec& spec) {
    Rng rng(spec.seed);
    const std::size_t clusters = spec.clusters == 0 ? 1 : spec.clusters;
    std::vector<float> centres(clusters * spec.dim);
    for (float& c : centres) c = rng.normal();
    Matrix m(spec.rows, spec.dim);
    for (std::size_t r = 0; r < spec.rows; ++r) {
        const std::size_t c = static_cast<std::size_t>(rng.next() % clusters);
        float* row = m.row(r);
        for (std::size_t i = 0; i < spec.dim; ++i) row[i] = centres[c * spec.dim + i] + spec.spread * rng.normal();
    }
    return m;
}

}  // namespace vecdex
