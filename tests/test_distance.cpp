#include <cmath>
#include <vector>

#include "check.hpp"
#include "vecdex/distance.hpp"
#include "vecdex/synthetic.hpp"

using namespace vecdex;

namespace {

// Relative tolerance: the SIMD kernels add in a different order than the scalar loop.
bool close(float a, float b) { return std::fabs(a - b) <= 1e-4f * std::max(1.0f, std::fabs(b)); }

std::vector<float> random_vec(Rng& rng, std::size_t dim) {
    std::vector<float> v(dim);
    for (float& x : v) x = rng.normal();
    return v;
}

}  // namespace

// Every supported ISA must agree with the scalar reference for every length, including the tails
// (lengths that are not a multiple of 8 or 16) and unaligned starts.
TEST(kernels_match_scalar_for_all_lengths_and_offsets) {
    Rng rng(7);
    for (Isa isa : {Isa::kAvx2, Isa::kAvx512}) {
        if (!isa_supported(isa)) {
            std::cout << "  (skipping " << isa_name(isa) << ": not supported here)\n";
            continue;
        }
        const Kernels& k = kernels(isa);
        CHECK(k.isa == isa);
        int mismatches = 0;
        for (std::size_t dim = 0; dim <= 300; ++dim) {
            for (std::size_t offset : {0u, 1u, 3u}) {
                auto a = random_vec(rng, dim + offset);
                auto b = random_vec(rng, dim + offset);
                const float* pa = a.data() + offset;
                const float* pb = b.data() + offset;
                if (!close(k.l2(pa, pb, dim), l2_scalar(pa, pb, dim))) ++mismatches;
                if (!close(k.dot(pa, pb, dim), dot_scalar(pa, pb, dim))) ++mismatches;
                if (!close(k.ip_dist(pa, pb, dim), 1.0f - dot_scalar(pa, pb, dim))) ++mismatches;
            }
        }
        CHECK_EQ(mismatches, 0);
    }
}

TEST(auto_picks_a_supported_isa) {
    const Kernels& k = kernels();
    CHECK(isa_supported(k.isa));
    CHECK(k.isa != Isa::kAuto);
    CHECK(kernels(Isa::kScalar).isa == Isa::kScalar);
}

TEST(known_values) {
    const float a[] = {1, 2, 3};
    const float b[] = {4, 6, 8};
    CHECK_EQ(l2_scalar(a, b, 3), 9.0f + 16.0f + 25.0f);
    CHECK_EQ(dot_scalar(a, b, 3), 4.0f + 12.0f + 24.0f);
    CHECK_EQ(distance_fn(Metric::kL2)(a, a, 3), 0.0f);
    CHECK(close(distance_fn(Metric::kInnerProduct)(a, b, 3), 1.0f - 40.0f));
}

TEST(normalize_makes_unit_vectors_and_leaves_zero_alone) {
    float v[] = {3, 4};
    normalize(v, 2);
    CHECK_NEAR(v[0], 0.6, 1e-6);
    CHECK_NEAR(v[1], 0.8, 1e-6);
    float z[] = {0, 0, 0};
    normalize(z, 3);
    CHECK_EQ(z[0], 0.0f);
    // cosine distance of a vector with itself is 0 once normalised
    float c[] = {1, 2, 2};
    normalize(c, 3);
    CHECK_NEAR(distance_fn(Metric::kCosine)(c, c, 3), 0.0, 1e-6);
}

TEST(metric_names_round_trip) {
    for (Metric m : {Metric::kL2, Metric::kInnerProduct, Metric::kCosine}) {
        Metric back{};
        CHECK(parse_metric(metric_name(m), back));
        CHECK(back == m);
    }
    Metric m{};
    CHECK(parse_metric("angular", m) && m == Metric::kCosine);
    CHECK(!parse_metric("manhattan", m));
}
