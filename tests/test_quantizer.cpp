#include <cmath>
#include <vector>

#include "check.hpp"
#include "vecdex/quantizer.hpp"
#include "vecdex/synthetic.hpp"

using namespace vecdex;

TEST(u8_kernels_match_scalar_for_all_lengths) {
    Rng rng(3);
    int mismatches = 0;
    for (Isa isa : {Isa::kAvx2, Isa::kAvx512}) {
        if (!isa_supported(isa)) continue;
        const L2U8Fn l2 = l2_u8_fn(isa);
        const DotU8Fn dot = dot_u8_fn(isa);
        for (std::size_t dim = 0; dim <= 200; ++dim) {
            std::vector<float> q(dim), s(dim);
            std::vector<std::uint8_t> c(dim);
            for (std::size_t i = 0; i < dim; ++i) {
                q[i] = rng.normal() * 10;
                s[i] = static_cast<float>(rng.uniform()) * 0.1f;
                c[i] = static_cast<std::uint8_t>(rng.next() & 255);
            }
            auto close = [](float a, float b) { return std::fabs(a - b) <= 1e-4f * std::max(1.0f, std::fabs(b)); };
            if (!close(l2(q.data(), s.data(), c.data(), dim), l2_u8_scalar(q.data(), s.data(), c.data(), dim))) ++mismatches;
            if (!close(dot(q.data(), c.data(), dim), dot_u8_scalar(q.data(), c.data(), dim))) ++mismatches;
        }
    }
    CHECK_EQ(mismatches, 0);
}

TEST(quantizer_round_trip_error_is_within_half_a_step) {
    Matrix data = clustered_gaussian({.rows = 500, .dim = 40, .clusters = 5, .spread = 0.5f, .seed = 4});
    ScalarQuantizer sq(data);
    std::vector<std::uint8_t> code(40);
    std::vector<float> back(40);
    double worst = 0.0;
    bool within = true;
    for (std::size_t r = 0; r < data.rows(); ++r) {
        sq.encode(data.row(r), code.data());
        sq.decode(code.data(), back.data());
        for (std::size_t i = 0; i < 40; ++i) {
            const double err = std::fabs(back[i] - data.row(r)[i]);
            worst = std::max(worst, err);
            within = within && err <= sq.max_error(i) * 1.0001 + 1e-6;
        }
    }
    CHECK(within);
    CHECK(worst > 0.0);
}

TEST(asymmetric_distance_equals_distance_to_the_decoded_vector) {
    Matrix data = clustered_gaussian({.rows = 300, .dim = 37, .clusters = 3, .spread = 0.4f, .seed = 8});
    Matrix queries = clustered_gaussian({.rows = 10, .dim = 37, .clusters = 3, .spread = 0.4f, .seed = 9});
    ScalarQuantizer sq(data);
    std::vector<std::uint8_t> code(37);
    std::vector<float> dec(37);
    int bad = 0;
    for (Metric metric : {Metric::kL2, Metric::kInnerProduct}) {
        for (std::size_t q = 0; q < queries.rows(); ++q) {
            auto prepared = sq.prepare(queries.row(q), metric);
            for (std::size_t r = 0; r < data.rows(); r += 7) {
                sq.encode(data.row(r), code.data());
                sq.decode(code.data(), dec.data());
                const float want = distance_fn(metric, Isa::kScalar)(queries.row(q), dec.data(), 37);
                const float got = sq.distance(prepared, code.data());
                if (std::fabs(got - want) > 1e-3f * std::max(1.0f, std::fabs(want))) ++bad;
            }
        }
    }
    CHECK_EQ(bad, 0);
}

TEST(constant_dimensions_and_out_of_range_values) {
    Matrix data(3, 2);
    for (std::size_t r = 0; r < 3; ++r) {
        data.row(r)[0] = 5.0f;  // constant
        data.row(r)[1] = static_cast<float>(r);
    }
    ScalarQuantizer sq(data);
    std::uint8_t code[2];
    const float v[2] = {5.0f, 10.0f};  // second component far above the trained max
    sq.encode(v, code);
    CHECK_EQ(int(code[1]), 255);
    float back[2];
    sq.decode(code, back);
    CHECK_EQ(back[0], 5.0f);
    CHECK_EQ(back[1], 2.0f);
}
