#include <algorithm>
#include <vector>

#include "check.hpp"
#include "vecdex/brute_force.hpp"
#include "vecdex/synthetic.hpp"

using namespace vecdex;

TEST(topk_keeps_the_k_smallest_sorted) {
    TopK top(3);
    const float d[] = {5, 1, 4, 2, 3, 0.5f};
    for (std::uint32_t i = 0; i < 6; ++i) top.push(d[i], i);
    auto out = top.take_sorted();
    CHECK_EQ(out.size(), 3u);
    CHECK_EQ(out[0].id, 5u);
    CHECK_EQ(out[1].id, 1u);
    CHECK_EQ(out[2].id, 3u);
    TopK none(0);
    none.push(1.0f, 1);
    CHECK_EQ(none.size(), 0u);
}

// Brute force against a sort of all distances, for every metric and every ISA.
TEST(brute_force_matches_full_sort) {
    Matrix base = clustered_gaussian({.rows = 500, .dim = 33, .clusters = 8, .spread = 0.5f, .seed = 1});
    Matrix queries = clustered_gaussian({.rows = 20, .dim = 33, .clusters = 8, .spread = 0.5f, .seed = 2});
    int wrong = 0;
    for (Metric metric : {Metric::kL2, Metric::kInnerProduct}) {
        for (Isa isa : {Isa::kScalar, Isa::kAvx2, Isa::kAvx512}) {
            if (!isa_supported(isa)) continue;
            for (std::size_t q = 0; q < queries.rows(); ++q) {
                std::vector<Neighbor> all;
                for (std::uint32_t i = 0; i < base.rows(); ++i)
                    all.push_back({distance_fn(metric, Isa::kScalar)(queries.row(q), base.row(i), base.dim()), i});
                std::sort(all.begin(), all.end());
                auto got = brute_force_search(base, queries.row(q), 10, metric, isa);
                // Compare ids by position; SIMD rounding can only swap near-equal neighbours, which
                // clustered Gaussian data at this scale does not produce.
                for (std::size_t j = 0; j < 10; ++j) wrong += got[j].id != all[j].id;
            }
        }
    }
    CHECK_EQ(wrong, 0);
}

TEST(ground_truth_is_thread_count_independent_and_recall_scores_it) {
    Matrix base = clustered_gaussian({.rows = 2000, .dim = 24, .clusters = 16, .spread = 0.4f, .seed = 5});
    Matrix queries = clustered_gaussian({.rows = 64, .dim = 24, .clusters = 16, .spread = 0.4f, .seed = 6});
    IdMatrix one = ground_truth(base, queries, 10, Metric::kL2, 1);
    IdMatrix four = ground_truth(base, queries, 10, Metric::kL2, 4);
    CHECK(std::equal(one.ids.get(), one.ids.get() + 640, four.ids.get()));
    CHECK_NEAR(recall_at_k(one, four, 10), 1.0, 1e-12);

    // Drop each query's best neighbour: recall@10 falls to 0.9 exactly.
    IdMatrix worse;
    worse.rows = one.rows;
    worse.k = 10;
    worse.ids = std::make_unique<std::uint32_t[]>(640);
    for (std::size_t q = 0; q < 64; ++q) {
        for (std::size_t j = 0; j < 9; ++j) worse.ids[q * 10 + j] = one[q][j + 1];
        worse.ids[q * 10 + 9] = UINT32_MAX;
    }
    CHECK_NEAR(recall_at_k(worse, one, 10), 0.9, 1e-12);
}
