#include <atomic>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include "check.hpp"
#include "vecdex/brute_force.hpp"
#include "vecdex/hnsw.hpp"
#include "vecdex/synthetic.hpp"

using namespace vecdex;

namespace {

// HnswIndex holds mutexes and atomics, so it is not movable; tests hold it by pointer.
std::unique_ptr<HnswIndex> build(const Matrix& base, Metric metric,
                                 HnswParams params = {.m = 16, .ef_construction = 100, .seed = 1}) {
    auto index = std::make_unique<HnswIndex>(base.dim(), metric, base.rows(), params);
    for (std::size_t i = 0; i < base.rows(); ++i) index->add(base.row(i));
    return index;
}

double recall(const HnswIndex& index, const Matrix& queries, const IdMatrix& truth, std::size_t k, std::size_t ef) {
    IdMatrix got;
    got.rows = queries.rows();
    got.k = k;
    got.ids = std::make_unique<std::uint32_t[]>(got.rows * k);
    for (std::size_t q = 0; q < queries.rows(); ++q) {
        auto nn = index.search(queries.row(q), k, ef);
        for (std::size_t j = 0; j < k; ++j) got.ids[q * k + j] = j < nn.size() ? nn[j].id : UINT32_MAX;
    }
    return recall_at_k(got, truth, k);
}

const Matrix& base10k() {
    static const Matrix m = clustered_gaussian({.rows = 10000, .dim = 32, .clusters = 50, .spread = 0.5f, .seed = 11});
    return m;
}
const Matrix& queries200() {
    static const Matrix m = clustered_gaussian({.rows = 200, .dim = 32, .clusters = 50, .spread = 0.5f, .seed = 12});
    return m;
}

}  // namespace

TEST(hnsw_recall_rises_with_ef_and_is_high_at_ef_64) {
    const Matrix& base = base10k();
    const Matrix& queries = queries200();
    auto index_owner = build(base, Metric::kL2);
    HnswIndex& index = *index_owner;
    IdMatrix truth = ground_truth(base, queries, 10, Metric::kL2);
    const double r10 = recall(index, queries, truth, 10, 10);
    const double r64 = recall(index, queries, truth, 10, 64);
    const double r256 = recall(index, queries, truth, 10, 256);
    std::cout << "  recall@10: ef=10 " << r10 << ", ef=64 " << r64 << ", ef=256 " << r256 << '\n';
    // Reference: hnswlib 0.8.0 with the same data, M=16, ef_construction=100 and seed reaches 0.561 /
    // 0.910 / 0.995 at these ef values (tools/compare_hnswlib.py). This data set is deliberately hard:
    // 50 overlapping Gaussian clusters, so many near-ties inside each cluster.
    CHECK(r10 >= 0.50);
    CHECK(r64 >= 0.88);
    CHECK(r256 >= 0.99);
    CHECK(r10 <= r64 + 1e-9);
    CHECK(r64 <= r256 + 1e-9);
}

TEST(hnsw_graph_invariants_hold_and_level0_is_connected) {
    auto index_owner = build(base10k(), Metric::kL2);
    HnswIndex& index = *index_owner;
    CHECK_EQ(index.check_invariants(), std::string());
    CHECK(index.reachable_fraction() >= 0.999);
    const HnswStats s = index.stats();
    CHECK_EQ(s.nodes, 10000u);
    CHECK(s.max_level >= 2);  // ln(10000)/ln(16) ~ 3.3
    // Mean level-0 degree is bounded by 2M and in practice well above M.
    const double mean_degree = static_cast<double>(s.level0_edges) / 10000.0;
    CHECK(mean_degree > 8.0 && mean_degree <= 32.0);
}

TEST(hnsw_inner_product_and_cosine) {
    const Matrix& base = base10k();
    const Matrix& queries = queries200();
    for (Metric metric : {Metric::kInnerProduct, Metric::kCosine}) {
        auto index_owner = build(base, metric);
    HnswIndex& index = *index_owner;
        Matrix nb = clustered_gaussian({.rows = 10000, .dim = 32, .clusters = 50, .spread = 0.5f, .seed = 11});
        Matrix nq = clustered_gaussian({.rows = 200, .dim = 32, .clusters = 50, .spread = 0.5f, .seed = 12});
        if (metric == Metric::kCosine) {
            for (std::size_t i = 0; i < nb.rows(); ++i) normalize(nb.row(i), nb.dim());
            for (std::size_t i = 0; i < nq.rows(); ++i) normalize(nq.row(i), nq.dim());
        }
        IdMatrix truth = ground_truth(nb, nq, 10, metric);
        const double r = recall(index, queries, truth, 10, 128);
        std::cout << "  " << metric_name(metric) << " recall@10 at ef=128: " << r << '\n';
        // hnswlib on the same data at ef=128: 0.858 for inner product. Maximum-inner-product search is
        // harder for graph indexes than L2 or cosine, because inner product is not a metric (a point
        // is not its own nearest neighbour), so the bar is lower there.
        CHECK(r >= (metric == Metric::kInnerProduct ? 0.83 : 0.95));
    }
}

TEST(hnsw_cosine_ignores_vector_length) {
    HnswIndex index(4, Metric::kCosine, 3);
    const float a[] = {1, 0, 0, 0}, b[] = {0, 1, 0, 0}, c[] = {0, 0, 5, 5};
    index.add(a);
    index.add(b);
    index.add(c);
    const float q[] = {0, 0, 0.1f, 0.1f};
    auto nn = index.search(q, 1, 10);
    CHECK_EQ(nn.size(), 1u);
    CHECK_EQ(nn[0].id, 2u);
    CHECK_NEAR(nn[0].distance, 0.0, 1e-6);
}

TEST(hnsw_edge_cases) {
    HnswIndex empty(8, Metric::kL2, 10);
    const float q[8] = {};
    CHECK(empty.search(q, 5, 10).empty());

    HnswIndex one(8, Metric::kL2, 2);
    const float v[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    CHECK_EQ(one.add(v), 0u);
    auto nn = one.search(q, 5, 10);  // k larger than the index
    CHECK_EQ(nn.size(), 1u);
    CHECK_EQ(nn[0].distance, 8.0f);
    one.add(v);
    bool threw = false;
    try {
        one.add(v);
    } catch (const std::length_error&) {
        threw = true;
    }
    CHECK(threw);
    CHECK_EQ(one.check_invariants(), std::string());

    threw = false;
    try {
        HnswIndex bad(8, Metric::kL2, 10, {.m = 1});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

TEST(hnsw_build_is_deterministic_for_a_seed) {
    Matrix base = clustered_gaussian({.rows = 2000, .dim = 16, .clusters = 10, .spread = 0.5f, .seed = 3});
    auto a_owner = build(base, Metric::kL2);
    HnswIndex& a = *a_owner;
    auto b_owner = build(base, Metric::kL2);
    HnswIndex& b = *b_owner;
    bool same = a.stats().level0_edges == b.stats().level0_edges;
    for (std::uint32_t id = 0; id < 2000 && same; ++id) same = a.neighbors(id, 0) == b.neighbors(id, 0);
    CHECK(same);
}

TEST(hnsw_concurrent_searches_match_serial) {
    const Matrix& queries = queries200();
    auto index_owner = build(base10k(), Metric::kL2);
    HnswIndex& index = *index_owner;
    std::vector<std::vector<Neighbor>> serial(queries.rows());
    for (std::size_t q = 0; q < queries.rows(); ++q) serial[q] = index.search(queries.row(q), 10, 50);
    std::vector<int> mismatches(4, 0);
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            for (std::size_t q = static_cast<std::size_t>(t); q < queries.rows(); q += 4) {
                auto got = index.search(queries.row(q), 10, 50);
                if (got.size() != serial[q].size()) {
                    ++mismatches[static_cast<std::size_t>(t)];
                    continue;
                }
                for (std::size_t j = 0; j < got.size(); ++j)
                    mismatches[static_cast<std::size_t>(t)] += got[j].id != serial[q][j].id;
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK_EQ(mismatches[0] + mismatches[1] + mismatches[2] + mismatches[3], 0);
}

TEST(hnsw_parallel_build_matches_serial_quality) {
    const Matrix& base = base10k();
    const Matrix& queries = queries200();
    IdMatrix truth = ground_truth(base, queries, 10, Metric::kL2);
    auto serial_owner = build(base, Metric::kL2);
    HnswIndex& serial = *serial_owner;
    HnswIndex parallel(base.dim(), Metric::kL2, base.rows(), {.m = 16, .ef_construction = 100, .seed = 1});
    parallel.build(base, 4);
    CHECK_EQ(parallel.size(), 10000u);
    CHECK_EQ(parallel.check_invariants(), std::string());
    CHECK(parallel.reachable_fraction() >= 0.999);
    const double rs = recall(serial, queries, truth, 10, 64);
    const double rp = recall(parallel, queries, truth, 10, 64);
    std::cout << "  recall@10 at ef=64: serial " << rs << ", 4-thread build " << rp << '\n';
    CHECK(rp >= rs - 0.02);
    // Row i must be id i, whatever order the threads inserted them in.
    bool ids_match = true;
    for (std::uint32_t i = 0; i < 10000 && ids_match; i += 997)
        ids_match = std::equal(base.row(i), base.row(i) + base.dim(), parallel.vector(i));
    CHECK(ids_match);
}

// Writers and readers at the same time: under ThreadSanitizer (VECDEX_TSAN) this is the data-race
// check; in a normal build it checks that searches during inserts return sane results.
TEST(hnsw_searches_run_safely_during_inserts) {
    const Matrix& base = base10k();
    const Matrix& queries = queries200();
    HnswIndex index(base.dim(), Metric::kL2, base.rows(), {.m = 12, .ef_construction = 64, .seed = 2});
    std::atomic<bool> done{false};
    std::atomic<int> bad{0};
    std::vector<std::thread> writers, readers;
    std::atomic<std::size_t> next{0};
    for (int t = 0; t < 2; ++t) {
        writers.emplace_back([&] {
            for (std::size_t r; (r = next.fetch_add(1)) < base.rows();) index.add(base.row(r));
        });
    }
    for (int t = 0; t < 2; ++t) {
        readers.emplace_back([&, t] {
            std::size_t q = static_cast<std::size_t>(t);
            while (!done.load()) {
                auto nn = index.search(queries.row(q % queries.rows()), 10, 32);
                for (std::size_t j = 1; j < nn.size(); ++j)
                    if (nn[j].distance < nn[j - 1].distance) bad.fetch_add(1);
                for (const auto& n : nn)
                    if (n.id >= base.rows()) bad.fetch_add(1);
                q += 2;
            }
        });
    }
    for (auto& w : writers) w.join();
    done = true;
    for (auto& r : readers) r.join();
    CHECK_EQ(bad.load(), 0);
    CHECK_EQ(index.size(), 10000u);
    CHECK_EQ(index.check_invariants(), std::string());
}

namespace {

double recall_quantized(const HnswIndex& index, const Matrix& queries, const IdMatrix& truth, std::size_t k,
                        std::size_t ef, std::size_t rerank) {
    IdMatrix got;
    got.rows = queries.rows();
    got.k = k;
    got.ids = std::make_unique<std::uint32_t[]>(got.rows * k);
    for (std::size_t q = 0; q < queries.rows(); ++q) {
        auto nn = index.search_quantized(queries.row(q), k, ef, rerank);
        for (std::size_t j = 0; j < k; ++j) got.ids[q * k + j] = j < nn.size() ? nn[j].id : UINT32_MAX;
    }
    return recall_at_k(got, truth, k);
}

}  // namespace

TEST(hnsw_int8_search_with_rerank_matches_float_recall) {
    const Matrix& base = base10k();
    const Matrix& queries = queries200();
    IdMatrix truth = ground_truth(base, queries, 10, Metric::kL2);
    auto owner = build(base, Metric::kL2);
    HnswIndex& index = *owner;
    const double full = recall(index, queries, truth, 10, 64);
    index.quantize();
    const double plain = recall_quantized(index, queries, truth, 10, 64, 0);
    const double reranked = recall_quantized(index, queries, truth, 10, 64, 64);
    std::cout << "  recall@10 at ef=64: float " << full << ", int8 " << plain << ", int8 + re-rank " << reranked
              << '\n';
    CHECK(reranked >= full - 0.01);  // re-ranking recovers what quantization loses
    CHECK(plain >= full - 0.10);     // and quantization alone loses little
    // Re-ranked results carry exact distances, sorted.
    auto nn = index.search_quantized(queries.row(0), 10, 64, 64);
    CHECK_EQ(nn.size(), 10u);
    CHECK_NEAR(nn[0].distance, l2_scalar(queries.row(0), index.vector(nn[0].id), base.dim()), 1e-3);
}

TEST(hnsw_drop_full_vectors_keeps_int8_search_working) {
    const Matrix& base = base10k();
    const Matrix& queries = queries200();
    IdMatrix truth = ground_truth(base, queries, 10, Metric::kL2);
    auto owner = build(base, Metric::kL2);
    HnswIndex& index = *owner;
    index.quantize();
    const HnswStats before = index.stats();
    const double r_before = recall_quantized(index, queries, truth, 10, 64, 0);
    index.drop_full_vectors();
    const HnswStats after = index.stats();
    CHECK_EQ(after.vector_bytes, 0u);
    CHECK_EQ(after.code_bytes, before.vector_bytes / 4);
    CHECK_NEAR(recall_quantized(index, queries, truth, 10, 64, 0), r_before, 1e-12);
    int threw = 0;
    try { index.search(queries.row(0), 10, 64); } catch (const std::logic_error&) { ++threw; }
    try { index.search_quantized(queries.row(0), 10, 64, 64); } catch (const std::logic_error&) { ++threw; }
    try { index.add(base.row(0)); } catch (const std::logic_error&) { ++threw; }
    CHECK_EQ(threw, 3);
}

TEST(hnsw_int8_cosine) {
    Matrix nb = clustered_gaussian({.rows = 10000, .dim = 32, .clusters = 50, .spread = 0.5f, .seed = 11});
    Matrix nq = clustered_gaussian({.rows = 200, .dim = 32, .clusters = 50, .spread = 0.5f, .seed = 12});
    auto owner = build(nb, Metric::kCosine);
    HnswIndex& index = *owner;
    for (std::size_t i = 0; i < nb.rows(); ++i) normalize(nb.row(i), nb.dim());
    for (std::size_t i = 0; i < nq.rows(); ++i) normalize(nq.row(i), nq.dim());
    IdMatrix truth = ground_truth(nb, nq, 10, Metric::kCosine);
    index.quantize();
    const double r = recall_quantized(index, queries200(), truth, 10, 128, 128);
    std::cout << "  cosine int8 + re-rank recall@10 at ef=128: " << r << '\n';
    CHECK(r >= 0.95);
}

TEST(hnsw_search_prefetch_does_not_change_results) {
    const Matrix& base = base10k();
    const Matrix& queries = queries200();
    auto owner = build(base, Metric::kL2);
    HnswIndex& index = *owner;
    index.quantize();
    CHECK_EQ(index.search_prefetch(), 2);  // the default
    index.set_search_prefetch(0);
    std::vector<std::vector<Neighbor>> ref, ref_q;
    for (std::size_t q = 0; q < queries.rows(); ++q) {
        ref.push_back(index.search(queries.row(q), 10, 64));
        ref_q.push_back(index.search_quantized(queries.row(q), 10, 64, 0));
    }
    for (int mode : {1, 2}) {
        index.set_search_prefetch(mode);
        int mismatches = 0;
        for (std::size_t q = 0; q < queries.rows(); ++q) {
            auto a = index.search(queries.row(q), 10, 64);
            auto b = index.search_quantized(queries.row(q), 10, 64, 0);
            for (std::size_t j = 0; j < a.size(); ++j) mismatches += a[j].id != ref[q][j].id;
            for (std::size_t j = 0; j < b.size(); ++j) mismatches += b[j].id != ref_q[q][j].id;
            mismatches += a.size() != ref[q].size() || b.size() != ref_q[q].size();
        }
        CHECK_EQ(mismatches, 0);
    }
    int threw = 0;
    try { index.set_search_prefetch(3); } catch (const std::invalid_argument&) { ++threw; }
    CHECK_EQ(threw, 1);
}

TEST(hnsw_search_cost_counts_distance_evaluations) {
    const Matrix& base = base10k();
    const Matrix& queries = queries200();
    auto owner = build(base, Metric::kL2);
    const HnswIndex& index = *owner;
    const std::size_t small = index.search_cost(queries.row(0), 10, 10);
    const std::size_t large = index.search_cost(queries.row(0), 10, 200);
    CHECK(small >= 10);           // at least the ef candidates were scored
    CHECK(large > small);         // a wider beam scores more nodes
    CHECK(large <= base.rows());  // each node at most once on level 0, plus the descent
}

TEST(hnsw_searches_while_deleting) {
    // For ThreadSanitizer: tombstones are set while other threads search. A node deleted before a
    // search starts must not appear in its results.
    auto index = build(base10k(), Metric::kL2);
    std::atomic<std::uint32_t> deleted_below{0};  // every even id below this is deleted
    std::atomic<bool> done{false};
    std::atomic<int> bad{0};
    auto searcher = [&] {
        for (std::size_t q = 0; !done.load(); q = (q + 1) % queries200().rows()) {
            const std::uint32_t floor = deleted_below.load(std::memory_order_acquire);
            for (const Neighbor& n : index->search(queries200().row(q), 10, 40))
                if (n.id % 2 == 0 && n.id < floor) bad.fetch_add(1);
        }
    };
    std::thread a(searcher), b(searcher);
    for (std::uint32_t id = 0; id < 4000; id += 2) {
        index->mark_deleted(id);
        deleted_below.store(id + 1, std::memory_order_release);
    }
    done.store(true);
    a.join();
    b.join();
    CHECK_EQ(bad.load(), 0);
    CHECK_EQ(index->deleted_count(), std::size_t{2000});
}
