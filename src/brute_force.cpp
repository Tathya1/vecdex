#include "vecdex/brute_force.hpp"

#include <algorithm>
#include <atomic>
#include <memory>
#include <stdexcept>
#include <thread>
#include <unordered_set>

namespace vecdex {

std::vector<Neighbor> brute_force_search(const Matrix& base, const float* query, std::size_t k, Metric metric,
                                         Isa isa) {
    const DistanceFn dist = distance_fn(metric, isa);
    TopK top(k);
    const std::size_t dim = base.dim();
    for (std::size_t i = 0; i < base.rows(); ++i) {
        const float d = dist(query, base.row(i), dim);
        if (d < top.bound()) top.push(d, static_cast<std::uint32_t>(i));
    }
    return top.take_sorted();
}

IdMatrix ground_truth(const Matrix& base, const Matrix& queries, std::size_t k, Metric metric, unsigned threads) {
    if (base.dim() != queries.dim()) throw std::invalid_argument("base and queries differ in dimension");
    if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
    IdMatrix out;
    out.rows = queries.rows();
    out.k = k;
    out.ids = std::make_unique<std::uint32_t[]>(out.rows * k);
    // Work stealing by query index: queries cost the same, but this keeps threads busy to the end.
    std::atomic<std::size_t> next{0};
    auto work = [&] {
        for (std::size_t q; (q = next.fetch_add(1, std::memory_order_relaxed)) < queries.rows();) {
            auto nn = brute_force_search(base, queries.row(q), k, metric);
            for (std::size_t j = 0; j < k; ++j)
                out.ids[q * k + j] = j < nn.size() ? nn[j].id : UINT32_MAX;
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
    return out;
}

double recall_at_k(const IdMatrix& found, const IdMatrix& truth, std::size_t k) {
    if (found.rows != truth.rows) throw std::invalid_argument("result and truth differ in row count");
    if (k > truth.k || k > found.k) throw std::invalid_argument("k exceeds the ids available");
    if (found.rows == 0 || k == 0) return 0.0;
    std::size_t hits = 0;
    std::unordered_set<std::uint32_t> want;
    for (std::size_t q = 0; q < truth.rows; ++q) {
        want.clear();
        for (std::size_t j = 0; j < k; ++j) want.insert(truth[q][j]);
        for (std::size_t j = 0; j < k; ++j) hits += want.count(found[q][j]);
    }
    return static_cast<double>(hits) / static_cast<double>(truth.rows * k);
}

}  // namespace vecdex
