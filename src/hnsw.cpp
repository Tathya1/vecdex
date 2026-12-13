#include "vecdex/hnsw.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <queue>
#include <stdexcept>
#include <string>

namespace vecdex {

void HnswIndex::Visited::reset(std::size_t n) {
    if (tags.size() < n) tags.resize(n, 0);
    if (++epoch == 0) {  // wrapped: stale tags could now look current
        std::fill(tags.begin(), tags.end(), 0);
        epoch = 1;
    }
}

HnswIndex::HnswIndex(std::size_t dim, Metric metric, std::size_t capacity, HnswParams params)
    : dim_(dim),
      metric_(metric),
      dist_(distance_fn(metric)),
      params_(params),
      capacity_(capacity),
      max_m_(params.m),
      max_m0_(2 * params.m),
      level_mult_(1.0 / std::log(static_cast<double>(std::max<std::size_t>(params.m, 2)))),
      rng_state_(params.seed),
      vectors_(capacity, dim),
      level0_(capacity * (2 * params.m + 1), 0),
      levels_(capacity, 0),
      upper_(capacity) {
    if (dim == 0) throw std::invalid_argument("dimension must be positive");
    if (params.m < 2) throw std::invalid_argument("m must be at least 2");
    if (capacity >= UINT32_MAX) throw std::invalid_argument("capacity must fit 32-bit ids");
}

int HnswIndex::random_level() {
    // splitmix64 -> uniform in (0, 1] -> level = floor(-ln(u) * mL), mL = 1 / ln(M) as in the paper.
    std::uint64_t z = (rng_state_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const double u = (static_cast<double>(z >> 11) + 1.0) * 0x1.0p-53;
    return static_cast<int>(-std::log(u) * level_mult_);
}

std::uint32_t* HnswIndex::links(std::uint32_t id, int level) noexcept {
    if (level == 0) return links0(id);
    return upper_[id].data() + static_cast<std::size_t>(level - 1) * (max_m_ + 1);
}

const std::uint32_t* HnswIndex::links(std::uint32_t id, int level) const noexcept {
    if (level == 0) return links0(id);
    return upper_[id].data() + static_cast<std::size_t>(level - 1) * (max_m_ + 1);
}

std::vector<std::uint32_t> HnswIndex::neighbors(std::uint32_t id, int level) const {
    if (id >= count_ || level > levels_[id]) return {};
    const std::uint32_t* l = links(id, level);
    return {l + 1, l + 1 + l[0]};
}

std::uint32_t HnswIndex::greedy_descend(const float* q, std::uint32_t entry, int from_level, int to_level) const {
    std::uint32_t cur = entry;
    float cur_d = dist(q, cur);
    for (int level = from_level; level >= to_level; --level) {
        for (bool changed = true; changed;) {
            changed = false;
            const std::uint32_t* l = links(cur, level);
            for (std::uint32_t i = 1; i <= l[0]; ++i) {
                const float d = dist(q, l[i]);
                if (d < cur_d) {
                    cur_d = d;
                    cur = l[i];
                    changed = true;
                }
            }
        }
    }
    return cur;
}

std::vector<Neighbor> HnswIndex::search_layer(const float* q, std::uint32_t entry, std::size_t ef, int level,
                                              Visited& visited) const {
    visited.reset(count_);
    visited.test_and_set(entry);
    const Neighbor first{dist(q, entry), entry};
    // candidates: closest first (min-heap); results: farthest first (max-heap) holding the best ef.
    std::priority_queue<Neighbor, std::vector<Neighbor>, std::greater<Neighbor>> candidates;
    std::vector<Neighbor> results;
    results.reserve(ef + 1);
    candidates.push(first);
    results.push_back(first);
    while (!candidates.empty()) {
        const Neighbor c = candidates.top();
        // Every remaining candidate is farther than the worst result: nothing left can improve it.
        if (c.distance > results.front().distance && results.size() >= ef) break;
        candidates.pop();
        const std::uint32_t* l = links(c.id, level);
        for (std::uint32_t i = 1; i <= l[0]; ++i) {
            const std::uint32_t n = l[i];
            if (visited.test_and_set(n)) continue;
            const float d = dist(q, n);
            if (results.size() < ef || d < results.front().distance) {
                candidates.push({d, n});
                results.push_back({d, n});
                std::push_heap(results.begin(), results.end());
                if (results.size() > ef) {
                    std::pop_heap(results.begin(), results.end());
                    results.pop_back();
                }
            }
        }
    }
    return results;
}

void HnswIndex::select_neighbors(std::vector<Neighbor>& candidates, std::size_t m) const {
    std::sort(candidates.begin(), candidates.end());
    if (candidates.size() <= m) return;
    std::vector<Neighbor> kept;
    kept.reserve(m);
    for (const Neighbor& c : candidates) {
        if (kept.size() >= m) break;
        bool diverse = true;
        for (const Neighbor& k : kept) {
            if (dist_(vectors_.row(c.id), vectors_.row(k.id), dim_) < c.distance) {
                diverse = false;  // c is closer to an already kept neighbour than to the base point
                break;
            }
        }
        if (diverse) kept.push_back(c);
    }
    candidates.swap(kept);
}

void HnswIndex::connect(std::uint32_t id, int level, std::vector<Neighbor>& candidates) {
    select_neighbors(candidates, max_m_);
    std::uint32_t* mine = links(id, level);
    mine[0] = static_cast<std::uint32_t>(candidates.size());
    for (std::size_t i = 0; i < candidates.size(); ++i) mine[i + 1] = candidates[i].id;

    const std::size_t cap = link_capacity(level);
    std::vector<Neighbor> pool;
    for (const Neighbor& nb : candidates) {
        std::uint32_t* theirs = links(nb.id, level);
        if (theirs[0] < cap) {
            theirs[++theirs[0]] = id;
            continue;
        }
        // Full: re-select among the old links plus the new node, by distance from the neighbour.
        const float* base = vectors_.row(nb.id);
        pool.clear();
        pool.push_back({nb.distance, id});
        for (std::uint32_t i = 1; i <= theirs[0]; ++i)
            pool.push_back({dist_(base, vectors_.row(theirs[i]), dim_), theirs[i]});
        select_neighbors(pool, cap);
        theirs[0] = static_cast<std::uint32_t>(pool.size());
        for (std::size_t i = 0; i < pool.size(); ++i) theirs[i + 1] = pool[i].id;
    }
}

std::uint32_t HnswIndex::add(const float* vec) {
    if (count_ >= capacity_) throw std::length_error("HNSW index is full");
    const auto id = static_cast<std::uint32_t>(count_);
    float* v = vectors_.row(id);
    std::memcpy(v, vec, dim_ * sizeof(float));
    if (metric_ == Metric::kCosine) normalize(v, dim_);

    const int level = random_level();
    levels_[id] = level;
    upper_[id].assign(static_cast<std::size_t>(level) * (max_m_ + 1), 0);
    links0(id)[0] = 0;
    ++count_;

    if (max_level_ < 0) {  // first node
        entry_ = id;
        max_level_ = level;
        return id;
    }
    std::uint32_t cur = entry_;
    if (level < max_level_) cur = greedy_descend(v, cur, max_level_, level + 1);
    for (int lc = std::min(level, max_level_); lc >= 0; --lc) {
        std::vector<Neighbor> found = search_layer(v, cur, params_.ef_construction, lc, build_visited_);
        cur = std::min_element(found.begin(), found.end())->id;
        connect(id, lc, found);
    }
    if (level > max_level_) {
        entry_ = id;
        max_level_ = level;
    }
    return id;
}

std::vector<Neighbor> HnswIndex::search(const float* query, std::size_t k, std::size_t ef) const {
    if (count_ == 0 || k == 0) return {};
    std::vector<float> normalized;
    if (metric_ == Metric::kCosine) {
        normalized.assign(query, query + dim_);
        normalize(normalized.data(), dim_);
        query = normalized.data();
    }
    thread_local Visited visited;
    const std::uint32_t start = max_level_ > 0 ? greedy_descend(query, entry_, max_level_, 1) : entry_;
    std::vector<Neighbor> found = search_layer(query, start, std::max(ef, k), 0, visited);
    std::sort(found.begin(), found.end());
    if (found.size() > k) found.resize(k);
    return found;
}

HnswStats HnswIndex::stats() const {
    HnswStats s;
    s.nodes = count_;
    s.max_level = max_level_;
    for (std::uint32_t id = 0; id < count_; ++id) {
        s.level0_edges += links0(id)[0];
        for (int l = 1; l <= levels_[id]; ++l) s.upper_edges += links(id, l)[0];
    }
    s.memory_bytes = count_ * dim_ * sizeof(float) + count_ * (max_m0_ + 1) * sizeof(std::uint32_t);
    for (std::uint32_t id = 0; id < count_; ++id) s.memory_bytes += upper_[id].size() * sizeof(std::uint32_t);
    return s;
}

std::string HnswIndex::check_invariants() const {
    for (std::uint32_t id = 0; id < count_; ++id) {
        for (int level = 0; level <= levels_[id]; ++level) {
            const std::uint32_t* l = links(id, level);
            const std::string where = "node " + std::to_string(id) + " level " + std::to_string(level);
            if (l[0] > link_capacity(level)) return where + ": too many links";
            std::vector<std::uint32_t> seen(l + 1, l + 1 + l[0]);
            std::sort(seen.begin(), seen.end());
            if (std::adjacent_find(seen.begin(), seen.end()) != seen.end()) return where + ": duplicate link";
            for (std::uint32_t n : seen) {
                if (n >= count_) return where + ": link to missing node " + std::to_string(n);
                if (n == id) return where + ": self-link";
                if (levels_[n] < level) return where + ": link to node " + std::to_string(n) + " absent from this level";
            }
        }
    }
    if (count_ > 0 && levels_[entry_] != max_level_) return "entry point is not on the top level";
    return {};
}

double HnswIndex::reachable_fraction() const {
    if (count_ == 0) return 1.0;
    std::vector<char> seen(count_, 0);
    std::vector<std::uint32_t> stack{entry_};
    seen[entry_] = 1;
    std::size_t reached = 1;
    while (!stack.empty()) {
        const std::uint32_t id = stack.back();
        stack.pop_back();
        const std::uint32_t* l = links0(id);
        for (std::uint32_t i = 1; i <= l[0]; ++i) {
            if (!seen[l[i]]) {
                seen[l[i]] = 1;
                ++reached;
                stack.push_back(l[i]);
            }
        }
    }
    return static_cast<double>(reached) / static_cast<double>(count_);
}

}  // namespace vecdex
