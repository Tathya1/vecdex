#include "vecdex/hnsw.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>

namespace vecdex {
namespace {

// Link counts and ids are shared between lock-free readers and locked writers, so every access
// goes through std::atomic_ref. On x86 these compile to plain loads and stores.
inline std::uint32_t atomic_load(const std::uint32_t& x) noexcept {
    return std::atomic_ref<std::uint32_t>(const_cast<std::uint32_t&>(x)).load(std::memory_order_acquire);
}
inline void atomic_store(std::uint32_t& x, std::uint32_t v) noexcept {
    std::atomic_ref<std::uint32_t>(x).store(v, std::memory_order_release);
}

// Writes `ids` into a [count][ids...] list. Ids first, then the count: a reader that sees the new
// count also sees ids at least as new as the ones it covers.
void write_list(std::uint32_t* list, const std::vector<Neighbor>& ids) noexcept {
    for (std::size_t i = 0; i < ids.size(); ++i) atomic_store(list[i + 1], ids[i].id);
    atomic_store(list[0], static_cast<std::uint32_t>(ids.size()));
}

}  // namespace

void HnswIndex::Visited::reset(std::size_t n) {
    if (tags.size() < n) tags.resize(n, 0);
    if (++epoch == 0) {  // wrapped: stale tags could now look current
        std::fill(tags.begin(), tags.end(), 0);
        epoch = 1;
    }
}

HnswIndex::HnswIndex(std::size_t dim, Metric metric, std::size_t capacity, HnswParams params)
    : HnswIndex(dim, metric, capacity, params, NoAlloc{}) {
    vectors_ = Matrix(capacity, dim);
    level0_.assign(capacity * (max_m0_ + 1), 0);
    vec_ = vectors_.data();
    l0_ = level0_.data();
}

HnswIndex::HnswIndex(std::size_t dim, Metric metric, std::size_t capacity, HnswParams params, NoAlloc)
    : dim_(dim),
      metric_(metric),
      dist_(distance_fn(metric)),
      params_(params),
      capacity_(capacity),
      max_m_(params.m),
      max_m0_(2 * params.m),
      level_mult_(1.0 / std::log(static_cast<double>(std::max<std::size_t>(params.m, 2)))),
      levels_(capacity, 0),
      upper_(capacity),
      stripes_(std::make_unique<std::mutex[]>(kStripes)),
      deleted_(capacity, 0) {
    if (dim == 0) throw std::invalid_argument("dimension must be positive");
    if (params.m < 2) throw std::invalid_argument("m must be at least 2");
    if (capacity >= UINT32_MAX) throw std::invalid_argument("capacity must fit 32-bit ids");
}

void HnswIndex::require_writable(const char* what) const {
    if (mapping_) throw std::logic_error(std::string(what) + " on a read-only (memory-mapped) index");
}

int HnswIndex::level_for(std::uint32_t id) const noexcept {
    // A hash of (seed, id) rather than a shared generator, so a node's level does not depend on
    // which thread inserts it or when. level = floor(-ln(u) * mL), mL = 1 / ln(M), as in the paper.
    std::uint64_t z = params_.seed + 0x9E3779B97F4A7C15ull * (std::uint64_t(id) + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const double u = (static_cast<double>(z >> 11) + 1.0) * 0x1.0p-53;  // (0, 1]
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
    if (id >= size() || level > levels_[id]) return {};
    const std::uint32_t* l = links(id, level);
    std::vector<std::uint32_t> out(atomic_load(l[0]));
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = atomic_load(l[i + 1]);
    return out;
}

template <typename Dist>
std::uint32_t HnswIndex::greedy_descend(Dist&& dist_to, std::uint32_t entry, int from_level, int to_level) const {
    std::uint32_t cur = entry;
    float cur_d = dist_to(cur);
    for (int level = from_level; level >= to_level; --level) {
        for (bool changed = true; changed;) {
            changed = false;
            const std::uint32_t* l = links(cur, level);
            const std::uint32_t cnt = atomic_load(l[0]);
            for (std::uint32_t i = 1; i <= cnt; ++i) {
                const std::uint32_t n = atomic_load(l[i]);
                const float d = dist_to(n);
                if (d < cur_d) {
                    cur_d = d;
                    cur = n;
                    changed = true;
                }
            }
        }
    }
    return cur;
}

template <int Prefetch, bool SkipDeleted, typename Dist, typename Row>
std::vector<Neighbor> HnswIndex::search_layer(Dist&& dist_to, [[maybe_unused]] Row&& row_of,
                                              [[maybe_unused]] std::size_t row_bytes, std::uint32_t entry,
                                              std::size_t ef, int level, Visited& visited) const {
    visited.reset(capacity_);
    visited.test_and_set(entry);
    const Neighbor first{dist_to(entry), entry};
    // candidates: closest first (min-heap); results: farthest first (max-heap) holding the best ef.
    std::priority_queue<Neighbor, std::vector<Neighbor>, std::greater<Neighbor>> candidates;
    std::vector<Neighbor> results;
    results.reserve(ef + 1);
    candidates.push(first);
    if (!SkipDeleted || !is_deleted(entry)) results.push_back(first);
    while (!candidates.empty()) {
        const Neighbor c = candidates.top();
        // Every remaining candidate is farther than the worst result: nothing left can improve it.
        if (results.size() >= ef && c.distance > results.front().distance) break;
        candidates.pop();
        const std::uint32_t* l = links(c.id, level);
        const std::uint32_t cnt = atomic_load(l[0]);
        for (std::uint32_t i = 1; i <= cnt; ++i) {
            const std::uint32_t n = atomic_load(l[i]);
            if constexpr (Prefetch > 0) {
                if (i < cnt) {
                    const std::uint32_t next = atomic_load(l[i + 1]);
                    __builtin_prefetch(visited.tags.data() + next);
                    const char* p = static_cast<const char*>(row_of(next));
                    if constexpr (Prefetch == 1) {
                        __builtin_prefetch(p);
                    } else {
                        for (std::size_t off = 0; off < row_bytes; off += 64) __builtin_prefetch(p + off);
                    }
                }
            }
            if (visited.test_and_set(n)) continue;
            const float d = dist_to(n);
            if (results.size() < ef || d < results.front().distance) {
                candidates.push({d, n});
                if (SkipDeleted && is_deleted(n)) continue;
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

template <typename Dist, typename Row>
std::vector<Neighbor> HnswIndex::search_level0(Dist&& dist_to, Row&& row_of, std::size_t row_bytes,
                                               std::uint32_t entry, std::size_t ef, Visited& visited) const {
    if (deleted_count() > 0) {
        switch (prefetch_) {
            case 1: return search_layer<1, true>(dist_to, row_of, row_bytes, entry, ef, 0, visited);
            case 2: return search_layer<2, true>(dist_to, row_of, row_bytes, entry, ef, 0, visited);
            default: return search_layer<0, true>(dist_to, row_of, row_bytes, entry, ef, 0, visited);
        }
    }
    switch (prefetch_) {
        case 1: return search_layer<1>(dist_to, row_of, row_bytes, entry, ef, 0, visited);
        case 2: return search_layer<2>(dist_to, row_of, row_bytes, entry, ef, 0, visited);
        default: return search_layer<0>(dist_to, row_of, row_bytes, entry, ef, 0, visited);
    }
}

bool HnswIndex::mark_deleted(std::uint32_t id) {
    require_writable("mark_deleted()");
    if (id >= size()) throw std::out_of_range("mark_deleted(): no node " + std::to_string(id));
    std::atomic_ref<std::uint8_t> flag(deleted_[id]);
    if (flag.exchange(1, std::memory_order_acq_rel) != 0) return false;
    deleted_count_.fetch_add(1, std::memory_order_acq_rel);
    return true;
}

void HnswIndex::set_search_prefetch(int mode) {
    if (mode < 0 || mode > 2) throw std::invalid_argument("prefetch mode must be 0, 1 or 2");
    prefetch_ = mode;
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
            if (dist_(vec(c.id), vec(k.id), dim_) < c.distance) {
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
    const std::size_t cap = link_capacity(level);
    {
        std::lock_guard<std::mutex> guard(lock_for(id));
        std::uint32_t* mine = links(id, level);
        const std::uint32_t cnt = atomic_load(mine[0]);
        if (cnt == 0) {
            write_list(mine, candidates);
        } else {
            // Another thread linked to this node on this level before we got here: it reached us
            // through a higher level, where we were already published, and added its back-link
            // to our still-empty list. Overwriting the list would drop that link (and could leave
            // the other node unreachable), so merge it in.
            std::vector<Neighbor> merged = candidates;
            const float* self = vec(id);
            for (std::uint32_t i = 1; i <= cnt; ++i) {
                const std::uint32_t n = atomic_load(mine[i]);
                bool present = false;
                for (const Neighbor& c : candidates) present = present || c.id == n;
                if (!present) merged.push_back({dist_(self, vec(n), dim_), n});
            }
            select_neighbors(merged, cap);
            write_list(mine, merged);
        }
    }
    std::vector<Neighbor> pool;
    for (const Neighbor& nb : candidates) {
        std::lock_guard<std::mutex> guard(lock_for(nb.id));
        std::uint32_t* theirs = links(nb.id, level);
        const std::uint32_t cnt = atomic_load(theirs[0]);
        if (cnt < cap) {
            // Publishing `id` here is what makes the new node reachable on this level: its vector
            // and level were written before, so the release store orders them for readers.
            atomic_store(theirs[cnt + 1], id);
            atomic_store(theirs[0], cnt + 1);
            continue;
        }
        // Full: re-select among the old links plus the new node, by distance from the neighbour.
        const float* base = vec(nb.id);
        pool.clear();
        pool.push_back({nb.distance, id});
        for (std::uint32_t i = 1; i <= cnt; ++i) {
            const std::uint32_t n = atomic_load(theirs[i]);
            pool.push_back({dist_(base, vec(n), dim_), n});
        }
        select_neighbors(pool, cap);
        write_list(theirs, pool);
    }
}

std::uint32_t HnswIndex::add(const float* v) {
    require_writable("add()");
    if (full_dropped_) throw std::logic_error("add() after drop_full_vectors()");
    const std::size_t id = next_id_.fetch_add(1, std::memory_order_acq_rel);
    if (id >= capacity_) throw std::length_error("HNSW index is full");
    insert(static_cast<std::uint32_t>(id), v);
    return static_cast<std::uint32_t>(id);
}

void HnswIndex::build(const Matrix& data, unsigned threads) {
    require_writable("build()");
    if (next_id_.load() != 0) throw std::logic_error("build() needs an empty index");
    if (data.dim() != dim_) throw std::invalid_argument("dimension mismatch");
    if (data.rows() > capacity_) throw std::length_error("more rows than capacity");
    if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
    next_id_.store(data.rows(), std::memory_order_release);  // ids are the row numbers
    std::atomic<std::size_t> next_row{0};
    auto work = [&] {
        for (std::size_t r; (r = next_row.fetch_add(1, std::memory_order_relaxed)) < data.rows();)
            insert(static_cast<std::uint32_t>(r), data.row(r));
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
}

void HnswIndex::insert(std::uint32_t id, const float* src) {
    float* v = vec(id);
    std::memcpy(v, src, dim_ * sizeof(float));
    if (metric_ == Metric::kCosine) normalize(v, dim_);
    const int level = level_for(id);
    levels_[id] = level;
    upper_[id].assign(static_cast<std::size_t>(level) * (max_m_ + 1), 0);
    // links0(id) is already zero: storage is zero-initialised and ids are never reused.

    std::uint64_t e = entry_.load(std::memory_order_acquire);
    std::unique_lock<std::mutex> top(top_mutex_, std::defer_lock);
    if (level > entry_level(e)) {
        // This node may become the new entry point (or the first node): insert it under the global
        // lock, re-reading the entry once we hold it.
        top.lock();
        e = entry_.load(std::memory_order_acquire);
        if (entry_level(e) < 0) {
            entry_.store(pack(id, level), std::memory_order_release);
            return;
        }
    }
    const int top_level = entry_level(e);
    std::uint32_t cur = entry_id(e);
    thread_local Visited visited;
    auto to_v = [this, v](std::uint32_t n) { return dist(v, n); };
    if (level < top_level) cur = greedy_descend(to_v, cur, top_level, level + 1);
    for (int lc = std::min(level, top_level); lc >= 0; --lc) {
        std::vector<Neighbor> found =
            search_layer(to_v, [](std::uint32_t) { return nullptr; }, 0, cur, params_.ef_construction, lc, visited);
        cur = std::min_element(found.begin(), found.end())->id;
        connect(id, lc, found);
    }
    if (level > top_level) entry_.store(pack(id, level), std::memory_order_release);
}

std::vector<Neighbor> HnswIndex::search(const float* query, std::size_t k, std::size_t ef) const {
    if (full_dropped_) throw std::logic_error("search() after drop_full_vectors(): use search_quantized");
    const std::uint64_t e = entry_.load(std::memory_order_acquire);
    if (entry_level(e) < 0 || k == 0) return {};
    std::vector<float> normalized;
    if (metric_ == Metric::kCosine) {
        normalized.assign(query, query + dim_);
        normalize(normalized.data(), dim_);
        query = normalized.data();
    }
    thread_local Visited visited;
    auto to_q = [this, query](std::uint32_t n) { return dist(query, n); };
    const int top_level = entry_level(e);
    const std::uint32_t start = top_level > 0 ? greedy_descend(to_q, entry_id(e), top_level, 1) : entry_id(e);
    auto row = [this](std::uint32_t n) { return static_cast<const void*>(vec(n)); };
    std::vector<Neighbor> found = search_level0(to_q, row, dim_ * sizeof(float), start, std::max(ef, k), visited);
    std::sort(found.begin(), found.end());
    if (found.size() > k) found.resize(k);
    return found;
}

std::size_t HnswIndex::search_cost(const float* query, std::size_t k, std::size_t ef) const {
    if (full_dropped_) throw std::logic_error("search_cost() after drop_full_vectors()");
    const std::uint64_t e = entry_.load(std::memory_order_acquire);
    if (entry_level(e) < 0 || k == 0) return 0;
    std::vector<float> normalized;
    if (metric_ == Metric::kCosine) {
        normalized.assign(query, query + dim_);
        normalize(normalized.data(), dim_);
        query = normalized.data();
    }
    std::size_t evals = 0;
    auto to_q = [this, query, &evals](std::uint32_t n) {
        ++evals;
        return dist(query, n);
    };
    Visited visited;
    const int top_level = entry_level(e);
    const std::uint32_t start = top_level > 0 ? greedy_descend(to_q, entry_id(e), top_level, 1) : entry_id(e);
    search_layer(to_q, [](std::uint32_t) { return nullptr; }, 0, start, std::max(ef, k), 0, visited);
    return evals;
}

void HnswIndex::quantize() {
    require_writable("quantize()");
    if (full_dropped_) throw std::logic_error("quantize() after drop_full_vectors()");
    const std::size_t n = size();
    if (n == 0) throw std::logic_error("quantize() on an empty index");
    // Train on the stored (for cosine: already normalised) vectors in place. A copy here used to
    // raise peak RSS by 554 MiB in the SIFT1M int8 runs.
    quantizer_ = ScalarQuantizer(vec_, n, dim_);
    codes_.assign(n * dim_, 0);
    for (std::size_t i = 0; i < n; ++i) quantizer_.encode(vec(static_cast<std::uint32_t>(i)), codes_.data() + i * dim_);
    code_ = codes_.data();
    coded_ = n;
}

void HnswIndex::drop_full_vectors() {
    if (!quantized()) throw std::logic_error("drop_full_vectors() before quantize()");
    vectors_ = Matrix();
    vec_ = nullptr;
    full_dropped_ = true;
}

std::vector<Neighbor> HnswIndex::search_quantized(const float* query, std::size_t k, std::size_t ef,
                                                  std::size_t rerank) const {
    if (!quantized()) throw std::logic_error("search_quantized() before quantize()");
    if (rerank > 0 && full_dropped_) throw std::logic_error("re-ranking needs the full vectors");
    const std::uint64_t e = entry_.load(std::memory_order_acquire);
    if (entry_level(e) < 0 || k == 0) return {};
    std::vector<float> normalized;
    if (metric_ == Metric::kCosine) {
        normalized.assign(query, query + dim_);
        normalize(normalized.data(), dim_);
        query = normalized.data();
    }
    const ScalarQuantizer::Query prepared = quantizer_.prepare(query, metric_);
    const std::size_t coded = coded_;
    auto to_q = [&](std::uint32_t n) {
        // A node inserted after quantize() has no code: rank it last rather than read past the end.
        return n < coded ? quantizer_.distance(prepared, code_ + std::size_t(n) * dim_)
                         : std::numeric_limits<float>::infinity();
    };
    thread_local Visited visited;
    const int top_level = entry_level(e);
    const std::uint32_t start = top_level > 0 ? greedy_descend(to_q, entry_id(e), top_level, 1) : entry_id(e);
    auto row = [&](std::uint32_t n) {
        return static_cast<const void*>(code_ + (n < coded ? std::size_t(n) * dim_ : 0));
    };
    std::vector<Neighbor> found = search_level0(to_q, row, dim_, start, std::max({ef, k, rerank}), visited);
    std::sort(found.begin(), found.end());
    if (rerank > 0) {
        // Exact distances for the best `rerank` approximate candidates, then the top k of those.
        found.resize(std::min(found.size(), std::max(rerank, k)));
        for (Neighbor& nb : found) nb.distance = dist(query, nb.id);
        std::sort(found.begin(), found.end());
    }
    if (found.size() > k) found.resize(k);
    return found;
}

HnswStats HnswIndex::stats() const {
    HnswStats s;
    const std::size_t n = size();
    s.nodes = n;
    s.max_level = entry_level(entry_.load(std::memory_order_acquire));
    for (std::uint32_t id = 0; id < n; ++id) {
        s.level0_edges += atomic_load(links0(id)[0]);
        for (int l = 1; l <= levels_[id]; ++l) s.upper_edges += atomic_load(links(id, l)[0]);
    }
    s.vector_bytes = full_dropped_ ? 0 : n * dim_ * sizeof(float);
    s.code_bytes = coded_ * dim_;
    s.deleted = deleted_count();
    s.link_bytes = n * (max_m0_ + 1) * sizeof(std::uint32_t);
    for (std::uint32_t id = 0; id < n; ++id) s.link_bytes += upper_[id].size() * sizeof(std::uint32_t);
    s.memory_bytes = s.vector_bytes + s.code_bytes + s.link_bytes;
    return s;
}

std::string HnswIndex::check_invariants() const {
    const std::size_t n = size();
    for (std::uint32_t id = 0; id < n; ++id) {
        for (int level = 0; level <= levels_[id]; ++level) {
            const std::string where = "node " + std::to_string(id) + " level " + std::to_string(level);
            std::vector<std::uint32_t> seen = neighbors(id, level);
            if (seen.size() > link_capacity(level)) return where + ": too many links";
            std::sort(seen.begin(), seen.end());
            if (std::adjacent_find(seen.begin(), seen.end()) != seen.end()) return where + ": duplicate link";
            for (std::uint32_t nb : seen) {
                if (nb >= n) return where + ": link to missing node " + std::to_string(nb);
                if (nb == id) return where + ": self-link";
                if (levels_[nb] < level) return where + ": link to node " + std::to_string(nb) + " absent from this level";
            }
        }
    }
    const std::uint64_t e = entry_.load(std::memory_order_acquire);
    if (n > 0 && levels_[entry_id(e)] != entry_level(e)) return "entry point is not on the top level";
    return {};
}

double HnswIndex::reachable_fraction() const {
    const std::size_t n = size();
    if (n == 0) return 1.0;
    const std::uint32_t entry = entry_id(entry_.load(std::memory_order_acquire));
    std::vector<char> seen(n, 0);
    std::vector<std::uint32_t> stack{entry};
    seen[entry] = 1;
    std::size_t reached = 1;
    while (!stack.empty()) {
        const std::uint32_t id = stack.back();
        stack.pop_back();
        for (std::uint32_t nb : neighbors(id, 0)) {
            if (!seen[nb]) {
                seen[nb] = 1;
                ++reached;
                stack.push_back(nb);
            }
        }
    }
    return static_cast<double>(reached) / static_cast<double>(n);
}

}  // namespace vecdex
