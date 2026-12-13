// Hierarchical Navigable Small World graph (Malkov & Yashunin, "Efficient and robust approximate
// nearest neighbor search using Hierarchical Navigable Small World graphs", 2016/2018).
//
// Each vector is a node. Node levels are drawn from an exponential distribution, so level L holds
// roughly N / M^L nodes; a search descends greedily through the sparse upper levels to a good entry
// point and then runs a best-first beam search (width ef) on level 0, where every node lives.
//
// Memory layout: level-0 links, the part every query touches, are one flat array with a fixed slot
// per node ([count][id x max_m0]); the rare upper-level links are per-node vectors.
//
// Thread safety (this milestone): add() is single-writer; search() is safe to call concurrently
// with other search() calls but not with add().
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "vecdex/distance.hpp"
#include "vecdex/matrix.hpp"
#include "vecdex/topk.hpp"

namespace vecdex {

struct HnswParams {
    std::size_t m = 16;                 // links per node on upper levels; level 0 gets 2*m
    std::size_t ef_construction = 200;  // beam width while inserting
    std::uint64_t seed = 100;           // level draws
};

struct HnswStats {
    std::size_t nodes = 0;
    int max_level = -1;
    std::size_t level0_edges = 0;
    std::size_t upper_edges = 0;
    std::size_t memory_bytes = 0;  // vectors + links
};

class HnswIndex {
public:
    // `capacity` bounds the number of vectors (storage is allocated once, so ids and pointers stay
    // stable while the graph grows).
    HnswIndex(std::size_t dim, Metric metric, std::size_t capacity, HnswParams params = {});

    // Inserts a vector and returns its id (ids are 0, 1, 2, ... in insertion order). For kCosine the
    // vector is normalised on the way in. Throws std::length_error when the index is full.
    std::uint32_t add(const float* vec);

    // The (approximately) k nearest vectors, closest first. ef >= k is the beam width: larger is
    // slower and more accurate. Thread-safe with respect to other searches.
    std::vector<Neighbor> search(const float* query, std::size_t k, std::size_t ef) const;

    std::size_t size() const noexcept { return count_; }
    std::size_t dim() const noexcept { return dim_; }
    Metric metric() const noexcept { return metric_; }
    const HnswParams& params() const noexcept { return params_; }
    HnswStats stats() const;

    // Structural checks used by the tests: link counts within bounds, no self-links or duplicates,
    // ids in range, and upper-level links only between nodes that exist on that level. Returns an
    // empty string if all hold.
    std::string check_invariants() const;
    // Fraction of nodes reachable from the entry point over level-0 links. The pruning heuristic can
    // in principle cut a node off; this measures how often it does.
    double reachable_fraction() const;

    // Read access for tests and tools.
    const float* vector(std::uint32_t id) const noexcept { return vectors_.row(id); }
    int level(std::uint32_t id) const noexcept { return levels_[id]; }
    std::vector<std::uint32_t> neighbors(std::uint32_t id, int level) const;

private:
    // Visited-set: a tag per node compared with the current epoch, so starting a search costs O(1)
    // instead of clearing an N-sized array. Each search thread gets its own.
public:
    struct Visited {
        std::vector<std::uint32_t> tags;
        std::uint32_t epoch = 0;
        void reset(std::size_t n);
        bool test_and_set(std::uint32_t id) noexcept {
            if (tags[id] == epoch) return true;
            tags[id] = epoch;
            return false;
        }
    };

private:

    float dist(const float* a, std::uint32_t id) const noexcept { return dist_(a, vectors_.row(id), dim_); }
    int random_level();
    std::uint32_t* links0(std::uint32_t id) noexcept { return level0_.data() + std::size_t(id) * (max_m0_ + 1); }
    const std::uint32_t* links0(std::uint32_t id) const noexcept {
        return level0_.data() + std::size_t(id) * (max_m0_ + 1);
    }
    // Link list of `id` on `level` as {count pointer, data pointer, capacity}.
    // A node's link list on one level is stored as [count][id x capacity].
    std::uint32_t* links(std::uint32_t id, int level) noexcept;
    const std::uint32_t* links(std::uint32_t id, int level) const noexcept;
    std::size_t link_capacity(int level) const noexcept { return level == 0 ? max_m0_ : max_m_; }

    std::uint32_t greedy_descend(const float* q, std::uint32_t entry, int from_level, int to_level) const;
    // Best-first search on one level; returns up to ef nearest, unsorted (as a max-heap).
    std::vector<Neighbor> search_layer(const float* q, std::uint32_t entry, std::size_t ef, int level,
                                       Visited& visited) const;
    // The neighbour-selection heuristic (Algorithm 4 of the paper): keep a candidate only if it is
    // closer to the base point than to every neighbour already kept. It spreads links across
    // directions instead of clustering them, which keeps the graph navigable on clustered data.
    void select_neighbors(std::vector<Neighbor>& candidates, std::size_t m) const;
    void connect(std::uint32_t id, int level, std::vector<Neighbor>& candidates);

    std::size_t dim_;
    Metric metric_;
    DistanceFn dist_;
    HnswParams params_;
    std::size_t capacity_;
    std::size_t max_m_;
    std::size_t max_m0_;
    double level_mult_;
    std::uint64_t rng_state_;

    Matrix vectors_;
    std::vector<std::uint32_t> level0_;                       // capacity * (1 + max_m0)
    std::vector<int> levels_;                                 // per node
    std::vector<std::vector<std::uint32_t>> upper_;           // per node: levels 1..L, each [count][ids x max_m]
    std::size_t count_ = 0;
    std::uint32_t entry_ = 0;
    int max_level_ = -1;

    mutable Visited build_visited_;
};

}  // namespace vecdex
