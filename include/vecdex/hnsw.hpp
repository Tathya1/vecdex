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
// Thread safety: add() and search() may be called from any number of threads at once.
//  - Writers serialise per node: a node's link list is only modified under its lock (a striped
//    table of mutexes), and a writer holds one such lock at a time, so there is no lock ordering.
//  - Readers take no locks. Link counts and ids are read and written through std::atomic_ref
//    (acquire/release), and a node's vector and levels are written before its id is published into
//    any other node's list or as the entry point, so a reader that can see an id can see its data.
//    A reader may see a list in the middle of being rewritten; every id in it is still a valid,
//    fully published node, which is all an approximate search needs.
//  - A node whose level is above the current top level is inserted under a global lock, as in
//    hnswlib, so two new top-level nodes never race to become the entry point.
#pragma once

#include <cstddef>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "vecdex/distance.hpp"
#include "vecdex/matrix.hpp"
#include "vecdex/quantizer.hpp"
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
    std::size_t memory_bytes = 0;  // full vectors + codes + links
    std::size_t vector_bytes = 0;  // full-precision vectors (0 after drop_full_vectors)
    std::size_t code_bytes = 0;    // int8 codes (0 until quantize)
    std::size_t deleted = 0;       // nodes marked deleted (still in the graph, never returned)
    std::size_t link_bytes = 0;
};

class HnswIndex {
public:
    // `capacity` bounds the number of vectors (storage is allocated once, so ids and pointers stay
    // stable while the graph grows).
    HnswIndex(std::size_t dim, Metric metric, std::size_t capacity, HnswParams params = {});

    // Inserts a vector and returns its id (ids are 0, 1, 2, ... in the order add() is entered). For
    // kCosine the vector is normalised on the way in. Throws std::length_error when the index is full.
    std::uint32_t add(const float* v);

    // Inserts every row of `data` into an empty index with `threads` threads (0 = all cores); row i
    // gets id i. With more than one thread the graph depends on scheduling, so it is not
    // bit-for-bit reproducible, though its quality is the same.
    void build(const Matrix& data, unsigned threads = 0);

    // The (approximately) k nearest vectors, closest first. ef >= k is the beam width: larger is
    // slower and more accurate. Thread-safe with respect to other searches.
    std::vector<Neighbor> search(const float* query, std::size_t k, std::size_t ef) const;

    // Number of distance evaluations that search(query, k, ef) makes (greedy descent and level 0):
    // the same traversal without timing, so two graphs can be compared independently of how fast
    // the machine fetches their memory. For tools and tests.
    std::size_t search_cost(const float* query, std::size_t k, std::size_t ef) const;

    // ---- int8 quantization (quantizer.hpp) ----
    // Trains a scalar quantizer on the stored vectors and encodes them all. Call after inserting,
    // with no add() running; vectors added later are not encoded.
    void quantize();
    bool quantized() const noexcept { return coded_ > 0; }
    // Graph search over the int8 codes (beam width ef), then the best `rerank` candidates are
    // re-scored with the full-precision vectors and the top k returned. rerank = 0 skips re-ranking
    // (the distances returned are then approximate); otherwise rerank is raised to at least k.
    std::vector<Neighbor> search_quantized(const float* query, std::size_t k, std::size_t ef,
                                           std::size_t rerank) const;
    // Frees the full-precision vectors, leaving only the codes (4x less vector memory). Afterwards
    // only search_quantized(..., rerank = 0) works; add(), search() and re-ranking throw.
    void drop_full_vectors();
    bool has_full_vectors() const noexcept { return !full_dropped_; }

    // Software prefetching in the level-0 search loop (search() and search_quantized()):
    // 0 = none; 1 = while one neighbour is scored, prefetch the next neighbour's visited tag and the
    // first cache line of its vector or code (what hnswlib does); 2 (the default) = the same with
    // every cache line of the vector or code. Results do not depend on it. Set it while no search
    // is running. On Ada (Xeon E5-2640 v4, 1M-vector indexes) mode 2 gave +5..17% QPS for float
    // and +28..44% for int8 over mode 0 (results/prefetch.md).
    void set_search_prefetch(int mode);
    int search_prefetch() const noexcept { return prefetch_; }

    std::size_t size() const noexcept { return std::min(next_id_.load(std::memory_order_acquire), capacity_); }
    std::size_t dim() const noexcept { return dim_; }
    std::size_t capacity() const noexcept { return capacity_; }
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

    // ---- deletion ----
    // Marks a node deleted: searches stop returning it, but it stays in the graph as a waypoint (as in
    // hnswlib), so recall for the remaining nodes is unaffected; its memory is not reclaimed. Returns
    // false if it was already deleted. Thread-safe with searches and inserts. Throws std::out_of_range
    // for an id that was never added.
    bool mark_deleted(std::uint32_t id);
    bool is_deleted(std::uint32_t id) const noexcept {
        return std::atomic_ref<std::uint8_t>(const_cast<std::uint8_t&>(deleted_[id])).load(std::memory_order_acquire) != 0;
    }
    std::size_t deleted_count() const noexcept { return deleted_count_.load(std::memory_order_acquire); }

    // ---- persistence (persist.cpp) ----
    // Writes a snapshot: one file holding the vectors, the graph and (if quantized) the quantizer and
    // codes, each section 64-byte aligned and CRC32C-checked. It is written to `path`.tmp, fsynced
    // and renamed over `path` (then the directory is fsynced), so a crash leaves either the old
    // snapshot or the new one, never a torn file. Call with no add() running; searches may run.
    // `tag` is stored in the header and returned by load()/open_mmap() (DurableIndex keeps the log
    // position the snapshot covers there).
    void save(const std::string& path, std::uint64_t tag = 0) const;
    // Reads a snapshot into memory. The index can keep growing up to `capacity` (default: exactly
    // the snapshot's size). Throws std::runtime_error on a bad magic, version, size or checksum.
    static std::unique_ptr<HnswIndex> load(const std::string& path, std::size_t capacity = 0, std::uint64_t* tag = nullptr);
    // Opens a snapshot read-only with mmap: the vectors, level-0 links and codes are used in place
    // (shared through the page cache, nothing copied); only the per-node levels and the sparse upper
    // levels are read into memory. add(), build() and quantize() throw. With verify = false the
    // section checksums are skipped, so opening does not read the whole file.
    static std::unique_ptr<HnswIndex> open_mmap(const std::string& path, bool verify = true, std::uint64_t* tag = nullptr);
    bool read_only() const noexcept { return mapping_ != nullptr; }

    // Read access for tests and tools.
    const float* vector(std::uint32_t id) const noexcept { return vec(id); }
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

    struct NoAlloc {};
    HnswIndex(std::size_t dim, Metric metric, std::size_t capacity, HnswParams params, NoAlloc);
    // A read-only memory mapping of a snapshot file (open_mmap); unmapped on destruction.
    struct Mapping {
        void* addr = nullptr;
        std::size_t bytes = 0;
        Mapping(void* a, std::size_t b) noexcept : addr(a), bytes(b) {}
        Mapping(const Mapping&) = delete;
        Mapping& operator=(const Mapping&) = delete;
        ~Mapping();
    };

    const float* vec(std::uint32_t id) const noexcept { return vec_ + std::size_t(id) * dim_; }
    float* vec(std::uint32_t id) noexcept { return vec_ + std::size_t(id) * dim_; }
    float dist(const float* a, std::uint32_t id) const noexcept { return dist_(a, vec(id), dim_); }
    void require_writable(const char* what) const;
    // Snapshot loading helpers (persist.cpp).
    void read_levels(const char* levels, const char* upper, std::size_t n);
    void read_quantizer(const float* lo_scale_inv);
    void read_deleted(const char* flags, std::size_t n);
    int level_for(std::uint32_t id) const noexcept;
    void insert(std::uint32_t id, const float* src);
    std::mutex& lock_for(std::uint32_t id) const noexcept { return stripes_[id & (kStripes - 1)]; }
    // The entry point and top level, packed so readers get a consistent pair from one atomic load.
    static std::uint64_t pack(std::uint32_t id, int level) noexcept {
        return (std::uint64_t(std::uint32_t(level + 1)) << 32) | id;
    }
    static std::uint32_t entry_id(std::uint64_t e) noexcept { return std::uint32_t(e); }
    static int entry_level(std::uint64_t e) noexcept { return int(e >> 32) - 1; }  // -1: empty
    std::uint32_t* links0(std::uint32_t id) noexcept { return l0_ + std::size_t(id) * (max_m0_ + 1); }
    const std::uint32_t* links0(std::uint32_t id) const noexcept { return l0_ + std::size_t(id) * (max_m0_ + 1); }
    // Link list of `id` on `level` as {count pointer, data pointer, capacity}.
    // A node's link list on one level is stored as [count][id x capacity].
    std::uint32_t* links(std::uint32_t id, int level) noexcept;
    const std::uint32_t* links(std::uint32_t id, int level) const noexcept;
    std::size_t link_capacity(int level) const noexcept { return level == 0 ? max_m0_ : max_m_; }

    // Both take the distance as a callable `float(std::uint32_t id)`, so the same code walks the
    // graph with full-precision vectors or with int8 codes.
    template <typename Dist>
    std::uint32_t greedy_descend(Dist&& dist_to, std::uint32_t entry, int from_level, int to_level) const;
    // Best-first search on one level; returns up to ef nearest, unsorted (as a max-heap).
    // `row_of(id)` gives the address of id's vector or code (`row_bytes` long), used only by the
    // Prefetch modes of set_search_prefetch().
    // SkipDeleted: deleted nodes are still traversed (they keep the graph connected) but never
    // enter the results.
    template <int Prefetch = 0, bool SkipDeleted = false, typename Dist, typename Row>
    std::vector<Neighbor> search_layer(Dist&& dist_to, Row&& row_of, std::size_t row_bytes, std::uint32_t entry,
                                       std::size_t ef, int level, Visited& visited) const;
    template <typename Dist, typename Row>
    std::vector<Neighbor> search_level0(Dist&& dist_to, Row&& row_of, std::size_t row_bytes, std::uint32_t entry,
                                        std::size_t ef, Visited& visited) const;
    // The neighbour-selection heuristic (Algorithm 4 of the paper): keep a candidate only if it is
    // closer to the base point than to every neighbour already kept. It spreads links across
    // directions instead of clustering them, which keeps the graph navigable on clustered data.
    void select_neighbors(std::vector<Neighbor>& candidates, std::size_t m) const;
    void connect(std::uint32_t id, int level, std::vector<Neighbor>& candidates);

    static constexpr std::size_t kStripes = 4096;  // power of two

    std::size_t dim_;
    Metric metric_;
    DistanceFn dist_;
    HnswParams params_;
    std::size_t capacity_;
    std::size_t max_m_;
    std::size_t max_m0_;
    double level_mult_;

    Matrix vectors_;
    std::vector<std::uint32_t> level0_;                       // capacity * (1 + max_m0)
    std::vector<int> levels_;                                 // per node
    std::vector<std::vector<std::uint32_t>> upper_;           // per node: levels 1..L, each [count][ids x max_m]
    std::atomic<std::size_t> next_id_{0};
    std::atomic<std::uint64_t> entry_{0};  // pack(id, level); level -1 while empty
    std::mutex top_mutex_;                 // held while inserting a node above the top level
    std::unique_ptr<std::mutex[]> stripes_;

    ScalarQuantizer quantizer_;
    std::vector<std::uint8_t> codes_;  // size() * dim, after quantize()
    bool full_dropped_ = false;
    int prefetch_ = 2;

    // Where the vectors, level-0 links and codes live: the owned storage above, or a snapshot mapped
    // by open_mmap (then read-only). Every access goes through these.
    float* vec_ = nullptr;
    std::uint32_t* l0_ = nullptr;
    const std::uint8_t* code_ = nullptr;
    std::size_t coded_ = 0;  // vectors with a code
    std::unique_ptr<Mapping> mapping_;

    std::vector<std::uint8_t> deleted_;  // per node (capacity), 1 = deleted; atomic_ref access
    std::atomic<std::size_t> deleted_count_{0};
};

}  // namespace vecdex
