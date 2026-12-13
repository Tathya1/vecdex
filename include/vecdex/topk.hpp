// Bounded top-k selection: keeps the k smallest distances seen so far in a max-heap.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace vecdex {

struct Neighbor {
    float distance;
    std::uint32_t id;
    friend bool operator<(const Neighbor& a, const Neighbor& b) noexcept {
        return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
    }
    friend bool operator>(const Neighbor& a, const Neighbor& b) noexcept { return b < a; }
};

class TopK {
public:
    explicit TopK(std::size_t k) : k_(k) { heap_.reserve(k + 1); }

    std::size_t size() const noexcept { return heap_.size(); }
    bool full() const noexcept { return heap_.size() >= k_; }
    // Distance a candidate must beat to enter (infinity until k items are held).
    float bound() const noexcept {
        return full() ? heap_.front().distance : std::numeric_limits<float>::infinity();
    }

    void push(float distance, std::uint32_t id) {
        if (k_ == 0) return;
        Neighbor n{distance, id};
        if (!full()) {
            heap_.push_back(n);
            std::push_heap(heap_.begin(), heap_.end());
        } else if (n < heap_.front()) {
            std::pop_heap(heap_.begin(), heap_.end());
            heap_.back() = n;
            std::push_heap(heap_.begin(), heap_.end());
        }
    }

    // Sorted closest first; the TopK is left empty.
    std::vector<Neighbor> take_sorted() {
        std::sort_heap(heap_.begin(), heap_.end());
        return std::move(heap_);
    }

private:
    std::size_t k_;
    std::vector<Neighbor> heap_;
};

}  // namespace vecdex
