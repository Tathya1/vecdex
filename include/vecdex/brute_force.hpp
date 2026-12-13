// Exact search: the ground truth every approximate result is scored against.
#pragma once

#include <cstddef>
#include <vector>

#include "vecdex/distance.hpp"
#include "vecdex/matrix.hpp"
#include "vecdex/topk.hpp"

namespace vecdex {

// The k nearest rows of `base` to `query` under `metric`, closest first. For kCosine the caller
// passes vectors that are already normalised.
std::vector<Neighbor> brute_force_search(const Matrix& base, const float* query, std::size_t k, Metric metric,
                                         Isa isa = Isa::kAuto);

// Exact k-NN ids for every query, split across `threads` threads (0 = hardware concurrency).
IdMatrix ground_truth(const Matrix& base, const Matrix& queries, std::size_t k, Metric metric,
                      unsigned threads = 0);

// Mean fraction of each truth row's first k ids that appear among the first k ids of `found`.
double recall_at_k(const IdMatrix& found, const IdMatrix& truth, std::size_t k);

}  // namespace vecdex
