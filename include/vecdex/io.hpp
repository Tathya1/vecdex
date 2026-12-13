// Readers and writers for the TEXMEX vector formats used by SIFT1M/GIST1M and ANN-Benchmarks
// conversions: every vector is stored as a little-endian int32 dimension followed by its components
// (float32 in .fvecs, int32 in .ivecs, uint8 in .bvecs).
#pragma once

#include <cstddef>
#include <limits>
#include <string>

#include "vecdex/matrix.hpp"

namespace vecdex {

// Read at most `max_rows` vectors. Throws std::runtime_error on a malformed or inconsistent file.
Matrix read_fvecs(const std::string& path, std::size_t max_rows = std::numeric_limits<std::size_t>::max());
Matrix read_bvecs(const std::string& path, std::size_t max_rows = std::numeric_limits<std::size_t>::max());
IdMatrix read_ivecs(const std::string& path, std::size_t max_rows = std::numeric_limits<std::size_t>::max());

// Dispatch on the extension (.fvecs or .bvecs).
Matrix read_vectors(const std::string& path, std::size_t max_rows = std::numeric_limits<std::size_t>::max());

void write_fvecs(const std::string& path, const Matrix& m);
void write_ivecs(const std::string& path, const IdMatrix& m);

}  // namespace vecdex
