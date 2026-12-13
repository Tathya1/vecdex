#include "vecdex/matrix.hpp"

#include <cstdlib>
#include <cstring>
#include <new>

namespace vecdex {

void Matrix::Free::operator()(float* p) const noexcept { std::free(p); }

Matrix::Matrix(std::size_t rows, std::size_t dim) : rows_(rows), dim_(dim) {
    const std::size_t bytes = rows * dim * sizeof(float);
    if (bytes == 0) return;
    // aligned_alloc needs the size to be a multiple of the alignment.
    const std::size_t rounded = (bytes + 63) / 64 * 64;
    void* p = std::aligned_alloc(64, rounded);
    if (!p) throw std::bad_alloc();
    std::memset(p, 0, rounded);
    data_.reset(static_cast<float*>(p));
}

void Matrix::truncate(std::size_t rows) noexcept {
    if (rows < rows_) rows_ = rows;
}

}  // namespace vecdex
