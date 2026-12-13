// A dense row-major matrix of float vectors, 64-byte aligned so every row of a multiple-of-16
// dimension starts on a cache line.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace vecdex {

class Matrix {
public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t dim);  // zero-filled

    std::size_t rows() const noexcept { return rows_; }
    std::size_t dim() const noexcept { return dim_; }
    bool empty() const noexcept { return rows_ == 0; }

    float* row(std::size_t i) noexcept { return data_.get() + i * dim_; }
    const float* row(std::size_t i) const noexcept { return data_.get() + i * dim_; }
    std::span<const float> operator[](std::size_t i) const noexcept { return {row(i), dim_}; }

    float* data() noexcept { return data_.get(); }
    const float* data() const noexcept { return data_.get(); }

    // Keeps the first `rows` rows (rows <= this->rows()).
    void truncate(std::size_t rows) noexcept;

private:
    struct Free {
        void operator()(float* p) const noexcept;
    };
    std::size_t rows_ = 0;
    std::size_t dim_ = 0;
    std::unique_ptr<float[], Free> data_;
};

// Neighbour ids per query, `k` per row (an int matrix, as in .ivecs ground-truth files).
struct IdMatrix {
    std::size_t rows = 0;
    std::size_t k = 0;
    std::unique_ptr<std::uint32_t[]> ids;
    std::span<const std::uint32_t> operator[](std::size_t i) const noexcept { return {ids.get() + i * k, k}; }
};

}  // namespace vecdex
