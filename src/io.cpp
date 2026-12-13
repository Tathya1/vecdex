#include "vecdex/io.hpp"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace vecdex {
namespace {

struct FileCloser {
    void operator()(std::FILE* f) const noexcept { std::fclose(f); }
};
using File = std::unique_ptr<std::FILE, FileCloser>;

File open(const std::string& path, const char* mode) {
    File f(std::fopen(path.c_str(), mode));
    if (!f) throw std::runtime_error("cannot open " + path);
    return f;
}

std::uint64_t file_size(std::FILE* f, const std::string& path) {
    if (std::fseek(f, 0, SEEK_END) != 0) throw std::runtime_error("cannot seek " + path);
    const long size = std::ftell(f);
    if (size < 0) throw std::runtime_error("cannot size " + path);
    std::rewind(f);
    return static_cast<std::uint64_t>(size);
}

// Reads the first record's dimension and derives the row count from the file size, checking that
// every record has the same dimension as it goes.
template <typename Elem, typename Store>
void read_records(const std::string& path, std::size_t max_rows, Store&& store_alloc) {
    File f = open(path, "rb");
    const std::uint64_t size = file_size(f.get(), path);
    std::int32_t dim = 0;
    if (size == 0) {
        store_alloc(0, 0);
        return;
    }
    if (std::fread(&dim, sizeof dim, 1, f.get()) != 1 || dim <= 0)
        throw std::runtime_error(path + ": bad dimension in first record");
    const std::uint64_t record = sizeof(std::int32_t) + static_cast<std::uint64_t>(dim) * sizeof(Elem);
    if (size % record != 0) throw std::runtime_error(path + ": size is not a whole number of records");
    std::size_t rows = static_cast<std::size_t>(size / record);
    if (rows > max_rows) rows = max_rows;
    std::rewind(f.get());
    auto* out = store_alloc(rows, static_cast<std::size_t>(dim));
    std::vector<Elem> buf(static_cast<std::size_t>(dim));
    for (std::size_t r = 0; r < rows; ++r) {
        std::int32_t d = 0;
        if (std::fread(&d, sizeof d, 1, f.get()) != 1 || d != dim)
            throw std::runtime_error(path + ": inconsistent dimension at record " + std::to_string(r));
        if (std::fread(buf.data(), sizeof(Elem), buf.size(), f.get()) != buf.size())
            throw std::runtime_error(path + ": truncated record " + std::to_string(r));
        for (std::size_t i = 0; i < buf.size(); ++i) out[r * buf.size() + i] = static_cast<std::remove_reference_t<decltype(out[0])>>(buf[i]);
    }
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

}  // namespace

Matrix read_fvecs(const std::string& path, std::size_t max_rows) {
    Matrix m;
    read_records<float>(path, max_rows, [&](std::size_t rows, std::size_t dim) {
        m = Matrix(rows, dim);
        return m.data();
    });
    return m;
}

Matrix read_bvecs(const std::string& path, std::size_t max_rows) {
    Matrix m;
    read_records<std::uint8_t>(path, max_rows, [&](std::size_t rows, std::size_t dim) {
        m = Matrix(rows, dim);
        return m.data();
    });
    return m;
}

IdMatrix read_ivecs(const std::string& path, std::size_t max_rows) {
    IdMatrix m;
    read_records<std::int32_t>(path, max_rows, [&](std::size_t rows, std::size_t k) {
        m.rows = rows;
        m.k = k;
        m.ids = std::make_unique<std::uint32_t[]>(rows * k);
        return m.ids.get();
    });
    return m;
}

Matrix read_vectors(const std::string& path, std::size_t max_rows) {
    if (ends_with(path, ".fvecs")) return read_fvecs(path, max_rows);
    if (ends_with(path, ".bvecs")) return read_bvecs(path, max_rows);
    throw std::runtime_error(path + ": expected a .fvecs or .bvecs file");
}

namespace {

template <typename Elem>
void write_records(const std::string& path, std::size_t rows, std::size_t dim, const Elem* data) {
    File f = open(path, "wb");
    const auto d = static_cast<std::int32_t>(dim);
    for (std::size_t r = 0; r < rows; ++r) {
        if (std::fwrite(&d, sizeof d, 1, f.get()) != 1 ||
            std::fwrite(data + r * dim, sizeof(Elem), dim, f.get()) != dim)
            throw std::runtime_error("write failed: " + path);
    }
    if (std::fflush(f.get()) != 0) throw std::runtime_error("write failed: " + path);
}

}  // namespace

void write_fvecs(const std::string& path, const Matrix& m) { write_records(path, m.rows(), m.dim(), m.data()); }

void write_ivecs(const std::string& path, const IdMatrix& m) { write_records(path, m.rows, m.k, m.ids.get()); }

}  // namespace vecdex
