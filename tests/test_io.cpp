#include <cstdio>
#include <stdexcept>
#include <string>

#include "check.hpp"
#include "vecdex/io.hpp"
#include "vecdex/synthetic.hpp"

using namespace vecdex;

namespace {

std::string temp_path(const char* name) { return std::string("/tmp/vecdex_test_") + name; }

}  // namespace

TEST(fvecs_round_trip_and_row_limit) {
    Matrix m = clustered_gaussian({.rows = 50, .dim = 17, .clusters = 4, .spread = 0.1f, .seed = 3});
    const auto path = temp_path("rt.fvecs");
    write_fvecs(path, m);
    Matrix back = read_fvecs(path);
    CHECK_EQ(back.rows(), 50u);
    CHECK_EQ(back.dim(), 17u);
    bool same = true;
    for (std::size_t i = 0; i < 50 * 17; ++i) same = same && back.data()[i] == m.data()[i];
    CHECK(same);
    CHECK_EQ(read_fvecs(path, 10).rows(), 10u);
    std::remove(path.c_str());
}

TEST(ivecs_round_trip) {
    IdMatrix ids;
    ids.rows = 3;
    ids.k = 2;
    ids.ids = std::make_unique<std::uint32_t[]>(6);
    for (std::uint32_t i = 0; i < 6; ++i) ids.ids[i] = i * 10;
    const auto path = temp_path("rt.ivecs");
    write_ivecs(path, ids);
    IdMatrix back = read_ivecs(path);
    CHECK_EQ(back.rows, 3u);
    CHECK_EQ(back.k, 2u);
    CHECK_EQ(back[2][1], 50u);
    std::remove(path.c_str());
}

TEST(bvecs_are_widened_to_float) {
    const auto path = temp_path("b.bvecs");
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        const std::int32_t d = 3;
        const unsigned char v[] = {0, 128, 255};
        std::fwrite(&d, 4, 1, f);
        std::fwrite(v, 1, 3, f);
        std::fclose(f);
    }
    Matrix m = read_vectors(path);
    CHECK_EQ(m.rows(), 1u);
    CHECK_EQ(m.row(0)[2], 255.0f);
    std::remove(path.c_str());
}

TEST(malformed_files_are_rejected) {
    const auto path = temp_path("bad.fvecs");
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        const std::int32_t d = 4;
        const float v[] = {1, 2, 3};  // one float short
        std::fwrite(&d, 4, 1, f);
        std::fwrite(v, 4, 3, f);
        std::fclose(f);
    }
    bool threw = false;
    try {
        read_fvecs(path);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try {
        read_vectors("/tmp/whatever.txt");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    std::remove(path.c_str());
}

TEST(matrix_rows_are_cache_line_aligned) {
    Matrix m(10, 128);
    CHECK_EQ(reinterpret_cast<std::uintptr_t>(m.data()) % 64, 0u);
    CHECK_EQ(reinterpret_cast<std::uintptr_t>(m.row(3)) % 64, 0u);
    CHECK_EQ(m.row(9)[127], 0.0f);
}

TEST(synthetic_data_is_deterministic) {
    Matrix a = clustered_gaussian({.rows = 20, .dim = 8, .clusters = 2, .spread = 0.3f, .seed = 9});
    Matrix b = clustered_gaussian({.rows = 20, .dim = 8, .clusters = 2, .spread = 0.3f, .seed = 9});
    Matrix c = clustered_gaussian({.rows = 20, .dim = 8, .clusters = 2, .spread = 0.3f, .seed = 10});
    CHECK(a.row(19)[7] == b.row(19)[7]);
    CHECK(a.row(19)[7] != c.row(19)[7]);
}
