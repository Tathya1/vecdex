#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "vecdex/crc32c.hpp"
#include "vecdex/hnsw.hpp"
#include "vecdex/synthetic.hpp"

using namespace vecdex;
namespace fs = std::filesystem;

namespace {

struct TempDir {
    fs::path path;
    TempDir() {
        std::random_device rd;
        path = fs::temp_directory_path() / ("vecdex_test_" + std::to_string(rd()) + std::to_string(rd()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string file(const char* name) const { return (path / name).string(); }
};

const Matrix& base() {
    static const Matrix m = clustered_gaussian({.rows = 3000, .dim = 24, .clusters = 30, .spread = 0.5f, .seed = 5});
    return m;
}
const Matrix& queries() {
    static const Matrix m = clustered_gaussian({.rows = 60, .dim = 24, .clusters = 30, .spread = 0.5f, .seed = 6});
    return m;
}

std::unique_ptr<HnswIndex> build(Metric metric, std::size_t rows, std::size_t capacity) {
    auto idx = std::make_unique<HnswIndex>(base().dim(), metric, capacity, HnswParams{.m = 8, .ef_construction = 60, .seed = 3});
    for (std::size_t i = 0; i < rows; ++i) idx->add(base().row(i));
    return idx;
}

using Search = std::vector<Neighbor> (*)(const HnswIndex&, const float*);
std::vector<Neighbor> exact_search(const HnswIndex& i, const float* q) { return i.search(q, 10, 40); }
std::vector<Neighbor> int8_rerank(const HnswIndex& i, const float* q) { return i.search_quantized(q, 10, 40, 30); }
std::vector<Neighbor> int8_only(const HnswIndex& i, const float* q) { return i.search_quantized(q, 10, 40, 0); }

bool same_results(const HnswIndex& a, const HnswIndex& b, Search search) {
    for (std::size_t q = 0; q < queries().rows(); ++q) {
        const auto ra = search(a, queries().row(q)), rb = search(b, queries().row(q));
        if (ra.size() != rb.size()) return false;
        for (std::size_t j = 0; j < ra.size(); ++j)
            if (ra[j].id != rb[j].id || ra[j].distance != rb[j].distance) return false;
    }
    return true;
}

template <typename E, typename F>
bool throws(F&& f, const char* needle = nullptr) {
    try {
        f();
    } catch (const E& e) {
        return !needle || std::string(e.what()).find(needle) != std::string::npos;
    } catch (...) {
        return false;
    }
    return false;
}

void flip_byte(const std::string& path, std::size_t offset) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    f.seekg(static_cast<std::streamoff>(offset));
    char c;
    f.read(&c, 1);
    c = static_cast<char>(c ^ 0x5A);
    f.seekp(static_cast<std::streamoff>(offset));
    f.write(&c, 1);
}

}  // namespace

TEST(crc32c_known_value_and_kernels_agree) {
    const char* s = "123456789";
    CHECK_EQ(crc32c(0, s, 9), 0xE3069283u);  // the standard CRC-32C check value
    CHECK_EQ(crc32c_scalar(0, s, 9), 0xE3069283u);
    std::vector<unsigned char> buf(1000);
    std::mt19937 rng(1);
    for (auto& b : buf) b = static_cast<unsigned char>(rng());
    for (std::size_t off : {0u, 1u, 3u, 7u})
        for (std::size_t len : {0u, 1u, 7u, 8u, 9u, 63u, 500u})
            CHECK_EQ(crc32c(0, buf.data() + off, len), crc32c_scalar(0, buf.data() + off, len));
    // Incremental use equals one pass.
    CHECK_EQ(crc32c(crc32c(0, buf.data(), 300), buf.data() + 300, 700), crc32c(0, buf.data(), 1000));
}

TEST(snapshot_roundtrip_gives_identical_searches) {
    TempDir dir;
    auto idx = build(Metric::kL2, base().rows(), base().rows());
    idx->quantize();
    const std::string path = dir.file("index.vdx");
    idx->save(path);
    CHECK(!fs::exists(path + ".tmp"));

    auto loaded = HnswIndex::load(path);
    CHECK_EQ(loaded->size(), idx->size());
    CHECK(loaded->check_invariants().empty());
    CHECK(loaded->quantized() && !loaded->read_only());
    CHECK(same_results(*idx, *loaded, exact_search));
    CHECK(same_results(*idx, *loaded, int8_rerank));
    const HnswStats a = idx->stats(), b = loaded->stats();
    CHECK_EQ(a.level0_edges, b.level0_edges);
    CHECK_EQ(a.upper_edges, b.upper_edges);
    CHECK_EQ(a.max_level, b.max_level);
    CHECK_EQ(a.memory_bytes, b.memory_bytes);

    auto mapped = HnswIndex::open_mmap(path);
    CHECK(mapped->read_only());
    CHECK(mapped->check_invariants().empty());
    CHECK(same_results(*idx, *mapped, exact_search));
    CHECK(same_results(*idx, *mapped, int8_rerank));
    CHECK(throws<std::logic_error>([&] { mapped->add(base().row(0)); }, "read-only"));
    CHECK(throws<std::logic_error>([&] { mapped->quantize(); }, "read-only"));
}

TEST(loaded_index_keeps_growing_up_to_new_capacity) {
    TempDir dir;
    auto half = build(Metric::kL2, 1500, 1500);
    half->save(dir.file("half.vdx"));
    auto grown = HnswIndex::load(dir.file("half.vdx"), base().rows());
    CHECK(throws<std::length_error>([&] { HnswIndex::load(dir.file("half.vdx"))->add(base().row(0)); }));
    for (std::size_t i = 1500; i < base().rows(); ++i) grown->add(base().row(i));
    CHECK_EQ(grown->size(), base().rows());
    CHECK(grown->check_invariants().empty());
    // Inserting the rest after a reload builds the same graph as inserting everything at once
    // (single-threaded inserts are deterministic).
    auto whole = build(Metric::kL2, base().rows(), base().rows());
    CHECK(same_results(*whole, *grown, exact_search));
}

TEST(codes_only_snapshot_after_drop_full_vectors) {
    TempDir dir;
    auto idx = build(Metric::kCosine, base().rows(), base().rows());
    idx->quantize();
    idx->drop_full_vectors();
    idx->save(dir.file("codes.vdx"));
    for (auto& other : {HnswIndex::load(dir.file("codes.vdx")), HnswIndex::open_mmap(dir.file("codes.vdx"))}) {
        CHECK(!other->has_full_vectors());
        CHECK(same_results(*idx, *other, int8_only));
        CHECK(throws<std::logic_error>([&] { other->search(queries().row(0), 10, 40); }));
        CHECK_EQ(other->stats().vector_bytes, std::size_t{0});
    }
}

TEST(empty_index_roundtrip) {
    TempDir dir;
    HnswIndex empty(8, Metric::kInnerProduct, 10);
    empty.save(dir.file("empty.vdx"));
    auto loaded = HnswIndex::load(dir.file("empty.vdx"), 10);
    CHECK_EQ(loaded->size(), std::size_t{0});
    CHECK(loaded->search(base().row(0), 5, 10).empty());
    std::vector<float> v(8, 0.5f);
    loaded->add(v.data());
    CHECK_EQ(loaded->search(v.data(), 1, 10).at(0).id, 0u);
    CHECK(HnswIndex::open_mmap(dir.file("empty.vdx"))->search(v.data(), 1, 10).empty());
}

TEST(corrupt_or_partial_snapshots_are_rejected) {
    TempDir dir;
    auto idx = build(Metric::kL2, 500, 500);
    const std::string path = dir.file("good.vdx");
    idx->save(path);
    const auto size = fs::file_size(path);

    // A flipped byte in the vectors (the first section, after the 320-byte header) fails its
    // checksum...
    const std::string flipped = dir.file("flipped.vdx");
    fs::copy_file(path, flipped);
    flip_byte(flipped, 4096);
    CHECK(throws<std::runtime_error>([&] { HnswIndex::load(flipped); }, "checksum mismatch in section vectors"));
    CHECK(throws<std::runtime_error>([&] { HnswIndex::open_mmap(flipped); }, "checksum mismatch"));
    // ...but opening without verification trusts the file and does not read it all.
    CHECK(HnswIndex::open_mmap(flipped, /*verify=*/false)->size() == 500);

    // A flipped header byte, a truncated file, and something that is not a snapshot.
    const std::string bad_header = dir.file("header.vdx");
    fs::copy_file(path, bad_header);
    flip_byte(bad_header, 20);
    CHECK(throws<std::runtime_error>([&] { HnswIndex::load(bad_header); }, "header"));
    const std::string truncated = dir.file("truncated.vdx");
    fs::copy_file(path, truncated);
    fs::resize_file(truncated, size - 1000);
    CHECK(throws<std::runtime_error>([&] { HnswIndex::load(truncated); }, "truncated"));
    const std::string junk = dir.file("junk.vdx");
    std::ofstream(junk) << std::string(4096, 'x');
    CHECK(throws<std::runtime_error>([&] { HnswIndex::load(junk); }, "bad magic"));
    CHECK(throws<std::runtime_error>([&] { HnswIndex::load(dir.file("missing.vdx")); }, "open"));
}

TEST(save_replaces_atomically) {
    TempDir dir;
    const std::string path = dir.file("index.vdx");
    build(Metric::kL2, 300, 300)->save(path);
    build(Metric::kL2, 700, 700)->save(path);  // replaces the first
    CHECK_EQ(HnswIndex::load(path)->size(), std::size_t{700});
    CHECK(!fs::exists(path + ".tmp"));
    // A stale temporary from an interrupted save does not affect the snapshot.
    std::ofstream(path + ".tmp") << "partial";
    CHECK_EQ(HnswIndex::open_mmap(path)->size(), std::size_t{700});
}

TEST(deletes_are_never_returned_and_survive_snapshots) {
    TempDir dir;
    auto idx = build(Metric::kL2, base().rows(), base().rows());
    CHECK(idx->mark_deleted(7));
    CHECK(!idx->mark_deleted(7));
    CHECK(throws<std::out_of_range>([&] { idx->mark_deleted(static_cast<std::uint32_t>(base().rows())); }));
    for (std::uint32_t id = 0; id < base().rows(); id += 3) idx->mark_deleted(id);  // a third of the nodes
    const std::size_t deleted = idx->deleted_count();
    CHECK_EQ(deleted, std::size_t{1001});  // 0, 3, ..., 2997 plus 7
    CHECK_EQ(idx->stats().deleted, deleted);

    // Exact top-10 among the nodes that remain, against which recall is measured.
    const DistanceFn d = distance_fn(Metric::kL2);
    double hits = 0;
    for (std::size_t q = 0; q < queries().rows(); ++q) {
        std::vector<Neighbor> all;
        for (std::uint32_t id = 0; id < base().rows(); ++id)
            if (!idx->is_deleted(id)) all.push_back({d(queries().row(q), base().row(id), base().dim()), id});
        std::partial_sort(all.begin(), all.begin() + 10, all.end());
        const auto got = idx->search(queries().row(q), 10, 100);
        CHECK_EQ(got.size(), std::size_t{10});
        for (const Neighbor& n : got) {
            CHECK(!idx->is_deleted(n.id));
            for (std::size_t j = 0; j < 10; ++j) hits += all[j].id == n.id;
        }
    }
    const double recall = hits / (10.0 * static_cast<double>(queries().rows()));
    CHECK(recall > 0.95);

    idx->quantize();
    for (std::size_t q = 0; q < queries().rows(); ++q)
        for (const Neighbor& n : idx->search_quantized(queries().row(q), 10, 60, 30)) CHECK(!idx->is_deleted(n.id));

    idx->save(dir.file("deleted.vdx"));
    for (auto& other : {HnswIndex::load(dir.file("deleted.vdx")), HnswIndex::open_mmap(dir.file("deleted.vdx"))}) {
        CHECK_EQ(other->deleted_count(), deleted);
        CHECK(other->is_deleted(7) && other->is_deleted(3) && !other->is_deleted(1));
        CHECK(same_results(*idx, *other, exact_search));
        CHECK(same_results(*idx, *other, int8_rerank));
    }
    CHECK(throws<std::logic_error>([&] { HnswIndex::open_mmap(dir.file("deleted.vdx"))->mark_deleted(1); }));
}

TEST(every_node_deleted_returns_nothing) {
    auto idx = build(Metric::kL2, 200, 200);
    for (std::uint32_t id = 0; id < 200; ++id) idx->mark_deleted(id);
    CHECK(idx->search(queries().row(0), 10, 50).empty());
}

TEST(snapshot_tag_roundtrip) {
    TempDir dir;
    build(Metric::kL2, 100, 100)->save(dir.file("t.vdx"), 123456789012345ull);
    std::uint64_t a = 0, b = 0;
    HnswIndex::load(dir.file("t.vdx"), 0, &a);
    HnswIndex::open_mmap(dir.file("t.vdx"), true, &b);
    CHECK_EQ(a, 123456789012345ull);
    CHECK_EQ(b, 123456789012345ull);
}
