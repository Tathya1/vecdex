#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "vecdex/durable.hpp"
#include "vecdex/synthetic.hpp"

using namespace vecdex;
namespace fs = std::filesystem;

namespace {

struct TempDir {
    fs::path path;
    TempDir() {
        std::random_device rd;
        path = fs::temp_directory_path() / ("vecdex_durable_" + std::to_string(rd()) + std::to_string(rd()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string str() const { return path.string(); }
};

const Matrix& data() {
    static const Matrix m = clustered_gaussian({.rows = 1200, .dim = 16, .clusters = 20, .spread = 0.5f, .seed = 9});
    return m;
}

DurableOptions options() {
    return {.dim = 16, .metric = Metric::kL2, .capacity = 1200, .params = {.m = 8, .ef_construction = 50, .seed = 2}};
}

// An index built directly (no log) from rows [0, n) with the given ids deleted: what recovery
// must reproduce exactly.
std::unique_ptr<HnswIndex> reference(std::size_t n, const std::vector<std::uint32_t>& deleted = {}) {
    auto idx = std::make_unique<HnswIndex>(16, Metric::kL2, 1200, options().params);
    for (std::size_t i = 0; i < n; ++i) idx->add(data().row(i));
    for (auto id : deleted) idx->mark_deleted(id);
    return idx;
}

bool same_searches(const HnswIndex& a, const HnswIndex& b) {
    for (std::size_t q = 0; q < 40; ++q) {
        const float* query = data().row(q * 29 % data().rows());
        const auto ra = a.search(query, 10, 40), rb = b.search(query, 10, 40);
        if (ra.size() != rb.size()) return false;
        for (std::size_t j = 0; j < ra.size(); ++j)
            if (ra[j].id != rb[j].id || ra[j].distance != rb[j].distance) return false;
    }
    return true;
}

bool vectors_match(const HnswIndex& idx) {
    for (std::uint32_t id = 0; id < idx.size(); ++id)
        if (std::memcmp(idx.vector(id), data().row(id), 16 * sizeof(float)) != 0) return false;
    return true;
}

}  // namespace

TEST(durable_reopen_replays_the_log) {
    TempDir dir;
    {
        auto d = DurableIndex::open(dir.str(), options());
        CHECK(!d->recovery().had_snapshot && d->recovery().replayed == 0);
        for (std::size_t i = 0; i < 500; ++i) CHECK_EQ(d->add(data().row(i)), static_cast<std::uint32_t>(i));
        CHECK(d->remove(10));
        CHECK(!d->remove(10));
        CHECK(d->remove(499));
        CHECK_EQ(d->last_seq(), std::uint64_t{502});
    }
    auto d = DurableIndex::open(dir.str(), options());
    CHECK_EQ(d->recovery().replayed, std::size_t{502});
    CHECK_EQ(d->recovery().torn_tail_bytes, std::size_t{0});
    CHECK_EQ(d->index().size(), std::size_t{500});
    CHECK(d->index().is_deleted(10) && d->index().is_deleted(499));
    CHECK(d->index().check_invariants().empty());
    CHECK(same_searches(d->index(), *reference(500, {10, 499})));
    // New writes continue the sequence and survive another reopen.
    CHECK_EQ(d->add(data().row(500)), 500u);
    d.reset();
    CHECK_EQ(DurableIndex::open(dir.str(), options())->index().size(), std::size_t{501});
}

TEST(durable_checkpoint_then_more_writes) {
    TempDir dir;
    {
        auto d = DurableIndex::open(dir.str(), options());
        for (std::size_t i = 0; i < 300; ++i) d->add(data().row(i));
        d->checkpoint();
        CHECK_EQ(d->log_bytes(), std::size_t{0});
        for (std::size_t i = 300; i < 500; ++i) d->add(data().row(i));
        for (std::uint32_t id : {1u, 2u, 3u, 400u}) d->remove(id);
    }
    auto d = DurableIndex::open(dir.str(), options());
    CHECK(d->recovery().had_snapshot);
    CHECK_EQ(d->recovery().snapshot_seq, std::uint64_t{300});
    CHECK_EQ(d->recovery().replayed, std::size_t{204});
    CHECK_EQ(d->index().size(), std::size_t{500});
    CHECK(same_searches(d->index(), *reference(500, {1, 2, 3, 400})));
    CHECK(vectors_match(d->index()));
}

TEST(durable_crash_between_snapshot_and_log_truncation) {
    TempDir dir;
    const std::string log = dir.str() + "/wal.log", saved = dir.str() + "/wal.before";
    {
        auto d = DurableIndex::open(dir.str(), options());
        for (std::size_t i = 0; i < 200; ++i) d->add(data().row(i));
        d->remove(5);
        fs::copy_file(log, saved);
        d->checkpoint();
    }
    // As if the process died after the snapshot was renamed into place but before the log was
    // emptied: the old log is still there. Its records are all in the snapshot and must be skipped.
    fs::remove(log);
    fs::rename(saved, log);
    auto d = DurableIndex::open(dir.str(), options());
    CHECK_EQ(d->recovery().skipped, std::size_t{201});
    CHECK_EQ(d->recovery().replayed, std::size_t{0});
    CHECK_EQ(d->index().size(), std::size_t{200});
    CHECK_EQ(d->index().deleted_count(), std::size_t{1});
    CHECK_EQ(d->add(data().row(200)), 200u);
    CHECK_EQ(d->last_seq(), std::uint64_t{202});
}

TEST(durable_torn_and_corrupt_tails_are_cut) {
    TempDir dir;
    const std::string log = dir.str() + "/wal.log";
    {
        auto d = DurableIndex::open(dir.str(), options());
        for (std::size_t i = 0; i < 100; ++i) d->add(data().row(i));
    }
    // A record cut short, as a crash in the middle of write() can leave it.
    fs::resize_file(log, fs::file_size(log) - 10);
    {
        auto d = DurableIndex::open(dir.str(), options());
        CHECK_EQ(d->index().size(), std::size_t{99});
        CHECK(d->recovery().torn_tail_bytes > 0);
        CHECK_EQ(d->add(data().row(99)), 99u);  // lands where the torn record was
    }
    {
        auto d = DurableIndex::open(dir.str(), options());
        CHECK_EQ(d->index().size(), std::size_t{100});
        CHECK_EQ(d->recovery().torn_tail_bytes, std::size_t{0});
        CHECK(vectors_match(d->index()));
    }
    // A flipped byte inside record 51 (each insert record is 8 + 16 + 64 bytes): replay stops there.
    {
        std::fstream f(log, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(50 * 88 + 40);
        f.put('\x7f');
    }
    auto d = DurableIndex::open(dir.str(), options());
    CHECK_EQ(d->index().size(), std::size_t{50});
    CHECK_EQ(d->recovery().torn_tail_bytes, std::size_t{50 * 88});
    CHECK(fs::file_size(log) == 50 * 88);
}

TEST(durable_rejects_mismatched_options) {
    TempDir dir;
    {
        auto d = DurableIndex::open(dir.str(), options());
        d->add(data().row(0));
        d->checkpoint();
    }
    DurableOptions other = options();
    other.dim = 8;
    bool threw = false;
    try {
        DurableIndex::open(dir.str(), other);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

TEST(durable_survives_kill_9) {
    // A child process inserts as fast as it can (fdatasync after each record) and reports each id
    // after add() returns; the parent SIGKILLs it mid-run, drains the reports that were already
    // sent, and recovers. Every acknowledged insert and delete must be there with its exact vector;
    // at most the one operation in flight may be extra.
    DurableOptions opts = options();
    opts.capacity = 20000;
    auto row = [](std::size_t i) { return data().row(i % data().rows()); };
    for (int round = 0; round < 3; ++round) {
        TempDir dir;
        int fds[2];
        CHECK(::pipe(fds) == 0);
        const pid_t pid = ::fork();
        if (pid == 0) {
            ::close(fds[0]);
            try {
                auto d = DurableIndex::open(dir.str(), opts);
                for (std::size_t i = 0; i < opts.capacity; ++i) {
                    const std::uint32_t id = d->add(row(i));
                    if (i % 7 == 3) d->remove(id - 1);
                    if (::write(fds[1], &id, sizeof id) != sizeof id) ::_exit(2);
                }
            } catch (...) {
                ::_exit(3);
            }
            ::_exit(0);
        }
        ::close(fds[1]);
        const std::size_t kill_after = 100 + 400 * static_cast<std::size_t>(round);
        std::uint32_t id = 0;
        std::size_t acked = 0;
        while (acked < kill_after && ::read(fds[0], &id, sizeof id) == sizeof id) ++acked;
        ::kill(pid, SIGKILL);
        while (::read(fds[0], &id, sizeof id) == sizeof id) ++acked;  // reports sent before it died
        int status = 0;
        ::waitpid(pid, &status, 0);
        ::close(fds[0]);
        CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL);  // killed mid-run, not finished

        auto d = DurableIndex::open(dir.str(), opts);
        const std::size_t n = d->index().size();
        CHECK(n >= acked && n <= acked + 1);
        if (std::getenv("VECDEX_VERBOSE")) std::fprintf(stderr, "    kill round %d: acked %zu, recovered %zu, torn tail %zu bytes\n", round, acked, n, d->recovery().torn_tail_bytes);
        for (std::uint32_t i = 0; i < n; ++i)
            if (std::memcmp(d->index().vector(i), row(i), 16 * sizeof(float)) != 0) {
                CHECK(false);
                break;
            }
        CHECK(d->index().check_invariants().empty());
        std::size_t deletes = 0;
        for (std::size_t i = 3; i < n; i += 7) {
            const bool del = d->index().is_deleted(static_cast<std::uint32_t>(i - 1));
            if (i < acked) CHECK(del);  // acknowledged
            deletes += del;
        }
        CHECK_EQ(d->index().deleted_count(), deletes);
    }
}
