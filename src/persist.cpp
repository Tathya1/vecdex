// Snapshots: HnswIndex::save, HnswIndex::load and HnswIndex::open_mmap.
//
// File layout (little-endian), every section starting on a 64-byte boundary so that a mapped file
// gives the same alignment as the in-memory arrays:
//
//   Header      magic "VECDEXS1", version, shape, parameters, entry point, section table, CRC
//   vectors     count x dim float32                 (absent after drop_full_vectors)
//   level0      count x (1 + 2m) uint32             [link count][ids...] per node, fixed stride
//   levels      count x int32                       top level of each node
//   upper       sum(levels) x (1 + m) uint32        levels 1..L of node 0, then node 1, ...
//   quantizer   3 x dim float32                     lo, scale, 1/scale  (only if quantized)
//   codes       coded x dim uint8                   (only if quantized)
//   deleted     count x uint8                       1 = deleted (tombstone)
//
// Each section carries a CRC32C, and the header has its own. The level-0 links, vectors and codes
// keep their in-memory layout, which is what lets open_mmap use them in place.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <bit>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "vecdex/crc32c.hpp"
#include "vecdex/hnsw.hpp"

namespace vecdex {
namespace {

static_assert(std::endian::native == std::endian::little, "snapshots are written little-endian");

constexpr char kMagic[8] = {'V', 'E', 'C', 'D', 'E', 'X', 'S', '1'};
constexpr std::uint32_t kVersion = 1;
constexpr std::uint32_t kHasVectors = 1u, kQuantized = 2u;
constexpr std::size_t kAlign = 64;
constexpr int kMaxLevel = 64;  // level_for() cannot exceed ~45 even for 2^32 nodes with m = 2

enum Sec : std::size_t { kVectors, kLevel0, kLevels, kUpper, kQuant, kCodes, kDeleted, kNumSec };
constexpr const char* kSecName[kNumSec] = {"vectors", "level0", "levels", "upper", "quantizer", "codes", "deleted"};

struct Section {
    std::uint64_t offset;
    std::uint64_t bytes;
    std::uint32_t crc;
    std::uint32_t reserved;
};

struct Header {
    char magic[8];
    std::uint32_t version;
    std::uint32_t header_bytes;
    std::uint64_t dim;
    std::uint32_t metric;
    std::uint32_t flags;
    std::uint64_t m;
    std::uint64_t ef_construction;
    std::uint64_t seed;
    std::uint64_t count;
    std::uint64_t entry;
    std::uint64_t file_bytes;
    std::uint64_t tag;  // opaque to the index (DurableIndex: the last log record the snapshot covers)
    Section sec[kNumSec];
    std::uint32_t header_crc;  // CRC32C of the header with this field set to 0
    std::uint32_t reserved;
};
static_assert(std::is_trivially_copyable_v<Header> && sizeof(Header) % 8 == 0);

std::size_t align_up(std::size_t x) { return (x + kAlign - 1) / kAlign * kAlign; }

[[noreturn]] void fail(const std::string& path, const std::string& what) {
    throw std::runtime_error(path + ": " + what);
}
[[noreturn]] void fail_errno(const std::string& path, const char* what) {
    fail(path, std::string(what) + ": " + std::strerror(errno));
}

std::uint32_t header_crc(Header h) {
    h.header_crc = 0;
    return crc32c(0, &h, sizeof h);
}

class Fd {
public:
    Fd(const std::string& path, int flags, mode_t mode = 0644) : path_(path), fd_(::open(path.c_str(), flags | O_CLOEXEC, mode)) {
        if (fd_ < 0) fail_errno(path, "open");
    }
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    ~Fd() {
        if (fd_ >= 0) ::close(fd_);
    }
    int get() const noexcept { return fd_; }
    void write_at(const void* data, std::size_t bytes, std::size_t offset) {
        const char* p = static_cast<const char*>(data);
        while (bytes > 0) {
            const ssize_t n = ::pwrite(fd_, p, bytes, static_cast<off_t>(offset));
            if (n < 0) {
                if (errno == EINTR) continue;
                fail_errno(path_, "write");
            }
            p += n;
            offset += static_cast<std::size_t>(n);
            bytes -= static_cast<std::size_t>(n);
        }
    }
    void sync() {
        if (::fsync(fd_) != 0) fail_errno(path_, "fsync");
    }
    void close() {
        if (::close(fd_) != 0) {
            fd_ = -1;
            fail_errno(path_, "close");
        }
        fd_ = -1;
    }

private:
    std::string path_;
    int fd_;
};

// Appends sections to a file, padding each to a 64-byte boundary and accumulating its CRC.
class SectionWriter {
public:
    SectionWriter(Fd& fd, Header& h) : fd_(fd), h_(h), offset_(align_up(sizeof(Header))) {}
    void begin(Sec s) {
        offset_ = align_up(offset_);
        h_.sec[s] = {offset_, 0, 0, 0};
        cur_ = s;
    }
    void write(const void* data, std::size_t bytes) {
        if (bytes == 0) return;
        fd_.write_at(data, bytes, offset_);
        h_.sec[cur_].crc = crc32c(h_.sec[cur_].crc, data, bytes);
        h_.sec[cur_].bytes += bytes;
        offset_ += bytes;
    }
    std::size_t end() const noexcept { return offset_; }

private:
    Fd& fd_;
    Header& h_;
    std::size_t offset_;
    Sec cur_ = kVectors;
};

void fsync_parent_dir(const std::string& path) {
    std::filesystem::path dir = std::filesystem::path(path).parent_path();
    if (dir.empty()) dir = ".";
    Fd d(dir.string(), O_RDONLY | O_DIRECTORY);
    d.sync();
}

// A whole snapshot file mapped read-only, with its header checked.
struct MappedSnapshot {
    void* addr = nullptr;
    std::size_t bytes = 0;
    Header h{};

    MappedSnapshot(const MappedSnapshot&) = delete;
    MappedSnapshot& operator=(const MappedSnapshot&) = delete;
    MappedSnapshot(const std::string& path, bool verify);
    ~MappedSnapshot() {
        if (addr) ::munmap(addr, bytes);
    }
    const char* at(Sec s) const noexcept { return static_cast<const char*>(addr) + h.sec[s].offset; }
    void* release() noexcept {
        void* a = addr;
        addr = nullptr;
        return a;
    }
};

MappedSnapshot::MappedSnapshot(const std::string& path, bool verify) {
    Fd fd(path, O_RDONLY);
    struct stat st {};
    if (::fstat(fd.get(), &st) != 0) fail_errno(path, "stat");
    bytes = static_cast<std::size_t>(st.st_size);
    if (bytes < sizeof(Header)) fail(path, "not a vecdex snapshot (file too short)");
    addr = ::mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd.get(), 0);
    if (addr == MAP_FAILED) {
        addr = nullptr;
        fail_errno(path, "mmap");
    }
    std::memcpy(&h, addr, sizeof h);
    if (std::memcmp(h.magic, kMagic, sizeof kMagic) != 0) fail(path, "not a vecdex snapshot (bad magic)");
    if (h.version != kVersion) fail(path, "unsupported snapshot version " + std::to_string(h.version));
    if (h.header_bytes != sizeof(Header) || header_crc(h) != h.header_crc) fail(path, "header checksum mismatch");
    if (h.file_bytes != bytes) {
        fail(path, "size is " + std::to_string(bytes) + " bytes, header says " + std::to_string(h.file_bytes) +
                       " (truncated or partially written)");
    }
    if (h.dim == 0 || h.metric > 2 || h.m < 2 || h.count >= UINT32_MAX) fail(path, "invalid shape in header");

    const std::uint64_t n = h.count, d = h.dim, m = h.m;
    const bool has_vectors = h.flags & kHasVectors, quantized = h.flags & kQuantized;
    const std::uint64_t expect[kNumSec] = {
        has_vectors ? n * d * sizeof(float) : 0, n * (2 * m + 1) * sizeof(std::uint32_t), n * sizeof(std::int32_t),
        h.sec[kUpper].bytes,  // checked against the levels below
        quantized ? 3 * d * sizeof(float) : 0, h.sec[kCodes].bytes, n};
    for (std::size_t s = 0; s < kNumSec; ++s) {
        const Section& sec = h.sec[s];
        if (sec.bytes != expect[s]) fail(path, std::string("wrong size for section ") + kSecName[s]);
        if (sec.offset % kAlign != 0 || sec.offset < sizeof(Header) || sec.offset > bytes || sec.bytes > bytes - sec.offset)
            fail(path, std::string("section ") + kSecName[s] + " lies outside the file");
        if (verify && crc32c(0, at(static_cast<Sec>(s)), sec.bytes) != sec.crc)
            fail(path, std::string("checksum mismatch in section ") + kSecName[s]);
    }
    if (h.sec[kCodes].bytes % d != 0 || h.sec[kCodes].bytes / d > n || (h.sec[kCodes].bytes > 0) != quantized)
        fail(path, "inconsistent codes section");
    if (!has_vectors && !quantized) fail(path, "snapshot has neither vectors nor codes");

    // Levels: each in range, and together they must account for the upper-level section exactly.
    std::uint64_t upper_lists = 0;
    for (std::uint64_t i = 0; i < n; ++i) {
        std::int32_t l;
        std::memcpy(&l, at(kLevels) + i * sizeof l, sizeof l);
        if (l < 0 || l > kMaxLevel) fail(path, "invalid node level");
        upper_lists += static_cast<std::uint64_t>(l);
    }
    if (h.sec[kUpper].bytes != upper_lists * (m + 1) * sizeof(std::uint32_t)) fail(path, "wrong size for section upper");
    const auto entry_level = static_cast<int>(h.entry >> 32) - 1;
    const auto entry_id = static_cast<std::uint32_t>(h.entry);
    if (n == 0 ? h.entry != 0 : entry_id >= n || entry_level < 0) fail(path, "invalid entry point");
    if (n > 0) {
        std::int32_t l;
        std::memcpy(&l, at(kLevels) + std::size_t(entry_id) * sizeof l, sizeof l);
        if (l != entry_level) fail(path, "entry point is not on the top level");
    }
}

}  // namespace

HnswIndex::Mapping::~Mapping() {
    if (addr) ::munmap(addr, bytes);
}

void HnswIndex::save(const std::string& path, std::uint64_t tag) const {
    const std::size_t n = size();
    Header h{};
    std::memcpy(h.magic, kMagic, sizeof kMagic);
    h.version = kVersion;
    h.header_bytes = sizeof(Header);
    h.dim = dim_;
    h.metric = static_cast<std::uint32_t>(metric_);
    h.flags = (full_dropped_ ? 0u : kHasVectors) | (quantized() ? kQuantized : 0u);
    h.m = params_.m;
    h.ef_construction = params_.ef_construction;
    h.seed = params_.seed;
    h.count = n;
    h.entry = n == 0 ? 0 : entry_.load(std::memory_order_acquire);
    h.tag = tag;

    const std::string tmp = path + ".tmp";
    {
        Fd fd(tmp, O_WRONLY | O_CREAT | O_TRUNC);
        SectionWriter w(fd, h);
        w.begin(kVectors);
        if (!full_dropped_) w.write(vec_, n * dim_ * sizeof(float));
        w.begin(kLevel0);
        w.write(l0_, n * (max_m0_ + 1) * sizeof(std::uint32_t));
        w.begin(kLevels);
        for (std::size_t i = 0; i < n; ++i) {
            const auto l = static_cast<std::int32_t>(levels_[i]);
            w.write(&l, sizeof l);
        }
        w.begin(kUpper);
        for (std::size_t i = 0; i < n; ++i) w.write(upper_[i].data(), upper_[i].size() * sizeof(std::uint32_t));
        w.begin(kQuant);
        if (quantized()) {
            w.write(quantizer_.lo().data(), dim_ * sizeof(float));
            w.write(quantizer_.scale().data(), dim_ * sizeof(float));
            w.write(quantizer_.inv_scale().data(), dim_ * sizeof(float));
        }
        w.begin(kCodes);
        if (quantized()) w.write(code_, coded_ * dim_);
        w.begin(kDeleted);
        w.write(deleted_.data(), n);
        h.file_bytes = w.end();
        h.header_crc = header_crc(h);
        fd.write_at(&h, sizeof h, 0);
        // The last (possibly empty) section may start past the last byte written.
        if (::ftruncate(fd.get(), static_cast<off_t>(h.file_bytes)) != 0) fail_errno(tmp, "ftruncate");
        fd.sync();
        fd.close();
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) fail_errno(path, "rename");
    fsync_parent_dir(path);
}

std::unique_ptr<HnswIndex> HnswIndex::load(const std::string& path, std::size_t capacity, std::uint64_t* tag) {
    MappedSnapshot s(path, /*verify=*/true);
    const std::size_t n = s.h.count;
    const HnswParams params{.m = s.h.m, .ef_construction = s.h.ef_construction, .seed = s.h.seed};
    auto idx = std::make_unique<HnswIndex>(s.h.dim, static_cast<Metric>(s.h.metric), std::max(capacity, n), params);
    if (s.h.flags & kHasVectors) {
        if (n > 0) std::memcpy(idx->vec_, s.at(kVectors), s.h.sec[kVectors].bytes);
    } else {
        idx->vectors_ = Matrix();
        idx->vec_ = nullptr;
        idx->full_dropped_ = true;
    }
    if (n > 0) std::memcpy(idx->l0_, s.at(kLevel0), s.h.sec[kLevel0].bytes);
    idx->read_levels(s.at(kLevels), s.at(kUpper), n);
    if (s.h.flags & kQuantized) {
        idx->read_quantizer(reinterpret_cast<const float*>(s.at(kQuant)));
        idx->codes_.assign(s.at(kCodes), s.at(kCodes) + s.h.sec[kCodes].bytes);
        idx->code_ = idx->codes_.data();
        idx->coded_ = s.h.sec[kCodes].bytes / s.h.dim;
    }
    idx->read_deleted(s.at(kDeleted), n);
    idx->next_id_.store(n, std::memory_order_release);
    idx->entry_.store(s.h.entry, std::memory_order_release);
    if (tag) *tag = s.h.tag;
    return idx;
}

std::unique_ptr<HnswIndex> HnswIndex::open_mmap(const std::string& path, bool verify, std::uint64_t* tag) {
    MappedSnapshot s(path, verify);
    const std::size_t n = s.h.count;
    const HnswParams params{.m = s.h.m, .ef_construction = s.h.ef_construction, .seed = s.h.seed};
    std::unique_ptr<HnswIndex> idx(new HnswIndex(s.h.dim, static_cast<Metric>(s.h.metric), n, params, NoAlloc{}));
    // The mapping is PROT_READ; the pointers are non-const only because the same members serve the
    // writable index. require_writable() keeps every mutating path away from them.
    char* base = static_cast<char*>(s.addr);
    if (s.h.flags & kHasVectors) {
        idx->vec_ = reinterpret_cast<float*>(base + s.h.sec[kVectors].offset);
    } else {
        idx->full_dropped_ = true;
    }
    idx->l0_ = reinterpret_cast<std::uint32_t*>(base + s.h.sec[kLevel0].offset);
    idx->read_levels(s.at(kLevels), s.at(kUpper), n);
    if (s.h.flags & kQuantized) {
        idx->read_quantizer(reinterpret_cast<const float*>(s.at(kQuant)));
        idx->code_ = reinterpret_cast<const std::uint8_t*>(s.at(kCodes));
        idx->coded_ = s.h.sec[kCodes].bytes / s.h.dim;
    }
    idx->read_deleted(s.at(kDeleted), n);
    idx->next_id_.store(n, std::memory_order_release);
    idx->entry_.store(s.h.entry, std::memory_order_release);
    if (tag) *tag = s.h.tag;
    const std::size_t bytes = s.bytes;
    idx->mapping_ = std::make_unique<Mapping>(s.release(), bytes);
    return idx;
}

void HnswIndex::read_levels(const char* levels, const char* upper, std::size_t n) {
    std::size_t off = 0;
    for (std::size_t i = 0; i < n; ++i) {
        std::int32_t l;
        std::memcpy(&l, levels + i * sizeof l, sizeof l);
        levels_[i] = l;
        const std::size_t words = static_cast<std::size_t>(l) * (max_m_ + 1);
        upper_[i].resize(words);
        if (words > 0) std::memcpy(upper_[i].data(), upper + off, words * sizeof(std::uint32_t));
        off += words * sizeof(std::uint32_t);
    }
}

void HnswIndex::read_deleted(const char* flags, std::size_t n) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < n; ++i) {
        deleted_[i] = flags[i] != 0 ? 1 : 0;
        count += deleted_[i];
    }
    deleted_count_.store(count, std::memory_order_release);
}

void HnswIndex::read_quantizer(const float* p) {
    std::vector<float> lo(p, p + dim_), scale(p + dim_, p + 2 * dim_), inv(p + 2 * dim_, p + 3 * dim_);
    quantizer_ = ScalarQuantizer(std::move(lo), std::move(scale), std::move(inv));
}

}  // namespace vecdex
